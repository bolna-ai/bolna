"""What Gemini needs replayed with a tool call stays on that call and reaches no other reader.

Gemini's thoughts used to be stored as an entry of their own in the turn's tool_calls. The graph
router, a fallback, a node's own LLM and the prompt transcript all read that history, and each took
the entry for a second tool call with no id and no name.
"""

import base64
import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from google.genai import types
from openai import BadRequestError

from bolna.agent_manager.task_manager import TaskManager
from bolna.agent_types.graph_agent import GraphAgent
from bolna.enums import ChatRole
from bolna.helpers.conversation_history import ConversationHistory
from bolna.helpers.prompt_transcript import transcript_lines
from bolna.helpers.utils import format_messages
from bolna.llms import AzureLLM, GeminiLLM, LiteLLM, OpenAiLLM
from bolna.llms.fallback_llm import FallbackLLM
from bolna.llms.message_models import MessageFormatAdapter, strip_internal_keys

THOUGHTS = ["The caller wants a table.", "I have the date, so I can book."]
SIGNATURE = b"signature"
TOOL = "custom_task_book_table"
DECLARATION = {
    "type": "function",
    "function": {
        "name": TOOL,
        "description": "Book a table",
        "parameters": {"type": "object", "properties": {"day": {"type": "string"}}, "required": ["day"]},
    },
}
ROUTE_TOOLS = [
    {
        "type": "function",
        "function": {"name": "go_to_x", "description": "", "parameters": {"type": "object", "properties": {}}},
    }
]


async def _aiter(items):
    for item in items:
        yield item


def _gemini():
    return GeminiLLM(
        model="gemini-3-flash-preview",
        llm_key="k",
        api_tools={"tools": [DECLARATION], "tools_params": {TOOL: {"url": "https://api.example.com/book"}}},
    )


def _gemini_chunk(*parts):
    return SimpleNamespace(
        usage_metadata=None,
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=list(parts)))],
        response_id="r1",
        text=None,
    )


async def _gemini_tool_turn(llm, call_ids=("call_1",)):
    """Stream thoughts and then the calls, and return each call's stored tool_calls."""
    calls = [
        types.Part(
            function_call=types.FunctionCall(name=TOOL, args={"day": "friday"}, id=call_id),
            thought_signature=SIGNATURE if index == 0 else None,
        )
        for index, call_id in enumerate(call_ids)
    ]
    chunks = [_gemini_chunk(types.Part(thought=True, text=t)) for t in THOUGHTS] + [_gemini_chunk(*calls)]
    llm.client = MagicMock()
    llm.client.aio.models.generate_content_stream = AsyncMock(return_value=_aiter(chunks))
    with patch("bolna.llms.gemini_llm.convert_to_request_log"):
        out = [c async for c in llm.generate_stream([{"role": "user", "content": "book it"}], meta_info={})]
    return [c.data.model_response for c in out if c.is_function_call]


async def _history(llm=None):
    """The call's history as the task manager leaves it after a Gemini tool turn."""
    (tool_calls,) = await _gemini_tool_turn(llm or _gemini())
    history = ConversationHistory([{"role": ChatRole.SYSTEM, "content": "You book tables."}])
    history.append_user("Book me a table on friday", turn_id=1)
    history.attach_tool_calls_to_turn(1, tool_calls)
    history.append_tool_result("call_1", '{"status": "booked"}')
    history.append_user("Great, what next?", turn_id=2)
    return history


def _refuse(message):
    request = httpx.Request("POST", "https://api.openai.com/v1")
    raise BadRequestError(message, response=httpx.Response(400, request=request), body=None)


def _strict_chat(reply):
    """chat.completions.create that refuses a malformed tool call, as OpenAI does."""

    async def create(**kwargs):
        for message in kwargs["messages"]:
            for call in message.get("tool_calls") or []:
                if call.get("type") != "function":
                    _refuse(f"Invalid value: {call.get('type')!r}. Supported values are: 'function' and 'custom'.")
                if not call.get("id") or not call["function"].get("name"):
                    _refuse("tool_calls entry without an id or a name")
        return _aiter(reply(kwargs))

    return AsyncMock(side_effect=create)


def _delta(content=None, tool=None, finish=None):
    calls = None
    if tool:
        calls = [
            SimpleNamespace(index=0, id="c1", type="function", function=SimpleNamespace(name=tool, arguments="{}"))
        ]
    delta = SimpleNamespace(content=content, tool_calls=calls)
    return SimpleNamespace(
        id="cmpl", choices=[SimpleNamespace(delta=delta, finish_reason=finish)], usage=None, service_tier=None
    )


def _picks_first_tool(kwargs):
    return [_delta(tool=kwargs["tools"][0]["function"]["name"])]


def _says_hello(kwargs):
    return [_delta(content="Hello there"), _delta(finish="stop")]


def _tool_calls_sent(create):
    messages = create.call_args.kwargs["messages"]
    return [call for message in messages for call in message.get("tool_calls") or []]


PLAIN_CALL = {"id": "call_1", "type": "function", "function": {"name": TOOL, "arguments": '{"day": "friday"}'}}


# ------------------------------------------------------------------ what is stored


async def test_each_call_is_one_entry_and_the_first_carries_the_thoughts():
    first, second = await _gemini_tool_turn(_gemini(), call_ids=("call_1", "call_2"))

    assert [c["id"] for c in (*first, *second)] == ["call_1", "call_2"]
    assert first[0]["gemini_thoughts"] == THOUGHTS
    assert "gemini_thoughts" not in second[0]


# ------------------------------------------------------------------ Gemini still gets it back


@pytest.mark.parametrize("same_client", [True, False], ids=["native part cached", "part rebuilt"])
async def test_gemini_is_sent_its_thoughts_then_the_signed_call(same_client):
    llm = _gemini()
    history = await _history(llm)

    _, contents = (llm if same_client else _gemini())._prepare_history(history.get_copy())

    model_turn = next(c for c in contents if c.role == "model")
    assert [(p.thought, p.text) for p in model_turn.parts[:-1]] == [(True, t) for t in THOUGHTS]
    assert model_turn.parts[-1].function_call.name == TOOL
    assert model_turn.parts[-1].thought_signature == SIGNATURE


# ------------------------------------------------------------------ nobody else does


async def test_the_openai_router_moves_a_gemini_agent_on_after_a_tool_call():
    """The default setup: Gemini talks, OpenAI routes. A refused routing request leaves the caller on the node."""
    config = {
        "agent_information": "Test agent",
        "model": "gemini-3-flash-preview",
        "provider": "google",
        "llm_key": "k",
        "current_node_id": "book",
        "nodes": [
            {
                "id": "book",
                "prompt": "Book a table",
                "edges": [{"to_node_id": "confirm", "condition": "the table is booked"}],
            },
            {"id": "confirm", "prompt": "Confirm the booking", "edges": []},
        ],
    }
    history = await _history()
    with patch.dict(os.environ, {"OPENAI_API_KEY": "platform-openai-key"}):
        agent = GraphAgent(config)
        assert isinstance(agent.routing_llm, OpenAiLLM)
        agent.routing_llm.async_client = MagicMock()
        create = agent.routing_llm.async_client.chat.completions.create = _strict_chat(_picks_first_tool)
        next_node, *_ = await agent.decide_next_node_with_functions(history.get_copy())

    assert next_node == "confirm"
    assert _tool_calls_sent(create) == [PLAIN_CALL]


@pytest.mark.parametrize(
    "make",
    [
        lambda: OpenAiLLM(model="gpt-4.1-mini", llm_key="k"),
        lambda: AzureLLM(model="gpt-4.1-mini", llm_key="k", base_url="https://x.openai.azure.com"),
    ],
    ids=["openai", "azure"],
)
async def test_a_fallback_answers_on_the_history_gemini_left(make):
    class GeminiDown:
        model = "gemini-3-flash-preview"

        def fail_fast(self):
            pass

        def invalidate_response_chain(self):
            pass

        async def generate_stream(self, messages, *args, **kwargs):
            _refuse("gemini is refusing this key")
            yield

    backup = make()
    backup.async_client = MagicMock()
    create = backup.async_client.chat.completions.create = _strict_chat(_says_hello)
    entry = SimpleNamespace(provider="openai", model=backup.model, build=lambda: backup)
    chain = FallbackLLM(GeminiDown(), [entry])
    messages = (await _history()).get_copy()

    chunks = [c async for c in chain.generate_stream(messages, synthesize=True, meta_info={})]

    assert "".join(c.data for c in chunks if isinstance(c.data, str)).strip() == "Hello there"
    assert _tool_calls_sent(create) == [PLAIN_CALL]


async def test_litellm_routes_on_the_history_gemini_left():
    create = _strict_chat(_picks_first_tool)
    with patch("bolna.llms.litellm.acompletion", create):
        decision = await LiteLLM(model="groq/llama-3.1-8b-instant", llm_key="k").route(
            (await _history()).get_copy(), ROUTE_TOOLS
        )

    assert decision["function_name"] == "go_to_x"
    assert _tool_calls_sent(create) == [PLAIN_CALL]


async def test_the_responses_api_gets_one_named_call_per_result():
    _, items = MessageFormatAdapter.chat_to_responses_input((await _history()).get_copy())

    calls = [(i["call_id"], i["name"]) for i in items if i["type"] == "function_call"]
    results = [i["call_id"] for i in items if i["type"] == "function_call_output"]
    assert calls == [("call_1", TOOL)]
    assert results == ["call_1"]


async def test_gemini_routing_reads_one_call_and_no_thoughts():
    flat = GeminiLLM._flatten_tool_history_for_routing((await _history()).get_copy())

    called = [m["content"] for m in flat if m["role"] == "assistant"]
    assert called == [f'[called {TOOL}({{"day": "friday"}})]']


async def test_transcripts_show_the_call_without_the_thoughts_behind_it():
    messages = (await _history()).get_copy()

    assert [line for line in transcript_lines(messages) if line.startswith("Agent called")] == [
        f'Agent called: {TOOL}({{"day": "friday"}})'
    ]
    formatted = format_messages(messages, include_tools=True)
    assert formatted.count("assistant_tool_call: ") == 1
    assert THOUGHTS[0] not in formatted and "thought_signature" not in formatted


async def test_the_calls_output_keeps_the_signature_and_drops_the_thoughts():
    """A host may start a later call from these messages, and Gemini 3 needs the signature then."""
    tm = TaskManager.__new__(TaskManager)
    tm.expressive_tags = False
    history = await _history()

    messages = tm._TaskManager__output_messages(history.messages)

    (sent,) = [call for m in messages for call in m.get("tool_calls") or []]
    assert sent == {**PLAIN_CALL, "thought_signature": base64.b64encode(SIGNATURE).decode()}
    assert THOUGHTS[0] in json.dumps(history.messages), "only the copy is trimmed"


# ------------------------------------------------------------------ history repairs


async def test_dropping_a_cancelled_call_drops_its_thoughts_with_it():
    history = await _history()

    assert history.drop_tool_call("call_1")

    assert not [m for m in history.messages if m.get("tool_calls")]
    assert THOUGHTS[0] not in json.dumps(history.messages, default=str)


def test_stripping_leaves_the_history_itself_alone():
    """Gemini reads the same dicts back next turn."""
    call = {**PLAIN_CALL, "gemini_thoughts": THOUGHTS, "thought_signature": "c2ln", "index": 0}
    messages = [{"role": "assistant", "content": None, "tool_calls": [call]}]

    assert strip_internal_keys(messages) == [
        {"role": "assistant", "content": None, "tool_calls": [{**PLAIN_CALL, "index": 0}]}
    ]
    assert messages[0]["tool_calls"][0]["gemini_thoughts"] == THOUGHTS
