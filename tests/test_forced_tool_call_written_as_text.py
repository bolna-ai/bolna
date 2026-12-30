"""A forced tool call that a custom endpoint sends back as text runs as the call and is never spoken.

Under a named tool_choice, a self-hosted Gemma can pad the call's JSON with whitespace until max_tokens;
the server then cannot read the cut-off JSON as a call and streams it back as content.
"""

import copy
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from bolna.agent_manager.task_manager import TaskManager
from bolna.constants import END_CALL_FUNCTION_PREFIX, END_CALL_TOOL_DEFINITION
from bolna.helpers.function_calling_helpers import prepare_api_request
from bolna.llms import OpenAiLLM
from tests.test_schema_forced_tool_call import MSGS, Backend, sse
from tests.test_tool_name_resolution import _aiter

FETCH = "custom_task_fetch_order"
ORDER = "#100200300400"
FETCH_TOOL = {
    "type": "function",
    "function": {
        "name": FETCH,
        "description": "Fetch an order.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "execution_id": {"type": "string"},
                "function_name": {"type": "string"},
            },
        },
    },
}
API_TOOLS = {"tools": [FETCH_TOOL], "tools_params": {FETCH: {"url": "https://tool.test/order", "method": "POST"}}}
# The arguments, then whitespace until the token cap.
PADDED = f'{{\n  "order_id": "{ORDER}",\n  "execution_id": "call_123"' + "\n  " * 180


def reply(text, finish_reason, piece=None):
    pieces = [text[i : i + piece] for i in range(0, len(text), piece)] if piece else [text]
    return (
        [sse({"role": "assistant", "content": ""})]
        + [sse({"content": p}) for p in pieces]
        + [sse(finish_reason=finish_reason)]
    )


async def forced_turn(events, tool=FETCH_TOOL):
    api_tools = {**API_TOOLS, "tools": [tool]}
    llm = OpenAiLLM(model="gemma4", llm_key="k", base_url="https://llm.test/v1", provider="custom", api_tools=api_tools)
    llm._base_url_validated = True
    llm.async_client = Backend(events).client()
    chunks = [
        c
        async for c in llm.generate_stream(
            MSGS,
            meta_info={"sequence_id": 1},
            tool_choice={"type": "function", "function": {"name": FETCH}},
            tools=[tool],
        )
    ]
    calls = [(c.data.called_fun, c.data.arguments.get("order_id")) for c in chunks if c.is_function_call]
    spoken = "".join(c.data for c in chunks if isinstance(c.data, str) and not c.function_name)
    return calls, spoken


@pytest.mark.parametrize("piece", [None, 7])
async def test_a_padded_call_cut_at_the_token_cap_runs_and_is_not_spoken(piece):
    calls, spoken = await forced_turn(reply(PADDED, "length", piece))

    assert calls == [(FETCH, ORDER)]
    assert not spoken.strip()


async def test_a_whole_call_written_as_text_runs_with_its_arguments():
    text = f'{{"order_id": "{ORDER}", "execution_id": "call_123", "function_name": "{FETCH}"}}'

    calls, spoken = await forced_turn(reply(text, "stop"))

    assert calls == [(FETCH, ORDER)]
    assert not spoken.strip()


@pytest.mark.parametrize("order_id", ["1) urgent", "a}b", 'say "hi" {'])
async def test_brackets_inside_an_argument_do_not_end_the_call_early(order_id):
    text = f'{{"order_id": {json.dumps(order_id)}, "execution_id": "call_123"}}'

    calls, spoken = await forced_turn(reply(text, "stop"))

    assert calls == [(FETCH, order_id)]
    assert not spoken.strip()


@pytest.mark.parametrize("key", ["arguments", "parameters"])
async def test_a_call_wrapped_with_its_name_runs_with_the_inner_arguments(key):
    text = f'{{"name": "{FETCH}", "{key}": {{"order_id": "{ORDER}"}}}}'

    calls, spoken = await forced_turn(reply(text, "stop"))

    assert calls == [(FETCH, ORDER)]
    assert not spoken.strip()


async def test_a_call_cut_off_before_a_required_argument_is_dropped_not_spoken():
    tool = copy.deepcopy(FETCH_TOOL)
    tool["function"]["parameters"]["required"] = ["order_id"]

    calls, spoken = await forced_turn(reply('{\n  "execution_id": "call_123"' + "\n  " * 50, "length"), tool)

    assert calls == []
    assert not spoken.strip()


@pytest.mark.parametrize(
    "text", ['{\n  "order_id": "#1002', "{" + "\n  " * 180], ids=["cut_inside_a_value", "only_padding"]
)
async def test_a_call_with_no_whole_argument_is_dropped_not_spoken(text):
    calls, spoken = await forced_turn(reply(text, "length"))

    assert calls == []
    assert not spoken.strip()


async def test_a_spoken_reply_on_a_forced_turn_is_still_spoken():
    calls, spoken = await forced_turn(reply("Sure, let me check that for you.", "stop"))

    assert calls == []
    assert spoken.strip() == "Sure, let me check that for you."


END_CALL_TOOLS = {"tools": [END_CALL_TOOL_DEFINITION], "tools_params": {END_CALL_FUNCTION_PREFIX: {}}}


def outcome(chunks):
    """What runs and what the caller hears, read as the task manager reads it: it stops at the first call."""
    first_call = next((i for i, c in enumerate(chunks) if c.is_function_call), len(chunks))
    heard = chunks[:first_call]
    calls = [
        (c.data.called_fun, c.data.arguments, c.data.textual_response and " ".join(c.data.textual_response.split()))
        for c in chunks[first_call : first_call + 1]
    ]
    spoken = " ".join(" ".join(c.data for c in heard if isinstance(c.data, str) and not c.function_name).split())
    assert not spoken or heard[-1].end_of_stream, "the words must end the synthesizer turn before the call"
    return calls, spoken


async def end_call_turn(text, api_tools=END_CALL_TOOLS):
    llm = OpenAiLLM(
        model="gemma4",
        llm_key="k",
        base_url="https://llm.test/v1",
        provider="custom",
        api_tools=copy.deepcopy(api_tools),
    )
    llm._base_url_validated = True
    llm.async_client = Backend(reply(text, "stop", piece=4)).client()
    return outcome([c async for c in llm.generate_stream(MSGS, meta_info={"sequence_id": 1})])


# Ways a model writes end_call into its reply instead of calling it.
END_CALL_WRITTEN_AS_TEXT = [
    (
        "Thanks for calling. Have a good day! end_call(reason='task_fulfilled')",
        "Thanks for calling. Have a good day!",
        "task_fulfilled",
    ),
    ('Have a great day! endCall(reason="task_fulfilled")', "Have a great day!", "task_fulfilled"),
    ('end_call{reason:<|"|>voicemail<|"|>}', "", "voicemail"),
    ("Have a good day. [end_call]", "Have a good day.", "written_as_text"),
    ("Have a nice day! endCall", "Have a nice day!", "written_as_text"),
    ('{"reason":"task_fulfilled"}Thank you, have a good day.', "Thank you, have a good day.", "task_fulfilled"),
    ("Bye! functions.end_call(123)", "Bye!", "written_as_text"),
    ("Sure. end_call(reason='task_fulfilled') Take care!", "Sure. Take care!", "task_fulfilled"),
]


@pytest.mark.parametrize("text,goodbye,reason", END_CALL_WRITTEN_AS_TEXT)
async def test_end_call_written_as_text_hangs_up_and_only_the_goodbye_is_spoken(text, goodbye, reason):
    calls, spoken = await end_call_turn(text)

    # The goodbye also becomes the turn's history entry, so it must be the spoken words, once.
    assert calls == [(END_CALL_FUNCTION_PREFIX, {"reason": reason}, goodbye or None)]
    assert spoken == goodbye


BOTH_TOOLS = {
    "tools": [FETCH_TOOL, END_CALL_TOOL_DEFINITION],
    "tools_params": {**API_TOOLS["tools_params"], END_CALL_FUNCTION_PREFIX: {}},
}
FETCH_AS_TEXT = f'functions.{FETCH}({{"order_id": "{ORDER}"}})'


@pytest.mark.parametrize("before", ["One moment. ", ""])
async def test_another_tool_written_as_text_runs_instead_of_a_later_written_end_call(before):
    calls, spoken = await end_call_turn(f"{before}{FETCH_AS_TEXT} end_call()", BOTH_TOOLS)

    assert calls == [(FETCH, {"order_id": ORDER}, before.strip() or None)]
    assert spoken == before.strip()


async def test_another_tools_reason_written_as_text_is_spoken_and_does_not_hang_up():
    tools = copy.deepcopy(BOTH_TOOLS)
    tools["tools"][0]["function"]["parameters"]["properties"]["reason"] = {"type": "string"}
    text = f'Sure, let me check. {{"order_id": "{ORDER}", "reason": "late delivery"}}'

    calls, spoken = await end_call_turn(text, tools)

    assert calls == []
    assert spoken == text


async def test_end_call_written_beside_a_real_end_call_is_not_spoken_or_kept():
    text = "Thank you, goodbye! end_call(reason='user_goodbye')"
    call = {"index": 0, "id": "call_1", "type": "function", "function": {"name": END_CALL_FUNCTION_PREFIX}}
    call["function"]["arguments"] = '{"reason": "user_goodbye"}'
    events = [sse({"content": text[i : i + 4]}) for i in range(0, len(text), 4)]
    llm = OpenAiLLM(
        model="gemma4", llm_key="k", base_url="https://llm.test/v1", provider="custom", api_tools=END_CALL_TOOLS
    )
    llm._base_url_validated = True
    llm.async_client = Backend(events + [sse({"tool_calls": [call]}), sse(finish_reason="tool_calls")]).client()

    calls, spoken = outcome([c async for c in llm.generate_stream(MSGS, meta_info={"sequence_id": 1})])

    assert calls == [(END_CALL_FUNCTION_PREFIX, {"reason": "user_goodbye"}, "Thank you, goodbye!")]
    assert spoken == "Thank you, goodbye!"


async def test_a_tool_definition_read_out_is_not_spoken_and_does_not_hang_up():
    calls, spoken = await end_call_turn('def end_call(reason: str) -> dict:\n    """End the current call."""')

    assert calls == []
    assert spoken == ""


@pytest.mark.parametrize(
    "text",
    [
        "Okay, I will end the call now.",
        "The reason is simple: your order has shipped.",
        "Please end the call.",
    ],
)
async def test_ordinary_speech_about_ending_the_call_is_spoken(text):
    calls, spoken = await end_call_turn(text)

    assert calls == []
    assert spoken == text


async def responses_turn(text, transport):
    llm = OpenAiLLM(model="gpt-4.1-mini", llm_key="sk-dummy", api_tools=copy.deepcopy(END_CALL_TOOLS))
    llm.use_responses_api = True
    deltas = [text[i : i + 4] for i in range(0, len(text), 4)]
    if transport == "websocket":
        events = [{"type": "response.output_text.delta", "delta": d} for d in deltas]
        events.append({"type": "response.completed", "response": {"id": "resp_1"}})
        llm._ws_transport = SimpleNamespace(stream_response=lambda params: _aiter(events))
    else:
        events = [SimpleNamespace(type="response.output_text.delta", delta=d) for d in deltas]
        events.append(SimpleNamespace(type="response.completed", response=SimpleNamespace(id="resp_1")))
        llm.async_client.responses.create = AsyncMock(return_value=_aiter(events))
    calls, spoken = outcome([c async for c in llm.generate_stream(MSGS, meta_info={"sequence_id": 1})])
    return calls, spoken, llm.previous_response_id


@pytest.mark.parametrize("transport", ["websocket", "http"])
@pytest.mark.parametrize(
    "text,goodbye,reason",
    [
        ('Okay, sure. `"reason":"conversation_complete"`', "Okay, sure.", "conversation_complete"),
        ('{"reason":"task_fulfilled"} Thank you, have a good day.', "Thank you, have a good day.", "task_fulfilled"),
        ('{"reason":"task_fulfilled"} Thank you! end_call()', "Thank you!", "task_fulfilled"),
    ],
)
async def test_end_call_written_as_text_on_the_responses_api_hangs_up_and_only_the_goodbye_is_spoken(
    transport, text, goodbye, reason
):
    calls, spoken, chained_from = await responses_turn(text, transport)

    assert calls == [(END_CALL_FUNCTION_PREFIX, {"reason": reason}, goodbye)]
    assert spoken == goodbye
    # OpenAI's stored response never made this call, so the goodbye follow-up must resend the full history.
    assert chained_from is None


class _Sent(Exception):
    pass


@pytest.mark.parametrize("model_args", [{}, {"execution_id": "call_123"}], ids=["cut_before_it", "made_up"])
async def test_the_tool_request_carries_the_calls_own_execution_id(model_args):
    tm = TaskManager.__new__(TaskManager)
    tm.run_id = "run-1"
    tm.kwargs = {}
    tm.hangup_triggered = tm.conversation_ended = False
    tm._caller_disconnected = lambda: False
    tm.wait_for_current_message = AsyncMock()
    tm.function_tool_api_call_details = []
    sent = {}

    async def trigger_api(url, method, param, api_token, headers_data, meta_info, run_id, **kwargs):
        kwargs = {k: v for k, v in kwargs.items() if k not in ("return_response_metadata", "called_fun")}
        sent.update(prepare_api_request(param, api_token, headers_data, **kwargs)["api_params"])
        raise _Sent

    with (
        patch("bolna.agent_manager.task_manager.trigger_api", trigger_api),
        patch("bolna.agent_manager.task_manager.convert_to_request_log"),
        pytest.raises(_Sent),
    ):
        await tm._TaskManager__execute_function_call(
            url="https://tool.test/order",
            method="POST",
            param={"order_id": "%(order_id)s", "execution_id": "%(execution_id)s", "function_name": "fetch_order"},
            api_token=None,
            headers=None,
            model_args={},
            meta_info={"turn_id": 1, "sequence_id": 1},
            next_step="synthesizer",
            called_fun=FETCH,
            model_response=[],
            tool_call_id="rescued_x",
            textual_response=None,
            arguments={"order_id": ORDER, **model_args},
        )

    assert sent == {"order_id": ORDER, "execution_id": "run-1", "function_name": "fetch_order"}
