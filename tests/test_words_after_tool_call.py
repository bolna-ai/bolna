"""Words the model writes after its tool call are spoken before the call is acted on.

Every provider yielded the function call before the text left in its buffer, and the task manager
acts on the call and stops reading, so the words were lost: a model that wrote its goodbye after
end_call hung up in silence. They now go out first, as words written before the call already do,
unless the model spoke before the call or the filler already covered the wait.
"""

import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from google.genai import types
from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices
from openai import AsyncOpenAI

from bolna.llms import AzureLLM, LiteLLM, OpenAiLLM
from bolna.llms.gemini_llm import GeminiLLM
from bolna.llms.tool_call_accumulator import words_after_tool_call
from tests.test_llm_turn_rows import streaming_task_manager
from tests.test_responses_api import _FakeResponse, _FakeStreamEvent, _async_iter, _make_llm, _make_meta_info

GOODBYE = "Thank you for your time, have a great day!"
FILLER = "One moment while I check that."
TOOL = "custom_task_fetch_report"


def _tool(name, properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": name,
            "parameters": {"type": "object", "properties": properties, "required": []},
        },
    }


TOOLS = [_tool(TOOL, {"user_id": {"type": "string"}}), _tool("end_call", {"reason": {"type": "string"}})]
TOOLS_PARAMS = {
    TOOL: {"url": "https://tool.test/report", "method": "POST", "pre_call_message": FILLER},
    "end_call": {"pre_call_message": None},
}
API_TOOLS = {"tools": TOOLS, "tools_params": TOOLS_PARAMS}
ARGS = {TOOL: '{"user_id": "u1"}', "end_call": '{"reason": "caller is done"}'}


# ------------------------------------------------------------------ the rule


@pytest.mark.parametrize(
    "buffer, spoke_before_call, filler_spoken, expected",
    [
        (GOODBYE, False, False, GOODBYE),
        (GOODBYE, True, False, None),  # its turn already ended with the words before the call
        (GOODBYE, False, True, None),  # the filler covered the wait
        ("  \n", False, False, None),
        ("", False, False, None),
    ],
)
def test_the_rule(buffer, spoke_before_call, filler_spoken, expected):
    assert words_after_tool_call(buffer, spoke_before_call, filler_spoken) == expected


# ------------------------------------------------------------------ chat completions: OpenAI, Azure


def sse(delta=None, finish_reason=None):
    choice = {"index": 0, "delta": delta or {}, "finish_reason": finish_reason}
    chunk = {"id": "chatcmpl-x", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices": [choice]}
    return f"data: {json.dumps(chunk)}\n\n".encode()


def text(words):
    return sse({"content": words})


def call(name):
    return sse(
        {
            "tool_calls": [
                {"index": 0, "id": "call-1", "type": "function", "function": {"name": name, "arguments": ARGS[name]}}
            ]
        }
    )


class Body(httpx.AsyncByteStream):
    def __init__(self, events):
        self.events = events

    async def __aiter__(self):
        for event in self.events:
            yield event


def sse_client(events):
    events = [sse({"role": "assistant", "content": ""}), *events, sse(finish_reason="tool_calls"), b"data: [DONE]\n\n"]

    def handle(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Body(events))

    return AsyncOpenAI(
        api_key="k",
        base_url="https://backend.test/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )


def openai_llm():
    return OpenAiLLM(model="test-model", llm_key="k", api_tools=API_TOOLS)


def azure_llm():
    return AzureLLM(model="gpt-4.1-mini", llm_key="k", base_url="https://x.openai.azure.com", api_tools=API_TOOLS)


async def chat_stream(make_llm, events):
    llm = make_llm()
    llm.async_client = sse_client(events)
    return [c async for c in llm.generate_stream([{"role": "user", "content": "hi"}], meta_info={"sequence_id": 1})]


def before_the_call(chunks):
    """What the task manager speaks: the words yielded before the function call, where it stops reading.

    Text longer than the buffer goes out in pieces split at a space, so the pieces are joined with one.
    """
    spoken = []
    for chunk in chunks:
        if chunk.is_function_call:
            return " ".join(spoken), chunk.data
        if isinstance(chunk.data, str) and chunk.data.strip():
            spoken.append(chunk.data)
    raise AssertionError("no function call in the stream")


def all_words(chunks):
    return " ".join(c.data for c in chunks if isinstance(c.data, str) and c.data.strip())


CHAT = pytest.mark.parametrize("make_llm", [openai_llm, azure_llm], ids=["openai", "azure"])


@CHAT
async def test_a_goodbye_written_after_end_call_is_spoken_before_the_hang_up(make_llm):
    spoken, payload = before_the_call(await chat_stream(make_llm, [call("end_call"), text(GOODBYE)]))

    assert spoken == GOODBYE
    assert (payload.called_fun, payload.textual_response) == ("end_call", GOODBYE)


@CHAT
async def test_a_goodbye_written_before_end_call_is_spoken_once(make_llm):
    chunks = await chat_stream(make_llm, [text(GOODBYE), call("end_call")])

    assert before_the_call(chunks)[0] == GOODBYE
    assert all_words(chunks) == GOODBYE


@CHAT
async def test_end_call_without_words_is_unchanged(make_llm):
    spoken, payload = before_the_call(await chat_stream(make_llm, [call("end_call")]))

    assert spoken == ""
    assert payload.textual_response is None


@CHAT
async def test_words_after_a_tool_whose_filler_played_are_not_spoken_too(make_llm):
    spoken, payload = before_the_call(await chat_stream(make_llm, [call(TOOL), text("Let me look that up.")]))

    assert spoken == FILLER
    assert payload.called_fun == TOOL


@CHAT
async def test_words_before_and_after_the_call_keep_todays_behaviour(make_llm):
    spoken, _ = before_the_call(await chat_stream(make_llm, [text("Sure."), call("end_call"), text(" Bye!")]))

    assert spoken == "Sure."


@CHAT
async def test_unsynthesized_streams_are_unchanged(make_llm):
    llm = make_llm()
    llm.async_client = sse_client([call("end_call"), text(GOODBYE)])
    chunks = [c async for c in llm.generate_stream([{"role": "user", "content": "hi"}], synthesize=False, meta_info={})]

    assert chunks[0].is_function_call
    assert chunks[-1].data == GOODBYE


# ------------------------------------------------------------------ LiteLLM


async def test_litellm_speaks_the_goodbye_written_after_end_call():
    llm = LiteLLM(model="groq/llama-3.3-70b-versatile", llm_key="k", api_tools=API_TOOLS)
    tool_call = {
        "index": 0,
        "id": "call-1",
        "type": "function",
        "function": {"name": "end_call", "arguments": ARGS["end_call"]},
    }

    async def chunks():
        yield ModelResponseStream(choices=[StreamingChoices(delta=Delta(tool_calls=[tool_call]))])
        yield ModelResponseStream(choices=[StreamingChoices(delta=Delta(content=GOODBYE))])

    async def acompletion(**kwargs):
        return chunks()

    with patch("bolna.llms.litellm.acompletion", side_effect=acompletion):
        stream = [c async for c in llm.generate_stream([{"role": "user", "content": "hi"}], meta_info={})]

    spoken, payload = before_the_call(stream)
    assert spoken == GOODBYE
    assert payload.called_fun == "end_call"


# ------------------------------------------------------------------ Responses API: HTTP and WebSocket


def responses_llm():
    return _make_llm(use_responses_api=True, trigger_function_call=True, api_params=TOOLS_PARAMS, tools=TOOLS)


def responses_events(name, words, words_first=False):
    item = MagicMock()
    item.type, item.id, item.name, item.call_id = "function_call", "fc_1", name, "call_1"
    the_call = [
        _FakeStreamEvent("response.output_item.added", item=item),
        _FakeStreamEvent("response.function_call_arguments.delta", delta=ARGS[name], item_id="fc_1"),
    ]
    the_words = [_FakeStreamEvent("response.output_text.delta", delta=words, item_id="msg_1")] if words else []
    body = the_words + the_call if words_first else the_call + the_words
    return [
        _FakeStreamEvent("response.created", response=_FakeResponse("resp_1")),
        *body,
        _FakeStreamEvent("response.completed", response=_FakeResponse("resp_1")),
    ]


def as_ws_event(event):
    if event.type == "response.output_item.added":
        item = event.item
        return {
            "type": event.type,
            "item": {"type": item.type, "id": item.id, "name": item.name, "call_id": item.call_id},
        }
    if event.type in ("response.created", "response.completed"):
        return {"type": event.type, "response": {"id": event.response.id, "usage": None, "service_tier": None}}
    return {"type": event.type, "delta": event.delta, "item_id": event.item_id}


async def responses_stream(events, websocket):
    llm = responses_llm()
    if websocket:

        async def stream_response(params):
            for event in events:
                yield as_ws_event(event)

        llm._ws_transport = MagicMock(stream_response=stream_response)
    else:
        llm.async_client.responses.create = AsyncMock(return_value=_async_iter(events))
    with (
        patch("bolna.llms.openai_base.convert_to_request_log"),
        patch("bolna.llms.openai_llm.convert_to_request_log", create=True),
    ):
        return [c async for c in llm.generate_stream([{"role": "user", "content": "hi"}], meta_info=_make_meta_info())]


RESPONSES = pytest.mark.parametrize("websocket", [False, True], ids=["http", "websocket"])


@RESPONSES
async def test_responses_speak_the_goodbye_written_after_end_call(websocket):
    spoken, payload = before_the_call(await responses_stream(responses_events("end_call", GOODBYE), websocket))

    assert spoken == GOODBYE
    assert payload.called_fun == "end_call"


@RESPONSES
async def test_responses_speak_a_goodbye_written_first_once(websocket):
    chunks = await responses_stream(responses_events("end_call", GOODBYE, words_first=True), websocket)

    assert all_words(chunks) == GOODBYE


@RESPONSES
async def test_responses_keep_the_filler_alone_before_a_tool(websocket):
    spoken, _ = before_the_call(await responses_stream(responses_events(TOOL, "Let me look that up."), websocket))

    assert spoken == FILLER


# ------------------------------------------------------------------ Gemini


def gemini_chunk(parts=(), words=None):
    return SimpleNamespace(
        usage_metadata=None,
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=list(parts)))],
        response_id="r1",
        text=words,
    )


async def gemini_stream(name, words):
    llm = GeminiLLM(model="gemini-2.5-flash", llm_key="k", api_tools=API_TOOLS)
    part = types.Part(function_call=types.FunctionCall(name=name, args=json.loads(ARGS[name]), id="call_1"))
    chunks = [gemini_chunk(parts=[part]), gemini_chunk(words=words)]
    llm.client = MagicMock()
    llm.client.aio.models.generate_content_stream = AsyncMock(return_value=_async_iter(chunks))
    with patch("bolna.llms.gemini_llm.convert_to_request_log"):
        return [c async for c in llm.generate_stream([{"role": "user", "content": "hi"}], meta_info={})]


async def test_gemini_speaks_the_goodbye_written_after_end_call():
    spoken, payload = before_the_call(await gemini_stream("end_call", GOODBYE))

    assert spoken == GOODBYE
    assert payload.called_fun == "end_call"


async def test_gemini_keeps_the_filler_alone_before_a_tool():
    spoken, _ = before_the_call(await gemini_stream(TOOL, "Let me look that up."))

    assert spoken == FILLER


# ------------------------------------------------------------------ through the task manager


async def test_the_task_manager_speaks_the_goodbye_then_runs_end_call():
    llm = openai_llm()
    llm.async_client = sse_client([call("end_call"), text(GOODBYE)])

    async def generate(messages, synthesize=True, meta_info=None, **kwargs):
        async for chunk in llm.generate_stream(messages, synthesize=synthesize, meta_info=meta_info):
            yield chunk

    tm = streaming_task_manager(generate)
    order = []
    tm._handle_llm_output = AsyncMock(side_effect=lambda step, words, *a, **k: order.append(("speak", words)))
    tm._TaskManager__execute_function_call = AsyncMock(
        side_effect=lambda **payload: order.append(("end_call", payload["textual_response"]))
    )
    meta_info = {"llm_start_time": time.time(), "sequence_id": 4, "turn_id": 4, "_non_fatal_errors": []}
    tm._append_eager_llm_stub(meta_info)

    await tm._TaskManager__do_llm_generation_impl([{"role": "user", "content": "bye"}], meta_info, "synthesizer")

    assert " ".join(words for step, words in order[:-1] if step == "speak") == GOODBYE
    assert order[-1] == ("end_call", GOODBYE)
