"""Words the model writes after its tool call are spoken before the call is acted on.

Every provider yielded the function call before the text left in its buffer, and the task manager
acts on the call and stops reading, so the words were lost: a model that wrote its goodbye after
end_call hung up in silence. They now go out first, as words written before the call already do.
They are held, as before, when the model spoke before the call or the call was given a filler
(switch_language's is silent), unless some of them already went out mid-stream: then the rest
follows, so the caller never hears half a sentence.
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

# Both are longer than the 40-character default buffer, so part of each goes out mid-stream.
GOODBYE = "Thank you for your time, have a great day!"
LOOKUP = "Let me look that up for you right away, it should only take a second."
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


TOOLS = [
    _tool(TOOL, {"user_id": {"type": "string"}}),
    _tool("end_call", {"reason": {"type": "string"}}),
    _tool("switch_language", {"language": {"type": "string"}}),
]
TOOLS_PARAMS = {
    TOOL: {"url": "https://tool.test/report", "method": "POST", "pre_call_message": FILLER},
    "end_call": {"pre_call_message": None},
    "switch_language": {},
}
API_TOOLS = {"tools": TOOLS, "tools_params": TOOLS_PARAMS}
ARGS = {TOOL: '{"user_id": "u1"}', "end_call": '{"reason": "caller is done"}', "switch_language": '{"language": "hi"}'}


# ------------------------------------------------------------------ the rule


@pytest.mark.parametrize(
    "spoke_before_call, filler_given, sent_after_call, expected",
    [
        (False, False, False, GOODBYE),
        (True, False, False, None),  # its turn already ended with the words before the call
        (False, True, False, None),  # the filler covered the wait, or the call switches the voice
        (True, False, True, GOODBYE),  # part of them already went out: the rest follows
        (False, True, True, GOODBYE),
    ],
)
def test_the_rule(spoke_before_call, filler_given, sent_after_call, expected):
    assert words_after_tool_call(GOODBYE, spoke_before_call, filler_given, sent_after_call) == expected


@pytest.mark.parametrize("buffer", ["", "  \n"])
def test_nothing_left_is_nothing_to_say(buffer):
    assert words_after_tool_call(buffer, False, False, True) is None


# ------------------------------------------------------------------ one stream per provider
# A reply is a list of steps: ("call", tool name) or ("text", words).


def sse(delta=None, finish_reason=None):
    choice = {"index": 0, "delta": delta or {}, "finish_reason": finish_reason}
    chunk = {"id": "chatcmpl-x", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices": [choice]}
    return f"data: {json.dumps(chunk)}\n\n".encode()


def tool_call(name):
    return {"index": 0, "id": "call-1", "type": "function", "function": {"name": name, "arguments": ARGS[name]}}


class Body(httpx.AsyncByteStream):
    def __init__(self, events):
        self.events = events

    async def __aiter__(self):
        for event in self.events:
            yield event


def sse_client(steps):
    events = [sse({"tool_calls": [tool_call(v)]} if k == "call" else {"content": v}) for k, v in steps]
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


async def openai_stream(steps, synthesize=True):
    llm = openai_llm()
    llm.async_client = sse_client(steps)
    return [c async for c in llm.generate_stream([{"role": "user", "content": "hi"}], synthesize, meta_info={})]


async def azure_stream(steps):
    llm = AzureLLM(model="gpt-4.1-mini", llm_key="k", base_url="https://x.openai.azure.com", api_tools=API_TOOLS)
    llm.async_client = sse_client(steps)
    return [c async for c in llm.generate_stream([{"role": "user", "content": "hi"}], meta_info={})]


async def litellm_stream(steps):
    llm = LiteLLM(model="groq/llama-3.3-70b-versatile", llm_key="k", api_tools=API_TOOLS)

    async def chunks():
        for kind, value in steps:
            delta = Delta(tool_calls=[tool_call(value)]) if kind == "call" else Delta(content=value)
            yield ModelResponseStream(choices=[StreamingChoices(delta=delta)])

    async def acompletion(**kwargs):
        return chunks()

    with patch("bolna.llms.litellm.acompletion", side_effect=acompletion):
        return [c async for c in llm.generate_stream([{"role": "user", "content": "hi"}], meta_info={})]


def responses_events(steps):
    events = [_FakeStreamEvent("response.created", response=_FakeResponse("resp_1"))]
    for kind, value in steps:
        if kind == "call":
            item = MagicMock()
            item.type, item.id, item.name, item.call_id = "function_call", "fc_1", value, "call_1"
            events.append(_FakeStreamEvent("response.output_item.added", item=item))
            events.append(_FakeStreamEvent("response.function_call_arguments.delta", delta=ARGS[value], item_id="fc_1"))
        else:
            events.append(_FakeStreamEvent("response.output_text.delta", delta=value, item_id="msg_1"))
    events.append(_FakeStreamEvent("response.completed", response=_FakeResponse("resp_1")))
    return events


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


async def responses_stream(steps, websocket):
    llm = _make_llm(use_responses_api=True, trigger_function_call=True, api_params=TOOLS_PARAMS, tools=TOOLS)
    events = responses_events(steps)
    if websocket:

        async def stream_response(params):
            for event in events:
                yield as_ws_event(event)

        llm._ws_transport = MagicMock(stream_response=stream_response)
    else:
        llm.async_client.responses.create = AsyncMock(return_value=_async_iter(events))
    with patch("bolna.llms.openai_base.convert_to_request_log"):
        return [c async for c in llm.generate_stream([{"role": "user", "content": "hi"}], meta_info=_make_meta_info())]


async def responses_http_stream(steps):
    return await responses_stream(steps, websocket=False)


async def responses_ws_stream(steps):
    return await responses_stream(steps, websocket=True)


def gemini_chunk(parts=(), words=None):
    return SimpleNamespace(
        usage_metadata=None,
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=list(parts)))],
        response_id="r1",
        text=words,
    )


async def gemini_stream(steps):
    llm = GeminiLLM(model="gemini-2.5-flash", llm_key="k", api_tools=API_TOOLS)
    chunks = []
    for kind, value in steps:
        if kind == "call":
            call = types.FunctionCall(name=value, args=json.loads(ARGS[value]), id="call_1")
            chunks.append(gemini_chunk(parts=[types.Part(function_call=call)]))
        else:
            chunks.append(gemini_chunk(words=value))
    llm.client = MagicMock()
    llm.client.aio.models.generate_content_stream = AsyncMock(return_value=_async_iter(chunks))
    with patch("bolna.llms.gemini_llm.convert_to_request_log"):
        return [c async for c in llm.generate_stream([{"role": "user", "content": "hi"}], meta_info={})]


PROVIDERS = pytest.mark.parametrize(
    "stream",
    [openai_stream, azure_stream, litellm_stream, responses_http_stream, responses_ws_stream, gemini_stream],
    ids=["openai", "azure", "litellm", "responses-http", "responses-ws", "gemini"],
)


def before_the_call(chunks):
    """What the caller hears: the words yielded before the function call, where the task manager stops reading.

    Words longer than the buffer go out in pieces split at a space, so the pieces are joined with one.
    """
    spoken = []
    for chunk in chunks:
        if chunk.is_function_call:
            return " ".join(spoken), chunk.data
        if isinstance(chunk.data, str) and chunk.data.strip():
            spoken.append(chunk.data)
    raise AssertionError("no function call in the stream")


# ------------------------------------------------------------------ what the caller hears


@PROVIDERS
async def test_a_goodbye_written_after_end_call_is_spoken_before_the_hang_up(stream):
    spoken, payload = before_the_call(await stream([("call", "end_call"), ("text", GOODBYE)]))

    assert spoken == GOODBYE
    assert payload.called_fun == "end_call"


@PROVIDERS
async def test_a_goodbye_written_before_end_call_is_spoken_once(stream):
    chunks = await stream([("text", GOODBYE), ("call", "end_call")])

    assert before_the_call(chunks)[0] == GOODBYE
    assert " ".join(c.data for c in chunks if isinstance(c.data, str) and c.data.strip()) == GOODBYE


@PROVIDERS
async def test_end_call_without_words_is_unchanged(stream):
    assert before_the_call(await stream([("call", "end_call")]))[0] == ""


@PROVIDERS
async def test_short_words_after_a_tool_whose_filler_played_are_held(stream):
    assert before_the_call(await stream([("call", TOOL), ("text", "Let me look that up.")]))[0] == FILLER


@PROVIDERS
async def test_long_words_after_a_filler_are_never_cut_mid_sentence(stream):
    """Past the buffer, part of the words already went out after the filler: the rest follows."""
    spoken, _ = before_the_call(await stream([("call", TOOL), ("text", LOOKUP)]))

    assert spoken == f"{FILLER} {LOOKUP}"


@PROVIDERS
async def test_short_words_after_spoken_words_and_the_call_are_held(stream):
    assert before_the_call(await stream([("text", "Sure."), ("call", "end_call"), ("text", " Bye!")]))[0] == "Sure."


@PROVIDERS
async def test_a_long_goodbye_after_spoken_words_and_end_call_is_never_cut(stream):
    spoken, _ = before_the_call(await stream([("text", "Sure."), ("call", "end_call"), ("text", GOODBYE)]))

    assert spoken == f"Sure. {GOODBYE}"


@PROVIDERS
async def test_words_after_switch_language_do_not_play_on_the_current_voice(stream):
    spoken, payload = before_the_call(await stream([("call", "switch_language"), ("text", "Theek hai.")]))

    assert spoken == ""
    assert payload.called_fun == "switch_language"


async def test_unsynthesized_streams_are_unchanged():
    chunks = await openai_stream([("call", "end_call"), ("text", GOODBYE)], synthesize=False)

    assert chunks[0].is_function_call
    assert chunks[-1].data == GOODBYE


# ------------------------------------------------------------------ through the task manager


async def test_the_task_manager_speaks_the_goodbye_then_runs_end_call():
    llm = openai_llm()
    llm.async_client = sse_client([("call", "end_call"), ("text", GOODBYE)])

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
