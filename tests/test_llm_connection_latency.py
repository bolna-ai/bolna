"""Each provider records its connection time, measured to the response headers rather than to the first token."""

import asyncio
import json
from unittest.mock import patch

import httpx
import pytest
from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices
from openai import AsyncOpenAI

from bolna.llms import AzureLLM, LiteLLM, OpenAiLLM
from bolna.llms.types import LatencyData

MSGS = [{"role": "user", "content": "hi"}]
# The model thinks this long between the response headers and its first chunk.
THINK_S = 0.3
REPLY = "Sure, I can help you book that appointment for tomorrow morning."


def chat_sse(delta=None, finish_reason=None):
    chunk = {"id": "chatcmpl-x", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices": []}
    if delta is not None or finish_reason is not None:
        chunk["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish_reason}]
    return f"data: {json.dumps(chunk)}\n\n".encode()


def responses_sse(event_type, **fields):
    return f"event: {event_type}\ndata: {json.dumps({'type': event_type, **fields})}\n\n".encode()


CHAT_BODY = [
    chat_sse({"role": "assistant", "content": ""}),
    chat_sse({"content": REPLY}),
    chat_sse(finish_reason="stop"),
    b"data: [DONE]\n\n",
]
RESPONSE = {"id": "resp_1", "object": "response", "status": "in_progress", "output": []}
CREATED = responses_sse("response.created", sequence_number=0, response=RESPONSE)
RESPONSES_REPLY = [
    responses_sse(
        "response.output_text.delta", sequence_number=1, item_id="msg_1", output_index=0, content_index=0, delta=REPLY
    ),
    responses_sse("response.completed", sequence_number=2, response={**RESPONSE, "status": "completed"}),
]


class ThinkingBody(httpx.AsyncByteStream):
    """Sends `head` with the headers, then waits THINK_S before the model's output."""

    def __init__(self, head, rest):
        self.head, self.rest = head, rest

    async def __aiter__(self):
        for event in self.head:
            yield event
        await asyncio.sleep(THINK_S)
        for event in self.rest:
            yield event


def client(body, sdk=AsyncOpenAI):
    async def handle(request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

    return sdk(
        api_key="k",
        base_url="https://backend.test/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
    )


async def final_latency(llm) -> LatencyData:
    chunks = [chunk async for chunk in llm.generate_stream(MSGS, synthesize=True, meta_info={"sequence_id": 1})]
    return chunks[-1].latency


def assert_measured_to_the_headers(latency):
    assert latency.connection_latency_ms is not None
    # The model's thinking time lies between the two; the 0.9 allows for timer granularity.
    assert latency.first_token_latency_ms - latency.connection_latency_ms >= THINK_S * 1000 * 0.9


@pytest.mark.asyncio
async def test_openai_chat_connection_time_ends_at_the_headers_not_the_first_chunk():
    llm = OpenAiLLM(model="gpt-4.1-mini", llm_key="k")
    llm.async_client = client(ThinkingBody([], CHAT_BODY))

    assert_measured_to_the_headers(await final_latency(llm))


@pytest.mark.asyncio
async def test_azure_chat_records_its_connection_time():
    llm = AzureLLM(model="gpt-4.1-mini", llm_key="k", base_url="https://x.openai.azure.com")
    llm.async_client = client(ThinkingBody([], CHAT_BODY))

    assert_measured_to_the_headers(await final_latency(llm))


@pytest.mark.asyncio
async def test_responses_api_keeps_its_connection_time_past_the_first_token():
    llm = OpenAiLLM(model="gpt-4.1-mini", llm_key="k", base_url="https://backend.test/v1", use_responses_api=True)
    llm.async_client = client(ThinkingBody([CREATED], RESPONSES_REPLY))

    assert llm._first_chunk_timeout_s, "the read-ahead path production runs"
    assert_measured_to_the_headers(await final_latency(llm))


@pytest.mark.asyncio
async def test_websocket_responses_keep_the_response_created_time_past_the_first_token():
    llm = OpenAiLLM(model="gpt-4.1-mini", llm_key="k", base_url="https://backend.test/v1", use_responses_api=True)
    clock = [1_000.0]

    async def stream_response(params):
        clock[0] += 40
        yield {"type": "response.created", "response": {"id": "resp_ws", "service_tier": None}}
        clock[0] += 300
        yield {"type": "response.output_text.delta", "delta": REPLY, "item_id": "msg_1"}
        yield {"type": "response.completed", "response": {"id": "resp_ws", "usage": None}}

    llm._ws_transport = type("Transport", (), {"stream_response": staticmethod(stream_response)})()
    with patch("bolna.llms.openai_llm.now_ms", side_effect=lambda: clock[0]):
        latency = await final_latency(llm)

    assert (latency.connection_latency_ms, latency.first_token_latency_ms) == (40, 340)


@pytest.mark.asyncio
async def test_litellm_connection_time_ends_when_the_stream_opens():
    llm = LiteLLM(model="groq/llama-3.3-70b-versatile", llm_key="k")
    clock = [1_000.0]

    async def chunks():
        clock[0] += 300
        yield ModelResponseStream(choices=[StreamingChoices(delta=Delta(content=REPLY))])

    async def acompletion(**kwargs):
        clock[0] += 40
        return chunks()

    with (
        patch("bolna.llms.litellm.acompletion", side_effect=acompletion),
        patch("bolna.llms.litellm.now_ms", side_effect=lambda: clock[0]),
    ):
        latency = await final_latency(llm)

    assert (latency.connection_latency_ms, latency.first_token_latency_ms) == (40, 340)
