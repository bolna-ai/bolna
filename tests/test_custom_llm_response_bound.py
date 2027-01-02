"""A customer's LLM endpoint is held to MAX_CUSTOM_LLM_RESPONSE_BYTES per response, counted after decompression."""

import gzip
import json

import httpx
import pytest
from openai import APIConnectionError, AsyncOpenAI

import bolna.llms.http_client_pool as pool
from bolna.helpers.function_calling_helpers import ResponseTooLarge
from bolna.llms.http_client_pool import _BoundedResponseClient, get_shared_http_client


class _Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


def _client(chunks, headers=None):
    """A bounded client whose server answers every request with these body chunks."""
    return _BoundedResponseClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, headers=headers, stream=_Chunks(chunks)))
    )


def _sdk(chunks, content_type):
    http_client = _client(chunks, {"content-type": content_type})
    return AsyncOpenAI(base_url="http://llm.test/v1", api_key="k", http_client=http_client, max_retries=0)


def _event(text):
    chunk = {
        "id": "c",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}],
    }
    return f"data: {json.dumps(chunk)}\n\n".encode()


def _completion(text):
    message = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
    body = {"id": "c", "object": "chat.completion", "created": 0, "model": "m", "choices": [message]}
    return json.dumps(body).encode()


async def _streamed_text(sdk):
    stream = await sdk.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}], stream=True)
    return "".join([chunk.choices[0].delta.content async for chunk in stream])


async def test_a_streamed_reply_within_the_limit_arrives_whole():
    sdk = _sdk([_event("hello "), _event("there"), b"data: [DONE]\n\n"], "text/event-stream")
    assert await _streamed_text(sdk) == "hello there"


async def test_a_streamed_reply_is_refused_once_it_passes_the_limit(monkeypatch):
    monkeypatch.setenv("BOLNA_MAX_CUSTOM_LLM_RESPONSE_BYTES", str(2 * len(_event("word"))))
    sdk = _sdk([_event("word")] * 5, "text/event-stream")
    with pytest.raises(ResponseTooLarge):
        await _streamed_text(sdk)


async def test_an_unbroken_line_is_refused_before_the_sdk_sees_an_event(monkeypatch):
    monkeypatch.setenv("BOLNA_MAX_CUSTOM_LLM_RESPONSE_BYTES", str(1024))
    sdk = _sdk([b"data: " + b"a" * 512] * 4, "text/event-stream")
    with pytest.raises(ResponseTooLarge):
        await _streamed_text(sdk)


async def test_a_whole_reply_within_the_limit_arrives():
    sdk = _sdk([_completion("hello")], "application/json")
    completion = await sdk.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
    assert completion.choices[0].message.content == "hello"


async def test_a_whole_reply_past_the_limit_fails_the_request(monkeypatch):
    monkeypatch.setenv("BOLNA_MAX_CUSTOM_LLM_RESPONSE_BYTES", str(64))
    sdk = _sdk([_completion("hello " * 100)], "application/json")
    with pytest.raises(APIConnectionError) as failure:
        await sdk.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
    assert isinstance(failure.value.__cause__, ResponseTooLarge)


async def _aread(response):
    await response.aread()


async def _lines(response):
    [line async for line in response.aiter_lines()]


async def _text(response):
    [text async for text in response.aiter_text()]


async def _bytes(response):
    [chunk async for chunk in response.aiter_bytes()]


@pytest.mark.parametrize("read", [_aread, _lines, _text, _bytes])
async def test_a_compressed_body_is_counted_expanded_however_it_is_read(monkeypatch, read):
    compressed = gzip.compress(b"a" * 8192)
    monkeypatch.setenv("BOLNA_MAX_CUSTOM_LLM_RESPONSE_BYTES", str(4096))
    assert len(compressed) < 4096
    client = _client([compressed], {"content-encoding": "gzip"})
    response = await client.send(client.build_request("GET", "http://llm.test/"), stream=True)
    with pytest.raises(ResponseTooLarge):
        await read(response)
    await response.aclose()


async def test_a_compressed_body_read_whole_is_counted_expanded(monkeypatch):
    monkeypatch.setenv("BOLNA_MAX_CUSTOM_LLM_RESPONSE_BYTES", str(4096))
    client = _client([gzip.compress(b"a" * 8192)], {"content-encoding": "gzip"})
    with pytest.raises(ResponseTooLarge):
        await client.get("http://llm.test/")


def test_only_a_guarded_client_bounds_its_responses():
    assert isinstance(get_shared_http_client(base_url="http://bounded.test", guarded=True), _BoundedResponseClient)
    assert not isinstance(get_shared_http_client(base_url="http://unbounded.test"), _BoundedResponseClient)
