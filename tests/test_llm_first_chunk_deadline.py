"""A conversation turn whose stream sends nothing within the first-chunk deadline is re-issued once, or moved to
the next fallback model."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from bolna.helpers.fallbacks import FallbackEntry
from bolna.llms import AzureLLM, GeminiLLM, OpenAiLLM
from bolna.llms.fallback_llm import FallbackLLM
from bolna.llms.first_chunk_deadline import FirstChunkTimeout, chat_chunk_has_output, read_first_chunk
from tests.test_azure_stream_drop_overflow import (
    DROP,
    HEALTHY,
    MSGS,
    OVERFLOW_MODEL,
    POOL_MODEL,
    REPLY,
    ROLE,
    Backend,
    Body,
    azure_llm,
    run_turn,
    sse,
    stream_error,
    words,
)
from tests.test_responses_api import _FakeResponse, _FakeStreamEvent, _make_llm

DEADLINE_S = 0.2
NO_HEADERS = "no headers"
# Azure sends its prompt-filter verdict as a chunk with no choice before the model produces anything.
PROMPT_FILTER = sse()


@pytest.fixture(autouse=True)
def short_deadline(monkeypatch):
    monkeypatch.setenv("LLM_FIRST_CHUNK_TIMEOUT_S", str(DEADLINE_S))


async def wait_forever():
    await asyncio.Event().wait()


def within_test_budget(turn):
    """Fails a turn that hangs instead of letting the test hang."""
    return asyncio.wait_for(turn, timeout=5)


async def drop_at_once():
    raise httpx.RemoteProtocolError(DROP)


class SilentBody(Body):
    """Response headers and the given events arrive, then nothing."""

    def __init__(self, events=()):
        super().__init__(list(events), then=wait_forever)
        self.closed = False

    async def aclose(self):
        self.closed = True


class SlowBody(Body):
    """A healthy reply that starts later than the deadline."""

    async def __aiter__(self):
        await asyncio.sleep(DEADLINE_S * 2)
        async for event in super().__aiter__():
            yield event


class Endpoint(Backend):
    """A Backend that can also hold a request without ever sending response headers."""

    async def handle(self, request):
        if self.bodies[0] == NO_HEADERS:
            self.bodies.pop(0)
            self.requests.append(json.loads(request.content))
            await wait_forever()
        return await super().handle(request)


async def test_a_turn_that_gets_no_response_is_reissued_on_the_overflow():
    pool = Endpoint(NO_HEADERS)
    overflow = Endpoint(Body(HEALTHY))
    meta_info = {"sequence_id": 1}

    chunks = await within_test_budget(run_turn(azure_llm(pool, overflow), meta_info))

    assert words(chunks) == REPLY.split()
    assert chunks[-1].overflowed is True
    assert chunks[-1].latency.first_token_latency_ms >= DEADLINE_S * 1000, "measured from the original request"
    assert [r["model"] for r in overflow.requests] == [OVERFLOW_MODEL]
    assert [e["error_type"] for e in meta_info["_non_fatal_errors"]] == ["first_chunk_timeout"]


async def test_a_stream_silent_after_its_headers_is_closed_and_reissued_on_the_same_deployment():
    silent = SilentBody()
    pool = Endpoint(silent, Body(HEALTHY))

    chunks = await within_test_budget(run_turn(azure_llm(pool)))

    assert words(chunks) == REPLY.split()
    assert chunks[-1].overflowed is False
    assert [r["model"] for r in pool.requests] == [POOL_MODEL, POOL_MODEL]
    assert silent.closed


@pytest.mark.parametrize(
    "preamble",
    [[PROMPT_FILTER], [PROMPT_FILTER, ROLE, sse({}), sse({"content": " "})]],
    ids=["filter", "filter-role-empty"],
)
async def test_a_stream_silent_after_metadata_is_closed_and_reissued(preamble):
    silent = SilentBody(preamble)
    pool = Endpoint(silent, Body(HEALTHY))
    meta_info = {"sequence_id": 1}

    chunks = await within_test_budget(run_turn(azure_llm(pool), meta_info))

    assert words(chunks) == REPLY.split()
    assert len(pool.requests) == 2
    assert silent.closed
    assert [e["error_type"] for e in meta_info["_non_fatal_errors"]] == ["first_chunk_timeout"]


async def test_a_reply_behind_the_prompt_filter_chunk_is_delivered_whole():
    pool = Endpoint(Body([PROMPT_FILTER, *HEALTHY]))

    chunks = await within_test_budget(run_turn(azure_llm(pool)))

    assert words(chunks) == REPLY.split()
    assert len(pool.requests) == 1


@pytest.mark.parametrize(
    "output",
    [
        sse({"content": "Hello"}),
        sse({"tool_calls": [{"index": 0, "id": "call_1", "type": "function"}]}),
        sse({"function_call": {"name": "lookup"}}),
        sse({"refusal": "I can't help with that."}),
        sse(finish_reason="content_filter"),
    ],
    ids=["text", "tool-call", "legacy-function-call", "refusal", "finish"],
)
async def test_chat_stops_reading_at_output_and_replays_the_preamble(output):
    body = SilentBody([PROMPT_FILTER, ROLE, output])
    async with Endpoint(body).client() as client:
        stream = await read_first_chunk(
            lambda: client.chat.completions.create(model=POOL_MODEL, messages=MSGS, stream=True),
            DEADLINE_S,
            chat_chunk_has_output,
        )
        try:
            chunks = aiter(stream)
            assert not (await anext(chunks)).choices
            assert (await anext(chunks)).choices[0].delta.role == "assistant"
            assert chat_chunk_has_output(await anext(chunks))
        finally:
            await stream.close()


async def test_a_stream_that_drops_before_its_first_chunk_still_overflows():
    pool = Endpoint(Body([], then=drop_at_once))
    overflow = Endpoint(Body(HEALTHY))
    meta_info = {"sequence_id": 1}

    chunks = await within_test_budget(run_turn(azure_llm(pool, overflow), meta_info))

    assert words(chunks) == REPLY.split()
    assert chunks[-1].overflowed is True
    assert [r["model"] for r in pool.requests] == [POOL_MODEL]
    assert [e["error_type"] for e in meta_info["_non_fatal_errors"]] == ["stream_dropped_before_output"]


async def test_a_server_error_as_the_first_event_still_overflows():
    pool = Endpoint(Body([stream_error("server_error")]))
    overflow = Endpoint(Body(HEALTHY))

    chunks = await within_test_budget(run_turn(azure_llm(pool, overflow)))

    assert words(chunks) == REPLY.split()
    assert chunks[-1].overflowed is True
    assert [r["model"] for r in overflow.requests] == [OVERFLOW_MODEL]


async def test_a_drop_before_the_first_chunk_with_no_overflow_target_fails_the_turn_once():
    pool = Endpoint(Body([], then=drop_at_once), Body(HEALTHY))

    with pytest.raises(httpx.RemoteProtocolError):
        await within_test_budget(run_turn(azure_llm(pool)))
    assert len(pool.requests) == 1


async def test_a_stream_that_ends_before_any_output_replays_what_it_sent():
    class Stream:
        async def __aiter__(self):
            yield "filter"

        async def close(self):
            pass

    async def open_stream():
        return Stream()

    primed = await read_first_chunk(open_stream, DEADLINE_S, chat_chunk_has_output)

    assert [chunk async for chunk in primed] == ["filter"]


def responses_llm(*streams):
    """An OpenAI Responses llm with the deadline armed, answering each request with the next scripted stream."""
    llm = _make_llm(use_responses_api=True)
    llm._first_chunk_timeout_s = DEADLINE_S
    remaining = list(streams)

    async def create(**kwargs):
        return remaining.pop(0)

    llm.async_client.responses.create = AsyncMock(side_effect=create)
    return llm


class ResponsesStream:
    """Scripted Responses events, then an optional wait."""

    def __init__(self, events, then=None):
        self.events, self.then, self.closed = events, then, False

    async def __aiter__(self):
        for event in self.events:
            yield event
        if self.then is not None:
            await self.then()

    async def close(self):
        self.closed = True


def responses_reply(response_id):
    return [
        _FakeStreamEvent("response.created", response=_FakeResponse(response_id)),
        _FakeStreamEvent("response.output_text.delta", delta="Hello", item_id="msg_1"),
        _FakeStreamEvent("response.completed", response=_FakeResponse(response_id)),
    ]


async def responses_turn(llm):
    return [chunk async for chunk in llm.generate_stream(MSGS, synthesize=False, meta_info={"sequence_id": 1})]


async def test_a_response_silent_after_it_is_created_is_closed_and_reissued():
    created = _FakeStreamEvent("response.created", response=_FakeResponse("resp_silent"))
    silent = ResponsesStream([created], then=wait_forever)
    llm = responses_llm(silent, ResponsesStream(responses_reply("resp_ok")))

    chunks = await within_test_budget(responses_turn(llm))

    assert "".join(c.data for c in chunks if isinstance(c.data, str)) == "Hello"
    assert llm.async_client.responses.create.await_count == 2
    assert silent.closed


async def test_the_reissued_turn_is_not_cut_off_by_the_deadline():
    pool = Endpoint(NO_HEADERS, SlowBody(HEALTHY))

    chunks = await within_test_budget(run_turn(azure_llm(pool)))

    assert words(chunks) == REPLY.split()
    assert len(pool.requests) == 2


@pytest.mark.parametrize("silence", [NO_HEADERS, SilentBody([ROLE])], ids=["before headers", "after role"])
async def test_a_turn_cancelled_while_waiting_is_not_reissued(silence):
    """Barge-in during the wait cancels the turn; the deadline must not fire a second request after it."""
    pool = Endpoint(silence, Body(HEALTHY))
    overflow = Endpoint(Body(HEALTHY))

    turn = asyncio.create_task(run_turn(azure_llm(pool, overflow)))
    await asyncio.sleep(DEADLINE_S / 2)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    await asyncio.sleep(DEADLINE_S * 2)
    assert len(pool.requests) == 1
    assert overflow.requests == []
    if silence != NO_HEADERS:
        assert silence.closed


async def test_an_openai_turn_that_gets_no_response_is_reissued():
    backend = Endpoint(NO_HEADERS, Body(HEALTHY))
    llm = OpenAiLLM(model="gpt-4.1-mini", llm_key="k")
    llm.async_client = backend.client()

    async def turn():
        return [chunk async for chunk in llm.generate_stream(MSGS, meta_info={"sequence_id": 1})]

    chunks = await within_test_budget(turn())

    assert words(chunks) == REPLY.split()
    assert len(backend.requests) == 2


def test_reasoning_models_get_no_deadline():
    assert (
        AzureLLM(model="gpt-5.4-mini", llm_key="k", base_url="https://x.openai.azure.com")._first_chunk_timeout_s
        is None
    )
    assert OpenAiLLM(model="gpt-5.4-mini", llm_key="k")._first_chunk_timeout_s is None
    assert OpenAiLLM(model="gpt-4.1-mini", llm_key="k")._first_chunk_timeout_s == DEADLINE_S


def test_every_endpoint_but_a_customers_own_gets_the_deadline():
    custom = OpenAiLLM(model="my-model", llm_key="k", base_url="https://llm.example.com/v1", provider="custom")
    hosted = OpenAiLLM(
        model="google/gemma-4-26B-A4B-it", llm_key="k", base_url="https://gemma.example.com/v1", provider="bolna"
    )
    sarvam = OpenAiLLM(model="sarvam-m", llm_key="k", provider="sarvam")

    assert custom._first_chunk_timeout_s is None
    assert hosted._first_chunk_timeout_s == sarvam._first_chunk_timeout_s == DEADLINE_S


def test_zero_turns_the_deadline_off(monkeypatch):
    monkeypatch.setenv("LLM_FIRST_CHUNK_TIMEOUT_S", "0")
    assert AzureLLM(model=POOL_MODEL, llm_key="k", base_url="https://x.openai.azure.com")._first_chunk_timeout_s is None


class GeminiSilence:
    """A Gemini stream that never sends a chunk."""

    def __init__(self):
        self.closed = False

    async def stream(self):
        try:
            await wait_forever()
            yield
        finally:
            self.closed = True


async def gemini_reply(text):
    yield SimpleNamespace(
        usage_metadata=None,
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[]))],
        response_id="r1",
        text=text,
    )


def gemini_llm(*streams, model="gemini-3.1-flash-lite"):
    llm = GeminiLLM(model=model, llm_key="k")
    llm.client = MagicMock()
    llm.client.aio.models.generate_content_stream = AsyncMock(side_effect=list(streams))
    return llm


async def test_a_gemini_turn_that_sends_nothing_is_closed_and_reissued():
    silence = GeminiSilence()
    llm = gemini_llm(silence.stream(), gemini_reply(REPLY))
    meta_info = {"sequence_id": 1}

    with patch("bolna.llms.gemini_llm.convert_to_request_log"):
        chunks = await within_test_budget(run_turn(llm, meta_info))

    assert words(chunks) == REPLY.split()
    assert llm.client.aio.models.generate_content_stream.await_count == 2
    assert silence.closed
    assert [e["error_type"] for e in meta_info["_non_fatal_errors"]] == ["first_chunk_timeout"]


@pytest.mark.parametrize(
    "model, kwargs, deadline",
    [
        ("gemini-3.1-flash-lite", {}, DEADLINE_S),
        ("gemini-2.5-flash", {}, DEADLINE_S),
        ("gemini-2.5-flash", {"thinking_budget": 1024}, None),
        ("gemini-2.5-pro", {}, None),
        ("gemini-3.7-flash", {}, None),
        ("gemini-3.1-pro-preview", {}, None),
    ],
)
def test_a_gemini_model_that_thinks_before_its_first_chunk_gets_no_deadline(model, kwargs, deadline):
    assert GeminiLLM(model=model, llm_key="k", **kwargs)._first_chunk_timeout_s == deadline


def openai_llm(backend, model="gpt-4.1-mini"):
    llm = OpenAiLLM(model=model, llm_key="k")
    llm.async_client = backend.client()
    return llm


@pytest.mark.parametrize("silence", [NO_HEADERS, SilentBody([ROLE])], ids=["before headers", "after role"])
async def test_in_a_fallback_chain_a_silent_turn_moves_to_the_next_model(silence):
    primary_backend, backup_backend = Endpoint(silence), Endpoint(Body(HEALTHY))
    backup = openai_llm(backup_backend, model="gpt-4o-mini")
    chain = FallbackLLM(openai_llm(primary_backend), [FallbackEntry("openai", "gpt-4o-mini", lambda: backup)])

    chunks = await within_test_budget(run_turn(chain))

    assert words(chunks) == REPLY.split()
    assert len(primary_backend.requests) == 1
    assert len(backup_backend.requests) == 1
    if silence != NO_HEADERS:
        assert silence.closed
    assert chain.model == "gpt-4o-mini"


async def test_in_a_fallback_chain_a_silent_azure_turn_still_spills_to_its_overflow():
    pool, overflow = Endpoint(NO_HEADERS), Endpoint(Body(HEALTHY))
    llm = azure_llm(pool, overflow)
    llm.fail_fast()

    chunks = await within_test_budget(run_turn(llm))

    assert words(chunks) == REPLY.split()
    assert chunks[-1].overflowed is True


@pytest.mark.parametrize("silence", [NO_HEADERS, SilentBody()], ids=["before headers", "after headers"])
async def test_in_a_fallback_chain_a_silent_turn_already_on_the_overflow_moves_to_the_next_model(silence):
    pool, overflow = Endpoint(429), Endpoint(silence)
    llm = azure_llm(pool, overflow)
    llm.fail_fast()

    with pytest.raises(FirstChunkTimeout):
        await within_test_budget(run_turn(llm))

    assert len(pool.requests) == 1
    assert len(overflow.requests) == 1
