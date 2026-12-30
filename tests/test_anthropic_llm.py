"""Offline unit tests for the native AnthropicLLM provider."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from anthropic import APIError, APIStatusError

from bolna.helpers.fallbacks import FallbackEntry
from bolna.llms import AnthropicLLM
from bolna.llms.fallback_llm import FallbackLLM
from bolna.llms.types import LLMStreamChunk
from bolna.providers import SUPPORTED_LLM_PROVIDERS

API_KEY = "sk-ant-secret-test-key-12345"

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Look up weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

API_TOOLS = {
    "tools": [WEATHER_TOOL],
    "tools_params": {
        "get_weather": {
            "url": "https://example.com/weather",
            "method": "POST",
        }
    },
}

ROUTING_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "go_to_next",
            "description": "Advance to the next node",
            "parameters": {
                "type": "object",
                "properties": {"reasoning": {"type": "string"}, "confidence": {"type": "number"}},
            },
        },
    }
]


async def _aiter(items):
    for item in items:
        yield item


def _make_llm(**kwargs):
    kwargs.setdefault("llm_key", API_KEY)
    return AnthropicLLM(**kwargs)


def _message_start(msg_id="msg_1", input_tokens=10, cache_read_input_tokens=None):
    usage = SimpleNamespace(input_tokens=input_tokens, cache_read_input_tokens=cache_read_input_tokens)
    return SimpleNamespace(type="message_start", message=SimpleNamespace(id=msg_id, usage=usage))


def _text_block_start(index=0):
    return SimpleNamespace(type="content_block_start", index=index, content_block=SimpleNamespace(type="text", text=""))


def _text_delta(text, index=0):
    return SimpleNamespace(type="content_block_delta", index=index, delta=SimpleNamespace(type="text_delta", text=text))


def _tool_use_start(tool_id, name, index=0):
    return SimpleNamespace(
        type="content_block_start",
        index=index,
        content_block=SimpleNamespace(type="tool_use", id=tool_id, name=name),
    )


def _input_json_delta(partial_json, index=0):
    return SimpleNamespace(
        type="content_block_delta",
        index=index,
        delta=SimpleNamespace(type="input_json_delta", partial_json=partial_json),
    )


def _block_stop(index=0):
    return SimpleNamespace(type="content_block_stop", index=index)


def _message_delta(stop_reason="end_turn", output_tokens=5):
    return SimpleNamespace(
        type="message_delta",
        delta=SimpleNamespace(stop_reason=stop_reason),
        usage=SimpleNamespace(output_tokens=output_tokens),
    )


def _message_stop():
    return SimpleNamespace(type="message_stop")


def test_anthropic_provider_is_registered():
    assert SUPPORTED_LLM_PROVIDERS["anthropic"] is AnthropicLLM


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        AnthropicLLM()


def test_env_api_key_is_used(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-ant-key")
    llm = AnthropicLLM()
    assert llm.client.api_key == "env-ant-key"


def test_strips_anthropic_prefix_for_backwards_compat():
    llm = AnthropicLLM(model="anthropic/claude-sonnet-5-6", llm_key="test")
    assert llm.model == "claude-sonnet-5-6"


def test_request_shape_and_history_conversion():
    llm = _make_llm(api_tools=API_TOOLS, max_tokens=150, temperature=0.2)
    messages = [
        {"role": "system", "content": "Be concise.", "turn_id": 1},
        {"role": "user", "content": "Weather in Paris?", "turn_id": 2},
        {
            "role": "assistant",
            "content": "Checking now.",
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": '{"temp": 18}'},
        {"role": "tool", "tool_call_id": "toolu_2", "content": '{"wind": 5}'},
    ]

    system, history = llm._prepare_history(messages)
    assert system == "Be concise."
    assert history[0] == {"role": "user", "content": "Weather in Paris?"}
    assert history[1] == {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Checking now."},
            {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
        ],
    }
    # Consecutive tool results are merged into a single user turn directly following tool_use.
    assert history[2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": '{"temp": 18}'},
            {"type": "tool_result", "tool_use_id": "toolu_2", "content": '{"wind": 5}'},
        ],
    }

    req_auto = llm._build_request(system, history, tool_choice="auto", stream=True)
    assert req_auto["model"] == llm.model
    assert req_auto["max_tokens"] == 150
    assert req_auto["temperature"] == 0.2
    assert req_auto["system"] == "Be concise."
    assert req_auto["stream"] is True
    assert req_auto["tools"] == [
        {
            "name": "get_weather",
            "description": "Look up weather for a city",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
    ]
    assert req_auto["tool_choice"] == {"type": "auto"}

    req_required = llm._build_request(system, history, tool_choice="required")
    assert req_required["tool_choice"] == {"type": "any"}

    req_forced = llm._build_request(
        system, history, tool_choice={"type": "function", "function": {"name": "get_weather"}}
    )
    assert req_forced["tool_choice"] == {"type": "tool", "name": "get_weather"}


async def test_streamed_text_buffering_latency_and_usage():
    llm = _make_llm(buffer_size=12)
    events = [
        _message_start(input_tokens=42, cache_read_input_tokens=10),
        _text_block_start(index=0),
        _text_delta("Hello there "),
        _text_delta("my friend!"),
        _block_stop(index=0),
        _message_delta(stop_reason="end_turn", output_tokens=7),
        _message_stop(),
    ]
    llm.client.messages.create = AsyncMock(return_value=_aiter(events))

    meta_info = {"sequence_id": 9}
    chunks = [c async for c in llm.generate_stream([{"role": "user", "content": "hi"}], meta_info=meta_info)]

    assert len(chunks) == 2
    assert all(isinstance(c, LLMStreamChunk) for c in chunks)
    assert " ".join(c.data for c in chunks).strip() == "Hello there my friend!"
    assert chunks[0].end_of_stream is False
    assert chunks[-1].end_of_stream is True
    assert chunks[-1].overflowed is False
    assert chunks[-1].input_tokens == 42
    assert chunks[-1].output_tokens == 7
    assert chunks[-1].cached_tokens == 10
    assert chunks[-1].latency is not None
    assert chunks[-1].latency.sequence_id == 9
    assert chunks[-1].latency.first_token_latency_ms is not None
    assert chunks[-1].latency.total_stream_duration_ms is not None
    assert meta_info["llm_finish_reason"] == "end_turn"


async def test_tool_use_stream_accumulates_and_dispatches():
    llm = _make_llm(api_tools=API_TOOLS)
    events = [
        _message_start(input_tokens=30),
        _text_block_start(index=0),
        _text_delta("Let me check.", index=0),
        _block_stop(index=0),
        _tool_use_start("toolu_abc", "get_weather", index=1),
        _input_json_delta('{"ci', index=1),
        _input_json_delta('ty": "To', index=1),
        _input_json_delta('kyo"}', index=1),
        _block_stop(index=1),
        _message_delta(stop_reason="tool_use", output_tokens=15),
        _message_stop(),
    ]
    llm.client.messages.create = AsyncMock(return_value=_aiter(events))

    meta_info = {"sequence_id": 3}
    chunks = [
        c
        async for c in llm.generate_stream(
            [{"role": "user", "content": "Weather in Tokyo?"}],
            meta_info=meta_info,
            tool_choice="auto",
        )
    ]

    fc_chunks = [c for c in chunks if c.is_function_call]
    assert len(fc_chunks) == 1
    payload = fc_chunks[0].data
    assert payload.called_fun == "get_weather"
    assert payload.tool_call_id == "toolu_abc"
    assert payload.arguments == {"city": "Tokyo"}
    assert payload.textual_response == "Let me check."
    assert fc_chunks[0].input_tokens == 30
    assert fc_chunks[0].output_tokens == 15
    assert meta_info["llm_finish_reason"] == "tool_use"


async def test_stop_reason_max_tokens_sets_overflowed():
    llm = _make_llm(buffer_size=100)
    events = [
        _message_start(input_tokens=12),
        _text_block_start(),
        _text_delta("Cut off reply"),
        _block_stop(),
        _message_delta(stop_reason="max_tokens", output_tokens=100),
        _message_stop(),
    ]
    llm.client.messages.create = AsyncMock(return_value=_aiter(events))

    meta_info = {}
    chunks = [c async for c in llm.generate_stream([{"role": "user", "content": "hi"}], meta_info=meta_info)]

    assert len(chunks) == 1
    assert chunks[0].data == "Cut off reply"
    assert chunks[0].end_of_stream is True
    assert chunks[0].overflowed is True
    assert meta_info["llm_finish_reason"] == "max_tokens"


async def test_stop_reason_stop_sequence_treated_as_end_turn():
    llm = _make_llm(buffer_size=100)
    events = [
        _message_start(input_tokens=8),
        _text_block_start(),
        _text_delta("Done."),
        _block_stop(),
        _message_delta(stop_reason="stop_sequence", output_tokens=2),
        _message_stop(),
    ]
    llm.client.messages.create = AsyncMock(return_value=_aiter(events))

    chunks = [c async for c in llm.generate_stream([{"role": "user", "content": "hi"}], meta_info={})]
    assert len(chunks) == 1
    assert chunks[0].data == "Done."
    assert chunks[0].end_of_stream is True
    assert chunks[0].overflowed is False


async def test_route_resolves_forced_tool_call_via_routing_stream():
    llm = _make_llm()
    args = json.dumps({"reasoning": "user confirmed", "confidence": 0.95})
    events = [
        _message_start(input_tokens=50),
        _tool_use_start("toolu_route", "go_to_next", index=0),
        _input_json_delta(args, index=0),
        _block_stop(index=0),
        _message_delta(stop_reason="tool_use", output_tokens=12),
        _message_stop(),
    ]
    llm.client.messages.create = AsyncMock(return_value=_aiter(events))

    res = await llm.route([{"role": "user", "content": "yes", "turn_id": 7}], ROUTING_TOOLS)

    assert res["function_name"] == "go_to_next"
    assert res["arguments"] == {}
    assert res["overflowed"] is False
    tail = await res["routing_tail"]
    assert tail["reasoning"] == "user confirmed"
    assert tail["confidence"] == 0.95
    assert tail["usage"]["input_tokens"] == 50
    assert tail["usage"]["output_tokens"] == 12

    sent = llm.client.messages.create.call_args.kwargs
    assert "turn_id" not in sent["messages"][0]
    assert sent["tool_choice"] == {"type": "any"}
    assert sent["stream"] is True
    assert sent["temperature"] == 0.0


async def test_generate_non_streaming():
    llm = _make_llm()
    llm.client.messages.create = AsyncMock(
        return_value=SimpleNamespace(content=[SimpleNamespace(type="text", text="Voicemail detected.")])
    )

    text = await llm.generate([{"role": "user", "content": "Leave a message"}])
    assert text == "Voicemail detected."

    text_with_meta, meta = await llm.generate([{"role": "user", "content": "Leave a message"}], ret_metadata=True)
    assert text_with_meta == "Voicemail detected."
    assert meta == {}


async def test_api_error_surfaces_without_leaking_api_key(caplog):
    llm = _make_llm()
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    llm.client.messages.create = AsyncMock(side_effect=APIError("rate limited", request=req, body=None))

    with caplog.at_level(logging.ERROR):
        with pytest.raises(APIError):
            async for _ in llm.generate_stream([{"role": "user", "content": "hi"}], meta_info={}):
                pass

    assert API_KEY not in caplog.text


async def test_api_key_never_appears_in_logs_or_yielded_chunks(caplog):
    llm = _make_llm(buffer_size=100)
    events = [
        _message_start(input_tokens=5),
        _text_block_start(),
        _text_delta("Safe response"),
        _block_stop(),
        _message_delta(stop_reason="end_turn", output_tokens=2),
        _message_stop(),
    ]
    llm.client.messages.create = AsyncMock(return_value=_aiter(events))

    with caplog.at_level(logging.INFO):
        chunks = [c async for c in llm.generate_stream([{"role": "user", "content": "hi"}], meta_info={})]

    assert API_KEY not in caplog.text
    for chunk in chunks:
        assert API_KEY not in str(chunk.data)


async def test_fallback_from_anthropic_to_another_provider():
    primary = _make_llm(buffer_size=100)
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    resp = httpx.Response(status_code=429, request=req)
    primary.client.messages.create = AsyncMock(side_effect=APIStatusError("rate limited", response=resp, body=None))

    fallback_calls = 0

    class FakeFallbackLLM:
        model = "fallback-model"

        def fail_fast(self):
            pass

        async def generate_stream(self, messages, synthesize=True, meta_info=None):
            nonlocal fallback_calls
            fallback_calls += 1
            yield LLMStreamChunk(data="from fallback", end_of_stream=True)

        async def close(self):
            pass

    fallback_llm = FakeFallbackLLM()
    chain = FallbackLLM(primary, [FallbackEntry("openai", fallback_llm.model, lambda: fallback_llm)])

    chunks = [c async for c in chain.generate_stream([{"role": "user", "content": "hi"}], meta_info={})]

    assert fallback_calls == 1
    assert len(chunks) == 1
    assert chunks[0].data == "from fallback"
    assert chunks[0].end_of_stream is True
    assert chain.active is fallback_llm
