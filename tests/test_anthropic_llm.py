"""anthropic/<model> runs on the native Messages API, streaming, with tool calls and usage.

The provider is exercised through a fake stream so the suite stays offline: the fake yields the
same event objects the SDK does, and the tests assert on the request the provider built and the
chunks it yielded, which is what the pipeline actually consumes.
"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from bolna.agent_types.graph_agent import OPENAI_KEYED_PROVIDERS
from bolna.constants import DEFAULT_LANGUAGE_CODE
from bolna.enums import ReasoningEffort
from bolna.llms import AnthropicLLM
from bolna.llms.anthropic_llm import DEFAULT_ANTHROPIC_MODEL
from bolna.llms.first_chunk_deadline import anthropic_event_has_output
from bolna.models import Llm
from bolna.providers import SUPPORTED_LLM_PROVIDERS

KEY = {"ANTHROPIC_API_KEY": "platform-anthropic-key"}

TOOL = {
    "type": "function",
    "function": {
        "name": "book_slot",
        "description": "Book an appointment",
        "parameters": {
            "type": "object",
            "properties": {"slot": {"type": "string"}, "reason": {"type": "string"}},
            "required": ["slot"],
        },
    },
}


# --------------------------------------------------------------------- fake stream


def _usage(**overrides):
    base = {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_read_input_tokens": 3,
        "cache_creation_input_tokens": 0,
        "output_tokens_details": None,
        "service_tier": "standard",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def _evt(event_type, **kwargs):
    return SimpleNamespace(type=event_type, **kwargs)


def text_stream(text, *, usage=None, stop_reason="end_turn", chunk_size=8):
    """A Messages stream that emits `text` in small deltas."""
    usage = usage or _usage()

    def events():
        yield _evt("message_start", message=SimpleNamespace(id="msg_1", usage=usage))
        yield _evt("content_block_start", index=0, content_block=SimpleNamespace(type="text", text=""))
        for i in range(0, len(text), chunk_size):
            yield _evt(
                "content_block_delta",
                index=0,
                delta=SimpleNamespace(type="text_delta", text=text[i : i + chunk_size]),
            )
        yield _evt("content_block_stop", index=0)
        yield _evt("message_delta", delta=SimpleNamespace(stop_reason=stop_reason), usage=usage)

    return _FakeStream(events())


def tool_stream(tool_input, *, pre_text="", call_id="toolu_1", name="book_slot", usage=None):
    """A stream that may speak `pre_text`, then calls one tool with `tool_input` (a JSON string)."""
    usage = usage or _usage()
    partial = [tool_input[i : i + 7] for i in range(0, len(tool_input), 7)]

    def events():
        yield _evt("message_start", message=SimpleNamespace(id="msg_2", usage=usage))
        index = 0
        if pre_text:
            yield _evt("content_block_start", index=index, content_block=SimpleNamespace(type="text", text=""))
            yield _evt("content_block_delta", index=index, delta=SimpleNamespace(type="text_delta", text=pre_text))
            yield _evt("content_block_stop", index=index)
            index += 1
        yield _evt(
            "content_block_start",
            index=index,
            content_block=SimpleNamespace(type="tool_use", id=call_id, name=name, input={}),
        )
        for piece in partial:
            yield _evt(
                "content_block_delta",
                index=index,
                delta=SimpleNamespace(type="input_json_delta", partial_json=piece),
            )
        yield _evt("content_block_stop", index=index)
        yield _evt("message_delta", delta=SimpleNamespace(stop_reason="tool_use"), usage=usage)

    return _FakeStream(events())


def thinking_stream(text, thinking):
    usage = _usage(output_tokens_details=SimpleNamespace(thinking_tokens=12))

    def events():
        yield _evt("message_start", message=SimpleNamespace(id="msg_3", usage=usage))
        yield _evt("content_block_start", index=0, content_block=SimpleNamespace(type="thinking", thinking=""))
        yield _evt("content_block_delta", index=0, delta=SimpleNamespace(type="thinking_delta", thinking=thinking))
        yield _evt("content_block_stop", index=0)
        yield _evt("content_block_start", index=1, content_block=SimpleNamespace(type="text", text=""))
        yield _evt("content_block_delta", index=1, delta=SimpleNamespace(type="text_delta", text=text))
        yield _evt("content_block_stop", index=1)
        yield _evt("message_delta", delta=SimpleNamespace(stop_reason="end_turn"), usage=usage)

    return _FakeStream(events())


class _FakeStream:
    """Minimal stand-in for the SDK's AsyncStream: async-iterable and closeable."""

    def __init__(self, events):
        self._events = events
        self.closed = False

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._events)
        except StopIteration:
            raise StopAsyncIteration from None

    async def close(self):
        self.closed = True


# --------------------------------------------------------------------- helpers


def _llm(**kwargs):
    kwargs.setdefault("model", "claude-3-5-sonnet-20241022")
    kwargs.setdefault("llm_key", "test-key")
    return AnthropicLLM(**kwargs)


def _stub_stream(llm, stream):
    llm.async_client.messages.create = AsyncMock(return_value=stream)
    return llm


async def _collect(llm, messages, **kwargs):
    chunks = []
    async for chunk in llm.generate_stream(messages, **kwargs):
        chunks.append(chunk)
    return chunks


def _sent(llm):
    return llm.async_client.messages.create.call_args.kwargs


# --------------------------------------------------------------------- registration


def test_anthropic_provider_is_registered():
    assert SUPPORTED_LLM_PROVIDERS["anthropic"] is AnthropicLLM


def test_anthropic_is_not_openai_keyed():
    # Its own key authenticates the hangup/voicemail OpenAI hops' fallback; the platform key does not.
    assert "anthropic" not in OPENAI_KEYED_PROVIDERS


def test_config_layer_accepts_the_provider_and_thinking_budget():
    llm = Llm(provider="anthropic", model="claude-3-5-sonnet-20241022", thinking_budget=2048)
    assert llm.provider == "anthropic"
    assert llm.thinking_budget == 2048


def test_thinking_budget_must_be_positive():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Llm(provider="anthropic", model="claude-3-5-sonnet-20241022", thinking_budget=0)


# --------------------------------------------------------------------- construction


def test_model_is_bare_and_prefix_is_dropped():
    llm = _llm(model="anthropic/claude-3-5-sonnet-20241022")
    assert llm.model == "claude-3-5-sonnet-20241022"


def test_platform_key_and_default_host():
    with patch.dict("os.environ", KEY, clear=False):
        llm = AnthropicLLM(model="claude-3-5-sonnet-20241022")
    assert llm.async_client.api_key == "platform-anthropic-key"
    assert llm.llm_host == "api.anthropic.com"


def test_explicit_key_and_base_url_win():
    llm = _llm(llm_key="k", base_url="https://claude.example.com")
    assert llm.async_client.api_key == "k"
    assert llm.llm_host == "claude.example.com"


def test_default_model_when_none_given():
    assert AnthropicLLM(llm_key="k").model == DEFAULT_ANTHROPIC_MODEL


def test_missing_key_raises_instead_of_a_bare_sdk_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        AnthropicLLM(model="claude-3-5-sonnet-20241022")


def test_max_tokens_zero_becomes_a_positive_cap():
    # Anthropic rejects a non-positive output cap; a stored 0 must not reach the wire.
    llm = _llm(max_tokens=0)
    assert llm.max_tokens >= 1


def test_fail_fast_stops_client_retries():
    llm = _llm()
    llm.async_client.max_retries = 2
    llm.fail_fast()
    assert llm.async_client.max_retries == 0
    assert llm._reissues_silent_turn is False


# --------------------------------------------------------------------- request shape


async def test_streaming_request_shape_and_system_blocks():
    llm = _stub_stream(_llm(), text_stream("Hello there."))
    await _collect(llm, [{"role": "system", "content": "Be nice."}, {"role": "user", "content": "hi"}])

    sent = _sent(llm)
    assert sent["model"] == "claude-3-5-sonnet-20241022"
    assert sent["stream"] is True
    assert sent["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    assert sent["system"][0]["text"] == "Be nice."
    # The static prefix is cacheable, which is why system is a block list and not a plain string.
    assert sent["system"][-1]["cache_control"] == {"type": "ephemeral"}
    if llm._supports_temperature:
        assert sent["temperature"] == pytest.approx(0.1)
    else:
        assert "temperature" not in sent


async def test_internal_message_keys_never_reach_the_wire():
    llm = _stub_stream(_llm(), text_stream("ok"))
    await _collect(
        llm,
        [{"role": "user", "content": "hi", "turn_id": 3, "response_uid": "abc", "message_category": "x"}],
    )
    body = json.dumps(_sent(llm), default=str)
    assert "turn_id" not in body and "response_uid" not in body and "message_category" not in body


async def test_consecutive_user_turns_are_merged():
    llm = _stub_stream(_llm(), text_stream("ok"))
    await _collect(llm, [{"role": "user", "content": "one"}, {"role": "user", "content": "two"}])
    assert _sent(llm)["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]}
    ]


async def test_history_opening_with_assistant_gets_a_user_turn():
    # The API requires the first turn to be the user's; the agent's welcome is an assistant turn.
    llm = _stub_stream(_llm(), text_stream("ok"))
    await _collect(llm, [{"role": "assistant", "content": "Welcome!"}, {"role": "user", "content": "hi"}])
    assert _sent(llm)["messages"][0]["role"] == "user"


async def test_tool_history_becomes_tool_use_and_tool_result_blocks():
    llm = _stub_stream(_llm(), text_stream("ok"))
    await _collect(
        llm,
        [
            {"role": "user", "content": "book it"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "toolu_9",
                        "type": "function",
                        "function": {"name": "book_slot", "arguments": '{"slot":"3pm"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "toolu_9", "content": "booked"},
            {"role": "user", "content": "thanks"},
        ],
    )
    turns = _sent(llm)["messages"]
    assistant = next(t for t in turns if t["role"] == "assistant")
    assert assistant["content"][0] == {
        "type": "tool_use",
        "id": "toolu_9",
        "name": "book_slot",
        "input": {"slot": "3pm"},
    }
    # The result and the caller's follow-up share one user turn, result first.
    user = [t for t in turns if t["role"] == "user"][-1]
    assert user["content"][0] == {"type": "tool_result", "tool_use_id": "toolu_9", "content": "booked"}
    assert user["content"][-1]["text"] == "thanks"


async def test_request_json_appends_a_json_instruction():
    llm = _stub_stream(_llm(), text_stream('{"ok": true}'))
    await _collect(llm, [{"role": "user", "content": "extract"}], request_json=True)
    assert any("JSON" in block["text"] for block in _sent(llm)["system"])


async def test_tools_and_tool_choice_are_translated():
    llm = _stub_stream(
        _llm(api_tools={"tools_params": {"book_slot": {"url": "https://x"}}, "tools": [TOOL]}), text_stream("ok")
    )
    await _collect(llm, [{"role": "user", "content": "hi"}], tools=[TOOL], tool_choice="required")
    sent = _sent(llm)
    assert sent["tools"] == [
        {
            "name": "book_slot",
            "description": "Book an appointment",
            "input_schema": TOOL["function"]["parameters"],
        }
    ]
    # Anthropic's "any" is the "required" equivalent.
    assert sent["tool_choice"] == {"type": "any"}


async def test_no_tools_key_when_none_are_visible():
    llm = _stub_stream(_llm(api_tools={"tools_params": {}, "tools": []}), text_stream("ok"))
    await _collect(llm, [{"role": "user", "content": "hi"}], tools=[])
    assert "tools" not in _sent(llm)


async def test_server_owned_call_identifiers_are_stripped_from_tool_schemas():
    tool = {
        "type": "function",
        "function": {
            "name": "book_slot",
            "description": "d",
            "parameters": {
                "type": "object",
                "properties": {"slot": {"type": "string"}, "call_sid": {"type": "string"}},
                "required": ["slot", "call_sid"],
            },
        },
    }
    llm = _stub_stream(_llm(api_tools={"tools_params": {"book_slot": {}}, "tools": [tool]}), text_stream("ok"))
    await _collect(llm, [{"role": "user", "content": "hi"}], tools=[tool])
    schema = _sent(llm)["tools"][0]["input_schema"]
    assert "call_sid" not in schema["properties"] and "call_sid" not in schema["required"]


async def test_custom_base_url_is_ssrf_guarded_once():
    llm = _llm(base_url="https://claude.example.com")
    llm.async_client.messages.create = AsyncMock(return_value=text_stream("ok"))
    with patch("bolna.llms.anthropic_llm.guard_llm_base_url", new=AsyncMock()) as guard:
        await _collect(llm, [{"role": "user", "content": "hi"}])
        await _collect(llm, [{"role": "user", "content": "hi again"}])
    assert guard.await_count == 1
    assert guard.await_args.args[0] == "https://claude.example.com"


# --------------------------------------------------------------------- streaming output


async def test_streaming_yields_buffered_text_and_end_of_stream():
    llm = _stub_stream(_llm(buffer_size=5), text_stream("Hello there friend."))
    chunks = await _collect(llm, [{"role": "user", "content": "hi"}])
    assert chunks[-1].end_of_stream is True
    # Buffered pieces are cut at a space and the space itself is dropped, as every provider does.
    assert "".join(c.data for c in chunks if isinstance(c.data, str)).replace(" ", "") == "Hellotherefriend."


async def test_usage_is_reported_on_the_final_chunk():
    llm = _stub_stream(
        _llm(), text_stream("Hi.", usage=_usage(input_tokens=42, output_tokens=7, cache_read_input_tokens=11))
    )
    chunks = await _collect(llm, [{"role": "user", "content": "hi"}])
    final = chunks[-1]
    assert final.input_tokens == 42
    assert final.output_tokens == 7
    assert final.cached_tokens == 11


async def test_first_chunk_latency_is_stamped():
    llm = _stub_stream(_llm(), text_stream("Hello."))
    chunks = await _collect(llm, [{"role": "user", "content": "hi"}], meta_info={"sequence_id": 4})
    latency = chunks[-1].latency
    assert latency.sequence_id == 4
    assert latency.first_token_latency_ms is not None
    assert latency.llm_host == "api.anthropic.com"


async def test_synthesize_false_yields_the_whole_answer():
    llm = _stub_stream(_llm(buffer_size=1000), text_stream("A whole sentence."))
    chunks = await _collect(llm, [{"role": "user", "content": "hi"}], synthesize=False)
    assert [c.data for c in chunks] == ["A whole sentence."]


async def test_finish_reason_is_recorded():
    llm = _stub_stream(_llm(), text_stream("Hi.", stop_reason="max_tokens"))
    meta = {}
    await _collect(llm, [{"role": "user", "content": "hi"}], meta_info=meta)
    assert meta["llm_finish_reason"] == "max_tokens"


async def test_thinking_deltas_surface_as_reasoning_content():
    llm = _stub_stream(_llm(), thinking_stream("All done.", "Let me think."))
    chunks = await _collect(llm, [{"role": "user", "content": "hi"}])
    assert chunks[-1].reasoning_content == "Let me think."
    assert chunks[-1].reasoning_tokens == 12


async def test_thinking_budget_pins_temperature_and_sets_budget():
    llm = _stub_stream(_llm(thinking_budget=4096, temperature=0.7, max_tokens=8192), text_stream("Hi."))
    await _collect(llm, [{"role": "user", "content": "hi"}])
    sent = _sent(llm)
    assert sent["thinking"] == {"type": "enabled", "budget_tokens": 4096}
    # Thinking pins temperature to 1; sending 0.7 beside it is a 400.
    assert "temperature" not in sent


async def test_thinking_budget_is_clamped_below_max_tokens():
    llm = _stub_stream(_llm(thinking_budget=9999, max_tokens=1000), text_stream("Hi."))
    await _collect(llm, [{"role": "user", "content": "hi"}])
    assert _sent(llm)["thinking"]["budget_tokens"] < 1000


async def test_interruption_hint_rides_one_request_then_clears():
    llm = _stub_stream(_llm(), text_stream("ok"))
    messages = [{"role": "system", "content": "Be nice."}, {"role": "user", "content": "hi"}]
    llm.set_interruption_hint("You were saying")
    await _collect(llm, messages)
    assert any("You were saying" in b["text"] for b in _sent(llm)["system"])

    llm.async_client.messages.create = AsyncMock(return_value=text_stream("ok"))
    await _collect(llm, messages)
    assert not any("interrupted" in b["text"] for b in _sent(llm)["system"])


# --------------------------------------------------------------------- tool calls


async def test_tool_call_becomes_a_function_call_chunk():
    llm = _stub_stream(
        _llm(api_tools={"tools_params": {"book_slot": {"url": "https://api/x", "method": "POST"}}, "tools": [TOOL]}),
        tool_stream('{"slot":"3pm"}'),
    )
    chunks = await _collect(
        llm, [{"role": "user", "content": "book 3pm"}], tools=[TOOL], meta_info={"request_id": "r", "sequence_id": 1}
    )
    fc = [c for c in chunks if c.is_function_call]
    assert len(fc) == 1
    payload = fc[0].data
    assert payload.called_fun == "book_slot"
    assert payload.arguments == {"slot": "3pm"}
    assert payload.tool_call_id == "toolu_1"
    assert payload.model_response[0]["function"]["arguments"] == '{"slot":"3pm"}'


async def test_tool_call_flushes_spoken_text_before_it():
    llm = _stub_stream(
        _llm(api_tools={"tools_params": {"book_slot": {"url": "https://x"}}, "tools": [TOOL]}),
        tool_stream('{"slot":"3pm"}', pre_text="Sure, let me book that."),
    )
    chunks = await _collect(
        llm, [{"role": "user", "content": "book"}], tools=[TOOL], meta_info={"request_id": "r", "sequence_id": 1}
    )
    # The spoken text arrives as its own chunk ahead of the function call.
    assert any(isinstance(c.data, str) and "book that" in c.data for c in chunks)
    assert chunks.index(next(c for c in chunks if c.is_function_call)) > chunks.index(
        next(c for c in chunks if isinstance(c.data, str) and "book that" in c.data)
    )


async def test_unconfigured_tool_call_is_dropped():
    llm = _stub_stream(_llm(api_tools={"tools_params": {}, "tools": [TOOL]}), tool_stream('{"slot":"3pm"}'))
    meta = {"request_id": "r", "sequence_id": 1}
    chunks = await _collect(llm, [{"role": "user", "content": "book"}], tools=[TOOL], meta_info=meta)
    assert not any(c.is_function_call for c in chunks)
    assert any(e["error_type"] == "unresolved_tool_call" for e in meta.get("_non_fatal_errors", []))


async def test_tool_call_missing_required_args_zeroes_resp():
    llm = _stub_stream(
        _llm(api_tools={"tools_params": {"book_slot": {"url": "https://x"}}, "tools": [TOOL]}),
        tool_stream('{"reason":"no slot"}'),
    )
    chunks = await _collect(
        llm, [{"role": "user", "content": "book"}], tools=[TOOL], meta_info={"request_id": "r", "sequence_id": 1}
    )
    fc = next(c for c in chunks if c.is_function_call)
    assert fc.data.resp is None


async def test_filler_pre_call_message_is_emitted_once_before_a_tool_call():
    api_tools = {
        "tools_params": {"book_slot": {"url": "https://x", "pre_call_message": "One moment please."}},
        "tools": [TOOL],
    }
    llm = _stub_stream(_llm(api_tools=api_tools), tool_stream('{"slot":"3pm"}'))
    chunks = await _collect(
        llm, [{"role": "user", "content": "book"}], tools=[TOOL], meta_info={"request_id": "r", "sequence_id": 1}
    )
    fillers = [c for c in chunks if c.function_name == "book_slot" and not c.is_function_call]
    assert len(fillers) == 1
    assert fillers[0].data == "One moment please."


async def test_no_filler_when_the_agent_already_spoke():
    api_tools = {
        "tools_params": {"book_slot": {"url": "https://x", "pre_call_message": "One moment please."}},
        "tools": [TOOL],
    }
    llm = _stub_stream(_llm(api_tools=api_tools), tool_stream('{"slot":"3pm"}', pre_text="Booking now."))
    chunks = await _collect(
        llm, [{"role": "user", "content": "book"}], tools=[TOOL], meta_info={"request_id": "r", "sequence_id": 1}
    )
    assert not any(c.function_name == "book_slot" and not c.is_function_call for c in chunks)


async def test_usage_lands_on_the_function_call_chunk():
    llm = _stub_stream(
        _llm(api_tools={"tools_params": {"book_slot": {"url": "https://x"}}, "tools": [TOOL]}),
        tool_stream('{"slot":"3pm"}', usage=_usage(input_tokens=21, output_tokens=8)),
    )
    chunks = await _collect(
        llm, [{"role": "user", "content": "book"}], tools=[TOOL], meta_info={"request_id": "r", "sequence_id": 1}
    )
    fc = next(c for c in chunks if c.is_function_call)
    assert fc.input_tokens == 21 and fc.output_tokens == 8


# --------------------------------------------------------------------- one-shot generate


async def test_generate_returns_text_and_metadata():
    llm = _llm()
    llm.async_client.messages.create = AsyncMock(
        return_value=SimpleNamespace(
            content=[SimpleNamespace(type="text", text="Hello.")],
            usage=_usage(input_tokens=9, output_tokens=2),
        )
    )
    text, metadata = await llm.generate([{"role": "user", "content": "hi"}], ret_metadata=True)
    assert text == "Hello."
    assert metadata["input_tokens"] == 9
    assert metadata["output_tokens"] == 2
    assert metadata["llm_host"] == "api.anthropic.com"


async def test_generate_is_deterministic_and_does_not_stream():
    llm = _llm(temperature=0.9)
    llm.async_client.messages.create = AsyncMock(
        return_value=SimpleNamespace(content=[SimpleNamespace(type="text", text="x")], usage=_usage())
    )
    await llm.generate([{"role": "user", "content": "hi"}])
    sent = _sent(llm)
    if llm._supports_temperature:
        assert sent["temperature"] == 0.0
    else:
        assert "temperature" not in sent
    assert "stream" not in sent or sent["stream"] is False


def test_temperature_is_forwarded_when_the_installed_sdk_accepts_it():
    llm = _llm(temperature=0.4)
    llm._supports_temperature = True
    params = llm._build_params([{"role": "user", "content": "hi"}], [], False, None, None)
    assert params["temperature"] == 0.4


# --------------------------------------------------------------------- routing


async def test_route_forces_any_and_returns_the_decision():
    llm = _llm()
    llm.async_client.messages.create = AsyncMock(
        return_value=SimpleNamespace(
            content=[
                SimpleNamespace(
                    type="tool_use", name="to_sales", input={"reasoning": "wants pricing", "confidence": 0.9}
                )
            ],
            usage=_usage(input_tokens=30, output_tokens=6),
        )
    )
    result = await llm.route(
        [{"role": "system", "content": "route"}, {"role": "user", "content": "pricing?"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "to_sales",
                    "description": "d",
                    "parameters": {"type": "object", "properties": {"reasoning": {"type": "string"}}},
                },
            }
        ],
    )
    assert _sent(llm)["tool_choice"] == {"type": "any"}
    assert result["function_name"] == "to_sales"
    assert result["arguments"]["confidence"] == 0.9
    assert result["usage"]["input_tokens"] == 30
    assert result["overflowed"] is False


async def test_route_without_a_tool_call_returns_none():
    llm = _llm()
    llm.async_client.messages.create = AsyncMock(
        return_value=SimpleNamespace(content=[SimpleNamespace(type="text", text="no")], usage=_usage())
    )
    assert (
        await llm.route(
            [{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        )
        is None
    )


# --------------------------------------------------------------------- error paths


@pytest.mark.parametrize(
    "error_name",
    ["AuthenticationError", "PermissionDeniedError", "RateLimitError", "APIConnectionError"],
)
async def test_sdk_errors_propagate_out_of_generate_stream(error_name):
    import anthropic

    error_cls = getattr(anthropic, error_name)
    if issubclass(error_cls, anthropic.APIStatusError):
        error = error_cls.__new__(error_cls)
        Exception.__init__(error, "boom")
    else:
        error = error_cls(request=None)

    llm = _llm()
    llm.async_client.messages.create = AsyncMock(side_effect=error)
    with pytest.raises(error_cls):
        await _collect(llm, [{"role": "user", "content": "hi"}])


async def test_empty_messages_raises():
    llm = _llm()
    with pytest.raises(ValueError):
        await _collect(llm, [])


def test_first_chunk_predicate_ignores_preamble_events():
    assert anthropic_event_has_output(_evt("message_start")) is False
    assert anthropic_event_has_output(_evt("content_block_start")) is False
    assert anthropic_event_has_output(_evt("content_block_delta")) is True


# --------------------------------------------------------------------- pipeline wiring


async def test_task_manager_folds_thinking_budget_into_the_llm_config(monkeypatch):
    # _build_llm_config drives a real TaskManager, so this covers the whole config-assembly path.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    from tests.test_llm_verbosity_passthrough import _build_llm_config

    built = _build_llm_config(
        {
            "model": "claude-3-5-sonnet-20241022",
            "max_tokens": 150,
            "provider": "anthropic",
            "temperature": 0.2,
            "thinking_budget": 2048,
        }
    )
    assert built["provider"] == "anthropic"
    assert built["model"] == "claude-3-5-sonnet-20241022"
    assert built["thinking_budget"] == 2048


def test_setup_llm_builds_the_anthropic_provider_from_a_config():
    # The exact call __setup_llm makes: the registry class on the resolved config and call kwargs.
    llm = SUPPORTED_LLM_PROVIDERS["anthropic"](
        provider="anthropic",
        model="claude-3-5-sonnet-20241022",
        max_tokens=150,
        thinking_budget=1024,
        language="en",
        llm_key="k",
    )
    assert isinstance(llm, AnthropicLLM)
    assert llm.thinking_budget == 1024
    assert llm.model == "claude-3-5-sonnet-20241022"


def test_default_language_code_is_used_when_none_given():
    assert AnthropicLLM(llm_key="k").language == DEFAULT_LANGUAGE_CODE


def test_reasoning_effort_enum_is_unrelated_to_thinking_budget():
    # Guard against a future refactor aliasing the two: anthropic has its own thinking knob.
    assert ReasoningEffort.HIGH.value == "high"
