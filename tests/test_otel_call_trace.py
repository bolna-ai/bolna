"""A finished call becomes one OpenTelemetry trace, built only from timestamps already recorded.

Export is off unless an OTLP endpoint is configured, only conversation tasks produce a trace, malformed
latency records are skipped, no transcript, reply, agent name, telephony ID or free-form label is ever
exported, the work happens off the caller's thread (and survives a fork), and a failure never reaches the call.
"""

import copy
import os
import subprocess
import sys
import textwrap
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402
from opentelemetry.sdk.trace.sampling import ALWAYS_ON, Decision, Sampler, SamplingResult  # noqa: E402

from bolna.helpers import otel_tracing  # noqa: E402

CALL_START_MS = 1_765_500_000_000.0
CALL_END_MS = 12_500.0  # when the conversation ended, relative to the call start
MS = 1_000_000  # nanoseconds per millisecond
CARD = "4111 1111 1111 1111"
RUN_ID = "3f2c1d7e-8a4b-4c5d-9e6f-0a1b2c3d4e5f"

TASK_CONFIG = {
    "task_type": "conversation",
    "tools_config": {
        "transcriber": {"provider": "deepgram", "model": "nova-3"},
        "synthesizer": {"provider": "elevenlabs", "provider_config": {"model": "eleven_flash_v2_5"}},
        "llm_agent": {"llm_config": {"provider": "openai", "model": "gpt-4.1-mini"}},
    },
}

# The enriched turn records TaskManager keeps in progression_data (latency_dict gets a stripped copy).
LLM_TURNS = [
    {
        "sequence_id": 1,
        "turn_id": 1,
        "asr_turn_id": 1,
        "llm_start_ms": 2100.0,
        "first_token_latency_ms": 310.0,
        "total_stream_duration_ms": 900.0,
        "model": "gpt-4.1-mini",
        "input_tokens": 1200,
        "output_tokens": 40,
        "cached_tokens": 1024,
        "reasoning_tokens": None,
        "service_tier": "default",
        "response_text": f"Sure, I have noted {CARD}.",
    },
    {
        "sequence_id": 2,
        "turn_id": 2,
        "llm_start_ms": 7000.0,
        "first_token_latency_ms": 280.0,
        "total_stream_duration_ms": None,
        "model": "gpt-4.1-mini",
        "input_tokens": 1300,
        "output_tokens": 25,
        "reasoning_tokens": 12,
    },
]
ASR_TURNS = [
    {
        "turn_id": 1,
        "asr_start_ms": 1000.0,
        "asr_finalized_ms": 2050.0,
        "was_interrupted": False,
        "final_transcript": f"my card number is {CARD}",
    },
]
TTS_TURNS = [
    {
        "sequence_id": 1,
        "turn_id": 1,
        "tts_start_ms": 2450.0,
        "first_result_latency_ms": 150,
        "total_stream_duration_ms": 11_000,  # runs past the end of the conversation
        "characters": 42,
        "message_category": "llm_response",
        "text": f"Sure, I have noted {CARD}.",
    },
]
USER_BOT_TURNS = [
    {
        "sequence_id": 1,
        "turn_id": 1,
        "user_start_ms": 1000.0,
        "agent_start_ms": 2600.0,
        "latency_ms": 550.0,
        "agent_end_ms": 5200.0,
    },
    # The caller spoke at the end and the agent never replied.
    {"turn_id": 3, "user_start_ms": 11_000.0, "user_end_ms": 11_800.0, "agent_start_ms": None, "latency_ms": None},
]


def _strip(turns, *fields):
    return [{k: v for k, v in t.items() if k not in fields} for t in turns]


def _call_output(**overrides):
    output = {
        "run_id": RUN_ID,
        "call_sid": "CA123",
        "stream_sid": "MZ456",
        "conversation_time": 12.0,
        "ended_by_assistant": True,
        "user_spoke": True,
        "transcriber_duration": 11.5,
        "synthesizer_characters": 180,
        "messages": [{"role": "user", "content": f"my card number is {CARD}"}],
        # What latency_dict looks like after TaskManager strips it: no start times.
        "latency_dict": {
            "llm_latencies": {
                "turn_latencies": _strip(LLM_TURNS, "turn_id", "llm_start_ms", "response_text", "asr_turn_id", "model")
            },
            "transcriber_latencies": {"turn_latencies": _strip(ASR_TURNS, "asr_start_ms", "asr_finalized_ms")},
            "synthesizer_latencies": {"turn_latencies": _strip(TTS_TURNS, "tts_start_ms", "message_category")},
            "user_bot_latencies": _strip(USER_BOT_TURNS[:1], "agent_end_ms"),
        },
        "progression_data": {
            "call_start_epoch_ms": CALL_START_MS,
            "call_end_ms": CALL_END_MS,
            "messages": [{"role": "user", "content": f"my card number is {CARD}"}],
            "hangup_detail": "llm_prompted_hangup",
            "fallback_events": [],
            "llm_latencies": {"connection_latency_ms": None, "turn_latencies": copy.deepcopy(LLM_TURNS)},
            "transcriber_latencies": {"connection_latency_ms": 120.0, "turn_latencies": copy.deepcopy(ASR_TURNS)},
            "synthesizer_latencies": {"connection_latency_ms": 90.0, "turn_latencies": copy.deepcopy(TTS_TURNS)},
            "user_bot_latencies": copy.deepcopy(USER_BOT_TURNS),
        },
    }
    output.update(overrides)
    return output


def _drain(timeout=5.0):
    """Wait, bounded, until the worker has handled everything queued."""
    deadline = time.monotonic() + timeout
    while otel_tracing._queue.unfinished_tasks:
        assert time.monotonic() < deadline, "export queue did not drain"
        time.sleep(0.005)


def _export(task_output, task_config=TASK_CONFIG):
    otel_tracing.export_call_trace(task_output, task_config)
    _drain()


def _provider(memory, sampler=ALWAYS_ON):
    provider = TracerProvider(sampler=sampler)  # an OTEL_TRACES_SAMPLER in the env must not drop spans
    provider.add_span_processor(SimpleSpanProcessor(memory))
    return provider


@pytest.fixture
def exporter(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    memory = InMemorySpanExporter()
    tracer = _provider(memory).get_tracer("test")
    monkeypatch.setattr(otel_tracing, "_get_tracer", lambda: tracer)
    return memory


def _by_name(spans):
    return {span.name: span for span in spans}


def _offsets(span):
    start = round(CALL_START_MS * 1000) * 1000
    return (span.start_time - start) / MS, (span.end_time - start) / MS


def test_off_without_an_endpoint(monkeypatch):
    for var in otel_tracing._ENDPOINT_VARS:
        monkeypatch.delenv(var, raising=False)
    with patch.object(otel_tracing, "_ensure_worker") as worker:
        otel_tracing.export_call_trace(_call_output(), TASK_CONFIG)
    worker.assert_not_called()


def test_off_when_the_sdk_is_disabled(monkeypatch, exporter):
    monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
    _export(_call_output())
    assert exporter.get_finished_spans() == ()


def test_call_becomes_one_trace_under_a_call_span(exporter):
    _export(_call_output())

    spans = exporter.get_finished_spans()
    assert sorted(span.name for span in spans) == sorted(
        ["bolna.call", "bolna.turn", "bolna.turn", "bolna.asr", "chat gpt-4.1-mini", "chat gpt-4.1-mini", "bolna.tts"]
    )
    root = _by_name(spans)["bolna.call"]
    assert root.parent is None
    for span in spans:
        assert span.context.trace_id == root.context.trace_id
        if span is not root:
            assert span.parent.span_id == root.context.span_id

    assert root.attributes["bolna.run_id"] == RUN_ID
    assert root.attributes["bolna.hangup_detail"] == "llm_prompted_hangup"
    assert root.attributes["bolna.transcriber.provider"] == "deepgram"
    assert root.attributes["bolna.synthesizer.model"] == "eleven_flash_v2_5"
    assert root.attributes["bolna.llm.fallback"] is False
    assert root.attributes["bolna.llm.input_tokens"] == 2500
    assert root.attributes["bolna.llm.output_tokens"] == 65
    # Usage lives on the chat spans only, so backends that sum gen_ai.usage.* count each token once.
    assert not any(key.startswith("gen_ai.") for key in root.attributes)
    assert root.attributes["bolna.llm.turn_count"] == 2


def test_the_call_span_starts_its_own_trace_even_inside_a_host_span(exporter):
    tracer = otel_tracing._get_tracer()
    snapshot = otel_tracing._snapshot(_call_output(), TASK_CONFIG)
    with tracer.start_as_current_span("host request"):
        otel_tracing._emit(tracer, snapshot)
    named = _by_name(exporter.get_finished_spans())
    assert named["bolna.call"].parent is None
    assert named["bolna.call"].context.trace_id != named["host request"].context.trace_id


def test_spans_sit_on_the_calls_own_timeline(exporter):
    _export(_call_output())
    spans = exporter.get_finished_spans()

    assert _offsets(_by_name(spans)["bolna.asr"]) == (1000, 2050)
    assert _offsets(_by_name(spans)["bolna.tts"]) == (2450, 13_450)

    answered, unanswered = sorted((s for s in spans if s.name == "bolna.turn"), key=lambda s: s.start_time)
    assert _offsets(answered) == (1000, 5200)
    assert answered.attributes["bolna.turn.answered"] is True
    assert answered.attributes["bolna.response_latency_ms"] == 550.0
    # The caller spoke and got no reply: the turn spans their speech.
    assert _offsets(unanswered) == (11_000, 11_800)
    assert unanswered.attributes["bolna.turn.answered"] is False
    assert "bolna.response_latency_ms" not in unanswered.attributes

    first, second = sorted((s for s in spans if s.name.startswith("chat")), key=lambda s: s.start_time)
    assert _offsets(first) == (2100, 3000)
    # No stream duration recorded: the span runs to the first token.
    assert _offsets(second) == (7000, 7280)


def test_a_playback_end_before_playback_start_is_ignored(exporter):
    output = _call_output()
    output["progression_data"]["user_bot_latencies"] = [
        {"user_start_ms": 100.0, "agent_start_ms": 700.0, "agent_end_ms": 600.0, "latency_ms": 300.0}
    ]
    _export(output)
    assert _offsets(_by_name(exporter.get_finished_spans())["bolna.turn"]) == (100, 700)


def test_the_call_span_ends_with_the_conversation_or_its_last_child(exporter):
    _export(_call_output())
    named = _by_name(exporter.get_finished_spans())
    # The TTS span outlasts the conversation: the call span covers it.
    assert _offsets(named["bolna.call"]) == (0, 13_450)
    assert named["bolna.call"].attributes["bolna.conversation_time_s"] == 12.0

    exporter.clear()
    output = _call_output()
    output["progression_data"]["call_end_ms"] = 20_000.0
    _export(output)
    assert _offsets(_by_name(exporter.get_finished_spans())["bolna.call"]) == (0, 20_000)

    exporter.clear()
    output = _call_output()
    del output["progression_data"]["call_end_ms"]  # output from before call_end_ms existed
    _export(output)
    assert _offsets(_by_name(exporter.get_finished_spans())["bolna.call"]) == (0, 13_450)


def test_task_manager_records_the_call_end_before_upload_and_cleanup():
    source = open(os.path.join(os.path.dirname(__file__), "..", "bolna", "agent_manager", "task_manager.py")).read()
    stamped = source.index("call_ended_at = time.time()")
    used = [source.index('"conversation_time": call_ended_at - self.start_time'), source.index('"call_end_ms": round(')]
    # The recording upload and the task cleanup come after the stamp, so they don't lengthen the call span.
    later = [
        source.index("await save_audio_file_to_s3(", stamped),
        source.index("await asyncio.gather(*tasks_to_cancel)"),
    ]
    assert stamped < min(used) and max(used) < min(later)
    assert source.count("call_ended_at = time.time()") == 1


def test_speech_to_speech_turns_count_in_the_totals_without_spans(exporter):
    output = _call_output()
    output["progression_data"]["llm_latencies"]["turn_latencies"] = [
        {"model": "gpt-realtime", "first_token_latency_ms": 400.0, "input_tokens": 234, "output_tokens": 19}
    ]
    _export(output)
    spans = exporter.get_finished_spans()
    assert not [s for s in spans if "gen_ai.request.model" in s.attributes]
    root = _by_name(spans)["bolna.call"]
    assert (root.attributes["bolna.llm.input_tokens"], root.attributes["bolna.llm.output_tokens"]) == (234, 19)
    assert root.attributes["bolna.llm.turn_count"] == 1


def test_llm_spans_follow_the_genai_conventions(exporter):
    _export(_call_output())
    first, second = sorted(
        (s for s in exporter.get_finished_spans() if s.name.startswith("chat")), key=lambda s: s.start_time
    )
    assert first.kind.name == "CLIENT"
    assert first.attributes["gen_ai.operation.name"] == "chat"
    assert first.attributes["gen_ai.provider.name"] == "openai"
    assert first.attributes["gen_ai.request.model"] == "gpt-4.1-mini"
    assert first.attributes["gen_ai.usage.input_tokens"] == 1200
    assert first.attributes["gen_ai.usage.output_tokens"] == 40
    assert first.attributes["gen_ai.usage.cache_read.input_tokens"] == 1024
    assert "gen_ai.usage.reasoning.output_tokens" not in first.attributes  # None is left out
    assert not any("service_tier" in key for key in first.attributes)
    assert second.attributes["gen_ai.usage.reasoning.output_tokens"] == 12
    assert isinstance(second.attributes["gen_ai.usage.input_tokens"], int)


@pytest.mark.parametrize(
    "provider, expected_provider, operation",
    [
        ("azure-openai", "azure.ai.openai", "chat"),
        ("bedrock", "aws.bedrock", "chat"),
        ("gemini", "gcp.gemini", "generate_content"),
        ("someone-new", "someone-new", "chat"),
    ],
)
def test_genai_provider_names(exporter, provider, expected_provider, operation):
    config = copy.deepcopy(TASK_CONFIG)
    config["tools_config"]["llm_agent"]["llm_config"] = {"provider": provider, "model": "gpt-4.1-mini"}
    _export(_call_output(), config)
    llm = next(s for s in exporter.get_finished_spans() if s.attributes.get("gen_ai.request.model"))
    assert llm.attributes["gen_ai.provider.name"] == expected_provider
    assert llm.attributes["gen_ai.operation.name"] == operation
    assert llm.name == f"{operation} gpt-4.1-mini"


def _llm_spans(exporter):
    spans = [s for s in exporter.get_finished_spans() if "gen_ai.request.model" in s.attributes]
    return sorted(spans, key=lambda s: s.start_time)


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_turns_from_an_llm_fallback_on_claim_no_provider(exporter, provider):
    config = copy.deepcopy(TASK_CONFIG)
    config["tools_config"]["llm_agent"]["llm_config"]["provider"] = provider
    output = _call_output()
    output["progression_data"]["fallback_events"] = [
        {"component": "transcriber", "ts_ms": 500.0},
        {
            "component": "llm",
            "ts_ms": 7100.0,
            "sequence_id": 2,
            "from": {"provider": provider},
            "to": {"provider": "azure-openai"},
        },
    ]
    _export(output, config)
    before, after = _llm_spans(exporter)
    # The turn before the fallback was served by the configured provider; the one after may not have been.
    assert before.attributes["gen_ai.provider.name"] == otel_tracing._GENAI_PROVIDERS[provider]
    assert before.kind.name == "CLIENT"
    assert after.name == "bolna.llm" and after.kind.name == "INTERNAL"
    assert "gen_ai.provider.name" not in after.attributes and "gen_ai.operation.name" not in after.attributes
    assert after.attributes["gen_ai.usage.input_tokens"] == 1300
    assert _by_name(exporter.get_finished_spans())["bolna.call"].attributes["bolna.llm.fallback"] is True


def test_the_turn_that_fell_back_claims_no_provider_though_it_started_before(exporter):
    output = _call_output()
    # The turn's start predates the fallback event; the fallback provider served it.
    output["progression_data"]["fallback_events"] = [{"component": "llm", "ts_ms": 2500.0, "sequence_id": 1}]
    _export(output)
    assert [s.name for s in _llm_spans(exporter)] == ["bolna.llm", "bolna.llm"]


@pytest.mark.parametrize("event", [{"ts_ms": None, "sequence_id": 2}, {"ts_ms": 7100.0}])
def test_a_fallback_without_a_time_or_sequence_uncredits_every_turn(exporter, event):
    output = _call_output()
    output["progression_data"]["fallback_events"] = [{"component": "llm", **event}]
    _export(output)
    assert [s.name for s in _llm_spans(exporter)] == ["bolna.llm", "bolna.llm"]


def test_a_graph_whose_nodes_pick_their_own_llm_claims_no_provider_or_model(exporter):
    config = copy.deepcopy(TASK_CONFIG)
    config["tools_config"]["llm_agent"]["llm_config"]["nodes"] = [
        {"id": "greet", "llm_config": {}},
        {"id": "collect", "llm_config": {"provider": "gemini", "model": "gemini-2.5-flash", "temperature": None}},
    ]
    _export(_call_output(), config)
    spans = [span for span in exporter.get_finished_spans() if span.name == "bolna.llm"]
    assert len(spans) == 2
    assert all("gen_ai.provider.name" not in span.attributes for span in spans)
    assert all("gen_ai.request.model" not in span.attributes for span in spans)
    assert sum(span.attributes["gen_ai.usage.input_tokens"] for span in spans) == 2500

    exporter.clear()
    config["tools_config"]["llm_agent"]["llm_config"]["nodes"][1]["llm_config"] = {"temperature": 0.2}
    _export(_call_output(), config)
    assert [s.name for s in _llm_spans(exporter)] == ["chat gpt-4.1-mini", "chat gpt-4.1-mini"]


def test_a_typed_graph_node_override_claims_no_provider(exporter):
    from bolna.models import GraphNodeLlmOverride

    config = copy.deepcopy(TASK_CONFIG)
    config["tools_config"]["llm_agent"]["llm_config"]["nodes"] = [
        {"id": "collect", "llm_config": GraphNodeLlmOverride(provider="google", model="gemini-2.5-flash")}
    ]
    _export(_call_output(), config)
    spans = [span for span in exporter.get_finished_spans() if span.name == "bolna.llm"]
    assert len(spans) == 2
    assert all("gen_ai.request.model" not in span.attributes for span in spans)

    exporter.clear()
    config["tools_config"]["llm_agent"]["llm_config"]["nodes"][0]["llm_config"] = GraphNodeLlmOverride()
    _export(_call_output(), config)
    assert [s.name for s in _llm_spans(exporter)] == ["chat gpt-4.1-mini", "chat gpt-4.1-mini"]


def test_no_text_names_ids_or_free_form_labels_are_exported(exporter):
    output = _call_output(agent_name="Asha's loan desk", run_id="caller@example.org")
    progression = output["progression_data"]
    progression["hangup_detail"] = {"reason": CARD}
    progression["llm_latencies"]["turn_latencies"][0]["model"] = "customers/jane@example.org/voice-model"
    progression["llm_latencies"]["turn_latencies"][1]["model"] = "my model for Jane Doe"
    progression["synthesizer_latencies"]["turn_latencies"][0]["message_category"] = "note to jane@example.org"
    config = copy.deepcopy(TASK_CONFIG)
    config["tools_config"]["transcriber"]["model"] = "jane@example.org"
    _export(output, config)

    spans = exporter.get_finished_spans()
    for span in spans:
        assert "@" not in span.name and "Jane" not in span.name
        for key, value in span.attributes.items():
            assert isinstance(value, (str, bool, int, float))
            for secret in ("4111", "@", "Jane", "CA123", "MZ456", "Asha"):
                assert secret not in str(value)
            assert "call_sid" not in key and "stream_sid" not in key and "agent_name" not in key
    root = _by_name(spans)["bolna.call"]
    assert "bolna.run_id" not in root.attributes
    assert "bolna.hangup_detail" not in root.attributes
    assert [s.name for s in spans if "gen_ai.usage.input_tokens" in s.attributes] == ["chat", "chat"]


def test_the_caller_only_queues_validated_values(exporter):
    output = _call_output()
    with patch.object(otel_tracing, "_ensure_worker"), patch.object(otel_tracing._queue, "put_nowait") as put:
        otel_tracing.export_call_trace(output, TASK_CONFIG)
    snapshot = put.call_args.args[0]
    output["progression_data"]["llm_latencies"]["turn_latencies"][0]["llm_start_ms"] = 99_999.0
    assert snapshot["llm"][0]["llm_start_ms"] == 2100.0
    assert set(snapshot["llm"][0]) == set(otel_tracing._LLM_FIELDS)
    assert set(snapshot["asr"][0]) == set(otel_tracing._ASR_FIELDS)
    assert set(snapshot["tts"][0]) == set(otel_tracing._TTS_FIELDS)
    assert exporter.get_finished_spans() == ()


def test_a_full_queue_drops_the_trace_with_a_warning(exporter):
    with (
        patch.object(otel_tracing, "_ensure_worker"),
        patch.object(otel_tracing._queue, "put_nowait", side_effect=otel_tracing.queue.Full),
        patch.object(otel_tracing.logger, "warning") as warning,
    ):
        otel_tracing.export_call_trace(_call_output(), TASK_CONFIG)
    assert "full" in warning.call_args.args[0]


def test_tasks_without_a_call_timeline_export_nothing(exporter):
    # What extraction, summarization and webhook tasks return, plus outputs missing the timeline.
    _export({"extracted_data": {"name": "Asha"}, "task_type": "extraction", "latency_dict": {"llm_latencies": {}}})
    _export({"summary": "Asha agreed to pay", "task_type": "summarization", "latency_dict": {"llm_latencies": {}}})
    _export({"status": "success"})
    _export(_call_output(progression_data={}))
    _export(_call_output(progression_data={"call_start_epoch_ms": "yesterday"}))
    _export(None)
    assert exporter.get_finished_spans() == ()


def test_malformed_latency_records_are_skipped(exporter):
    output = _call_output()
    progression = output["progression_data"]
    progression["llm_latencies"]["turn_latencies"] += [None, "garbage", {"llm_start_ms": "soon"}, {"model": "x"}]
    progression["transcriber_latencies"] = {"turn_latencies": [{"asr_start_ms": 3000.0, "asr_finalized_ms": 10.0}]}
    progression["synthesizer_latencies"] = None
    progression["user_bot_latencies"] = [{"sequence_id": 9, "user_start_ms": None, "agent_start_ms": 1.0}, 7]
    progression["fallback_events"] = "not a list"

    _export(output, task_config={"tools_config": "not a dict"})

    names = [span.name for span in exporter.get_finished_spans()]
    assert names.count("bolna.llm") == 2  # no configured provider: no GenAI operation claimed
    assert "bolna.tts" not in names and "bolna.turn" not in names
    asr = _by_name(exporter.get_finished_spans())["bolna.asr"]
    assert asr.end_time == asr.start_time  # a finalize before its start becomes a zero-length marker


def test_attributes_are_visible_to_a_host_sampler(monkeypatch):
    class KeepHangups(Sampler):
        def should_sample(self, parent_context, trace_id, name, kind=None, attributes=None, links=None):
            keep = name != "bolna.call" or "bolna.hangup_detail" in (attributes or {})
            return SamplingResult(Decision.RECORD_AND_SAMPLE if keep else Decision.DROP, attributes)

        def get_description(self):
            return "KeepHangups"

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
    memory = InMemorySpanExporter()
    tracer = _provider(memory, sampler=KeepHangups()).get_tracer("test")
    monkeypatch.setattr(otel_tracing, "_get_tracer", lambda: tracer)
    _export(_call_output())
    assert "bolna.call" in [s.name for s in memory.get_finished_spans()]


def test_an_export_failure_never_reaches_the_call(exporter):
    with patch.object(otel_tracing, "_emit", side_effect=RuntimeError("collector exploded")):
        _export(_call_output())
    with patch.object(otel_tracing, "_snapshot", side_effect=RuntimeError("odd output")):
        otel_tracing.export_call_trace(_call_output(), TASK_CONFIG)


def _batch_threads():
    return sum(1 for t in threading.enumerate() if "BatchSpanProcessor" in t.name or "OtelBatch" in t.name)


@pytest.mark.parametrize(
    "variable, value",
    [
        ("OTEL_BSP_MAX_QUEUE_SIZE", "0"),  # the batch processor rejects it before starting its thread
        ("OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT", "oops"),  # the provider rejects it
    ],
)
def test_an_invalid_otel_setting_is_logged_not_raised_and_leaks_no_thread(monkeypatch, variable, value):
    from opentelemetry import trace

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
    monkeypatch.setenv(variable, value)
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    monkeypatch.setattr(otel_tracing, "_private_provider", None)
    before = _batch_threads()
    with (
        patch("opentelemetry.trace.get_tracer_provider", return_value=trace.ProxyTracerProvider()),
        patch.object(otel_tracing.logger, "error") as error,
    ):
        for _ in range(3):
            _export(_call_output())
    assert error.call_count == 3 and "failed" in error.call_args.args[0]
    assert otel_tracing._private_provider is None
    assert _batch_threads() == before


def test_a_missing_sdk_is_a_warning_not_an_error(monkeypatch):
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://collector:4318")
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    with (
        patch.object(otel_tracing, "_get_tracer", side_effect=ImportError("no opentelemetry")),
        patch.object(otel_tracing.logger, "warning") as warning,
    ):
        _export(_call_output())
    assert "bolna[otel]" in warning.call_args.args[0]


def test_a_host_tracer_provider_is_used_even_when_installed_later():
    from opentelemetry import trace

    private = MagicMock()
    host = MagicMock()
    with patch.object(otel_tracing, "_get_private_provider", return_value=private):
        with patch("opentelemetry.trace.get_tracer_provider", return_value=trace.ProxyTracerProvider()):
            assert otel_tracing._get_tracer() is private.get_tracer.return_value
        with patch("opentelemetry.trace.get_tracer_provider", return_value=host):
            assert otel_tracing._get_tracer() is host.get_tracer.return_value
    host.get_tracer.assert_called_once_with("bolna")


def test_service_name_defaults_to_bolna_but_the_environment_wins(monkeypatch):
    from opentelemetry.sdk.resources import Resource

    monkeypatch.delenv("OTEL_SERVICE_NAME", raising=False)
    monkeypatch.delenv("OTEL_RESOURCE_ATTRIBUTES", raising=False)
    assert otel_tracing._resource(Resource).attributes["service.name"] == "bolna"

    monkeypatch.setenv("OTEL_SERVICE_NAME", "voice-prod")
    assert otel_tracing._resource(Resource).attributes["service.name"] == "voice-prod"

    monkeypatch.setenv("OTEL_SERVICE_NAME", "unknown_service_canary")  # deliberate, even if it looks unset
    assert otel_tracing._resource(Resource).attributes["service.name"] == "unknown_service_canary"

    monkeypatch.delenv("OTEL_SERVICE_NAME")
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "service.name=voice-staging,deployment.environment=staging")
    resource = otel_tracing._resource(Resource)
    assert resource.attributes["service.name"] == "voice-staging"
    assert resource.attributes["deployment.environment"] == "staging"

    # A malformed entry the SDK drops is not an override.
    monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "service.name,region=local")
    assert otel_tracing._resource(Resource).attributes["service.name"] == "bolna"


def test_macos_session_honors_environment_proxy_bypass_and_ca_bundle(monkeypatch):
    import requests

    for key in os.environ.copy():
        if key.lower().endswith("_proxy"):
            monkeypatch.delenv(key)
    proxy = "http://proxy.example:8080"
    monkeypatch.setenv("HTTPS_PROXY", proxy)
    monkeypatch.setenv("NO_PROXY", "collector.internal,10.0.0.0/8")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/example/company-ca.pem")
    monkeypatch.setenv("CURL_CA_BUNDLE", "/example/curl-ca.pem")

    with (
        patch("urllib.request.proxy_bypass", side_effect=AssertionError("system proxy lookup")),
        patch("requests.utils.proxy_bypass", side_effect=AssertionError("system proxy lookup")),
        otel_tracing._macos_session() as session,
    ):
        direct = "https://collector.internal/v1/traces"
        remote = "https://collector.example/v1/traces"
        settings = session.merge_environment_settings(direct, {}, None, True, None)
        assert not settings["proxies"]
        assert settings["verify"] == "/example/company-ca.pem"
        network = session.merge_environment_settings("https://10.1.2.3/v1/traces", {}, None, True, None)
        assert not network["proxies"]
        proxied = session.merge_environment_settings(remote, {}, None, "/otel-ca.pem", None)
        assert proxied["proxies"]["https"] == proxy
        assert proxied["verify"] == "/otel-ca.pem"
        redirected = requests.Request("POST", direct).prepare()
        assert not session.rebuild_proxies(redirected, proxied["proxies"])

        monkeypatch.delenv("REQUESTS_CA_BUNDLE")
        assert session.merge_environment_settings(direct, {}, None, True, None)["verify"] == "/example/curl-ca.pem"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.parametrize("preload", [True, False], ids=["preloaded-parent", "child-import"])
def test_a_forked_child_exports_with_fresh_state_over_the_built_in_provider(preload):
    script = textwrap.dedent(
        """
        import http.server, os, signal, sys, threading
        sys.path.insert(0, sys.argv[1])
        preload = sys.argv[2] == "True"

        received = []

        class Collector(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                received.append(self.path)
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Collector)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        os.environ["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] = f"http://127.0.0.1:{server.server_port}/v1/traces"

        parent_provider = None
        release = threading.Event()
        if preload:
            from bolna.helpers import otel_tracing
            import test_otel_call_trace as t

            otel_tracing.export_call_trace(t._call_output(), t.TASK_CONFIG)
            t._drain()
            parent_provider = otel_tracing._private_provider
            assert parent_provider.force_flush(10) and received, "parent export did not arrive"

            held = threading.Event()

            def hold_queue_lock():
                with otel_tracing._queue.mutex:
                    held.set()
                    release.wait()

            threading.Thread(target=hold_queue_lock, daemon=True).start()
            assert held.wait(5), "parent thread did not take the queue lock"

        sent_by_parent = len(received)
        pid = os.fork()
        if pid == 0:
            signal.alarm(20)  # a deadlock fails the test instead of hanging it
            from bolna.helpers import otel_tracing
            import test_otel_call_trace as t

            otel_tracing.export_call_trace(t._call_output(), t.TASK_CONFIG)
            t._drain(15)
            child_provider = otel_tracing._private_provider
            ok = child_provider is not None and child_provider is not parent_provider
            os._exit(0 if ok and child_provider.force_flush(10) else 3)
        release.set()
        _, status = os.waitpid(pid, 0)
        code = os.waitstatus_to_exitcode(status)
        sys.exit(code or (0 if len(received) > sent_by_parent else 4))
        """
    )
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([root, os.path.join(root, "tests")]),
        "OTEL_SDK_DISABLED": "false",
        "OTEL_TRACES_SAMPLER": "always_on",
        "OTEL_BSP_SCHEDULE_DELAY": "50",
    }
    env.pop("OTEL_EXPORTER_OTLP_ENDPOINT", None)
    env = {key: value for key, value in env.items() if not key.lower().endswith("_proxy")}
    result = subprocess.run(
        [sys.executable, "-c", script, root, str(preload)], env=env, capture_output=True, text=True, timeout=90
    )
    assert result.returncode == 0, (result.returncode, result.stderr[-2000:])


async def test_assistant_manager_queues_each_task_and_only_the_call_is_traced(exporter):
    from bolna.agent_manager import assistant_manager

    outputs_by_task = [
        _call_output(),
        {"extracted_data": {"name": "Asha"}, "task_type": "extraction", "latency_dict": {"llm_latencies": {}}},
        {"summary": "Asha agreed to pay", "task_type": "summarization", "latency_dict": {"llm_latencies": {}}},
        {"status": "success"},
    ]
    tasks = [TASK_CONFIG] + [{"task_type": t, "tools_config": {}} for t in ("extraction", "summarization", "webhook")]
    managers = []
    for output in outputs_by_task:
        manager = MagicMock()
        manager.load_prompt = MagicMock(side_effect=lambda *a, **k: _done())
        manager.run = MagicMock(side_effect=lambda value=output: _value(value))
        managers.append(manager)

    with (
        patch.object(assistant_manager, "TaskManager", side_effect=managers),
        patch.object(assistant_manager, "export_call_trace", wraps=otel_tracing.export_call_trace) as export,
    ):
        assistant = assistant_manager.AssistantManager({"agent_name": "loan reminder", "tasks": tasks})
        outputs = [output async for _, output in assistant.run(local=True)]

    assert [c.kwargs["task_config"] for c in export.call_args_list] == tasks
    assert all(output["run_id"] == assistant.run_id for output in outputs)
    _drain()
    assert [s.name for s in exporter.get_finished_spans()].count("bolna.call") == 1


async def _done():
    return None


async def _value(value):
    return value
