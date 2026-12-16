"""Optional OpenTelemetry export of a finished call.

A call already records when each ASR, LLM and TTS turn started and how long it ran (``progression_data``).
After the call ends, this module turns those records into one OpenTelemetry trace, so any OTLP backend
(Jaeger, Grafana Tempo, Honeycomb, Datadog, ...) shows the call as a timeline:

    bolna.call
    ├── bolna.turn        caller starts speaking -> agent finishes replying, with the response latency
    ├── bolna.asr         one per transcriber turn
    ├── chat <model>      one per LLM generation (selected OpenTelemetry GenAI attributes: model, tokens)
    └── bolna.tts         one per synthesizer turn

Spans are emitted only where Bolna recorded usable timings. Start times are the call-relative offsets Bolna
records; a component span's end is its start plus the duration that component reported, so its edges are
approximate (an LLM span starts when Bolna began the turn, which can include routing before the provider
request).

``export_call_trace`` copies validated numbers and short labels into a bounded queue; a background thread sets up
OpenTelemetry and emits the spans, so nothing waits on the event loop. If the queue is full the trace is dropped.
Prompts, replies, transcripts, agent names and telephony IDs are never copied. Provider and model names are,
when they are identifier-like, and a run ID only when it is a UUID (Bolna's default).

Off unless ``pip install 'bolna[otel]'`` is installed and ``OTEL_EXPORTER_OTLP_ENDPOINT`` (or
``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT``) is set; ``OTEL_SDK_DISABLED=true`` turns it off. If the application has
installed a global tracer provider, spans go there; otherwise a built-in OTLP/HTTP provider is configured from
the standard ``OTEL_*`` variables, with ``service.name`` defaulting to ``bolna``. Export is best effort: spans
still queued when the process exits may be lost, and a failure is logged and never reaches the call.
"""

import os
import queue
import re
import sys
import threading
import uuid
from typing import Any, Optional

from bolna.helpers.logger_config import configure_logger

logger = configure_logger(__name__)

_INSTRUMENTATION_NAME = "bolna"
_ENDPOINT_VARS = ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_ENDPOINT")
_QUEUE_SIZE = 256
# Provider, model and status names: identifier characters only, so no spaces, e-mail addresses or sentences.
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}")

# Bolna's provider IDs -> OpenTelemetry's gen_ai.provider.name values; other IDs pass through unchanged.
_GENAI_PROVIDERS = {
    "openai": "openai",
    "azure-openai": "azure.ai.openai",
    "azure": "azure.ai.openai",
    "azure_openai": "azure.ai.openai",
    "bedrock": "aws.bedrock",
    "anthropic": "anthropic",
    "gemini": "gcp.gemini",
    "google": "gcp.gemini",
    "vertex_ai": "gcp.vertex_ai",
    "groq": "groq",
    "deepseek": "deepseek",
    "mistral": "mistral_ai",
    "perplexity": "perplexity",
    "cohere": "cohere",
    "xai": "x_ai",
}
# Providers Bolna calls through Google's generate_content API rather than a chat-completions API.
_GENERATE_CONTENT_PROVIDERS = {"gcp.gemini", "gcp.vertex_ai"}

# The only fields copied out of each turn record, with how each is validated. No text fields.
_NUM, _INT, _BOOL, _LABEL_T = "num", "int", "bool", "label"
_LLM_FIELDS = {
    "sequence_id": _INT,
    "turn_id": _INT,
    "llm_start_ms": _NUM,
    "first_token_latency_ms": _NUM,
    "total_stream_duration_ms": _NUM,
    "model": _LABEL_T,
    "input_tokens": _INT,
    "output_tokens": _INT,
    "cached_tokens": _INT,
    "reasoning_tokens": _INT,
}
_ASR_FIELDS = {
    "turn_id": _INT,
    "asr_start_ms": _NUM,
    "asr_finalized_ms": _NUM,
    "was_interrupted": _BOOL,
    "first_interim_to_final_ms": _NUM,
}
_TTS_FIELDS = {
    "sequence_id": _INT,
    "turn_id": _INT,
    "tts_start_ms": _NUM,
    "first_result_latency_ms": _NUM,
    "total_stream_duration_ms": _NUM,
    "characters": _INT,
    "message_category": _LABEL_T,
}
_TURN_FIELDS = {
    "sequence_id": _INT,
    "turn_id": _INT,
    "user_start_ms": _NUM,
    "user_end_ms": _NUM,
    "agent_start_ms": _NUM,
    "agent_end_ms": _NUM,
    "latency_ms": _NUM,
}

_queue: "queue.Queue[dict]" = queue.Queue(maxsize=_QUEUE_SIZE)
_worker: Optional[threading.Thread] = None
_worker_lock = threading.Lock()
_private_provider = None  # the built-in provider, built on first use when the application installed none
_provider_lock = threading.Lock()


def _reset_after_fork() -> None:
    """A forked child gets fresh state: the parent's locks may be held or its queue half-used at fork time.

    The built-in provider is dropped too, since its HTTP connection pool can be inherited mid-use; the child
    builds its own on first export. A provider the application installed is the application's to manage.
    """
    global _queue, _worker, _worker_lock, _provider_lock, _private_provider
    _queue = queue.Queue(maxsize=_QUEUE_SIZE)
    _worker = None
    _private_provider = None
    _worker_lock = threading.Lock()
    _provider_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def is_enabled() -> bool:
    """True when an OTLP endpoint is configured and the SDK is not disabled."""
    if os.getenv("OTEL_SDK_DISABLED", "").strip().lower() == "true":
        return False
    return any(os.getenv(var) for var in _ENDPOINT_VARS)


def export_call_trace(task_output: Any, task_config: Optional[dict] = None) -> None:
    """Queue a finished conversation task for export. Cheap, never blocks and never raises."""
    try:
        if not is_enabled():
            return
        snapshot = _snapshot(task_output, task_config)
        if snapshot is None:
            return  # not a conversation task (extraction, summarization, webhook, ...)
        _ensure_worker()
        _queue.put_nowait(snapshot)
    except queue.Full:
        logger.warning("OpenTelemetry export queue is full; dropping the trace for this call")
    except Exception as e:
        logger.error(f"OpenTelemetry export could not be queued: {e}")


def _ensure_worker() -> None:
    global _worker
    if _worker is not None and _worker.is_alive():
        return
    with _worker_lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_run_worker, args=(_queue,), name="bolna-otel-export", daemon=True)
            _worker.start()


def _run_worker(work: "queue.Queue[dict]") -> None:
    while True:
        snapshot = work.get()
        try:
            _emit(_get_tracer(), snapshot)
        except ImportError:
            logger.warning("OTEL_EXPORTER_OTLP_ENDPOINT is set but OpenTelemetry is missing: pip install 'bolna[otel]'")
        except Exception as e:
            logger.error(f"OpenTelemetry export of a call failed: {e}")
        finally:
            work.task_done()


def _get_tracer():
    """The application's global provider if it has one now, else the built-in OTLP/HTTP provider."""
    from opentelemetry import trace

    provider = trace.get_tracer_provider()
    if not isinstance(provider, trace.ProxyTracerProvider):
        return provider.get_tracer(_INSTRUMENTATION_NAME)
    return _get_private_provider().get_tracer(_INSTRUMENTATION_NAME)


def _get_private_provider():
    global _private_provider
    if _private_provider is not None:
        return _private_provider
    with _provider_lock:
        if _private_provider is not None:
            return _private_provider
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        # Built in this order so a bad OTEL_* setting fails before the processor starts its thread, and a
        # failure after that shuts the processor down: a retry on the next call must not leak a thread.
        # shutdown_on_exit=False: best effort, an unreachable collector must not hold up process exit.
        provider = TracerProvider(resource=_resource(Resource), shutdown_on_exit=False)
        exporter = OTLPSpanExporter(session=_macos_session() if sys.platform == "darwin" else None)
        processor = None
        try:
            processor = BatchSpanProcessor(exporter)
            provider.add_span_processor(processor)
        except Exception:
            if processor is not None:
                processor.shutdown()
            else:
                exporter.shutdown()
            raise
        _private_provider = provider
        return provider


def _macos_session():
    """Use environment proxy settings without calling macOS system APIs after a fork."""
    from urllib.parse import urlsplit
    from urllib.request import getproxies_environment, proxy_bypass_environment

    import requests
    from requests.utils import address_in_network, is_ipv4_address, is_valid_cidr

    def environment_proxies(url):
        parsed = urlsplit(url)
        hostname = parsed.hostname
        if hostname is None:
            return {}
        proxies = getproxies_environment()
        host = parsed.netloc.rsplit("@", 1)[-1]
        if proxy_bypass_environment(host, proxies):
            return {}
        if is_ipv4_address(hostname) and any(
            is_valid_cidr(network) and address_in_network(hostname, network)
            for network in map(str.strip, proxies.get("no", "").split(","))
        ):
            return {}
        proxies.pop("no", None)
        return proxies

    class EnvironmentSession(requests.Session):
        def merge_environment_settings(self, url, proxies, stream, verify, cert):
            if verify is True or verify is None:
                verify = os.getenv("REQUESTS_CA_BUNDLE") or os.getenv("CURL_CA_BUNDLE") or verify
            proxies = {**environment_proxies(url), **(proxies or {})}
            return super().merge_environment_settings(url, proxies, stream, verify, cert)

        def rebuild_proxies(self, prepared_request, proxies):
            return super().rebuild_proxies(prepared_request, environment_proxies(prepared_request.url))

    session = EnvironmentSession()
    session.trust_env = False
    return session


def _resource(resource_cls):
    """The OTEL_* resource as configured, with service.name defaulting to "bolna" only when none was given."""
    configured = bool(os.getenv("OTEL_SERVICE_NAME", "").strip()) or any(
        "=" in part and part.split("=", 1)[0].strip() == "service.name" and part.split("=", 1)[1].strip()
        for part in os.getenv("OTEL_RESOURCE_ATTRIBUTES", "").split(",")
    )
    resource = resource_cls.create()
    if not configured:
        resource = resource.merge(resource_cls({"service.name": "bolna"}))
    return resource


def _num(value: Any) -> Optional[float]:
    """A finite number, or None (bools and non-numeric values are not timestamps or counts)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return float(value)


def _int(value: Any) -> Optional[int]:
    number = _num(value)
    return int(number) if number is not None else None


def _label(value: Any) -> Optional[str]:
    """A provider, model or status name: identifier characters only, else None."""
    return value if isinstance(value, str) and _LABEL.fullmatch(value) else None


_VALIDATORS = {_NUM: _num, _INT: _int, _BOOL: lambda v: v if isinstance(v, bool) else None, _LABEL_T: _label}


def _get(config: Any, *path: str) -> Any:
    for key in path:
        if not isinstance(config, dict):
            return None
        config = config.get(key)
    return config


def _pick(records: Any, fields: dict) -> list:
    """Each dict record reduced to the named fields, validated; anything else is dropped."""
    if not isinstance(records, list):
        return []
    picked = []
    for record in records:
        if isinstance(record, dict):
            picked.append({f: _VALIDATORS[kind](record.get(f)) for f, kind in fields.items()})
    return picked


def _turns(component: Any, fields: dict) -> list:
    return _pick(component.get("turn_latencies") if isinstance(component, dict) else None, fields)


_NO_FALLBACK = float("inf")


def _llm_fallbacks(events: Any) -> tuple:
    """(first LLM fallback time in call-relative ms, sequence IDs of the turns that fell back).

    The time is inf when there was none, and -inf when an event lacks a time or a sequence ID, so that no turn
    is credited to the configured provider.
    """
    first, sequences = _NO_FALLBACK, []
    for event in events if isinstance(events, list) else []:
        if isinstance(event, dict) and event.get("component") == "llm":
            ts, sequence = _num(event.get("ts_ms")), _int(event.get("sequence_id"))
            first = min(first, ts if ts is not None and sequence is not None else float("-inf"))
            if sequence is not None:
                sequences.append(sequence)
    return first, sequences


def _plain(value: Any) -> Any:
    """A pydantic model as a dict (graph configs may hold either), anything else unchanged."""
    return value.model_dump() if hasattr(value, "model_dump") else value


def _node_overrides(llm_config: Any) -> bool:
    """True when a graph node sets its own LLM provider or model."""
    llm_config = _plain(llm_config)
    nodes = llm_config.get("nodes") if isinstance(llm_config, dict) else None
    if not isinstance(nodes, list):
        return False
    for node in map(_plain, nodes):
        override = _plain(node.get("llm_config")) if isinstance(node, dict) else None
        if isinstance(override, dict) and any(override.get(k) is not None for k in ("provider", "model")):
            return True
    return False


def _uuid(value: Any) -> Optional[str]:
    try:
        return str(uuid.UUID(value)) if isinstance(value, str) else None
    except ValueError:
        return None


def _snapshot(task_output: Any, task_config: Optional[dict]) -> Optional[dict]:
    """The validated numbers and labels the trace needs, copied on the caller's thread. None for non-call tasks."""
    if not isinstance(task_output, dict):
        return None
    progression = task_output.get("progression_data")
    if not isinstance(progression, dict):
        return None
    call_start_ms = _num(progression.get("call_start_epoch_ms"))
    if call_start_ms is None:
        return None
    tools = _get(task_config, "tools_config")
    fallback_events = progression.get("fallback_events")
    return {
        "run_id": _uuid(task_output.get("run_id")),
        "call_start_ms": call_start_ms,
        "call_end_ms": _num(progression.get("call_end_ms")),  # call-relative, before upload and cleanup
        "hangup_detail": _label(progression.get("hangup_detail")),
        "ended_by_assistant": task_output.get("ended_by_assistant") is True,
        "user_spoke": task_output.get("user_spoke") is True,
        "conversation_time_s": _num(task_output.get("conversation_time")),
        "transcriber_duration_s": _num(task_output.get("transcriber_duration")),
        "synthesizer_characters": _int(task_output.get("synthesizer_characters")),
        "transcriber_provider": _label(_get(tools, "transcriber", "provider")),
        "transcriber_model": _label(_get(tools, "transcriber", "model")),
        "synthesizer_provider": _label(_get(tools, "synthesizer", "provider")),
        "synthesizer_model": _label(_get(tools, "synthesizer", "provider_config", "model")),
        "llm_provider": _label(_get(tools, "llm_agent", "llm_config", "provider")),
        # Turn records do not say which provider served them. Turns from the first LLM fallback on, and every
        # turn of a graph whose nodes may pick another LLM, are not credited to the configured provider.
        "llm_fallback": _llm_fallbacks(fallback_events),
        "llm_node_overrides": _node_overrides(_get(tools, "llm_agent", "llm_config")),
        "llm": _turns(progression.get("llm_latencies"), _LLM_FIELDS),
        "asr": _turns(progression.get("transcriber_latencies"), _ASR_FIELDS),
        "tts": _turns(progression.get("synthesizer_latencies"), _TTS_FIELDS),
        "turns": _pick(progression.get("user_bot_latencies"), _TURN_FIELDS),
    }


def _ns(call_start_epoch_ms: float, offset_ms: float) -> int:
    # Converted separately: epoch-ms times 1e6 in one float loses the offset's last digits.
    return round(call_start_epoch_ms * 1_000) * 1_000 + round(offset_ms * 1_000_000)


def _attrs(attrs: dict) -> dict:
    """str/bool/int/float values only; None is left out."""
    return {k: v for k, v in attrs.items() if isinstance(v, (str, bool, int, float))}


def _end_after(start_ms: float, *durations: Optional[float]) -> float:
    """start plus the first usable duration; a span with none is a zero-length marker."""
    for duration in durations:
        if duration is not None and duration >= 0:
            return start_ms + duration
    return start_ms


def _emit(tracer, s: dict) -> None:
    from opentelemetry import trace
    from opentelemetry.context import Context
    from opentelemetry.trace import SpanKind

    call_start = s["call_start_ms"]
    provider = s["llm_provider"]
    genai_provider = None
    if provider and not s["llm_node_overrides"]:
        genai_provider = _GENAI_PROVIDERS.get(provider.lower(), provider)
    fallback_ms, fallback_sequences = s["llm_fallback"]

    # Children first, so the call span can be created with its final end and every attribute up front
    # (a host sampler sees the attributes at creation).
    children = []

    def child(name: str, start_ms: float, end_ms: float, attrs: dict, kind=SpanKind.INTERNAL) -> None:
        children.append((name, start_ms, max(end_ms, start_ms), attrs, kind))

    for turn in s["turns"]:
        start = turn["user_start_ms"]
        if start is None:
            continue
        agent_start, agent_end = turn["agent_start_ms"], turn["agent_end_ms"]
        if agent_start is not None and agent_end is not None and agent_end < agent_start:
            agent_end = None  # a playback end before playback started is not usable
        # Answered: to the end of the agent's playback, else its start. Unanswered: to the end of the caller's speech.
        end = next((v for v in (agent_end, agent_start, turn["user_end_ms"]) if v is not None), start)
        child(
            "bolna.turn",
            start,
            end,
            {
                "bolna.sequence_id": turn["sequence_id"],
                "bolna.turn_id": turn["turn_id"],
                "bolna.turn.answered": agent_start is not None,
                "bolna.response_latency_ms": turn["latency_ms"],
                "bolna.agent_start_ms": agent_start,
            },
        )

    for turn in s["asr"]:
        start = turn["asr_start_ms"]
        if start is None:
            continue
        finalized = turn["asr_finalized_ms"]
        child(
            "bolna.asr",
            start,
            finalized if finalized is not None else start,
            {
                "bolna.turn_id": turn["turn_id"],
                "bolna.asr.was_interrupted": turn["was_interrupted"],
                "bolna.asr.first_interim_to_final_ms": turn["first_interim_to_final_ms"],
            },
        )

    for turn in s["llm"]:
        start = turn["llm_start_ms"]
        if start is None:
            continue  # e.g. speech-to-speech responses: counted in the call totals, no span
        # Graph turn rows carry the agent's configured model even if a node picked a different one.
        model = None if s["llm_node_overrides"] else turn["model"]
        # The turn that fell back keeps its original start time, so its sequence ID marks it too.
        uncertain = start >= fallback_ms or turn["sequence_id"] in fallback_sequences
        turn_provider = None if uncertain else genai_provider
        if turn_provider:
            operation = "generate_content" if turn_provider in _GENERATE_CONTENT_PROVIDERS else "chat"
            name = f"{operation} {model}" if model else operation
        else:
            operation = None
            name = "bolna.llm"  # serving provider unknown: no GenAI operation is claimed
        child(
            name,
            start,
            _end_after(start, turn["total_stream_duration_ms"], turn["first_token_latency_ms"]),
            {
                "gen_ai.operation.name": operation,
                "gen_ai.provider.name": turn_provider,
                "gen_ai.request.model": model,
                "gen_ai.usage.input_tokens": turn["input_tokens"],
                "gen_ai.usage.output_tokens": turn["output_tokens"],
                "gen_ai.usage.cache_read.input_tokens": turn["cached_tokens"],
                "gen_ai.usage.reasoning.output_tokens": turn["reasoning_tokens"],
                "bolna.llm.first_token_latency_ms": turn["first_token_latency_ms"],
                "bolna.turn_id": turn["turn_id"],
                "bolna.sequence_id": turn["sequence_id"],
            },
            kind=SpanKind.CLIENT if operation else SpanKind.INTERNAL,
        )

    for turn in s["tts"]:
        start = turn["tts_start_ms"]
        if start is None:
            continue
        child(
            "bolna.tts",
            start,
            _end_after(start, turn["total_stream_duration_ms"], turn["first_result_latency_ms"]),
            {
                "bolna.sequence_id": turn["sequence_id"],
                "bolna.turn_id": turn["turn_id"],
                "bolna.tts.first_result_latency_ms": turn["first_result_latency_ms"],
                "bolna.tts.characters": turn["characters"],
                "bolna.tts.message_category": turn["message_category"],
            },
        )

    root_end_ms = max([max(s["call_end_ms"] or 0, 0)] + [c[2] for c in children])
    root = tracer.start_span(
        "bolna.call",
        context=Context(),  # its own trace, even if a host span happens to be active on this thread
        kind=SpanKind.SERVER,
        start_time=_ns(call_start, 0),
        attributes=_attrs(
            {
                "bolna.run_id": s["run_id"],
                "bolna.hangup_detail": s["hangup_detail"],
                "bolna.ended_by_assistant": s["ended_by_assistant"],
                "bolna.user_spoke": s["user_spoke"],
                "bolna.conversation_time_s": s["conversation_time_s"],
                "bolna.transcriber_duration_s": s["transcriber_duration_s"],
                "bolna.synthesizer_characters": s["synthesizer_characters"],
                "bolna.transcriber.provider": s["transcriber_provider"],
                "bolna.transcriber.model": s["transcriber_model"],
                "bolna.synthesizer.provider": s["synthesizer_provider"],
                "bolna.synthesizer.model": s["synthesizer_model"],
                "bolna.llm.provider": provider,
                "bolna.llm.fallback": s["llm_fallback"][0] != _NO_FALLBACK,
                "bolna.llm.turn_count": len(s["llm"]),
                # Call totals under bolna.*: gen_ai.usage.* here would be counted twice by backends that sum it.
                "bolna.llm.input_tokens": sum(t["input_tokens"] or 0 for t in s["llm"]),
                "bolna.llm.output_tokens": sum(t["output_tokens"] or 0 for t in s["llm"]),
            }
        ),
    )
    ctx = trace.set_span_in_context(root)
    for name, start_ms, end_ms, attrs, kind in children:
        span = tracer.start_span(
            name, context=ctx, kind=kind, start_time=_ns(call_start, start_ms), attributes=_attrs(attrs)
        )
        span.end(end_time=_ns(call_start, end_ms))
    root.end(end_time=_ns(call_start, root_end_ms))
