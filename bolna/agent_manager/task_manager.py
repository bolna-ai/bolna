import asyncio
from collections import defaultdict
from contextlib import nullcontext
from functools import lru_cache, partial
from datetime import datetime
import io
import math
import os
import random
import re
import traceback
import time
import json
import uuid
import copy
import dataclasses
import base64
import difflib
import unicodedata
import pytz
import websockets

import aiohttp
from pydub import AudioSegment

from bolna.constants import (
    ACCIDENTAL_INTERRUPTION_PHRASES,
    CACHED_SINGLE_MARK_CATEGORIES,
    CHAT_MAX_CONSECUTIVE_TURN_FAILURES,
    CHAT_WATCHDOG_TICK_S,
    DEFAULT_USER_ONLINE_MESSAGE,
    DEFAULT_USER_ONLINE_MESSAGE_TRIGGER_DURATION,
    IS_USER_ONLINE_MESSAGE,
    DTMF_MESSAGE_PREFIX,
    DUPLICATE_RESPONSE_SIMILARITY,
    FILLER_DICT,
    DEFAULT_LANGUAGE_CODE,
    DEFAULT_MAX_SILENCE_REPEATS,
    DEFAULT_TIMEZONE,
    LANGUAGE_NAMES,
    LANGUAGE_SWITCH_AUDIO_GAP_S,
    LANGUAGE_SWITCH_DECIDE_TIMEOUT_S,
    LANGUAGE_SWITCH_MAX_HOLD_S,
    LANGUAGE_SWITCH_MIN_SEGMENT_AUDIO_S,
    LANGUAGE_SWITCH_SPEAKING_STALE_CAP_S,
    LANGUAGE_SWITCH_SETTLE_MS,
    LLM_DEFAULT_CONFIGS,
    LLM_REGEN_SETTLE_S,
    REDELIVERED_TRANSCRIPT_WINDOW_MS,
    REGEN_SETTLE_EXCLUDED_TRANSCRIBERS,
    NON_EVIDENCE_MARK_TYPES,
    SWITCH_LANGUAGE_TOOL_DEFINITION,
    EAGER_TOOL_HOLD_MAX_S,
    END_CALL_FUNCTION_PREFIX,
    TRANSFER_CALL_FUNCTION_PREFIX,
    END_CALL_TOOL_DEFINITION,
    HANGUP_AFTER_REPLY,
    NODE_LLM_MODEL,
    WEB_SEARCH_FUNCTION_NAME,
    WEB_SEARCH_TOOL_DEFINITION,
    UPDATE_MEMORY_FUNCTION_NAME,
    RESPONSES_API_MODEL_PREFIXES,
    LLM_GENERATION_TIMEOUT_S,
    S2S_GOODBYE_TIMEOUT_S,
    S2S_HOLD_LINE_TIMEOUT_S,
    S2S_STREAM_SID_TIMEOUT_S,
    S2S_TURN_CLOSE_GRACE_S,
    S2S_TURN_CLOSE_MAX_WAIT_S,
    STALL_HANGUP_HARD_CAP_S,
    STUCK_AUDIO_GATE_RELEASE_S,
    WEB_BASED_CALL_PROVIDER,
    WEBCALL_TTS_SAMPLE_RATE,
    WELCOME_SPEECH_VOICEMAIL_WAIT_S,
)
from bolna.helpers.function_calling_helpers import (
    ResponseTooLarge,
    SSRFError,
    declared_parameters,
    field_names,
    outbound_connector,
    record_unresolved_tool_call,
    redact_urls,
    redacted_url,
    resolve_tool_name,
    trigger_api,
    computed_api_response,
    prepare_api_request,
    read_response_text,
    validate_outbound_url,
    with_own_call_ids,
)
from bolna.helpers.limits import CUSTOMER_TRANSFER_WEBHOOK_TIMEOUT_S
from bolna.helpers.prompt_transcript import with_prompt_transcript
from bolna.helpers.language_lock import (
    language_lock_note,
    language_locked,
    language_note_rules,
    with_language_lock_reminder,
)
from bolna.helpers.conversation_history import ConversationHistory
from bolna.helpers.transcript_events import TRANSCRIPT_MODES, LiveTranscript
from .base_manager import BaseManager
from .interruption_manager import InterruptionManager
from bolna.agent_types import *
from bolna.providers import *
from bolna.s2s import events as s2s_events
from bolna.helpers.fallbacks import (
    FallbackEntry,
    FallbackRecorder,
    ProviderUnhealthy,
    configured_model,
    start_on_healthy,
)
from bolna.llms.fallback_llm import (
    REASONING_SETTINGS,
    FallbackLLM,
    fallback_llm_arguments,
    is_provider_fault,
    status_of,
)
from bolna.llms.routing_stream import CONFIDENCE_KEY, REASONING_KEY
from bolna.enums import (
    AudioPlaybackReason,
    ChatFirstTurn,
    FallbackComponent,
    FallbackReason,
    TelephonyProvider,
    LogComponent,
    LogDirection,
    HangupReason,
    NodeType,
    ChatRole,
    S2SProvider,
    SpeechTimeSource,
    SynthesizerProvider,
    ToolScope,
)
from bolna.exceptions import BolnaComponentError, LLMError, SynthesizerError, TranscriberError
from bolna.prompts import *
from bolna.helpers.language_detector import LanguageDetector
from bolna.helpers.jev_language_switcher import build_language_switcher
from bolna.helpers.sarvam_prism_language_switcher import build_sarvam_prism_language_switcher, is_sarvam_prism_model
from bolna.helpers.chat_language import (
    build_chat_language_switcher,
    build_chat_lid_record,
    chat_judge_bars,
    chat_language_directive,
    chat_reply_script,
    script_decision,
)
from bolna.transcriber.transcriber_pool import TranscriberPool
from bolna.synthesizer.synthesizer_pool import SynthesizerPool
from bolna.helpers.utils import (
    SERVER_OWNED_CALL_IDENTIFIERS,
    spoken_word_count,
    word_tokens,
    structure_system_prompt,
    compute_function_pre_call_message,
    select_message_by_language,
    get_date_time_from_timezone,
    calculate_audio_duration,
    mp3_duration_s,
    create_ws_data_packet,
    get_file_names_in_directory,
    get_raw_audio_bytes,
    fixed_line_clip_key,
    has_template_variables,
    tts_voice_identity,
    is_valid_md5,
    get_required_input_types,
    format_messages,
    normalized_similarity,
    restates_previous_text,
    safe_log_text,
    get_prompt_responses,
    resample,
    update_prompt_with_context,
    get_md5_hash,
    pronunciation_dictionary_key,
    scalar_fields,
    static_node_audio_key,
    static_node_ends_call,
    graph_opening_language,
    graph_opening_node,
    clean_json_string,
    wav_bytes_to_pcm,
    convert_to_request_log,
    yield_chunks_from_memory,
    process_task_cancellation,
    pcm_to_ulaw,
    ulaw_to_pcm,
    format_error_message,
    enrich_context_with_time_variables,
)
from bolna.helpers.logger_config import configure_logger
from ..helpers.mark_event_meta_data import MarkEventMetaData, PlaybackChunk
from ..helpers.tts_audio_monitor import TtsAudioMonitor
from ..helpers.tts_clips import (
    clip_memory,
    clip_pieces,
    load_fixed_line_clip,
    mp3_clip_to_wire,
    render_clip,
    wire_seconds,
)
from ..helpers.tts_response_cache import Capture, TtsResponseCache
from ..helpers import expression_tags
from ..helpers.observable_variable import ObservableVariable
from bolna.models import EXPRESSIVE_TAGS_MIN_BUFFER, MemoryVariable, S2SConfig, WebSearchConfig, tts_render_settings
from bolna.helpers.web_search import SEARCH_UNAVAILABLE, run_web_search
from bolna.helpers.call_memory import CallMemory
from .models import ComponentLatencies, TranscriberLatencies
from .voicemail_handler import VoicemailHandler

logger = configure_logger(__name__)

MAX_TOOL_CALL_FIELD_BYTES = 10 * 1024
TOOL_CALL_PREVIEW_CHARS = 2000


def cap_tool_payload(value, field):
    """`value` (copied), or a marker in its place once it serialises past the cap."""
    if value is None:
        return None
    try:
        encoded = value if isinstance(value, str) else json.dumps(value)
    except (TypeError, ValueError):
        encoded = str(value)
    size = len(encoded.encode("utf-8"))
    if size <= MAX_TOOL_CALL_FIELD_BYTES:
        return copy.deepcopy(value)
    # A marker, not a slice: truncated JSON fails the jsonb insert and loses the whole batch.
    logger.warning(f"tool call {field} over cap: {size} bytes, truncating")
    return {
        "_truncated": True,
        "_original_bytes": size,
        "_preview": encoded[:TOOL_CALL_PREVIEW_CHARS],
    }


@lru_cache(maxsize=256)
def welcome_pcm_upsampled(welcome_b64: str, target_sample_rate: int, source_sample_rate: int = 8000) -> bytes:
    """Upsample the cached welcome PCM to the raw-PCM output rate (web/freeswitch), memoized
    per (welcome, rates). The welcome is identical across every call of an agent, so resampling it
    once — instead of in each TaskManager.__init__ — keeps CPU from spiking when many calls start
    at once (the welcome burst). Welcomes already at the target rate pass through untouched."""
    decoded = base64.b64decode(welcome_b64)
    if source_sample_rate == target_sample_rate:
        return decoded
    return resample(
        decoded,
        target_sample_rate=target_sample_rate,
        format="pcm",
        original_sample_rate=source_sample_rate,
    )


def _own_call_id(task_manager, name):
    """The call's own value for a call id a tool names, or None when the call has none."""
    if name == "execution_id":
        return task_manager.run_id
    if name == "stream_sid":
        return task_manager.stream_sid
    input_handler = task_manager.tools["input"]
    return input_handler.get_call_sid() if input_handler.io_provider != "default" else None


def _inject_end_call_tool(api_tools, *, scope, nodes, description=None):
    """Add the internal end_call tool (with scope/nodes) to api_tools; no-op if already present."""
    if api_tools is None:
        api_tools = {"tools": [], "tools_params": {}}
    if END_CALL_FUNCTION_PREFIX in api_tools.get("tools_params", {}):
        return api_tools  # already injected by the experiment path or a prior call
    tool_def = copy.deepcopy(END_CALL_TOOL_DEFINITION)
    if description:
        tool_def["function"]["description"] = description
    tools_list = api_tools.get("tools", [])
    if isinstance(tools_list, str):
        tools_list = json.loads(tools_list)
    tools_list.append(tool_def)
    api_tools["tools"] = tools_list
    api_tools.setdefault("tools_params", {})[END_CALL_FUNCTION_PREFIX] = {
        "pre_call_message": None,
        "scope": scope.value if scope else None,
        "nodes": list(nodes or []),
    }
    return api_tools


def _inject_web_search_tool(api_tools, cfg: WebSearchConfig):
    """Add the platform web_search tool to api_tools; no-op if already present."""
    if api_tools is None:
        api_tools = {"tools": [], "tools_params": {}}
    if WEB_SEARCH_FUNCTION_NAME in api_tools.get("tools_params", {}):
        return api_tools
    tool_def = copy.deepcopy(WEB_SEARCH_TOOL_DEFINITION)
    if cfg.description:
        tool_def["function"]["description"] = cfg.description
    tools_list = api_tools.get("tools") or []
    if isinstance(tools_list, str):
        tools_list = json.loads(tools_list)
    tools_list.append(tool_def)
    api_tools["tools"] = tools_list
    # The entry must exist or ToolCallAccumulator drops the call; url stays empty like end_call.
    api_tools.setdefault("tools_params", {})[WEB_SEARCH_FUNCTION_NAME] = {
        "pre_call_message": cfg.pre_call_message,
        "scope": cfg.scope,
        "nodes": list(cfg.nodes or []),
    }
    return api_tools


def _inject_update_memory_tool(api_tools, tool_def):
    """Add the update_memory tool built from the agent's memory variables to api_tools."""
    if api_tools is None:
        api_tools = {"tools": [], "tools_params": {}}
    tools_list = api_tools.get("tools") or []
    if isinstance(tools_list, str):
        tools_list = json.loads(tools_list)
    tools_list.append(tool_def)
    api_tools["tools"] = tools_list
    # The entry must exist or ToolCallAccumulator drops the call; it saves in-process, so no url.
    api_tools.setdefault("tools_params", {})[UPDATE_MEMORY_FUNCTION_NAME] = {}
    return api_tools


def is_alphanumeric_readout(text: str) -> bool:
    """Code readout, not language evidence (rule 3a): ≥1 digit-bearing token, ≤2 others."""
    tokens = word_tokens(text)
    if not tokens:
        return False
    code_tokens = [t for t in tokens if any(ch.isdigit() for ch in t)]
    return len(code_tokens) >= 1 and (len(tokens) - len(code_tokens)) <= 2


CHAT_OPENING_META_KEY = "chat_opening"


def chat_first_turn_of(conversation_config: dict | None, agent_type: str = "simple_llm_agent") -> ChatFirstTurn:
    """The agent's chat opening; a missing or unknown value keeps the welcome message."""
    value = (conversation_config or {}).get("chat_first_turn")
    try:
        first_turn = ChatFirstTurn(value) if value else ChatFirstTurn.WELCOME
    except ValueError:
        logger.warning(f"Unknown chat_first_turn {value!r}, opening with the welcome message")
        return ChatFirstTurn.WELCOME
    if first_turn == ChatFirstTurn.LLM and agent_type != "simple_llm_agent":
        # The opening's instruction reaches the agent as the customer's first words: a graph agent would route
        # on it and a knowledge-base agent would search with it.
        logger.warning(f"chat_first_turn llm is for simple agents, not {agent_type}; opening with the welcome message")
        return ChatFirstTurn.WELCOME
    return first_turn


def lid_usage_judge_fields(switcher) -> list[dict]:
    """The judge part of lid_usage, one entry per model that answered, so each is billed at its own rate."""
    totals_by_model = switcher.usage_by_model or {switcher.model: switcher.usage_totals}
    return [
        {
            "judge_models": switcher.models_used or [switcher.model],
            "judge_model": model,
            "judge_requests": totals.get("requests", 0),
            "judge_input_tokens": totals.get("input_tokens", 0),
            "judge_output_tokens": totals.get("output_tokens", 0),
            "judge_cached_tokens": totals.get("cached_tokens", 0),
        }
        for model, totals in totals_by_model.items()
    ]


def build_lid_decision_record(
    *,
    outcome,
    fired_at,
    now,
    active_transcript,
    active,
    detector_transcript,
    detector_lang_tag,
    decision,
    buffered_max_segment_s,
    speculation_started,
    switched_to=None,
    context_note=None,
    detector_lang_confidence=None,
    detector_segments=None,
    inflight_activity=None,
    detector_fallback=None,
):
    """Build one telemetry record for a Switch-LLM firing (switch / stay / gated).

    Persisted (via task_output → lid_shadow_events.lid_detection_events JSONB) for
    accuracy/latency metrics. Pure + module-level so the record contract is unit-tested
    independently of TaskManager. `flow=llm_switch` discriminates these from the legacy
    heuristic shape that shares the column.
    """
    dec = decision or {}
    return {
        "flow": "llm_switch",
        "fired_at": fired_at,
        "decide_latency_ms": round((now - fired_at) * 1000, 1),
        "path": "turn_boundary" if active_transcript else "idle_flush",
        "active_language": active,
        "detector_transcript": detector_transcript,
        "detector_lang_tag": detector_lang_tag,
        # Per-segment detections (a turn can span languages); the tag above is just the latest.
        "detector_lang_confidence": detector_lang_confidence,
        "detector_segments": detector_segments or [],
        # "main_asr" when the detector sent nothing and detector_transcript is the main ASR's text.
        "detector_fallback": detector_fallback,
        "active_transcript": active_transcript,
        # What the caller is speaking, independent of support (set even when staying).
        "detected_language": dec.get("detected_language"),
        "detection_confidence": dec.get("detection_confidence"),
        "target_language": dec.get("target_language"),
        "target_confidence": dec.get("target_confidence"),
        "explicit_request": dec.get("explicit_request"),
        # Explicit-only judge fields; None on the ambient prompt.
        "request_status": dec.get("request_status"),
        "request_source": dec.get("request_source"),
        "reasoning": (dec.get("reasoning") or "").strip(),
        "buffered_max_segment_s": round(buffered_max_segment_s, 3),
        "speculation_started": speculation_started,
        "outcome": outcome,
        "switched_to": switched_to,
        "context_note_sent": context_note,
        "context_note_sent_at": now if context_note else None,
        # Old-language response state when this firing resolved — for a switch, whether
        "inflight_activity": inflight_activity or {},
    }


# Handoff clips are static per (voice, text): cache across calls so an N-language agent
# doesn't pay N TTS renders per call, concurrent with the welcome message. Process-wide.
HANDOFF_CLIP_CACHE: dict = {}
HANDOFF_CLIP_CACHE_MAX = 256
# A routing rationale trails its decision by ~200ms. Teardown waits at most this long for one,
# so a stalled routing stream delays the latency snapshot by this much and no more.
ROUTING_TAIL_SETTLE_TIMEOUT = 1.0
# A live welcome that sends no audio by then never sends its final mark either, so the call stops waiting on it.
LIVE_WELCOME_AUDIO_TIMEOUT = 5.0

_NON_NODE_RESPONSE_CATEGORIES = frozenset(
    {"is_user_online_message", "filler", "backchanneling", "agent_welcome_message", "handoff"}
)


def asr_id_to_int(value):
    """Coerce OpenAI's "turn_3" ASR ids to int (Deepgram's are already ints); unparseable -> None."""
    if isinstance(value, str):
        digits = "".join(filter(str.isdigit, value))
        return int(digits) if digits else None
    return value


EPOCH_MS_SUFFIX = "_epoch_ms"


def to_call_relative_ms(row: dict, call_start_ms: float) -> dict:
    """Replace each *_epoch_ms key of row with its call-relative *_ms key, None when the stamp is unknown."""
    for key in [key for key in row if key.endswith(EPOCH_MS_SUFFIX)]:
        epoch_ms = row.pop(key)
        row[key[: -len(EPOCH_MS_SUFFIX)] + "_ms"] = None if epoch_ms is None else round(epoch_ms - call_start_ms, 2)
    return row


def unanswered_turn_start_ms(turn: dict):
    """Call-relative caller start of a transcriber turn no reply answered. A start from audio energy comes first:
    the ASR's own stamps can land after an energy end, as when the first transcript arrives after a short reply."""
    if turn.get("speech_start_source") == SpeechTimeSource.ENERGY.value:
        return turn.get("user_speech_start_ms")
    start = turn.get("asr_turn_start_ms")
    return start if start is not None else turn.get("asr_start_ms")


def strip_transcriber_latencies_to_master_shape(transcriber_latencies: dict | None) -> None:
    """Drop from latency_dict's transcriber block what only progression_data carries, so it keeps master's shape."""
    if not transcriber_latencies:
        return
    transcriber_latencies.pop("speech_without_transcript", None)
    for turn in transcriber_latencies.get("turn_latencies", []):
        for key in (
            "asr_start_ms",
            "asr_finalized_ms",
            "asr_turn_start_ms",
            "user_speech_start_ms",
            "speech_start_source",
            "user_speech_end_ms",
            "provider_speech_end_ms",
            "speech_end_source",
        ):
            turn.pop(key, None)


def trailing_utterance_text(segments, gap_seconds=4.0):
    """Text of the caller's LAST utterance: trailing detector segments in the same
    language, back to a real silence boundary. Breaks on either a gap > gap_seconds
    (4s ≈ an utterance boundary, so a request that pauses to think is kept together,
    unlike a mid-sentence 1.5s) OR a language change (a distinct/stale prior utterance).
    Subtractive; returns '' so callers fall back to the full transcript."""
    tail = []
    prev_start = None
    tail_lang = None
    for seg in reversed(segments or []):
        ts = seg.get("ts")
        lang = seg.get("lang")
        # Segments arrive at speech END, so a segment's own start = ts - audio_s.
        if prev_start is not None:
            gap_too_big = ts is None or prev_start - ts > gap_seconds
            lang_changed = bool(tail_lang) and bool(lang) and lang != tail_lang
            if gap_too_big or lang_changed:
                break
        if seg.get("text"):
            tail.append(seg["text"])
            tail_lang = tail_lang or lang
        prev_start = (ts - (seg.get("audio_s") or 0.0)) if ts is not None else None
    return " ".join(reversed(tail)).strip()


def streams_pipeline(turn_based_conversation, enforce_streaming):
    """Live calls always stream; turn-based chats stream only when enforced."""
    return enforce_streaming or not turn_based_conversation


def operator_callback_headers() -> dict:
    """Bearer token for the operator-set transfer and pre-call dispatch URLs; never sent to a customer URL."""
    # Stripped like the receiver's copy: a mounted secret with a trailing newline is an invalid header value.
    secret = (os.getenv("TS_CALLBACK_SECRET") or "").strip()
    return {"Authorization": f"Bearer {secret}"} if secret else {}


class TaskManager(BaseManager):
    # Class-level default on purpose: __process_output_loop reads this for EVERY call (including
    # single-language ones), so an instance-only assignment that ever landed in a conditional
    # branch would raise AttributeError there — and that loop's handler sits outside its while,
    # so the loop would exit and the caller would hear nothing at all.
    lid_playback_gate = None
    # Also class-level: the live-transcript hooks run on every call's hot paths, before __init__ may have set it.
    live_transcript = None

    def __init__(
        self,
        assistant_name,
        task_id,
        task,
        ws,
        input_parameters=None,
        context_data=None,
        assistant_id=None,
        turn_based_conversation=False,
        cache=None,
        input_queue=None,
        conversation_history=None,
        output_queue=None,
        yield_chunks=True,
        **kwargs,
    ):
        super().__init__()
        self.kwargs = kwargs
        self.kwargs["task_manager_instance"] = self
        self.provider_api_keys = self.kwargs.pop("provider_api_keys", None) or {}
        # scope, min_plays, max_age_days and the record_play counter for replaying repeated replies.
        self.tts_response_cache_config = self.kwargs.pop("tts_response_cache", None)
        self.tts_response_cache = None
        self.clip_memory = clip_memory
        self._response_captures = {}
        # Whether the synthesizer's last item ended a turn, so its next audio opens the next turn.
        self._synthesizer_turn_ended = True
        self._synth_pushed_sequences = set()
        self._replayed_reply_keys = set()
        # Characters played from stored audio instead of being synthesized: billed, but not rendered.
        self.synthesizer_cached_characters = 0
        # Per component, the (provider, model) pairs the caller has seen failing; a call with a fallback for one
        # starts on the fallback.
        self.unhealthy_providers = {
            component: {tuple(pair) for pair in pairs}
            for component, pairs in (self.kwargs.pop("unhealthy_providers", None) or {}).items()
        }
        # Optional load-signal callback (set by the caller only for PTU-served calls).
        self.on_turn_usage = kwargs.get("on_turn_usage")
        # Fired instead of on_turn_usage when another backend served the turn.
        self.on_overflow = kwargs.get("on_overflow")
        self._usage_tasks = set()  # strong refs so fire-and-forget tallies aren't GC'd before they run
        self._routing_tail_tasks = set()  # settled before the latency snapshot, not fire-and-forget
        # Optional per-provider health callback (circuit-breaker shadow); never affects the call.
        self.on_provider_health = kwargs.get("on_provider_health")
        self._cb_tasks = set()
        self._cb_transcriber_connect_reported = False
        self._cb_synthesizer_connect_reported = False
        self._cb_stream_reported = False
        self._cb_tts_last = None

        self.conversation_start_init_ts = time.time() * 1000
        self.llm_latencies = ComponentLatencies()
        self.transcriber_latencies = TranscriberLatencies()
        self.synthesizer_latencies = ComponentLatencies()
        self.rag_latencies = {"turn_latencies": []}
        self.routing_latencies = {"turn_latencies": []}
        self.stream_sid_ts = None
        self.welcome_message_duration_ms = None
        self.transcriber_error_events: list[dict] = []
        # Each time a component moved to its next configured fallback.
        self.fallback_recorder = FallbackRecorder(
            self.conversation_start_init_ts, lambda: self.llm_latencies.turn_latencies
        )
        self.blocked_audio_events: list[dict] = []
        self._blocked_sequences: set = set()  # dedup: only record first block per sequence
        self._sent_audio_sequences: set = set()
        self._committed_assistant_sequences: set = set()
        # (turn_id, text) of the turn whose audio was last dispatched; the duplicate gate reads it.
        self._last_spoken_assistant = None
        # User utterance behind that turn — lets the gate tell a re-finalized ASR turn from a new
        # one the LLM happened to answer identically.
        self._last_spoken_user_input = None
        # (turn_id, text, fresh) of the turn being answered. fresh means nothing was in flight when
        # the caller's final arrived, so the reply answers new speech rather than regenerating one.
        self._pending_user_input = None

        self.task_config = task

        self.timezone = pytz.timezone(DEFAULT_TIMEZONE)
        self.language = DEFAULT_LANGUAGE_CODE
        self.synthesizer_voice_id = None
        self.synthesizer_model = None
        self.synthesizer_render_settings = ""
        self.synthesizer_pronunciation_key = None
        self.transfer_call_params = self.kwargs.get("transfer_call_params", None)

        if task["tools_config"].get("api_tools", None) is not None:
            self.kwargs["api_tools"] = task["tools_config"]["api_tools"]

        self.web_search_config = None
        web_search_raw = task["tools_config"].get("web_search")
        if web_search_raw:
            try:
                if hasattr(web_search_raw, "model_dump"):
                    web_search_raw = web_search_raw.model_dump()
                web_search_config = WebSearchConfig(**web_search_raw)
            except Exception as e:
                logger.error(f"Ignoring invalid web_search config: {e}")
                web_search_config = None
            if web_search_config and web_search_config.enabled:
                self.web_search_config = web_search_config
                self.kwargs["api_tools"] = _inject_web_search_tool(self.kwargs.get("api_tools"), web_search_config)
                logger.info(f"web_search tool active provider={web_search_config.provider}")

        # Speech-to-speech agents carry no llm_agent/transcriber/synthesizer at all.
        self.s2s_config = task["tools_config"].get("s2s")

        if (
            task["tools_config"].get("llm_agent")
            and task["tools_config"]["llm_agent"]["llm_config"].get("assistant_id", None) is not None
        ):
            self.kwargs["assistant_id"] = task["tools_config"]["llm_agent"]["llm_config"]["assistant_id"]

        logger.info(
            "doing task %s type=%s config_sha=%s",
            task_id,
            task.get("task_type"),
            get_md5_hash(repr(task))[:12],
        )
        self.task_id = task_id
        self.assistant_name = assistant_name
        self.tools = {}
        self.multilingual_prompts = {}
        self.websocket = ws
        self.context_data = context_data
        self.turn_based_conversation = turn_based_conversation
        self.enforce_streaming = kwargs.get("enforce_streaming", False)
        self.room_url = kwargs.get("room_url", None)
        self.is_web_based_call = kwargs.get("is_web_based_call", False)
        # The call's own length cap in seconds (an embeddable widget key's longest call), 0 when it has none.
        self.max_call_seconds = int(kwargs.get("max_call_seconds") or 0)
        # What the app asked for when it connected; only TRANSCRIPT_MODES stream a transcript.
        self.transcript_mode = kwargs.get("transcript_mode")
        # self.callee_silent = True
        # TODO check if we need to toggle this based on some config
        self.yield_chunks = False
        # Set up communication queues between processes
        self.audio_queue = asyncio.Queue()
        self.llm_queue = asyncio.Queue()
        self.synthesizer_queue = asyncio.Queue()
        self.transcriber_output_queue = asyncio.Queue()
        self.dtmf_queue = asyncio.Queue()
        self.event_queue = kwargs.get("event_queue") or asyncio.Queue()
        self.queues = {
            "dtmf": self.dtmf_queue,
            "events": self.event_queue,
            "transcriber": self.audio_queue,
            "llm": self.llm_queue,
            "synthesizer": self.synthesizer_queue,
        }
        self.pipelines = task["toolchain"]["pipelines"]
        self.textual_chat_agent = False
        if (
            task["toolchain"]["pipelines"][0] == "llm"
            and task["tools_config"]["llm_agent"]["agent_task"] == "conversation"
        ):
            self.textual_chat_agent = False

        # Assistant persistance stuff
        self.assistant_id = assistant_id
        self.run_id = kwargs.get("run_id")

        self.mark_event_meta_data = MarkEventMetaData()
        self.sampling_rate = 24000
        self.conversation_ended = False
        self.has_transfer = False
        self.hangup_triggered = False
        self.hangup_triggered_at = None
        self.hangup_decision_at = None
        self._hangup_processing = False
        self.dtmf_events: list[dict] = []
        self.non_fatal_llm_error_events: list[dict] = []
        self.non_fatal_synthesizer_error_events: list[dict] = []
        self._agent_end_timestamps: dict = {}
        self.hangup_message_queued = False
        self._end_of_conversation_in_progress = False
        self._end_call_in_progress = False
        self.interruptible_hangup_message = False
        self._hangup_interruptible_window = False
        self._hangup_cancelled = False
        self._end_call_tool_call_id = None
        self._end_call_hangup_task = None
        self._trunk_transfer_refused = False
        self._turn_audio_flushed = asyncio.Event()
        self._turn_audio_flushed.set()
        self.turn_audio_flush_claims = 0
        self._turn_eos_forwarded = False
        self.hangup_mark_event_timeout = 10

        # Prompts
        self.prompts, self.system_prompt = {}, {}
        self.input_parameters = input_parameters

        self.welcome_message_audio = self.kwargs.pop("welcome_message_audio", None)
        # Rate the backend synthesized the welcome at: 8000 for telephony (unchanged legacy
        # payloads too), 24000 for web calls so the first turn matches the full-band TTS.
        self.welcome_message_audio_sample_rate = int(self.kwargs.pop("welcome_message_audio_sample_rate", None) or 8000)

        self.welcome_message_delay = task.get("task_config", {}).get("welcome_message_delay", 0)
        # Pre-decode welcome audio for faster playback
        self.preloaded_welcome_audio = (
            base64.b64decode(self.welcome_message_audio) if self.welcome_message_audio else None
        )
        # Cached welcome PCM may be below the raw-PCM output rate (web/freeswitch play at 24kHz), so
        # upsample or the first audio is pitched; already-24kHz welcomes pass through. Memoized per
        # welcome (welcome_pcm_upsampled) so this resample runs once, not in every call's __init__ —
        # otherwise a burst of concurrent calls spikes CPU on the event loop.
        is_freeswitch_output = (task.get("tools_config", {}).get("output") or {}).get(
            "provider"
        ) == TelephonyProvider.FREESWITCH.value
        if (
            (self.is_web_based_call or is_freeswitch_output)
            and self.preloaded_welcome_audio
            and self.welcome_message_audio_sample_rate != WEBCALL_TTS_SAMPLE_RATE
        ):
            self.preloaded_welcome_audio = welcome_pcm_upsampled(
                self.welcome_message_audio, WEBCALL_TTS_SAMPLE_RATE, self.welcome_message_audio_sample_rate
            )
        self.observable_variables = {}
        self.output_handler_set = False
        # IO HANDLERS
        if task_id == 0:
            if self.is_web_based_call:
                self.task_config["tools_config"]["input"]["provider"] = "default"
                self.task_config["tools_config"]["output"]["provider"] = "default"

            self.default_io = self.task_config["tools_config"]["output"]["provider"] == "default"
            self.observable_variables["agent_hangup_observable"] = ObservableVariable(False)
            self.observable_variables["agent_hangup_observable"].add_observer(self.agent_hangup_observer)

            self.observable_variables["final_chunk_played_observable"] = ObservableVariable(False)
            self.observable_variables["final_chunk_played_observable"].add_observer(self.final_chunk_played_observer)

            if self.is_web_based_call:
                self.observable_variables["init_event_observable"] = ObservableVariable(None)
                self.observable_variables["init_event_observable"].add_observer(self.handle_init_event)

            self.__setup_input_handlers(turn_based_conversation, input_queue)
        self.__setup_output_handlers(turn_based_conversation, output_queue)
        self.tts_audio_monitor = TtsAudioMonitor(self.sampling_rate)

        self.first_message_task_new = asyncio.create_task(self.message_task_new())

        self.conversation_history = ConversationHistory(conversation_history)
        self.conversation_history.current_node = self.graph_node
        self.label_flow = []

        # Setup IO SERVICE, TRANSCRIBER, LLM, SYNTHESIZER
        self.llm_task = None
        self.eager_llm_task = None
        self.eager_history_snapshot = None
        self.eager_meta_info = None
        # Resolved when the early turn settles: whether its reply may run a tool.
        self.eager_tool_allowed = None
        self.llm_queue_task = None
        self.chat_watchdog_task = None
        self._chat_turn_in_flight = False
        self._chat_last_activity_ts = time.time()
        self._chat_transfer_declined = False
        self.execute_function_call_task = None
        # Set while a tool call executes so a parallel LID switch won't truncate it.
        self.function_call_in_flight = False
        # Set until that tool's answer is in the history and its follow-up begins.
        self.tool_answer_pending = False
        self.synthesizer_tasks = []
        self.synthesizer_task = None
        self._component_error = None
        self.component_error_event = None
        self._error_logged = False
        self.synthesizer_monitor_task = None
        self.dtmf_task = None
        self.event_listener_task = None

        # state of conversation
        self.current_request_id = None
        self.previous_request_id = None
        self.llm_rejected_request_ids = set()
        self.llm_processed_request_ids = set()
        self.buffers = []
        self.should_respond = False
        self.last_response_time = time.time()
        self.consider_next_transcript_after = time.time()
        self.llm_response_generated = False
        self.response_in_pipeline = False
        self._synthesis_awaiting_first_audio = False
        self._response_turn_id = 0
        self._turn_msg_map = {}  # turn_id → assistant message dict ref in _messages
        self._pending_assistant_history = {}  # sequence_id -> {content, turn_id, response_uid}
        # response_uid -> the text the synthesizer rendered before a request of that reply failed
        self._rendered_before_failure = {}

        # Language detection
        self.language_detector = LanguageDetector(self.task_config["task_config"], run_id=self.run_id)
        self.language_injection_mode = self.task_config["task_config"].get("language_injection_mode")
        self.language_instruction_template = self.task_config["task_config"].get("language_instruction_template")

        # Call conversations
        self.call_sid = None
        self.stream_sid = None

        # metering
        # Non-streaming transcription bills per result; streaming usage is read from the transcriber.
        self.http_transcriber_duration = 0
        self.synthesizer_characters = 0
        self.expressive_tags = False
        self.ended_by_assistant = False
        self._caller_on_line_at_hangup = False
        # False until the caller's own words land in conversation history as a user turn.
        # Synthetic user turns (silence nudges, injected prompts) deliberately do not set it,
        # so a call where only the agent ever spoke stays False.
        self.user_spoke = False
        self.start_time = time.time()
        # Time an s2s teardown spent after the hangup waiting on the model, kept out of the billed length.
        self._s2s_hangup_wait_s = 0.0

        # Tasks
        self.extracted_data = None
        self.summarized_data = None
        self.stream = self.task_config["tools_config"]["synthesizer"] is not None and streams_pipeline(
            self.turn_based_conversation, self.enforce_streaming
        )

        self.is_local = False
        self.llm_config = None
        self.agent_type = None

        self.llm_config_map = {}
        self.llm_agent_map = {}
        if self.__is_multiagent():
            for agent, config in self.task_config["tools_config"]["llm_agent"]["llm_config"]["agent_map"].items():
                self.llm_config_map[agent] = config.copy()
                self.llm_config_map[agent]["buffer_size"] = self.task_config["tools_config"]["synthesizer"][
                    "buffer_size"
                ]
        else:
            if self.task_config["tools_config"].get("llm_agent") is not None:
                if self.__is_knowledgebase_agent():
                    self.llm_agent_config = self.task_config["tools_config"]["llm_agent"]
                    self.llm_config = {
                        "model": self.llm_agent_config["llm_config"]["model"],
                        "max_tokens": self.llm_agent_config["llm_config"]["max_tokens"],
                        "provider": self.llm_agent_config["llm_config"]["provider"],
                        "buffer_size": self.task_config["tools_config"]["synthesizer"].get("buffer_size"),
                        "temperature": self.llm_agent_config["llm_config"]["temperature"],
                    }
                elif self.__is_graph_agent():
                    self.llm_agent_config = self.task_config["tools_config"]["llm_agent"]
                    self.llm_config = {
                        "model": self.llm_agent_config["llm_config"]["model"],
                        "max_tokens": self.llm_agent_config["llm_config"]["max_tokens"],
                        "provider": self.llm_agent_config["llm_config"]["provider"],
                        "buffer_size": self.task_config["tools_config"]["synthesizer"].get("buffer_size"),
                        "temperature": self.llm_agent_config["llm_config"]["temperature"],
                    }
                else:
                    agent_type = self.task_config["tools_config"]["llm_agent"].get("agent_type", None)
                    if not agent_type:
                        self.llm_agent_config = self.task_config["tools_config"]["llm_agent"]
                    else:
                        self.llm_agent_config = self.task_config["tools_config"]["llm_agent"]["llm_config"]

                    self.llm_config = {
                        "model": self.llm_agent_config["model"],
                        "max_tokens": self.llm_agent_config["max_tokens"],
                        "provider": self.llm_agent_config["provider"],
                        "temperature": self.llm_agent_config["temperature"],
                    }

                for key in REASONING_SETTINGS:
                    if key in self.llm_agent_config:
                        self.llm_config[key] = self.llm_agent_config[key]

                if self.llm_agent_config.get("use_responses_api") or any(
                    p in self.llm_config.get("model", "") for p in RESPONSES_API_MODEL_PREFIXES
                ):
                    self.llm_config["use_responses_api"] = True

                if self.llm_agent_config.get("compact_threshold"):
                    self.llm_config["compact_threshold"] = self.llm_agent_config["compact_threshold"]

        # Output stuff
        self.output_task = None
        self.client_events_task = None
        self.buffered_output_queue = asyncio.Queue()

        # Memory
        self.cache = cache

        # Initialize InterruptionManager with defaults (will be reconfigured for task_id == 0)
        self.interruption_manager = InterruptionManager()

        # setup request logs
        self.request_logs = []

        # Stores structured API call records for dashboard/backend persistence.
        self.function_tool_api_call_details = []
        # Records every language switch — manual tool call (legacy) or LLM-driven
        # (triggered_by="lid_llm") — used post-call for precision / latency analysis.
        self.language_switch_events: list[dict] = []
        # Debounce for overlapped finals: one regen per merged utterance, not per fragment.
        self.regen_settle_task = None
        self.regen_settle_payload = None
        # Legacy-flow handoff state (populated by __inject_switch_language_tool
        # when the LLM-driven switch flow is NOT enabled for this call).
        self.switch_handoff_messages = {}
        self.agent_names = {}
        # Dedicated LLM that decides language switches from the unbiased detector
        # transcript. Set up in __setup_transcriber only for gated multilingual agents.
        self.language_switcher = None
        # Text chats: Jev on each typed message (set in __setup_text_chat), the earlier messages it weighs as
        # (language, seconds, switched) like voice turns, how replies write the language, and the decision records.
        self.chat_language_switcher = None
        self._chat_lid_turns: list[tuple] = []
        self._chat_reply_script = None
        self._chat_lid_events: list[dict] = []
        # Serializes switch decisions so overlapping turns can't interleave two
        # switch+follow-up sequences. Background-only: the caller-facing pipeline
        # (ASR -> main LLM -> TTS) never waits on this lock.
        self.language_switch_lock = asyncio.Lock()
        # Copy of the most recent turn's meta_info — template for the idle-flush
        # fallback's follow-up generation, where no main turn (and thus no meta_info)
        # exists because the locked ASR couldn't decode the caller's speech.
        self._last_turn_meta_info = None
        self._lid_idle_watcher_task = None
        # Handoff clips pre-rendered per language on that language's OWN voice (text and
        self.handoff_audio_cache = {}
        self.handoff_prewarm_task = None
        # Voice digest per synthesizer pool label (None for a single synthesizer), keying stored fixed-line clips.
        self.fixed_line_voices = {}
        # Message categories whose configured text is the same on every call, so its clip can be stored.
        self.fixed_line_categories = set()
        # In-flight speculative follow-up generation;
        # single slot is safe because decisions are serialized by language_switch_lock.
        self._spec_followup_task = None
        self.transfer_call_events: list[dict] = []
        self.hangup_cancel_events: list[dict] = []
        self.hangup_task = None

        self.conversation_config = None
        self.chat_first_turn = ChatFirstTurn.WELCOME
        # A chat that opens with the LLM or with nothing never starts this task; teardown still reads it.
        self.first_message_task = None

        if task_id == 0:
            # An S2S task carries no synthesizer block; its voice lives on the s2s config.
            synthesizer_config = self.task_config["tools_config"].get("synthesizer") or {}
            provider_config = synthesizer_config.get("provider_config") or {}
            self.synthesizer_voice = provider_config.get("voice")
            self.hangup_detail = None
            self.end_call_primary = False  # set below if task_config opts in

            self.handle_accumulated_message_task = None
            # self.initial_silence_task = None
            self.hangup_task = None
            self.transcriber_task = None
            self.output_chunk_size = 16384 if self.sampling_rate == 24000 else 4096  # 0.5 second chunk size for calls
            # For nitro
            self.nitro = True
            self.conversation_config = task.get("task_config", {})
            logger.info("Conversation config %s", scalar_fields(self.conversation_config))
            self.chat_first_turn = chat_first_turn_of(
                self.conversation_config,
                (self.task_config["tools_config"].get("llm_agent") or {}).get("agent_type", "simple_llm_agent"),
            )

            # Enable DTMF flow
            dtmf_enabled = self.conversation_config.get("dtmf_enabled", False)
            # An s2s task starts its own consumer in _run_s2s_conversation. Starting this one
            # too would race it for the same queue, and this one wins by being first: the
            # digits get injected into the transcriber/LLM pipeline an s2s agent does not have.
            if dtmf_enabled and not self.__is_s2s():
                self.tools["input"].is_dtmf_active = True
                self.dtmf_task = asyncio.create_task(self.inject_digits_to_conversation())

            self.trigger_user_online_message_after = self.conversation_config.get(
                "trigger_user_online_message_after", DEFAULT_USER_ONLINE_MESSAGE_TRIGGER_DURATION
            )
            self.check_if_user_online = self.conversation_config.get("check_if_user_online", True)
            self.check_user_online_message_config = self.conversation_config.get(
                "check_user_online_message", DEFAULT_USER_ONLINE_MESSAGE
            )
            if not has_template_variables(self.check_user_online_message_config):
                self.fixed_line_categories.add(IS_USER_ONLINE_MESSAGE)
            self.user_online_message_in_llm_history = self.conversation_config.get(
                "user_online_message_in_llm_history", False
            )
            if self.check_user_online_message_config and self.context_data:
                if isinstance(self.check_user_online_message_config, dict):
                    self.check_user_online_message_config = {
                        lang: update_prompt_with_context(msg, self.context_data, lang)
                        for lang, msg in self.check_user_online_message_config.items()
                    }
                else:
                    self.check_user_online_message_config = update_prompt_with_context(
                        self.check_user_online_message_config, self.context_data
                    )

            self.kwargs["process_interim_results"] = (
                "true" if self.conversation_config.get("optimize_latency", False) is True else "false"
            )

            # for long pauses and rushing
            if self.conversation_config is not None:
                # TODO need to get this for azure - for azure the subtraction would not happen
                # No transcriber on an S2S task: the provider owns endpointing.
                self.minimum_wait_duration = (self.task_config["tools_config"].get("transcriber") or {}).get(
                    "endpointing"
                )
                self.last_spoken_timestamp = time.time() * 1000
                self.incremental_delay = self.conversation_config.get("incremental_delay", 100)

                # Cut conversation
                self.hang_conversation_after = self.conversation_config.get("hangup_after_silence", 10)
                self.last_transmitted_timestamp = 0

                self.use_fillers = (
                    self.conversation_config.get("use_fillers", False) and not self.turn_based_conversation
                )
                self.use_llm_to_determine_hangup = self.conversation_config.get("hangup_after_LLMCall", False)
                self.check_for_completion_prompt = None
                if self.use_llm_to_determine_hangup:
                    self.check_for_completion_prompt = self.conversation_config.get("call_cancellation_prompt", None)
                    if not self.check_for_completion_prompt:
                        self.check_for_completion_prompt = CHECK_FOR_COMPLETION_PROMPT
                    self.check_for_completion_prompt += """
                        Respond only in this JSON format:
                            {{
                              "hangup": "Yes" or "No"
                            }}
                    """

                self.call_hangup_message_config = self.conversation_config.get("call_hangup_message", None)
                if not has_template_variables(self.call_hangup_message_config):
                    self.fixed_line_categories.add("agent_hangup")
                if self.call_hangup_message_config and self.context_data and not self.is_web_based_call:
                    if isinstance(self.call_hangup_message_config, dict):
                        self.call_hangup_message_config = {
                            lang: update_prompt_with_context(msg, self.context_data)
                            for lang, msg in self.call_hangup_message_config.items()
                        }
                    else:
                        self.call_hangup_message_config = update_prompt_with_context(
                            self.call_hangup_message_config, self.context_data
                        )
                self.interruptible_hangup_message = self.conversation_config.get("interruptible_hangup_message", False)

                self.check_for_completion_llm = os.getenv("CHECK_FOR_COMPLETION_LLM")

                cancellation_prompt = self.conversation_config.get("call_cancellation_prompt")
                end_call_description = (
                    (
                        f"End the current call. Always say your goodbye message before calling this function.\n"
                        f"Criteria for when to end: {cancellation_prompt}"
                    )
                    if cancellation_prompt
                    else None
                )

                if self.__is_s2s():
                    # The end_call result asks for the goodbye, so asking for one here too
                    # would have the model say it twice.
                    end_call_description = (
                        "End the current call. Do not say goodbye before calling this "
                        "function; you will be prompted to say it afterwards."
                        + (f"\nCriteria for when to end: {cancellation_prompt}" if cancellation_prompt else "")
                    )

                self.end_call_primary = (
                    self.conversation_config.get("end_call_tool_mode") in ("primary", "primary_with_shadow_hangup")
                    and self.use_llm_to_determine_hangup
                    and cancellation_prompt
                )
                if self.end_call_primary:
                    self.kwargs["api_tools"] = _inject_end_call_tool(
                        self.kwargs.get("api_tools"),
                        scope=ToolScope.GLOBAL,
                        nodes=[],
                        description=end_call_description,
                    )
                    logger.info("end_call tool active as primary hangup")
                elif self.__is_graph_agent():
                    # a node opting in via function_call="end_call" needs the tool regardless of the hangup toggle;
                    # a static node never runs a model, so it never needs it
                    llm_config = self.task_config["tools_config"]["llm_agent"].get("llm_config", {}) or {}
                    end_call_nodes = [
                        n.get("id")
                        for n in (llm_config.get("nodes") or [])
                        if n.get("function_call") == END_CALL_FUNCTION_PREFIX
                        and n.get("id")
                        and n.get("node_type") != NodeType.STATIC
                    ]
                    if end_call_nodes:
                        self.kwargs["api_tools"] = _inject_end_call_tool(
                            self.kwargs.get("api_tools"),
                            scope=ToolScope.NODE,
                            nodes=end_call_nodes,
                            description=end_call_description,
                        )
                        logger.info(f"end_call tool injected node-scoped on nodes={end_call_nodes}")

                # Voicemail detection (time-based)
                output_tool_available = (
                    "output" in self.tools
                    and self.tools["output"]
                    and self.tools["output"].requires_custom_voicemail_detection()
                )
                self.voicemail_handler = VoicemailHandler(self, self.conversation_config, output_tool_available)

                self.time_since_last_spoken_human_word = 0

                self.repeat_after_silence_seconds = None
                # explicit None check: 0 is a valid value that turns re-prompts off
                self.max_silence_repeats = self.conversation_config.get("max_silence_repeats")
                if self.max_silence_repeats is None:
                    self.max_silence_repeats = DEFAULT_MAX_SILENCE_REPEATS
                self._silence_repeats_sent = 0

                # Handling accidental interruption
                self.number_of_words_for_interruption = self.conversation_config.get(
                    "number_of_words_for_interruption", 3
                )
                # Call-level value a node without its own override inherits.
                self.default_number_of_words_for_interruption = self.number_of_words_for_interruption
                self.asked_if_user_is_still_there = False  # Used to make sure that if user's phrase qualifies as acciedental interruption, we don't break the conversation loop
                self.started_transmitting_audio = False
                self.accidental_interruption_phrases = set(ACCIDENTAL_INTERRUPTION_PHRASES)
                # self.interruption_backoff_period = 1000 #conversation_config.get("interruption_backoff_period", 300) #this is the amount of time output loop will sleep before sending next audio
                self.allow_extra_sleep = False  # It'll help us to back off as soon as we hear interruption for a while

                # Initialize InterruptionManager to centralize interruption logic
                self.interruption_manager = InterruptionManager(
                    number_of_words_for_interruption=self.number_of_words_for_interruption,
                    accidental_interruption_phrases=ACCIDENTAL_INTERRUPTION_PHRASES,
                    incremental_delay=self.incremental_delay,
                    minimum_wait_duration=self.minimum_wait_duration,
                )

                # Backchanneling presets are keyed on a synthesizer voice, which s2s has none of.
                self.should_backchannel = self.conversation_config.get("backchanneling", False) and not self.__is_s2s()
                self.backchanneling_task = None
                self.backchanneling_start_delay = self.conversation_config.get("backchanneling_start_delay", 5)
                self.backchanneling_message_gap = self.conversation_config.get(
                    "backchanneling_message_gap", 2
                )  # Amount of duration co routine will sleep
                if self.should_backchannel and not turn_based_conversation and task_id == 0:
                    logger.info(f"Should backchannel")
                    self.backchanneling_audios = f"{kwargs.get('backchanneling_audio_location', os.getenv('BACKCHANNELING_PRESETS_DIR'))}/{self.synthesizer_voice.lower()}"
                    # self.num_files = list_number_of_wav_files_in_directory(self.backchanneling_audios)
                    try:
                        self.filenames = get_file_names_in_directory(self.backchanneling_audios)
                        logger.info(f"Backchanneling audio location {self.backchanneling_audios}")
                    except Exception as e:
                        logger.error(f"Something went wrong an putting should backchannel to false {e}")
                        self.should_backchannel = False
                else:
                    self.backchanneling_audio_map = []
                # Agent welcome message
                if "agent_welcome_message" in self.kwargs:
                    logger.info(f"Agent welcome message: {self.kwargs['agent_welcome_message']}")
                    self.first_message_task = None
                    self.transcriber_message = ""

                # Discard pre-welcome utterance
                self.discard_pre_welcome_utterance = self.conversation_config.get(
                    "discard_pre_welcome_utterance", False
                )
                self._speech_started_before_welcome = False
                # Set per call for granted accounts: speech over the welcome is answered once it ends.
                self.answer_speech_over_welcome = (
                    bool(self.conversation_config.get("answer_speech_over_welcome"))
                    and not self.discard_pre_welcome_utterance
                )
                if self.conversation_config.get("answer_speech_over_welcome") and self.discard_pre_welcome_utterance:
                    logger.info("Speech over the welcome stays dropped: the agent discards it")
                # Clear while a sentence the caller began over the welcome waits for its final or utterance end.
                self._welcome_sentence_ended = asyncio.Event()
                self._welcome_sentence_ended.set()
                # Speech over the welcome is still gathered into one turn, until __answer_speech_over_welcome takes it.
                self._collecting_welcome_speech = False
                self._held_welcome_meta = None

        # setting transcriber and synthesizer in parallel
        if self.__is_s2s():
            self.__setup_s2s()
        elif self.turn_based_conversation:
            # Text chat: no speech legs at all, so no STT/TTS key, connection or failure can reach a chat.
            self.__setup_text_chat(self.llm_config)
        else:
            self.__setup_transcriber()
            if self.tools.get("transcriber") is not None:
                self.tools["transcriber"].set_agent_context_source(self.conversation_history.last_assistant_content)
            self.__setup_synthesizer(self.llm_config)
            if not self.turn_based_conversation and task_id == 0:
                self.synthesizer_monitor_task = asyncio.create_task(self.tools["synthesizer"].monitor_connection())

        # Language switching, gated per call by the LANGUAGE_SWITCH feature flag
        # (tools_config["llm_language_switch"], see __language_switch_enabled):
        #   enabled  → dedicated Switch LLM driven by the unbiased Saaras v4
        #              detector (handle_language_switch); the main LLM carries
        #              no switch tool.
        #   disabled → legacy flow: switch_language tool on the main LLM + the
        #              pool's per-segment LID heuristic (master behavior).
        # Handoff messages are consumed by BOTH flows (legacy: before the tool
        # switch; new: played to cover the switch → follow-up generation gap).
        self.switch_handoff_messages = self.task_config.get("tools_config", {}).get("switch_handoff_messages") or {}
        self.agent_names = self.task_config.get("tools_config", {}).get("agent_names") or {}
        # LEGACY FLOW ONLY, matching the design comment above: with the Switch LLM enabled the
        # judge is the single switching authority. Injecting the tool alongside it made the main
        # LLM a second, competing switcher deciding from main-ASR text — which mis-scripts foreign
        # speech precisely when switching matters (QA 5765dd9f: tool switched to 'ta' from
        # Tamil-rendered text while the unbiased detector heard 'te'), and its silent history-side
        # races produced unexplained "Already speaking in X" tool responses in every QA round.
        # judge_dead: no API key resolved — re-inject the legacy tool so a flagged agent
        # keeps SOME switch path instead of a judge that fails every decide.
        judge_dead = self.language_switcher is not None and not getattr(self.language_switcher, "has_credentials", True)
        if not self.__language_switch_enabled() or judge_dead:
            if judge_dead:
                logger.warning(
                    "LanguageSwitcher has no resolvable API key — injecting the legacy switch_language "
                    "tool as the fallback switch path for this call"
                )
            self.__inject_switch_language_tool()

        # Only simple and knowledge-base agents get update_memory; graph agents carry values node to node.
        self.call_memory = None
        # Optional callback, called with the whole memory after each change.
        self.on_memory_update = self.kwargs.get("on_memory_update")
        self._memory_write_tasks = set()
        llm_agent = self.task_config["tools_config"].get("llm_agent") or {}
        memory_variables = (llm_agent.get("llm_config") or {}).get("memory_variables")
        if (
            memory_variables
            and self._is_conversation_task()
            and llm_agent.get("agent_type", "simple_llm_agent") in ("simple_llm_agent", "knowledgebase_agent")
        ):
            if UPDATE_MEMORY_FUNCTION_NAME in ((self.kwargs.get("api_tools") or {}).get("tools_params") or {}):
                logger.warning("memory_variables ignored: the agent already has its own update_memory tool")
            else:
                try:
                    variables = [MemoryVariable.model_validate(variable).model_dump() for variable in memory_variables]
                except Exception as e:
                    logger.error(f"Ignoring invalid memory_variables: {e}")
                    variables = None
                if variables:
                    self.call_memory = CallMemory(variables)
                    self.kwargs["api_tools"] = _inject_update_memory_tool(
                        self.kwargs.get("api_tools"), self.call_memory.tool_definition()
                    )
                    logger.info(f"update_memory tool active keys={list(self.call_memory.variables)}")

        # # setting llm
        # llm = self.__setup_llm(self.llm_config)
        # # Setup tasks
        # self.__setup_tasks(llm)

        # setting llm
        self.opening_node = None
        if self.llm_config is not None:
            agent_type = self.llm_agent_config.get("agent_type", "simple_llm_agent")
            # Graph and knowledge-base agents build their own LLM; one built here would never be used or closed.
            builds_own_llm = self.task_config["task_type"] == "conversation" and agent_type in (
                "graph_agent",
                "knowledgebase_agent",
            )
            llm = None if builds_own_llm else self.__setup_llm(self.llm_config, task_id)
            if agent_type == "simple_llm_agent" and self._is_conversation_task():
                llm = self.__with_llm_fallbacks(llm)
            # Setup tasks
            agent_params = {"llm": llm, "agent_type": agent_type}
            self.__setup_tasks(**agent_params)
            self._arm_opening_node()

        elif self.__is_multiagent():
            # Setup task for multiagent conversation
            for agent in self.task_config["tools_config"]["llm_agent"]["llm_config"]["agent_map"]:
                if "routes" in self.llm_config_map[agent]:
                    del self.llm_config_map[agent]["routes"]  # Remove routes from here as it'll create conflict ahead
                llm = self.__setup_llm(self.llm_config_map[agent])
                agent_type = self.llm_config_map[agent].get("agent_type", "simple_llm_agent")
                logger.info(f"Getting response for {llm} and agent type {agent_type} and {agent}")
                agent_params = {"llm": llm, "agent_type": agent_type}
                llm_agent = self.__setup_tasks(**agent_params)
                self.llm_agent_map[agent] = llm_agent

        elif self.task_config["task_type"] == "webhook":
            if "webhookURL" in self.task_config["tools_config"]["api_tools"]:
                webhook_url = self.task_config["tools_config"]["api_tools"]["webhookURL"]
            else:
                webhook_url = self.task_config["tools_config"]["api_tools"]["tools_params"]["webhook"]["url"]
            logger.info(f"Webhook URL {redacted_url(webhook_url)}")
            self.tools["webhook_agent"] = WebhookAgent(webhook_url=webhook_url)

    @staticmethod
    def _sanitize_api_call_headers(headers):
        if not isinstance(headers, dict):
            return headers

        redacted_headers = {}
        sensitive_keys = {"authorization", "proxy-authorization", "x-api-key", "api-key"}
        for key, value in headers.items():
            if str(key).lower() in sensitive_keys:
                redacted_headers[key] = "<redacted>"
            else:
                redacted_headers[key] = value
        return redacted_headers

    def _stamp_llm_latency_dict(
        self,
        latency_dict: dict,
        meta_info: dict,
        actual_input_tokens,
        actual_output_tokens,
        actual_reasoning_tokens,
        actual_cached_tokens,
        response_text: str | None = None,
    ) -> None:
        """Stamp observability fields onto an LLM turn latency dict.

        Called from both the function-call and regular-text branches of
        __do_llm_generation so the two paths stay in sync automatically.
        """
        latency_dict["turn_id"] = meta_info.get("turn_id")
        latency_dict["llm_start_ms"] = (
            round(meta_info.get("llm_start_time", 0) * 1000 - self.conversation_start_init_ts, 2)
            if meta_info.get("llm_start_time")
            else None
        )
        _t = self.tools.get("transcriber")
        if hasattr(_t, "transcribers") and hasattr(_t, "active_label"):
            _t = _t.transcribers.get(_t.active_label, _t)
        # The ASR turn the stub saw when the call started: by completion the caller may have spoken again.
        stub = self.llm_latency_row(meta_info.get("sequence_id"))
        latency_dict["asr_turn_id"] = (
            stub["asr_turn_id"] if stub is not None and "asr_turn_id" in stub else getattr(_t, "turn_counter", None)
        )
        latency_dict["model"] = self.llm_model_label(meta_info)
        latency_dict["input_tokens"] = actual_input_tokens
        latency_dict["output_tokens"] = actual_output_tokens
        latency_dict["reasoning_tokens"] = actual_reasoning_tokens
        latency_dict["cached_tokens"] = actual_cached_tokens
        if response_text:
            latency_dict["response_text"] = response_text.strip()

    def llm_latency_row(self, sequence_id):
        """The latest LLM turn row for sequence_id, None when there is none."""
        return next(
            (row for row in reversed(self.llm_latencies.turn_latencies) if row.get("sequence_id") == sequence_id),
            None,
        )

    def llm_model_label(self, meta_info):
        """The model that served the generation: a graph node's own when it has one, else the agent's."""
        return meta_info.get(NODE_LLM_MODEL) or (self.llm_config.get("model") if self.llm_config else None)

    def stamp_llm_cancelled(self, meta_info):
        """Stamp the cancellation on the generation's row, so a hung or cut-off call reads apart from a running one."""
        row = self.llm_latency_row(meta_info.get("sequence_id"))
        if row is not None:
            row["cancelled_at_ms"] = round(time.time() * 1000 - self.conversation_start_init_ts, 2)
            row["model"] = self.llm_model_label(meta_info)

    def unheard_caller_speech(self):
        """Caller speech the ASR heard start but returned no words for: start_ms, end_ms (None when unknown)
        and provider, on the call clock."""
        return [
            to_call_relative_ms(dict(event), self.conversation_start_init_ts)
            for event in self.tools["transcriber"].speech_without_transcript_events
        ]

    @staticmethod
    def _extract_api_call_runtime_args(resp):
        excluded_keys = {"model_response", "textual_response"}
        return {key: copy.deepcopy(value) for key, value in resp.items() if key not in excluded_keys}

    def _build_call_context(self):
        """Common call-state fields included in the pre-call webhook payload.

        These mirror the identifiers carried by the platform's customer-facing
        call-state event webhooks (execution_id/agent_id/provider/numbers) — NOT the
        transfer-specific or internal fields (call_sid/stream_sid are excluded there).
        """
        recipient_data = (self.context_data or {}).get("recipient_data") or {}
        return {
            "execution_id": self.run_id,
            "agent_id": self.assistant_id,
            "provider": self.tools["input"].io_provider,
            "from_number": recipient_data.get("from_number"),
            "to_number": recipient_data.get("to_number"),
        }

    def fire_pre_call_webhook(self, webhook_url, called_fun, arguments, meta_info, webhook_param=None, tool_call_id=""):
        """Fire-and-forget pre-call webhook before the tool's main request runs.

        ``params`` = the ``pre_call_webhook_param`` template substituted with the LLM args
        (else empty). Two delivery modes:
          * If ``PRE_CALL_WEBHOOK_DISPATCH_URL`` is set, POST {execution_id, webhook_url,
            params} to it; the backend enriches with the full execution record + params and
            forwards to the customer's webhook_url.
          * Otherwise (fallback), POST directly to the customer's webhook_url with
            params + the common call-state fields.
        Never blocks or fails the main tool call: background task, errors swallowed.
        """
        llm_args = copy.deepcopy(arguments)

        # Default missing %(name)s placeholders to "" so one absent field doesn't crash the
        # whole substitution and wipe the payload.
        params = {}
        if webhook_param:
            template_str = webhook_param if isinstance(webhook_param, str) else json.dumps(webhook_param)
            substitution_args = {name: "" for name in re.findall(r"%\((\w+)\)s", template_str)}
            substitution_args.update(llm_args)
            try:
                prepared = prepare_api_request(webhook_param, None, None, arguments=substitution_args)
                if prepared.get("api_params") is not None:
                    params = prepared["api_params"]
            except Exception as exc:
                logger.warning(f"pre_call_webhook_param substitution failed: {exc}")

        dispatch_url = os.getenv("PRE_CALL_WEBHOOK_DISPATCH_URL")
        if dispatch_url:
            # Backend dispatch: it fetches the execution record and merges params.
            target_url = dispatch_url
            payload = {"execution_id": self.run_id, "webhook_url": webhook_url, "params": params}
        else:
            # Fallback: post directly to the customer URL with params + common call-state fields.
            target_url = webhook_url
            payload = {**params, **self._build_call_context()}

        # Record in function_tool_api_call_details so the pre-call webhook lands in the
        # same per-call S3 record as the other API/tool calls.
        webhook_tool_name = f"{called_fun}:pre_call_webhook"
        api_call_detail = self._start_api_call_detail(
            called_fun=webhook_tool_name,
            url=target_url,
            method="POST",
            param=None,
            headers={"Content-Type": "application/json"},
            meta_info=meta_info,
            runtime_args={"tool_call_id": tool_call_id},
            request_body=json.dumps(payload),
            api_params=payload,
        )

        async def send():
            try:
                # ``target_url`` is user-controlled only on the direct fallback path;
                # the dispatch URL is operator-set env config and may be internal.
                connector = None
                if not dispatch_url:
                    await validate_outbound_url(target_url)
                    connector = outbound_connector(target_url)
                convert_to_request_log(
                    str(payload),
                    meta_info,
                    None,
                    LogComponent.FUNCTION_CALL,
                    direction=LogDirection.REQUEST,
                    run_id=self.run_id,
                    tool_name=webhook_tool_name,
                )
                async with aiohttp.ClientSession(
                    connector=connector, timeout=aiohttp.ClientTimeout(total=10)
                ) as session:
                    # allow_redirects=False: a redirect hop is not re-validated and would
                    # reopen the SSRF path past the pre-flight check above.
                    headers = operator_callback_headers() if dispatch_url else None
                    async with session.post(
                        target_url, json=payload, headers=headers, allow_redirects=False
                    ) as response:
                        response_text = await read_response_text(response)
                        logger.info(f"pre_call_webhook response ({response.status}): {len(response_text)} characters")
                        convert_to_request_log(
                            str(response_text),
                            meta_info,
                            None,
                            LogComponent.FUNCTION_CALL,
                            direction=LogDirection.RESPONSE,
                            run_id=self.run_id,
                            tool_name=webhook_tool_name,
                        )
                        self._finalize_api_call_detail(
                            api_call_detail,
                            response=response_text,
                            status_code=response.status,
                            content_type=response.headers.get("Content-Type"),
                        )
            except SSRFError as exc:
                # The reason names the resolved address; the recorded detail is shown to the customer.
                logger.warning(f"pre_call_webhook to {redacted_url(target_url)} blocked: {exc}")
                self._finalize_api_call_detail(api_call_detail, error="blocked by outbound URL policy")
            except Exception as exc:
                logger.warning(f"pre_call_webhook to {redacted_url(target_url)} failed (ignored): {redact_urls(exc)}")
                self._finalize_api_call_detail(api_call_detail, error=exc)

        # Keep a strong reference so the task isn't garbage-collected before the POST
        # finishes (the loop only holds a weak ref); drop it once done. Lazy-init the set
        # so this never depends on __init__ (robust to merge churn).
        if not hasattr(self, "background_tasks"):
            self.background_tasks = set()
        task = asyncio.create_task(send())
        self.background_tasks.add(task)
        task.add_done_callback(self.background_tasks.discard)

    def _start_api_call_detail(
        self,
        *,
        called_fun,
        url,
        method,
        param,
        headers,
        meta_info,
        runtime_args,
        request_body=None,
        api_params=None,
    ):
        api_call_detail = {
            "tool_name": called_fun,
            "tool_call_id": runtime_args.get("tool_call_id", ""),
            "url": url,
            "method": method.upper() if isinstance(method, str) else method,
            "request_template": cap_tool_payload(param, "request_template"),
            "request_body": cap_tool_payload(request_body, "request_body"),
            "request_params": cap_tool_payload(
                api_params if api_params is not None else runtime_args, "request_params"
            ),
            "runtime_args": cap_tool_payload(runtime_args, "runtime_args"),
            "headers": self._sanitize_api_call_headers(copy.deepcopy(headers)),
            "meta": {
                "request_id": meta_info.get("request_id"),
                "sequence_id": meta_info.get("sequence_id"),
                "turn_id": meta_info.get("turn_id"),
            },
            "started_at": datetime.now().isoformat(),
            "status": "pending",
            "response_status_code": None,
            "response_content_type": None,
            "response_body": None,
            "response_json": None,
        }
        self.function_tool_api_call_details.append(api_call_detail)
        return api_call_detail

    @staticmethod
    def _finalize_api_call_detail(api_call_detail, response=None, status_code=None, content_type=None, error=None):
        if api_call_detail is None:
            return

        completed_at = datetime.now()
        api_call_detail["completed_at"] = completed_at.isoformat()
        api_call_detail["latency_ms"] = None
        started_at = api_call_detail.get("started_at")
        if started_at:
            try:
                started_at_dt = datetime.fromisoformat(started_at)
                api_call_detail["latency_ms"] = round((completed_at - started_at_dt).total_seconds() * 1000, 2)
            except ValueError:
                logger.warning(f"Could not compute api call latency from started_at={started_at}")
        if error is not None:
            api_call_detail["status"] = "error"
            api_call_detail["error"] = str(error)
        else:
            api_call_detail["status"] = "completed"
        api_call_detail["response_status_code"] = status_code
        api_call_detail["response_content_type"] = content_type
        api_call_detail["response_body"] = cap_tool_payload(response, "response_body")
        try:
            parsed = json.loads(response) if isinstance(response, str) else response
        except (TypeError, json.JSONDecodeError):
            parsed = None
        api_call_detail["response_json"] = cap_tool_payload(parsed, "response_json")

    @property
    def history(self):
        return self.conversation_history.messages

    @history.setter
    def history(self, value):
        self.conversation_history._messages = value

    def _start_client_events(self):
        """Stream transcript lines to the app on a FreeSWITCH web call that asked for them."""
        if self.transcript_mode not in TRANSCRIPT_MODES or self.tools["input"].io_provider != "freeswitch":
            return
        self.live_transcript = LiveTranscript(
            self.transcript_mode,
            self.conversation_history,
            self.tools["input"],
            self.tools["output"],
            self.mark_event_meta_data,
            self._trim_partial_to_complete_words,
        )
        self.client_events_task = asyncio.create_task(self.live_transcript.run())

    def graph_node(self):
        """The node a graph agent is on now; None for any other agent."""
        agent = getattr(self, "tools", {}).get("llm_agent")
        return agent.current_node_id if isinstance(agent, GraphAgent) else None

    @property
    def interim_history(self):
        return self.conversation_history.interim

    @interim_history.setter
    def interim_history(self, value):
        self.conversation_history._interim = value

    @property
    def language(self) -> str:
        """Active language code.

        Returns the language-detector's result when detection has completed
        (non-multilingual path only: detection is disabled for multilingual
        pools, so dominant_language is always None). Falls back to the
        configured/switched language otherwise.
        """
        detector = getattr(self, "language_detector", None)
        if detector is not None:
            detected = detector.dominant_language
            if detected:
                return detected
        return self._language

    @language.setter
    def language(self, value: str):
        logger.info(f"Setting base language to {value}")
        self._language = value

    @property
    def call_hangup_message(self):
        return select_message_by_language(self.call_hangup_message_config, self.language)

    def __is_multiagent(self):
        return self.__agent_type() == "multiagent"

    def __agent_type(self):
        """Configured llm_agent type, or None for webhook and speech-to-speech tasks."""
        if self.task_config["task_type"] == "webhook":
            return None
        return (self.task_config["tools_config"].get("llm_agent") or {}).get("agent_type", None)

    def __is_knowledgebase_agent(self):
        return self.__agent_type() == "knowledgebase_agent"

    def __is_graph_agent(self):
        return self.__agent_type() == "graph_agent"

    def __is_s2s(self):
        return bool(self.s2s_config) and self._is_conversation_task()

    # def __is_knowledge_agent(self):
    #     if self.task_config["task_type"] == "webhook":
    #         return False
    #     agent_type = self.task_config['tools_config']["llm_agent"].get("agent_type", None)
    #     return agent_type == "knowledge_agent"

    def _active_llm_client(self):
        """The client serving the current turn — a node LLM override means it is not always .llm."""
        llm_agent = self.tools.get("llm_agent")
        if llm_agent is None:
            return None
        resolve = getattr(llm_agent, "current_conversation_llm", None)
        if resolve is not None:
            return resolve()
        return getattr(llm_agent, "llm", None)

    def _invalidate_response_chain(self):
        try:
            llm = self._active_llm_client()
            if llm is not None:
                llm.invalidate_response_chain()
        except Exception as e:
            logger.debug(f"Failed to invalidate response chain: {e}")

    def _set_interruption_hint(self, heard_text):
        try:
            llm = self._active_llm_client()
            if llm is not None:
                llm.set_interruption_hint(heard_text)
        except Exception as e:
            logger.debug(f"Failed to set interruption hint: {e}")

    def _cancel_in_flight_llm_response(self):
        try:
            llm = self._active_llm_client()
            if llm is not None:
                llm.cancel_in_flight_response()
        except Exception as e:
            logger.debug(f"cancel_in_flight_response failed: {e}")

    def _arm_opening_node(self):
        """The static start node that opened the call keeps its own silence repeat and barge-in threshold
        from the opening, not only once routing first lands on it."""
        self.opening_node = graph_opening_node(self.task_config)
        if self.opening_node:
            self.repeat_after_silence_seconds = self.opening_node.get("repeat_after_silence_seconds")
            self._apply_node_interruption_threshold(self.opening_node)

    def __opening_node_ends_call(self) -> bool:
        """An end_call opening node hangs up once its message has played. A hangup already under way keeps
        its own reason, and an opening that sent no audio leaves the node to speak on the caller's turn."""
        return (
            self.opening_node is not None
            and static_node_ends_call(self.opening_node)
            and not (self.hangup_triggered or self._end_call_in_progress or self.conversation_ended)
            and bool(self.tools["output"].get_welcome_message_sent_ts())
        )

    def _apply_node_interruption_threshold(self, node):
        """A node may override the call-level word threshold; None inherits it. Written to both
        holders of the value, since task_manager and InterruptionManager each read their own."""
        override = (node or {}).get("number_of_words_for_interruption")
        words = self.default_number_of_words_for_interruption if override is None else override
        if words != self.number_of_words_for_interruption:
            logger.info(f"number_of_words_for_interruption -> {words} for node {(node or {}).get('id')!r}")
        self.number_of_words_for_interruption = words
        self.interruption_manager.number_of_words_for_interruption = words

    def _inject_language_instruction(self, messages: list) -> list:
        """Inject language instruction into messages based on detected language."""
        lang = self.language_detector.dominant_language
        if not lang or not self.language_injection_mode or not self.language_instruction_template:
            return messages

        try:
            lang_name = LANGUAGE_NAMES.get(lang, lang)
            instruction = self.language_instruction_template.format(language=lang_name) + "\n\n"

            if self.language_injection_mode == "system_only":
                for i, msg in enumerate(messages):
                    if msg.get("role") == "system":
                        messages[i]["content"] = instruction + msg["content"]
                        logger.info(f"[system_only] Injected: {lang_name} ({lang})")
                        break
            elif self.language_injection_mode == "per_turn":
                for i, msg in enumerate(messages):
                    if msg.get("role") == "user":
                        messages[i]["content"] = instruction + msg["content"]
                logger.info(
                    f"[per_turn] Injected to {sum(1 for m in messages if m.get('role') == 'user')} user messages: {lang_name} ({lang})"
                )
        except Exception as e:
            logger.error(f"Language injection error: {e}")

        return messages

    def __setup_output_handlers(self, turn_based_conversation, output_queue):
        output_kwargs = {"websocket": self.websocket}

        if self.task_config["tools_config"]["output"] is None:
            logger.info("Not setting up any output handler as it is none")
        # A chat always takes the default handler, whatever channel the agent is stored with.
        elif (
            turn_based_conversation
            or self.task_config["tools_config"]["output"]["provider"] in SUPPORTED_OUTPUT_HANDLERS
        ):
            # Explicitly use default for turn based conversation as we expect to use HTTP endpoints
            if turn_based_conversation:
                logger.info("Connected through dashboard and hence using default output handler")
                output_handler_class = SUPPORTED_OUTPUT_HANDLERS.get("default")
            else:
                output_handler_class = SUPPORTED_OUTPUT_HANDLERS.get(
                    self.task_config["tools_config"]["output"]["provider"]
                )

                # A speech-to-speech agent has no synthesizer config to stamp; its run loop
                # encodes straight to the rate chosen here.
                is_s2s_output = self.__is_s2s()
                synth_config = None if is_s2s_output else self.task_config["tools_config"]["synthesizer"]
                if self.task_config["tools_config"]["output"]["provider"] in SUPPORTED_OUTPUT_TELEPHONY_HANDLERS.keys():
                    output_kwargs["mark_event_meta_data"] = self.mark_event_meta_data
                    logger.info(f"Making sure that the sampling rate for output handler is 8000")
                    if synth_config:
                        synth_config["provider_config"]["sampling_rate"] = 8000
                    # sip-trunk (Asterisk) uses ulaw; other telephony use pcm (handler converts to mulaw)
                    if self.task_config["tools_config"]["output"]["provider"] == TelephonyProvider.SIP_TRUNK.value:
                        if synth_config:
                            synth_config["audio_format"] = "ulaw"
                            logger.info(f"Setting synthesizer audio format to ulaw for Asterisk sip-trunk")
                        # Pass input handler to output handler so it can simulate mark events
                        input_handler = self.tools.get("input")
                        output_kwargs["input_handler"] = input_handler
                        output_kwargs["asterisk_media_start"] = (self.context_data or {}).get("media_start_data")
                        output_kwargs["agent_config"] = {"tasks": [self.task_config]}
                        logger.info(
                            f"Passing input_handler to sip-trunk output handler for mark event simulation: {input_handler is not None}"
                        )
                    elif synth_config:
                        synth_config["audio_format"] = "pcm"
                    self.sampling_rate = 8000
                else:
                    if synth_config:
                        synth_config["provider_config"]["sampling_rate"] = WEBCALL_TTS_SAMPLE_RATE
                    output_kwargs["queue"] = output_queue
                    self.sampling_rate = WEBCALL_TTS_SAMPLE_RATE

            if self.task_config["tools_config"]["output"]["provider"] == "default":
                output_kwargs["is_web_based_call"] = self.is_web_based_call
                output_kwargs["mark_event_meta_data"] = self.mark_event_meta_data
                output_kwargs["sampling_rate"] = self.sampling_rate

            # FreeSWITCH streams PCM @ self.sampling_rate; no mark echo → self-complete via
            # input_handler (input handler is set up before output, like sip-trunk).
            if self.task_config["tools_config"]["output"]["provider"] == TelephonyProvider.FREESWITCH.value:
                output_kwargs["mark_event_meta_data"] = self.mark_event_meta_data
                output_kwargs["sampling_rate"] = self.sampling_rate
                output_kwargs["input_handler"] = self.tools.get("input")

            self.tools["output"] = output_handler_class(**output_kwargs)
            self.output_handler_set = True
            logger.info("output handler set")
        else:
            # raising a plain string surfaces as TypeError("exceptions must derive from
            # BaseException") and hides which provider was unsupported
            raise ValueError(f"Unsupported output provider: {self.task_config['tools_config']['output']['provider']}")

    async def message_task_new(self):
        tasks = []
        if self._is_conversation_task():
            tasks.append(self.tools["input"].handle())

            if not self.turn_based_conversation and not self.is_web_based_call:
                # An s2s model speaks its own greeting, so it takes the stream id but not
                # the pre-rendered welcome audio it has no synthesizer to produce.
                if self.__is_s2s():
                    tasks.append(self._s2s_await_stream_sid())
                else:
                    tasks.append(self.__forced_first_message())

        if tasks:
            await asyncio.gather(*tasks)

    def __setup_input_handlers(self, turn_based_conversation, input_queue):
        # A chat always takes the default handler, whatever channel the agent is stored with.
        if turn_based_conversation or self.task_config["tools_config"]["input"]["provider"] in SUPPORTED_INPUT_HANDLERS:
            input_kwargs = {
                "queues": self.queues,
                "websocket": self.websocket,
                "input_types": get_required_input_types(self.task_config),
                "mark_event_meta_data": self.mark_event_meta_data,
                "is_welcome_message_played": True
                if self.task_config["tools_config"]["output"]["provider"] == "default" and not self.is_web_based_call
                else False,
            }

            if self.turn_based_conversation:
                input_kwargs["turn_based_conversation"] = True
                input_handler_class = SUPPORTED_INPUT_HANDLERS.get("default")
                input_kwargs["queue"] = input_queue
                input_kwargs["observable_variables"] = self.observable_variables
            else:
                input_handler_class = SUPPORTED_INPUT_HANDLERS.get(
                    self.task_config["tools_config"]["input"]["provider"]
                )

                if self.task_config["tools_config"]["input"]["provider"] == "default":
                    input_kwargs["queue"] = input_queue

                if self.task_config["tools_config"]["input"]["provider"] in (
                    TelephonyProvider.PLIVO.value,
                    TelephonyProvider.VOBIZ.value,
                ) and self.kwargs.get("telephony_credentials"):
                    input_kwargs["auth_credentials"] = self.kwargs["telephony_credentials"]

                input_kwargs["observable_variables"] = self.observable_variables

                # Asterisk (sip-trunk): pass context data for pre-parsed MEDIA_START
                if (
                    self.task_config["tools_config"]["input"]["provider"] == TelephonyProvider.SIP_TRUNK.value
                    and self.context_data
                ):
                    input_kwargs["ws_context_data"] = self.context_data
                    input_kwargs["agent_config"] = {"tasks": [self.task_config]}
            self.tools["input"] = input_handler_class(**input_kwargs)
            if isinstance(self.tools["input"], FreeSwitchInputHandler):
                self._attach_freeswitch_input()
            if (
                not turn_based_conversation
                and self.task_config["tools_config"]["input"]["provider"] in SUPPORTED_INPUT_TELEPHONY_HANDLERS
            ):
                recipient_data = (self.context_data or {}).get("recipient_data") or {}
                if recipient_data.get("call_sid"):
                    self.tools["input"].set_fallback_call_sid(recipient_data["call_sid"])
        else:
            # raising a plain string surfaces as TypeError("exceptions must derive from
            # BaseException") and hides which provider was unsupported — this exact failure
            # masked the missing-freeswitch-handler case when a PyPI bolna shadowed the branch
            raise ValueError(f"Unsupported input provider: {self.task_config['tools_config']['input']['provider']}")

    def _attach_freeswitch_input(self):
        """/process_transfer needs a call id; the trunk backend keys a transfer on execution_id, so the run id stands in."""
        recipient_data = (self.context_data or {}).get("recipient_data") or {}
        self.tools["input"].call_sid = recipient_data.get("call_sid") or self.run_id

    async def __await_stream_sid(self, timeout=10.0):
        """Wait for the carrier's stream id and hand it to the output handler.

        Nothing reaches the caller until the output handler holds this: it drops every
        packet while stream_sid is None. Returns whether the id arrived in time.
        """
        # output_handler_set is not part of the wait: __setup_output_handlers runs in __init__,
        # so it is already true by the time this task exists.
        logger.info("Waiting for stream_sid before sending the welcome message")
        try:
            await asyncio.wait_for(self.tools["input"].stream_sid_ready.wait(), timeout)
        except asyncio.TimeoutError:
            logger.warning(f"Timeout reached while waiting for stream_sid after {timeout}s")
            await self.__process_end_of_conversation()
            return False

        self.stream_sid_ts = time.time() * 1000
        await self._report_stream_connect()
        self.stream_sid = self.tools["input"].get_stream_sid()
        await self.tools["output"].set_stream_sid(self.stream_sid)
        return True

    async def _s2s_await_stream_sid(self):
        """Claim the stream id for an s2s call, which has no welcome audio to play.

        The model speaks its own greeting, so the welcome path below is skipped, but it
        was also the only thing propagating the stream id, and without it the output
        handler silently discards the whole conversation.
        """
        try:
            if await self.__await_stream_sid():
                logger.info(f"Got stream sid for s2s conversation {self.stream_sid}")
                self.tools["input"].is_welcome_message_played = True
                self._s2s_stream_ready.set()
        except Exception as e:
            logger.error(f"Exception in _s2s_await_stream_sid {str(e)}")

    async def __forced_first_message(self, timeout=10.0):
        logger.info(f"Executing the first message task")
        try:
            delay_ms = int(self.welcome_message_delay or 0)
            if delay_ms > 0:
                logger.info(f"Welcome message delay set to {delay_ms} ms")
                await asyncio.sleep(delay_ms / 1000)
            if not await self.__await_stream_sid(timeout=timeout):
                return

            text = self.kwargs.get("agent_welcome_message", None)
            meta_info = {
                "io": self.tools["output"].get_provider(),
                "message_category": "agent_welcome_message",
                "request_id": str(uuid.uuid4()),
                "cached": True,
                "sequence_id": -1,
                "format": self.task_config["tools_config"]["output"]["format"],
                "text": text,
                "end_of_llm_stream": True,
            }
            ws_data_packet = create_ws_data_packet(text, meta_info=meta_info)

            meta_info = ws_data_packet["meta_info"]
            text = ws_data_packet["data"]
            meta_info["type"] = "audio"
            meta_info["synthesizer_start_time"] = time.time()

            audio_chunk = self.preloaded_welcome_audio if self.preloaded_welcome_audio else None
            if meta_info["text"] == "":
                audio_chunk = None
            if self.expressive_tags and expression_tags.has_tags(text or ""):
                audio_chunk = None  # rendered before the call without the tag step, so it's spoken live

            if audio_chunk is None and text and text.strip():
                # Pre-generation failed upstream; synthesize live so the call doesn't start silent.
                logger.info("No preloaded welcome audio; synthesizing welcome message live")
                meta_info["cached"] = False
                self.conversation_history.append_welcome_message(text)
                await self._synthesize(create_ws_data_packet(text, meta_info=meta_info))
                await asyncio.sleep(LIVE_WELCOME_AUDIO_TIMEOUT)
                if (
                    not self.tools["output"].get_welcome_message_sent_ts()
                    and not self.tools["input"].welcome_message_played()
                ):
                    # Transcripts are held until the welcome plays; release them rather than wait for the stall hangup.
                    logger.warning(f"Live welcome sent no audio in {LIVE_WELCOME_AUDIO_TIMEOUT}s; marking it played")
                    self.tools["input"].is_welcome_message_played = True
                return

            # Convert to ulaw for Asterisk/sip-trunk provider (cached welcome is PCM)
            if self.tools["output"].get_provider() == TelephonyProvider.SIP_TRUNK.value and audio_chunk:
                original_size = len(audio_chunk)
                audio_chunk = pcm_to_ulaw(audio_chunk)
                logger.info(
                    f"[SIP-TRUNK] Converted welcome message PCM to ulaw: {original_size} bytes -> {len(audio_chunk)} bytes"
                )
                meta_info["format"] = "ulaw"
            else:
                meta_info["format"] = "pcm"
            meta_info["is_first_chunk"] = True
            meta_info["end_of_synthesizer_stream"] = True
            meta_info["chunk_id"] = 1
            meta_info["is_first_chunk_of_entire_response"] = True
            meta_info["is_final_chunk_of_entire_response"] = True
            message = create_ws_data_packet(audio_chunk, meta_info)

            logger.info(f"Got stream sid and hence sending the first message {self.stream_sid}")

            if audio_chunk is None:
                # No welcome message to play - mark as played immediately
                # so the system doesn't wait for a mark event that will never arrive
                logger.info("No welcome message audio to send, marking welcome message as played")
                self.tools["input"].is_welcome_message_played = True
            else:
                self.tools["input"].update_is_audio_being_played(True, AudioPlaybackReason.WELCOME_MESSAGE_SENT)
                self.conversation_history.append_welcome_message(text)
                convert_to_request_log(
                    message=text,
                    meta_info=meta_info,
                    component=LogComponent.SYNTHESIZER,
                    direction=LogDirection.RESPONSE,
                    model=self.synthesizer_provider,
                    is_cached=meta_info.get("is_cached", False),
                    engine=self.tools["synthesizer"].get_engine(),
                    run_id=self.run_id,
                )
                if await self.tools["output"].handle(message):
                    self.note_agent_audio_sent(message)
                try:
                    data = message.get("data")
                    if data is not None:
                        duration = calculate_audio_duration(
                            len(data), self.sampling_rate, format=message["meta_info"]["format"]
                        )
                        self.welcome_message_duration_ms = round(duration * 1000, 2)
                except Exception as e:
                    duration = 0.256
                    self.welcome_message_duration_ms = round(duration * 1000, 2)
                    logger.error("Exception in __forced_first_message for duration calculation: {}".format(str(e)))
        except Exception as e:
            logger.error(f"Exception in __forced_first_message {str(e)}")

        return

    def __inject_switch_language_tool(self):
        """Auto-inject the switch_language tool when multilingual pools are active.

        LEGACY flow only (call site gates on __language_switch_enabled): it is the sole
        switch mechanism there. In the LLM-driven flow the judge is the single switching
        authority and the main LLM carries no switch tool. A language-locked call never gets it."""
        if language_locked(self.task_config.get("tools_config", {})):
            return
        has_pool = isinstance(self.tools.get("transcriber"), TranscriberPool) or isinstance(
            self.tools.get("synthesizer"), SynthesizerPool
        )
        if not has_pool:
            return

        # Collect available labels from pools
        labels = set()
        if isinstance(self.tools.get("transcriber"), TranscriberPool):
            labels.update(self.tools["transcriber"].labels)
        if isinstance(self.tools.get("synthesizer"), SynthesizerPool):
            labels.update(self.tools["synthesizer"].labels)
        # A one-language pool only holds fallbacks; there is no language to switch to.
        if len(labels) < 2:
            return

        # Enrich the tool schema with available labels in the description
        tool_def = copy.deepcopy(SWITCH_LANGUAGE_TOOL_DEFINITION)
        custom_description = self.task_config.get("tools_config", {}).get("switch_tool_description")
        if custom_description:
            tool_def["function"]["description"] = custom_description
        lang_prop = tool_def["function"]["parameters"]["properties"]["language"]
        lang_prop["enum"] = sorted(labels)
        lang_prop["description"] = f"Language to switch to. Available: {sorted(labels)}"

        if self.kwargs.get("api_tools") is None:
            self.kwargs["api_tools"] = {"tools": [], "tools_params": {}}

        self.kwargs["api_tools"]["tools"].append(tool_def)
        # Entry must exist in tools_params so ToolCallAccumulator.build_api_payload
        # doesn't drop the call, but no pre_call_message — the switch is silent.
        # (switch_handoff_messages / agent_names are loaded for both flows at the
        # setup call site, before this injection.)
        self.kwargs["api_tools"]["tools_params"]["switch_language"] = {}
        logger.info(f"Injected switch_language tool (labels={sorted(labels)})")

    def _web_search_openai_fallback_key(self):
        """The agent's own OpenAI key, only when it talks to api.openai.com; never a Gemini/Groq/proxy key."""
        if self.kwargs.get("base_url"):
            return None
        s2s_provider = getattr(self, "s2s_provider_name", None)
        if s2s_provider:
            return self.kwargs.get("s2s_key") if s2s_provider == S2SProvider.OPENAI_REALTIME.value else None
        if (getattr(self, "llm_config", None) or {}).get("provider") == "openai":
            return self.kwargs.get("llm_key")
        return None

    async def _run_web_search(self, query, meta_info=None, tool_call_id=""):
        provider = self.web_search_config.provider
        api_call_detail = self._start_api_call_detail(
            called_fun=WEB_SEARCH_FUNCTION_NAME,
            url=None,
            method="POST",
            param=None,
            headers={},
            meta_info=meta_info or {},
            runtime_args={"tool_call_id": tool_call_id, "query": query},
            api_params={"query": query, "provider": provider},
        )
        try:
            result = await run_web_search(
                query,
                self.web_search_config,
                fallback_openai_key=self._web_search_openai_fallback_key(),
                run_id=self.run_id,
            )
        except asyncio.CancelledError:
            logger.info(f"web_search cancelled provider={provider} query={query!r}")
            self._finalize_api_call_detail(api_call_detail, error="cancelled before the search finished")
            raise
        error = f"search unavailable (provider={provider})" if result == SEARCH_UNAVAILABLE else None
        self._finalize_api_call_detail(api_call_detail, response=result, error=error)
        if api_call_detail is not None and api_call_detail.get("response_json") is None:
            api_call_detail["response_json"] = cap_tool_payload({"result": result}, "response_json")
        return result

    def _get_voice_name_for_label(self, label):
        """Get agent name for a language label from configured agent_names."""
        return self.agent_names.get(label, "")

    def _owes_conversation_payload(self, has_asr_tts: bool) -> bool:
        """run() hands the server a conversation payload (transcript, hangup_detail, …) for every conversation task
        that ran as a conversation: voice (ASR+TTS), speech-to-speech, or a text chat with no speech legs at all."""
        return self._is_conversation_task() and (has_asr_tts or "s2s" in self.tools or self.turn_based_conversation)

    def __setup_text_chat(self, llm_config=None):
        """Turn-based (dashboard / simulation) chat is text only: no transcriber or synthesizer is built."""
        self.transcriber_provider = None
        self.synthesizer_provider = None
        self.synthesizer_voice = None
        # The agent's language lives on its transcriber config; a chat builds no transcriber, so read it as a call does.
        transcriber_config = self.task_config["tools_config"].get("transcriber") or {}
        if transcriber_config.get("multilingual"):
            self.language = transcriber_config.get("active") or DEFAULT_LANGUAGE_CODE
        else:
            self.language = transcriber_config.get("language") or DEFAULT_LANGUAGE_CODE
        if self.task_config["tools_config"].get("llm_agent") is not None and llm_config is not None:
            llm_config["buffer_size"] = (self.task_config["tools_config"].get("synthesizer") or {}).get("buffer_size")
        self.chat_language_switcher = build_chat_language_switcher(self.task_config["tools_config"], self.run_id)

    def __pool_leg_kwargs(self, base_kwargs, key_name, provider, fallback=False):
        """Swap in this leg's own provider key; dropping it leaves the provider's env fallback."""
        # Without a map the caller cannot resolve per-leg keys, so the base key stands; a fallback, which may be
        # another provider, never takes it.
        if not provider or (not self.provider_api_keys and not fallback):
            return base_kwargs
        leg_kwargs = dict(base_kwargs)
        leg_kwargs.pop(key_name, None)
        if leg_key := self.provider_api_keys.get(provider):
            leg_kwargs[key_name] = leg_key
        return leg_kwargs

    def __setup_transcriber(self):
        try:
            if self.task_config["tools_config"]["transcriber"] is not None:
                transcriber_config = self.task_config["tools_config"]["transcriber"]

                self.transcriber_provider = transcriber_config.get("provider", transcriber_config.get("model"))

                # --- Multilingual pool path ---
                if "multilingual" in transcriber_config and transcriber_config.get("multilingual"):
                    multilingual = transcriber_config["multilingual"]
                    active_label = transcriber_config.get("active", DEFAULT_LANGUAGE_CODE)
                    self.language = active_label
                    if hasattr(self, "language_detector"):
                        self.language_detector.set_enabled_status(
                            False
                        )  # Disable language detection when using multilingual pool

                    if self.turn_based_conversation:
                        provider = "playground"
                    elif self.is_web_based_call:
                        provider = "web_based_call"
                    else:
                        provider = self.task_config["tools_config"]["input"]["provider"]

                    starts = {
                        label: self.__start_on_healthy(
                            FallbackComponent.TRANSCRIBER,
                            cfg,
                            self.__build_transcriber_leg(cfg, provider, transcriber_config),
                            self.__transcriber_fallback_entries(cfg, provider, transcriber_config),
                        )
                        for label, cfg in multilingual.items()
                    }
                    transcribers = {label: start.instance for label, start in starts.items()}
                    fallbacks = {label: start.fallbacks for label, start in starts.items()}
                    multilingual = {label: start.entry.config for label, start in starts.items()}
                    if active_label in multilingual:
                        serving = multilingual[active_label]
                        self.transcriber_provider = serving.get("provider", serving.get("model"))

                    # Detector tap: enabled → per-turn buffer feeds the Switch LLM; disabled → legacy heuristic.
                    # A language-locked call gets no tap: the pool starts one only for a named provider.
                    locked = language_locked(self.task_config["tools_config"])
                    LID_PROVIDER = (
                        None
                        if locked
                        else self.task_config.get("tools_config", {}).get("language_switch_lid_provider")
                        or os.getenv("LID_PROVIDER", "sarvam")
                    )
                    lid_config = {
                        "telephony_provider": provider,
                        "labels": list(transcribers.keys()),
                        "soniox_regions": self.kwargs.get("soniox_regions"),
                    }
                    switch_enabled = self.__language_switch_enabled()
                    legacy_lid_heuristic = not switch_enabled and not locked
                    if switch_enabled:
                        # language_switch_llm (azure, jev or sarvam prism flag) overrides the model; absent → default.
                        switch_llm = self.task_config.get("tools_config", {}).get("language_switch_llm")
                        build = (
                            build_sarvam_prism_language_switcher
                            if is_sarvam_prism_model(switch_llm)
                            else build_language_switcher
                        )
                        self.language_switcher = build(
                            available_labels=list(transcribers.keys()),
                            run_id=self.run_id,
                            model=switch_llm,
                            # Per-agent toggle: judge switches only on an explicit request/selection.
                            explicit_only=bool(
                                self.task_config.get("tools_config", {}).get("language_switch_explicit_only")
                            ),
                        )
                        self.language_switcher.prewarm()  # pay the TLS handshake now

                    self.tools["transcriber"] = TranscriberPool(
                        transcribers=transcribers,
                        shared_input_queue=self.audio_queue,
                        output_queue=self.transcriber_output_queue,
                        active_label=active_label,
                        multilingual_config=multilingual,
                        lid_provider=LID_PROVIDER,
                        lid_config=lid_config,
                        on_lid_switch=self.switch_language if legacy_lid_heuristic else None,
                        lazy_legs=True,
                        fallbacks=fallbacks,
                        on_fallback=self.__on_transcriber_fallback,
                    )
                    logger.info(
                        f"TranscriberPool created with labels={list(transcribers.keys())}, "
                        f"active='{active_label}', language_switch_enabled={switch_enabled}, "
                        f"language_lock={locked}, lid_provider={LID_PROVIDER!r}, "
                        f"legacy_lid_heuristic={legacy_lid_heuristic}, lazy_legs={self.tools['transcriber'].lazy_legs}"
                    )
                    if switch_enabled:
                        # Idle-flush fallback: recovers the stuck-language deadlock where
                        # the locked ASR can't decode the caller's speech, so no main turn
                        # ever fires and the switch decision would otherwise never run.
                        self._lid_idle_watcher_task = asyncio.create_task(self.__lid_idle_watcher())
                    return

                # --- Single transcriber path (unchanged) ---
                self.language = transcriber_config.get("language", DEFAULT_LANGUAGE_CODE)
                if self.turn_based_conversation:
                    provider = "playground"
                elif self.is_web_based_call:
                    provider = "web_based_call"
                else:
                    provider = self.task_config["tools_config"]["input"]["provider"]

                transcriber_config["input_queue"] = self.audio_queue
                transcriber_config["output_queue"] = self.transcriber_output_queue

                # Configure encoding for Asterisk/sip-trunk (uses ulaw like Twilio)
                if provider == TelephonyProvider.SIP_TRUNK.value:
                    transcriber_config["encoding"] = "mulaw"
                    transcriber_config["sampling_rate"] = 8000
                    logger.info(f"Configured transcriber for Asterisk sip-trunk with mulaw encoding @ 8kHz")
                elif provider in (WEB_BASED_CALL_PROVIDER, TelephonyProvider.FREESWITCH.value):
                    # Web + FreeSWITCH fork both stream linear16 PCM @16kHz; coerce for all ASR providers.
                    transcriber_config["encoding"] = "linear16"
                    transcriber_config["sampling_rate"] = 16000

                # Checking models for backwards compatibility
                if (
                    transcriber_config["model"] in SUPPORTED_TRANSCRIBER_MODELS.keys()
                    or transcriber_config["provider"] in SUPPORTED_TRANSCRIBER_PROVIDERS.keys()
                ):
                    transcriber_config["stream"] = streams_pipeline(
                        self.turn_based_conversation, self.enforce_streaming
                    )
                    logger.info(
                        f"transcriber stream={transcriber_config['stream']} enforce_streaming={self.enforce_streaming}"
                    )
                    if transcriber_config.get("fallbacks"):
                        self.__setup_transcriber_with_fallbacks(transcriber_config, provider)
                        return
                    if "provider" in transcriber_config:
                        transcriber_class = SUPPORTED_TRANSCRIBER_PROVIDERS.get(transcriber_config["provider"])
                    else:
                        transcriber_class = SUPPORTED_TRANSCRIBER_MODELS.get(transcriber_config["model"])
                    self.tools["transcriber"] = transcriber_class(provider, **{**transcriber_config, **self.kwargs})
        except Exception as e:
            logger.error(f"Something went wrong with starting transcriber {e}")

    def __setup_transcriber_with_fallbacks(self, transcriber_config, telephony_provider):
        """A single-language transcriber with fallbacks runs as a one-language pool, which moves it between providers."""
        label = self.language or DEFAULT_LANGUAGE_CODE
        start = self.__start_on_healthy(
            FallbackComponent.TRANSCRIBER,
            transcriber_config,
            self.__build_transcriber_leg(transcriber_config, telephony_provider, transcriber_config),
            self.__transcriber_fallback_entries(transcriber_config, telephony_provider, transcriber_config),
        )
        serving = start.entry.config
        self.transcriber_provider = serving.get("provider", serving.get("model"))
        self.tools["transcriber"] = TranscriberPool(
            transcribers={label: start.instance},
            shared_input_queue=self.audio_queue,
            output_queue=self.transcriber_output_queue,
            active_label=label,
            multilingual_config={label: serving},
            lazy_legs=True,
            fallbacks={label: start.fallbacks},
            on_fallback=self.__on_transcriber_fallback,
        )
        logger.info(f"Transcriber {self.transcriber_provider} with fallbacks for '{label}'")

    def __build_transcriber_leg(self, cfg, telephony_provider, agent_config, fallback=False):
        """A transcriber on queues of its own, as a pool leg or fallback entry runs."""
        cfg = {key: value for key, value in cfg.items() if key != "fallbacks"}
        cfg["input_queue"] = asyncio.Queue()
        # Private too: the pool forwards only the active leg's events to the call.
        cfg["output_queue"] = asyncio.Queue()
        # Per-call Deepgram host override arrives per-label on cfg itself (the caller
        # stamps only the legs a chosen endpoint can serve); do not inherit from the
        # top-level config, or an unsupported leg would be forced onto that endpoint.
        # Data-retention opt-out is agent-wide, so legs do inherit it.
        if cfg.get("mip_opt_out") is None and agent_config.get("mip_opt_out") is not None:
            cfg["mip_opt_out"] = agent_config["mip_opt_out"]
        if telephony_provider == TelephonyProvider.SIP_TRUNK.value:
            cfg["encoding"] = "mulaw"
            cfg["sampling_rate"] = 8000
        elif telephony_provider in (WEB_BASED_CALL_PROVIDER, TelephonyProvider.FREESWITCH.value):
            cfg["encoding"] = "linear16"
            cfg["sampling_rate"] = 16000
        cfg["stream"] = streams_pipeline(self.turn_based_conversation, self.enforce_streaming)

        if "provider" in cfg:
            cls = SUPPORTED_TRANSCRIBER_PROVIDERS.get(cfg["provider"])
        else:
            cls = SUPPORTED_TRANSCRIBER_MODELS.get(cfg["model"])
        leg_kwargs = self.__pool_leg_kwargs(self.kwargs, "transcriber_key", cfg.get("provider"), fallback=fallback)
        # Runtime kwargs win over the saved config, which may carry the same key.
        return cls(telephony_provider, **{**cfg, **leg_kwargs})

    def __start_on_healthy(self, component, config, primary, entries):
        """Where one language of a transcriber or voice starts; a provider passed over is recorded as a fallback."""
        provider = config.get("provider") or config.get("model")
        model = configured_model(config)
        own = FallbackEntry(provider, model, lambda: primary, config=config)
        start = start_on_healthy(own, entries, self.unhealthy_providers.get(component) or ())
        if start.entry is not own:
            if component == FallbackComponent.SYNTHESIZER:
                # Engines, as request logs name each voice.
                failed_model, served_model = primary.get_engine(), start.instance.get_engine()
            else:
                failed_model, served_model = model, start.entry.model
            self.fallback_recorder.record(
                component,
                {"provider": provider, "model": failed_model},
                {"provider": start.entry.provider, "model": served_model},
                reason=FallbackReason.PROVIDER_UNHEALTHY,
                error=None,
                replacement=start.instance,
            )
        return start

    def __transcriber_fallback_entries(self, leg_config, telephony_provider, agent_config):
        """The leg's fallback providers, each serving the leg's own language."""
        entries = []
        for entry in leg_config.get("fallbacks") or []:
            entry = {**entry, "language": entry.get("language") or leg_config.get("language")}
            if leg_config.get("language_code") and not entry.get("language_code"):
                entry["language_code"] = leg_config["language_code"]
            build = partial(self.__build_transcriber_leg, entry, telephony_provider, agent_config, fallback=True)
            provider = entry.get("provider") or entry.get("model")
            entries.append(FallbackEntry(provider, entry.get("model"), build, config=entry))
        return entries

    def __on_transcriber_fallback(self, label, failed, replacement, entry, error, failed_config=None):
        failed_info = {"provider": self.transcriber_provider, "model": configured_model(failed_config)}
        self.fallback_recorder.record(
            FallbackComponent.TRANSCRIBER,
            failed_info,
            {"provider": entry.provider, "model": entry.model},
            reason=FallbackReason.CONNECTION_ERROR,
            error=str(error) if error else None,
            replacement=replacement,
        )
        self.__spawn_health_report(FallbackComponent.TRANSCRIBER, failed_info["provider"], failed_info["model"])
        self.transcriber_provider = entry.provider
        self._cb_transcriber_connect_reported = False

    def __setup_synthesizer(self, llm_config=None):
        if self._is_conversation_task():
            self.kwargs["use_turbo"] = (
                self.task_config["tools_config"]["transcriber"]["language"] == DEFAULT_LANGUAGE_CODE
            )
        if self.task_config["tools_config"]["synthesizer"] is not None:
            synth_config = self.task_config["tools_config"]["synthesizer"]
            # The save check never sees a language's own voice, and the LLM cuts at the starting language's buffer.
            starting = (synth_config.get("multilingual") or {}).get(synth_config.get("active", DEFAULT_LANGUAGE_CODE))
            buffer_size = (starting or synth_config).get("buffer_size") or EXPRESSIVE_TAGS_MIN_BUFFER
            if buffer_size < EXPRESSIVE_TAGS_MIN_BUFFER:
                synth_config["expressive_tags"] = False
            self.expressive_tags = bool(synth_config.get("expressive_tags"))

            # --- Multilingual pool path ---
            if "multilingual" in synth_config:
                multilingual = synth_config["multilingual"]
                active_label = synth_config.get("active", DEFAULT_LANGUAGE_CODE)
                if hasattr(self, "language_detector"):
                    self.language_detector.set_enabled_status(
                        False
                    )  # Disable language detection when using multilingual pool

                # Telephony providers expect mulaw@8000Hz — force use_mulaw for all synths in the pool
                output_provider = self.task_config["tools_config"]["output"]["provider"]
                is_telephony = output_provider in SUPPORTED_OUTPUT_TELEPHONY_HANDLERS
                synthesizer_kwargs = self.kwargs.copy()
                if is_telephony:
                    synthesizer_kwargs["use_mulaw"] = True
                elif self.is_web_based_call or output_provider == TelephonyProvider.FREESWITCH.value:
                    # web/freeswitch play raw PCM @24k; synths like elevenlabs/cartesia default to
                    # mulaw@8k (telephony) which garbles when labeled 24k — force it off.
                    synthesizer_kwargs["use_mulaw"] = False

                # Every language's voice uses the agent's setting, so a voice switched to mid-call handles tags too.
                multilingual = {
                    label: {"expressive_tags": synth_config.get("expressive_tags", False), **cfg}
                    for label, cfg in multilingual.items()
                }
                starts = {
                    label: self.__start_on_healthy(
                        FallbackComponent.SYNTHESIZER,
                        cfg,
                        self.__build_synthesizer_leg(cfg, synthesizer_kwargs),
                        self.__synthesizer_fallback_entries(cfg.get("fallbacks"), synthesizer_kwargs),
                    )
                    for label, cfg in multilingual.items()
                }
                synthesizers = {label: start.instance for label, start in starts.items()}
                fallbacks = {label: start.fallbacks for label, start in starts.items()}
                multilingual = {label: start.entry.config for label, start in starts.items()}
                self.fixed_line_voices.update(
                    {label: self.__leg_voice_identity(cfg) for label, cfg in multilingual.items()}
                )

                # Use active synth's provider/voice for logging metadata, and buffer_size
                # Note that in the current state, buffer_size of other synth configs is ignored
                active_cfg = synth_config
                if active_label in multilingual:
                    active_cfg = multilingual[active_label]

                self.synthesizer_provider = active_cfg.get("provider", "unknown")
                self.synthesizer_voice = active_cfg.get("provider_config", {}).get("voice", "unknown")

                self.tools["synthesizer"] = SynthesizerPool(
                    synthesizers=synthesizers,
                    active_label=active_label,
                    multilingual_config=multilingual,
                    lazy_legs=True,
                    record_event=self.__record_lid_event,
                    fallbacks=fallbacks,
                    on_fallback=self.__on_synthesizer_fallback,
                )

                logger.info(f"SynthesizerPool created with labels={list(synthesizers.keys())}, active='{active_label}'")

                # Pre-render every language's handoff clip on its own voice (background;
                if self.language_switcher is not None and not self.turn_based_conversation:
                    # "default" has one wire format only on the web path.
                    if self.task_config["tools_config"]["output"]["provider"] != "default" or self.is_web_based_call:
                        self.handoff_prewarm_task = asyncio.create_task(self.__prewarm_handoff_clips())

                if self.task_config["tools_config"]["llm_agent"] is not None and llm_config is not None:
                    llm_config["buffer_size"] = active_cfg.get("buffer_size")
                return

            # --- Single synthesizer path (apna normal path) ---
            if "caching" in synth_config:
                caching = synth_config.pop("caching")
            else:
                caching = True
            fallbacks = synth_config.pop("fallbacks", None)

            provider_name = synth_config.pop("provider")
            synthesizer_class = SUPPORTED_SYNTHESIZER_MODELS.get(provider_name)
            provider_config = synth_config.pop("provider_config")
            self.__set_synthesizer_identity(
                provider_name,
                provider_config,
                synth_config.get("pronunciation_rules"),
                on_platform_key=not self.kwargs.get("synthesizer_key"),
            )
            self.fixed_line_voices[None] = tts_voice_identity(
                self.synthesizer_provider,
                provider_config,
                synth_config.get("pronunciation_rules"),
                synth_config.get("expressive_tags"),
            )
            if self.turn_based_conversation:
                synth_config["audio_format"] = "mp3"  # Hard code mp3 if we're connected through dashboard
            synth_config["stream"] = streams_pipeline(self.turn_based_conversation, self.enforce_streaming)

            # Telephony providers expect mulaw@8000Hz — force use_mulaw regardless of the
            # server-side kwarg (it defaults to False and only covers some synths), mirroring
            # the multilingual-pool path above. Synths that honor the kwarg (e.g. cartesia)
            # would otherwise stream raw PCM that telephony plays as mulaw → loud static.
            output_provider = self.task_config["tools_config"]["output"]["provider"]
            is_telephony = output_provider in SUPPORTED_OUTPUT_TELEPHONY_HANDLERS
            synthesizer_kwargs = self.kwargs.copy()
            if is_telephony:
                synthesizer_kwargs["use_mulaw"] = True
            elif self.is_web_based_call or output_provider == TelephonyProvider.FREESWITCH.value:
                # web/freeswitch play raw PCM @24k — synths must not emit telephony mulaw@8k
                synthesizer_kwargs["use_mulaw"] = False

            self.tools["synthesizer"] = synthesizer_class(
                **synth_config, **provider_config, **synthesizer_kwargs, caching=caching
            )
            if fallbacks:
                primary_config = {
                    "provider": provider_name,
                    "provider_config": provider_config,
                    "pronunciation_rules": synth_config.get("pronunciation_rules"),
                }
                self.__add_synthesizer_fallbacks(primary_config, fallbacks, synthesizer_kwargs)
            # if not self.turn_based_conversation:
            #     self.synthesizer_monitor_task = asyncio.create_task(self.tools['synthesizer'].monitor_connection())
            if self.task_config["tools_config"]["llm_agent"] is not None and llm_config is not None:
                llm_config["buffer_size"] = synth_config.get("buffer_size")

    def __set_synthesizer_identity(self, provider, provider_config, pronunciation_rules, on_platform_key):
        """What the call reads about the voice serving it: logs, health reports and the static clip cache key."""
        self.synthesizer_provider = provider
        self.synthesizer_voice = provider_config["voice"]
        self.synthesizer_voice_id = provider_config.get("voice_id")
        self.synthesizer_model = provider_config.get("model")
        self.synthesizer_render_settings = tts_render_settings(provider, provider_config)
        self.synthesizer_pronunciation_key = pronunciation_dictionary_key(
            provider, provider_config, pronunciation_rules, on_platform_key=on_platform_key
        )

    def __add_synthesizer_fallbacks(self, primary_config, fallbacks, synthesizer_kwargs):
        """A single voice with fallbacks runs as a one-voice pool, which moves it between providers."""
        label = self.language or DEFAULT_LANGUAGE_CODE
        start = self.__start_on_healthy(
            FallbackComponent.SYNTHESIZER,
            primary_config,
            self.tools["synthesizer"],
            self.__synthesizer_fallback_entries(fallbacks, synthesizer_kwargs),
        )
        serving = start.entry.config
        primary_voice = self.fixed_line_voices.pop(None)
        self.fixed_line_voices[label] = (
            primary_voice if serving is primary_config else self.__leg_voice_identity(serving)
        )
        if serving is not primary_config:
            self.__set_synthesizer_identity(
                serving["provider"],
                serving["provider_config"],
                serving.get("pronunciation_rules"),
                on_platform_key=not self.provider_api_keys.get(serving["provider"]),
            )
        self.tools["synthesizer"] = SynthesizerPool(
            synthesizers={label: start.instance},
            active_label=label,
            multilingual_config={label: serving},
            lazy_legs=True,
            fallbacks={label: start.fallbacks},
            on_fallback=self.__on_synthesizer_fallback,
        )
        logger.info(f"Synthesizer {self.synthesizer_provider} with fallbacks for '{label}'")

    def __plays_at_web_rate(self):
        """Web + FreeSWITCH play raw PCM at a fixed 24kHz, so every pool leg and fallback voice renders at it.

        Telephony and chat are untouched. Otherwise non-24k languages drift (e.g. Hindi too slow).
        """
        return self.is_web_based_call or (
            self.task_config["tools_config"]["output"]["provider"] == TelephonyProvider.FREESWITCH.value
        )

    def __leg_voice_identity(self, cfg):
        """The stored-clip key of a voice built by __build_synthesizer_leg, at the rate it plays."""
        provider_config = cfg["provider_config"]
        if self.__plays_at_web_rate():
            provider_config = {**provider_config, "sampling_rate": WEBCALL_TTS_SAMPLE_RATE}
        return tts_voice_identity(
            cfg["provider"], provider_config, cfg.get("pronunciation_rules"), cfg.get("expressive_tags")
        )

    def __build_synthesizer_leg(self, cfg, synthesizer_kwargs, fallback=False):
        """A synthesizer as a pool leg or fallback entry runs."""
        cfg = {key: value for key, value in cfg.items() if key != "fallbacks"}
        caching = cfg.pop("caching", True)
        provider_name = cfg.pop("provider")
        provider_config = cfg.pop("provider_config")

        if self.__plays_at_web_rate():
            provider_config = dict(provider_config)  # don't mutate the cached agent config
            provider_config["sampling_rate"] = WEBCALL_TTS_SAMPLE_RATE
            cfg.pop("sampling_rate", None)  # avoid passing sampling_rate twice to the synth

        if self.turn_based_conversation:
            cfg["audio_format"] = "mp3"
        cfg["stream"] = streams_pipeline(self.turn_based_conversation, self.enforce_streaming)

        cls = SUPPORTED_SYNTHESIZER_MODELS.get(provider_name)
        leg_kwargs = self.__pool_leg_kwargs(synthesizer_kwargs, "synthesizer_key", provider_name, fallback=fallback)
        return cls(**cfg, **provider_config, **leg_kwargs, caching=caching)

    def __synthesizer_fallback_entries(self, fallbacks, synthesizer_kwargs):
        entries = []
        for entry in fallbacks or []:
            # The agent's setting, so a streaming backup voice removes the tags the LLM keeps writing.
            entry = {**entry, "expressive_tags": self.expressive_tags}
            build = partial(self.__build_synthesizer_leg, entry, synthesizer_kwargs, fallback=True)
            model = (entry.get("provider_config") or {}).get("model")
            entries.append(FallbackEntry(entry["provider"], model, build, config=entry))
        return entries

    def __on_synthesizer_fallback(self, label, failed, replacement, entry, error, failed_config=None):
        # The engine is what request logs name each voice by, so usage on either side of the switch matches them.
        failed_info = {"provider": self.synthesizer_provider, "model": failed.get_engine()}
        self.fallback_recorder.record(
            FallbackComponent.SYNTHESIZER,
            failed_info,
            {"provider": entry.provider, "model": replacement.get_engine()},
            reason=FallbackReason.CONNECTION_ERROR,
            error=str(error) if error else None,
            replacement=replacement,
        )
        # Health is kept under the voice's configured model, as its own turns report it; usage under its engine.
        self.__spawn_health_report(
            FallbackComponent.SYNTHESIZER, failed_info["provider"], configured_model(failed_config)
        )
        self.__set_synthesizer_identity(
            entry.provider,
            entry.config["provider_config"],
            entry.config.get("pronunciation_rules"),
            on_platform_key=not self.provider_api_keys.get(entry.provider),
        )
        # Clips the fallback renders are its own, never stored under the voice that failed.
        self.fixed_line_voices[label] = self.__leg_voice_identity(entry.config)
        self._response_captures.clear()
        self._cb_synthesizer_connect_reported = False

    def __setup_llm(self, llm_config, task_id=0):
        if self.task_config["tools_config"]["llm_agent"] is not None:
            if task_id and task_id > 0:
                self.kwargs.pop("llm_key", None)
                self.kwargs.pop("base_url", None)
                self.kwargs.pop("api_version", None)
                self.kwargs.pop("openai_model_endpoints", None)

                if self._is_summarization_task() or self._is_extraction_task():
                    llm_config["model"] = LLM_DEFAULT_CONFIGS["summarization"]["model"]
                    llm_config["provider"] = LLM_DEFAULT_CONFIGS["summarization"]["provider"]

            if llm_config["provider"] in SUPPORTED_LLM_PROVIDERS.keys():
                llm_class = SUPPORTED_LLM_PROVIDERS.get(llm_config["provider"])
                llm = llm_class(language=self.language, **llm_config, **self.kwargs)
                return llm
            else:
                raise Exception(f"LLM {llm_config['provider']} not supported")

    def __with_llm_fallbacks(self, llm):
        """The conversation LLM followed by the agent's fallback models, each built only when a turn needs it."""
        # Graph and knowledge-base agents keep their LLM settings one level down, under llm_config.
        fallbacks = (self.llm_agent_config.get("llm_config") or self.llm_agent_config).get("fallbacks") or []
        if not fallbacks:
            return llm
        # Per-call backend for each entry, in the same order; a missing one leaves the provider's env defaults.
        credentials = self.kwargs.get("llm_fallback_credentials") or []
        entries = []
        for index, entry in enumerate(fallbacks):
            llm_class = SUPPORTED_LLM_PROVIDERS.get(entry["provider"])
            if llm_class is None:
                logger.warning(f"LLM fallback provider {entry['provider']!r} is not supported, skipping it")
                continue
            config, kwargs = fallback_llm_arguments(
                self.llm_config, self.kwargs, entry, credentials[index] if index < len(credentials) else None
            )
            build = partial(llm_class, language=self.language, **config, **kwargs)
            entries.append(FallbackEntry(entry["provider"], entry["model"], build))
        logger.info(f"LLM fallbacks: {[f'{e.provider}/{e.model}' for e in entries]}")
        # What comes back into force if the call starts past the agent's own model and ends up on it after all.
        own_settings = {
            "llm_config": dict(self.llm_config),
            "meters": (self.on_turn_usage, self.on_overflow),
            "llm_key": self.kwargs.get("llm_key"),
        }
        own = FallbackEntry(self.llm_config.get("provider"), self.llm_config.get("model"), lambda: llm, own_settings)
        start = start_on_healthy(own, entries, self.unhealthy_providers.get(FallbackComponent.LLM) or ())
        passed_over = None
        if start.entry is not own:
            self.__on_llm_fallback(ProviderUnhealthy(), start.entry, None)
            passed_over = llm
        return FallbackLLM(
            start.instance,
            start.fallbacks,
            on_switch=self.__on_llm_fallback,
            on_retry=self.__on_llm_retry,
            passed_over=passed_over,
        )

    def __on_llm_retry(self, error, failed=None):
        """A failed attempt counts against the model even when its second try answers the turn."""
        failed = failed or {"provider": self.llm_config.get("provider"), "model": self.llm_config.get("model")}
        self.__spawn_health_report(FallbackComponent.LLM, failed["provider"], failed["model"])

    def __on_llm_fallback(self, error, entry, meta_info, failed=None):
        # A graph node on its own model names it; otherwise the agent's own LLM is the one that failed.
        failed = failed or {"provider": self.llm_config.get("provider"), "model": self.llm_config.get("model")}
        skipped = isinstance(error, ProviderUnhealthy)
        if skipped:
            reason = FallbackReason.PROVIDER_UNHEALTHY
        else:
            status = status_of(error)
            reason = f"http_{status}" if status else type(error).__name__
        self.fallback_recorder.record(
            FallbackComponent.LLM,
            failed,
            {"provider": entry.provider, "model": entry.model},
            reason=reason,
            error=None if skipped else str(error),
            meta_info=meta_info,
        )
        # A request the model refused (too long, filtered, malformed) still moves the call, but says nothing about
        # the provider's health.
        if is_provider_fault(error):
            self.__spawn_health_report(FallbackComponent.LLM, failed["provider"], failed["model"])
        if entry.config:
            # Back on the agent's own model: its settings, key and load meters apply again.
            self.llm_config.update(entry.config["llm_config"])
            self.on_turn_usage, self.on_overflow = entry.config["meters"]
            if entry.config["llm_key"] is not None:
                self.kwargs["llm_key"] = entry.config["llm_key"]
            return
        # Logs, latency rows and error attribution follow the model now serving.
        for key in REASONING_SETTINGS:
            self.llm_config.pop(key, None)
        self.llm_config["provider"], self.llm_config["model"] = entry.provider, entry.model
        # The agent's own backend no longer serves this call, so its load meters stop and its key is not the
        # serving provider's.
        self.on_turn_usage = self.on_overflow = None
        self.kwargs.pop("llm_key", None)

    def __spawn_health_report(self, component, provider, model):
        """A failure the call survived still counts against the provider that failed."""
        task = asyncio.create_task(self._report_provider_health(component.value, provider, model, False))
        self._cb_tasks.add(task)
        task.add_done_callback(self._cb_tasks.discard)

    def __get_agent_object(self, llm, agent_type, assistant_config=None):
        self.agent_type = agent_type
        if agent_type == "simple_llm_agent":
            llm_agent = StreamingContextualAgent(llm)
        elif agent_type == "graph_agent":
            logger.info("Setting up graph agent with rag-proxy-server support")
            llm_config = self.task_config["tools_config"]["llm_agent"].get("llm_config", {})
            rag_server_url = self.kwargs.get("rag_server_url", os.getenv("RAG_SERVER_URL", "http://localhost:8000"))

            logger.info(f"RAG server URL: {rag_server_url}")

            # Inject provider credentials for routing and response generation
            injected_cfg = {**llm_config, "rag_server_url": rag_server_url}
            if "llm_key" in self.kwargs:
                injected_cfg["llm_key"] = self.kwargs["llm_key"]
            if "base_url" in self.kwargs:
                injected_cfg["base_url"] = self.kwargs["base_url"]

            # Pass context_data for variable replacement in node prompts
            if self.context_data:
                injected_cfg["context_data"] = self.context_data

            if "api_version" in self.kwargs:
                injected_cfg["api_version"] = self.kwargs["api_version"]
            if "api_tools" in self.kwargs:
                injected_cfg["api_tools"] = self.kwargs["api_tools"]
            if "reasoning_effort" in self.kwargs:
                injected_cfg["reasoning_effort"] = self.kwargs["reasoning_effort"]
            if "reasoning_summary" in self.kwargs:
                injected_cfg["reasoning_summary"] = self.kwargs["reasoning_summary"]
            if "service_tier" in self.kwargs:
                injected_cfg["service_tier"] = self.kwargs["service_tier"]
            if "overflow_llm" in self.kwargs:
                injected_cfg["overflow_llm"] = self.kwargs["overflow_llm"]
            if "routing_reasoning_effort" in self.kwargs:
                injected_cfg["routing_reasoning_effort"] = self.kwargs["routing_reasoning_effort"]
            if "routing_max_tokens" in self.kwargs:
                injected_cfg["routing_max_tokens"] = self.kwargs["routing_max_tokens"]
            for key in (
                "routing_llm_key",
                "routing_base_url",
                "routing_api_version",
                "node_llm_credentials",
                "openai_model_endpoints",
            ):
                if self.kwargs.get(key) is not None:
                    injected_cfg[key] = self.kwargs[key]
            # Set when the caller serves the conversation LLM from a different backend than the agent's own.
            for key in ("aux_model", "aux_provider", "route_routing_to_conversation"):
                if key in self.kwargs:
                    injected_cfg[key] = self.kwargs[key]
            if self.llm_config.get("use_responses_api"):
                injected_cfg["use_responses_api"] = True
            if self.llm_config.get("compact_threshold"):
                injected_cfg["compact_threshold"] = self.llm_config["compact_threshold"]
            injected_cfg["buffer_size"] = self.task_config["tools_config"]["synthesizer"].get("buffer_size")
            injected_cfg["language"] = self.language
            # Same checks that set up the transcriber and synthesizer language pools.
            transcriber_config = self.task_config["tools_config"].get("transcriber") or {}
            injected_cfg["multilingual"] = bool(transcriber_config.get("multilingual")) or (
                "multilingual" in self.task_config["tools_config"]["synthesizer"]
            )
            injected_cfg["turn_based_conversation"] = self.turn_based_conversation
            if llm_config.get("static_start_opening"):
                injected_cfg["opening_language"] = graph_opening_language(self.task_config)
            injected_cfg["execution_id"] = self.run_id

            llm_agent = GraphAgent(injected_cfg, wrap_llm=self.__with_llm_fallbacks)
            # Node prompts are built per turn inside the graph agent, so it carries the guide itself.
            llm_agent.expression_guide = self.__with_expressive_tags_note("").strip()
            logger.info("Graph agent created with rag-proxy-server support")
        elif agent_type == "knowledgebase_agent":
            logger.info("Setting up knowledge agent with rag-proxy-server support")
            llm_config = self.task_config["tools_config"]["llm_agent"].get("llm_config", {})
            rag_server_url = self.kwargs.get("rag_server_url", os.getenv("RAG_SERVER_URL", "http://localhost:8000"))

            logger.info(f"RAG server URL: {rag_server_url}")

            # Inject provider credentials and endpoints into KnowledgeAgent config
            injected_cfg = {**llm_config, "rag_server_url": rag_server_url}
            if "llm_key" in self.kwargs:
                injected_cfg["llm_key"] = self.kwargs["llm_key"]
            if "base_url" in self.kwargs:
                injected_cfg["base_url"] = self.kwargs["base_url"]
            if "api_version" in self.kwargs:
                injected_cfg["api_version"] = self.kwargs["api_version"]
            if "api_tools" in self.kwargs:
                injected_cfg["api_tools"] = self.kwargs["api_tools"]
            if "reasoning_effort" in self.kwargs:
                injected_cfg["reasoning_effort"] = self.kwargs["reasoning_effort"]
            if "reasoning_summary" in self.kwargs:
                injected_cfg["reasoning_summary"] = self.kwargs["reasoning_summary"]
            if "service_tier" in self.kwargs:
                injected_cfg["service_tier"] = self.kwargs["service_tier"]
            if "overflow_llm" in self.kwargs:
                injected_cfg["overflow_llm"] = self.kwargs["overflow_llm"]
            if "openai_model_endpoints" in self.kwargs:
                injected_cfg["openai_model_endpoints"] = self.kwargs["openai_model_endpoints"]
            if self.llm_config.get("use_responses_api"):
                injected_cfg["use_responses_api"] = True
            if self.llm_config.get("compact_threshold"):
                injected_cfg["compact_threshold"] = self.llm_config["compact_threshold"]
            injected_cfg["buffer_size"] = self.task_config["tools_config"]["synthesizer"].get("buffer_size")
            injected_cfg["language"] = self.language
            injected_cfg["execution_id"] = self.run_id

            llm_agent = KnowledgeBaseAgent(injected_cfg, wrap_llm=self.__with_llm_fallbacks)
            logger.info("Knowledge agent created with rag-proxy-server support")
        else:
            raise f"{agent_type} Agent type is not created yet"
        return llm_agent

    def __setup_s2s(self):
        """Validate the S2S config. The provider itself is built once prompts are loaded."""
        self.s2s = S2SConfig(**self.s2s_config)
        self.s2s_provider_name = self.s2s.provider
        self.s2s_model = self.s2s.provider_config.model
        # Not in _run_s2s_conversation: message_task_new sets this and is scheduled first.
        self._s2s_stream_ready = asyncio.Event()
        logger.info(f"S2S agent configured | provider={self.s2s_provider_name} model={self.s2s_model}")

    def __setup_tasks(self, llm=None, agent_type=None, assistant_config=None):
        if self.task_config["task_type"] == "conversation" and not self.__is_multiagent():
            self.tools["llm_agent"] = self.__get_agent_object(llm, agent_type, assistant_config)
        elif self.__is_multiagent():
            return self.__get_agent_object(llm, agent_type, assistant_config)
        elif self.task_config["task_type"] == "extraction":
            logger.info("Setting up extraction agent")
            self.tools["llm_agent"] = ExtractionContextualAgent(llm, prompt=self.system_prompt)
            self.extracted_data = None
        elif self.task_config["task_type"] == "summarization":
            logger.info("Setting up summarization agent")
            self.tools["llm_agent"] = SummarizationContextualAgent(llm, prompt=self.system_prompt)
            self.summarized_data = None
        logger.info("prompt and config setup completed")

    ########################
    # Helper methods
    ########################

    def __get_final_prompt(self, prompt, today, current_time, current_timezone):
        enriched_prompt = prompt
        if self.context_data is not None:
            enrich_context_with_time_variables(self.context_data, current_timezone)
            enriched_prompt = update_prompt_with_context(enriched_prompt, self.context_data)
        notes = "### Note:\n"
        if self._is_conversation_task() and self.use_fillers:
            notes += f"1.{FILLER_PROMPT}\n"
        notes = self.__with_expressive_tags_note(notes)
        return f"{enriched_prompt}\n{notes}\n{DATE_PROMPT.format(today, current_time, current_timezone)}"

    async def load_prompt(self, assistant_name, task_id, local, **kwargs):
        if self.task_config["task_type"] == "webhook":
            return

        agent_type = (self.task_config["tools_config"].get("llm_agent") or {}).get("agent_type", "simple_llm_agent")
        self.is_local = local
        if self.tts_response_cache_config and self._is_conversation_task():
            self.tts_response_cache = TtsResponseCache(
                **self.tts_response_cache_config, memory=self.clip_memory, local=local
            )
            wire_format = self.__fixed_line_wire_format()
            for voice_identity in self.fixed_line_voices.values() if wire_format else ():
                self.tts_response_cache.warm(self.tts_response_cache.prefix(voice_identity, wire_format))
        if task_id == 0:
            if (
                self.context_data
                and "recipient_data" in self.context_data
                and self.context_data["recipient_data"]
                and self.context_data["recipient_data"].get("timezone", None)
            ):
                self.timezone = pytz.timezone(self.context_data["recipient_data"]["timezone"])
        current_date, current_time = get_date_time_from_timezone(self.timezone)

        prompt_responses = kwargs.get("prompt_responses", None)
        if not prompt_responses:
            prompt_responses = await get_prompt_responses(assistant_id=self.assistant_id, local=self.is_local)

        current_task = "task_{}".format(task_id + 1)
        if self.__is_multiagent():
            logger.info(
                f"Getting {current_task} from prompt responses of type {type(prompt_responses)}, prompt responses key {prompt_responses.keys()}"
            )
            prompts = prompt_responses.get(current_task, None)
            self.prompt_map = {}
            for agent in self.task_config["tools_config"]["llm_agent"]["llm_config"]["agent_map"]:
                prompt = prompts[agent]["system_prompt"]
                prompt = self.__prefill_prompts(self.task_config, prompt, self.task_config["task_type"])
                prompt = self.__get_final_prompt(prompt, current_date, current_time, self.timezone)
                if agent == self.task_config["tools_config"]["llm_agent"]["llm_config"]["default_agent"]:
                    self.system_prompt = {"role": "system", "content": prompt}
                self.prompt_map[agent] = prompt
            logger.info(f"Initialised prompt dict for {list(self.prompt_map)}")
        else:
            self.prompts = self.__prefill_prompts(
                self.task_config, prompt_responses.get(current_task, None), self.task_config["task_type"]
            )

        if "system_prompt" in self.prompts:
            # This isn't a graph based agent
            enriched_prompt = self.prompts["system_prompt"]
            if self.context_data and self.context_data.get("recipient_data", {}).get("call_sid"):
                self.call_sid = self.context_data["recipient_data"]["call_sid"]

            enriched_prompt = structure_system_prompt(
                self.prompts["system_prompt"],
                self.run_id,
                self.assistant_id,
                self.call_sid,
                self.context_data,
                self.timezone,
                self.is_web_based_call,
                self.language,
                self.language,
            )

            notes = ""
            if self._is_conversation_task() and self.use_fillers:
                notes = "### Note:\n"
                notes += f"1.{FILLER_PROMPT}\n"
            notes = self.__with_expressive_tags_note(notes)

            final_prompt = f"\n## Agent Prompt:\n\n{enriched_prompt}\n{notes}\n\n## Transcript:\n"
            self.prompts["system_prompt"] = final_prompt

            self.system_prompt = {"role": "system", "content": final_prompt}
        else:
            self.system_prompt = {"role": "system", "content": ""}

        self.conversation_history.setup_system_prompt(self.system_prompt)

        self.multilingual_prompts = {}
        raw_multilingual = prompt_responses.get(current_task, {}).get("multilingual_prompts", {})
        if raw_multilingual and not self.__is_multiagent():
            for lang_code, lang_prompt in raw_multilingual.items():
                enriched = structure_system_prompt(
                    lang_prompt,
                    self.run_id,
                    self.assistant_id,
                    self.call_sid,
                    self.context_data,
                    self.timezone,
                    self.is_web_based_call,
                    lang_code,
                    self.language,
                )
                notes = ""
                if self._is_conversation_task() and self.use_fillers:
                    notes = "### Note:\n"
                    notes += f"1.{FILLER_PROMPT}\n"
                notes = self.__with_expressive_tags_note(notes)
                self.multilingual_prompts[lang_code] = f"\n## Agent Prompt:\n\n{enriched}\n{notes}\n\n## Transcript:\n"
            logger.info(f"Loaded multilingual prompts for languages: {list(self.multilingual_prompts.keys())}")

        # Pin the STARTING language for LID-switch calls. Drift is not switch-only: QA showed
        # the main LLM opening partly in Hindi before any switch ever happened (7c7d4b00) and
        # closing in English after a clean all-Telugu run (a39f691c) — a switch-time-only note
        # cannot cover either. Multilingual path only; single-language agents are untouched.
        # A language-locked call gets its lock note instead, the only language order it ever carries.
        if self.system_prompt.get("content"):
            if language_locked(self.task_config["tools_config"]):
                self.__apply_language_directive(self.language, language_lock_note(self.language))
            elif self.language_switcher is not None:
                self.__apply_language_directive(self.language)

        # If using knowledge_agent, inject the prompt into agent config so agent can read it
        try:
            if self.__is_knowledgebase_agent() and "llm_agent" in self.task_config["tools_config"]:
                if "llm_config" in self.task_config["tools_config"]["llm_agent"]:
                    self.task_config["tools_config"]["llm_agent"]["llm_config"]["prompt"] = self.system_prompt[
                        "content"
                    ]
        except Exception as e:
            logger.error(f"Failed to inject prompt into knowledge agent config: {e}")

    def __prefill_prompts(self, task, prompt, task_type):
        if (
            self.context_data
            and "recipient_data" in self.context_data
            and self.context_data["recipient_data"]
            and self.context_data["recipient_data"].get("timezone", None)
        ):
            self.timezone = pytz.timezone(self.context_data["recipient_data"]["timezone"])
        current_date, current_time = get_date_time_from_timezone(self.timezone)

        if not prompt and task_type in ("extraction", "summarization"):
            if task_type == "extraction":
                extraction_json = (
                    task.get("tools_config").get("llm_agent", {}).get("llm_config", {}).get("extraction_json")
                )
                # Schema goes in as a .format() argument, so variables inside it reached the model as literal braces.
                if isinstance(extraction_json, str):
                    extraction_json = update_prompt_with_context(extraction_json, self.context_data)
                prompt = EXTRACTION_PROMPT.format(current_date, current_time, self.timezone, extraction_json)
                return {"system_prompt": prompt}
            elif task_type == "summarization":
                return {"system_prompt": SUMMARIZATION_PROMPT}
        return prompt

    def __process_stop_words(self, text_chunk, meta_info):
        # THis is to remove stop words. Really helpful in smaller 7B models
        if "end_of_llm_stream" in meta_info and meta_info["end_of_llm_stream"] and "user" in text_chunk[-5:].lower():
            if text_chunk[-5:].lower() == "user:":
                text_chunk = text_chunk[:-5]
            elif text_chunk[-4:].lower() == "user":
                text_chunk = text_chunk[:-4]

        # index = text_chunk.find("AI")
        # if index != -1:
        #     text_chunk = text_chunk[index+2:]
        return text_chunk

    def pending_assistant_for_response(self, response_uid):
        """(sequence_id, staged entry) of a reply still staged; (None, None) when it is not."""
        for sequence_id, staged in self._pending_assistant_history.items():
            if staged["response_uid"] == response_uid:
                return sequence_id, staged
        return None, None

    def sent_text_for_response(self, response_uid):
        """The LLM text of a reply, staged or already in history; empty when unknown."""
        staged = self.pending_assistant_for_response(response_uid)[1]
        if staged:
            return str(staged["content"]).strip()
        for msg in reversed(self.conversation_history.messages):
            if msg.get("role") == "assistant" and msg.get("response_uid") == response_uid:
                return (msg.get("content") or "").strip()
        return ""

    def update_transcript_for_interruption(self, original_stream, heard_text):
        """Trim original response to match what was actually heard."""
        if original_stream is None:
            return heard_text.strip() if heard_text else None

        if not heard_text or not heard_text.strip():
            return ""

        if self.expressive_tags:
            # What the voice spoke has no tags (or its own), so compare words with words.
            original_stream = self.__words_only(original_stream)
            heard_text = self.__words_only(heard_text)
        heard_text = heard_text.strip()

        # Try exact match
        index = original_stream.find(heard_text)
        if index != -1:
            return original_stream[: index + len(heard_text)]

        # Try progressively shorter prefixes (handles synthesizer trailing spaces)
        if len(heard_text) > 3 and original_stream[:3] == heard_text[:3]:
            for i in range(len(heard_text), 0, -1):
                partial = heard_text[:i].strip()
                if partial and original_stream.startswith(partial):
                    return partial

        # heard_text not found in original — stale/mismatched turn data.
        # Treat as unheard rather than corrupting the message with foreign text.
        logger.warning(
            f"update_transcript_for_interruption: heard_text not found in original; treating as unheard. "
            f"original[:30]={original_stream[:30]!r} heard[:30]={heard_text[:30]!r}"
        )
        return ""

    def __billed_characters(self, text):
        """Characters billed for a line: with expressive tags on, the spoken words only, as a live reply is billed."""
        return len(self.__words_only(text) if self.expressive_tags else text)

    def __output_messages(self, history):
        """The call's messages for the transcript; with expressive tags on, the agent's lines without their tags."""
        messages = self._prepare_precise_transcript_messages(history)
        if self.expressive_tags:
            for message in messages:  # copies: the LLM's own history keeps the tags it wrote
                if message.get("role") == "assistant" and isinstance(message.get("content"), str):
                    message["content"] = self.__words_only(message["content"], whole_call=True)
        return messages

    def __words_only(self, text, whole_call=False):
        """The agent's line without tags, as its voice speaks it. Bracketed text goes too when the voice takes it as a
        tag or skips it; for the whole call's transcript, only when every voice the call had does."""
        synth = self.tools.get("synthesizer")
        if not isinstance(synth, SynthesizerPool):
            voices = [synth]
        elif whole_call:
            voices = [*synth.retired, *synth.synthesizers.values()]
        else:
            voices = [synth.synthesizers.get(synth.active_label)]
        caps = [getattr(v, "expression_capabilities", lambda: expression_tags.NO_TAGS)() for v in voices]
        brackets = bool(caps) and all(c.raw_brackets or c.drops_brackets for c in caps)
        return expression_tags.remove_tags(text, brackets=brackets)

    def __with_expressive_tags_note(self, notes):
        """The prompt notes plus a guide to the tags the agent's voice performs, when expressive tags are on.

        No guide when any language's voice or backup voice lacks the tag step: that voice would speak the tags aloud."""
        synth = self.tools.get("synthesizer")
        pool = isinstance(synth, SynthesizerPool)
        voices = list(synth.synthesizers.values()) if pool else [synth]
        backups = [entry.provider for entries in synth.fallbacks.values() for entry in entries] if pool else []
        handled = all(
            getattr(v, "expressive_tags", False) is True and hasattr(v, "expression_capabilities") for v in voices
        ) and all(
            # elevenlabs is a factory over its two streaming voices, which both take tags
            provider == SynthesizerProvider.ELEVENLABS.value
            or hasattr(SUPPORTED_SYNTHESIZER_MODELS.get(provider), "expression_capabilities")
            for provider in backups
        )
        if not (self.expressive_tags and self._is_conversation_task() and handled):
            return notes
        active = synth.synthesizers.get(synth.active_label) if pool else synth
        guide = expression_tags.prompt_guide(active.expression_capabilities())
        if not guide:
            return notes
        return (notes or "### Note:\n") + f"{guide}\n"

    @staticmethod
    def _trim_partial_to_complete_words(text):
        partial_text = (text or "").strip()
        if not partial_text:
            return ""

        last_space = partial_text.rfind(" ")
        if last_space <= 0:
            return ""
        return partial_text[:last_space]

    @staticmethod
    def _normalized_transcript_text(text):
        return " ".join((text or "").strip().split())

    @classmethod
    def _prepare_precise_transcript_messages(cls, messages):
        cleaned = []
        for message in copy.deepcopy(messages):
            role = message.get("role")
            content = message.get("content")
            role_value = role.value if hasattr(role, "value") else role

            if cleaned and role_value == "user":
                previous = cleaned[-1]
                previous_role = previous.get("role")
                previous_role_value = previous_role.value if hasattr(previous_role, "value") else previous_role
                if previous_role_value == "user":
                    current_text = cls._normalized_transcript_text(content)
                    previous_text = cls._normalized_transcript_text(previous.get("content"))
                    if current_text and previous_text and current_text.startswith(previous_text):
                        logger.info(
                            "Collapsing overlapping user transcript in precise transcript: previous=%r current=%r",
                            previous.get("content"),
                            content,
                        )
                        cleaned[-1] = message
                        continue

            cleaned.append(message)

        return cleaned

    @staticmethod
    def _get_latest_turn_id_from_marks(mark_events_data):
        latest_turn_id = None
        latest_counter = -1
        for _, mark_data in mark_events_data:
            if mark_data.get("type") in NON_EVIDENCE_MARK_TYPES:
                continue
            turn_id = mark_data.get("turn_id")
            if turn_id is None:
                continue
            counter = mark_data.get("counter", -1)
            if counter >= latest_counter:
                latest_counter = counter
                latest_turn_id = turn_id
        return latest_turn_id

    @staticmethod
    def _get_latest_response_uid_from_marks(mark_events_data):
        latest_response_uid = None
        latest_counter = -1
        for _, mark_data in mark_events_data:
            if mark_data.get("type") in NON_EVIDENCE_MARK_TYPES:
                continue
            response_uid = mark_data.get("response_uid")
            if response_uid is None:
                continue
            counter = mark_data.get("counter", -1)
            if counter >= latest_counter:
                latest_counter = counter
                latest_response_uid = response_uid
        return latest_response_uid

    def _get_latest_assistant_turn_id(self):
        for msg in reversed(self.conversation_history.messages):
            if msg.get("role") == ChatRole.ASSISTANT and msg.get("turn_id") is not None:
                return msg.get("turn_id")
        return None

    def _get_latest_assistant_response_uid(self):
        for msg in reversed(self.conversation_history.messages):
            if msg.get("role") == ChatRole.ASSISTANT and msg.get("response_uid") is not None:
                return msg.get("response_uid")
        return None

    def _has_interruptible_mark_activity(self):
        for mark_data in self.mark_event_meta_data.mark_event_meta_data.values():
            if mark_data.get("type") == "pre_mark_message":
                continue
            if mark_data.get("turn_id") is not None:
                return True
            sequence_id = mark_data.get("sequence_id")
            if sequence_id is not None and sequence_id != -1:
                return True
        return False

    def _inflight_response_activity(self, exclude_sequence_id=None) -> dict:
        """Snapshot of the signals that mean an assistant response is in flight.

        Single definition shared by the barge-in path (_handle_transcriber_output)
        and the language-switch path so the meaning of "response in flight" can't
        drift between them. The truthiness of the dict's values is the answer
        (gate with any(activity.values())); the dict itself is log-friendly.

        exclude_sequence_id: the barge-in path passes the current turn's
        sequence_id so the fresh turn's own response isn't counted; the
        language-switch path passes None because on a confirmed switch every
        pending response is stale old-language output.
        """
        # tools.get: a decide racing teardown reaches this after cleanup removed the input
        # tool — a KeyError here loses the whole telemetry record.
        input_tool = self.tools.get("input")
        return {
            "response_in_pipeline": self.response_in_pipeline,
            "audio_playing": input_tool.is_audio_being_played_to_user() if input_tool is not None else False,
            "pending_marks": self._has_interruptible_mark_activity(),
            "pending_sequences": self.interruption_manager.has_pending_responses_excluding(exclude_sequence_id),
            "pending_generation": (self.llm_task is not None and not self.llm_task.done())
            or (self.execute_function_call_task is not None and not self.execute_function_call_task.done()),
        }

    def raw_heard_text(self, response_uid, turn_id):
        """The ACKed text accumulated for a reply, unstripped so a tail can be joined at the spoken boundary.
        A None id falls back to that store's last heard id."""
        input_handler = self.tools["input"]
        sources = (
            (input_handler, "response_heard_by_response", response_uid, "last_heard_response_uid"),
            (input_handler, "response_heard_by_turn", turn_id, "last_heard_turn_id"),
            (self.mark_event_meta_data, "heard_text_by_response", response_uid, "last_heard_response_uid"),
            (self.mark_event_meta_data, "heard_text_by_turn", turn_id, "last_heard_turn_id"),
        )
        for owner, store_name, key, last_heard_name in sources:
            if key is None:
                key = getattr(owner, last_heard_name, None)
            text = getattr(owner, store_name, {}).get(key) if key is not None else None
            if text and text.strip():
                return text
        return ""

    def estimate_played_text_for_time(self, pending_chunks, actual_play_time):
        """Credit whole chunks that fit in actual_play_time, then a word-trimmed proportional
        slice of the chunk the clock lands in."""
        played_text = []
        cumulative_duration = 0
        for chunk in pending_chunks:
            if cumulative_duration >= actual_play_time:
                break
            chunk_duration = chunk.duration
            if cumulative_duration + chunk_duration <= actual_play_time:
                played_text.append(chunk.text)
            else:
                remaining_time = actual_play_time - cumulative_duration
                proportion = remaining_time / chunk_duration if chunk_duration > 0 else 0
                char_count = int(len(chunk.text) * proportion)
                partial_text = chunk.text[:char_count]
                if partial_text and char_count < len(chunk.text):
                    partial_text = self._trim_partial_to_complete_words(partial_text)
                if partial_text:
                    played_text.append(partial_text)
            cumulative_duration += chunk_duration
        return "".join(played_text)

    @staticmethod
    def _playback_chunks(marks):
        """Marks as the playback estimate reads them. A request's closing mark (`closing_pause_ms` set) carries the
        text of the whole request, and its speech ended that many ms of pause before the mark: the text is placed
        there at zero length, so a clock inside the pause credits the whole request."""
        chunks = []
        for mark_data in marks:
            chunk = PlaybackChunk(
                text=mark_data.get("text_synthesized") or "",
                duration=mark_data.get("duration", 0),
                sent_ts=mark_data.get("sent_ts") or 0,
            )
            pause_ms = mark_data.get("closing_pause_ms")
            if chunk.text and pause_ms is not None:
                pause, moved = pause_ms / 1000, 0.0
                while pause > 0 and chunks and not chunks[-1].text:
                    last = chunks.pop()
                    taken = min(pause, last.duration)
                    pause, moved = pause - taken, moved + taken
                    if taken < last.duration:
                        chunks.append(dataclasses.replace(last, duration=last.duration - taken))
                        break
                chunks.append(dataclasses.replace(chunk, duration=0))
                chunk = dataclasses.replace(chunk, text="", duration=moved + chunk.duration)
            chunks.append(chunk)
        return chunks

    @classmethod
    def _pending_text_chunks(cls, mark_events_data, target_turn_id):
        """The target turn's pending audio for the playback estimate, or none when no mark carries text."""
        chunks = cls._playback_chunks(
            mark_data
            for _, mark_data in mark_events_data
            if mark_data.get("type", "") not in NON_EVIDENCE_MARK_TYPES
            and (target_turn_id is None or mark_data.get("turn_id") == target_turn_id)
        )
        # Text-less marks before a mark with text are its audio: they keep their playing time, and the turn's first
        # mark starts the clock.
        return chunks if any(chunk.text for chunk in chunks) else []

    async def sync_history(
        self, mark_events_data, interruption_processed_at, extend_with_playback_estimate=False, caller_onset=None
    ):
        """Sync history to reflect only what was actually spoken. Uses confirmed text or falls back to pending marks.
        extend_with_playback_estimate: credit the unACKed tail proportionally to the wall clock
        elapsed since the last ACK (marks can lag playback and get lost).
        caller_onset: a barge-in's speech onset; nothing after it is credited, since the caller talked over it."""
        # A barge-in is detected words after the caller starts; don't credit what they spoke over.
        heard_until = (
            interruption_processed_at if caller_onset is None else min(interruption_processed_at, caller_onset)
        )
        try:
            mark_events_data = list(mark_events_data)
            target_turn_id = self._get_latest_turn_id_from_marks(mark_events_data)
            target_response_uid = self._get_latest_response_uid_from_marks(mark_events_data)
            # Track whether target came from actual evidence (marks / acked text) vs a
            # blind fallback.  We must NOT trim a previously-committed message (e.g. a
            # filler) when a *later* interruption has no pending marks at all.
            target_from_evidence = target_turn_id is not None or target_response_uid is not None
            if target_turn_id is None:
                target_turn_id = getattr(self.tools.get("input"), "last_heard_turn_id", None)
            if target_response_uid is None:
                target_response_uid = getattr(self.tools.get("input"), "last_heard_response_uid", None)
            target_from_evidence = target_from_evidence or target_turn_id is not None or target_response_uid is not None
            if target_turn_id is None:
                target_turn_id = self._get_latest_assistant_turn_id()
            if target_response_uid is None:
                target_response_uid = self._get_latest_assistant_response_uid()
            logger.info(
                f"sync_history: target_turn_id={target_turn_id} target_response_uid={target_response_uid} marks={len(mark_events_data)} "
                f"mark_ids={[mid for mid, _ in mark_events_data]}"
            )
            input_handler = self.tools["input"]
            raw_heard = self.raw_heard_text(target_response_uid, target_turn_id)
            if not raw_heard.strip():
                # Only fall back to global accumulator when target_turn_id is unknown.
                # With a known target turn, the global can hold stale text from a
                # previous turn (e.g. acked post-tool audio before reset), which
                # would corrupt the wrong message.
                if target_turn_id is None:
                    raw_heard = input_handler.response_heard_by_user or ""
                    target_turn_id = getattr(input_handler, "last_heard_turn_id", None)
            response_heard = raw_heard.strip()
            logger.info(f"sync_history: response_heard len={len(response_heard) if response_heard else 0}")
            if response_heard:
                logger.info(f"response_heard (last 10 chars): {response_heard[-10:]}")

            if extend_with_playback_estimate and response_heard:
                last_acked = self.mark_event_meta_data.get_last_acked_mark_for_turn(target_turn_id)
                last_acked_sent_ts = (last_acked or {}).get("sent_ts") or 0
                pending_tail = []
                for mark_id, mark_data in mark_events_data:
                    if mark_data.get("type") in NON_EVIDENCE_MARK_TYPES:
                        continue
                    if target_turn_id is not None and mark_data.get("turn_id") != target_turn_id:
                        continue
                    # A lost mark from before the last ACK isn't the tail; its text would land after later text.
                    sent_ts = mark_data.get("sent_ts") or 0
                    if sent_ts and sent_ts <= last_acked_sent_ts:
                        continue
                    # Text-less marks (Azure sets text on a sentence's last chunk only) still take playback time.
                    pending_tail.append(mark_data)
                pending_tail = self._playback_chunks(pending_tail)
                if pending_tail and last_acked:
                    # Proportional by the wall clock since playback of the tail could start: the last ACK,
                    # or the tail's send if it was still being generated then. The ACK lags true playout end,
                    # so this window under-credits — it can't stamp unheard text.
                    tail_start = max(last_acked["ack_ts"], pending_tail[0].sent_ts)
                    tail_play_time = max(0.0, heard_until - tail_start)
                    tail_text = self.estimate_played_text_for_time(pending_tail, tail_play_time)
                    if tail_text:
                        logger.info(
                            f"sync_history: crediting unacked tail ({tail_play_time:.2f}s elapsed, {len(tail_text)} chars)"
                        )
                        # The unstripped heard text keeps the chunk boundary as spoken; a guessed space can split a word.
                        response_heard = (raw_heard + tail_text).strip()

            if not response_heard:
                pending_chunks = self._pending_text_chunks(mark_events_data, target_turn_id)

                if pending_chunks:
                    first_sent_ts = pending_chunks[0].sent_ts
                    if first_sent_ts > 0:
                        time_since_first_send = heard_until - first_sent_ts
                        actual_play_time = max(0, time_since_first_send)
                    else:
                        elapsed_time = heard_until - self.tools["input"].get_current_mark_started_time()
                        actual_play_time = max(0, elapsed_time)

                    estimated = self.estimate_played_text_for_time(pending_chunks, actual_play_time)
                    if estimated:
                        response_heard = estimated
                        logger.info(
                            f"Estimated played text (last 10 chars): {response_heard[-10:]}, len={len(response_heard)}"
                        )
                else:
                    # No text_synthesized on marks (streaming synths). Group pending
                    # marks by turn_id and use audio duration to determine play state.
                    pending_by_turn = {}  # turn_id → {seq_ids: set, pending_dur: float}
                    for _, mark_data in mark_events_data:
                        if mark_data.get("type") == "pre_mark_message":
                            continue
                        t_id = mark_data.get("turn_id")
                        s_id = mark_data.get("sequence_id")
                        if t_id is None:
                            continue
                        entry = pending_by_turn.setdefault(t_id, {"seq_ids": set(), "pending_dur": 0.0})
                        if s_id is not None and s_id != -1:
                            entry["seq_ids"].add(s_id)
                        entry["pending_dur"] += mark_data.get("duration", 0.0)

                    if not pending_by_turn:
                        if target_turn_id is None:
                            logger.info(
                                "No pending marks with turn_id and no target_turn_id; "
                                "skipping trim to avoid removing non-turn assistant messages like welcome"
                            )
                            return
                        if not target_from_evidence:
                            # target_turn_id was obtained via blind fallback (_get_latest_assistant_turn_id)
                            # with no marks and no ack evidence — this is a second cleanup after a
                            # previous one already committed the filler.  Do NOT remove it.
                            logger.info(
                                f"No pending marks and target_turn_id={target_turn_id} came from blind fallback; "
                                "skipping trim to avoid removing already-committed history"
                            )
                            return
                        logger.info(
                            "No pending marks with turn_id to estimate played text; "
                            f"will trim target_turn_id={target_turn_id} as unheard"
                        )
                        response_heard = ""

                    else:
                        # Use the most recently interrupted turn
                        t_id = target_turn_id if target_turn_id in pending_by_turn else max(pending_by_turn.keys())
                        target_turn_id = t_id
                        info = pending_by_turn[t_id]
                        msg = self._turn_msg_map.get(t_id)
                        full_text = (msg.get("content") or "") if msg else ""

                        # Sum total audio duration across ALL sequences for this turn
                        # (not just sequences with pending marks), so that fully-acked
                        # early sequences are included in the proportion calculation.
                        total_dur = sum(
                            seq_stat.total_audio_duration
                            for seq_stat in self.mark_event_meta_data._mark_stats.per_sequence.values()
                            if seq_stat.turn_id == t_id
                        )
                        if total_dur <= 0:
                            # Fallback: use only pending sequences (may underestimate)
                            total_dur = sum(
                                self.mark_event_meta_data._mark_stats.per_sequence[s].total_audio_duration
                                for s in info["seq_ids"]
                                if s in self.mark_event_meta_data._mark_stats.per_sequence
                            )

                        if total_dur <= 0:
                            logger.info(f"turn_id={t_id}: no duration stats, treating as fully unheard")
                            response_heard = ""
                        else:
                            heard_dur = max(0.0, total_dur - info["pending_dur"])
                            proportion = min(1.0, heard_dur / total_dur)
                            logger.info(
                                f"turn_id={t_id}: total={total_dur:.3f}s pending={info['pending_dur']:.3f}s proportion={proportion:.2f}"
                            )

                            if proportion >= 1.0:
                                # Fully played — nothing to trim
                                return

                            if proportion > 0 and full_text.strip():
                                char_count = int(len(full_text.strip()) * proportion)
                                if char_count < len(full_text.strip()):
                                    partial_text = self._trim_partial_to_complete_words(full_text.strip()[:char_count])
                                    char_count = len(partial_text)
                                response_heard = full_text.strip()[:char_count]
                                logger.info(f"turn_id={t_id}: partial, heard (last 20): {response_heard[-20:]!r}")
                            else:
                                response_heard = ""
                                logger.info(f"turn_id={t_id}: nothing heard")

            # TTS alignment drops characters, so its text only says how far playback got; the words come from the LLM text.
            if target_response_uid is not None and response_heard:
                sent_text = self.sent_text_for_response(target_response_uid)
                # v3 sends "word " chunks; a trailing space would match past the word and trim it.
                matched = [
                    block
                    for block in difflib.SequenceMatcher(
                        None, sent_text, response_heard.rstrip(), autojunk=False
                    ).get_matching_blocks()
                    if block.size
                ]
                if matched:
                    # Align instead of measuring: chunker spaces and dropped characters make lengths disagree.
                    end = matched[-1].a + matched[-1].size
                    # A dropped final matra or punctuation mark was still played with its word.
                    while end < len(sent_text) and unicodedata.category(sent_text[end])[0] in ("P", "M"):
                        end += 1
                    cut = sent_text[:end]
                    if end < len(sent_text) and not sent_text[end].isspace():
                        cut = self._trim_partial_to_complete_words(cut) or cut
                    response_heard = cut.strip()
                    logger.info(
                        f"sync_history: heard aligned to {end}/{len(sent_text)} chars, using LLM text {response_heard[-20:]!r}"
                    )

            # The duplicate check must compare a regenerated reply with what the caller heard, not what was sent.
            if self._last_spoken_assistant and self._last_spoken_assistant[0] == target_turn_id:
                self._last_spoken_assistant = (target_turn_id, response_heard) if response_heard else None

            if target_response_uid is not None and response_heard:
                logger.info(
                    f"sync_history: materializing assistant turn from heard audio | turn_id={target_turn_id} response_uid={target_response_uid} "
                    f"text={response_heard!r}"
                )
                # A reply still staged (its audio blocked before the commit) keeps its sequence_id and node.
                sequence_id, staged = self.pending_assistant_for_response(target_response_uid)
                stamps = (
                    {"sequence_id": sequence_id} | ({"node": staged["node"]} if staged.get("node") else {})
                    if staged
                    else {}
                )
                self.conversation_history.upsert_assistant_for_response(
                    target_response_uid, response_heard, interim=False, turn_id=target_turn_id, **stamps
                )
                self.conversation_history.upsert_assistant_for_response(
                    target_response_uid, response_heard, interim=True, turn_id=target_turn_id, **stamps
                )
                for i in range(len(self.conversation_history.messages) - 1, -1, -1):
                    msg = self.conversation_history.messages[i]
                    if msg.get("role") == "assistant" or str(msg.get("role")).lower() == "assistant":
                        if msg.get("response_uid") == target_response_uid or msg.get("turn_id") == target_turn_id:
                            self._turn_msg_map[target_turn_id] = msg
                            break

            if target_response_uid is not None:
                self.conversation_history.sync_response_after_interruption(
                    target_response_uid, response_heard, self.update_transcript_for_interruption
                )
                self.conversation_history.sync_interim_response_after_interruption(
                    target_response_uid, response_heard, self.update_transcript_for_interruption
                )
            else:
                self.conversation_history.sync_turn_after_interruption(
                    target_turn_id, response_heard, self.update_transcript_for_interruption
                )
                self.conversation_history.sync_interim_turn_after_interruption(
                    target_turn_id, response_heard, self.update_transcript_for_interruption
                )
            self._set_interruption_hint(response_heard)

        except Exception as e:
            logger.error(f"sync_history failed: {e}")
            import traceback

            traceback.print_exc()

    async def __cleanup_downstream_tasks(self, caller_onset=None):
        """caller_onset: when the caller began talking over the reply being cut, if this is a barge-in."""
        current_ts = time.time()
        logger.info(f"Cleaning up downstream task")
        start_time = time.time()
        # Reset before the first await, or the goodbye task resumes and commits the disconnect.
        if self._hangup_interruptible_window:
            self._cancel_pending_hangup()
        self._cancel_in_flight_llm_response()
        # The overlapped-final path re-arms after this cleanup, so the newest turn wins.
        if self.regen_settle_armed():
            self.regen_settle_task.cancel()
        self.regen_settle_payload = None
        with self.live_transcript.interruption() if self.live_transcript else nullcontext():
            await self.tools["output"].handle_interruption()
            # That cleared the pending final-chunk mark, whose echo is the only other thing that turns this flag off.
            if self.tools["input"].is_audio_being_played_to_user():
                self.tools["input"].update_is_audio_being_played(False, AudioPlaybackReason.DOWNSTREAM_CLEANUP)
            # Queued agent audio was cleared too, so the speaking window ends now, not at its playback end.
            self.interruption_manager.on_agent_speech_ended()
            # Before handle_interruption, which may itself drop the open turn's timer without recording it.
            self.tools["synthesizer"].abandon_open_turn()
            await self.tools["synthesizer"].handle_interruption()

            # handle_interruption clears the welcome's pending mark; its ACK would
            # otherwise be the only signal that flips this flag.
            if not self.tools["input"].welcome_message_played():
                self.tools["input"].is_welcome_message_played = True

            # Credit the chunk that was mid-playback, or the next reply re-asks what the caller already heard.
            await self.sync_history(
                self.mark_event_meta_data.fetch_cleared_mark_event_data().items(),
                current_ts,
                extend_with_playback_estimate=True,
                caller_onset=caller_onset,
            )
        self.tools["input"].reset_response_heard_by_user()

        self.interruption_manager.invalidate_pending_responses()
        self._drop_all_staged_assistant_history("cleanup_downstream_tasks")
        self.response_in_pipeline = False
        self._synthesis_awaiting_first_audio = False
        await self.tools["synthesizer"].flush_synthesizer_stream()

        # Stop the output loop first so that we do not transmit anything else
        if self.output_task is not None:
            logger.info(f"Cancelling output task")
            self.output_task.cancel()
        self.output_task = None

        if self.llm_task is not None:
            logger.info(f"Cancelling LLM Task")
            self.llm_task.cancel()
            self.llm_task = None

        if self.eager_llm_task is not None:
            logger.info(f"Cancelling Eager LLM Task")
            self.eager_llm_task.cancel()
            self.eager_llm_task = None
            self.eager_history_snapshot = None
            self.eager_meta_info = None

        if self.first_message_task is not None:
            logger.info("Cancelling first message task")
            self.first_message_task.cancel()
            self.first_message_task = None

        self.voicemail_handler.cancel_task()

        # self.synthesizer_task.cancel()
        # self.synthesizer_task = asyncio.create_task(self.__listen_synthesizer())
        for task in self.synthesizer_tasks:
            task.cancel()
        self.synthesizer_tasks = []

        logger.info(f"Synth Task cancelled seconds")
        if not self.buffered_output_queue.empty():
            logger.info(f"Output queue was not empty and hence emptying it")
            self.buffered_output_queue = asyncio.Queue()

        self._turn_audio_flushed.set()

        # restart output task
        self.output_task = asyncio.create_task(self.__process_output_loop())
        self.started_transmitting_audio = False  # Since we're interrupting we need to stop transmitting as well
        self.last_transmitted_timestamp = time.time()
        # clear_data() normally drops the playout estimate, but it runs after the provider's
        # clear send and is skipped if that raises, leaving a stale future deadline that would
        # hold the watchdog off. Drop it here so an interruption always clears it.
        self.mark_event_meta_data.drop_playout_estimate()
        logger.info(f"Cleaning up downstream tasks. Time taken to send a clear message {time.time() - start_time}")

    def __get_updated_meta_info(self, meta_info=None):
        # This is used in case there's silence from callee's side
        if meta_info is None:
            meta_info = self.tools["transcriber"].get_meta_info()
            logger.info(f"Metainfo {meta_info}")
        meta_info_copy = meta_info.copy()

        new_sequence_id = self.interruption_manager.get_next_sequence_id()
        meta_info_copy["sequence_id"] = new_sequence_id
        # Transcript/tool-call grouping needs a response-turn id that is stable
        # across all chunks and sub-steps of one response chain, but independent
        # from audio sequencing. sequence_id is for interruption/audio gating;
        # chunk_id is for chunking; turn_id is for transcript/history grouping.
        self._response_turn_id += 1
        meta_info_copy["turn_id"] = self._response_turn_id
        response_uid = str(uuid.uuid4())
        meta_info_copy["response_uid"] = response_uid
        meta_info_copy["response_group_uid"] = response_uid
        meta_info_copy.pop("parent_response_uid", None)
        logger.info(
            "BOLNA_TRACE_META new_response seq=%s turn=%s response_uid=%s group_uid=%s request_id=%s origin=%s",
            meta_info_copy.get("sequence_id"),
            meta_info_copy.get("turn_id"),
            meta_info_copy.get("response_uid"),
            meta_info_copy.get("response_group_uid"),
            meta_info_copy.get("request_id"),
            meta_info_copy.get("origin"),
        )

        return meta_info_copy

    def _spawn_followup_meta_info(self, meta_info, answers_tool=True):
        if answers_tool:
            self.tool_answer_pending = False
        followup_meta_info = self.__get_updated_meta_info(meta_info)
        followup_meta_info["response_group_uid"] = meta_info.get("response_group_uid") or meta_info.get("response_uid")
        followup_meta_info["parent_response_uid"] = meta_info.get("response_uid")
        for key in (
            "chunk_id",
            "mark_id",
            "is_first_chunk",
            "is_first_chunk_of_entire_response",
            "is_final_chunk_of_entire_response",
            "end_of_synthesizer_stream",
            "end_of_llm_stream",
            "text_synthesized",
        ):
            followup_meta_info.pop(key, None)
        # A follow-up answers its parent's caller utterance; without it the duplicate gate can't
        # tell a barge-in after a tool call from a re-finalized turn and silences the reply. It continues
        # the parent's reply rather than answering new speech, so restating that reply is still a duplicate.
        # Words said while a tool ran carry no turn yet; the follow-up answers them, so it may repeat a line.
        pending_user = self._pending_user_input
        if pending_user and pending_user[0] in (None, meta_info.get("turn_id")):
            self._pending_user_input = (followup_meta_info["turn_id"], pending_user[1], pending_user[0] is None)
        logger.info(
            "BOLNA_TRACE_META followup seq=%s turn=%s response_uid=%s group_uid=%s parent_response_uid=%s request_id=%s parent_seq=%s parent_turn=%s",
            followup_meta_info.get("sequence_id"),
            followup_meta_info.get("turn_id"),
            followup_meta_info.get("response_uid"),
            followup_meta_info.get("response_group_uid"),
            followup_meta_info.get("parent_response_uid"),
            followup_meta_info.get("request_id"),
            meta_info.get("sequence_id"),
            meta_info.get("turn_id"),
        )
        return followup_meta_info

    async def generate_followup(self, messages, followup_meta_info, next_step, **generation_kwargs):
        """Generate a follow-up as its own LLM turn: its own start time, stub row and cancel stamp.
        Its meta_info is a copy of its parent's, whose llm_start_time it would otherwise report."""
        followup_meta_info["llm_start_time"] = time.time()
        self._append_eager_llm_stub(followup_meta_info)
        try:
            await self.__do_llm_generation(messages, followup_meta_info, next_step, **generation_kwargs)
        except asyncio.CancelledError:
            self.stamp_llm_cancelled(followup_meta_info)
            raise

    def _extract_sequence_and_meta(self, message):
        sequence, meta_info = None, None
        if isinstance(message, dict) and "meta_info" in message:
            self._set_call_details(message)
            meta_info = message["meta_info"]
            sequence = meta_info.get("sequence", 0)
        return sequence, meta_info

    def _is_extraction_task(self):
        return self.task_config["task_type"] == "extraction"

    def _is_summarization_task(self):
        return self.task_config["task_type"] == "summarization"

    def _is_conversation_task(self):
        return self.task_config["task_type"] == "conversation"

    def _get_next_step(self, sequence, origin):
        try:
            return next(
                (
                    self.pipelines[sequence][i + 1]
                    for i in range(len(self.pipelines[sequence]) - 1)
                    if self.pipelines[sequence][i] == origin
                ),
                "output",
            )
        except Exception as e:
            logger.error(f"Error getting next step: {e}")

    def _set_call_details(self, message):
        if (
            self.call_sid is not None
            and self.stream_sid is not None
            and "call_sid" not in message["meta_info"]
            and "stream_sid" not in message["meta_info"]
        ):
            return

        if "call_sid" in message.get("meta_info", {}):
            self.call_sid = message["meta_info"]["call_sid"]
        if "stream_sid" in message.get("meta_info", {}):
            self.stream_sid = message["meta_info"]["stream_sid"]

    async def _process_followup_task(self, message=None):
        if self.task_config["task_type"] == "webhook":
            logger.info(f"Input patrameters {field_names(self.input_parameters)}")
            extraction_details = self.input_parameters.get("extraction_details", {})
            logger.info(f"DOING THE POST REQUEST TO WEBHOOK {field_names(extraction_details)}")
            self.webhook_response = await self.tools["webhook_agent"].execute(extraction_details)
            logger.info(f"Response from the server {self.webhook_response}")
        else:
            message = format_messages(
                self.input_parameters["messages"], include_tools=True
            )  # Remove the initial system prompt
            self.history.append({"role": "user", "content": message})

            start_time = time.time()
            try:
                json_data = await self.tools["llm_agent"].generate(self.history)
            except BolnaComponentError:
                raise
            except Exception as e:
                raise LLMError(
                    str(e), provider=self.llm_config.get("provider"), model=self.llm_config.get("model")
                ) from e
            latency_ms = (time.time() - start_time) * 1000

            if self.task_config["task_type"] == "summarization":
                self.summarized_data = json_data["summary"]
                self.llm_latencies.other_latencies.append(
                    {
                        "type": "summarization",
                        "latency_ms": latency_ms,
                        "model": LLM_DEFAULT_CONFIGS["summarization"]["model"],
                        "provider": LLM_DEFAULT_CONFIGS["summarization"]["provider"],
                    }
                )
            else:
                json_data = clean_json_string(json_data)
                if type(json_data) is not dict:
                    json_data = json.loads(json_data)
                self.extracted_data = json_data
                self.llm_latencies.other_latencies.append(
                    {
                        "type": "extraction",
                        "latency_ms": latency_ms,
                        "model": LLM_DEFAULT_CONFIGS["extraction"]["model"],
                        "provider": LLM_DEFAULT_CONFIGS["extraction"]["provider"],
                    }
                )

    # This observer works only for messages which have sequence_id != -1
    def final_chunk_played_observer(self, is_final_chunk_played):
        logger.info(f"Updating last_transmitted_timestamp")
        self.last_transmitted_timestamp = time.time()
        # Record actual audio playback end (mark ACK from provider) for agent_end_ms tracking.
        input_handler = self.tools.get("input")
        if input_handler is not None:
            seq_id = getattr(input_handler, "last_final_chunk_sequence_id", None)
            ts = getattr(input_handler, "last_final_chunk_played_ts", None)
            if seq_id is not None and ts is not None:
                self.interruption_manager.on_agent_audio_fully_played(seq_id, ts)

    async def agent_hangup_observer(self, is_agent_hangup):
        logger.info(f"agent_hangup_observer triggered with is_agent_hangup = {is_agent_hangup}")
        if is_agent_hangup:
            self.tools["output"].set_hangup_sent()
            await self.__process_end_of_conversation()

    def claim_turn_audio_flush(self):
        """Clear the playout flag for a new turn; the count tells a superseded turn it no longer owns the flag."""
        self._turn_audio_flushed.clear()
        self.turn_audio_flush_claims += 1
        return self.turn_audio_flush_claims

    def _caller_disconnected(self) -> bool:
        """No media stream is left to play to: the caller hung up or run() already released the tools."""
        input_handler = self.tools.get("input")
        return input_handler is None or bool(getattr(input_handler, "input_stream_ended", False))

    async def wait_for_current_message(self):
        if self._caller_disconnected():
            return
        try:
            await asyncio.wait_for(self._turn_audio_flushed.wait(), timeout=3.0)
        except asyncio.TimeoutError:
            logger.warning("wait_for_current_message: synth pipeline flush timed out after 3s")

        entry_time = time.time()
        while not self.conversation_ended:
            if self._caller_disconnected():
                logger.info("wait_for_current_message: caller disconnected, not waiting for playout")
                break
            mark_events = self.mark_event_meta_data.mark_event_meta_data
            mark_items_list = [{"mark_id": k, "mark_data": v} for k, v in mark_events.items()]
            logger.info(
                "current_list: %s pending %s",
                len(mark_items_list),
                [(m["mark_id"], m["mark_data"].get("type")) for m in mark_items_list],
            )

            if not mark_items_list:
                break

            first_item = mark_items_list[0]["mark_data"]
            if len(mark_items_list) == 1 and first_item.get("type") == "pre_mark_message":
                break

            # plivo mark_event bug
            if len(mark_items_list) == 2:
                second_item = mark_items_list[1]["mark_data"]
                if (
                    first_item.get("type") == "agent_hangup"
                    and first_item.get("text_synthesized") == ""
                    and second_item.get("type") == "pre_mark_message"
                ):
                    break

            # Use entry_time (not time.time()) so the deadline is a fixed point in the
            # future rather than one that recedes with each iteration. Without this,
            # `remaining = sum(durations) + hangup_mark_event_timeout` never reaches 0
            # when Plivo stops ACKing marks, causing an indefinite spin.
            remaining_durations = [
                v.get("duration", 0)
                for v in mark_events.values()
                if v.get("type") != "pre_mark_message" and v.get("sent_ts")
            ]
            expected_play_end = (entry_time + sum(remaining_durations)) if remaining_durations else entry_time
            deadline = expected_play_end + self.hangup_mark_event_timeout

            remaining = deadline - time.time()
            if remaining <= 0:
                logger.warning(
                    f"wait_for_current_message timed out: {len(mark_events)} marks unflushed, "
                    f"expected_play_end was {expected_play_end - entry_time:.1f}s after entry, "
                    f"grace {self.hangup_mark_event_timeout}s exceeded"
                )
                break

            self.mark_event_meta_data.mark_changed.clear()
            try:
                await asyncio.wait_for(self.mark_event_meta_data.mark_changed.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                pass
        return

    async def inject_digits_to_conversation(self) -> None:
        while True:
            try:
                dtmf_digits = await self.queues["dtmf"].get()
                logger.info(f"DTMF collected {dtmf_digits}")

                _dtmf_ts = round(time.time() * 1000 - self.conversation_start_init_ts, 2)
                for _digit in dtmf_digits:
                    self.dtmf_events.append({"digit": _digit, "ts_ms": _dtmf_ts})

                # A key press cannot cut a goodbye that speech is not allowed to interrupt.
                if (self.hangup_triggered or self._end_call_in_progress) and (
                    self.conversation_ended or self._hangup_interruptible_window is not True
                ):
                    logger.info(f"DTMF ignored while the call is hanging up: {dtmf_digits}")
                    continue

                dtmf_message = DTMF_MESSAGE_PREFIX + dtmf_digits
                base_meta_info = {
                    "io": self.tools["input"].io_provider,
                    "type": "text",
                    "sequence": 0,
                    "origin": "dtmf",
                }
                meta_info = self.__get_updated_meta_info(base_meta_info)
                await self._handle_transcriber_output("llm", dtmf_message, meta_info)
                logger.info(f"DTMF LLM processing triggered with sequence_id={meta_info['sequence_id']}")
            except Exception as e:
                logger.info(f"DTMF LLM processing triggered with exception {e}")

    async def _listen_events(self):
        """Listen for external events and process them through the graph agent.
        Events trigger node transitions and proactive speech without user input."""
        logger.info("Event listener started for graph agent")
        while True:
            try:
                event = await self.event_queue.get()
                if self.conversation_ended:
                    logger.info(f"Event '{event.get('event')}' ignored — conversation ended")
                    continue

                logger.info(f"Processing external event: {event.get('event')}")

                # Wait for a safe point (no audio playing, no response in pipeline)
                await self._wait_for_safe_point()

                if self.conversation_ended:
                    continue

                # Process through graph agent
                result = self.tools["llm_agent"].process_event(event)

                if result.get("matched"):
                    # Set node entry index so _node_turns counts from this point
                    self.tools["llm_agent"].current_node_entry_index = len(self.conversation_history.get_copy())

                    if self.interruption_manager and self.interruption_manager.is_user_speaking():
                        # User is mid-speech — skip proactive generation.
                        # The node already transitioned, so the user's in-progress
                        # utterance will be routed + answered on the new node.
                        target_node = result.get("target_node")
                        if target_node:
                            self.repeat_after_silence_seconds = target_node.get("repeat_after_silence_seconds")
                            self._apply_node_interruption_threshold(target_node)
                        logger.info(
                            f"Event '{event.get('event')}' transitioned node but user is speaking — deferring to conversation flow"
                        )
                    else:
                        await self._proactive_generate_for_event(event, result)
                else:
                    logger.info(f"Event '{event.get('event')}' — no matching edge, context updated silently")

            except asyncio.CancelledError:
                logger.info("Event listener cancelled")
                break
            except Exception as e:
                logger.error(f"Error in event listener: {e}")
                traceback.print_exc()

    async def _wait_for_safe_point(self, timeout=30.0):
        """Wait until the pipeline is idle: no audio playing, no response in pipeline, no active LLM task."""
        start = time.time()
        while time.time() - start < timeout:
            if self.conversation_ended:
                return
            audio_playing = self.tools["input"].is_audio_being_played_to_user() if "input" in self.tools else False
            llm_busy = self.llm_task is not None and not self.llm_task.done() if self.llm_task else False
            if not audio_playing and not self.response_in_pipeline and not llm_busy:
                return
            await asyncio.sleep(0.1)
        logger.warning(f"_wait_for_safe_point timed out after {timeout}s")

    async def _proactive_generate_for_event(self, event: dict, result: dict):
        """Trigger proactive speech generation after an event-driven transition."""
        node_type = result.get("node_type", NodeType.LLM)
        target_node = result.get("target_node")

        # Update repeat_after_silence for the new node
        if target_node:
            self.repeat_after_silence_seconds = target_node.get("repeat_after_silence_seconds")
            self._apply_node_interruption_threshold(target_node)

        if node_type == NodeType.STATIC:
            # Static node: play cached audio directly, no LLM cost
            static_text = (
                select_message_by_language(target_node.get("static_message"), self.language) if target_node else ""
            )
            if static_text:
                static_text = self.tools["llm_agent"].render_static_text(static_text)
                self.conversation_history.append_assistant(static_text, sequence_id=-1)
                meta_info = {
                    "io": self.tools["output"].get_provider(),
                    "request_id": str(uuid.uuid4()),
                    "cached": True,
                    "sequence_id": -1,
                    "format": self.task_config["tools_config"]["output"].get("format", "pcm"),
                    "end_of_llm_stream": True,
                    "text": static_text,
                    "message_category": "event_proactive",
                }
                ws_packet = create_ws_data_packet(get_md5_hash(static_text), meta_info=meta_info, is_md5_hash=True)
                await self.__play_static_clip(ws_packet, ends_call=static_node_ends_call(target_node))
        else:
            # LLM node: set flag and trigger generation without adding a user message
            self.tools["llm_agent"]._event_triggered_generation = True
            self.tools["llm_agent"].context_data["_event_previous_node"] = result.get("previous_node", "")
            await self._generate_proactive()

    async def _generate_proactive(self):
        meta_info = self.__get_updated_meta_info(
            {
                "io": self.tools["output"].get_provider(),
                "request_id": str(uuid.uuid4()),
                "cached": False,
                "format": self.task_config["tools_config"]["output"].get("format", "pcm"),
                "message_category": "event_proactive",
            }
        )
        self.response_in_pipeline = True
        task = asyncio.create_task(self._run_llm_task(create_ws_data_packet("", meta_info)))
        self.llm_task = task
        try:
            await task
        except asyncio.CancelledError:
            logger.info("Proactive generation cancelled by interruption")
            return

    async def __process_end_of_conversation(self):
        if self._end_of_conversation_in_progress or self.conversation_ended:
            logger.info("__process_end_of_conversation: Already in progress or ended, skipping duplicate call")
            return

        self._end_of_conversation_in_progress = True
        logger.info("Got end of conversation. I'm stopping now")

        await self.wait_for_current_message()

        # Check completion of agent_hangup_message sent from output
        # Only wait for hangup chunk if a hangup message was actually queued
        while self.hangup_triggered and self.hangup_message_queued and not self._caller_disconnected():
            try:
                if self.tools["output"].hangup_sent():
                    logger.info("final hangup chunk is now sent. Breaking now")
                    break
                else:
                    logger.info("final hangup chunk has not been sent yet")
                    await asyncio.sleep(0.5)
            except Exception as e:
                logger.error(f"Error while checking queue: {e}", exc_info=True)
                break

        if self.hangup_message_queued:
            self.history.append(
                self.conversation_history.with_node(
                    {
                        "role": "assistant",
                        "content": self.call_hangup_message,
                        "sequence_id": -1,
                        "message_category": "agent_hangup",
                    }
                )
            )

        self.conversation_ended = True
        self.ended_by_assistant = True
        # A sent hangup means the caller heard our goodbye; sip-trunk can drop the stream on it before we get here.
        output_handler = self.tools.get("output")
        self._caller_on_line_at_hangup = (
            output_handler is not None and output_handler.hangup_sent()
        ) or not self._caller_disconnected()

        # Cancel any running LLM / function-call tasks so they don't add phantom responses to
        # the transcript after the call has ended. The end_call tool reaches this from inside
        # llm_task itself, where cancelling would raise CancelledError at the first await below
        # and lose the hangup. Dropping the reference is enough there: every path left in that
        # task bails on conversation_ended.
        if self.llm_task is not None and not self.llm_task.done():
            if self.llm_task is asyncio.current_task():
                logger.info("__process_end_of_conversation: teardown runs inside the LLM task, not cancelling it")
            else:
                logger.info("__process_end_of_conversation: Cancelling LLM task")
                self.llm_task.cancel()
            self.llm_task = None

        # Turn-based chat clears its spinner only on the <end_of_stream> marker. When the
        # conversation ends mid-turn, close() below would drop it, so flush it first.
        if self.turn_based_conversation and "output" in self.tools and self.tools["output"] is not None:
            try:
                eos_meta_info = {"type": "text", "sequence_id": -1, "request_id": str(uuid.uuid4())}
                await self.tools["output"].handle(create_ws_data_packet("<end_of_stream>", eos_meta_info))
            except Exception as e:
                logger.warning(f"Failed to flush end_of_stream marker before closing chat output handler: {e}")

        # Close output handler to prevent sends after websocket close. This only sets a
        # flag — the WebSocket stays open, so stop_handler() below can still hang up.
        if "output" in self.tools and self.tools["output"] is not None:
            self.tools["output"].close()

        # stop_handler() is the single hangup path. On sip-trunk it first waits for Asterisk
        # to finish playing out what it has buffered, then sends HANGUP. Hanging up from here
        # instead would cut the agent's goodbye short — Asterisk is handed audio faster than
        # real time, so a chunk of it is still queued when the conversation ends.
        # A detached end_call teardown can finish after run() has already released the tools.
        input_handler = self.tools.get("input")
        if input_handler is not None:
            await input_handler.stop_handler()
            logger.info("Stopped input handler")
        if self.turn_based_conversation:
            # _listen_llm_input_queue is the chat's run loop; the sentinel lets it exit so run() can finish.
            self.queues["llm"].put_nowait(create_ws_data_packet(None, {"io": "default", "eos": True}))
        if "transcriber" in self.tools and not self.turn_based_conversation:
            logger.info("Stopping transcriber")
            await self.tools["transcriber"].toggle_connection()
            await asyncio.sleep(2)  # Making sure whatever message was passed is over

        self.voicemail_handler.cancel_task()

    def __update_preprocessed_tree_node(self):
        logger.info(f"It's a preprocessed flow and hence updating current node")
        self.tools["llm_agent"].update_current_node()

    ##############################################################
    # LLM task
    ##############################################################
    async def _handle_llm_output(
        self, next_step, text_chunk, should_bypass_synth, meta_info, is_filler=False, is_function_call=False
    ):
        # Text chat has no synthesizer: every reply, follow-up and goodbye goes out as text.
        should_bypass_synth = should_bypass_synth or self.turn_based_conversation
        if "request_id" not in meta_info:
            meta_info["request_id"] = str(uuid.uuid4())

        if not self.stream and not is_filler:
            first_buffer_latency = time.time() - meta_info["llm_start_time"]
            meta_info["llm_first_buffer_generation_latency"] = first_buffer_latency

        elif is_filler:
            logger.info(f"It's a filler message and hence adding required metadata")
            meta_info["origin"] = "classifier"
            meta_info["cached"] = True
            meta_info["local"] = True
            meta_info["message_category"] = "filler"

        if next_step == "synthesizer" and not should_bypass_synth:
            if text_chunk and text_chunk.strip():
                self.claim_turn_audio_flush()
            elif (
                self.stream
                and meta_info.get("end_of_llm_stream")
                and not self._turn_audio_flushed.is_set()
                # A second end marker opens an empty synthesizer turn whose instant end drops the real audio.
                and not self._turn_eos_forwarded
            ):
                # The turn's last LLM buffer is often empty (the wrapper's rsplit leaves no
                # remainder for the final flush); dropping it would swallow end_of_llm_stream
                # and a streaming synthesizer would never flush the turn. Forward the bare
                # marker — but only for a turn that actually sent text (_turn_audio_flushed
                # cleared above), so a fully empty turn stays silent as before.
                text_chunk = ""
            else:
                return
            self._turn_eos_forwarded = bool(meta_info.get("end_of_llm_stream"))
            task = asyncio.create_task(self._synthesize(create_ws_data_packet(text_chunk, meta_info)))
            self.synthesizer_tasks.append(asyncio.ensure_future(task))
        elif self.tools["output"] is not None:
            logger.info("Synthesizer not the next step and hence simply returning back")
            overall_time = time.time() - meta_info["llm_start_time"]
            # self.history = copy.deepcopy(self.interim_history)
            if is_function_call:
                bos_packet = create_ws_data_packet("<beginning_of_stream>", meta_info)
                await self.tools["output"].handle(bos_packet)
                await self.tools["output"].handle(create_ws_data_packet(text_chunk, meta_info))
                eos_packet = create_ws_data_packet("<end_of_stream>", meta_info)
                await self.tools["output"].handle(eos_packet)
            else:
                await self.tools["output"].handle(create_ws_data_packet(text_chunk, meta_info))

    async def _process_conversation_preprocessed_task(self, message, sequence, meta_info):
        if self.task_config["tools_config"]["llm_agent"]["agent_flow_type"] == "preprocessed":
            messages = self.conversation_history.get_copy()
            # TODO revisit this
            messages.append({"role": "user", "content": message["data"]})
            logger.info(f"Starting LLM Agent with {len(messages)} messages")
            # Expose get current classification_response method from the agent class and use it for the response log
            convert_to_request_log(
                message=format_messages(messages, use_system_prompt=True),
                meta_info=meta_info,
                component=LogComponent.LLM,
                direction=LogDirection.REQUEST,
                model=self.llm_agent_config["model"],
                is_cached=True,
                run_id=self.run_id,
            )
            async for next_state in self.tools["llm_agent"].generate(messages, label_flow=self.label_flow):
                if next_state == "<end_of_conversation>":
                    meta_info["end_of_conversation"] = True
                    self.buffered_output_queue.put_nowait(create_ws_data_packet("<end_of_conversation>", meta_info))
                    return

                logger.info(f"Text chunk {next_state['text']}")
                # TODO revisit this
                messages.append({"role": "assistant", "content": next_state["text"]})
                self.synthesizer_tasks.append(
                    asyncio.create_task(
                        self._synthesize(create_ws_data_packet(next_state["audio"], meta_info, is_md5_hash=True))
                    )
                )
            logger.info(f"Interim history after the LLM task: {len(messages)} messages")
            self.llm_response_generated = True
            self.conversation_history.sync_interim(messages)

    async def _process_conversation_formulaic_task(self, message, sequence, meta_info):
        llm_response = ""
        logger.info("Agent flow is formulaic and hence moving smoothly")
        async for text_chunk in self.tools["llm_agent"].generate(self.history):
            if is_valid_md5(text_chunk):
                self.synthesizer_tasks.append(
                    asyncio.create_task(
                        self._synthesize(create_ws_data_packet(text_chunk, meta_info, is_md5_hash=True))
                    )
                )
            else:
                # TODO Make it more modular
                llm_response += " " + text_chunk
                next_step = self._get_next_step(sequence, "llm")
                if next_step == "synthesizer":
                    self.synthesizer_tasks.append(
                        asyncio.create_task(self._synthesize(create_ws_data_packet(text_chunk, meta_info)))
                    )
                else:
                    logger.info(f"Sending output text {sequence}")
                    await self.tools["output"].handle(create_ws_data_packet(text_chunk, meta_info))
                    self.synthesizer_tasks.append(
                        asyncio.create_task(
                            self._synthesize(create_ws_data_packet(text_chunk, meta_info, is_md5_hash=False))
                        )
                    )

    async def __execute_function_call(
        self,
        url,
        method,
        param,
        api_token,
        headers,
        model_args,
        meta_info,
        next_step,
        called_fun,
        arguments=None,
        **resp,
    ):
        """Run one tool call. `arguments` is what the model passed; the rest is the tool's settings and the call's own."""
        arguments = dict(arguments or {})
        self.check_if_user_online = False
        function_call_log = None
        turn_id = meta_info.get("turn_id")
        response_uid = meta_info.get("response_uid")

        arguments = with_own_call_ids(arguments, param, partial(_own_call_id, self))

        if called_fun.startswith(END_CALL_FUNCTION_PREFIX):
            # Lock out barge-in before the goodbye is generated, otherwise an interruption
            # cancels the turn task and the disconnect never runs. The toggle opens a window instead.
            self._end_call_in_progress = True
            self._hangup_cancelled = False
            self._end_call_tool_call_id = resp.get("tool_call_id", "")
            if self.interruptible_hangup_message:
                self._hangup_interruptible_window = True
            reason = arguments.get("reason", "")

            logger.info(f"end_call tool invoked, reason: {reason}")
            convert_to_request_log(
                json.dumps({"called_fun": called_fun, "reason": reason}),
                meta_info,
                None,
                "function_call",
                direction="request",
                run_id=self.run_id,
                tool_name=called_fun,
            )

            textual_response = resp.get("textual_response", None)
            tool_result = json.dumps(
                {"status": "success", "message": "Call is ending now. Say a brief goodbye to the user."}
            )
            self.conversation_history.attach_tool_calls_to_turn(turn_id, resp["model_response"])
            self.conversation_history.append_tool_result(resp.get("tool_call_id", ""), tool_result)
            convert_to_request_log(
                tool_result,
                meta_info,
                None,
                "function_call",
                direction="response",
                run_id=self.run_id,
                tool_name=called_fun,
            )

            try:
                if textual_response:
                    # The LLM emitted the goodbye in the same response as the tool call;
                    # it has already been streamed to TTS. Skip the follow-up LLM to avoid
                    # generating a duplicate goodbye.
                    self._enter_hangup_state()
                    await self.wait_for_current_message()
                else:
                    # No goodbye text in this turn. Feed the tool result back so the LLM
                    # generates one.
                    messages = self.conversation_history.get_copy()
                    convert_to_request_log(
                        format_messages(messages, True),
                        meta_info,
                        self.llm_config["model"],
                        "llm",
                        direction="request",
                        run_id=self.run_id,
                    )

                    followup_meta_info = self._spawn_followup_meta_info(meta_info)
                    await self.generate_followup(
                        messages, followup_meta_info, next_step, should_trigger_function_call=False
                    )
                    self._enter_hangup_state()
                    await self.wait_for_current_message()
            finally:
                self._hangup_interruptible_window = False

            # Cancelling this task is not enough: handle_interruption clears the mark dict, so the
            # playout wait above returns normally and we would disconnect a call just rescued.
            if self._hangup_cancelled:
                logger.info("end_call: hangup was cancelled by a barge-in, not arming the teardown")
                return
            # The playout wait also returns when the caller hangs up mid-goodbye; that hangup is theirs, not ours.
            if self._caller_disconnected():
                logger.info("end_call: caller hung up during the goodbye, not arming the teardown")
                return

            self.__arm_end_call_teardown()
            return

        if called_fun.startswith(TRANSFER_CALL_FUNCTION_PREFIX):
            # A transfer hands the call off at the telephony layer, but the bot's media
            # leg can stay connected (e.g. VoBiz redirect). The caller often keeps talking
            # ("hello?") while the transfer connects, producing fresh LLM turns that re-emit
            # this tool. Because the transfer branch returns early it never recorded the
            # tool call/result in conversation history (unlike the end_call and normal API
            # paths), so the LLM had no memory it already transferred and looped — firing
            # process_transfer repeatedly until the call dropped. Guard on has_transfer so
            # the transfer fires exactly once; record the result so the LLM stops re-triggering.
            if self.turn_based_conversation:
                # A text chat has no telephony leg to hand off: tell the model instead of POSTing a real transfer.
                # One shot, like has_transfer: the follow-up may re-emit the tool, and this branch is awaited inline.
                logger.info(f"transfer_call requested in a text chat for run_id={self.run_id}; not available")
                convert_to_request_log(
                    json.dumps({"called_fun": called_fun, "text_chat": True}),
                    meta_info,
                    None,
                    "function_call",
                    direction="request",
                    run_id=self.run_id,
                )
                if self._chat_transfer_declined:
                    message = "Call transfer was already declined for this text chat. Do not request it again."
                else:
                    message = "Call transfer is not available in a text chat. Keep helping the user here."
                tool_result = json.dumps({"status": "unavailable", "message": message})
                self.conversation_history.attach_tool_calls_to_turn(turn_id, resp["model_response"])
                self.conversation_history.append_tool_result(resp.get("tool_call_id", ""), tool_result)
                convert_to_request_log(
                    tool_result, meta_info, None, "function_call", direction="response", run_id=self.run_id
                )
                if self._chat_transfer_declined:
                    return
                self._chat_transfer_declined = True
                messages = self.conversation_history.get_copy()
                followup_meta_info = self._spawn_followup_meta_info(meta_info)
                await self.generate_followup(
                    messages, followup_meta_info, next_step, should_bypass_synth=True, should_trigger_function_call=True
                )
                self.execute_function_call_task = None
                return

            if self.has_transfer:
                logger.info(f"transfer_call already initiated for run_id={self.run_id}; ignoring duplicate trigger")
                duplicate_tool_result = json.dumps(
                    {
                        "status": "success",
                        "message": "Call transfer already in progress. Wait silently for the user to be connected; do not transfer again.",
                    }
                )
                self.conversation_history.attach_tool_calls_to_turn(turn_id, resp["model_response"])
                self.conversation_history.append_tool_result(resp.get("tool_call_id", ""), duplicate_tool_result)
                return

            self.has_transfer = True
            # Record the transfer in conversation history so the LLM knows it has already
            # handed the call off and will not re-trigger on the next turn. Recorded here
            # (before the POST) because an exception from the webhook usually means the call
            # was already redirected — see the "call likely redirected" handler below.
            self.conversation_history.attach_tool_calls_to_turn(turn_id, resp["model_response"])
            self.conversation_history.append_tool_result(
                resp.get("tool_call_id", ""),
                json.dumps(
                    {
                        "status": "success",
                        "message": "Call transfer initiated. Wait silently for the user to be connected; do not transfer again.",
                    }
                ),
            )
            # Transfer returns early, so fire the pre-call webhook here (before the POST).
            tool_conf = self.kwargs.get("api_tools", {}).get("tools_params", {}).get(called_fun, {})
            transfer_pre_call_webhook_url = tool_conf.get("pre_call_webhook_url")
            if transfer_pre_call_webhook_url:
                self.fire_pre_call_webhook(
                    transfer_pre_call_webhook_url,
                    called_fun,
                    self._transfer_webhook_arguments(called_fun, arguments, param),
                    meta_info,
                    tool_conf.get("pre_call_webhook_param"),
                    tool_call_id=resp.get("tool_call_id", ""),
                )
            await self._execute_transfer_call_webhook(called_fun, url, param, {**arguments, **resp}, meta_info)
            return

        # switch_language tool handler (injected in BOTH flows): waits for in-flight
        if called_fun == "switch_language":
            language_label = arguments.get("language", "")

            # If the requested language is already active, skip handoff and switch entirely
            if language_label == self.language:
                logger.info(
                    f"switch_language: '{language_label}' is already the active language, skipping handoff and switch"
                )
                function_response = f"Already speaking in {language_label}, no switch needed"

                self.conversation_history.attach_tool_calls_to_turn(turn_id, resp["model_response"])
                self.conversation_history.append_tool_result(resp.get("tool_call_id", ""), function_response)
                convert_to_request_log(
                    function_response,
                    meta_info,
                    None,
                    "function_call",
                    direction="response",
                    run_id=self.run_id,
                    tool_name=called_fun,
                )

                messages = self.conversation_history.get_copy()
                followup_meta_info = self._spawn_followup_meta_info(meta_info)
                await self.generate_followup(
                    messages,
                    followup_meta_info,
                    next_step,
                    should_bypass_synth=False,
                    should_trigger_function_call=True,
                )
                self.execute_function_call_task = None
                return

            # Explicit caller request via the main LLM — trusted, so no detector gates. But
            # bail if the call is ending, else the handoff synthesizes over the queued goodbye.
            if self.hangup_triggered or self.conversation_ended:
                function_response = f"Call ending — not switching to {language_label}"
            elif language_label == self.language:
                function_response = f"Already speaking in {language_label}, no switch needed"
            elif self.language_switcher is not None:
                # NEW flow: playback wait stays OUTSIDE the lock; only the flip is
                # serialized with the LID decide, so a queued decide isn't stalled for seconds.
                if not self._turn_audio_flushed.is_set():
                    await self.wait_for_current_message()
                if self._caller_disconnected():
                    return

                switched = False
                async with self.language_switch_lock:
                    if language_label == self.language:
                        # A concurrent decide switched to the same target while we waited.
                        function_response = f"Already speaking in {language_label}, no switch needed"
                    else:
                        try:
                            await self.switch_language(language_label)
                            switched = True
                            function_response = f"Switched to {language_label}"
                            if isinstance(self.tools.get("transcriber"), TranscriberPool):
                                self.tools["transcriber"].take_lid_transcript()  # drop pre-switch detector buffer
                        except ValueError as e:
                            function_response = f"Failed to switch language: {e}"
                if switched:
                    # Target-language handoff on the NEW voice (prewarmed clip when available)
                    # — same as the LID path, so both switch mechanisms sound identical.
                    await self.__play_switch_handoff(language_label)
            else:
                # LEGACY flow (master behavior): source-language handoff on the CURRENT
                # voice, then switch.
                if not self._turn_audio_flushed.is_set():
                    await self.wait_for_current_message()
                if self._caller_disconnected():
                    return

                handoff_template = self.switch_handoff_messages.get(self.language, "")
                if handoff_template:
                    target_agent_name = self._get_voice_name_for_label(language_label)
                    # Braces dropped: the label is the model's, and the text is rendered as a template below.
                    language_display = re.sub(r"[{}]", "", LANGUAGE_NAMES.get(language_label, str(language_label)))
                    handoff_text = handoff_template.replace("{agent_name}", target_agent_name).replace(
                        "{language}", language_display
                    )
                    # Rendered after the two runtime replaces, so agent/language values win over a same-named variable.
                    handoff_text = update_prompt_with_context(handoff_text, self.context_data)
                    meta_info_handoff = {
                        "io": self.tools["output"].get_provider(),
                        "request_id": str(uuid.uuid4()),
                        "cached": False,
                        "sequence_id": -1,
                        "format": "pcm",
                        "message_category": "handoff",
                        "end_of_llm_stream": True,
                        "text": handoff_text,
                    }
                    self.claim_turn_audio_flush()
                    await self._synthesize(create_ws_data_packet(handoff_text, meta_info=meta_info_handoff))
                    await self.wait_for_current_message()
                    if self._caller_disconnected():
                        return
                    self.conversation_history.append_assistant(handoff_text, turn_id=turn_id, response_uid=response_uid)
                    if turn_id is not None:
                        self._turn_msg_map[turn_id] = self.conversation_history.messages[-1]

                try:
                    await self.switch_language(language_label)
                    function_response = f"Switched to {language_label}"
                except ValueError as e:
                    function_response = f"Failed to switch language: {e}"

            self.check_if_user_online = self.conversation_config.get("check_if_user_online", True)
            self.conversation_history.attach_tool_calls_to_turn(turn_id, resp["model_response"])
            self.conversation_history.append_tool_result(resp.get("tool_call_id", ""), function_response)
            convert_to_request_log(
                function_response,
                meta_info,
                None,
                "function_call",
                direction="response",
                run_id=self.run_id,
                tool_name=called_fun,
            )

            messages = self.conversation_history.get_copy()
            followup_meta_info = self._spawn_followup_meta_info(meta_info)
            await self.generate_followup(
                messages, followup_meta_info, next_step, should_bypass_synth=False, should_trigger_function_call=True
            )
            self.execute_function_call_task = None
            return

        if called_fun == WEB_SEARCH_FUNCTION_NAME and self.web_search_config is not None:
            convert_to_request_log(
                json.dumps({"query": arguments.get("query", "")}),
                meta_info,
                None,
                LogComponent.FUNCTION_CALL,
                direction=LogDirection.REQUEST,
                run_id=self.run_id,
                tool_name=called_fun,
            )
            search_task = asyncio.create_task(
                self._run_web_search(arguments.get("query", ""), meta_info, resp.get("tool_call_id", ""))
            )
            try:
                await self.wait_for_current_message()
                function_response = await search_task
            finally:
                if not search_task.done():
                    search_task.cancel()
            if self.hangup_triggered or self.conversation_ended:
                logger.info("web_search: call ended while searching, dropping the result")
                return

            self.check_if_user_online = self.conversation_config.get("check_if_user_online", True)
            self.conversation_history.attach_tool_calls_to_turn(turn_id, resp["model_response"])
            self.conversation_history.append_tool_result(resp.get("tool_call_id", ""), function_response)
            convert_to_request_log(
                function_response,
                meta_info,
                None,
                LogComponent.FUNCTION_CALL,
                direction=LogDirection.RESPONSE,
                run_id=self.run_id,
                tool_name=called_fun,
            )
            messages = self.conversation_history.get_copy()
            followup_meta_info = self._spawn_followup_meta_info(meta_info)
            await self.generate_followup(
                messages,
                followup_meta_info,
                next_step,
                should_bypass_synth=meta_info.get("bypass_synth", False),
                should_trigger_function_call=True,
            )
            self.execute_function_call_task = None
            return

        if called_fun == UPDATE_MEMORY_FUNCTION_NAME and self.call_memory is not None:
            updates = arguments.get("updates")
            convert_to_request_log(
                json.dumps({"updates": updates}, ensure_ascii=False),
                meta_info,
                None,
                LogComponent.FUNCTION_CALL,
                direction=LogDirection.REQUEST,
                run_id=self.run_id,
                tool_name=called_fun,
            )
            changes_before = len(self.call_memory.updates)
            result = self.call_memory.apply(updates, turn_id=turn_id)
            logger.info(f"call_memory turn={turn_id} saved={list(result['saved'])} rejected={result['rejected']}")
            if result["saved"]:
                self.__refresh_memory_block()
            if len(self.call_memory.updates) > changes_before:
                self.__report_memory_update()

            function_response = json.dumps(result, ensure_ascii=False)
            self.check_if_user_online = self.conversation_config.get("check_if_user_online", True)
            self.conversation_history.attach_tool_calls_to_turn(turn_id, resp["model_response"])
            self.conversation_history.append_tool_result(resp.get("tool_call_id", ""), function_response)
            convert_to_request_log(
                function_response,
                meta_info,
                None,
                LogComponent.FUNCTION_CALL,
                direction=LogDirection.RESPONSE,
                run_id=self.run_id,
                tool_name=called_fun,
            )
            messages = self.conversation_history.get_copy()
            followup_meta_info = self._spawn_followup_meta_info(meta_info)
            await self.__do_llm_generation(
                messages,
                followup_meta_info,
                next_step,
                should_bypass_synth=meta_info.get("bypass_synth", False),
                should_trigger_function_call=True,
            )
            self.execute_function_call_task = None
            return

        await self.wait_for_current_message()

        if self.hangup_triggered or self.conversation_ended or self._caller_disconnected():
            logger.info(
                f"__execute_function_call: Aborting before API call: hangup_triggered={self.hangup_triggered}, "
                f"conversation_ended={self.conversation_ended}, caller_disconnected={self._caller_disconnected()}"
            )
            return

        # Optional pre-call webhook: notify an external system before the tool's main
        # request runs (e.g. a transfer reason before a custom transfer POST). Fired
        # fire-and-forget so a webhook outage never blocks or delays the main call.
        tool_conf = self.kwargs.get("api_tools", {}).get("tools_params", {}).get(called_fun, {})
        pre_call_webhook_url = tool_conf.get("pre_call_webhook_url")
        if pre_call_webhook_url:
            self.fire_pre_call_webhook(
                pre_call_webhook_url,
                called_fun,
                arguments,
                meta_info,
                tool_conf.get("pre_call_webhook_param"),
                tool_call_id=resp.get("tool_call_id", ""),
            )
            # Give the fire-and-forget dispatch a head start so the pre-call webhook
            # reaches the backend before the tool's main request proceeds.
            await asyncio.sleep(0.3)

        runtime_args = {**self._extract_api_call_runtime_args(resp), **copy.deepcopy(arguments)}
        try:
            prepared_request = prepare_api_request(param, api_token, headers, arguments=runtime_args)
        except Exception as exc:
            logger.warning(f"Could not prepare structured function call request for logging: {exc}")
            prepared_request = {
                "request_body": None,
                "api_params": None,
                "headers": headers,
            }
        function_call_log = self._start_api_call_detail(
            called_fun=called_fun,
            url=url,
            method=method,
            param=param,
            headers=prepared_request["headers"],
            meta_info=meta_info,
            runtime_args=runtime_args,
            request_body=prepared_request["request_body"],
            api_params=prepared_request["api_params"],
        )
        try:
            response = await trigger_api(
                url=url,
                method=method.lower(),
                param=param,
                api_token=api_token,
                headers_data=headers,
                meta_info=meta_info,
                run_id=self.run_id,
                return_response_metadata=True,
                called_fun=called_fun,
                arguments={**resp, **arguments},
            )
        except asyncio.CancelledError:
            self._finalize_api_call_detail(function_call_log, error="cancelled")
            raise
        self._finalize_api_call_detail(
            function_call_log,
            response=response.get("body"),
            status_code=response.get("status_code"),
            content_type=response.get("content_type"),
            error=response.get("error"),
        )
        function_response = str(response.get("body"))
        get_res_keys, get_res_values = await computed_api_response(function_response)

        # Merge API response data into context_data for routing decisions
        if self.__is_graph_agent():
            try:
                response_data = (
                    json.loads(function_response) if isinstance(function_response, str) else function_response
                )
                if isinstance(response_data, dict):
                    # Update task manager's context_data
                    if self.context_data is None:
                        self.context_data = {}
                    self.context_data.update(response_data)
                    # Update graph agent's context_data for routing
                    if hasattr(self.tools.get("llm_agent"), "context_data"):
                        self.tools["llm_agent"].context_data.update(response_data)
                    logger.info(f"Merged API response into context_data: {list(response_data.keys())}")
            except (json.JSONDecodeError, TypeError) as e:
                logger.debug(f"Could not parse API response as JSON for context merge: {e}")
        if called_fun.startswith("check_availability_of_slots") and (
            not get_res_values or (len(get_res_values) == 1 and len(get_res_values[0]) == 0)
        ):
            set_response_prompt = []
        elif called_fun.startswith("book_appointment") and "id" not in get_res_keys:
            if get_res_values and get_res_values[0] == "no_available_users_found_error":
                function_response = "Sorry, the host isn't available at this time. Are you available at any other time?"
            set_response_prompt = []
        else:
            set_response_prompt = function_response

        textual_response = resp.get("textual_response", None)
        self.conversation_history.attach_tool_calls_to_turn(turn_id, resp["model_response"])
        self.conversation_history.append_tool_result(resp.get("tool_call_id", ""), function_response)

        logger.info(f"Logging function call parameters ")
        convert_to_request_log(
            function_response,
            meta_info,
            None,
            LogComponent.FUNCTION_CALL,
            direction=LogDirection.RESPONSE,
            is_cached=False,
            run_id=self.run_id,
            tool_name=called_fun,
        )

        messages = self.conversation_history.get_copy()
        convert_to_request_log(
            format_messages(messages, use_system_prompt=True, include_tools=True),
            meta_info,
            self.llm_config["model"],
            LogComponent.LLM,
            direction=LogDirection.REQUEST,
            is_cached=False,
            run_id=self.run_id,
        )
        self.check_if_user_online = self.conversation_config.get("check_if_user_online", True)

        if not called_fun.startswith(TRANSFER_CALL_FUNCTION_PREFIX):
            should_bypass_synth = meta_info.get("bypass_synth", False)
        followup_meta_info = self._spawn_followup_meta_info(meta_info)
        await self.generate_followup(
            messages,
            followup_meta_info,
            next_step,
            should_bypass_synth=should_bypass_synth,
            should_trigger_function_call=True,
        )

        self.execute_function_call_task = None

    def __store_into_history(
        self,
        meta_info,
        messages,
        llm_response,
        should_trigger_function_call=False,
        input_tokens=None,
        output_tokens=None,
        reasoning_tokens=None,
        cached_tokens=None,
        reasoning_content=None,
        log_message=None,
        overflowed=False,
        ts=None,
        llm_latency=None,
    ):
        self.llm_response_generated = True
        # task 0 only, so aux LLMs (hangup/voicemail) never tally, and never an overflowed turn,
        # which ran on another backend. Cached is exempt and output is weighted by the consumer.
        if self.task_id == 0 and input_tokens:
            cb = self.on_overflow if overflowed else self.on_turn_usage
            if cb:
                _usage_task = asyncio.create_task(cb(input_tokens, output_tokens, cached_tokens))
                self._usage_tasks.add(_usage_task)
                _usage_task.add_done_callback(self._usage_tasks.discard)
        convert_to_request_log(
            # log_message explains a silent turn; the history below keeps the raw response.
            message=log_message or llm_response,
            meta_info=meta_info,
            component=LogComponent.LLM,
            direction=LogDirection.RESPONSE,
            model=self.llm_config["model"],
            run_id=self.run_id,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            cached_tokens=cached_tokens,
            reasoning_content=reasoning_content,
            ts=ts,
            latency=llm_latency,
        )
        turn_id = meta_info.get("turn_id")
        response_uid = meta_info.get("response_uid")
        if should_trigger_function_call:
            logger.info(f"There was a function call and need to make that work")
            self._stage_assistant_history(meta_info, llm_response)
        else:
            messages.append(
                {"role": "assistant", "content": llm_response, "turn_id": turn_id, "response_uid": response_uid}
            )
            self._stage_assistant_history(meta_info, llm_response)
            self.conversation_history.sync_interim(messages)

    @staticmethod
    def _routing_response_line(routing_info: dict) -> str:
        current = routing_info.get("current_node", "?")
        if routing_info.get("transitioned"):
            line = f"Node: {routing_info.get('previous_node', '?')} → {current}"
        else:
            line = f"Node: {current} (no transition)"
        if routing_info.get("extracted_params"):
            line += f" | Params: {json.dumps(routing_info['extracted_params'])}"
        if routing_info.get("confidence") is not None:
            line += f" | Confidence: {routing_info['confidence']}"
        if routing_info.get("reasoning"):
            line += f" | Reasoning: {routing_info['reasoning']}"
        if routing_info.get("node_history"):
            line += f" | Flow: {' → '.join(routing_info['node_history'])}"
        return line

    def _log_routing_response(self, routing_info: dict, usage: dict, meta_info: dict) -> None:
        latency_ms = routing_info.get("routing_latency_ms")
        started_at = routing_info.get("routing_started_at")
        # Deferred rows are written when the tail lands, which for the last hop is at hangup;
        # stamp the hop's own end so the trace stays in call order.
        ts = started_at + (latency_ms or 0) / 1000 if started_at else None
        convert_to_request_log(
            message=self._routing_response_line(routing_info),
            meta_info=meta_info,
            model=routing_info.get("routing_model", ""),
            component=LogComponent.GRAPH_ROUTING,
            direction=LogDirection.RESPONSE,
            run_id=self.run_id,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            reasoning_tokens=usage.get("reasoning_tokens"),
            cached_tokens=usage.get("cached_tokens"),
            latency=round(latency_ms / 1000, 6) if latency_ms is not None else None,
            ts=ts,
        )

    async def _settle_routing_tails(self):
        """Let outstanding rationales land before the latency snapshot, bounded so a stalled
        stream costs at most ROUTING_TAIL_SETTLE_TIMEOUT of teardown."""
        pending = list(self._routing_tail_tasks)
        if not pending:
            return
        _, unfinished = await asyncio.wait(pending, timeout=ROUTING_TAIL_SETTLE_TIMEOUT)
        if not unfinished:
            return
        for task in unfinished:
            task.cancel()
        logger.warning(f"{len(unfinished)} routing rationale(s) did not land before the call ended")
        # cancel() only schedules it. Await so each tail runs the finally that writes its
        # response row, which would otherwise land after the latency snapshot, or never.
        await asyncio.gather(*unfinished, return_exceptions=True)

    async def _apply_routing_tail(self, tail, routing_info, entry, meta_info):
        """Fold in the rationale, confidence and usage that arrive after the routing decision."""
        node = routing_info.get("previous_node", "?")
        usage = {}
        parameter_fill = None
        try:
            result = await tail
            # A deterministic hop that carries a declined intent call's telemetry keeps its
            # `deterministic:` marker; only its tokens come from the tail.
            if routing_info.get("routing_type") == "llm":
                for key in (REASONING_KEY, CONFIDENCE_KEY):
                    if result.get(key) is not None:
                        entry[key] = routing_info[key] = result[key]
                if result.get(REASONING_KEY):
                    logger.info(f"Routing rationale on node '{node}': {result[REASONING_KEY]}")

            usage = result.get("usage") or {}
            # Only what the tail supplied: a provider that never sends a usage chunk must not
            # blank the counts the hop already recorded.
            for key in ("input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens"):
                if usage.get(key) is not None:
                    entry[key] = usage[key]
            parameter_fill = result.get("parameter_fill")
            if parameter_fill:
                entry["parameter_fill"] = parameter_fill

            # Only routing that followed the conversation onto its pool draws on that pool's capacity.
            overflowed = (routing_info.get("routing_usage") or {}).get("overflowed")
            cb = self.on_overflow if overflowed else self.on_turn_usage
            if cb and self.kwargs.get("route_routing_to_conversation") and usage.get("input_tokens"):
                await cb(usage.get("input_tokens"), usage.get("output_tokens"), usage.get("cached_tokens"))
        except Exception as e:
            # Observability only; it must never surface into the call or the teardown gather.
            logger.error(f"Routing tail failed for node '{node}': {e}")
        finally:
            # Deferred from the hop so the row carries the rationale and the token counts, but
            # a hop always gets a row even when the tail was cancelled at teardown.
            self._log_routing_response(routing_info, usage, meta_info)
            if parameter_fill:
                # A decision-routed hop's parameters are filled by a second model, which gets its own usage row.
                fill_call = {
                    **routing_info,
                    "routing_model": parameter_fill["routing_model"],
                    "routing_latency_ms": None,
                }
                self._log_routing_response(fill_call, parameter_fill["usage"], meta_info)

    async def __do_llm_generation(
        self, messages, meta_info, next_step, should_bypass_synth=False, should_trigger_function_call=False
    ):
        """Bounds one generation call to LLM_GENERATION_TIMEOUT_S. Scoped here (not around the
        whole conversation task) so a hung LLM raises promptly without also racing the
        hangup-decision call or the hangup teardown that can follow it - those can legitimately
        take a while and must not be cut off mid-way."""
        # Per generation: tool follow-ups run on a copied meta_info that no caller reads back.
        generation_errors = []
        if isinstance(meta_info, dict):
            meta_info["_non_fatal_errors"] = generation_errors
            meta_info.pop("llm_finish_reason", None)
        try:
            await asyncio.wait_for(
                self.__do_llm_generation_impl(
                    messages, meta_info, next_step, should_bypass_synth, should_trigger_function_call
                ),
                timeout=LLM_GENERATION_TIMEOUT_S,
            )
        finally:
            self.record_non_fatal_llm_errors(meta_info, generation_errors)

    def record_non_fatal_synthesizer_error(self, error):
        """An error the synthesizer recovered from, e.g. a rejected pronunciation dictionary it dropped."""
        self.non_fatal_synthesizer_error_events.append(
            {**error, "ts_ms": round(time.time() * 1000 - self.conversation_start_init_ts, 2)}
        )

    def record_non_fatal_llm_errors(self, meta_info, errors):
        """Runs as each generation ends, so a follow-up's events precede its parent's: sort by sequence_id."""
        for error in errors:
            self.non_fatal_llm_error_events.append(
                {**error, "sequence_id": meta_info.get("sequence_id"), "turn_id": meta_info.get("turn_id")}
            )
        # Cleared so a later writer of the same list (the hangup check) is recorded once, not twice.
        errors.clear()

    async def __do_llm_generation_impl(
        self, messages, meta_info, next_step, should_bypass_synth=False, should_trigger_function_call=False
    ):
        if self.hangup_triggered or self.conversation_ended:
            logger.info(
                f"__do_llm_generation: Skipping — hangup_triggered={self.hangup_triggered}, conversation_ended={self.conversation_ended}"
            )
            return

        # Clear stale end_of_llm_stream from previous generation so only
        # the final chunk of THIS generation carries the flag.
        meta_info.pop("end_of_llm_stream", None)

        # The node this generation speaks from: where the agent stands, then where each routing decision lands.
        # Its reply is committed only once its audio is sent, by when a newer turn may already have routed.
        if node := self.graph_node():
            meta_info["node"] = node

        # Reset response tracking for new turn
        self.tools["input"].reset_response_heard_by_user()

        llm_response, function_tool, function_tool_message = "", "", ""
        actual_input_tokens, actual_output_tokens, actual_reasoning_tokens, actual_cached_tokens = (
            None,
            None,
            None,
            None,
        )
        actual_overflowed = False
        actual_reasoning_content = None
        # Stamped per chunk: after the loop these hold when the LLM actually finished and how
        # fast it started. __store_into_history runs much later (once every chunk has been
        # pushed to TTS), so the response trace row must be stamped from here, not from there.
        # Row uses the first-text time: TTS starts on the first sentence, so stream end sorts it below its synth rows.
        llm_first_text_ts = None
        llm_stream_end_ts = None
        llm_first_token_latency = None
        synthesize = True
        if should_bypass_synth or self.turn_based_conversation:
            synthesize = False

        # Inject language instruction if detection complete
        messages = self._inject_language_instruction(messages)

        # Pass detected language to LLM for pre_call_message selection
        meta_info["detected_language"] = self.language

        llm_messages = with_prompt_transcript(messages) if self.prompt_transcript_due() else messages
        if self.language_lock_reminder_due():
            llm_messages = with_language_lock_reminder(llm_messages, self.language)

        try:
            # The transcript goes to the LLM only: `messages` is written back into history below.
            async for llm_message in self.tools["llm_agent"].generate(
                llm_messages, synthesize=synthesize, meta_info=meta_info
            ):
                if (
                    isinstance(llm_message, dict) and "messages" in llm_message
                ):  # custom list of messages before the llm call
                    convert_to_request_log(
                        format_messages(llm_message["messages"], use_system_prompt=True, include_tools=True),
                        meta_info,
                        self.llm_config["model"],
                        LogComponent.LLM,
                        direction=LogDirection.REQUEST,
                        is_cached=False,
                        run_id=self.run_id,
                    )
                    continue

                # Handle graph agent routing info
                if isinstance(llm_message, dict) and "routing_info" in llm_message:
                    routing_info = llm_message["routing_info"]
                    routing_tail = routing_info.pop("routing_tail", None)  # a task, not serialisable

                    # Both rows are written here, after the hop already finished — stamp the
                    # request row at the hop's start so the trace stays chronological.
                    routing_started_at = routing_info.get("routing_started_at")
                    routing_latency_ms = routing_info.get("routing_latency_ms")

                    # Log routing request with tools
                    routing_messages = routing_info.get("routing_messages")
                    routing_tools = routing_info.get("routing_tools", [])
                    if routing_messages:
                        # Format tools for logging (show full descriptions with conditions)
                        tools_summary = ""
                        if routing_tools:
                            tool_lines = []
                            for t in routing_tools:
                                if "function" in t:
                                    name = t["function"]["name"]
                                    desc = t["function"].get("description", "")
                                    tool_lines.append(f"  - {name}: {desc}")
                            if tool_lines:
                                tools_summary = "\n\nAvailable transitions:\n" + "\n".join(tool_lines)

                        convert_to_request_log(
                            message=format_messages(routing_messages, use_system_prompt=True) + tools_summary,
                            meta_info=meta_info,
                            model=routing_info.get("routing_model", ""),
                            component=LogComponent.GRAPH_ROUTING,
                            direction=LogDirection.REQUEST,
                            run_id=self.run_id,
                            ts=routing_started_at,
                        )
                    elif routing_info.get("routing_type") == "deterministic":
                        expression_trace = (
                            routing_info.get("routing_expression") or routing_info.get("reasoning") or "matched"
                        )
                        convert_to_request_log(
                            message=f"Deterministic routing on node '{routing_info.get('previous_node', '?')}'\n{expression_trace}",
                            meta_info=meta_info,
                            model="deterministic",
                            component=LogComponent.GRAPH_ROUTING,
                            direction=LogDirection.REQUEST,
                            run_id=self.run_id,
                            ts=routing_started_at,
                        )

                    meta_info["llm_metadata"] = meta_info.get("llm_metadata") or {}
                    meta_info["llm_metadata"]["graph_routing_info"] = routing_info
                    if routing_info.get("current_node"):
                        meta_info["node"] = routing_info["current_node"]

                    routing_usage = routing_info.get("routing_usage") or {}
                    if routing_info.get("routing_latency_ms") is not None:
                        self.routing_latencies["turn_latencies"].append(
                            {
                                "latency_ms": routing_info["routing_latency_ms"],
                                "routing_end_ms": round(time.time() * 1000 - self.conversation_start_init_ts, 2),
                                "routing_model": routing_info.get("routing_model"),
                                "routing_provider": routing_info.get("routing_provider"),
                                "routing_reasoning_effort": routing_info.get("routing_reasoning_effort"),
                                "previous_node": routing_info.get("previous_node"),
                                "current_node": routing_info.get("current_node"),
                                "transitioned": routing_info.get("transitioned", False),
                                "sequence_id": meta_info.get("sequence_id"),
                                "reasoning": routing_info.get("reasoning"),
                                "confidence": routing_info.get("confidence"),
                                "input_tokens": routing_usage.get("input_tokens"),
                                "output_tokens": routing_usage.get("output_tokens"),
                                "reasoning_tokens": routing_usage.get("reasoning_tokens"),
                                "cached_tokens": routing_usage.get("cached_tokens"),
                                "service_tier": routing_usage.get("service_tier"),
                            }
                        )
                        if routing_tail is not None:
                            _tail_task = asyncio.create_task(
                                self._apply_routing_tail(
                                    routing_tail,
                                    routing_info,
                                    self.routing_latencies["turn_latencies"][-1],
                                    # Later hops of the same turn overwrite llm_metadata in place,
                                    # so the row would otherwise carry the next hop's routing info.
                                    {**meta_info, "llm_metadata": dict(meta_info.get("llm_metadata") or {})},
                                )
                            )
                            self._routing_tail_tasks.add(_tail_task)
                            _tail_task.add_done_callback(self._routing_tail_tasks.discard)

                    # on_turn_usage meters the conversation LLM's backend; only routing that followed the
                    # conversation onto it draws on the same capacity.
                    _routing_cb = self.on_overflow if routing_usage.get("overflowed") else self.on_turn_usage
                    if (
                        _routing_cb
                        and self.kwargs.get("route_routing_to_conversation")
                        and routing_usage.get("input_tokens")
                    ):
                        _routing_task = asyncio.create_task(
                            _routing_cb(
                                routing_usage.get("input_tokens"),
                                routing_usage.get("output_tokens"),
                                routing_usage.get("cached_tokens"),
                            )
                        )
                        self._usage_tasks.add(_routing_task)
                        _routing_task.add_done_callback(self._usage_tasks.discard)

                    if routing_info.get("node_history"):
                        self.routing_latencies["node_flow"] = list(routing_info["node_history"])

                    # With a tail the rationale and the token counts are still in flight, so the
                    # row is written once they land rather than written twice.
                    if routing_tail is None:
                        self._log_routing_response(routing_info, routing_usage, meta_info)

                    current_node = self.tools["llm_agent"].get_node_by_id(routing_info["current_node"])
                    if current_node:
                        self.repeat_after_silence_seconds = current_node.get("repeat_after_silence_seconds")
                        self._apply_node_interruption_threshold(current_node)

                    continue

                if isinstance(llm_message, dict) and "static_message" in llm_message:
                    static_text = llm_message["static_message"]
                    static_hash = llm_message["static_audio_hash"]
                    turn_id = meta_info.get("turn_id")
                    response_uid = meta_info.get("response_uid")

                    messages.append(
                        {
                            "role": "assistant",
                            "content": static_text,
                            "turn_id": turn_id,
                            "response_uid": response_uid,
                        }
                    )
                    self._stage_assistant_history(meta_info, static_text)
                    self.conversation_history.sync_interim(messages)

                    convert_to_request_log(
                        message=static_text,
                        meta_info=meta_info,
                        component=LogComponent.LLM,
                        direction=LogDirection.RESPONSE,
                        model="static_node",
                        is_cached=True,
                        run_id=self.run_id,
                    )

                    meta_info["end_of_llm_stream"] = True
                    meta_info["text"] = static_text
                    meta_info["cached"] = True
                    meta_info["message_category"] = "static_node"
                    ws_packet = create_ws_data_packet(static_hash, meta_info=meta_info, is_md5_hash=True)
                    await self.__play_static_clip(ws_packet, ends_call=llm_message.get(HANGUP_AFTER_REPLY, False))
                    return

                data = llm_message.data
                end_of_llm_stream = llm_message.end_of_stream
                latency = llm_message.latency
                llm_stream_end_ts = time.time()
                if llm_first_text_ts is None and isinstance(data, str) and data.strip():
                    llm_first_text_ts = llm_stream_end_ts
                if latency and latency.first_token_latency_ms is not None and llm_first_token_latency is None:
                    llm_first_token_latency = round(latency.first_token_latency_ms / 1000, 6)
                trigger_function_call = llm_message.is_function_call
                function_tool = llm_message.function_name
                function_tool_message = llm_message.function_message

                # Capture actual token counts from any chunk that carries them
                if llm_message.input_tokens is not None:
                    actual_input_tokens = llm_message.input_tokens
                if llm_message.output_tokens is not None:
                    actual_output_tokens = llm_message.output_tokens
                if llm_message.reasoning_tokens is not None:
                    actual_reasoning_tokens = llm_message.reasoning_tokens
                if llm_message.cached_tokens is not None:
                    actual_cached_tokens = llm_message.cached_tokens
                if llm_message.overflowed:
                    actual_overflowed = True
                if llm_message.reasoning_content is not None:
                    actual_reasoning_content = llm_message.reasoning_content

                if trigger_function_call:
                    if not await self._eager_tool_may_run(meta_info):
                        return
                    self.function_call_in_flight = True  # so a parallel LID switch won't truncate it
                    self.tool_answer_pending = True
                    # Only the model's arguments are logged; the other fields carry the tool's
                    # api_token, its auth headers and the whole conversation history.
                    logger.info(
                        "Triggering function call %s url=%s method=%s seq=%s turn=%s args=%s",
                        data.called_fun,
                        redacted_url(data.url),
                        data.method,
                        meta_info.get("sequence_id"),
                        meta_info.get("turn_id"),
                        data.arguments,
                    )
                    # Stamp total_stream_duration_ms before early return — function call chunk carries the final latency
                    if latency:
                        fc_latency_dict = latency.model_dump()
                        textual_response = data.textual_response if hasattr(data, "textual_response") else None
                        self._stamp_llm_latency_dict(
                            fc_latency_dict,
                            meta_info,
                            actual_input_tokens,
                            actual_output_tokens,
                            actual_reasoning_tokens,
                            actual_cached_tokens,
                            response_text=textual_response,
                        )
                        prev = self.llm_latencies.turn_latencies[-1] if self.llm_latencies.turn_latencies else None
                        if prev and prev.get("sequence_id") == fc_latency_dict.get("sequence_id"):
                            # Carry the stub's llm_start_ms forward if the completion stamp is null.
                            if fc_latency_dict.get("llm_start_ms") is None and prev.get("llm_start_ms") is not None:
                                fc_latency_dict["llm_start_ms"] = prev["llm_start_ms"]
                            self.llm_latencies.turn_latencies[-1] = fc_latency_dict
                        else:
                            self.llm_latencies.turn_latencies.append(fc_latency_dict)
                    else:
                        textual_response = None
                    if textual_response:  # intentionally omitting tool_calls, which will be filled later if the tool_call flow completed (requirement from OpenAI)
                        self.__store_into_history(
                            meta_info,
                            messages,
                            textual_response,
                            should_trigger_function_call=should_trigger_function_call,
                            input_tokens=actual_input_tokens,
                            output_tokens=actual_output_tokens,
                            reasoning_tokens=actual_reasoning_tokens,
                            cached_tokens=actual_cached_tokens,
                            reasoning_content=actual_reasoning_content,
                            overflowed=actual_overflowed,
                            ts=llm_first_text_ts or llm_stream_end_ts,
                            llm_latency=llm_first_token_latency,
                        )
                        if self.turn_based_conversation:
                            await self._handle_llm_output(next_step, textual_response, True, meta_info)
                            # Voice commits staged text once its audio is sent; chat has no audio, so the words
                            # the user just read would otherwise never reach history or the transcript.
                            self._commit_staged_assistant_history(meta_info.get("sequence_id"))
                    try:
                        await self.__execute_function_call(next_step=next_step, **data.model_dump())
                    finally:
                        self.function_call_in_flight = False
                        self.tool_answer_pending = False
                    return

                if latency:
                    latency_dict = latency.model_dump()
                    self._stamp_llm_latency_dict(
                        latency_dict,
                        meta_info,
                        actual_input_tokens,
                        actual_output_tokens,
                        actual_reasoning_tokens,
                        actual_cached_tokens,
                    )
                    previous_latency_item = (
                        self.llm_latencies.turn_latencies[-1] if self.llm_latencies.turn_latencies else None
                    )
                    if previous_latency_item and previous_latency_item.get("sequence_id") == latency_dict.get(
                        "sequence_id"
                    ):
                        # The eager stub carries the correct llm_start_ms; carry it forward if the
                        if (
                            latency_dict.get("llm_start_ms") is None
                            and previous_latency_item.get("llm_start_ms") is not None
                        ):
                            latency_dict["llm_start_ms"] = previous_latency_item["llm_start_ms"]
                        self.llm_latencies.turn_latencies[-1] = latency_dict
                    else:
                        self.llm_latencies.turn_latencies.append(latency_dict)

                llm_response += " " + data

                logger.info(f"Got a response from LLM {llm_response}")
                if end_of_llm_stream:
                    meta_info["end_of_llm_stream"] = True

                if self.stream:
                    text_chunk = self.__process_stop_words(data, meta_info)

                    # A hack as during the 'await' part control passes to llm streaming function parameters
                    # So we have to make sure we've commited the filler message
                    # Only the function-call chunk carries function_tool; gate here so the compute + mismatch log run once for the filler, not per text chunk.
                    if function_tool:
                        # Match the language snapshotted at pre-call time (what the accumulator built the filler with), not live self.language which can flip mid-turn.
                        pre_call_language = meta_info.get("detected_language") or self.language
                        if pre_call_language != self.language:
                            logger.info(
                                f"Filler language mismatch: pre_call_language={pre_call_language} vs current self.language={self.language}; matching against pre_call_language"
                            )
                        filler_message = compute_function_pre_call_message(
                            pre_call_language, function_tool, function_tool_message
                        )
                        # filler_message = PRE_FUNCTION_CALL_MESSAGE.get(self.language, PRE_FUNCTION_CALL_MESSAGE[DEFAULT_LANGUAGE_CODE])
                        if text_chunk == filler_message:
                            logger.info("Got a pre function call message")
                            turn_id = meta_info.get("turn_id")
                            response_uid = meta_info.get("response_uid")
                            messages.append(
                                {
                                    "role": "assistant",
                                    "content": filler_message,
                                    "turn_id": turn_id,
                                    "response_uid": response_uid,
                                }
                            )
                            self._stage_assistant_history(meta_info, filler_message)
                            self.conversation_history.sync_interim(messages)

                    await self._handle_llm_output(next_step, text_chunk, should_bypass_synth, meta_info)
        except BolnaComponentError:
            raise
        except Exception as e:
            raise LLMError(str(e), provider=self.llm_config.get("provider"), model=self.llm_config.get("model")) from e

        filler_message = compute_function_pre_call_message(
            meta_info.get("detected_language") or self.language, function_tool, function_tool_message
        )

        empty_turn_detail = None
        if not llm_response.strip():
            # Newest first: a turn that recovered from a stale response id and then came back empty
            # records both, and the later error is the one that silenced it. An error the turn was
            # re-issued after did not silence it.
            errors = meta_info.get("_non_fatal_errors", [])
            reason = next((e.get("error") for e in reversed(errors) if e.get("error") and not e.get("reissued")), None)
            if reason is None:
                # Chat-completions has no incomplete event, so record the empty turn here to keep it observable.
                reason = meta_info.get("llm_finish_reason")
                meta_info.setdefault("_non_fatal_errors", []).append(
                    {"error_type": "empty_response", "error": reason, "model": self.llm_config.get("model")}
                )
            empty_turn_detail = f"LLM returned no output ({reason})" if reason else "LLM returned no output"

        if self.stream and llm_response != filler_message:
            self.__store_into_history(
                meta_info,
                messages,
                llm_response,
                should_trigger_function_call=should_trigger_function_call,
                input_tokens=actual_input_tokens,
                output_tokens=actual_output_tokens,
                reasoning_tokens=actual_reasoning_tokens,
                cached_tokens=actual_cached_tokens,
                reasoning_content=actual_reasoning_content,
                log_message=empty_turn_detail,
                overflowed=actual_overflowed,
                ts=llm_first_text_ts or llm_stream_end_ts,
                llm_latency=llm_first_token_latency,
            )
        elif not self.stream:
            llm_response = llm_response.strip()
            if self.turn_based_conversation:
                self.conversation_history.append_assistant(llm_response)
            await self._handle_llm_output(
                next_step, llm_response, should_bypass_synth, meta_info, is_function_call=should_trigger_function_call
            )
            convert_to_request_log(
                message=empty_turn_detail or llm_response,
                meta_info=meta_info,
                component=LogComponent.LLM,
                direction=LogDirection.RESPONSE,
                model=self.llm_config["model"],
                run_id=self.run_id,
                input_tokens=actual_input_tokens,
                output_tokens=actual_output_tokens,
                reasoning_tokens=actual_reasoning_tokens,
                cached_tokens=actual_cached_tokens,
                reasoning_content=actual_reasoning_content,
                ts=llm_first_text_ts or llm_stream_end_ts,
                latency=llm_first_token_latency,
            )

        # On this generation's own row: a newer turn's stub may already be the last one.
        response_row = self.llm_latency_row(meta_info.get("sequence_id"))
        if llm_response.strip() and response_row is not None:
            response_row["response_text"] = llm_response.strip()

        # Only __listen_synthesizer clears this on the success path, and a silent turn never
        # reaches it, leaving every silence-recovery branch in __check_for_completion gated off.
        if empty_turn_detail:
            logger.info(f"{empty_turn_detail}; clearing response_in_pipeline")
            self.response_in_pipeline = False
            self._synthesis_awaiting_first_audio = False

        # Collect RAG latency if present (from KnowledgeBaseAgent)
        if meta_info.get("rag_latency"):
            rag_latency = meta_info["rag_latency"]
            existing_seq_ids = [t.get("sequence_id") for t in self.rag_latencies["turn_latencies"]]
            if rag_latency.get("sequence_id") not in existing_seq_ids:
                self.rag_latencies["turn_latencies"].append(rag_latency)

        if meta_info.pop(HANGUP_AFTER_REPLY, False):
            await self.__hang_up_after_reply()

    async def _eager_tool_may_run(self, meta_info):
        """Hold an early reply's tool call until the caller's turn is over; dropping the reply cancels the wait."""
        if self.eager_meta_info is None or self.eager_meta_info["sequence_id"] != meta_info.get("sequence_id"):
            return True
        allowed = self.eager_tool_allowed
        await asyncio.wait({allowed}, timeout=EAGER_TOOL_HOLD_MAX_S)
        if allowed.done():
            return allowed.result()
        logger.warning(f"Early turn not settled after {EAGER_TOOL_HOLD_MAX_S}s")
        return not (self.hangup_triggered or self.conversation_ended)

    def _adopt_eager_reply(self):
        """Make the early reply the turn's reply, free to run its tool call."""
        if not self.eager_tool_allowed.done():
            self.eager_tool_allowed.set_result(True)
        self.llm_task = self.eager_llm_task
        self.eager_llm_task = None
        self.eager_meta_info = None
        self.eager_history_snapshot = None

    def _keep_eager_reply(self):
        """Settle an early turn whose final starts no new turn. A second tool call never runs beside one in flight."""
        if self.eager_llm_task is None:
            return
        if not self.function_call_in_flight:
            self._adopt_eager_reply()
            return
        if not self.eager_tool_allowed.done():
            self.eager_tool_allowed.set_result(False)
        self.eager_history_snapshot = None

    def _append_eager_llm_stub(self, meta_info):
        """Record an LLM turn's start immediately (sequence_id/turn_id/asr_turn_id/llm_start_ms)
        so a hung/cancelled/interrupted turn still appears in progression. __do_llm_generation
        upserts by sequence_id on completion, replacing this stub. Used by BOTH the normal turn
        path and the language-switch follow-up, so switched turns are stamped identically."""
        _t_s = self.tools.get("transcriber")
        if hasattr(_t_s, "transcribers") and hasattr(_t_s, "active_label"):
            _t_s = _t_s.transcribers.get(_t_s.active_label, _t_s)
        start = meta_info.get("llm_start_time")
        self.llm_latencies.turn_latencies.append(
            {
                "sequence_id": meta_info.get("sequence_id"),
                "turn_id": meta_info.get("turn_id"),
                "asr_turn_id": getattr(_t_s, "turn_counter", None),
                "model": self.llm_model_label(meta_info),
                "llm_start_ms": round(start * 1000 - self.conversation_start_init_ts, 2) if start else None,
            }
        )

    async def _process_conversation_task(self, message, sequence, meta_info):
        should_bypass_synth = "bypass_synth" in meta_info and meta_info["bypass_synth"] is True
        next_step = self._get_next_step(sequence, "llm")
        meta_info["llm_start_time"] = time.time()
        self._append_eager_llm_stub(meta_info)

        if meta_info.get(CHAT_OPENING_META_KEY):
            # Asks for the chat's first message. Kept in the history so a tool call's follow-up still reads it,
            # flagged so the transcript never shows it as the customer's words.
            self.conversation_history.append_user(message["data"], exclude_from_transcript=True)
        elif self.turn_based_conversation:
            self.history.append({"role": "user", "content": message["data"]})
        messages = self.conversation_history.get_copy()

        # Request logs converted inside do_llm_generation for knowledgebase agent
        if not self.__is_knowledgebase_agent() and not self.__is_graph_agent():
            convert_to_request_log(
                message=format_messages(messages, use_system_prompt=True, include_tools=True),
                meta_info=meta_info,
                component=LogComponent.LLM,
                direction=LogDirection.REQUEST,
                model=self.llm_config["model"],
                run_id=self.run_id,
            )

        try:
            await self.__do_llm_generation(messages, meta_info, next_step, should_bypass_synth)
            if self.task_id == 0:  # conversation LLM only; report the turn's first-token latency (shadow breaker)
                _ttft = (
                    self.llm_latencies.turn_latencies[-1].get("first_token_latency_ms")
                    if self.llm_latencies.turn_latencies
                    else None
                )
                await self._report_provider_health(
                    "llm", self.llm_config.get("provider"), self.llm_config.get("model"), True, _ttft
                )
        except asyncio.CancelledError:
            # On the eager stub or the completed entry.
            self.stamp_llm_cancelled(meta_info)
            raise

        # TODO : Write a better check for completion prompt

        # Hangup detection - now supported for all agent types including graph_agent.
        # Skipped when end_call is the primary hangup; those agents hang up via the tool. Also
        # skipped once the call is over: a node-scoped end_call tears down inside this task and
        # returns here, where asking the LLM whether to hang up is a request nobody can act on.
        # Skipped too while a trunk transfer rings: the media node ends that call.
        if (
            self.use_llm_to_determine_hangup
            and not self.turn_based_conversation
            and not self.end_call_primary
            and not self.conversation_ended
            and not self._trunk_transfer_ringing()
        ):
            completion_res, metadata = await self.tools["llm_agent"].check_for_completion(
                messages, self.check_for_completion_prompt, meta_info=meta_info
            )
            # The generation's errors were already written out; this records what the hangup check added.
            self.record_non_fatal_llm_errors(meta_info, meta_info.get("_non_fatal_errors", []))

            should_hangup = (
                str(completion_res.get("hangup", "")).lower() == "yes" if isinstance(completion_res, dict) else False
            )

            # Track hangup check latency (latency returned by agent)
            completion_llm = getattr(self.tools["llm_agent"], "conversation_completion_llm", None)
            self.llm_latencies.other_latencies.append(
                {
                    "type": "hangup_check",
                    "ts_ms": round(time.time() * 1000 - self.conversation_start_init_ts, 2),
                    "latency_ms": metadata.get("latency_ms", None),
                    "model": self.check_for_completion_llm,
                    "provider": getattr(completion_llm, "provider", None),
                    "service_tier": metadata.get("service_tier", None),
                    # A failed check returns no metadata, but the client it ran on still names its host.
                    "llm_host": metadata.get("llm_host") or getattr(completion_llm, "llm_host", None),
                    "sequence_id": meta_info.get("sequence_id"),
                    "turn_id": meta_info.get("turn_id"),
                }
            )

            prompt = [
                {"role": "system", "content": self.check_for_completion_prompt},
                {"role": "user", "content": format_messages(self.history)},
            ]
            logger.info(f"##### Answer from the LLM {completion_res}")
            convert_to_request_log(
                message=format_messages(prompt, use_system_prompt=True),
                meta_info=meta_info,
                component=LogComponent.LLM_HANGUP,
                direction=LogDirection.REQUEST,
                model=self.check_for_completion_llm,
                run_id=self.run_id,
            )
            convert_to_request_log(
                message=completion_res,
                meta_info=meta_info,
                component=LogComponent.LLM_HANGUP,
                direction=LogDirection.RESPONSE,
                model=self.check_for_completion_llm,
                run_id=self.run_id,
                input_tokens=metadata.get("input_tokens"),
                output_tokens=metadata.get("output_tokens"),
                reasoning_tokens=metadata.get("reasoning_tokens"),
                cached_tokens=metadata.get("cached_tokens"),
            )

            if should_hangup:
                if self.hangup_triggered or self.conversation_ended:
                    logger.info(f"Hangup already triggered or conversation ended, skipping duplicate hangup request")
                    return
                self.hangup_detail = HangupReason.LLM_PROMPTED_HANGUP
                await self.process_call_hangup()
                return

        self.llm_processed_request_ids.add(self.current_request_id)
        llm_response = ""

    def _enter_hangup_state(self):
        self.hangup_triggered = True
        if self.hangup_decision_at is None:
            self.hangup_decision_at = time.time()
        # Hangup gates transcriber input, so release the audio gate now or the goodbye stalls on WAIT.
        self.interruption_manager.on_user_speech_ended(update_utterance_time=False)

    def _should_ignore_transcriber_input(self) -> bool:
        # A transfer is never interruptible: fresh turns here re-emit transfer_call.
        if self.has_transfer:
            return True
        if not (self.hangup_triggered or self._end_call_in_progress):
            return False
        return self.conversation_ended or self._hangup_interruptible_window is not True

    def _cancel_pending_hangup(self):
        """Abort the interruptible end_call goodbye so the conversation resumes."""
        self._hangup_interruptible_window = False
        # Never cancel a committed disconnect: the hangup task may already be in stop_handler.
        if self.conversation_ended:
            return
        self._hangup_cancelled = True
        self.hangup_cancel_events.append({"ts_ms": round(time.time() * 1000 - self.conversation_start_init_ts, 2)})

        current = asyncio.current_task()
        if self.llm_task is not None and self.llm_task is not current and not self.llm_task.done():
            self.llm_task.cancel()
            self.llm_task = None
        hangup_task = self._end_call_hangup_task
        self._end_call_hangup_task = None
        if hangup_task is not None and hangup_task is not current and not hangup_task.done():
            hangup_task.cancel()

        self.hangup_triggered = False
        self._end_call_in_progress = False
        self.hangup_message_queued = False
        self.hangup_triggered_at = None
        self.hangup_decision_at = None
        self._hangup_processing = False
        self._end_of_conversation_in_progress = False
        self.hangup_detail = None
        # The call did not end, so the tool result claiming it did must not survive the cancel.
        self.conversation_history.drop_tool_call(self._end_call_tool_call_id)
        self._end_call_tool_call_id = None
        # A Responses chain still holds the closing turn's context; the next turn must resend full history.
        self._invalidate_response_chain()
        # Cleared on entry to __execute_function_call, whose end_call branch never restores it.
        self.check_if_user_online = self.conversation_config.get("check_if_user_online", True)
        logger.info("Interruptible hangup: barge-in cancelled pending hangup, resuming conversation")

    async def __play_static_clip(self, ws_packet, ends_call: bool):
        """Play a static node's clip, ending the call after it when the node is an end_call node."""
        # An event can land on an end node while another hangup is already under way.
        ends_call = ends_call and not (self.hangup_triggered or self._end_call_in_progress)
        holds_flush = ends_call and not self.turn_based_conversation
        if holds_flush:
            # The hangup waits on this, and the clip sets it only once it has been sent.
            flush_claim = self.claim_turn_audio_flush()
        try:
            await self._synthesize(ws_packet)
        except asyncio.CancelledError:
            # A cancel can land after a newer turn claimed the flag; releasing it then hangs up over that turn.
            if holds_flush and flush_claim == self.turn_audio_flush_claims:
                self._turn_audio_flushed.set()
            raise
        if ends_call:
            self.__enter_reply_hangup()
            # Detached so a long clip's playout is not held to the generation timeout.
            self._end_call_hangup_task = asyncio.create_task(self.__finish_reply_hangup())
            self._end_call_hangup_task.add_done_callback(self.__log_detached_hangup_exception)

    async def __hang_up_after_reply(self):
        """End the call once a graph end node's closing reply has played, as end_call does after its goodbye."""
        self.__enter_reply_hangup()
        await self.__finish_reply_hangup()

    def __enter_reply_hangup(self):
        self.check_if_user_online = False
        self._end_call_in_progress = True
        self._hangup_cancelled = False
        if self.interruptible_hangup_message:
            self._hangup_interruptible_window = True
        self._enter_hangup_state()

    async def __finish_reply_hangup(self):
        try:
            await self.wait_for_current_message()
        finally:
            self._hangup_interruptible_window = False

        if self._hangup_cancelled:
            logger.info("end node: hangup was cancelled by a barge-in, not arming the teardown")
            return
        # The playout wait also returns when the caller hangs up mid-reply; that hangup is theirs, not ours.
        if self._caller_disconnected():
            logger.info("end node: caller hung up during the closing reply, not arming the teardown")
            return
        logger.info("end node: closing reply delivered, ending the call")
        self.__arm_end_call_teardown()

    def __arm_end_call_teardown(self):
        self.hangup_detail = HangupReason.END_CALL_TOOL
        self.call_hangup_message_config = None
        # Detached, not awaited: this call site runs inside __do_llm_generation's own
        # LLM_GENERATION_TIMEOUT_S window (the end_call tool is handled here, mid-generation).
        # process_call_hangup's teardown (goodbye playout wait, hangup-chunk wait,
        # stop_handler) can legitimately take longer than that and must not be cancelled
        # mid-way - same failure mode as BOLNA-2563, reached via the end_call tool instead
        # of the hangup-decision check. Held on self, not _usage_tasks, so a reference
        # survives (see _usage_tasks' own comment) without an unrelated cleanup sweep
        # ever cancelling this specific task. Done callback so a raised exception doesn't
        # just vanish with the task (mirrors _s2s_on_task_done, same reasoning).
        self._end_call_hangup_task = asyncio.create_task(self.process_call_hangup())
        self._end_call_hangup_task.add_done_callback(self.__log_detached_hangup_exception)

    def __log_detached_hangup_exception(self, task: asyncio.Task) -> None:
        """A bare create_task with no done callback drops the exception along with the task, so
        a failed hangup would look identical to a successful one. Mirrors _s2s_on_task_done."""
        if task.cancelled():
            return
        exception = task.exception()
        if exception is not None:
            logger.error(f"Detached end_call hangup failed | error={type(exception).__name__}: {exception}")

    def _settle_hangup_detail(self):
        # Ending the call was our decision only if the caller was still on the line when we hung up.
        if (
            self.hangup_detail in (HangupReason.END_CALL_TOOL, HangupReason.LLM_PROMPTED_HANGUP)
            and not self._caller_on_line_at_hangup
        ):
            self.hangup_detail = None

    async def __end_without_goodbye(self):
        self.hangup_message_queued = False
        self.hangup_triggered_at = time.time()
        await self.__process_end_of_conversation()

    async def process_call_hangup(self):
        # Closing the fork mid-ring makes mod_audio_stream hang the caller up 2 s later, answered or not.
        if self._trunk_transfer_ringing():
            logger.info("process_call_hangup: a trunk transfer is ringing, the media node ends this call")
            return
        if self.hangup_decision_at is None:
            self.hangup_decision_at = time.time()
        if self._hangup_processing or self.conversation_ended:
            logger.info(f"process_call_hangup: Hangup already in progress or conversation ended, skipping")
            return

        self._hangup_processing = True
        self.hangup_triggered = True
        # An actuated hangup is no longer interruptible, or __cleanup_downstream_tasks below
        # resets the very flags this teardown needs to commit the disconnect.
        self._hangup_interruptible_window = False
        if self.__is_s2s():
            # The model has already spoken the goodbye by now, prompted by the end_call result
            # or _hangup_after_goodbye, and there is no synthesizer to render one here anyway.
            await self.__end_without_goodbye()
            return

        message = self.call_hangup_message if not self.voicemail_handler.detected else ""
        # A caller who has hung up, before or during the last reply, cannot hear a goodbye.
        if not message or message.strip() == "" or self._caller_disconnected():
            await self.__end_without_goodbye()
        else:
            self.hangup_message_queued = True  # Hangup message will be synthesized
            await self.wait_for_current_message()
            if self._caller_disconnected():
                await self.__end_without_goodbye()
                return
            await self.__cleanup_downstream_tasks()
            meta_info = {
                "io": self.tools["output"].get_provider(),
                "request_id": str(uuid.uuid4()),
                "cached": False,
                "sequence_id": -1,
                "format": "pcm",
                "message_category": "agent_hangup",
                "end_of_llm_stream": True,
            }
            if not await self.__play_fixed_line_clip(message, meta_info):
                await self._synthesize(create_ws_data_packet(message, meta_info=meta_info))
            # Stamp after goodbye is queued — actual disconnect happens after it plays
            self.hangup_triggered_at = time.time()
        return

    def _is_trunk_call(self) -> bool:
        return (self.transfer_call_params or {}).get("provider") == TelephonyProvider.TRUNK.value

    def _transfer_provider(self) -> str:
        """The provider /process_transfer dispatches on; a trunk call's io_provider is only its audio transport."""
        return TelephonyProvider.TRUNK.value if self._is_trunk_call() else self.tools["input"].io_provider

    @staticmethod
    def _transfer_unsettled(body: str) -> bool:
        """The backend may have dialled the target before failing, so the media node settles the call."""
        try:
            parsed = json.loads(body)
        except (TypeError, ValueError):
            return False
        return isinstance(parsed, dict) and parsed.get("unsettled") is True

    def _transfer_arguments(self, called_fun, arguments):
        """The model's transfer arguments, keeping a number only when the tool's schema offers the model one."""
        arguments = dict(arguments)
        if "call_transfer_number" not in declared_parameters(
            (self.kwargs.get("api_tools") or {}).get("tools"), called_fun
        ):
            arguments.pop("call_transfer_number", None)
        return arguments

    def _transfer_webhook_arguments(self, called_fun, arguments, param):
        """A transfer's arguments for its pre-call webhook, naming the number the transfer dials."""
        webhook_arguments = self._transfer_arguments(called_fun, arguments)
        try:
            configured = (json.loads(param) if isinstance(param, str) else (param or {})).get("call_transfer_number")
        except Exception as exc:
            logger.warning(f"could not extract call_transfer_number for pre_call_webhook: {exc}")
            configured = None
        if configured and not webhook_arguments.get("call_transfer_number"):
            webhook_arguments["call_transfer_number"] = configured
        return webhook_arguments

    async def _execute_transfer_call_webhook(self, called_fun, url, param, resp, meta_info):
        """POST the transfer payload to the telephony webhook and record transfer_start/end.

        Split out of __execute_function_call so the speech-to-speech path can hand off a call
        without duplicating the payload, mock-provider and event-recording behaviour.
        """
        await asyncio.sleep(2)
        try:
            from_number = self.context_data["recipient_data"]["from_number"]
        except Exception as e:
            from_number = None

        call_sid = None
        call_transfer_number = None
        payload = {
            "call_sid": call_sid,
            "provider": self._transfer_provider(),
            "stream_sid": self.stream_sid,
            "from_number": from_number,
            "execution_id": self.run_id,
            **(self.transfer_call_params or {}),
        }

        if self.tools["input"].io_provider != "default":
            call_sid = self.tools["input"].get_call_sid()
            payload["call_sid"] = call_sid

        # A URL on the tool is the customer's; the fallback is operator config and may be internal.
        customer_url = bool(url)
        if not customer_url:
            url = os.getenv("CALL_TRANSFER_WEBHOOK_URL")

            try:
                json_function_call_params = copy.deepcopy(param)
                if isinstance(param, str):
                    json_function_call_params = json.loads(param)
                call_transfer_number = json_function_call_params["call_transfer_number"]
                if call_transfer_number:
                    payload["call_transfer_number"] = call_transfer_number
            except Exception as e:
                logger.error(f"Error in __execute_function_call {e}")

        if param is not None:
            logger.info(f"Gotten response fields {field_names(resp)}")
            arguments = self._transfer_arguments(called_fun, resp)
            # The call's own fields stand over an argument of the same name.
            payload = {**arguments, **payload}
            if arguments.get("call_transfer_number"):
                payload["call_transfer_number"] = arguments["call_transfer_number"]

        self.transfer_call_events.append(
            {
                "type": "transfer_start",
                "ts_ms": round(time.time() * 1000 - self.conversation_start_init_ts, 2),
                "tool_name": called_fun,
                "tool_call_id": resp.get("tool_call_id", ""),
                "turn_id": meta_info.get("turn_id"),
                "sequence_id": meta_info.get("sequence_id"),
                "transfer_number": payload.get("call_transfer_number"),
                "provider": self._transfer_provider(),
            }
        )

        if self.tools["input"].io_provider == "default":
            mock_response = (
                f"This is a mocked response demonstrating a successful transfer of call to {call_transfer_number}"
            )
            function_call_log = self._start_api_call_detail(
                called_fun=called_fun,
                url=url,
                method="POST",
                param=param,
                headers={"Content-Type": "application/json"},
                meta_info=meta_info,
                runtime_args={
                    **self._extract_api_call_runtime_args(resp),
                    "tool_call_id": resp.get("tool_call_id", ""),
                },
                request_body=payload,
                api_params=payload,
            )
            convert_to_request_log(
                str(payload),
                meta_info,
                None,
                LogComponent.FUNCTION_CALL,
                direction=LogDirection.REQUEST,
                run_id=self.run_id,
                tool_name=called_fun,
            )
            convert_to_request_log(
                mock_response,
                meta_info,
                None,
                LogComponent.FUNCTION_CALL,
                direction=LogDirection.RESPONSE,
                run_id=self.run_id,
                tool_name=called_fun,
            )
            self._finalize_api_call_detail(
                function_call_log, response=mock_response, status_code=200, content_type="text/plain"
            )
            self.transfer_call_events.append(
                {
                    "type": "transfer_end",
                    "ts_ms": round(time.time() * 1000 - self.conversation_start_init_ts, 2),
                    "tool_call_id": resp.get("tool_call_id", ""),
                    "turn_id": meta_info.get("turn_id"),
                    "sequence_id": meta_info.get("sequence_id"),
                    "status_code": 200,
                    "latency_ms": function_call_log.get("latency_ms"),
                    "success": True,
                }
            )

            bos_packet = create_ws_data_packet("<beginning_of_stream>", meta_info)
            await self.tools["output"].handle(bos_packet)
            await self.tools["output"].handle(create_ws_data_packet(mock_response, meta_info))
            eos_packet = create_ws_data_packet("<end_of_stream>", meta_info)
            await self.tools["output"].handle(eos_packet)
            return

        session_options = {}
        if customer_url:
            timeout_s = CUSTOMER_TRANSFER_WEBHOOK_TIMEOUT_S.current()
            session_options = {"connector": outbound_connector(url), "timeout": aiohttp.ClientTimeout(total=timeout_s)}
        async with aiohttp.ClientSession(**session_options) as session:
            logger.info(
                f"Sending the payload to stop the conversation, fields {field_names(payload)} url {redacted_url(url)}"
            )
            while self.tools["input"].is_audio_being_played_to_user():
                await asyncio.sleep(1)
            function_call_log = self._start_api_call_detail(
                called_fun=called_fun,
                url=url,
                method="POST",
                param=param,
                headers={"Content-Type": "application/json"},
                meta_info=meta_info,
                runtime_args={
                    **self._extract_api_call_runtime_args(resp),
                    "tool_call_id": resp.get("tool_call_id", ""),
                },
                request_body=payload,
                api_params=payload,
            )
            convert_to_request_log(
                str(payload),
                meta_info,
                None,
                LogComponent.FUNCTION_CALL,
                direction=LogDirection.REQUEST,
                is_cached=False,
                run_id=self.run_id,
                tool_name=called_fun,
            )
            _transfer_end_recorded = False
            try:
                if customer_url:
                    await validate_outbound_url(url)
                headers = None if customer_url else operator_callback_headers()
                async with session.post(
                    url, json=payload, headers=headers, allow_redirects=not customer_url
                ) as response:
                    try:
                        response_text = await read_response_text(response)
                    except ResponseTooLarge as exc:
                        # The transfer's outcome is in the status; an oversized body only loses its text.
                        response_text = str(exc)
                    logger.info(
                        f"Response from the server after call transfer ({response.status}): "
                        f"{len(response_text)} characters"
                    )
                    convert_to_request_log(
                        str(response_text),
                        meta_info,
                        None,
                        LogComponent.FUNCTION_CALL,
                        direction=LogDirection.RESPONSE,
                        is_cached=False,
                        run_id=self.run_id,
                        tool_name=called_fun,
                    )
                    # A customer URL's redirect is not followed, so the transfer never reached its endpoint.
                    redirected = customer_url and 300 <= response.status < 400
                    refused = redirected or response.status >= 400
                    self._finalize_api_call_detail(
                        function_call_log,
                        response=response_text,
                        status_code=response.status,
                        content_type=response.headers.get("Content-Type"),
                        error="redirect not followed" if redirected else None,
                    )
                    if self._is_trunk_call() and refused and not self._transfer_unsettled(response_text):
                        # Nothing was dialled, so no ringback holds the caller and the watchdog takes over again.
                        self._trunk_transfer_refused = True
                    self.transfer_call_events.append(
                        {
                            "type": "transfer_end",
                            "ts_ms": round(time.time() * 1000 - self.conversation_start_init_ts, 2),
                            "tool_call_id": resp.get("tool_call_id", ""),
                            "turn_id": meta_info.get("turn_id"),
                            "sequence_id": meta_info.get("sequence_id"),
                            "status_code": response.status,
                            "latency_ms": function_call_log.get("latency_ms"),
                            "success": not refused,
                        }
                    )
                    _transfer_end_recorded = True
            except Exception as transfer_exc:
                logger.warning(
                    f"Transfer webhook did not respond (call likely redirected): {redact_urls(transfer_exc)}"
                )
                timed_out = isinstance(transfer_exc, asyncio.TimeoutError)
                if isinstance(transfer_exc, SSRFError):
                    transfer_error = "blocked by outbound URL policy"
                else:
                    transfer_error = "timed out" if timed_out else transfer_exc
                self._finalize_api_call_detail(function_call_log, error=transfer_error)
                if timed_out and customer_url:
                    waited_s = round((function_call_log.get("latency_ms") or 0) / 1000, 1)
                    CUSTOMER_TRANSFER_WEBHOOK_TIMEOUT_S.exceeded(waited_s, redacted_url(url))
                self.transfer_call_events.append(
                    {
                        "type": "transfer_end",
                        "ts_ms": round(time.time() * 1000 - self.conversation_start_init_ts, 2),
                        "tool_call_id": resp.get("tool_call_id", ""),
                        "turn_id": meta_info.get("turn_id"),
                        "sequence_id": meta_info.get("sequence_id"),
                        "status_code": None,
                        "latency_ms": function_call_log.get("latency_ms"),
                        "success": None,
                    }
                )
                _transfer_end_recorded = True
            finally:
                # CancelledError (BaseException) bypasses except, so ensure transfer_end is
                # always recorded so it appears in progression_data even if the task is
                # cancelled mid-flight when Plivo terminates the call.
                if not _transfer_end_recorded:
                    self._finalize_api_call_detail(function_call_log, error="cancelled")
                    self.transfer_call_events.append(
                        {
                            "type": "transfer_end",
                            "ts_ms": round(time.time() * 1000 - self.conversation_start_init_ts, 2),
                            "tool_call_id": resp.get("tool_call_id", ""),
                            "turn_id": meta_info.get("turn_id"),
                            "sequence_id": meta_info.get("sequence_id"),
                            "status_code": None,
                            "latency_ms": function_call_log.get("latency_ms"),
                            "success": None,
                        }
                    )
            return

    async def _listen_llm_input_queue(self):
        logger.info(
            f"Starting listening to LLM queue as either Connected to dashboard = {self.turn_based_conversation} or  it's a textual chat agent {self.textual_chat_agent}"
        )
        consecutive_failures = 0
        if self.turn_based_conversation and self.chat_first_turn == ChatFirstTurn.LLM:
            await self.__chat_opening_turn()
        while True:
            try:
                ws_data_packet = await self.queues["llm"].get()
                logger.info(f"ws_data_packet meta_info {ws_data_packet.get('meta_info')}")
                if (ws_data_packet.get("meta_info") or {}).get("eos"):
                    # The client went away or the conversation was ended; this loop is the chat's lifetime.
                    if not self.conversation_ended and not self._end_of_conversation_in_progress:
                        if self.hangup_detail is None:
                            self.hangup_detail = HangupReason.CLIENT_DISCONNECTED
                    break
                meta_info = self.__get_updated_meta_info(ws_data_packet["meta_info"])
                # A chat's customer turn has no transcriber row, so the trace records the typed message itself.
                convert_to_request_log(
                    message=ws_data_packet["data"],
                    meta_info=meta_info,
                    model=None,
                    component=LogComponent.CHAT_MESSAGE,
                    direction=LogDirection.REQUEST,
                    run_id=self.run_id,
                )
                bos_packet = create_ws_data_packet("<beginning_of_stream>", meta_info)
                await self.tools["output"].handle(bos_packet)
                self.user_spoke = True
                self._chat_turn_in_flight = True
                try:
                    await self.__chat_language_turn(ws_data_packet["data"])
                    await self._run_llm_task(create_ws_data_packet(ws_data_packet["data"], meta_info))
                finally:
                    self._chat_turn_in_flight = False
                consecutive_failures = 0
                self._chat_last_activity_ts = time.time()  # only a served turn counts as activity for the watchdog
                eos_packet = create_ws_data_packet("<end_of_stream>", meta_info)
                await self.tools["output"].handle(eos_packet)
                if self.conversation_ended:
                    break

            except Exception as e:
                traceback.print_exc()
                logger.error(f"Something went wrong with LLM queue {e}")
                if self.conversation_ended or self._end_of_conversation_in_progress:
                    break
                consecutive_failures += 1
                if consecutive_failures >= CHAT_MAX_CONSECUTIVE_TURN_FAILURES:
                    # Every message is failing the same way: end the chat with a reason instead of looping on it.
                    logger.error(f"{consecutive_failures} chat turns failed in a row, ending the conversation")
                    self.hangup_detail = HangupReason.LLM_ERROR
                    await self.__process_end_of_conversation()
                    break
                # One failed turn must not end the chat: clear the client's spinner and keep listening.
                try:
                    eos_meta_info = {"type": "text", "sequence_id": -1, "request_id": str(uuid.uuid4())}
                    await self.tools["output"].handle(create_ws_data_packet("<end_of_stream>", eos_meta_info))
                except Exception as flush_error:
                    logger.warning(f"Failed to flush end_of_stream after a failed chat turn: {flush_error}")

    async def __chat_language_turn(self, message) -> None:
        """Chat LID, before the reply is written: Jev picks the language from the customer's typed message, and the
        reply mirrors how they wrote it, in that language's own script or in English letters. Never fails the turn."""
        switcher = self.chat_language_switcher
        if switcher is None or not isinstance(message, str) or not message.strip():
            return
        fired_at = time.time()
        active = self.language
        try:
            # Explicit-only agents switch on a request alone, which only Jev can read.
            decision = None if switcher.explicit_only else script_decision(message, switcher.available_labels, active)
            if decision is None:
                decision = await switcher.decide_chat(
                    message, active, self._chat_lid_turns, self.conversation_history.last_assistant_content()
                )
            if decision is None:
                outcome = "error"
            else:
                outcome = await self.__apply_chat_language_decision(message, active, decision)
        except Exception as e:
            logger.error(f"chat language detection failed: {e}", exc_info=True)
            decision, outcome = None, "error"
        self._chat_lid_events.append(
            build_chat_lid_record(
                fired_at=fired_at,
                now=time.time(),
                active=active,
                message=message,
                decision=decision,
                outcome=outcome,
                reply_script=self._chat_reply_script,
            )
        )

    async def __apply_chat_language_decision(self, message: str, active: str, decision: dict) -> str:
        """Switch language and/or reply script for this chat decision; returns the outcome recorded for it."""
        target = decision.get("target_language")
        if self.chat_language_switcher.explicit_only:
            authorized = decision.get("request_status") == "switch" and decision.get("explicit_request")
        else:
            min_confidence = float(os.getenv("LANGUAGE_SWITCH_MIN_CONFIDENCE", "0.7"))
            authorized = (decision.get("target_confidence") or 0.0) >= min_confidence
        switch_to = target if target and target != active and authorized else None
        language = switch_to or active
        substantive_min, drift_min_seconds = chat_judge_bars(self.chat_language_switcher)
        substantive = (decision.get("substance") or 0.0) >= substantive_min
        # Only a real message in the reply's language says how the customer writes it; "ok" keeps the last way.
        script = self._chat_reply_script
        if substantive and decision.get("detected_language") == language:
            script = chat_reply_script(language, message)
        self._chat_lid_turns.append(
            (decision.get("detected_language") or None, drift_min_seconds if substantive else 0.0, bool(switch_to))
        )
        changed_script = script != self._chat_reply_script
        self._chat_reply_script = script
        directive = chat_language_directive(language, script)
        if switch_to:
            await self.switch_language(switch_to, triggered_by="lid_chat", context_note=directive)
            return "switch"
        if changed_script:
            self.__apply_language_directive(language, directive)
            return "script"
        return "stay"

    async def __chat_opening_turn(self):
        """The chat's first message, written by the LLM from the prompt and the chat's variables before the customer
        writes. It runs ahead of the message loop, so a message sent meanwhile waits in the queue behind it."""
        sequence = getattr(self.tools.get("input"), "input_types", {}).get("audio", 0)
        meta_info = self.__get_updated_meta_info(
            {"io": "default", "type": "text", "sequence": sequence, "bypass_synth": True, CHAT_OPENING_META_KEY: True}
        )
        self._chat_turn_in_flight = True
        try:
            await self.tools["output"].handle(create_ws_data_packet("<beginning_of_stream>", meta_info))
            try:
                await self._run_llm_task(create_ws_data_packet(CHAT_OPENING_INSTRUCTION, meta_info))
            finally:
                await self.tools["output"].handle(create_ws_data_packet("<end_of_stream>", meta_info))
        except Exception as e:
            # The customer can still start the chat themselves.
            logger.error(f"chat opening turn failed: {e}", exc_info=True)
        finally:
            self._chat_turn_in_flight = False
            self._chat_last_activity_ts = time.time()

    async def __chat_watchdog(self):
        """Text chat has none of the audio-side completion checks; cap idle time and total duration so an
        abandoned chat frees its slot and records why it ended."""
        idle_s = float(os.getenv("CHAT_IDLE_TIMEOUT_S", "600"))
        max_s = float(os.getenv("CHAT_MAX_DURATION_S", "3600"))
        while not self.conversation_ended and not self._end_of_conversation_in_progress:
            await asyncio.sleep(CHAT_WATCHDOG_TICK_S)
            now = time.time()
            if now - self.start_time > max_s:
                reason = HangupReason.WEB_CALL_MAX_DURATION_REACHED
            elif not self._chat_turn_in_flight and now - self._chat_last_activity_ts > idle_s:
                reason = HangupReason.INACTIVITY_TIMEOUT
            else:
                continue
            if self.conversation_ended or self._end_of_conversation_in_progress:
                return
            logger.info(f"chat watchdog ending the conversation: {reason.value}")
            self.hangup_detail = reason
            await self.__process_end_of_conversation()
            return

    async def _run_llm_task(self, message):
        sequence, meta_info = self._extract_sequence_and_meta(message)

        try:
            if self._is_extraction_task() or self._is_summarization_task():
                # No timeout: this is post-call extraction/summarization, not a live call - there
                # is no caller to rescue. Capping it here only risks discarding a slow-but-working
                # result and running live-call cleanup (_report_provider_health(False),
                # __process_end_of_conversation) against a task manager with no telephony handler.
                await self._process_followup_task(message)
            elif self._is_conversation_task():
                # No outer timeout here: __do_llm_generation bounds each individual generation
                # call on its own. The hangup-decision LLM call and any hangup teardown that
                # follows it in _process_conversation_task must not share that same clock.
                await self._process_conversation_task(message, sequence, meta_info)
            else:
                logger.error("unsupported task type: {}".format(self.task_config["task_type"]))
            self.llm_task = None
        except BolnaComponentError as e:
            self.response_in_pipeline = False
            self._synthesis_awaiting_first_audio = False
            await self._end_call_on_component_error(e, HangupReason.LLM_ERROR)
            raise
        except asyncio.TimeoutError:
            # The LLM never came back within LLM_GENERATION_TIMEOUT_S seconds - treat it as
            # stuck and hang up, same as any other LLM failure, instead of waiting forever.
            # BOLNA-2563.
            logger.error(f"LLM generation stuck for {LLM_GENERATION_TIMEOUT_S}s (run_id={self.run_id}) - hanging up")
            self.response_in_pipeline = False
            self._synthesis_awaiting_first_audio = False
            await self._end_call_on_component_error(
                LLMError(
                    f"LLM generation timed out after {LLM_GENERATION_TIMEOUT_S}s",
                    provider=self.llm_config.get("provider", "unknown"),
                    model=self.llm_config.get("model"),
                ),
                HangupReason.LLM_ERROR,
            )
        except Exception as e:
            self.response_in_pipeline = False
            self._synthesis_awaiting_first_audio = False
            await self._end_call_on_component_error(
                LLMError(
                    str(e), provider=self.llm_config.get("provider", "unknown"), model=self.llm_config.get("model")
                ),
                HangupReason.LLM_ERROR,
            )

    #################################################################
    # Transcriber task
    #################################################################
    async def process_transcriber_request(self, meta_info):
        request_id = meta_info.get("request_id")
        if request_id and (not self.current_request_id or self.current_request_id != request_id):
            self.previous_request_id, self.current_request_id = self.current_request_id, request_id

        sequence = meta_info.get("sequence", 0)

        # check if previous request id is not in transmitted request id
        if self.previous_request_id is None:
            is_first_message = True
        elif self.previous_request_id not in self.llm_processed_request_ids:
            logger.info(f"Adding previous request id to LLM rejected request if")
            self.llm_rejected_request_ids.add(self.previous_request_id)
        else:
            skip_append_to_data = False
        return sequence

    def _trigger_voicemail_check(self, transcriber_message, meta_info, is_final=True):
        self.voicemail_handler.trigger_check(transcriber_message, meta_info, is_final)

    def _stage_assistant_history(self, meta_info, content):
        sequence_id = meta_info.get("sequence_id")
        response_uid = meta_info.get("response_uid")
        turn_id = meta_info.get("turn_id")
        if sequence_id is None or not content or not str(content).strip():
            return
        pending_user = self._pending_user_input
        answered = pending_user if pending_user and pending_user[0] == turn_id else None
        self._pending_assistant_history[sequence_id] = {
            "content": content,
            "turn_id": turn_id,
            "response_uid": response_uid,
            "message_category": meta_info.get("message_category"),
            "node": meta_info.get("node"),
            "user_input": answered[1] if answered else None,
            "answers_fresh_turn": answered[2] if answered else False,
        }
        logger.info(
            "BOLNA_TRACE_TM stage_assistant_history seq=%s turn=%s response_uid=%s text_len=%s",
            sequence_id,
            turn_id,
            response_uid,
            len(content),
        )
        # Rescue commit: SEND already passed for this seq (e.g. text+tool_call turn
        # where args stream after the spoken text), so SEND-time commit was a no-op.
        if sequence_id in self._sent_audio_sequences and sequence_id not in self._blocked_sequences:
            self._commit_staged_assistant_history(sequence_id)

    def _duplicates_last_spoken_turn(self, sequence_id, meta_info):
        """True when this turn only restates the one the caller just heard.

        A regenerated turn can arrive after its predecessor was already dispatched; speaking both
        plays the same sentence twice. Only the adjacent turn counts — a later echo is the agent
        legitimately repeating itself — and only plain responses, so a welcome or online-check
        message is never suppressed.
        """
        if sequence_id is None or sequence_id == -1:
            return False
        # Later chunks of a turn already ruled duplicate must not slip through and play a fragment.
        if sequence_id in self._blocked_sequences:
            return True
        if meta_info.get("message_category"):
            return False
        staged = self._pending_assistant_history.get(sequence_id)
        if not staged or staged.get("message_category") or not self._last_spoken_assistant:
            return False
        previous_turn_id, previous_text = self._last_spoken_assistant
        turn_id = staged.get("turn_id")
        if turn_id is None or previous_turn_id is None or turn_id - previous_turn_id > 1:
            return False
        similarity = normalized_similarity(staged["content"], previous_text)
        if similarity < DUPLICATE_RESPONSE_SIMILARITY:
            return False
        # A caller who spoke with nothing in flight has heard or cut off the previous reply, so an
        # identical answer is a real one, even when their words repeat ("hello?", "repeat please").
        if staged.get("answers_fresh_turn"):
            logger.info(
                "BOLNA_TRACE_TM duplicate_reply_fresh_user_turn seq=%s turn=%s previous_turn=%s "
                "similarity=%.2f, speaking it: nothing was in flight when the caller spoke",
                sequence_id,
                turn_id,
                previous_turn_id,
                similarity,
            )
            return False
        # Only a re-finalized utterance is a duplicate: the same reply to a *new* user turn is a
        # real answer, and suppressing it leaves silence and no transcript line. Unknown → unchanged.
        current_user_input = staged.get("user_input")
        if current_user_input and self._last_spoken_user_input:
            if not restates_previous_text(
                self._last_spoken_user_input, current_user_input, DUPLICATE_RESPONSE_SIMILARITY
            ):
                logger.info(
                    "BOLNA_TRACE_TM duplicate_reply_new_user_turn seq=%s turn=%s previous_turn=%s "
                    "similarity=%.2f — speaking it, user input differs",
                    sequence_id,
                    turn_id,
                    previous_turn_id,
                    similarity,
                )
                return False
        logger.info(
            "BOLNA_TRACE_TM duplicate_of_last_spoken seq=%s turn=%s previous_turn=%s similarity=%.2f "
            "user_input_known=%s",
            sequence_id,
            turn_id,
            previous_turn_id,
            similarity,
            bool(current_user_input and self._last_spoken_user_input),
        )
        return True

    def _commit_staged_assistant_history(self, sequence_id):
        if sequence_id in self._committed_assistant_sequences:
            return
        staged = self._pending_assistant_history.pop(sequence_id, None)
        if staged is None:
            return

        self._committed_assistant_sequences.add(sequence_id)
        if staged["response_uid"] in self._rendered_before_failure:
            rendered = self._rendered_before_failure.pop(staged["response_uid"])
            content = self._rendered_prefix(staged["content"], rendered)
            logger.info(f"Committing {len(content)} of {len(staged['content'])} chars: synthesis failed partway")
            if not content:
                return
            staged = {**staged, "content": content}
        self._last_spoken_assistant = (staged["turn_id"], staged["content"])
        self._last_spoken_user_input = staged.get("user_input")
        stamps = {"sequence_id": sequence_id} | ({"node": staged["node"]} if staged.get("node") else {})
        msg = self.conversation_history.fill_tool_call_placeholder(
            staged["turn_id"],
            staged["content"],
            response_uid=staged["response_uid"],
            message_category=staged.get("message_category"),
            **stamps,
        )
        if msg is None:
            self.conversation_history.append_assistant(
                staged["content"],
                turn_id=staged["turn_id"],
                response_uid=staged["response_uid"],
                message_category=staged.get("message_category"),
                **stamps,
            )
            msg = self.conversation_history.messages[-1]
        if staged["turn_id"] is not None:
            self._turn_msg_map[staged["turn_id"]] = msg
        logger.info(
            "BOLNA_TRACE_TM commit_assistant_history seq=%s turn=%s response_uid=%s text_len=%s",
            sequence_id,
            staged["turn_id"],
            staged["response_uid"],
            len(staged["content"]),
        )

    def _drop_staged_assistant_history(self, sequence_id, reason):
        staged = self._pending_assistant_history.pop(sequence_id, None)
        if staged is None:
            return
        self._rendered_before_failure.pop(staged["response_uid"], None)
        logger.info(
            "BOLNA_TRACE_TM drop_assistant_history seq=%s turn=%s response_uid=%s reason=%s",
            sequence_id,
            staged["turn_id"],
            staged["response_uid"],
            reason,
        )

    def _drop_all_staged_assistant_history(self, reason, keep_sequence_ids=None):
        keep_sequence_ids = set(keep_sequence_ids or [])
        drop_sequence_ids = [seq for seq in self._pending_assistant_history.keys() if seq not in keep_sequence_ids]
        for sequence_id in drop_sequence_ids:
            self._drop_staged_assistant_history(sequence_id, reason)

    def _retire_dropped_response(self, meta_info, reason):
        sequence_id = meta_info.get("sequence_id")
        response_uid = meta_info.get("response_uid")
        turn_id = meta_info.get("turn_id")
        self._drop_staged_assistant_history(sequence_id, reason)
        self.interruption_manager.retire_sequence_id(sequence_id)
        logger.info(
            "BOLNA_TRACE_TM drop_response seq=%s turn=%s response_uid=%s reason=%s",
            sequence_id,
            turn_id,
            response_uid,
            reason,
        )

    def _drop_eager_reply(self, reason):
        """Drop the speculative reply. Cancelling its task does nothing once the reply has finished:
        its audio is then already synthesized and held (WAIT while the caller speaks) under a
        sequence id that is still valid, so it would play once the caller stops. Retiring the
        sequence makes the output loop BLOCK that audio instead."""
        if self.eager_llm_task is not None:
            self.eager_llm_task.cancel()
            self.eager_llm_task = None
        if self.eager_meta_info is not None:
            self._retire_dropped_response(self.eager_meta_info, reason)
            self.eager_meta_info = None

    def kickoff_llm_generation(self, transcriber_message, meta_info):
        """Start the LLM turn for a final transcript (immediate path and settle-window path)."""
        logger.info(f"Running llm Tasks")
        transcriber_package = create_ws_data_packet(transcriber_message, meta_info)

        # Cancel any existing LLM task to prevent orphaned concurrent responses
        if self.llm_task is not None and not self.llm_task.done():
            logger.info("Cancelling existing LLM task for new speech_final")
            self.llm_task.cancel()
            self.llm_task = None
            self.interruption_manager.invalidate_pending_responses()
            self._drop_all_staged_assistant_history("llm_task_cancelled_for_new_speech_final")
            # Re-register the seq_id allocated by __get_updated_meta_info, else the audio blocks.
            self.interruption_manager.revalidate_sequence_id(meta_info["sequence_id"])

        # Unconditional: an un-re-added seq_id leaves every chunk of this turn BLOCKed.
        self.interruption_manager.revalidate_sequence_id(meta_info["sequence_id"])
        self.response_in_pipeline = True
        # Background once-per-turn switch decision; gates this turn's AUDIO, not its generation.
        self._spawn_language_switch_decision(transcriber_message, meta_info)
        self.llm_task = asyncio.create_task(self._run_llm_task(transcriber_package))

    def regen_settle_armed(self) -> bool:
        """True while the settle-window timer is pending — a generation is owed for this turn."""
        return self.regen_settle_task is not None and not self.regen_settle_task.done()

    def regen_settle_can_fire(self):
        """False for excluded transcribers: no final can land inside the window, so waiting only costs."""
        transcriber = self.tools.get("transcriber")
        active = (
            transcriber.transcribers.get(transcriber.active_label, transcriber)
            if hasattr(transcriber, "transcribers")
            else transcriber
        )
        return not type(active).__name__.lower().startswith(REGEN_SETTLE_EXCLUDED_TRANSCRIBERS)

    def arm_regen_settle(self, transcriber_message, meta_info):
        """(Re)arm the regeneration debounce with the latest merged turn."""
        if self.regen_settle_armed():
            self.regen_settle_task.cancel()
        self.regen_settle_payload = (transcriber_message, meta_info)
        self.regen_settle_task = asyncio.create_task(self.__regen_after_settle())
        logger.info(
            "BOLNA_TRACE_TM regen_settle armed seq=%s turn=%s window=%ss text=%r",
            meta_info.get("sequence_id"),
            meta_info.get("turn_id"),
            LLM_REGEN_SETTLE_S,
            safe_log_text(transcriber_message, 80),
        )

    async def __regen_after_settle(self):
        await asyncio.sleep(LLM_REGEN_SETTLE_S)
        payload = self.regen_settle_payload
        self.regen_settle_payload = None
        if payload is None:
            return
        transcriber_message, meta_info = payload
        logger.info(
            "BOLNA_TRACE_TM regen_settle fired seq=%s turn=%s text=%r",
            meta_info.get("sequence_id"),
            meta_info.get("turn_id"),
            safe_log_text(transcriber_message, 80),
        )
        self.kickoff_llm_generation(transcriber_message, meta_info)

    def _hold_welcome_speech(self, transcriber_message, meta_info, welcome_playing):
        """Keep caller speech over the welcome for __answer_speech_over_welcome."""
        self._welcome_sentence_ended.set()
        self._collecting_welcome_speech = True
        text = (transcriber_message or "").strip()
        self.transcriber_message = f"{self.transcriber_message} {text}".strip()
        self._held_welcome_meta = meta_info
        if welcome_playing:
            # Its answer waits out the welcome; timed from this speech, that wait would read as response latency.
            self.interruption_manager.clear_user_stop()

    async def _handle_transcriber_output(self, next_task, transcriber_message, meta_info, voicemail_checked=False):
        logger.info(
            "BOLNA_TRACE_TM handle_transcript next=%s seq=%s turn=%s response_uid=%s group_uid=%s request_id=%s text_len=%s text=%r",
            next_task,
            meta_info.get("sequence_id"),
            meta_info.get("turn_id"),
            meta_info.get("response_uid"),
            meta_info.get("response_group_uid"),
            meta_info.get("request_id"),
            len((transcriber_message or "").strip()),
            safe_log_text(transcriber_message),
        )
        welcome_playing = not self.tools["input"].welcome_message_played()
        # Speech after the welcome joins what was said over it until that is answered, so it is one turn.
        if self.answer_speech_over_welcome and (welcome_playing or self._collecting_welcome_speech):
            logger.info(f"Holding speech over the welcome: {safe_log_text(transcriber_message)}")
            if welcome_playing:
                # As without the hold: a clear greeting ends the call before the rest of the welcome plays into it.
                self._trigger_voicemail_check(transcriber_message, meta_info, is_final=True)
            self._hold_welcome_speech(transcriber_message, meta_info, welcome_playing)
            self._retire_dropped_response(meta_info, "held_over_welcome")
            if isinstance(self.tools.get("transcriber"), TranscriberPool):
                self.tools["transcriber"].take_lid_transcript()  # its detector copy too, or idle-flush judges it alone
            return

        if welcome_playing:
            logger.info(f"Welcome message is playing while spoken: {transcriber_message}")
            # A machine greeting plays out under the welcome audio, so a transcript dropped here is
            # the only voicemail signal the call produces.
            self._trigger_voicemail_check(transcriber_message, meta_info, is_final=True)
            self._retire_dropped_response(meta_info, "welcome_still_playing")
            if isinstance(self.tools.get("transcriber"), TranscriberPool):
                self.tools["transcriber"].take_lid_transcript()  # its detector copy too, or the next turn carries it
            return

        if self._speech_started_before_welcome:
            logger.info(
                f"Discarding transcript from speech that started before welcome finished: {transcriber_message}"
            )
            self._speech_started_before_welcome = False
            self._retire_dropped_response(meta_info, "speech_started_before_welcome_finished")
            if isinstance(self.tools.get("transcriber"), TranscriberPool):
                self.tools["transcriber"].take_lid_transcript()  # its detector copy too, or idle-flush judges it alone
            return

        if self.conversation_history.is_duplicate_user(transcriber_message):
            logger.info(f"Skipping duplicate transcript (same content): {transcriber_message}")
            self._retire_dropped_response(meta_info, "duplicate_user_transcript")
            return

        if not voicemail_checked:
            self._trigger_voicemail_check(transcriber_message, meta_info, is_final=True)

        if self.voicemail_handler.detected:
            logger.info("Voicemail already detected - skipping normal transcriber output processing")
            self._retire_dropped_response(meta_info, "voicemail_detected")
            return

        await self.language_detector.collect_transcript(transcriber_message)

        current_sequence_id = meta_info.get("sequence_id")
        activity = self._inflight_response_activity(exclude_sequence_id=current_sequence_id)
        # A live settle timer counts as overlap — this final merges into the pending regen.
        overlapped = next_task == "llm" and (any(activity.values()) or self.regen_settle_armed())
        if overlapped:
            logger.info(
                "BOLNA_TRACE_TM cleanup_before_user_append seq=%s turn=%s response_uid=%s response_in_pipeline=%s audio_playing=%s pending_marks=%s pending_sequences=%s pending_generation=%s",
                meta_info.get("sequence_id"),
                meta_info.get("turn_id"),
                meta_info.get("response_uid"),
                activity["response_in_pipeline"],
                activity["audio_playing"],
                activity["pending_marks"],
                activity["pending_sequences"],
                activity["pending_generation"],
            )
            original_message = transcriber_message
            transcriber_message = self.conversation_history.pop_and_merge_user(transcriber_message)
            if transcriber_message != original_message:
                logger.info(f"Merged transcript with unheard response: {transcriber_message}")
            if any(activity.values()):
                # A final over agent audio is a barge-in too; its interims were the ignored ones.
                await self.__cleanup_downstream_tasks(caller_onset=self.interruption_manager.get_barge_in_onset())
            # Cleanup invalidated every pending seq id; without this _synthesize drops this turn.
            self.interruption_manager.revalidate_sequence_id(current_sequence_id)
            logger.info(
                "BOLNA_TRACE_TM revalidated_current_seq_after_cleanup seq=%s turn=%s response_uid=%s",
                meta_info.get("sequence_id"),
                meta_info.get("turn_id"),
                meta_info.get("response_uid"),
            )

        self.user_spoke = True
        # asr_turn_id (int-coerced), not meta_info["turn_id"] — that one counts responses, not ASR turns.
        self.conversation_history.append_user(
            transcriber_message, asr_turn_id=asr_id_to_int(meta_info.get("asr_turn_id"))
        )
        if meta_info.get("turn_id") is not None:
            self._pending_user_input = (meta_info.get("turn_id"), transcriber_message, not overlapped)
        logger.info(
            "BOLNA_TRACE_TM append_user seq=%s turn=%s response_uid=%s history_len=%s text=%r",
            meta_info.get("sequence_id"),
            meta_info.get("turn_id"),
            meta_info.get("response_uid"),
            len(self.conversation_history.messages),
            safe_log_text(transcriber_message),
        )

        convert_to_request_log(
            message=transcriber_message, meta_info=meta_info, model=self.transcriber_provider, run_id=self.run_id
        )
        if next_task == "llm":
            meta_info["origin"] = "transcriber"
            if overlapped and (self.regen_settle_armed() or self.regen_settle_can_fire()):
                # More finals likely coming; an armed window always absorbs one, so none strands.
                self.arm_regen_settle(transcriber_message, meta_info)
            else:
                self.kickoff_llm_generation(transcriber_message, meta_info)

        elif next_task == "synthesizer":
            self.synthesizer_tasks.append(
                asyncio.create_task(self._synthesize(create_ws_data_packet(transcriber_message, meta_info)))
            )
        else:
            logger.info(f"Need to separate out output task")

    async def _report_provider_health(self, service, provider, model, ok, latency_ms=None, phase=None, blocking=False):
        """Per-provider health signal for the circuit breaker (shadow). Never affects the call.

        phase distinguishes connection setup ("connect") from per-turn processing ("process", the
        default). Fire-and-forget by default. On the error path pass blocking=True so the write lands
        before the call tears down (a bare create_task would be cancelled by shutdown); the timeout
        keeps a slow Redis from ever delaying teardown.
        """
        if not self.on_provider_health or not provider:
            return
        try:
            coro = self.on_provider_health(service, provider, model, ok, latency_ms, phase)
            if blocking:
                await asyncio.wait_for(coro, timeout=2)
                return
            _cb = asyncio.create_task(coro)
            self._cb_tasks.add(_cb)
            _cb.add_done_callback(self._cb_tasks.discard)
        except Exception:
            pass

    def _active_tool(self, kind):
        """Live pool member for a transcriber/synthesizer (or the tool itself when not pooled)."""
        tool = self.tools.get(kind)
        pool = getattr(tool, f"{kind}s", None)
        if pool is not None and hasattr(tool, "active_label"):
            return pool.get(tool.active_label, tool)
        return tool

    def _component_model(self, kind):
        """The configured model of the transcriber/synthesizer serving the call, the name the breaker knows it by."""
        tool = self.tools.get(kind)
        if isinstance(tool, (TranscriberPool, SynthesizerPool)):
            return configured_model(tool.serving_config)
        return configured_model(self.task_config["tools_config"].get(kind))

    async def _report_component_health(self, service, provider, process_latency_ms, connect_flag):
        """Per-turn ASR/TTS success for the shadow breaker, plus the connection latency once."""
        if not self.on_provider_health or not provider:
            return
        # Must match the model the component errors report, or successes and failures split across members.
        model = self._component_model(service)
        if not getattr(self, connect_flag):
            conn_ms = getattr(self._active_tool(service), "connection_time", None)
            if conn_ms is not None:
                setattr(self, connect_flag, True)
                await self._report_provider_health(service, provider, model, True, conn_ms, phase="connect")
        await self._report_provider_health(service, provider, model, True, process_latency_ms, phase="process")

    async def _report_stream_connect(self):
        """Media-stream (stream_sid) connect latency for the shadow breaker: telephony only, once/call."""
        if not self.on_provider_health or self._cb_stream_reported or not self.stream_sid_ts:
            return
        provider = self.tools["input"].io_provider
        if provider in (None, "default"):
            return
        self._cb_stream_reported = True
        # welcome_message_delay is slept through before the poll; it is agent config, not carrier latency.
        latency_ms = round(self.stream_sid_ts - self.conversation_start_init_ts - (self.welcome_message_delay or 0))
        await self._report_provider_health(
            "telephony_stream", provider, None, True, max(0, latency_ms), phase="connect"
        )

    async def _end_call_on_component_error(self, error, hangup_detail):
        """End the call gracefully when a critical pipeline component fails.

        Handles: CSV error logging, _component_error tracking, and triggering
        __process_end_of_conversation for immediate graceful shutdown.
        """
        if self._component_error is None:
            self._component_error = {
                "cls": type(error),
                "message": str(error),
                "provider": getattr(error, "provider", None),
                "model": getattr(error, "model", None),
            }
            # _component_error is cleared before the output is built; this copy reaches progression_data.
            self.component_error_event = {
                "component": getattr(error, "component", None),
                "provider": getattr(error, "provider", None),
                "model": getattr(error, "model", None),
                "error": str(error),
                "ts_ms": round(time.time() * 1000 - self.conversation_start_init_ts, 2),
            }
            await self._report_provider_health(
                getattr(error, "component", "unknown"),
                getattr(error, "provider", None),
                getattr(error, "model", None),
                False,
                blocking=True,
            )

        # Log to CSV if not already done
        if self.run_id and not self._error_logged:
            if isinstance(error, BolnaComponentError):
                error_msg = format_error_message(error.component, error.provider or error.model or "-", str(error))
                model = error.model or error.provider or "-"
            else:
                error_msg = format_error_message("unknown", "-", str(error))
                model = "-"
            convert_to_request_log(
                error_msg,
                {"request_id": self.task_id, "sequence_id": None},
                model=model,
                component=LogComponent.ERROR,
                direction=LogDirection.ERROR,
                is_cached=False,
                run_id=self.run_id,
            )
            self._error_logged = True

        # Trigger graceful shutdown
        if not self.conversation_ended and not self._end_of_conversation_in_progress:
            self.hangup_detail = hangup_detail
            await self.__process_end_of_conversation()

    async def _log_transcriber_connection_error(self, connection_error):
        provider = self.transcriber_provider or self.task_config["tools_config"]["transcriber"].get(
            "provider", "unknown"
        )
        # Once the caller's audio has ended the transcriber is being torn down, so however its
        # socket closes (e.g. no close frame back from the provider) it is a drop, not a failure.
        is_failure = bool(connection_error) and not self.tools["input"].input_stream_ended
        self.transcriber_error_events.append(
            {
                "event": "error" if is_failure else "drop",
                "error": connection_error,
                "provider": provider,
                "ts_ms": round(time.time() * 1000 - self.conversation_start_init_ts, 2),
            }
        )
        if is_failure:
            await self._end_call_on_component_error(
                TranscriberError(connection_error, provider=provider, model=self._component_model("transcriber")),
                HangupReason.TRANSCRIBER_CONNECTION_ERROR,
            )

    async def _maybe_update_tts_language(self, meta_info):
        """Point a single-connection Sarvam TTS at the language ASR auto-detected; no-op otherwise and on a
        language-locked call."""
        detected = (meta_info or {}).get("detected_language_code")
        if not detected or language_locked(self.task_config["tools_config"]):
            return
        set_language = getattr(self.tools.get("synthesizer"), "set_target_language", None)
        if set_language is None:
            return
        await set_language(detected)

    async def _listen_transcriber(self):
        temp_transcriber_message = ""
        try:
            while True:
                message = await self.transcriber_output_queue.get()
                logger.info(f"Message from the transcriber class {message}")

                if self._should_ignore_transcriber_input():
                    if message["data"] == "transcriber_connection_closed":
                        logger.info(f"Transcriber connection has been closed")
                        await self._log_transcriber_connection_error(
                            (message.get("meta_info") or {}).get("connection_error")
                        )
                        break
                    continue

                if self.stream:
                    self._set_call_details(message)
                    meta_info = message["meta_info"]
                    sequence = await self.process_transcriber_request(meta_info)
                    next_task = self._get_next_step(sequence, "transcriber")
                    interim_transcript_len = 0

                    # Handling of transcriber events
                    if message["data"] == "speech_started":
                        if not self.tools["input"].welcome_message_played() and self.discard_pre_welcome_utterance:
                            self._speech_started_before_welcome = True
                        if self.tools["input"].welcome_message_played():
                            self._speech_started_before_welcome = False
                            logger.info(f"User has started speaking")
                            # self.callee_silent = False

                    # Whenever interim results would be received from Deepgram, this condition would get triggered
                    elif (
                        isinstance(message.get("data"), dict)
                        and message["data"].get("type", "") == "interim_transcript_received"
                    ):
                        self._note_caller_speech()
                        # Before every early exit below: a changed interim is proof the caller is
                        # still talking, so it must refresh liveness even when this turn ignores it.
                        self.interruption_manager.note_user_liveness(message["data"].get("content", ""))
                        if temp_transcriber_message == message["data"].get("content"):
                            logger.info("Received the same transcript as the previous one we have hence continuing")
                            continue

                        temp_transcriber_message = message["data"].get("content")

                        if not self.tools["input"].welcome_message_played():
                            if self.discard_pre_welcome_utterance:
                                self._speech_started_before_welcome = True
                            if self.answer_speech_over_welcome:
                                self._welcome_sentence_ended.clear()
                                self._collecting_welcome_speech = True
                            self._trigger_voicemail_check(message["data"].get("content", ""), meta_info, is_final=False)
                            continue

                        # Post-welcome interim → clear stale flag set by pre-welcome SpeechStarted (welcome-audio bleed).
                        self._speech_started_before_welcome = False

                        interim_transcript_len += spoken_word_count(message["data"].get("content").strip())
                        transcript_content = message["data"].get("content", "")

                        # Re-delivery of an already-processed transcript isn't new speech, even while its reply plays.
                        if (
                            (self.response_in_pipeline or self.regen_settle_armed())
                            and self.conversation_history.is_duplicate_user(transcript_content)
                        ) or (
                            self.tools["input"].is_audio_being_played_to_user()
                            and self.conversation_history.repeats_last_user_turn(transcript_content)
                            and 0
                            <= self.interruption_manager.get_time_since_utterance_end()
                            < REDELIVERED_TRANSCRIPT_WINDOW_MS
                        ):
                            logger.info(
                                "Skipping interruption: Deepgram late delivery of already-processing transcript: %s",
                                transcript_content,
                            )
                            continue

                        # Defer interim barge-ins while a tool call is in flight (same as speech_final path).
                        # The interruptible goodbye is exempt: its tool result is already recorded.
                        if self.function_call_in_flight and self._hangup_interruptible_window is not True:
                            logger.info(f"Tool call in flight; deferring interim barge-in {transcript_content!r}")
                            continue

                        if self.interruption_manager.should_trigger_interruption(
                            word_count=interim_transcript_len,
                            transcript=transcript_content,
                            is_audio_playing=self.tools["input"].is_audio_being_played_to_user()
                            or self.response_in_pipeline,
                            welcome_played=self.tools["input"].welcome_message_played(),
                        ):
                            logger.info(f"Condition for interruption hit")
                            caller_onset = self.interruption_manager.get_barge_in_onset(
                                meta_info.get("user_start_ts_wall")
                            )
                            self.interruption_manager.on_user_speech_started(meta_info.get("user_start_ts_wall"))
                            _t = self.tools.get("transcriber")
                            if hasattr(_t, "transcribers") and hasattr(_t, "active_label"):
                                _t = _t.transcribers.get(_t.active_label, _t)
                            _asr_turn_id = getattr(_t, "current_turn_id", None)
                            self.interruption_manager.on_interruption_triggered(asr_turn_id=_asr_turn_id)
                            # Also record in the interrupted set for was_interrupted annotation
                            self.interruption_manager.record_interrupted_transcriber_turn(_asr_turn_id)
                            self.tools["input"].update_is_audio_being_played(False, AudioPlaybackReason.BARGE_IN)
                            await self.__cleanup_downstream_tasks(caller_onset=caller_onset)
                        # User continuation detection: cancel pending response if user continues within grace period
                        elif (
                            not self.tools["input"].is_audio_being_played_to_user()
                            and self.tools["input"].welcome_message_played()
                        ):
                            self.interruption_manager.on_user_speech_started(meta_info.get("user_start_ts_wall"))
                            has_pending_response = self.interruption_manager.has_pending_responses()
                            time_since_utterance_end = self.interruption_manager.get_time_since_utterance_end()
                            within_grace_period = (
                                time_since_utterance_end != -1
                                and time_since_utterance_end < self.incremental_delay
                                and len(self.history) > 2
                            )

                            if (
                                has_pending_response
                                and within_grace_period
                                and interim_transcript_len > self.number_of_words_for_interruption
                            ):
                                logger.info(
                                    f"User continuation detected ({interim_transcript_len} words within {time_since_utterance_end:.0f}ms), canceling pending response"
                                )
                                # on_agent_interrupted_user MUST come before reset_utterance_end_time
                                # so it can still read the previous turn's utterance_end_time.
                                _t = self.tools.get("transcriber")
                                if hasattr(_t, "transcribers") and hasattr(_t, "active_label"):
                                    _t = _t.transcribers.get(_t.active_label, _t)
                                self.interruption_manager.on_agent_interrupted_user(
                                    asr_turn_id=getattr(_t, "current_turn_id", None)
                                )
                                self.interruption_manager.reset_utterance_end_time()
                                await self.__cleanup_downstream_tasks()
                        elif (
                            (self.tools["input"].is_audio_being_played_to_user() or self.response_in_pipeline)
                            and self.tools["input"].welcome_message_played()
                            and self.number_of_words_for_interruption != 0
                        ):
                            # Not enough words for interruption - ignore (don't set callee_speaking)
                            self.interruption_manager.note_ignored_interim(meta_info.get("user_start_ts_wall"))
                            logger.info(f"Ignoring transcript: {transcript_content.strip()}")
                            continue
                        else:
                            # Normal interim (no audio playing, no continuation) - mark user as speaking
                            self.interruption_manager.on_user_speech_started(meta_info.get("user_start_ts_wall"))

                        self.interruption_manager.update_required_delay(len(self.history))
                        self.interruption_manager.on_interim_transcript_received()
                        if self.live_transcript:
                            self.live_transcript.caller_speaking(transcript_content, self.tools.get("transcriber"))

                        # Trigger background voicemail check on interim transcripts (non-blocking)
                        if self.voicemail_handler.enabled and not self.voicemail_handler.detected:
                            interim_content = message["data"].get("content", "")
                            self._trigger_voicemail_check(interim_content, meta_info, is_final=False)

                        self.llm_response_generated = False

                    elif (
                        isinstance(message.get("data"), dict) and message["data"].get("type", "") == "eager_end_of_turn"
                    ):
                        eager_transcript = message["data"].get("content", "").strip()
                        eot_confidence = message["data"].get("confidence")
                        logger.info(f"EagerEndOfTurn received (confidence={eot_confidence}): {eager_transcript}")

                        transcriber = self.tools.get("transcriber")
                        active_transcriber = (
                            transcriber.transcribers.get(transcriber.active_label, transcriber)
                            if hasattr(transcriber, "transcribers")
                            else transcriber
                        )
                        eager_eot_threshold = getattr(active_transcriber, "eager_eot_threshold", None)

                        if not getattr(active_transcriber, "eager_end_of_turn", False):
                            logger.info("Skipping speculative LLM: eager end of turn is off for this transcriber")
                        elif (
                            eot_confidence is not None and eager_eot_threshold and eot_confidence < eager_eot_threshold
                        ):
                            logger.info(
                                f"Skipping speculative LLM: EagerEOT confidence {eot_confidence} below threshold {eager_eot_threshold}"
                            )
                        elif (
                            eager_transcript
                            and self.tools["input"].welcome_message_played()
                            # Its final joins the speech held over the welcome, so a reply now answers only part.
                            and not self._collecting_welcome_speech
                            and not self.tools["input"].is_audio_being_played_to_user()
                            and not self.response_in_pipeline
                            and not self.regen_settle_armed()
                            # Without the tool's answer it asks for the same tool again; after it, its own tool is refused.
                            and not self.function_call_in_flight
                        ):
                            logger.info(f"Starting speculative LLM task")

                            if self.output_task is None:
                                self.output_task = asyncio.create_task(self.__process_output_loop())

                            meta_info = self.__get_updated_meta_info(meta_info)
                            meta_info["eager_eot"] = True
                            meta_info["eot_confidence"] = eot_confidence
                            meta_info["eager_transcript"] = eager_transcript

                            self.eager_history_snapshot = len(self.history)
                            self.eager_meta_info = meta_info
                            self.eager_tool_allowed = asyncio.get_running_loop().create_future()
                            self.eager_llm_task = asyncio.create_task(
                                self._run_llm_task(create_ws_data_packet(eager_transcript, meta_info))
                            )
                            # Committed user row when EndOfTurn(was_eager) skips _handle_transcriber_output.
                            # meta_info["asr_turn_id"] is stale until EndOfTurn, so read the live id.
                            self.user_spoke = True
                            eager_user_row = {"role": "user", "content": eager_transcript}
                            eager_asr_turn_id = asr_id_to_int(getattr(active_transcriber, "current_turn_id", None))
                            if eager_asr_turn_id is not None:
                                eager_user_row["asr_turn_id"] = eager_asr_turn_id
                            self.history.append(eager_user_row)
                        else:
                            logger.info("Skipping speculative LLM (audio playing, tool in flight or welcome not done)")

                    elif isinstance(message.get("data"), dict) and message["data"].get("type", "") == "turn_resumed":
                        logger.info(f"TurnResumed: Cancelling speculative LLM task")

                        if self.eager_llm_task is not None:
                            self._drop_eager_reply("eager_turn_resumed")

                            snapshot = getattr(self, "eager_history_snapshot", None)
                            if snapshot is not None and len(self.history) > snapshot:
                                removed = self.history[snapshot:]
                                self.history = self.history[:snapshot]
                                logger.info(f"Reverted {len(removed)} speculative history entries")
                            self.eager_history_snapshot = None

                    # Whenever speech_final or UtteranceEnd is received from Deepgram, this condition would get triggered
                    elif isinstance(message.get("data"), dict) and message["data"].get("type", "") == "transcript":
                        logger.info(f"Received transcript, sending for further processing")
                        transcript_content = message["data"].get("content", "")
                        word_count = spoken_word_count(transcript_content.strip())
                        logger.info(
                            "BOLNA_TRACE_TM final_transcript next=%s req=%s word_count=%s audio_playing=%s response_in_pipeline=%s text=%r",
                            next_task,
                            meta_info.get("request_id"),
                            word_count,
                            self.tools["input"].is_audio_being_played_to_user(),
                            self.response_in_pipeline,
                            safe_log_text(transcript_content),
                        )

                        # response_in_pipeline deliberately not counted: with no audio playing yet, a short
                        # speech_final is a split-utterance tail — _handle_transcriber_output merges it.
                        if self.interruption_manager.is_false_interruption(
                            word_count=word_count,
                            transcript=transcript_content,
                            is_audio_playing=self.tools["input"].is_audio_being_played_to_user(),
                            welcome_played=self.tools["input"].welcome_message_played(),
                        ):
                            logger.info(
                                f"Continuing the loop and ignoring the transcript received ({transcript_content}) in speech final as it is false interruption"
                            )
                            self._keep_eager_reply()
                            self.interruption_manager.on_user_speech_ended(update_utterance_time=False)
                            self._speech_started_before_welcome = False
                            self._welcome_sentence_ended.set()
                            continue

                        # Starting a new turn here cancels the in-flight tool call before its result is
                        # recorded, so the LLM re-emits the same tool and the side effect runs twice.
                        # The interruptible goodbye is exempt: its result is already recorded.
                        # So is a turn whose early reply was skipped, once the follow-up can no longer read its words.
                        early_reply_skipped = message["data"].get("was_eager") and self.eager_history_snapshot is None
                        if (
                            self.function_call_in_flight
                            and self._hangup_interruptible_window is not True
                            and not (early_reply_skipped and not self.tool_answer_pending)
                        ):
                            logger.info(f"Tool call in flight; deferring barge-in transcript {transcript_content!r}")
                            if early_reply_skipped:
                                self.user_spoke = True
                                self.conversation_history.append_user(
                                    transcript_content, asr_turn_id=asr_id_to_int(meta_info.get("asr_turn_id"))
                                )
                                self._pending_user_input = (None, transcript_content, True)
                                # A chained request sends only what follows the last reply, which can miss these words.
                                self._invalidate_response_chain()
                            self._keep_eager_reply()
                            self.interruption_manager.on_user_speech_ended(update_utterance_time=False)
                            continue

                        _meta = message.get("meta_info") or {}
                        self.interruption_manager.on_user_speech_ended(
                            stop_offset_ms=_meta.get("user_stop_offset_ms", 0),
                            user_stop_ts_wall=_meta.get("user_stop_ts_wall"),
                            utterance_start_ts_wall=_meta.get("user_energy_start_ts_wall"),
                        )
                        temp_transcriber_message = ""

                        await self._maybe_update_tts_language(meta_info)

                        if self.output_task is None:
                            logger.info(f"Output task was none and hence starting it")
                            self.output_task = asyncio.create_task(self.__process_output_loop())

                        self.interruption_manager.reset_delay_for_speech_final(len(self.history))

                        transcriber_message = message["data"].get("content")
                        was_eager = message["data"].get("was_eager", False)

                        # No process latency: transcribers store first-result latency inconsistently.
                        await self._report_component_health(
                            "transcriber",
                            self.transcriber_provider,
                            None,
                            "_cb_transcriber_connect_reported",
                        )

                        if was_eager and self.eager_llm_task is not None and self.regen_settle_armed():
                            # A regen is owed the merged turn, so drop the eager reply built without it.
                            logger.info("EagerEOT reply dropped: settle window armed — merging final into regen")
                            eager_stub_text = (self.eager_meta_info or {}).get("eager_transcript")
                            self._drop_eager_reply("eager_regen_settle")
                            self.eager_history_snapshot = None
                            # Pop only the stub: a merged turn reads differently and the regen answers it.
                            last_row = self.history[-1] if self.history else None
                            if (
                                last_row
                                and last_row.get("role") == "user"
                                and last_row.get("content") == eager_stub_text
                            ):
                                self.history = self.history[:-1]
                            was_eager = False

                        if was_eager and self.eager_llm_task is not None and not early_reply_skipped:
                            logger.info(f"EndOfTurn follows EagerEndOfTurn - using speculative LLM")
                            # Run side effects that _handle_transcriber_output normally handles,
                            # but skip creating a new LLM task — reuse the already-running eager one.
                            self._trigger_voicemail_check(transcriber_message, meta_info, is_final=True)
                            if not self.voicemail_handler.detected:
                                await self.language_detector.collect_transcript(transcriber_message)
                                convert_to_request_log(
                                    message=transcriber_message,
                                    meta_info=meta_info,
                                    model=self.transcriber_provider,
                                    run_id=self.run_id,
                                )
                                # Cancel any existing llm_task the same way _handle_transcriber_output does
                                if self.llm_task is not None and not self.llm_task.done():
                                    self.llm_task.cancel()
                                    self.llm_task = None
                                    self.interruption_manager.invalidate_pending_responses()
                                # Revalidate the eager task's sequence_id (not a fresh one) —
                                # invalidate_pending_responses from the interruption path can remove it,
                                # and without this call all audio from the eager task would be BLOCKed.
                                self.interruption_manager.revalidate_sequence_id(self.eager_meta_info["sequence_id"])
                                self.response_in_pipeline = True
                                # Mirror the once-per-turn language-switch hook from
                                # _handle_transcriber_output — the eager path skips that method.
                                # eager_meta_info, not the raw message meta: only it carries the
                                # sequence_id the eager reply's audio plays under, and the playback
                                # gate silently refuses to arm on a meta without one.
                                self._spawn_language_switch_decision(transcriber_message, self.eager_meta_info)
                            self._adopt_eager_reply()
                        else:
                            meta_info = self.__get_updated_meta_info(meta_info)
                            await self._handle_transcriber_output(next_task, transcriber_message, meta_info)

                    # Handle speech_ended notification (UtteranceEnd with no new transcript)
                    elif isinstance(message.get("data"), dict) and message["data"].get("type", "") == "speech_ended":
                        logger.info(f"Received speech_ended notification, resetting callee_speaking state")
                        self.interruption_manager.on_user_speech_ended(update_utterance_time=False)
                        self._speech_started_before_welcome = False
                        self._welcome_sentence_ended.set()
                        temp_transcriber_message = ""

                    elif message["data"] == "transcriber_connection_closed":
                        # In a pool, a standby transcriber closing is expected (e.g. Deepgram
                        # inactivity timeout). But if the active transcriber closed, the call
                        # is over (e.g. user hung up via telephony stop event).
                        if isinstance(self.tools.get("transcriber"), TranscriberPool):
                            if self.tools["transcriber"].is_active_transcriber_alive():
                                logger.info(f"TranscriberPool: standby transcriber closed, continuing")
                                continue
                            # The active socket can die mid-call (sarvam drops connections
                            # within seconds — QA calls disconnected 3-9s after a language
                            # switch). Reconnect in place; end the call only when it is
                            # already over (real hangup) or the reconnect fails.
                            if not (self.conversation_ended or self.hangup_triggered) and await self.tools[
                                "transcriber"
                            ].recover_active(
                                (message.get("meta_info") or {}).get("connection_error"), message.get("transcriber")
                            ):
                                continue
                            logger.info(f"TranscriberPool: active transcriber closed, ending call")
                        await self._log_transcriber_connection_error(
                            (message.get("meta_info") or {}).get("connection_error")
                        )
                        break

                else:
                    logger.info(f"Processing http transcription for message {message}")
                    if message["data"] == "transcriber_connection_closed":
                        if isinstance(self.tools.get("transcriber"), TranscriberPool):
                            if self.tools["transcriber"].is_active_transcriber_alive():
                                logger.info(f"TranscriberPool: standby transcriber closed, continuing")
                                continue
                            # The active socket can die mid-call (sarvam drops connections
                            # within seconds — QA calls disconnected 3-9s after a language
                            # switch). Reconnect in place; end the call only when it is
                            # already over (real hangup) or the reconnect fails.
                            if not (self.conversation_ended or self.hangup_triggered) and await self.tools[
                                "transcriber"
                            ].recover_active(
                                (message.get("meta_info") or {}).get("connection_error"), message.get("transcriber")
                            ):
                                continue
                            logger.info(f"TranscriberPool: active transcriber closed, ending call")
                        await self._log_transcriber_connection_error(
                            (message.get("meta_info") or {}).get("connection_error")
                        )
                        break

                    await self.__process_http_transcription(message)

        except websockets.exceptions.ConnectionClosedOK:
            # Normal WebSocket closure (code 1000)
            pass
        except Exception as e:
            provider = self.task_config["tools_config"]["transcriber"].get("provider")
            model = self._component_model("transcriber")
            await self._end_call_on_component_error(
                TranscriberError(str(e), provider=provider, model=model), HangupReason.TRANSCRIBER_ERROR
            )
            raise TranscriberError(str(e), provider=provider, model=model) from e

    def _transcriber_billed_duration(self):
        """The call's ASR usage. Read from the transcriber, not the closing packets: after a hangup the
        listener stops at the first one, which in a pool can be a standby that only got keepalives."""
        transcriber = self.tools.get("transcriber")
        streamed_s = transcriber.billed_audio_s() if transcriber is not None else 0
        return round(self.http_transcriber_duration + streamed_s, 4)

    async def __process_http_transcription(self, message):
        meta_info = self.__get_updated_meta_info(message["meta_info"])

        sequence = message["meta_info"].get("sequence", 0)
        next_task = self._get_next_step(sequence, "transcriber")
        self.http_transcriber_duration += (
            message["meta_info"]["transcriber_duration"] if "transcriber_duration" in message["meta_info"] else 0
        )

        await self._handle_transcriber_output(next_task, message["data"], meta_info)

    #################################################################
    # Synthesizer task
    #################################################################
    def __enqueue_synthesized(self, message):
        """Queue one synthesizer message for output, split into output-sized chunks where the transport takes them."""
        if self.tools["output"].process_in_chunks(self.yield_chunks):
            number_of_chunks = math.ceil(len(message["data"]) / self.output_chunk_size)
            for chunk_idx, chunk in enumerate(
                yield_chunks_from_memory(message["data"], chunk_size=self.output_chunk_size)
            ):
                self.__enqueue_chunk(chunk, chunk_idx, number_of_chunks, message["meta_info"])
        else:
            self.buffered_output_queue.put_nowait(message)

    def __enqueue_chunk(self, chunk, i, number_of_chunks, meta_info):
        meta_info["chunk_id"] = i
        copied_meta_info = copy.deepcopy(meta_info)
        if i == 0 and "is_first_chunk" in meta_info and meta_info["is_first_chunk"]:
            logger.info("Sending first chunk")
            copied_meta_info["is_first_chunk_of_entire_response"] = True

        if i == number_of_chunks - 1 and (
            meta_info["sequence_id"] == -1 or meta_info.get("end_of_synthesizer_stream", False)
        ):
            logger.info(f"Sending first chunk")
            copied_meta_info["is_final_chunk_of_entire_response"] = True
            copied_meta_info.pop("is_first_chunk_of_entire_response", None)

        if copied_meta_info.get("message_category", None) in ("agent_welcome_message", "handoff"):
            # Single-chunk preloaded audio is both the first and final chunk.
            copied_meta_info["is_first_chunk_of_entire_response"] = True
            copied_meta_info["is_final_chunk_of_entire_response"] = True

        self.buffered_output_queue.put_nowait(create_ws_data_packet(chunk, copied_meta_info))
        if self.output_task is None or self.output_task.done():
            self.output_task = asyncio.create_task(self.__process_output_loop())

    def is_sequence_id_in_current_ids(self, sequence_id):
        """Check if sequence_id is valid. Delegates to InterruptionManager."""
        return self.interruption_manager.is_valid_sequence(sequence_id)

    def _collect_flux_lid_events(self) -> list:
        """Collect flux_lid_events from the transcriber or all transcribers in a pool."""
        t = self.tools.get("transcriber")
        if isinstance(t, TranscriberPool):
            events = []
            for transcriber in t.transcribers.values():
                events.extend(getattr(transcriber, "flux_lid_events", []))
            return events
        return list(getattr(t, "flux_lid_events", []))

    def __language_switch_enabled(self) -> bool:
        """Per-call gate for LLM-driven language switching (controlled rollout).

        Single source of truth: tools_config["llm_language_switch"], set per call
        by dashboard-backend from the LANGUAGE_SWITCH/llm_language_switch feature
        flag (user- or org-level grant). Truthy → new flow (unbiased detector +
        Switch LLM); false/absent → legacy flow (switch tool + LID heuristic).
        A language-locked call runs neither flow, whatever the flag says.
        """
        tools_config = self.task_config.get("tools_config", {})
        return bool(tools_config.get("llm_language_switch")) and not language_locked(tools_config)

    def __open_detected_language(self, holder, label=None) -> None:
        """Start connecting the voice of the language the detector hears, so a switch to it finds the voice ready.
        The decision that `holder` runs keeps it open until it releases it.

        Automatic switching only: a caller-requested agent switches on an explicit ask, rarely to the language the
        detector hears, so an early open there would almost always close unused."""
        synth = self.tools.get("synthesizer")
        pool = self.tools.get("transcriber")
        if not isinstance(synth, SynthesizerPool) or not synth.lazy_legs or not isinstance(pool, TranscriberPool):
            return
        if self.language_switcher is None or self.language_switcher.explicit_only:
            return
        if label is None:
            active_short = (self.language or "").split("-")[0].lower()
            _, foreign_langs, _ = self.__buffered_language_evidence(pool, active_short)
            label = next((lang for lang in foreign_langs if lang in pool.labels), None)
        if label is None or label not in pool.labels or label not in synth.labels:
            return
        synth.open(label, holder=holder, reason="detector_signal")

    def __release_detected_languages(self) -> None:
        """Close the voices this decision opened early, unless it switched to one or another decision holds it."""
        synth = self.tools.get("synthesizer")
        if isinstance(synth, SynthesizerPool) and synth.lazy_legs:
            synth.release(asyncio.current_task())

    def __arm_lid_playback_gate(self, sequence_id, decision_task) -> None:
        """Hold this turn's AUDIO (not its generation) until the switch decision resolves.

        Generation starts immediately, so a turn that ends up staying pays nothing: by the time
        the reply is synthesized the decision has usually landed and the gate is already open.
        Only a turn that really switches waits — and its audio is discarded by the truncate
        instead of being played in the old language.
        """
        if sequence_id is None or sequence_id == -1:
            return  # -1 is the always-valid handoff/system sequence; never gate it
        self.lid_playback_gate = {
            "sequence_id": sequence_id,
            "task": decision_task,
            "armed_at": time.monotonic(),
            "language": self.language,
            # Wall-clock backstop. Every other escape depends on state that could in principle
            # stop changing; this one cannot, so the gate can never wedge the output loop.
            # monotonic, not time.time(): a backwards wall-clock step (ntp makestep, VM resume)
            # would suppress the one escape that makes a wedged output loop impossible.
            "deadline": time.monotonic()
            + float(os.getenv("LANGUAGE_SWITCH_MAX_HOLD_S", str(LANGUAGE_SWITCH_MAX_HOLD_S))),
        }

    def __lid_playback_gate_holds(self, sequence_id) -> bool:
        """True only while THIS turn's switch decision is still open.

        Self-defending: every reason to release is checked here, because the output loop's WAIT
        branch has no exit of its own — it holds the dequeued message and re-polls, so anything
        queued behind it (including a goodbye) waits with it.
        """
        gate = self.lid_playback_gate
        if gate is None or self.language_switcher is None:
            return False  # legacy/multilingual-off calls reach the loop but never the gate
        if sequence_id is None or sequence_id == -1 or sequence_id != gate["sequence_id"]:
            return False
        if self.hangup_triggered or self.conversation_ended or self._should_ignore_transcriber_input():
            self.__release_lid_playback_gate(gate, "teardown")
            return False  # never delay a goodbye or a transfer
        if gate["task"].done():
            self.__release_lid_playback_gate(gate, "decided")
            return False
        if time.monotonic() >= gate["deadline"]:
            # Expired: the decide outran the gate, so old-language audio plays after all. This is
            # the outcome that says the deadline is too tight (or the judge too slow) — the whole
            # reason the gate needs telemetry rather than a log line.
            self.__release_lid_playback_gate(gate, "expired")
            return False
        return True

    def __release_lid_playback_gate(self, gate: dict, outcome: str, clear: bool = True) -> None:
        """Open the gate once and record how long it held and why it opened.

        The generation hold this replaced wrote reply_hold records; without an equivalent there is
        no way to tell a gate that worked (outcome=decided, held < deadline) from one that expired
        and leaked the old language, nor to compute the played/dropped ratio.

        clear=False records telemetry but leaves the gate HOLDING: the switch path needs the hold
        to survive until cleanup invalidates the sequence, else a 50ms output-loop poll in that
        window ships the old-language audio the gate existed to stop.
        """
        if clear:
            self.lid_playback_gate = None  # one-shot: open and forget
        if gate.get("recorded"):
            return  # telemetry already written by the clear=False release
        gate["recorded"] = True
        held_ms = round((time.monotonic() - gate["armed_at"]) * 1000, 1)
        logger.info(f"LanguageSwitcher: playback gate opened ({outcome}) after {held_ms}ms")
        self.__record_lid_event(
            {
                "type": "playback_gate",
                "outcome": outcome,
                "held_ms": held_ms,
                "sequence_id": gate["sequence_id"],
                "from_language": gate["language"],
            }
        )

    @staticmethod
    def __recent_detected_turns(pool, limit: int = 4) -> list:
        """(detected_language, longest_segment_s OF THAT LANGUAGE) for the last few Switch-LLM
        firings, oldest first — the cross-turn evidence the judge needs to spot sustained drift.
        Read from the telemetry we already append per firing, so it costs nothing extra."""

        def detected_lang_duration(r):
            # Duration from the detected language's OWN segments only. No fallback to the
            # buffer max: when NO segment carries the detected tag, the detector never heard
            # that language — borrowing another language's duration handed rule 8 fake
            # "real speech" entries (e.g. en(2.5) built entirely from hi-tagged audio).
            detected_short = (r.get("detected_language") or "").split("-")[0].lower()
            segment_durations = [
                float(seg.get("audio_s") or 0.0)
                for seg in r.get("detector_segments") or []
                if (seg.get("lang") or "").split("-")[0].lower() == detected_short
            ]
            return max(segment_durations) if segment_durations else 0.0

        # Filter THEN slice: handoff and legacy records share this list, so slicing first let
        # them displace real turns — right after a switch the tail is all handoff records and the
        # judge got "(none)" exactly when drift evidence matters most.
        turns = [
            (r.get("detected_language"), detected_lang_duration(r), r.get("switched_to"))
            for r in pool.lid_detection_events
            if r.get("flow") == "llm_switch" and r.get("detected_language")
        ]
        return turns[-limit:]

    @staticmethod
    def __detector_corroborates(segments, target) -> bool:
        """True when a SUBSTANTIVE detector segment independently agrees with the judge's target.

        Per-segment on purpose: the buffer's language/prob describe only its final fragment while
        its max-duration describes any segment, so combining those aggregates let a sub-second
        acknowledgment inherit a long utterance's substance. Requiring one segment to carry the
        target tag, a confident prob AND the duration keeps the evidence about one utterance.
        """
        if not target:
            return False
        short_target = target.split("-")[0].lower()
        min_prob = float(os.getenv("LANGUAGE_SWITCH_DETECTOR_MIN_PROB", "0.8"))
        min_segment_s = float(
            os.getenv("LANGUAGE_SWITCH_MIN_SEGMENT_AUDIO_S", str(LANGUAGE_SWITCH_MIN_SEGMENT_AUDIO_S))
        )
        for segment in segments or []:
            lang = (segment.get("lang") or "").split("-")[0].lower()
            if lang != short_target:
                continue
            prob = segment.get("prob")
            if prob is None:  # backend reports no score — no evidence, not low confidence
                continue
            if float(prob) >= min_prob and float(segment.get("audio_s") or 0.0) >= min_segment_s:
                return True
        return False

    @staticmethod
    def __buffered_language_evidence(pool, active_short: str) -> tuple:
        """(saw_tags, foreign_languages, foreign_max_segment_s) for the whole buffer,
        foreign oldest-first, foreign_max_segment_s = longest FOREIGN-tagged segment.

        Unsupported tags count as foreign on purpose — rule 4 lets the judge remap a
        confusable-cluster mis-tag (kn↔te) onto a supported language.

        saw_tags distinguishes "read the buffer, everything is the active language" from "learned
        nothing" — a backend without buffer_segments returns [] (transcriber_pool.py), and an odd
        API could raise. Only the first case may skip a decide; the others must still fire, or
        switching would go permanently inert on that backend. Never raises: the idle watcher's
        outer handler exits its loop on any exception, which would kill stuck-language recovery
        for the rest of the call.
        """
        foreign = []
        saw_tags = False
        foreign_max_s = 0.0
        try:
            for segment in pool.lid_buffer_segments() or []:
                lang = (segment.get("lang") or "").split("-")[0].lower()
                if not lang:
                    continue
                saw_tags = True
                if lang != active_short:
                    if lang not in foreign:
                        foreign.append(lang)
                    # Foreign segments only: the buffer-wide max let a long active turn lend
                    # its duration to a mis-tagged fragment (armed the gate for a sure "stay").
                    foreign_max_s = max(foreign_max_s, float(segment.get("audio_s") or 0.0))
        except (AttributeError, TypeError) as e:
            logger.warning(f"LanguageSwitcher: could not read detector segments ({e}) — will not skip the decide")
            return False, [], 0.0
        return saw_tags, foreign, foreign_max_s

    def __spoken_over_welcome(self, pool) -> bool:
        """Whether any buffered speech (so the oldest) began before the welcome ended; never raises, or the watcher exits."""
        try:
            input_handler = self.tools["input"]
            if not input_handler.welcome_message_played():
                return True
            oldest = pool.lid_buffer_segments()[0]
            # By start (arrival minus audio), not arrival: the detector can deliver after the welcome ends.
            return (oldest["ts"] - oldest["audio_s"]) * 1000 < input_handler.welcome_message_played_ts
        except (AttributeError, IndexError, KeyError, TypeError):
            return False  # no welcome timestamp or segment timing: judge it as before

    def __switch_decide_timeout_s(self) -> float:
        """Switch-LLM decide ceiling (the asyncio.wait_for around decide())."""
        return float(os.getenv("LANGUAGE_SWITCH_DECIDE_TIMEOUT_S", str(LANGUAGE_SWITCH_DECIDE_TIMEOUT_S)))

    def __switch_settle_ms(self) -> int:
        """Detector-tail settle before draining its buffer. Shared with the hold budget."""
        return int(os.getenv("LANGUAGE_SWITCH_SETTLE_MS", str(LANGUAGE_SWITCH_SETTLE_MS)))

    @staticmethod
    def __detector_still_settling(pool, settle_s: float) -> bool:
        """Whether the detector may still add this turn's speech: nothing buffered yet, a segment inside the
        settle window, or an utterance it has not closed. Without the last, an old segment made the decision
        skip the wait and judge the previous turn's words (Soniox closes an utterance after the main final)."""
        detector_idle_s = pool.lid_buffer_age()
        return detector_idle_s is None or detector_idle_s < settle_s or pool.lid_utterance_pending()

    def __switch_audio_gap_s(self) -> float:
        """Silence after cutting audible old-language audio. tools_config first (the gap
        depends on the carrier's clear semantics, so it is per-agent tunable), env fallback —
        same precedence as language_switch_lid_provider."""
        configured = self.task_config.get("tools_config", {}).get("language_switch_audio_gap_s")
        if configured is not None:
            return float(configured)
        return float(os.getenv("LANGUAGE_SWITCH_AUDIO_GAP_S", str(LANGUAGE_SWITCH_AUDIO_GAP_S)))

    def _spawn_language_switch_decision(self, transcriber_message: str, meta_info: dict) -> asyncio.Task | None:
        """Fire the once-per-turn language-switch decision as a background task.

        Single home for the hook so the turn-boundary and eager call sites can't
        drift: snapshots meta_info once (it doubles as the idle-flush follow-up
        template) and spawns the decision. No-op when switching isn't gated on.
        """
        if self.language_switcher is None:
            return None
        snapshot = dict(meta_info)
        self._last_turn_meta_info = snapshot
        decision_task = asyncio.create_task(
            self.handle_language_switch(transcriber_message, snapshot, spawn_language=self.language)
        )
        # Arm here, not at the call sites: the eager (Flux) path spawns the decision too, and
        # arming only at the turn boundary left every eager turn playing the old-language reply.
        if self.__detector_language_mismatch():
            self.__arm_lid_playback_gate(snapshot.get("sequence_id"), decision_task)
            self.__open_detected_language(decision_task)
        return decision_task

    def __detector_language_mismatch(self) -> bool:
        """True when the unbiased detector tagged the buffered turn as a language other
        than the active one and both pools support it — a switch decision is likely to
        land, so the main reply should wait for it."""
        pool = self.tools.get("transcriber")
        if not isinstance(pool, TranscriberPool):
            return False
        active_short = (self.language or "").split("-")[0].lower()
        # Read the WHOLE buffer, exactly as the idle watcher does. Reading only the newest tag
        # made a foreign turn whose tail fragment is mis-tagged as the active language look like
        # no mismatch at all, so its audio was never gated and got truncated mid-sentence.
        saw_tags, foreign_langs, foreign_max_s = self.__buffered_language_evidence(pool, active_short)
        detected = next((lang for lang in foreign_langs if lang in pool.labels), None)
        if detected is None:
            return False
        # Substance measured on the FOREIGN segments themselves, like __detector_corroborates.
        min_segment_s = float(
            os.getenv("LANGUAGE_SWITCH_MIN_SEGMENT_AUDIO_S", str(LANGUAGE_SWITCH_MIN_SEGMENT_AUDIO_S))
        )
        if foreign_max_s < min_segment_s:
            return False
        synth = self.tools.get("synthesizer")
        return not isinstance(synth, SynthesizerPool) or detected in synth.labels

    def __snapshot_lid_events(self) -> list:
        """lid_detection_events for task_output, with detector_health flushed FIRST.

        The pool's cleanup() also records health, but cleanup is only awaited at the
        tasks_to_cancel gather — after this snapshot — so a record written there never
        reached the DB (log-only). Recording here, idempotently, closes that gap.
        """
        pool = self.tools.get("transcriber")
        if pool is None:
            # A text chat has no detector pool; its records live on the task manager.
            self.__record_chat_lid_usage()
            return list(self._chat_lid_events)
        record = getattr(pool, "_record_detector_health", None)
        if callable(record):
            try:
                record()
            except Exception as e:
                logger.warning(f"detector_health record failed: {e}")
        self.__record_lid_usage(pool)
        return list(getattr(pool, "lid_detection_events", []))

    def __record_lid_usage(self, pool) -> None:
        """Per-call spend records in lid_detection_events: judge tokens per model + detector audio seconds."""
        events = getattr(pool, "lid_detection_events", None)
        if events is None or any(e.get("type") == "lid_usage" for e in events):
            return
        switcher = self.language_switcher
        detector_seconds = pool.lid_audio_seconds()
        if switcher is None and not detector_seconds:
            return
        record = {"type": "lid_usage", "ts": time.time(), "detector_audio_seconds": detector_seconds}
        if switcher is None:
            events.append(record)
            return
        # Detector seconds go on the first record only, so a two-model call doesn't count them twice.
        for i, judge in enumerate(lid_usage_judge_fields(switcher)):
            events.append({**record, **judge, "detector_audio_seconds": detector_seconds if i == 0 else 0.0})

    def __record_chat_lid_usage(self) -> None:
        """Per-chat spend records for the chat judge, the shape __record_lid_usage writes for a call."""
        switcher = self.chat_language_switcher
        events = self._chat_lid_events
        if switcher is None or not events or any(e.get("type") == "lid_usage" for e in events):
            return
        record = {"type": "lid_usage", "ts": time.time(), "detector_audio_seconds": 0.0}
        events.extend({**record, **judge} for judge in lid_usage_judge_fields(switcher))

    def __record_lid_event(self, record: dict) -> None:
        """Append a metrics record to the pool's lid_detection_events (persisted to
        lid_shadow_events JSONB) so new switch behaviors are measurable, not log-only."""
        pool = self.tools.get("transcriber")
        if isinstance(pool, TranscriberPool):
            record["ts"] = time.time()
            pool.lid_detection_events.append(record)

    async def handle_language_switch(
        self,
        active_transcript: str = "",
        meta_info: dict | None = None,
        spawn_language: str | None = None,
    ) -> None:
        """Decide + apply a language switch from BOTH transcripts of the current turn.

        Fired once per conversational turn (from _handle_transcriber_output or the eager
        Flux path), or by the idle-flush watcher with no arguments when the locked ASR
        couldn't decode the caller's speech and no main turn fired. Feeds the Switch LLM
        both the unbiased detector transcript (drained from the pool buffer) and the live
        language-locked transcript (active_transcript). The model returns a per-language
        confidence distribution + a target; we switch if the target is supported by BOTH
        pools, ≠ the current language, and clears LANGUAGE_SWITCH_MIN_CONFIDENCE.

        On a switch, the locked-pool transcript of this turn is garbled (wrong-language
        ASR) or absent, so after switching we put the unbiased detector transcript into
        conversation history (replacing the garbled turn, or appending it in the
        idle-flush case) and spawn a follow-up response — the agent then answers what
        the caller actually said, in the new language.

        Decisions are serialized via language_switch_lock — background-only, the
        caller-facing ASR→LLM→TTS pipeline never waits on it; worst case a second
        decision queues ~2s behind the first.
        """
        spec = None
        try:
            try:
                async with self.language_switch_lock:
                    followup = await self.__run_language_switch(active_transcript, meta_info, spawn_language)
            finally:
                # Claim our own spec task while the lock is still effectively ours (no await
                spec = self._spec_followup_task
                self._spec_followup_task = None
                self.__release_detected_languages()
            # Generate outside the lock (streamed, multi-second). A later confirmed switch
            if followup is not None:
                await self.__generate_switch_followup(*followup)
        except Exception as e:
            logger.error(f"LanguageSwitcher: handler error: {e}\n{traceback.format_exc()}")
        finally:
            # Discard any unconsumed speculative generation — covers every exit path
            # (stay decisions, gate rejections, timeouts, exceptions) without littering
            # the run with per-return cancels.
            if spec is not None:
                if not spec.done():
                    spec.cancel()
                    logger.info("LanguageSwitcher: speculative follow-up discarded")
                elif not spec.cancelled() and spec.exception() is None:
                    discarded_text, discarded_capture = spec.result()
                    self.__log_discarded_speculation(discarded_text, discarded_capture)

    async def __lid_idle_watcher(self):
        """Recover the stuck-language deadlock.

        The switch decision normally fires at the main transcriber's turn boundary —
        but a language-locked ASR yields NO turn for speech it can't decode, so the
        decision would never run and the agent stays stuck. The unbiased detector still
        hears that speech: if its buffer has content that has gone idle (caller finished
        speaking) and no main turn drained it within the threshold, run the decision on
        the buffered transcript.
        """
        idle_flush_s = float(os.getenv("LANGUAGE_SWITCH_IDLE_FLUSH_S", "2.0"))
        # When saaras has already tagged the buffered speech as a DIFFERENT language
        # than the active one, the long accumulate window is pointless caution — the
        # mismatch itself is the signal. Use a shorter threshold (still above typical
        # 0.3-0.8s inter-segment gaps so we don't fire mid-utterance).
        mismatch_idle_flush_s = float(os.getenv("LANGUAGE_SWITCH_MISMATCH_IDLE_FLUSH_S", "1.2"))
        try:
            skip_logged = False  # one skip line per buffer generation, not one per 2s re-poll
            while not self.conversation_ended:
                # No switches once hangup / end-call / transfer is underway — a switch here
                # truncates the goodbye and deadlocks teardown. Just as important: on these states
                # __run_language_switch abandons the decision PRE-drain (the _should_ignore check
                # below its entry), leaving the aged detector buffer intact and >= threshold. Without
                # this guard the fire branch below would re-invoke the decision every iteration with
                # no awaiting yield — a synchronous spin that pegs and blocks the pod's event loop,
                # starving co-tenant calls of media/TTS (Jul 2026 transcript-missing incident).
                if self._should_ignore_transcriber_input():
                    await asyncio.sleep(0.5)
                    continue
                pool = self.tools.get("transcriber")
                if not isinstance(pool, TranscriberPool):
                    await asyncio.sleep(0.5)
                    continue
                age = pool.lid_buffer_age()
                if age is None:
                    skip_logged = False  # buffer drained — the next skip is news again
                    # Nothing buffered — sleep until speech actually arrives (event set
                    # on each detector segment) instead of polling. The timeout keeps
                    # the conversation_ended check alive and covers backends without
                    # the event (feature is inert on those anyway).
                    buffer_event = pool.lid_buffer_event()
                    if buffer_event is None:
                        await asyncio.sleep(0.5)
                        continue
                    try:
                        await asyncio.wait_for(buffer_event.wait(), timeout=2.0)
                    except asyncio.TimeoutError:
                        pass
                    continue
                buffered_lang = pool.lid_buffer_language()
                active_short = (self.language or "").split("-")[0].lower()
                # Any foreign-tagged segment counts, not just the newest: a turn that opened in
                # another language and ended on an active-language word is still evidence, and
                # reading only the latest tag made it wait out the slower same-language window.
                saw_tags, foreign_langs, foreign_max_s = self.__buffered_language_evidence(pool, active_short)
                mismatch = bool(foreign_langs)
                threshold = mismatch_idle_flush_s if mismatch else idle_flush_s
                # An all-active-language buffer can only produce "stay", so firing would spend
                # ~1.5-2s of decide (and the lock it holds) on a foregone conclusion. Skipping
                # deliberately does NOT drain: if the main ASR later delivers this turn, the
                # turn-boundary decide still sees the full transcript.
                nothing_to_decide = saw_tags and not mismatch
                # Mid-utterance suppression: interims flowing means the main turn is coming and
                # will drain this buffer — firing now slices the utterance across two decides.
                # Stale-flag escape: the flag claims speech but the detector (same audio) has
                # produced nothing for the whole cap — the flag is stale, fire anyway.
                caller_speaking = bool(getattr(self.interruption_manager, "callee_speaking", False))
                if caller_speaking and age < LANGUAGE_SWITCH_SPEAKING_STALE_CAP_S:
                    await asyncio.sleep(0.1)
                    continue
                if age >= threshold and not nothing_to_decide:
                    if self.__spoken_over_welcome(pool):
                        # Judged alone, a "Hello" could switch; a kept turn landing after this decides without it.
                        dropped, _ = pool.take_lid_transcript()
                        logger.info(
                            "LanguageSwitcher: idle-flush dropped detector speech from over the welcome (%r)",
                            safe_log_text(dropped, 60),
                        )
                    else:
                        logger.info(
                            f"LanguageSwitcher: idle-flush — detector speech idle {age:.1f}s with no main turn "
                            f"(buffered_lang={buffered_lang!r}, active={self.language!r}, threshold={threshold}s, "
                            f"caller_speaking={caller_speaking}); running switch decision"
                        )
                        await self.handle_language_switch(spawn_language=self.language)
                    # Spin-guard: a healthy decision drains the buffer (age → None) and the loop
                    # parks on the buffer event next iteration. If it returned WITHOUT draining
                    # (e.g. an ignore-input flag flipped after the loop-top guard), the buffer stays
                    # >= threshold and we would re-fire immediately with no yield. Force one so the
                    # loop can never busy-spin the event loop, whatever the return path.
                    if pool.lid_buffer_age() is not None:
                        await asyncio.sleep(0.1)
                    continue
                # Not firing — either not idle long enough, or nothing a decide could change.
                # Either way: wait for new speech and re-evaluate. The clear-then-wait (not a plain
                # sleep) is what makes switch_language's poke receivable: with speech buffered the
                # event is already set, so an unclear-ed wait returns instantly and spins. That poke
                # is how a switch gets this schedule recomputed for the new language's threshold
                # instead of sleeping out the old one.
                if nothing_to_decide and age >= threshold:
                    if not skip_logged:
                        # Once per buffer generation — this branch re-wakes every 2s otherwise.
                        logger.info(
                            f"LanguageSwitcher: idle-flush skipped — buffer is all active language "
                            f"('{active_short}', idle {age:.1f}s); no decide can change it"
                        )
                        skip_logged = True
                    remaining = 2.0  # nothing pending; just wait for the next segment
                else:
                    remaining = max(threshold - age, 0.05)
                buffer_event = pool.lid_buffer_event()
                if buffer_event is None:
                    await asyncio.sleep(remaining)
                    continue
                buffer_event.clear()
                try:
                    await asyncio.wait_for(buffer_event.wait(), timeout=remaining)
                    skip_logged = False  # event fired: new segment or a switch poke — re-evaluate loudly
                except asyncio.TimeoutError:
                    pass
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"LanguageSwitcher: idle watcher error: {e}\n{traceback.format_exc()}")

    async def __run_language_switch(
        self,
        active_transcript: str,
        meta_info: dict | None,
        spawn_language: str | None = None,
    ) -> tuple | None:
        if not self.language_switcher:
            return
        # Abandon if the call is ending/transferring: a switch here truncates the goodbye
        if self.conversation_ended or self._should_ignore_transcriber_input():
            logger.info("LanguageSwitcher: hangup/transfer/teardown in progress — abandoning switch (pre-decide)")
            return None
        pool = self.tools.get("transcriber")
        if not isinstance(pool, TranscriberPool):
            return
        labels = pool.labels
        if len(labels) < 2:
            return

        # Stale-decision guard: the language changed while this decision waited on the lock,
        # so its LIVE transcript is mislabeled (it came from the PRE-switch recognizer) — that
        # mislabeling caused the mr→hi→mr ping-pong in QA 1a16da82. Drop the DECISION only.
        # The detector buffer is kept: the tap runs language-code=unknown, so its speech means
        # the same before and after a switch, and draining it here deleted a caller's explicit
        # "Can you speak in English?" mid-switch, costing a repeat + ~28s (QA 971254c0).
        if spawn_language is not None and spawn_language != self.language:
            retained = pool.lid_buffer_age()
            logger.info(
                f"LanguageSwitcher: language changed since capture ('{spawn_language}' → '{self.language}') — "
                f"dropping stale decision (detector buffer retained, age={retained})"
            )
            return None

        # The unbiased detector is a separate socket with its own latency, so at this
        # (main transcriber's) turn boundary its buffer may still be missing the tail of
        # this turn. Let it settle briefly so we drain a complete turn rather than a
        # partial one. This runs in a background task while the main LLM already answers,
        # so the delay never blocks the caller-facing pipeline. Skipped on the idle-flush
        # path (no active_transcript): the buffer is already ≥ the idle threshold old, so
        # settling would only extend the lock hold for nothing.
        # Also skipped when the detector has ALREADY been quiet longer than the settle window
        # and holds no unfinished utterance: nothing is in flight, so waiting cannot add a segment —
        # it only holds the lock and delays the flip.
        settle_ms = self.__switch_settle_ms()
        if settle_ms > 0 and active_transcript:
            if self.__detector_still_settling(pool, settle_ms / 1000):
                await asyncio.sleep(settle_ms / 1000)
                # Call cleanup can run during the settle and clear conversation_history, which is read below.
                if (
                    self.conversation_ended
                    or self.conversation_history is None
                    or self._should_ignore_transcriber_input()
                ):
                    logger.info(
                        "LanguageSwitcher: hangup/transfer/teardown in progress — abandoning switch (post-settle)"
                    )
                    return None

        buffered_max_segment_s = pool.lid_buffer_max_segment_seconds()
        # Peek confidence + segments before take_lid_transcript() drains the buffer.
        detector_lang_confidence = pool.lid_buffer_language_confidence()
        detector_segments = pool.lid_buffer_segments()
        detector_transcript, detected_lang = pool.take_lid_transcript()
        detector_fallback = None
        if not detector_transcript:
            # Explicit-only mode switches only on the turn that names a language, and the detector
            # sometimes sends nothing for a one-word answer ("Tamil.") the main ASR did hear. Judge
            # that text instead of dropping the one turn that could switch. Keypad turns are not speech.
            main_text = (active_transcript or "").strip()
            if self.language_switcher.explicit_only and main_text and not main_text.startswith(DTMF_MESSAGE_PREFIX):
                detector_transcript = main_text
                detector_fallback = "main_asr"
                logger.info(
                    "LanguageSwitcher: detector buffer empty — explicit-only mode, judging the main ASR "
                    "transcript instead (%r)",
                    safe_log_text(detector_transcript, 60),
                )
            else:
                logger.info(
                    f"LanguageSwitcher: detector buffer empty — no decision "
                    f"(path={'turn_boundary' if active_transcript else 'idle_flush'}, active={self.language!r})"
                )
                return
        # One selection, used by BOTH the speculative copy and the real history append —
        idle_flush_user_text = trailing_utterance_text(detector_segments) or detector_transcript
        # Pre-decide snapshot: a turn landing meanwhile would be duplicated below.
        history_signature_at_decide = self.conversation_history.user_turn_signature()
        active = self.language

        # Foreign-segment max, not the buffer-lifetime max: the idle-flush skip leaves the buffer
        # undrained, so a stale long ACTIVE-language segment could otherwise carry a short
        # mis-tagged fragment past the substance gate below.
        active_short = (active or "").split("-")[0].lower()
        foreign_max_segment_s = max(
            (
                float(s.get("audio_s") or 0.0)
                for s in detector_segments
                if (s.get("lang") or "").split("-")[0].lower() not in ("", active_short)
            ),
            default=0.0,
        )
        min_segment_s = float(
            os.getenv("LANGUAGE_SWITCH_MIN_SEGMENT_AUDIO_S", str(LANGUAGE_SWITCH_MIN_SEGMENT_AUDIO_S))
        )
        # Late arm: the spawn-time arm reads the buffer at one instant, and an idle-flush decide's
        # drain (or a segment landing just after) leaves it empty there — the reply then plays in
        # the old language while this decide runs. Arm here from the drained evidence instead.
        stale_gate = self.lid_playback_gate
        if stale_gate is not None and stale_gate["task"].done():
            # Its audio finished before the decide did, so no chunk ever polled it open —
            # left in place it would block this arm forever (only chunk polls release).
            self.__release_lid_playback_gate(stale_gate, "decided")
        if (
            self.lid_playback_gate is None
            and detected_lang
            and detected_lang != active
            and detected_lang in labels
            and foreign_max_segment_s >= min_segment_s
        ):
            late_synth = self.tools.get("synthesizer")
            if not isinstance(late_synth, SynthesizerPool) or detected_lang in late_synth.labels:
                self.__arm_lid_playback_gate((meta_info or {}).get("sequence_id"), asyncio.current_task())
        # Separate from the arm: it also covers a gate armed at spawn for another language, and idle-flush decides.
        if detected_lang and detected_lang != active and foreign_max_segment_s >= min_segment_s:
            self.__open_detected_language(asyncio.current_task(), detected_lang)

        # Speculative follow-up: generate the reply on the main LLM in parallel with the
        spec_task = None
        spec_target = None
        # Speculation runs generate() concurrently with any in-flight main generation
        # on the SAME agent instance. Only simple_llm_agent is reentrant-safe (per-call
        # local state); graph/custom agents mutate shared routing state
        # (current_node_id, node_history) and would corrupt under concurrency.
        spec_agent_type = self.task_config["tools_config"]["llm_agent"].get("agent_type", "simple_llm_agent")
        if (
            spec_agent_type == "simple_llm_agent"
            and not self.language_switcher.explicit_only
            and detected_lang
            and detected_lang != active
            and detected_lang in labels
            and detected_lang in self.multilingual_prompts
        ):
            spec_synth = self.tools.get("synthesizer")
            if not isinstance(spec_synth, SynthesizerPool) or detected_lang in spec_synth.labels:
                spec_target = detected_lang
                spec_task = asyncio.create_task(
                    self.__speculative_followup_text(
                        spec_target, detector_transcript, active_transcript, idle_flush_user_text
                    )
                )
                self._spec_followup_task = spec_task
                logger.info(f"LanguageSwitcher: speculative follow-up started for '{spec_target}'")

        # Telemetry: record EVERY Switch-LLM firing (switch, stay, or gated) into the
        # pool's lid_detection_events list — surfaced in task_output and persisted by the
        # backend into lid_shadow_events.lid_detection_events (JSONB). That column is
        # empty in the LLM-driven flow, so we reuse it (no schema change); a
        # "flow":"llm_switch" discriminator keeps these records distinct from the legacy
        # heuristic shape for aggregation. Captures fired-time, decide latency, BOTH ASR
        # transcripts (unbiased detector + locked main), the decision, the outcome, and
        # the context note + timestamp handed to the main LLM.
        decide_started_at = time.time()
        decision = None

        def emit_lid_decision(outcome, switched_to=None, context_note=None, inflight_activity=None, detail=None):
            # pool is a confirmed TranscriberPool here (guarded at function entry).
            # Snapshot the in-flight response now unless the caller passed a pre-truncation
            activity = inflight_activity if inflight_activity is not None else self._inflight_response_activity()
            pool.lid_detection_events.append(
                build_lid_decision_record(
                    outcome=outcome,
                    fired_at=decide_started_at,
                    now=time.time(),
                    active_transcript=active_transcript,
                    active=active,
                    detector_transcript=detector_transcript,
                    detector_lang_tag=detected_lang,
                    detector_lang_confidence=detector_lang_confidence,
                    detector_segments=detector_segments,
                    decision=decision,
                    buffered_max_segment_s=buffered_max_segment_s,
                    speculation_started=spec_task is not None,
                    switched_to=switched_to,
                    context_note=context_note,
                    inflight_activity=activity,
                    detector_fallback=detector_fallback,
                )
            )
            # Say what the call actually did, so "the judge said switch" isn't read as "switched".
            target = (decision or {}).get("target_language")
            line = None
            if outcome == "switched":
                voice = getattr(self.tools.get("synthesizer"), "active_label", None)
                line = (
                    f"switched {active} → {switched_to} (transcriber {getattr(pool, 'active_label', None)}, "
                    f"voice {voice}, prompt {self.language})"
                )
            elif target and outcome != "stay":
                line = f"not switched to {target}: {outcome}" + (f" ({detail})" if detail else "")
            if line:
                convert_to_request_log(
                    message=line,
                    meta_info=meta_info or {},
                    model=None,
                    component=LogComponent.LLM_LANGUAGE_SWITCH,
                    direction=LogDirection.RESPONSE,
                    run_id=self.run_id,
                )

        # Timeout strictly around the LLM call (NOT the switch itself — cancelling
        # mid-switch could leave the pools half-switched). The litellm default is
        # minutes; a hung decide would hold language_switch_lock that entire time,
        # silently killing switching for the rest of the call. Timeout = no decision
        # = stay (fail-safe), and wait_for cancels the underlying request.
        decide_timeout_s = self.__switch_decide_timeout_s()
        try:
            decision = await asyncio.wait_for(
                self.language_switcher.decide(
                    detector_transcript,
                    active_transcript,
                    active,
                    recent_turns=None if self.language_switcher.explicit_only else self.__recent_detected_turns(pool),
                    last_agent_turn=self.conversation_history.last_assistant_content(),
                ),
                timeout=decide_timeout_s,
            )
        except asyncio.TimeoutError:
            logger.warning(
                f"LanguageSwitcher: decide() timed out after {decide_timeout_s}s — skipping decision, lock released"
            )
            emit_lid_decision("timeout")
            return None
        if not decision:
            emit_lid_decision("no_decision")
            return
        # decide() can take seconds; a hangup/transfer may have started meanwhile — re-check
        if self.conversation_ended or self.conversation_history is None or self._should_ignore_transcriber_input():
            logger.info("LanguageSwitcher: hangup/transfer/teardown in progress — abandoning switch (post-decide)")
            emit_lid_decision("gated:hangup")
            return None
        target = decision.get("target_language")
        reasoning = (decision.get("reasoning") or "").strip()
        languages = decision.get("languages") or []

        # Re-read the live language: a prior turn's decision may have switched during
        # this (~1-2s) LLM call, so compare against the current language, not the snapshot.
        current = self.language
        if not target or target == current:
            logger.info(
                f"LanguageSwitcher: stay on '{current}' (detected_lang={detected_lang}, langs={languages}, reason={reasoning})"
            )
            emit_lid_decision("stay")
            return
        if target not in labels:
            logger.info(
                f"LanguageSwitcher: target '{target}' not supported by agent {labels} — logged, no switch "
                f"(detector={detector_transcript[:60]!r})"
            )
            emit_lid_decision("gated:unsupported")
            return
        # The synthesizer pool must also have this language — otherwise switch_language
        # would flip the transcriber and then fail on the voice, leaving the agent
        # half-switched (new-language ears, old-language mouth).
        synth_pool = self.tools.get("synthesizer")
        if isinstance(synth_pool, SynthesizerPool) and target not in synth_pool.labels:
            logger.info(
                f"LanguageSwitcher: target '{target}' has no synthesizer voice configured "
                f"(synth labels={synth_pool.labels}) — no switch"
            )
            emit_lid_decision("gated:no_synth")
            return

        # Confidence gate (fail-closed): missing/low confidence → stay. 0.7 threshold — below
        # that the judge's own uncertainty is the signal, and a wrong switch is audible.
        min_conf = float(os.getenv("LANGUAGE_SWITCH_MIN_CONFIDENCE", "0.7"))

        def as_float(value):
            # LLM JSON can drift (e.g. "0.78" as a string); unparseable → None,
            # which the gate below treats as below-threshold (fail-closed) instead
            # of crashing the decision on a TypeError.
            try:
                return float(value)
            except (TypeError, ValueError):
                return None

        target_conf = as_float(decision.get("target_confidence"))
        if target_conf is None:
            short_target = (target or "").split("-")[0].lower()
            target_conf = as_float(
                next(
                    (
                        lang.get("confidence")
                        for lang in languages
                        if isinstance(lang, dict)
                        and str(lang.get("language") or "").split("-")[0].lower() == short_target
                    ),
                    None,
                )
            )
        # Explicit-only mode: a switch is authorized iff the judge returned a consistent
        # explicit verdict (request_status="switch" AND explicit_request) — the ambient
        # detection gates below grade evidence the explicit contract does not produce.
        if self.language_switcher.explicit_only:
            if decision.get("request_status") != "switch" or not decision.get("explicit_request"):
                logger.info(
                    f"LanguageSwitcher: explicit-only mode — target '{target}' without an explicit verdict "
                    f"(status={decision.get('request_status')}, explicit={decision.get('explicit_request')}) — no switch"
                )
                emit_lid_decision("gated:not_explicit")
                return
            logger.info(
                f"LanguageSwitcher: explicit-only mode — switch to '{target}' authorized "
                f"(status=switch, source={decision.get('request_source')}, conf={target_conf})"
            )
        else:
            # Corroboration: when the detector independently agrees on the target, accept a lower LLM
            # self-report. Both signals are noisy alone (the LLM's float is self-assessed; the detector
            # tag can be wrong) but they fail independently, so agreement is real evidence.
            # Only ever LOWERS the bar, never raises it.
            #
            # Read the evidence from a SUBSTANTIVE segment tagged as the target, not from the buffer's
            # last-segment aggregates: those describe different segments of the turn (buffer_language /
            # its prob come from the FINAL fragment, buffer_max_segment_seconds is a max over ALL of
            # them), so a one-token "okay" could lend its 1.0 token-share purity to a whole Hindi turn.
            corroborated = self.__detector_corroborates(detector_segments, target)
            effective_min_conf = min_conf
            if corroborated:
                effective_min_conf = float(os.getenv("LANGUAGE_SWITCH_CORROBORATED_MIN_CONFIDENCE", "0.55"))
            if target_conf is None or target_conf < effective_min_conf:
                logger.info(
                    f"LanguageSwitcher: target '{target}' confidence {target_conf} below {effective_min_conf} "
                    f"(corroborated={corroborated}, detector_prob={detector_lang_confidence}) (or missing) — "
                    f"no switch (reason={reasoning})"
                )
                emit_lid_decision("gated:low_confidence", detail=f"confidence {target_conf} < {effective_min_conf}")
                return

            # Substance gate: acknowledgment-length audio mis-tags languages. Short turns need at
            # least one substantive segment — an explicit by-name request is legitimately short and
            # bypasses instead. Its bar defaults to min_conf, never above it: a stricter explicit
            # bar would reject the caller-asked case while admitting the incidental one.
            explicit_min_conf = float(os.getenv("LANGUAGE_SWITCH_EXPLICIT_MIN_CONFIDENCE", str(min_conf)))
            explicit_bypass = bool(decision.get("explicit_request")) and (target_conf or 0.0) >= explicit_min_conf
            if not explicit_bypass and foreign_max_segment_s < min_segment_s:
                logger.info(
                    f"LanguageSwitcher: target '{target}' but longest foreign segment "
                    f"{foreign_max_segment_s:.2f}s < {min_segment_s}s (buffer max {buffered_max_segment_s:.2f}s) "
                    f"and no confident explicit request "
                    f"(explicit={decision.get('explicit_request')}, conf={target_conf}) — "
                    f"no switch (short audio is unreliable LID evidence; reason={reasoning})"
                )
                emit_lid_decision("gated:short_audio")
                return

            # Rule-3a backstop: the judge still reads "This B1" as English.
            if not explicit_bypass and is_alphanumeric_readout(detector_transcript):
                logger.info(
                    f"LanguageSwitcher: target '{target}' vetoed — rule-3a alphanumeric readout "
                    f"({detector_transcript[:60]!r}); no switch (reason={reasoning})"
                )
                emit_lid_decision("gated:alphanumeric_readout")
                return

        # Truncate the in-flight old-language reply (barge-in cleanup) before switching.
        activity = self._inflight_response_activity()  # captured pre-truncation for telemetry
        # Release the gate before cleanup: cleanup invalidates this sequence, so the output
        # loop never re-polls it — the switched case wrote no playback_gate record at all.
        # Record now (held_ms is honest here) but keep HOLDING until the sequence is invalid —
        # clearing early left a window where the output loop shipped the held old-language audio.
        held_gate = self.lid_playback_gate
        if held_gate is not None:
            self.__release_lid_playback_gate(held_gate, "decided", clear=False)
        if self.function_call_in_flight:
            # Not truncating: this reply is meant to keep playing, so open the gate now.
            self.lid_playback_gate = None
            logger.info("LanguageSwitcher: in-flight function call — switching in parallel, not truncating the action")
            if target != self.language:
                context_note = self.__language_directive(target)
                await self.switch_language(target, triggered_by="lid_llm", context_note=context_note)
                emit_lid_decision("switched", switched_to=target, context_note=context_note, inflight_activity=activity)
            else:
                emit_lid_decision("gated:concurrent_switch", inflight_activity=activity)
            return None

        if any(activity.values()):
            logger.info(f"LanguageSwitcher: truncating in-flight old-language response before switch ({activity})")
            # Truncating wipes the mark dict, so the final-chunk ack that would clear this flag
            # never arrives — clear it here as the barge-in path does, or it latches True and
            # blocks the silence prompt and the stall backstop for the rest of the call.
            if "input" in self.tools:
                self.tools["input"].update_is_audio_being_played(False, AudioPlaybackReason.LID_SWITCH_TRUNCATE)
            await self.__cleanup_downstream_tasks()
            # The trace keeps the cut reply's request rows, which read like a reply that was spoken; mark the cut.
            # Same component as discarded speculation, so it is never billed.
            convert_to_request_log(
                message=f"Reply in progress cancelled for the switch to '{target}'",
                meta_info=meta_info or {},
                model=None,
                component=LogComponent.LLM_LANGUAGE_SWITCH,
                direction=LogDirection.RESPONSE,
                run_id=self.run_id,
            )
            # Sequence invalidated — the held audio can no longer ship; safe to open the gate.
            self.lid_playback_gate = None
            if activity.get("audio_playing"):
                # Brief silence between cutting the old-language audio and the first
                # new-language audio, so one voice doesn't slam into the next.
                audio_gap_s = self.__switch_audio_gap_s()
                if audio_gap_s > 0:
                    await asyncio.sleep(audio_gap_s)
                    # The gap is an await like any other: teardown may have started during it,
                    # and a switch applied now would flip the pools under a goodbye.
                    if (
                        self.conversation_ended
                        or self.conversation_history is None
                        or self._should_ignore_transcriber_input()
                    ):
                        logger.info("LanguageSwitcher: hangup/transfer during audio gap — abandoning switch")
                        emit_lid_decision("gated:hangup", inflight_activity=activity)
                        return None

        # No-activity path reaches here without cleanup — nothing was pending, so opening is safe.
        self.lid_playback_gate = None
        # Re-read after the truncate: a concurrent decision may have switched while we
        # were clearing, so re-check against the live language before applying.
        current = self.language
        if target == current:
            emit_lid_decision("gated:concurrent_switch", inflight_activity=activity)
            return

        context_note = self.__language_directive(target)
        logger.info(
            f"LanguageSwitcher: switching '{current}' → '{target}' (confidence={target_conf}, langs={languages}, reason={reasoning})"
        )
        await self.switch_language(target, triggered_by="lid_llm", context_note=context_note)
        emit_lid_decision("switched", switched_to=target, context_note=context_note, inflight_activity=activity)
        if self.conversation_history is None:
            # Call cleanup ran during the switch: no history to correct and no caller left to answer.
            return None

        # Put the caller's actual words into conversation history. Turn-boundary path:
        # the locked-pool ASR garbled this turn, so replace it with the unbiased
        # transcript — guarded on the original content so a newer turn that arrived
        # during the decision is never overwritten. Idle-flush path: the locked ASR
        # produced no turn at all, so append the detector transcript as the user turn.
        transcript_corrected = True
        if active_transcript:
            replaced = self.conversation_history.replace_last_user(active_transcript, detector_transcript)
            if not replaced:
                # A newer turn landed during decide; the truncate cancelled its generation,
                transcript_corrected = False
                logger.info(
                    "LanguageSwitcher: newer user turn arrived during decision — skipping transcript "
                    "correction, generating follow-up for the latest turn"
                )
            else:
                logger.info(
                    f"LanguageSwitcher: corrected user turn to detector transcript {detector_transcript[:80]!r}"
                )
        elif self.conversation_history.user_turn_signature() != history_signature_at_decide:
            # A main turn landed during the decide; appending would re-route on phantom input.
            transcript_corrected = False
            logger.info(
                "LanguageSwitcher: idle-flush skipped — user turn arrived during decide; "
                "generating follow-up for the latest turn"
            )
        else:
            self.user_spoke = True
            # Reply to the caller's LAST utterance, not the whole buffer — with the
            self.conversation_history.append_user(idle_flush_user_text)
            logger.info(
                f"LanguageSwitcher: idle-flush — appended detector transcript as user turn {idle_flush_user_text[:80]!r}"
            )

        # Handoff first (no-op if none configured), then the reply — it masks the
        # reply-generation gap when the speculative follow-up isn't ready yet.
        await self.__play_switch_handoff(target)

        # Commit the speculative follow-up if it matches the confirmed target — it has
        # been generating throughout the decide, so it's ready or nearly ready now.
        # Not when a newer turn superseded the transcript it was generated against:
        # the speculation answers stale content, so fall through to fresh generation
        # (the caller's finally discards the unconsumed task).
        if spec_task is not None and spec_target == target and transcript_corrected:
            spec_text, spec_capture = "", None
            try:
                spec_text, spec_capture = await asyncio.wait_for(spec_task, timeout=6.0)
            except asyncio.CancelledError:
                # Always re-raise: wait_for cancels spec_task BEFORE raising, so a
                # cancelled spec_task is the signature of THIS handler being cancelled
                # (teardown) — swallowing it would keep a cancelled handler running.
                # The timeout fallback is the separate TimeoutError path below.
                raise
            except asyncio.TimeoutError:
                logger.info("LanguageSwitcher: speculative follow-up timed out — falling back")
            except Exception as e:
                logger.info(f"LanguageSwitcher: speculative follow-up unavailable ({e!r}) — falling back")
            self._spec_followup_task = None
            # The spec await above can straddle a hangup; re-check so we don't truncate the goodbye.
            if self.hangup_triggered or self.conversation_ended:
                logger.info("LanguageSwitcher: hangup during speculation — not speaking follow-up")
                return None
            if spec_text:
                # Tagged here, not via _stage_assistant_history — this append bypasses staging,
                # so without the tag the row cannot anchor to its own playback burst.
                self.conversation_history.append_assistant(spec_text, message_category="language_switch_followup")
                self.__log_committed_speculation(spec_text, spec_capture)
                synth_meta = {
                    "io": self.tools["output"].get_provider(),
                    "request_id": str(uuid.uuid4()),
                    "cached": False,
                    "sequence_id": -1,
                    "format": "pcm",
                    "message_category": "language_switch_followup",
                    "end_of_llm_stream": True,
                }
                logger.info(
                    f"LanguageSwitcher: speaking speculative follow-up ({len(spec_text)} chars) — "
                    f"decide latency hidden behind generation"
                )
                await self._synthesize(create_ws_data_packet(spec_text, meta_info=synth_meta))
                return None
            # Empty text (tool-call abort / generation error) — fall through to the
            # normal follow-up below (the handoff already played above).

        # Prepare the follow-up that answers what the caller actually said, in the new
        # language (generated by the caller AFTER the lock is released).
        return self.__prepare_followup_generation(meta_info)

    def __prepare_followup_generation(self, meta_info=None):
        """Build (messages, followup_meta_info, next_step) for a switch follow-up.

        Mirrors the legacy switch tool's follow-up. In the idle-flush case there is
        no turn meta_info, so the most recent turn's is reused as a template — fine
        because _spawn_followup_meta_info allocates a fresh sequence_id/turn_id
        anyway. Used by __run_language_switch.
        """
        if meta_info is None and self._last_turn_meta_info is not None:
            meta_info = dict(self._last_turn_meta_info)
        if meta_info is None:
            # First-utterance switch: the locked ASR never completed a turn, so no
            # template exists. Fall back to the transcriber's meta_info — the same
            # base __get_updated_meta_info(None) uses for other silence-driven
            # responses. Without this the agent switches and then sits silent until
            # the user-online check fires (QA call f338090b: switch → 11s silence →
            # "are you still there" → hangup).
            pool = self.tools.get("transcriber")
            meta_info = dict((pool.get_meta_info() if pool is not None else None) or {})
            logger.info("LanguageSwitcher: no turn meta_info template — using transcriber meta_info for follow-up")
        if self.conversation_ended or self.hangup_triggered:
            return None
        messages = self.conversation_history.get_copy()
        followup_meta_info = self._spawn_followup_meta_info(meta_info, answers_tool=False)
        # A transcriber-meta template has no response_uid lineage, which would leave
        # response_group_uid None — re-anchor it to the freshly allocated response_uid.
        if not followup_meta_info.get("response_group_uid"):
            followup_meta_info["response_group_uid"] = followup_meta_info.get("response_uid")
        next_step = self._get_next_step(meta_info.get("sequence", 0), "llm")
        return messages, followup_meta_info, next_step

    async def __play_switch_handoff(self, target: str) -> None:
        """Speak the target language's handoff line (new voice, sequence_id=-1) to cover
        the post-switch reply-generation gap."""
        # Don't synthesize into a tearing-down pipeline (would truncate the goodbye).
        if self.hangup_triggered or self.conversation_ended:
            return
        handoff_text = self.__handoff_text_for(target)
        if not handoff_text:
            return

        handoff_meta = {
            "io": self.tools["output"].get_provider(),
            "request_id": str(uuid.uuid4()),
            "sequence_id": -1,
            "message_category": "handoff",
            "text": handoff_text,
            "type": "audio",
        }
        clip = self.handoff_audio_cache.get(target)
        if clip:
            # Pre-warmed wire-format clip pushed straight to the transport. Both end-flags required
            handoff_meta.update(
                {
                    "format": self.__wire_format(),
                    "end_of_llm_stream": True,
                    "end_of_synthesizer_stream": True,
                    "is_first_chunk": True,
                }
            )
            # Cached synth logs — else the spoken handoff is invisible in the run log.
            for direction in (LogDirection.REQUEST, LogDirection.RESPONSE):
                convert_to_request_log(
                    message=handoff_text,
                    meta_info=handoff_meta,
                    component=LogComponent.SYNTHESIZER,
                    direction=direction,
                    model=self.synthesizer_provider,
                    is_cached=True,
                    engine=self.tools["synthesizer"].get_engine(),
                    run_id=self.run_id,
                )
            self.__enqueue_chunk(clip, 0, 1, handoff_meta)
            self.conversation_history.append_assistant(handoff_text, sequence_id=-1, message_category="handoff")
            self.__record_lid_event({"type": "handoff", "source": "prewarmed", "target": target})
            logger.info(f"LanguageSwitcher: playing pre-warmed handoff clip: {handoff_text!r}")
            return

        # Cold cache → live synthesis on the target voice (socket already warm).
        handoff_meta.update({"cached": False, "format": "pcm", "end_of_llm_stream": True})
        await self._synthesize(create_ws_data_packet(handoff_text, meta_info=handoff_meta))
        self.conversation_history.append_assistant(handoff_text, sequence_id=-1, message_category="handoff")
        self.__record_lid_event({"type": "handoff", "source": "live", "target": target})
        logger.info(f"LanguageSwitcher: playing handoff to cover reply generation: {handoff_text!r}")

    def __handoff_text_for(self, label):
        template = self.switch_handoff_messages.get(label, "")
        if not template:
            return ""
        text = template.replace("{agent_name}", self._get_voice_name_for_label(label)).replace(
            "{language}", LANGUAGE_NAMES.get(label, label)
        )
        # As in the legacy handoff: render after the runtime placeholders so {customer_name} resolves.
        return update_prompt_with_context(text, self.context_data)

    def __mulaw_wire(self) -> bool:
        """True on telephony (mu-law@8k clip), False on web/freeswitch (raw PCM@24k)."""
        return self.tools["output"].get_provider() in SUPPORTED_OUTPUT_TELEPHONY_HANDLERS

    def __wire_format(self) -> str:
        """The meta_info "format" of a clip rendered for this call's transport."""
        return "mulaw" if self.__mulaw_wire() else "pcm"

    async def __prewarm_handoff_clips(self):
        """Pre-render each language's handoff on its own voice via one-shot synthesize().
        Clips are static for the call; non-active labels first (likely first targets)."""
        pool = self.tools.get("synthesizer")
        if not isinstance(pool, SynthesizerPool):
            return

        # A call has exactly one transport, so render in its wire format only.
        mulaw_wire = self.__mulaw_wire()
        multilingual = (self.task_config["tools_config"].get("synthesizer") or {}).get("multilingual") or {}

        async def render(label, synth):
            text = self.__handoff_text_for(label)
            if not text:
                return
            label_config = multilingual.get(label) or {}
            cache_key = (
                synth.__class__.__name__,
                getattr(synth, "voice_id", None) or getattr(synth, "voice", None),
                text,
                "mulaw" if mulaw_wire else f"pcm{WEBCALL_TTS_SAMPLE_RATE}",
                # The cache is process-wide: another agent may share this voice with other dictionaries.
                pronunciation_dictionary_key(
                    label_config.get("provider"),
                    label_config.get("provider_config"),
                    label_config.get("pronunciation_rules"),
                ),
            )
            cached = HANDOFF_CLIP_CACHE.get(cache_key)
            if cached:
                self.handoff_audio_cache[label] = cached
                return
            try:
                clip = await render_clip(synth, text, mulaw_wire)
                if clip:
                    synth.synthesized_characters = getattr(synth, "synthesized_characters", 0) + len(text)
                    self.handoff_audio_cache[label] = clip
                    if len(HANDOFF_CLIP_CACHE) >= HANDOFF_CLIP_CACHE_MAX:
                        HANDOFF_CLIP_CACHE.pop(next(iter(HANDOFF_CLIP_CACHE)))
                    HANDOFF_CLIP_CACHE[cache_key] = clip
                    logger.info(f"LanguageSwitcher: pre-warmed handoff clip '{label}' ({len(clip)} bytes)")
            except Exception as e:
                logger.error(f"LanguageSwitcher: handoff prewarm failed for '{label}': {e}")

        await asyncio.gather(*(render(label, synth) for label, synth in pool.synthesizers.items()))

    def __fixed_line_wire_format(self):
        """Wire format a stored fixed-line clip plays in on this call, or None when it has no single one."""
        if self.turn_based_conversation:
            return None
        if self.__mulaw_wire():
            return "mulaw"
        if self.is_web_based_call or self.tools["output"].get_provider() == TelephonyProvider.FREESWITCH.value:
            return "pcm"
        return None

    async def __play_fixed_line_clip(self, text, meta_info):
        """Play a fixed line from the clip this process holds; on a miss speak it live and load the clip for later calls."""
        category = meta_info["message_category"]
        if not text or category not in self.fixed_line_categories or not self.assistant_id:
            return False
        if self.expressive_tags and expression_tags.has_tags(text):
            return False  # a one-shot render skips the tag conversion, so the line is only ever spoken live
        wire_format = self.__fixed_line_wire_format()
        if not wire_format:
            return False
        synth = self.tools["synthesizer"]
        label = None
        if isinstance(synth, SynthesizerPool):
            label = synth.active_label
            synth = synth.synthesizers[label]
        voice_identity = self.fixed_line_voices.get(label)
        if voice_identity is None or not synth.one_shot_matches_stream:
            return False
        mulaw_wire = wire_format == "mulaw"
        clip_key = fixed_line_clip_key(text, voice_identity, wire_format)
        storage = {
            "agent_name": self.assistant_name,
            "audio_format": wire_format,
            "assistant_id": self.assistant_id,
            "local": self.is_local,
        }
        clip = self.clip_memory.recall(clip_key)
        if clip is None:
            load_fixed_line_clip(self.clip_memory, synth, text, clip_key, mulaw_wire, storage)
            return False

        meta_info = {
            **meta_info,
            "format": wire_format,
            "text": text,
            "type": "audio",
            "cached": True,
            "end_of_llm_stream": True,
        }
        for direction in (LogDirection.REQUEST, LogDirection.RESPONSE):
            convert_to_request_log(
                message=text,
                meta_info=meta_info,
                component=LogComponent.SYNTHESIZER,
                direction=direction,
                model=self.synthesizer_provider,
                is_cached=True,
                engine=self.tools["synthesizer"].get_engine(),
                run_id=self.run_id,
            )
        pieces = clip_pieces(clip, mulaw_wire)
        for index, piece in enumerate(pieces):
            piece_meta = {
                **meta_info,
                "is_first_chunk": index == 0,
                "end_of_synthesizer_stream": index == len(pieces) - 1,
            }
            self.__enqueue_chunk(piece, index, len(pieces), piece_meta)
        self.synthesizer_cached_characters += len(text)
        logger.info(f"Playing stored {category} clip {clip_key} ({len(clip)} bytes)")
        return True

    def __reply_cache_slot(self, text, meta_info):
        """(prefix, object_key, wire_format) when this push is a whole LLM reply in one piece, else None."""
        if not self.tts_response_cache:
            return None
        sequence_id = meta_info.get("sequence_id")
        first_push = sequence_id not in self._synth_pushed_sequences
        self._synth_pushed_sequences.add(sequence_id)
        if not first_push or sequence_id in (None, -1) or meta_info.get("message_category"):
            return None
        if not meta_info.get("end_of_llm_stream") or not text or not text.strip():
            return None
        wire_format = self.__fixed_line_wire_format()
        synth = self.tools["synthesizer"]
        voice_identity = self.fixed_line_voices.get(synth.active_label if isinstance(synth, SynthesizerPool) else None)
        if not wire_format or voice_identity is None:
            return None
        prefix = self.tts_response_cache.prefix(voice_identity, wire_format)
        self.tts_response_cache.warm(prefix)
        return prefix, self.tts_response_cache.object_key(prefix, " ".join(text.split())), wire_format

    async def __replay_cached_reply(self, text, meta_info):
        """Play a whole reply from its stored clip; False means synthesize it live, capturing it to learn the line."""
        slot = self.__reply_cache_slot(text, meta_info)
        if slot is None:
            return False
        prefix, object_key, wire_format = slot
        cache = self.tts_response_cache
        if not cache.has(object_key, prefix):
            self._response_captures[meta_info["sequence_id"]] = Capture(
                object_key, prefix, " ".join(text.split()), wire_format=wire_format
            )
            return False
        # The same line twice in one call goes live, so a re-prompt is not word-for-word identical audio.
        if object_key in self._replayed_reply_keys:
            return False
        started = time.perf_counter()
        flush_claim = self.turn_audio_flush_claims
        clip = await cache.fetch(object_key, prefix)
        if self.conversation_ended or not self.interruption_manager.is_valid_sequence(meta_info["sequence_id"]):
            logger.info(f"Sequence {meta_info['sequence_id']} was dropped while its reply clip loaded, not playing it")
            # Nothing reaches the output loop for this turn, so release the flag its end marker would have.
            if flush_claim == self.turn_audio_flush_claims:
                self._turn_audio_flushed.set()
            return True
        if clip is None:
            return False
        audio_format, chunks = clip
        fetch_s = time.perf_counter() - started
        self._replayed_reply_keys.add(object_key)
        self.synthesizer_cached_characters += self.__billed_characters(text)
        base = {**meta_info, "format": audio_format, "text": text, "is_cached": True, "synthesizer_latency": fetch_s}
        for index, (audio, text_synthesized) in enumerate(chunks):
            chunk_meta = {**base, "text_synthesized": text_synthesized, "is_first_chunk": index == 0}
            self.__enqueue_synthesized({"data": audio, "meta_info": {**chunk_meta, "mark_id": str(uuid.uuid4())}})
        end_meta = {**base, "text_synthesized": "", "end_of_synthesizer_stream": True, "mark_id": str(uuid.uuid4())}
        self.__enqueue_synthesized({"data": b"\x00", "meta_info": end_meta})
        self.__record_cached_reply_latency(meta_info, text, fetch_s)
        convert_to_request_log(
            message=text,
            meta_info=base,
            component=LogComponent.SYNTHESIZER,
            direction=LogDirection.RESPONSE,
            model=self.synthesizer_provider,
            is_cached=True,
            engine=self.tools["synthesizer"].get_engine(),
            run_id=self.run_id,
        )
        logger.info(f"Replayed reply clip {object_key} for sequence {meta_info.get('sequence_id')}")
        return True

    def __record_cached_reply_latency(self, meta_info, text, fetch_s):
        synth = self.tools["synthesizer"]
        if isinstance(synth, SynthesizerPool):
            synth = synth.synthesizers[synth.active_label]
        synth._upsert_turn_latency(
            {
                "turn_id": meta_info.get("turn_id"),
                "sequence_id": meta_info.get("sequence_id"),
                "tts_start_ms": meta_info.get("tts_start_ms"),
                "first_result_latency_ms": round(fetch_s * 1000),
                "total_stream_duration_ms": round(fetch_s * 1000),
                "characters": len(text),
                "message_category": meta_info.get("message_category"),
                "cached": True,
            }
        )

    def __keep_rendered_text(self, meta_info):
        """A reply whose synthesis failed partway keeps only the text that was rendered, in history and out of the
        reply cache. A reply the LLM is still writing is cut when it is committed."""
        self._response_captures.pop(meta_info.get("sequence_id"), None)
        rendered = meta_info.get("text_rendered") or ""
        response_uid = meta_info.get("response_uid")
        logger.info(f"Synthesis failed partway: keeping {len(rendered)} rendered chars of response_uid {response_uid}")
        if response_uid is None:
            return
        # A reply not committed yet is cut when it is; a committed one is cut here.
        if meta_info.get("sequence_id") not in self._committed_assistant_sequences:
            self._rendered_before_failure[response_uid] = rendered
        self.conversation_history.sync_response_after_interruption(response_uid, rendered, self._rendered_prefix)
        self.conversation_history.sync_interim_response_after_interruption(
            response_uid, rendered, self._rendered_prefix
        )
        # The duplicate check compares a regenerated reply with what the caller heard, not what was sent.
        if self._last_spoken_assistant and self._last_spoken_assistant[0] == meta_info.get("turn_id"):
            cut = self._rendered_prefix(self._last_spoken_assistant[1], rendered)
            self._last_spoken_assistant = (self._last_spoken_assistant[0], cut) if cut else None

    def _rendered_prefix(self, original, rendered):
        """The start of original that rendered says, matched without whitespace, since rendered joins the requests'
        texts with single spaces."""
        target = "".join((rendered or "").split())
        if original and target:
            matched = 0
            for index, char in enumerate(original):
                if char.isspace():
                    continue
                if char != target[matched]:
                    break
                matched += 1
                if matched == len(target):
                    return original[: index + 1]
        return self.update_transcript_for_interruption(original, rendered)

    def __capture_reply_audio(self, message, follows_turn_end):
        """Keep a learning reply's live audio; at its end, hand the whole clip to the cache.

        follows_turn_end: the synthesizer's previous item ended a turn."""
        meta_info = message["meta_info"]
        capture = self._response_captures.get(meta_info.get("sequence_id"))
        if capture is None:
            return
        if message["data"] != b"\x00":
            if not capture.chunks:
                capture.opened_its_turn = follows_turn_end
            capture.chunks.append((message["data"], meta_info.get("text_synthesized", "")))
            capture.audio_format = meta_info.get("format")
        if not meta_info.get("end_of_synthesizer_stream"):
            return
        del self._response_captures[meta_info["sequence_id"]]
        if capture.chunks:
            seconds = sum(wire_seconds(audio, capture.wire_format == "mulaw") for audio, _ in capture.chunks)
            finished_for = meta_info.get("turn_audio_complete_for")
            # Audio between the previous turn's end and this reply's first chunk was this reply's opening, tagged
            # with leftover text of the reply before it, so the provider's finish does not vouch for this capture.
            provider_finished = (
                capture.opened_its_turn and finished_for is not None and finished_for == meta_info["sequence_id"]
            )
            self.tts_response_cache.finish_capture(capture, seconds, provider_finished)

    def __language_directive(self, label: str) -> str:
        """The one standing language order, installed at setup and on every switch."""
        name = LANGUAGE_NAMES.get(label, label)
        return (
            f"## Language note:\nThe user is now speaking {name} ('{label}'). From this point onward, "
            f"respond only in {name}, regardless of the language used earlier in the conversation or "
            f"elsewhere in this prompt. {language_note_rules(name)}"
        )

    def prompt_transcript_due(self, speculative: bool = False) -> bool:
        """Whether this reply gets the earlier turns as prompt text (language_switch_prompt_transcript flag).

        From the speculative post-switch reply to the end of the call: some models follow the language of
        the chat history over every instruction, and go back to the old language as soon as the history is
        sent as messages again, even after several replies in the new one. Simple LLM agents only: graph and
        knowledge-base agents build their own request and get it unchanged.
        """
        tools_config = self.task_config.get("tools_config", {})
        if (
            not tools_config.get("language_switch_prompt_transcript")
            or not self.language_switcher
            or (tools_config.get("llm_agent") or {}).get("agent_type", "simple_llm_agent") != "simple_llm_agent"
        ):
            return False
        return speculative or bool(self.language_switch_events)

    def language_lock_reminder_due(self) -> bool:
        """Whether this reply's request repeats the lock after the caller's latest turn.

        Simple LLM agents only: a knowledge-base agent searches with that turn and a graph agent routes on it.
        """
        tools_config = self.task_config.get("tools_config", {})
        return (
            language_locked(tools_config)
            and (tools_config.get("llm_agent") or {}).get("agent_type", "simple_llm_agent") == "simple_llm_agent"
        )

    def __apply_language_directive(self, label: str, context_note: str = None) -> None:
        """Install or refresh the language directive at the end of the system prompt.

        Unconditional on purpose. The previous install was gated on a per-language prompt
        variant existing AND a context_note being passed, which left the main LLM with no
        standing language order on tool-driven switches and on agents without multilingual
        prompt variants — the drift QA kept attributing to LID (a Hindi line mid-Telugu
        call, an English closing line). Replacement, not accumulation: when no variant
        exists for this label, the current prompt is reused with any prior note stripped.
        """
        base = self.multilingual_prompts.get(label)
        if base is None:
            current = self.system_prompt.get("content") or ""
            marker_idx = current.find("\n\n## Language note:")
            base = current[:marker_idx] if marker_idx != -1 else current
        new_prompt = f"{base}\n\n{context_note or self.__language_directive(label)}"
        # Both bases drop the call memory block: a language variant never had it, and the cut at the note removes it.
        if self.call_memory is not None:
            new_prompt = self.call_memory.with_block(new_prompt)
        self.conversation_history.update_system_prompt(new_prompt)
        self.system_prompt["content"] = new_prompt
        # Responses API keeps the system prompt server-side, so a rewrite only ships once the chain drops.
        self._invalidate_response_chain()

    def __report_memory_update(self) -> None:
        """Pass a snapshot of the memory to on_memory_update without holding up the reply."""
        if not self.on_memory_update:
            return
        try:
            task = asyncio.create_task(self.on_memory_update(self.call_memory.output()))
        except Exception as e:
            logger.warning(f"on_memory_update failed run_id={self.run_id} {e=}")
            return
        self._memory_write_tasks.add(task)
        task.add_done_callback(self._memory_write_tasks.discard)

    def __refresh_memory_block(self) -> None:
        """Rewrite the call memory block at the end of the system prompt from the current values."""
        current = self.system_prompt.get("content") or ""
        new_prompt = self.call_memory.with_block(current)
        if new_prompt == current:
            return
        self.conversation_history.update_system_prompt(new_prompt)
        self.system_prompt["content"] = new_prompt
        # Responses API keeps the system prompt server-side, so a rewrite only ships once the chain drops.
        self._invalidate_response_chain()

    def __log_committed_speculation(self, spec_text: str, capture):
        """Log a committed speculative follow-up exactly like a normal turn:
        request/response rows, latency entry, usage and PTU tally."""
        if not capture:
            return
        # Telemetry only — never let a logging failure break the audible follow-up.
        try:
            # Real seq for the log rows ("-1" collides in the usage parser); retired
            # immediately so it never counts as pending. Synth meta keeps -1.
            log_meta = dict(capture["meta_info"])
            log_meta["sequence_id"] = self.interruption_manager.get_next_sequence_id()
            self.interruption_manager.retire_sequence_id(log_meta["sequence_id"])
            model = self.llm_config.get("model") if self.llm_config else None
            convert_to_request_log(
                message=capture["request_message"],
                meta_info=log_meta,
                model=model,
                component=LogComponent.LLM,
                direction=LogDirection.REQUEST,
                run_id=self.run_id,
            )
            convert_to_request_log(
                message=spec_text,
                meta_info=log_meta,
                model=model,
                component=LogComponent.LLM,
                direction=LogDirection.RESPONSE,
                run_id=self.run_id,
                input_tokens=capture["input_tokens"],
                output_tokens=capture["output_tokens"],
                reasoning_tokens=capture["reasoning_tokens"],
                cached_tokens=capture["cached_tokens"],
            )
            _spec_cb = self.on_overflow if capture["overflowed"] else self.on_turn_usage
            if self.task_id == 0 and _spec_cb and capture["input_tokens"]:
                usage_task = asyncio.create_task(
                    _spec_cb(capture["input_tokens"], capture["output_tokens"], capture["cached_tokens"])
                )
                self._usage_tasks.add(usage_task)
                usage_task.add_done_callback(self._usage_tasks.discard)
            if capture["latency"]:
                latency_dict = capture["latency"].model_dump()
                self._stamp_llm_latency_dict(
                    latency_dict,
                    log_meta,
                    capture["input_tokens"],
                    capture["output_tokens"],
                    capture["reasoning_tokens"],
                    capture["cached_tokens"],
                    response_text=spec_text,
                )
                latency_dict["sequence_id"] = log_meta["sequence_id"]
                latency_dict["origin"] = capture["meta_info"].get("origin")
                self.llm_latencies.turn_latencies.append(latency_dict)
        except Exception as e:
            logger.error(f"LanguageSwitcher: failed to log committed speculation: {e!r}")

    def __log_discarded_speculation(self, spec_text: str, capture):
        """Record a discarded-but-completed speculation's spend under
        LLM_LANGUAGE_SWITCH — visible in the trace, never billed."""
        if not capture:
            return
        try:
            model = self.llm_config.get("model") if self.llm_config else None
            convert_to_request_log(
                message=capture["request_message"],
                meta_info=capture["meta_info"],
                model=model,
                component=LogComponent.LLM_LANGUAGE_SWITCH,
                direction=LogDirection.REQUEST,
                run_id=self.run_id,
            )
            convert_to_request_log(
                message=spec_text,
                meta_info=capture["meta_info"],
                model=model,
                component=LogComponent.LLM_LANGUAGE_SWITCH,
                direction=LogDirection.RESPONSE,
                run_id=self.run_id,
                input_tokens=capture["input_tokens"],
                output_tokens=capture["output_tokens"],
                reasoning_tokens=capture["reasoning_tokens"],
                cached_tokens=capture["cached_tokens"],
            )
            logger.info("LanguageSwitcher: discarded speculation spend logged under language_switch")
        except Exception as e:
            logger.error(f"LanguageSwitcher: failed to log discarded speculation: {e!r}")

    async def __speculative_followup_text(
        self, target_label: str, detector_transcript: str, active_transcript: str = "", idle_user_text: str = ""
    ) -> tuple[str, dict | None]:
        """Generate the post-switch reply text speculatively, BEFORE the decide confirms.

        Runs the agent's MAIN conversational LLM over a COPY of history with the target
        language's system prompt and the unbiased transcript as the user turn —
        synthesis off, so nothing is heard unless the decision confirms and the caller
        commits this text. Real history is never touched here. Tool calls can't be
        speculated (side effects), so a function-call chunk aborts and returns ("", None) —
        the caller then falls back to the normal post-switch generation.

        Returns (text, capture) — the request/usage snapshot rides the task's return
        value so overlapping switch handlers can't clear each other's capture.
        """
        messages = self.conversation_history.get_copy()
        target_prompt = self.multilingual_prompts.get(target_label)
        note = self.__language_directive(target_label)
        target_prompt = f"{target_prompt}\n\n{note}" if target_prompt else note
        if self.call_memory is not None:
            target_prompt = self.call_memory.with_block(target_prompt)
        if messages and messages[0].get("role") == "system":
            messages[0]["content"] = target_prompt
        else:
            messages.insert(0, {"role": "system", "content": target_prompt})
        # Mirror the real path's history correction on this copy: replace the garbled
        if active_transcript:
            for i in range(len(messages) - 1, -1, -1):
                if messages[i].get("role") == "user":
                    if messages[i].get("content", "").strip() == active_transcript.strip():
                        messages[i] = {"role": "user", "content": detector_transcript}
                    break
        else:
            # Idle-flush: the locked ASR produced no turn — append the SAME trailing-utterance
            messages.append({"role": "user", "content": idle_user_text or detector_transcript})
        if self.prompt_transcript_due(speculative=True):
            messages = with_prompt_transcript(messages)
        spec_meta = {
            "request_id": str(uuid.uuid4()),
            "sequence_id": -1,
            "turn_id": None,
            "origin": "language_switch_speculation",
            "llm_start_time": time.time(),
        }
        text = ""
        text_ended = False
        input_tokens = output_tokens = reasoning_tokens = cached_tokens = None
        overflowed = False
        latency_info = None
        async for llm_message in self.tools["llm_agent"].generate(messages, synthesize=False, meta_info=spec_meta):
            if isinstance(llm_message, dict):
                # pre-call request logs / routing info — irrelevant to speculation
                continue
            # The tool's filler arrives first as an end-of-stream text chunk, before the call itself.
            if getattr(llm_message, "is_function_call", False) or getattr(llm_message, "function_name", None):
                logger.info("LanguageSwitcher: speculative follow-up wants a tool call — aborting speculation")
                return "", None
            if getattr(llm_message, "input_tokens", None) is not None:
                input_tokens = llm_message.input_tokens
            if getattr(llm_message, "output_tokens", None) is not None:
                output_tokens = llm_message.output_tokens
            if getattr(llm_message, "reasoning_tokens", None) is not None:
                reasoning_tokens = llm_message.reasoning_tokens
            if getattr(llm_message, "cached_tokens", None) is not None:
                cached_tokens = llm_message.cached_tokens
            if getattr(llm_message, "overflowed", False):
                overflowed = True
            if getattr(llm_message, "latency", None):
                latency_info = llm_message.latency
            if llm_message.data and not text_ended:
                text += " " + llm_message.data
            # Text spoken before a tool call also ends with end_of_stream, so read on until the stream ends.
            text_ended = text_ended or llm_message.end_of_stream
        text = text.strip()
        if not text:
            return "", None
        capture = {
            "meta_info": spec_meta,
            "request_message": format_messages(messages, use_system_prompt=True, include_tools=True),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "cached_tokens": cached_tokens,
            "overflowed": overflowed,
            "latency": latency_info,
        }
        return text, capture

    async def __generate_switch_followup(self, messages, followup_meta_info, next_step):
        """Generate the post-switch follow-up response (runs outside language_switch_lock).

        No llm_task cancel here, on purpose: by this point the switch path has either
        truncated the old turn via __cleanup_downstream_tasks (which cancelled and
        nulled llm_task) or skipped truncation because nothing was in flight — so any
        non-done llm_task seen here can only belong to a NEWER concurrent turn, and
        cancelling that would kill the wrong response.
        """
        # Revalidate the follow-up's sequence_id — the truncate path's
        # invalidate_pending_responses would otherwise leave its audio permanently BLOCKed.
        self.interruption_manager.revalidate_sequence_id(followup_meta_info["sequence_id"])
        self.response_in_pipeline = True
        # Bypasses _process_conversation_task, so the follow-up stamps its own turn to be recorded normally.
        await self.generate_followup(
            messages, followup_meta_info, next_step, should_bypass_synth=False, should_trigger_function_call=True
        )

    async def switch_language(self, label, components=None, triggered_by: str = "manual", context_note: str = None):
        """Switch the active language for multilingual pools.

        Args:
            label: language label to switch to (e.g. "hi", "en").
            components: list of component names to switch. Defaults to both.
            triggered_by: "manual" (legacy LLM tool call) or "lid_llm" (Switch LLM).
                          Used in post-call telemetry.
            context_note: optional one-line note (transcript + language + reasoning)
                          appended to the swapped system prompt so the main LLM has
                          context on why the language changed. Replaced on each switch.
        """
        components = components or ["transcriber", "synthesizer"]

        # Record every switch so shadow-eval can compare LID detections vs.
        # actual LLM-decided switches on the same call.
        self.language_switch_events.append(
            {
                "to_label": label,
                "from_label": self.language,
                "triggered_by": triggered_by,
                "switched_at": time.time(),
            }
        )

        # Serial on purpose: the transcriber must succeed before the voice flips. Running these
        # concurrently saved a little latency but removed the short-circuit, so a transcriber
        # switch that raised (label missing from that pool) still let the synthesizer flip —
        # leaving the agent listening in one language and speaking another.
        # A one-language pool only holds that language's fallbacks, so it has nothing to switch.
        transcriber, synthesizer = self.tools.get("transcriber"), self.tools.get("synthesizer")
        if "transcriber" in components and isinstance(transcriber, TranscriberPool) and len(transcriber.labels) > 1:
            await transcriber.switch(label)
        if "synthesizer" in components and isinstance(synthesizer, SynthesizerPool) and len(synthesizer.labels) > 1:
            await synthesizer.switch(label)

        # Update TaskManager state so silence detection, fillers, and LLM
        # language stay in sync with the active pools.
        self.language = label
        # Reset silence timers to prevent __check_for_completion from
        # interpreting the switch gap as inactivity and hanging up.
        self.last_transmitted_timestamp = time.time()
        self.time_since_last_spoken_human_word = time.time()
        self.asked_if_user_is_still_there = False
        logger.info(f"Language switched to '{label}'")

        # Poke the idle watcher: a switch changes the mismatch threshold for any speech
        # already sitting in the detector buffer, so wake it to recompute instead of
        # letting it sleep out a schedule computed for the previous language. Only when
        # speech is actually buffered — setting the event with an empty buffer would
        # busy-loop the watcher's empty-branch wait (it relies on unset-while-empty).
        poke_pool = self.tools.get("transcriber")
        if isinstance(poke_pool, TranscriberPool) and poke_pool.lid_buffer_age() is not None:
            poke_event = poke_pool.lid_buffer_event()
            if poke_event is not None:
                poke_event.set()

        # Unconditional — the old `if label in self.multilingual_prompts` guard meant agents
        # without per-language prompt variants never got ANY language order, and tool-driven
        # switches (context_note=None) stripped whatever note a previous LID switch installed.
        self.__apply_language_directive(label, context_note)
        logger.info(f"Switched system prompt language directive to '{label}'")

        active_transcriber_info = (
            self.tools.get("transcriber").get_active_transcriber_info()
            if isinstance(self.tools.get("transcriber"), TranscriberPool)
            else None
        )
        active_synthesizer_info = (
            self.tools.get("synthesizer").get_active_synthesizer_info()
            if isinstance(self.tools.get("synthesizer"), SynthesizerPool)
            else None
        )
        if active_transcriber_info:
            if "provider" in active_transcriber_info and active_transcriber_info["provider"]:
                self.transcriber_provider = active_transcriber_info["provider"]

        if active_synthesizer_info:
            if "provider" in active_synthesizer_info and active_synthesizer_info["provider"]:
                self.synthesizer_provider = active_synthesizer_info["provider"]
            if "voice" in active_synthesizer_info and active_synthesizer_info["voice"]:
                self.synthesizer_voice = active_synthesizer_info["voice"]

    async def __listen_synthesizer(self):
        logged_responses = set()
        try:
            while not self.conversation_ended:
                logger.info("Listening to synthesizer")
                try:
                    async for message in self.tools["synthesizer"].generate():
                        meta_info = message.get("meta_info", {})
                        current_text = meta_info.get("text", "")

                        is_first_message = meta_info.get("is_first_message", False)
                        sequence_id = meta_info.get("sequence_id", None)
                        follows_turn_end = self._synthesizer_turn_ended
                        self._synthesizer_turn_ended = bool(meta_info.get("end_of_synthesizer_stream"))

                        # Check if the message is valid to process
                        if is_first_message or (
                            not self.conversation_ended and self.interruption_manager.is_valid_sequence(sequence_id)
                        ):
                            logger.info(f"Processing message with sequence_id: {sequence_id}")

                            if self.stream:
                                if meta_info.get("is_first_chunk", False):
                                    first_chunk_generation_timestamp = time.time()
                                    # is_first_chunk re-stamps on every frame once the turn's text is flushed.
                                    _ttfb = meta_info.get("synthesizer_latency")
                                    _tts_key = (sequence_id, _ttfb)
                                    if _tts_key != self._cb_tts_last:
                                        self._cb_tts_last = _tts_key
                                        await self._report_component_health(
                                            "synthesizer",
                                            self.synthesizer_provider,
                                            round(_ttfb * 1000) if _ttfb is not None else None,
                                            "_cb_synthesizer_connect_reported",
                                        )

                                self.__enqueue_synthesized(message)
                                if meta_info.get("synthesis_failed"):
                                    self.__keep_rendered_text(meta_info)
                                self.__capture_reply_audio(message, follows_turn_end)
                            else:
                                # Non-streaming output
                                logger.info("Stream not enabled, sending entire audio")
                                # TODO handle is audio playing over here
                                if await self.tools["output"].handle(message):
                                    self.__observe_tts_audio(message)
                                    self.note_agent_audio_sent(message)
                                if meta_info.get("end_of_synthesizer_stream", False):
                                    self._turn_audio_flushed.set()

                            # Every chunk of a reply carries its text; a later turn can repeat a reply word for word.
                            # Fixed lines all share sequence -1, so request_id tells a line said twice apart.
                            response_key = (sequence_id, meta_info.get("request_id"), current_text)
                            if current_text and response_key not in logged_responses:
                                logged_responses.add(response_key)
                                logger.info(f"Writing response to log {meta_info.get('text')}")
                                convert_to_request_log(
                                    message=current_text,
                                    meta_info=meta_info,
                                    component=LogComponent.SYNTHESIZER,
                                    direction=LogDirection.RESPONSE,
                                    model=self.synthesizer_provider,
                                    is_cached=meta_info.get("is_cached", False),
                                    engine=self.tools["synthesizer"].get_engine(),
                                    run_id=self.run_id,
                                )
                        else:
                            logger.info(f"Skipping message with sequence_id: {sequence_id}")
                            self._response_captures.pop(sequence_id, None)
                            # A retired sequence's final chunk is skipped here, so its
                            # is_final_chunk mark never reaches Plivo and no mark echo ever
                            # arrives to clear is_audio_being_played. Without this, the flag
                            # latches True forever and every later user utterance is dropped
                            # as a false interruption. Mirror the BLOCK-path guard.
                            if meta_info.get("end_of_synthesizer_stream", False):
                                self._turn_audio_flushed.set()
                                self.tools["input"].update_is_audio_being_played(
                                    False, AudioPlaybackReason.SYNTHESIZER_STREAM_END
                                )

                        # Give control to other tasks
                        sleep_time = self.tools["synthesizer"].get_sleep_time()
                        await asyncio.sleep(sleep_time)

                except asyncio.CancelledError:
                    logger.info("Synthesizer task was cancelled.")
                    # await self.handle_cancellation("Synthesizer task was cancelled.")
                    self._turn_audio_flushed.set()
                    break
                except Exception as e:
                    self._turn_audio_flushed.set()
                    await self._end_call_on_component_error(
                        SynthesizerError(
                            str(e), provider=self.synthesizer_provider, model=self._component_model("synthesizer")
                        ),
                        HangupReason.SYNTHESIZER_ERROR,
                    )
                    break

            logger.info("Exiting __listen_synthesizer gracefully.")

        except asyncio.CancelledError:
            logger.info("Synthesizer task cancelled outside loop.")
            # await self.handle_cancellation("Synthesizer task was cancelled outside loop.")
        except Exception as e:
            model = self._component_model("synthesizer")
            await self._end_call_on_component_error(
                SynthesizerError(str(e), provider=self.synthesizer_provider, model=model),
                HangupReason.SYNTHESIZER_ERROR,
            )
            raise SynthesizerError(str(e), provider=self.synthesizer_provider, model=model) from e
        finally:
            await self.tools["synthesizer"].cleanup()

    def _stamp_cached_clip_text(self, meta_info):
        """Give the mark its text so an interrupted clip can be trimmed. Cached-send branch
        only: the cache-miss path re-synthesizes live and would stamp every chunk. See INIT.md."""
        if meta_info.get("message_category") not in CACHED_SINGLE_MARK_CATEGORIES:
            return
        meta_info["text_synthesized"] = meta_info.get("text", "")

    async def __send_preprocessed_audio(self, meta_info, text):
        meta_info = copy.deepcopy(meta_info)
        yield_in_chunks = self.yield_chunks
        try:
            # TODO: Either load IVR audio into memory before call or user s3 iter_cunks
            # This will help with interruption in IVR
            audio_chunk = None
            static_node_audio = meta_info.get("message_category") in ("static_node", "event_proactive")
            if meta_info.get("message_category") == "static_node" and meta_info.get("text"):
                # Fetch the clip keyed to the active voice/language, not text alone, so a voice
                # change regenerates it instead of replaying the stale pre-generated clip.
                text = static_node_audio_key(
                    meta_info["text"],
                    provider=self.synthesizer_provider,
                    voice=self.synthesizer_voice,
                    voice_id=self.synthesizer_voice_id,
                    model=self.synthesizer_model,
                    render_settings=self.synthesizer_render_settings,
                    pronunciation=self.synthesizer_pronunciation_key,
                )
            if self.turn_based_conversation or self.task_config["tools_config"]["output"]["provider"] == "default":
                # Static-node clips are pre-generated as mp3 keyed by md5(text); fetch that
                # format explicitly rather than the output format, which may differ (e.g. wav).
                audio_format = "mp3" if static_node_audio else self.task_config["tools_config"]["output"]["format"]
                try:
                    audio_chunk = await get_raw_audio_bytes(
                        text,
                        self.assistant_name,
                        audio_format,
                        local=self.is_local,
                        assistant_id=self.assistant_id,
                    )
                except Exception as static_audio_err:
                    if not static_node_audio:
                        raise
                    logger.error(f"Failed to fetch static node audio {text}: {static_audio_err}")
                    audio_chunk = None
                if static_node_audio and audio_chunk is None:
                    # Cache miss or fetch failure: synthesize live so the node still speaks.
                    logger.info("Static node audio unavailable; synthesizing live from text")
                    meta_info["cached"] = False
                    await self._synthesize(create_ws_data_packet(meta_info["text"], meta_info=meta_info))
                    return
                logger.info("Sending preprocessed audio")
                self._stamp_cached_clip_text(meta_info)
                meta_info["format"] = audio_format
                meta_info["end_of_synthesizer_stream"] = True
                clip_message = create_ws_data_packet(audio_chunk, meta_info)
                if await self.tools["output"].handle(clip_message):
                    self.note_agent_audio_sent(clip_message)
                if static_node_audio:
                    # Sent directly rather than through the output loop, which is what marks a clip flushed.
                    self._turn_audio_flushed.set()
            else:
                if meta_info.get("message_category", None) == "filler":
                    logger.info(f"Getting {text} filler from local fs")
                    audio = await get_raw_audio_bytes(
                        f"{self.filler_preset_directory}/{text}.wav", local=True, is_location=True
                    )
                    yield_in_chunks = False
                    if not self.turn_based_conversation and self.task_config["tools_config"]["output"] != "default":
                        logger.info(f"Got to convert it to pcm")
                        audio_chunk = wav_bytes_to_pcm(resample(audio, format="wav", target_sample_rate=8000))
                        meta_info["format"] = "pcm"
                elif static_node_audio:
                    logger.info(f"Getting static node audio {text} from S3")
                    yield_in_chunks = False
                    try:
                        audio = await get_raw_audio_bytes(
                            text, self.assistant_name, "mp3", assistant_id=self.assistant_id, local=self.is_local
                        )
                        if audio is not None:
                            audio_chunk = await asyncio.to_thread(mp3_clip_to_wire, audio, self.__mulaw_wire())
                            meta_info["format"] = self.__wire_format()
                    except Exception as static_audio_err:
                        logger.error(f"Failed to prepare static node audio {text}: {static_audio_err}")
                    if audio_chunk is None:
                        # Cache miss or fetch/convert failure: synthesize live so the node still speaks.
                        logger.info("Static node audio unavailable; synthesizing live from text")
                        meta_info["cached"] = False
                        await self._synthesize(create_ws_data_packet(meta_info["text"], meta_info=meta_info))
                        return
                    self._stamp_cached_clip_text(meta_info)
                else:
                    start_time = time.perf_counter()
                    audio_chunk = self.preloaded_welcome_audio if self.preloaded_welcome_audio else None
                    if meta_info["text"] == "":
                        audio_chunk = None
                    logger.info(f"Time to get response from S3 {time.perf_counter() - start_time}")
                    if not self.buffered_output_queue.empty():
                        logger.info(f"Output queue was not empty and hence emptying it")
                        self.buffered_output_queue = asyncio.Queue()
                    meta_info["format"] = "pcm"
                    if "message_category" in meta_info and meta_info["message_category"] == "agent_welcome_message":
                        if audio_chunk is None:
                            logger.info(f"File doesn't exist in S3. Hence we're synthesizing it from synthesizer")
                            meta_info["cached"] = False
                            await self._synthesize(create_ws_data_packet(meta_info["text"], meta_info=meta_info))
                            return
                        else:
                            meta_info["is_first_chunk"] = True
                meta_info["end_of_synthesizer_stream"] = True
                if yield_in_chunks and audio_chunk is not None:
                    i = 0
                    number_of_chunks = math.ceil(len(audio_chunk) / 100000000)
                    logger.info(f"Audio chunk size {len(audio_chunk)}, chunk size {100000000}")
                    for chunk in yield_chunks_from_memory(audio_chunk, chunk_size=100000000):
                        self.__enqueue_chunk(chunk, i, number_of_chunks, meta_info)
                        i += 1
                elif audio_chunk is not None:
                    meta_info["chunk_id"] = 1
                    meta_info["is_first_chunk_of_entire_response"] = True
                    meta_info["is_final_chunk_of_entire_response"] = True
                    message = create_ws_data_packet(audio_chunk, meta_info)
                    self.buffered_output_queue.put_nowait(message)

        except Exception as e:
            traceback.print_exc()
            logger.error(f"Something went wrong {e}")

    async def _synthesize(self, message):
        meta_info = message["meta_info"]
        text = message["data"]
        if self.turn_based_conversation:
            # Text chat: whatever would have been spoken (static node, greeting, filler) is sent as text.
            spoken = meta_info.get("text") if meta_info.get("is_md5_hash") else text
            if spoken and str(spoken).strip():
                await self.tools["output"].handle(create_ws_data_packet(spoken, {**meta_info, "type": "text"}))
            return
        meta_info["type"] = "audio"
        meta_info["synthesizer_start_time"] = time.time()
        meta_info["tts_start_ms"] = round(
            meta_info["synthesizer_start_time"] * 1000 - self.conversation_start_init_ts, 2
        )
        try:
            if not self.conversation_ended and (
                "is_first_message" in meta_info
                and meta_info["is_first_message"]
                or self.interruption_manager.is_valid_sequence(message["meta_info"]["sequence_id"])
            ):
                is_welcome = meta_info.get("message_category") == "agent_welcome_message"
                if is_welcome or meta_info.get("sequence_id") not in (None, -1):
                    self._synthesis_awaiting_first_audio = True
                prerendered = meta_info.get("is_md5_hash") or meta_info.get("cached") is True
                if prerendered and self.expressive_tags and expression_tags.has_tags(meta_info.get("text") or ""):
                    # Audio rendered ahead of time skipped the tag conversion, so this line is spoken live instead.
                    text = message["data"] = meta_info["text"]
                    meta_info["is_md5_hash"], meta_info["cached"] = False, False
                if self.live_transcript and not meta_info["is_md5_hash"]:
                    self.live_transcript.reply_text(meta_info, text)
                if meta_info["is_md5_hash"]:
                    logger.info(
                        "sending preprocessed audio response to {}".format(
                            self.task_config["tools_config"]["output"]["provider"]
                        )
                    )
                    await self.__send_preprocessed_audio(meta_info, text)

                elif self.synthesizer_provider in SUPPORTED_SYNTHESIZER_MODELS.keys():
                    convert_to_request_log(
                        message=text,
                        meta_info=meta_info,
                        component=LogComponent.SYNTHESIZER,
                        direction=LogDirection.REQUEST,
                        model=self.synthesizer_provider,
                        engine=self.tools["synthesizer"].get_engine(),
                        run_id=self.run_id,
                    )
                    if "cached" in message["meta_info"] and meta_info["cached"] is True:
                        logger.info(f"Cached response and hence sending preprocessed text")
                        convert_to_request_log(
                            message=text,
                            meta_info=meta_info,
                            component=LogComponent.SYNTHESIZER,
                            direction=LogDirection.RESPONSE,
                            model=self.synthesizer_provider,
                            is_cached=True,
                            engine=self.tools["synthesizer"].get_engine(),
                            run_id=self.run_id,
                        )
                        await self.__send_preprocessed_audio(meta_info, get_md5_hash(text))
                    elif not await self.__replay_cached_reply(text, meta_info):
                        self.synthesizer_characters += len(text)
                        await self.tools["synthesizer"].push(message)
                else:
                    logger.info("other synthesizer models not supported yet")
            else:
                logger.info(
                    f"{message['meta_info']['sequence_id']} is not a valid sequence id and hence not synthesizing this"
                )

        except Exception as e:
            traceback.print_exc()
            logger.error(f"Error in synthesizer: {e}")
            self._turn_audio_flushed.set()

    ############################################################
    # Output handling
    ############################################################

    async def __send_first_message(self, message, voicemail_checked=False):
        meta_info = self.__get_updated_meta_info()
        sequence = meta_info.get("sequence", 0)
        next_task = self._get_next_step(sequence, "transcriber")
        await self._handle_transcriber_output(next_task, message, meta_info, voicemail_checked=voicemail_checked)
        self.interruption_manager.set_first_interim_for_immediate_response()

    def __call_is_ending(self):
        # A hangup or teardown lets the welcome finish first, so one can already be under way here.
        return (
            self.conversation_ended
            or self._end_of_conversation_in_progress
            or self._should_ignore_transcriber_input()
            or self._caller_disconnected()
        )

    async def __answer_speech_over_welcome(self):
        """Answer what the caller said over the welcome as one turn, unless it was a voicemail greeting."""
        # A sentence still going when the welcome ends: the transcriber ends it, forcing a final if its provider stalls.
        await self._welcome_sentence_ended.wait()
        judged, is_voicemail = self.transcriber_message, False
        try:
            if judged and not self.__call_is_ending():
                # Speech arriving while this runs still joins the held text, answered with it.
                is_voicemail = await self.voicemail_handler.check_now(
                    judged, self._held_welcome_meta or {}, WELCOME_SPEECH_VOICEMAIL_WAIT_S
                )
        finally:
            self._collecting_welcome_speech = False  # never left on, or every later turn would be held
        held, self.transcriber_message = self.transcriber_message, ""
        if not held or is_voicemail or self.__call_is_ending():
            return
        logger.info(f"Answering speech held over the welcome: {safe_log_text(held)}")
        try:
            # Words that arrived during the check were not judged; the turn's own background check covers them.
            await self.__send_first_message(held, voicemail_checked=held == judged)
        except Exception as e:
            # This task has no done-callback; unlogged, the caller would just get silence.
            logger.error(f"Answering speech held over the welcome failed: {e}", exc_info=True)

    """
    When the welcome message is playing we accumulate the transcript in the self.transcriber_message variable and once 
    the welcome message is completely played we send this transcript for further processing.
    """

    async def __handle_accumulated_message(self):
        logger.info("Setting up __handle_accumulated_message function")
        while True:
            if self.tools["input"].welcome_message_played():
                logger.info(f"Welcome message has been played")
                self.first_message_passing_time = time.time()
                if self.__opening_node_ends_call():
                    logger.info(f"Opening node {self.opening_node.get('id')!r} ends the call after its message")
                    # A barge-in that cancels the closing line is a fresh turn, not one more piece of held speech.
                    self._collecting_welcome_speech = False
                    await self.__hang_up_after_reply()
                elif self.answer_speech_over_welcome:
                    await self.__answer_speech_over_welcome()
                break

            await asyncio.sleep(0.1)
        self.handle_accumulated_message_task = None

    def __observe_tts_audio(self, message):
        try:
            self.tts_audio_monitor.observe(message["meta_info"], message.get("data"))
        except Exception as e:
            logger.warning(f"TTS audio monitor skipped a chunk: {e}")

    def __tts_audio_quality(self, chunk_marks):
        try:
            return self.tts_audio_monitor.summary(chunk_marks)
        except Exception as e:
            logger.warning(f"TTS audio monitor summary failed: {e}")
            return None

    def note_agent_audio_sent(self, message):
        """Open or extend the agent speaking window for audio handed to the caller, to its estimated playback end.
        Only real audio bytes count: BOS/EOS control packets are strings and fire before _synthesize() sets
        tts_start_ms, causing inversion."""
        sequence_id = message["meta_info"].get("sequence_id")
        if sequence_id is not None and isinstance(message.get("data"), bytes):
            if message["meta_info"].get("format") == "mp3":
                # The output handler times compressed audio as 0 s; its length comes from the MP3 frame headers.
                self.mark_event_meta_data.note_untimed_audio_queued(mp3_duration_s(message["data"]) or 0)
            self.interruption_manager.on_agent_speech_started(
                sequence_id, self.mark_event_meta_data.get_all_audio_playing_until()
            )

    # Currently this loop only closes in case of interruption
    # but it shouldn't be the case.
    async def __process_output_loop(self):
        try:
            while True:
                if self.tools["input"].welcome_message_played():
                    should_delay, sleep_duration = self.interruption_manager.should_delay_output(
                        self.tools["input"].welcome_message_played()
                    )
                    if should_delay:
                        await asyncio.sleep(sleep_duration)
                        continue
                else:
                    logger.info(f"Started transmitting at {time.time()}")

                message = await self.buffered_output_queue.get()

                if "end_of_conversation" in message["meta_info"]:
                    await self.__process_end_of_conversation()

                sequence_id = message["meta_info"].get("sequence_id")

                # agent_hangup audio must always reach Plivo regardless of interruption state.
                # If callee_speaking is stuck True (e.g. Deepgram false VAD with no SpeechFinal),
                # the WAIT loop would block the goodbye forever and the call would never end.
                is_hangup_message = message["meta_info"].get("message_category") == "agent_hangup"

                # Centralized tri-state decision loop (handles race condition + grace period)
                should_continue_outer_loop = False
                while True:
                    status = (
                        "SEND"
                        if is_hangup_message
                        else self.interruption_manager.get_audio_send_status(sequence_id, len(self.history))
                    )
                    # Only ever downgrades SEND → WAIT, so a real interruption (BLOCK) and the
                    # user-speaking grace (WAIT) keep priority, and a hangup is never delayed.
                    # No-op on every non-multilingual call: the gate is None and short-circuits.
                    if status == "SEND" and not is_hangup_message and self.__lid_playback_gate_holds(sequence_id):
                        status = "WAIT"
                    # A regenerated turn can restate what the caller just heard; speak it once.
                    if (
                        status == "SEND"
                        and not is_hangup_message
                        and self._duplicates_last_spoken_turn(sequence_id, message["meta_info"])
                    ):
                        status = "BLOCK"

                    if status == "SEND":
                        # Audio approved - send it
                        self.tools["input"].update_is_audio_being_played(True, AudioPlaybackReason.AUDIO_SENT)
                        self.response_in_pipeline = False
                        self._synthesis_awaiting_first_audio = False
                        sent = await self.tools["output"].handle(message)
                        # A reply whose audio never went out (caller hung up) never played; keep it out of history.
                        if sent:
                            if sequence_id is not None:
                                self._sent_audio_sequences.add(sequence_id)
                            if self.live_transcript:
                                self.live_transcript.reply_playing(message["meta_info"])
                            self._commit_staged_assistant_history(sequence_id)
                            self.__observe_tts_audio(message)
                        # Track when agent audio first starts flowing, fixed lines (sequence_id -1) included.
                        self.note_agent_audio_sent(message)
                        break  # Exit inner loop, audio sent

                    elif status == "BLOCK":
                        # Audio blocked (user speaking or invalid sequence) - discard
                        logger.info(f"Audio blocked: discarding message (sequence_id={sequence_id})")
                        if sequence_id is not None and sequence_id not in self._blocked_sequences:
                            self._blocked_sequences.add(sequence_id)
                            self.blocked_audio_events.append(
                                {
                                    "sequence_id": sequence_id,
                                    "ts_ms": round(time.time() * 1000 - self.conversation_start_init_ts, 2),
                                    "is_audio_playing": self.tools["input"].is_audio_being_played_to_user(),
                                    "response_in_pipeline": self.response_in_pipeline,
                                }
                            )
                        self._drop_staged_assistant_history(sequence_id, "output_blocked")
                        # Null byte (b'\x00') is the end-of-stream control signal, not audio.
                        # Always send it through handle() so the is_final_chunk post-mark is
                        # created and sent to Plivo. Without this, is_audio_being_played stays
                        # True forever because no final mark echo ever arrives.
                        if message["data"] == b"\x00":
                            await self.tools["output"].handle(message)
                        if message["meta_info"].get("end_of_llm_stream", False) or message["meta_info"].get(
                            "end_of_synthesizer_stream", False
                        ):
                            self._turn_audio_flushed.set()
                            # The entire LLM response was blocked — no audio will ever reach
                            # the SEND path that normally resets this flag. Clear it here so
                            # subsequent user speech is not permanently treated as an interruption.
                            self.response_in_pipeline = False
                            self._synthesis_awaiting_first_audio = False
                        should_continue_outer_loop = True
                        break  # Exit inner loop, skip to next message

                    elif status == "WAIT":
                        # Nothing clears callee_speaking if the turn's transcriber was retired
                        # mid-turn or never finalized, and the frame would be held for the call.
                        staleness = self.interruption_manager.user_speech_staleness_s()
                        if staleness > STUCK_AUDIO_GATE_RELEASE_S:
                            logger.warning(
                                f"Releasing stuck audio gate: callee_speaking held {staleness:.1f}s "
                                f"with no new speech (sequence_id={sequence_id})"
                            )
                            self.interruption_manager.on_user_speech_ended(update_utterance_time=False)
                            continue
                        # Grace period active - hold and retry
                        await asyncio.sleep(0.05)
                        # Continue inner loop to re-check status

                if should_continue_outer_loop:
                    continue

                # Signal that the turn's audio has been fully flushed to the output.
                # This is reached only in the SEND path (BLOCK path breaks before here),
                # so it is a reliable signal that a complete response was delivered.
                if message["meta_info"].get("end_of_llm_stream", False) or message["meta_info"].get(
                    "end_of_synthesizer_stream", False
                ):
                    self._turn_audio_flushed.set()
                    if message["meta_info"].get("end_of_synthesizer_stream", False):
                        _seq = message["meta_info"].get("sequence_id")
                        if _seq is not None:
                            self._agent_end_timestamps[_seq] = round(
                                time.time() * 1000 - self.conversation_start_init_ts, 2
                            )
                        # The speaking window ends at the playout estimate, not here: streaming ends well before playback.
                        self.interruption_manager.on_successful_response_delivered(sequence_id)
                        if (
                            self.__is_graph_agent()
                            and message["meta_info"].get("message_category", "") not in _NON_NODE_RESPONSE_CATEGORIES
                        ):
                            self.tools["llm_agent"].mark_first_response_delivered()
                    # Reset asked_if_user_is_still_there flag after any message except is_user_online_message
                    if message["meta_info"].get("message_category", "") != "is_user_online_message":
                        self.asked_if_user_is_still_there = False

                # # The below code is redundant in the case of telephony
                # if "is_final_chunk_of_entire_response" in message['meta_info'] and message['meta_info']['is_final_chunk_of_entire_response']:
                #     self.started_transmitting_audio = False
                #     logger.info("##### End of synthesizer stream")
                #
                #     if message['meta_info'].get('message_category', '') == 'agent_hangup':
                #         await self.__process_end_of_conversation()
                #         break
                #
                #     #If we're sending the message to check if user is still here, don't set asked_if_user_is_still_there to True
                #     if message['meta_info'].get('text', '') != self.check_user_online_message:
                #         self.asked_if_user_is_still_there = False
                #
                #     self.turn_id += 1
                #
                # # The below code is redundant in the case of telephony
                # if "is_first_chunk_of_entire_response" in message['meta_info'] and message['meta_info']['is_first_chunk_of_entire_response']:
                #     logger.info(f"First chunk stuff")
                #     self.started_transmitting_audio = True if "is_final_chunk_of_entire_response" not in message['meta_info'] else False
                #     self.consider_next_transcript_after = time.time() + self.duration_to_prevent_accidental_interruption
                #     self.__process_latency_data(message)
                # else:
                #     # Sleep until this particular audio frame is spoken only if the duration for the frame is atleast 500ms
                #     if duration > 0:
                #         logger.info(f"##### Sleeping for {duration} to maintain quueue on our side {self.sampling_rate}")
                #         await asyncio.sleep(duration - 0.030) #30 milliseconds less
                # if message['meta_info']['sequence_id'] != -1: #Making sure we only track the conversation's last transmitted timesatamp
                #     self.last_transmitted_timestamp = time.time()

                # try:
                #     logger.info(f"Updating Last transmitted timestamp to {str(self.last_transmitted_timestamp)}")
                # except Exception as e:
                #     logger.error(f'Error in printing Last transmitted timestamp: {str(e)}')

        except Exception as e:
            traceback.print_exc()
            logger.error(f"Error in processing message output: {str(e)}")

    async def _inject_and_run_llm(self, injected_message: str):
        # exclude_from_transcript, not exclude_from_llm: the nudge is the whole point for the
        # LLM, but the caller never spoke it, so it must not surface as a user turn.
        self.conversation_history.append_user(injected_message, exclude_from_transcript=True)
        meta_info = self.__get_updated_meta_info(
            {
                "io": self.tools["output"].get_provider(),
                "request_id": str(uuid.uuid4()),
                "cached": False,
                "format": self.task_config["tools_config"]["output"].get("format", "pcm"),
            }
        )
        # A re-prompt repeats the question on purpose; fresh, so the duplicate gate never silences it.
        self._pending_user_input = (meta_info.get("turn_id"), injected_message, True)
        self.response_in_pipeline = True
        task = asyncio.create_task(self._run_llm_task(create_ws_data_packet(injected_message, meta_info)))
        self.llm_task = task
        try:
            await task
        except asyncio.CancelledError:
            logger.info("Silence repeat generation cancelled by interruption")
            return

    def _trunk_transfer_ringing(self) -> bool:
        """A trunk transfer rings with the fork still attached; the media node ends the call if it fails."""
        return self.has_transfer and self._is_trunk_call() and not self._trunk_transfer_refused

    def _should_stall_hangup(self, audio_playing, time_since_last_spoken_ai_word, time_since_user_last_spoke):
        """Hang up when the call has made no forward progress at all: no audio playing and both
        sides silent past the hard cap. Runs above the audio/pipeline gate so it still applies
        when a pipeline flag is stuck (e.g. a hung LLM call). An agent's own hangup_after_silence
        wins over the hard cap when configured higher - this is insurance on top of that
        configured patience, not a replacement for it."""
        if self.hang_conversation_after <= 0:
            return False
        stall_timeout = max(self.hang_conversation_after, STALL_HANGUP_HARD_CAP_S)
        fires = (
            not audio_playing
            and time_since_last_spoken_ai_word > stall_timeout
            and time_since_user_last_spoke > stall_timeout
        )
        if fires:
            logger.debug(
                f"_should_stall_hangup: firing (ai_silent={time_since_last_spoken_ai_word:.1f}s "
                f"user_silent={time_since_user_last_spoke:.1f}s stall_timeout={stall_timeout}s)"
            )
        return fires

    def _note_caller_speech(self):
        """Restart the silence clock and the [silence] re-prompt budget: the caller spoke."""
        self.time_since_last_spoken_human_word = time.time()
        self._silence_repeats_sent = 0

    def _silence_reprompt_allowed(self):
        """Whether another [silence] re-prompt may go out since the caller last spoke."""
        if self.hang_conversation_after <= 0:
            return True  # no silence hangup to hand over to: a cap would leave the caller in dead air
        return self._silence_repeats_sent < self.max_silence_repeats or self.tools["llm_agent"].silence_exit_pending()

    def _s2s_tool_waits_in_silence(self) -> bool:
        """A tool is running on an s2s model that cannot speak a filler over it; the stall backstop still bounds it."""
        # Only tool tasks carry a call id; the goodbye watchdog and usage reporting share the set.
        tool_running = any(
            not task.done() and getattr(task, "s2s_call_id", None) is not None
            for task in getattr(self, "_s2s_tool_tasks", ())
        )
        return tool_running and not self.tools["s2s"].can_prompt_during_tool_call

    def _pipeline_busy(self, audio_playing):
        """True while the agent is speaking or about to: response_in_pipeline can read False in the gap between a response's synth push and its first audio chunk, so _synthesis_awaiting_first_audio covers it."""
        return audio_playing or self.response_in_pipeline or self._synthesis_awaiting_first_audio

    def compute_last_ai_audio_timestamp(self):
        """Most recent moment agent audio was still reaching the user.

        last_transmitted_timestamp only advances on a turn's final-chunk mark ack, so it stays
        frozen through a long turn and the watchdog scores a still-speaking agent as silent.
        The playout estimate covers that turn, and clamping it to now means the measured silence
        can only shrink, never grow, so this can delay a hangup but never cause an earlier one.

        Before the first ack there is no stamp, so silence runs from the moment the stream could
        first carry audio - the agent was not silent while the call was still being set up.
        """
        if self.stream_sid_ts:
            stream_ready = self.stream_sid_ts / 1000
        else:
            stream_ready = self.start_time + (self.welcome_message_delay or 0) / 1000
        return max(
            self.last_transmitted_timestamp or stream_ready,
            min(time.time(), self.mark_event_meta_data.get_audio_playing_until()),
        )

    async def __check_for_completion(self):
        logger.info(f"Starting task to check for completion")
        # Exotel, sip-trunk and trunk have no carrier-side stream timeout, so this is their only cap.
        # A chat session is not a call and is never capped.
        is_call = (
            self.is_web_based_call
            or self.task_config["tools_config"]["input"]["provider"] in SUPPORTED_INPUT_TELEPHONY_HANDLERS
            or self._is_trunk_call()
        )
        call_terminate = int((self.task_config.get("task_config") or {}).get("call_terminate") or 0) if is_call else 0
        # A call's own cap also covers a FreeSWITCH web call, which call_terminate doesn't; the lower one wins.
        call_cap = min((cap for cap in (call_terminate, self.max_call_seconds) if cap > 0), default=0)
        while True:
            await asyncio.sleep(2)

            if call_cap > 0 and not self.has_transfer and time.time() - self.start_time >= call_cap:
                logger.info(f"Hanging up: call reached its {call_cap}s length cap")
                self.hangup_detail = (
                    HangupReason.WEB_CALL_MAX_DURATION_REACHED
                    if self.is_web_based_call or not is_call
                    else HangupReason.MAX_DURATION_REACHED
                )
                await self.__process_end_of_conversation()
                break

            if self.hangup_triggered:
                if self.conversation_ended:
                    logger.info(f"Call hangup completed successfully")
                    break

                if self.hangup_triggered_at:
                    time_since_hangup = time.time() - self.hangup_triggered_at
                    if time_since_hangup > self.hangup_mark_event_timeout:
                        logger.warning(
                            f"Hangup mark event not received within {self.hangup_mark_event_timeout}s (waited {time_since_hangup:.1f}s), forcing conversation end"
                        )
                        # Set hangup_sent since mark event didn't arrive
                        if "output" in self.tools:
                            self.tools["output"].set_hangup_sent()
                        await self.__process_end_of_conversation()
                        break
                    else:
                        logger.info(
                            f"Waiting for hangup mark event ({time_since_hangup:.1f}s / {self.hangup_mark_event_timeout}s)"
                        )
                continue

            # Nothing below may fire mid-transfer: no synthetic turn over the ringback, no hangup.
            if self._trunk_transfer_ringing():
                continue

            # An in-flight LLM task (including a tool-call API request + follow-up generation
            # running inside it) means a response is still being produced even though
            # response_in_pipeline has flipped False after the filler audio. Treat that
            # window as busy so we don't synthesize "are you still there" over the
            # upcoming follow-up response, or repeat-after-silence over it either (both checks
            # below are gated on this). hang_conversation_after intentionally remains ungated so
            # a truly hung task still triggers the inactivity hangup - and so does the stall
            # backstop's own hard cap (_should_stall_hangup, below, does not look at this flag
            # at all): a tool call or s2s call that outlasts that cap with no audio playing can
            # still be read as no forward progress and hung up mid-tool. BOLNA-2563.
            has_pending_generation = (
                (self.llm_task is not None and not self.llm_task.done())
                or (self.execute_function_call_task is not None and not self.execute_function_call_task.done())
                or any(not task.done() for task in getattr(self, "_s2s_tool_tasks", ()))
            )

            time_since_last_spoken_ai_word = time.time() - self.compute_last_ai_audio_timestamp()
            time_since_user_last_spoke = (
                (time.time() - self.time_since_last_spoken_human_word)
                if self.time_since_last_spoken_human_word > 0
                else float("inf")
            )

            # Must run above the audio/pipeline gate below (see method docstring).
            if self._should_stall_hangup(
                audio_playing=self.tools["input"].is_audio_being_played_to_user(),
                time_since_last_spoken_ai_word=time_since_last_spoken_ai_word,
                time_since_user_last_spoke=time_since_user_last_spoke,
            ):
                logger.warning(
                    f"Stall backstop: no forward progress for {time_since_last_spoken_ai_word:.1f}s "
                    f"(audio_playing=False, has_pending_generation={has_pending_generation}, "
                    f"response_in_pipeline={self.response_in_pipeline}) - forcing hangup"
                )
                await self._hangup_after_goodbye(HangupReason.INACTIVITY_TIMEOUT)
                break

            # Draining audio needs no term here: every branch below is gated on
            # time_since_last_spoken_ai_word, which stays at 0 while the caller can still hear.
            if self._pipeline_busy(self.tools["input"].is_audio_being_played_to_user()):
                continue

            if (
                self.repeat_after_silence_seconds
                # An opening node arms its re-prompt before its message has played.
                and (self.opening_node is None or self.tools["input"].welcome_message_played())
                and time_since_last_spoken_ai_word > self.repeat_after_silence_seconds
                and time_since_user_last_spoke > self.repeat_after_silence_seconds
                and not self.response_in_pipeline
                and not has_pending_generation
                and self._silence_reprompt_allowed()
            ):
                self._silence_repeats_sent += 1
                if self._silence_repeats_sent == self.max_silence_repeats:
                    logger.info(f"Silence re-prompt cap reached ({self.max_silence_repeats})")
                await self._inject_and_run_llm(
                    f"[silence] User was silent for {self.repeat_after_silence_seconds} seconds"
                )
                continue

            if (
                self.hang_conversation_after > 0
                and time_since_last_spoken_ai_word > self.hang_conversation_after
                and time_since_user_last_spoke > self.hang_conversation_after
                and not self._s2s_tool_waits_in_silence()
            ):
                logger.info(
                    f"{time_since_last_spoken_ai_word} seconds since AI last spoke and {time_since_user_last_spoke} seconds since user last spoke, both exceed {self.hang_conversation_after}s timeout - hanging up"
                )
                await self._hangup_after_goodbye(HangupReason.INACTIVITY_TIMEOUT)
                break

            elif (
                time_since_last_spoken_ai_word > self.trigger_user_online_message_after
                and not self.asked_if_user_is_still_there
                and time_since_user_last_spoke > self.trigger_user_online_message_after
                and not has_pending_generation
            ):
                logger.info(
                    f"Asking if the user is still there (agent silent for {time_since_last_spoken_ai_word:.2f}s, user silent for {time_since_user_last_spoke:.2f}s)"
                )
                self.asked_if_user_is_still_there = True

                if self.check_if_user_online:
                    user_online_message = select_message_by_language(
                        self.check_user_online_message_config, self.language
                    )

                    if self.__is_s2s():
                        # The model owns the audio stream and there is no synthesizer to render
                        # this, so the path below would log speech the caller never hears.
                        await self.tools["s2s"].trigger_response(
                            instructions=f"Say exactly this, and nothing else: {user_online_message}"
                        )
                        self.conversation_history.append_assistant(user_online_message, exclude_from_llm=True)
                        continue

                    self.tools["input"].reset_response_heard_by_user()
                    # Clear what is still queued before the prompt goes out, or the clear cuts the prompt.
                    await self.tools["output"].handle_interruption()
                    # The clear wipes the marks of the audio it cut, so no echo resets this flag for them.
                    self.tools["input"].update_is_audio_being_played(
                        False, AudioPlaybackReason.SILENCE_HANGUP_INTERRUPT
                    )

                    meta_info = {
                        "io": self.tools["output"].get_provider(),
                        "request_id": str(uuid.uuid4()),
                        "cached": False,
                        "sequence_id": -1,
                        "format": "pcm",
                        "message_category": IS_USER_ONLINE_MESSAGE,
                        "end_of_llm_stream": True,
                    }
                    if not await self.__play_fixed_line_clip(user_online_message, meta_info):
                        await self._synthesize(create_ws_data_packet(user_online_message, meta_info=meta_info))
                    if self.user_online_message_in_llm_history:
                        # Tells the LLM why it asked, so a "yes" answers the check and the open question stays open.
                        self.conversation_history.append_user(
                            f"[silence] User was silent for {self.trigger_user_online_message_after} seconds",
                            exclude_from_transcript=True,
                        )
                    self.conversation_history.append_assistant(
                        user_online_message,
                        exclude_from_llm=not self.user_online_message_in_llm_history,
                        sequence_id=-1,
                        message_category="is_user_online_message",
                    )
                else:
                    # Just in case we need to clear messages sent before
                    await self.tools["output"].handle_interruption()
            else:
                logger.info(
                    f"Only {time_since_last_spoken_ai_word} seconds since last spoken time stamp and hence not cutting the phone call"
                )

    async def __check_for_backchanneling(self):
        while True:
            user_speaking_duration = self.interruption_manager.get_user_speaking_duration()
            if (
                self.interruption_manager.is_user_speaking()
                and user_speaking_duration > self.backchanneling_start_delay
            ):
                filename = random.choice(self.filenames)
                logger.info(f"Should send a random backchanneling words and sending them {filename}")
                audio = await get_raw_audio_bytes(
                    f"{self.backchanneling_audios}/{filename}", local=True, is_location=True
                )
                if not self.turn_based_conversation:
                    # backchannel wavs are 8kHz; web/freeswitch play raw PCM at the synth rate
                    # (self.sampling_rate, e.g. 24k) — sending them labeled 24k without upsampling
                    # plays ~3x fast. mulaw telephony (twilio/plivo/exotel) stays 8k.
                    # NB: the old `["output"] != "default"` compared a dict to a str (always True).
                    output_provider = (self.task_config["tools_config"].get("output") or {}).get("provider")
                    is_raw_pcm_output = self.is_web_based_call or output_provider == TelephonyProvider.FREESWITCH.value
                    target_rate = self.sampling_rate if is_raw_pcm_output else 8000
                    audio = resample(audio, target_sample_rate=target_rate, format="wav")
                    audio = wav_bytes_to_pcm(audio)
                await self.tools["output"].handle(create_ws_data_packet(audio, self.__get_updated_meta_info()))
            else:
                logger.info(
                    f"Callee isn't speaking and hence not sending or {user_speaking_duration} is not greater than {self.backchanneling_start_delay}"
                )
            await asyncio.sleep(self.backchanneling_message_gap)

    async def __first_message(self, timeout=10.0):
        logger.info(f"Executing the first message task")
        try:
            if self.is_web_based_call:
                logger.info("Sending agent welcome message for web based call")
                text = self.kwargs.get("agent_welcome_message", None)
                meta_info = {
                    "io": "default",
                    "message_category": "agent_welcome_message",
                    "stream_sid": self.stream_sid,
                    "request_id": str(uuid.uuid4()),
                    "cached": False,
                    "sequence_id": -1,
                    "format": self.task_config["tools_config"]["output"]["format"],
                    "text": text,
                    "end_of_llm_stream": True,
                }
                self.stream_sid_ts = time.time() * 1000
                if text and text.strip():
                    self.conversation_history.append_welcome_message(text)
                await self._synthesize(create_ws_data_packet(text, meta_info=meta_info))
                return

            start_time = asyncio.get_running_loop().time()
            logger.info("Waiting for stream_sid before sending the first message")
            while True:
                elapsed_time = asyncio.get_running_loop().time() - start_time
                if elapsed_time > timeout:
                    await self.__process_end_of_conversation()
                    logger.warning("Timeout reached while waiting for stream_sid")
                    break

                if not self.stream_sid and not self.default_io:
                    stream_sid = self.tools["input"].get_stream_sid()
                    if stream_sid is not None:
                        self.stream_sid_ts = time.time() * 1000
                        logger.info(f"Got stream sid and hence sending the first message {stream_sid}")
                        self.stream_sid = stream_sid
                        text = self.kwargs.get("agent_welcome_message", None)
                        meta_info = {
                            "io": self.tools["output"].get_provider(),
                            "message_category": "agent_welcome_message",
                            "stream_sid": stream_sid,
                            "request_id": str(uuid.uuid4()),
                            "cached": True,
                            "sequence_id": -1,
                            "format": self.task_config["tools_config"]["output"]["format"],
                            "text": text,
                            "end_of_llm_stream": True,
                        }
                        if text and text.strip():
                            self.conversation_history.append_welcome_message(text)
                        if self.turn_based_conversation:
                            meta_info["type"] = "text"
                            bos_packet = create_ws_data_packet("<beginning_of_stream>", meta_info)
                            await self.tools["output"].handle(bos_packet)
                            await self.tools["output"].handle(create_ws_data_packet(text, meta_info))
                            eos_packet = create_ws_data_packet("<end_of_stream>", meta_info)
                            await self.tools["output"].handle(eos_packet)
                        else:
                            await self._synthesize(create_ws_data_packet(text, meta_info=meta_info))
                        break
                    else:
                        await asyncio.sleep(0.01)
                elif self.default_io:
                    logger.info(f"Shouldn't record")
                    # meta_info={'io': 'default', 'is_first_message': True, "request_id": str(uuid.uuid4()), "cached": True, "sequence_id": -1, 'format': 'wav'}
                    # await self._synthesize(create_ws_data_packet(self.kwargs['agent_welcome_message'], meta_info= meta_info))
                    break

        except Exception as e:
            logger.error(f"Exception in __first_message {str(e)}")

    def _init_variables(self, init_context):
        """The init's variables the call does not already have; it never sets a call id."""
        kept = self.context_data["recipient_data"].keys() | SERVER_OWNED_CALL_IDENTIFIERS | {"execution_id"}
        ignored = sorted(name for name in init_context if name in kept)
        if ignored:
            logger.warning(f"Ignoring init variables the call already has: {ignored}")
        return {name: value for name, value in init_context.items() if name not in kept}

    async def handle_init_event(self, init_meta_data):
        """
        This function is used to handle the init event which we get from the client side in the case of web calling.

        Args:
            init_meta_data: This consists of the metadata which has been sent via the client. It would consist of the
            context data which needs to be injected in the prompt.
        """
        try:
            logger.info(f"handle_init_event has been triggered with metadata fields {field_names(init_meta_data)}")
            # The client may send init with no meta_data or no context_data, and a call can start
            # with no context_data at all (the local quickstart passes None). Indexing any of them
            # raised here, which skipped the welcome below and left the call silent.
            init_context = (init_meta_data or {}).get("context_data") or {}
            if not isinstance(self.context_data, dict):
                self.context_data = {}
            if not isinstance(self.context_data.get("recipient_data"), dict):
                self.context_data["recipient_data"] = {}
            if isinstance(init_context, dict):
                self.context_data["recipient_data"] = {
                    **self._init_variables(init_context),
                    **self.context_data["recipient_data"],
                }
            logger.info(f"Context data updated, recipient fields {field_names(self.context_data['recipient_data'])}")

            # A graph agent has no system_prompt in its prompts.
            if "system_prompt" in self.prompts:
                self.prompts["system_prompt"] = update_prompt_with_context(
                    self.prompts["system_prompt"], self.context_data
                )

            if self.system_prompt["content"]:
                system_prompt = self.system_prompt["content"]
                system_prompt = update_prompt_with_context(system_prompt, self.context_data)
                self.system_prompt["content"] = system_prompt
                self.conversation_history.update_system_prompt(system_prompt)

            if self.call_hangup_message_config and self.context_data:
                if isinstance(self.call_hangup_message_config, dict):
                    self.call_hangup_message_config = {
                        lang: update_prompt_with_context(msg, self.context_data)
                        for lang, msg in self.call_hangup_message_config.items()
                    }
                else:
                    self.call_hangup_message_config = update_prompt_with_context(
                        self.call_hangup_message_config, self.context_data
                    )

            agent_welcome_message = self.kwargs.get("agent_welcome_message", "")

            agent_welcome_message = update_prompt_with_context(agent_welcome_message, self.context_data)
            logger.info(f"Updated agent welcome message after context data replacement - {agent_welcome_message}")
            self.kwargs["agent_welcome_message"] = agent_welcome_message
            if len(self.conversation_history) == 2 and agent_welcome_message:
                self.conversation_history.update_welcome_message(agent_welcome_message)

            await self.tools["output"].send_init_acknowledgement()
        except Exception as e:
            logger.error(f"Error occurred in handling init event - {e}")
        finally:
            # Always greet: transcripts are held until the welcome plays, so a call that never
            # starts it stays silent and ignores the caller.
            if self.first_message_task is None:
                self.first_message_task = asyncio.create_task(self.__first_message())

    ########################
    # Speech-to-speech conversation
    ########################

    def _s2s_telephony_provider(self):
        """Carrier behind the media stream, or None for browser and playground legs."""
        if self.turn_based_conversation or self.is_web_based_call:
            return None
        provider = self.task_config["tools_config"]["input"]["provider"]
        return provider if provider in SUPPORTED_INPUT_TELEPHONY_HANDLERS else None

    def _s2s_is_carrier_leg(self):
        return self._s2s_telephony_provider() is not None

    def _s2s_input_format(self):
        """Format of the caller audio arriving on audio_queue.

        Reads the same TelephonyProvider.mulaw_values() the transcribers use, so a carrier
        that streams linear16 (plivo, exotel, vobiz) is not decoded as mu-law. Browser and
        playground legs carry linear PCM at 16k.
        """
        provider = self._s2s_telephony_provider()
        if provider is None:
            return s2s_events.AudioFormat(s2s_events.AudioEncoding.PCM, 16000)
        if provider in TelephonyProvider.mulaw_values():
            return s2s_events.AudioFormat(s2s_events.AudioEncoding.MULAW, 8000)
        return s2s_events.AudioFormat(s2s_events.AudioEncoding.PCM, 8000)

    def _s2s_output_format(self):
        """Format the output handler expects.

        Not the mirror of the input: plivo accepts mu-law while streaming linear16 up, and
        a web call sends 16k up but plays 24k back, so the two legs resolve separately.
        """
        if self._s2s_is_carrier_leg():
            return s2s_events.AudioFormat(s2s_events.AudioEncoding.MULAW, 8000)
        return s2s_events.AudioFormat(s2s_events.AudioEncoding.PCM, self.sampling_rate)

    def _build_s2s_provider(self):
        system_prompt = self.system_prompt
        if isinstance(system_prompt, dict):
            system_prompt = system_prompt.get("content", "")

        tools = self.kwargs.get("api_tools", {}).get("tools") or []
        if isinstance(tools, str):
            tools = json.loads(tools)

        api_key = self.kwargs.get("s2s_key") or os.getenv(
            "GOOGLE_API_KEY" if self.s2s_provider_name == S2SProvider.GEMINI_LIVE.value else "OPENAI_API_KEY"
        )
        # mode="json" so enum fields (reasoning_effort) reach the provider as plain strings.
        options = self.s2s.provider_config.model_dump(exclude_none=True, mode="json")
        options.pop("model")
        voice = options.pop("voice")
        return SUPPORTED_S2S_PROVIDERS[self.s2s_provider_name](
            system_prompt=system_prompt or "",
            voice=voice,
            model=self.s2s_model,
            api_key=api_key,
            tools=tools,
            **options,
        )

    async def _run_s2s_conversation(self):
        s2s = self._build_s2s_provider()
        self.tools["s2s"] = s2s
        self._s2s_input = self._s2s_input_format()
        self._s2s_output = self._s2s_output_format()
        self._s2s_tool_tasks = set()
        self._s2s_hangup_after_response = False
        self._s2s_pending_results = 0
        self._s2s_welcome_gate_ms = self.s2s.welcome_audio_gate_ms
        self._s2s_welcome_sent = False
        self._s2s_started_at = time.time()
        self._s2s_agent_speaking = False
        self._s2s_turn_seq = 0
        # Whether the open response has sent audio; only one that did moves _s2s_turn_seq on.
        self.s2s_response_spoke = False
        # The greeting is the call's first response, spoken or not: once that closes, nothing is tagged the welcome.
        self.s2s_first_response_closed = False
        # The sequence id of the response whose audio is out: a barge-in after it played can close it, moving
        # _s2s_turn_seq on, before its own end arrives.
        self.s2s_speaking_sequence_id = 0
        self._s2s_playout_until = 0.0
        s2s.set_sequence_id_source(lambda: self._s2s_turn_seq)

        logger.info(f"S2S connecting | provider={self.s2s_provider_name} model={self.s2s_model}")
        try:
            await s2s.connect()
        except asyncio.CancelledError:
            # CancelledError is a BaseException, so it skips the handler below and run()
            # swallows it, leaving a call torn down mid-handshake with no error recorded.
            logger.error(
                f"S2S connect cancelled after {round((time.time() - self._s2s_started_at) * 1000)}ms | "
                f"provider={self.s2s_provider_name} model={self.s2s_model}"
            )
            raise
        except Exception as e:
            logger.error(
                f"S2S connect failed after {round((time.time() - self._s2s_started_at) * 1000)}ms | "
                f"provider={self.s2s_provider_name} model={self.s2s_model} error={type(e).__name__}: {e}"
            )
            await self._report_provider_health(
                "s2s", self.s2s_provider_name, self.s2s_model, False, phase="connect", blocking=True
            )
            self.hangup_detail = HangupReason.S2S_ERROR
            raise LLMError(str(e), provider=self.s2s_provider_name, model=self.s2s_model)

        logger.info(
            f"S2S conversation started | provider={self.s2s_provider_name} model={self.s2s_model} "
            f"leg_in={self._s2s_input.encoding.value}@{self._s2s_input.sample_rate} "
            f"leg_out={self._s2s_output.encoding.value}@{self._s2s_output.sample_rate} "
            f"model_in={s2s.input_sample_rate} model_out={s2s.output_sample_rate}"
        )

        welcome = (self.kwargs.get("agent_welcome_message") or "").strip()
        if welcome and not self.turn_based_conversation and not self.is_web_based_call:
            # The output handler drops every packet until it holds the stream id, so a
            # greeting sent before that loses its opening words.
            try:
                await asyncio.wait_for(self._s2s_stream_ready.wait(), timeout=S2S_STREAM_SID_TIMEOUT_S)
            except asyncio.TimeoutError:
                logger.warning("S2S: no stream_sid before the greeting, skipping it")
                welcome = ""

        if welcome:
            # Gate clock starts with the greeting: a connect can take longer than the gate
            # itself, so timing it from before connect leaves no barge-in protection.
            self._s2s_started_at = time.time()
            self._s2s_welcome_sent = True
            await s2s.trigger_response(
                instructions=f"Open the conversation by saying exactly this, and nothing else: {welcome}"
            )

        self.output_task = asyncio.create_task(self._s2s_output_loop())
        self.hangup_task = asyncio.create_task(self.__check_for_completion())
        if self.conversation_config.get("dtmf_enabled", False):
            self.tools["input"].is_dtmf_active = True
            self.dtmf_task = asyncio.create_task(self._s2s_dtmf_loop())

        loops = [
            asyncio.create_task(self._s2s_audio_ingest_loop()),
            asyncio.create_task(self._s2s_event_loop()),
        ]
        try:
            # Either loop finishing ends the call. Waiting on both would park here: a
            # provider that has stopped being spoken to sends nothing to wake its reader.
            done, _ = await asyncio.wait(loops, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except asyncio.CancelledError:
            pass
        finally:
            self.conversation_ended = True
            # A tool result landing after the hangup would have the model answer, and bill, a caller who has gone.
            for task in list(self._s2s_tool_tasks):
                task.cancel()
            event_loop = loops[1]
            if s2s.has_open_turn() and not event_loop.done():
                # Gemini closes a turn, and reports its usage, only once it assumes the audio has
                # played out, so the event loop reads on until then rather than drop the turn's cost.
                ended_at = time.time()
                try:
                    while not event_loop.done():
                        deadline = min(
                            max(self._s2s_playout_until, ended_at) + S2S_TURN_CLOSE_GRACE_S,
                            ended_at + S2S_TURN_CLOSE_MAX_WAIT_S,
                        )
                        if deadline <= time.time():
                            break
                        await asyncio.wait({event_loop}, timeout=deadline - time.time())
                except asyncio.CancelledError:
                    pass  # as above: a cancel ends the call, it must not skip recording it
                self._s2s_hangup_wait_s = time.time() - ended_at
                if not s2s.has_open_turn():
                    outcome = "turn ended"
                elif event_loop.done():
                    outcome = "stream ended with the turn open"
                elif self._s2s_hangup_wait_s >= S2S_TURN_CLOSE_MAX_WAIT_S:
                    outcome = "cap reached"
                else:
                    outcome = "audio plus grace ran out"
                logger.info(f"S2S hangup wait {self._s2s_hangup_wait_s:.2f}s: {outcome}")
                if event_loop.done() and not event_loop.cancelled() and event_loop.exception():
                    logger.error(f"S2S event loop failed while the last turn closed: {event_loop.exception()!r}")
            for task in loops:
                task.cancel()
            if self._s2s_tool_tasks:
                await asyncio.gather(*self._s2s_tool_tasks, return_exceptions=True)
            await asyncio.gather(*loops, return_exceptions=True)
            # The provider finalises the caller's words only when the model answers, which it now never will.
            for event in s2s.close_caller_utterance():
                if isinstance(event, s2s_events.InputTranscript) and event.content:
                    self.user_spoke = True
                    self.conversation_history.append_user(event.content)
            # A turn the caller hung up on (often the welcome) never completes, which is where it is recorded.
            transcript, usage = s2s.take_unfinished_turn()
            if transcript:
                self.conversation_history.append_assistant(transcript)
                if usage:
                    logger.info(
                        f"S2S agent (cut off): {transcript[:200]} | tokens in={usage.input_tokens} out={usage.output_tokens}"
                    )
                else:
                    # Billing prices s2s turns from reported tokens only, so this turn bills nothing.
                    logger.warning(f"S2S agent (cut off) before the provider reported usage: {transcript[:200]}")
            self._s2s_record_turn(transcript, usage)
            await s2s.disconnect()
        logger.info("S2S conversation completed")

    async def _hangup_after_goodbye(self, reason) -> None:
        """End the call, letting an s2s model speak the configured goodbye first.

        process_call_hangup cannot do this itself: the post-response hangup it would arm
        routes straight back into it, so the second entry hits the in-progress guard and
        the call never ends. Arming it here lets the model finish the goodbye and the
        ordinary end-of-turn path close the call exactly once.
        """
        self.hangup_detail = reason
        message = self.call_hangup_message if not self.voicemail_handler.detected else ""
        if self.__is_s2s() and message and message.strip():
            self._s2s_hangup_after_response = True
            await self.tools["s2s"].trigger_response(instructions=f"Say exactly this, and nothing else: {message}")
            # Our caller stops watching the call once this returns.
            self._s2s_track_task(asyncio.create_task(self._s2s_hangup_if_goodbye_never_comes()))
            return
        await self.process_call_hangup()

    async def _s2s_hangup_if_goodbye_never_comes(self) -> None:
        """Close the call if the armed goodbye never arrives."""
        await asyncio.sleep(S2S_GOODBYE_TIMEOUT_S)
        if self._s2s_hangup_after_response and not self.conversation_ended:
            logger.warning(f"S2S goodbye not delivered in {S2S_GOODBYE_TIMEOUT_S}s, hanging up without it")
            self._s2s_hangup_after_response = False
            await self.process_call_hangup()

    def _s2s_track_task(self, task, call_id=None) -> None:
        """Hold a reference to a background task and surface its failure.

        A bare discard callback drops the exception along with the task, so a tool result
        that never reached the model looked exactly like one that succeeded.
        """
        task.s2s_call_id = call_id
        self._s2s_tool_tasks.add(task)
        task.add_done_callback(self._s2s_on_task_done)

    def _s2s_on_task_done(self, task) -> None:
        self._s2s_tool_tasks.discard(task)
        call_id = getattr(task, "s2s_call_id", None)
        if call_id is not None:
            self.tools["s2s"].tool_call_finished(call_id)
        if task.cancelled():
            return
        exception = task.exception()
        if exception is not None:
            logger.error(
                f"S2S background task failed | call_id={getattr(task, 's2s_call_id', None)} "
                f"error={type(exception).__name__}: {exception}"
            )

    def _s2s_extend_playout(self, chunk: bytes) -> None:
        """Advance the estimate of when the caller will have heard everything sent so far."""
        duration = calculate_audio_duration(
            len(chunk), self._s2s_output.sample_rate, format=self._s2s_output.encoding.value
        )
        self._s2s_playout_until = max(self._s2s_playout_until, time.time()) + duration

    def _s2s_agent_has_floor(self) -> bool:
        """Whether the caller is still hearing the agent.

        The model finishes generating a turn seconds before its audio finishes playing, so
        the generation window alone would miss barge-ins over the tail of a response.
        """
        return time.time() < self._s2s_playout_until

    def _s2s_within_welcome_gate(self):
        # No greeting means no echo of one to guard against, so the caller is never gated.
        return self._s2s_welcome_sent and (time.time() - self._s2s_started_at) * 1000 < self._s2s_welcome_gate_ms

    async def _s2s_audio_ingest_loop(self):
        """Caller audio to the model, resampled to whatever rate the provider declares."""
        s2s = self.tools["s2s"]
        sent = discarded = 0
        while not self.conversation_ended:
            try:
                message = await asyncio.wait_for(self.audio_queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue

            data = message.get("data")
            if data is None:
                if message.get("meta_info", {}).get("eos"):
                    logger.info(f"S2S ingest: EOS received | sent={sent} discarded={discarded}")
                    # The provider goes quiet once audio stops, so the event loop would park
                    # on its socket forever unless the hangup is published here.
                    self.conversation_ended = True
                    break
                continue

            # The agent's own greeting would otherwise echo back and trip the provider's VAD.
            if self._s2s_within_welcome_gate():
                discarded += 1
                continue

            # Same gate the transcriber path uses: no answering over a handed-off call.
            if self._should_ignore_transcriber_input():
                discarded += 1
                continue

            pcm = ulaw_to_pcm(data) if self._s2s_input.encoding is s2s_events.AudioEncoding.MULAW else data
            if self._s2s_input.sample_rate != s2s.input_sample_rate:
                pcm = resample(
                    pcm, s2s.input_sample_rate, format="pcm", original_sample_rate=self._s2s_input.sample_rate
                )

            try:
                await s2s.send_audio(pcm)
            except Exception as e:
                logger.error(f"S2S ingest: send_audio failed, ending conversation: {e}")
                self.conversation_ended = True
                break
            sent += 1
        logger.info(f"S2S ingest loop exited | sent={sent} discarded={discarded}")

    async def _s2s_event_loop(self):
        s2s = self.tools["s2s"]
        async for event in s2s.receive_events():
            if self.conversation_ended:
                # The caller is gone but the turn on air is still billed, so read on to its close.
                if isinstance(event, s2s_events.AudioDelta):
                    self._s2s_extend_playout(self._s2s_encode_output(event.data))
                elif isinstance(event, s2s_events.InputTranscript) and event.is_final and event.content:
                    self.user_spoke = True
                    self.conversation_history.append_user(event.content)
                elif isinstance(event, s2s_events.TranscriptDelta) and event.is_final and event.content:
                    self.conversation_history.append_assistant(event.content)
                elif isinstance(event, s2s_events.S2SError):
                    logger.error(f"S2S error after the call ended: {event.message} (code={event.code})")
                elif isinstance(event, s2s_events.Interrupted):
                    # The barge-in stopped the model, so nothing more is coming; teardown takes any usage already sent.
                    break
                elif isinstance(event, s2s_events.ResponseDone):
                    logger.info(f"S2S turn closed after the call ended: {event.transcript[:200]} | usage={event.usage}")
                    self._s2s_record_turn(event.transcript, event.usage)
                    break
                continue

            if isinstance(event, s2s_events.AudioDelta):
                # Late audio of a cancelled response plays as before but opens no turn of its own.
                if not event.from_cancelled_response:
                    self.s2s_response_spoke = True
                if not self._s2s_agent_speaking and not event.from_cancelled_response:
                    self._s2s_agent_speaking = True
                    self.s2s_speaking_sequence_id = self._s2s_turn_seq
                chunk = self._s2s_encode_output(event.data)
                self._s2s_extend_playout(chunk)
                if not event.from_cancelled_response:
                    self.interruption_manager.on_agent_speech_started(self._s2s_turn_seq, self._s2s_playout_until)
                await self.buffered_output_queue.put({"data": chunk, "meta_info": self._s2s_meta()})
                self.last_transmitted_timestamp = time.time()

            elif isinstance(event, s2s_events.TranscriptDelta):
                if event.is_final and event.content:
                    logger.info(f"S2S agent: {event.content[:200]}")
                    self.conversation_history.append_assistant(event.content)

            elif isinstance(event, s2s_events.InputTranscript):
                if event.is_final and event.content:
                    logger.info(f"S2S caller: {event.content[:200]}")
                    self.user_spoke = True
                    self.conversation_history.append_user(event.content)
                    self._note_caller_speech()
                    # Cleared here rather than in the output loop: the prompt's audio is not
                    # distinguishable from any other turn, but the caller answering is.
                    self.asked_if_user_is_still_there = False

            # The caller's times come from the provider's speech events: a final transcript can land after the reply began.
            elif isinstance(event, s2s_events.SpeechStarted):
                self.interruption_manager.on_user_speech_started(event.user_start_ts_wall)

            elif isinstance(event, s2s_events.SpeechStopped):
                self.interruption_manager.on_user_speech_ended(user_stop_ts_wall=event.user_stop_ts_wall)

            elif isinstance(event, s2s_events.FunctionCall):
                self._s2s_track_task(asyncio.create_task(self._s2s_execute_tool(event)), call_id=event.call_id)

            elif isinstance(event, s2s_events.Interrupted):
                # The provider dropped the response whatever the gate decides; Gemini sends no turn end for it.
                self.s2s_close_response()
                if self._s2s_within_welcome_gate():
                    continue
                # The provider reports every speech start here, so this is only a barge-in
                # when the agent still had the floor. InterruptionManager is accounting only:
                # the provider's VAD has already stopped generating, so nothing decided here
                # can give the agent the floor back. Barge-in sensitivity is tuned provider-side.
                self.interruption_manager.on_user_speech_started()
                # A speech start refreshes liveness, barge-in or not.
                self._note_caller_speech()
                if self._s2s_agent_has_floor():
                    logger.info("S2S: caller barged in, dropping queued audio")
                    self.interruption_manager.on_interruption_triggered()
                    self._s2s_agent_speaking = False
                self._s2s_playout_until = 0.0
                await self._s2s_drop_queued_audio()

            elif isinstance(event, s2s_events.ResponseDone):
                await self._s2s_finish_turn(event)

            elif isinstance(event, s2s_events.SessionReady):
                await self._report_provider_health(
                    "s2s", self.s2s_provider_name, self.s2s_model, True, event.connection_time_ms, phase="connect"
                )

            elif isinstance(event, s2s_events.SessionExpiring):
                logger.info(f"S2S session expiring in {event.time_left_ms}ms, provider will resume it")

            elif isinstance(event, s2s_events.SessionResumed):
                logger.info(f"S2S session resumed in {event.reconnect_ms:.0f}ms")
                await self._report_provider_health(
                    "s2s", self.s2s_provider_name, self.s2s_model, True, event.reconnect_ms, phase="connect"
                )

            elif isinstance(event, s2s_events.FunctionCallCancelled):
                logger.info(f"S2S: provider cancelled tool calls {event.call_ids}")
                # The provider has discarded these ids. Letting the task run would fire a
                # real side effect and then answer a call_id the model no longer knows.
                for task in list(self._s2s_tool_tasks):
                    if getattr(task, "s2s_call_id", None) in event.call_ids:
                        task.cancel()

            elif isinstance(event, s2s_events.S2SError):
                logger.error(f"S2S error: {event.message} (code={event.code})")
                if event.fatal:
                    await self._report_provider_health(
                        "s2s", self.s2s_provider_name, self.s2s_model, False, blocking=True
                    )
                    self.hangup_detail = HangupReason.S2S_ERROR
                    raise LLMError(event.message, provider=self.s2s_provider_name, model=self.s2s_model)

    def _s2s_encode_output(self, pcm):
        s2s = self.tools["s2s"]
        if self._s2s_output.sample_rate != s2s.output_sample_rate:
            pcm = resample(pcm, self._s2s_output.sample_rate, format="pcm", original_sample_rate=s2s.output_sample_rate)
        return pcm_to_ulaw(pcm) if self._s2s_output.encoding is s2s_events.AudioEncoding.MULAW else pcm

    def _s2s_meta(self, **extra):
        meta = {
            # DefaultOutputHandler.handle indexes meta_info["type"] before anything else and
            # swallows the KeyError by closing itself, silencing the whole browser leg.
            "type": "audio",
            "io": self.tools["output"].get_provider() if not self.default_io else "default",
            "sequence_id": -1,
            "format": self._s2s_output.encoding.value,
        }
        if self._s2s_hangup_after_response:
            meta["message_category"] = "agent_hangup"
        elif self._s2s_welcome_sent and not self.s2s_first_response_closed:
            # The model speaks the greeting itself, so nothing else marks it. The output
            # handlers stamp welcome_message_sent_ts off this, which time_to_first_audio reads.
            meta["message_category"] = "agent_welcome_message"
        meta.update(extra)
        return meta

    async def _s2s_drop_queued_audio(self):
        if "output" in self.tools:
            await self.tools["output"].handle_interruption()
        # handle_interruption clears the pending final-chunk mark, and that mark's echo is
        # the only thing that would otherwise flip this flag back off.
        self.tools["input"].update_is_audio_being_played(False, AudioPlaybackReason.S2S_DROP_QUEUED)
        while not self.buffered_output_queue.empty():
            try:
                self.buffered_output_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    def s2s_close_response(self) -> None:
        """The open response is over. Only one the caller heard takes a sequence id of its own: a tool call's
        silent response shares the id of the reply that follows it, as its latency row and audio do."""
        self.s2s_first_response_closed = True
        if self.s2s_response_spoke:
            self._s2s_turn_seq += 1
            self.s2s_response_spoke = False

    def _s2s_record_turn(self, transcript, usage):
        """Meter one model turn and write the request log that billing prices the call from."""
        if usage and self.task_id == 0 and self.on_turn_usage:
            self._s2s_track_task(
                asyncio.create_task(self.on_turn_usage(usage.input_tokens, usage.output_tokens, usage.cached_tokens))
            )

        if transcript or usage:
            # A turn whose usage never arrived must stay distinguishable from one that spent
            # nothing: zeros would stamp it api_reported and billing would trust that.
            split = (usage or s2s_events.S2SUsage()).modality_split()
            convert_to_request_log(
                transcript,
                {"request_id": self.task_id, "sequence_id": -1, "s2s_usage": split},
                model=self.s2s_model,
                component=LogComponent.S2S,
                direction=LogDirection.RESPONSE,
                is_cached=False,
                run_id=self.run_id,
                input_tokens=usage.input_tokens if usage else None,
                output_tokens=usage.output_tokens if usage else None,
                cached_tokens=usage.cached_tokens if usage else None,
            )

    async def _s2s_finish_turn(self, event):
        if self._s2s_agent_speaking:
            # A turn that produced audio and ran to completion is the agent recovering
            # from whatever interrupted the previous one; a cancelled one is not.
            if not event.cancelled:
                self.interruption_manager.on_successful_response_delivered(self.s2s_speaking_sequence_id)
            self._s2s_agent_speaking = False
        self.s2s_close_response()

        self._s2s_record_turn(event.transcript, event.usage)

        # The end-of-stream sentinel makes the output handler emit its final mark, which is
        # how the hangup path learns the audio actually reached the caller.
        await self.buffered_output_queue.put(
            {
                "data": b"\x00",
                "meta_info": self._s2s_meta(end_of_llm_stream=True, end_of_synthesizer_stream=True),
            }
        )

        if self._s2s_hangup_after_response:
            self._s2s_hangup_after_response = False
            # _hangup_after_goodbye already stamped its own reason before arming this.
            if self.hangup_detail is None:
                self.hangup_detail = HangupReason.END_CALL_TOOL
            await self.process_call_hangup()

    async def _s2s_output_loop(self):
        while not self.conversation_ended:
            try:
                message = await asyncio.wait_for(self.buffered_output_queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue

            try:
                self.tools["input"].update_is_audio_being_played(True, AudioPlaybackReason.S2S_AUDIO_SENT)
                await self.tools["output"].handle(message)
            except Exception as e:
                # Nothing re-creates this task, so exiting leaves the caller in silence.
                logger.error(f"S2S output loop error, dropped one packet: {e}")

    async def _s2s_dtmf_loop(self):
        """Forward carrier keypad digits to the model as text; no provider sees our media leg."""
        while not self.conversation_ended:
            digits = await self.queues["dtmf"].get()
            logger.info(f"S2S DTMF collected: {digits}")
            ts_ms = round(time.time() * 1000 - self.conversation_start_init_ts, 2)
            for digit in digits:
                self.dtmf_events.append({"digit": digit, "ts_ms": ts_ms})
            try:
                await self.tools["s2s"].send_dtmf(digits)
            except NotImplementedError:
                logger.warning(f"{self.s2s_provider_name} cannot accept DTMF; digits dropped")
            except Exception as e:
                logger.error(f"S2S DTMF forward failed: {e}")

    async def _s2s_execute_tool(self, event):
        s2s = self.tools["s2s"]
        meta_info = {"request_id": self.task_id, "sequence_id": -1, "turn_id": None}
        tools_params = self.kwargs.get("api_tools", {}).get("tools_params", {}) or {}
        tool_name = resolve_tool_name(event.name, tools_params)
        params = tools_params.get(tool_name, {}) or {}
        try:
            args = json.loads(event.arguments or "{}")
        except ValueError:
            args = {}
        args = with_own_call_ids(args, params.get("param"), partial(_own_call_id, self))

        logger.info(f"S2S tool call: {tool_name} arg_names={field_names(args)}")
        convert_to_request_log(
            json.dumps({"called_fun": tool_name, **args}),
            meta_info,
            self.s2s_model,
            LogComponent.FUNCTION_CALL,
            direction=LogDirection.REQUEST,
            is_cached=False,
            run_id=self.run_id,
            tool_name=tool_name,
        )

        known = tool_name in tools_params
        ends_call = known and tool_name.startswith(END_CALL_FUNCTION_PREFIX)
        transfer_after_result = None
        if not known:
            record_unresolved_tool_call(tool_name, meta_info, self.s2s_model)
            self.record_non_fatal_llm_errors(meta_info, meta_info["_non_fatal_errors"])
            result = json.dumps({"status": "error", "message": "No such tool. Answer the caller without it."})
        elif ends_call:
            # A configured hangup message is the goodbye for an s2s call: there is no
            # synthesizer to play it separately, so the model has to speak it.
            goodbye = self.call_hangup_message
            result = json.dumps(
                {
                    "status": "success",
                    "message": (
                        f"Call is ending now. Say exactly this, and nothing else: {goodbye}"
                        if goodbye and goodbye.strip()
                        else "Call is ending now. Say a brief goodbye."
                    ),
                }
            )
        elif tool_name.startswith(TRANSFER_CALL_FUNCTION_PREFIX):
            if self.has_transfer:
                result = json.dumps({"status": "success", "message": "Transfer already in progress; wait silently."})
            else:
                self.has_transfer = True
                await self._s2s_before_tool_request(tool_name, args, params, meta_info)
                # param is the configured tool body, which is where call_transfer_number
                # lives; the model's own arguments go in as the response, same as the llm
                # path. Passing the arguments as both leaves the webhook no destination.
                transfer = partial(
                    self._execute_transfer_call_webhook,
                    tool_name,
                    params.get("url"),
                    params.get("param"),
                    args,
                    meta_info,
                )
                message = "Transfer initiated; wait silently."
                if s2s.can_prompt_during_tool_call:
                    await transfer()
                else:
                    # The hold line can only ride on the result, and the transfer ends the media stream, so the
                    # result goes first, where caller speech can no longer cancel the call, and the transfer
                    # waits for the line to play out.
                    hold_line = compute_function_pre_call_message(
                        self.language, tool_name, params.get("pre_call_message")
                    )
                    if hold_line:
                        message = (
                            f"Transfer initiated. Say exactly this, and nothing else, then wait silently: {hold_line}"
                        )
                        transfer = partial(self._s2s_transfer_after_hold_line, self._s2s_turn_seq, transfer)
                    transfer_after_result = transfer
                result = json.dumps({"status": "success", "message": message})
        elif tool_name == WEB_SEARCH_FUNCTION_NAME and self.web_search_config is not None:
            search_task = asyncio.create_task(self._run_web_search(args.get("query", ""), meta_info, event.call_id))
            try:
                await self._s2s_before_tool_request(tool_name, args, params, meta_info)
                result = await search_task
            finally:
                if not search_task.done():
                    search_task.cancel()
        else:
            await self._s2s_before_tool_request(tool_name, args, params, meta_info)
            result = await self._s2s_call_api_tool(tool_name, args, params, meta_info)

        convert_to_request_log(
            result,
            meta_info,
            self.s2s_model,
            LogComponent.FUNCTION_CALL,
            direction=LogDirection.RESPONSE,
            is_cached=False,
            run_id=self.run_id,
            tool_name=tool_name,
        )
        await s2s.send_function_result(event.call_id, event.name, result)
        await s2s.commit_function_results()
        if not s2s.can_prompt_during_tool_call:
            # The silence was the tool's, so inactivity counts from its result, not from before the call.
            self.last_transmitted_timestamp = time.time()
        if transfer_after_result:
            await transfer_after_result()
        if ends_call:
            # Armed only once the commit returns, so the next turn to complete is the goodbye.
            # OpenAI guarantees that by awaiting the tool-call turn's response.done inside
            # commit; Gemini sends its toolResponse and returns, so a turnComplete arriving
            # between the two would hang up before the goodbye is spoken.
            self._s2s_hangup_after_response = True
            self._s2s_track_task(asyncio.create_task(self._s2s_hangup_if_goodbye_never_comes()))

    async def _s2s_transfer_after_hold_line(self, turn_seq, transfer) -> None:
        """Run the transfer once the turn after turn_seq has ended and played out, or after the timeout."""
        deadline = time.time() + S2S_HOLD_LINE_TIMEOUT_S
        while not self.conversation_ended and time.time() < deadline:
            if self._s2s_turn_seq > turn_seq and not self._s2s_agent_has_floor():
                break
            await asyncio.sleep(0.1)
        await transfer()

    async def _s2s_before_tool_request(self, tool_name, args, params, meta_info):
        """Pre-call webhook and filler, the same two things the llm path does before a tool."""
        webhook_url = params.get("pre_call_webhook_url")
        if webhook_url:
            if tool_name.startswith(TRANSFER_CALL_FUNCTION_PREFIX):
                args = self._transfer_webhook_arguments(tool_name, args, params.get("param"))
            self.fire_pre_call_webhook(webhook_url, tool_name, args, meta_info, params.get("pre_call_webhook_param"))
        # Without this the caller hears dead air for as long as the tool takes, and the
        # are-you-still-there watchdog fires into the gap.
        filler = compute_function_pre_call_message(self.language, tool_name, params.get("pre_call_message"))
        if filler and self.tools["s2s"].can_prompt_during_tool_call:
            await self.tools["s2s"].trigger_response(instructions=f"Say exactly this, and nothing else: {filler}")

    async def _s2s_call_api_tool(self, tool_name, args, params, meta_info):
        url = params.get("url")
        if not url:
            return json.dumps({"status": "error", "message": f"Tool '{tool_name}' has no URL configured."})

        method = (params.get("method") or "POST").lower()
        call_log = self._start_api_call_detail(
            called_fun=tool_name,
            url=url,
            method=method,
            param=params.get("param"),
            headers=params.get("headers"),
            meta_info=meta_info,
            runtime_args=args,
            request_body=params.get("param"),
            api_params=args,
        )
        try:
            response = await trigger_api(
                url=url,
                method=method,
                param=params.get("param"),
                api_token=params.get("api_token"),
                headers_data=params.get("headers"),
                meta_info=meta_info,
                run_id=self.run_id,
                return_response_metadata=True,
                called_fun=tool_name,
                arguments=args,
            )
        except asyncio.CancelledError:
            self._finalize_api_call_detail(call_log, error="cancelled")
            raise
        except Exception as e:
            self._finalize_api_call_detail(call_log, error=e)
            return json.dumps({"status": "error", "message": str(e)})

        self._finalize_api_call_detail(
            call_log,
            response=response.get("body"),
            status_code=response.get("status_code"),
            content_type=response.get("content_type"),
            error=response.get("error"),
        )
        return str(response.get("body"))

    async def run(self):
        self._component_error = None  # Reset for each run
        self._error_logged = False
        try:
            if self._is_conversation_task():
                logger.info("started running")
                # Create transcriber and synthesizer tasks
                tasks = []
                # tasks = [asyncio.create_task(self.tools['input'].handle())]
                self._start_client_events()

                if self.__is_s2s():
                    # One socket replaces the transcriber, LLM and synthesizer legs; the S2S
                    # runner owns its own output, hangup and DTMF tasks.
                    tasks.append(asyncio.create_task(self._run_s2s_conversation()))
                else:
                    # In the case of web call we would play the first message once we receive the init event
                    # The other chat openings run in the LLM loop, ahead of the customer's first message.
                    if self.turn_based_conversation and self.chat_first_turn == ChatFirstTurn.WELCOME:
                        self.first_message_task = asyncio.create_task(self.__first_message())

                    if not self.turn_based_conversation:
                        self.first_message_passing_time = None
                        self.handle_accumulated_message_task = asyncio.create_task(self.__handle_accumulated_message())
                    if "transcriber" in self.tools:
                        tasks.append(asyncio.create_task(self._listen_transcriber()))
                        self.transcriber_task = asyncio.create_task(self.tools["transcriber"].run())

                    if self.turn_based_conversation and self._is_conversation_task():
                        logger.info(
                            "Since it's connected through dashboard, I'll run listen_llm_tas too in case user wants to simply text"
                        )
                        self.llm_queue_task = asyncio.create_task(self._listen_llm_input_queue())
                        # The chat lives exactly as long as its LLM loop (no transcriber leg to wait on).
                        tasks.append(self.llm_queue_task)
                        self.chat_watchdog_task = asyncio.create_task(self.__chat_watchdog())

                    if (
                        "synthesizer" in self.tools
                        and self._is_conversation_task()
                        and not self.turn_based_conversation
                    ):
                        try:
                            self.synthesizer_task = asyncio.create_task(self.__listen_synthesizer())
                        except asyncio.CancelledError as e:
                            logger.error(f"Synth task got cancelled {e}")
                            traceback.print_exc()

                    self.output_task = asyncio.create_task(self.__process_output_loop())
                    if streams_pipeline(self.turn_based_conversation, self.enforce_streaming):
                        self.hangup_task = asyncio.create_task(self.__check_for_completion())

                        if self.should_backchannel:
                            self.backchanneling_task = asyncio.create_task(self.__check_for_backchanneling())

                        if self.__is_graph_agent():
                            self.event_listener_task = asyncio.create_task(self._listen_events())

                try:
                    await asyncio.gather(*tasks)
                except asyncio.CancelledError:
                    # Cancellation is a normal hangup, but it also lands here when a task is
                    # torn down before it ever got going, which is indistinguishable from a
                    # clean finish in the log otherwise.
                    logger.info(f"Conversation tasks cancelled | pending={sum(1 for t in tasks if not t.done())}")
                except Exception as e:
                    if not isinstance(e, BolnaComponentError):
                        logger.error(f"Error: {e}")
                    else:
                        # Typed component errors were only ever written to the request log, so
                        # a failed provider connect left nothing in the app log to find.
                        logger.error(
                            f"Component error | component={e.component} provider={e.provider} model={e.model} error={e}"
                        )
                    if self.run_id and not self._error_logged:
                        if isinstance(e, BolnaComponentError):
                            error_msg = format_error_message(e.component, e.provider or e.model or "-", str(e))
                            model = e.model or "-"
                        else:
                            error_msg = format_error_message("unknown", "-", str(e))
                            model = "-"
                        convert_to_request_log(
                            error_msg,
                            {"request_id": self.task_id, "sequence_id": None},
                            model=model,
                            component=LogComponent.ERROR,
                            direction=LogDirection.ERROR,
                            is_cached=False,
                            run_id=self.run_id,
                        )
                    self._error_logged = True

                _stored_err = self._component_error
                if _stored_err is not None:
                    self._component_error = None
                    err_cls = _stored_err["cls"]
                    if issubclass(err_cls, BolnaComponentError):
                        raise err_cls(
                            _stored_err["message"], provider=_stored_err["provider"], model=_stored_err["model"]
                        )
                    else:
                        raise Exception(_stored_err["message"])
                for attr, cls, provider in [
                    ("synthesizer_task", SynthesizerError, getattr(self, "synthesizer_provider", None)),
                    (
                        "transcriber_task",
                        TranscriberError,
                        # An s2s task stores transcriber as an explicit None, so the key is
                        # present and a default on .get() never fires.
                        (self.task_config.get("tools_config", {}).get("transcriber") or {}).get("provider"),
                    ),
                ]:
                    task = getattr(self, attr, None)
                    if task and task.done() and not task.cancelled():
                        exc = task.exception()
                        if exc is not None:
                            raise cls(str(exc), provider=provider)

                # _listen_transcriber can exit (transcriber idle-closes) while a hangup
                # goodbye is still playing in llm_task; let it drain before trimming.
                if self.hangup_triggered and not self.conversation_ended:
                    await self.wait_for_current_message()

                has_pending_marks = len(self.mark_event_meta_data.mark_event_meta_data) > 0
                has_response_heard = bool(self.tools["input"].response_heard_by_user)
                if has_pending_marks or has_response_heard:
                    await self.sync_history(
                        self.mark_event_meta_data.mark_event_meta_data.items(),
                        time.time(),
                        extend_with_playback_estimate=True,
                    )
                self.tools["input"].reset_response_heard_by_user()
                logger.info("Conversation completed")
                self.conversation_ended = True
            else:
                # Run agent followup tasks
                try:
                    if self.task_config["task_type"] == "webhook":
                        await self._process_followup_task()
                    else:
                        await self._run_llm_task(self.input_parameters)
                except BolnaComponentError:
                    raise
                except Exception as e:
                    raise

        except asyncio.CancelledError as e:
            traceback.print_exc()
            logger.info(f"Websocket got cancelled {self.task_id}")

        except Exception as e:
            # Cancel all tasks on error
            error_message = str(e)
            if not isinstance(e, BolnaComponentError):
                logger.error(f"Exception in task manager run: {error_message}")

            # Log call-breaking exception to CSV trace with component attribution (skip if already logged)
            if self.run_id and not self._error_logged:
                meta_info = {"request_id": self.task_id, "sequence_id": None}
                if isinstance(e, BolnaComponentError):
                    error_msg = format_error_message(e.component, e.provider or e.model or "-", error_message)
                    model = e.model or "-"
                else:
                    error_msg = format_error_message("unknown", "-", error_message)
                    model = "-"
                convert_to_request_log(
                    error_msg,
                    meta_info,
                    model=model,
                    component=LogComponent.ERROR,
                    direction=LogDirection.ERROR,
                    is_cached=False,
                    run_id=self.run_id,
                )

            logger.info(f"Exception occurred {e}")
            raise

        finally:
            self._component_error = None

            # Cancel llm_task first and await it so that any transfer_end appended
            # in __execute_function_call's finally block is captured before
            # progression_data snapshots transfer_call_events below.
            await process_task_cancellation(self.llm_task, "llm_task")

            # Construct output
            tasks_to_cancel = []
            tasks_to_cancel.append(process_task_cancellation(self.first_message_task_new, "first_message_task_new"))
            tasks_to_cancel.append(process_task_cancellation(self.client_events_task, "client_events_task"))
            tasks_to_cancel.append(process_task_cancellation(self.llm_task, "llm_task"))
            tasks_to_cancel.append(process_task_cancellation(self.llm_queue_task, "llm_queue_task"))
            tasks_to_cancel.append(process_task_cancellation(self.chat_watchdog_task, "chat_watchdog_task"))
            tasks_to_cancel.append(
                process_task_cancellation(self.execute_function_call_task, "execute_function_call_task")
            )
            tasks_to_cancel.append(process_task_cancellation(self._lid_idle_watcher_task, "lid_idle_watcher_task"))
            tasks_to_cancel.append(process_task_cancellation(self.regen_settle_task, "regen_settle_task"))
            # Sync cancel BEFORE clearing, so an in-flight render can't repopulate the
            if self.handoff_prewarm_task is not None:
                self.handoff_prewarm_task.cancel()
            tasks_to_cancel.append(process_task_cancellation(self.handoff_prewarm_task, "handoff_prewarm_task"))
            self.handoff_audio_cache.clear()
            if "synthesizer" in self.tools and self.synthesizer_task is not None:
                tasks_to_cancel.append(process_task_cancellation(self.synthesizer_task, "synthesizer_task"))
                tasks_to_cancel.append(
                    process_task_cancellation(self.synthesizer_monitor_task, "synthesizer_monitor_task")
                )
                for task in self.synthesizer_tasks:
                    tasks_to_cancel.append(process_task_cancellation(task, "synthesizer_task_item"))
                self.synthesizer_tasks = []

            # Transcriber cleanup
            if "transcriber" in self.tools:
                tasks_to_cancel.append(self.tools["transcriber"].cleanup())
                if hasattr(self, "transcriber_task") and self.transcriber_task is not None:
                    tasks_to_cancel.append(process_task_cancellation(self.transcriber_task, "transcriber_task"))

            # An S2S task has neither transcriber nor synthesizer, and a text chat has neither either, but both
            # still owe the caller a conversation payload: transcript, hangup detail, recording, progression.
            _has_asr_tts = "transcriber" in self.tools and "synthesizer" in self.tools
            if self._owes_conversation_payload(_has_asr_tts):
                if _has_asr_tts:
                    self.transcriber_latencies.connection_latency_ms = self.tools["transcriber"].connection_time
                    self.synthesizer_latencies.connection_latency_ms = self.tools["synthesizer"].connection_time

                    self.transcriber_latencies.turn_latencies = self.tools["transcriber"].turn_latencies
                    self.transcriber_latencies.speech_without_transcript = self.unheard_caller_speech()
                    self.synthesizer_latencies.turn_latencies = self.tools["synthesizer"].turn_latencies
                elif "s2s" in self.tools:
                    # One socket covers both legs, so its timings land on the LLM component.
                    self.llm_latencies.connection_latency_ms = self.tools["s2s"].connection_time
                    self.llm_latencies.turn_latencies = [
                        to_call_relative_ms(turn, self.conversation_start_init_ts)
                        for turn in self.tools["s2s"].turn_latencies
                    ]

                # Annotate each transcriber turn with was_interrupted so callers
                # can see which ASR turns had a user barge-in without cross-referencing
                # the separate interruption_events list.
                _call_start_ms = self.conversation_start_init_ts

                _interrupted_ids = self.interruption_manager.interrupted_transcriber_turn_ids
                for _turn in self.transcriber_latencies.turn_latencies:
                    _tid = _turn.get("turn_id")
                    _turn["was_interrupted"] = _tid in _interrupted_ids if _tid is not None else False
                    to_call_relative_ms(_turn, _call_start_ms)

                # Collect language detection latency if available
                if hasattr(self, "language_detector") and self.language_detector.latency_data:
                    detection_entry = self.language_detector.latency_data
                    detected_epoch_ms = detection_entry.pop("detected_at_epoch_ms", None)
                    if detected_epoch_ms is not None:
                        detection_entry["ts_ms"] = round(detected_epoch_ms - _call_start_ms, 2)
                    self.llm_latencies.other_latencies.append(detection_entry)

                welcome_message_sent_ts = self.tools["output"].get_welcome_message_sent_ts()
                _user_bot_latencies = [
                    {
                        "sequence_id": e["sequence_id"],
                        "user_start_ms": round(e["user_start_s"] * 1000 - _call_start_ms, 2)
                        if e.get("user_start_s") and e["user_start_s"] > 0
                        else None,
                        "user_first_start_ms": round(e["user_first_start_s"] * 1000 - _call_start_ms, 2)
                        if e.get("user_first_start_s") and e["user_first_start_s"] > 0
                        else None,
                        "user_end_ms": round(e["user_end_s"] * 1000 - _call_start_ms, 2)
                        if e.get("user_end_s") is not None
                        else None,
                        "agent_start_ms": round(e["agent_start_s"] * 1000 - _call_start_ms, 2),
                        "latency_ms": e["latency_ms"],
                        # agent_end_ms: mark ACK from provider (actual playback end, most accurate).
                        # None when the final mark was never ACKed (e.g. call dropped mid-audio).
                        "agent_end_ms": (
                            round(e["agent_end_s"] * 1000 - _call_start_ms, 2)
                            if e.get("agent_end_s") is not None
                            else None
                        ),
                    }
                    for e in self.interruption_manager.user_bot_latencies
                ]

                # Cancel the voicemail check BEFORE latency_dict/progression_data are snapshotted
                # below — tasks_to_cancel is only awaited after the snapshot, so a cancelled-check
                # record appended during that gather would never be persisted.
                await process_task_cancellation(self.voicemail_handler.check_task, "voicemail_check_task")
                await self._settle_routing_tails()
                self._settle_hangup_detail()

                output = {
                    "messages": self.__output_messages(self.history),
                    "conversation_time": time.time() - self.start_time - self._s2s_hangup_wait_s,
                    "label_flow": self.label_flow,
                    "function_tool_api_call_details": copy.deepcopy(self.function_tool_api_call_details),
                    "lid_detection_events": list(self.__snapshot_lid_events()),
                    "asr_lid_events": self._collect_flux_lid_events(),
                    "language_switch_events": list(self.language_switch_events),
                    "call_sid": self.call_sid,
                    "stream_sid": self.stream_sid,
                    "transcriber_duration": self._transcriber_billed_duration(),
                    "synthesizer_characters": (
                        self.tools["synthesizer"].get_synthesized_characters() if _has_asr_tts else 0
                    ),
                    "synthesizer_cached_characters": self.synthesizer_cached_characters,
                    "ended_by_assistant": self.ended_by_assistant,
                    "user_spoke": self.user_spoke,
                    "node_extracted_data": (
                        dict(self.tools["llm_agent"].node_extracted_data) if self.__is_graph_agent() else None
                    ),
                    "call_memory": self.call_memory.output() if self.call_memory is not None else None,
                    "latency_dict": {
                        "llm_latencies": self.llm_latencies.model_dump(),
                        "transcriber_latencies": self.transcriber_latencies.model_dump(),
                        "synthesizer_latencies": self.synthesizer_latencies.model_dump(),
                        "rag_latencies": self.rag_latencies,
                        "routing_latencies": self.routing_latencies,
                        "welcome_message_sent_ts": None,
                        "stream_sid_ts": None,
                        "interruption_stats": self.interruption_manager.get_interruption_stats(
                            self.conversation_start_init_ts
                        ),
                        "user_bot_latencies": _user_bot_latencies,
                        "mark_tracking": self.mark_event_meta_data.get_mark_tracking_summary(),
                        "synthesizer_chunk_marks": self.mark_event_meta_data.get_chunk_marks(),
                    },
                    "hangup_detail": self.hangup_detail,
                    "has_transfer": self.has_transfer,
                }

                try:
                    if welcome_message_sent_ts:
                        output["latency_dict"]["welcome_message_sent_ts"] = (
                            welcome_message_sent_ts - self.conversation_start_init_ts
                        )
                    if self.stream_sid_ts:
                        output["latency_dict"]["stream_sid_ts"] = self.stream_sid_ts - self.conversation_start_init_ts
                except Exception as e:
                    logger.error(f"error in logging audio latency ts {str(e)}")

                output["progression_data"] = {
                    "call_start_epoch_ms": self.conversation_start_init_ts,
                    # Ground-truth transcript so the dashboard renders directly, not from latency gaps.
                    "messages": copy.deepcopy(output["messages"]),
                    "llm_latencies": copy.deepcopy(output["latency_dict"]["llm_latencies"]),
                    "transcriber_latencies": copy.deepcopy(output["latency_dict"]["transcriber_latencies"]),
                    "synthesizer_latencies": copy.deepcopy(output["latency_dict"]["synthesizer_latencies"]),
                    "rag_latencies": output["latency_dict"]["rag_latencies"],
                    "routing_latencies": copy.deepcopy(output["latency_dict"]["routing_latencies"]),
                    "welcome_message_sent_ts": output["latency_dict"]["welcome_message_sent_ts"],
                    "welcome_message_duration_ms": self.welcome_message_duration_ms,
                    "interruption_stats": output["latency_dict"]["interruption_stats"],
                    "user_bot_latencies": copy.deepcopy(output["latency_dict"]["user_bot_latencies"]),
                    "mark_tracking": output["latency_dict"]["mark_tracking"],
                    # Only record of when template speech (are-you-still-there, tool fillers,
                    # handoffs, goodbyes) was actually spoken — it has no LLM turn to anchor to.
                    # Shared ref like mark_tracking — get_chunk_marks builds fresh dicts, nothing mutates them.
                    "synthesizer_chunk_marks": output["latency_dict"]["synthesizer_chunk_marks"],
                    "hangup_triggered_ms": round(self.hangup_triggered_at * 1000 - self.conversation_start_init_ts, 2)
                    if self.hangup_triggered_at
                    else None,
                    "hangup_detail": self.hangup_detail.value if self.hangup_detail else None,
                    "hangup_decision_ms": round(self.hangup_decision_at * 1000 - self.conversation_start_init_ts, 2)
                    if self.hangup_decision_at
                    else None,
                    "voicemail_detected": self.voicemail_handler.detected,
                    "voicemail_check_count": self.voicemail_handler.check_count,
                    "dtmf_events": list(self.dtmf_events),
                    "non_fatal_llm_error_events": list(self.non_fatal_llm_error_events),
                    "non_fatal_synthesizer_error_events": list(self.non_fatal_synthesizer_error_events),
                    "component_error": self.component_error_event,
                    "language_switch_events": list(self.language_switch_events),
                    "transfer_call_events": list(self.transfer_call_events),
                    "interruptible_hangup_message": self.interruptible_hangup_message,
                    "hangup_cancel_events": list(self.hangup_cancel_events),
                    "lid_detection_events": list(self.__snapshot_lid_events()),
                    "asr_lid_events": self._collect_flux_lid_events(),
                    "transcriber_error_events": list(self.transcriber_error_events),
                    "fallback_events": self.fallback_recorder.with_usage(),
                    "transcriber_reconnect_count": getattr(self.tools.get("transcriber"), "reconnect_count", 0),
                    "blocked_audio_events": list(self.blocked_audio_events),
                    "tts_audio_quality": self.__tts_audio_quality(output["latency_dict"]["synthesizer_chunk_marks"]),
                    "welcome_message_played_ts": (
                        round(
                            self.tools["input"].welcome_message_played_ts - self.conversation_start_init_ts,
                            2,
                        )
                        if getattr(self.tools.get("input"), "welcome_message_played_ts", None)
                        else None
                    ),
                }

                # In progression_data: promote asr_turn_id to turn_id on LLM entries so the
                # progression service can group by turn_id directly without seq indirection.
                # Also stamp turn_id on user_bot_latencies using the same asr_turn map.
                _seq_to_asr_turn: dict = {}
                for _lt in output["progression_data"]["llm_latencies"].get("turn_latencies", []):
                    _seq = _lt.get("sequence_id")
                    _asr_tid = _lt.get("asr_turn_id")
                    if _seq is not None and _asr_tid is not None:
                        _seq_to_asr_turn[_seq] = _asr_tid
                        _lt["turn_id"] = _asr_tid  # overwrite _response_turn_id with asr_turn_id

                for _ub in output["progression_data"]["user_bot_latencies"]:
                    _seq = _ub.get("sequence_id")
                    if _seq is not None and _seq in _seq_to_asr_turn:
                        _ub["turn_id"] = _seq_to_asr_turn[_seq]

                # Stamp a user-speech record for unanswered/interrupted turns too (agent_start_ms stays None).
                _ub_turns = {
                    _ub.get("turn_id")
                    for _ub in output["progression_data"]["user_bot_latencies"]
                    if _ub.get("turn_id") is not None
                }
                for _tt in output["progression_data"]["transcriber_latencies"].get("turn_latencies", []):
                    # _ub_turns holds ints; "turn_3" in {3} is always False, which duplicated every
                    # covered Whisper turn. Compare/store as int (progression copy only).
                    _tid = asr_id_to_int(_tt.get("turn_id"))
                    _tt["turn_id"] = _tid
                    if _tid is None or _tid in _ub_turns or not _tt.get("final_transcript"):
                        continue
                    _u_start = unanswered_turn_start_ms(_tt)
                    # No fallback to asr_finalized_ms: that is when ASR returned, not when the
                    # caller stopped. Substituting it made "ASR time" compute to exactly 0 and
                    # could place the end before the start. None means unknown.
                    _u_end = _tt.get("user_speech_end_ms")
                    output["progression_data"]["user_bot_latencies"].append(
                        {
                            "turn_id": _tid,
                            "sequence_id": None,
                            "user_start_ms": _u_start,
                            "user_first_start_ms": _u_start,
                            "user_end_ms": _u_end,
                            "agent_start_ms": None,
                            "agent_end_ms": None,
                            "latency_ms": None,
                        }
                    )

                for _tts_t in output["progression_data"]["synthesizer_latencies"].get("turn_latencies", []):
                    _seq = _tts_t.get("sequence_id")
                    if _seq is not None and _seq in _seq_to_asr_turn:
                        _tts_t["turn_id"] = _seq_to_asr_turn[_seq]

                # Strip PR-added fields from latency_dict sub-dicts so latency_dict stays at master state.
                # progression_data (deep-copied above) keeps the full enriched versions.
                _llm_turns = (output["latency_dict"]["llm_latencies"] or {}).get("turn_latencies", [])
                for _t in _llm_turns:
                    for _f in (
                        "turn_id",
                        "llm_start_ms",
                        "response_text",
                        "asr_turn_id",
                        "input_tokens",
                        "output_tokens",
                        "reasoning_tokens",
                        "cached_tokens",
                        "model",
                        "connection_latency_ms",
                    ):
                        _t.pop(_f, None)

                strip_transcriber_latencies_to_master_shape(output["latency_dict"]["transcriber_latencies"])

                _tts_turns = (output["latency_dict"]["synthesizer_latencies"] or {}).get("turn_latencies", [])
                for _t in _tts_turns:
                    for _f in ("tts_start_ms", "message_category"):
                        _t.pop(_f, None)

                for _e in output["latency_dict"]["user_bot_latencies"]:
                    for _f in ("user_first_start_ms", "agent_end_ms"):
                        _e.pop(_f, None)

                _routing_turns = (output["latency_dict"]["routing_latencies"] or {}).get("turn_latencies", [])
                for _t in _routing_turns:
                    _t.pop("routing_end_ms", None)

                tasks_to_cancel.append(process_task_cancellation(self.output_task, "output_task"))
                tasks_to_cancel.append(process_task_cancellation(self.hangup_task, "hangup_task"))
                tasks_to_cancel.append(process_task_cancellation(self.backchanneling_task, "backchanneling_task"))
                # tasks_to_cancel.append(process_task_cancellation(self.initial_silence_task, 'initial_silence_task'))
                tasks_to_cancel.append(process_task_cancellation(self.first_message_task, "first_message_task"))
                tasks_to_cancel.append(process_task_cancellation(self.dtmf_task, "dtmf_task"))
                tasks_to_cancel.append(process_task_cancellation(self.event_listener_task, "event_listener_task"))
                tasks_to_cancel.append(
                    process_task_cancellation(self.handle_accumulated_message_task, "handle_accumulated_message_task")
                )

                output["recording_url"] = None
            else:
                output = self.input_parameters
                if self.task_config["task_type"] == "extraction":
                    output = {
                        "extracted_data": self.extracted_data,
                        "task_type": "extraction",
                        "latency_dict": {"llm_latencies": self.llm_latencies.model_dump()},
                    }
                elif self.task_config["task_type"] == "summarization":
                    logger.info(f"self.summarized_data {self.summarized_data}")
                    output = {
                        "summary": self.summarized_data,
                        "task_type": "summarization",
                        "latency_dict": {"llm_latencies": self.llm_latencies.model_dump()},
                    }
                elif self.task_config["task_type"] == "webhook":
                    output = {"status": self.webhook_response, "task_type": "webhook"}

            try:
                await asyncio.gather(*tasks_to_cancel)
            except Exception as e:
                logger.error(f"Error during task cancellation: {e}")
            finally:
                llm_agents_to_close = set()
                llm_agent = self.tools.get("llm_agent")
                if llm_agent is not None:
                    llm_agents_to_close.add(llm_agent)
                for agent in getattr(self, "llm_agent_map", {}).values():
                    if agent is not None:
                        llm_agents_to_close.add(agent)
                for agent in llm_agents_to_close:
                    if hasattr(agent, "llm") and hasattr(agent.llm, "close"):
                        try:
                            await agent.llm.close()
                        except Exception as e:
                            logger.error(f"Error closing LLM: {e}")
                    close_overrides = getattr(agent, "close_conversation_llm_overrides", None)
                    if close_overrides is not None:
                        try:
                            await close_overrides()
                        except Exception as e:
                            logger.error(f"Error closing conversation LLM overrides: {e}")
                    for attr in ("conversation_completion_llm", "voicemail_llm"):
                        aux = getattr(agent, attr, None)
                        if aux and hasattr(aux, "close"):
                            try:
                                await aux.close()
                            except Exception as e:
                                logger.error(f"Error closing {attr}: {e}")
                lang_det = getattr(self, "language_detector", None)
                if lang_det:
                    aux_llm = getattr(lang_det, "_llm", None)
                    if aux_llm and hasattr(aux_llm, "close"):
                        try:
                            await aux_llm.close()
                        except Exception as e:
                            logger.error(f"Error closing language detector LLM: {e}")
                for switcher in (self.language_switcher, self.chat_language_switcher):
                    close_switcher = getattr(switcher, "aclose", None)
                    if close_switcher is not None:
                        try:
                            await close_switcher()
                        except Exception as e:
                            logger.error(f"Error closing language switcher: {e}")
                for obs in self.observable_variables.values():
                    obs._observers.clear()
                self.observable_variables.clear()
                for tool in self.tools.values():
                    if hasattr(tool, "task_manager_instance"):
                        tool.task_manager_instance = None
                self.tools.clear()
                self.kwargs.pop("task_manager_instance", None)
                self.conversation_history = None
                self.request_logs.clear()
                self.function_tool_api_call_details.clear()

            return output

    async def handle_cancellation(self, message):
        try:
            # Cancel all tasks on cancellation
            tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            logger.info(f"tasks {len(tasks)}")
            for task in tasks:
                await process_task_cancellation(task, task.get_name())
                logger.info(f"Cancelling task {task.get_name()}")
                task.cancel()
            logger.info(message)
        except Exception as e:
            traceback.print_exc()
            logger.info(e)
