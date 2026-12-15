import io
import uuid
import asyncio
import re
import time

from pydub import AudioSegment
from bolna.exceptions import SynthesizerError
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import create_ws_data_packet

logger = configure_logger(__name__)

# Statuses that fail every request for the rest of the call: key, credits, access or voice.
REJECTED_STATUSES = (401, 402, 403, 404)


def rejection(provider, status, detail):
    """The provider's reason when it rejects a request for good, or None when a retry may pass."""
    if status in REJECTED_STATUSES:
        return f"{provider} rejected the request ({status}): {detail}"
    return None


def raise_if_rejected(provider, status, detail):
    """End the call with the provider's reason when it rejects a request for good."""
    reason = rejection(provider, status, detail)
    if reason:
        raise SynthesizerError(reason, provider=provider)


def handshake_rejection(provider, error):
    """The provider's reason when it refused the socket handshake for good, or None when a redial may pass."""
    response = getattr(error, "response", None)
    body = (getattr(response, "body", None) or b"").decode(errors="replace").strip()
    return rejection(provider, getattr(response, "status_code", None), body[:300] or error)


# Close codes that refuse the call: unsupported data, policy (key, quota) and the application range.
# Every other code, such as a server error, restart or try again later, is redialled.
REJECTED_CLOSE_CODES = frozenset((1003, 1008, *range(4000, 5000)))


def server_rejection(provider, ws):
    """The reason the provider gave for closing `ws` with a rejection code, or None."""
    protocol = getattr(ws, "protocol", None)
    frame = getattr(protocol, "close_rcvd", None)
    if frame is None or frame.code not in REJECTED_CLOSE_CODES or protocol.close_rcvd_then_sent is False:
        return None
    return f"{provider} closed the connection ({frame.code}): {frame.reason}"


class CloseRejections:
    """Counts the fresh sockets in a row that a provider closed with a rejection code."""

    def __init__(self, provider, limit):
        self.provider = provider
        self.limit = limit
        self.count = 0
        self.last_rejected = None

    def seen_open(self):
        self.count = 0

    def closed(self, ws):
        """The provider's reason once `limit` sockets in a row were rejected, else None."""
        reason = server_rejection(self.provider, ws)
        if reason is None:
            self.count = 0
            return None
        if ws is not self.last_rejected:
            self.last_rejected = ws
            self.count += 1
            logger.warning(reason)
        return reason if self.count >= self.limit else None


class BaseSynthesizer:
    # Set where a one-shot render is verified to match the stream's voice and loudness, so a stored clip can replace it.
    one_shot_matches_stream = False

    def __init__(self, task_manager_instance=None, stream=True, buffer_size=40, event_loop=None):
        self.stream = stream
        self.buffer_size = buffer_size
        self.internal_queue = asyncio.Queue()
        self.task_manager_instance = task_manager_instance
        self.connection_time = None
        self.turn_latencies = []
        self.first_chunk_generated = False
        self.synthesized_characters = 0
        self.model = "default"
        self._timed_turn_key = None
        self._timed_turn = None
        self._timed_turn_started = None

    def _upsert_turn_latency(self, entry: dict) -> None:
        """Replace existing turn_latencies entry with matching sequence_id, or append if new.

        Canned speech all shares sequence_id -1, so category joins the key — otherwise the
        goodbye's entry overwrites the follow-up's and every earlier canned synthesis."""
        for i, t in enumerate(self.turn_latencies):
            if t.get("sequence_id") == entry.get("sequence_id") and t.get("message_category") == entry.get(
                "message_category"
            ):
                self.turn_latencies[i] = entry
                return
        self.turn_latencies.append(entry)

    # One record per turn, in the shape the streaming providers write and the call timeline reads.
    def _begin_turn_timing(self, meta_info, started):
        key = (meta_info.get("sequence_id"), meta_info.get("message_category"))
        if key == self._timed_turn_key:
            return
        self._timed_turn_key, self._timed_turn_started = key, started
        self._timed_turn = {
            "turn_id": meta_info.get("turn_id"),
            "sequence_id": key[0],
            "tts_start_ms": meta_info.get("tts_start_ms"),
            "message_category": key[1],
        }
        # Written before any audio, so a turn interrupted mid-request still shows its start.
        self._upsert_turn_latency(dict(self._timed_turn))

    def _finish_chunk_timing(self, meta_info, characters, started, finished, clip_received=False):
        """clip_received: a one-shot render returned its whole clip at `finished`, which is then the turn's first
        audio unless audio came earlier. A turn with no audio back keeps first_result_latency_ms None."""
        turn = self._timed_turn
        if clip_received and turn.get("first_result_latency_ms") is None:
            turn["first_result_latency_ms"] = round((finished - started) * 1000)
        turn.setdefault("first_result_latency_ms", None)
        turn["characters"] = turn.get("characters", 0) + characters
        turn["total_stream_duration_ms"] = round((finished - self._timed_turn_started) * 1000)
        self._upsert_turn_latency(dict(turn))
        if meta_info.get("end_of_llm_stream"):
            self._timed_turn_key = None

    async def synthesize_pcm_clip(self, text, sample_rate):
        """Override where the provider renders PCM natively; None → caller converts."""
        return None

    async def synthesize_telephony_clip(self, text):
        """One-shot render of `text` as raw mu-law 8000 bytes, or None when the provider
        can't produce that natively — the caller then falls back to synthesize() +
        audio_to_mulaw8k(). Override per provider (see ElevenlabsSynthesizer)."""
        return None

    # ------------------------------------------------------------------
    # Common accessors
    # ------------------------------------------------------------------

    def get_synthesized_characters(self):
        return self.synthesized_characters

    def get_engine(self):
        return self.model

    def supports_websocket(self):
        return True

    def get_sleep_time(self):
        return 0.2

    # ------------------------------------------------------------------
    # Queue helpers
    # ------------------------------------------------------------------

    def clear_internal_queue(self):
        logger.info("Clearing out internal queue")
        self.internal_queue = asyncio.Queue()

    def should_synthesize_response(self, sequence_id):
        return self.task_manager_instance.is_sequence_id_in_current_ids(sequence_id)

    async def push(self, message):
        self.internal_queue.put_nowait(message)

    # ------------------------------------------------------------------
    # Stubs for subclass override
    # ------------------------------------------------------------------

    async def flush_synthesizer_stream(self):
        pass

    async def generate(self):
        pass

    async def synthesize(self, text):
        pass

    async def monitor_connection(self):
        pass

    async def cleanup(self):
        pass

    async def handle_interruption(self):
        pass

    def abandon_open_turn(self):
        """Close the open turn's latency record on interruption; streaming synthesizers override."""
        pass

    # ------------------------------------------------------------------
    # Meta-info helpers used by generate() implementations
    # ------------------------------------------------------------------

    def _stamp_first_chunk(self, meta_info):
        """Set is_first_chunk on meta_info and track first_chunk_generated state."""
        if not self.first_chunk_generated:
            meta_info["is_first_chunk"] = True
            self.first_chunk_generated = True
        else:
            meta_info["is_first_chunk"] = False

    def _stamp_end_of_stream(self, meta_info):
        """Mark end_of_synthesizer_stream when end_of_llm_stream is set."""
        if meta_info.get("end_of_llm_stream"):
            meta_info["end_of_synthesizer_stream"] = True
            self.first_chunk_generated = False

    def _stamp_mark_id(self, meta_info):
        meta_info["mark_id"] = str(uuid.uuid4())

    # ------------------------------------------------------------------
    # HTTP generate loop (used by HTTP-only synths and dual-mode synths)
    # ------------------------------------------------------------------

    async def _generate_http(self, text):
        """Provider-specific HTTP TTS call. Return raw audio bytes."""
        raise NotImplementedError

    def _process_http_audio(self, audio):
        """Audio conversion for HTTP mode. Override per provider."""
        return audio

    def _get_http_audio_format(self):
        """Output format string for HTTP mode (e.g. 'wav', 'mulaw')."""
        return "wav"

    async def _generate_http_loop(self):
        """Standard HTTP (non-streaming) generate loop with caching support."""
        while True:
            message = await self.internal_queue.get()
            logger.info(f"Generating TTS response for message: {message}")
            meta_info, text = message.get("meta_info"), message.get("data")

            if not self.should_synthesize_response(meta_info.get("sequence_id")):
                logger.info(f"Not synthesizing: sequence_id {meta_info.get('sequence_id')} not current")
                return

            # A bare end_of_llm_stream marker carries no text and only closes the turn.
            audio = None
            if text and text.strip():
                started = time.perf_counter()
                self._begin_turn_timing(meta_info, started)
                fetched = await self._fetch_http_audio(text, meta_info)
                self._finish_chunk_timing(
                    meta_info, len(text), started, time.perf_counter(), clip_received=bool(fetched)
                )
                audio = self._process_http_audio(fetched)
            # A failed render still terminates the turn: a None packet crashes the output handler.
            if not audio:
                audio = b"\x00"

            self._stamp_first_chunk(meta_info)
            self._stamp_end_of_stream(meta_info)

            meta_info["format"] = self._get_http_audio_format()
            meta_info["text"] = text
            meta_info["text_synthesized"] = f"{text} "
            self._stamp_mark_id(meta_info)
            yield create_ws_data_packet(audio, meta_info)

    async def _fetch_http_audio(self, text, meta_info=None):
        """Fetch audio via HTTP, with optional caching. Tracks synthesized_characters."""
        if getattr(self, "caching", False) and hasattr(self, "cache"):
            cached = self.cache.get(text)
            if cached:
                logger.info(f"Cache hit: {text}")
                if meta_info is not None:
                    meta_info["is_cached"] = True
                return cached
            logger.info("Not a cache hit")
            if meta_info is not None:
                meta_info["is_cached"] = False
            self.synthesized_characters += len(text)
            audio = await self._generate_http(text)
            if audio:
                # Caching a failed render would repeat it for every later turn with this text.
                self.cache.set(text, audio)
            return audio
        else:
            if meta_info is not None:
                meta_info["is_cached"] = False
            self.synthesized_characters += len(text)
            return await self._generate_http(text)

    # ------------------------------------------------------------------
    # Text utilities
    # ------------------------------------------------------------------

    def with_cut_space(self, text):
        """Restore the space the LLM cut dropped; a piece with no space is treated as a long token cut mid-way."""
        # shortcut: a one-word piece cut at a space (two long words filling a small buffer) still glues; exact once the wrappers mark their cuts.
        return text + " " if text and " " in text else text

    def text_chunker(self, text):
        """Split text into word-sized chunks, each ending in one space."""
        splitters = (".", ",", "?", "!", ";", ":", "—", "-", "(", ")", "[", "]", "}", " ")

        buffer = ""
        for i, char in enumerate(text):
            buffer += char
            # Punctuation breaks only at the end of a word, so "3.5", "2,50,000" and "i.e." stay whole.
            if char in splitters and (char == " " or i + 1 == len(text) or text[i + 1].isspace()):
                if buffer != " ":
                    yield buffer.strip() + " "
                buffer = ""

        if buffer:
            yield buffer.strip() + " "

    def normalize_text(self, s):
        return re.sub(r"\s+", " ", s.strip())

    # ------------------------------------------------------------------
    # Audio utilities
    # ------------------------------------------------------------------

    def resample(self, audio_bytes):
        audio = AudioSegment.from_file(io.BytesIO(audio_bytes))
        if audio.frame_rate != 8000:
            audio = audio.set_frame_rate(8000)
        buffer = io.BytesIO()
        audio.export(buffer, format="wav")
        return buffer.getvalue()
