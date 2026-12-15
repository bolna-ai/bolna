import asyncio
import json
import os
import re
import time
import unicodedata
import uuid
from collections import deque
from websockets.exceptions import InvalidHandshake
import base64

import aiohttp
import websockets

from .base_synthesizer import CloseRejections, handshake_rejection, raise_if_rejected
from .stream_synthesizer import StreamSynthesizer
from bolna.constants import ELEVENLABS_CLONE_STRENGTH_MODEL_PREFIXES, ELEVENLABS_MAX_PRONUNCIATION_DICTIONARIES
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.ssl_context import get_ssl_context
from bolna.helpers.utils import create_ws_data_packet, resample
from bolna.memory.cache.inmemory_scalar_cache import InmemoryScalarCache

logger = configure_logger(__name__)

# PCM rates ElevenLabs renders natively.
NATIVE_PCM_RATES = (16000, 22050, 24000, 44100)

# Socket errors that fail every turn for the rest of the call; they arrive on a socket that already served.
REJECTED_SOCKET_ERRORS = ("quota_exceeded",)

# Left to split a reply itself, ElevenLabs can cut mid-sentence and repeat or garble the word at the cut.
SENTENCE_END = re.compile(r"""[।॥。！？؟۔]+["'”’)]*|[?!.]+["'”’)]*(?=\s|$)""")
CLAUSE_BREAKS = ",，、،;"
ABBREVIATIONS = set("mr mrs ms dr prof sr jr st smt shri pvt ltd inc co etc vs".split())
INITIALISM = re.compile(r"(?:[a-z]\.)+[a-z]")
CLAUSE_FLUSH_CHARS = 120
MAX_UNFLUSHED_CHARS = 250
# ElevenLabs' 1008 close reason when the account lacks the voice; every reconnect would get it again.
MISSING_VOICE_REASON = re.compile(r"voice with voice_id \S+ does not exist")


def _is_word(token):
    """Letters, counting combining marks, so Devanagari like "रु" is a word."""
    return all(ch.isalpha() or unicodedata.category(ch).startswith("M") for ch in token)


def _ends_sentence(before, after, mark):
    """A "." after an abbreviation ("Mr.", "U.S.", "Rs. 500") or a list number ("2.") doesn't end the sentence."""
    if "." not in mark:
        return True
    words = before.split()
    if not words:
        return False
    word = words[-1].lstrip("([{\"'“‘")
    last = word.lower()
    if last in ABBREVIATIONS or INITIALISM.fullmatch(last):
        return False
    if last.isdigit():
        return len(last) > 2 and len(words) > 1 and words[-2][-1] not in ":.;,!?।"
    if len(last) <= 4 and _is_word(last):
        next_char = after.lstrip()[:1]
        # At a push boundary the next word isn't known yet, so a short capitalised word ("Rs.") waits for it.
        return not (next_char.isdigit() or (not next_char and word[:1].isupper()))
    return True


def _clause_cut(text, limit):
    """Index just past the last clause break before `limit` that isn't inside a number ("1,25,000"), or 0."""
    for index in range(min(len(text), limit) - 1, 0, -1):
        if text[index] in CLAUSE_BREAKS and not (text[index - 1].isdigit() and text[index + 1 : index + 2].isdigit()):
            return index + 1
    return 0


def split_flushable(text, end_of_stream):
    """Split `text` into the units to send now and the unfinished rest to hold."""
    units, start = [], 0
    for match in SENTENCE_END.finditer(text):
        if _ends_sentence(text[start : match.start()], text[match.end() :], match.group()):
            units.append(text[start : match.end()].strip())
            start = match.end()
    rest = text[start:].strip()
    if end_of_stream:
        return units + [rest] if rest else units, ""
    while len(rest) > CLAUSE_FLUSH_CHARS:
        cut = _clause_cut(rest, MAX_UNFLUSHED_CHARS)
        if not cut and len(rest) > MAX_UNFLUSHED_CHARS:
            cut = rest.rfind(" ", 0, MAX_UNFLUSHED_CHARS) + 1 or MAX_UNFLUSHED_CHARS
        if not cut:
            break
        units.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    return units, rest


class ElevenlabsBase(StreamSynthesizer):
    """Credentials, wire format and HTTP synthesis shared by the ElevenLabs synthesizers."""

    def __init__(
        self,
        voice,
        voice_id,
        model="eleven_turbo_v2_5",
        audio_format="mp3",
        sampling_rate="16000",
        stream=False,
        buffer_size=400,
        temperature=0.5,
        similarity_boost=0.75,
        speed=1.0,
        style=0,
        clone_strength=None,
        synthesizer_key=None,
        caching=True,
        pronunciation_dictionary_locators=None,
        **kwargs,
    ):
        super().__init__(
            stream=True,  # ElevenLabs always streams
            provider_name="elevenlabs",
            buffer_size=buffer_size,
            **kwargs,
        )
        self.api_key = os.environ["ELEVENLABS_API_KEY"] if synthesizer_key is None else synthesizer_key
        self.voice = voice_id
        self.model = model
        self.stream = True
        self.sampling_rate = sampling_rate
        self.speed = speed
        self.style = style
        self.pronunciation_dictionary_locators = self._pronunciation_locators(pronunciation_dictionary_locators)
        self.audio_format = "mp3"
        self.use_mulaw = kwargs.get("use_mulaw", True)
        self.temperature = temperature
        self.similarity_boost = similarity_boost
        # Only v4 takes it; left unset it stays off the wire, so ElevenLabs uses the strength saved on the voice.
        takes_clone_strength = (model or "").startswith(ELEVENLABS_CLONE_STRENGTH_MODEL_PREFIXES)
        self.clone_strength = clone_strength if takes_clone_strength else None
        self.caching = caching
        if self.caching:
            self.cache = InmemoryScalarCache()

        self.elevenlabs_host = os.getenv("ELEVENLABS_API_HOST", "api.elevenlabs.io")
        # Set from the x-trace-id response header on connect; both sockets log against it.
        self.ws_trace_id = None
        if self.use_mulaw:
            self.wire_format = "ulaw_8000"
            self.wire_pcm_rate = None
        else:
            # Raw PCM on the wire: ElevenLabs WS chunks are not cut on MP3 frame boundaries,
            # so decoding each chunk as standalone MP3 (pydub/ffmpeg) crashes mid-stream and
            # kills the synth loop. PCM at the target rate needs no decode and usually no
            # resample — same pattern as cartesia/sarvam on the web/freeswitch path.
            rate = int(self.sampling_rate)
            self.wire_pcm_rate = rate if rate in NATIVE_PCM_RATES else 24000
            self.wire_format = f"pcm_{self.wire_pcm_rate}"

    @staticmethod
    def _pronunciation_locators(locators):
        """Plain-dict locators within ElevenLabsConfig's limits.

        Every language's voice is built at call start, so an invalid locator is dropped rather than failing the call."""
        valid = []
        for locator in locators or []:
            locator = locator.model_dump() if hasattr(locator, "model_dump") else locator
            if isinstance(locator, dict) and locator.get("pronunciation_dictionary_id") and locator.get("version_id"):
                valid.append(
                    {
                        "pronunciation_dictionary_id": locator["pronunciation_dictionary_id"],
                        "version_id": locator["version_id"],
                    }
                )
            else:
                logger.warning(f"Dropping ElevenLabs pronunciation dictionary without both IDs: {locator}")
        if len(valid) > ELEVENLABS_MAX_PRONUNCIATION_DICTIONARIES:
            logger.warning(
                f"ElevenLabs accepts at most {ELEVENLABS_MAX_PRONUNCIATION_DICTIONARIES} pronunciation dictionaries; "
                f"dropping {valid[ELEVENLABS_MAX_PRONUNCIATION_DICTIONARIES:]}"
            )
        return valid[:ELEVENLABS_MAX_PRONUNCIATION_DICTIONARIES]

    def _drop_rejected_dictionaries(self, *details):
        """True when an ElevenLabs error rejects our dictionaries, e.g. one deleted after the save.

        They're dropped and recorded, so the call speaks on without them."""
        text = " ".join(str(detail) for detail in details if detail)
        if not self.pronunciation_dictionary_locators or not re.search(r"pronunciation|dictionar", text, re.I):
            return False
        dropped = [locator["pronunciation_dictionary_id"] for locator in self.pronunciation_dictionary_locators]
        self.pronunciation_dictionary_locators = []
        logger.error(f"ElevenLabs rejected pronunciation dictionaries {dropped}, continuing without them: {text}")
        if self.task_manager_instance is not None:
            self.task_manager_instance.record_non_fatal_synthesizer_error(
                {"error_type": "pronunciation_dictionary_rejected", "error": text, "dictionaries": dropped}
            )
        return True

    def _voice_settings(self):
        return {
            "stability": self.temperature,
            "similarity_boost": self.similarity_boost,
            "speed": self.speed,
            "style": self.style,
        }

    def _get_audio_format(self):
        return "mulaw" if self.wire_format == "ulaw_8000" else "wav"

    def _process_audio_chunk(self, chunk):
        # ulaw_8000 arrives ready to use; pcm needs at most a rate conversion (a passthrough
        # when wire_pcm_rate == sampling_rate, which is the normal web/freeswitch case)
        if self.wire_format == "ulaw_8000":
            return chunk
        return resample(chunk, int(self.sampling_rate), format="pcm", original_sample_rate=self.wire_pcm_rate)

    def _unpack_receiver_message(self, item):
        """ElevenLabs receivers yield (audio, text_synthesized); an end of turn may add the sequence whose flush
        ElevenLabs reported finished."""
        audio, text_synthesized, *finished_for = item
        meta = {"text_synthesized": text_synthesized}
        if audio == b"\x00":
            meta["turn_audio_complete_for"] = finished_for[0] if finished_for else None
        return audio, meta

    def _get_output_format(self):
        return self.wire_format

    async def synthesize(self, text):
        return await self._generate_http(text, format="mp3_44100_128")

    async def synthesize_pcm_clip(self, text, sample_rate):
        if int(sample_rate) not in NATIVE_PCM_RATES:
            return None
        return await self._generate_http(text, format=f"pcm_{int(sample_rate)}")

    async def synthesize_telephony_clip(self, text):
        """One-shot render in the telephony wire format (mu-law 8000) — no
        decode/transcode step (and no ffmpeg), unlike the MP3 the plain synthesize()
        returns. None on non-mulaw configs so callers fall back to synthesize()."""
        if not self.use_mulaw:
            return None
        return await self._generate_http(text)

    async def _generate_http(self, text, format=None):
        payload = {
            "text": text,
            "model_id": self.model,
            "voice_settings": {**self._voice_settings(), "optimize_streaming_latency": 3},
        }
        if self.clone_strength is not None:
            payload["voice_settings"]["clone_strength"] = self.clone_strength
        if self.pronunciation_dictionary_locators:
            payload["pronunciation_dictionary_locators"] = self.pronunciation_dictionary_locators
        headers = {"xi-api-key": self.api_key}
        fmt = format or self._get_output_format()
        url = f"{self.api_url}{fmt}"
        async with aiohttp.ClientSession() as session:
            async with session.post(url, headers=headers, json=payload) as response:
                if response.status == 200:
                    return await response.read()
                else:
                    detail = await response.text()
                    logger.error(f"Error: {response.status} - {detail}")
                    raise_if_rejected("ElevenLabs", response.status, detail)
                    return None


class ElevenlabsSynthesizer(ElevenlabsBase):
    """Eleven v1/v2 models over the multi-stream-input socket, one context per turn."""

    one_shot_matches_stream = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ws_url = (
            f"wss://{self.elevenlabs_host}/v1/text-to-speech/{self.voice}/multi-stream-input"
            f"?model_id={self.model}&output_format={self.wire_format}"
            f"&inactivity_timeout=170&sync_alignment=true&optimize_streaming_latency=4"
        )
        self.api_url = f"https://{self.elevenlabs_host}/v1/text-to-speech/{self.voice}/stream?optimize_streaming_latency=2&output_format="

        # One context per turn: closed at end_of_llm_stream and on interruption, so each
        # turn gets a fresh context_id. Closing frees the slot, staying well under
        # ElevenLabs' 5-concurrent-context cap.
        self.context_id = None
        self.context_ids_to_ignore = set()
        self._eos_context_id = None  # context the last end-of-stream was emitted for
        self.current_turn_context_id = None  # survives close_context, unlike context_id
        self.ws_send_time = None
        self.current_turn_ttfb = None
        self.eos_accum_context_id = None  # context whose spoken chars are being accumulated
        self.eos_accum_text = ""  # spoken-so-far for that context (end-of-stream match)
        self.opened_context_id = None  # last context whose first message carried its voice settings
        self._reported_closed_ws = None  # socket whose close was already logged
        self.pending_text = ""
        self.pending_sequence_id = None

    def _report_closed_socket(self, ws):
        """Log why ElevenLabs closed a socket, once per socket."""
        if ws is None or ws is self._reported_closed_ws:
            return
        self._reported_closed_ws = ws
        logger.warning(
            "ElevenLabs WebSocket closed code=%s reason=%r trace_id=%s",
            getattr(ws, "close_code", None),
            getattr(ws, "close_reason", None),
            self.ws_trace_id,
        )

    @staticmethod
    def _closed_for_missing_voice(ws):
        return getattr(ws, "close_code", None) == 1008 and bool(
            MISSING_VOICE_REASON.search(getattr(ws, "close_reason", None) or "")
        )

    def _lost_turn_on(self, ws):
        """True when the in-flight turn was fully sent on `ws` and never reached its end-of-stream."""
        return self.last_text_sent and self.has_unsettled_turn_on(ws)

    def _settle_lost_turn(self, ws):
        """Mark the turn lost with `ws`; the caller yields its end-of-stream."""
        self._report_closed_socket(ws)
        logger.error("ElevenLabs WebSocket dropped mid-turn, ending the turn")
        self.current_turn_socket = None  # settled: a second check must not emit again

    def _send_hit_closed_socket(self, end_of_llm_stream):
        """Not fatal: the receiver settles the turn once the socket is drained, or the replacement's isFinal ends it."""
        logger.warning("ElevenLabs socket closed mid-send trace_id=%s", self.ws_trace_id)
        if end_of_llm_stream:
            # no more text is coming, so the turn counts as fully sent; the next turn opens a fresh context
            self.last_text_sent = True
            self.context_id = None

    def _on_push(self, meta_info, text):
        # Mint only for pushes that will actually synthesize — a superseded push must not
        # advance current_turn_context_id, or the prior turn's real isFinal gets suppressed.
        if not self.context_id and self.should_synthesize_response(meta_info.get("sequence_id")):
            self.context_id = str(uuid.uuid4())
            self.current_turn_context_id = self.context_id

    def _take_flushable(self, text, sequence_id, end_of_llm_stream):
        """Units of this turn's text to send now; the unfinished sentence stays held."""
        carried = []
        if sequence_id != self.pending_sequence_id:
            if self.pending_text and self.should_synthesize_response(self.pending_sequence_id):
                carried = [self.pending_text]
            self.pending_text, self.pending_sequence_id = "", sequence_id
        # The LLM wrappers cut pushes at a space and drop it.
        joined = " ".join(f"{self.pending_text} {text or ''}".split())
        units, self.pending_text = split_flushable(joined, end_of_llm_stream)
        return carried + units

    async def handle_interruption(self):
        self.pending_text = ""
        try:
            # Also covers a context already closed at end_of_llm_stream but still draining frames.
            if self.current_turn_context_id:
                # eos_context tells whether this turn had already ended cleanly; compare the two.
                logger.info(
                    "Abandoning context %s eos_context=%s spoken_chars=%s seq_chars=%s",
                    self.current_turn_context_id,
                    self._eos_context_id,
                    len(self.eos_accum_text),
                    self.current_sequence_chars,
                )
                self.context_ids_to_ignore.add(self.current_turn_context_id)
                self.current_turn_context_id = None
                # The interrupted context's end-of-stream is now dropped, so the
                # next turn must be re-detected as new to clear stale queue entries.
                self.current_turn_start_time = None
            if self.context_id:
                # Clear before sending: a send failing on a dead socket must not leave the next turn on an ignored context.
                interrupted_context, self.context_id = self.context_id, None
                self.context_ids_to_ignore.add(interrupted_context)
                await self.websocket.send(json.dumps({"context_id": interrupted_context, "close_context": True}))
        except Exception:
            pass

    async def sender(self, text, sequence_id, end_of_llm_stream=False):
        try:
            if self.conversation_ended:
                return
            if not self.should_synthesize_response(sequence_id):
                logger.info(f"Not synthesizing: sequence_id {sequence_id} not current")
                await self.flush_synthesizer_stream()
                return

            # Before any await, so pushes reach the buffer in order.
            units = self._take_flushable(text, sequence_id, end_of_llm_stream)

            await self._wait_for_ws()

            for unit in units:
                if not self.should_synthesize_response(sequence_id):
                    logger.info(f"Not synthesizing (inner): sequence_id {sequence_id} not current")
                    await self.flush_synthesizer_stream()
                    return
                try:
                    message = {"text": f"{unit} ", "context_id": self.context_id, "flush": True}
                    # ElevenLabs reads voice settings and dictionaries only from a context's first
                    # message; a context opened without them speaks with the voice's stored settings.
                    if self.context_id != self.opened_context_id:
                        message["voice_settings"] = self._voice_settings()
                        if self.pronunciation_dictionary_locators:
                            message["pronunciation_dictionary_locators"] = self.pronunciation_dictionary_locators
                        self.opened_context_id = self.context_id
                    # At the first text actually sent on a ready socket, as the other providers start the clock.
                    if self.ws_send_time is None:
                        self.ws_send_time = time.perf_counter()
                        logger.info(f"WS send trace_id={self.ws_trace_id} first_text_sent")
                    # Claim before sending: text lost into a socket that dies mid-send is still this turn's.
                    self.current_turn_socket = self.websocket
                    await self.websocket.send(json.dumps(message))
                except websockets.exceptions.ConnectionClosed:
                    self._send_hit_closed_socket(end_of_llm_stream)
                    return
                except Exception as e:
                    logger.info(f"Error sending chunk: {e}")
                    self.connection_error = str(e)
                    return

            if end_of_llm_stream:
                self.last_text_sent = True
                try:
                    self.current_turn_socket = self.websocket
                    await self.websocket.send(json.dumps({"text": "", "context_id": self.context_id, "flush": True}))
                    # Closing the context makes ElevenLabs emit isFinal, which the receiver uses
                    # as end-of-stream. The context's remaining frames are still delivered. The
                    # next turn opens a fresh context with its own voice settings.
                    if self.context_id:
                        await self.websocket.send(json.dumps({"context_id": self.context_id, "close_context": True}))
                        self.context_id = None
                except websockets.exceptions.ConnectionClosed:
                    self._send_hit_closed_socket(end_of_llm_stream)
                except Exception as e:
                    logger.info(f"Error sending end-of-stream signal: {e}")
                    self.connection_error = str(e)

        except asyncio.CancelledError:
            logger.info("Sender task was cancelled.")
        except Exception as e:
            logger.error(f"Unexpected error in sender: {e}")

    async def receiver(self):
        """Yields (audio_chunk, text_spoken) tuples, or (b'\\x00', '') for end-of-stream."""
        audio_chunk_count = 0
        last_recv_time = None
        not_connected_since = None
        # Bail out instead of busy-spinning on a persistent recv() error. A stuck
        # recv (e.g. "cannot call recv while another coroutine is already running
        # recv" when two coroutines race the same websocket) would otherwise loop
        # here every few ms with no sleep, flooding logs and starving the event
        # loop so the call never tears down.
        consecutive_errors = 0
        max_consecutive_errors = 10
        # Read every socket, oldest first, until it raises: frames queued before a close are still delivered.
        sockets_to_read = deque()
        last_installed_ws = None
        drained_ws = set()
        reading_ws = None
        while True:
            try:
                if self.conversation_ended:
                    return
                if self.websocket is not None and self.websocket is not last_installed_ws:
                    last_installed_ws = self.websocket
                    sockets_to_read.append(last_installed_ws)
                # A turn drained without its isFinal ends here, whichever of sender/receiver noticed last.
                turn_ws = self.current_turn_socket
                if turn_ws in drained_ws and self._lost_turn_on(turn_ws):
                    self._settle_lost_turn(turn_ws)
                    yield b"\x00", ""
                if not sockets_to_read:
                    if self.connection_error:
                        return
                    now = time.perf_counter()
                    if not_connected_since is None:
                        not_connected_since = now
                    elif now - not_connected_since > 30:
                        logger.error("ElevenLabs receiver: WebSocket never connected after 30s, giving up.")
                        self.connection_error = self.connection_error or "WebSocket never connected"
                        return
                    logger.info("WebSocket is not connected, skipping receive.")
                    await asyncio.sleep(0.10)
                    continue
                else:
                    not_connected_since = None

                recv_start = time.perf_counter()
                reading_ws = sockets_to_read[0]
                response = await reading_ws.recv()
                recv_duration = (time.perf_counter() - recv_start) * 1000
                data = json.loads(response)
                consecutive_errors = 0  # successful recv — reset the error backoff

                ctx = data.get("contextId")
                # Before the ignore check: a rejection that lands on an interrupted context still has to drop them.
                if data.get("error") and self._drop_rejected_dictionaries(data.get("error"), data.get("message")):
                    continue
                if data.get("error") in REJECTED_SOCKET_ERRORS:
                    logger.error(f"ElevenLabs rejected the stream: {data}")
                    self.connection_error = f"ElevenLabs {data['error']}: {data.get('message')}"
                    return
                if ctx in self.context_ids_to_ignore:
                    continue

                if "audio" in data and data["audio"] and self.ws_send_time is not None:
                    audio_chunk_count += 1
                    if audio_chunk_count == 1:
                        time_since_send = (time.perf_counter() - self.ws_send_time) * 1000
                        logger.info(
                            f"WS recv FIRST trace_id={self.ws_trace_id} recv_wait={recv_duration:.0f}ms time_since_send={time_since_send:.0f}ms"
                        )
                    elif recv_duration > 200:
                        gap = (recv_start - last_recv_time) * 1000 if last_recv_time else 0
                        logger.info(
                            f"WS recv SLOW chunk={audio_chunk_count} trace_id={self.ws_trace_id} recv_wait={recv_duration:.0f}ms gap={gap:.0f}ms"
                        )
                    last_recv_time = time.perf_counter()

                if "audio" in data and data["audio"]:
                    chunk = base64.b64decode(data["audio"])
                    try:
                        text_spoken = "".join(data.get("alignment", {}).get("chars", []))
                    except Exception:
                        text_spoken = ""
                    # Accumulate spoken text per context for the end-of-stream match below.
                    if ctx != self.eos_accum_context_id:
                        self.eos_accum_context_id = ctx
                        self.eos_accum_text = ""
                    self.eos_accum_text += text_spoken
                    yield chunk, text_spoken

                emit_eos = False
                if "isFinal" in data and data["isFinal"]:
                    logger.info(f"WS recv isFinal trace_id={self.ws_trace_id}")
                    audio_chunk_count = 0
                    last_recv_time = None
                    emit_eos = True

                elif self.last_text_sent:
                    try:
                        current_norm = self.normalize_text(self.current_text.strip()).replace('"', "").strip()
                        spoken_norm = self.normalize_text(self.eos_accum_text.strip()).replace('"', "").strip()
                        # Strip whitespace before compare: ElevenLabs alignment splits
                        # "first-time" into "first- time", breaking endswith.
                        current_cmp = re.sub(r"\s+", "", current_norm)
                        spoken_cmp = re.sub(r"\s+", "", spoken_norm)
                        # Require ~the whole turn spoken before trusting the suffix match, else a
                        # repeated closer ("Sure." twice, final push "Sure.") matches one segment early.
                        spoken_enough = (
                            self.current_sequence_chars <= 0
                            or len(self.eos_accum_text) >= 0.9 * self.current_sequence_chars
                        )
                        # End the stream only once the WHOLE turn text has been spoken, not when a
                        # truncated frame fragment (e.g. "s.") coincidentally suffixes it (87da790e).
                        if current_cmp and spoken_enough and spoken_cmp.endswith(current_cmp):
                            logger.info(
                                "send end_of_synthesizer_stream spoken_chars=%s seq_chars=%s",
                                len(self.eos_accum_text),
                                self.current_sequence_chars,
                            )
                            emit_eos = True
                    except Exception as e:
                        logger.error(f"Error matching spoken text - {e}")
                        emit_eos = True
                else:
                    logger.info("No audio data in the response")

                # A stale (previous-turn) context's frames must never end the current turn's stream.
                is_stale_context = (
                    ctx is not None and self.current_turn_context_id is not None and ctx != self.current_turn_context_id
                )
                if emit_eos and is_stale_context:
                    logger.info(f"Suppressing end-of-stream from stale context {ctx}")
                # isFinal and the text-match can both fire within one turn; emit end-of-stream
                # only once per context.
                elif emit_eos and not (ctx is not None and ctx == self._eos_context_id):
                    self._eos_context_id = ctx
                    self.current_turn_socket = None  # ended for real: draining its socket must not end it again
                    yield b"\x00", ""

            except websockets.exceptions.ConnectionClosed:
                # Keep looping like v3 and Sarvam: ending here would end generate() for the rest of the call.
                if self.conversation_ended or self.connection_error:
                    return
                self._report_closed_socket(reading_ws)
                if self._closed_for_missing_voice(reading_ws):
                    self.connection_error = f"ElevenLabs voice_id_does_not_exist: {reading_ws.close_reason}"
                    logger.error(self.connection_error)
                    return
                drained_ws.add(reading_ws)
                if sockets_to_read and sockets_to_read[0] is reading_ws:
                    sockets_to_read.popleft()
            except Exception as e:
                consecutive_errors += 1
                logger.error(f"Error occurred in receiver - {e}")
                if consecutive_errors >= max_consecutive_errors:
                    logger.error(
                        f"ElevenLabs receiver: {consecutive_errors} consecutive errors, giving up to avoid busy-spin."
                    )
                    self.connection_error = self.connection_error or str(e)
                    return
                # Back off so a persistent error can't peg the event loop.
                await asyncio.sleep(0.1)

    async def establish_connection(self):
        try:
            start_time = time.perf_counter()
            websocket = await asyncio.wait_for(
                websockets.connect(self.ws_url, ssl=get_ssl_context(self.ws_url)), timeout=10.0
            )
            if hasattr(websocket, "response") and hasattr(websocket.response, "headers"):
                self.ws_trace_id = websocket.response.headers.get("x-trace-id")
                logger.info(f"Elevenlabs WebSocket connected trace_id={self.ws_trace_id}")
            bos_message = {
                "text": " ",
                "voice_settings": self._voice_settings(),
                "generation_config": {
                    "chunk_length_schedule": [50, 80, 120, 150],
                },
                "xi_api_key": self.api_key,
            }
            await websocket.send(json.dumps(bos_message))
            # A new socket knows none of our contexts, so the next message must open its context again.
            self.opened_context_id = None
            if not self.connection_time:
                self.connection_time = round((time.perf_counter() - start_time) * 1000)
            logger.info(f"Connected to {self.ws_url}")
            return websocket
        except asyncio.TimeoutError:
            logger.error("Timeout while connecting to ElevenLabs websocket")
            return None
        except InvalidHandshake as e:
            error_msg = str(e)
            if "401" in error_msg or "403" in error_msg:
                logger.error(f"ElevenLabs authentication failed: Invalid or expired API key - {e}")
            else:
                logger.error(f"ElevenLabs handshake failed: {e}")
            self.connection_error = handshake_rejection("ElevenLabs", e) or self.connection_error
            return None
        except Exception as e:
            logger.error(f"Failed to connect to ElevenLabs: {e}")
            return None


# v3 accepts any stability value but only these three change anything.
STABILITY_PRESETS = (0.0, 0.5, 1.0)
DEFAULT_STABILITY = 0.5
CONNECT_TIMEOUT_S = 10
CLIP_RECV_TIMEOUT_S = 10
CLOSE_TIMEOUT_S = 1
RECONNECT_POLL_INTERVAL_S = 0.05
# The endpoint ignores inactivity_timeout and drops idle sockets at 20s.
KEEP_ALIVE_INTERVAL_S = 8


class ElevenlabsV3Synthesizer(ElevenlabsBase):
    """Eleven v3 over the text-to-dialogue socket: one flush per turn, no contexts."""

    one_shot_matches_stream = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ws_url = self._socket_url(self.wire_format)
        # v3 rejects optimize_streaming_latency with a 400.
        self.api_url = f"https://{self.elevenlabs_host}/v1/text-to-speech/{self.voice}/stream?output_format="
        # Snapped once so the inherited HTTP path matches the streamed voice. temperature is
        # optional in the config and reaches the constructor unvalidated, so it may be None.
        stability = DEFAULT_STABILITY if self.temperature is None else self.temperature
        self.temperature = min(STABILITY_PRESETS, key=lambda preset: abs(preset - stability))
        self._new_turn_pending = True
        self._interrupted = False
        # last_text_sent stays true between turns, so it cannot say whether a turn is still
        # open. This does, and keeps a dropped socket from ending an already-ended turn twice.
        self._turn_eos_emitted = True
        # Sequences flushed on the current socket that ElevenLabs has yet to report finished, oldest first.
        self._flushed_sequences = deque()
        self._connect_lock = asyncio.Lock()
        self._keep_alive_task = None
        self._reconnect_task = None
        self._last_send_time = time.perf_counter()

    def get_sleep_time(self):
        return 0.01

    def _socket_url(self, output_format):
        return (
            f"wss://{self.elevenlabs_host}/v1/text-to-dialogue/stream-input"
            f"?model_id={self.model}&output_format={output_format}&sync_alignment=true"
        )

    def _session_message(self):
        """First message on a socket: stability, clone_strength on v4, and dictionaries for the whole socket."""
        message = {"voices": [self.voice], "voice_settings": {"stability": self.temperature}}
        if self.clone_strength is not None:
            message["voice_settings"]["clone_strength"] = self.clone_strength
        if self.pronunciation_dictionary_locators:
            message["pronunciation_dictionary_locators"] = self.pronunciation_dictionary_locators
        return message

    def _turn_input(self, text_chunk, new_turn):
        # new_turn goes on a turn's first fragment only; per-fragment it would break intonation inside one utterance.
        item = {"text": text_chunk, "voice_id": self.voice}
        if new_turn:
            item["new_turn"] = True
        return {"inputs": [item]}

    async def synthesize_telephony_clip(self, text):
        if not self.use_mulaw:
            return None
        return await self._render_clip(text, self.wire_format)

    async def synthesize_pcm_clip(self, text, sample_rate):
        if int(sample_rate) not in NATIVE_PCM_RATES:
            return None
        return await self._render_clip(text, f"pcm_{int(sample_rate)}")

    async def _render_clip(self, text, output_format):
        """Over a socket of its own, sent the way a call turn is, since an HTTP render sounds unlike the call.

        Raises instead of returning None, so render_clip never falls back to an HTTP render."""
        text_chunks = list(self.text_chunker(text or ""))
        if not text_chunks:
            raise ValueError("ElevenLabs v3 clip has no text")
        url = self._socket_url(output_format)
        websocket = await asyncio.wait_for(
            websockets.connect(url, ssl=get_ssl_context(url), additional_headers={"xi-api-key": self.api_key}),
            timeout=CONNECT_TIMEOUT_S,
        )
        try:
            await websocket.send(json.dumps(self._session_message()))
            for index, text_chunk in enumerate(text_chunks):
                await websocket.send(json.dumps(self._turn_input(text_chunk, new_turn=index == 0)))
            await websocket.send(json.dumps({"flush": True}))
            audio = bytearray()
            while True:
                data = json.loads(await asyncio.wait_for(websocket.recv(), timeout=CLIP_RECV_TIMEOUT_S))
                if data.get("error"):
                    raise RuntimeError(f"ElevenLabs v3 clip error: {data.get('error')} - {data.get('message')}")
                if data.get("audio"):
                    audio += base64.b64decode(data["audio"])
                if data.get("is_final_audio_for_turn"):
                    if not audio:
                        raise RuntimeError("ElevenLabs v3 clip ended without audio")
                    return bytes(audio)
        finally:
            try:
                await asyncio.wait_for(websocket.close(), timeout=CLOSE_TIMEOUT_S)
            except Exception:
                pass

    async def establish_connection(self):
        try:
            start_time = time.perf_counter()
            websocket = await asyncio.wait_for(
                websockets.connect(
                    self.ws_url,
                    ssl=get_ssl_context(self.ws_url),
                    additional_headers={"xi-api-key": self.api_key},
                ),
                timeout=CONNECT_TIMEOUT_S,
            )
            if hasattr(websocket, "response") and hasattr(websocket.response, "headers"):
                self.ws_trace_id = websocket.response.headers.get("x-trace-id")
                logger.info(f"Elevenlabs v3 WebSocket connected trace_id={self.ws_trace_id}")
            await websocket.send(json.dumps(self._session_message()))
            self._last_send_time = time.perf_counter()
            self._new_turn_pending = True
            # A new socket never answers the old one's flushes.
            self._flushed_sequences.clear()
            # Teardown is over once a replacement is up.
            self._interrupted = False
            if not self.connection_time:
                self.connection_time = round((time.perf_counter() - start_time) * 1000)
            logger.info(f"Connected to {self.ws_url}")
            return websocket
        except asyncio.TimeoutError:
            logger.error("Timeout while connecting to ElevenLabs v3 websocket")
            return None
        except InvalidHandshake as e:
            error_msg = str(e)
            if "401" in error_msg or "403" in error_msg:
                logger.error(f"ElevenLabs v3 authentication failed: invalid or expired API key - {e}")
            else:
                logger.error(f"ElevenLabs v3 handshake failed: {e}")
            self.connection_error = handshake_rejection("ElevenLabs", e) or self.connection_error
            return None
        except Exception as e:
            logger.error(f"Failed to connect to ElevenLabs v3: {e}")
            return None

    async def _ensure_connection(self):
        """Reconnect if down, serialised so two callers cannot both dial and leak a socket."""
        async with self._connect_lock:
            if self.conversation_ended:
                return False
            if self._is_ws_connected():
                return True
            websocket = await self.establish_connection()
            if websocket is None:
                return False
            self.websocket = websocket
            self.websocket_ready.set()
            return True

    async def monitor_connection(self):
        consecutive_failures = 0
        rejections = CloseRejections(self.provider_name, 3)
        while consecutive_failures < 3 and not self.conversation_ended:
            if not self._is_ws_connected():
                rejection = rejections.closed(self.websocket)
                if rejection:
                    self.connection_error = self.connection_error or rejection
                    break
                logger.info("Re-establishing ElevenLabs v3 connection...")
                if await self._ensure_connection():
                    consecutive_failures = 0
                else:
                    consecutive_failures += 1
                    logger.warning(f"ElevenLabs v3 connection failed (attempt {consecutive_failures}/3)")
                    if consecutive_failures >= 3:
                        logger.error("Max connection failures reached for ElevenLabs v3")
                        self.connection_error = self.connection_error or "Max connection failures reached"
                        break
            else:
                rejections.seen_open()
            if self._keep_alive_task is None or self._keep_alive_task.done():
                self._keep_alive_task = asyncio.create_task(self._keep_alive_loop())
            await asyncio.sleep(1)

    async def _keep_alive_loop(self):
        """Hold the socket open through long stretches of caller speech."""
        while not self.conversation_ended and not self.connection_error:
            await asyncio.sleep(1)
            if not self._is_ws_connected():
                continue
            if time.perf_counter() - self._last_send_time < KEEP_ALIVE_INTERVAL_S:
                continue
            try:
                await self.websocket.send(json.dumps({"keep_alive": True}))
                self._last_send_time = time.perf_counter()
            except Exception as e:
                logger.info(f"ElevenLabs v3 keep_alive failed: {e}")

    async def handle_interruption(self):
        """Drop the socket and dial a replacement, since nothing here cancels a turn."""
        # No network I/O: the caller awaits this on the interruption path. Detaching the
        # socket synchronously also stops the receiver reading the abandoned turn.
        try:
            self.current_turn_start_time = None
            self._new_turn_pending = True
            self._interrupted = True
            old_ws, self.websocket = self.websocket, None
            if self._reconnect_task and not self._reconnect_task.done():
                self._reconnect_task.cancel()
            # Referenced so the task is not garbage collected before it reconnects.
            self._reconnect_task = asyncio.create_task(self._recycle_socket(old_ws))
        except Exception as e:
            logger.info(f"Error handling ElevenLabs v3 interruption: {e}")

    def _classify_lost_socket(self, where):
        """Classify a lost socket: ours to abandon quietly, the provider's to report."""
        # A swallowed provider drop leaves the turn with no end-of-stream, so the final mark
        # never reaches the output handler and playback stays marked as in progress.
        self._new_turn_pending = True
        if self._interrupted:
            logger.info(f"ElevenLabs v3 socket closed by barge-in {where}, abandoning turn")
            return
        logger.error(f"ElevenLabs v3 socket dropped {where}")
        self.connection_error = f"socket dropped {where}"

    async def _recycle_socket(self, old_ws):
        """Close the abandoned socket and dial its replacement, off the barge-in path."""
        if old_ws is not None:
            try:
                await asyncio.wait_for(old_ws.close(), timeout=CLOSE_TIMEOUT_S)
            except Exception:
                pass
        await self._ensure_connection()

    async def sender(self, text, sequence_id, end_of_llm_stream=False):
        try:
            if self.conversation_ended:
                return
            if not self.should_synthesize_response(sequence_id):
                logger.info(f"Not synthesizing: sequence_id {sequence_id} not current")
                await self.flush_synthesizer_stream()
                return

            # Tighter than the 1s default: every barge-in redials, and the next turn should
            # not wait a full poll tick on a socket that reconnects in about 200ms.
            await self._wait_for_ws(poll_interval=RECONNECT_POLL_INTERVAL_S)

            if text != "":
                for text_chunk in self.text_chunker(text):
                    if not self.should_synthesize_response(sequence_id):
                        logger.info(f"Not synthesizing (inner): sequence_id {sequence_id} not current")
                        await self.flush_synthesizer_stream()
                        return
                    try:
                        if self.ws_send_time is None:
                            self.ws_send_time = time.perf_counter()
                            self._turn_eos_emitted = False
                            logger.info(f"WS send trace_id={self.ws_trace_id} first_text_sent")
                        payload = self._turn_input(text_chunk, self._new_turn_pending)
                        self._new_turn_pending = False
                        ws = self.websocket
                        if ws is None:
                            self._classify_lost_socket("mid-send")
                            return
                        await ws.send(json.dumps(payload))
                        self._last_send_time = time.perf_counter()
                    except websockets.exceptions.ConnectionClosed:
                        self._classify_lost_socket("mid-send")
                        return
                    except Exception as e:
                        logger.info(f"Error sending chunk: {e}")
                        self.connection_error = str(e)
                        return

            if end_of_llm_stream:
                self.last_text_sent = True
                try:
                    # Closes the turn with is_final_audio_for_turn. close_socket would end
                    # the session rather than the turn.
                    ws = self.websocket
                    if ws is None:
                        self._classify_lost_socket("before flush")
                        return
                    self._flushed_sequences.append(sequence_id)
                    await ws.send(json.dumps({"flush": True}))
                    self._last_send_time = time.perf_counter()
                    self._new_turn_pending = True
                except websockets.exceptions.ConnectionClosed:
                    self._classify_lost_socket("before flush")
                except Exception as e:
                    logger.info(f"Error sending end-of-stream signal: {e}")
                    self.connection_error = str(e)

        except asyncio.CancelledError:
            logger.info("Sender task was cancelled.")
        except Exception as e:
            logger.error(f"Unexpected error in sender: {e}")

    async def receiver(self):
        """Yields (audio_chunk, text_spoken) tuples; a turn ends with (b'\\x00', '', sequence_id) when ElevenLabs
        reports that sequence's flush finished, or (b'\\x00', '') when it ends any other way."""
        audio_chunk_count = 0
        not_connected_since = None
        consecutive_errors = 0
        max_consecutive_errors = 10
        while True:
            try:
                if self.conversation_ended:
                    return
                if not self._is_ws_connected():
                    if self.connection_error:
                        return
                    now = time.perf_counter()
                    if not_connected_since is None:
                        not_connected_since = now
                    elif now - not_connected_since > 30:
                        logger.error("ElevenLabs v3 receiver: WebSocket never connected after 30s, giving up.")
                        self.connection_error = self.connection_error or "WebSocket never connected"
                        return
                    await asyncio.sleep(0.10)
                    continue
                else:
                    not_connected_since = None

                recv_start = time.perf_counter()
                ws = self.websocket
                response = await ws.recv()
                recv_duration = (time.perf_counter() - recv_start) * 1000
                data = json.loads(response)
                consecutive_errors = 0

                if data.get("error"):
                    if self._drop_rejected_dictionaries(data.get("error"), data.get("message")):
                        # They ride on the socket's first message, so redial; end any turn that was speaking on it.
                        await self.handle_interruption()
                        if not self._turn_eos_emitted:
                            self._turn_eos_emitted = True
                            yield b"\x00", ""
                        continue
                    logger.error(f"ElevenLabs v3 error: {data.get('error')} - {data.get('message')}")
                    self.connection_error = data.get("message") or data.get("error")
                    return

                if data.get("audio"):
                    if self.ws_send_time is not None:
                        audio_chunk_count += 1
                        if audio_chunk_count == 1:
                            time_since_send = (time.perf_counter() - self.ws_send_time) * 1000
                            logger.info(
                                f"WS recv FIRST trace_id={self.ws_trace_id} recv_wait={recv_duration:.0f}ms "
                                f"time_since_send={time_since_send:.0f}ms"
                            )
                        elif recv_duration > 200:
                            logger.info(
                                f"WS recv SLOW chunk={audio_chunk_count} trace_id={self.ws_trace_id} "
                                f"recv_wait={recv_duration:.0f}ms"
                            )
                    chunk = base64.b64decode(data["audio"])
                    try:
                        text_spoken = "".join(data.get("alignment", {}).get("chars", []))
                    except Exception:
                        text_spoken = ""
                    yield chunk, text_spoken

                # Standalone message, no audio, once per flush. The only per-turn end
                # marker; is_final arrives only when the session closes.
                if data.get("is_final_audio_for_turn"):
                    logger.info(f"WS recv is_final_audio_for_turn trace_id={self.ws_trace_id}")
                    audio_chunk_count = 0
                    self._turn_eos_emitted = True
                    # A turn end read off a socket dropped since answers none of the current socket's flushes.
                    current = ws is self.websocket and self._flushed_sequences
                    yield b"\x00", "", self._flushed_sequences.popleft() if current else None

            except websockets.exceptions.ConnectionClosed:
                # Keep looping rather than breaking as v1 does: barge-in closes the socket
                # routinely, and returning here would end generate() for the rest of the call.
                if self.conversation_ended or self.connection_error:
                    return
                if self._interrupted:
                    logger.info("ElevenLabs v3 WebSocket closed by barge-in, waiting for reconnect")
                else:
                    # Dropped after the flush but before is_final_audio_for_turn. End the turn
                    # explicitly, or playback stays marked as in progress for the whole call.
                    logger.error("ElevenLabs v3 WebSocket dropped by provider, ending the turn")
                    if self.last_text_sent and not self._turn_eos_emitted:
                        self._turn_eos_emitted = True
                        yield b"\x00", ""
                audio_chunk_count = 0
                await asyncio.sleep(0.05)
            except Exception as e:
                consecutive_errors += 1
                logger.error(f"Error occurred in receiver - {e}")
                if consecutive_errors >= max_consecutive_errors:
                    logger.error(
                        f"ElevenLabs v3 receiver: {consecutive_errors} consecutive errors, giving up to avoid busy-spin."
                    )
                    self.connection_error = self.connection_error or str(e)
                    return
                await asyncio.sleep(0.1)

    async def close_connection(self):
        """Also stop the keep-alive and any redial a barge-in started, or they would reopen the socket closed here."""
        for task in (self._keep_alive_task, self._reconnect_task):
            if task:
                task.cancel()
        self._keep_alive_task = None
        self._reconnect_task = None
        await super().close_connection()

    async def cleanup(self):
        for task in (self._keep_alive_task, self._reconnect_task):
            if task:
                task.cancel()
        self._keep_alive_task = None
        self._reconnect_task = None
        await super().cleanup()
