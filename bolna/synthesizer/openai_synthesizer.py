import asyncio
import os
import re
import subprocess
import time
from contextlib import aclosing
from enum import Enum, auto
from typing import NamedTuple, Optional

import httpx
from dotenv import load_dotenv
from openai import DEFAULT_MAX_RETRIES, DEFAULT_TIMEOUT, AsyncOpenAI, DefaultAsyncHttpxClient
from pydub import AudioSegment

from .base_synthesizer import BaseSynthesizer
from .pcm_shaping import FINAL_TAIL_MS, PcmEdgeTrimmer, split_speakable
from bolna.constants import NO_API_KEY, OPENAI_TTS_SPEED_MAX, OPENAI_TTS_SPEED_MIN
from bolna.helpers.function_calling_helpers import SSRFError, guarded_transport, validate_outbound_url
from bolna.helpers.limits import CUSTOM_TTS_DEADLINE_SECONDS, CUSTOM_TTS_MAX_AUDIO_BYTES
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import (
    StreamingPcmResampler,
    convert_audio_to_wav,
    create_ws_data_packet,
    pcm_to_ulaw,
    pcm_to_wav_bytes,
    primary_language_code,
    resample,
)

logger = configure_logger(__name__)
load_dotenv()

_CUSTOM_ENDPOINT_TIMEOUT_SECONDS = 20
# Our own servers answer fast or not at all: a stalled request fails within seconds, and one retry rides out a blip
# before the error reaches the call (and its fallback, if the agent has one).
_PLATFORM_TIMEOUT = httpx.Timeout(20.0, connect=2.0, read=5.0)
# The load balancer keeps idle connections open far longer than httpx's 5 s, so the call-start warm-up and
# a quiet stretch of the call still reuse the connection.
_PLATFORM_CONNECTION_LIMITS = httpx.Limits(keepalive_expiry=120)
MULAW_SAMPLE_RATE = 8000
# What _next_audio returns when handle_interruption woke it.
_WOKEN = object()


class _PcmChunk(NamedTuple):
    audio: bytes
    # Set on a request's closing chunk only: how much of its closing pause already went out with the speech.
    closing_pause_ms: Optional[int] = None


class SpeechRequestRefused(Exception):
    """Raised when a customer's speech server sends a request more audio than it may hold, or for too long."""


class _RequestBound:
    """Fails a customer's speech request once its audio passes the byte cap or the request passes its deadline."""

    def __init__(self):
        self.max_audio_bytes = CUSTOM_TTS_MAX_AUDIO_BYTES.current()
        self.deadline_seconds = CUSTOM_TTS_DEADLINE_SECONDS.current()
        self.started = time.monotonic()
        self.received = 0

    def check(self, chunk):
        self.received += len(chunk)
        if self.received > self.max_audio_bytes:
            CUSTOM_TTS_MAX_AUDIO_BYTES.exceeded(self.received)
            raise SpeechRequestRefused("the speech server sent more audio than one request may hold")
        elapsed = time.monotonic() - self.started
        if elapsed > self.deadline_seconds:
            CUSTOM_TTS_DEADLINE_SECONDS.exceeded(round(elapsed, 1))
            raise SpeechRequestRefused(f"the speech server was still sending after {self.deadline_seconds:g} seconds")


def _without_id3_tags(clip):
    """An MP3 from where its audio starts: ffmpeg unpacks a leading tag in full, however large that makes it."""
    start = 0
    while clip[start : start + 3] == b"ID3":
        size = 0
        for byte in clip[start + 6 : start + 10]:
            size = size << 7 | byte & 0x7F
        start += 10 + size
    return clip[start:]


def _customer_mp3_to_wav(audio):
    """A customer's clip as WAV, refused when it is not MP3 or holds more audio than one request may."""
    max_bytes = CUSTOM_TTS_MAX_AUDIO_BYTES.current()
    # One reader and one decoder are named, so neither the bytes nor any cover art in them picks another. The cache
    # lets the reader see the clip's end, where it trims the encoder's padding.
    reader = ["-f", "mp3", "-codec_whitelist", "mp3float", "-read_ahead_limit", "-1", "-i", "cache:pipe:0"]
    writer = ["-vn", "-f", "wav", "-fs", str(max_bytes), "pipe:1"]
    decoded = subprocess.run(
        ["ffmpeg", "-v", "quiet", *reader, *writer],
        input=_without_id3_tags(audio),
        stdout=subprocess.PIPE,
        timeout=_CUSTOM_ENDPOINT_TIMEOUT_SECONDS,
    )
    if decoded.returncode or not decoded.stdout:
        raise SpeechRequestRefused("the speech server did not send an mp3 clip")
    if len(decoded.stdout) >= max_bytes:
        CUSTOM_TTS_MAX_AUDIO_BYTES.exceeded(len(decoded.stdout))
        raise SpeechRequestRefused("the speech server sent more audio than one request may hold")
    # A piped WAV's header has no sizes in it; the one written here does.
    clip = AudioSegment(decoded.stdout)
    return pcm_to_wav_bytes(clip.raw_data, sample_rate=clip.frame_rate, num_channels=clip.channels)


class _StreamStop(Enum):
    """Why a request's audio stopped before the server finished sending it."""

    INTERRUPTED = auto()
    RETIRED = auto()
    FAILED = auto()


_LANGUAGE_CODE = re.compile(r"[a-z]{2}")


def _primary_language(language):
    """ "hi-IN" to "hi", a hint the server may ignore; None for anything else ("multi", "auto"): the server infers it."""
    code = primary_language_code(language)
    return code if code and _LANGUAGE_CODE.fullmatch(code) else None


# OpenAI's deprecations page: these models back /v1/audio/speech and are all
# scheduled for shutdown on the same date.
OPENAI_TTS_SHUTDOWN_MODELS = {"tts-1", "tts-1-hd", "gpt-4o-mini-tts"}
OPENAI_TTS_SHUTDOWN_DATE = "January 6, 2027"


def openai_tts_deprecation_warning(model: str) -> Optional[str]:
    """None for current models; a migration warning for models OpenAI has
    scheduled for shutdown (they back /v1/audio/speech, so requests fail
    after the cutoff)."""
    if model in OPENAI_TTS_SHUTDOWN_MODELS:
        return (
            f"OpenAI TTS model '{model}' is scheduled for shutdown on {OPENAI_TTS_SHUTDOWN_DATE} "
            "(see OpenAI's deprecations page). Every request to /v1/audio/speech with it fails after "
            "that date - consider switching the synthesizer to another provider Bolna supports "
            "(e.g. ElevenLabs, Deepgram, Smallest) or moving to OpenAI's Realtime API workflow."
        )
    return None


class OPENAISynthesizer(BaseSynthesizer):
    def __init__(
        self,
        voice,
        audio_format="mp3",
        model="tts-1",
        stream=False,
        sampling_rate=8000,
        buffer_size=400,
        speed=1.0,
        endpoint=None,
        extra_body=None,
        response_format="mp3",
        pcm_sample_rate=24000,
        language=None,
        platform_endpoint=False,
        **kwargs,
    ):
        super().__init__(kwargs.get("task_manager_instance"), stream, buffer_size)
        self.voice = voice
        self.model = model
        shutdown_warning = openai_tts_deprecation_warning(self.model)
        if shutdown_warning:
            logger.warning(shutdown_warning)
        self.sample_rate = int(sampling_rate) if isinstance(sampling_rate, str) else sampling_rate
        self.speed = float(speed)
        if not OPENAI_TTS_SPEED_MIN <= self.speed <= OPENAI_TTS_SPEED_MAX:
            raise ValueError(f"OpenAI speed must be between {OPENAI_TTS_SPEED_MIN} and {OPENAI_TTS_SPEED_MAX}")
        self.stream = False
        # Only OpenAI's own API takes the OpenAI key from the environment.
        if endpoint:
            api_key = kwargs.get("synthesizer_key") or NO_API_KEY
        else:
            api_key = kwargs.get("synthesizer_key", os.getenv("OPENAI_API_KEY"))
        self.endpoint = endpoint
        # Only a customer's endpoint takes extra params; OpenAI's own API never gets them.
        extra_body = dict(extra_body) if endpoint and extra_body else None
        # A format among them also decides how the audio is read, so the request and the reading agree.
        if extra_body and "response_format" in extra_body:
            response_format = extra_body.pop("response_format")
        self.extra_body = extra_body or None
        # Only our own servers are told the language; a customer's server never asked for the field.
        self.platform_endpoint = platform_endpoint
        self.pcm_sample_rate = int(pcm_sample_rate)
        self.language = _primary_language(language) if platform_endpoint else None
        self._endpoint_checked = endpoint is None or platform_endpoint
        self._customer_endpoint = bool(endpoint) and not platform_endpoint
        # Our own endpoint comes from the server's environment and may be private; only a customer's is guarded.
        if platform_endpoint:
            http_client = DefaultAsyncHttpxClient(follow_redirects=False, limits=_PLATFORM_CONNECTION_LIMITS)
            timeout, max_retries = _PLATFORM_TIMEOUT, 1
        elif endpoint:
            http_client = DefaultAsyncHttpxClient(follow_redirects=False, transport=guarded_transport())
            timeout, max_retries = _CUSTOM_ENDPOINT_TIMEOUT_SECONDS, 1
        else:
            http_client, timeout, max_retries = None, DEFAULT_TIMEOUT, DEFAULT_MAX_RETRIES
        self.async_client = AsyncOpenAI(
            api_key=api_key, base_url=endpoint, http_client=http_client, timeout=timeout, max_retries=max_retries
        )
        # Raw PCM, from our servers or a customer's that asked for it, plays as it arrives; mp3 needs the whole clip.
        self.streams_pcm = bool(endpoint) and response_format == "pcm"
        self.use_mulaw = kwargs.get("use_mulaw", False)
        if self.streams_pcm:
            target_rate = MULAW_SAMPLE_RATE if self.use_mulaw else self.sample_rate
            self.pcm_resampler = StreamingPcmResampler(self.pcm_sample_rate, target_rate)
            # The end of a piece that stops mid-sentence, spoken with the turn's next piece.
            self._held_text = ""
            self._interruptions = 0
            # Set while a read is in flight; handle_interruption resolves it to stop waiting on the server.
            self._wake = None
            self._stream_sequence = None
            # The open turn was closed early by a failed request; its later pieces are dropped.
            self._turn_dropped = False
            # The text of the open turn's requests that ended in full.
            self._turn_rendered = []

    def supports_websocket(self):
        return True

    def get_sleep_time(self):
        return 0.01 if self.streams_pcm else super().get_sleep_time()

    # ------------------------------------------------------------------
    # BaseSynthesizer hooks
    # ------------------------------------------------------------------

    def _process_http_audio(self, audio):
        # A customer's clip is WAV by now; OpenAI returns mp3.
        wav = audio if self._customer_endpoint else convert_audio_to_wav(audio, "mp3")
        return resample(wav, self.sample_rate, format="wav")

    def _request_extras(self):
        if self.language is None:
            return self.extra_body
        return {**(self.extra_body or {}), "language": self.language}

    async def set_target_language(self, language):
        if self.platform_endpoint and language:
            self.language = _primary_language(language)

    async def _check_endpoint(self):
        if self._endpoint_checked:
            return
        try:
            await validate_outbound_url(self.endpoint)
        except SSRFError as e:
            logger.warning(f"Blocked custom TTS endpoint: {e}")
            reason = "it resolves to a non-public address" if "address" in str(e) else str(e)
            raise SSRFError(f"Custom TTS endpoint rejected: {reason}") from None
        self._endpoint_checked = True

    def _speech_request(self, text, response_format):
        return {
            "model": self.model,
            "voice": self.voice,
            "response_format": response_format,
            "input": text,
            "speed": self.speed,
            "extra_body": self._request_extras(),
        }

    async def _generate_http(self, text, response_format="mp3"):
        await self._check_endpoint()
        request = self._speech_request(text, response_format)
        if not self._customer_endpoint:
            spoken_response = await self.async_client.audio.speech.create(**request)
            return b"".join(spoken_response.iter_bytes(chunk_size=4096))
        bound = _RequestBound()
        audio = bytearray()
        async with self.async_client.audio.speech.with_streaming_response.create(**request) as response:
            async for chunk in response.iter_bytes():
                bound.check(chunk)
                audio += chunk
        if audio and response_format == "mp3":
            return await asyncio.to_thread(_customer_mp3_to_wav, audio)
        return bytes(audio)

    async def synthesize(self, text):
        if not self.streams_pcm:
            return await self._generate_http(text)
        # A PCM server's clip comes back as WAV, whose header carries the rate; callers decode nothing else for it.
        audio = await self._generate_http(text, response_format="pcm")
        trimmer = PcmEdgeTrimmer(self.pcm_sample_rate)
        audio = trimmer.feed(audio or b"") + trimmer.finish(FINAL_TAIL_MS)
        return pcm_to_wav_bytes(audio, sample_rate=self.pcm_sample_rate) if audio else None

    async def generate(self):
        loop = self._generate_pcm_stream_loop() if self.streams_pcm else self._generate_http_loop()
        async for packet in loop:
            yield packet

    async def cleanup(self):
        await self.async_client.close()

    # ------------------------------------------------------------------
    # Streamed PCM: one request per text piece, audio forwarded chunk by chunk
    # ------------------------------------------------------------------

    async def handle_interruption(self):
        if not self.streams_pcm:
            return
        self._interruptions += 1
        self._reset_pcm_stream()
        # Wakes the loop out of a read that may never return; it then sees the count has moved.
        if self._wake is not None and not self._wake.done():
            self._wake.set_result(None)

    async def monitor_connection(self):
        """Open the connection at call start, so the first reply does not pay for the handshake."""
        if not self.streams_pcm:
            return
        started = time.perf_counter()
        try:
            await self._check_endpoint()
            await self.async_client.models.list()
        except Exception as e:
            logger.info(f"Speech endpoint warm-up did not complete: {e}")
            return
        self.connection_time = round((time.perf_counter() - started) * 1000)

    def _reset_pcm_stream(self):
        self.pcm_resampler.reset()
        self._held_text = ""
        self._turn_dropped = False
        self._turn_rendered = []
        self.first_chunk_generated = False

    def _convert_pcm_chunk(self, data):
        """Resample whole samples as part of one stream; mu-law for telephony."""
        audio = self.pcm_resampler.process(data) if data else b""
        return pcm_to_ulaw(audio) if self.use_mulaw and audio else audio

    async def _stream_pcm(self, text, tail_ms, pad_tail):
        """One request as _PcmChunks, the last closing it with tail_ms of silence after the speech, padded to it when
        pad_tail."""
        await self._check_endpoint()
        # Silence inside the speech passes on as it arrives, up to the tail's length; only the excess waits.
        trimmer = PcmEdgeTrimmer(self.pcm_sample_rate, pass_ms=tail_ms)
        bound = _RequestBound() if self._customer_endpoint else None
        async with self.async_client.audio.speech.with_streaming_response.create(
            **self._speech_request(text, "pcm")
        ) as response:
            async for chunk in response.iter_bytes():
                if bound:
                    bound.check(chunk)
                audio = self._convert_pcm_chunk(trimmer.feed(chunk))
                if audio:
                    yield _PcmChunk(audio)
        # Always sent, even as a frame of silence: the request's text rides on its closing chunk.
        closing_pause_ms = trimmer.passed_ms
        tail = trimmer.finish(tail_ms, pad=pad_tail) or bytes(trimmer.frame_bytes)
        yield _PcmChunk(self._convert_pcm_chunk(tail), closing_pause_ms)

    async def _next_audio(self, stream):
        """The stream's next _PcmChunk, None at its end, or _WOKEN once handle_interruption ends the wait.

        A barge-in only stops the read, never this task, so a cancel from outside always gets through."""

        async def read():
            try:
                return await stream.__anext__()
            except StopAsyncIteration:
                return None

        reading = asyncio.ensure_future(read())
        self._wake = asyncio.get_running_loop().create_future()
        cancelled = False
        try:
            await asyncio.wait({reading, self._wake}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            cancelled = True
        self._wake = None
        if not reading.done():
            reading.cancel()
        # The stream is closed next, so the read must have stopped running, however often this task is cancelled.
        while not reading.done():
            try:
                await asyncio.wait({reading})
            except asyncio.CancelledError:
                cancelled = True
        if cancelled:
            if not reading.cancelled():
                reading.exception()
            raise asyncio.CancelledError
        if reading.cancelled():
            return _WOKEN
        return reading.result()

    def _audio_packet(self, chunk, meta_info, text, started):
        """A packet of one request's audio. Only the turn's end packet closes it; the closing chunk carries the text."""
        packet_meta = {**meta_info, "end_of_llm_stream": False, "text_synthesized": ""}
        if chunk.closing_pause_ms is not None:
            packet_meta["text_synthesized"] = f"{text} "
            packet_meta["closing_pause_ms"] = chunk.closing_pause_ms
            self._turn_rendered.append(text)
        if self._timed_turn.get("first_result_latency_ms") is None:
            latency = time.perf_counter() - started
            self._timed_turn["first_result_latency_ms"] = round(latency * 1000)
            self._upsert_turn_latency(dict(self._timed_turn))
            packet_meta["synthesizer_latency"] = latency
        self._stamp_first_chunk(packet_meta)
        self._stamp_mark_id(packet_meta)
        return create_ws_data_packet(chunk.audio, packet_meta)

    def _record_failed_request(self, error, sequence_id):
        logger.error(f"Speech request failed after the turn's audio began, closing sequence_id {sequence_id}: {error}")
        if self.task_manager_instance is not None:
            self.task_manager_instance.record_non_fatal_synthesizer_error(
                {"error_type": "tts_request_failed", "error": str(error), "sequence_id": sequence_id}
            )

    async def _generate_pcm_stream_loop(self):
        while True:
            message = await self.internal_queue.get()
            meta_info, text = message.get("meta_info"), message.get("data")
            sequence_id = meta_info.get("sequence_id")
            final = bool(meta_info.get("end_of_llm_stream"))
            if not self.should_synthesize_response(sequence_id):
                logger.info(f"Not synthesizing: sequence_id {sequence_id} not current")
                continue
            if sequence_id != self._stream_sequence:
                # Nothing of an abandoned reply's stream leaks into the next one.
                self._reset_pcm_stream()
                self._stream_sequence = sequence_id
            if self._turn_dropped:
                if final:
                    self._turn_dropped = False
                continue

            text = f"{self._held_text} {text or ''}".strip()
            # A piece that stops mid-sentence would be rendered as a sentence of its own; its end waits for the rest.
            text, self._held_text, pause_ms = (text, "", FINAL_TAIL_MS) if final else split_speakable(text)

            meta_info["format"] = "mulaw" if self.use_mulaw else "pcm"
            meta_info["text"] = text
            meta_info["is_cached"] = False

            outcome = None
            if text:
                self.synthesized_characters += len(text)
                started = time.perf_counter()
                self._begin_turn_timing(meta_info, started)
                # Canned speech shares sequence -1, which never retires, so a barge-in is seen by its count.
                interruptions = self._interruptions

                def stopped():
                    if self._interruptions != interruptions:
                        return _StreamStop.INTERRUPTED
                    return None if self.should_synthesize_response(sequence_id) else _StreamStop.RETIRED

                try:
                    async with aclosing(self._stream_pcm(text, pause_ms, pad_tail=not final)) as stream:
                        # Checked before every read too: a barge-in while this loop sat at its yield cancelled none.
                        while (outcome := stopped()) is None:
                            try:
                                chunk = await self._next_audio(stream)
                            except Exception as e:
                                # A request nobody is waiting for any more must not end the call.
                                if stopped():
                                    continue
                                if not self.first_chunk_generated:
                                    raise
                                self._record_failed_request(e, sequence_id)
                                outcome = _StreamStop.FAILED
                                break
                            if chunk is None:
                                break
                            if chunk is _WOKEN or stopped():
                                continue
                            if chunk.audio:
                                yield self._audio_packet(chunk, meta_info, text, started)
                except asyncio.CancelledError:
                    # Cancelled from outside, as a pool switch does: the leg's next reply starts clean.
                    self._reset_pcm_stream()
                    raise

                if outcome is _StreamStop.INTERRUPTED:
                    logger.info(f"Stopping stream: sequence_id {sequence_id} was interrupted")
                    continue
                if outcome is _StreamStop.RETIRED:
                    logger.info(f"Stopping stream: sequence_id {sequence_id} not current")
                    self._reset_pcm_stream()
                    # The consumer clears its playing flag on a retired sequence's end packet.
                    retired = {
                        "sequence_id": sequence_id,
                        "end_of_synthesizer_stream": True,
                        "format": meta_info["format"],
                    }
                    yield create_ws_data_packet(b"\x00", retired)
                    continue
                if outcome is _StreamStop.FAILED:
                    # The turn ends with what it already played; its end packet goes out now, saying what that was.
                    meta_info["end_of_llm_stream"] = True
                    meta_info["synthesis_failed"] = True
                    meta_info["text_rendered"] = " ".join(self._turn_rendered)
                self._finish_chunk_timing(meta_info, len(text), started, time.perf_counter())

            if final or outcome is _StreamStop.FAILED:
                self._reset_pcm_stream()
                if not final:
                    self._turn_dropped = True
                self._stamp_end_of_stream(meta_info)
                self._stamp_mark_id(meta_info)
                yield create_ws_data_packet(b"\x00", meta_info)
