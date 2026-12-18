"""Zoom Scribe Live audio and events on Bolna's realtime transcriber queues."""

import asyncio
import json
import os
import time
from uuid import uuid4

from pydantic import BaseModel, Field
from websockets.exceptions import ConnectionClosed

from bolna import __version__
from bolna.constants import AUTO_LANGUAGE_VALUES, ZOOM_SCRIBE_MAX_PHRASES
from bolna.enums import TranscriberProvider
from bolna.helpers.asr_keywords import keyword_terms
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import StreamingPcmResampler, timestamp_ms, ulaw_to_pcm

from .realtime_transcriber import COMPLETED, DELTA, RealtimeTranscriber

logger = configure_logger(__name__)
LIVE_URL = "wss://api.zoom.us/v2/aiservices/scribe/live"
SAMPLE_RATE = 16000
PCM_FRAME_BYTES = 2 * SAMPLE_RATE // 10  # 100 ms of mono PCM16.
MULTILINGUAL = "zoom-scribe-multilingual"
LOCALES = {
    "zh": "zh-CN",
    "en": "en-US",
    "fr": "fr-FR",
    "it": "it-IT",
    "pt": "pt-BR",
    "ja": "ja-JP",
    "ar": "ar-SA",
    "ko": "ko-KR",
    "de": "de-DE",
    "es": "es-ES",
}
ALTERNATE_LOCALES = {"pt-pt": "pt-PT", "ar-ae": "ar-AE"}
MODEL_LANGUAGES = {f"zoom-scribe-{language}": language for language in LOCALES}
MODEL_LANGUAGES["zoom-scribe-en-pro"] = "en"


def _locale(language):
    normalized = language.strip().lower().replace("_", "-")
    locale = ALTERNATE_LOCALES.get(normalized) or LOCALES.get(normalized.split("-", 1)[0])
    if not locale:
        raise ValueError(f"Unsupported Zoom Scribe language: {language!r}")
    return locale


class ZoomScribeConfig(BaseModel):
    silence_duration_ms: int | None = Field(default=None, ge=200, le=2000)


def resolve_zoom_languages(model, language, language_hints):
    """Shared by agent validation and direct provider construction."""
    if model != MULTILINGUAL and model not in MODEL_LANGUAGES:
        raise ValueError(f"Unsupported Zoom Scribe Live model: {model!r}")
    if not language or language.strip().lower() in AUTO_LANGUAGE_VALUES:
        language = MODEL_LANGUAGES.get(model)
    locale = _locale(language) if language else None
    hints = list(dict.fromkeys(_locale(hint) for hint in language_hints or [] if hint.strip()))
    if model != MULTILINGUAL:
        if locale.split("-")[0] != MODEL_LANGUAGES[model]:
            raise ValueError(f"Unsupported language {language!r} for Zoom Scribe model {model!r}")
        return language, locale, []
    # The preferred initial language must also be a detection candidate.
    if hints and locale and locale not in hints:
        hints.append(locale)
    return language, locale, hints


class ZoomScribeTranscriber(RealtimeTranscriber):
    TRANSCRIBER_PROVIDER = TranscriberProvider.ZOOM_SCRIBE.value
    SERVER_SILENCE_MS = 350
    KEEPALIVE_S = 5.0
    SUBPROTOCOLS = ["live-asr"]
    SESSION_READY_EVENTS = ("session.updated",)
    eager_end_of_turn = False

    def __init__(
        self,
        telephony_provider,
        input_queue=None,
        model=MULTILINGUAL,
        language=None,
        sampling_rate=16000,
        encoding="linear16",
        keywords=None,
        language_hints=None,
        zoom_scribe_config=None,
        run_id=None,
        **kwargs,
    ):
        language, locale, self.candidates = resolve_zoom_languages(model, language, language_hints)
        settings = ZoomScribeConfig.model_validate(zoom_scribe_config or {})
        super().__init__(
            telephony_provider,
            input_queue=input_queue,
            model=model,
            language=language,
            sampling_rate=sampling_rate or SAMPLE_RATE,
            encoding=encoding or "linear16",
            **kwargs,
        )
        # Agent-wide endpointing controls reply timing separately from Scribe's VAD.
        self.silence_duration_ms = settings.silence_duration_ms or self.SERVER_SILENCE_MS
        self.reference_id = str(run_id) if run_id else None
        self.tracking_id = None
        self.phrases = keyword_terms(keywords)
        if len(self.phrases) > ZOOM_SCRIBE_MAX_PHRASES:
            logger.warning("Zoom Scribe uses only the first %d keywords", ZOOM_SCRIBE_MAX_PHRASES)
            self.phrases = self.phrases[:ZOOM_SCRIBE_MAX_PHRASES]
        self.locale = locale
        self.url = LIVE_URL
        self.api_key = kwargs.get("transcriber_key") or os.getenv("ZOOM_AI_API_KEY", "")
        self.session_closed = asyncio.Event()

    def request_headers(self):
        self.tracking_id = f"zoom_ai_community_bolna_{uuid4()}"
        logger.info("Opening Zoom Scribe Live session (tracking_id=%s)", self.tracking_id)
        return {
            **super().request_headers(),
            "x-zm-trackingid": self.tracking_id,
            "User-Agent": f"bolna/{__version__}",
        }

    def closing_meta(self):
        if self.connection_error and self.tracking_id:
            logger.error("Zoom Scribe session failed (tracking_id=%s)", self.tracking_id)
        return super().closing_meta()

    def session_update(self):
        # Bolna uses interim transcripts for barge-in and caller continuation.
        config = {"model": self.model, "interim_results": True}
        if self.locale:
            config["language"] = self.locale
        if self.model == MULTILINGUAL:
            # Continuous detection without a starting language avoids an English preference.
            config["language_detection"] = {"mode": "continuous"}
            if self.candidates:
                config["language_detection"]["candidate_languages"] = self.candidates
        if self.phrases:
            config["vocabulary"] = {"phrases": self.phrases}
        update = {
            "type": "session.update",
            "config": config,
            "audio": {"format": "pcm16"},
            "turn_detection": {"silence_duration_ms": self.silence_duration_ms},
        }

        if self.reference_id:
            update["reference_id"] = self.reference_id
        return update

    def validate_session(self, event):
        model = event.get("model")
        if model != self.model and (model or self.model == "zoom-scribe-en-pro"):
            raise ConnectionError(f"Zoom Scribe returned model {model!r}, expected {self.model!r}")

    async def connect(self):
        if not self.api_key:
            raise ConnectionError("Zoom Scribe requires ZOOM_AI_API_KEY")
        self.session_closed.clear()
        self.audio_submitted = self.eos_sent = False
        self.connection_error = None
        return await super().connect()

    async def sender_stream(self, ws):
        resampler = StreamingPcmResampler(self.sampling_rate, SAMPLE_RATE)
        carry = b""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.KEEPALIVE_S
        try:
            while True:
                try:
                    packet = await asyncio.wait_for(self.input_queue.get(), deadline - loop.time())
                except asyncio.TimeoutError:
                    # Finish any buffered audio before sending silence during a paused mic or SIP gap.
                    # Record wire audio for timestamps and usage, but never as caller speech.
                    await self._send_pcm(ws, resampler.flush())
                    await self._send_pcm(ws, bytes(PCM_FRAME_BYTES))
                    deadline = loop.time() + self.KEEPALIVE_S
                    continue

                meta = packet.get("meta_info") or {}
                if meta.get("eos"):
                    self.eos_sent = True
                    self.watchdog_task.cancel()
                    # Only complete samples are audio. Discard a single trailing byte at EOS.
                    await self._send_pcm(ws, resampler.flush())
                    await ws.send(json.dumps({"type": "session.close"}))
                    try:
                        await asyncio.wait_for(self.session_closed.wait(), self.EOS_DRAIN_S)
                    except asyncio.TimeoutError:
                        logger.debug("Zoom Scribe close deadline reached (tracking_id=%s)", self.tracking_id)
                    await ws.close()
                    return

                data = packet.get("data")
                if not data:
                    continue
                if self.encoding != "mulaw" and (carry or len(data) % 2):
                    data = carry + data
                    split = len(data) - len(data) % 2
                    data, carry = data[:split], data[split:]
                    if not data:
                        continue
                    packet = {**packet, "data": data}
                if not self.audio_submitted:
                    self.meta_info = meta
                    self.audio_submitted = True
                self.observe_caller_frame(packet, self.encoding == "mulaw", time.time())
                if self.encoding == "mulaw":
                    data = ulaw_to_pcm(data)
                pcm = resampler.process(data)
                if pcm:
                    await self._send_pcm(ws, pcm)
                    deadline = loop.time() + self.KEEPALIVE_S
        except ConnectionClosed as exc:
            if not self.eos_sent:
                self.connection_error = f"Zoom Scribe audio stream failed: {exc!r}"
            await ws.close()

    async def _send_pcm(self, ws, pcm):
        for offset in range(0, len(pcm), PCM_FRAME_BYTES):
            frame = pcm[offset : offset + PCM_FRAME_BYTES]
            self.record_audio_frame(len(frame) / (2 * SAMPLE_RATE), timestamp_ms())
            await ws.send(frame)
            self.count_audio_sent(len(frame), SAMPLE_RATE)

    def handle_event(self, event):
        kind = event.get("type")
        if kind == "session.closed":
            if not self.eos_sent:
                raise ConnectionError(f"Zoom Scribe closed the session: {event.get('reason')}")
            self.session_closed.set()
        elif kind == "transcription.delta":
            if event.get("delta"):
                event = {**event, "type": DELTA, "transcript": event["delta"]}
        elif kind == "transcription.completed":
            event = {**event, "type": COMPLETED}
        elif kind == "error" and (event.get("error") or {}).get("fatal"):
            error = event["error"]
            raise ConnectionError(f"Zoom Scribe error: {error.get('code')}: {error.get('message')}")
        return super().handle_event(event)
