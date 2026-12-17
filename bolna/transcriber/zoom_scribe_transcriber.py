"""Zoom Scribe Live audio and events on Bolna's realtime transcriber queues."""

import asyncio
import json
import os
import time
from uuid import uuid4

from websockets.exceptions import ConnectionClosed

from bolna import __version__
from bolna.constants import AUTO_LANGUAGE_VALUES, ZOOM_SCRIBE_MAX_PHRASES, ZOOM_SCRIBE_SILENCE_MS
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


class ZoomScribeTranscriber(RealtimeTranscriber):
    TRANSCRIBER_PROVIDER = TranscriberProvider.ZOOM_SCRIBE.value
    SERVER_SILENCE_MS = ZOOM_SCRIBE_SILENCE_MS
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
        endpointing=None,
        run_id=None,
        **kwargs,
    ):
        if model != MULTILINGUAL and model not in MODEL_LANGUAGES:
            raise ValueError(f"Unsupported Zoom Scribe Live model: {model!r}")

        if not language or language.strip().lower() in AUTO_LANGUAGE_VALUES:
            language = MODEL_LANGUAGES.get(model)
        locale = _locale(language) if language else None
        if model != MULTILINGUAL and locale.split("-")[0] != MODEL_LANGUAGES[model]:
            raise ValueError(f"Unsupported language {language!r} for Zoom Scribe model {model!r}")

        self.candidates = []
        if model == MULTILINGUAL:
            hints = [_locale(hint) for hint in language_hints or [] if hint.strip()]
            self.candidates = list(dict.fromkeys(hints))
            # Scribe requires the starting language to be in the candidate list.
            if self.candidates and locale and locale not in self.candidates:
                self.candidates.append(locale)

        super().__init__(
            telephony_provider,
            input_queue=input_queue,
            model=model,
            language=language,
            sampling_rate=sampling_rate or SAMPLE_RATE,
            encoding=encoding or "linear16",
            **kwargs,
        )
        silence = self.SERVER_SILENCE_MS if endpointing is None else int(endpointing)
        self.silence_duration_ms = max(200, min(silence, 2000))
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
        input_samples = 0
        try:
            while True:
                packet = await self.input_queue.get()
                meta = packet.get("meta_info") or {}
                if meta.get("eos"):
                    self.eos_sent = True
                    # Let Scribe finalize all outstanding items before closing the socket.
                    self.watchdog_task.cancel()
                    remaining = (
                        input_samples * resampler.up + resampler.down - 1
                    ) // resampler.down - resampler.next_output
                    # Pad the resampling filter and send only the remaining real samples.
                    if resampler.margin and remaining > 0:
                        await self._send_pcm(ws, resampler.process(bytes(2 * resampler.margin))[: 2 * remaining])
                    await ws.send(json.dumps({"type": "session.close"}))
                    await asyncio.wait_for(self.session_closed.wait(), self.EOS_DRAIN_S)
                    await ws.close()
                    return

                data = packet.get("data")
                if not data:
                    continue
                if not self.audio_submitted:
                    self.meta_info = meta
                    self.audio_submitted = True
                self.observe_caller_frame(packet, self.encoding == "mulaw", time.time())
                if self.encoding == "mulaw":
                    data = ulaw_to_pcm(data)
                input_samples += len(data) // 2
                await self._send_pcm(ws, resampler.process(data))
        except (ConnectionClosed, asyncio.TimeoutError, ValueError) as exc:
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
            packets = super().handle_event({**event, "type": COMPLETED})
            # Attach the detected language only to this final, never the next turn's partials.
            for packet in packets:
                if event.get("language") and packet["data"]["type"] == "transcript":
                    packet["meta_info"]["transcriber_detected_language"] = event["language"]
            return packets
        elif kind == "error" and (event.get("error") or {}).get("fatal"):
            error = event["error"]
            raise ConnectionError(f"Zoom Scribe error: {error.get('code')}: {error.get('message')}")
        return super().handle_event(event)
