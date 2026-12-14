"""Zoom Scribe Live audio and events on Bolna's realtime transcriber queues."""

import asyncio
import json
import os

from websockets.exceptions import ConnectionClosed

from bolna.helpers.utils import StreamingPcmResampler, timestamp_ms, ulaw_to_pcm

from .realtime_transcriber import COMPLETED, DELTA, RealtimeTranscriber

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
MODEL_LANGUAGES = {f"zoom-scribe-{language}": language for language in LOCALES if language != "ko"}
MODEL_LANGUAGES["zoom-scribe-en-pro"] = "en"


class ZoomScribeTranscriber(RealtimeTranscriber):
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
        **kwargs,
    ):
        if model != MULTILINGUAL and model not in MODEL_LANGUAGES:
            raise ValueError(f"Unsupported Zoom Scribe Live model: {model!r}")

        if not language or language.lower() == "auto":
            language = MODEL_LANGUAGES.get(model)
        locale = None
        if language:
            normalized = language.lower().replace("_", "-")
            short_code = normalized.split("-", 1)[0]
            locale = ALTERNATE_LOCALES.get(normalized) or LOCALES.get(short_code)
            if locale is None or MODEL_LANGUAGES.get(model, short_code) != short_code:
                raise ValueError(f"Unsupported language {language!r} for Zoom Scribe model {model!r}")

        super().__init__(
            telephony_provider,
            input_queue=input_queue,
            model=model,
            language=language,
            sampling_rate=sampling_rate or SAMPLE_RATE,
            encoding=encoding or "linear16",
            **kwargs,
        )
        self.locale = locale
        self.url = LIVE_URL
        self.api_key = kwargs.get("transcriber_key") or os.getenv("ZOOM_AI_API_KEY", "")
        self.session_closed = asyncio.Event()

    def session_update(self):
        config = {"model": self.model, "interim_results": True}
        if self.locale:
            config["language"] = self.locale
        if self.model == MULTILINGUAL:
            config["language_detection"] = {"mode": "continuous"}
            if self.locale == "ko-KR":
                config["language_detection"]["candidate_languages"] = [self.locale]
        return {"type": "session.update", "config": config, "audio": {"format": "pcm16"}}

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
            self.meta_info.pop("transcriber_detected_language", None)
            if event.get("language"):
                self.meta_info["transcriber_detected_language"] = event["language"]
            event = {**event, "type": COMPLETED}
        elif kind == "error" and (event.get("error") or {}).get("fatal"):
            error = event["error"]
            raise ConnectionError(f"Zoom Scribe error: {error.get('code')}: {error.get('message')}")
        return super().handle_event(event)
