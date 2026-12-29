import asyncio
import json

from dotenv import load_dotenv

from bolna.constants import (
    SONIOX_DEFAULT_MULTILINGUAL_HINTS,
    SONIOX_ENDPOINT_TOKEN,
    SONIOX_HINT_LANGUAGES,
)
from bolna.enums import TelephonyProvider
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.ssl_context import get_ssl_context
from bolna.helpers.utils import build_soniox_config, resolve_soniox_endpoints, soniox_ws_url

from .base import LIDBackend

load_dotenv()
logger = configure_logger(__name__)


class SonioxLID(LIDBackend):
    """LID via Soniox stt-rt-v5, no language lock. Hinted with the agent's languages when one is outside the
    default set and Soniox accepts them all (e.g. English + Mandarin), otherwise with the default multilingual set.

    Finalized tokens accumulate into one segment per utterance (flushed on <end>) so
    segment cadence matches SarvamLID. Soniox returns no language probability → prob None.
    """

    _MODEL = "stt-rt-v5"

    def __init__(self, on_language, config):
        super().__init__(on_language, config)
        # Keys are region-bound, so the tap uses the call's Soniox regions like the transcriber does.
        self.endpoints = resolve_soniox_endpoints(config.get("soniox_regions"))
        self.endpoint_index = 0
        self.refused_by_region = False
        self.select_endpoint()
        self._telephony = config.get("telephony_provider", "")
        # Telephony streams 8kHz; Soniox accepts mulaw/pcm natively, no resampling.
        if self._telephony in TelephonyProvider.telephony_values():
            self._audio_format = "mulaw" if self._telephony in TelephonyProvider.mulaw_values() else "pcm_s16le"
            self._input_sr = 8000
        else:
            self._audio_format = "pcm_s16le"
            self._input_sr = int(config.get("sampling_rate", 16000))
        self.set_input_audio_format(self._audio_format, self._input_sr)
        self.language_hints = self.hints_for(config.get("labels"))
        # The transcriber's end-of-turn settings: a slower detector would miss the turn it decides on.
        self.endpoint_settings = config.get("soniox_endpoint_settings") or {}
        self._pending = self._empty_pending()
        # Soniox's latest message still held unconfirmed words: the caller is mid-utterance.
        self.hearing_speech = False

    @staticmethod
    def hints_for(labels) -> list:
        """The agent's own languages when one is outside the default set (e.g. Mandarin), so Soniox isn't
        steered toward languages the agent doesn't speak; otherwise the default set, as before. A label Soniox
        rejects as a hint (od, as, multi, ...) keeps the default set, since one bad hint fails the whole stream."""
        languages = list(dict.fromkeys((label or "").split("-")[0].lower() for label in labels or [] if label))
        outside_default = any(language not in SONIOX_DEFAULT_MULTILINGUAL_HINTS for language in languages)
        if outside_default and all(language in SONIOX_HINT_LANGUAGES for language in languages):
            return languages
        return list(SONIOX_DEFAULT_MULTILINGUAL_HINTS)

    @staticmethod
    def _empty_pending() -> dict:
        return {"text": "", "lang_counts": {}, "last_lang": None, "start_ms": None, "end_ms": None}

    def _build_config(self) -> dict:
        return build_soniox_config(
            self._MODEL,
            self._audio_format,
            self._input_sr,
            language_hints=self.language_hints,
            max_endpoint_delay_ms=self.endpoint_settings.get("endpoint_delay_ms"),
            endpoint_sensitivity=self.endpoint_settings.get("endpoint_sensitivity"),
            endpoint_latency_adjustment_level=self.endpoint_settings.get("endpoint_latency_level"),
        )

    def _flush_pending_segment(self):
        """Move the finalized utterance into the per-turn buffer (one segment per <end>)."""
        pending = self._pending
        self._pending = self._empty_pending()
        text = pending["text"].strip()
        if not text:
            return
        # prob stays None on purpose: Soniox returns no language score, and the winner's
        # token-share proxy we tried instead reads exactly 1.0 on essentially every segment
        # (Soniox tags an utterance's tokens uniformly — verified across all prod QA calls,
        # including a full English→Telugu-script transliteration). A constant 1.0 carries no
        # information but trivially passes the detector-corroboration threshold, silently
        # LOWERING the switch confidence gate on the exact segments least worth trusting.
        # None keeps corroboration Sarvam-only, where the probability is a real model score.
        prob = None
        if pending["lang_counts"]:
            # Dominant token language; tie → latest seen.
            best = max(pending["lang_counts"].values())
            top = [lang for lang, n in pending["lang_counts"].items() if n == best]
            lang = pending["last_lang"] if pending["last_lang"] in top else top[-1]
        else:
            lang = None
        if pending["start_ms"] is not None and pending["end_ms"] is not None:
            audio_s = max(0.0, (pending["end_ms"] - pending["start_ms"]) / 1000.0)
        else:
            # Every substance gate keys on segment duration, so a systematic 0.0 here silently
            # disables switching (every turn reads as short audio) — warn rather than fail quietly.
            audio_s = 0.0
            logger.warning(
                f"SonioxLID: segment has no token timestamps (start_ms={pending['start_ms']}, "
                f"end_ms={pending['end_ms']}) — audio_s=0 will read as short audio and block switching"
            )
        logger.info(f"SonioxLID segment: lang={lang!r} prob={prob} transcript={text[:60]!r} audio_s={audio_s:.3f}")
        self.segments_received += 1
        self._accumulate(text, lang, audio_s, prob=prob)
        if self.on_language is not None and lang:
            asyncio.create_task(self.on_language(lang, None))  # legacy per-segment signal

    def select_endpoint(self):
        endpoint = self.endpoints[self.endpoint_index]
        self._host = endpoint["host"]
        self._api_key = endpoint["api_key"] or ""

    def _on_reconnect_reset(self):
        # The unconfirmed words were the dead socket's; the new one has heard nothing yet.
        self.hearing_speech = False
        # Only a refusal (bad key, over capacity) moves to the next region; a dropped socket retries the same one.
        if self.refused_by_region:
            self.refused_by_region = False
            self.endpoint_index = (self.endpoint_index + 1) % len(self.endpoints)
            self.select_endpoint()

    def utterance_pending(self) -> bool:
        """An utterance is buffered only on <end>, which lands tens of ms after the main recognizer's final for
        the same words; until then they are here, confirmed or not."""
        return bool(self._pending["text"].strip()) or self.hearing_speech

    def _handle_message(self, data: dict):
        if data.get("error_code") is not None:
            self.refused_by_region = str(data.get("error_code")) in ("401", "429")
            raise ConnectionError(f"{data.get('error_code')}: {data.get('error_message')}")
        tokens = data.get("tokens", [])
        self.hearing_speech = any(
            token.get("text") and token.get("text") != SONIOX_ENDPOINT_TOKEN and not token.get("is_final")
            for token in tokens
        )
        pending = self._pending
        for token in tokens:
            text = token.get("text", "")
            if not text:
                continue
            if text == SONIOX_ENDPOINT_TOKEN:
                self._flush_pending_segment()
                pending = self._pending
                continue
            if not token.get("is_final"):
                continue
            pending["text"] += text
            lang = token.get("language")
            if lang:
                short = lang.split("-")[0].lower()
                pending["lang_counts"][short] = pending["lang_counts"].get(short, 0) + 1
                pending["last_lang"] = short
            start_ms = token.get("start_ms")
            end_ms = token.get("end_ms")
            first_seen = start_ms if start_ms is not None else end_ms
            if first_seen is not None and pending["start_ms"] is None:
                pending["start_ms"] = first_seen
            if end_ms is not None:
                pending["end_ms"] = end_ms if pending["end_ms"] is None else max(pending["end_ms"], end_ms)

    async def start(self):
        import websockets as ws_lib

        url = soniox_ws_url(self._host)
        logger.info(f"SonioxLID: connecting to {url}")
        self._ws = await ws_lib.connect(
            url,
            additional_headers={"Authorization": f"Bearer {self._api_key}"},
            ssl=get_ssl_context(url),
        )
        await self._ws.send(json.dumps(self._build_config()))
        self._sender_task = asyncio.create_task(self._sender_loop())
        self._receiver_task = asyncio.create_task(self._receiver_loop())
        logger.info(f"SonioxLID: connected (audio_format={self._audio_format}, sample_rate={self._input_sr})")

    async def _sender_loop(self):
        try:
            while True:
                chunk = await self._queue.get()
                if chunk is None:
                    break
                await self._ws.send(chunk)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"SonioxLID sender error: {e}")
            self._schedule_reconnect("sender error")

    async def _receiver_loop(self):
        try:
            async for raw in self._ws:
                try:
                    data = json.loads(raw) if isinstance(raw, str) else {}
                    self._handle_message(data)
                    if data.get("finished"):
                        logger.info("SonioxLID: session finished")
                        break
                except ConnectionError as e:
                    logger.error(f"SonioxLID server error: {e}")
                    break
                except Exception as e:
                    logger.error(f"SonioxLID receiver parse error: {e}")
        except asyncio.CancelledError:
            return
        except Exception as e:
            logger.error(f"SonioxLID receiver error: {e}")
        # Graceful close and errors both reach here — reconnect so the detector isn't left mute.
        self._schedule_reconnect("receiver closed")

    async def stop(self):
        self._flush_pending_segment()  # don't lose the in-flight utterance
        await self._shutdown_connection()
