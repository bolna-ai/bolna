import asyncio
import json
import os
import time
from urllib.parse import urlencode

import websockets
from websockets.exceptions import ConnectionClosed, InvalidHandshake

from .base_transcriber import BaseTranscriber
from bolna import __version__ as BOLNA_VERSION
from bolna.enums import TelephonyProvider
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.ssl_context import get_ssl_context
from bolna.helpers.utils import create_ws_data_packet, timestamp_ms

logger = configure_logger(__name__)

# Each Finch model is served on one host. A mismatch closes the socket.
MURF_STT_HOSTS = {
    "finch_indic_1.0": "in.api.murf.ai",
    "finch_global_1.0": "us-east.api.murf.ai",
}


def _murf_stt_host(model, base_url=None):
    if base_url:
        host = base_url.strip()
        for prefix in ("wss://", "ws://", "https://", "http://"):
            if host.startswith(prefix):
                host = host[len(prefix) :]
                break
        return host.split("/")[0]
    return MURF_STT_HOSTS.get(model, MURF_STT_HOSTS["finch_indic_1.0"])


class MurfTranscriber(BaseTranscriber):
    """Murf Finch streaming STT. Turns end on the server (commit_mode=vad); we wait for `final`."""

    def __init__(
        self,
        telephony_provider,
        input_queue=None,
        model="finch_indic_1.0",
        stream=True,
        language="auto",
        endpointing=500,
        sampling_rate="16000",
        encoding="linear16",
        output_queue=None,
        base_url=None,
        **kwargs,
    ):
        super().__init__(input_queue)
        self.provider = telephony_provider
        self.model = model or "finch_indic_1.0"
        self.stream = stream
        self.language = language or "auto"
        self.base_url = base_url
        self.api_key = kwargs.get("transcriber_key") or os.getenv("MURF_API_KEY")
        self.transcriber_output_queue = output_queue
        self.sender_task = None
        self.transcription_task = None
        self.websocket_connection = None
        self.audio_submitted = False
        self.turn_counter = 0
        self.current_turn_id = None
        self.current_turn_start_time = None
        self.current_turn_interim_details = []
        # Hosted Finch does not accept a silence query. 500 ms is the documented
        # min_silence_duration_ms. SessionStarted replaces this with the live value.
        self.endpointing_ms = int(endpointing) if endpointing is not None else 500
        self.user_stop_offset_ms = self.endpointing_ms
        self._resolve_audio_params(sampling_rate, encoding)

    def _resolve_audio_params(self, sampling_rate, encoding):
        if self.provider in TelephonyProvider.telephony_values():
            self.encoding = "mulaw" if self.provider in TelephonyProvider.mulaw_values() else "linear16"
            self.sampling_rate = 8000
        elif self.provider == "web_based_call":
            self.encoding = "linear16"
            self.sampling_rate = 16000
        else:
            self.encoding = encoding or "linear16"
            self.sampling_rate = int(sampling_rate) if sampling_rate is not None else 16000
        self.murf_codec = "mulaw" if self.encoding == "mulaw" else "pcm_s16le"

    def _ws_url(self):
        query = {"model": self.model, "language": self.language}
        # Leave commit_mode unset so Finch ends the turn on a pause and sends `final` itself.
        host = _murf_stt_host(self.model, self.base_url)
        return f"wss://{host}/v1/transcription/stream-input?{urlencode(query)}"

    def _audio_config(self):
        return {
            "type": "AudioConfig",
            "codec": self.murf_codec,
            "sample_rate": self.sampling_rate,
            "channels": 1,
        }

    def _frame_seconds(self, num_bytes):
        width = 1 if self.encoding == "mulaw" else 2
        return num_bytes / (width * self.sampling_rate)

    async def sender_stream(self, ws):
        try:
            while True:
                packet = await self.input_queue.get()
                meta = packet.get("meta_info") or {}
                if not self.audio_submitted:
                    self.meta_info = meta
                    self.audio_submitted = True
                    self.current_request_id = self.generate_request_id()
                    self.meta_info["request_id"] = self.current_request_id

                if meta.get("eos") is True:
                    await ws.send(json.dumps({"type": "CloseStream"}))
                    break

                data = packet.get("data")
                if not isinstance(data, (bytes, bytearray)) or not data:
                    continue
                self.record_audio_frame(self._frame_seconds(len(data)), timestamp_ms())
                self.count_audio_sent(len(data), self.sampling_rate, mulaw=self.encoding == "mulaw")
                await ws.send(data)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"Error sending audio to Murf STT: {e}")
            self.connection_error = str(e)
            try:
                await ws.close()
            except Exception:
                pass

    def _start_turn(self, audio_start_s):
        self.turn_counter += 1
        self.current_turn_id = self.turn_counter
        self.current_turn_start_time = timestamp_ms()
        self.current_turn_interim_details = []
        self.is_transcript_sent_for_processing = False
        if self.meta_info is not None and audio_start_s is not None:
            self.meta_info["user_start_ts_wall"] = self.audio_position_wall_time(audio_start_s)
        self.turn_latencies.append(
            {
                "turn_id": self.current_turn_id,
                "asr_start_epoch_ms": self.current_turn_start_time,
            }
        )

    def _finish_turn(self, transcript, audio_end_s):
        for entry in self.current_turn_interim_details:
            entry["is_final"] = False
        if self.current_turn_interim_details:
            self.current_turn_interim_details[-1]["is_final"] = True
        first_ms, last_ms = self.calculate_interim_to_final_latencies(self.current_turn_interim_details)
        self._upsert_turn_latency(
            {
                "turn_id": self.current_turn_id,
                "asr_start_epoch_ms": self.current_turn_start_time,
                "asr_finalized_epoch_ms": timestamp_ms(),
                "final_transcript": transcript,
                "interim_details": self.current_turn_interim_details,
                "first_interim_to_final_ms": first_ms,
                "last_interim_to_final_ms": last_ms,
            }
        )
        if self.meta_info is not None:
            self.meta_info["user_stop_offset_ms"] = 0
            self.meta_info["user_stop_ts_wall"] = (
                self.audio_position_wall_time(audio_end_s) if audio_end_s is not None else None
            )

    def _reset_turn(self):
        self.current_turn_id = None
        self.current_turn_start_time = None
        self.current_turn_interim_details = []
        self.is_transcript_sent_for_processing = True
        if self.meta_info is not None:
            self.meta_info.pop("user_start_ts_wall", None)

    async def receiver(self, ws):
        async for message in ws:
            if isinstance(message, bytes):
                continue
            try:
                data = json.loads(message)
            except json.JSONDecodeError:
                logger.error(f"Murf STT sent a non-JSON message: {message!r}")
                continue

            msg_type = data.get("type")
            if msg_type == "SessionStarted":
                silence_ms = data.get("min_silence_duration_ms")
                if isinstance(silence_ms, (int, float)):
                    self.user_stop_offset_ms = int(silence_ms)
                continue
            if msg_type == "Error":
                self.connection_error = data.get("message") or "Murf STT error"
                logger.error(f"Murf STT error: {self.connection_error}")
                break
            if msg_type == "QuotaWarning":
                logger.error(f"Murf STT quota warning: {data.get('remaining_funds')}")
                continue
            if msg_type not in ("partial", "final") or self.meta_info is None:
                continue

            raw = data.get("rawEvent") or {}
            transcript = (data.get("transcript") or "").strip()
            if self.current_turn_id is None and (raw.get("event") == "StartOfTurn" or transcript):
                self._start_turn(raw.get("audio_window_start"))
                yield create_ws_data_packet("speech_started", self.meta_info)

            if msg_type == "partial" and transcript:
                self.current_turn_interim_details.append(
                    {
                        "transcript": transcript,
                        "is_final": False,
                        "received_at": time.time(),
                    }
                )
                yield create_ws_data_packet(
                    {"type": "interim_transcript_received", "content": transcript}, self.meta_info
                )
                continue

            if msg_type == "final":
                if transcript and not self.is_transcript_sent_for_processing:
                    self._finish_turn(transcript, raw.get("audio_window_end"))
                    language = raw.get("language")
                    if language and self.meta_info is not None:
                        self.meta_info["transcriber_detected_language"] = language
                    yield create_ws_data_packet({"type": "transcript", "content": transcript}, self.meta_info)
                else:
                    yield create_ws_data_packet({"type": "speech_ended"}, self.meta_info)
                self._reset_turn()

    async def push_to_transcriber_queue(self, data_packet):
        await self.transcriber_output_queue.put(data_packet)

    async def toggle_connection(self):
        self.connection_on = False
        if self.sender_task is not None:
            self.sender_task.cancel()
        if self.websocket_connection is not None:
            try:
                await self.websocket_connection.close()
            except Exception as e:
                logger.error(f"Error closing Murf STT websocket: {e}")
            self.websocket_connection = None

    async def murf_connect(self):
        if not self.api_key:
            raise ValueError("MURF_API_KEY is not set")
        url = self._ws_url()
        ws = await asyncio.wait_for(
            websockets.connect(
                url,
                additional_headers={
                    "api-key": self.api_key,
                    "X-Integration": "bolna",
                    "X-Integration-Version": BOLNA_VERSION,
                },
                ssl=get_ssl_context(url),
            ),
            timeout=10.0,
        )
        await ws.send(json.dumps(self._audio_config()))
        self.websocket_connection = ws
        return ws

    async def run(self):
        try:
            self.transcription_task = asyncio.create_task(self.transcribe())
        except Exception as e:
            logger.error(f"Error starting Murf transcriber: {e}")

    async def transcribe(self):
        ws = None
        try:
            started = timestamp_ms()
            self.reset_audio_frame_state()
            self.reset_billed_audio()
            try:
                ws = await self.murf_connect()
            except (asyncio.TimeoutError, InvalidHandshake, OSError, ValueError) as e:
                logger.error(f"Failed to connect to Murf STT: {e}")
                self.connection_error = str(e)
                await self.toggle_connection()
                return
            if not self.connection_time:
                self.connection_time = round(timestamp_ms() - started)

            self.sender_task = asyncio.create_task(self.sender_stream(ws))
            try:
                async for packet in self.receiver(ws):
                    if not self.connection_on:
                        break
                    await self.push_to_transcriber_queue(packet)
            except ConnectionClosed as e:
                logger.error(f"Murf STT websocket closed: {e}")
                self.connection_error = self.connection_error or str(e)
        except Exception as e:
            logger.error(f"Unexpected error in Murf transcribe: {e}")
            self.connection_error = str(e)
            await self.toggle_connection()
        finally:
            if self.sender_task is not None:
                self.sender_task.cancel()
            if ws is not None:
                try:
                    await ws.close()
                except Exception as e:
                    logger.error(f"Error closing Murf STT websocket: {e}")
                self.websocket_connection = None
            await self.push_to_transcriber_queue(
                create_ws_data_packet("transcriber_connection_closed", self.closing_meta())
            )
