import asyncio
import audioop
import os
import time
import traceback

import httpx
import numpy as np
from dotenv import load_dotenv

from .base_transcriber import BaseTranscriber
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import create_ws_data_packet, pcm_to_wav_bytes, timestamp_ms

load_dotenv()
logger = configure_logger(__name__)

GIGGY_API_BASE_URL = "https://api.giggy.ai/v1"
GIGGY_STT_DEFAULT_MODEL = "giggy-stt"


class GiggyTranscriber(BaseTranscriber):
    """Giggy Speech-to-Text transcriber using POST /v1/audio/transcriptions (giggy-stt)."""

    def __init__(
        self,
        telephony_provider,
        input_queue=None,
        model=GIGGY_STT_DEFAULT_MODEL,
        stream=False,
        language="en",
        encoding="linear16",
        sampling_rate="16000",
        output_queue=None,
        endpointing=400,
        speech_rms_threshold=400,
        **kwargs,
    ):
        super().__init__(input_queue)
        self.telephony_provider = telephony_provider
        self.model = model or GIGGY_STT_DEFAULT_MODEL
        self.language = language
        self.stream = stream
        self.encoding = encoding
        self.sampling_rate = int(sampling_rate)
        self.endpointing_ms = int(endpointing)
        self.speech_rms_threshold = speech_rms_threshold
        self.transcriber_output_queue = output_queue

        self.api_key = kwargs.get("transcriber_key") or os.getenv("GIGGY_API_KEY")
        if not self.api_key:
            raise ValueError("Giggy API key is required via transcriber_key or GIGGY_API_KEY")

        base_url = (kwargs.get("transcriber_base_url") or os.getenv("GIGGY_API_URL") or GIGGY_API_BASE_URL).rstrip("/")
        self.api_url = f"{base_url}/audio/transcriptions"
        self._client = httpx.AsyncClient(follow_redirects=False, timeout=60.0)

        self.transcription_task = None
        self.meta_info = {}
        self.audio_submitted = False
        self.connection_error = None
        self.turn_counter = 0
        self._speech_active = False
        self._silence_start_time = None
        self._turn_start_epoch_ms = None
        self._turn_buffer = bytearray()

        if self.telephony_provider == "twilio":
            self.encoding = "mulaw"
            self.input_sampling_rate = 8000
        elif self.telephony_provider in ("plivo", "exotel", "vobiz"):
            self.encoding = "linear16"
            self.input_sampling_rate = 8000
        else:
            self.input_sampling_rate = self.sampling_rate

    def _to_pcm16(self, audio_bytes: bytes) -> bytes:
        if self.encoding == "mulaw":
            return audioop.ulaw2lin(audio_bytes, 2)
        return audio_bytes

    @staticmethod
    def _rms(pcm_bytes: bytes) -> float:
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
        if len(samples) == 0:
            return 0.0
        return float(np.sqrt(np.mean(samples**2)))

    async def _transcribe_buffer(self, pcm_bytes: bytes) -> str:
        wav_bytes = pcm_to_wav_bytes(pcm_bytes, sample_rate=self.input_sampling_rate, num_channels=1)
        data = {
            "model": self.model,
            "response_format": "json",
        }
        if self.language:
            data["language"] = self.language
        headers = {"xi-api-key": self.api_key}
        files = {"file": ("audio.wav", wav_bytes, "audio/wav")}
        response = await self._client.post(self.api_url, data=data, files=files, headers=headers)
        if response.status_code != 200:
            raise RuntimeError(f"Giggy STT failed with status {response.status_code}: {response.text[:300]}")
        content_type = response.headers.get("content-type", "")
        if "application/json" in content_type:
            return (response.json().get("text") or "").strip()
        return response.text.strip()

    async def _flush_turn(self):
        if not self._turn_buffer:
            return
        pcm_bytes = bytes(self._turn_buffer)
        self._turn_buffer.clear()
        self._speech_active = False
        self._silence_start_time = None

        self.turn_counter += 1
        turn_id = f"turn_{self.turn_counter}"
        commit_time = time.time()
        self.meta_info["last_vocal_frame_timestamp"] = commit_time
        self.meta_info["user_stop_offset_ms"] = self.endpointing_ms
        await self.push_to_transcriber_queue(create_ws_data_packet({"type": "speech_ended"}, self.meta_info))

        started = time.perf_counter()
        transcript = await self._transcribe_buffer(pcm_bytes)
        latency = time.perf_counter() - started
        if transcript:
            speech_end_stamp = self.stamp_caller_speech_end(self._turn_start_epoch_ms, estimated_end_wall=commit_time)
            self.turn_latencies.append(
                {
                    "turn_id": turn_id,
                    "sequence_id": turn_id,
                    "first_interim_to_final_ms": 0,
                    "last_interim_to_final_ms": 0,
                    "total_stream_duration_ms": round(latency * 1000),
                    "asr_start_epoch_ms": self._turn_start_epoch_ms,
                    "asr_finalized_epoch_ms": timestamp_ms(),
                    "final_transcript": transcript,
                    **speech_end_stamp,
                }
            )
            final_meta = self.meta_for_speech_stamp(speech_end_stamp)
            final_meta["transcriber_latency"] = latency
            final_meta["turn_latencies"] = self.turn_latencies
            self.is_transcript_sent_for_processing = True
            await self.push_to_transcriber_queue(
                create_ws_data_packet({"type": "transcript", "content": transcript}, final_meta)
            )

    async def push_to_transcriber_queue(self, data_packet):
        if self.transcriber_output_queue is not None:
            await self.transcriber_output_queue.put(data_packet)

    def get_meta_info(self):
        return getattr(self, "meta_info", {})

    async def toggle_connection(self):
        self.connection_on = False

    async def cleanup(self):
        if self.transcription_task is not None and not self.transcription_task.done():
            self.transcription_task.cancel()
            try:
                await self.transcription_task
            except asyncio.CancelledError:
                pass
        await self._client.aclose()

    async def run(self):
        try:
            self.transcription_task = asyncio.create_task(self.transcribe())
        except Exception:
            traceback.print_exc()

    async def transcribe(self):
        self.reset_billed_audio()
        try:
            while self.connection_on:
                try:
                    ws_data_packet = await asyncio.wait_for(self.input_queue.get(), timeout=0.05)
                except asyncio.TimeoutError:
                    if self._speech_active:
                        if self._silence_start_time is None:
                            self._silence_start_time = time.time()
                        elif (time.time() - self._silence_start_time) * 1000 >= self.endpointing_ms:
                            await self._flush_turn()
                    continue

                if not self.audio_submitted:
                    self.meta_info = ws_data_packet.get("meta_info", {}) or {}
                    self.audio_submitted = True
                    self.current_request_id = self.generate_request_id()
                    self.meta_info["request_id"] = self.current_request_id

                if ws_data_packet and ws_data_packet.get("meta_info", {}).get("eos") is True:
                    await self._flush_turn()
                    break

                raw_audio = ws_data_packet.get("data")
                if not raw_audio:
                    continue

                self.observe_caller_frame(ws_data_packet, self.encoding == "mulaw", time.time())
                pcm = self._to_pcm16(raw_audio)
                rms = self._rms(pcm)

                if rms > self.speech_rms_threshold:
                    self._silence_start_time = None
                    if not self._speech_active:
                        self._speech_active = True
                        self._turn_start_epoch_ms = timestamp_ms()
                        self.is_transcript_sent_for_processing = False
                        self.meta_info["user_start_ts_wall"] = time.time()
                        await self.push_to_transcriber_queue(create_ws_data_packet("speech_started", self.meta_info))
                elif self._speech_active:
                    if self._silence_start_time is None:
                        self._silence_start_time = time.time()
                    elif (time.time() - self._silence_start_time) * 1000 >= self.endpointing_ms:
                        await self._flush_turn()
                        continue

                if self._speech_active:
                    self._turn_buffer.extend(pcm)
                    self.count_audio_sent(len(pcm), self.input_sampling_rate)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error(f"Error in Giggy transcribe: {e}")
            self.connection_error = str(e)
            await self.toggle_connection()
        finally:
            await self.push_to_transcriber_queue(
                create_ws_data_packet("transcriber_connection_closed", self.closing_meta())
            )
