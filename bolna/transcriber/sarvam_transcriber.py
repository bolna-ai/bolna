import asyncio
import base64
import json
import os
import io
import wave
import time
import traceback
import audioop
from urllib.parse import urlencode
from dotenv import load_dotenv
import aiohttp
import websockets
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed, InvalidHandshake

import numpy as np
from scipy.signal import resample_poly
from typing import Optional

from .base_transcriber import BaseTranscriber
from bolna.helpers.logger_config import configure_logger
from bolna.enums import TelephonyProvider, TranscriberProvider
from bolna.constants import (
    SARVAM_END_SPEECH_DELAY_MS,
    SARVAM_LEGACY_LANGUAGE_CODES,
    SARVAM_MAX_KEYTERM_CHARACTERS,
    SARVAM_MAX_KEYTERMS,
    SARVAM_REALTIME_LANGUAGE_CODES,
    SARVAM_REALTIME_SAMPLE_RATES,
    SARVAM_REALTIME_SILENCE_DURATION_MS,
)
from bolna.helpers.asr_keywords import keyword_terms
from bolna.helpers.ssl_context import get_ssl_context
from bolna.helpers.utils import create_ws_data_packet, timestamp_ms

load_dotenv()
logger = configure_logger(__name__)

# saaras models that transcribe directly; older ones translate via saaras:v4.
SAARAS_TRANSCRIBE_MODELS = {"saaras:v3", "saaras:v4"}
SAARAS_TRANSLATE_MODEL = "saaras:v4"
# Sarvam accepts `keyterms` only on these models.
SARVAM_KEYTERM_MODELS = {"saaras:v4"}


class SarvamTranscriber(BaseTranscriber):
    def __init__(
        self,
        telephony_provider,
        input_queue=None,
        model="saarika:v2.5",
        stream=True,
        language="en-IN",
        target_language=None,
        encoding="linear16",
        sampling_rate="16000",
        output_queue=None,
        high_vad_sensitivity=True,
        vad_signals=True,
        disable_sdk=False,
        keywords=None,
        context=None,
        **kwargs,
    ):
        super().__init__(input_queue)

        self.telephony_provider = telephony_provider
        self.model = model
        self.language = language
        self.target_language = target_language
        self.stream = stream
        self.encoding = encoding
        self.sampling_rate = int(sampling_rate)
        self.high_vad_sensitivity = high_vad_sensitivity
        self.vad_signals = vad_signals
        self.disable_sdk = disable_sdk
        self.context = (context or "").strip()
        self.keyterms = self._resolve_keyterms(keywords)
        self.hinglish_mode = kwargs.get("hinglish_mode")
        self.translate = self.model.startswith("saaras") and self.model not in SAARAS_TRANSCRIBE_MODELS

        self.api_key = kwargs.get("transcriber_key", os.getenv("SARVAM_API_KEY"))
        self.api_host = os.getenv("SARVAM_HOST", "api.sarvam.ai")

        self.transcriber_output_queue = output_queue
        self.transcription_task = None
        self.sender_task = None
        self.heartbeat_task = None

        self.audio_submitted = False
        self.audio_submission_time = None
        self.num_frames = 0
        self.connection_start_time = None
        self.connection_time = None
        self.audio_frame_duration = 0.0
        self.audio_cursor = 0.0

        self.final_transcript = ""
        self.websocket_connection = None
        self.connection_authenticated = False
        self.meta_info = {}
        self.connection_error = None

        self.current_turn_start_time = None
        self.current_turn_id = None
        self.turn_latencies = []
        self._turn_start_epoch_ms = None
        # When the open turn's latest text segment arrived; its text is final then, not at END_SPEECH.
        self.turn_last_segment_epoch_ms = None
        # The open turn's caller speech end, placed at its latest text segment or at END_SPEECH, whichever came first.
        self.turn_speech_end_stamp = None
        self.first_result_latency_ms = None
        self.total_stream_duration_ms = None
        self.last_vocal_frame_timestamp = None
        self.turn_counter = 0
        self.turn_first_result_latency = None

        self.curr_message = ""
        self.finalized_transcript = ""
        self.interruption_signalled = False

        self.api_url = None
        self.ws_url = None
        # Audio first: the realtime socket's URL carries the sample rate and encoding.
        self._configure_audio_params()
        self._set_endpoints()

        self.session: Optional[aiohttp.ClientSession] = None
        if not self.stream:
            self.session = aiohttp.ClientSession()

    def _configure_audio_params(self):
        if self.telephony_provider in TelephonyProvider.telephony_values():
            # Telephony streams 8kHz, saaras only accepts 16kHz; _convert_audio_to_wav upsamples.
            self.encoding = "mulaw" if self.telephony_provider in TelephonyProvider.mulaw_values() else "linear16"
            self.input_sampling_rate = 8000
            self.sampling_rate = 16000
            self.audio_frame_duration = 0.2
        else:
            self.encoding = self.encoding or "linear16"
            self.sampling_rate = int(self.sampling_rate)
            self.input_sampling_rate = self.sampling_rate
            self.audio_frame_duration = 0.2

    def _resolve_keyterms(self, keywords):
        if self.model not in SARVAM_KEYTERM_MODELS:
            return []
        terms = keyword_terms(keywords)
        fitting = (term for term in terms if len(term) <= SARVAM_MAX_KEYTERM_CHARACTERS)
        keyterms = list(dict.fromkeys(fitting))[:SARVAM_MAX_KEYTERMS]
        if len(keyterms) < len(terms):
            logger.warning(
                f"Sarvam takes up to {SARVAM_MAX_KEYTERMS} distinct keyterms of up to "
                f"{SARVAM_MAX_KEYTERM_CHARACTERS} characters; sending {len(keyterms)} of {len(terms)}."
            )
        return keyterms

    def _set_endpoints(self):
        if self.translate:
            params = {"model": SAARAS_TRANSLATE_MODEL, "mode": "translate"}
        else:
            params = {"model": self.model, "language-code": self.language}
        self.api_url = f"https://{self.api_host}/speech-to-text"
        ws_url = f"wss://{self.api_host}/speech-to-text/ws"

        is_hindi = (self.language or "").split("-")[0] == "hi"
        if self.hinglish_mode and is_hindi and self.model in SAARAS_TRANSCRIBE_MODELS:
            params["mode"] = "codemix"
        elif self.model == "saaras:v3":
            params["mode"] = "transcribe"  # saaras:v3 supports direct transcription

        if self.high_vad_sensitivity:
            params["high_vad_sensitivity"] = "true"
        if self.vad_signals:
            params["vad_signals"] = "true"
        if self.target_language:
            params["target_language"] = self.target_language
        if self.context:
            params["prompt"] = self.context
        if self.keyterms:
            params["keyterms"] = json.dumps(self.keyterms)

        self.ws_url = f"{ws_url}?{urlencode(params)}"

    async def _get_http_transcription(self, audio_data):
        if self.session is None or self.session.closed:
            self.session = aiohttp.ClientSession()

        wav_data = self._convert_audio_to_wav(audio_data)
        if wav_data is None:
            return create_ws_data_packet("", self.meta_info)

        try:
            data = aiohttp.FormData()
            data.add_field("file", io.BytesIO(wav_data), filename="audio.wav", content_type="audio/wav")
            data.add_field("model", SAARAS_TRANSLATE_MODEL if self.translate else self.model)
            if self.translate:
                data.add_field("mode", "translate")
            data.add_field("language_code", self.language)
            if self.keyterms:
                data.add_field("keyterms", json.dumps(self.keyterms))

            headers = {"api-subscription-key": self.api_key}

            self.current_request_id = self.generate_request_id()
            self.meta_info["request_id"] = self.current_request_id
            start_time = time.time()

            async with self.session.post(self.api_url, data=data, headers=headers) as response:
                response_text = await response.text()
                if response.status == 200:
                    try:
                        response_data = json.loads(response_text)
                        elapsed = time.time() - start_time
                        self.meta_info["start_time"] = start_time
                        self.meta_info["transcriber_first_result_latency"] = elapsed
                        self.meta_info["transcriber_latency"] = elapsed
                        self.meta_info["first_result_latency_ms"] = round(elapsed * 1000)
                        self.meta_info["transcriber_duration"] = response_data.get("duration", 0)
                        sarvam_request_id = response_data.get("request_id")
                        if sarvam_request_id:
                            logger.info(f"Sarvam request_id: {sarvam_request_id}")
                        transcript = response_data.get("transcript", "")
                        return create_ws_data_packet(transcript, self.meta_info)
                    except json.JSONDecodeError:
                        return create_ws_data_packet("", self.meta_info)
                elif response.status == 429:
                    raise Exception("Rate limit exceeded")
                else:
                    return create_ws_data_packet("", self.meta_info)
        except Exception as e:
            logger.error(f"HTTP transcription error: {e}")
            raise

    def _convert_audio_to_wav(self, audio_data) -> Optional[bytes]:
        try:
            if isinstance(audio_data, str):
                audio_bytes = base64.b64decode(audio_data)
            else:
                audio_bytes = audio_data

            if self.encoding == "mulaw":
                audio_bytes = audioop.ulaw2lin(audio_bytes, 2)

            try:
                current_rate = getattr(self, "input_sampling_rate", self.sampling_rate)
                if current_rate != self.sampling_rate:
                    audio_bytes, _ = audioop.ratecv(audio_bytes, 2, 1, current_rate, self.sampling_rate, None)
            except Exception:
                audio_bytes = self.normalize_to_16k(audio_bytes, current_rate)

            audio_array = np.frombuffer(audio_bytes, dtype=np.int16)
            wav_buffer = io.BytesIO()
            with wave.open(wav_buffer, "wb") as wav_file:
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(self.sampling_rate)
                wav_file.writeframes(audio_array.tobytes())
            wav_buffer.seek(0)
            return wav_buffer.getvalue()
        except Exception as e:
            logger.error(f"WAV conversion error for language {self.language}: {e}")
            logger.warning("Skipping audio frame - this may cause missing transcripts")
            return None

    def normalize_to_16k(self, raw_audio: bytes, in_sr: int) -> bytes:
        if in_sr == self.sampling_rate:
            return raw_audio
        try:
            audio_np = np.frombuffer(raw_audio, dtype=np.int16)
            gcd = np.gcd(in_sr, self.sampling_rate)
            up = self.sampling_rate // gcd
            down = in_sr // gcd
            resampled_np = resample_poly(audio_np, up, down)
            resampled_np = np.clip(resampled_np, -32768, 32767).astype(np.int16)
            return resampled_np.tobytes()
        except Exception:
            return raw_audio

    async def _check_and_process_end_of_stream(self, ws_data_packet, ws=None):
        if ws_data_packet and ws_data_packet.get("meta_info", {}).get("eos") is True:
            if ws is not None:
                try:
                    await ws.close()
                except Exception:
                    pass
            return True
        return False

    async def sender(self):
        # HTTP batching sender
        buffer_flush_interval_sec = 2.5
        last_flush_time = time.time()
        audio_buffer = []
        consecutive_errors = 0

        try:
            while True:
                ws_data_packet = await self.input_queue.get()
                if ws_data_packet is None:
                    continue

                if ws_data_packet.get("meta_info", {}).get("eos") is True:
                    if audio_buffer:
                        combined_bytes = b"".join(audio_buffer)
                        packet = await self._get_http_transcription(combined_bytes)
                        if isinstance(packet, dict):
                            await self.push_to_transcriber_queue(packet)
                        audio_buffer = []
                    break

                if not self.audio_submitted:
                    self.meta_info = ws_data_packet.get("meta_info", {})
                    self.audio_submitted = True
                    self.audio_submission_time = time.time()
                    self.current_request_id = self.generate_request_id()
                    self.meta_info["request_id"] = self.current_request_id

                self.num_frames += 1
                frame = ws_data_packet.get("data")
                if frame:
                    audio_buffer.append(frame)

                now = time.time()
                if (now - last_flush_time) >= buffer_flush_interval_sec and audio_buffer:
                    try:
                        combined_bytes = b"".join(audio_buffer)
                        packet = await self._get_http_transcription(combined_bytes)
                        if isinstance(packet, dict):
                            await self.push_to_transcriber_queue(packet)
                        last_flush_time = now
                        audio_buffer = []
                        consecutive_errors = 0
                    except Exception:
                        consecutive_errors += 1
                        if consecutive_errors >= 3:
                            break
                        await asyncio.sleep(min(2**consecutive_errors, 10))
        except asyncio.CancelledError:
            pass

    def _audio_message(self, audio_data):
        wav_bytes = self._convert_audio_to_wav(audio_data)
        if not wav_bytes:
            return None
        audio_b64 = base64.b64encode(wav_bytes).decode("utf-8")
        return {"audio": {"data": audio_b64, "encoding": "audio/wav", "sample_rate": self.sampling_rate}}

    async def sender_stream(self, ws: ClientConnection):
        try:
            while True:
                ws_data_packet = await self.input_queue.get()
                if ws_data_packet is None:
                    continue

                if not self.audio_submitted:
                    self.meta_info = ws_data_packet.get("meta_info", {})
                    self.audio_submitted = True
                    self.audio_submission_time = time.time()
                    self.current_request_id = self.generate_request_id()
                    self.meta_info["request_id"] = self.current_request_id

                if await self._check_and_process_end_of_stream(ws_data_packet, ws):
                    break

                self.num_frames += 1
                self.audio_cursor = self.num_frames * self.audio_frame_duration

                audio_data = ws_data_packet.get("data")
                if audio_data:
                    message = self._audio_message(audio_data)
                    if not message:
                        continue
                    await ws.send(json.dumps(message))
                    if isinstance(audio_data, (bytes, bytearray)):
                        self.count_audio_sent(len(audio_data), self.input_sampling_rate, mulaw=self.encoding == "mulaw")
                        self.observe_caller_frame(ws_data_packet, self.encoding == "mulaw", time.time())
        except asyncio.CancelledError:
            pass

    async def receiver(self, ws: ClientConnection):
        try:
            async for message in ws:
                try:
                    data = json.loads(message) if isinstance(message, str) else message

                    if self.connection_start_time is None:
                        self.connection_start_time = time.time() - (self.num_frames * self.audio_frame_duration)

                    if isinstance(data, dict) and data.get("type") == "data":
                        payload = data.get("data", {})
                        transcript = payload.get("transcript", "")
                        sarvam_request_id = payload.get("request_id")
                        if sarvam_request_id:
                            logger.info(f"Sarvam request_id: {sarvam_request_id}")

                        # In auto-detect mode saaras returns the detected language per segment;
                        # surface it so TTS can follow. Scoped to "unknown" to leave fixed-language agents alone.
                        if self.language == "unknown":
                            detected_language = payload.get("language_code")
                            if detected_language and detected_language != "unknown":
                                self.meta_info["detected_language_code"] = detected_language

                        if transcript and transcript.strip():
                            logger.debug(f"Sarvam transcript received: {transcript.strip()[:50]}...")
                            self.speech_burst_heard()
                            now_timestamp = time.time()

                            if self.first_result_latency_ms is None and self.audio_submission_time:
                                first_result_latency_seconds = now_timestamp - self.audio_submission_time
                                self.first_result_latency_ms = round(first_result_latency_seconds * 1000)
                                self.meta_info["transcriber_first_result_latency"] = first_result_latency_seconds
                                self.meta_info["transcriber_latency"] = first_result_latency_seconds
                                self.meta_info["first_result_latency_ms"] = self.first_result_latency_ms

                            if self.current_turn_start_time and self.turn_first_result_latency is None:
                                turn_latency_seconds = time.perf_counter() - self.current_turn_start_time
                                self.turn_first_result_latency = round(turn_latency_seconds * 1000)
                                self.meta_info["transcriber_first_result_latency"] = turn_latency_seconds
                                self.meta_info["transcriber_latency"] = turn_latency_seconds

                            transcript_data = {"type": "transcript", "content": transcript.strip()}

                            # Accumulate the turn's text so END_SPEECH can record it in
                            # turn_latencies (observability/eval). Each Sarvam "data" message
                            # is a finalized segment; join the segments within the turn.
                            self.final_transcript = " ".join(filter(None, [self.final_transcript, transcript.strip()]))
                            self.turn_last_segment_epoch_ms = timestamp_ms()
                            # Segments can arrive AFTER END_SPEECH closed the turn (short
                            # utterances) — backfill the closed entry, else it stores null text.
                            if self.current_turn_id is None and self.turn_latencies:
                                closed_turn = self.turn_latencies[-1]
                                # Its text is only final now, so ASR time runs to this segment, not to END_SPEECH.
                                closed_turn["final_transcript"] = self.final_transcript
                                closed_turn["asr_finalized_epoch_ms"] = self.turn_last_segment_epoch_ms
                            elif self.current_turn_id is not None:
                                # Ahead of END_SPEECH this segment is the turn's final so far.
                                self.turn_speech_end_stamp = self.stamp_caller_speech_end(self._turn_start_epoch_ms)

                            self.last_vocal_frame_timestamp = now_timestamp
                            self.meta_info["last_vocal_frame_timestamp"] = self.last_vocal_frame_timestamp

                            yield create_ws_data_packet(
                                {"type": "interim_transcript_received", "content": transcript.strip()},
                                self.meta_info,
                            )
                            yield create_ws_data_packet(transcript_data, self.meta_info)

                    elif isinstance(data, dict) and data.get("type") == "events":
                        vad = data.get("data", {})
                        if vad.get("signal_type") == "START_SPEECH":
                            logger.debug("Sarvam VAD: speech started")
                            self.speech_burst_started(TranscriberProvider.SARVAM.value)
                            self.current_turn_start_time = time.perf_counter()
                            self._turn_start_epoch_ms = timestamp_ms()
                            self.turn_counter += 1
                            self.current_turn_id = f"turn_{self.turn_counter}"
                            self.turn_first_result_latency = None
                            # Reset the per-turn transcript so the final_transcript recorded
                            # in turn_latencies (below) only holds this turn's text.
                            self.final_transcript = ""
                            self.turn_last_segment_epoch_ms = None
                            self.turn_speech_end_stamp = None
                            # New turn: drop the previous turn's speech-end stamp so it can't leak.
                            self.meta_info.pop("user_stop_ts_wall", None)
                            # Onset on the same clock as END_SPEECH; the transcript only arrives after it.
                            self.meta_info["user_start_ts_wall"] = time.time()
                            yield create_ws_data_packet("speech_started", self.meta_info)

                        elif vad.get("signal_type") == "END_SPEECH":
                            logger.debug("Sarvam VAD: speech ended")
                            # A short utterance's text can arrive after END_SPEECH, so the burst stays open for it.
                            self.speech_burst_ended()
                            now = time.time()
                            self.last_vocal_frame_timestamp = now
                            self.meta_info["last_vocal_frame_timestamp"] = self.last_vocal_frame_timestamp
                            # END_SPEECH itself arrives a silence window after the caller stopped.
                            end_speech_wall = now - SARVAM_END_SPEECH_DELAY_MS / 1000
                            if self.turn_speech_end_stamp is None:
                                self.turn_speech_end_stamp = self.stamp_caller_speech_end(
                                    self._turn_start_epoch_ms, provider_end_wall=end_speech_wall
                                )
                            else:
                                # The end already went out with the turn's text; Sarvam's own is kept beside it.
                                self.turn_speech_end_stamp["provider_speech_end_epoch_ms"] = end_speech_wall * 1000

                            if self.current_turn_start_time:
                                total_stream_duration = time.perf_counter() - self.current_turn_start_time
                                total_stream_duration_ms = round(total_stream_duration * 1000)

                                self.meta_info["transcriber_total_stream_duration"] = total_stream_duration
                                self.meta_info["transcriber_latency"] = total_stream_duration

                                turn_info = {
                                    "turn_id": self.current_turn_id,
                                    "sequence_id": self.current_turn_id,
                                    "first_result_latency_ms": self.turn_first_result_latency,
                                    "total_stream_duration_ms": total_stream_duration_ms,
                                    "asr_start_epoch_ms": self._turn_start_epoch_ms,
                                    # Text that has not arrived yet moves this when it does (see the data branch).
                                    "asr_finalized_epoch_ms": self.turn_last_segment_epoch_ms or timestamp_ms(),
                                    "final_transcript": self.final_transcript or None,
                                    **self.turn_speech_end_stamp,
                                }
                                # Via the base helper so meta_info["asr_turn_id"] is published —
                                # a raw append left user messages unjoinable (asr_turn_id null).
                                self._upsert_turn_latency(turn_info)
                                self.meta_info["turn_latencies"] = self.turn_latencies

                                # Reset turn tracking
                                self.current_turn_start_time = None
                                self._turn_start_epoch_ms = None
                                self.current_turn_id = None

                            # NOTE: the finalized transcript is delivered per-segment in the
                            # "data" branch above (type=="transcript"); we intentionally do NOT
                            # re-emit self.final_transcript here, which would duplicate the turn
                            # in history. It is retained only for the turn_latencies record above.

                            yield create_ws_data_packet("speech_ended", self.meta_info)

                    elif isinstance(data, dict) and data.get("type") == "connection_closed":
                        # transcribe() emits the single closing packet; a second one here was billed twice.
                        self.provider_audio_duration_s = data.get("duration")
                        return

                    elif isinstance(data, dict) and data.get("type") == "error":
                        # Sarvam rejects a stream by sending this and then closing (e.g. a
                        # sample_rate the model won't accept). Record the reason and let its
                        # close end the loop, so the call still tears down immediately.
                        self.connection_error = (data.get("data") or {}).get("message") or json.dumps(data)
                        logger.error(f"Sarvam rejected the stream: {self.connection_error}")
                except Exception:
                    logger.error(f"Sarvam receiver error handling message: {traceback.format_exc()}")
        except ConnectionClosed as e:
            # Logged, not treated as an error: a socket dying abnormally is also what a
            # normal hangup looks like from here, and only the error message above tells
            # the two apart.
            logger.info(f"Sarvam websocket closed: code={e.code} reason={e.reason!r}")
        except Exception:
            logger.error(f"Sarvam receiver error: {traceback.format_exc()}")

    async def _close(self, ws: ClientConnection, data=None):
        try:
            if data:
                await ws.send(json.dumps(data))
            await ws.close()
        except Exception:
            pass

    async def sarvam_connect(self, retries: int = 3, timeout: float = 10.0) -> ClientConnection:
        additional_headers = {
            "api-subscription-key": self.api_key,
        }
        attempt = 0
        last_err = None
        while attempt < retries:
            try:
                logger.info(f"Attempting to connect to Sarvam websocket: {self.ws_url}")
                ws = await asyncio.wait_for(
                    websockets.connect(
                        self.ws_url, additional_headers=additional_headers, ssl=get_ssl_context(self.ws_url)
                    ),
                    timeout=timeout,
                )
                self.websocket_connection = ws
                self.connection_authenticated = True
                logger.info("Successfully connected to Sarvam websocket")
                return ws
            except asyncio.TimeoutError:
                logger.error("Timeout while connecting to Sarvam websocket")
                raise ConnectionError("Timeout while connecting to Sarvam websocket")
            except InvalidHandshake as e:
                error_msg = str(e)
                if "401" in error_msg or "403" in error_msg:
                    logger.error(f"Sarvam authentication failed: Invalid or expired API key - {e}")
                    raise ConnectionError(f"Sarvam authentication failed: Invalid or expired API key - {e}")
                elif "404" in error_msg:
                    logger.error(f"Sarvam endpoint not found - check model/configuration: {e}")
                    raise ConnectionError(f"Sarvam endpoint not found: {e}")
                else:
                    logger.error(f"Invalid handshake during Sarvam websocket connection: {e}")
                    last_err = e
                    attempt += 1
                    if attempt < retries:
                        await asyncio.sleep(2**attempt)
            except Exception as e:
                logger.error(f"Error connecting to Sarvam websocket (attempt {attempt + 1}/{retries}): {e}")
                last_err = e
                attempt += 1
                if attempt < retries:
                    await asyncio.sleep(2**attempt)
        raise ConnectionError(f"Failed to connect to Sarvam after {retries} attempts: {last_err}")

    async def push_to_transcriber_queue(self, data_packet):
        if self.transcriber_output_queue is not None:
            await self.transcriber_output_queue.put(data_packet)

    async def toggle_connection(self):
        self.connection_on = False
        if self.sender_task:
            self.sender_task.cancel()
        if self.heartbeat_task:
            self.heartbeat_task.cancel()
        if self.websocket_connection:
            try:
                await self.websocket_connection.close()
            except Exception:
                pass
            finally:
                self.websocket_connection = None
                self.connection_authenticated = False

    async def cleanup(self):
        """Clean up all resources including HTTP session and websocket."""
        logger.info("Cleaning up Sarvam transcriber resources")

        # Close HTTP session (for non-streaming mode)
        if hasattr(self, "session") and self.session and not self.session.closed:
            try:
                await self.session.close()
                logger.info("Sarvam HTTP session closed")
            except Exception as e:
                logger.error(f"Error closing Sarvam HTTP session: {e}")

        # Cancel tasks properly
        for task_name, task in [
            ("heartbeat_task", getattr(self, "heartbeat_task", None)),
            ("sender_task", getattr(self, "sender_task", None)),
            ("transcription_task", getattr(self, "transcription_task", None)),
        ]:
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    logger.info(f"Sarvam {task_name} cancelled")
                except Exception as e:
                    logger.warning(f"Error cancelling Sarvam {task_name}: {e}")

        # Close websocket
        if self.websocket_connection is not None:
            try:
                await self.websocket_connection.close()
                logger.info("Sarvam websocket connection closed")
            except Exception as e:
                logger.error(f"Error closing Sarvam websocket: {e}")
            finally:
                self.websocket_connection = None
                self.connection_authenticated = False

    async def run(self):
        try:
            self.transcription_task = asyncio.create_task(self.transcribe())
        except Exception:
            logger.error(f"Sarvam transcriber failed to start: {traceback.format_exc()}")

    async def send_heartbeat(self, ws: ClientConnection, interval_sec: float = 10.0):
        try:
            while True:
                await asyncio.sleep(interval_sec)
                try:
                    await ws.ping()
                except Exception:
                    break
        except asyncio.CancelledError:
            pass

    async def transcribe(self):
        self.reset_billed_audio()
        try:
            start_time = time.perf_counter()
            try:
                sarvam_ws = await self.sarvam_connect()
            except (ValueError, ConnectionError) as e:
                self.connection_error = str(e)
                await self.toggle_connection()
                try:
                    await self.push_to_transcriber_queue(
                        create_ws_data_packet("transcriber_connection_closed", self.closing_meta())
                    )
                except Exception:
                    logger.error(f"Sarvam failed to emit connection_closed: {traceback.format_exc()}")
                return

            if not self.connection_time:
                self.connection_time = round((time.perf_counter() - start_time) * 1000)

            if self.stream:
                try:
                    async with sarvam_ws:
                        self.sender_task = asyncio.create_task(self.sender_stream(sarvam_ws))
                        self.heartbeat_task = asyncio.create_task(self.send_heartbeat(sarvam_ws))
                        async for message in self.receiver(sarvam_ws):
                            if getattr(self, "connection_on", True):
                                await self.push_to_transcriber_queue(message)
                            else:
                                await self._close(sarvam_ws, {"type": "CloseStream"})
                                break
                except Exception as e:
                    self.connection_error = str(e)
                    logger.error(f"Sarvam stream ended with an error: {traceback.format_exc()}")
            else:
                self.sender_task = asyncio.create_task(self.sender())
                try:
                    await self.sender_task
                except asyncio.CancelledError:
                    pass

            if self.audio_submission_time:
                self.total_stream_duration_ms = round((time.time() - self.audio_submission_time) * 1000)
                self.meta_info["total_stream_duration_ms"] = self.total_stream_duration_ms

            try:
                await self.push_to_transcriber_queue(
                    create_ws_data_packet("transcriber_connection_closed", self.closing_meta())
                )
            except Exception:
                logger.error(f"Sarvam failed to emit connection_closed: {traceback.format_exc()}")
        finally:
            if self.sender_task:
                self.sender_task.cancel()
            if self.heartbeat_task:
                self.heartbeat_task.cancel()
            if self.session and not self.session.closed:
                await self.session.close()
            if self.websocket_connection:
                try:
                    await self.websocket_connection.close()
                except Exception:
                    pass
                finally:
                    self.websocket_connection = None
                    self.connection_authenticated = False

    def get_meta_info(self):
        return getattr(self, "meta_info", {})


class SarvamRealtimeTranscriber(SarvamTranscriber):
    """saaras:v4 over Sarvam's realtime socket; the models it refuses stay on SarvamTranscriber's legacy socket."""

    session_request_id = None

    def _configure_audio_params(self):
        super()._configure_audio_params()
        # The realtime socket takes 8 or 16 kHz as it arrives, mulaw included; any other rate goes out as 16 kHz linear16.
        self.converts_audio = self.input_sampling_rate not in SARVAM_REALTIME_SAMPLE_RATES
        self.sampling_rate = 16000 if self.converts_audio else self.input_sampling_rate
        self.wire_encoding = "linear16" if self.converts_audio else self.encoding
        self._resample_state = None

    def _set_endpoints(self):
        super()._set_endpoints()
        params = {
            "model": self.model,
            "language_code": SARVAM_REALTIME_LANGUAGE_CODES.get(self.language, self.language),
            "sample_rate": str(self.sampling_rate),
            "encoding": self.wire_encoding,
            "silence_duration_ms": str(SARVAM_REALTIME_SILENCE_DURATION_MS),
        }
        if self.hinglish_mode and (self.language or "").split("-")[0] == "hi":
            params["mode"] = "codemix"
        if self.context:
            params["prompt"] = self.context
        if self.keyterms:
            params["keyterms"] = json.dumps(self.keyterms)
        self.ws_url = f"wss://{self.api_host}/speech-to-text-realtime/ws?{urlencode(params)}"

    def _audio_message(self, audio_data):
        try:
            audio = base64.b64decode(audio_data) if isinstance(audio_data, str) else bytes(audio_data)
            if self.converts_audio:
                if self.encoding == "mulaw":
                    audio = audioop.ulaw2lin(audio, 2)
                audio, self._resample_state = audioop.ratecv(
                    audio, 2, 1, self.input_sampling_rate, self.sampling_rate, self._resample_state
                )
        except (audioop.error, ValueError) as e:
            logger.error(f"Sarvam realtime: skipping an audio frame it could not convert: {e}")
            return None
        return {"event": "audio_input", "audio": base64.b64encode(audio).decode("utf-8")}

    async def receiver(self, ws):
        # The legacy receiver keeps the turn bookkeeping; it reads realtime events in the legacy socket's shape.
        async for packet in super().receiver(self._as_legacy_messages(ws)):
            yield packet

    async def _as_legacy_messages(self, ws):
        async for raw in ws:
            try:
                event = json.loads(raw)
            except ValueError:
                event = None
            if not isinstance(event, dict):
                logger.error(f"Sarvam realtime sent a frame that is not a JSON object, skipping it: {str(raw)[:200]}")
                continue
            message = self._legacy_message(event)
            if message is not None:
                yield message

    def _legacy_message(self, event):
        kind = event.get("event")
        if kind == "session.begin":
            self.session_request_id = event.get("request_id")
            logger.info(f"Sarvam realtime session request_id: {self.session_request_id} config: {event.get('config')}")
        elif kind == "vad.speech_start":
            return {"type": "events", "data": {"signal_type": "START_SPEECH"}}
        elif kind == "vad.speech_end":
            return {"type": "events", "data": {"signal_type": "END_SPEECH"}}
        elif kind == "transcript.final":
            language = event.get("language")
            return {
                "type": "data",
                "data": {
                    "transcript": event.get("text", ""),
                    "request_id": self.session_request_id,
                    "language_code": SARVAM_LEGACY_LANGUAGE_CODES.get(language, language),
                },
            }
        elif kind == "session.end":
            # Sarvam's spec types the billed seconds as a string-encoded float; an unreadable one bills the audio sent.
            try:
                duration = float(event.get("audio_duration_s"))
            except (TypeError, ValueError):
                logger.warning(f"Sarvam realtime session.end without a readable audio_duration_s: {event}")
                duration = None
            return {"type": "connection_closed", "duration": duration}
        elif kind == "error":
            reason = f"{event.get('code')}: {event.get('message')}"
            if event.get("is_fatal"):
                return {"type": "error", "data": {"message": reason}}
            logger.warning(f"Sarvam realtime non-fatal error, session continues: {reason}")
        return None
