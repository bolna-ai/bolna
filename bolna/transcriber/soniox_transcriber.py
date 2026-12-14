import asyncio
import json
import os
import time
import traceback
from dotenv import load_dotenv
import websockets
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosedError, InvalidHandshake

from .base_transcriber import BaseTranscriber
from bolna.helpers.asr_keywords import keyword_terms
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.ssl_context import get_ssl_context
from bolna.helpers.utils import build_soniox_config, create_ws_data_packet, soniox_ws_url, timestamp_ms
from bolna.enums import TelephonyProvider
from bolna.constants import (
    MEASURED_FRAME_PROVIDERS,
    SONIOX_AUTO_LANGUAGE_VALUES,
    SONIOX_DEFAULT_MULTILINGUAL_HINTS,
    SONIOX_ENDPOINT_TOKEN,
    SONIOX_FINALIZE_DISCARD_S,
    SONIOX_FINALIZE_TOKEN,
    SONIOX_REGION_HOSTS,
    SONIOX_WEBSOCKET_HOST,
)

logger = configure_logger(__name__)
load_dotenv()


class SonioxTranscriber(BaseTranscriber):
    """Soniox real-time STT over a single WebSocket (config-first-frame, binary audio, token stream)."""

    def __init__(
        self,
        telephony_provider,
        input_queue=None,
        model="stt-rt-v5",
        stream=True,
        language="en",
        endpointing="400",
        sampling_rate="16000",
        encoding="linear16",
        output_queue=None,
        keywords=None,
        context=None,
        process_interim_results="true",
        language_hints=None,
        hinglish_mode=False,
        language_hints_strict=False,
        **kwargs,
    ):
        super().__init__(input_queue)
        self.provider = telephony_provider
        self.model = model
        self.stream = stream
        self.language = language
        self.encoding = encoding
        self.sampling_rate = int(sampling_rate) if isinstance(sampling_rate, (str, int)) else 16000
        self.keywords = keywords
        self.context = (context or "").strip()
        self.language_hints = language_hints
        self.hinglish = bool(hinglish_mode) and not language_hints and (language or "").lower() == "hi"
        self.language_hints_strict = bool(language_hints_strict)
        self.transcriber_output_queue = output_queue
        self.connected_via_dashboard = kwargs.get("enforce_streaming", True)
        self.run_id = kwargs.get("run_id")

        self.endpoints = self._resolve_endpoints(kwargs.get("soniox_regions"), kwargs.get("transcriber_key"))
        self._use_endpoint(0)
        self._rejected_for_capacity = False

        # Soniox uses semantic endpoint detection (not a pure silence timer). Leave its own
        # default delay (~2s) unless explicitly tuned, so a brief pause mid-thought isn't cut off.
        _delay = kwargs.get("endpoint_delay_ms")
        self.max_endpoint_delay_ms = max(500, min(3000, int(_delay))) if _delay is not None else None
        _sensitivity = kwargs.get("endpoint_sensitivity")
        self.endpoint_sensitivity = float(_sensitivity) if _sensitivity is not None else None
        self.user_stop_offset_ms = self.max_endpoint_delay_ms if self.max_endpoint_delay_ms is not None else 2000

        # Resolve audio_format / sample_rate / frame duration from the call's I/O provider.
        self.soniox_audio_format = "pcm_s16le"
        self.audio_frame_duration = 0.5
        self._resolve_audio_params()

        # Utterance timeout — force-finalize if Soniox never sends endpoint after last interim
        _interim_timeout = kwargs.get("interim_timeout")
        self.interim_timeout = float(_interim_timeout) if _interim_timeout is not None else 8.0
        self.utterance_timeout_task = None

        # Connection + task state
        self.websocket_connection = None
        self.connection_authenticated = False
        self.sender_task = None
        self.transcription_task = None
        self.connection_error = None

        # Per-stream audio bookkeeping (reset on each (re)connect in transcribe())
        self.audio_submitted = False
        self.num_frames = 0
        self.connection_start_time = None
        # (frame_start_s, frame_end_s, send_ts_ms) per audio frame — maps a token's audio
        # position back to when that audio was sent, for per-result transcriber latency.
        self.audio_frame_timestamps = []

        # Per-turn transcript state
        self.final_transcript = ""
        self.current_turn_id = None
        self.current_turn_start_time = None
        self._turn_first_speech_epoch_ms = None
        self.current_turn_interim_details = []
        self.turn_counter = 0
        self.last_interim_time = None
        # Stream position (ms) where the turn's last final word ended: the caller's real speech end.
        self.turn_last_word_end_ms = None
        self._last_detected_language = None
        # Set while a discarded turn's flushed tokens are still due back (see discard_open_turn).
        self.discard_until_fin_deadline = None

    def _resolve_audio_params(self):
        """Set encoding, sample rate and frame duration from the telephony/web I/O provider."""
        if self.provider in TelephonyProvider.telephony_values():
            self.encoding = "mulaw" if self.provider in TelephonyProvider.mulaw_values() else "linear16"
            self.sampling_rate = 8000
            self.audio_frame_duration = 0.2
        elif self.provider == "web_based_call":
            self.encoding = "linear16"
            self.sampling_rate = 16000
            self.audio_frame_duration = 0.256
        elif not self.connected_via_dashboard:
            self.encoding = "linear16"
            self.sampling_rate = 16000

        if self.provider == "playground":
            self.sampling_rate = 8000
            self.audio_frame_duration = 0.0

        self.soniox_audio_format = "mulaw" if self.encoding == "mulaw" else "pcm_s16le"

    def _resolve_language_hints(self):
        """Concrete language -> single hint; multi/auto -> the Indian+English set (or explicit hints)."""
        if self.language_hints:
            return [h for h in self.language_hints if h]
        lang = (self.language or "").lower()
        if lang in SONIOX_AUTO_LANGUAGE_VALUES:
            return SONIOX_DEFAULT_MULTILINGUAL_HINTS
        if self.hinglish:
            return ["hi", "en"]
        return [self.language]

    def _build_soniox_context(self):
        """Soniox takes free-form text and a term list in one `context` object."""
        context = {}
        if self.context:
            context["text"] = self.context
        terms = keyword_terms(self.keywords)
        if terms:
            context["terms"] = terms
        return context or None

    def _build_config(self):
        """First WebSocket frame: stream config (the api_key rides in the connect-time header)."""
        hints = self._resolve_language_hints() or None
        return build_soniox_config(
            self.model,
            self.soniox_audio_format,
            self.sampling_rate,
            max_endpoint_delay_ms=self.max_endpoint_delay_ms,
            endpoint_sensitivity=self.endpoint_sensitivity,
            language_hints=hints,
            # Strict with no hints would leave Soniox nothing to restrict to.
            language_hints_strict=True if hints and (self.hinglish or self.language_hints_strict) else None,
            context=self._build_soniox_context(),
            client_reference_id=self.run_id,
        )

    @staticmethod
    def _resolve_endpoints(regions, transcriber_key):
        """The regions, in order, whose key is in env, else the env host; a customer key always uses the env host."""
        if regions and not transcriber_key:
            endpoints = [
                {"label": region, "host": SONIOX_REGION_HOSTS[region], "api_key": api_key}
                for region in regions
                if region in SONIOX_REGION_HOSTS and (api_key := os.getenv(f"SONIOX_{region.upper()}_API_KEY"))
            ]
            if endpoints:
                return endpoints
        return [
            {
                "label": "default",
                "host": os.getenv("SONIOX_HOST", SONIOX_WEBSOCKET_HOST),
                "api_key": transcriber_key or os.getenv("SONIOX_API_KEY"),
            }
        ]

    def _use_endpoint(self, index):
        self._endpoint_index = index
        endpoint = self.endpoints[index]
        self.endpoint_label = endpoint["label"]
        self.soniox_host = endpoint["host"]
        self.api_key = endpoint["api_key"]

    def _next_endpoint_after_rejection(self):
        """Move to the next endpoint if the current one refused the session for capacity."""
        if not self._rejected_for_capacity or self._endpoint_index + 1 >= len(self.endpoints):
            return False
        refused = self.endpoint_label
        self._use_endpoint(self._endpoint_index + 1)
        self._rejected_for_capacity = False
        self.connection_error = None
        self.connection_time = None
        # Token positions restart with the new session.
        self._reset_turn_state()
        logger.warning(f"Soniox endpoint {refused} refused the session for capacity, moving to {self.endpoint_label}")
        return True

    async def _drop_stream(self, ws):
        """Close a refused connection and its tasks."""
        tasks = [task for task in (self.sender_task, self.utterance_timeout_task) if task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.sender_task = None
        self.utterance_timeout_task = None
        # Bounded: the caller is waiting on the next connect.
        try:
            await asyncio.wait_for(ws.close(), timeout=1.0)
        except Exception as e:
            logger.error(f"Error closing refused Soniox websocket: {e}")
        self.websocket_connection = None
        self.connection_authenticated = False

    def get_soniox_ws_url(self):
        return soniox_ws_url(self.soniox_host)

    def get_meta_info(self):
        return self.meta_info

    async def soniox_connect(self):
        """Open the WebSocket and send the config frame; raises ConnectionError on failure."""
        try:
            ws_url = self.get_soniox_ws_url()
            logger.info(f"Connecting to Soniox websocket: {ws_url}")
            soniox_ws = await asyncio.wait_for(
                websockets.connect(
                    ws_url,
                    additional_headers={"Authorization": f"Bearer {self.api_key}"},
                    ssl=get_ssl_context(ws_url),
                ),
                timeout=10.0,
            )
            await soniox_ws.send(json.dumps(self._build_config()))
            self.websocket_connection = soniox_ws
            self.connection_authenticated = True
            logger.info(
                f"Connected to Soniox (endpoint={self.endpoint_label}, model={self.model}, "
                f"audio_format={self.soniox_audio_format}, sample_rate={self.sampling_rate})"
            )
            return soniox_ws
        except asyncio.TimeoutError:
            raise ConnectionError("Timeout while connecting to Soniox websocket")
        except InvalidHandshake as e:
            raise ConnectionError(f"Invalid handshake during Soniox websocket connection: {e}")
        except ConnectionClosedError as e:
            raise ConnectionError(f"Soniox websocket connection closed unexpectedly: {e}")
        except Exception as e:
            raise ConnectionError(f"Unexpected error connecting to Soniox websocket: {e}")

    def _audio_frame_seconds(self, num_bytes: int, measured: bool = False) -> float:
        """Audio carried by one send. Measured where the input handler batches something other than
        the constant it is booked at (and for pool keepalives); every other path sends the constant."""
        if self.provider not in MEASURED_FRAME_PROVIDERS and not measured:
            return self.audio_frame_duration
        return num_bytes / ((1 if self.encoding == "mulaw" else 2) * self.sampling_rate)

    async def sender_stream(self, ws: ClientConnection):
        """Forward raw audio frames to Soniox; an empty-string frame signals end-of-stream."""
        try:
            while True:
                ws_data_packet = await self.input_queue.get()

                if not self.audio_submitted:
                    self.meta_info = ws_data_packet.get("meta_info")
                    self.audio_submitted = True
                    self.current_request_id = self.generate_request_id()
                    self.meta_info["request_id"] = self.current_request_id

                if ws_data_packet.get("meta_info", {}).get("eos") is True:
                    try:
                        await ws.send("")
                    except Exception as e:
                        logger.error(f"Error sending Soniox end-of-stream: {e}")
                    break

                data = ws_data_packet.get("data")
                if not data:
                    continue
                if isinstance(data, (bytes, bytearray)):
                    frame_seconds = self._audio_frame_seconds(len(data), measured=bool(ws_data_packet.get("keepalive")))
                    self.record_audio_frame(frame_seconds, timestamp_ms())
                    self.count_audio_sent(len(data), self.sampling_rate, mulaw=self.encoding == "mulaw")
                    self.observe_caller_frame(ws_data_packet, self.encoding == "mulaw", time.time())
                try:
                    await ws.send(data)
                except ConnectionClosedError as e:
                    logger.error(f"Soniox connection closed while sending audio: {e}")
                    break
                except Exception as e:
                    logger.error(f"Error sending audio to Soniox: {e}")
                    break
        except asyncio.CancelledError:
            logger.info("Soniox sender stream task cancelled")
            raise
        except Exception as e:
            logger.error(f"Error in Soniox sender_stream: {e}")
            raise

    def _start_turn(self, onset_ms=None):
        """Begin a new user turn on the first content token and record an eager latency stub."""
        self.meta_info["user_start_ts_wall"] = self.audio_position_wall_time(
            onset_ms / 1000 if onset_ms is not None else None
        )
        self.turn_counter += 1
        self.current_turn_id = self.turn_counter
        now = timestamp_ms()
        self.current_turn_start_time = now
        self._turn_first_speech_epoch_ms = now
        self.current_turn_interim_details = []
        self.final_transcript = ""
        self.is_transcript_sent_for_processing = False
        self.turn_latencies.append(
            {
                "turn_id": self.current_turn_id,
                "asr_start_epoch_ms": self.current_turn_start_time,
                "asr_turn_start_epoch_ms": self._turn_first_speech_epoch_ms,
            }
        )
        logger.info(f"Soniox: starting new turn with turn_id {self.current_turn_id}")

    def _reset_turn_state(self):
        self._turn_first_speech_epoch_ms = None
        self.current_turn_interim_details = []
        self.current_turn_start_time = None
        self.current_turn_id = None
        self.final_transcript = ""
        self.last_interim_time = None
        self.turn_last_word_end_ms = None
        self.is_transcript_sent_for_processing = True
        if self.meta_info is not None:
            self.meta_info.pop("user_start_ts_wall", None)

    def _mark_last_interim_final(self):
        if not self.current_turn_interim_details:
            return
        for entry in self.current_turn_interim_details:
            entry["is_final"] = False
        self.current_turn_interim_details[-1]["is_final"] = True

    def _build_finalized_turn_latency(self, final_transcript, speech_end_stamp):
        self._mark_last_interim_final()
        first_interim_to_final_ms, last_interim_to_final_ms = self.calculate_interim_to_final_latencies(
            self.current_turn_interim_details
        )
        self._upsert_turn_latency(
            {
                "turn_id": self.current_turn_id,
                "asr_start_epoch_ms": self.current_turn_start_time,
                "asr_turn_start_epoch_ms": self._turn_first_speech_epoch_ms,
                "asr_finalized_epoch_ms": timestamp_ms(),
                "final_transcript": final_transcript,
                "interim_details": self.current_turn_interim_details,
                "first_interim_to_final_ms": first_interim_to_final_ms,
                "last_interim_to_final_ms": last_interim_to_final_ms,
                **speech_end_stamp,
            }
        )

    def turn_speech_end_wall(self):
        """Wall-clock seconds the turn's last final word ended, or None (the endpoint offset applies then).
        The endpoint delay is only Soniox's maximum, so subtracting it from now overshoots."""
        if self.turn_last_word_end_ms is None:
            return None
        return self.audio_position_wall_time(self.turn_last_word_end_ms / 1000)

    def _find_audio_send_timestamp(self, audio_position_s):
        """Send-time (epoch ms) of the audio frame containing this position (seconds), or None."""
        for frame_start, frame_end, send_timestamp in self.audio_frame_timestamps:
            if frame_start <= audio_position_s <= frame_end:
                return send_timestamp
        return None

    async def receiver(self, ws: ClientConnection):
        """Parse the Soniox token stream into speech_started / interim / transcript events."""
        async for message in ws:
            try:
                res = json.loads(message)

                if self.connection_start_time is None:
                    self.connection_start_time = time.time() - self.audio_cursor_s

                if res.get("error_code") is not None:
                    self.connection_error = f"{res.get('error_code')}: {res.get('error_message')}"
                    # 429 is this region's limit; the next region has its own.
                    self._rejected_for_capacity = str(res.get("error_code")) == "429"
                    logger.error(f"Soniox error: {self.connection_error}")
                    break

                if res.get("total_audio_proc_ms") is not None:
                    self.provider_audio_duration_s = res["total_audio_proc_ms"] / 1000

                endpoint_hit = False
                new_final_text = ""
                non_final_text = ""
                latest_end_ms = None
                earliest_start_ms = None
                for token in res.get("tokens", []):
                    text = token.get("text", "")
                    if not text:
                        continue
                    if text == SONIOX_FINALIZE_TOKEN:
                        self.discard_until_fin_deadline = None
                        continue
                    if self.is_discarded_turn_leftover():
                        continue
                    if text == SONIOX_ENDPOINT_TOKEN:
                        endpoint_hit = True
                        continue
                    if token.get("language"):
                        self._last_detected_language = token.get("language")
                    end_ms = token.get("end_ms")
                    if end_ms is not None:
                        latest_end_ms = end_ms if latest_end_ms is None else max(latest_end_ms, end_ms)
                    start_ms = token.get("start_ms")
                    if start_ms is not None:
                        earliest_start_ms = start_ms if earliest_start_ms is None else min(earliest_start_ms, start_ms)
                    if token.get("is_final"):
                        new_final_text += text
                        if end_ms is not None and (
                            self.turn_last_word_end_ms is None or end_ms > self.turn_last_word_end_ms
                        ):
                            self.turn_last_word_end_ms = end_ms
                    else:
                        non_final_text += text

                has_content = bool(new_final_text or non_final_text)

                if has_content and self.current_turn_id is None:
                    self._start_turn(earliest_start_ms)
                    yield create_ws_data_packet("speech_started", self.meta_info)

                if new_final_text:
                    self.final_transcript += new_final_text

                if has_content:
                    running = (self.final_transcript + non_final_text).strip()
                    if running:
                        latency_ms = None
                        if latest_end_ms is not None:
                            audio_sent_at = self._find_audio_send_timestamp(latest_end_ms / 1000.0)
                            if audio_sent_at:
                                latency_ms = round(timestamp_ms() - audio_sent_at, 5)
                        self.last_interim_time = time.time()
                        self.current_turn_interim_details.append(
                            {
                                "transcript": running,
                                "latency_ms": latency_ms,
                                "is_final": False,
                                "received_at": time.time(),
                            }
                        )
                        yield create_ws_data_packet(
                            {"type": "interim_transcript_received", "content": running}, self.meta_info
                        )

                if endpoint_hit:
                    final = self.final_transcript.strip()
                    if final and not self.is_transcript_sent_for_processing:
                        logger.info(f"Soniox endpoint reached, yielding transcript: {final}")
                        self.meta_info["user_stop_offset_ms"] = self.user_stop_offset_ms
                        speech_end_stamp = self.stamp_caller_speech_end(
                            self._turn_first_speech_epoch_ms, provider_end_wall=self.turn_speech_end_wall()
                        )
                        self._build_finalized_turn_latency(final, speech_end_stamp)
                        if self._last_detected_language:
                            self.meta_info["transcriber_detected_language"] = self._last_detected_language
                        yield create_ws_data_packet({"type": "transcript", "content": final}, self.meta_info)
                        self._reset_turn_state()
                    else:
                        # Endpoint with nothing to send — still close the turn so callee_speaking clears.
                        yield create_ws_data_packet({"type": "speech_ended"}, self.meta_info)
                        self._reset_turn_state()

                if res.get("finished"):
                    logger.info(
                        f"Soniox session finished — num_frames={self.num_frames} "
                        f"audio_submitted={self.audio_submitted} turn_counter={self.turn_counter}"
                    )
                    break

            except Exception as e:
                logger.error(f"Error processing Soniox message: {e}")
                traceback.print_exc()

    async def discard_open_turn(self):
        """Close the turn in progress without delivering it, as a multilingual call switches away.

        A standby leg only gets keepalive silence, so a sentence it was cut off in would never reach
        an endpoint: it would drip out one keepalive at a time and be prefixed to the caller's next
        utterance if the call switched back. Finalize flushes it now; the receiver drops what comes
        back up to the <fin> marker. With no turn open there is nothing to flush or wait for.
        """
        turn_open = self.current_turn_id is not None
        self._reset_turn_state()
        if not turn_open or self.websocket_connection is None:
            return
        self.discard_until_fin_deadline = time.time() + SONIOX_FINALIZE_DISCARD_S
        try:
            await self.websocket_connection.send(json.dumps({"type": "finalize"}))
        except Exception as e:
            self.discard_until_fin_deadline = None
            logger.warning(f"Soniox: could not finalize the discarded turn: {e}")

    def is_discarded_turn_leftover(self) -> bool:
        """True while tokens are the discarded turn's flushed words, i.e. before its <fin> arrives."""
        if self.discard_until_fin_deadline is None:
            return False
        if time.time() < self.discard_until_fin_deadline:
            return True
        logger.warning("Soniox: no <fin> after finalizing the discarded turn; accepting tokens again")
        self.discard_until_fin_deadline = None
        return False

    async def _force_finalize_utterance(self):
        """Force-finalize a stuck utterance when Soniox never sends the endpoint token."""
        transcript_to_send = self.final_transcript.strip()

        if not transcript_to_send and self.current_turn_interim_details:
            transcript_to_send = self.current_turn_interim_details[-1]["transcript"]
            logger.info(f"Soniox force-finalize: using last interim as fallback: {transcript_to_send}")

        if not transcript_to_send:
            logger.warning("Soniox force-finalize: no transcript available, resetting turn state")
            self._reset_turn_state()
            return

        self.meta_info["user_stop_offset_ms"] = self.user_stop_offset_ms
        # The last word received can't tell whether the caller stopped, so it is only the estimate.
        speech_end_stamp = self.stamp_caller_speech_end(
            self._turn_first_speech_epoch_ms, estimated_end_wall=self.turn_speech_end_wall()
        )
        try:
            self._build_finalized_turn_latency(transcript_to_send, speech_end_stamp)
        except Exception as e:
            logger.error(f"Soniox force-finalize: error building turn latencies: {e}")

        if self._last_detected_language:
            self.meta_info["transcriber_detected_language"] = self._last_detected_language

        data = {"type": "transcript", "content": transcript_to_send, "force_finalized": True}
        logger.info(f"Soniox force-finalized transcript after timeout: {transcript_to_send}")
        await self.push_to_transcriber_queue(create_ws_data_packet(data, self.meta_info))
        self._reset_turn_state()

    async def monitor_utterance_timeout(self):
        """Monitor for utterances stuck mid-turn — force-finalize if Soniox never sends endpoint."""
        try:
            while True:
                await asyncio.sleep(1.0)
                if (
                    self.last_interim_time
                    and not self.is_transcript_sent_for_processing
                    and (self.final_transcript.strip() or self.current_turn_interim_details)
                ):
                    now = time.time()
                    elapsed = now - self.last_interim_time
                    if self.should_force_finalize(elapsed, self.interim_timeout, now):
                        logger.warning(
                            f"Soniox utterance timeout: no endpoint for {elapsed:.1f}s, "
                            f"force-finalizing turn {self.current_turn_id}"
                        )
                        await self._force_finalize_utterance()
        except asyncio.CancelledError:
            logger.info("Soniox utterance timeout monitor cancelled")
            raise
        except Exception as e:
            logger.error(f"Soniox utterance timeout monitor error: {e}")
            raise

    async def push_to_transcriber_queue(self, data_packet):
        await self.transcriber_output_queue.put(data_packet)

    async def toggle_connection(self):
        self.connection_on = False
        if self.utterance_timeout_task is not None:
            self.utterance_timeout_task.cancel()
            self.utterance_timeout_task = None
        if self.sender_task is not None:
            self.sender_task.cancel()
        if self.websocket_connection is not None:
            try:
                await self.websocket_connection.close()
                logger.info("Soniox websocket connection closed")
            except Exception as e:
                logger.error(f"Error closing Soniox websocket: {e}")
            finally:
                self.websocket_connection = None
                self.connection_authenticated = False

    async def cleanup(self):
        """Cancel tasks and close the websocket; clear accumulated per-call data."""
        logger.info("Cleaning up Soniox transcriber resources")
        self.connection_on = False
        for task_name, task in [
            ("sender_task", getattr(self, "sender_task", None)),
            ("transcription_task", getattr(self, "transcription_task", None)),
            ("utterance_timeout_task", getattr(self, "utterance_timeout_task", None)),
        ]:
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    logger.info(f"Soniox {task_name} cancelled")
                except Exception as e:
                    logger.warning(f"Error cancelling Soniox {task_name}: {e}")

        if self.websocket_connection is not None:
            try:
                await self.websocket_connection.close()
            except Exception as e:
                logger.error(f"Error closing Soniox websocket: {e}")
            finally:
                self.websocket_connection = None
                self.connection_authenticated = False

        self.reset_audio_frame_state()
        self.current_turn_interim_details = []

    async def run(self):
        try:
            self.transcription_task = asyncio.create_task(self.transcribe())
        except Exception as e:
            logger.error(f"Error starting Soniox transcriber: {e}")

    async def transcribe(self):
        soniox_ws = None
        try:
            start_time = timestamp_ms()
            while True:
                # Audio positions restart at 0 on each connection; reset local frame bookkeeping with them.
                self.reset_audio_frame_state()
                self.reset_billed_audio()
                # A discard armed on a connection that closed before its <fin> means nothing on this one; left set, it would
                # drop the caller's first words after a quick switch back.
                self.discard_until_fin_deadline = None
                try:
                    soniox_ws = await self.soniox_connect()
                except (ValueError, ConnectionError) as e:
                    logger.error(f"Failed to establish Soniox connection: {e}")
                    self.connection_error = str(e)
                    await self.toggle_connection()
                    return

                if not self.connection_time:
                    self.connection_time = round(timestamp_ms() - start_time)

                self.sender_task = asyncio.create_task(self.sender_stream(soniox_ws))
                self.utterance_timeout_task = asyncio.create_task(self.monitor_utterance_timeout())

                try:
                    async for message in self.receiver(soniox_ws):
                        if self.connection_on:
                            await self.push_to_transcriber_queue(message)
                        else:
                            break
                except ConnectionClosedError as e:
                    logger.error(f"Soniox websocket closed during streaming: {e}")
                    self.connection_error = str(e)
                except Exception as e:
                    logger.error(f"Error during Soniox streaming: {e}")
                    self.connection_error = str(e)
                    raise

                if not self._next_endpoint_after_rejection():
                    break
                await self._drop_stream(soniox_ws)
                soniox_ws = None
                # The caller hung up during the move.
                if not self.connection_on:
                    break

        except (ValueError, ConnectionError) as e:
            logger.error(f"Connection error in Soniox transcribe: {e}")
            self.connection_error = str(e)
            await self.toggle_connection()
        except Exception as e:
            logger.error(f"Unexpected error in Soniox transcribe: {e}")
            self.connection_error = str(e)
            await self.toggle_connection()
        finally:
            if soniox_ws is not None:
                try:
                    await soniox_ws.close()
                except Exception as e:
                    logger.error(f"Error closing Soniox websocket in finally: {e}")
                finally:
                    self.websocket_connection = None
                    self.connection_authenticated = False

            for task in (self.sender_task, self.utterance_timeout_task):
                if task is not None:
                    task.cancel()

            await self.push_to_transcriber_queue(
                create_ws_data_packet("transcriber_connection_closed", self.closing_meta())
            )
