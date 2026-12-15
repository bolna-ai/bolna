import asyncio
import traceback
import os
import json
import aiohttp
import time
from audioop import ulaw2lin
from urllib.parse import urlencode
from dotenv import load_dotenv
import websockets
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosedError, InvalidHandshake

from .base_transcriber import BaseTranscriber
from bolna.enums import TelephonyProvider
from bolna.constants import (
    ASSEMBLYAI_MAX_AGENT_CONTEXT_CHARACTERS,
    ASSEMBLYAI_MAX_KEYTERMS,
    ASSEMBLYAI_MAX_PROMPT_CHARACTERS,
    ASSEMBLYAI_SUPPORTED_LANGUAGES,
)
from bolna.helpers.asr_keywords import keyword_terms
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.ssl_context import get_ssl_context
from bolna.helpers.utils import create_ws_data_packet, timestamp_ms

logger = configure_logger(__name__)
load_dotenv()

# Catalog rows predating `speech_model`, mapped to the model the API defaults to.
LEGACY_SPEECH_MODEL_ALIASES = {
    "universal": "universal-streaming-english",
    "universal-streaming": "universal-streaming-english",
}

# These take `format_turns` and a fixed language set; universal-3-x takes `language_codes` and `prompt`.
LEGACY_STREAMING_MODELS = frozenset({"universal-streaming-english", "universal-streaming-multilingual"})

# Only the universal-3 models take these; the legacy models reject `mode` and ignore the rest.
UNIVERSAL_3_ONLY_SESSION_PARAMS = frozenset({"mode", "interruption_delay", "voice_focus", "voice_focus_threshold"})


class AssemblyAITranscriber(BaseTranscriber):
    # No voice activity event: onset shows up as the first partial transcript.
    speech_onset_lag_s = 1.0

    def __init__(
        self,
        telephony_provider,
        input_queue=None,
        model="universal-streaming",
        stream=True,
        language="en",
        sampling_rate="16000",
        encoding="pcm_s16le",
        output_queue=None,
        format_turns=True,
        keywords=None,
        context=None,
        assemblyai_config=None,
        **kwargs,
    ):
        super().__init__(input_queue)
        self.language = language
        self.stream = stream
        self.provider = telephony_provider
        self.heartbeat_task = None
        self.sender_task = None
        self.model = model
        self.speech_model = LEGACY_SPEECH_MODEL_ALIASES.get(model, model)
        self.is_legacy_streaming_model = self.speech_model in LEGACY_STREAMING_MODELS
        self.is_universal_3_model = (self.speech_model or "").startswith("universal-3")
        self.hinglish_mode = kwargs.get("hinglish_mode")
        self.sampling_rate = int(sampling_rate)
        self.encoding = encoding
        self.format_turns = format_turns
        self.keyterms = keyword_terms(keywords)[:ASSEMBLYAI_MAX_KEYTERMS]
        self.context = (context or "").strip()[:ASSEMBLYAI_MAX_PROMPT_CHARACTERS]
        self.session_params = self._session_params(assemblyai_config or {})
        self.session_prompting = self._session_prompting()
        # The agent reply the open session last received.
        self.session_agent_context = ""
        self.session_prompted = False

        self.api_key = kwargs.get("transcriber_key", os.getenv("ASSEMBLY_API_KEY"))
        self.assemblyai_host = "streaming.assemblyai.com"
        self.transcriber_output_queue = output_queue
        self.transcription_task = None

        # Audio and transcription tracking
        self.audio_cursor = 0.0
        self.transcription_cursor = 0.0
        self.interruption_signalled = False

        if not self.stream:
            # For non-streaming HTTP API
            self.api_url = f"https://api.assemblyai.com/v2/transcript"
            self.session = aiohttp.ClientSession()

        self.audio_submitted = False
        self.audio_submission_time = None
        self.num_frames = 0
        self.connection_start_time = None
        self.audio_frame_duration = 0.0
        self.audio_frame_timestamps = []  # List of (frame_start, frame_end, send_timestamp)
        self.connected_via_dashboard = kwargs.get("enforce_streaming", True)

        # Message states for turn management
        self.session_id = None
        self.current_transcript = ""
        self.websocket_connection = None
        self.connection_authenticated = False
        self.current_turn_start_time = None
        self.current_turn_id = None
        self.turn_counter = 0
        self.current_turn_interim_details = []
        self.connection_error = None
        self._turn_start_epoch_ms = None

    def _session_params(self, assemblyai_config):
        """`assemblyai_config` is validated on agent save; its fields are query params under the same names."""
        params = {}
        for name, value in assemblyai_config.items():
            if value is None:
                continue
            if not self.is_universal_3_model and name in UNIVERSAL_3_ONLY_SESSION_PARAMS:
                logger.warning(f"AssemblyAI {self.speech_model} does not support {name}, not sending it")
                continue
            params[name] = value
        return params

    def _session_prompting(self):
        prompting = {}
        if self.keyterms:
            prompting["keyterms_prompt"] = self.keyterms
        # Universal-3 only; the legacy models reject the session outright when `prompt` is set.
        if self.context and self.is_universal_3_model:
            prompting["prompt"] = self.context
        return prompting

    def _agent_context(self):
        """The agent's latest spoken reply, as context for the caller's next turn."""
        # Universal-3 only; the legacy models reject it.
        if not self.is_universal_3_model or self.agent_context_source is None:
            return ""
        # The question that shapes the caller's answer is usually at the end of the reply.
        return (self.agent_context_source() or "").strip()[-ASSEMBLYAI_MAX_AGENT_CONTEXT_CHARACTERS:]

    async def _send_pending_configuration(self, ws: ClientConnection):
        """Send the session its prompting once and the agent's latest reply whenever it changes."""
        configuration = {} if self.session_prompted else dict(self.session_prompting)
        # Follows history, so a barge-in trim or a cleared history reaches AssemblyAI too.
        agent_context = self._agent_context()
        if agent_context != self.session_agent_context:
            configuration["agent_context"] = agent_context
        if configuration:
            await ws.send(json.dumps({"type": "UpdateConfiguration", **configuration}))
            logger.info(f"Sent AssemblyAI UpdateConfiguration with {sorted(configuration)}")
        self.session_prompted = True
        self.session_agent_context = agent_context

    def get_assemblyai_ws_url(self):
        """Get the AssemblyAI WebSocket URL with appropriate parameters"""
        connection_params = {"sample_rate": self.sampling_rate, "speech_model": self.speech_model}
        if self.is_legacy_streaming_model:
            connection_params["format_turns"] = self.format_turns

        if self.provider in TelephonyProvider.telephony_values():
            self.encoding = "mulaw" if self.provider in TelephonyProvider.mulaw_values() else "linear16"
            self.sampling_rate = 8000
            self.audio_frame_duration = 0.2
            connection_params["sample_rate"] = self.sampling_rate

        elif self.provider == "web_based_call":
            self.encoding = "linear16"
            self.sampling_rate = 16000
            self.audio_frame_duration = 0.256
            connection_params["sample_rate"] = self.sampling_rate

        elif not self.connected_via_dashboard:
            self.encoding = "linear16"
            connection_params["sample_rate"] = 16000

        if self.provider == "playground":
            self.sampling_rate = 8000
            self.audio_frame_duration = 0.0

        base_language = (self.language or "en").split("-")[0]
        if self.is_legacy_streaming_model:
            if self.speech_model == "universal-streaming-english" and base_language != "en":
                logger.warning(f"AssemblyAI {self.speech_model} only supports English, got {self.language}")
        elif base_language in ASSEMBLYAI_SUPPORTED_LANGUAGES:
            hinglish = self.hinglish_mode and base_language == "hi" and self.speech_model == "universal-3-6-pro"
            connection_params["language_codes"] = json.dumps(["hi", "en"] if hinglish else [base_language])
        else:
            logger.warning(f"AssemblyAI {self.speech_model} has no language code for {self.language}, auto-detecting")

        connection_params.update(self.session_params)

        websocket_url = f"wss://{self.assemblyai_host}/v3/ws?{urlencode(connection_params)}"
        return websocket_url

    async def send_heartbeat(self, ws: ClientConnection):
        """Send periodic keepalive messages"""
        try:
            while True:
                try:
                    await ws.ping()
                except ConnectionClosedError as e:
                    logger.info(f"Connection closed while sending ping: {e}")
                    break
                except Exception as e:
                    logger.error(f"Error sending ping: {e}")
                    break

                await asyncio.sleep(5)

        except asyncio.CancelledError:
            logger.info("Heartbeat task cancelled")
            raise
        except Exception as e:
            logger.error(f"Error in send_heartbeat: {e}")
            raise

    async def toggle_connection(self):
        """Close the connection and cleanup tasks"""
        self.connection_on = False

        if self.heartbeat_task is not None:
            self.heartbeat_task.cancel()
        if self.sender_task is not None:
            self.sender_task.cancel()

        if self.websocket_connection is not None:
            try:
                termination_msg = {"type": "Terminate"}
                await self.websocket_connection.send(json.dumps(termination_msg))
                await self.websocket_connection.close()
                logger.info("AssemblyAI WebSocket connection closed successfully")
            except Exception as e:
                logger.error(f"Error closing websocket connection: {e}")
            finally:
                self.websocket_connection = None
                self.connection_authenticated = False

    async def cleanup(self):
        """Clean up all resources including HTTP session and websocket."""
        logger.info("Cleaning up AssemblyAI transcriber resources")

        # Close HTTP session (for non-streaming mode)
        if hasattr(self, "session") and self.session and not self.session.closed:
            try:
                await self.session.close()
                logger.info("AssemblyAI HTTP session closed")
            except Exception as e:
                logger.error(f"Error closing AssemblyAI HTTP session: {e}")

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
                    logger.info(f"AssemblyAI {task_name} cancelled")
                except Exception as e:
                    logger.warning(f"Error cancelling AssemblyAI {task_name}: {e}")

        # Close websocket
        if self.websocket_connection is not None:
            try:
                await self.websocket_connection.close()
                logger.info("AssemblyAI websocket connection closed")
            except Exception as e:
                logger.error(f"Error closing AssemblyAI websocket: {e}")
            finally:
                self.websocket_connection = None
                self.connection_authenticated = False

    async def _get_http_transcription(self, audio_data):
        """Handle non-streaming HTTP transcription"""
        if self.session is None or self.session.closed:
            self.session = aiohttp.ClientSession()

        headers = {
            "Authorization": self.api_key,
        }

        self.current_request_id = self.generate_request_id()
        self.meta_info["request_id"] = self.current_request_id
        start_time = time.time()

        upload_url = "https://api.assemblyai.com/v2/upload"
        async with self.session.post(upload_url, data=audio_data, headers=headers) as response:
            if response.status != 200:
                raise Exception(f"Failed to upload audio: {response.status}")
            upload_response = await response.json()
            audio_url = upload_response["upload_url"]

        transcript_request = {"audio_url": audio_url, "language_code": self.language if self.language != "en" else None}

        headers["Content-Type"] = "application/json"
        async with self.session.post(self.api_url, json=transcript_request, headers=headers) as response:
            if response.status != 200:
                raise Exception(f"Failed to submit transcription: {response.status}")
            transcript_response = await response.json()
            transcript_id = transcript_response["id"]

        while True:
            async with self.session.get(f"{self.api_url}/{transcript_id}", headers=headers) as response:
                result = await response.json()
                if result["status"] == "completed":
                    transcript = result["text"] or ""
                    self.meta_info["start_time"] = start_time
                    self.meta_info["transcriber_latency"] = time.time() - start_time
                    self.meta_info["transcriber_duration"] = result.get("audio_duration", 0)
                    return create_ws_data_packet(transcript, self.meta_info)
                elif result["status"] == "error":
                    raise Exception(f"Transcription failed: {result.get('error')}")
                await asyncio.sleep(1)

    async def _check_and_process_end_of_stream(self, ws_data_packet, ws):
        """Check for end of stream signal"""
        if "eos" in ws_data_packet["meta_info"] and ws_data_packet["meta_info"]["eos"] is True:
            termination_msg = {"type": "Terminate"}
            await ws.send(json.dumps(termination_msg))
            return True
        return False

    def get_meta_info(self):
        return self.meta_info

    def _find_audio_send_timestamp(self, audio_position):
        """
        Find when the audio frame containing this position was sent to AssemblyAI.

        This directly matches the audio position to the frame that contains it,
        providing accurate latency measurement from when that specific audio was sent.

        Args:
            audio_position: Position in seconds within the audio stream

        Returns:
            Timestamp when the frame containing this position was sent, or None if not found
        """
        if not self.audio_frame_timestamps:
            return None

        for frame_start, frame_end, send_timestamp in self.audio_frame_timestamps:
            if frame_start <= audio_position <= frame_end:
                return send_timestamp

        return None

    async def sender(self, ws=None):
        """Sender for non-streaming mode"""
        try:
            while True:
                ws_data_packet = await self.input_queue.get()

                if not self.audio_submitted:
                    self.audio_submitted = True
                    self.audio_submission_time = time.time()

                end_of_stream = await self._check_and_process_end_of_stream(ws_data_packet, ws)
                if end_of_stream:
                    break

                if ws_data_packet is not None:
                    self.meta_info = ws_data_packet.get("meta_info", {})
                    start_time = time.perf_counter()
                    transcription = await self._get_http_transcription(ws_data_packet.get("data"))
                    transcription["meta_info"]["include_latency"] = True
                    # HTTP path: first result and total duration are the same
                    elapsed = time.perf_counter() - start_time
                    transcription["meta_info"]["transcriber_first_result_latency"] = elapsed
                    transcription["meta_info"]["transcriber_total_stream_duration"] = elapsed
                    transcription["meta_info"]["transcriber_latency"] = elapsed
                    transcription["meta_info"]["audio_duration"] = transcription["meta_info"]["transcriber_duration"]
                    transcription["meta_info"]["last_vocal_frame_timestamp"] = time.time()
                    yield transcription

            if self.transcription_task is not None:
                self.transcription_task.cancel()

        except asyncio.CancelledError:
            logger.info("Cancelled sender task")
            return

    async def sender_stream(self, ws: ClientConnection):
        """Send audio data to AssemblyAI WebSocket"""
        try:
            while True:
                ws_data_packet = await self.input_queue.get()

                if not self.audio_submitted:
                    if ws_data_packet is not None:
                        self.meta_info = ws_data_packet.get("meta_info", {}) or {}
                        self.audio_submitted = True
                        self.audio_submission_time = time.time()
                        self.current_request_id = self.generate_request_id()
                        self.meta_info["request_id"] = self.current_request_id
                        try:
                            if not self.current_turn_start_time:
                                self.current_turn_start_time = time.perf_counter()
                                self._turn_start_epoch_ms = timestamp_ms()
                                meta = self.meta_info or {}
                                self.current_turn_id = meta.get("turn_id") or meta.get("request_id")
                        except Exception:
                            pass

                end_of_stream = await self._check_and_process_end_of_stream(ws_data_packet, ws)
                if end_of_stream:
                    break

                frame_start = self.num_frames * self.audio_frame_duration
                frame_end = (self.num_frames + 1) * self.audio_frame_duration
                send_timestamp = timestamp_ms()
                self.audio_frame_timestamps.append((frame_start, frame_end, send_timestamp))

                self.num_frames += 1
                self.audio_cursor = self.num_frames * self.audio_frame_duration

                audio_data = ws_data_packet.get("data")
                if isinstance(audio_data, bytes):
                    try:
                        if self.encoding == "mulaw":
                            audio_data = ulaw2lin(audio_data, 2)

                        # Ahead of the audio, so the reply is in context before the caller answers it.
                        await self._send_pending_configuration(ws)
                        await ws.send(audio_data)
                        self.count_audio_sent(len(audio_data), self.sampling_rate)
                        self.observe_caller_frame(ws_data_packet, self.encoding == "mulaw", time.time())
                    except ConnectionClosedError as e:
                        logger.error(f"Connection closed while sending data: {e}")
                        break
                    except Exception as e:
                        logger.error(f"Error sending data to websocket: {e}")
                        break
                else:
                    logger.warning(f"Expected bytes for audio data, got: {type(audio_data)}")

        except asyncio.CancelledError:
            logger.info("Sender stream task cancelled")
            raise
        except Exception as e:
            logger.error(f"Error in sender_stream: {e}")
            raise

    async def receiver(self, ws: ClientConnection):
        """Receive and process messages from AssemblyAI WebSocket"""
        async for msg in ws:
            try:
                msg = json.loads(msg)

                if self.connection_start_time is None:
                    self.connection_start_time = time.time() - (self.num_frames * self.audio_frame_duration)

                message_type = msg.get("type")

                if message_type == "Begin":
                    # Not forwarded downstream: `Begin` can arrive before meta_info exists.
                    self.session_id = msg.get("id")
                    logger.info(f"AssemblyAI session began: {self.session_id}, expires at {msg.get('expires_at')}")

                elif message_type == "Turn":
                    transcript = msg.get("transcript", "").strip()
                    # `turn_is_formatted` is true on partials too, so this is the only finality signal.
                    end_of_turn = msg.get("end_of_turn", False)

                    if transcript:
                        latency_ms = None
                        words = msg.get("words", [])

                        if words:
                            last_word = words[-1]
                            audio_position_end_ms = last_word.get("end", 0)
                            audio_position_end = audio_position_end_ms / 1000.0

                            audio_sent_at = self._find_audio_send_timestamp(audio_position_end)
                            if audio_sent_at:
                                result_received_at = timestamp_ms()
                                latency_ms = round(result_received_at - audio_sent_at, 5)

                        if end_of_turn:
                            logger.info(f"Received final transcript: {transcript}")

                            if self.current_turn_start_time is None:
                                self.current_turn_start_time = time.perf_counter()
                                self._turn_start_epoch_ms = timestamp_ms()
                                self.turn_counter += 1
                                self.current_turn_id = self.turn_counter
                                self.current_turn_interim_details = []
                                if "transcriber_first_result_latency" in (self.meta_info or {}):
                                    del self.meta_info["transcriber_first_result_latency"]

                            interim_detail = {
                                "transcript": transcript,
                                "latency_ms": latency_ms,
                                "is_final": True,
                                "received_at": time.time(),
                            }
                            self.current_turn_interim_details.append(interim_detail)

                            data = {"type": "transcript", "content": transcript}
                            try:
                                speech_end_stamp = self.stamp_caller_speech_end(self._turn_start_epoch_ms)
                                if self.current_turn_start_time is not None:
                                    total_stream_duration = time.perf_counter() - self.current_turn_start_time
                                    self.meta_info["transcriber_total_stream_duration"] = total_stream_duration
                                    self.meta_info["transcriber_latency"] = total_stream_duration

                                    first_interim_to_final_ms, last_interim_to_final_ms = (
                                        self.calculate_interim_to_final_latencies(self.current_turn_interim_details)
                                    )

                                    turn_info = {
                                        "turn_id": self.current_turn_id,
                                        "sequence_id": self.current_turn_id,
                                        "first_result_latency_ms": round(
                                            ((self.meta_info or {}).get("transcriber_first_result_latency", 0)) * 1000
                                        ),
                                        "total_stream_duration_ms": round(total_stream_duration * 1000),
                                        "interim_details": self.current_turn_interim_details,
                                        "first_interim_to_final_ms": first_interim_to_final_ms,
                                        "last_interim_to_final_ms": last_interim_to_final_ms,
                                        "asr_start_epoch_ms": self._turn_start_epoch_ms,
                                        "asr_finalized_epoch_ms": timestamp_ms(),
                                        "final_transcript": transcript,
                                        **speech_end_stamp,
                                    }
                                    self.turn_latencies.append(turn_info)

                                    self.current_turn_start_time = None
                                    self._turn_start_epoch_ms = None
                                    self.current_turn_id = None
                                    self.current_turn_interim_details = []
                            except Exception as e:
                                logger.error(f"Error tracking turn latencies: {e}")
                            yield create_ws_data_packet(data, self.meta_info)
                        else:
                            logger.debug(f"Received interim transcript: {transcript}")

                            if self.current_turn_start_time is None:
                                self.current_turn_start_time = time.perf_counter()
                                self._turn_start_epoch_ms = timestamp_ms()
                                self.turn_counter += 1
                                self.current_turn_id = self.turn_counter
                                self.current_turn_interim_details = []
                                if "transcriber_first_result_latency" in (self.meta_info or {}):
                                    del self.meta_info["transcriber_first_result_latency"]

                            interim_detail = {
                                "transcript": transcript,
                                "latency_ms": latency_ms,
                                "is_final": False,
                                "received_at": time.time(),
                            }
                            self.current_turn_interim_details.append(interim_detail)

                            data = {"type": "interim_transcript_received", "content": transcript}
                            try:
                                if (
                                    self.current_turn_start_time is not None
                                    and "transcriber_first_result_latency" not in (self.meta_info or {})
                                ):
                                    first_result_latency = time.perf_counter() - self.current_turn_start_time
                                    if self.meta_info is None:
                                        self.meta_info = {}
                                    self.meta_info["transcriber_first_result_latency"] = first_result_latency
                                    self.meta_info["transcriber_latency"] = first_result_latency
                            except Exception:
                                pass
                            yield create_ws_data_packet(data, self.meta_info)

                elif message_type == "Termination":
                    logger.info("AssemblyAI session terminated")
                    audio_duration = msg.get("audio_duration_seconds", 0)
                    session_duration = msg.get("session_duration_seconds", 0)
                    logger.info(f"Audio duration: {audio_duration}s, Session duration: {session_duration}s")
                    # transcribe() emits the single closing packet; a second one here was billed twice.
                    self.provider_audio_duration_s = msg.get("audio_duration_seconds")
                    return

                elif message_type == "Error":
                    # AssemblyAI ends the session after an error; its close carries the reason, as a dropped connection does.
                    self.connection_error = msg.get("error", "Unknown error")
                    logger.error(f"AssemblyAI error: {self.connection_error}")
                    return

                else:
                    logger.debug(f"Received unknown message type: {message_type}")

            except Exception as e:
                logger.error(f"Error processing message: {e}")
                traceback.print_exc()

    async def push_to_transcriber_queue(self, data_packet):
        """Push data to the output queue"""
        if self.transcriber_output_queue is not None:
            await self.transcriber_output_queue.put(data_packet)

    async def assemblyai_connect(self):
        """Establish WebSocket connection to AssemblyAI"""
        try:
            websocket_url = self.get_assemblyai_ws_url()
            logger.info(f"Attempting to connect to AssemblyAI websocket: {websocket_url}")

            headers = {"Authorization": self.api_key}
            # Text config goes ahead of the first audio rather than in the URL: non-Latin text
            # percent-encodes past the gateway's URL limit well before AssemblyAI's own caps.
            self.session_prompted = False
            self.session_agent_context = ""

            assemblyai_ws = await asyncio.wait_for(
                websockets.connect(websocket_url, additional_headers=headers, ssl=get_ssl_context(websocket_url)),
                timeout=10.0,
            )

            self.websocket_connection = assemblyai_ws
            self.connection_authenticated = True
            logger.info("Successfully connected to AssemblyAI websocket")

            return assemblyai_ws

        except asyncio.TimeoutError:
            logger.error("Timeout while connecting to AssemblyAI websocket")
            raise ConnectionError("Timeout while connecting to AssemblyAI websocket")
        except InvalidHandshake as e:
            logger.error(f"Invalid handshake during AssemblyAI websocket connection: {e}")
            raise ConnectionError(f"Invalid handshake during AssemblyAI websocket connection: {e}")
        except ConnectionClosedError as e:
            logger.error(f"AssemblyAI websocket connection closed unexpectedly: {e}")
            raise ConnectionError(f"AssemblyAI websocket connection closed unexpectedly: {e}")
        except Exception as e:
            logger.error(f"Unexpected error connecting to AssemblyAI websocket: {e}")
            raise ConnectionError(f"Unexpected error connecting to AssemblyAI websocket: {e}")

    async def run(self):
        """Start the transcription task"""
        try:
            self.transcription_task = asyncio.create_task(self.transcribe())
        except Exception as e:
            logger.error(f"Error starting transcription task: {e}")

    async def transcribe(self):
        """Main transcription method"""
        assemblyai_ws = None
        self.reset_billed_audio()
        try:
            start_time = time.perf_counter()

            try:
                assemblyai_ws = await self.assemblyai_connect()
            except (ValueError, ConnectionError) as e:
                logger.error(f"Failed to establish AssemblyAI connection: {e}")
                self.connection_error = str(e)
                await self.toggle_connection()
                return

            if not self.connection_time:
                self.connection_time = round((time.perf_counter() - start_time) * 1000)

            if self.stream:
                self.sender_task = asyncio.create_task(self.sender_stream(assemblyai_ws))
                self.heartbeat_task = asyncio.create_task(self.send_heartbeat(assemblyai_ws))

                try:
                    async for message in self.receiver(assemblyai_ws):
                        if self.connection_on:
                            await self.push_to_transcriber_queue(message)
                        else:
                            logger.info("Closing the AssemblyAI connection")
                            termination_msg = {"type": "Terminate"}
                            await assemblyai_ws.send(json.dumps(termination_msg))
                            break
                except ConnectionClosedError as e:
                    logger.error(f"AssemblyAI websocket connection closed during streaming: {e}")
                    self.connection_error = str(e)
                except Exception as e:
                    logger.error(f"Error during streaming: {e}")
                    self.connection_error = str(e)
                    raise
            else:
                async for message in self.sender():
                    await self.push_to_transcriber_queue(message)

        except (ValueError, ConnectionError) as e:
            logger.error(f"Connection error in transcribe: {e}")
            self.connection_error = str(e)
            await self.toggle_connection()
        except Exception as e:
            logger.error(f"Unexpected error in transcribe: {e}")
            self.connection_error = str(e)
            await self.toggle_connection()
        finally:
            if assemblyai_ws is not None:
                try:
                    await assemblyai_ws.close()
                    logger.info("AssemblyAI websocket closed in finally block")
                except Exception as e:
                    logger.error(f"Error closing websocket in finally block: {e}")
                finally:
                    self.websocket_connection = None
                    self.connection_authenticated = False

            if hasattr(self, "sender_task") and self.sender_task is not None:
                self.sender_task.cancel()
            if hasattr(self, "heartbeat_task") and self.heartbeat_task is not None:
                self.heartbeat_task.cancel()

            await self.push_to_transcriber_queue(
                create_ws_data_packet("transcriber_connection_closed", self.closing_meta())
            )
