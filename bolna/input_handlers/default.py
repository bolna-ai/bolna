import asyncio
import base64
import time
import uuid
from typing import Optional
from starlette.status import WS_1009_MESSAGE_TOO_BIG
from starlette.websockets import WebSocketDisconnect

from dotenv import load_dotenv
from bolna.constants import IS_USER_ONLINE_MESSAGE
from bolna.enums import AudioPlaybackReason
from bolna.helpers.limits import limit, log_limit_exceeded
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import create_ws_data_packet

logger = configure_logger(__name__)
load_dotenv()

# A web caller's audio is 16 kHz 16-bit mono: this many bytes a second when it arrives in real time.
WEB_CALL_AUDIO_BYTES_PER_SECOND = 32_000
# A client decides how much audio it sends and how fast. A frame past this, or audio arriving faster than the rate
# once the burst allowance is spent, is dropped before the recording and the transcriber.
MAX_INPUT_AUDIO_FRAME_BYTES = 5 * WEB_CALL_AUDIO_BYTES_PER_SECOND
MAX_INPUT_AUDIO_BYTES_PER_SECOND = 4 * WEB_CALL_AUDIO_BYTES_PER_SECOND
INPUT_AUDIO_BURST_BYTES = 10 * WEB_CALL_AUDIO_BYTES_PER_SECOND
# A client decides how long a typed message is. One past this is refused before it reaches the model.
MAX_CHAT_MESSAGE_CHARS = 256_000
LOGGED_TEXT_CHARS = 200


def _base64_length(size):
    """How many characters base64 spends on this many bytes."""
    return (size + 2) // 3 * 4


class DefaultInputHandler:
    def __init__(
        self,
        queues=None,
        websocket=None,
        input_types=None,
        mark_event_meta_data=None,
        queue=None,
        turn_based_conversation=False,
        conversation_recording=None,
        is_welcome_message_played=False,
        observable_variables=None,
    ):
        self.queues = queues
        self.websocket = websocket
        self.input_types = input_types
        self.websocket_listen_task = None
        self.running = True
        self.input_stream_ended = False
        # set here because these handlers mint a stream id on demand; telephony clears it
        self.stream_sid_ready = asyncio.Event()
        self.stream_sid_ready.set()
        self.turn_based_conversation = turn_based_conversation
        self.queue = queue
        self.conversation_recording = conversation_recording
        self.is_welcome_message_played = is_welcome_message_played
        self.welcome_message_played_ts = None
        # This variable stores the response which has been heard by the user
        self.response_heard_by_user = ""
        self.response_heard_by_turn = {}
        self.last_heard_turn_id = None
        self.response_heard_by_response = {}
        self.last_heard_response_uid = None
        self._is_audio_being_played_to_user = False
        self.observable_variables = observable_variables
        self.mark_event_meta_data = mark_event_meta_data
        self.audio_chunks_received = 0
        self.update_start_ts = time.time()
        self.io_provider = "default"
        self.is_dtmf_active = False
        self.dtmf_digits = ""
        self.plivo_latency_samples = []
        self.calculated_plivo_latency = 0.25
        self.max_latency_samples = 10
        # Tracks the sequence_id and wall-clock time of the most recently fully-played
        # agent audio chunk (is_final_chunk mark ACK). Read by task_manager to populate
        # agent_end_ms in user_bot_latencies.
        self.last_final_chunk_sequence_id: Optional[int] = None
        self.last_final_chunk_played_ts: Optional[float] = None
        self._audio_allowance = limit("INPUT_AUDIO_BURST_BYTES", INPUT_AUDIO_BURST_BYTES)
        self._audio_allowance_ts = time.monotonic()
        self._audio_dropped = False
        self._socket_closed = False

    def _end_input_stream(self, io, **meta_info):
        """Mark the caller's audio as over, tell the transcriber to close and wake mark waiters."""
        self.input_stream_ended = True
        self.queues["transcriber"].put_nowait(
            create_ws_data_packet(data=None, meta_info={"io": io, "eos": True, **meta_info})
        )
        # No mark will be acknowledged on a closed stream, so playout waits must re-check now.
        if self.mark_event_meta_data is not None:
            self.mark_event_meta_data.mark_changed.set()

    def _drop_audio(self, name, allowed, size):
        """Record a dropped frame of caller audio, logging the first of a call."""
        if not self._audio_dropped:
            log_limit_exceeded(name, allowed, size)
            self._audio_dropped = True

    def _admit_audio(self, data):
        """Whether a frame of caller audio may go on: within the frame cap and the per-second budget."""
        max_frame_bytes = limit("MAX_INPUT_AUDIO_FRAME_BYTES", MAX_INPUT_AUDIO_FRAME_BYTES)
        bytes_per_second = limit("MAX_INPUT_AUDIO_BYTES_PER_SECOND", MAX_INPUT_AUDIO_BYTES_PER_SECOND)
        burst_bytes = limit("INPUT_AUDIO_BURST_BYTES", INPUT_AUDIO_BURST_BYTES)
        now = time.monotonic()
        refill = (now - self._audio_allowance_ts) * bytes_per_second
        self._audio_allowance = min(burst_bytes, self._audio_allowance + refill)
        self._audio_allowance_ts = now
        if len(data) > max_frame_bytes:
            self._drop_audio("MAX_INPUT_AUDIO_FRAME_BYTES", max_frame_bytes, len(data))
            return False
        if len(data) > self._audio_allowance:
            self._drop_audio("MAX_INPUT_AUDIO_BYTES_PER_SECOND", bytes_per_second, f"a {len(data)}-byte frame")
            return False
        self._audio_allowance -= len(data)
        return True

    def get_calculated_plivo_latency(self):
        return self.calculated_plivo_latency

    def _calculate_and_update_latency(self, mark_event_meta_data_obj):
        """Calculate latency from playedStream timing: latency = received_ts - sent_ts - duration"""
        sent_ts = mark_event_meta_data_obj.get("sent_ts", 0)
        duration = mark_event_meta_data_obj.get("duration", 0)

        if sent_ts <= 0:
            return

        latency = time.time() - sent_ts - duration

        if latency < 0 or latency > 2.0:
            return

        self.plivo_latency_samples.append(latency)
        if len(self.plivo_latency_samples) > self.max_latency_samples:
            self.plivo_latency_samples.pop(0)

        self.calculated_plivo_latency = sum(self.plivo_latency_samples) / len(self.plivo_latency_samples)

    def get_audio_chunks_received(self):
        audio_chunks_received = self.audio_chunks_received
        self.audio_chunks_received = 0
        return audio_chunks_received

    def update_is_audio_being_played(self, value, reason: AudioPlaybackReason):
        logger.info("Audio playback -> %s (reason=%s)", value, reason)
        if value is True:
            self.update_start_ts = time.time()
        self._is_audio_being_played_to_user = value

    def is_audio_being_played_to_user(self):
        return self._is_audio_being_played_to_user

    def get_response_heard_by_user(self):
        response = self.response_heard_by_user
        self.response_heard_by_user = ""
        return response.strip()

    def reset_response_heard_by_user(self):
        self.response_heard_by_user = ""
        self.response_heard_by_turn = {}
        self.last_heard_turn_id = None
        self.response_heard_by_response = {}
        self.last_heard_response_uid = None

    def get_response_heard_for_turn(self, turn_id=None):
        if turn_id is None:
            turn_id = self.last_heard_turn_id
        if turn_id is None:
            return ""
        return (self.response_heard_by_turn.get(turn_id) or "").strip()

    def get_response_heard_for_response(self, response_uid=None):
        if response_uid is None:
            response_uid = self.last_heard_response_uid
        if response_uid is None:
            return ""
        return (self.response_heard_by_response.get(response_uid) or "").strip()

    async def stop_handler(self):
        self.running = False
        try:
            if not self.queue and not self._socket_closed:
                await self.websocket.close()
        except Exception as e:
            logger.error(f"Error closing WebSocket: {e}")

    def get_stream_sid(self):
        return str(uuid.uuid4())

    def get_current_mark_started_time(self):
        return self.update_start_ts

    def welcome_message_played(self):
        return self.is_welcome_message_played

    def get_mark_event_meta_data_obj(self, packet):
        mark_id = packet["name"]
        return self.mark_event_meta_data.fetch_data(mark_id)

    def process_mark_message(self, packet):
        mark_event_meta_data_obj = self.get_mark_event_meta_data_obj(packet)
        if not mark_event_meta_data_obj:
            logger.info(
                f"No object retrieved from global dict of mark_event_meta_data for received mark event - {packet}"
            )
            return

        message_type = mark_event_meta_data_obj.get("type")
        is_content_audio = message_type not in ["backchanneling"]

        if message_type == "pre_mark_message":
            logger.info(
                "BOLNA_TRACE_ACK applied mark_id=%s type=pre_mark_message seq=%s turn=%s response_uid=%s",
                packet.get("name"),
                mark_event_meta_data_obj.get("sequence_id"),
                mark_event_meta_data_obj.get("turn_id"),
                mark_event_meta_data_obj.get("response_uid"),
            )
            self.update_is_audio_being_played(True, AudioPlaybackReason.PRE_MARK_ACK)
            return

        self.audio_chunks_received += 1
        self._calculate_and_update_latency(mark_event_meta_data_obj)

        # Record ack for mark tracking stats
        sent_ts = mark_event_meta_data_obj.get("sent_ts", 0)
        duration = mark_event_meta_data_obj.get("duration", 0)
        if sent_ts > 0:
            delay = time.time() - sent_ts - duration
            if delay >= 0:
                self.mark_event_meta_data.record_ack(delay, mark_event_meta_data_obj.get("sequence_id"))

        if is_content_audio:
            heard_text = mark_event_meta_data_obj.get("text_synthesized") or ""
            self.response_heard_by_user += heard_text
            self.mark_event_meta_data.record_heard_text(mark_event_meta_data_obj, heard_text)
            turn_id = mark_event_meta_data_obj.get("turn_id")
            if turn_id is not None and heard_text:
                self.last_heard_turn_id = turn_id
                self.response_heard_by_turn[turn_id] = self.response_heard_by_turn.get(turn_id, "") + heard_text
            response_uid = mark_event_meta_data_obj.get("response_uid")
            if response_uid is not None and heard_text:
                self.last_heard_response_uid = response_uid
                self.response_heard_by_response[response_uid] = (
                    self.response_heard_by_response.get(response_uid, "") + heard_text
                )
        logger.info(
            "BOLNA_TRACE_ACK applied mark_id=%s type=%s seq=%s turn=%s response_uid=%s final=%s heard_len=%s last_heard_turn=%s last_heard_response_uid=%s",
            packet.get("name"),
            message_type,
            mark_event_meta_data_obj.get("sequence_id"),
            mark_event_meta_data_obj.get("turn_id"),
            mark_event_meta_data_obj.get("response_uid"),
            mark_event_meta_data_obj.get("is_final_chunk"),
            len(mark_event_meta_data_obj.get("text_synthesized", "") or ""),
            self.last_heard_turn_id,
            self.last_heard_response_uid,
        )

        if mark_event_meta_data_obj.get("is_final_chunk"):
            # Record which sequence finished playing and when — task_manager reads these
            # to populate agent_end_ms in user_bot_latencies (actual playback end, not stream end).
            self.last_final_chunk_sequence_id = mark_event_meta_data_obj.get("sequence_id")
            self.last_final_chunk_played_ts = time.time()

            if message_type != IS_USER_ONLINE_MESSAGE:
                # .get(): task cleanup clears observable_variables while a playout-estimator
                # timer can still be pending — a late mark then lands on an empty dict
                final_chunk_observable = self.observable_variables.get("final_chunk_played_observable")
                if final_chunk_observable is not None:
                    final_chunk_observable.value = not final_chunk_observable.value
            self.update_is_audio_being_played(False, AudioPlaybackReason.FINAL_CHUNK_ACK)

            if message_type == "agent_welcome_message":
                logger.info("Received mark event for agent_welcome_message")
                self.audio_chunks_received = 0
                self.is_welcome_message_played = True
                self.welcome_message_played_ts = time.time() * 1000
                pre_mark_id = self.mark_event_meta_data.welcome_pre_mark_id
                if pre_mark_id and pre_mark_id in self.mark_event_meta_data.mark_event_meta_data:
                    self.mark_event_meta_data.fetch_data(pre_mark_id)
                    logger.info("Cleared stale welcome pre_mark %s (never acked by Plivo)", pre_mark_id)

            elif message_type == "agent_hangup":
                logger.info(f"Agent hangup has been triggered")
                self.observable_variables["agent_hangup_observable"].value = True

    def __process_mark_event(self, packet):
        self.process_mark_message(packet)

    def __process_audio(self, audio):
        if self.turn_based_conversation:
            # A text chat has no transcriber consuming this queue; an audio frame here would only accumulate.
            return
        max_frame_bytes = limit("MAX_INPUT_AUDIO_FRAME_BYTES", MAX_INPUT_AUDIO_FRAME_BYTES)
        if len(audio) > 2 * _base64_length(max_frame_bytes):
            # Past any frame within the cap, line breaks included; _admit_audio checks the decoded size exactly.
            self._drop_audio("MAX_INPUT_AUDIO_FRAME_BYTES", max_frame_bytes, len(audio) * 3 // 4)
            return
        data = base64.b64decode(audio)
        if not self._admit_audio(data):
            return
        ws_data_packet = create_ws_data_packet(
            data=data, meta_info={"io": "default", "type": "audio", "sequence": self.input_types["audio"]}
        )
        if self.conversation_recording:
            if self.conversation_recording["metadata"]["started"] == 0:
                self.conversation_recording["metadata"]["started"] = time.time()
            self.conversation_recording["input"]["data"] += data

        self.queues["transcriber"].put_nowait(ws_data_packet)

    async def _refuse_text(self, text):
        """Whether a typed message is past the length limit; one arriving on a socket also closes it."""
        max_chars = limit("MAX_CHAT_MESSAGE_CHARS", MAX_CHAT_MESSAGE_CHARS)
        if not isinstance(text, str) or len(text) <= max_chars:
            return False
        log_limit_exceeded("MAX_CHAT_MESSAGE_CHARS", max_chars, len(text))
        if self.queue is None:
            self._socket_closed = True
            reason = f"message longer than {max_chars} characters"
            await self.websocket.close(code=WS_1009_MESSAGE_TOO_BIG, reason=reason)
            raise WebSocketDisconnect(code=WS_1009_MESSAGE_TOO_BIG, reason=reason)
        return True

    def __process_text(self, text):
        logger.info(f"Sequences {self.input_types}")
        ws_data_packet = create_ws_data_packet(
            data=text, meta_info={"io": "default", "type": "text", "sequence": self.input_types["audio"]}
        )

        if self.turn_based_conversation:
            ws_data_packet["meta_info"]["bypass_synth"] = True
        self.queues["llm"].put_nowait(ws_data_packet)

    async def _listen(self):
        try:
            while self.running:
                if self.queue is not None:
                    logger.info(f"self.queue is not None and hence listening to the queue")
                    request = await self.queue.get()
                else:
                    request = await self.websocket.receive_json()
                await self.process_message(request)

        except WebSocketDisconnect as e:
            self._end_input_stream("default")
            self.running = False
            if self.turn_based_conversation:
                # A text chat's run loop listens on the llm queue; tell it the client is gone.
                self.queues["llm"].put_nowait(
                    create_ws_data_packet(data=None, meta_info={"io": "default", "eos": True})
                )

        except Exception as e:
            import traceback

            traceback.print_exc()
            self._end_input_stream("default")
            if self.turn_based_conversation:
                self.queues["llm"].put_nowait(
                    create_ws_data_packet(data=None, meta_info={"io": "default", "eos": True})
                )
            logger.info(f"Error while handling websocket message: {e}")
            return

    async def process_message(self, message):
        # TODO check what condition needs to be added over here
        # if message['type'] not in self.input_types.keys() and not self.turn_based_conversation:
        #     logger.info(f"straight away returning")
        #     return {"message": "invalid input type"}

        if message["type"] == "audio":
            self.__process_audio(message["data"])

        elif message["type"] == "text":
            text = message["data"]
            if await self._refuse_text(text):
                return
            logger.info(f"Received text of {len(str(text))} characters: {str(text)[:LOGGED_TEXT_CHARS]}")
            self.__process_text(text)

        elif message["type"] == "mark":
            logger.info(f"Received mark event")
            self.__process_mark_event(message)

        elif message["type"] == "init":
            logger.info(f"Received init event")
            if self.observable_variables.get("init_event_observable") is not None:
                # The observable starts at None and only notifies on a change, so an init without
                # meta_data would never reach the task manager and the welcome would never play.
                self.observable_variables.get("init_event_observable").value = message.get("meta_data") or {}

        else:
            return {"message": "Other modalities not implemented yet"}

    async def handle(self):
        self.websocket_listen_task = asyncio.create_task(self._listen())
