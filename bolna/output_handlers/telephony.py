import asyncio
import base64
import json
import os
import audioop
import time
import uuid
import traceback
from dotenv import load_dotenv
from .default import DefaultOutputHandler
from bolna.constants import AUDIO_STREAM_END_SENTINELS
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import calculate_audio_duration

logger = configure_logger(__name__)
load_dotenv()

# A carrier media socket can go half-dead (TCP stops delivering ACKs, no close
# frame ever arrives) without raising — a bare `websocket.send_text()` then
# never returns. Bound every send so a dead socket fails fast instead of
# freezing the caller (e.g. __cleanup_downstream_tasks) forever.
OUTPUT_SEND_TIMEOUT_S = float(os.getenv("OUTPUT_SEND_TIMEOUT_S", "5"))


class TelephonyOutputHandler(DefaultOutputHandler):
    def __init__(self, io_provider, websocket=None, mark_event_meta_data=None, log_dir_name=None):
        super().__init__(io_provider, websocket, log_dir_name, mark_event_meta_data=mark_event_meta_data)
        self.mark_event_meta_data = mark_event_meta_data

        self.stream_sid = None
        self.current_request_id = None
        self.rejected_request_ids = set()
        # A carrier that sends a long chunk as it plays registers its mark before the audio, as sip-trunk does, so the
        # playout estimate starts at the first frame and a hangup waits for the chunk while it is still going out.
        self.register_mark_before_media = False

    async def _send_text(self, message):
        """Guarded send_text: raises asyncio.TimeoutError instead of hanging on a dead socket."""
        await asyncio.wait_for(self.websocket.send_text(message), timeout=OUTPUT_SEND_TIMEOUT_S)

    async def _send_bytes(self, message):
        """_send_text for a carrier that takes audio as binary messages."""
        await asyncio.wait_for(self.websocket.send_bytes(message), timeout=OUTPUT_SEND_TIMEOUT_S)

    async def handle_interruption(self):
        pass

    async def form_media_message(self, audio_data, audio_format):
        pass

    async def form_mark_message(self, mark_id):
        pass

    async def _send_media(self, audio_data, audio_format):
        media_message = await self.form_media_message(audio_data, audio_format)
        await self._send_text(json.dumps(media_message))

    async def set_stream_sid(self, stream_id):
        self.stream_sid = stream_id

    def _register_post_mark(self, audio_chunk, meta_info):
        # Telephony streams at 8k. The end-of-stream sentinel sends no media,
        # so it adds no playback time and must not advance the playout estimate.
        duration = (
            0
            if audio_chunk in AUDIO_STREAM_END_SENTINELS
            else calculate_audio_duration(len(audio_chunk), 8000, format=meta_info.get("format", "mulaw"))
        )
        mark_event_meta_data = {
            "text_synthesized": "" if meta_info["sequence_id"] == -1 else meta_info.get("text_synthesized", ""),
            "type": meta_info.get("message_category", ""),
            "is_first_chunk": meta_info.get("is_first_chunk", False),
            "is_final_chunk": meta_info.get("end_of_llm_stream", False)
            and meta_info.get("end_of_synthesizer_stream", False),
            "sequence_id": meta_info["sequence_id"],
            "turn_id": meta_info.get("turn_id"),
            "response_uid": meta_info.get("response_uid"),
            "response_group_uid": meta_info.get("response_group_uid"),
            "duration": duration,
            "closing_pause_ms": meta_info.get("closing_pause_ms"),
            "sent_ts": time.time(),  # Track when audio was actually sent to telephony provider
        }
        mark_id = (
            meta_info.get("mark_id")
            if (meta_info.get("mark_id") and meta_info.get("mark_id") != "")
            else str(uuid.uuid4())
        )
        self.mark_event_meta_data.update_data(mark_id, mark_event_meta_data)
        return mark_id

    async def handle(self, ws_data_packet):
        if self._closed:
            return
        sent = False
        try:
            audio_chunk = ws_data_packet.get("data")
            meta_info = ws_data_packet.get("meta_info")
            if self.stream_sid is None:
                self.stream_sid = meta_info.get("stream_sid", None)

            if audio_chunk is None:
                logger.info("No audio data in packet, skipping send")
                return

            try:
                if len(audio_chunk) == 1:
                    # A lone mu-law sample is repeated: a 0x00 pad decodes to full-scale negative, a click.
                    is_mulaw_sample = audio_chunk != b"\x00" and meta_info.get("format") == "mulaw"
                    audio_chunk += audio_chunk if is_mulaw_sample else b"\x00"

                if audio_chunk and self.stream_sid and len(audio_chunk) != 1:
                    post_mark_id = None
                    if audio_chunk != b"\x00\x00":
                        audio_format = meta_info.get("format", "wav")

                        # sending of pre-mark message
                        pre_mark_event_meta_data = {
                            "type": "pre_mark_message",
                            "sequence_id": meta_info.get("sequence_id"),
                            "turn_id": meta_info.get("turn_id"),
                            "response_uid": meta_info.get("response_uid"),
                            "response_group_uid": meta_info.get("response_group_uid"),
                            "message_category": meta_info.get("message_category", ""),
                        }
                        mark_id = str(uuid.uuid4())
                        self.mark_event_meta_data.update_data(mark_id, pre_mark_event_meta_data)
                        if (
                            meta_info.get("message_category") == "agent_welcome_message"
                            and self.mark_event_meta_data.welcome_pre_mark_id is None
                        ):
                            self.mark_event_meta_data.welcome_pre_mark_id = mark_id
                        mark_message = await self.form_mark_message(mark_id)
                        await self._send_text(json.dumps(mark_message))

                        if self.register_mark_before_media:
                            post_mark_id = self._register_post_mark(audio_chunk, meta_info)

                        # sending of audio chunk
                        if (
                            audio_format == "pcm"
                            and meta_info.get("message_category", "") == "agent_welcome_message"
                            and self.io_provider in ("plivo", "vobiz")
                            and meta_info["cached"] is True
                        ):
                            audio_format = "wav"
                        await self._send_media(audio_chunk, audio_format)
                        sent = True
                        if (
                            meta_info.get("message_category", "") == "agent_welcome_message"
                            and not self.welcome_message_sent_ts
                        ):
                            self.welcome_message_sent_ts = time.time() * 1000
                        logger.info(f"Sending media event - {meta_info.get('mark_id')}")

                    # sending of post-mark message
                    if post_mark_id is None:
                        post_mark_id = self._register_post_mark(audio_chunk, meta_info)
                    mark_message = await self.form_mark_message(post_mark_id)
                    await self._send_text(json.dumps(mark_message))
                else:
                    logger.info("Not sending")
            except Exception as e:
                self._closed = True  # Prevent further send attempts
                logger.debug(f"WebSocket send failed (client disconnected): {e}")

        except Exception as e:
            self._closed = True
            logger.debug(f"WebSocket handling failed (client disconnected): {e}")
        return sent
