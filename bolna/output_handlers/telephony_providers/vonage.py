import asyncio
import audioop
import json
import time
from dotenv import load_dotenv
from bolna.constants import AUDIO_STREAM_END_SENTINELS
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import wav_bytes_to_pcm
from bolna.output_handlers.telephony import TelephonyOutputHandler

logger = configure_logger(__name__)
load_dotenv()

# Vonage carries L16 as 20 ms messages, 320 bytes at 8 kHz.
FRAME_BYTES = 320
FRAME_S = 0.02
# It queues 3072 messages, about 60 s of audio. A reply is handed over faster than it plays, so past this much queued
# audio the next chunk waits; the rest of the queue is room for that chunk and the marks.
MAX_QUEUED_AUDIO_S = 30
# A chunk longer than that room, like a long cached clip, sends its frames only while the queue holds less than this.
QUEUE_LIMIT_S = 55


class VonageOutputHandler(TelephonyOutputHandler):
    """Writes to a Vonage Voice API WebSocket: audio as binary L16 frames, commands as JSON.

    A notify command is queued behind the audio sent before it and comes back once that has played, so it is the mark.
    Ref: https://developer.vonage.com/en/voice/voice-api/concepts/websockets
    """

    def __init__(self, websocket=None, mark_event_meta_data=None, log_dir_name=None):
        io_provider = "vonage"

        super().__init__(io_provider, websocket, mark_event_meta_data, log_dir_name)
        self.is_chunking_supported = True
        # A chunk longer than the room in Vonage's queue goes out as it plays.
        self.register_mark_before_media = True
        # A chunk is many messages: a clear sent between them would leave the rest of the chunk playing.
        self._send_lock = asyncio.Lock()
        self._interruptions = 0
        # Interruptions not yet sent. The chunk holding the lock stops at its next frame, so clear isn't held up, and a
        # chunk arriving before clear has gone out belongs to the reply it cuts.
        self._pending_interruptions = 0
        # Audio short of a full frame, sent with the next chunk of the reply.
        self._partial_frame = b""
        # When the audio sent so far will have played; until then the rest of it is in Vonage's queue.
        self._playing_until = 0.0

    async def handle_interruption(self):
        self._pending_interruptions += 1
        try:
            async with self._send_lock:
                if self._closed:
                    return
                try:
                    logger.info("interrupting because user spoke in between")
                    self._interruptions += 1
                    self._partial_frame = b""
                    self._playing_until = 0.0
                    await self._send_text(json.dumps({"action": "clear"}))
                    self.mark_event_meta_data.clear_data()
                except Exception as e:
                    logger.info(f"WebSocket closed during interruption: {e}")
                    self._closed = True
        finally:
            self._pending_interruptions -= 1

    async def form_mark_message(self, mark_id):
        return {"action": "notify", "payload": {"name": mark_id}}

    async def _send_media(self, audio_data, audio_format):
        for start in range(0, len(audio_data), FRAME_BYTES):
            await self._wait_for_queue_space(QUEUE_LIMIT_S)
            if self._pending_interruptions or self._closed:
                return  # the caller cut the reply off, or the call ended
            await self._send_bytes(audio_data[start : start + FRAME_BYTES])
            self._playing_until = max(self._playing_until, time.time()) + FRAME_S

    def _to_frames(self, audio, meta_info):
        """The chunk as L16 in whole frames, with what the last one left over in front. The end of a reply is padded
        with silence; before that, a chunk too short for a frame leaves only its mark to send."""
        if audio in AUDIO_STREAM_END_SENTINELS:
            audio = b""
        elif audio[:4] == b"RIFF":
            try:
                audio = wav_bytes_to_pcm(audio) or b""
            except Exception as e:
                # Raising here would end the task manager's output loop, and every later reply with it.
                logger.error(f"Dropping a WAV chunk that can't be read: {e!r}")
                audio = b""
        elif meta_info.get("format") in ("mulaw", "ulaw"):
            audio = audioop.ulaw2lin(audio, 2)

        audio = self._partial_frame + audio
        remainder = len(audio) % FRAME_BYTES
        self._partial_frame = b""
        if remainder and meta_info.get("end_of_llm_stream") and meta_info.get("end_of_synthesizer_stream"):
            audio += b"\x00" * (FRAME_BYTES - remainder)
        elif remainder:
            audio, self._partial_frame = audio[:-remainder], audio[-remainder:]
        return audio or b"\x00"

    async def _wait_for_queue_space(self, max_queued_s):
        while not self._closed and not self._pending_interruptions and self._playing_until - time.time() > max_queued_s:
            await asyncio.sleep(0.1)

    async def handle(self, ws_data_packet):
        if self._pending_interruptions:
            return  # the caller is cutting off the reply this chunk is part of
        interruptions = self._interruptions
        await self._wait_for_queue_space(MAX_QUEUED_AUDIO_S)
        async with self._send_lock:
            if interruptions != self._interruptions or self._pending_interruptions:
                return  # the caller cut the reply off while this chunk waited
            audio, meta_info = ws_data_packet.get("data"), ws_data_packet.get("meta_info")
            if audio:
                ws_data_packet = {
                    "data": self._to_frames(audio, meta_info),
                    "meta_info": {**meta_info, "format": "pcm"},
                }
            return await super().handle(ws_data_packet)
