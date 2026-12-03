import base64
import json
import audioop
from dotenv import load_dotenv
from bolna.output_handlers.telephony import TelephonyOutputHandler
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import wav_bytes_to_pcm

logger = configure_logger(__name__)
load_dotenv()


class ExotelOutputHandler(TelephonyOutputHandler):
    def __init__(self, websocket=None, mark_event_meta_data=None, log_dir_name=None):
        io_provider = "exotel"

        super().__init__(io_provider, websocket, mark_event_meta_data, log_dir_name)
        self.is_chunking_supported = True

    async def handle_interruption(self):
        if self._closed:
            return
        try:
            if self.stream_sid:
                logger.info("interrupting because user spoke in between")
                message_clear = {
                    "event": "clear",
                    "stream_sid": self.stream_sid,
                }
                await self._send_text(json.dumps(message_clear))
            if self.mark_event_meta_data is not None:
                self.mark_event_meta_data.clear_data()
        except Exception as e:
            logger.info(f"WebSocket closed during interruption: {e}")
            self._closed = True

    async def form_media_message(self, audio_data, audio_format):
        # Exotel expects PCM format (16-bit linear)
        if audio_format == "mulaw":
            logger.info("Converting mulaw to PCM for Exotel")
            audio_data = audioop.ulaw2lin(audio_data, 2)
        elif audio_data[:4] == b"RIFF":
            audio_data = wav_bytes_to_pcm(audio_data)

        if len(audio_data) % 2 == 1:
            audio_data = audio_data + b"\x00"

        base64_audio = base64.b64encode(audio_data).decode("ascii")
        message = {"event": "media", "stream_sid": self.stream_sid, "media": {"payload": base64_audio}}

        return message

    async def form_mark_message(self, mark_id):
        mark_message = {"event": "mark", "stream_sid": self.stream_sid, "mark": {"name": mark_id}}

        return mark_message

    def requires_custom_voicemail_detection(self):
        return False
