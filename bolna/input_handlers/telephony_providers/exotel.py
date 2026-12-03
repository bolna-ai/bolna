from bolna.input_handlers.telephony import TelephonyInputHandler
from dotenv import load_dotenv
from bolna.helpers.logger_config import configure_logger

logger = configure_logger(__name__)
load_dotenv()


class ExotelInputHandler(TelephonyInputHandler):
    def __init__(
        self,
        queues,
        websocket=None,
        input_types=None,
        mark_event_meta_data=None,
        turn_based_conversation=False,
        is_welcome_message_played=False,
        observable_variables=None,
    ):
        super().__init__(
            queues,
            websocket,
            input_types,
            mark_event_meta_data,
            turn_based_conversation,
            is_welcome_message_played=is_welcome_message_played,
            observable_variables=observable_variables,
        )
        self.io_provider = "exotel"
        self.media_format = {}

    async def call_start(self, packet):
        start = packet.get("start") or {}
        self.call_sid = start.get("call_sid") or start.get("callSid") or packet.get("call_sid")
        self.stream_sid = start.get("stream_sid") or start.get("streamSid") or packet.get("stream_sid")
        self.media_format = start.get("media_format") or start.get("mediaFormat") or {}

    def get_mark_event_meta_data_obj(self, packet):
        if self.mark_event_meta_data is None:
            return {}
        mark_id = (packet.get("mark") or {}).get("name") or packet.get("name")
        if not mark_id:
            return {}
        return self.mark_event_meta_data.fetch_data(mark_id)
