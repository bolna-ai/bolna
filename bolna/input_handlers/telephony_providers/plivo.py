import asyncio
import os
import plivo as plivosdk
from dotenv import load_dotenv
from bolna.input_handlers.telephony import TelephonyInputHandler, plain_call_id
from bolna.helpers.logger_config import configure_logger

logger = configure_logger(__name__)
load_dotenv()


class PlivoInputHandler(TelephonyInputHandler):
    def __init__(
        self,
        queues,
        websocket=None,
        input_types=None,
        mark_event_meta_data=None,
        turn_based_conversation=False,
        is_welcome_message_played=False,
        observable_variables=None,
        auth_credentials=None,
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
        self.io_provider = "plivo"
        auth_credentials = auth_credentials or {}
        auth_id = auth_credentials.get("auth_id") or os.getenv("PLIVO_AUTH_ID")
        auth_token = auth_credentials.get("auth_token") or os.getenv("PLIVO_AUTH_TOKEN")
        self.client = plivosdk.RestClient(auth_id, auth_token)

    async def call_start(self, packet):
        start = packet["start"]
        self.call_sid = plain_call_id(start["callId"])
        self.stream_sid = start["streamId"]

    async def disconnect_stream(self):
        call_sid = self.get_call_sid()
        if not call_sid:
            return
        try:
            await asyncio.to_thread(self.client.calls.delete_all_streams, call_sid)
        except Exception as e:
            logger.info("Error deleting plivo stream: {}".format(str(e)))

    def get_mark_event_meta_data_obj(self, packet):
        mark_id = packet["name"]
        return self.mark_event_meta_data.fetch_data(mark_id)
