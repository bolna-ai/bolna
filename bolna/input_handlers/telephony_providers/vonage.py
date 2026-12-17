import json
import uuid
from dotenv import load_dotenv
from bolna.input_handlers.dtmf import DtmfAccumulator
from bolna.input_handlers.telephony import TelephonyInputHandler
from bolna.helpers.logger_config import configure_logger

logger = configure_logger(__name__)
load_dotenv()

# The NCCO that connects the call has to ask for this: telephony calls run at 8 kHz end to end.
CONTENT_TYPE = "audio/l16;rate=8000"
# 200 ms of caller audio per transcriber packet, as the other carriers deliver it. Vonage sends 20 ms messages.
INGEST_CHUNK_BYTES = 3200


class VonageInputHandler(TelephonyInputHandler):
    """Reads a Vonage Voice API WebSocket: binary messages are raw L16 caller audio, text messages are JSON events.

    Vonage doesn't send the call's id itself. The NCCO passes the answer webhook's `uuid` as a header, and Vonage
    returns every header in the websocket:connected event.
    Ref: https://developer.vonage.com/en/voice/voice-api/concepts/websockets
    """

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
        self.io_provider = "vonage"
        self._audio = b""
        self._dtmf = DtmfAccumulator(self.queues["dtmf"].put_nowait)

    async def call_start(self, packet):
        content_type = packet.get("content-type")
        if content_type != CONTENT_TYPE:
            logger.error(f"Vonage connected with content-type {content_type!r}; the NCCO must set {CONTENT_TYPE!r}")
        self.call_sid = packet.get("uuid")
        # The socket is the stream and has no id of its own, but audio is only sent once there is one.
        self.stream_sid = self.call_sid or str(uuid.uuid4())

    async def stop_handler(self):
        # Closing the socket ends the connect action, and the call with it when that is the NCCO's last action.
        self._dtmf.close()
        await super().stop_handler()

    async def _ingest(self, audio):
        meta_info = {
            "io": self.io_provider,
            "call_sid": self.call_sid,
            "stream_sid": self.stream_sid,
            "sequence": self.input_types["audio"],
        }
        await self.ingest_audio(audio, meta_info)

    async def _handle_event(self, packet):
        event = packet.get("event")
        if event == "websocket:connected":
            await self.call_start(packet)
        elif event == "websocket:notify":
            self.process_mark_message(packet["payload"])
        elif event == "websocket:dtmf":
            if self.is_dtmf_active:
                self._dtmf.press(packet.get("digit"))
        else:
            logger.info(f"Vonage event: {packet}")

    async def _listen(self):
        try:
            while True:
                message = await self.websocket.receive()
                if message["type"] == "websocket.disconnect":
                    logger.info(f"vonage websocket closed: code={message.get('code')}, call_sid={self.call_sid}")
                    break

                if message.get("bytes"):
                    self._audio += message["bytes"]
                    while len(self._audio) >= INGEST_CHUNK_BYTES:
                        chunk, self._audio = self._audio[:INGEST_CHUNK_BYTES], self._audio[INGEST_CHUNK_BYTES:]
                        await self._ingest(chunk)
                elif message.get("text"):
                    try:
                        await self._handle_event(json.loads(message["text"]))
                    except Exception as e:
                        # One bad event must not cost the call its audio.
                        logger.warning(f"Ignoring Vonage event {message['text'][:200]}: {e!r}")
        except Exception as e:
            logger.error(f"Exception in vonage receiver reading events: {e}", exc_info=True)

        # The last words before a hangup can be shorter than a chunk.
        if self._audio:
            await self._ingest(self._audio)
            self._audio = b""
        self._end_input_stream(self.io_provider)
