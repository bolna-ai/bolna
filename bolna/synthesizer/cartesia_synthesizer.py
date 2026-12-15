import asyncio
import json
import os
import re
import time
import uuid

import aiohttp
import base64
import websockets
from websockets.exceptions import InvalidHandshake

from .base_synthesizer import REJECTED_STATUSES, handshake_rejection, raise_if_rejected
from .stream_synthesizer import StreamSynthesizer
from bolna.constants import CARTESIA_VOLUME_MAX, CARTESIA_VOLUME_MIN, CARTESIA_VOLUME_MODELS
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.ssl_context import get_ssl_context
from bolna.helpers.utils import cartesia_supports_pronunciation_dict


logger = configure_logger(__name__)

# Cartesia's errors about the pronunciation dictionary name it, in prose or by its field.
DICTIONARY_ERROR = re.compile(r"pronunciation[ _]dict", re.IGNORECASE)


class CartesiaSynthesizer(StreamSynthesizer):
    one_shot_matches_stream = True

    def __init__(
        self,
        voice_id,
        voice,
        language="en",
        model="sonic-3.6",
        audio_format="mp3",
        sampling_rate="16000",
        stream=False,
        buffer_size=400,
        synthesizer_key=None,
        caching=True,
        speed=1.0,
        volume=1.0,
        pronunciation_dict_id=None,
        **kwargs,
    ):
        super().__init__(
            stream=True,  # Cartesia always streams
            provider_name="cartesia",
            buffer_size=buffer_size,
            **kwargs,
        )
        self.api_key = os.environ["CARTESIA_API_KEY"] if synthesizer_key is None else synthesizer_key
        self.voice_id = voice_id
        self.model = model
        self.language = language
        self.sampling_rate = sampling_rate
        self.speed = speed
        self.volume = float(volume)
        if not CARTESIA_VOLUME_MIN <= self.volume <= CARTESIA_VOLUME_MAX:
            raise ValueError(f"Cartesia volume must be between {CARTESIA_VOLUME_MIN} and {CARTESIA_VOLUME_MAX}")
        self.pronunciation_dict_id = None
        # Kept once dropped: every message already sent with it can still come back rejected.
        self._rejected_pronunciation_dict_id = None
        if pronunciation_dict_id:
            if cartesia_supports_pronunciation_dict(model):
                self.pronunciation_dict_id = pronunciation_dict_id
            else:
                logger.warning(f"Cartesia model {model} does not support pronunciation dictionaries; not sending one")
        self.use_mulaw = kwargs.get("use_mulaw", True)  # web/freeswitch pass False → raw PCM @sampling_rate
        self.stream = True

        self.cartesia_host = os.getenv("CARTESIA_API_HOST", "api.cartesia.ai")
        self.ws_url = f"wss://{self.cartesia_host}/tts/websocket?api_key={self.api_key}&cartesia_version=2024-06-10"
        self.api_url = f"https://{self.cartesia_host}/tts/bytes"

        # Context tracking for interruption
        self.context_id = None
        self.turn_id = 0
        self.sequence_id = 0
        self.context_ids_to_ignore = set()
        self.ws_request_id = None
        # end_of_llm_stream sent on the current context → the next push must open a fresh one.
        self.context_finalized = False

    def get_sleep_time(self):
        return 0.01

    # ------------------------------------------------------------------
    # StreamSynthesizer hooks
    # ------------------------------------------------------------------

    def _get_audio_format(self):
        # WS always requests pcm_mulaw@8kHz (see form_payload)
        return "mulaw"

    def _sender_text(self, text):
        """Cartesia joins pieces exactly as sent, so restore the space dropped at each LLM cut."""
        return self.with_cut_space(text)

    def _on_push(self, meta_info, text):
        """Fresh context_id on turn/sequence change or after the previous finalized. The handoff
        doesn't finalize — the reply continues its context, avoiding parallel-context overlap."""
        if meta_info.get("message_category") == "handoff" and meta_info.get("end_of_llm_stream"):
            meta_info["end_of_llm_stream"] = False
        if not self.context_id:
            self._update_context(meta_info)
        elif self.context_finalized:
            self._update_context(meta_info)
        elif self.turn_id != meta_info.get("turn_id", 0) or self.sequence_id != meta_info.get("sequence_id", 0):
            self._update_context(meta_info)
        self.context_finalized = meta_info.get("end_of_llm_stream", False)

    def _update_context(self, meta_info):
        self.context_id = str(uuid.uuid4())
        self.turn_id = meta_info.get("turn_id", 0)
        self.sequence_id = meta_info.get("sequence_id", 0)
        logger.info(
            f"Cartesia new context_id={self.context_id} turn_id={self.turn_id} sequence_id={self.sequence_id} request_id={self.ws_request_id}"
        )

    # ------------------------------------------------------------------
    # Interruption
    # ------------------------------------------------------------------

    async def handle_interruption(self):
        try:
            if self.context_id:
                self.context_ids_to_ignore.add(self.context_id)
                interrupt_message = {"context_id": self.context_id, "cancel": True}
                logger.info(f"handle_interruption: {interrupt_message}")
                # A socket still connecting has nothing to cancel; the ignore set above already drops this context.
                if self._is_ws_connected():
                    await self.websocket.send(json.dumps(interrupt_message))
                self.context_id = None
                # The interrupted context's end-of-stream is now dropped, so the
                # next turn must be re-detected as new to clear stale queue entries.
                self.current_turn_start_time = None
        except Exception as e:
            logger.error(f"Error in handle_interruption: {e}")

    # ------------------------------------------------------------------
    # Payload
    # ------------------------------------------------------------------

    def _generation_config(self):
        generation_config = {"speed": self.speed}
        if self.model in CARTESIA_VOLUME_MODELS:
            generation_config["volume"] = self.volume
        return generation_config

    def form_payload(self, text):
        payload = {
            "context_id": self.context_id,
            "model_id": self.model,
            "transcript": text,
            "language": self.language,
            "voice": {"mode": "id", "id": self.voice_id},
            "output_format": (
                {"container": "raw", "encoding": "pcm_mulaw", "sample_rate": 8000}
                if self.use_mulaw
                else {"container": "raw", "encoding": "pcm_s16le", "sample_rate": int(self.sampling_rate)}
            ),
            "generation_config": self._generation_config(),
        }
        # Every message of a context must carry the same fields, the closing empty one included.
        if self.pronunciation_dict_id:
            payload["pronunciation_dict_id"] = self.pronunciation_dict_id
        if text:
            payload["continue"] = True
        return payload

    # ------------------------------------------------------------------
    # sender / receiver
    # ------------------------------------------------------------------

    async def sender(self, text, sequence_id, end_of_llm_stream=False):
        try:
            if self.conversation_ended:
                return
            if not self.should_synthesize_response(sequence_id):
                logger.info(f"Not synthesizing: sequence_id {sequence_id} not current")
                return

            await self._wait_for_ws()

            if text != "":
                try:
                    if self.ws_send_time is None:
                        self.ws_send_time = time.perf_counter()
                    payload = self.form_payload(text)
                    logger.info(
                        f"Cartesia sender context_id={self.context_id} text_len={len(text)} request_id={self.ws_request_id}"
                    )
                    await self._send_json(payload)
                except Exception as e:
                    logger.error(
                        f"Error sending chunk context_id={self.context_id} request_id={self.ws_request_id}: {e}"
                    )
                    self.connection_error = str(e)
                    return

            if end_of_llm_stream:
                self.last_text_sent = True
                logger.info(
                    f"Cartesia sender end_of_llm_stream context_id={self.context_id} request_id={self.ws_request_id}"
                )
                try:
                    await self._send_json(self.form_payload(""))
                except Exception as e:
                    logger.error(
                        f"Error sending end-of-stream signal context_id={self.context_id} request_id={self.ws_request_id}: {e}"
                    )
                    self.connection_error = str(e)

        except asyncio.CancelledError:
            logger.info("Sender task was cancelled.")
        except Exception as e:
            logger.error(f"Unexpected error in sender: {e}")

    def _drop_rejected_dictionary(self, error) -> bool:
        """True when Cartesia rejected the pronunciation dictionary, e.g. deleted after the save; later requests go without it."""
        dictionary_id = self.pronunciation_dict_id or self._rejected_pronunciation_dict_id
        if not (dictionary_id and DICTIONARY_ERROR.search(str(error))):
            return False
        if self.pronunciation_dict_id:
            logger.error(f"Cartesia rejected pronunciation dictionary {dictionary_id}: {error}")
            if self.task_manager_instance is not None:
                self.task_manager_instance.record_non_fatal_synthesizer_error(
                    {
                        "error_type": "pronunciation_dictionary_rejected",
                        "error": error,
                        "dictionaries": [dictionary_id],
                    }
                )
            self._rejected_pronunciation_dict_id = dictionary_id
            self.pronunciation_dict_id = None
        return True

    async def receiver(self):
        not_connected_since = None
        while True:
            try:
                if self.conversation_ended:
                    return
                if not self._is_ws_connected():
                    if self.connection_error:
                        return
                    now = time.perf_counter()
                    if not_connected_since is None:
                        not_connected_since = now
                    elif now - not_connected_since > 30:
                        logger.error("Cartesia receiver: WebSocket never connected after 30s, giving up.")
                        self.connection_error = self.connection_error or "WebSocket never connected"
                        return
                    logger.info("WebSocket is not connected, skipping receive.")
                    await asyncio.sleep(0.1)
                    continue
                else:
                    not_connected_since = None

                response = await self.websocket.recv()
                data = json.loads(response)

                is_error = data.get("type") == "error"
                dictionary_rejected = is_error and self._drop_rejected_dictionary(data.get("error"))
                if data.get("context_id") in self.context_ids_to_ignore:
                    continue

                if is_error and not dictionary_rejected and data.get("status_code") in REJECTED_STATUSES:
                    logger.error(f"Cartesia rejected the stream: {data}")
                    self.connection_error = (
                        f"Cartesia rejected the request ({data['status_code']}): {data.get('error')}"
                    )
                    return
                if "data" in data and data["data"]:
                    yield base64.b64decode(data["data"])
                elif "done" in data and data["done"]:
                    logger.info(
                        f"Cartesia recv done context_id={data.get('context_id')} request_id={self.ws_request_id}"
                    )
                    yield b"\x00"
                else:
                    logger.info(
                        f"No audio data in the response context_id={data.get('context_id')} request_id={self.ws_request_id}"
                    )

            except websockets.exceptions.ConnectionClosed:
                break
            except Exception as e:
                logger.error(f"Error occurred in receiver - {e}")

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    async def establish_connection(self):
        try:
            start_time = time.perf_counter()
            websocket = await asyncio.wait_for(
                websockets.connect(self.ws_url, ssl=get_ssl_context(self.ws_url)), timeout=10.0
            )
            if not self.connection_time:
                self.connection_time = round((time.perf_counter() - start_time) * 1000)
            if hasattr(websocket, "response") and hasattr(websocket.response, "headers"):
                self.ws_request_id = websocket.response.headers.get("x-request-id")
                logger.info(
                    f"Cartesia WebSocket connected request_id={self.ws_request_id} connection_time={self.connection_time}ms"
                )
            else:
                logger.info(f"Cartesia WebSocket connected connection_time={self.connection_time}ms")
            return websocket
        except asyncio.TimeoutError:
            logger.error("Timeout while connecting to Cartesia websocket")
            return None
        except InvalidHandshake as e:
            error_msg = str(e)
            if "401" in error_msg or "403" in error_msg:
                logger.error(f"Cartesia authentication failed: {e}")
            elif "404" in error_msg:
                logger.error(f"Cartesia endpoint not found: {e}")
            else:
                logger.error(f"Cartesia handshake failed: {e}")
            self.connection_error = handshake_rejection("Cartesia", e) or self.connection_error
            return None
        except Exception as e:
            logger.error(f"Failed to connect to Cartesia: {e}")
            return None

    # ------------------------------------------------------------------
    # HTTP fallback (used by synthesize())
    # ------------------------------------------------------------------

    async def synthesize(self, text):
        return await self._generate_http(text)

    async def synthesize_pcm_clip(self, text, sample_rate):
        """Raw PCM, matching the WS web leg — no mp3 decode."""
        return await self._generate_http(
            text,
            output_format={"container": "raw", "encoding": "pcm_s16le", "sample_rate": int(sample_rate)},
        )

    async def synthesize_telephony_clip(self, text):
        """Raw mu-law 8000, matching the WS telephony leg; None on non-mulaw configs."""
        if not self.use_mulaw:
            return None
        return await self._generate_http(
            text, output_format={"container": "raw", "encoding": "pcm_mulaw", "sample_rate": 8000}
        )

    async def _generate_http(self, text, output_format=None):
        payload = {
            "model_id": self.model,
            "transcript": text,
            "voice": {"mode": "id", "id": self.voice_id},
            "output_format": output_format or {"container": "mp3", "encoding": "mp3", "sample_rate": 44100},
            "language": self.language,
            "generation_config": self._generation_config(),
        }
        if self.pronunciation_dict_id:
            payload["pronunciation_dict_id"] = self.pronunciation_dict_id
        headers = {"X-API-Key": self.api_key, "Cartesia-Version": "2024-06-10"}
        async with aiohttp.ClientSession() as session:
            async with session.post(self.api_url, headers=headers, json=payload) as response:
                if response.status == 200:
                    return await response.read()
                else:
                    detail = await response.text()
                    logger.error(f"Error: {response.status} - {detail}")
                    if not self._drop_rejected_dictionary(detail):
                        raise_if_rejected("Cartesia", response.status, detail)
                    return None
