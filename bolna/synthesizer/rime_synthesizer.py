import asyncio
import base64
import json
import os
import time
import uuid

import aiohttp
import websockets
from dotenv import load_dotenv

from .stream_synthesizer import StreamSynthesizer
from bolna.constants import RIME_TIME_SCALE_FACTOR_MAX, RIME_TIME_SCALE_FACTOR_MIN, RIME_TIME_SCALE_MODELS
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.ssl_context import get_ssl_context
from bolna.helpers.utils import convert_audio_to_wav, url_part
from bolna.memory.cache.inmemory_scalar_cache import InmemoryScalarCache

logger = configure_logger(__name__)
load_dotenv()


class RimeSynthesizer(StreamSynthesizer):
    def __init__(
        self,
        voice_id,
        voice,
        audio_format="wav",
        sampling_rate="8000",
        stream=False,
        buffer_size=400,
        caching=True,
        model="arcana",
        synthesizer_key=None,
        time_scale_factor=1.0,
        **kwargs,
    ):
        super().__init__(
            stream=stream,
            provider_name="rime",
            buffer_size=buffer_size,
            **kwargs,
        )
        self.format = "mp3" if model == "mistv2" and audio_format == "wav" else audio_format
        self.voice = voice
        self.voice_id = voice_id
        self.sample_rate = str(sampling_rate)
        self.model = model
        self.time_scale_factor = float(time_scale_factor)
        if not RIME_TIME_SCALE_FACTOR_MIN <= self.time_scale_factor <= RIME_TIME_SCALE_FACTOR_MAX:
            raise ValueError(
                f"Rime time_scale_factor must be between {RIME_TIME_SCALE_FACTOR_MIN} and {RIME_TIME_SCALE_FACTOR_MAX}"
            )
        self.supports_time_scale = self.model.lower() in RIME_TIME_SCALE_MODELS
        self.api_key = os.environ["RIME_API_KEY"] if synthesizer_key is None else synthesizer_key
        self.use_mulaw = True
        self.caching = caching

        self.ws_url = f"wss://users.rime.ai/ws2?speaker={url_part(self.voice_id)}&modelId={url_part(self.model)}&audioFormat=mulaw&samplingRate={self.sample_rate}"
        if self.supports_time_scale:
            self.ws_url += f"&timeScaleFactor={self.time_scale_factor}"
        self.api_url = "https://users.rime.ai/v1/rime-tts"

        # arcana model is HTTP-only
        if self.model == "arcana":
            self.stream = False

        self.context_id = None
        self.audio_data = b""
        # Kept for the call's HTTP replies so each chunk reuses the open connection; see _call_session.
        self._session = None

        if caching:
            self.cache = InmemoryScalarCache()

    def supports_websocket(self):
        return False

    def get_sleep_time(self):
        return 0.01

    # ------------------------------------------------------------------
    # StreamSynthesizer hooks
    # ------------------------------------------------------------------

    def _get_audio_format(self):
        # WS delivers mulaw (requested in ws_url)
        return "mulaw" if self.use_mulaw else "wav"

    def _process_http_audio(self, audio):
        if self.format == "mp3":
            return convert_audio_to_wav(audio, source_format="mp3")
        return audio

    def _get_http_audio_format(self):
        return "wav"

    def _on_push(self, meta_info, text):  # noqa: ARG002
        if not self.context_id:
            self.context_id = str(uuid.uuid4())

    # ------------------------------------------------------------------
    # Interruption
    # ------------------------------------------------------------------

    async def handle_interruption(self):
        if self.stream:
            try:
                if self.context_id:
                    self.context_id = str(uuid.uuid4())
                    await self.websocket.send(json.dumps({"operation": "clear"}))
            except Exception:
                pass

    # ------------------------------------------------------------------
    # sender / receiver
    # ------------------------------------------------------------------

    async def sender(self, text, sequence_id, end_of_llm_stream=False):
        try:
            if self.conversation_ended:
                return
            if not self.should_synthesize_response(sequence_id):
                logger.info(f"Not synthesizing: sequence_id {sequence_id} not current")
                await self.flush_synthesizer_stream()
                return

            await self._wait_for_ws()

            if text != "":
                for text_chunk in self.text_chunker(text):
                    if not self.should_synthesize_response(sequence_id):
                        logger.info(f"Not synthesizing (inner): sequence_id {sequence_id} not current")
                        await self.flush_synthesizer_stream()
                        return
                    try:
                        if self.ws_send_time is None:
                            self.ws_send_time = time.perf_counter()
                        await self._send_json({"text": text_chunk, "contextId": self.context_id})
                    except Exception as e:
                        logger.info(f"Error sending chunk: {e}")
                        self.connection_error = str(e)
                        return

            if end_of_llm_stream:
                self.last_text_sent = True
                self.context_id = str(uuid.uuid4())

            try:
                await self._send_json({"operation": "flush"})
            except Exception as e:
                logger.info(f"Error sending end-of-stream signal: {e}")
                self.connection_error = str(e)

        except asyncio.CancelledError:
            logger.info("Sender task was cancelled.")
        except Exception as e:
            logger.error(f"Unexpected error in sender: {e}")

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
                        logger.error("Rime receiver: WebSocket never connected after 30s, giving up.")
                        self.connection_error = self.connection_error or "WebSocket never connected"
                        return
                    logger.info("WebSocket is not connected, skipping receive.")
                    await asyncio.sleep(0.1)
                    continue
                else:
                    not_connected_since = None

                response = await self.websocket.recv()
                data = json.loads(response)

                if data.get("type", "") == "chunk":
                    self.audio_data += base64.b64decode(data["data"])

                if data["type"] == "timestamps":
                    yield self.audio_data
                    self.audio_data = b""

                chunk_context_id = data.get("contextId")
                if chunk_context_id != self.context_id:
                    yield b"\x00"
                else:
                    logger.info("No audio data in the response")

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
                websockets.connect(
                    self.ws_url,
                    additional_headers={"Authorization": f"Bearer {self.api_key}"},
                    ssl=get_ssl_context(self.ws_url),
                ),
                timeout=10.0,
            )
            if not self.connection_time:
                self.connection_time = round((time.perf_counter() - start_time) * 1000)
            logger.info(f"Connected to {self.ws_url}")
            return websocket
        except asyncio.TimeoutError:
            logger.error("Timeout while connecting to Rime websocket")
            return None
        except Exception as e:
            logger.error(f"Failed to connect to Rime: {e}")
            return None

    # ------------------------------------------------------------------
    # HTTP
    # ------------------------------------------------------------------

    def _http_payload(self, text):
        payload = {
            "speaker": self.voice_id,
            "text": text,
            "modelId": self.model,
            "repetition_penalty": 1.5,
            "temperature": 0.5,
            "top_p": 0.5,
            "samplingRate": int(self.sample_rate),
            "max_tokens": 5000,
        }
        if self.supports_time_scale:
            payload["timeScaleFactor"] = self.time_scale_factor
        return payload

    def _call_session(self):
        """The session the call's HTTP replies share, opened on first use and closed in cleanup().
        One-shot renders (synthesize) use their own, since clip synthesizers are not always cleaned up."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def _generate_http(self, text):
        return await self._fetch_audio(text, self._call_session())

    async def _fetch_audio(self, text, session=None):
        """One TTS request. Without a session the call opens and closes its own."""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": f"audio/{self.format}",
        }
        payload = self._http_payload(text)
        try:
            if session is not None:
                return await self._post(session, headers, payload)
            async with aiohttp.ClientSession() as one_shot:
                return await self._post(one_shot, headers, payload)
        except Exception as e:
            logger.error(f"Rime HTTP error: {e}")

    async def _post(self, session, headers, payload):
        async with session.post(self.api_url, headers=headers, json=payload) as response:
            if response.status == 200:
                return await response.read()
            return b"\x00"

    async def synthesize(self, text):
        try:
            audio = await self._fetch_audio(text)
            if self.format == "mp3":
                audio = convert_audio_to_wav(audio, source_format="mp3")
            return audio
        except Exception as e:
            logger.error(f"Could not synthesize {e}")

    async def cleanup(self):
        try:
            await super().cleanup()
        finally:
            session, self._session = self._session, None
            if session is not None and not session.closed:
                await session.close()
