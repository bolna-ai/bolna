import asyncio
import os
import unicodedata

from aiobotocore.session import AioSession
from botocore.exceptions import BotoCoreError, ClientError
from contextlib import AsyncExitStack
from dotenv import load_dotenv

from .base_synthesizer import BaseSynthesizer
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import convert_audio_to_wav, resample
from bolna.memory.cache.inmemory_scalar_cache import InmemoryScalarCache

logger = configure_logger(__name__)
load_dotenv()


class PollySynthesizer(BaseSynthesizer):
    def __init__(
        self,
        voice,
        language,
        audio_format="pcm",
        sampling_rate=8000,
        stream=False,
        engine="neural",
        buffer_size=400,
        speaking_rate="100%",
        volume="0dB",
        caching=True,
        **kwargs,
    ):
        super().__init__(kwargs.get("task_manager_instance"), stream, buffer_size)
        self.engine = engine
        self.format = "pcm" if audio_format == "pcm" else "mp3"
        self.voice = self._resolve_voice(voice)
        self.language = language
        self.sample_rate = str(sampling_rate)
        # Polly only accepts 8 or 16 kHz for PCM, while web calls play at 24 kHz.
        self.request_sample_rate = (
            "16000" if self.format == "pcm" and self.sample_rate not in ("8000", "16000") else self.sample_rate
        )
        self.model = engine
        self.speaking_rate = speaking_rate
        self.volume = volume
        self.caching = caching
        if caching:
            self.cache = InmemoryScalarCache()

    def supports_websocket(self):
        return False

    @staticmethod
    def _resolve_voice(text):
        return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))

    @staticmethod
    async def _create_client(service, session, exit_stack):
        if os.getenv("AWS_ACCESS_KEY_ID"):
            return await exit_stack.enter_async_context(
                session.create_client(
                    service,
                    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
                    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
                    region_name=os.getenv("AWS_REGION"),
                )
            )
        return await exit_stack.enter_async_context(session.create_client(service))

    # ------------------------------------------------------------------
    # BaseSynthesizer hooks
    # ------------------------------------------------------------------

    def _process_http_audio(self, audio):
        if self.format == "mp3":
            return convert_audio_to_wav(audio, source_format="mp3")
        return audio

    async def _generate_http(self, text):
        session = AioSession()
        async with AsyncExitStack() as exit_stack:
            polly = await self._create_client("polly", session, exit_stack)
            logger.info(f"Generating TTS for text: {text}, SampleRate {self.sample_rate} format {self.format}")
            try:
                response = await polly.synthesize_speech(
                    Engine=self.engine,
                    Text=text,
                    OutputFormat=self.format,
                    VoiceId=self.voice,
                    LanguageCode=self.language,
                    SampleRate=self.request_sample_rate,
                )
            except (BotoCoreError, ClientError) as error:
                logger.error(error)
                return None
            else:
                audio = await response["AudioStream"].read()

        if audio and self.request_sample_rate != self.sample_rate:
            return await asyncio.to_thread(
                resample, audio, int(self.sample_rate), format="pcm", original_sample_rate=int(self.request_sample_rate)
            )
        return audio

    async def synthesize(self, text):
        try:
            audio = await self._generate_http(text)
            if self.format == "mp3":
                audio = convert_audio_to_wav(audio, source_format="mp3")
            return audio
        except Exception as e:
            logger.error(f"Could not synthesize {e}")

    # ------------------------------------------------------------------
    # generate / push — use base _generate_http_loop
    # ------------------------------------------------------------------

    async def generate(self):
        async for packet in self._generate_http_loop():
            yield packet
