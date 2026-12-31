import os

import httpx
from dotenv import load_dotenv

from .base_synthesizer import BaseSynthesizer
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import convert_audio_to_wav, resample
from bolna.memory.cache.inmemory_scalar_cache import InmemoryScalarCache

load_dotenv()
logger = configure_logger(__name__)

GIGGY_API_BASE_URL = "https://api.giggy.ai/v1"
GIGGY_TTS_DEFAULT_MODEL = "giggyspeech"


class GiggySynthesizer(BaseSynthesizer):
    def __init__(
        self,
        voice=None,
        voice_id=None,
        model=GIGGY_TTS_DEFAULT_MODEL,
        language="en",
        sampling_rate="8000",
        stream=False,
        buffer_size=400,
        speed=1.0,
        caching=True,
        synthesizer_key=None,
        **kwargs,
    ):
        super().__init__(kwargs.get("task_manager_instance"), stream, buffer_size)
        self.api_key = synthesizer_key or os.getenv("GIGGY_API_KEY")
        if not self.api_key:
            raise ValueError("Giggy API key is required via synthesizer_key or GIGGY_API_KEY")

        self.voice_id = voice_id or voice
        if not self.voice_id:
            raise ValueError("Giggy requires a voice UUID via voice_id or voice (do not use OpenAI voice names)")
        self.voice = self.voice_id
        self.model = model or GIGGY_TTS_DEFAULT_MODEL
        self.language = language
        self.sample_rate = int(sampling_rate) if isinstance(sampling_rate, str) else sampling_rate
        self.speed = float(speed) if speed is not None else 1.0
        self.stream = False
        self.caching = caching
        if self.caching:
            self.cache = InmemoryScalarCache()

        base_url = (kwargs.get("synthesizer_base_url") or os.getenv("GIGGY_API_URL") or GIGGY_API_BASE_URL).rstrip("/")
        self.api_url = f"{base_url}/audio/speech"
        # follow_redirects=False ensures auth headers are never forwarded to storage origins.
        self._client = httpx.AsyncClient(follow_redirects=False, timeout=30.0)

    def supports_websocket(self):
        return False

    def _process_http_audio(self, audio):
        if not audio:
            return None
        wav = convert_audio_to_wav(audio, "mp3")
        return resample(wav, self.sample_rate, format="wav")

    async def _generate_http(self, text):
        payload = {
            "model": self.model,
            "voice": self.voice_id,
            "input": text,
            "response_format": "mp3",
            "speed": self.speed,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        response = await self._client.post(self.api_url, json=payload, headers=headers)
        if response.status_code != 200:
            raise RuntimeError(f"Giggy TTS failed with status {response.status_code}: {response.text[:300]}")
        return response.content

    async def synthesize(self, text):
        return await self._generate_http(text)

    async def generate(self):
        async for packet in self._generate_http_loop():
            yield packet

    async def cleanup(self):
        await self._client.aclose()
