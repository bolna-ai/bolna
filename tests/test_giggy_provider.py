import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import numpy as np
import pytest

from bolna.models import GiggyConfig, Synthesizer
from bolna.providers import SUPPORTED_SYNTHESIZER_MODELS, SUPPORTED_TRANSCRIBER_PROVIDERS
from bolna.synthesizer.giggy_synthesizer import GiggySynthesizer
from bolna.transcriber.giggy_transcriber import GiggyTranscriber

STARTER_VOICE_ID = "8e5194af-975b-59e0-896c-a1051df8a437"


def test_giggy_providers_registered():
    assert SUPPORTED_SYNTHESIZER_MODELS["giggy"] is GiggySynthesizer
    assert SUPPORTED_TRANSCRIBER_PROVIDERS["giggy"] is GiggyTranscriber


def test_giggy_synthesizer_model_config():
    synth = Synthesizer(
        provider="giggy",
        provider_config={
            "voice": "Linda Cooper",
            "voice_id": STARTER_VOICE_ID,
            "model": "giggyspeech",
            "language": "en",
        },
    )
    assert isinstance(synth.provider_config, GiggyConfig)
    assert synth.provider_config.voice_id == STARTER_VOICE_ID
    assert synth.provider_config.speed == 1.0


def test_giggy_synthesizer_requires_key_and_voice(monkeypatch):
    monkeypatch.delenv("GIGGY_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key"):
        GiggySynthesizer(voice_id=STARTER_VOICE_ID)

    with pytest.raises(ValueError, match="voice UUID"):
        GiggySynthesizer(synthesizer_key="test-key")


async def test_giggy_synthesizer_sends_bearer_and_no_redirects():
    synth = GiggySynthesizer(voice_id=STARTER_VOICE_ID, synthesizer_key="test-giggy-key", caching=False)
    assert synth._client.follow_redirects is False
    mock_resp = httpx.Response(200, content=b"ID3fakemp3", headers={"content-type": "audio/mpeg"})
    synth._client.post = AsyncMock(return_value=mock_resp)

    audio = await synth.synthesize("Hello from Giggy.")
    assert audio == b"ID3fakemp3"
    synth._client.post.assert_awaited_once()
    call = synth._client.post.call_args
    assert call.args[0] == "https://api.giggy.ai/v1/audio/speech"
    assert call.kwargs["headers"]["Authorization"] == "Bearer test-giggy-key"
    assert call.kwargs["json"]["model"] == "giggyspeech"
    assert call.kwargs["json"]["voice"] == STARTER_VOICE_ID
    await synth.cleanup()


def test_giggy_transcriber_requires_key(monkeypatch):
    monkeypatch.delenv("GIGGY_API_KEY", raising=False)
    with pytest.raises(ValueError, match="API key"):
        GiggyTranscriber(telephony_provider="default")


async def test_giggy_transcriber_sends_xi_api_key_and_giggy_stt():
    output_q = asyncio.Queue()
    tr = GiggyTranscriber(
        telephony_provider="default",
        input_queue=asyncio.Queue(),
        output_queue=output_q,
        transcriber_key="test-giggy-key",
    )
    mock_resp = httpx.Response(
        200,
        content=json.dumps({"text": "hello world"}).encode(),
        headers={"content-type": "application/json"},
    )
    tr._client.post = AsyncMock(return_value=mock_resp)

    pcm = (np.ones(1600, dtype=np.int16) * 2000).tobytes()
    text = await tr._transcribe_buffer(pcm)
    assert text == "hello world"
    call = tr._client.post.call_args
    assert call.args[0] == "https://api.giggy.ai/v1/audio/transcriptions"
    assert call.kwargs["headers"]["xi-api-key"] == "test-giggy-key"
    assert call.kwargs["data"]["model"] == "giggy-stt"
    assert "file" in call.kwargs["files"]
    await tr.cleanup()
