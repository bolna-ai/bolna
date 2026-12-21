"""Azure speech-to-text authenticates with the caller's own key and region (#424).

The per-call transcriber_key already reached the Azure transcriber, which ignored it and always
connected with the server's AZURE_SPEECH_KEY and AZURE_SPEECH_REGION.
"""

import asyncio
from unittest.mock import MagicMock

import pytest

from bolna.models import Transcriber
from bolna.transcriber import azure_transcriber
from bolna.transcriber.azure_transcriber import AzureTranscriber


@pytest.fixture
def sdk(monkeypatch):
    sdk = MagicMock()
    monkeypatch.setattr(azure_transcriber, "speechsdk", sdk)
    monkeypatch.setenv("AZURE_SPEECH_KEY", "env-key")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "env-region")
    return sdk


def _azure(**kwargs):
    return AzureTranscriber(
        telephony_provider="twilio", input_queue=asyncio.Queue(), output_queue=asyncio.Queue(), **kwargs
    )


@pytest.mark.parametrize(
    "kwargs, subscription, region",
    [
        ({"transcriber_key": "own-key", "region": "own-region"}, "own-key", "own-region"),
        ({"transcriber_key": "own-key"}, "own-key", "env-region"),
        ({"region": "own-region"}, "env-key", "own-region"),
        ({}, "env-key", "env-region"),
        # An unset saved field arrives as None, and must not hide the environment's value.
        ({"transcriber_key": None, "region": None}, "env-key", "env-region"),
        ({"transcriber_key": "", "region": ""}, "env-key", "env-region"),
    ],
)
async def test_connects_with_the_callers_values_before_the_environment(sdk, kwargs, subscription, region):
    t = _azure(**kwargs)
    await t.initialize_connection()

    assert t.connection_error is None
    sdk.SpeechConfig.assert_called_once_with(subscription=subscription, region=region)


@pytest.mark.parametrize(
    "missing_env, kwargs, error",
    [
        (
            "AZURE_SPEECH_KEY",
            {"region": "own-region"},
            "No Azure Speech key: set AZURE_SPEECH_KEY or pass transcriber_key",
        ),
        (
            "AZURE_SPEECH_REGION",
            {"transcriber_key": "own-key"},
            "No Azure Speech region: set AZURE_SPEECH_REGION or pass region",
        ),
    ],
)
async def test_a_missing_credential_closes_with_a_clear_error(sdk, monkeypatch, missing_env, kwargs, error):
    monkeypatch.delenv(missing_env)
    t = _azure(**kwargs)
    await t.run()

    sdk.SpeechConfig.assert_not_called()
    assert t.connection_error == error
    assert t.transcriber_output_queue.get_nowait()["data"] == "transcriber_connection_closed"
    assert t.send_audio_to_transcriber_task is None


async def test_the_key_is_never_logged(sdk, monkeypatch):
    logger = MagicMock()
    monkeypatch.setattr(azure_transcriber, "logger", logger)
    await _azure(transcriber_key="own-key", region="own-region").initialize_connection()

    assert logger.info.called
    assert "own-key" not in str(logger.mock_calls)


def test_a_saved_agent_keeps_its_region():
    saved = Transcriber(provider="azure", model="azure", region="own-region")
    assert saved.model_dump()["region"] == "own-region"
