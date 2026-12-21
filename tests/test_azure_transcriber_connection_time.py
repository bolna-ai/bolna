"""Azure's ASR connection time runs until the service connection opens.

start_continuous_recognition returns before the SDK has opened its socket, so timing that call
recorded about 1 ms on every call. The SDK's connected event marks the socket actually opening.
"""

import asyncio
import time as real_time
from unittest.mock import MagicMock

import pytest

from bolna.transcriber import azure_transcriber
from bolna.transcriber.azure_transcriber import AzureTranscriber


class Clock:
    """Stands in for `time` inside the transcriber module; only perf_counter() is driven by the test."""

    def __init__(self):
        self.now_s = 100.0

    def perf_counter(self):
        return self.now_s

    def __getattr__(self, name):
        return getattr(real_time, name)


def fake_sdk(clock):
    sdk = MagicMock()
    recognizer = sdk.SpeechRecognizer.return_value

    def start_returns_at_once():
        clock.now_s += 0.001

    recognizer.start_continuous_recognition_async.return_value.get.side_effect = start_returns_at_once
    return sdk


def connected_handler(sdk):
    return sdk.Connection.from_recognizer.return_value.connected.connect.call_args.args[0]


@pytest.mark.asyncio
async def test_connection_time_runs_until_the_service_connects(monkeypatch):
    clock = Clock()
    sdk = fake_sdk(clock)
    monkeypatch.setattr(azure_transcriber, "time", clock)
    monkeypatch.setattr(azure_transcriber, "speechsdk", sdk)
    t = AzureTranscriber(
        telephony_provider="twilio",
        input_queue=asyncio.Queue(),
        output_queue=asyncio.Queue(),
        transcriber_key="test-key",
        region="test-region",
    )

    await t.initialize_connection()
    assert t.connection_time is None

    clock.now_s += 0.25
    connected_handler(sdk)(MagicMock())

    assert t.connection_time == 251


@pytest.mark.asyncio
async def test_a_later_sdk_reconnect_keeps_the_first_connection_time(monkeypatch):
    clock = Clock()
    sdk = fake_sdk(clock)
    monkeypatch.setattr(azure_transcriber, "time", clock)
    monkeypatch.setattr(azure_transcriber, "speechsdk", sdk)
    t = AzureTranscriber(
        telephony_provider="twilio",
        input_queue=asyncio.Queue(),
        output_queue=asyncio.Queue(),
        transcriber_key="test-key",
        region="test-region",
    )

    await t.initialize_connection()
    clock.now_s += 0.25
    connected_handler(sdk)(MagicMock())
    clock.now_s += 30.0
    connected_handler(sdk)(MagicMock())

    assert t.connection_time == 251
