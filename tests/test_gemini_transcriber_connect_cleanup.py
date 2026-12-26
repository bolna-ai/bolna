"""Regression tests for GeminiTranscriber.gemini_connect() websocket cleanup."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from bolna.transcriber import gemini_transcriber
from bolna.transcriber.gemini_transcriber import GeminiTranscriber


def _make_transcriber():
    return GeminiTranscriber(
        telephony_provider="twilio",
        input_queue=asyncio.Queue(),
        output_queue=asyncio.Queue(),
        transcriber_key="test-key",
    )


async def test_gemini_connect_closes_socket_when_setup_rejected(monkeypatch):
    transcriber = _make_transcriber()
    ws = AsyncMock()
    ws.recv = AsyncMock(return_value=json.dumps({"error": {"message": "bad model"}}))
    monkeypatch.setattr(gemini_transcriber.websockets, "connect", AsyncMock(return_value=ws))

    with pytest.raises(ConnectionError, match="bad model"):
        await transcriber.gemini_connect()

    ws.close.assert_awaited_once()
    assert transcriber.websocket_connection is None
    assert transcriber.connection_authenticated is False


async def test_gemini_connect_closes_socket_when_setup_recv_times_out(monkeypatch):
    transcriber = _make_transcriber()
    ws = AsyncMock()
    ws.recv = AsyncMock(side_effect=asyncio.TimeoutError())
    monkeypatch.setattr(gemini_transcriber.websockets, "connect", AsyncMock(return_value=ws))

    with pytest.raises(ConnectionError, match="Timeout"):
        await transcriber.gemini_connect()

    ws.close.assert_awaited_once()
    assert transcriber.websocket_connection is None
    assert transcriber.connection_authenticated is False


async def test_gemini_connect_closes_socket_when_setup_send_fails(monkeypatch):
    transcriber = _make_transcriber()
    ws = AsyncMock()
    ws.send = AsyncMock(side_effect=OSError("send failed"))
    monkeypatch.setattr(gemini_transcriber.websockets, "connect", AsyncMock(return_value=ws))

    with pytest.raises(OSError, match="send failed"):
        await transcriber.gemini_connect()

    ws.close.assert_awaited_once()
    assert transcriber.websocket_connection is None
    assert transcriber.connection_authenticated is False


async def test_gemini_connect_closes_socket_when_cancelled_during_setup(monkeypatch):
    transcriber = _make_transcriber()
    ws = AsyncMock()
    waiting = asyncio.Event()

    async def blocked_recv():
        waiting.set()
        await asyncio.Future()

    ws.recv = blocked_recv
    monkeypatch.setattr(gemini_transcriber.websockets, "connect", AsyncMock(return_value=ws))

    task = asyncio.create_task(transcriber.gemini_connect())
    await asyncio.wait_for(waiting.wait(), timeout=1.0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    ws.close.assert_awaited_once()
    assert transcriber.websocket_connection is None
    assert transcriber.connection_authenticated is False
