"""Regression tests for OpenAITranscriber.openai_connect() websocket cleanup."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from bolna.transcriber import openai_transcriber
from bolna.transcriber.openai_transcriber import OpenAITranscriber


def _make_transcriber():
    return OpenAITranscriber(
        telephony_provider="twilio",
        input_queue=asyncio.Queue(),
        output_queue=asyncio.Queue(),
        transcriber_key="test-key",
    )


async def test_openai_connect_closes_socket_and_clears_state_when_session_update_fails(monkeypatch):
    transcriber = _make_transcriber()
    ws = AsyncMock()
    ws.send = AsyncMock(side_effect=OSError("write failed"))
    monkeypatch.setattr(openai_transcriber.websockets, "connect", AsyncMock(return_value=ws))

    with pytest.raises(ConnectionError, match="write failed"):
        await transcriber.openai_connect()

    ws.close.assert_awaited_once()
    assert transcriber.websocket_connection is None
    assert transcriber.connection_authenticated is False


async def test_openai_connect_closes_socket_and_clears_state_when_cancelled(monkeypatch):
    transcriber = _make_transcriber()
    ws = AsyncMock()
    sending = asyncio.Event()

    async def blocked_send(_payload):
        sending.set()
        await asyncio.Future()

    ws.send = blocked_send
    monkeypatch.setattr(openai_transcriber.websockets, "connect", AsyncMock(return_value=ws))

    task = asyncio.create_task(transcriber.openai_connect())
    await asyncio.wait_for(sending.wait(), timeout=1.0)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    ws.close.assert_awaited_once()
    assert transcriber.websocket_connection is None
    assert transcriber.connection_authenticated is False
