"""Pixa closes a socket if it cannot finish configuring it."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from bolna.synthesizer import pixa_synthesizer


@pytest.fixture
def pixa_connection(monkeypatch):
    synth = pixa_synthesizer.PixaSynthesizer(voice_id="voice-id", voice="voice", synthesizer_key="test-key")
    socket = AsyncMock()
    monkeypatch.setattr(pixa_synthesizer.websockets, "connect", AsyncMock(return_value=socket))
    return synth, socket


async def test_configured_socket_is_returned_open(pixa_connection):
    synth, socket = pixa_connection

    assert await synth.establish_connection() is socket
    socket.send.assert_awaited_once()
    socket.close.assert_not_awaited()


async def test_socket_closes_when_config_send_fails(pixa_connection):
    synth, socket = pixa_connection
    socket.send.side_effect = OSError("write failed")

    assert await synth.establish_connection() is None
    socket.close.assert_awaited_once()


async def test_socket_closes_when_config_send_is_cancelled(pixa_connection):
    synth, socket = pixa_connection
    sending = asyncio.Event()

    async def send(_message):
        sending.set()
        await asyncio.Future()

    socket.send.side_effect = send
    connection = asyncio.create_task(synth.establish_connection())
    await asyncio.wait_for(sending.wait(), timeout=1)
    connection.cancel()

    with pytest.raises(asyncio.CancelledError):
        await connection
    socket.close.assert_awaited_once()
