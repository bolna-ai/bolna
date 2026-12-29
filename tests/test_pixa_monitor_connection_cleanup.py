"""Regression tests for PixaSynthesizer.monitor_connection() teardown behavior."""

import asyncio
from unittest.mock import AsyncMock

from websockets.protocol import State

from bolna.synthesizer.pixa_synthesizer import PixaSynthesizer


def _make_ws():
    ws = AsyncMock()
    ws.state = State.OPEN
    return ws


async def test_monitor_connection_stops_once_conversation_ended():
    synth = PixaSynthesizer(voice_id="voice-id", voice="voice", synthesizer_key="test-key")
    synth.conversation_ended = True
    synth.establish_connection = AsyncMock(return_value=_make_ws())

    await asyncio.wait_for(synth.monitor_connection(), timeout=1.0)

    synth.establish_connection.assert_not_awaited()
    assert synth.websocket_holder["websocket"] is None


async def test_monitor_connection_closes_socket_if_cleanup_ran_during_connect():
    synth = PixaSynthesizer(voice_id="voice-id", voice="voice", synthesizer_key="test-key")
    connecting = asyncio.Event()
    release_connect = asyncio.Event()
    late_ws = _make_ws()

    async def slow_establish():
        connecting.set()
        await release_connect.wait()
        return late_ws

    synth.establish_connection = slow_establish

    monitor_task = asyncio.create_task(synth.monitor_connection())
    await asyncio.wait_for(connecting.wait(), timeout=1.0)

    await synth.cleanup()
    release_connect.set()

    await asyncio.wait_for(monitor_task, timeout=1.0)

    late_ws.close.assert_awaited_once()
    assert synth.websocket_holder["websocket"] is None
