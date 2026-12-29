"""Regression tests for ElevenlabsV3Synthesizer._ensure_connection() teardown races."""

import asyncio
from unittest.mock import AsyncMock

from websockets.protocol import State

from bolna.synthesizer.elevenlabs_synthesizer import ElevenlabsV3Synthesizer


def _make_ws():
    ws = AsyncMock()
    ws.state = State.OPEN
    return ws


async def test_ensure_connection_closes_late_socket_when_cleanup_runs_during_connect():
    synth = ElevenlabsV3Synthesizer(voice_id="voice-id", voice="voice", synthesizer_key="test-key")
    connecting = asyncio.Event()
    release_connect = asyncio.Event()
    late_ws = _make_ws()

    async def slow_establish():
        connecting.set()
        await release_connect.wait()
        return late_ws

    synth.establish_connection = slow_establish

    ensure_task = asyncio.create_task(synth._ensure_connection())
    await asyncio.wait_for(connecting.wait(), timeout=1.0)

    await synth.cleanup()
    release_connect.set()

    connected = await asyncio.wait_for(ensure_task, timeout=1.0)

    assert connected is False
    late_ws.close.assert_awaited_once()
    assert synth.websocket is None
    assert not synth.websocket_ready.is_set()


async def test_monitor_connection_does_not_start_keepalive_after_conversation_ended():
    synth = ElevenlabsV3Synthesizer(voice_id="voice-id", voice="voice", synthesizer_key="test-key")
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
    assert synth.websocket is None
    assert synth._keep_alive_task is None
