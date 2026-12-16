"""A transcriber running outside a pool is reconnected when its socket drops mid-call.

An agent with one ASR provider and no fallbacks runs its transcriber bare, not as a TranscriberPool,
and only the pool used to reconnect. A single provider-side close (a Deepgram 1011, a network
blip) therefore hung up on a caller who was still talking. The reconnect must not fire when the
close is the teardown itself, when the provider never connected, or past the per-call cap.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bolna.agent_manager.task_manager import TaskManager

CLOSED = {"data": "transcriber_connection_closed", "meta_info": {"connection_error": "1011 internal error"}}


def _transcriber(connected=True):
    return SimpleNamespace(
        connection_time=120 if connected else None,
        connection_error="1011 internal error",
        connection_on=False,
        run=AsyncMock(),
    )


def _tm(transcriber, *, input_stream_ended=False):
    tm = MagicMock()
    tm.MAX_SINGLE_TRANSCRIBER_RECONNECTS = TaskManager.MAX_SINGLE_TRANSCRIBER_RECONNECTS
    tm.single_transcriber_reconnects = 0
    tm.conversation_ended = False
    tm.hangup_triggered = False
    tm.tools = {"transcriber": transcriber, "input": SimpleNamespace(input_stream_ended=input_stream_ended)}
    tm._caller_disconnected = lambda: TaskManager._caller_disconnected(tm)
    tm._reconnect_single_transcriber = lambda error: TaskManager._reconnect_single_transcriber(tm, error)
    return tm


class TestReconnectDecision:
    async def test_a_mid_call_drop_reopens_the_same_transcriber(self):
        transcriber = _transcriber()
        tm = _tm(transcriber)

        assert await tm._reconnect_single_transcriber("1011") is True
        transcriber.run.assert_awaited_once()
        # A stale error would ride the next close and end the recovered call.
        assert transcriber.connection_error is None
        assert transcriber.connection_on is True
        assert tm.single_transcriber_reconnects == 1

    async def test_the_caller_hanging_up_is_not_reconnected(self):
        transcriber = _transcriber()
        assert await _tm(transcriber, input_stream_ended=True)._reconnect_single_transcriber(None) is False
        transcriber.run.assert_not_awaited()

    @pytest.mark.parametrize("flag", ["hangup_triggered", "conversation_ended"])
    async def test_the_agent_hanging_up_is_not_reconnected(self, flag):
        transcriber = _transcriber()
        tm = _tm(transcriber)
        setattr(tm, flag, True)
        assert await tm._reconnect_single_transcriber(None) is False
        transcriber.run.assert_not_awaited()

    async def test_a_provider_that_never_connected_is_not_retried(self):
        """A bad key or a capacity rejection would only repeat, leaving the caller in silence longer."""
        transcriber = _transcriber(connected=False)
        assert await _tm(transcriber)._reconnect_single_transcriber("401") is False
        transcriber.run.assert_not_awaited()

    async def test_reconnects_stop_at_the_cap(self):
        transcriber = _transcriber()
        tm = _tm(transcriber)
        for _ in range(TaskManager.MAX_SINGLE_TRANSCRIBER_RECONNECTS):
            assert await tm._reconnect_single_transcriber("1011") is True
        assert await tm._reconnect_single_transcriber("1011") is False
        assert transcriber.run.await_count == TaskManager.MAX_SINGLE_TRANSCRIBER_RECONNECTS

    async def test_a_failed_reopen_ends_the_call(self):
        transcriber = _transcriber()
        transcriber.run.side_effect = RuntimeError("connect refused")
        assert await _tm(transcriber)._reconnect_single_transcriber("1011") is False


class TestListenLoop:
    """Drive the real _listen_transcriber: a drop keeps the call going, the close after a hangup ends it."""

    def _listening_tm(self, transcriber):
        tm = _tm(transcriber)
        tm.transcriber_output_queue = asyncio.Queue()
        tm.stream = True
        tm._should_ignore_transcriber_input = lambda: False
        tm.process_transcriber_request = AsyncMock(return_value=0)
        tm._get_next_step = MagicMock(return_value="llm")
        tm._log_transcriber_connection_error = AsyncMock()
        return tm

    async def test_a_drop_keeps_listening_and_a_later_teardown_close_ends_the_loop(self):
        transcriber = _transcriber()
        tm = self._listening_tm(transcriber)
        tm.transcriber_output_queue.put_nowait(CLOSED)

        listener = asyncio.create_task(TaskManager._listen_transcriber(tm))
        await asyncio.sleep(0.05)
        assert not listener.done(), "a mid-call drop must not end the call"
        transcriber.run.assert_awaited_once()
        tm._log_transcriber_connection_error.assert_not_awaited()

        tm.tools["input"].input_stream_ended = True  # the caller hangs up
        tm.transcriber_output_queue.put_nowait({"data": "transcriber_connection_closed", "meta_info": {}})
        await asyncio.wait_for(listener, timeout=2.0)
        tm._log_transcriber_connection_error.assert_awaited_once()
        transcriber.run.assert_awaited_once()

    async def test_a_drop_past_the_cap_ends_the_call(self):
        transcriber = _transcriber()
        tm = self._listening_tm(transcriber)
        tm.single_transcriber_reconnects = TaskManager.MAX_SINGLE_TRANSCRIBER_RECONNECTS
        tm.transcriber_output_queue.put_nowait(CLOSED)

        await asyncio.wait_for(TaskManager._listen_transcriber(tm), timeout=2.0)
        tm._log_transcriber_connection_error.assert_awaited_once_with("1011 internal error")
        transcriber.run.assert_not_awaited()
