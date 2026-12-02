"""A key press during a tool call waits for the call instead of cancelling it.

Speech is held back while a tool call runs, because starting a new turn cancels the call before its
result is recorded and the LLM then re-issues it, so the side effect (a booking, a charge) runs
twice. DTMF used to skip that guard and go straight to _handle_transcriber_output. The digits must
still arrive, once the call settles, and still respect the hangup gate at that point.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from bolna.agent_manager.task_manager import TaskManager


def _tm(*, function_call_in_flight, interruptible_window=None):
    tm = TaskManager.__new__(TaskManager)
    tm.queues = {"dtmf": asyncio.Queue()}
    tm.dtmf_events = []
    tm.conversation_start_init_ts = 0
    tm.tools = {"input": MagicMock(io_provider="twilio")}
    tm.has_transfer = False
    tm.hangup_triggered = False
    tm._end_call_in_progress = False
    tm.conversation_ended = False
    tm._hangup_interruptible_window = interruptible_window
    tm.function_call_in_flight = function_call_in_flight
    tm.DTMF_TOOL_CALL_POLL_S = 0.005
    tm._TaskManager__get_updated_meta_info = lambda meta_info: {**meta_info, "sequence_id": 1}
    tm._handle_transcriber_output = AsyncMock()
    return tm


async def _listen(tm, digits):
    tm.queues["dtmf"].put_nowait(digits)
    return asyncio.create_task(tm.inject_digits_to_conversation())


async def test_digits_are_held_while_a_tool_call_runs_then_delivered():
    tm = _tm(function_call_in_flight=True)
    listener = await _listen(tm, "1234")

    await asyncio.sleep(0.05)
    tm._handle_transcriber_output.assert_not_awaited()
    assert [e["digit"] for e in tm.dtmf_events] == list("1234")  # recorded at press time

    tm.function_call_in_flight = False
    await asyncio.sleep(0.05)
    listener.cancel()
    tm._handle_transcriber_output.assert_awaited_once()
    assert tm._handle_transcriber_output.await_args.args[1].endswith("1234")


async def test_digits_go_straight_through_when_no_tool_call_runs():
    tm = _tm(function_call_in_flight=False)
    listener = await _listen(tm, "9")
    await asyncio.sleep(0.02)
    listener.cancel()
    tm._handle_transcriber_output.assert_awaited_once()


async def test_the_interruptible_goodbye_is_exempt_as_for_speech():
    tm = _tm(function_call_in_flight=True, interruptible_window=True)
    tm._end_call_in_progress = True
    listener = await _listen(tm, "1")
    await asyncio.sleep(0.02)
    listener.cancel()
    tm._handle_transcriber_output.assert_awaited_once()


async def test_a_tool_call_that_turns_into_a_hangup_drops_the_held_digits():
    """The hangup gate is checked after the wait, against the state the tool call left behind."""
    tm = _tm(function_call_in_flight=True)
    listener = await _listen(tm, "1")
    await asyncio.sleep(0.02)

    tm._end_call_in_progress = True  # the tool call was end_call
    tm._hangup_interruptible_window = False
    tm.function_call_in_flight = False
    await asyncio.sleep(0.05)
    listener.cancel()
    tm._handle_transcriber_output.assert_not_awaited()


async def test_a_stuck_tool_call_does_not_hold_the_digits_forever():
    tm = _tm(function_call_in_flight=True)
    tm.DTMF_TOOL_CALL_WAIT_S = 0.05
    listener = await _listen(tm, "1")
    await asyncio.sleep(0.15)
    listener.cancel()
    tm._handle_transcriber_output.assert_awaited_once()
