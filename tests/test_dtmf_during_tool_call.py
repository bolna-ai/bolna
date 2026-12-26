"""DTMF input while a tool call is in flight: the guard, its exemptions.

The issue: a key press during a running tool call started a new turn, which
cancelled the in-flight call before its result was recorded - so the LLM
re-emitted the same tool and the side effect ran twice. The DTMF loop now
holds such presses back, with exemptions for the interruptible goodbye and
the transfer flow, where a key press must still reach the LLM."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

from bolna.agent_manager.task_manager import TaskManager


def _tm(function_call_in_flight, interruptible_window, has_transfer=False):
    tm = TaskManager.__new__(TaskManager)
    tm.queues = {"dtmf": asyncio.Queue()}
    tm.dtmf_events = []
    tm.conversation_start_init_ts = 0
    tm.tools = {"input": MagicMock(io_provider="plivo")}
    tm.has_transfer = has_transfer
    tm.hangup_triggered = False
    tm._end_call_in_progress = False
    tm.conversation_ended = False
    tm._hangup_interruptible_window = interruptible_window
    tm.function_call_in_flight = function_call_in_flight
    tm.interruption_manager = MagicMock()
    tm._TaskManager__get_updated_meta_info = lambda meta_info: {**meta_info, "sequence_id": 1}
    tm._handle_transcriber_output = AsyncMock()
    return tm


async def _press(tm, digits):
    tm.queues["dtmf"].put_nowait(digits)
    listener = asyncio.create_task(tm.inject_digits_to_conversation())
    await asyncio.sleep(0.01)
    listener.cancel()


async def test_a_key_press_during_a_running_tool_call_is_deferred_not_double_executed():
    tm = _tm(function_call_in_flight=True, interruptible_window=False)
    await _press(tm, "1")

    # the press must not start a turn: the in-flight tool's result is still
    # recorded, so the LLM cannot re-emit the same tool
    tm._handle_transcriber_output.assert_not_awaited()
    assert [e["digit"] for e in tm.dtmf_events] == ["1"]  # still recorded
    tm.interruption_manager.on_user_speech_ended.assert_called_once()


async def test_a_key_press_reaches_the_llm_once_the_tool_call_resolves():
    tm = _tm(function_call_in_flight=False, interruptible_window=False)
    await _press(tm, "1")

    tm._handle_transcriber_output.assert_awaited_once()
    args, _ = tm._handle_transcriber_output.await_args
    assert args[0] == "llm"
    assert args[1] == "dtmf_number: 1"
    assert args[2]["origin"] == "dtmf"


async def test_a_key_press_during_a_transfer_still_reaches_the_llm_even_with_a_tool_in_flight():
    tm = _tm(function_call_in_flight=True, interruptible_window=False, has_transfer=True)
    await _press(tm, "1")

    tm._handle_transcriber_output.assert_awaited_once()


async def test_a_key_press_interrupts_an_interruptible_goodbye_even_with_a_tool_in_flight():
    tm = _tm(function_call_in_flight=True, interruptible_window=True)
    await _press(tm, "1")

    tm._handle_transcriber_output.assert_awaited_once()
