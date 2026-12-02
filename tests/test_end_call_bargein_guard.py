"""A barge-in must not resurrect the conversation once end_call has fired.

_end_call_in_progress is set the instant the tool fires, before the goodbye is generated, and
_listen_transcriber drops user speech while a hangup or end_call actuation is underway.
Otherwise a barge-in cancels the turn task before the disconnect runs, hangup_triggered is
never set, and the agent loops goodbyes until the caller drops.
"""

import asyncio
import pytest
import inspect
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock


from bolna.agent_manager.task_manager import TaskManager


def _ignore(
    hangup_triggered,
    end_call_in_progress,
    has_transfer=False,
    conversation_ended=False,
    interruptible_window=False,
):
    fake = SimpleNamespace(
        hangup_triggered=hangup_triggered,
        _end_call_in_progress=end_call_in_progress,
        has_transfer=has_transfer,
        conversation_ended=conversation_ended,
        _hangup_interruptible_window=interruptible_window,
    )
    return TaskManager._should_ignore_transcriber_input(fake)


def test_ignores_input_during_end_call_actuation():
    # end_call fired but hangup_triggered not yet set (goodbye still generating).
    assert _ignore(hangup_triggered=False, end_call_in_progress=True) is True


def test_ignores_input_after_hangup_locked():
    assert _ignore(hangup_triggered=True, end_call_in_progress=False) is True


def test_processes_input_during_normal_conversation():
    assert _ignore(hangup_triggered=False, end_call_in_progress=False) is False


def test_interruptible_window_lets_input_through_despite_hangup():
    # Toggle on: a barge-in during the goodbye must reach the interruption path.
    assert _ignore(hangup_triggered=True, end_call_in_progress=True, interruptible_window=True) is False


@pytest.mark.parametrize(
    "hangup,end_call,transfer,ended,window,expected",
    [
        # nothing underway: input always flows, window is irrelevant
        (False, False, False, False, False, False),
        (False, False, False, False, True, False),
        (False, False, False, True, False, False),
        # hangup underway, no window: the pre-existing lockout
        (True, False, False, False, False, True),
        (False, True, False, False, False, True),
        (True, True, False, False, False, True),
        # interruptible goodbye: the only combination that lets speech through mid-hangup
        (True, True, False, False, True, False),
        (True, False, False, False, True, False),
        # a committed disconnect always wins over the window
        (True, True, False, True, True, True),
        # a transfer is never interruptible, even with the window open
        (False, False, True, False, False, True),
        (False, False, True, False, True, True),
        (True, True, True, False, True, True),
    ],
)
def test_ignore_transcriber_input_truth_table(hangup, end_call, transfer, ended, window, expected):
    assert (
        _ignore(
            hangup_triggered=hangup,
            end_call_in_progress=end_call,
            has_transfer=transfer,
            conversation_ended=ended,
            interruptible_window=window,
        )
        is expected
    )


def test_ended_conversation_ignores_input_even_in_window():
    # Once the disconnect has committed, the window no longer matters.
    assert (
        _ignore(hangup_triggered=True, end_call_in_progress=True, interruptible_window=True, conversation_ended=True)
        is True
    )


# An interim transcript that crosses the interruption threshold. In the real
# call this is what fired "Condition for interruption hit" -> __cleanup_downstream_tasks
# -> "Cancelling LLM Task", killing the in-flight end_call handler.
_INTERIM_BARGEIN = {
    "data": {"type": "interim_transcript_received", "content": "कोई order ही नहीं"},
    "meta_info": {"io": "plivo", "sequence_id": 2},
}


def _make_tm(
    *, end_call_in_progress, hangup_triggered, function_call_in_flight=False, hangup_interruptible_window=False
):
    tm = MagicMock()
    tm.hangup_triggered = hangup_triggered
    tm._end_call_in_progress = end_call_in_progress
    tm.function_call_in_flight = function_call_in_flight
    tm.has_transfer = False
    tm.conversation_ended = False
    tm._hangup_interruptible_window = hangup_interruptible_window
    tm.stream = True
    tm.response_in_pipeline = False
    tm.transcriber_output_queue = asyncio.Queue()
    tm.process_transcriber_request = AsyncMock(return_value=0)
    tm._set_call_details = MagicMock()
    tm._get_next_step = MagicMock(return_value="llm")
    tm.tools = {"input": MagicMock(), "transcriber": MagicMock()}
    tm.tools["input"].welcome_message_played = MagicMock(return_value=True)
    tm.conversation_history.is_duplicate_user = MagicMock(return_value=False)
    tm.conversation_history.repeats_last_user_turn = MagicMock(return_value=False)
    tm.interruption_manager.should_trigger_interruption = MagicMock(return_value=True)
    tm._TaskManager__cleanup_downstream_tasks = AsyncMock()
    tm._end_call_on_component_error = AsyncMock()
    tm.task_config = {"tools_config": {"transcriber": {"provider": "deepgram"}}}
    tm._should_ignore_transcriber_input = TaskManager._should_ignore_transcriber_input.__get__(tm, TaskManager)
    tm._listen_transcriber = TaskManager._listen_transcriber.__get__(tm, TaskManager)
    return tm


async def _drive_with_bargein(tm):
    await tm.transcriber_output_queue.put(_INTERIM_BARGEIN)
    try:
        await asyncio.wait_for(tm._listen_transcriber(), timeout=0.3)
    except asyncio.TimeoutError:
        pass


async def test_bargein_does_not_cancel_turn_during_end_call():
    tm = _make_tm(end_call_in_progress=True, hangup_triggered=False)
    await _drive_with_bargein(tm)
    tm._set_call_details.assert_not_called()
    tm._TaskManager__cleanup_downstream_tasks.assert_not_called()


async def test_bargein_cancels_turn_during_normal_conversation():
    tm = _make_tm(end_call_in_progress=False, hangup_triggered=False)
    await _drive_with_bargein(tm)
    tm._TaskManager__cleanup_downstream_tasks.assert_awaited_once()


async def test_bargein_does_not_cancel_turn_during_tool_call():
    # A tool call is in flight: interim barge-in must be deferred, else the call is
    # cancelled before its result is recorded and the pre-call filler loops.
    tm = _make_tm(end_call_in_progress=False, hangup_triggered=False, function_call_in_flight=True)
    await _drive_with_bargein(tm)
    tm._TaskManager__cleanup_downstream_tasks.assert_not_called()


async def test_bargein_cancels_turn_during_interruptible_goodbye():
    # Toggle on: mid-goodbye the end_call tool is in flight and hangup is triggered, yet the
    # barge-in must reach cleanup so the pending hangup is cancelled and the call resumes.
    tm = _make_tm(
        end_call_in_progress=True,
        hangup_triggered=True,
        function_call_in_flight=True,
        hangup_interruptible_window=True,
    )
    await _drive_with_bargein(tm)
    tm._TaskManager__cleanup_downstream_tasks.assert_awaited_once()


class TestSourceGuards:
    """Catch accidental removal of the wiring that closes the barge-in race."""

    def test_end_call_branch_sets_in_progress_flag(self):
        src = inspect.getsource(TaskManager._TaskManager__execute_function_call)
        assert "__open_goodbye()" in src, "end_call branch must open the goodbye before generating it"
        opener = inspect.getsource(TaskManager._TaskManager__open_goodbye)
        assert "_end_call_in_progress = True" in opener, (
            "opening a goodbye must set _end_call_in_progress before the goodbye is generated"
        )

    def test_listen_transcriber_uses_the_guard(self):
        src = inspect.getsource(TaskManager._listen_transcriber)
        assert "_should_ignore_transcriber_input" in src, (
            "_listen_transcriber must drop user speech while a hangup/end_call actuation is underway"
        )

    def test_end_call_branch_opens_window(self):
        opener = inspect.getsource(TaskManager._TaskManager__open_goodbye)
        assert "_hangup_interruptible_window = bool(self.interruptible_hangup_message)" in opener, (
            "opening a goodbye must open the interruptible window when the toggle is on"
        )

    def test_end_call_branch_bails_out_when_cancelled(self):
        src = inspect.getsource(TaskManager._TaskManager__execute_function_call)
        assert "__detach_goodbye_hangup(" in src, "end_call branch must commit through the shared goodbye step"
        detach = inspect.getsource(TaskManager._TaskManager__detach_goodbye_hangup)
        assert "__hang_up_after_goodbye(" in detach, "the detached goodbye must run the shared goodbye step"
        step = inspect.getsource(TaskManager._TaskManager__hang_up_after_goodbye)
        assert "_hangup_cancelled" in step, (
            "the goodbye step must re-check _hangup_cancelled after its playout wait, or a barge-in "
            "that rescued the call still gets disconnected"
        )

    def test_cleanup_cancels_pending_hangup(self):
        src = inspect.getsource(TaskManager._TaskManager__cleanup_downstream_tasks)
        assert "_cancel_pending_hangup" in src, (
            "__cleanup_downstream_tasks must cancel the pending hangup when the window is open"
        )
