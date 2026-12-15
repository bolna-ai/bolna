"""_cancel_pending_hangup is the synchronous reset that lets a barge-in during the end_call
goodbye keep the call alive instead of disconnecting.
"""

import asyncio
import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from bolna.agent_manager.task_manager import TaskManager


def _target(llm_task=None, hangup_task=None):
    return SimpleNamespace(
        _hangup_interruptible_window=True,
        _hangup_cancelled=False,
        conversation_ended=False,
        conversation_config={"check_if_user_online": True},
        check_if_user_online=False,
        llm_task=llm_task,
        _end_call_hangup_task=hangup_task,
        _end_call_tool_call_id=None,
        conversation_history=MagicMock(),
        hangup_triggered=True,
        _end_call_in_progress=True,
        hangup_message_queued=True,
        hangup_triggered_at=123.0,
        hangup_decision_at=123.0,
        _hangup_processing=True,
        _end_of_conversation_in_progress=True,
        hangup_detail="END_CALL_TOOL",
        hangup_cancel_events=[],
        conversation_start_init_ts=0.0,
        _invalidate_response_chain=MagicMock(),
    )


async def _forever():
    await asyncio.sleep(100)


async def test_resets_every_hangup_flag():
    tm = _target()
    TaskManager._cancel_pending_hangup(tm)

    assert tm._hangup_interruptible_window is False
    assert tm.hangup_triggered is False
    assert tm._end_call_in_progress is False
    assert tm.hangup_message_queued is False
    assert tm.hangup_triggered_at is None
    assert tm.hangup_decision_at is None
    assert tm._hangup_processing is False
    assert tm._end_of_conversation_in_progress is False
    assert tm.hangup_detail is None


async def test_cancels_goodbye_and_detached_hangup_tasks():
    llm_task = asyncio.ensure_future(_forever())
    hangup_task = asyncio.ensure_future(_forever())
    await asyncio.sleep(0)  # let both start running

    tm = _target(llm_task=llm_task, hangup_task=hangup_task)
    TaskManager._cancel_pending_hangup(tm)

    assert tm.llm_task is None
    assert tm._end_call_hangup_task is None

    for t in (llm_task, hangup_task):
        try:
            await t
        except asyncio.CancelledError:
            pass
    assert llm_task.cancelled()
    assert hangup_task.cancelled()


async def test_marks_the_hangup_cancelled_so_end_call_bails_out():
    # The end_call branch re-checks this; task cancellation alone does not stop it.
    tm = _target()
    TaskManager._cancel_pending_hangup(tm)
    assert tm._hangup_cancelled is True


async def test_does_not_mark_cancelled_once_conversation_ended():
    tm = _target()
    tm.conversation_ended = True
    TaskManager._cancel_pending_hangup(tm)
    assert tm._hangup_cancelled is False


async def test_drops_the_response_chain_so_the_closing_turn_context_does_not_linger():
    tm = _target()
    TaskManager._cancel_pending_hangup(tm)
    tm._invalidate_response_chain.assert_called_once()


async def test_restores_the_user_online_check_on_resume():
    tm = _target()
    TaskManager._cancel_pending_hangup(tm)
    assert tm.check_if_user_online is True


async def test_noop_once_conversation_ended():
    hangup_task = asyncio.ensure_future(_forever())
    await asyncio.sleep(0)
    tm = _target(hangup_task=hangup_task)
    tm.conversation_ended = True

    TaskManager._cancel_pending_hangup(tm)

    assert tm._hangup_interruptible_window is False
    assert tm.hangup_triggered is True
    assert tm._end_call_hangup_task is hangup_task
    assert not hangup_task.cancelled()
    hangup_task.cancel()
    await asyncio.gather(hangup_task, return_exceptions=True)


async def test_never_cancels_the_current_task():
    current = asyncio.current_task()
    tm = _target(llm_task=current, hangup_task=current)
    TaskManager._cancel_pending_hangup(tm)
    assert not current.cancelled()


def goodbye_target(monkeypatch):
    monkeypatch.setattr("bolna.agent_manager.task_manager.convert_to_request_log", lambda *a, **k: None)
    tm = TaskManager.__new__(TaskManager)
    tm.check_if_user_online = True
    tm.interruptible_hangup_message = True
    tm._hangup_interruptible_window = False
    tm._hangup_cancelled = False
    tm._end_call_in_progress = False
    tm._end_call_hangup_task = None
    tm.tools = {}
    tm.run_id = "run"
    tm.llm_latencies = SimpleNamespace(turn_latencies=[])
    tm.conversation_start_init_ts = 0.0
    tm.conversation_history = MagicMock()
    tm._enter_hangup_state = MagicMock()
    return tm


def end_call(tm, textual_response):
    return TaskManager._TaskManager__execute_function_call(
        tm,
        url=None,
        method=None,
        param=None,
        api_token=None,
        headers=None,
        model_args=None,
        meta_info={"turn_id": 1, "response_uid": "u"},
        next_step="synthesizer",
        called_fun="end_call",
        textual_response=textual_response,
        model_response=None,
        tool_call_id="tc",
    )


async def test_window_closes_even_when_the_goodbye_raises(monkeypatch):
    # A latched-open window disables the function_call_in_flight defer for the rest of the call.
    tm = goodbye_target(monkeypatch)
    tm.wait_for_current_message = AsyncMock(side_effect=RuntimeError("tts died mid-goodbye"))

    await end_call(tm, "Goodbye!")
    # The goodbye plays out in its own task, where the failure lands.
    await asyncio.gather(tm._end_call_hangup_task, return_exceptions=True)

    assert tm._hangup_interruptible_window is False


async def test_window_closes_when_the_goodbye_cannot_be_generated(monkeypatch):
    tm = goodbye_target(monkeypatch)
    tm.llm_config = {"model": "m"}
    tm._spawn_followup_meta_info = MagicMock(return_value={})
    tm._TaskManager__do_llm_generation = AsyncMock(side_effect=asyncio.TimeoutError())

    with pytest.raises(asyncio.TimeoutError):
        await end_call(tm, None)

    assert tm._hangup_interruptible_window is False
    assert tm._end_call_hangup_task is None, "no goodbye was spoken, so none may play out and hang up"


def _cleanup_target():
    """A TaskManager with just enough wired up to run the real __cleanup_downstream_tasks."""
    tm = TaskManager.__new__(TaskManager)
    tm._hangup_interruptible_window = True
    tm._hangup_cancelled = False
    tm.conversation_ended = False
    tm.conversation_config = {"check_if_user_online": True}
    tm.check_if_user_online = False
    tm._end_call_hangup_task = None
    tm._end_call_tool_call_id = None
    tm.conversation_history = MagicMock()
    tm.hangup_triggered = True
    tm._end_call_in_progress = True
    tm.hangup_message_queued = True
    tm.hangup_triggered_at = 1.0
    tm.hangup_decision_at = 1.0
    tm._hangup_processing = True
    tm._end_of_conversation_in_progress = True
    tm.hangup_detail = "END_CALL_TOOL"
    tm.hangup_cancel_events = []
    tm.conversation_start_init_ts = 0.0

    tm._cancel_in_flight_llm_response = MagicMock()
    tm.regen_settle_armed = MagicMock(return_value=False)
    tm.regen_settle_payload = None
    tm.sync_history = AsyncMock()
    tm._drop_all_staged_assistant_history = MagicMock()
    tm.response_in_pipeline = True
    tm._synthesis_awaiting_first_audio = True
    tm.output_task = None
    tm.eager_llm_task = None
    tm.first_message_task = None
    tm.synthesizer_tasks = []
    tm.started_transmitting_audio = True
    tm.last_transmitted_timestamp = 0
    tm.buffered_output_queue = asyncio.Queue()
    tm._turn_audio_flushed = asyncio.Event()

    tm.interruption_manager = MagicMock()
    tm.mark_event_meta_data = MagicMock()
    tm.mark_event_meta_data.fetch_cleared_mark_event_data = MagicMock(return_value={})
    tm.voicemail_handler = SimpleNamespace(cancel_task=lambda: None)

    output = SimpleNamespace(handle_interruption=AsyncMock())
    synth = SimpleNamespace(
        handle_interruption=AsyncMock(), flush_synthesizer_stream=AsyncMock(), abandon_open_turn=MagicMock()
    )
    inp = SimpleNamespace(
        welcome_message_played=MagicMock(return_value=True),
        reset_response_heard_by_user=MagicMock(),
        is_welcome_message_played=True,
        is_audio_being_played_to_user=MagicMock(return_value=False),
    )
    tm.tools = {"output": output, "synthesizer": synth, "input": inp}
    tm._TaskManager__process_output_loop = AsyncMock()
    return tm


async def test_cleanup_cancels_goodbye_before_it_can_rearm_the_disconnect():
    # The goodbye must be cancelled before this cleanup's first await, or it resumes and
    # arms the disconnect anyway.
    tm = _cleanup_target()
    tm._rearmed = False

    async def _goodbye_that_would_rearm():
        for _ in range(10):
            await asyncio.sleep(0)
        tm._rearmed = True

    goodbye = asyncio.ensure_future(_goodbye_that_would_rearm())
    tm.llm_task = goodbye
    await asyncio.sleep(0)  # let the goodbye task start and park

    await TaskManager._TaskManager__cleanup_downstream_tasks(tm)
    await asyncio.gather(goodbye, return_exceptions=True)

    assert goodbye.cancelled()
    assert tm._rearmed is False, "goodbye task resumed and armed the disconnect after the barge-in"
    assert tm.hangup_triggered is False
    assert tm._end_call_in_progress is False
    assert tm._hangup_interruptible_window is False


async def test_records_each_cancel_for_observability():
    tm = _target()
    TaskManager._cancel_pending_hangup(tm)
    assert len(tm.hangup_cancel_events) == 1
    assert tm.hangup_cancel_events[0]["ts_ms"] > 0


async def test_committed_disconnect_records_no_cancel():
    tm = _target()
    tm.conversation_ended = True
    TaskManager._cancel_pending_hangup(tm)
    assert tm.hangup_cancel_events == []
