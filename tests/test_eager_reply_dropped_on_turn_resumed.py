"""A speculative reply that the caller talks over is never played, even when it had already finished."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from bolna.agent_manager.interruption_manager import InterruptionManager
from bolna.agent_manager.task_manager import TaskManager

_META = {"io": "plivo", "request_id": "req-1"}
_EAGER = {"data": {"type": "eager_end_of_turn", "content": "hello no no", "confidence": None}, "meta_info": _META}
_RESUMED = {"data": {"type": "turn_resumed"}, "meta_info": _META}


def _make_tm(reply_seconds):
    """A task manager whose speculative reply stages its history, then takes reply_seconds to finish."""
    tm = MagicMock()
    tm._collecting_welcome_speech = False
    tm.hangup_triggered = False
    tm._end_call_in_progress = False
    tm.has_transfer = False
    tm.stream = True
    tm.history = []
    tm.response_in_pipeline = False
    tm.function_call_in_flight = False
    tm.tool_answer_pending = False
    tm.output_task = MagicMock()
    tm.eager_llm_task = None
    tm.eager_meta_info = None
    tm.eager_history_snapshot = None
    tm._pending_assistant_history = {}
    tm._rendered_before_failure = {}
    tm.transcriber_output_queue = asyncio.Queue()
    tm.process_transcriber_request = AsyncMock(return_value=0)
    tm._set_call_details = MagicMock()
    tm._get_next_step = MagicMock(return_value="llm")
    transcriber = SimpleNamespace(eager_end_of_turn=True, eager_eot_threshold=None, current_turn_id=1)
    tm.tools = {"input": MagicMock(), "transcriber": transcriber}
    tm.tools["input"].welcome_message_played = MagicMock(return_value=True)
    tm.tools["input"].is_audio_being_played_to_user = MagicMock(return_value=False)
    tm.interruption_manager = InterruptionManager(number_of_words_for_interruption=2)
    tm.regen_settle_armed = MagicMock(return_value=False)
    tm.task_config = {"tools_config": {"transcriber": {"provider": "bolna"}}}
    tm._TaskManager__get_updated_meta_info = MagicMock(
        side_effect=lambda m: {**m, "sequence_id": tm.interruption_manager.get_next_sequence_id()}
    )

    async def reply(packet):
        seq = packet["meta_info"]["sequence_id"]
        tm._pending_assistant_history[seq] = {"turn_id": 1, "response_uid": "r-1"}
        await asyncio.sleep(reply_seconds)

    tm._run_llm_task = AsyncMock(side_effect=reply)
    for name in (
        "_should_ignore_transcriber_input",
        "_listen_transcriber",
        "_drop_eager_reply",
        "_retire_dropped_response",
        "_drop_staged_assistant_history",
    ):
        setattr(tm, name, getattr(TaskManager, name).__get__(tm, TaskManager))
    return tm


async def _eager_then_resumed(tm):
    """The caller pauses (eager end of turn), the reply runs, then the caller goes on talking."""
    listener = asyncio.create_task(tm._listen_transcriber())
    await tm.transcriber_output_queue.put(_EAGER)
    await asyncio.sleep(0.05)
    eager_task = tm.eager_llm_task
    seq = tm._run_llm_task.call_args.args[0]["meta_info"]["sequence_id"]
    await tm.transcriber_output_queue.put(_RESUMED)
    await asyncio.sleep(0.05)
    listener.cancel()
    return eager_task, seq


def _assert_dropped(tm, seq):
    assert seq not in tm.interruption_manager.sequence_ids
    assert tm.interruption_manager.get_audio_send_status(seq) == "BLOCK"
    assert seq not in tm._pending_assistant_history
    assert tm.history == []
    assert tm.eager_llm_task is None and tm.eager_meta_info is None


async def test_a_finished_speculative_reply_is_blocked_when_the_caller_resumes():
    tm = _make_tm(reply_seconds=0)
    eager_task, seq = await _eager_then_resumed(tm)
    assert eager_task.done() and not eager_task.cancelled()  # it finished before the caller went on
    _assert_dropped(tm, seq)


async def test_a_running_speculative_reply_is_cancelled_and_blocked_when_the_caller_resumes():
    tm = _make_tm(reply_seconds=5)
    eager_task, seq = await _eager_then_resumed(tm)
    assert eager_task.cancelled()
    _assert_dropped(tm, seq)


async def test_dropping_a_finished_reply_for_a_regen_blocks_its_audio():
    tm = _make_tm(reply_seconds=0)
    seq = tm.interruption_manager.get_next_sequence_id()
    tm._pending_assistant_history[seq] = {"turn_id": 1, "response_uid": "r-1"}
    tm.eager_meta_info = {"sequence_id": seq}
    tm.eager_llm_task = asyncio.create_task(asyncio.sleep(0))
    await tm.eager_llm_task
    tm._drop_eager_reply("eager_regen_settle")
    _assert_dropped(tm, seq)
