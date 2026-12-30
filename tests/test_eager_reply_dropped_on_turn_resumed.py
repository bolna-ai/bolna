"""A speculative reply that the caller talks over is never played, even when it had already finished."""

import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from websockets.protocol import State

from bolna.agent_manager.interruption_manager import InterruptionManager
from bolna.agent_manager.task_manager import TaskManager
from bolna.synthesizer.cartesia_synthesizer import CartesiaSynthesizer
from bolna.synthesizer.synthesizer_pool import SynthesizerPool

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
    tm.output_task = MagicMock()
    tm.eager_llm_task = None
    tm.eager_meta_info = None
    tm.eager_history_snapshot = None
    tm._pending_assistant_history = {}
    tm._rendered_before_failure = {}
    tm._hangup_interruptible_window = False
    tm.turn_audio_flush_claims = 0
    tm._turn_audio_flushed = asyncio.Event()
    tm._synthesis_awaiting_first_audio = True
    tm.transcriber_output_queue = asyncio.Queue()
    tm.process_transcriber_request = AsyncMock(return_value=0)
    tm._set_call_details = MagicMock()
    tm._get_next_step = MagicMock(return_value="llm")
    transcriber = SimpleNamespace(eager_end_of_turn=True, eager_eot_threshold=None, current_turn_id=1)
    synthesizer = MagicMock(stop_turn=AsyncMock(return_value=False))
    tm.tools = {"input": MagicMock(), "transcriber": transcriber, "synthesizer": synthesizer}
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
    await tm._drop_eager_reply("eager_regen_settle")
    _assert_dropped(tm, seq)


def _use_cartesia(tm):
    """Give the call a real voice on a scripted socket."""
    tm.is_sequence_id_in_current_ids = tm.interruption_manager.is_valid_sequence
    tm.conversation_start_init_ts = 0
    synth = CartesiaSynthesizer("voice-id", "voice", synthesizer_key="test", task_manager_instance=tm)
    synth.websocket = AsyncMock(state=State.OPEN)
    tm.tools["synthesizer"] = synth
    return synth


async def _speak(synth, text, sequence_id, final):
    await synth.push({"data": text, "meta_info": {"sequence_id": sequence_id, "end_of_llm_stream": final}})
    await synth.sender_task
    return synth.context_id


@pytest.mark.parametrize("final", [True, False], ids=["fully-sent", "cut-mid-text"])
async def test_late_audio_of_a_dropped_reply_never_plays_as_the_next_reply(final):
    tm = _make_tm(reply_seconds=0)
    synth = _use_cartesia(tm)
    dropped = tm.interruption_manager.get_next_sequence_id()
    dropped_context = await _speak(synth, "Old", dropped, final)
    tm.eager_meta_info = {"sequence_id": dropped}
    await tm._drop_eager_reply("eager_turn_resumed")
    assert tm._turn_audio_flushed.is_set() and tm._synthesis_awaiting_first_audio is False

    following = tm.interruption_manager.get_next_sequence_id()
    context = await _speak(synth, "New", following, True)
    assert context != dropped_context
    synth.websocket.recv.side_effect = [
        json.dumps({"context_id": dropped_context, "data": base64.b64encode(b"old").decode()}),
        json.dumps({"context_id": context, "data": base64.b64encode(b"new").decode()}),
    ]
    packet = await asyncio.wait_for(anext(synth.generate()), 1)
    assert (packet["data"], packet["meta_info"]["sequence_id"]) == (b"new", following)


@pytest.mark.parametrize("case", ["another-line-is-speaking", "queued-behind-another-line", "already-heard"])
async def test_dropping_a_reply_leaves_other_speech_alone(case):
    tm = _make_tm(reply_seconds=0)
    synth = _use_cartesia(tm)
    dropped = tm.interruption_manager.get_next_sequence_id()
    if case == "queued-behind-another-line":
        await _speak(synth, "Are you still there?", -1, True)
    await _speak(synth, "Old", dropped, True)
    if case == "another-line-is-speaking":
        await _speak(synth, "One moment please", -1, True)
    tm.tools["input"].is_audio_being_played_to_user.return_value = case == "already-heard"
    synth.handle_interruption = AsyncMock()
    tm.eager_meta_info = {"sequence_id": dropped}
    await tm._drop_eager_reply("eager_turn_resumed")
    synth.handle_interruption.assert_not_awaited()
    assert dropped not in tm.interruption_manager.sequence_ids


async def test_dropping_a_reply_that_waits_to_run_a_tool_never_runs_it():
    tm = _make_tm(reply_seconds=0)
    synth = _use_cartesia(tm)
    tm._caller_disconnected = MagicMock(return_value=False)
    tm.mark_event_meta_data = SimpleNamespace(mark_event_meta_data={})
    tm.conversation_ended = False
    tm.eager_meta_info = {"sequence_id": tm.interruption_manager.get_next_sequence_id()}
    await _speak(synth, "One moment please", tm.eager_meta_info["sequence_id"], True)
    tool = MagicMock()

    async def tool_turn():
        await TaskManager.wait_for_current_message(tm)
        tool()
        yield

    async def reply():
        # Two waits deep, as a live turn is: the cancel reaches the inner one after the flag is set.
        await asyncio.wait_for(anext(tool_turn()), 5)

    tm.eager_llm_task = task = asyncio.create_task(reply())
    await asyncio.sleep(0.01)
    await tm._drop_eager_reply("eager_turn_resumed")
    assert tm._turn_audio_flushed.is_set()
    await asyncio.wait({task}, timeout=1)
    tool.assert_not_called()


async def test_dropping_a_goodbye_keeps_the_call_open():
    tm = _make_tm(reply_seconds=0)
    tm._hangup_interruptible_window = True
    await tm._drop_eager_reply("eager_turn_resumed")
    tm._cancel_pending_hangup.assert_called_once_with()


@pytest.mark.parametrize("stopped", [True, False])
async def test_a_pool_forgets_the_open_turn_only_when_its_voice_stopped(stopped):
    voice = MagicMock(stop_turn=AsyncMock(return_value=stopped))
    pool = SimpleNamespace(synthesizers={"en": voice}, active_label="en", open_turn=["pushed"])
    assert await SynthesizerPool.stop_turn(pool, 7) is stopped
    voice.stop_turn.assert_awaited_once_with(7)
    assert pool.open_turn == ([] if stopped else ["pushed"])
