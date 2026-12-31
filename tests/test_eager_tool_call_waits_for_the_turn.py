"""An early reply runs its tool only once the caller's turn is over, and never when the caller goes on."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bolna.agent_manager.interruption_manager import InterruptionManager
from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.conversation_history import ConversationHistory
from bolna.llms.types import FunctionCallPayload, LLMStreamChunk
from tests.test_llm_turn_rows import streaming_task_manager

_META = {"io": "plivo", "request_id": "req-1"}


def _event(kind, **data):
    return {"data": {"type": kind, "content": "book it", **data}, "meta_info": dict(_META)}


def _make_tm():
    """A real listener and hold around an early reply that goes straight to its tool."""
    tm = MagicMock(
        _collecting_welcome_speech=False,
        stream=True,
        history=[],
        response_in_pipeline=False,
        function_call_in_flight=False,
        tool_answer_pending=False,
        _hangup_interruptible_window=False,
        llm_task=None,
        eager_llm_task=None,
        eager_meta_info=None,
        eager_history_snapshot=None,
        hangup_triggered=False,
        conversation_ended=False,
    )
    tm.voicemail_handler.detected = False
    tm.transcriber_output_queue = asyncio.Queue()
    for name in ("process_transcriber_request", "_maybe_update_tts_language", "_report_component_health"):
        setattr(tm, name, AsyncMock(return_value=0))
    tm.language_detector.collect_transcript = AsyncMock()
    tm._should_ignore_transcriber_input.return_value = False
    tm.regen_settle_armed.return_value = False
    tm._get_next_step.return_value = "llm"
    transcriber = SimpleNamespace(eager_end_of_turn=True, eager_eot_threshold=None, current_turn_id=1)
    synthesizer = MagicMock(stop_turn=AsyncMock())
    tm.tools = {"input": MagicMock(), "transcriber": transcriber, "synthesizer": synthesizer}
    tm.tools["input"].is_audio_being_played_to_user.return_value = False
    tm.interruption_manager = InterruptionManager(number_of_words_for_interruption=3)
    tm._TaskManager__get_updated_meta_info = lambda meta: {
        **meta,
        "sequence_id": tm.interruption_manager.get_next_sequence_id(),
    }
    for name in (
        "_listen_transcriber",
        "_eager_tool_may_run",
        "_adopt_eager_reply",
        "_keep_eager_reply",
        "_drop_eager_reply",
        "_retire_dropped_response",
    ):
        setattr(tm, name, getattr(TaskManager, name).__get__(tm, TaskManager))

    async def reply(packet):
        if await tm._eager_tool_may_run(packet["meta_info"]):
            tm.tool()

    tm._run_llm_task = reply
    return tm


async def _run(tm, *events, before=lambda tm: None, hold_s=0.05):
    """The caller pauses, the early reply reaches its tool, then the given events arrive. Waits past the hold's limit."""
    listener = asyncio.create_task(tm._listen_transcriber())
    with (
        patch("bolna.agent_manager.task_manager.convert_to_request_log"),
        patch("bolna.agent_manager.task_manager.EAGER_TOOL_HOLD_MAX_S", hold_s),
    ):
        await tm.transcriber_output_queue.put(_event("eager_end_of_turn", confidence=None))
        await asyncio.sleep(0.01)
        tm.tool.assert_not_called()
        before(tm)
        for event in events:
            await tm.transcriber_output_queue.put(event)
        await asyncio.sleep(0.02)
        ran_on_settling = tm.tool.called
        await asyncio.sleep(0.06)
    assert not listener.done()
    listener.cancel()
    return ran_on_settling


async def test_the_tool_runs_once_the_turn_is_final():
    tm = _make_tm()
    assert await _run(tm, _event("transcript", was_eager=True))
    tm.tool.assert_called_once_with()


async def test_the_tool_never_runs_when_the_caller_goes_on():
    tm = _make_tm()
    await _run(tm, _event("turn_resumed"))
    tm.tool.assert_not_called()


async def test_a_final_too_short_to_interrupt_still_releases_the_tool():
    def audio_starts(tm):
        tm.tools["input"].is_audio_being_played_to_user.return_value = True

    tm = _make_tm()
    assert await _run(tm, _event("transcript", was_eager=True), before=audio_starts)
    tm.tool.assert_called_once_with()
    # The reply left the early slot, so a later pause cannot cancel it or roll its history back.
    assert (tm.eager_llm_task, tm.eager_history_snapshot) == (None, None)


@pytest.mark.parametrize("audio_playing", [True, False])
async def test_a_second_tool_never_runs_beside_one_in_flight(audio_playing):
    def tool_in_flight(tm):
        tm.function_call_in_flight = True
        tm.tools["input"].is_audio_being_played_to_user.return_value = audio_playing

    tm = _make_tm()
    tm.llm_task = running = MagicMock()
    await _run(tm, _event("transcript", was_eager=True), before=tool_in_flight)
    tm.tool.assert_not_called()
    assert tm.llm_task is running
    assert tm.eager_history_snapshot is None


@pytest.mark.parametrize("call_ended", [False, True])
async def test_a_turn_that_is_never_settled_runs_the_tool_only_on_a_live_call(call_ended):
    tm = _make_tm()
    assert not await _run(tm, before=lambda tm: setattr(tm, "conversation_ended", call_ended))
    assert tm.tool.call_count == (0 if call_ended else 1)


def _beside_a_tool(answer_pending):
    tm = _make_tm()
    tm.conversation_history = MagicMock()
    tm._handle_transcriber_output = AsyncMock()
    tm.function_call_in_flight = True
    tm.tool_answer_pending = answer_pending
    return tm


async def test_no_early_reply_starts_beside_a_running_tool_and_its_words_are_kept():
    tm = _beside_a_tool(answer_pending=True)
    tm.llm_task = running = MagicMock()
    await _run(tm, _event("transcript", was_eager=True))
    tm.tool.assert_not_called()
    tm._handle_transcriber_output.assert_not_called()
    assert (tm.eager_llm_task, tm.llm_task) == (None, running)
    assert [call.args for call in tm.conversation_history.append_user.call_args_list] == [("book it",)]


@pytest.mark.parametrize("answer_pending", [True, False], ids=["paused-during-the-tool", "paused-during-the-follow-up"])
async def test_words_that_end_after_the_follow_up_began_start_a_turn(answer_pending):
    tm = _beside_a_tool(answer_pending)
    await _run(tm, _event("transcript", was_eager=True), before=lambda tm: setattr(tm, "tool_answer_pending", False))
    assert tm.eager_llm_task is None
    assert tm._handle_transcriber_output.await_args.args[1] == "book it"
    tm.conversation_history.append_user.assert_not_called()


async def test_a_turn_is_not_answered_with_the_early_reply_of_an_earlier_one():
    tm = _make_tm()
    tm._handle_transcriber_output = AsyncMock()

    def next_turn_is_skipped(tm):
        tm.eager_history_snapshot = None

    await _run(tm, _event("transcript", content="what is the fee", was_eager=True), before=next_turn_is_skipped)
    assert tm._handle_transcriber_output.await_args.args[1] == "what is the fee"


async def test_an_early_reply_already_holding_the_words_does_not_record_them_twice():
    tm = _make_tm()
    tm.conversation_history = MagicMock()
    await _run(tm, _event("transcript", was_eager=True), before=lambda tm: setattr(tm, "function_call_in_flight", True))
    assert [row["content"] for row in tm.history] == ["book it"]
    tm.conversation_history.append_user.assert_not_called()


def test_a_tool_result_stays_with_its_call_when_the_caller_speaks_meanwhile():
    calls = [{"id": f"call-{n}", "type": "function", "function": {"name": "book", "arguments": "{}"}} for n in (1, 2)]
    history = ConversationHistory()
    history.append_user("book it")
    history.append_assistant("One moment.", turn_id=1)
    history.append_user("okay")
    history.attach_tool_calls_to_turn(1, calls)
    history.append_tool_result("call-1", "booked")
    history.append_tool_result("call-2", "sent")
    assert [row["content"] for row in history.get_copy()] == ["book it", "One moment.", "booked", "sent", "okay"]


async def test_a_cancel_right_after_the_release_stops_the_tool():
    tm = _make_tm()
    tm.eager_meta_info = {"sequence_id": 1}
    tm.eager_tool_allowed = asyncio.get_running_loop().create_future()
    tm.eager_llm_task = held = asyncio.create_task(tm._run_llm_task({"meta_info": {"sequence_id": 1}}))
    await asyncio.sleep(0.01)
    tm._adopt_eager_reply()
    held.cancel()
    await asyncio.wait({held})
    tm.tool.assert_not_called()


@pytest.mark.parametrize("early", [True, False], ids=["early-reply", "ordinary-reply"])
async def test_a_generation_holds_only_an_early_replys_tool(early):
    async def generate(messages, synthesize=True, meta_info=None, **kwargs):
        yield LLMStreamChunk(data=FunctionCallPayload(called_fun="book"), end_of_stream=False, is_function_call=True)

    tm = streaming_task_manager(generate)
    tm.function_call_in_flight = False
    tm._TaskManager__execute_function_call = AsyncMock()
    tm.eager_tool_allowed = asyncio.get_running_loop().create_future()
    meta_info = {"llm_start_time": time.time(), "sequence_id": 4, "turn_id": 4, "_non_fatal_errors": []}
    tm.eager_meta_info = {"sequence_id": 4 if early else 5}
    generation = asyncio.create_task(
        tm._TaskManager__do_llm_generation_impl([{"role": "user", "content": "book it"}], meta_info, "synthesizer")
    )
    await asyncio.sleep(0.02)
    assert tm._TaskManager__execute_function_call.await_count == (0 if early else 1)
    # A held tool is not in flight yet: the final has to start the turn, not be deferred behind it.
    assert tm.function_call_in_flight is False
    tm.eager_tool_allowed.set_result(True)
    await asyncio.wait_for(generation, 1)
    tm._TaskManager__execute_function_call.assert_awaited_once()


async def test_the_answer_is_pending_from_the_request_until_the_follow_up():
    async def generate(messages, synthesize=True, meta_info=None, **kwargs):
        call = FunctionCallPayload(
            called_fun="book", url="https://api.example.com/book", method="POST", tool_call_id="1"
        )
        yield LLMStreamChunk(data=call, end_of_stream=False, is_function_call=True)

    tm = streaming_task_manager(generate)
    tm.kwargs, tm.context_data, tm.conversation_config = {}, None, {}
    tm.function_tool_api_call_details, tm.run_id, tm._pending_user_input = [], "run-1", None
    tm.conversation_history = ConversationHistory()
    tm._TaskManager__get_updated_meta_info = dict
    tm._TaskManager__is_graph_agent = lambda: False
    tm.wait_for_current_message = AsyncMock()
    tm._caller_disconnected = lambda: False
    pending = {}

    async def request(**kwargs):
        pending["request"] = tm.tool_answer_pending
        return {"body": "booked", "status_code": 200}

    async def follow_up(messages, *args, **kwargs):
        pending["follow-up"] = tm.tool_answer_pending

    tm.generate_followup = follow_up
    meta_info = {"llm_start_time": time.time(), "sequence_id": 4, "turn_id": 4, "_non_fatal_errors": []}
    with (
        patch("bolna.agent_manager.task_manager.trigger_api", request),
        patch("bolna.agent_manager.task_manager.convert_to_request_log"),
    ):
        await tm._TaskManager__do_llm_generation_impl(
            [{"role": "user", "content": "book it"}], meta_info, "synthesizer", should_trigger_function_call=True
        )
    assert pending == {"request": True, "follow-up": False}


@pytest.mark.parametrize("answers_tool", [True, False], ids=["tool", "language-switch"])
def test_only_a_tools_own_follow_up_ends_the_wait_for_its_answer(answers_tool):
    tm = MagicMock(tool_answer_pending=True, _pending_user_input=None, _TaskManager__get_updated_meta_info=dict)
    TaskManager._spawn_followup_meta_info(tm, {"turn_id": 1}, answers_tool=answers_tool)
    assert tm.tool_answer_pending is not answers_tool


@pytest.mark.parametrize("spoke", [True, False], ids=["caller-spoke", "caller-quiet"])
async def test_a_wait_message_repeats_only_for_a_caller_who_spoke_while_the_tool_ran(spoke):
    tm = _beside_a_tool(answer_pending=True)
    tm._pending_user_input = None
    tm._last_spoken_assistant, tm._last_spoken_user_input = (1, "One moment."), None
    tm._pending_assistant_history, tm._blocked_sequences, tm._sent_audio_sequences = {}, set(), set()
    await _run(tm, *[_event("transcript", was_eager=True)] * spoke)
    tm._TaskManager__get_updated_meta_info = lambda meta: {**meta, "turn_id": 2, "sequence_id": 2}
    follow_up = TaskManager._spawn_followup_meta_info(tm, {"turn_id": 1, "sequence_id": 1})
    TaskManager._stage_assistant_history(tm, follow_up, "One moment.")
    assert TaskManager._duplicates_last_spoken_turn(tm, 2, follow_up) is not spoke
