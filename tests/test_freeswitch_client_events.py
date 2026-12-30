"""Live transcript events on the FreeSWITCH web-call path: sent as clientEvent frames on the fork."""

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers import transcript_events
from bolna.helpers.conversation_history import ConversationHistory
from bolna.output_handlers.telephony_providers.freeswitch import FreeSwitchOutputHandler

LINE = {
    "type": "transcript",
    "seq": 1,
    "id": 1,
    "role": "user",
    "text": "I want to check my order",
    "ts": 1796799000123,
}


def _make_output():
    ws = MagicMock()
    ws.send_text = AsyncMock()
    input_handler = MagicMock()
    input_handler.is_audio_being_played_to_user = MagicMock(return_value=False)
    return FreeSwitchOutputHandler(websocket=ws, mark_event_meta_data=None, input_handler=input_handler), ws


async def test_a_client_event_goes_out_as_one_clientEvent_frame():
    handler, ws = _make_output()

    await handler.send_client_event(LINE)

    assert [json.loads(call.args[0]) for call in ws.send_text.await_args_list] == [
        {"type": "clientEvent", "data": LINE}
    ]


async def test_a_client_event_still_goes_out_after_the_call_closes_its_output():
    """The hangup message reaches the history just before close(); the socket stays open a moment longer."""
    handler, ws = _make_output()
    handler.close()

    sent = await handler.send_client_event(LINE)

    assert sent is True
    assert ws.send_text.await_count == 1


async def test_a_dead_socket_stops_further_events_without_raising():
    handler, ws = _make_output()
    ws.send_text.side_effect = RuntimeError('Cannot call "send" once a close message has been sent.')

    sent = [await handler.send_client_event(LINE), await handler.send_client_event(LINE)]

    assert sent == [False, False]
    assert ws.send_text.await_count == 1


async def test_any_other_send_error_drops_only_that_event():
    handler, ws = _make_output()
    ws.send_text.side_effect = [ValueError("bad frame"), None]

    await handler.send_client_event(LINE)
    await handler.send_client_event(LINE)

    assert ws.send_text.await_count == 2


@pytest.fixture(autouse=True)
def fast_poll(monkeypatch):
    monkeypatch.setattr(transcript_events, "POLL_S", 0.01)


def _task_manager(transcript_mode="final", io_provider="freeswitch"):
    tm = TaskManager.__new__(TaskManager)
    tm.transcript_mode = transcript_mode
    tm.client_events_task = None
    tm.conversation_history = ConversationHistory([{"role": "system", "content": "You are Asha."}])
    output = MagicMock()
    output.send_client_event = AsyncMock()
    tm.tools = {"input": SimpleNamespace(io_provider=io_provider), "output": output}
    tm.mark_event_meta_data = SimpleNamespace(heard_text_by_response={}, _mark_stats=SimpleNamespace(per_sequence={}))
    return tm, output


def _sent(output):
    return [call.args[0] for call in output.send_client_event.await_args_list]


def _caller_speaks(tm, text):
    tm.live_transcript.caller_speaking(text, tm.tools.get("transcriber"))


async def _settle():
    await asyncio.sleep(0.05)


# interim mode sends the final lines too; its interim updates come later
@pytest.mark.parametrize("transcript_mode", ["final", "interim"])
async def test_a_history_change_reaches_the_output_as_a_transcript_event(transcript_mode):
    tm, output = _task_manager(transcript_mode)
    tm._start_client_events()

    tm.conversation_history.append_user("I want to check my order")
    await _settle()

    assert [(e["id"], e["role"], e["text"]) for e in _sent(output)] == [(1, "user", "I want to check my order")]
    tm.client_events_task.cancel()


async def test_rolling_the_history_back_removes_the_line():
    tm, output = _task_manager()
    tm._start_client_events()
    tm.conversation_history.append_user("I want to")
    await _settle()

    tm.history = tm.history[:1]
    await _settle()

    assert [(e["id"], e.get("removed")) for e in _sent(output)] == [(1, None), (1, True)]
    tm.client_events_task.cancel()


@pytest.mark.parametrize("transcript_mode, io_provider", [(None, "freeswitch"), ("final", "plivo")])
async def test_other_calls_send_no_transcript_events(transcript_mode, io_provider):
    tm, output = _task_manager(transcript_mode, io_provider)
    tm._start_client_events()

    tm.conversation_history.append_user("Hello")
    await _settle()

    assert tm.client_events_task is None
    assert _sent(output) == []


async def test_interim_mode_shows_the_callers_words_while_they_speak_then_the_saved_line():
    tm, output = _task_manager("interim")
    tm._start_client_events()

    _caller_speaks(tm, "I want to")
    await _settle()
    tm.conversation_history.append_user("I want to move my booking")
    await _settle()

    assert [(e["id"], e["text"], e.get("interim")) for e in _sent(output)] == [
        (1, "I want to", True),
        (1, "I want to move my booking", None),
    ]
    tm.client_events_task.cancel()


async def test_final_mode_never_sends_interim_lines():
    tm, output = _task_manager("final")
    tm._start_client_events()

    _caller_speaks(tm, "I want to")
    tm.live_transcript.reply_playing({"response_uid": "r1", "sequence_id": 3})
    await _settle()

    assert _sent(output) == []
    tm.client_events_task.cancel()


async def test_a_callers_interim_line_keeps_the_segments_already_final_this_turn():
    tm, output = _task_manager("interim")
    tm.tools["transcriber"] = SimpleNamespace(final_transcript=" hi i want")
    tm._start_client_events()

    _caller_speaks(tm, "to check my order")
    await _settle()
    # the transcriber can already hold the segment it is reporting
    tm.tools["transcriber"].final_transcript = " hi i want to check my order"
    _caller_speaks(tm, "to check my order")
    await _settle()

    assert [(e["id"], e["text"]) for e in _sent(output)] == [(1, "hi i want to check my order")]
    tm.client_events_task.cancel()


def _playback(tm, heard=None, stats=None):
    """The playback side a reply line reads: is agent audio playing, and what of it has been heard."""
    state = {"playing": True}
    tm.tools["input"] = SimpleNamespace(
        io_provider="freeswitch",
        is_audio_being_played_to_user=lambda: state["playing"],
        response_heard_by_response={},
    )
    tm.mark_event_meta_data = SimpleNamespace(
        heard_text_by_response=heard if heard is not None else {},
        _mark_stats=SimpleNamespace(per_sequence=stats or {}),
    )
    return state


async def _until(condition, timeout=1.0):
    for _ in range(int(timeout / 0.01)):
        if condition():
            return
        await asyncio.sleep(0.01)


async def test_interim_mode_grows_the_reply_with_what_the_caller_has_heard_then_sends_the_saved_line():
    tm, output = _task_manager("interim")
    heard = {}
    state = _playback(tm, heard=heard)
    tm._start_client_events()
    reply = {"response_uid": "r1", "sequence_id": 3}
    tm.live_transcript.reply_playing(reply)

    heard["r1"] = "Sure."
    await _until(lambda: len(_sent(output)) >= 1)
    tm.conversation_history.append_assistant("Sure. Your booking is moved to Friday.", response_uid="r1")
    heard["r1"] = "Sure. Your booking"
    await _until(lambda: len(_sent(output)) >= 2)
    state["playing"] = False
    await _until(lambda: len(_sent(output)) >= 3)

    assert [(e["id"], e["text"], e.get("interim"), e.get("interrupted")) for e in _sent(output)] == [
        (1, "Sure.", True, None),
        (1, "Sure. Your booking", True, None),
        (1, "Sure. Your booking is moved to Friday.", None, None),
    ]
    tm.client_events_task.cancel()


async def test_a_reply_cut_off_while_playing_ends_as_the_heard_line_marked_interrupted():
    tm, output = _task_manager("interim")
    state = _playback(tm, heard={"r1": "Sure. Your booking"})
    tm._start_client_events()
    reply = {"response_uid": "r1", "sequence_id": 3}
    tm.live_transcript.reply_playing(reply)
    tm.conversation_history.append_assistant("Sure. Your booking is moved to Friday.", response_uid="r1")
    await _until(lambda: len(_sent(output)) >= 1)

    # the caller cuts in: sync_history trims the saved reply to what was heard and playback stops
    tm.history[-1]["content"] = "Sure. Your booking"
    state["playing"] = False
    await _until(lambda: len(_sent(output)) >= 2)

    assert [(e["id"], e["text"], e.get("interim"), e.get("interrupted")) for e in _sent(output)] == [
        (1, "Sure. Your booking", True, None),
        (1, "Sure. Your booking", None, True),
    ]
    tm.client_events_task.cancel()


async def test_a_reply_cut_before_anything_was_kept_loses_its_line_and_does_not_come_back():
    tm, output = _task_manager("interim")
    _playback(tm, heard={"r1": "Sure."})
    tm._start_client_events()
    tm.live_transcript.reply_playing({"response_uid": "r1", "sequence_id": 3})
    await _until(lambda: len(_sent(output)) >= 1)

    # the caller cut in and sync_history kept no row for r1; then a filler plays
    with tm.live_transcript.interruption():
        pass
    tm.live_transcript.reply_playing({"response_uid": "f1", "sequence_id": 4, "message_category": "filler"})
    await _until(lambda: len(_sent(output)) >= 2)
    await asyncio.sleep(0.05)

    assert [(e["id"], e.get("text"), e.get("interim"), e.get("removed")) for e in _sent(output)] == [
        (1, "Sure.", True, None),
        (1, None, None, True),
    ]
    tm.client_events_task.cancel()


async def test_a_reply_with_no_heard_text_goes_out_whole_after_a_grace_period(monkeypatch):
    monkeypatch.setattr(transcript_events, "HEARD_GRACE_S", 0.1)
    tm, output = _task_manager("interim")
    _playback(tm)
    tm._start_client_events()
    tm.live_transcript.reply_playing({"response_uid": "r1", "sequence_id": 3})
    tm.conversation_history.append_assistant("Sure. Your booking is moved to Friday.", response_uid="r1")

    await asyncio.sleep(0.03)
    within_grace = list(_sent(output))
    await _until(lambda: len(_sent(output)) >= 1)

    assert within_grace == []
    assert [(e["text"], e.get("interim")) for e in _sent(output)] == [("Sure. Your booking is moved to Friday.", None)]
    tm.client_events_task.cancel()


async def test_a_transcriber_pool_reports_its_active_legs_finished_segments():
    tm, output = _task_manager("interim")
    tm.tools["transcriber"] = SimpleNamespace(
        transcribers={"hi": SimpleNamespace(final_transcript=" hi i want")}, active_label="hi"
    )
    tm._start_client_events()

    _caller_speaks(tm, "to check my order")
    await _settle()

    assert [(e["id"], e["text"]) for e in _sent(output)] == [(1, "hi i want to check my order")]
    tm.client_events_task.cancel()


async def test_a_cut_reply_stays_interim_until_it_is_trimmed_to_what_was_heard():
    tm, output = _task_manager("interim")
    state = _playback(tm, heard={"r1": "Sure. Your booking"})
    tm._start_client_events()
    reply = {"response_uid": "r1", "sequence_id": 3}
    tm.live_transcript.reply_playing(reply)
    tm.conversation_history.append_assistant(
        "Sure. Your booking is moved to Friday. Your PNR is ABC123.", response_uid="r1"
    )
    await _until(lambda: len(_sent(output)) >= 1)

    # a barge-in: playback stops before sync_history trims the reply, across the cleanup's awaits
    with tm.live_transcript.interruption():
        state["playing"] = False
        await asyncio.sleep(0.05)
        before_trim = list(_sent(output))
        tm.history[-1]["content"] = "Sure. Your booking"
    await _until(lambda: len(_sent(output)) >= 2)

    assert [e.get("interim") for e in before_trim] == [True]
    assert [(e["text"], e.get("interim"), e.get("interrupted")) for e in _sent(output)] == [
        ("Sure. Your booking", True, None),
        ("Sure. Your booking", None, True),
    ]
    tm.client_events_task.cancel()


async def test_without_heard_text_the_played_share_of_the_audio_picks_the_words():
    tm, _ = _task_manager("interim")
    _playback(tm, stats={3: SimpleNamespace(first_sent_ts=time.time() - 1.0, total_audio_duration=2.0)})
    tm._start_client_events()

    tm.live_transcript.reply_text({"response_uid": "r1", "sequence_id": 3}, "one two three four five six")

    assert tm.live_transcript.heard_so_far("r1") == "one two"
    tm.client_events_task.cancel()


async def test_a_playing_reply_line_never_gets_shorter():
    tm, output = _task_manager("interim")
    stats = {3: SimpleNamespace(first_sent_ts=time.time() - 1.0, total_audio_duration=1.0)}
    _playback(tm, stats=stats)
    tm._start_client_events()
    reply = {"response_uid": "r1", "sequence_id": 3}
    tm.live_transcript.reply_text(reply, "one two three four five six")
    tm.live_transcript.reply_playing(reply)
    await _until(lambda: len(_sent(output)) >= 1)

    # more of the reply's audio arrives, so the played share falls
    stats[3].total_audio_duration = 4.0
    await asyncio.sleep(0.05)

    assert [e["text"] for e in _sent(output)] == ["one two three four five"]
    tm.client_events_task.cancel()


async def test_a_line_saved_just_before_the_call_ends_still_goes_out():
    """The hangup message reaches the history right before cleanup cancels the sender, inside one tick."""
    tm, output = _task_manager()
    tm._start_client_events()
    await asyncio.sleep(0)

    tm.conversation_history.append_assistant("Thanks for calling, goodbye.")
    tm.client_events_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await tm.client_events_task

    assert [event["text"] for event in _sent(output)] == ["Thanks for calling, goodbye."]


async def test_a_reply_that_plays_on_without_new_heard_text_keeps_its_line(monkeypatch):
    """A long sentence: nothing new is heard for longer than an interim line lives, while the reply still plays."""
    monkeypatch.setattr(transcript_events, "INTERIM_TTL_S", 0.05)
    tm, output = _task_manager("interim")
    _playback(tm, heard={"r1": "Sure."})
    tm._start_client_events()
    tm.live_transcript.reply_playing({"response_uid": "r1", "sequence_id": 3})
    await _until(lambda: len(_sent(output)) >= 1)

    await asyncio.sleep(0.2)

    assert [(e["id"], e.get("text"), e.get("removed")) for e in _sent(output)] == [(1, "Sure.", None)]
    tm.client_events_task.cancel()


async def test_the_barge_in_cleanup_holds_the_cut_reply_until_sync_history_trims_it():
    """Drives TaskManager's own barge-in cleanup, so the interruption around sync_history is covered."""
    tm, _ = _task_manager("interim")
    tm.tools["input"] = MagicMock(io_provider="freeswitch", response_heard_by_response={})
    tm.tools["input"].is_audio_being_played_to_user.return_value = False
    tm.tools["input"].welcome_message_played.return_value = True
    tm.tools["output"].handle_interruption = AsyncMock()
    tm.tools["synthesizer"] = MagicMock(handle_interruption=AsyncMock(), flush_synthesizer_stream=AsyncMock())
    tm.mark_event_meta_data = MagicMock(heard_text_by_response={})
    tm.mark_event_meta_data._mark_stats.per_sequence = {}
    tm.mark_event_meta_data.fetch_cleared_mark_event_data.return_value = {}
    tm.interruption_manager = MagicMock()
    tm.voicemail_handler = MagicMock()
    tm._hangup_interruptible_window = False
    tm._cancel_in_flight_llm_response = lambda: None
    tm.regen_settle_armed = lambda: False
    tm._drop_all_staged_assistant_history = lambda reason: None
    tm._TaskManager__process_output_loop = AsyncMock()
    tm.output_task = tm.llm_task = tm.eager_llm_task = tm.first_message_task = None
    tm.synthesizer_tasks = []
    tm.buffered_output_queue = asyncio.Queue()
    tm._turn_audio_flushed = asyncio.Event()
    held_during_trim = []

    async def sync_history(*args, **kwargs):
        held_during_trim.append(tm.live_transcript.cut_pending)

    tm.sync_history = sync_history
    tm._start_client_events()
    tm.live_transcript.reply_playing({"response_uid": "r1", "sequence_id": 3})

    await tm._TaskManager__cleanup_downstream_tasks()

    assert held_during_trim == [True]
    assert tm.live_transcript.cut_pending is False
    assert tm.live_transcript.playing_uid is None
    tm.output_task.cancel()
    tm.client_events_task.cancel()
