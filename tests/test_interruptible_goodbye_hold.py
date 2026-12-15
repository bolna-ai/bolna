"""An interruptible goodbye stays open to barge-in until its disconnect commits.

The disconnect commits once the goodbye has played, unless the caller started speaking over it and
that speech has not yet been decided: then it waits for the barge-in decision, bounded.
"""

import asyncio
import time
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bolna.agent_manager.interruption_manager import InterruptionManager
from bolna.agent_manager.task_manager import TaskManager
from bolna.constants import ACCIDENTAL_INTERRUPTION_PHRASES, HANGUP_AFTER_REPLY
from bolna.enums import HangupReason
from bolna.helpers.mark_event_meta_data import MarkEventMetaData

CHUNKS = 6
CHUNK_S = 0.1
PLAYOUT_S = CHUNKS * CHUNK_S
STALE_S = 0.5
GRACE_S = 2.0
WORDLESS_S = 1.2
LAG_S = 0.4
# Scheduling slack for asserting "at once".
PROMPT_S = 0.12

SPEECH_STARTED = "speech_started"
SPEECH_ENDED = {"type": "speech_ended"}
# Sarvam ends speech with the bare event.
BARE_SPEECH_ENDED = "speech_ended"


def _interim(text):
    return {"type": "interim_transcript_received", "content": text}


def _final(text):
    return {"type": "transcript", "content": text}


@pytest.fixture(autouse=True)
def _short_bounds(monkeypatch):
    monkeypatch.setattr("bolna.agent_manager.task_manager.STUCK_AUDIO_GATE_RELEASE_S", STALE_S)
    monkeypatch.setattr("bolna.agent_manager.task_manager.GOODBYE_WORDLESS_HOLD_S", WORDLESS_S)
    monkeypatch.setattr("bolna.agent_manager.task_manager.convert_to_request_log", lambda *a, **k: None)


class _CallerLine:
    """The input handler as the goodbye sees it: agent audio plays until its last mark is acknowledged."""

    io_provider = "plivo"
    is_welcome_message_played = True

    def __init__(self):
        self.playing = False
        self.input_stream_ended = False

    def is_audio_being_played_to_user(self):
        return self.playing

    def update_is_audio_being_played(self, value, reason=None):
        self.playing = value

    def welcome_message_played(self):
        return True

    def reset_response_heard_by_user(self):
        pass


def _task_manager():
    tm = TaskManager.__new__(TaskManager)
    marks = MarkEventMetaData()
    tm.mark_event_meta_data = marks
    tm.interruption_manager = InterruptionManager(
        number_of_words_for_interruption=2, accidental_interruption_phrases=ACCIDENTAL_INTERRUPTION_PHRASES
    )
    tm.number_of_words_for_interruption = 2
    tm.incremental_delay = 900
    tm.interruptible_hangup_message = True
    tm.hangup_mark_event_timeout = GRACE_S

    tm._hangup_interruptible_window = False
    tm._hangup_cancelled = False
    tm._goodbye_caller_input_at = None
    tm._goodbye_caller_speech = None
    tm._goodbye_held = False
    tm.hangup_triggered = False
    tm._end_call_in_progress = False
    tm.has_transfer = False
    tm.conversation_ended = False
    tm.hangup_decision_at = None
    tm.hangup_triggered_at = None
    tm.hangup_message_queued = False
    tm._hangup_processing = False
    tm._end_of_conversation_in_progress = False
    tm.hangup_detail = None
    tm.hangup_cancel_events = []
    tm.conversation_start_init_ts = 0.0
    tm.conversation_config = {"check_if_user_online": True}
    tm.check_if_user_online = True
    tm._end_call_tool_call_id = None
    tm._end_call_hangup_task = None
    tm.function_call_in_flight = True
    tm.run_id = "run"
    tm.task_config = {"tools_config": {}}
    tm.llm_latencies = SimpleNamespace(turn_latencies=[])

    tm.stream = True
    tm.transcriber_output_queue = asyncio.Queue()
    tm.queues = {"dtmf": asyncio.Queue()}
    tm.dtmf_events = []
    tm.discard_pre_welcome_utterance = False
    tm._speech_started_before_welcome = False
    tm.response_in_pipeline = False
    tm._synthesis_awaiting_first_audio = False
    tm.transcriber_provider = "deepgram"
    tm.eager_llm_task = None
    tm.llm_task = None
    tm.execute_function_call_task = None
    tm.first_message_task = None
    tm.output_task = MagicMock()
    tm.synthesizer_tasks = []
    tm.buffered_output_queue = asyncio.Queue()
    tm.regen_settle_payload = None
    tm.started_transmitting_audio = True
    tm.last_transmitted_timestamp = 0
    tm._turn_audio_flushed = asyncio.Event()
    tm._turn_audio_flushed.set()
    tm.voicemail_handler = SimpleNamespace(enabled=False, detected=False, cancel_task=lambda: None)
    tm.conversation_history = MagicMock()
    tm.conversation_history.is_duplicate_user.return_value = False
    tm.conversation_history.repeats_last_user_turn.return_value = False
    tm.conversation_history.messages = []

    async def _clear_playback():
        marks.clear_data()

    tm.tools = {
        "input": _CallerLine(),
        "transcriber": SimpleNamespace(current_turn_id=1, eager_end_of_turn=False, eager_eot_threshold=None),
        "output": SimpleNamespace(handle_interruption=AsyncMock(side_effect=_clear_playback)),
        "synthesizer": SimpleNamespace(
            handle_interruption=AsyncMock(), flush_synthesizer_stream=AsyncMock(), abandon_open_turn=MagicMock()
        ),
    }
    tm._set_call_details = MagicMock()
    tm.process_transcriber_request = AsyncMock(return_value=0)
    tm._get_next_step = MagicMock(return_value="llm")
    tm._trigger_voicemail_check = MagicMock()
    tm.regen_settle_armed = MagicMock(return_value=False)
    tm._maybe_update_tts_language = AsyncMock()
    tm._report_component_health = AsyncMock()
    tm._TaskManager__get_updated_meta_info = MagicMock(side_effect=lambda meta_info=None: dict(meta_info or {}))
    tm._cancel_in_flight_llm_response = MagicMock()
    tm._invalidate_response_chain = MagicMock()
    tm._drop_all_staged_assistant_history = MagicMock()
    tm.sync_history = AsyncMock()
    tm._TaskManager__process_output_loop = AsyncMock()

    tm.armed_at = []
    tm._TaskManager__arm_end_call_teardown = MagicMock(side_effect=lambda: tm.armed_at.append(time.monotonic()))

    tm.turns = []

    async def _handle_turn(next_task, message, meta_info):
        # The rule _handle_transcriber_output applies: a turn over an in-flight response barges into it.
        tm.turns.append(message)
        if any(tm._inflight_response_activity().values()):
            await tm._TaskManager__cleanup_downstream_tasks()

    tm._handle_transcriber_output = _handle_turn
    return tm


def _queue_goodbye(tm, chunks):
    mark_ids = []
    for _ in range(chunks):
        mark_id = str(uuid.uuid4())
        tm.mark_event_meta_data.update_data(
            mark_id,
            {"type": "agent_response", "text_synthesized": "Goodbye. ", "duration": CHUNK_S, "sent_ts": time.time()},
        )
        mark_ids.append(mark_id)
    tm.tools["input"].playing = True
    return mark_ids


async def _play_out(tm, mark_ids):
    for mark_id in mark_ids:
        await asyncio.sleep(CHUNK_S)
        tm.mark_event_meta_data.fetch_data(mark_id)
    tm.tools["input"].playing = False
    return time.monotonic()


def _start_goodbye(tm, path, generation_s):
    if path == "end_call":
        if generation_s:
            # The tool call came without goodbye text, so the goodbye is generated first.
            tm.llm_config = {"model": "m"}
            tm._spawn_followup_meta_info = MagicMock(return_value={})
            tm._TaskManager__do_llm_generation = AsyncMock(side_effect=lambda *a, **k: asyncio.sleep(generation_s))
        return asyncio.create_task(
            tm._TaskManager__execute_function_call(
                url=None,
                method=None,
                param=None,
                api_token=None,
                headers=None,
                model_args=None,
                meta_info={"turn_id": 1, "response_uid": "u"},
                next_step="synthesizer",
                called_fun="end_call",
                textual_response=None if generation_s else "Thanks for calling, goodbye!",
                model_response=None,
                tool_call_id="tc",
            )
        )
    return asyncio.create_task(tm._TaskManager__hang_up_after_reply())


async def _at(t0, offset):
    await asyncio.sleep(max(0.0, t0 + offset - time.monotonic()))


async def _caller(tm, t0, script):
    for offset, data in script:
        await _at(t0, offset)
        if data == "hang_up":
            tm.tools["input"].input_stream_ended = True
        elif data == "transcriber_failed":
            # Another path ends the call, as _end_call_on_component_error does.
            tm.hangup_detail = HangupReason.TRANSCRIBER_CONNECTION_ERROR
            tm.conversation_ended = True
        elif isinstance(data, str) and data.startswith("dtmf:"):
            await tm.queues["dtmf"].put(data.removeprefix("dtmf:"))
        else:
            await tm.transcriber_output_queue.put({"data": data, "meta_info": {"io": "plivo", "sequence_id": 1}})


async def goodbye_finished(tm, goodbye):
    """The goodbye step returned, and the playout it detached, as end_call does, committed or was cancelled."""
    await goodbye
    detached = tm._end_call_hangup_task
    if detached is not None:
        await asyncio.gather(detached, return_exceptions=True)


async def _goodbye_call(
    path,
    script=(),
    acked=True,
    generation_s=0.0,
    chunks=CHUNKS,
    eager_transcriber=False,
    synthesizing=False,
    reports_speech_end=False,
    finalizes_at_pauses=True,
    speaking_before_goodbye=False,
    onset_lag_s=0.0,
    interruptible=True,
):
    """Play a goodbye while the caller follows script, a list of (seconds from goodbye start, event).

    The transcriber is Deepgram nova unless told otherwise: its finals can land at a pause, with UtteranceEnd after.
    """
    tm = _task_manager()
    # Sarvam and OpenAI close every speech start with an end, and can deliver the words after it.
    tm.tools["transcriber"].reports_speech_end = reports_speech_end
    tm.tools["transcriber"].finalizes_at_pauses = finalizes_at_pauses
    tm.tools["transcriber"].speech_onset_lag_s = onset_lag_s
    tm.interruptible_hangup_message = interruptible
    if synthesizing:
        # The goodbye's next sentence is still being synthesized after the queued audio has played.
        tm._turn_audio_flushed.clear()
    if eager_transcriber:
        tm.tools["transcriber"].eager_end_of_turn = True
        tm._run_llm_task = AsyncMock()
        tm.language_detector = SimpleNamespace(collect_transcript=AsyncMock())
        tm._spawn_language_switch_decision = MagicMock()
    mark_ids = _queue_goodbye(tm, chunks)
    listener = asyncio.create_task(tm._listen_transcriber())
    keypad = asyncio.create_task(tm.inject_digits_to_conversation())
    if speaking_before_goodbye:
        # The caller started a sentence before the agent decided to end the call.
        await tm.transcriber_output_queue.put({"data": SPEECH_STARTED, "meta_info": {"io": "plivo", "sequence_id": 1}})
        await asyncio.sleep(0.02)
    t0 = time.monotonic()
    goodbye = _start_goodbye(tm, path, generation_s)
    player = asyncio.create_task(_play_out(tm, mark_ids)) if acked else None
    caller = asyncio.create_task(_caller(tm, t0, script))
    try:
        await asyncio.wait_for(goodbye_finished(tm, goodbye), timeout=GRACE_S + PLAYOUT_S + 2)
        played_at = await player if player else None
        await caller
        await asyncio.sleep(0.05)  # let the listener drain what the caller said last
        assert not listener.done(), listener.exception()
    finally:
        for task in (listener, keypad, caller):
            task.cancel()
    return SimpleNamespace(
        tm=tm,
        played_s=played_at - t0 if played_at else None,
        armed_s=tm.armed_at[0] - t0 if tm.armed_at else None,
        resumed=tm._hangup_cancelled,
    )


PATHS = ["end_call", "end_node"]


@pytest.mark.parametrize("path", PATHS)
async def test_a_silent_caller_is_hung_up_as_soon_as_the_goodbye_has_played(path):
    call = await _goodbye_call(path)

    assert not call.resumed
    assert call.played_s <= call.armed_s < call.played_s + PROMPT_S


@pytest.mark.parametrize("path", PATHS)
async def test_a_barge_in_mid_goodbye_resumes_the_conversation(path):
    call = await _goodbye_call(path, [(0.3, _interim("wait I have a question"))])

    assert call.resumed
    assert call.armed_s is None


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize(
    "onset",
    [SPEECH_STARTED, _interim("arre")],
    ids=["speech_started", "short_interim"],
)
async def test_speech_begun_before_playout_ends_can_still_barge_in_after_it(path, onset):
    # The caller starts in the goodbye's last moments; the words that qualify arrive after playout.
    call = await _goodbye_call(
        path, [(PLAYOUT_S - 0.15, onset), (PLAYOUT_S + 0.25, _interim("arre arre mujhe aur kuch"))]
    )

    assert call.resumed
    assert call.armed_s is None


async def test_a_final_transcript_after_playout_barges_in_when_no_interim_qualified():
    call = await _goodbye_call(
        "end_call", [(PLAYOUT_S - 0.15, SPEECH_STARTED), (PLAYOUT_S + 0.25, _final("hold on I need one more thing"))]
    )

    assert call.resumed
    assert call.tm.turns == ["hold on I need one more thing"]


async def test_speech_that_starts_after_playout_does_not_hold_the_hangup():
    call = await _goodbye_call("end_call", [(PLAYOUT_S + 0.15, _interim("wait I have a question"))])

    assert not call.resumed
    assert call.armed_s < call.played_s + PROMPT_S
    assert call.tm.turns == []


async def test_a_closing_reply_too_short_to_barge_in_lets_the_hangup_proceed():
    call = await _goodbye_call(
        "end_call",
        [
            (PLAYOUT_S - 0.15, SPEECH_STARTED),
            (PLAYOUT_S + 0.1, _interim("okay")),
            (PLAYOUT_S + 0.25, _final("okay thanks")),
            (PLAYOUT_S + 0.45, SPEECH_ENDED),
        ],
    )

    assert not call.resumed
    assert call.tm.turns == []
    # Held for the caller's reply, then hung up as soon as their speech ended short of a barge-in.
    assert PLAYOUT_S + 0.45 <= call.armed_s < PLAYOUT_S + 0.45 + PROMPT_S


@pytest.mark.parametrize("reply", ["bye", " bye", "Bye.", "okay bye", "Okay, bye."])
async def test_a_sign_off_over_the_goodbye_hangs_up_at_its_final(reply):
    # Deepgram sends lowercase text without punctuation, so its "bye" is exactly a stop phrase; Soniox writes "Bye.".
    # A sign-off is the caller's whole reply, so the hangup does not wait for UtteranceEnd.
    call = await _goodbye_call(
        "end_call",
        [
            (PLAYOUT_S - 0.15, SPEECH_STARTED),
            (PLAYOUT_S - 0.05, _interim(reply)),
            (PLAYOUT_S + 0.2, _final(reply)),
            (PLAYOUT_S + 0.4, SPEECH_ENDED),
        ],
    )

    assert not call.resumed
    assert call.tm.turns == []
    assert PLAYOUT_S + 0.2 <= call.armed_s < PLAYOUT_S + 0.2 + PROMPT_S


async def test_a_short_reply_on_a_transcriber_whose_finals_end_the_speech_hangs_up_at_its_final():
    # Soniox starts speech with its first token and sends no speech end after a final: there is nothing to wait for.
    call = await _goodbye_call(
        "end_call",
        [(PLAYOUT_S - 0.1, SPEECH_STARTED), (PLAYOUT_S - 0.1, _interim("Okay.")), (PLAYOUT_S + 0.2, _final("Okay."))],
        finalizes_at_pauses=False,
    )

    assert not call.resumed
    assert call.tm.turns == []
    assert PLAYOUT_S + 0.2 <= call.armed_s < PLAYOUT_S + 0.2 + PROMPT_S


@pytest.mark.parametrize("words", ["wait", "hold on", "wait I have one more question"])
async def test_a_stop_phrase_or_a_sentence_over_the_goodbye_resumes_the_call(words):
    call = await _goodbye_call("end_call", [(PLAYOUT_S - 0.15, SPEECH_STARTED), (PLAYOUT_S + 0.1, _interim(words))])

    assert call.resumed
    assert call.armed_s is None


async def test_a_closing_reply_ends_the_hold_on_a_bare_speech_ended():
    call = await _goodbye_call(
        "end_call",
        [
            (PLAYOUT_S - 0.15, SPEECH_STARTED),
            (PLAYOUT_S + 0.1, _interim("okay thanks")),
            (PLAYOUT_S + 0.15, _final("okay thanks")),
            (PLAYOUT_S + 0.35, BARE_SPEECH_ENDED),
        ],
    )

    assert not call.resumed
    assert call.tm.turns == []
    assert PLAYOUT_S + 0.35 <= call.armed_s < PLAYOUT_S + 0.35 + PROMPT_S


async def test_a_closing_reply_ends_the_hold_at_once_when_no_speech_was_reported_open():
    # A transcriber that reports neither a speech start nor an end: the final is the whole reply.
    call = await _goodbye_call(
        "end_call", [(PLAYOUT_S - 0.1, _interim("okay")), (PLAYOUT_S + 0.25, _final("okay bye"))]
    )

    assert not call.resumed
    assert call.tm.turns == []
    assert PLAYOUT_S + 0.25 <= call.armed_s < PLAYOUT_S + 0.25 + PROMPT_S


async def test_a_closing_reply_over_speech_never_reported_ended_holds_until_stale():
    # Deepgram's UtteranceEnd can carry the final and send no speech_ended after it. A final that is not a sign-off
    # may still be a pause inside a longer sentence, so the hold lasts until the input goes stale.
    call = await _goodbye_call(
        "end_call",
        [
            (PLAYOUT_S - 0.15, SPEECH_STARTED),
            (PLAYOUT_S + 0.1, _interim("okay")),
            (PLAYOUT_S + 0.25, _final("okay thanks")),
        ],
    )

    assert not call.resumed
    assert PLAYOUT_S + 0.25 + STALE_S <= call.armed_s < PLAYOUT_S + 0.25 + STALE_S + PROMPT_S


async def test_a_pause_inside_the_callers_sentence_does_not_end_the_hold():
    # The ASR finalizes "actually" at the pause, before any end of speech; the rest of the sentence is the barge-in.
    call = await _goodbye_call(
        "end_call",
        [
            (PLAYOUT_S - 0.3, SPEECH_STARTED),
            (PLAYOUT_S - 0.15, _interim("actually")),
            (PLAYOUT_S + 0.2, _final("actually")),
            (PLAYOUT_S + 0.5, _interim("I have one more question")),
        ],
    )

    assert call.resumed
    assert call.armed_s is None


async def test_speech_that_ends_without_words_lets_the_hangup_proceed():
    call = await _goodbye_call("end_call", [(PLAYOUT_S - 0.15, SPEECH_STARTED), (PLAYOUT_S + 0.2, SPEECH_ENDED)])

    assert not call.resumed
    assert PLAYOUT_S + 0.2 <= call.armed_s < PLAYOUT_S + 0.2 + PROMPT_S


async def test_speech_that_goes_quiet_releases_the_hold_once_stale():
    call = await _goodbye_call("end_call", [(PLAYOUT_S - 0.15, SPEECH_STARTED), (PLAYOUT_S + 0.1, _interim("hmm"))])

    assert not call.resumed
    assert PLAYOUT_S + 0.1 + STALE_S <= call.armed_s < PLAYOUT_S + 0.1 + STALE_S + PROMPT_S


def _mumbling(start, until):
    """Single words that change every 0.1s: always fresh, never enough to barge in."""
    return [(start + i / 10, _interim(("hmm", "umm")[i % 2])) for i in range(int((until - start) * 10))]


async def test_lost_acks_still_end_the_goodbye_at_playout_plus_grace():
    call = await _goodbye_call("end_call", _mumbling(PLAYOUT_S - 0.15, PLAYOUT_S + GRACE_S + 0.5), acked=False)

    assert not call.resumed
    assert PLAYOUT_S + GRACE_S - PROMPT_S <= call.armed_s < PLAYOUT_S + GRACE_S + PROMPT_S


async def test_the_hold_never_outlasts_the_playout_deadline():
    call = await _goodbye_call("end_call", _mumbling(PLAYOUT_S - 0.15, PLAYOUT_S + GRACE_S + 0.5))

    assert not call.resumed
    assert PLAYOUT_S + GRACE_S - PROMPT_S <= call.armed_s < PLAYOUT_S + GRACE_S + PROMPT_S


async def test_voice_activity_without_words_does_not_extend_the_hold():
    blips = [(PLAYOUT_S - 0.15 + i * 0.2, SPEECH_STARTED) for i in range(10)]
    call = await _goodbye_call("end_call", blips)

    assert not call.resumed
    assert call.armed_s < PLAYOUT_S - 0.15 + STALE_S + PROMPT_S


async def test_an_eager_end_of_turn_during_the_hold_still_barges_in():
    # Deepgram Flux and realtime transcribers announce the turn early; that must not bypass the barge-in.
    call = await _goodbye_call(
        "end_call",
        [
            (PLAYOUT_S - 0.15, SPEECH_STARTED),
            (PLAYOUT_S + 0.2, {"type": "eager_end_of_turn", "content": "hold on one more thing", "confidence": 0.9}),
            (PLAYOUT_S + 0.3, {"type": "transcript", "content": "hold on one more thing", "was_eager": True}),
        ],
        eager_transcriber=True,
    )

    assert call.resumed
    assert call.armed_s is None
    assert call.tm.turns == ["hold on one more thing"]


async def test_a_key_press_during_the_hold_resumes_the_conversation():
    call = await _goodbye_call("end_call", [(PLAYOUT_S - 0.15, SPEECH_STARTED), (PLAYOUT_S + 0.2, "dtmf:1")])

    assert call.resumed
    assert call.armed_s is None
    assert call.tm.turns == ["dtmf_number: 1"]


async def test_a_caller_who_hangs_up_during_the_hold_is_not_hung_up_on():
    call = await _goodbye_call("end_call", [(PLAYOUT_S - 0.15, SPEECH_STARTED), (PLAYOUT_S + 0.15, "hang_up")])

    assert not call.resumed
    assert call.armed_s is None


async def test_a_call_that_ends_another_way_during_the_hold_keeps_its_hangup_reason():
    call = await _goodbye_call(
        "end_call", [(PLAYOUT_S - 0.15, SPEECH_STARTED), (PLAYOUT_S + 0.15, "transcriber_failed")]
    )

    assert call.armed_s is None
    assert call.tm.hangup_detail == HangupReason.TRANSCRIBER_CONNECTION_ERROR


async def test_speech_while_the_goodbye_is_generated_still_holds_it():
    # Entering the hangup state after this speech resets the caller's speaking state; the hold's record survives it.
    call = await _goodbye_call(
        "end_call",
        [(0.05, SPEECH_STARTED), (0.45, _interim("one more question please"))],
        generation_s=0.1,
        chunks=2,
    )

    assert call.resumed
    assert call.armed_s is None


# ------------------------------------------------------------------ the onset grace after playout


async def test_a_silent_caller_is_hung_up_once_the_onset_grace_has_passed():
    call = await _goodbye_call("end_call", onset_lag_s=LAG_S)

    assert not call.resumed
    assert call.played_s + LAG_S <= call.armed_s < call.played_s + LAG_S + PROMPT_S


async def test_a_caller_first_heard_inside_the_onset_grace_can_still_barge_in():
    # Soniox's first token for speech begun in the goodbye's last moments arrives after playout.
    call = await _goodbye_call(
        "end_call",
        [
            (PLAYOUT_S + 0.3, SPEECH_STARTED),
            (PLAYOUT_S + 0.3, _interim("I")),
            (PLAYOUT_S + 0.6, _interim("I have one more question")),
        ],
        onset_lag_s=LAG_S,
        finalizes_at_pauses=False,
    )

    assert call.resumed
    assert call.armed_s is None


async def test_a_sign_off_first_heard_inside_the_onset_grace_lets_the_hangup_proceed():
    call = await _goodbye_call(
        "end_call",
        [(PLAYOUT_S + 0.3, SPEECH_STARTED), (PLAYOUT_S + 0.3, _interim("Bye.")), (PLAYOUT_S + 0.5, _final("Bye."))],
        onset_lag_s=LAG_S,
        finalizes_at_pauses=False,
    )

    assert not call.resumed
    assert call.tm.turns == []
    assert PLAYOUT_S + 0.5 <= call.armed_s < PLAYOUT_S + 0.5 + PROMPT_S


async def test_a_goodbye_the_caller_cannot_barge_into_has_no_onset_grace():
    call = await _goodbye_call("end_call", onset_lag_s=LAG_S, interruptible=False)

    assert call.played_s <= call.armed_s < call.played_s + PROMPT_S


async def test_a_call_that_ends_during_the_onset_grace_is_not_torn_down():
    call = await _goodbye_call("end_call", [(PLAYOUT_S + 0.2, "transcriber_failed")], onset_lag_s=LAG_S)

    assert call.armed_s is None
    assert call.tm.hangup_detail == HangupReason.TRANSCRIBER_CONNECTION_ERROR


async def test_speech_first_heard_after_the_onset_grace_does_not_hold_the_hangup():
    call = await _goodbye_call(
        "end_call", [(PLAYOUT_S + LAG_S + 0.15, _interim("wait I have a question"))], onset_lag_s=LAG_S
    )

    assert not call.resumed
    assert call.armed_s < call.played_s + LAG_S + PROMPT_S
    assert call.tm.turns == []


# ------------------------------------------------------------------ speech whose words trail its end


@pytest.mark.parametrize("speech_ended", [BARE_SPEECH_ENDED, SPEECH_ENDED], ids=["sarvam", "openai"])
async def test_speech_whose_words_arrive_after_its_end_can_still_barge_in(speech_ended):
    # The caller starts in the goodbye's last moments and talks well past staleness with nothing but the speech
    # start to show for it; the sentence arrives once their speech has ended.
    call = await _goodbye_call(
        "end_call",
        [
            (PLAYOUT_S - 0.15, SPEECH_STARTED),
            (PLAYOUT_S + 0.8, speech_ended),
            (PLAYOUT_S + 1.0, _interim("wait I have one more question")),
        ],
        reports_speech_end=True,
    )

    assert call.resumed
    assert call.armed_s is None


async def test_a_closing_reply_that_arrives_after_its_speech_ended_ends_the_hold():
    call = await _goodbye_call(
        "end_call",
        [
            (PLAYOUT_S - 0.15, SPEECH_STARTED),
            (PLAYOUT_S + 0.2, BARE_SPEECH_ENDED),
            (PLAYOUT_S + 0.4, _interim("okay bye")),
            (PLAYOUT_S + 0.45, _final("okay bye")),
        ],
        reports_speech_end=True,
    )

    assert not call.resumed
    assert call.tm.turns == []
    assert PLAYOUT_S + 0.45 <= call.armed_s < PLAYOUT_S + 0.45 + PROMPT_S


async def test_open_speech_without_words_holds_only_until_the_wordless_cap():
    # Voice activity on line noise that never ends, or never turns into words.
    call = await _goodbye_call("end_call", [(PLAYOUT_S - 0.15, SPEECH_STARTED)], reports_speech_end=True)

    assert not call.resumed
    assert PLAYOUT_S + WORDLESS_S - PROMPT_S <= call.armed_s < PLAYOUT_S + WORDLESS_S + PROMPT_S


async def test_open_speech_that_produced_words_holds_until_the_playout_deadline():
    call = await _goodbye_call(
        "end_call", [(PLAYOUT_S - 0.3, SPEECH_STARTED), (PLAYOUT_S - 0.2, _interim("umm"))], reports_speech_end=True
    )

    assert not call.resumed
    assert PLAYOUT_S + GRACE_S - PROMPT_S <= call.armed_s < PLAYOUT_S + GRACE_S + PROMPT_S


async def test_voice_activity_starting_and_stopping_through_the_hold_ends_it_at_the_wordless_cap():
    # Noise on the line opens and closes voice activity over and over, and never turns into words.
    blips = [(PLAYOUT_S + 0.2 + i * 0.2, (SPEECH_STARTED, BARE_SPEECH_ENDED)[i % 2]) for i in range(12)]
    call = await _goodbye_call(
        "end_call",
        [(PLAYOUT_S - 0.15, SPEECH_STARTED), (PLAYOUT_S + 0.1, BARE_SPEECH_ENDED), *blips],
        reports_speech_end=True,
    )

    assert not call.resumed
    assert PLAYOUT_S + WORDLESS_S - PROMPT_S <= call.armed_s < PLAYOUT_S + WORDLESS_S + PROMPT_S


async def test_a_short_segment_inside_a_longer_sentence_does_not_end_the_hold():
    # Sarvam finalizes "haan ji" while the caller is still talking; the rest arrives after their speech ends.
    call = await _goodbye_call(
        "end_call",
        [
            (PLAYOUT_S - 0.15, SPEECH_STARTED),
            (PLAYOUT_S + 0.3, _interim("haan ji")),
            (PLAYOUT_S + 0.3, _final("haan ji")),
            (PLAYOUT_S + 0.9, BARE_SPEECH_ENDED),
            (PLAYOUT_S + 1.1, _interim("mujhe ek aur cheez chahiye")),
        ],
        reports_speech_end=True,
    )

    assert call.resumed
    assert call.armed_s is None


async def test_a_short_reply_landing_while_the_caller_speaks_again_does_not_end_the_hold():
    # "Okay." is transcribed after the caller has already started their next sentence.
    call = await _goodbye_call(
        "end_call",
        [
            (PLAYOUT_S - 0.15, SPEECH_STARTED),
            (PLAYOUT_S + 0.1, BARE_SPEECH_ENDED),
            (PLAYOUT_S + 0.3, SPEECH_STARTED),
            (PLAYOUT_S + 0.5, _interim("Okay.")),
            (PLAYOUT_S + 0.5, _final("Okay.")),
            (PLAYOUT_S + 1.4, BARE_SPEECH_ENDED),
            (PLAYOUT_S + 1.6, _interim("actually wait I need one more thing")),
        ],
        reports_speech_end=True,
    )

    assert call.resumed
    assert call.armed_s is None


async def test_speech_begun_before_the_goodbye_holds_it_like_speech_begun_over_it():
    call = await _goodbye_call(
        "end_call",
        [(PLAYOUT_S + 0.8, BARE_SPEECH_ENDED), (PLAYOUT_S + 1.0, _interim("wait I have one more question"))],
        reports_speech_end=True,
        speaking_before_goodbye=True,
    )

    assert call.resumed
    assert call.armed_s is None


async def test_a_closing_reply_finalized_before_its_speech_ended_waits_for_trailing_words():
    # The accepted cost: Sarvam may still deliver more of the sentence after its speech ends.
    call = await _goodbye_call(
        "end_call",
        [
            (PLAYOUT_S - 0.15, SPEECH_STARTED),
            (PLAYOUT_S + 0.1, _interim("okay thanks")),
            (PLAYOUT_S + 0.1, _final("okay thanks")),
            (PLAYOUT_S + 0.3, BARE_SPEECH_ENDED),
        ],
        reports_speech_end=True,
    )

    assert not call.resumed
    assert PLAYOUT_S + 0.3 + STALE_S <= call.armed_s < PLAYOUT_S + 0.3 + STALE_S + PROMPT_S


async def test_a_sign_off_finalized_before_its_speech_ended_hangs_up_at_its_final():
    call = await _goodbye_call(
        "end_call",
        [
            (PLAYOUT_S - 0.15, SPEECH_STARTED),
            (PLAYOUT_S + 0.1, _interim("okay bye")),
            (PLAYOUT_S + 0.1, _final("okay bye")),
            (PLAYOUT_S + 0.3, BARE_SPEECH_ENDED),
        ],
        reports_speech_end=True,
    )

    assert not call.resumed
    assert PLAYOUT_S + 0.1 <= call.armed_s < PLAYOUT_S + 0.1 + PROMPT_S


async def test_an_openai_sign_off_hangs_up_once_transcribed():
    # OpenAI ends speech at its commit; the interims carry the utterance so far and the final follows.
    call = await _goodbye_call(
        "end_call",
        [
            (PLAYOUT_S - 0.15, SPEECH_STARTED),
            (PLAYOUT_S + 0.1, SPEECH_ENDED),
            (PLAYOUT_S + 0.3, _interim("Okay")),
            (PLAYOUT_S + 0.35, _interim("Okay, bye")),
            (PLAYOUT_S + 0.6, _final("Okay, bye.")),
        ],
        reports_speech_end=True,
    )

    assert not call.resumed
    assert call.tm.turns == []
    assert PLAYOUT_S + 0.6 <= call.armed_s < PLAYOUT_S + 0.6 + PROMPT_S


async def test_open_speech_on_a_transcriber_that_never_reports_its_end_goes_stale():
    # Deepgram's VAD can report speech on noise and send nothing after it; that must not hold up to the deadline.
    call = await _goodbye_call("end_call", [(PLAYOUT_S - 0.15, SPEECH_STARTED)])

    assert not call.resumed
    assert PLAYOUT_S - 0.15 + STALE_S <= call.armed_s < PLAYOUT_S - 0.15 + STALE_S + PROMPT_S


# ------------------------------------------------------------------ the goodbye plays out in its own task


def closing_turn(path):
    """The LLM turn that ends the call: an end_call tool call sent with its goodbye, or a graph end node's reply."""

    async def end_call_tool_call(messages, synthesize=True, meta_info=None, **kwargs):
        resp = {
            "url": None,
            "method": None,
            "param": None,
            "api_token": None,
            "headers": None,
            "model_args": None,
            "meta_info": meta_info,
            "called_fun": "end_call",
            "textual_response": "Thanks for calling, goodbye!",
            "model_response": [],
            "tool_call_id": "tc",
        }
        yield SimpleNamespace(
            data=SimpleNamespace(called_fun="end_call", url=None, method=None, model_extra={}, model_dump=lambda: resp),
            end_of_stream=True,
            latency=None,
            is_function_call=True,
            function_name="end_call",
            function_message=None,
            input_tokens=None,
            output_tokens=None,
            reasoning_tokens=None,
            cached_tokens=None,
            overflowed=False,
            reasoning_content=None,
        )

    async def end_node_reply(messages, synthesize=True, meta_info=None, **kwargs):
        # The reply's audio is already queued; the graph agent flags the node as one that ends the call.
        meta_info[HANGUP_AFTER_REPLY] = True
        for chunk in ():
            yield chunk

    return end_call_tool_call if path == "end_call" else end_node_reply


@pytest.mark.parametrize("path", PATHS)
async def test_the_goodbye_plays_out_past_the_generation_timeout(path, monkeypatch):
    # A slow LLM turn leaves little of the generation timeout for the goodbye, whose playout must not count against it.
    monkeypatch.setattr("bolna.agent_manager.task_manager.LLM_GENERATION_TIMEOUT_S", PLAYOUT_S / 2)
    tm = _task_manager()
    tm.turn_based_conversation = False
    tm.language = "en"
    tm.llm_config = {"model": "m"}
    tm.llm_latencies = SimpleNamespace(turn_latencies=[])
    tm.non_fatal_llm_error_events = []
    tm.prompt_transcript_due = lambda speculative=False: False
    tm._inject_language_instruction = lambda messages: messages
    tm._TaskManager__store_into_history = MagicMock()
    tm.tools["llm_agent"] = SimpleNamespace(generate=closing_turn(path))
    mark_ids = _queue_goodbye(tm, CHUNKS)
    t0 = time.monotonic()
    player = asyncio.create_task(_play_out(tm, mark_ids))

    await tm._TaskManager__do_llm_generation([], {"turn_id": 1, "response_uid": "u", "sequence_id": 1}, "synthesizer")
    await asyncio.wait_for(tm._end_call_hangup_task, timeout=PLAYOUT_S + GRACE_S)
    played_s = await player - t0

    assert tm.armed_at, "the goodbye never committed its disconnect"
    assert played_s <= tm.armed_at[0] - t0 < played_s + PROMPT_S


async def test_a_reply_while_the_goodbye_waits_on_its_next_sentence_still_barges_in():
    # The queued audio has played and nothing is playing, but the goodbye is not over.
    call = await _goodbye_call(
        "end_call", [(PLAYOUT_S + 0.1, _final("hold on I need one more thing"))], synthesizing=True
    )

    assert call.resumed
    assert call.armed_s is None


@pytest.mark.parametrize("goodbye_began", ["before_the_decision", "during_the_decision"])
async def test_no_language_switch_lands_on_the_goodbye(language_switch_tm, goodbye_began):
    # Switching the voice drops the goodbye audio not yet rendered, so the switch is abandoned.
    tm = language_switch_tm()
    decision = await tm.language_switcher.decide()

    async def decide_while_the_goodbye_begins(*args, **kwargs):
        tm._end_call_in_progress = True
        return decision

    if goodbye_began == "before_the_decision":
        tm._end_call_in_progress = True
    else:
        tm.language_switcher.decide = AsyncMock(side_effect=decide_while_the_goodbye_begins)

    await TaskManager._TaskManager__run_language_switch(tm, "garbled hi", {"sequence_id": 1}, "hi")

    tm.switch_language.assert_not_awaited()
    tm._TaskManager__cleanup_downstream_tasks.assert_not_awaited()
