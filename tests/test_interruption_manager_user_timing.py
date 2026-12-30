"""user_bot_latencies: the user's start and end must describe the same utterance on the same clock.

The start used to be when the first interim transcript arrived, an ASR delay after the caller began,
while the end is the provider's measured speech end — so short replies ended before they started.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bolna.agent_manager import interruption_manager as module
from bolna.agent_manager.interruption_manager import InterruptionManager
from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.conversation_history import ConversationHistory


def at(seconds):
    return patch.object(module.time, "time", return_value=seconds)


def test_the_provider_onset_is_the_user_start():
    im = InterruptionManager()
    with at(101.0):
        im.on_user_speech_started(user_start_ts_wall=100.0)  # first interim lands 1 s after onset
    with at(101.4):
        im.on_user_speech_ended(user_stop_ts_wall=100.4)
    with at(102.0):
        im.on_agent_speech_started(sequence_id=1)

    (entry,) = im.user_bot_latencies
    assert entry["user_start_s"] == 100.0
    assert entry["user_start_s"] < entry["user_end_s"] == 100.4


def test_without_an_onset_the_interim_arrival_is_kept():
    im = InterruptionManager()
    with at(101.0):
        im.on_user_speech_started()
    with at(101.4):
        im.on_user_speech_ended(user_stop_ts_wall=101.3)
    with at(102.0):
        im.on_agent_speech_started(sequence_id=1)

    assert im.user_bot_latencies[0]["user_start_s"] == 101.0


def test_a_later_segment_of_the_same_provider_turn_keeps_its_onset():
    im = InterruptionManager()
    with at(101.0):
        im.on_user_speech_started(user_start_ts_wall=100.0)
    with at(101.4):
        im.on_user_speech_ended(user_stop_ts_wall=100.4)
    with at(101.9):
        im.on_user_speech_started(user_start_ts_wall=100.0)  # second segment, after the speech end
    with at(102.1):
        im.on_user_speech_ended(user_stop_ts_wall=100.4)
    with at(102.5):
        im.on_agent_speech_started(sequence_id=1)

    (entry,) = im.user_bot_latencies
    assert entry["user_start_s"] == 100.0
    assert entry["user_end_s"] == 100.4


def test_an_onset_in_the_future_is_ignored():
    im = InterruptionManager()
    with at(101.0):
        im.on_user_speech_started(user_start_ts_wall=101.5)

    assert im._last_user_start_ts == 101.0


def test_speech_begun_after_the_utterance_ended_does_not_move_its_start():
    im = InterruptionManager()
    with at(101.0):
        im.on_user_speech_started(user_start_ts_wall=100.0)
    with at(101.4):
        im.on_user_speech_ended(user_stop_ts_wall=100.4)
    with at(101.8):
        im.on_user_speech_started(user_start_ts_wall=101.6)  # caller starts again, never finishes
    with at(102.0):
        im.on_agent_speech_started(sequence_id=1)

    (entry,) = im.user_bot_latencies
    assert entry["user_start_s"] == 100.0
    assert entry["user_end_s"] == 100.4


def test_a_barge_in_event_records_the_onset():
    im = InterruptionManager()
    with at(101.0):
        im.on_user_speech_started(user_start_ts_wall=100.2)
        im.on_interruption_triggered(asr_turn_id=3)

    assert im.interruption_events[-1]["user_start_s"] == 100.2


def test_a_barge_in_event_ends_at_the_provider_speech_end():
    im = InterruptionManager()
    with at(101.0):
        im.on_user_speech_started(user_start_ts_wall=100.2)
        im.on_interruption_triggered(asr_turn_id=3)
    with at(102.0):
        im.on_user_speech_ended(user_stop_ts_wall=101.1)  # transcript lands after endpointing

    event = im.interruption_events[-1]
    assert (event["user_start_s"], event["user_end_s"]) == (100.2, 101.1)


def test_a_quick_resume_keeps_its_onset_even_when_the_previous_end_was_estimated_late():
    im = InterruptionManager()
    with at(101.0):
        im.on_user_speech_started(user_start_ts_wall=100.0)
    with at(102.0):
        im.on_user_speech_ended(stop_offset_ms=0)  # no provider stop: estimated at 102.0, after the real end
    with at(102.5):
        im.on_user_speech_started(user_start_ts_wall=101.8)

    assert im._last_user_start_ts == 101.8


def test_a_resume_before_a_late_estimated_end_does_not_lend_its_start_to_the_answered_turn():
    im = InterruptionManager()
    with at(101.0):
        im.on_user_speech_started(user_start_ts_wall=100.0)
    with at(102.0):
        im.on_user_speech_ended(stop_offset_ms=0)  # no provider stop: estimated at 102.0, after the real end
    with at(102.5):
        im.on_user_speech_started(user_start_ts_wall=101.8)  # next utterance, onset before that estimate
    with at(103.0):
        im.on_agent_speech_started(sequence_id=1)

    (entry,) = im.user_bot_latencies
    assert (entry["user_start_s"], entry["user_end_s"]) == (100.0, 102.0)


def test_a_start_stamped_after_the_utterance_ended_is_dropped_rather_than_inverted():
    im = InterruptionManager()
    with at(101.0):
        im.on_user_speech_started()  # no onset: stamped when the first interim arrived
    with at(101.5):
        im.on_user_speech_ended(user_stop_ts_wall=100.8)  # the provider says speech ended before that
    with at(102.0):
        im.on_agent_speech_started(sequence_id=1)

    (entry,) = im.user_bot_latencies
    assert entry["user_start_s"] is None
    assert entry["user_first_start_s"] is None
    assert entry["user_end_s"] == 100.8


def answered_turn(im, start, end, sequence_id):
    with at(start + 0.2):
        im.on_user_speech_started(user_start_ts_wall=start)
    with at(end + 0.3):
        im.on_user_speech_ended(user_stop_ts_wall=end)
    with at(end + 1.0):
        im.on_agent_speech_started(sequence_id=sequence_id)


def test_a_turn_begun_under_agent_audio_gets_its_own_start():
    im = InterruptionManager()
    answered_turn(im, 44.8, 46.0, sequence_id=7)
    with at(62.6):
        im.note_ignored_interim()  # first words too short to barge in, no provider onset
    assert not im.is_user_speaking()  # the barge-in gate is untouched
    with at(63.3):
        im.on_user_speech_ended(user_stop_ts_wall=62.9)
    with at(64.0):
        im.on_agent_speech_started(sequence_id=8)

    assert im.user_bot_latencies[-1]["user_start_s"] == 62.6


def test_an_ignored_interim_stamps_the_provider_onset():
    im = InterruptionManager()
    answered_turn(im, 44.8, 46.0, sequence_id=7)
    with at(62.6):
        im.note_ignored_interim(user_start_ts_wall=62.5)
    with at(63.3):
        im.on_user_speech_ended(user_stop_ts_wall=62.9)
    with at(64.0):
        im.on_agent_speech_started(sequence_id=8)

    assert im.user_bot_latencies[-1]["user_start_s"] == 62.5


def test_a_later_interim_of_the_same_utterance_keeps_the_ignored_interims_start():
    im = InterruptionManager()
    answered_turn(im, 44.8, 46.0, sequence_id=7)
    with at(62.6):
        im.note_ignored_interim()
    with at(63.5):
        im.on_user_speech_started()  # agent audio stopped, the caller is still talking

    assert im._last_user_start_ts == 62.6


def test_an_answered_start_is_not_reused_by_a_turn_whose_start_was_never_stamped():
    im = InterruptionManager()
    answered_turn(im, 44.8, 46.0, sequence_id=7)
    with at(63.3):
        im.on_user_speech_ended(user_stop_ts_wall=62.9)  # a final with no interim before it
    with at(64.0):
        im.on_agent_speech_started(sequence_id=8)

    assert im.user_bot_latencies[-1]["user_start_s"] is None


def test_speech_in_progress_when_the_reply_starts_keeps_its_start():
    im = InterruptionManager()
    with at(101.0):
        im.on_user_speech_started(user_start_ts_wall=100.0)
    with at(101.4):
        im.on_user_speech_ended(user_stop_ts_wall=100.4)
    with at(101.9):
        im.on_user_speech_started(user_start_ts_wall=100.0)  # second segment of the same provider turn
    with at(102.0):
        im.on_agent_speech_started(sequence_id=1)
    with at(102.5):
        im.on_interruption_triggered(asr_turn_id=2)

    assert im.interruption_events[-1]["user_start_s"] == 100.0


def listening_task_manager(interruption_manager):
    """Just enough of a TaskManager for _listen_transcriber to judge an interim while agent audio plays."""
    tm = MagicMock()
    tm.hangup_triggered = False
    tm._end_call_in_progress = False
    tm.function_call_in_flight = False
    tm.has_transfer = False
    tm.stream = True
    tm.response_in_pipeline = False
    tm.number_of_words_for_interruption = interruption_manager.number_of_words_for_interruption
    tm.regen_settle_armed = MagicMock(return_value=False)
    tm.transcriber_output_queue = asyncio.Queue()
    tm.process_transcriber_request = AsyncMock(return_value=0)
    tm._get_next_step = MagicMock(return_value="llm")
    tm.tools = {"input": MagicMock(), "transcriber": MagicMock()}
    tm.tools["input"].welcome_message_played = MagicMock(return_value=True)
    tm.tools["input"].is_audio_being_played_to_user = MagicMock(return_value=True)
    tm.conversation_history = ConversationHistory([{"role": "system", "content": "prompt"}])
    tm.interruption_manager = interruption_manager
    tm._TaskManager__cleanup_downstream_tasks = AsyncMock()
    tm._should_ignore_transcriber_input = TaskManager._should_ignore_transcriber_input.__get__(tm, TaskManager)
    tm._listen_transcriber = TaskManager._listen_transcriber.__get__(tm, TaskManager)
    return tm


@pytest.mark.asyncio
async def test_a_short_interim_over_agent_audio_stamps_its_onset_without_barging_in():
    im = InterruptionManager(number_of_words_for_interruption=3)
    tm = listening_task_manager(im)
    onset = module.time.time() - 0.4
    await tm.transcriber_output_queue.put(
        {
            "data": {"type": "interim_transcript_received", "content": "yes but"},
            "meta_info": {"io": "plivo", "sequence_id": 2, "user_start_ts_wall": onset},
        }
    )
    try:
        await asyncio.wait_for(tm._listen_transcriber(), timeout=0.3)
    except asyncio.TimeoutError:
        pass

    assert im._last_user_start_ts == onset
    assert not im.is_user_speaking()
    tm._TaskManager__cleanup_downstream_tasks.assert_not_awaited()
