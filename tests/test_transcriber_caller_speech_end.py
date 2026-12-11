"""Every ASR vendor's final places the caller's speech end by inbound frame energy, one method for all.

The end used to be whatever each vendor had: word timings for some, the final's arrival less an endpointing guess
for others, the arrival itself for the rest, so ASR latency read about 0 for several vendors and end-to-end left out
the endpointing wait. At each final the end of the caller's last voiced run now becomes the turn's user_speech_end
and the stop time the interruption manager uses; the provider's own end, where it has one, is kept beside it.
"""

import asyncio
import json
import time as real_time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from bolna.agent_manager import interruption_manager
from bolna.agent_manager.interruption_manager import InterruptionManager
from bolna.agent_manager.task_manager import unanswered_turn_start_ms
from bolna.constants import SONIOX_ENDPOINT_TOKEN
from bolna.enums import SpeechTimeSource
from bolna.transcriber import base_transcriber, openai_transcriber
from bolna.transcriber.assemblyai_transcriber import AssemblyAITranscriber
from bolna.transcriber.azure_transcriber import AzureTranscriber
from bolna.transcriber.base_transcriber import BaseTranscriber
from bolna.transcriber.deepgram_transcriber import DeepgramTranscriber
from bolna.transcriber.elevenlabs_transcriber import ElevenLabsTranscriber
from bolna.transcriber.gemini_transcriber import GeminiTranscriber
from bolna.transcriber.gladia_transcriber import GladiaTranscriber
from bolna.transcriber.google_transcriber import GoogleTranscriber
from bolna.transcriber.openai_transcriber import OpenAITranscriber
from bolna.transcriber.pixa_transcriber import PixaTranscriber
from bolna.transcriber.realtime_transcriber import RealtimeTranscriber
from bolna.transcriber.sarvam_transcriber import SarvamTranscriber
from bolna.transcriber.smallest_transcriber import SmallestTranscriber
from bolna.transcriber.soniox_transcriber import SonioxTranscriber
from tests.test_split_utterance_tail_not_dropped import _drive as drive_task_manager
from tests.test_split_utterance_tail_not_dropped import _make_tm as make_listening_task_manager
from tests.test_transcriber_caller_energy import CLEAN_LINE, SPEECH, background, send


class Clock:
    """`time` for base_transcriber: the moment the final arrives, set by the test."""

    def __init__(self, now):
        self.now = now

    def time(self):
        return self.now

    def __getattr__(self, name):
        return getattr(real_time, name)


@pytest.fixture
def clock(monkeypatch):
    clock = Clock(108.0)
    monkeypatch.setattr(base_transcriber, "time", clock)
    return clock


def turn_begun_at(onset, offset_ms=0):
    t = BaseTranscriber()
    t.meta_info = {"user_start_ts_wall": onset, "user_stop_offset_ms": offset_ms}
    return t


def a_caller_who_spoke_from_105_to_107(t, mulaw=False):
    """A clean line from 100 s, the caller voiced in the frames sent 105.0 to 106.8 s, then quiet to 107.8 s."""
    send(t, [CLEAN_LINE] * 25 + [SPEECH] * 10 + [CLEAN_LINE] * 5, 100.0, mulaw=mulaw)


# The shared helper


@pytest.mark.parametrize("mulaw", [False, True])
def test_the_speech_end_is_the_last_voiced_frame_for_mulaw_and_linear16(clock, mulaw):
    t = turn_begun_at(105.0)
    a_caller_who_spoke_from_105_to_107(t, mulaw)

    stamp = t.stamp_caller_speech_end(None)

    assert t.meta_info["user_stop_ts_wall"] == pytest.approx(106.8)
    assert stamp == {
        "user_speech_start_epoch_ms": 105_000,
        "speech_start_source": SpeechTimeSource.PROVIDER.value,
        "user_speech_end_epoch_ms": pytest.approx(106_800),
        "provider_speech_end_epoch_ms": None,
        "speech_end_source": SpeechTimeSource.ENERGY.value,
    }


def test_the_providers_own_end_is_kept_beside_the_energy_end(clock):
    t = turn_begun_at(105.0)
    a_caller_who_spoke_from_105_to_107(t)

    stamp = t.stamp_caller_speech_end(None, provider_end_wall=106.5)

    assert stamp["user_speech_end_epoch_ms"] == pytest.approx(106_800)
    assert stamp["provider_speech_end_epoch_ms"] == pytest.approx(106_500)
    assert stamp["speech_end_source"] == SpeechTimeSource.ENERGY.value


def test_without_a_published_onset_the_turn_starts_at_the_rows_start(clock):
    t = BaseTranscriber()
    t.meta_info = {}
    a_caller_who_spoke_from_105_to_107(t)

    assert t.stamp_caller_speech_end(105_000)["speech_end_source"] == SpeechTimeSource.ENERGY.value
    assert t.stamp_caller_speech_end(107_000)["speech_end_source"] == SpeechTimeSource.ESTIMATED.value


def nothing_sent(t):
    pass


def only_line_noise(t):
    send(t, background(-30, 40), 100.0)


def voiced_only_before_the_turn(t):
    send(t, [CLEAN_LINE] * 10 + [SPEECH] * 5 + [CLEAN_LINE] * 25, 100.0)


@pytest.mark.parametrize("caller_frames", [nothing_sent, only_line_noise, voiced_only_before_the_turn])
def test_with_no_voiced_frame_in_the_turn_the_providers_end_is_used(clock, caller_frames):
    t = turn_begun_at(105.0)
    caller_frames(t)

    stamp = t.stamp_caller_speech_end(None, provider_end_wall=106.5)

    assert t.meta_info["user_stop_ts_wall"] == 106.5
    assert stamp["speech_end_source"] == SpeechTimeSource.PROVIDER.value


@pytest.mark.parametrize("caller_frames", [nothing_sent, only_line_noise, voiced_only_before_the_turn])
def test_with_no_voiced_frame_and_no_provider_end_the_vendors_estimate_is_used(clock, caller_frames):
    t = turn_begun_at(105.0, offset_ms=500)
    caller_frames(t)

    stamp = t.stamp_caller_speech_end(None)

    assert t.meta_info["user_stop_ts_wall"] == pytest.approx(clock.now - 0.5)
    assert stamp["speech_end_source"] == SpeechTimeSource.ESTIMATED.value
    assert stamp["provider_speech_end_epoch_ms"] is None


def test_a_provider_end_after_the_final_arrived_is_not_used(clock):
    t = turn_begun_at(105.0)

    stamp = t.stamp_caller_speech_end(None, provider_end_wall=clock.now + 0.5)

    assert t.meta_info["user_stop_ts_wall"] == clock.now
    assert stamp["speech_end_source"] == SpeechTimeSource.ESTIMATED.value
    assert stamp["provider_speech_end_epoch_ms"] is None


def test_the_speech_end_never_lands_after_the_final(clock):
    t = turn_begun_at(105.0)
    a_caller_who_spoke_from_105_to_107(t)
    clock.now = 106.0  # stamped before the last voiced frame's send time

    stamp = t.stamp_caller_speech_end(None, estimated_end_wall=107.0)

    assert t.meta_info["user_stop_ts_wall"] == 106.0
    assert stamp["speech_end_source"] == SpeechTimeSource.ESTIMATED.value


def test_the_speech_end_never_lands_before_the_turns_start(clock):
    t = turn_begun_at(107.0, offset_ms=2000)
    voiced_only_before_the_turn(t)

    stamp = t.stamp_caller_speech_end(None, provider_end_wall=106.5)

    # Energy and the provider both place it before the turn began, and the estimate (now less 2 s) would too.
    assert t.meta_info["user_stop_ts_wall"] == 107.0
    assert stamp["speech_end_source"] == SpeechTimeSource.ESTIMATED.value
    assert stamp["provider_speech_end_epoch_ms"] == pytest.approx(106_500)


# A sound after the utterance, before its final arrives


def test_a_short_sound_after_a_pause_is_not_taken_as_the_end_of_the_utterance_before_it(clock):
    t = turn_begun_at(105.0)
    send(t, [CLEAN_LINE] * 25 + [SPEECH] * 10 + [CLEAN_LINE] * 3 + [SPEECH] + [CLEAN_LINE] * 4, 100.0)
    clock.now = 108.8
    assert t.last_vocal_frame_time == pytest.approx(107.6)

    t.stamp_caller_speech_end(None, provider_end_wall=106.6)

    assert t.meta_info["user_stop_ts_wall"] == pytest.approx(106.8)


def test_the_next_utterance_already_under_way_is_not_taken_as_the_end_of_this_one(clock):
    t = turn_begun_at(105.0)
    send(t, [CLEAN_LINE] * 25 + [SPEECH] * 10 + [CLEAN_LINE] * 3 + [SPEECH] * 3, 100.0)
    clock.now = 108.2
    assert t.caller_speaking is True

    stamp = t.stamp_caller_speech_end(None, provider_end_wall=106.6)

    assert t.meta_info["user_stop_ts_wall"] == pytest.approx(106.8)
    assert stamp["speech_end_source"] == SpeechTimeSource.ENERGY.value


def test_an_estimate_bounds_the_search_like_a_providers_end(clock):
    t = turn_begun_at(105.0, offset_ms=1000)
    send(t, [CLEAN_LINE] * 25 + [SPEECH] * 10 + [CLEAN_LINE] * 3 + [SPEECH] + [CLEAN_LINE] * 2, 100.0)
    clock.now = 108.2  # the vendor waits 1 s of silence, so its utterance ended by 107.2, before the sound

    t.stamp_caller_speech_end(None)

    assert t.meta_info["user_stop_ts_wall"] == pytest.approx(106.8)


def test_without_a_provider_end_or_endpointing_wait_a_short_sound_before_the_final_is_taken_as_the_end(clock):
    """Known limit: with nothing to say where the utterance ended, a later short sound can't be told apart."""
    t = turn_begun_at(105.0)
    send(t, [CLEAN_LINE] * 25 + [SPEECH] * 10 + [CLEAN_LINE] * 3 + [SPEECH] + [CLEAN_LINE] * 4, 100.0)
    clock.now = 108.8

    t.stamp_caller_speech_end(None)

    assert t.meta_info["user_stop_ts_wall"] == pytest.approx(107.6)


# The caller's start, from energy where the vendor publishes no onset


def no_onset_turn(previous_final_wall):
    t = BaseTranscriber()
    t.meta_info = {}
    t.previous_final_wall = previous_final_wall
    return t


def test_a_short_reply_heard_before_its_first_transcript_keeps_its_start_and_end(clock):
    t = no_onset_turn(previous_final_wall=101.0)
    send(t, [CLEAN_LINE] * 25 + [SPEECH] * 2 + [CLEAN_LINE] * 10, 100.0)  # voiced in the frames sent 105.0, 105.2
    clock.now = 107.4

    stamp = t.stamp_caller_speech_end(105_600)  # the first transcript arrived at 105.6 s, after the reply ended

    assert stamp["user_speech_start_epoch_ms"] == pytest.approx(104_800)
    assert stamp["user_speech_end_epoch_ms"] == pytest.approx(105_200)
    assert stamp["speech_start_source"] == stamp["speech_end_source"] == SpeechTimeSource.ENERGY.value
    assert t.meta_info["user_energy_start_ts_wall"] == pytest.approx(104.8)
    assert "user_start_ts_wall" not in t.meta_info


def test_the_start_is_the_utterances_first_word_across_short_pauses(clock):
    t = no_onset_turn(previous_final_wall=101.0)
    words_and_pauses = [SPEECH] * 3 + [CLEAN_LINE] + [SPEECH] * 3 + [CLEAN_LINE] * 2 + [SPEECH] * 4
    send(t, [CLEAN_LINE] * 20 + words_and_pauses + [CLEAN_LINE] * 5, 100.0)  # voice from the frame sent at 104.0
    clock.now = 107.6

    stamp = t.stamp_caller_speech_end(None)

    assert stamp["user_speech_start_epoch_ms"] == pytest.approx(103_800)
    assert stamp["user_speech_end_epoch_ms"] == pytest.approx(106_400)


def test_a_long_choppy_utterance_still_starts_at_its_first_word(clock):
    t = no_onset_turn(previous_final_wall=101.0)
    choppy = ([SPEECH] + [CLEAN_LINE]) * 30  # 30 voiced stretches, each after a 0.2 s dip
    send(t, [CLEAN_LINE] * 20 + choppy + [CLEAN_LINE] * 5, 100.0)
    clock.now = 117.0

    stamp = t.stamp_caller_speech_end(None)

    assert stamp["user_speech_start_epoch_ms"] == pytest.approx(103_800)
    assert stamp["user_speech_end_epoch_ms"] == pytest.approx(115_600)


def test_a_pause_longer_than_the_gap_starts_a_new_utterance(clock):
    t = no_onset_turn(previous_final_wall=101.0)
    send(t, [CLEAN_LINE] * 20 + [SPEECH] * 3 + [CLEAN_LINE] * 4 + [SPEECH] * 3 + [CLEAN_LINE] * 5, 100.0)
    clock.now = 107.0

    stamp = t.stamp_caller_speech_end(None)

    # 0.8 s of quiet after the first stretch, longer than the 0.6 s gap: the utterance began after it.
    assert stamp["user_speech_start_epoch_ms"] == pytest.approx(105_200)
    assert stamp["user_speech_end_epoch_ms"] == pytest.approx(105_800)


ECHO_THEN_REPLY = [CLEAN_LINE] * 20 + [SPEECH] * 3 + [CLEAN_LINE] + [SPEECH] * 3 + [CLEAN_LINE] * 5


def test_voice_before_the_previous_final_is_not_taken_as_the_start(clock):
    t = no_onset_turn(previous_final_wall=None)
    clock.now = 104.5
    t.stamp_caller_speech_end(None)  # the previous turn's final
    assert t.previous_final_wall == 104.5
    # Its last words (or the agent's echo) end 0.2 s before this reply begins.
    send(t, ECHO_THEN_REPLY, 100.0)
    clock.now = 106.4

    stamp = t.stamp_caller_speech_end(None)

    assert stamp["user_speech_start_epoch_ms"] == pytest.approx(104_600)


def test_voice_running_across_the_previous_final_starts_at_that_final(clock):
    t = no_onset_turn(previous_final_wall=104.1)
    send(t, ECHO_THEN_REPLY, 100.0)
    clock.now = 106.4

    stamp = t.stamp_caller_speech_end(None)

    assert stamp["user_speech_start_epoch_ms"] == pytest.approx(104_100)


def test_a_first_final_is_bounded_by_its_rows_start(clock):
    t = no_onset_turn(previous_final_wall=None)
    send(t, [CLEAN_LINE] * 25 + [SPEECH] * 2 + [CLEAN_LINE] * 10, 100.0)
    clock.now = 107.4

    stamp = t.stamp_caller_speech_end(105_600)

    # No previous final, and voice before the first transcript could be the welcome's echo: nothing from energy.
    assert stamp["speech_start_source"] == stamp["speech_end_source"] == SpeechTimeSource.ESTIMATED.value
    assert stamp["user_speech_start_epoch_ms"] == 105_600
    assert "user_energy_start_ts_wall" not in t.meta_info


def test_a_published_onset_stays_the_start(clock):
    t = turn_begun_at(105.0)
    t.meta_info["user_energy_start_ts_wall"] = 90.0  # left by an earlier turn
    t.previous_final_wall = 101.0
    send(t, ECHO_THEN_REPLY, 100.0)  # voice from 103.8 s would otherwise merge into this utterance
    clock.now = 106.4

    stamp = t.stamp_caller_speech_end(None)

    assert stamp["user_speech_start_epoch_ms"] == 105_000
    assert stamp["speech_start_source"] == SpeechTimeSource.PROVIDER.value
    assert t.meta_info["user_start_ts_wall"] == 105.0
    assert "user_energy_start_ts_wall" not in t.meta_info


class VoicedRunReadAcrossAThreadSwitch(list):
    """A voiced run whose copy lets the event-loop sender in, as a thread switch would, to add the next run."""

    def __init__(self, run, transcriber):
        super().__init__(run)
        self.transcriber = transcriber

    def __iter__(self):
        self.transcriber.caller_voiced_runs.append([107.5, 107.6])
        return super().__iter__()


def test_googles_final_on_its_grpc_thread_keeps_its_row_while_the_sender_adds_a_run(clock):
    with patch("bolna.transcriber.google_transcriber.speech.SpeechClient"):
        t = GoogleTranscriber("plivo", input_queue=asyncio.Queue(), output_queue=asyncio.Queue())
    t.meta_info = {"request_id": "test-request"}
    t.current_turn_id, t.current_turn_start_time, t._turn_start_epoch_ms = 1, real_time.perf_counter(), 104_000.0
    t.caller_voiced_runs.extend([VoicedRunReadAcrossAThreadSwitch([105.0, 106.0], t), [106.2, 106.8]])

    t._append_turn_latency("book a table")

    [row] = t.turn_latencies
    assert row["final_transcript"] == "book a table"
    assert (row["user_speech_start_epoch_ms"], row["user_speech_end_epoch_ms"]) == (105_000, 106_800)
    assert row["speech_end_source"] == SpeechTimeSource.ENERGY.value


def at(seconds):
    return patch.object(interruption_manager.time, "time", return_value=seconds)


def test_the_latency_snapshot_takes_the_energy_start_where_the_arrival_came_after_the_end():
    im = InterruptionManager()
    with at(105.6):
        im.on_user_speech_started()  # no onset: the first transcript's arrival stands in
    with at(107.4):
        im.on_user_speech_ended(user_stop_ts_wall=105.2, utterance_start_ts_wall=104.8)
    with at(108.0):
        im.on_agent_speech_started(sequence_id=1)

    [reply] = im.user_bot_latencies
    assert (reply["user_start_s"], reply["user_end_s"]) == (104.8, 105.2)
    # Only the row takes it: the caller's stamped start is still the arrival.
    assert im._last_user_start_ts == 105.6


def test_an_energy_start_after_the_end_is_not_used():
    im = InterruptionManager()
    with at(105.0):
        im.on_user_speech_started()
    with at(107.4):
        im.on_user_speech_ended(user_stop_ts_wall=106.0, utterance_start_ts_wall=106.5)
    with at(108.0):
        im.on_agent_speech_started(sequence_id=1)

    assert im.user_bot_latencies[0]["user_start_s"] == 105.0


def test_an_answered_reply_still_frees_its_stamped_start():
    im = InterruptionManager()
    with at(105.0):
        im.on_user_speech_started()
    with at(107.4):
        im.on_user_speech_ended(user_stop_ts_wall=106.0, utterance_start_ts_wall=104.8)
    with at(108.0):
        im.on_agent_speech_started(sequence_id=1)

    assert im.user_bot_latencies[0]["user_start_s"] == 104.8
    assert im._last_user_start_ts == -1
    with at(110.0):
        im.on_user_speech_ended(user_stop_ts_wall=109.5)
    with at(111.0):
        im.on_agent_speech_started(sequence_id=2)
    assert im.user_bot_latencies[1]["user_start_s"] is None


@pytest.mark.asyncio
async def test_task_manager_hands_the_energy_start_to_the_latency_snapshot_and_still_answers():
    tm = make_listening_task_manager(audio_playing=False, response_in_pipeline=False)
    final = {
        "data": {"type": "transcript", "content": "yes"},
        "meta_info": {"io": "plivo", "sequence_id": 2, "user_stop_ts_wall": 105.2, "user_energy_start_ts_wall": 104.8},
    }

    await drive_task_manager(tm, final)

    assert tm.interruption_manager.pending_utterance_start_ts == 104.8
    tm._handle_transcriber_output.assert_awaited_once()


@pytest.mark.parametrize(
    "turn, start_ms",
    [
        ({"speech_start_source": "energy", "user_speech_start_ms": 4_800, "asr_turn_start_ms": 5_600}, 4_800),
        ({"speech_start_source": "provider", "user_speech_start_ms": 4_800, "asr_turn_start_ms": 5_600}, 5_600),
        ({"speech_start_source": "estimated", "user_speech_start_ms": 5_600, "asr_start_ms": 5_700}, 5_700),
    ],
)
def test_an_unanswered_turn_starts_at_its_energy_start_when_it_has_one(turn, start_ms):
    assert unanswered_turn_start_ms(turn) == start_ms


# End to end


class Socket:
    """Replays provider messages to a receiver; accepts sends."""

    def __init__(self, messages=()):
        self.messages = list(messages)

    async def __aiter__(self):
        for message in self.messages:
            yield message if isinstance(message, str) else json.dumps(message)

    async def send(self, data):
        pass

    async def close(self):
        pass


async def drain(t, messages, receiver=None):
    return [packet async for packet in (receiver or t.receiver)(Socket(messages))]


def make(cls, **kwargs):
    t = cls("plivo", input_queue=asyncio.Queue(), output_queue=asyncio.Queue(), transcriber_key="test-key", **kwargs)
    t.meta_info = {"request_id": "test-request"}
    return t


def transcripts(packets):
    return [p for p in packets if isinstance(p["data"], dict) and p["data"].get("type") == "transcript"]


def queued_transcripts(t):
    packets = []
    while not t.transcriber_output_queue.empty():
        packets.append(t.transcriber_output_queue.get_nowait())
    return transcripts(packets)


def elevenlabs_partial(text):
    return {"message_type": "partial_transcript", "text": text}


@pytest.mark.asyncio
async def test_end_to_end_latency_runs_from_the_callers_energy_end(clock):
    """ElevenLabs gives no speech end: the reply's latency used to start when its commit arrived."""
    t = make(ElevenLabsTranscriber)
    await drain(t, [elevenlabs_partial("I want to")])
    caller_from = real_time.time() + 1.0
    send(t, [CLEAN_LINE] * 25 + [SPEECH] * 10 + [CLEAN_LINE] * 10, caller_from)
    clock.now = caller_from + 9.0
    committed = {"message_type": "committed_transcript_with_timestamps", "text": "I want to book a table"}
    [transcript] = transcripts(await drain(t, [committed]))

    im = InterruptionManager()
    meta = transcript["meta_info"]
    # As task_manager hands a final to the interruption manager.
    with patch.object(interruption_manager.time, "time", return_value=caller_from + 9.0):
        im.on_user_speech_ended(
            stop_offset_ms=meta.get("user_stop_offset_ms", 0), user_stop_ts_wall=meta.get("user_stop_ts_wall")
        )
    with patch.object(interruption_manager.time, "time", return_value=caller_from + 10.0):
        im.on_agent_speech_started(sequence_id=1)

    [reply] = im.user_bot_latencies
    assert reply["user_end_s"] == pytest.approx(caller_from + 6.8)
    assert reply["latency_ms"] == pytest.approx(3200, abs=1)
    assert t.turn_latencies[-1]["speech_end_source"] == SpeechTimeSource.ENERGY.value


def elevenlabs_committed_text(text):
    return {"message_type": "committed_transcript_with_timestamps", "text": text}


@pytest.mark.asyncio
async def test_a_yes_heard_before_its_first_partial_keeps_its_start_and_end_in_the_reply_row(clock):
    """ElevenLabs publishes no onset. A short reply can end before its first partial arrives, and the snapshot used to
    drop a start stamped on that arrival as coming after the end."""
    t = make(ElevenLabsTranscriber)
    heard_at = real_time.time()
    clock.now = heard_at - 6.0
    await drain(t, [elevenlabs_partial("hello"), elevenlabs_committed_text("hello there")])  # the previous turn
    send(t, [CLEAN_LINE] * 10 + [SPEECH] * 3 + [CLEAN_LINE] * 7, heard_at - 4.0)  # "yes" in frames sent -2.0 to -1.6 s
    *_, interim = await drain(t, [elevenlabs_partial("yes")])  # speech_started, then the interim
    clock.now = heard_at + 0.8
    [transcript] = transcripts(await drain(t, [elevenlabs_committed_text("yes")]))

    meta = transcript["meta_info"]
    assert "user_start_ts_wall" not in meta  # barge-in and trimming still see no onset
    assert meta["user_energy_start_ts_wall"] == pytest.approx(heard_at - 2.2)
    assert meta["user_stop_ts_wall"] == pytest.approx(heard_at - 1.6)
    assert t.turn_latencies[-1]["speech_start_source"] == SpeechTimeSource.ENERGY.value

    # As task_manager hands the interim and then the final to the interruption manager.
    im = InterruptionManager()
    with at(heard_at + 0.1):
        im.on_user_speech_started(interim["meta_info"].get("user_start_ts_wall"))
    with at(heard_at + 0.8):
        im.on_user_speech_ended(
            stop_offset_ms=meta.get("user_stop_offset_ms", 0),
            user_stop_ts_wall=meta.get("user_stop_ts_wall"),
            utterance_start_ts_wall=meta.get("user_energy_start_ts_wall"),
        )
    with at(heard_at + 1.5):
        im.on_agent_speech_started(sequence_id=1)

    [reply] = im.user_bot_latencies
    assert reply["user_start_s"] == pytest.approx(heard_at - 2.2)
    assert reply["user_end_s"] == pytest.approx(heard_at - 1.6)


STREAM_START_S = 1000.0


def with_sent_audio(t):
    """Stream audio second s was sent at wall 1000 + s, in 0.1 s frames."""
    for index in range(200):
        t.record_audio_frame(0.1, (STREAM_START_S + (index + 1) * 0.1) * 1000)
    return t


def nova():
    return with_sent_audio(make(DeepgramTranscriber, model="nova-3", language="en", stream=True))


def deepgram_results(transcript, start, end, is_final=True, speech_final=True):
    tokens = transcript.split()
    step = (end - start) / len(tokens)
    words = [{"word": w, "start": start + i * step, "end": start + (i + 1) * step} for i, w in enumerate(tokens)]
    return {
        "type": "Results",
        "channel": {"alternatives": [{"transcript": transcript, "words": words}]},
        "is_final": is_final,
        "speech_final": speech_final,
        "start": start,
        "duration": end - start,
        "metadata": {"request_id": "test-request"},
    }


@pytest.mark.asyncio
async def test_a_deepgram_speech_final_ends_at_the_last_voiced_frame_and_keeps_the_word_end():
    t = nova()
    # Words 10 s to 12 s of audio; the caller's voice runs 400 ms past the last word's end.
    send(t, [CLEAN_LINE] * 49, STREAM_START_S + 0.2)
    send(t, [SPEECH] * 13, STREAM_START_S + 10.0)
    send(t, [CLEAN_LINE] * 5, STREAM_START_S + 12.6)

    [transcript] = transcripts(await drain(t, [deepgram_results("book a table", 10.0, 12.0)]))

    assert transcript["meta_info"]["user_stop_ts_wall"] == pytest.approx(STREAM_START_S + 12.4)
    row = t.turn_latencies[-1]
    assert row["user_speech_end_epoch_ms"] == pytest.approx((STREAM_START_S + 12.4) * 1000)
    assert row["provider_speech_end_epoch_ms"] == pytest.approx((STREAM_START_S + 12.0) * 1000)
    assert row["speech_end_source"] == SpeechTimeSource.ENERGY.value
    # Its first word's start stays the start, and nothing extra goes to the latency snapshot.
    assert row["user_speech_start_epoch_ms"] == pytest.approx((STREAM_START_S + 10.0) * 1000)
    assert row["speech_start_source"] == SpeechTimeSource.PROVIDER.value
    assert "user_energy_start_ts_wall" not in transcript["meta_info"]


# Each vendor's final goes through the shared helper, whose end reaches the packet and the turn row.


def spy_on_stamp(t):
    calls = []
    stamp = t.stamp_caller_speech_end

    def recording(*args, **kwargs):
        fields = stamp(*args, **kwargs)
        calls.append({"turn_start": args[0], "provider": kwargs.get("provider_end_wall"), "fields": fields})
        return fields

    t.stamp_caller_speech_end = recording
    return calls


async def deepgram_speech_final():
    t = nova()
    calls = spy_on_stamp(t)
    [packet] = transcripts(await drain(t, [deepgram_results("book a table", 10.0, 12.0)]))
    return calls, packet, t.turn_latencies[-1], STREAM_START_S + 12.0


async def deepgram_utterance_end():
    t = nova()
    calls = spy_on_stamp(t)
    messages = [
        deepgram_results("book a table", 10.0, 12.0, speech_final=False),
        {"type": "UtteranceEnd", "last_word_end": 12.0},
    ]
    [packet] = transcripts(await drain(t, messages))
    return calls, packet, t.turn_latencies[-1], STREAM_START_S + 12.0


async def deepgram_forced():
    t = nova()
    calls = spy_on_stamp(t)
    await drain(t, [deepgram_results("book a table", 10.0, 12.0, is_final=False, speech_final=False)])
    await t._force_finalize_utterance()
    [packet] = queued_transcripts(t)
    return calls, packet, t.turn_latencies[-1], None


def flux_turn_info(event, transcript, audio_window_end):
    return {
        "type": "TurnInfo",
        "event": event,
        "transcript": transcript,
        "turn_index": 0,
        "words": [{"word": word} for word in transcript.split()],
        "audio_window_start": 10.0,
        "audio_window_end": audio_window_end,
        "end_of_turn_confidence": 0.9,
    }


async def flux_end_of_turn():
    t = with_sent_audio(make(DeepgramTranscriber, model="flux-general-en", stream=True))
    calls = spy_on_stamp(t)
    messages = [
        flux_turn_info("StartOfTurn", "book", 11.0),
        flux_turn_info("Update", "book a table", 12.0),
        flux_turn_info("EndOfTurn", "book a table", 12.0),
    ]
    [packet] = transcripts(await drain(t, messages, receiver=t.receiver_flux))
    return calls, packet, t.turn_latencies[-1], STREAM_START_S + 12.0


def sarvam():
    t = SarvamTranscriber(
        telephony_provider="twilio", model="saarika:v2.5", language="hi-IN", stream=True, transcriber_key="k"
    )
    t.meta_info = {}
    return t


def sarvam_vad(signal):
    return {"type": "events", "data": {"signal_type": signal}}


SARVAM_TEXT = {"type": "data", "data": {"transcript": "haan ji"}}


async def sarvam_text_before_end_speech():
    t = sarvam()
    calls = spy_on_stamp(t)
    packets = await drain(t, [sarvam_vad("START_SPEECH"), SARVAM_TEXT, sarvam_vad("END_SPEECH")])
    [packet] = transcripts(packets)
    return calls, packet, t.turn_latencies[-1], None


async def sarvam_text_after_end_speech():
    t = sarvam()
    calls = spy_on_stamp(t)
    packets = await drain(t, [sarvam_vad("START_SPEECH"), sarvam_vad("END_SPEECH"), SARVAM_TEXT])
    [packet] = transcripts(packets)
    return calls, packet, t.turn_latencies[-1], real_time.time()


def soniox():
    t = with_sent_audio(SonioxTranscriber("web_based_call", output_queue=asyncio.Queue()))
    t.meta_info = {}
    return t


SONIOX_WORDS = [
    {"text": "book", "start_ms": 10000, "end_ms": 10600, "is_final": True},
    {"text": " a table", "start_ms": 10700, "end_ms": 12000, "is_final": True},
]


async def soniox_endpoint():
    t = soniox()
    calls = spy_on_stamp(t)
    packets = await drain(t, [{"tokens": SONIOX_WORDS}, {"tokens": [{"text": SONIOX_ENDPOINT_TOKEN}]}])
    [packet] = transcripts(packets)
    return calls, packet, t.turn_latencies[-1], STREAM_START_S + 12.0


async def soniox_forced():
    t = soniox()
    calls = spy_on_stamp(t)
    await drain(t, [{"tokens": SONIOX_WORDS}])
    await t._force_finalize_utterance()
    [packet] = queued_transcripts(t)
    return calls, packet, t.turn_latencies[-1], None


async def elevenlabs_commit(message_type, include_timestamps=False):
    t = make(ElevenLabsTranscriber)
    t.include_timestamps = include_timestamps
    calls = spy_on_stamp(t)
    committed = {"message_type": message_type, "text": "book a table", "words": []}
    [packet] = transcripts(await drain(t, [elevenlabs_partial("book a"), committed]))
    return calls, packet, t.turn_latencies[-1], None


async def elevenlabs_committed():
    return await elevenlabs_commit("committed_transcript")


async def elevenlabs_committed_with_timestamps():
    return await elevenlabs_commit("committed_transcript_with_timestamps", include_timestamps=True)


async def elevenlabs_forced():
    t = make(ElevenLabsTranscriber)
    calls = spy_on_stamp(t)
    await drain(t, [elevenlabs_partial("book a table")])
    await t._force_finalize_utterance()
    [packet] = queued_transcripts(t)
    return calls, packet, t.turn_latencies[-1], None


def gladia_transcript(text, is_final):
    return {"type": "transcript", "data": {"is_final": is_final, "utterance": {"text": text, "end": 1.0}}}


async def gladia_final():
    t = make(GladiaTranscriber)
    calls = spy_on_stamp(t)
    messages = [{"type": "speech_begin"}, gladia_transcript("book a", False), gladia_transcript("book a table", True)]
    [packet] = transcripts(await drain(t, messages))
    return calls, packet, t.turn_latencies[-1], None


async def gladia_forced():
    t = make(GladiaTranscriber)
    calls = spy_on_stamp(t)
    await drain(t, [{"type": "speech_begin"}, gladia_transcript("book a table", False)])
    await t._force_finalize_utterance()
    [packet] = queued_transcripts(t)
    return calls, packet, t.turn_latencies[-1], None


def smallest_message(text, is_final):
    return {"transcript": text, "full_transcript": text, "is_final": is_final, "is_last": False}


async def smallest_final():
    t = make(SmallestTranscriber)
    calls = spy_on_stamp(t)
    [packet] = transcripts(await drain(t, [smallest_message("book a", False), smallest_message("book a table", True)]))
    return calls, packet, t.turn_latencies[-1], None


async def smallest_forced():
    t = make(SmallestTranscriber)
    calls = spy_on_stamp(t)
    await drain(t, [smallest_message("book a table", False)])
    await t._force_finalize_utterance()
    [packet] = queued_transcripts(t)
    return calls, packet, t.turn_latencies[-1], None


def pixa_results(text, is_final):
    return {
        "type": "Results",
        "is_final": is_final,
        "results": {"channels": [{"alternatives": [{"transcript": text}]}]},
    }


def pixa():
    t = make(PixaTranscriber)
    t.current_turn_start_time = real_time.time() * 1000
    return t


async def pixa_final():
    t = pixa()
    calls = spy_on_stamp(t)
    [packet] = transcripts(await drain(t, [pixa_results("book a", False), pixa_results("book a table", True)]))
    return calls, packet, t.turn_latencies[-1], None


async def pixa_forced():
    t = pixa()
    calls = spy_on_stamp(t)
    await drain(t, [pixa_results("book a table", False)])
    await t._force_finalize_utterance()
    [packet] = queued_transcripts(t)
    return calls, packet, t.turn_latencies[-1], None


def gemini_content(**content):
    return {"serverContent": content}


async def gemini_final():
    t = make(GeminiTranscriber)
    calls = spy_on_stamp(t)
    messages = [
        gemini_content(interimInputTranscription={"text": "book a"}),
        gemini_content(inputTranscription={"text": "book a table"}),
    ]
    [packet] = transcripts(await drain(t, messages))
    return calls, packet, t.turn_latencies[-1], None


async def gemini_forced():
    t = make(GeminiTranscriber)
    calls = spy_on_stamp(t)
    await drain(t, [gemini_content(interimInputTranscription={"text": "book a table"})])
    t.last_interim_time = real_time.time() - 60  # past the interim timeout and the hard cap
    ticks = 0

    async def one_tick(seconds):
        nonlocal ticks
        ticks += 1
        if ticks > 1:
            raise asyncio.CancelledError

    with patch.object(asyncio, "sleep", one_tick), pytest.raises(asyncio.CancelledError):
        await t.monitor_utterance_timeout()
    [packet] = queued_transcripts(t)
    return calls, packet, t.turn_latencies[-1], None


async def assemblyai_end_of_turn():
    t = make(AssemblyAITranscriber)
    calls = spy_on_stamp(t)
    messages = [
        {"type": "Turn", "transcript": "book a", "end_of_turn": False, "words": []},
        {"type": "Turn", "transcript": "book a table", "end_of_turn": True, "words": []},
    ]
    [packet] = transcripts(await drain(t, messages))
    return calls, packet, t.turn_latencies[-1], None


def azure_event(text):
    return SimpleNamespace(result=SimpleNamespace(text=text, offset=10_000_000, duration=20_000_000))


async def azure_recognized():
    t = AzureTranscriber(telephony_provider="plivo", input_queue=asyncio.Queue(), output_queue=asyncio.Queue())
    t.meta_info = {"request_id": "test-request"}
    calls = spy_on_stamp(t)
    await t.recognizing_handler(azure_event("book a"))
    await t.recognized_handler(azure_event("book a table"))
    [packet] = queued_transcripts(t)
    return calls, packet, t.turn_latencies[-1], None


async def google_final():
    with patch("bolna.transcriber.google_transcriber.speech.SpeechClient"):
        t = GoogleTranscriber("plivo", input_queue=asyncio.Queue(), output_queue=asyncio.Queue())
    t.meta_info = {"request_id": "test-request"}
    t.current_turn_id, t.current_turn_start_time, t._turn_start_epoch_ms = 1, real_time.perf_counter(), 1_000.0
    t._running = True
    alternative = SimpleNamespace(transcript="book a table")
    response = SimpleNamespace(results=[SimpleNamespace(is_final=True, alternatives=[alternative])])
    t.client = MagicMock()
    t.client.streaming_recognize.return_value = [response]
    calls = spy_on_stamp(t)
    await asyncio.to_thread(t._run_grpc_stream)
    [packet] = queued_transcripts(t)
    return calls, packet, t.turn_latencies[-1], None


def openai():
    t = OpenAITranscriber("twilio", output_queue=asyncio.Queue())
    t.meta_info = {}
    return t


OPENAI_COMPLETED = {
    "type": "conversation.item.input_audio_transcription.completed",
    "transcript": "book a table",
    "item_id": "item-1",
}
# The server acknowledges every commit, naming the item it made, before that item's transcript.
OPENAI_COMMITTED = {"type": "input_audio_buffer.committed", "item_id": "item-1"}


async def openai_server_vad():
    t = openai()
    calls = spy_on_stamp(t)
    messages = [
        {"type": "input_audio_buffer.speech_started"},
        {"type": "input_audio_buffer.speech_stopped"},
        OPENAI_COMMITTED,
        OPENAI_COMPLETED,
    ]
    [packet] = transcripts(await drain(t, messages))
    return calls, packet, t.turn_latencies[-1], real_time.time()


async def openai_local_commit():
    t = openai()
    calls = spy_on_stamp(t)
    t.current_turn_id, t._turn_start_epoch_ms = "turn_1", 1_000.0
    t.meta_info["user_start_ts_wall"] = real_time.time() - 1.0  # what its loudness gate stamps as the onset
    await t._commit_turn(Socket())
    [packet] = transcripts(await drain(t, [OPENAI_COMMITTED, OPENAI_COMPLETED]))
    return calls, packet, t.turn_latencies[-1], None


def openai_item(event_type, item_id, transcript=None):
    event = {"type": event_type, "item_id": item_id}
    if transcript is not None:
        event["transcript"] = transcript
    return event


def committed(item_id):
    return openai_item("input_audio_buffer.committed", item_id)


def completed(item_id, transcript):
    return openai_item(OPENAI_COMPLETED["type"], item_id, transcript)


def speech_ends(t):
    return {row["final_transcript"]: row["user_speech_end_epoch_ms"] for row in t.turn_latencies}


@pytest.fixture
def openai_on_the_clock(clock, monkeypatch):
    """An OpenAI transcriber whose commit times read the test's clock too."""
    monkeypatch.setattr(openai_transcriber, "time", clock)
    return openai()


async def commit_at(t, clock, seconds, turn_id):
    clock.now = seconds
    t.current_turn_id = turn_id
    await t._commit_turn(Socket())


@pytest.mark.asyncio
async def test_an_openai_transcript_after_a_later_commit_keeps_its_own_commits_speech_end(openai_on_the_clock, clock):
    t = openai_on_the_clock
    await commit_at(t, clock, 105.0, "turn_1")
    await commit_at(t, clock, 107.0, "turn_2")  # the caller's next utterance, committed before the first's transcript
    clock.now = 108.0

    await drain(t, [committed("item-a"), committed("item-b"), completed("item-a", "yes"), completed("item-b", "no")])

    assert speech_ends(t) == {"yes": 105_000, "no": 107_000}


class AcknowledgedDuringTheSend(Socket):
    """The server's acknowledgement of a commit is handled while the commit's send still waits on the socket."""

    def __init__(self, t, item_id):
        super().__init__()
        self.t, self.item_id = t, item_id

    async def send(self, data):
        await drain(self.t, [committed(self.item_id)])


class RefusesSends(Socket):
    async def send(self, data):
        raise ConnectionError("socket closed")


@pytest.mark.asyncio
async def test_an_openai_commit_acknowledged_during_its_send_keeps_its_own_speech_end(openai_on_the_clock, clock):
    t = openai_on_the_clock
    clock.now, t.current_turn_id = 105.0, "turn_1"
    await t._commit_turn(AcknowledgedDuringTheSend(t, "item-a"))
    await commit_at(t, clock, 107.0, "turn_2")
    clock.now = 108.0

    await drain(t, [committed("item-b"), completed("item-a", "yes"), completed("item-b", "no")])

    assert speech_ends(t) == {"yes": 105_000, "no": 107_000}


@pytest.mark.asyncio
async def test_an_openai_commit_that_was_never_sent_leaves_no_speech_end_for_the_next_item(openai_on_the_clock, clock):
    t = openai_on_the_clock
    clock.now, t.current_turn_id = 105.0, "turn_1"
    await t._commit_turn(RefusesSends())
    await commit_at(t, clock, 107.0, "turn_2")
    clock.now = 108.0

    await drain(t, [committed("item-b"), completed("item-b", "no")])

    assert speech_ends(t) == {"no": 107_000}


@pytest.mark.asyncio
async def test_an_openai_final_after_a_later_commit_carries_its_own_utterances_timing(openai_on_the_clock, clock):
    # The reply's end-to-end row reads the final packet's times, so they must match that final's own ASR row.
    t = openai_on_the_clock
    t.meta_info["user_start_ts_wall"] = 104.0
    await commit_at(t, clock, 105.0, "turn_1")
    t.meta_info["user_start_ts_wall"] = 106.5  # the caller's next utterance began before the first's transcript
    await commit_at(t, clock, 107.0, "turn_2")
    clock.now = 108.0

    packets = transcripts(
        await drain(
            t, [committed("item-a"), committed("item-b"), completed("item-a", "yes"), completed("item-b", "no")]
        )
    )

    timing = {
        p["data"]["content"]: (p["meta_info"]["user_start_ts_wall"], p["meta_info"]["user_stop_ts_wall"])
        for p in packets
    }
    assert timing == {"yes": (104.0, 105.0), "no": (106.5, 107.0)}


@pytest.mark.asyncio
async def test_an_openai_transcript_without_a_commit_of_its_own_is_placed_on_arrival(openai_on_the_clock, clock):
    t = openai_on_the_clock
    await commit_at(t, clock, 105.0, "turn_1")
    clock.now = 106.0
    await drain(t, [committed("item-a"), completed("item-a", "yes")])
    clock.now = 110.0

    await drain(t, [completed("item-c", "and another thing")])

    assert speech_ends(t) == {"yes": 105_000, "and another thing": (110.0 - t.endpointing_ms / 1000) * 1000}
    assert t.speech_end_stamps_by_item == {}


async def realtime_completed():
    t = RealtimeTranscriber("plivo", output_queue=asyncio.Queue())
    with_sent_audio(t)
    calls = spy_on_stamp(t)
    t.handle_event({"type": "input_audio_buffer.speech_started", "item_id": "i1"})
    t.handle_event({"type": "input_audio_buffer.speech_stopped", "item_id": "i1", "speech_end_ms": 12_000})
    packets = t.handle_event(
        {"type": "conversation.item.input_audio_transcription.completed", "item_id": "i1", "transcript": "book"}
    )
    [packet] = transcripts(packets)
    return calls, packet, t.turn_latencies[-1], STREAM_START_S + 12.0


VENDOR_FINALS = {
    "deepgram speech_final": deepgram_speech_final,
    "deepgram UtteranceEnd": deepgram_utterance_end,
    "deepgram forced": deepgram_forced,
    "flux EndOfTurn": flux_end_of_turn,
    "sarvam text before END_SPEECH": sarvam_text_before_end_speech,
    "sarvam text after END_SPEECH": sarvam_text_after_end_speech,
    "soniox endpoint": soniox_endpoint,
    "soniox forced": soniox_forced,
    "elevenlabs committed": elevenlabs_committed,
    "elevenlabs committed with timestamps": elevenlabs_committed_with_timestamps,
    "elevenlabs forced": elevenlabs_forced,
    "gladia final": gladia_final,
    "gladia forced": gladia_forced,
    "smallest final": smallest_final,
    "smallest forced": smallest_forced,
    "pixa final": pixa_final,
    "pixa forced": pixa_forced,
    "gemini final": gemini_final,
    "gemini forced": gemini_forced,
    "assemblyai end_of_turn": assemblyai_end_of_turn,
    "azure recognized": azure_recognized,
    "google final": google_final,
    "openai server VAD": openai_server_vad,
    "openai local commit": openai_local_commit,
    "realtime completed": realtime_completed,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("final", VENDOR_FINALS)
async def test_each_vendors_final_places_the_speech_end_through_the_shared_helper(final):
    calls, packet, row, provider_end = await VENDOR_FINALS[final]()

    [call] = calls
    stamped_end = call["fields"]["user_speech_end_epoch_ms"] / 1000
    assert packet["meta_info"]["user_stop_ts_wall"] == pytest.approx(stamped_end, abs=1e-6)
    assert {key: row[key] for key in call["fields"]} == call["fields"]
    assert call["turn_start"] == row.get("asr_turn_start_epoch_ms", row.get("asr_start_epoch_ms"))
    if provider_end is None:
        assert call["provider"] is None
    else:
        assert call["provider"] == pytest.approx(provider_end, abs=0.5)
    # A published onset stays the start; the rest have only their row start here, with no caller audio sent.
    expected_start_source = SpeechTimeSource.PROVIDER if final in ONSET_FINALS else SpeechTimeSource.ESTIMATED
    assert call["fields"]["speech_start_source"] == expected_start_source.value
    assert "user_energy_start_ts_wall" not in packet["meta_info"]


ONSET_FINALS = {
    "deepgram speech_final",
    "deepgram UtteranceEnd",
    "deepgram forced",
    "sarvam text before END_SPEECH",
    "sarvam text after END_SPEECH",
    "soniox endpoint",
    "soniox forced",
    "openai server VAD",
    "openai local commit",
}


@pytest.mark.asyncio
async def test_sarvams_end_speech_is_kept_beside_the_end_its_earlier_text_went_out_with():
    calls, packet, row, _ = await sarvam_text_before_end_speech()

    assert row["user_speech_end_epoch_ms"] / 1000 == pytest.approx(packet["meta_info"]["user_stop_ts_wall"], abs=1e-6)
    assert row["provider_speech_end_epoch_ms"] / 1000 == pytest.approx(real_time.time() - 0.12, abs=0.5)
