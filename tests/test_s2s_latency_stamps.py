"""Speech-to-speech calls stamp the caller's turn from the provider's own speech events and number each LLM row
with the call's sequence id.

The caller's end used to be stamped when their final transcript arrived, usually after the reply had started, so
most replies had no caller times and the late stop paired with a later reply. OpenAI's speech_stopped was ignored,
Gemini's caller end read the time the model began answering (end-to-end ~0 ms), LLM rows had no start time and
were numbered by completed responses, cancelled responses were dropped, and a silent tool-call response, or none
at all after a Gemini barge-in, moved the call's sequence id.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bolna.agent_manager.interruption_manager import InterruptionManager
from bolna.agent_manager.task_manager import TaskManager, to_call_relative_ms
from bolna.constants import S2S_AUDIO_FRAMES_KEPT_S
from bolna.s2s import events as s2s_events
from bolna.s2s.events import Interrupted, SpeechStarted, SpeechStopped
from tests.test_s2s_providers import FakeWS, _b64, make_gemini, make_openai
from tests.test_s2s_task_manager import _silence_pcm, make_tm

T0 = 10_000.0
TENTH_OF_A_SECOND_AT_24K = b"\x00\x00" * 2400
TENTH_OF_A_SECOND_AT_16K = b"\x00\x00" * 1600
ONE_SECOND_AT_24K = b"\x00\x00" * 24000


class Clock:
    def __init__(self, now=T0):
        self.now = now

    def __call__(self):
        return self.now


class TimedWS(FakeWS):
    """Replays (time, frame) pairs, moving the clock to each frame's arrival time."""

    def __init__(self, provider, clock, timed_frames):
        super().__init__([frame for _, frame in timed_frames])
        self.times = [at for at, _ in timed_frames]
        self.clock = clock
        self.on_drain = lambda: setattr(provider, "_closed", True)

    async def __anext__(self):
        if self.times:
            self.clock.now = self.times.pop(0)
        return await super().__anext__()


async def send_frames(provider, clock, frame, send_times):
    for at in send_times:
        clock.now = at
        await provider.send_audio(frame)


async def run(provider, clock, timed_frames):
    provider._ws = TimedWS(provider, clock, timed_frames)
    return [event async for event in provider.receive_events()]


def first(events, kind):
    return next(event for event in events if isinstance(event, kind))


# ------------------------------------------------------------------ OpenAI Realtime


@pytest.mark.asyncio
async def test_openai_caller_times_come_from_the_audio_positions_it_reports():
    clock = Clock()
    provider = make_openai()
    provider._ws = FakeWS()
    with patch("time.time", clock):
        # Three frames, then audio held back for 5 s (e.g. a reconnect), then two more.
        await send_frames(provider, clock, TENTH_OF_A_SECOND_AT_24K, [T0 + 0.1, T0 + 0.2, T0 + 0.3])
        await send_frames(provider, clock, TENTH_OF_A_SECOND_AT_24K, [T0 + 5.4, T0 + 5.5])
        events = await run(
            provider,
            clock,
            [
                (T0 + 5.6, {"type": "input_audio_buffer.speech_started", "audio_start_ms": 150}),
                (T0 + 5.9, {"type": "input_audio_buffer.speech_stopped", "audio_end_ms": 350}),
            ],
        )

    assert first(events, SpeechStarted).user_start_ts_wall == pytest.approx(T0 + 0.15)
    # Position 0.35 s is in the first frame sent after the gap, not 0.35 s after the stream began.
    assert first(events, SpeechStopped).user_stop_ts_wall == pytest.approx(T0 + 5.35)
    assert [type(e) for e in events if isinstance(e, (SpeechStarted, Interrupted))] == [SpeechStarted, Interrupted]


@pytest.mark.asyncio
async def test_openai_rows_carry_the_calls_sequence_id_and_start_and_keep_cancelled_responses():
    clock = Clock()
    provider = make_openai()
    provider.set_sequence_id_source(lambda: 7)
    with patch("time.time", clock):
        await run(
            provider,
            clock,
            [
                (T0 + 1.0, {"type": "response.created"}),
                (T0 + 1.4, {"type": "response.output_audio.delta", "delta": _b64(b"aud")}),
                (T0 + 2.0, {"type": "input_audio_buffer.speech_started"}),
                (T0 + 2.1, {"type": "response.done", "response": {}}),
            ],
        )

    [row] = provider.turn_latencies
    assert (row["sequence_id"], row["turn_id"], row["asr_turn_id"]) == (7, 7, 7)
    assert row["first_token_latency_ms"] == pytest.approx(400)
    to_call_relative_ms(row, T0 * 1000)
    assert row["llm_start_ms"] == pytest.approx(1000)
    assert row["cancelled_at_ms"] == pytest.approx(2000)


# ------------------------------------------------------------------ Gemini Live


def caller_words(text, start=None, end=None):
    transcription = {"text": text}
    if start is not None:
        transcription.update({"startOffset": start, "endOffset": end})
    return {"serverContent": {"inputTranscription": transcription}}


MODEL_AUDIO = {"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": _b64(b"aud")}}]}}}


@pytest.mark.asyncio
async def test_gemini_caller_times_come_from_the_transcripts_audio_offsets():
    clock = Clock()
    provider = make_gemini()
    provider._ws = FakeWS()
    with patch("time.time", clock):
        await send_frames(provider, clock, TENTH_OF_A_SECOND_AT_16K, [T0 + 0.1 * k for k in range(1, 21)])
        events = await run(
            provider,
            clock,
            [
                (T0 + 2.3, caller_words("I want to", "0.400s", "1.000s")),
                (T0 + 2.6, caller_words(" pay my bill", "1.000s", "1.600s")),
                (T0 + 2.9, MODEL_AUDIO),
            ],
        )

    assert first(events, SpeechStarted).user_start_ts_wall == pytest.approx(T0 + 0.4)
    assert first(events, SpeechStopped).user_stop_ts_wall == pytest.approx(T0 + 1.6)


@pytest.mark.asyncio
async def test_gemini_without_offsets_ends_the_caller_at_their_last_words_not_at_the_answer():
    clock = Clock()
    provider = make_gemini()
    with patch("time.time", clock):
        events = await run(
            provider,
            clock,
            [
                (T0 + 1.0, caller_words("I want to")),
                (T0 + 1.5, caller_words(" pay my bill")),
                (T0 + 2.4, MODEL_AUDIO),
            ],
        )

    assert first(events, SpeechStarted).user_start_ts_wall is None  # the first words' arrival stands in
    assert first(events, SpeechStopped).user_stop_ts_wall == T0 + 1.5
    kinds = [type(e).__name__ for e in events]
    assert kinds.index("SpeechStopped") < kinds.index("AudioDelta")


@pytest.mark.asyncio
async def test_gemini_records_a_response_the_caller_cut_off():
    clock = Clock()
    provider = make_gemini()
    with patch("time.time", clock):
        await run(
            provider,
            clock,
            [
                (T0 + 1.0, caller_words("hello")),
                (T0 + 1.8, MODEL_AUDIO),
                (T0 + 2.5, {"serverContent": {"interrupted": True}}),
            ],
        )

    [row] = provider.turn_latencies
    assert row["cancelled_at_epoch_ms"] == (T0 + 2.5) * 1000
    assert "total_stream_duration_ms" not in row


@pytest.mark.asyncio
async def test_gemini_caller_audio_held_through_a_tool_call_reads_as_when_the_caller_spoke():
    clock = Clock()
    provider = make_gemini()
    provider._ws = FakeWS()
    provider._pending_tool_calls.add("c1")
    with patch("time.time", clock):
        # One second of speech during the tool call goes out as silence and is held, then replayed at T0 + 3.
        await send_frames(provider, clock, TENTH_OF_A_SECOND_AT_16K, [T0 + 0.1 * k for k in range(1, 11)])
        clock.now = T0 + 3.0
        provider.tool_call_finished("c1")
        await provider.send_audio(TENTH_OF_A_SECOND_AT_16K)

    assert provider.offset_wall_time("1.500s") == pytest.approx(T0 + 0.5)
    assert provider.offset_wall_time("2.000s") == pytest.approx(T0 + 1.0)
    assert provider.offset_wall_time("2.100s") == pytest.approx(T0 + 3.0)


def test_a_new_session_restarts_the_audio_positions():
    provider = make_gemini()
    provider.record_audio_frame(TENTH_OF_A_SECOND_AT_16K)
    provider.reset_audio_frame_state()

    assert provider.audio_position_wall_time(0.05) is None
    assert provider.audio_cursor_s == 0.0


def test_audio_older_than_the_kept_window_reads_as_unknown():
    clock = Clock()
    provider = make_gemini()
    frames = int(S2S_AUDIO_FRAMES_KEPT_S * 10) + 100  # ten seconds past the window, in 100 ms frames
    with patch("time.time", clock):
        for index in range(frames):
            clock.now = T0 + (index + 1) * 0.1
            provider.record_audio_frame(TENTH_OF_A_SECOND_AT_16K)

    assert len(provider.audio_frame_timestamps) <= S2S_AUDIO_FRAMES_KEPT_S * 10 + 1
    assert provider.audio_position_wall_time(5.0) is None
    latest = provider.audio_cursor_s - 1.0
    assert provider.audio_position_wall_time(latest) == pytest.approx(T0 + latest)


# ------------------------------------------------------------------ task manager


async def run_events(tm, events):
    async def stream():
        for event in events:
            yield event

    tm.tools["s2s"].receive_events = stream
    with patch("bolna.agent_manager.task_manager.convert_to_request_log"):
        await tm._s2s_event_loop()


def at_times(clock, timed_events):
    """Hands each event over once the clock reads its arrival time."""
    for at, event in timed_events:
        clock.now = at
        yield event


def spoken_sequence_ids(tm):
    return [args[0] for args, _ in tm.interruption_manager.on_agent_speech_started.call_args_list]


@pytest.mark.asyncio
async def test_the_reply_pairs_with_the_callers_own_speech_times():
    tm = make_tm()
    tm.interruption_manager = InterruptionManager()
    tm.user_spoke = False
    tm.asked_if_user_is_still_there = False
    started, stopped = T0 - 3.0, T0 - 1.2

    await run_events(
        tm,
        [
            s2s_events.SpeechStarted(user_start_ts_wall=started),
            s2s_events.SpeechStopped(user_stop_ts_wall=stopped),
            s2s_events.AudioDelta(data=_silence_pcm(480)),
            # The final transcript lands after the reply began; it must not stamp the caller's end.
            s2s_events.InputTranscript(content="what is my balance", is_final=True),
        ],
    )

    [row] = tm.interruption_manager.user_bot_latencies
    assert (row["sequence_id"], row["user_start_s"], row["user_end_s"]) == (0, started, stopped)
    assert tm.interruption_manager._adjusted_user_stop_ts is None  # nothing left to pair with a later reply


@pytest.mark.asyncio
async def test_only_a_response_that_spoke_moves_the_sequence_id_on():
    tm = make_tm()
    await run_events(
        tm,
        [
            s2s_events.AudioDelta(data=_silence_pcm(160)),
            s2s_events.ResponseDone(transcript="hello", usage=None),
            s2s_events.ResponseDone(transcript="", usage=None),  # a tool call's silent response
            s2s_events.AudioDelta(data=_silence_pcm(160)),
            s2s_events.ResponseDone(transcript="done", usage=None),
        ],
    )

    assert spoken_sequence_ids(tm) == [0, 1]
    assert tm._s2s_turn_seq == 2


@pytest.mark.asyncio
async def test_a_barge_in_without_a_turn_end_still_moves_the_sequence_id_on():
    # Gemini never completes an interrupted turn, so the next reply reused its id and lost its end-to-end row.
    tm = make_tm()
    tm.interruption_manager = MagicMock()
    await run_events(
        tm,
        [
            s2s_events.AudioDelta(data=_silence_pcm(4800)),
            s2s_events.Interrupted(),
            s2s_events.AudioDelta(data=_silence_pcm(160)),
        ],
    )

    assert spoken_sequence_ids(tm) == [0, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "greeting_end",
    [s2s_events.ResponseDone(transcript="", usage=None), s2s_events.Interrupted()],
    ids=["failed", "cancelled"],
)
async def test_a_greeting_that_never_spoke_leaves_the_next_reply_untagged(greeting_end):
    # Tagged as the welcome, the reply would set welcome played again and take welcome_message_sent_ts.
    tm = make_tm()
    await run_events(tm, [greeting_end, s2s_events.AudioDelta(data=_silence_pcm(160))])

    reply = tm.buffered_output_queue.get_nowait()
    assert "message_category" not in reply["meta_info"]
    assert tm._s2s_turn_seq == 0  # still numbered as the first response that spoke


@pytest.mark.asyncio
async def test_a_barge_in_after_the_reply_played_credits_recovery_to_that_reply():
    # The caller spoke once the reply had played but before its end arrived, so the barge-in closed it first.
    tm = make_tm()
    tm._s2s_agent_has_floor = MagicMock(return_value=False)
    await run_events(
        tm,
        [
            s2s_events.AudioDelta(data=_silence_pcm(160)),
            s2s_events.Interrupted(),
            s2s_events.ResponseDone(transcript="hello", usage=None),
        ],
    )

    assert tm._s2s_turn_seq == 1
    tm.interruption_manager.on_successful_response_delivered.assert_called_once_with(0)


@pytest.mark.asyncio
async def test_late_audio_of_a_cancelled_response_neither_skips_an_id_nor_counts_as_recovery():
    tm = make_tm()
    await run_events(
        tm,
        [
            s2s_events.AudioDelta(data=_silence_pcm(4800)),
            s2s_events.Interrupted(),
            s2s_events.AudioDelta(data=_silence_pcm(160), from_cancelled_response=True),
            s2s_events.ResponseDone(transcript="", usage=None, cancelled=True),
            s2s_events.AudioDelta(data=_silence_pcm(160)),
            s2s_events.ResponseDone(transcript="sure", usage=None),
        ],
    )

    # The real reply takes the next id, and the late audio still played.
    assert spoken_sequence_ids(tm) == [0, 1]
    assert tm._s2s_turn_seq == 2
    tm.interruption_manager.on_successful_response_delivered.assert_called_once_with(1)
    queued = [tm.buffered_output_queue.get_nowait() for _ in range(tm.buffered_output_queue.qsize())]
    audio = [packet for packet in queued if not packet["meta_info"].get("end_of_synthesizer_stream")]
    assert len(audio) == 2  # the late audio after the barge-in's clear, then the reply


async def agent_speaking_ms_after(timed_events):
    clock = Clock()
    tm = make_tm()
    tm.interruption_manager = InterruptionManager()
    with patch("time.time", clock):
        await run_events(tm, at_times(clock, timed_events))
        clock.now = T0 + 30
        return tm.interruption_manager.get_interruption_stats(call_start_ms=T0 * 1000)["agent_speaking_ms"]


@pytest.mark.asyncio
async def test_agent_speaking_time_runs_to_the_end_of_playback_not_the_end_of_generation():
    # The model generates a reply far faster than it plays, so its turn ends while the caller is still hearing it.
    speaking_ms = await agent_speaking_ms_after(
        [
            (T0, s2s_events.AudioDelta(data=ONE_SECOND_AT_24K)),
            (T0 + 0.1, s2s_events.AudioDelta(data=ONE_SECOND_AT_24K)),
            (T0 + 0.2, s2s_events.ResponseDone(transcript="hello", usage=None)),
        ]
    )

    assert speaking_ms == 2000


@pytest.mark.asyncio
async def test_a_barge_in_cuts_s2s_agent_speaking_time_where_the_caller_came_in():
    speaking_ms = await agent_speaking_ms_after(
        [
            (T0, s2s_events.AudioDelta(data=ONE_SECOND_AT_24K * 2)),
            (T0 + 0.2, s2s_events.ResponseDone(transcript="hello", usage=None)),
            (T0 + 1.5, s2s_events.Interrupted()),
        ]
    )

    assert speaking_ms == 1500


@pytest.mark.asyncio
async def test_the_provider_numbers_its_rows_with_the_calls_sequence_id():
    tm = make_tm(io_provider="default", web=True, in_rate=16000)
    tm.conversation_config = {}
    tm.s2s = SimpleNamespace(welcome_audio_gate_ms=0)
    tm.kwargs["agent_welcome_message"] = ""
    provider = make_gemini()
    provider.connect = AsyncMock()
    provider.disconnect = AsyncMock()

    async def quiet():
        await asyncio.Event().wait()
        yield  # pragma: no cover

    provider.receive_events = quiet
    await tm.audio_queue.put({"data": None, "meta_info": {"eos": True}})
    with (
        patch.object(TaskManager, "_build_s2s_provider", return_value=provider),
        patch.object(TaskManager, "_s2s_output_loop", AsyncMock()),
        patch.object(TaskManager, "_TaskManager__check_for_completion", AsyncMock()),
    ):
        await asyncio.wait_for(tm._run_s2s_conversation(), timeout=5)

    tm._s2s_turn_seq = 4
    provider.start_turn()
    provider.end_turn()
    assert provider.turn_latencies[0]["sequence_id"] == 4
    assert json.dumps(provider.turn_latencies)  # stays serialisable for the latency payload
