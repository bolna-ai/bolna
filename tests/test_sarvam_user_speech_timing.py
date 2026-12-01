"""Sarvam sends a turn's transcript only after its END_SPEECH, so stamping the user's start when the
transcript arrived always put it after the end. The start is the START_SPEECH event, on the same
clock as the END_SPEECH used for the end."""

import asyncio
import json
import time as real_time

from bolna.constants import SARVAM_END_SPEECH_DELAY_MS
from bolna.transcriber import sarvam_transcriber
from bolna.transcriber.sarvam_transcriber import SarvamTranscriber


class ReplaySocket:
    def __init__(self, messages):
        self.messages = [json.dumps(message) for message in messages]

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.messages:
            raise StopAsyncIteration
        return self.messages.pop(0)


class SteppingTime:
    """time stand-in whose clock moves 0.3 s on every read, so event order shows in the stamps."""

    def __init__(self, start):
        self.now = start

    def time(self):
        self.now += 0.3
        return self.now

    def __getattr__(self, name):
        return getattr(real_time, name)


def vad(signal):
    return {"type": "events", "data": {"signal_type": signal}}


def test_the_reply_starts_before_it_ends(monkeypatch):
    monkeypatch.setattr(sarvam_transcriber, "time", SteppingTime(1_700_000_000.0))
    transcriber = SarvamTranscriber(
        telephony_provider="twilio", model="saarika:v2.5", language="hi-IN", stream=True, transcriber_key="k"
    )
    transcriber.meta_info = {}
    messages = [vad("START_SPEECH"), vad("END_SPEECH"), {"type": "data", "data": {"transcript": "haan ji"}}]

    async def receive():
        return [packet async for packet in transcriber.receiver(ReplaySocket(messages))]

    packets = asyncio.run(receive())
    interim = next(
        p for p in packets if isinstance(p["data"], dict) and p["data"]["type"] == "interim_transcript_received"
    )

    assert interim["meta_info"]["user_start_ts_wall"] < interim["meta_info"]["user_stop_ts_wall"]


class SteppingMilliseconds:
    """timestamp_ms stand-in that moves 100 ms on every read."""

    def __init__(self, start):
        self.now = start

    def __call__(self):
        self.now += 100
        return self.now


def closed_turn_after(monkeypatch, messages):
    """Replay `messages` and return the last recorded turn and the millisecond clock it was stamped on."""
    clock = SteppingMilliseconds(1_700_000_000_000)
    monkeypatch.setattr(sarvam_transcriber, "timestamp_ms", clock)
    transcriber = SarvamTranscriber(
        telephony_provider="twilio", model="saarika:v2.5", language="hi-IN", stream=True, transcriber_key="k"
    )
    transcriber.meta_info = {}

    async def receive():
        return [packet async for packet in transcriber.receiver(ReplaySocket(messages))]

    asyncio.run(receive())
    return transcriber.turn_latencies[-1], clock


def segment(text):
    return {"type": "data", "data": {"transcript": text}}


def test_text_after_end_speech_is_final_when_it_arrives_not_at_end_speech(monkeypatch):
    turn, clock = closed_turn_after(monkeypatch, [vad("START_SPEECH"), vad("END_SPEECH"), segment("haan ji")])

    assert turn["asr_finalized_epoch_ms"] == clock.now
    assert turn["asr_finalized_epoch_ms"] > turn["asr_start_epoch_ms"] + 100
    assert turn["final_transcript"] == "haan ji"


def test_the_last_late_segment_sets_the_final_time(monkeypatch):
    turn, clock = closed_turn_after(
        monkeypatch, [vad("START_SPEECH"), vad("END_SPEECH"), segment("haan ji"), segment("bataiye")]
    )

    assert turn["asr_finalized_epoch_ms"] == clock.now
    assert turn["final_transcript"] == "haan ji bataiye"


def test_text_before_end_speech_is_final_when_it_arrived(monkeypatch):
    turn, clock = closed_turn_after(monkeypatch, [vad("START_SPEECH"), segment("haan ji"), vad("END_SPEECH")])

    # START_SPEECH is the first stamp and the segment the second; END_SPEECH takes no new one.
    assert turn["asr_finalized_epoch_ms"] == turn["asr_start_epoch_ms"] + 100 == clock.now


def test_a_turn_without_text_yet_does_not_take_the_previous_turns_final_time(monkeypatch):
    turn, clock = closed_turn_after(
        monkeypatch,
        [vad("START_SPEECH"), segment("haan ji"), vad("END_SPEECH"), vad("START_SPEECH"), vad("END_SPEECH")],
    )

    assert turn["asr_finalized_epoch_ms"] == clock.now
    assert turn["asr_finalized_epoch_ms"] > turn["asr_start_epoch_ms"]


def test_the_speech_end_is_set_back_by_the_end_speech_delay(monkeypatch):
    monkeypatch.setattr(sarvam_transcriber, "time", SteppingTime(1_700_000_000.0))
    transcriber = SarvamTranscriber(
        telephony_provider="twilio",
        model="saarika:v2.5",
        language="hi-IN",
        stream=True,
        transcriber_key="k",
    )
    transcriber.meta_info = {}
    messages = [vad("START_SPEECH"), vad("END_SPEECH"), segment("haan ji")]

    async def receive():
        return [packet async for packet in transcriber.receiver(ReplaySocket(messages))]

    packets = asyncio.run(receive())
    interim = next(
        p for p in packets if isinstance(p["data"], dict) and p["data"]["type"] == "interim_transcript_received"
    )

    # END_SPEECH reads the clock once, as the stand-in's last value before the segment's own read.
    end_speech_arrival = interim["meta_info"]["last_vocal_frame_timestamp"] - 0.3
    assert interim["meta_info"]["user_stop_ts_wall"] == end_speech_arrival - SARVAM_END_SPEECH_DELAY_MS / 1000
