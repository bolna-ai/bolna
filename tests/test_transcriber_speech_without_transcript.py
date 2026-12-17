"""Caller speech a provider heard start but returned no words for is recorded, not only logged.

Each such burst lands in speech_without_transcript_events as {start_epoch_ms, end_epoch_ms, provider}.
Recording it changes nothing the agent does. On Deepgram, a burst that ends without words must also
not lend its SpeechStarted time to the next real turn, which would make that turn look many seconds long.
"""

import asyncio
import json
import time as real_time

import pytest

from bolna.transcriber import (
    base_transcriber,
    deepgram_transcriber,
    gladia_transcriber,
    realtime_transcriber,
    sarvam_transcriber,
)
from bolna.transcriber.base_transcriber import BaseTranscriber
from bolna.transcriber.deepgram_transcriber import DeepgramTranscriber
from bolna.transcriber.gladia_transcriber import GladiaTranscriber
from bolna.transcriber.realtime_transcriber import RealtimeTranscriber
from bolna.transcriber.sarvam_transcriber import SarvamTranscriber
from bolna.transcriber.transcriber_pool import TranscriberPool


class Clock:
    """Wall clock the test sets; stands in for timestamp_ms() and for `time` in a transcriber module."""

    def __init__(self, now_ms=10_000.0):
        self.now_ms = now_ms

    def ms(self):
        return self.now_ms

    def time(self):
        return self.now_ms / 1000

    def __getattr__(self, name):
        return getattr(real_time, name)


class Socket:
    def __init__(self, messages):
        self.messages = messages

    async def __aiter__(self):
        for message in self.messages:
            yield json.dumps(message)


async def receive(transcriber, clock, timed_messages):
    """Feed (at_ms, message) pairs to the receiver, moving the clock to each message's time first."""
    for at_ms, message in timed_messages:
        clock.now_ms = at_ms
        async for _ in transcriber.receiver(Socket([message])):
            pass


def unheard(start_ms, end_ms, provider):
    return {"start_epoch_ms": start_ms, "end_epoch_ms": end_ms, "provider": provider}


# Deepgram


SPEECH_STARTED = {"type": "SpeechStarted", "timestamp": 1.0}
UTTERANCE_END = {"type": "UtteranceEnd", "last_word_end": 1.5}


def said(word, is_final=True, start=20.0):
    return {
        "type": "Results",
        "channel": {
            "alternatives": [{"transcript": word, "words": [{"word": word, "start": start, "end": start + 0.4}]}]
        },
        "is_final": is_final,
        "speech_final": is_final,
        "start": start,
        "duration": 0.4,
        "metadata": {"request_id": "test-request"},
    }


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(base_transcriber, "timestamp_ms", clock.ms)
    return clock


@pytest.fixture
def deepgram(monkeypatch, clock):
    monkeypatch.setattr(deepgram_transcriber, "timestamp_ms", clock.ms)
    t = DeepgramTranscriber(telephony_provider="plivo", model="nova-3", stream=True, output_queue=asyncio.Queue())
    t.meta_info = {"request_id": "test-request"}
    return t


async def run_monitor_once(monkeypatch, transcriber):
    ticks = 0

    async def one_tick(seconds):
        nonlocal ticks
        ticks += 1
        if ticks > 1:
            raise asyncio.CancelledError

    with monkeypatch.context() as patched:
        patched.setattr(deepgram_transcriber.asyncio, "sleep", one_tick)
        with pytest.raises(asyncio.CancelledError):
            await transcriber.monitor_utterance_timeout()


@pytest.mark.asyncio
async def test_deepgram_speech_started_then_utterance_end_without_words_is_recorded(deepgram, clock):
    await receive(deepgram, clock, [(10_000.0, SPEECH_STARTED), (11_500.0, UTTERANCE_END)])

    assert deepgram.speech_without_transcript_events == [unheard(10_000.0, 11_500.0, "deepgram")]


@pytest.mark.asyncio
async def test_deepgram_speech_that_produced_words_is_not_recorded(deepgram, clock):
    await receive(deepgram, clock, [(10_000.0, SPEECH_STARTED), (10_800.0, said("hello"))])

    assert deepgram.speech_without_transcript_events == []


@pytest.mark.asyncio
async def test_deepgram_next_speech_started_ends_a_burst_that_got_no_words(deepgram, clock):
    await receive(
        deepgram,
        clock,
        [(10_000.0, SPEECH_STARTED), (12_000.0, SPEECH_STARTED), (12_600.0, said("hello"))],
    )

    assert deepgram.speech_without_transcript_events == [unheard(10_000.0, 12_000.0, "deepgram")]


@pytest.mark.asyncio
async def test_deepgram_burst_without_words_does_not_lend_its_start_to_the_next_turn(deepgram, clock, monkeypatch):
    await receive(deepgram, clock, [(32_770.0, SPEECH_STARTED)])
    clock.now_ms = 36_000.0
    await run_monitor_once(monkeypatch, deepgram)
    await receive(deepgram, clock, [(53_500.0, said("hello"))])

    assert deepgram.speech_without_transcript_events == [unheard(32_770.0, 36_000.0, "deepgram")]
    assert deepgram.turn_latencies[0]["final_transcript"].strip() == "hello"
    assert deepgram.turn_latencies[0]["asr_turn_start_epoch_ms"] is None


@pytest.mark.asyncio
async def test_deepgram_burst_still_inside_the_timeout_keeps_waiting_for_words(deepgram, clock, monkeypatch):
    await receive(deepgram, clock, [(10_000.0, SPEECH_STARTED)])
    clock.now_ms = 12_000.0
    await run_monitor_once(monkeypatch, deepgram)
    await receive(deepgram, clock, [(12_500.0, said("hello"))])

    assert deepgram.speech_without_transcript_events == []
    assert deepgram.turn_latencies[0]["asr_turn_start_epoch_ms"] == 10_000.0


def stream_audio_from_10_s(t):
    """Audio sent in 100 ms frames from wall 10 s, so Deepgram audio second s was spoken at wall 10 + s."""
    for index in range(100):
        t.record_audio_frame(0.1, 10_000.0 + (index + 1) * 100)


async def a_burst_that_timed_out(deepgram, clock, monkeypatch):
    """SpeechStarted at 10 s with no words by the monitor's tick at 13.5 s."""
    stream_audio_from_10_s(deepgram)
    await receive(deepgram, clock, [(10_000.0, SPEECH_STARTED)])
    clock.now_ms = 13_500.0
    await run_monitor_once(monkeypatch, deepgram)


@pytest.mark.asyncio
async def test_deepgram_words_begun_before_a_burst_timed_out_retract_it_and_keep_its_start(
    deepgram, clock, monkeypatch
):
    await a_burst_that_timed_out(deepgram, clock, monkeypatch)
    # The caller talked through the timeout: these words began 0.3 s into the burst.
    await receive(deepgram, clock, [(14_000.0, said("hello", start=0.3))])

    assert deepgram.speech_without_transcript_events == []
    assert deepgram.turn_latencies[0]["asr_turn_start_epoch_ms"] == 10_000.0


@pytest.mark.asyncio
async def test_deepgram_words_begun_after_a_burst_timed_out_leave_it_unheard_without_its_start(
    deepgram, clock, monkeypatch
):
    await a_burst_that_timed_out(deepgram, clock, monkeypatch)
    await receive(deepgram, clock, [(15_000.0, said("hello", start=4.5))])

    assert deepgram.speech_without_transcript_events == [unheard(10_000.0, 13_500.0, "deepgram")]
    assert deepgram.turn_latencies[0]["asr_turn_start_epoch_ms"] is None


@pytest.mark.asyncio
async def test_deepgram_utterance_end_settles_a_timed_out_burst_as_unheard_and_drops_its_start(
    deepgram, clock, monkeypatch
):
    await a_burst_that_timed_out(deepgram, clock, monkeypatch)
    # Words placed inside the burst no longer retract it once UtteranceEnd has settled it.
    await receive(deepgram, clock, [(14_000.0, UTTERANCE_END), (14_500.0, said("hello", start=0.3))])

    assert deepgram.speech_without_transcript_events == [unheard(10_000.0, 13_500.0, "deepgram")]
    assert deepgram.turn_latencies[0]["asr_turn_start_epoch_ms"] is None


@pytest.mark.asyncio
async def test_deepgram_next_speech_started_settles_a_timed_out_burst_as_unheard(deepgram, clock, monkeypatch):
    await a_burst_that_timed_out(deepgram, clock, monkeypatch)
    await receive(deepgram, clock, [(16_000.0, SPEECH_STARTED), (16_500.0, said("hello", start=0.3))])

    assert deepgram.speech_without_transcript_events == [unheard(10_000.0, 13_500.0, "deepgram")]
    assert deepgram.turn_latencies[0]["asr_turn_start_epoch_ms"] == 16_000.0


# Sarvam and Gladia: their own speech-end event, whose transcript can arrive just after it


def sarvam_vad(signal):
    return {"type": "events", "data": {"signal_type": signal}}


SARVAM_TEXT = {"type": "data", "data": {"transcript": "haan ji"}}


@pytest.fixture
def sarvam(monkeypatch, clock):
    monkeypatch.setattr(sarvam_transcriber, "time", clock)
    monkeypatch.setattr(sarvam_transcriber, "timestamp_ms", clock.ms)
    t = SarvamTranscriber(
        telephony_provider="twilio", model="saarika:v2.5", language="hi-IN", stream=True, transcriber_key="k"
    )
    t.meta_info = {}
    return t


@pytest.mark.asyncio
async def test_sarvam_speech_without_text_before_the_next_start_is_recorded(sarvam, clock):
    await receive(
        sarvam,
        clock,
        [
            (10_000.0, sarvam_vad("START_SPEECH")),
            (11_000.0, sarvam_vad("END_SPEECH")),
            (15_000.0, sarvam_vad("START_SPEECH")),
            (16_000.0, sarvam_vad("END_SPEECH")),
            (16_200.0, SARVAM_TEXT),
        ],
    )

    assert sarvam.speech_without_transcript_events == [unheard(10_000.0, 11_000.0, "sarvam")]


@pytest.mark.asyncio
async def test_sarvam_text_arriving_after_end_speech_counts_as_heard(sarvam, clock):
    await receive(
        sarvam,
        clock,
        [(10_000.0, sarvam_vad("START_SPEECH")), (11_000.0, sarvam_vad("END_SPEECH")), (11_200.0, SARVAM_TEXT)],
    )

    assert sarvam.speech_without_transcript_events == []


GLADIA_TEXT = {"type": "transcript", "data": {"utterance": {"text": "hello"}, "is_final": True}}


@pytest.fixture
def gladia(monkeypatch, clock):
    monkeypatch.setattr(gladia_transcriber, "timestamp_ms", clock.ms)
    t = GladiaTranscriber(telephony_provider="plivo", transcriber_key="k")
    t.meta_info = {}
    return t


@pytest.mark.asyncio
async def test_gladia_speech_without_text_before_the_next_start_is_recorded(gladia, clock):
    await receive(
        gladia,
        clock,
        [
            (10_000.0, {"type": "speech_begin"}),
            (11_000.0, {"type": "speech_end"}),
            (15_000.0, {"type": "speech_begin"}),
            (15_800.0, GLADIA_TEXT),
        ],
    )

    assert gladia.speech_without_transcript_events == [unheard(10_000.0, 11_000.0, "gladia")]


@pytest.mark.asyncio
async def test_gladia_text_arriving_after_speech_end_counts_as_heard(gladia, clock):
    await receive(
        gladia,
        clock,
        [(10_000.0, {"type": "speech_begin"}), (11_000.0, {"type": "speech_end"}), (11_300.0, GLADIA_TEXT)],
    )

    assert gladia.speech_without_transcript_events == []


# Realtime (OpenAI Realtime protocol): each speech item settles on its own


@pytest.fixture
def realtime(monkeypatch, clock):
    monkeypatch.setattr(realtime_transcriber, "time", clock)
    monkeypatch.setattr(realtime_transcriber, "timestamp_ms", clock.ms)
    return RealtimeTranscriber("plivo", output_queue=asyncio.Queue())


def feed(transcriber, clock, timed_events):
    for at_ms, event in timed_events:
        clock.now_ms = at_ms
        transcriber.handle_event(event)


def test_realtime_item_completed_without_words_is_recorded(realtime, clock):
    feed(
        realtime,
        clock,
        [
            (10_000.0, {"type": "input_audio_buffer.speech_started", "item_id": "i1"}),
            (11_000.0, {"type": "input_audio_buffer.speech_stopped", "item_id": "i1"}),
            (11_400.0, {"type": realtime_transcriber.COMPLETED, "item_id": "i1", "transcript": ""}),
        ],
    )

    assert realtime.speech_without_transcript_events == [unheard(10_000.0, 11_000.0, "bolna")]


def test_realtime_item_with_words_is_not_recorded(realtime, clock):
    feed(
        realtime,
        clock,
        [
            (10_000.0, {"type": "input_audio_buffer.speech_started", "item_id": "i1"}),
            (10_500.0, {"type": realtime_transcriber.DELTA, "item_id": "i1", "delta": "haan", "transcript": "haan"}),
            (11_400.0, {"type": realtime_transcriber.COMPLETED, "item_id": "i1", "transcript": "haan"}),
        ],
    )

    assert realtime.speech_without_transcript_events == []


# Pool


def test_pool_collects_every_legs_unheard_speech_in_call_order():
    hindi, english, retired = BaseTranscriber(), BaseTranscriber(), BaseTranscriber()
    hindi.speech_without_transcript_events = [unheard(1_000.0, 2_000.0, "sarvam"), unheard(9_000.0, None, "sarvam")]
    english.speech_without_transcript_events = [unheard(5_000.0, 6_000.0, "deepgram")]
    retired.speech_without_transcript_events = [unheard(3_000.0, 3_500.0, "sarvam")]
    pool = TranscriberPool(
        transcribers={"hi": hindi, "en": english},
        shared_input_queue=asyncio.Queue(),
        output_queue=asyncio.Queue(),
        active_label="hi",
        multilingual_config={},
    )
    pool.retired.append(retired)

    assert [event["start_epoch_ms"] for event in pool.speech_without_transcript_events] == [
        1_000.0,
        3_000.0,
        5_000.0,
        9_000.0,
    ]
