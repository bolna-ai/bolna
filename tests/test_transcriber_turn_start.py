"""Every ASR turn gets its own start time, not only a connection's first one.

The start used to be stamped once, when a connection's first audio frame went out, so every later
turn on that connection had none (Deepgram), reused the first turn's (Smallest), or got no row at
all (Google). A later turn now starts at the first caller frame sent after the previous one closed.
"""

import asyncio
import json
from unittest.mock import patch

import pytest

from bolna.helpers.utils import create_ws_data_packet
from bolna.transcriber import deepgram_transcriber, google_transcriber, smallest_transcriber
from bolna.transcriber.deepgram_transcriber import DeepgramTranscriber
from bolna.transcriber.google_transcriber import GoogleTranscriber
from bolna.transcriber.smallest_transcriber import SmallestTranscriber

FRAME = b"\xff" * 1600


class Clock:
    def __init__(self, now_ms=1_700_000_000_000.0):
        self.now_ms = now_ms

    def ms(self):
        return self.now_ms


class Socket:
    """Accepts sends; iterating it yields canned provider messages."""

    def __init__(self, messages=()):
        self.messages = list(messages)

    async def send(self, data):
        pass

    async def close(self):
        pass

    async def __aiter__(self):
        for message in self.messages:
            yield message


async def settle(queue):
    for _ in range(50):
        if queue.empty():
            break
        await asyncio.sleep(0)
    await asyncio.sleep(0)


async def send_frame(transcriber, clock, at_ms, keepalive=False):
    clock.now_ms = at_ms
    packet = create_ws_data_packet(FRAME, {"request_id": "test-request"})
    if keepalive:
        packet = {"data": FRAME, "meta_info": {}, "keepalive": True}
    transcriber.input_queue.put_nowait(packet)
    await settle(transcriber.input_queue)


async def finish(transcriber, sender):
    transcriber.input_queue.put_nowait(create_ws_data_packet(None, {"eos": True}))
    await asyncio.wait_for(sender, timeout=5)


def deepgram_turn(word, start, end):
    words = [{"word": word, "start": start, "end": end}]
    return [
        json.dumps({"type": "SpeechStarted", "timestamp": start}),
        json.dumps(
            {
                "type": "Results",
                "channel": {"alternatives": [{"transcript": word, "words": words}]},
                "is_final": True,
                "speech_final": True,
                "start": start,
                "duration": end - start,
                "metadata": {"request_id": "test-request"},
            }
        ),
    ]


def make_deepgram(monkeypatch, clock):
    monkeypatch.setattr(deepgram_transcriber, "timestamp_ms", clock.ms)
    t = DeepgramTranscriber(
        telephony_provider="plivo",
        model="nova-3",
        language="en",
        stream=True,
        input_queue=asyncio.Queue(),
        output_queue=asyncio.Queue(),
    )
    t.get_deepgram_ws_url()
    return t


async def drain(transcriber, messages):
    return [packet async for packet in transcriber.receiver(Socket(messages))]


@pytest.mark.asyncio
async def test_deepgram_turn_after_the_first_starts_at_the_first_frame_after_the_previous_turn(monkeypatch):
    clock = Clock()
    t = make_deepgram(monkeypatch, clock)
    sender = asyncio.create_task(t.sender_stream(Socket()))

    await send_frame(t, clock, at_ms=1_000.0)
    clock.now_ms = 3_000.0
    await drain(t, deepgram_turn("hello", 0.5, 0.9))
    await send_frame(t, clock, at_ms=5_000.0)
    clock.now_ms = 9_000.0
    await drain(t, deepgram_turn("again", 4.5, 4.9))
    await finish(t, sender)

    assert [turn["asr_start_epoch_ms"] for turn in t.turn_latencies] == [1_000.0, 5_000.0]


@pytest.mark.asyncio
async def test_deepgram_pool_keepalive_does_not_start_the_next_turn(monkeypatch):
    clock = Clock()
    t = make_deepgram(monkeypatch, clock)
    sender = asyncio.create_task(t.sender_stream(Socket()))

    await send_frame(t, clock, at_ms=1_000.0)
    clock.now_ms = 3_000.0
    await drain(t, deepgram_turn("hello", 0.5, 0.9))
    await send_frame(t, clock, at_ms=4_000.0, keepalive=True)
    await send_frame(t, clock, at_ms=6_000.0)
    clock.now_ms = 9_000.0
    await drain(t, deepgram_turn("again", 4.5, 4.9))
    await finish(t, sender)

    assert t.turn_latencies[1]["asr_start_epoch_ms"] == 6_000.0


@pytest.mark.asyncio
async def test_google_turn_after_the_first_gets_its_own_row_and_start(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(google_transcriber, "timestamp_ms", clock.ms)
    with patch("bolna.transcriber.google_transcriber.speech.SpeechClient"):
        t = GoogleTranscriber("twilio", input_queue=asyncio.Queue(), output_queue=asyncio.Queue())
    sender = asyncio.create_task(t._send_audio_to_transcriber())

    await send_frame(t, clock, at_ms=1_000.0)
    t._append_turn_latency("hello")
    await send_frame(t, clock, at_ms=5_000.0)
    t._append_turn_latency("again")
    await finish(t, sender)

    assert [(turn["turn_id"], turn["asr_start_epoch_ms"]) for turn in t.turn_latencies] == [
        (1, 1_000.0),
        (2, 5_000.0),
    ]


def smallest_final(text):
    return json.dumps({"transcript": text, "full_transcript": text, "is_final": True, "is_last": False})


@pytest.mark.asyncio
async def test_smallest_each_final_gets_its_own_start(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(smallest_transcriber, "timestamp_ms", clock.ms)
    t = SmallestTranscriber(
        telephony_provider="plivo",
        input_queue=asyncio.Queue(),
        output_queue=asyncio.Queue(),
        transcriber_key="test-key",
    )
    sender = asyncio.create_task(t.sender_stream(Socket()))

    await send_frame(t, clock, at_ms=1_000.0)
    clock.now_ms = 3_000.0
    await drain(t, [smallest_final("hello")])
    await send_frame(t, clock, at_ms=5_000.0)
    clock.now_ms = 9_000.0
    await drain(t, [smallest_final("again")])
    await finish(t, sender)

    assert [turn["asr_start_epoch_ms"] for turn in t.turn_latencies] == [1_000.0, 5_000.0]
