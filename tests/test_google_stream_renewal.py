"""A Google-transcribed call outlives Google's 5-minute limit on one streaming recognition.

Google ends a stream at that age. The transcriber opened a single stream per call, so the limit closed it, and a closed
transcriber ends the call. The stream is now renewed at a pause in the caller's speech, or just ahead of the limit.
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from bolna.helpers.utils import create_ws_data_packet
from bolna.transcriber import google_transcriber
from bolna.transcriber.google_transcriber import GoogleTranscriber

GOOGLE_LIMIT_S = 300
# One second of 8 kHz mulaw each.
SPEECH = b"\x00\x80" * 4000
SILENCE = b"\xff" * 8000


class Clock:
    """Stands in for the time module; moves only as the call's audio does."""

    def __init__(self):
        self.started = time.time()
        self.elapsed = 0.0

    def time(self):
        return self.started + self.elapsed

    def monotonic(self):
        return self.elapsed

    perf_counter = monotonic


class FakeGoogle:
    """Hears one numbered word per second of speech, and finalizes them on a silent second or the end of the stream."""

    def __init__(self, clock):
        self.clock = clock
        self.seconds_heard = 0
        self.words_heard = 0
        self.stream_opened_at = []

    def streaming_recognize(self, config, requests):
        opened_at = self.clock.monotonic()
        self.stream_opened_at.append(opened_at)
        words = []
        for request in requests:
            if self.clock.monotonic() - opened_at > GOOGLE_LIMIT_S:
                raise RuntimeError("409 Max duration of 5 minutes reached for stream.")
            if request.audio_content == SPEECH:
                self.words_heard += 1
                words.append(f"w{self.words_heard}")
                yield self.response(words, is_final=False)
            elif words:
                yield self.response(words, is_final=True)
                words = []
            self.seconds_heard += 1
        if words:
            yield self.response(words, is_final=True)

    @staticmethod
    def response(words, is_final):
        alternative = SimpleNamespace(transcript=" ".join(words))
        return SimpleNamespace(results=[SimpleNamespace(is_final=is_final, alternatives=[alternative])])


class Call:
    def __init__(self, monkeypatch):
        self.clock = Clock()
        monkeypatch.setattr(google_transcriber, "time", self.clock)
        self.google = FakeGoogle(self.clock)
        with patch("bolna.transcriber.google_transcriber.speech.SpeechClient", return_value=self.google):
            self.transcriber = GoogleTranscriber("twilio", input_queue=asyncio.Queue(), output_queue=asyncio.Queue())
        self.spoken = 0

    async def play(self, *frames):
        """Send the frames in real time by the call's clock, each heard before the next is sent."""
        for frame in frames:
            self.clock.elapsed += 1
            self.spoken += frame == SPEECH
            heard = self.google.seconds_heard
            self.transcriber.input_queue.put_nowait(create_ws_data_packet(frame, {}))
            deadline = time.monotonic() + 5
            while self.google.seconds_heard == heard:
                assert time.monotonic() < deadline, f"Google stopped hearing the caller at {self.clock.elapsed} s"
                await asyncio.sleep(0)

    async def hang_up(self):
        """Every packet the call produced, up to the transcriber's close."""
        self.transcriber.input_queue.put_nowait(create_ws_data_packet(None, {"eos": True}))
        packets = []
        while not packets or packets[-1]["data"] != "transcriber_connection_closed":
            packets.append(await asyncio.wait_for(self.transcriber.transcriber_output_queue.get(), timeout=5))
        return packets


def finals(packets):
    return [p["data"]["content"] for p in packets if isinstance(p["data"], dict) and p["data"]["type"] == "transcript"]


def words(numbers):
    return " ".join(f"w{n}" for n in numbers)


@pytest.fixture
async def call(monkeypatch):
    call = Call(monkeypatch)
    await call.transcriber.run()
    yield call
    await call.transcriber.cleanup()


async def test_a_call_past_the_limit_keeps_being_transcribed(call):
    for _ in range(60):
        await call.play(SPEECH, *[SILENCE] * 9)
    packets = await call.hang_up()

    assert finals(packets) == [f"w{n}" for n in range(1, 61)]
    assert [p["data"] for p in packets].count("transcriber_connection_closed") == 1
    closing_meta = packets[-1]["meta_info"]
    assert "connection_error" not in closing_meta
    assert closing_meta["transcriber_duration"] == 600


async def test_the_stream_is_renewed_between_utterances(call):
    await call.play(*[SILENCE] * 230)
    await call.play(*[SPEECH] * 30, SILENCE)
    await call.play(*[SILENCE] * 60, SPEECH, SILENCE)

    assert finals(await call.hang_up()) == [words(range(1, 31)), "w31"]
    assert len(call.google.stream_opened_at) == 2


async def test_a_caller_who_never_pauses_loses_no_words(call):
    await call.play(*[SPEECH] * 400, SILENCE)

    heard = finals(await call.hang_up())
    assert " ".join(heard) == words(range(1, 401))
    assert len(heard) == 2


async def test_a_short_call_uses_one_stream(call):
    await call.play(SPEECH, SPEECH, SILENCE, *[SILENCE] * 100, SPEECH, SILENCE)

    assert finals(await call.hang_up()) == ["w1 w2", "w3"]
    assert len(call.google.stream_opened_at) == 1


async def test_closing_an_old_stream_does_not_open_another(call):
    await call.play(*[SPEECH] * 260)
    await call.transcriber.toggle_connection()
    await asyncio.sleep(0.05)

    assert len(call.google.stream_opened_at) == 1
