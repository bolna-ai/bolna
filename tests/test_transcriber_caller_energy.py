"""A stuck turn is force-finalized only once the caller has gone quiet, judged by inbound frame energy.

A provider that stops sending interims while the caller is still talking used to have the turn forced after the
interim timeout, cutting the caller off mid-sentence. Each frame sent to the ASR is now judged voiced against the
line's own noise floor; the forced final waits for a silence gap, with a hard cap so steady noise can't hold it.
"""

import asyncio
import audioop
import json
import math
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from bolna.constants import FORCE_FINALIZE_HARD_CAP_S, FORCE_FINALIZE_SILENCE_GAP_S
from bolna.enums import SpeechTimeSource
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

FRAME_S = 0.2
SAMPLES = 1600  # 200 ms at 8 kHz
INTERIM_TIMEOUT_S = 1.2


def tone(dbfs):
    """200 ms of a 440 Hz tone at this RMS level, linear16."""
    amplitude = 32768 * 10 ** (dbfs / 20) * math.sqrt(2)
    return (amplitude * np.sin(2 * np.pi * 440 * np.arange(SAMPLES) / 8000)).astype("<i2").tobytes()


def noise(dbfs, seed=0):
    """200 ms of white noise at this RMS level, linear16."""
    samples = np.random.default_rng(seed).standard_normal(SAMPLES)
    samples *= 32768 * 10 ** (dbfs / 20) / np.sqrt(np.mean(samples**2))
    return np.clip(samples, -32768, 32767).astype("<i2").tobytes()


CLEAN_LINE = noise(-65)
SPEECH = tone(-20)


def background(dbfs, frames):
    return [noise(dbfs, seed) for seed in range(frames)]


def send(t, frames, first_at, mulaw=False):
    """Sends frames 200 ms apart, the first at wall time first_at; returns when the next would go."""
    for index, frame in enumerate(frames):
        data = audioop.lin2ulaw(frame, 2) if mulaw else frame
        t.observe_caller_frame({"data": data, "meta_info": {}}, mulaw, first_at + index * FRAME_S)
    return first_at + len(frames) * FRAME_S


def test_a_stuck_turn_waits_while_the_caller_is_voiced_and_is_forced_after_the_silence_gap():
    t = BaseTranscriber()
    send(t, [CLEAN_LINE] * 25 + [SPEECH] * 10, first_at=100.0)
    voiced_at = t.last_vocal_frame_time
    idle_s = INTERIM_TIMEOUT_S + 0.3

    assert t.should_force_finalize(idle_s, INTERIM_TIMEOUT_S, voiced_at) is False
    send(t, [CLEAN_LINE] * 2, voiced_at + FRAME_S)
    assert t.should_force_finalize(idle_s, INTERIM_TIMEOUT_S, voiced_at + 2 * FRAME_S) is False
    send(t, [CLEAN_LINE] * 2, voiced_at + 3 * FRAME_S)
    assert 4 * FRAME_S > FORCE_FINALIZE_SILENCE_GAP_S
    assert t.should_force_finalize(idle_s, INTERIM_TIMEOUT_S, voiced_at + 4 * FRAME_S) is True
    # A quiet caller still gets the interim timeout before anything is forced.
    assert t.should_force_finalize(INTERIM_TIMEOUT_S - 0.1, INTERIM_TIMEOUT_S, voiced_at + 4 * FRAME_S) is False


def test_the_hard_cap_forces_a_turn_that_noise_keeps_voiced():
    t = BaseTranscriber()
    # Noise that began after a clean stretch reads as voice until it fills most of the floor's window.
    now = send(t, [CLEAN_LINE] * 25 + background(-30, 30), first_at=100.0)
    assert t.caller_speaking is True

    assert t.should_force_finalize(INTERIM_TIMEOUT_S + FORCE_FINALIZE_HARD_CAP_S - 0.5, INTERIM_TIMEOUT_S, now) is False
    assert t.should_force_finalize(INTERIM_TIMEOUT_S + FORCE_FINALIZE_HARD_CAP_S + 0.1, INTERIM_TIMEOUT_S, now) is True


def test_a_steady_loud_background_stops_counting_as_voice():
    noisy_from_the_start = BaseTranscriber()
    now = send(noisy_from_the_start, background(-30, 50), first_at=100.0)
    assert noisy_from_the_start.caller_speaking is False
    send(noisy_from_the_start, [tone(-12)], now)
    assert noisy_from_the_start.caller_speaking is True

    turned_noisy = BaseTranscriber()
    now = send(turned_noisy, [CLEAN_LINE] * 25 + background(-30, 10), first_at=100.0)
    assert turned_noisy.caller_speaking is True
    send(turned_noisy, background(-30, 120), now)
    assert turned_noisy.caller_speaking is False


def test_a_faint_sound_on_a_clean_line_is_not_voice():
    t = BaseTranscriber()
    now = send(t, [bytes(2 * SAMPLES)] * 25, first_at=100.0)

    send(t, [tone(-55)], now)

    assert t.caller_speaking is False
    assert t.last_vocal_frame_time is None


@pytest.mark.parametrize("mulaw", [False, True])
@pytest.mark.parametrize("noise_dbfs", [-45, -38])
@pytest.mark.parametrize("one_in", [20, 8, 5])
def test_digital_silence_between_noise_frames_does_not_pull_the_floor_under_the_noise(one_in, noise_dbfs, mulaw):
    # Dropouts on a noisy line: one frame in one_in is digital zero, the rest the line's noise.
    t = BaseTranscriber()
    frames = [bytes(2 * SAMPLES) if index % one_in == 0 else noise(noise_dbfs, index) for index in range(300)]
    verdicts = []
    for index, frame in enumerate(frames):
        send(t, [frame], 100.0 + index * FRAME_S, mulaw=mulaw)
        verdicts.append(t.caller_speaking)

    assert True not in verdicts
    assert t.last_vocal_frame_time is None
    send(t, [tone(noise_dbfs + 20)], 100.0 + len(frames) * FRAME_S, mulaw=mulaw)
    assert t.caller_speaking is True


@pytest.mark.parametrize("mulaw", [False, True])
def test_quiet_speech_on_a_silence_suppressed_line_stays_voiced_and_holds_a_stuck_turn(mulaw):
    # No comfort noise: the line is digital silence whenever the caller is quiet, so the only other frames are speech.
    t = BaseTranscriber()
    silence = bytes(2 * SAMPLES)
    now = send(t, [silence] * 100, 100.0, mulaw=mulaw)
    words = ([tone(-35)] * 3 + [silence]) * 5  # 4 s of quiet speech, digital silence between the words
    verdicts = []
    for frame in words:
        now = send(t, [frame], now, mulaw=mulaw)
        verdicts.append(t.caller_speaking)

    assert verdicts == [frame is not silence for frame in words]
    still_talking_at = t.last_vocal_frame_time + FRAME_S
    assert t.should_force_finalize(INTERIM_TIMEOUT_S + 0.5, INTERIM_TIMEOUT_S, still_talking_at) is False


def test_mulaw_and_linear16_of_the_same_audio_give_the_same_decisions():
    frames = [CLEAN_LINE] * 25 + [SPEECH] * 5 + [CLEAN_LINE] * 5 + [tone(-38)] * 3 + background(-30, 60)
    linear, mulaw = BaseTranscriber(), BaseTranscriber()
    linear_verdicts, mulaw_verdicts = [], []
    for index, frame in enumerate(frames):
        send(linear, [frame], 100.0 + index * FRAME_S)
        send(mulaw, [frame], 100.0 + index * FRAME_S, mulaw=True)
        linear_verdicts.append(linear.caller_speaking)
        mulaw_verdicts.append(mulaw.caller_speaking)

    assert mulaw_verdicts == linear_verdicts
    assert True in linear_verdicts and False in linear_verdicts
    assert mulaw.last_vocal_frame_time == linear.last_vocal_frame_time


def test_pool_keepalive_frames_are_not_the_caller():
    t = BaseTranscriber()
    now = send(t, background(-30, 50), first_at=100.0)
    # A standby leg gets digital silence every few seconds; counted, it would drag the floor down to it.
    for index in range(50):
        t.observe_caller_frame({"data": bytes(2 * SAMPLES), "meta_info": {}, "keepalive": True}, False, now + index)

    send(t, [noise(-30, 99)], now + 5.0)

    assert t.caller_speaking is False
    assert t.last_vocal_frame_time is None


# Every stuck-turn monitor applies the same rule.
STUCK_TURN_MONITORS = {
    "deepgram": DeepgramTranscriber,
    "elevenlabs": ElevenLabsTranscriber,
    "gladia": GladiaTranscriber,
    "smallest": SmallestTranscriber,
    "pixa": PixaTranscriber,
    "soniox": SonioxTranscriber,
    "gemini": GeminiTranscriber,
}


def stuck_turn(name):
    """A turn that got words, then no new interim for a little past the provider's interim timeout."""
    t = STUCK_TURN_MONITORS[name](
        "plivo", input_queue=asyncio.Queue(), output_queue=asyncio.Queue(), transcriber_key="test-key"
    )
    t.meta_info = {"request_id": "test-request"}
    t.current_turn_id = 1
    t.final_transcript = "I want to book"
    t.current_turn_interim_details = [{"transcript": "I want to book"}]
    t.is_transcript_sent_for_processing = False
    t.last_interim_time = time.time() - (t.interim_timeout + 0.5)
    return t


def caller_audio(t, quiet_for_s):
    """A clean line, then the caller talking until quiet_for_s ago, then the clean line up to now."""
    talking_until = time.time() - quiet_for_s
    send(t, [CLEAN_LINE] * 25, talking_until - 6.8)
    send(t, [SPEECH] * 10, talking_until - 1.8)
    send(t, [CLEAN_LINE] * round(quiet_for_s / FRAME_S), talking_until + FRAME_S)


async def run_monitor_once(monkeypatch, t):
    ticks = 0

    async def one_tick(seconds):
        nonlocal ticks
        ticks += 1
        if ticks > 1:
            raise asyncio.CancelledError

    with monkeypatch.context() as patched:
        patched.setattr(asyncio, "sleep", one_tick)
        with pytest.raises(asyncio.CancelledError):
            await t.monitor_utterance_timeout()


def forced_transcripts(t):
    packets = []
    while not t.transcriber_output_queue.empty():
        packets.append(t.transcriber_output_queue.get_nowait()["data"])
    return [data["content"] for data in packets if isinstance(data, dict) and data.get("force_finalized")]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", STUCK_TURN_MONITORS)
async def test_a_stuck_turn_is_held_while_the_caller_talks_and_forced_once_they_go_quiet(monkeypatch, name):
    talking = stuck_turn(name)
    caller_audio(talking, quiet_for_s=0.0)
    await run_monitor_once(monkeypatch, talking)
    assert forced_transcripts(talking) == []
    assert talking.is_transcript_sent_for_processing is False

    gone_quiet = stuck_turn(name)
    caller_audio(gone_quiet, quiet_for_s=1.0)
    await run_monitor_once(monkeypatch, gone_quiet)
    assert forced_transcripts(gone_quiet) == ["I want to book"]


# Every sender judges the caller frames it sends.
WEBSOCKET_SENDERS = {
    "deepgram": DeepgramTranscriber,
    "soniox": SonioxTranscriber,
    "sarvam": SarvamTranscriber,
    "elevenlabs": ElevenLabsTranscriber,
    "openai": OpenAITranscriber,
    "pixa": PixaTranscriber,
    "gladia": GladiaTranscriber,
    "smallest": SmallestTranscriber,
    "assemblyai": AssemblyAITranscriber,
    "gemini": GeminiTranscriber,
    "realtime": RealtimeTranscriber,
}


class FakeSocket:
    async def send(self, data):
        pass

    async def close(self):
        pass


def feed_a_caller_who_speaks(t):
    for frame in [CLEAN_LINE] * 5 + [SPEECH]:
        t.input_queue.put_nowait({"data": frame, "meta_info": {"io": "plivo"}})
    t.input_queue.put_nowait({"data": None, "meta_info": {"io": "plivo", "eos": True}})


@pytest.mark.asyncio
@pytest.mark.parametrize("name", WEBSOCKET_SENDERS)
async def test_each_sender_judges_the_caller_frames_it_sends(name):
    t = WEBSOCKET_SENDERS[name](
        "plivo", input_queue=asyncio.Queue(), output_queue=asyncio.Queue(), transcriber_key="test-key"
    )
    # These pick their wire format while building the URL, which connect() normally does.
    for build_url in ("get_deepgram_ws_url", "get_elevenlabs_ws_url", "get_assemblyai_ws_url"):
        if hasattr(t, build_url):
            getattr(t, build_url)()
    if name == "openai":
        # Its sender waits for a final transcript after eos; no server here sends one.
        t._final_transcript_event.set()
        t._final_transcript_event.clear = lambda: None
    feed_a_caller_who_speaks(t)

    await asyncio.wait_for(t.sender_stream(FakeSocket()), timeout=5)

    assert len(t.caller_frame_levels) == 6
    assert t.caller_speaking is True


@pytest.mark.asyncio
async def test_azure_judges_the_caller_frames_it_writes():
    t = AzureTranscriber(telephony_provider="plivo", input_queue=asyncio.Queue(), output_queue=asyncio.Queue())
    t.push_stream = MagicMock()
    feed_a_caller_who_speaks(t)

    with patch.object(t, "_sync_cleanup"):
        await asyncio.wait_for(t.send_audio_to_transcriber(), timeout=5)

    assert len(t.caller_frame_levels) == 6
    assert t.caller_speaking is True


@pytest.mark.asyncio
async def test_google_judges_the_caller_frames_it_streams():
    with patch("bolna.transcriber.google_transcriber.speech.SpeechClient"):
        t = GoogleTranscriber("plivo", input_queue=asyncio.Queue(), output_queue=asyncio.Queue())
    feed_a_caller_who_speaks(t)

    await asyncio.wait_for(t._send_audio_to_transcriber(), timeout=5)

    assert len(t.caller_frame_levels) == 6
    assert t.caller_speaking is True


# A forced final's caller end. Stream audio starts at wall 1000 s, so Deepgram audio second s is wall 1000 + s.
STREAM_START_S = 1000.0


def nova_with_sent_audio():
    t = DeepgramTranscriber(
        telephony_provider="plivo", model="nova-3", language="en", stream=True, output_queue=asyncio.Queue()
    )
    t.meta_info = {"request_id": "test-request"}
    for index in range(200):
        t.record_audio_frame(0.1, (STREAM_START_S + (index + 1) * 0.1) * 1000)
    return t


def spoken(transcript, start, end):
    """A Nova interim with per-word timings."""
    tokens = transcript.split()
    step = (end - start) / len(tokens)
    words = [{"word": w, "start": start + i * step, "end": start + (i + 1) * step} for i, w in enumerate(tokens)]
    return json.dumps(
        {
            "type": "Results",
            "channel": {"alternatives": [{"transcript": transcript, "words": words}]},
            "is_final": False,
            "speech_final": False,
            "start": start,
            "duration": end - start,
            "metadata": {"request_id": "test-request"},
        }
    )


class FakeDeepgram:
    def __init__(self, messages):
        self.messages = messages

    async def __aiter__(self):
        for message in self.messages:
            yield message


async def force_finalize_words_said_from_10_to_12_s(t):
    """The caller's words ran 10 s to 12 s of audio, then Deepgram went quiet and the turn is forced."""
    [_ async for _ in t.receiver(FakeDeepgram([spoken("actually never mind", 10.0, 12.0)]))]
    await t._force_finalize_utterance()
    packet = t.transcriber_output_queue.get_nowait()
    [row] = [row for row in t.turn_latencies if row.get("force_finalized")]
    return packet["meta_info"]["user_stop_ts_wall"], row["speech_end_source"]


@pytest.mark.asyncio
async def test_a_forced_final_ends_at_the_last_voiced_frame_once_the_caller_went_quiet():
    t = nova_with_sent_audio()
    # Still talking 400 ms past the last word Deepgram returned, then quiet.
    send(t, [CLEAN_LINE] * 49, STREAM_START_S + 0.2)
    send(t, [SPEECH] * 13, STREAM_START_S + 10.0)
    send(t, [CLEAN_LINE] * 5, STREAM_START_S + 12.6)

    user_stop, source = await force_finalize_words_said_from_10_to_12_s(t)

    assert user_stop == pytest.approx(STREAM_START_S + 12.4)
    assert source == SpeechTimeSource.ENERGY.value


def no_frames(t):
    pass


def still_voiced(t):
    send(t, [CLEAN_LINE] * 49, STREAM_START_S + 0.2)
    send(t, [SPEECH] * 20, STREAM_START_S + 10.0)


def voiced_only_before_the_turn(t):
    send(t, [CLEAN_LINE] * 20 + [SPEECH] * 5 + [CLEAN_LINE] * 40, STREAM_START_S + 0.2)


@pytest.mark.asyncio
@pytest.mark.parametrize("caller_frames", [no_frames, still_voiced, voiced_only_before_the_turn])
async def test_a_forced_final_energy_cant_place_keeps_the_last_word_end_marked_estimated(caller_frames):
    t = nova_with_sent_audio()
    caller_frames(t)

    user_stop, source = await force_finalize_words_said_from_10_to_12_s(t)

    assert user_stop == pytest.approx(STREAM_START_S + 12.0)
    assert source == SpeechTimeSource.ESTIMATED.value
