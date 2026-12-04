"""Tests for the call-recording mix (save_audio_file_to_s3 / build_stereo_recording).

Regresses bolna-ai/bolna#1000: the previous implementation called torch/torchaudio,
which is imported nowhere and absent from requirements.txt, so every recorded call
crashed with NameError at teardown. torch is not installed in the test environment,
so every test here fails on the old implementation.

The S3 end-to-end runs against a local moto server subprocess (skipped when moto is
not installed) with zero monkeypatching of the production code path: the client is
steered with the standard AWS_ENDPOINT_URL env var.
"""

import io
import socket
import subprocess
import sys
import time
import wave

import numpy as np
import pytest

import bolna.helpers.utils as utils
from bolna.helpers.utils import build_stereo_recording, save_audio_file_to_s3

RECORDING_RATE = 24000
CALLER_FREQ = 440.0
AGENT_FREQ = 880.0


def _sine_wav_bytes(freq, duration_ms, rate=RECORDING_RATE):
    """Mono 16-bit PCM sine in a WAV container."""
    t = np.arange(int(rate * duration_ms / 1000)) / rate
    samples = (np.sin(2 * np.pi * freq * t) * 12000).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())
    return buf.getvalue()


def _recording(caller_bytes, agent_frames, started=1000.0):
    return {
        "input": {"data": caller_bytes},
        "output": agent_frames,
        "metadata": {"started": started},
    }


def _agent_frame(freq=AGENT_FREQ, duration_ms=500, start_time=1000.0):
    return {
        "start_time": start_time,
        "duration": duration_ms / 1000,
        "data": _sine_wav_bytes(freq, duration_ms),
    }


def _read_wav(wav_bytes):
    with wave.open(io.BytesIO(bytes(wav_bytes)), "rb") as wav:
        params = wav.getparams()
        frames = wav.readframes(wav.getnframes())
    samples = np.frombuffer(frames, dtype="<i2")
    return params, samples


def _split_stereo(samples):
    return samples[0::2].astype(float), samples[1::2].astype(float)


def _dominant_freq(channel, rate=RECORDING_RATE):
    spectrum = np.abs(np.fft.rfft(channel))
    freqs = np.fft.rfftfreq(len(channel), 1 / rate)
    return freqs[np.argmax(spectrum)]


def test_stereo_mix_places_caller_left_and_agent_right():
    recording = _recording(_sine_wav_bytes(CALLER_FREQ, 500), [_agent_frame()])
    params, samples = _read_wav(build_stereo_recording(recording, RECORDING_RATE).getvalue())

    assert params.nchannels == 2
    assert params.framerate == RECORDING_RATE
    assert params.sampwidth == 2
    left, right = _split_stereo(samples)
    assert abs(_dominant_freq(left) - CALLER_FREQ) < 20
    assert abs(_dominant_freq(right) - AGENT_FREQ) < 20


def test_caller_audio_is_resampled_to_the_recording_rate():
    # Caller stream arrives at telephony rate (8 kHz); the recording must still
    # come out at the recording rate without changing pitch.
    recording = _recording(_sine_wav_bytes(CALLER_FREQ, 500, rate=8000), [_agent_frame()])
    params, samples = _read_wav(build_stereo_recording(recording, RECORDING_RATE).getvalue())

    assert params.framerate == RECORDING_RATE
    left, _ = _split_stereo(samples)
    assert abs(_dominant_freq(left) - CALLER_FREQ) < 40


def test_shorter_channel_is_padded_with_silence():
    caller_ms, agent_ms = 900, 300
    recording = _recording(_sine_wav_bytes(CALLER_FREQ, caller_ms), [_agent_frame(duration_ms=agent_ms)])
    params, samples = _read_wav(build_stereo_recording(recording, RECORDING_RATE).getvalue())

    duration_ms = params.nframes / RECORDING_RATE * 1000
    assert duration_ms == pytest.approx(caller_ms, abs=30)
    _, right = _split_stereo(samples)
    tail = right[int((agent_ms + 100) / 1000 * RECORDING_RATE) :]
    assert np.abs(tail).max() == 0


def test_agent_gap_is_filled_with_silence():
    # Two agent frames 400ms apart: the gap between them must be silent, not
    # squashed, so the recording lines up with the caller's timeline.
    frames = [
        _agent_frame(duration_ms=200, start_time=1000.0),
        _agent_frame(duration_ms=200, start_time=1000.6),
    ]
    recording = _recording(_sine_wav_bytes(CALLER_FREQ, 1200), frames)
    _, samples = _read_wav(build_stereo_recording(recording, RECORDING_RATE).getvalue())

    _, right = _split_stereo(samples)
    gap = right[int(0.25 * RECORDING_RATE) : int(0.55 * RECORDING_RATE)]
    assert np.abs(gap).max() == 0
    assert np.abs(right[int(0.65 * RECORDING_RATE) :]).max() > 1000  # second frame audible after the gap


def test_empty_agent_output_still_produces_a_recording():
    # Secondary crash from the issue: output[0] IndexError when the agent never
    # spoke. The agent channel comes out silent.
    recording = _recording(_sine_wav_bytes(CALLER_FREQ, 500), [])
    params, samples = _read_wav(build_stereo_recording(recording, RECORDING_RATE).getvalue())

    assert params.nchannels == 2
    left, right = _split_stereo(samples)
    assert np.abs(left).max() > 1000
    assert np.abs(right).max() == 0


async def test_recording_failure_returns_none_instead_of_raising(monkeypatch):
    # Teardown safety: a broken recording pipeline must not break the call.
    monkeypatch.setattr(utils, "RECORDING_BUCKET_NAME", "recordings")
    monkeypatch.setattr(utils, "RECORDING_BUCKET_URL", "https://s3.invalid/recordings/")
    bad_recording = {"input": {"data": b"not audio"}, "output": [], "metadata": {"started": 0.0}}
    assert await save_audio_file_to_s3(bad_recording, RECORDING_RATE, "asst", "run") is None


def _free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def s3_stand_in(monkeypatch_module=None):
    """A local moto S3 server; the production code path reaches it via env vars only."""
    pytest.importorskip("moto")
    pytest.importorskip("flask")
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "moto.server", "-p", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 15
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                break
        except OSError:
            time.sleep(0.2)
    else:
        proc.kill()
        pytest.fail("moto server did not start")
    yield url, port
    proc.terminate()
    proc.wait(timeout=5)


async def test_should_record_end_to_end_against_local_s3(s3_stand_in, monkeypatch):
    # The full path a recorded call takes at teardown: mix -> put_object -> URL.
    # Moto server is a real S3 stand-in; env vars steer the unmodified client.
    url, port = s3_stand_in
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_ENDPOINT_URL", url)
    monkeypatch.setattr(utils, "RECORDING_BUCKET_NAME", "call-recordings")
    monkeypatch.setattr(utils, "RECORDING_BUCKET_URL", "https://example-cdn/recordings/")

    from aiobotocore.session import AioSession

    async with AioSession().create_client("s3", region_name="us-east-1") as s3:
        await s3.create_bucket(Bucket="call-recordings")

    recording = _recording(_sine_wav_bytes(CALLER_FREQ, 500), [_agent_frame()])
    recording_url = await save_audio_file_to_s3(recording, RECORDING_RATE, "assistant-", "run-1")

    assert recording_url == "https://example-cdn/recordings/assistant-run-1.wav"

    async with AioSession().create_client("s3", region_name="us-east-1") as s3:
        obj = await s3.get_object(Bucket="call-recordings", Key="assistant-run-1.wav")
        stored = await obj["Body"].read()

    params, samples = _read_wav(stored)
    assert params.nchannels == 2
    assert params.framerate == RECORDING_RATE
    left, right = _split_stereo(samples)
    assert abs(_dominant_freq(left) - CALLER_FREQ) < 20
    assert abs(_dominant_freq(right) - AGENT_FREQ) < 20


async def test_s3_outage_returns_none_and_the_call_goes_on(s3_stand_in, monkeypatch):
    # Teardown with should_record against an unreachable S3: no exception, no URL.
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("AWS_ENDPOINT_URL", "http://127.0.0.1:1")  # nothing listens here
    monkeypatch.setattr(utils, "RECORDING_BUCKET_NAME", "call-recordings")
    monkeypatch.setattr(utils, "RECORDING_BUCKET_URL", "https://example-cdn/recordings/")

    recording = _recording(_sine_wav_bytes(CALLER_FREQ, 200), [_agent_frame(duration_ms=200)])
    assert await save_audio_file_to_s3(recording, RECORDING_RATE, "assistant-", "run-2") is None
