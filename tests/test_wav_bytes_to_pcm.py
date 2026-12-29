"""Every WAV a provider can hand us has to come back as int16 PCM.

`wav_bytes_to_pcm` returned None for anything that was not int16 or float32, and its callers on the
telephony path send whatever comes back: a 32-bit or 8-bit WAV produced a silent turn instead of audio.
"""

import io

import numpy as np
import pytest
from scipy.io import wavfile

from bolna.helpers.utils import wav_bytes_to_pcm


def _wav(samples, rate=16000):
    buffer = io.BytesIO()
    wavfile.write(buffer, rate, samples)
    return buffer.getvalue()


def test_int16_samples_pass_through_unchanged():
    samples = (np.sin(np.linspace(0, 2 * np.pi, 800)) * 8000).astype(np.int16)
    pcm = np.frombuffer(wav_bytes_to_pcm(_wav(samples)), dtype=np.int16)
    assert np.array_equal(pcm, samples)


def test_float32_samples_are_scaled_to_int16():
    samples = np.sin(np.linspace(0, 2 * np.pi, 800)).astype(np.float32)
    pcm = np.frombuffer(wav_bytes_to_pcm(_wav(samples)), dtype=np.int16)
    assert pcm.dtype == np.int16
    assert len(pcm) == len(samples)
    assert abs(int(pcm.max()) - 32767) <= 1


def test_float64_samples_are_scaled_to_int16():
    samples = np.sin(np.linspace(0, 2 * np.pi, 800))
    pcm = np.frombuffer(wav_bytes_to_pcm(_wav(samples)), dtype=np.int16)
    assert abs(int(pcm.max()) - 32767) <= 1


def test_int32_samples_keep_their_amplitude():
    samples = (np.sin(np.linspace(0, 2 * np.pi, 800)) * 2**30).astype(np.int32)
    pcm = np.frombuffer(wav_bytes_to_pcm(_wav(samples)), dtype=np.int16)
    assert abs(int(pcm.max()) - 16384) <= 2


def test_uint8_silence_is_centred_on_zero():
    samples = np.full(800, 128, dtype=np.uint8)
    pcm = np.frombuffer(wav_bytes_to_pcm(_wav(samples)), dtype=np.int16)
    assert np.all(pcm == 0)


def test_uint8_extremes_reach_full_scale():
    samples = np.array([0, 255] * 400, dtype=np.uint8)
    pcm = np.frombuffer(wav_bytes_to_pcm(_wav(samples)), dtype=np.int16)
    assert int(pcm.min()) == -32768
    assert int(pcm.max()) == 32512


def test_an_unsupported_sample_format_raises_instead_of_returning_none():
    with pytest.raises(ValueError):
        wav_bytes_to_pcm(b"not a wav at all")
