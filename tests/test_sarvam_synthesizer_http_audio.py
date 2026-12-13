"""Sarvam TTS over HTTP: the REST API answers with a whole base64 WAV clip at the requested rate."""

import base64
import struct
from unittest.mock import MagicMock

import pytest

from bolna.synthesizer.sarvam_synthesizer import SarvamSynthesizer

MODELS = ["bulbul:v2", "bulbul:v3", "bulbul:v4-flash"]
KEY = "sarvam_sk_test_dummy"
TELEPHONY_RATE = 8000


def _synth(model):
    return SarvamSynthesizer(
        model=model,
        voice_id="shubh",
        language="hi-IN",
        sampling_rate=str(TELEPHONY_RATE),
        stream=False,
        synthesizer_key=KEY,
        task_manager_instance=MagicMock(),
    )


def _wav(rate, samples):
    data = b"\x10\x00" * samples
    header = (
        b"RIFF"
        + struct.pack("<I", 36 + len(data))
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16)
        + b"data"
        + struct.pack("<I", len(data))
    )
    return header + data


@pytest.mark.parametrize("model", MODELS)
def test_a_base64_clip_becomes_pcm(model):
    synth = _synth(model)
    clip = base64.b64encode(_wav(TELEPHONY_RATE, 800)).decode()
    assert synth._process_http_audio(clip) == b"\x10\x00" * 800


@pytest.mark.parametrize("model", MODELS)
def test_a_clip_at_another_rate_is_resampled(model):
    synth = _synth(model)
    clip = base64.b64encode(_wav(16000, 1600)).decode()
    assert len(synth._process_http_audio(clip)) == 800 * 2


@pytest.mark.parametrize("model", ["bulbul:v3", "bulbul:v4-flash"])
def test_a_clip_leaves_the_stream_source_rate_alone(model):
    synth = _synth(model)
    rate = synth.original_sampling_rate
    synth._process_http_audio(base64.b64encode(_wav(TELEPHONY_RATE, 800)).decode())
    assert synth.original_sampling_rate == rate


def test_a_failed_render_returns_none():
    assert _synth("bulbul:v2")._process_http_audio(None) is None
