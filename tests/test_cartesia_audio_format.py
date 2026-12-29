"""Cartesia _get_audio_format() must match the encoding requested in form_payload()."""

from bolna.helpers.utils import calculate_audio_duration
from bolna.synthesizer.cartesia_synthesizer import CartesiaSynthesizer


def _synth(**kwargs):
    return CartesiaSynthesizer(voice_id="voice-1", voice="voice-1", synthesizer_key="test-key", **kwargs)


def test_telephony_reports_mulaw_matching_payload():
    synth = _synth(use_mulaw=True, sampling_rate="24000")
    assert synth.form_payload("hello")["output_format"] == {
        "container": "raw",
        "encoding": "pcm_mulaw",
        "sample_rate": 8000,
    }
    assert synth._get_audio_format() == "mulaw"


def test_web_reports_pcm_matching_payload():
    synth = _synth(use_mulaw=False, sampling_rate="24000")
    assert synth.form_payload("hello")["output_format"] == {
        "container": "raw",
        "encoding": "pcm_s16le",
        "sample_rate": 24000,
    }
    assert synth._get_audio_format() == "pcm"
    # 1 second of 24 kHz 16-bit mono PCM is 48,000 bytes; "mulaw" reported 2.0s.
    assert calculate_audio_duration(48000, 24000, format=synth._get_audio_format()) == 1.0


def test_default_uses_mulaw():
    synth = _synth()
    assert synth.use_mulaw is True
    assert synth._get_audio_format() == "mulaw"
