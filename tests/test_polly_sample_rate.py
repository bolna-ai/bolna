"""Polly uses supported PCM request rates and returns audio at the playback rate."""

from unittest.mock import AsyncMock

import pytest

from bolna.constants import WEBCALL_TTS_SAMPLE_RATE
from bolna.synthesizer.polly_synthesizer import PollySynthesizer


@pytest.mark.parametrize(
    ("playback_rate", "request_rate"),
    [(8000, 8000), (16000, 16000), (WEBCALL_TTS_SAMPLE_RATE, 16000)],
)
async def test_polly_pcm_matches_playback_rate(monkeypatch, playback_rate, request_rate):
    synth = PollySynthesizer(voice="Joanna", language="en-US", sampling_rate=playback_rate, caching=False)
    pcm = b"\x01\x00" * (request_rate // 10)
    stream = AsyncMock()
    stream.read.return_value = pcm
    client = AsyncMock()
    client.synthesize_speech.return_value = {"AudioStream": stream}
    monkeypatch.setattr(synth, "_create_client", AsyncMock(return_value=client))

    audio = await synth.synthesize("Hello")

    request = client.synthesize_speech.await_args.kwargs
    assert request["OutputFormat"] == "pcm"
    assert request["SampleRate"] == str(request_rate)
    assert len(audio) == (playback_rate // 10) * 2
    if playback_rate == request_rate:
        assert audio == pcm
