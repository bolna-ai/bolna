"""A recorded call is merged into one stereo WAV (caller left, agent right) and uploaded, using only pydub. The old
code called torch and torchaudio without importing them, so every recorded call ended in NameError (issue #1000)."""

import io
import shutil
import wave
from unittest.mock import AsyncMock, patch

import pytest
from pydub import AudioSegment

from bolna.helpers.utils import save_audio_file_to_s3

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="decoding the caller's audio needs ffmpeg")


def tone_wav(ms, frame_rate):
    segment = AudioSegment.silent(duration=ms, frame_rate=frame_rate)
    buffer = io.BytesIO()
    segment.export(buffer, format="wav")
    return buffer.getvalue()


async def test_recording_is_one_stereo_wav_at_the_call_sampling_rate():
    recording = {
        "metadata": {"started": 100.0},
        "input": {"data": tone_wav(3000, 48000)},  # caller audio, longer than the agent's
        "output": [
            {"start_time": 100.5, "duration": 0.5, "data": tone_wav(500, 24000)},
            {"start_time": 101.5, "duration": 0.5, "data": tone_wav(500, 24000)},
        ],
    }
    store = AsyncMock(return_value=True)

    with patch("bolna.helpers.utils.store_file", store):
        url = await save_audio_file_to_s3(recording, sampling_rate=16000, assistant_id="a1", run_id="r1")

    assert url.endswith("a1r1.wav")
    uploaded = store.await_args.kwargs["file_data"]
    with wave.open(uploaded) as wav:
        assert wav.getnchannels() == 2
        assert wav.getframerate() == 16000
        # The shorter agent channel is padded to the caller's 3 s, so nothing is cut off.
        assert abs(wav.getnframes() / 16000 - 3.0) < 0.05
