"""A pre-rendered static-node clip reaches the caller in the format its transport plays."""

import asyncio
import audioop
import base64
import io
import json
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from pydub.generators import Sine

from bolna.agent_manager.task_manager import TaskManager
from bolna.constants import WEBCALL_TTS_SAMPLE_RATE
from bolna.output_handlers.telephony_providers.freeswitch import FreeSwitchOutputHandler
from bolna.providers import SUPPORTED_OUTPUT_TELEPHONY_HANDLERS

TONE_HZ = 440
CLIP_SECONDS = 2.0


def tone_mp3():
    tone = Sine(TONE_HZ, sample_rate=44100).to_audio_segment(duration=CLIP_SECONDS * 1000, volume=-12)
    return tone.export(io.BytesIO(), format="mp3").getvalue()


def dominant_hz(pcm, sample_rate):
    samples = np.frombuffer(pcm, dtype="<i2")
    return np.argmax(np.abs(np.fft.rfft(samples))) * sample_rate / len(samples)


async def queued_clip(output):
    """The packet the static-node branch queues for this output."""
    tm = TaskManager.__new__(TaskManager)
    tm.yield_chunks = False
    tm.turn_based_conversation = False
    tm.task_config = {"tools_config": {"output": {"provider": output.get_provider(), "format": "pcm"}}}
    tm.tools = {"output": output}
    tm.assistant_name = "agent"
    tm.assistant_id = "agent-1"
    tm.is_local = False
    tm.synthesizer_provider = "elevenlabs"
    tm.synthesizer_voice = tm.synthesizer_voice_id = tm.synthesizer_model = "voice"
    tm.synthesizer_render_settings = ""
    tm.synthesizer_pronunciation_key = None
    tm.buffered_output_queue = asyncio.Queue()
    meta_info = {"type": "audio", "message_category": "static_node", "text": "Thank you, goodbye.", "sequence_id": 1}
    with patch("bolna.agent_manager.task_manager.get_raw_audio_bytes", AsyncMock(return_value=tone_mp3())):
        await tm._TaskManager__send_preprocessed_audio(meta_info, "unused")
    return tm.buffered_output_queue.get_nowait()


@pytest.mark.asyncio
async def test_a_freeswitch_web_call_plays_the_clip_as_recorded():
    websocket = MagicMock(send_text=AsyncMock())
    output = FreeSwitchOutputHandler(websocket=websocket, mark_event_meta_data=MagicMock())
    packet = await queued_clip(output)
    assert packet["meta_info"]["format"] == "pcm"

    await output.handle(packet)
    output.mark_closed()

    frames = [json.loads(call.args[0]) for call in websocket.send_text.await_args_list]
    audio = [frame["data"] for frame in frames if frame["type"] == "streamAudio"]
    assert {data["sampleRate"] for data in audio} == {WEBCALL_TTS_SAMPLE_RATE}
    played = b"".join(base64.b64decode(data["audioData"]) for data in audio)
    assert len(played) / (2 * WEBCALL_TTS_SAMPLE_RATE) == pytest.approx(CLIP_SECONDS, abs=0.1)
    assert dominant_hz(played, WEBCALL_TTS_SAMPLE_RATE) == pytest.approx(TONE_HZ, abs=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", SUPPORTED_OUTPUT_TELEPHONY_HANDLERS)
async def test_a_phone_call_gets_the_clip_as_8k_mulaw(provider):
    packet = await queued_clip(MagicMock(get_provider=lambda: provider))
    assert packet["meta_info"]["format"] == "mulaw"
    assert len(packet["data"]) / 8000 == pytest.approx(CLIP_SECONDS, abs=0.1)
    assert dominant_hz(audioop.ulaw2lin(packet["data"], 2), 8000) == pytest.approx(TONE_HZ, abs=5)
