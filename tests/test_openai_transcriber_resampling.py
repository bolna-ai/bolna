"""OpenAI receives continuous 24 kHz PCM across input packet boundaries."""

import asyncio
import audioop
import base64
import json
from unittest.mock import AsyncMock

import numpy as np
import pytest

from bolna.transcriber.openai_transcriber import OpenAITranscriber


@pytest.mark.parametrize(
    "provider,sample_rate", [("twilio", 8000), ("web_based_call", 16000), ("web_based_call", 24000)]
)
async def test_openai_sender_resamples_consecutive_audio_as_one_stream(provider, sample_rate):
    input_queue = asyncio.Queue()
    transcriber = OpenAITranscriber(provider, input_queue=input_queue, sampling_rate=sample_rate)
    frame_samples = sample_rate // 50
    pcm = np.linspace(1000, 6000, 2 * frame_samples).astype(np.int16).tobytes()
    if provider == "twilio":
        raw = audioop.lin2ulaw(pcm, 2)
        pcm = audioop.ulaw2lin(raw, 2)
        frame_bytes = frame_samples
    else:
        raw = pcm
        frame_bytes = 2 * frame_samples
    expected, _ = audioop.ratecv(pcm, 2, 1, sample_rate, 24000, None)
    sent = []

    async def send(message):
        payload = json.loads(message)
        if payload["type"] == "input_audio_buffer.append":
            sent.append(base64.b64decode(payload["audio"]))
        elif payload["type"] == "input_audio_buffer.commit":
            transcriber._final_transcript_event.set()

    ws = AsyncMock()
    ws.send.side_effect = send
    input_queue.put_nowait({"data": raw[:frame_bytes]})
    input_queue.put_nowait({"data": raw[frame_bytes:]})
    input_queue.put_nowait({"meta_info": {"eos": True}})

    await asyncio.wait_for(transcriber.sender_stream(ws), timeout=1)

    assert len(sent) == 2
    assert len(b"".join(sent)) == len(expected)
    assert b"".join(sent) == expected
