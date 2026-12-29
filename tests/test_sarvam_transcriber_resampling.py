"""SarvamTranscriber upsamples phone audio packet by packet: what it sends must match converting the call whole,
or a sample goes missing at every packet boundary."""

import asyncio
import audioop
import base64
import io
import json
import wave

import numpy as np
import pytest

from bolna.helpers.utils import create_ws_data_packet
from bolna.transcriber.sarvam_transcriber import SarvamTranscriber

# telephony._listen merges 10 x 20 ms carrier frames -> 200 ms at 8 kHz.
PACKET_SAMPLES = 1600


class _FakeSocket:
    """Records what is sent and stays open until the sender closes it."""

    def __init__(self):
        self.sent = []
        self.closed = asyncio.Event()

    async def send(self, data):
        self.sent.append(data)

    async def close(self):
        self.closed.set()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def __aiter__(self):
        await self.closed.wait()
        return
        yield


def _tone(seconds=1.0):
    t = np.arange(int(8000 * seconds)) / 8000
    return (12000 * np.sin(2 * np.pi * 440 * t + 1)).astype(np.int16).tobytes()


async def _pcm_sent_for_connection(transcriber, monkeypatch, packets):
    """The 16 kHz samples one connection sends for these packets."""
    ws = _FakeSocket()

    async def connect():
        return ws

    monkeypatch.setattr(transcriber, "sarvam_connect", connect)
    for packet in packets:
        transcriber.input_queue.put_nowait(create_ws_data_packet(packet, {}))
    transcriber.input_queue.put_nowait(create_ws_data_packet(b"", {"eos": True}))
    await asyncio.wait_for(transcriber.transcribe(), timeout=5)

    pcm = b""
    for message in ws.sent:
        with wave.open(io.BytesIO(base64.b64decode(json.loads(message)["audio"]["data"]))) as wav:
            assert wav.getframerate() == 16000
            pcm += wav.readframes(wav.getnframes())
    return pcm


@pytest.mark.parametrize("provider, sample_bytes", [("twilio", 1), ("plivo", 2)])
async def test_packets_convert_like_the_whole_call_on_every_connection(monkeypatch, provider, sample_bytes):
    audio = _tone() if sample_bytes == 2 else audioop.lin2ulaw(_tone(), 2)
    linear = audio if sample_bytes == 2 else audioop.ulaw2lin(audio, 2)
    whole, _ = audioop.ratecv(linear, 2, 1, 8000, 16000, None)
    size = PACKET_SAMPLES * sample_bytes
    packets = [audio[i : i + size] for i in range(0, len(audio), size)]
    transcriber = SarvamTranscriber(provider, input_queue=asyncio.Queue(), transcriber_key="test-key")

    assert await _pcm_sent_for_connection(transcriber, monkeypatch, packets) == whole
    # A pool reconnect reuses the instance; the new connection must not start from the old one's last sample.
    assert await _pcm_sent_for_connection(transcriber, monkeypatch, packets) == whole
