"""Deepgram latency stamps use the same units and clocks as every other transcriber.

transcriber_latency is in seconds everywhere else, and a cancelled turn's stamp is wall-clock epoch
ms, which teardown turns into call-relative ms like every other *_epoch_ms key.
"""

import asyncio

import pytest

from bolna.helpers.utils import create_ws_data_packet
from bolna.transcriber import deepgram_transcriber
from bolna.transcriber.deepgram_transcriber import DeepgramTranscriber


class Clock:
    def __init__(self, now_ms=1_700_000_000_000.0):
        self.now_ms = now_ms

    def ms(self):
        return self.now_ms


class Socket:
    async def send(self, data):
        pass

    async def close(self):
        pass


@pytest.mark.asyncio
async def test_http_transcriber_latency_is_in_seconds(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(deepgram_transcriber, "timestamp_ms", clock.ms)
    t = DeepgramTranscriber(telephony_provider="playground", stream=False, input_queue=asyncio.Queue())

    async def transcribe_in_250_ms(audio):
        clock.now_ms += 250.0
        return create_ws_data_packet("hello", {"transcriber_duration": 1.0})

    t._get_http_transcription = transcribe_in_250_ms
    t.input_queue.put_nowait(create_ws_data_packet(b"audio", {"request_id": "test-request"}))
    t.input_queue.put_nowait(create_ws_data_packet(None, {"eos": True}))

    results = [packet async for packet in t.sender()]
    await t.session.close()

    meta_info = results[0]["meta_info"]
    assert meta_info["transcriber_latency"] == 0.25
    assert meta_info["transcriber_first_result_latency"] == 0.25
    assert meta_info["transcriber_total_stream_duration"] == 0.25


@pytest.mark.asyncio
async def test_cancelled_turn_stamp_is_epoch_ms_for_teardown_to_convert(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(deepgram_transcriber, "timestamp_ms", clock.ms)
    t = DeepgramTranscriber(
        telephony_provider="plivo",
        model="nova-3",
        stream=True,
        input_queue=asyncio.Queue(),
        output_queue=asyncio.Queue(),
    )
    t.get_deepgram_ws_url()
    sender = asyncio.create_task(t.sender_stream(Socket()))
    t.input_queue.put_nowait(create_ws_data_packet(b"\xff" * 1600, {"request_id": "test-request"}))
    for _ in range(5):
        await asyncio.sleep(0)
    t.current_turn_id = 3

    clock.now_ms += 4_000.0
    sender.cancel()
    with pytest.raises(asyncio.CancelledError):
        await sender

    stub = t.turn_latencies[-1]
    assert stub["turn_id"] == 3
    assert stub["cancelled_at_epoch_ms"] == clock.now_ms
    assert "cancelled_at_ms" not in stub
