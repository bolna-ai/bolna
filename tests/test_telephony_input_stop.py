import asyncio
import base64
import json

import pytest
from starlette.websockets import WebSocket

from bolna.input_handlers.telephony_providers.exotel import ExotelInputHandler
from bolna.input_handlers.telephony_providers.twilio import TwilioInputHandler


@pytest.mark.parametrize(
    ("handler_class", "provider", "start", "frame_size"),
    [
        (TwilioInputHandler, "twilio", {"callSid": "CA123", "streamSid": "MZ456"}, 160),
        (ExotelInputHandler, "exotel", {"call_sid": "CA123", "stream_sid": "MZ456"}, 320),
    ],
)
@pytest.mark.parametrize("frame_count", [0, 3, 10, 13])
async def test_stop_delivers_buffered_audio_before_eos(handler_class, provider, start, frame_size, frame_count):
    audio = [bytes([i]) * frame_size for i in range(frame_count)]
    events = [{"event": "start", "start": start}]
    events.extend(
        {
            "event": "media",
            "media": {
                "chunk": str(i + 1),
                "timestamp": str(i * 20),
                "payload": base64.b64encode(frame).decode("ascii"),
            },
        }
        for i, frame in enumerate(audio)
    )
    events.append({"event": "stop", "stop": start})
    messages = iter(
        [{"type": "websocket.connect"}] + [{"type": "websocket.receive", "text": json.dumps(event)} for event in events]
    )

    async def receive():
        return next(messages)

    async def send(_message):
        pass

    websocket = WebSocket({"type": "websocket"}, receive, send)
    await websocket.accept()
    queue = asyncio.Queue()
    handler = handler_class(queues={"transcriber": queue}, websocket=websocket, input_types={"audio": 2})
    await handler.handle()
    await asyncio.wait_for(handler.websocket_listen_task, timeout=1)

    packets = [queue.get_nowait() for _ in range(queue.qsize())]
    expected_audio = [b"".join(audio[i : i + 10]) for i in range(0, frame_count, 10)]
    assert len(packets) == len(expected_audio) + 1
    for packet, expected in zip(packets[:-1], expected_audio):
        assert packet["data"] == expected
        metadata = packet["meta_info"]
        assert metadata["io"] == provider
        assert metadata["call_sid"] == "CA123"
        assert metadata["stream_sid"] == "MZ456"
        assert metadata["sequence"] == 2
    assert packets[-1]["data"] is None
    assert packets[-1]["meta_info"]["eos"] is True
    assert handler.input_stream_ended
