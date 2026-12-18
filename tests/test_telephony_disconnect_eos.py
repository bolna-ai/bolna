"""A WebSocketDisconnect during the telephony listen loop must emit EOS and break,
not fall through to the next receive_text() which raises a spurious RuntimeError."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from starlette.websockets import WebSocketDisconnect

from bolna.input_handlers.telephony import TelephonyInputHandler


def _build_handler(ws_messages):
    """Build a TelephonyInputHandler wired to a fake WebSocket."""
    call_iter = iter(ws_messages)

    async def receive_text():
        try:
            msg = next(call_iter)
        except StopIteration:
            await asyncio.sleep(10)
            return ""
        if isinstance(msg, Exception):
            raise msg
        return msg

    ws = MagicMock()
    ws.receive_text = receive_text

    queues = {
        "transcriber": asyncio.Queue(),
        "dtmf": asyncio.Queue(),
    }
    handler = TelephonyInputHandler(
        queues=queues,
        websocket=ws,
        input_types={"audio": True},
        mark_event_meta_data=MagicMock(),
    )
    handler.stream_sid = "test-stream"
    handler.call_sid = "test-call"
    handler.io_provider = "twilio"
    return handler, queues


async def test_disconnect_emits_eos_and_breaks():
    start_msg = json.dumps({"event": "start", "start": {"streamSid": "s", "callSid": "c"}})
    messages = [
        start_msg,
        WebSocketDisconnect(code=1001),
    ]

    handler, queues = _build_handler(messages)
    with patch.object(handler, "call_start", new_callable=AsyncMock):
        with patch.object(handler, "_end_input_stream") as mock_eos:
            task = asyncio.create_task(handler._listen())
            try:
                await asyncio.wait_for(task, timeout=2.0)
            except asyncio.TimeoutError:
                task.cancel()
                pytest.fail("_listen() did not break after WebSocketDisconnect")

            mock_eos.assert_called_once_with("default")


async def test_abnormal_disconnect_also_emits_eos():
    messages = [WebSocketDisconnect(code=1006)]

    handler, _ = _build_handler(messages)
    with patch.object(handler, "_end_input_stream") as mock_eos:
        task = asyncio.create_task(handler._listen())
        try:
            await asyncio.wait_for(task, timeout=2.0)
        except asyncio.TimeoutError:
            task.cancel()
            pytest.fail("_listen() did not break after WebSocketDisconnect")

        mock_eos.assert_called_once_with("default")
