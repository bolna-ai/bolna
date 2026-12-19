"""A normal hangup on a Twilio, Exotel, Plivo or Vobiz media socket ends the caller's audio stream once and stops
the receive loop, instead of reading a closed socket again and dumping a traceback on every call (issue #928)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from starlette.websockets import WebSocketDisconnect

from bolna.input_handlers.telephony import TelephonyInputHandler


def make_handler(*receive_side_effects):
    handler = TelephonyInputHandler.__new__(TelephonyInputHandler)
    handler.queues = {"transcriber": asyncio.Queue()}
    handler.mark_event_meta_data = None
    handler.input_stream_ended = False
    handler.io_provider = "twilio"
    handler._stream_sid = "MZ-test"
    handler.call_sid = "CA-test"
    # After the disconnect a real Starlette socket raises RuntimeError on the next read.
    handler.websocket = MagicMock(
        receive_text=AsyncMock(side_effect=[*receive_side_effects, RuntimeError("socket already closed")])
    )
    return handler


@pytest.mark.parametrize("code", [1000, 1001, 1006])
async def test_disconnect_ends_the_stream_once_and_stops_reading(code, capsys):
    handler = make_handler(WebSocketDisconnect(code))

    await asyncio.wait_for(handler._listen(), timeout=2)

    assert handler.websocket.receive_text.await_count == 1
    assert handler.input_stream_ended is True
    eos = handler.queues["transcriber"].get_nowait()
    assert eos["meta_info"]["eos"] is True
    assert handler.queues["transcriber"].empty(), "a second end-of-stream packet was queued"
    assert "Traceback" not in capsys.readouterr().err


async def test_disconnect_wakes_a_playout_waiting_on_a_mark():
    handler = make_handler(WebSocketDisconnect(1000))
    handler.mark_event_meta_data = MagicMock(mark_changed=asyncio.Event())

    await asyncio.wait_for(handler._listen(), timeout=2)

    assert handler.mark_event_meta_data.mark_changed.is_set()
