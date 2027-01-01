"""A media stream's call id is used only when it is an id: it goes into the carrier's REST paths."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bolna.input_handlers.telephony_providers.exotel import ExotelInputHandler
from bolna.input_handlers.telephony_providers.plivo import PlivoInputHandler
from bolna.input_handlers.telephony_providers.twilio import TwilioInputHandler
from bolna.input_handlers.telephony_providers.vobiz import VobizInputHandler

CREDENTIALS = {"auth_id": "MA000000000000000001", "auth_token": "test-auth-token"}
STREAM_CALL_ID = "00000000-0000-0000-0000-000000000001"
RECORDED_CALL_ID = "00000000-0000-0000-0000-000000000002"
NOT_CALL_IDS = ["a/b", "..", "a?b=c", "a#b", "a b", "", None, 7]

# Each carrier's handler, what it is built with, and its start event's names for the call and the stream.
CARRIERS = {
    PlivoInputHandler: ({"auth_credentials": CREDENTIALS}, "callId", "streamId"),
    VobizInputHandler: ({"auth_credentials": CREDENTIALS}, "callId", "streamId"),
    TwilioInputHandler: ({}, "callSid", "streamSid"),
    ExotelInputHandler: ({}, "call_sid", "stream_sid"),
}
every_carrier = pytest.mark.parametrize("handler_class", CARRIERS)


async def _started(handler_class, call_id, recorded=None):
    options, call_key, stream_key = CARRIERS[handler_class]
    handler = handler_class(queues={}, **options)
    if recorded:
        handler.set_fallback_call_sid(recorded)
    await handler.call_start({"event": "start", "start": {call_key: call_id, stream_key: "stream-1"}})
    return handler


@every_carrier
async def test_the_id_on_the_call_record_wins_over_the_streams(handler_class):
    handler = await _started(handler_class, STREAM_CALL_ID, recorded=RECORDED_CALL_ID)

    assert handler.get_call_sid() == RECORDED_CALL_ID
    assert handler.stream_sid == "stream-1"


@every_carrier
async def test_the_streams_call_id_is_kept_when_the_call_record_has_none(handler_class):
    handler = await _started(handler_class, STREAM_CALL_ID)

    assert handler.get_call_sid() == STREAM_CALL_ID


@every_carrier
@pytest.mark.parametrize("call_id", NOT_CALL_IDS)
async def test_anything_else_gives_way_to_the_id_on_the_call_record(handler_class, call_id):
    handler = await _started(handler_class, call_id, recorded=RECORDED_CALL_ID)

    assert handler.get_call_sid() == RECORDED_CALL_ID


@every_carrier
@pytest.mark.parametrize("recorded", [value for value in NOT_CALL_IDS if value])
async def test_a_recorded_id_that_is_not_one_gives_way_to_the_streams(handler_class, recorded):
    handler = await _started(handler_class, STREAM_CALL_ID, recorded=recorded)

    assert handler.get_call_sid() == STREAM_CALL_ID


async def test_audio_carries_the_id_on_the_call_record_when_the_stream_gave_none():
    handler = await _started(TwilioInputHandler, NOT_CALL_IDS[0], recorded=RECORDED_CALL_ID)
    handler.input_types = {"audio": 0}
    media = json.dumps({"event": "media", "media": {"track": "inbound", "timestamp": "0", "payload": ""}})
    handler.websocket = SimpleNamespace(receive_text=AsyncMock(side_effect=[media] * 10 + [asyncio.CancelledError()]))
    handler.ingest_audio = AsyncMock()

    with pytest.raises(asyncio.CancelledError):
        await handler._listen()

    assert [call.args[1]["call_sid"] for call in handler.ingest_audio.await_args_list] == [RECORDED_CALL_ID]


@pytest.mark.parametrize(
    "call_id, recorded, deleted",
    [
        (STREAM_CALL_ID, None, [STREAM_CALL_ID]),
        (STREAM_CALL_ID, RECORDED_CALL_ID, [RECORDED_CALL_ID]),
        (STREAM_CALL_ID, NOT_CALL_IDS[0], [STREAM_CALL_ID]),
        (NOT_CALL_IDS[0], RECORDED_CALL_ID, [RECORDED_CALL_ID]),
        (NOT_CALL_IDS[0], None, []),
    ],
)
async def test_plivo_teardown_deletes_the_streams_of_a_call_id_only(call_id, recorded, deleted):
    handler = await _started(PlivoInputHandler, call_id, recorded=recorded)
    sent = []
    handler.client = SimpleNamespace(calls=SimpleNamespace(delete_all_streams=sent.append))

    await handler.disconnect_stream()

    assert sent == deleted
