"""The telephony input forwards caller audio in its 10-message batches unless the transcriber asks for a chunk."""

import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from bolna.helpers.fallbacks import FallbackEntry
from bolna.input_handlers.telephony_providers.freeswitch import FreeSwitchInputHandler
from bolna.input_handlers.telephony_providers.plivo import PlivoInputHandler
from bolna.input_handlers.telephony_providers.sip_trunk import SipTrunkInputHandler
from bolna.input_handlers.telephony_providers.twilio import TwilioInputHandler
from bolna.transcriber.realtime_transcriber import RealtimeTranscriber
from bolna.transcriber.transcriber_pool import TranscriberPool


@pytest.fixture(autouse=True)
def _plivo_credentials(monkeypatch):
    monkeypatch.setenv("PLIVO_AUTH_ID", "MA" + "0" * 18)
    monkeypatch.setenv("PLIVO_AUTH_TOKEN", "test-token")


class _FakeWebSocket:
    """Provider media frames, then a stop or a dropped socket; `before` maps a frame index to a coroutine run first."""

    def __init__(self, frames, before=None, stop=True):
        self.messages = [
            json.dumps(
                {
                    "event": "media",
                    "media": {"payload": base64.b64encode(f).decode(), "timestamp": str(20 * i), "track": "inbound"},
                }
            )
            for i, f in enumerate(frames)
        ] + ([json.dumps({"event": "stop"})] if stop else [])
        self.before = before or {}
        self.received = 0

    async def receive_text(self):
        hook = self.before.get(self.received)
        if hook is not None:
            await hook()
        self.received += 1
        if not self.messages:
            raise RuntimeError('WebSocket is not connected. Need to call "accept" first.')
        return self.messages.pop(0)


class _Leg:
    def __init__(self):
        self.run = AsyncMock()
        self.toggle_connection = AsyncMock()
        self.cleanup = AsyncMock()
        self.input_queue = asyncio.Queue()
        self.transcriber_output_queue = asyncio.Queue()
        self.transcription_task = None
        self.connection_time = None
        self.connection_error = None
        self.connection_on = True
        self.turn_counter = 0


class _RealtimeLeg(_Leg):
    input_chunk_ms = RealtimeTranscriber.input_chunk_ms


def _pool(primary, *fallbacks, lid_provider=None):
    return TranscriberPool(
        transcribers={"hi": primary},
        shared_input_queue=asyncio.Queue(),
        output_queue=asyncio.Queue(),
        active_label="hi",
        multilingual_config={},
        lid_provider=lid_provider,
        lazy_legs=True,
        fallbacks={"hi": [FallbackEntry("deepgram", "nova-3", lambda leg=leg: leg) for leg in fallbacks]},
    )


def _packet_sizes(queue):
    sizes = []
    while not queue.empty():
        packet = queue.get_nowait()
        if packet["data"]:
            sizes.append(len(packet["data"]))
    return sizes


async def _forwarded(handler_class, frames, transcriber=None, before=None, stop=True):
    queues = {"transcriber": asyncio.Queue()}
    handler = handler_class(queues, websocket=_FakeWebSocket(frames, before, stop), input_types={"audio": 0})
    handler.transcriber = transcriber
    await handler._listen()
    return _packet_sizes(queues["transcriber"])


@pytest.mark.asyncio
async def test_without_a_transcriber_chunk_ten_provider_messages_make_one_packet():
    frames = [b"\x01" * 320] * 20
    assert await _forwarded(PlivoInputHandler, frames) == [3200, 3200]


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", [True, False], ids=["stop event", "dropped socket"])
async def test_the_end_of_the_stream_forwards_the_unfinished_batch(stop):
    frames = [b"\x01" * 320] * 25
    assert await _forwarded(PlivoInputHandler, frames, stop=stop) == [3200, 3200, 1600]


@pytest.mark.asyncio
async def test_a_40_ms_chunk_forwards_40_ms_of_linear16_audio_per_packet():
    frames = [b"\x01" * 320] * 10
    assert await _forwarded(PlivoInputHandler, frames, SimpleNamespace(input_chunk_ms=40)) == [640] * 5


@pytest.mark.asyncio
async def test_a_40_ms_chunk_counts_mulaw_at_one_byte_per_sample():
    frames = [b"\x01" * 160] * 10
    assert await _forwarded(TwilioInputHandler, frames, SimpleNamespace(input_chunk_ms=40)) == [320] * 5


@pytest.mark.asyncio
async def test_a_transcriber_with_fallbacks_asks_for_its_serving_providers_chunk():
    pool = _pool(_RealtimeLeg(), _Leg())
    assert pool.input_chunk_ms == 40

    assert await pool.fail_over_active("down") is True
    assert pool.input_chunk_ms is None
    for task in pool.output_forwarder_tasks:
        task.cancel()


def test_a_pool_with_a_language_detector_keeps_the_handlers_batch():
    assert _pool(_RealtimeLeg(), lid_provider="sarvam").input_chunk_ms is None


@pytest.mark.asyncio
async def test_the_handler_returns_to_its_batch_once_a_fallback_takes_over():
    pool = _pool(_RealtimeLeg(), _Leg())
    frames = [b"\x01" * 320] * 20
    sizes = await _forwarded(PlivoInputHandler, frames, pool, before={10: lambda: pool.fail_over_active("down")})
    assert sizes == [640] * 5 + [3200]
    for task in pool.output_forwarder_tasks:
        task.cancel()


class _FakeAsteriskWebSocket:
    def __init__(self, frames, before):
        self.messages = [{"type": "websocket.receive", "bytes": f} for f in frames]
        self.messages.append({"type": "websocket.disconnect"})
        self.before = before
        self.received = 0

    async def receive(self):
        hook = self.before.get(self.received)
        if hook is not None:
            hook()
        self.received += 1
        return self.messages.pop(0)


@pytest.mark.asyncio
async def test_sip_trunk_batches_follow_the_transcriber_mid_call():
    transcriber = SimpleNamespace(input_chunk_ms=40)
    frames = [b"\xff" * 160] * 8
    queues = {"transcriber": asyncio.Queue(), "dtmf": asyncio.Queue()}
    websocket = _FakeAsteriskWebSocket(frames, before={4: lambda: setattr(transcriber, "input_chunk_ms", None)})
    handler = SipTrunkInputHandler(queues, websocket=websocket, input_types={"audio": 0})
    handler.transcriber = transcriber
    await handler._listen()
    assert _packet_sizes(queues["transcriber"]) == [320, 320, 640]


def test_freeswitch_forwards_40_ms_of_16_khz_audio_and_flushes_the_rest():
    queues = {"transcriber": asyncio.Queue(), "dtmf": asyncio.Queue()}
    handler = FreeSwitchInputHandler(queues, websocket=None, input_types={"audio": 0})
    handler.transcriber = SimpleNamespace(input_chunk_ms=40)
    for _ in range(5):
        handler.ingest_audio(b"\x01" * 640)
    handler.flush_ingest()
    assert _packet_sizes(queues["transcriber"]) == [1280, 1280, 640]
