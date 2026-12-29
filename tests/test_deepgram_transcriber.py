"""Tests for Deepgram handshake errors and prerecorded HTTP transcription."""

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer as LocalTestServer
from websockets.datastructures import Headers
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response

from bolna.transcriber import deepgram_transcriber
from bolna.transcriber.deepgram_transcriber import DeepgramTranscriber

KEYTERM_LIMIT = "Bad Request: Keyterm limit exceeded. The maximum number of tokens across all keyterms is 500."


def _make():
    return DeepgramTranscriber(telephony_provider="plivo", model="nova-3", language="hi", stream=True)


def _reject_with(monkeypatch, headers=None, body=b""):
    async def fake_connect(*args, **kwargs):
        raise InvalidStatus(Response(400, "Bad Request", Headers(headers or {}), body))

    monkeypatch.setattr(deepgram_transcriber.websockets, "connect", fake_connect)


async def test_rejection_message_includes_dg_error(monkeypatch):
    _reject_with(monkeypatch, headers={"dg-error": KEYTERM_LIMIT}, body=b'{"err_msg": "ignored"}')
    with pytest.raises(ConnectionError) as exc:
        await _make().deepgram_connect()
    assert str(exc.value) == (
        f"Invalid handshake during Deepgram websocket connection: "
        f"server rejected WebSocket connection: HTTP 400 ({KEYTERM_LIMIT})"
    )


async def test_rejection_message_falls_back_to_body(monkeypatch):
    _reject_with(monkeypatch, body=b'{"err_code":"Bad Request","err_msg":"bad"}\n')
    with pytest.raises(ConnectionError) as exc:
        await _make().deepgram_connect()
    assert str(exc.value).endswith('HTTP 400 ({"err_code":"Bad Request","err_msg":"bad"})')


async def test_rejection_message_without_reason_is_unchanged(monkeypatch):
    _reject_with(monkeypatch)
    with pytest.raises(ConnectionError) as exc:
        await _make().deepgram_connect()
    assert str(exc.value) == (
        "Invalid handshake during Deepgram websocket connection: server rejected WebSocket connection: HTTP 400"
    )


def test_prerecorded_transcriber_can_be_constructed_without_event_loop():
    transcriber = DeepgramTranscriber(telephony_provider="playground", stream=False)
    assert transcriber.session is None


async def test_prerecorded_transcription_reuses_connection_until_cleanup():
    transports = []

    async def listen(request):
        audio = (await request.read()).decode()
        transports.append(request.transport)
        return web.json_response(
            {
                "results": {"channels": [{"alternatives": [{"transcript": audio}]}]},
                "metadata": {"duration": 1.0},
            }
        )

    app = web.Application()
    app.router.add_post("/v1/listen", listen)
    transcriber = DeepgramTranscriber(telephony_provider="playground", stream=False, transcriber_key="test-key")
    transcriber.meta_info = {}
    try:
        async with LocalTestServer(app) as server:
            transcriber.api_url = str(server.make_url("/v1/listen"))
            first = await transcriber._get_http_transcription(b"first")
            session = transcriber.session
            second = await transcriber._get_http_transcription(b"second")

            assert first["data"] == "first"
            assert second["data"] == "second"
            assert transcriber.session is session
            assert not session.closed
            assert transports[0] is transports[1]
    finally:
        await transcriber.cleanup()

    assert session.closed
