"""HTTP-only TTS on a live call reuses one connection for every reply chunk.

Gemini TTS and Rime's arcana model render each chunk with its own request. A new
aiohttp session per request means a new TCP+TLS handshake before every chunk's audio.
"""

import base64
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web

from bolna.synthesizer.gemini_synthesizer import GeminiSynthesizer
from bolna.synthesizer.rime_synthesizer import RimeSynthesizer

_PCM = b"\x10\x00" * 2400


async def _server(aiohttp_handler):
    """A local endpoint that records the client port of every request."""
    ports = []

    async def handler(request):
        ports.append(request.transport.get_extra_info("peername")[1])
        return await aiohttp_handler(request)

    app = web.Application()
    app.router.add_post("/{tail:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}", ports


async def _gemini_reply(request):
    data = base64.b64encode(_PCM).decode()
    return web.json_response(
        {"candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "audio/L16;rate=24000", "data": data}}]}}]}
    )


async def _rime_reply(request):
    return web.Response(body=b"RIFF" + _PCM)


async def _gemini(monkeypatch):
    runner, url, ports = await _server(_gemini_reply)
    monkeypatch.setattr(
        "bolna.synthesizer.gemini_synthesizer.get_gcp_credentials", AsyncMock(return_value=("tok", "p"))
    )
    synth = GeminiSynthesizer(
        voice="Puck", voice_id="Puck", project="p", caching=False, task_manager_instance=MagicMock()
    )
    synth._endpoint = lambda project: f"{url}/generate"
    return synth, runner, ports


async def _rime(monkeypatch):
    runner, url, ports = await _server(_rime_reply)
    synth = RimeSynthesizer(
        voice="Astra", voice_id="astra", model="arcana", synthesizer_key="k", task_manager_instance=MagicMock()
    )
    synth.api_url = f"{url}/v1/rime-tts"
    return synth, runner, ports


SYNTHS = [pytest.param(_gemini, id="gemini"), pytest.param(_rime, id="rime-arcana")]


@pytest.mark.parametrize("make", SYNTHS)
async def test_reply_chunks_on_a_call_share_one_connection(make, monkeypatch):
    synth, runner, ports = await make(monkeypatch)
    try:
        for chunk in ("Hello there.", "How can I help?", "Anything else?"):
            assert await synth._generate_http(chunk)
        assert len(ports) == 3
        assert len(set(ports)) == 1, "every chunk opened its own connection"
    finally:
        await synth.cleanup()
        await runner.cleanup()


@pytest.mark.parametrize("make", SYNTHS)
async def test_cleanup_closes_the_call_session(make, monkeypatch):
    synth, runner, _ = await make(monkeypatch)
    try:
        await synth._generate_http("Hello there.")
        session = synth._session
        assert session is not None and not session.closed
        await synth.cleanup()
        assert session.closed
        assert synth._session is None
    finally:
        await runner.cleanup()


@pytest.mark.parametrize("make", SYNTHS)
async def test_one_shot_synthesize_leaves_no_session_open(make, monkeypatch):
    """Clip renders may run on a synthesizer that is never cleaned up, so they must not keep a session."""
    synth, runner, ports = await make(monkeypatch)
    try:
        assert await synth.synthesize("Please hold.")
        assert len(ports) == 1
        assert synth._session is None
    finally:
        await runner.cleanup()
