"""A customer's tool or webhook response is refused past MAX_RESPONSE_BYTES, counted after decompression."""

import pytest
from aiohttp import web

import bolna.helpers.function_calling_helpers as fch
from bolna.helpers.function_calling_helpers import trigger_api


@pytest.fixture
async def compressed_body_server():
    """HTTP server on 127.0.0.1 answering 4 KiB of text gzip-compressed to a few dozen bytes; yields its port."""

    async def handle(request):
        response = web.Response(text="a" * 4096)
        response.enable_compression()
        return response

    app = web.Application()
    app.router.add_get("/", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    yield runner.addresses[0][1]
    await runner.cleanup()


async def _call_tool(monkeypatch, port):
    monkeypatch.setattr(fch, "_ALLOWLISTED_HOSTS", frozenset({"localhost"}))
    monkeypatch.setattr(fch, "convert_to_request_log", lambda *a, **k: None)
    return await trigger_api(
        f"http://localhost:{port}/", "GET", None, None, None, {}, None, return_response_metadata=True
    )


async def test_a_tool_response_past_the_cap_reaches_the_model_as_an_error(monkeypatch, local_http_server):
    monkeypatch.setenv("BOLNA_MAX_RESPONSE_BYTES", "1")

    result = await _call_tool(monkeypatch, local_http_server[0])

    assert result["body"].startswith("ERROR CALLING API")
    assert "larger than" in result["body"]


async def test_a_tool_response_at_the_cap_comes_back_whole(monkeypatch, local_http_server):
    monkeypatch.setenv("BOLNA_MAX_RESPONSE_BYTES", "2")

    result = await _call_tool(monkeypatch, local_http_server[0])

    assert result["status_code"] == 200
    assert result["body"] == "ok"


async def test_a_compressed_tool_response_is_counted_expanded(monkeypatch, compressed_body_server):
    monkeypatch.setenv("BOLNA_MAX_RESPONSE_BYTES", "1024")

    result = await _call_tool(monkeypatch, compressed_body_server)

    assert "larger than" in result["body"]
