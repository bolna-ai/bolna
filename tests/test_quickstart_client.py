"""The local quickstart client connects using the project's pinned WebSocket API."""

import asyncio
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import websockets


@pytest.mark.parametrize("api_key", [None, "test-key"])
async def test_quickstart_client_connects_with_optional_authorization(monkeypatch, api_key):
    # Audio drivers are optional for the quickstart and don't belong in the CI environment.
    monkeypatch.setitem(sys.modules, "pyaudio", SimpleNamespace(paInt16=8, PyAudio=lambda: object()))
    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace())
    monkeypatch.setattr("dotenv.load_dotenv", lambda: None)
    monkeypatch.setenv("ASSISTANT_ID", "test-assistant")
    monkeypatch.setenv("LOCAL_SETUP_API_KEY", "local-test-key")

    path = Path(__file__).resolve().parents[1] / "local_setup" / "quickstart_client.py"
    spec = importlib.util.spec_from_file_location("quickstart_client", path)
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)

    if api_key is None:
        monkeypatch.delenv("BOLNA_API_KEY", raising=False)
    else:
        monkeypatch.setenv("BOLNA_API_KEY", api_key)

    # Exercise the actual main() and WebSocket handshake without microphone/speaker devices.
    for name in ("microphone", "emitter", "receiver", "play_audio"):
        monkeypatch.setattr(client, name, AsyncMock())

    received = []

    async def handler(ws):
        received.append((ws.request.path, ws.request.headers.get("Authorization")))
        await ws.wait_closed()

    async with websockets.serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(client, "uri", client.uri.replace("localhost:5001", f"127.0.0.1:{port}"))
        await asyncio.wait_for(client.main(), timeout=5)

    assert received == [("/chat/v1/test-assistant?api_key=local-test-key", f"Bearer {api_key}" if api_key else None)]
    client.emitter.assert_awaited_once()
    client.receiver.assert_awaited_once()
