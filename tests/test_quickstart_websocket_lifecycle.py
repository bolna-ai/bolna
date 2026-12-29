"""The quickstart server only retains currently running WebSocket sessions."""

from importlib import import_module
from unittest.mock import AsyncMock

import pytest
from starlette.websockets import WebSocketDisconnect


@pytest.mark.parametrize(
    "run_error",
    [None, RuntimeError("provider failed"), WebSocketDisconnect(code=1000)],
    ids=["completed", "provider-error", "client-disconnect"],
)
async def test_quickstart_websocket_releases_finished_sessions(monkeypatch, run_error):
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379")
    server = import_module("local_setup.quickstart_server")
    monkeypatch.setattr(server, "active_websockets", [])
    monkeypatch.setattr(server.redis_client, "get", AsyncMock(return_value='{"agent_name": "test"}'))
    tracked_during_run = []

    class AssistantManager:
        def __init__(self, agent_config, websocket, agent_id):
            self.websocket = websocket

        async def run(self, local=False):
            tracked_during_run.append(server.active_websockets == [self.websocket])
            if run_error is not None:
                raise run_error
            yield 0, {"status": "finished"}

    monkeypatch.setattr(server, "AssistantManager", AssistantManager)
    receive = AsyncMock(return_value={"type": "websocket.connect"})
    send = AsyncMock()
    scope = {
        "type": "websocket",
        "path": "/chat/v1/agent-id",
        "headers": [],
        "query_string": b"",
    }

    await server.app(scope, receive, send)

    assert tracked_during_run == [True]
    assert send.await_args.args[0]["type"] == "websocket.accept"
    assert server.active_websockets == []
