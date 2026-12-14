import asyncio
import importlib
import threading

import httpx
import pytest
from plivo.resources.calls import Calls


@pytest.mark.parametrize("slow_step", ["ngrok", "plivo"])
async def test_plivo_connection_callback_runs_while_a_call_is_dialing(monkeypatch, slow_step):
    monkeypatch.setenv("PLIVO_AUTH_ID", "MA" + "0" * 18)
    monkeypatch.setenv("PLIVO_AUTH_TOKEN", "test-token")
    monkeypatch.setenv("PLIVO_PHONE_NUMBER", "+15550000001")
    server = importlib.import_module("local_setup.telephony_server.plivo_api_server")
    loop = asyncio.get_running_loop()
    blocking_step_started = asyncio.Event()
    release_blocking_step = threading.Event()
    calls = []

    def wait_at(step):
        if step == slow_step:
            loop.call_soon_threadsafe(blocking_step_started.set)
            if not release_blocking_step.wait(timeout=2):
                raise TimeoutError("callback did not run while the outbound request was pending")

    def discover_tunnels():
        wait_at("ngrok")
        return "https://carrier.example", "wss://bolna.example"

    def dial(_calls, **call):
        wait_at("plivo")
        calls.append(call)

    monkeypatch.setattr(server, "populate_ngrok_tunnels", discover_tunnels)
    monkeypatch.setattr(Calls, "create", dial)
    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        dialing = asyncio.create_task(
            client.post("/call", json={"agent_id": "agent", "recipient_phone_number": "+15550000002"})
        )
        try:
            await asyncio.wait_for(blocking_step_started.wait(), timeout=3)
            callback = await client.post(
                "/plivo_connect",
                params={"bolna_host": "wss://bolna.example", "agent_id": "agent"},
            )
            assert callback.status_code == 200
            assert "wss://bolna.example/chat/v1/agent" in callback.text
            assert not dialing.done()
        finally:
            release_blocking_step.set()
            response = await asyncio.wait_for(dialing, timeout=3)

    assert response.status_code == 200
    assert response.text == "done"
    assert calls == [
        {
            "from_": "+15550000001",
            "to_": "+15550000002",
            "answer_url": "https://carrier.example/plivo_connect?bolna_host=wss://bolna.example&agent_id=agent",
            "hangup_url": "https://carrier.example/plivo_hangup_callback",
            "answer_method": "POST",
        }
    ]
