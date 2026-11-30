import asyncio
import importlib
import threading

import httpx
import pytest
from requests import Session
from twilio.rest.api.v2010.account.call import CallList


@pytest.mark.parametrize("slow_step", ["ngrok", "twilio"])
async def test_twilio_callback_runs_while_outbound_call_is_pending(monkeypatch, slow_step):
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC" + "0" * 32)
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "test-token")
    monkeypatch.setenv("TWILIO_PHONE_NUMBER", "+15550000001")
    server = importlib.import_module("local_setup.telephony_server.twilio_api_server")
    loop = asyncio.get_running_loop()
    step_started = asyncio.Event()
    release_step = threading.Event()
    calls = []
    closed_sessions = []
    close_session = Session.close

    def wait_at(step):
        if step == slow_step:
            loop.call_soon_threadsafe(step_started.set)
            if not release_step.wait(timeout=2):
                raise TimeoutError("Twilio callback did not run during outbound setup")

    def discover_tunnels():
        wait_at("ngrok")
        return "https://carrier.example", "wss://bolna.example"

    def dial(_calls, **fields):
        wait_at("twilio")
        calls.append(fields)

    def close_outbound_session(session):
        closed_sessions.append(session)
        close_session(session)

    monkeypatch.setattr(server, "populate_ngrok_tunnels", discover_tunnels)
    monkeypatch.setattr(CallList, "create", dial)
    monkeypatch.setattr(Session, "close", close_outbound_session)
    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        outbound = asyncio.create_task(
            client.post("/call", json={"agent_id": "agent", "recipient_phone_number": "+15550000002"})
        )
        try:
            await asyncio.wait_for(step_started.wait(), timeout=3)
            callback = await client.post(
                "/twilio_connect",
                params={"bolna_host": "wss://bolna.example", "agent_id": "agent"},
            )
            assert callback.status_code == 200
            assert "wss://bolna.example/chat/v1/agent" in callback.text
            assert not outbound.done()
        finally:
            release_step.set()
            response = await asyncio.wait_for(outbound, timeout=3)

    assert response.status_code == 200
    assert response.text == "done"
    assert len(closed_sessions) == 1
    assert calls == [
        {
            "from_": "+15550000001",
            "to": "+15550000002",
            "url": "https://carrier.example/twilio_connect?bolna_host=wss://bolna.example&agent_id=agent",
            "method": "POST",
            "record": True,
        }
    ]
