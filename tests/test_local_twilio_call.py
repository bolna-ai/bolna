"""The local Twilio API reports whether Twilio accepted the call request."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from twilio.base.exceptions import TwilioRestException


@pytest.fixture
def twilio_api_server(monkeypatch):
    monkeypatch.setenv("TWILIO_ACCOUNT_SID", "test-account")
    monkeypatch.setenv("TWILIO_AUTH_TOKEN", "test-token")
    return import_module("local_setup.telephony_server.twilio_api_server")


@pytest.fixture
def create_twilio_call(monkeypatch, twilio_api_server):
    create = Mock()
    monkeypatch.setattr(twilio_api_server, "twilio_client", SimpleNamespace(calls=SimpleNamespace(create=create)))
    monkeypatch.setattr(twilio_api_server, "twilio_phone_number", "+12025550100")
    monkeypatch.setattr(
        twilio_api_server,
        "populate_ngrok_tunnels",
        lambda: ("https://twilio.example.invalid", "wss://bolna.example.invalid"),
    )
    return create


async def _post_call(twilio_api_server):
    transport = httpx.ASGITransport(app=twilio_api_server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post("/call", json={"agent_id": "test-agent", "recipient_phone_number": "+12025550101"})


async def test_local_twilio_call_reports_provider_rejection(twilio_api_server, create_twilio_call):
    create_twilio_call.side_effect = TwilioRestException(
        status=400, uri="/Calls.json", msg="Twilio rejected the destination", code=21211
    )

    response = await _post_call(twilio_api_server)

    create_twilio_call.assert_called_once()
    assert response.status_code == 502
    assert response.json() == {"detail": "Twilio could not start the call"}


async def test_local_twilio_call_keeps_successful_response(twilio_api_server, create_twilio_call):
    response = await _post_call(twilio_api_server)

    create_twilio_call.assert_called_once()
    assert create_twilio_call.call_args.kwargs["to"] == "+12025550101"
    assert response.status_code == 200
    assert response.text == "done"
