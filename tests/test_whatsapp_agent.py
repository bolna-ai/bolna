"""Tests for the post-call WhatsApp follow-up task (Meta WhatsApp Cloud API).

Covers recipient resolution order, {placeholder} interpolation from the call
summary and extracted data, text vs template payloads, phone-number masking,
and the fire-and-forget contract: API or network failures come back as the
task status and never raise into the call.
"""

import asyncio
import types
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web

import bolna.agent_types.whatsapp_agent as whatsapp_module
from bolna.agent_manager.task_manager import TaskManager
from bolna.agent_types.whatsapp_agent import WhatsAppAgent, mask_phone_number, normalize_phone_number
from bolna.models import ToolsConfig

TOKEN = "test-token"
PHONE_NUMBER_ID = "1234567890"


class _FakeMeta:
    """Records requests and answers like the Graph API."""

    def __init__(self):
        self.requests = []
        self.status = 200
        self.response = {"messages": [{"id": "wamid.test-1"}]}
        self.delay = 0

    async def handle(self, request):
        if self.delay:
            await asyncio.sleep(self.delay)
        self.requests.append({"path": request.path, "headers": dict(request.headers), "json": await request.json()})
        return web.json_response(self.response, status=self.status)


@pytest.fixture
async def meta(monkeypatch):
    fake = _FakeMeta()
    app = web.Application()
    app.router.add_post("/{tail:.*}", fake.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    monkeypatch.setattr(whatsapp_module, "GRAPH_API_BASE", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("WHATSAPP_ACCESS_TOKEN", TOKEN)
    monkeypatch.setenv("WHATSAPP_PHONE_NUMBER_ID", PHONE_NUMBER_ID)
    yield fake
    await runner.cleanup()


def _payload(**overrides):
    payload = {
        "extraction_details": {"name": "Asha"},
        "summary": "Booked a demo for Tuesday.",
        "context_data": {"recipient_data": {"to_number": "+919876543210"}},
    }
    payload.update(overrides)
    return payload


async def test_text_message_interpolates_summary_and_extracted_fields(meta):
    agent = WhatsAppAgent(message_type="text", message="Hi {name}! {summary}")
    result = await agent.execute(_payload())

    assert result["status"] == "success"
    assert result["message_id"] == "wamid.test-1"
    request = meta.requests[0]
    assert request["path"] == f"/v25.0/{PHONE_NUMBER_ID}/messages"
    assert request["headers"]["Authorization"] == f"Bearer {TOKEN}"
    assert request["json"] == {
        "messaging_product": "whatsapp",
        "recipient_type": "individual",
        "to": "919876543210",
        "type": "text",
        "text": {"preview_url": False, "body": "Hi Asha! Booked a demo for Tuesday."},
    }


async def test_recipient_resolution_order(meta):
    # Task config beats the dialled number and the env fallback.
    agent = WhatsAppAgent(message_type="text", message="hi", recipient_phone_number="+911111111111")
    await agent.execute(_payload())
    assert meta.requests[-1]["json"]["to"] == "911111111111"

    # The dialled number beats the env fallback.
    agent = WhatsAppAgent(message_type="text", message="hi")
    await agent.execute(_payload())
    assert meta.requests[-1]["json"]["to"] == "919876543210"


async def test_env_fallback_recipient(meta, monkeypatch):
    monkeypatch.setenv("WHATSAPP_RECIPIENT_PHONE_NUMBER", "+912222222222")
    agent = WhatsAppAgent(message_type="text", message="hi")
    await agent.execute(_payload(context_data={}))
    assert meta.requests[-1]["json"]["to"] == "912222222222"


def test_normalize_phone_number():
    assert normalize_phone_number("+91 98765 43210") == "919876543210"
    assert normalize_phone_number("9876543210") == "919876543210"  # bare 10 digits get the default cc
    assert normalize_phone_number("9876543210", default_country_code="1") == "19876543210"
    assert normalize_phone_number("9876543210", default_country_code="") == "9876543210"
    assert normalize_phone_number("+1 (415) 555-0132") == "14155550132"
    assert normalize_phone_number("not a number") is None
    assert normalize_phone_number(None) is None


async def test_ten_digit_recipient_gets_default_country_code(meta, monkeypatch):
    monkeypatch.setenv("WHATSAPP_DEFAULT_COUNTRY_CODE", "91")
    agent = WhatsAppAgent(message_type="text", message="hi", recipient_phone_number="98765 43210")
    await agent.execute(_payload())
    assert meta.requests[-1]["json"]["to"] == "919876543210"


async def test_template_message_with_interpolated_parameters(meta):
    agent = WhatsAppAgent(
        message_type="template",
        template_name="call_followup",
        language_code="en",
        template_parameters=["{name}", "{summary}"],
    )
    result = await agent.execute(_payload())

    assert result["status"] == "success"
    assert meta.requests[0]["json"]["template"] == {
        "name": "call_followup",
        "language": {"code": "en"},
        "components": [
            {
                "type": "body",
                "parameters": [
                    {"type": "text", "text": "Asha"},
                    {"type": "text", "text": "Booked a demo for Tuesday."},
                ],
            }
        ],
    }


async def test_unknown_placeholders_are_left_untouched(meta):
    agent = WhatsAppAgent(message_type="text", message="Hi {unknown}!")
    await agent.execute(_payload())
    assert meta.requests[0]["json"]["text"]["body"] == "Hi {unknown}!"


async def test_missing_credentials_never_raises(meta, monkeypatch):
    monkeypatch.delenv("WHATSAPP_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("WHATSAPP_PHONE_NUMBER_ID", raising=False)
    agent = WhatsAppAgent(message_type="text", message="hi")
    result = await agent.execute(_payload())
    assert result["status"] == "failed"
    assert result["error"] == "missing_credentials"
    assert meta.requests == []


async def test_missing_recipient_never_raises(meta):
    agent = WhatsAppAgent(message_type="text", message="hi")
    result = await agent.execute(_payload(context_data={}))
    assert result["status"] == "failed"
    assert result["error"] == "missing_recipient"
    assert meta.requests == []


async def test_api_error_comes_back_as_status(meta):
    meta.status = 403
    meta.response = {"error": {"message": "bad token"}}
    agent = WhatsAppAgent(message_type="text", message="hi")
    result = await agent.execute(_payload())
    assert result["status"] == "failed"
    assert result["error"] == "api_error_403"


async def test_error_user_msg_is_preferred_over_technical_message(meta):
    meta.status = 400
    meta.response = {"error": {"message": "(#131030) Invalid parameter", "error_user_msg": "Template is paused"}}
    agent = WhatsAppAgent(message_type="text", message="hi")
    result = await agent.execute(_payload())
    assert result["status"] == "failed"
    assert result["detail"] == "Template is paused"


async def test_timeout_comes_back_as_status(meta):
    meta.delay = 2
    agent = WhatsAppAgent(message_type="text", message="hi", timeout_seconds=0.2)
    result = await agent.execute(_payload())
    assert result["status"] == "failed"
    assert result["error"] == "timeout"


async def test_network_error_never_raises(monkeypatch):
    monkeypatch.setattr(whatsapp_module, "GRAPH_API_BASE", "http://127.0.0.1:1")
    monkeypatch.setenv("WHATSAPP_ACCESS_TOKEN", TOKEN)
    monkeypatch.setenv("WHATSAPP_PHONE_NUMBER_ID", PHONE_NUMBER_ID)
    agent = WhatsAppAgent(message_type="text", message="hi")
    result = await agent.execute(_payload())
    assert result["status"] == "failed"
    assert result["error"]


def test_mask_phone_number():
    assert mask_phone_number("+919876543210") == "********3210"
    assert mask_phone_number("1234") == "****"
    assert mask_phone_number(None) is None


async def test_recipient_is_masked_in_status(meta):
    agent = WhatsAppAgent(message_type="text", message="hi")
    result = await agent.execute(_payload())
    assert result["recipient"] == "********3210"
    assert "+919876543210" not in str(result)


async def test_task_manager_followup_passes_summary_extraction_and_context():
    agent = AsyncMock()
    agent.execute = AsyncMock(return_value={"status": "success", "message_id": "wamid.x"})
    me = SimpleNamespace(
        task_config={"task_type": "whatsapp"},
        input_parameters={"extraction_details": {"name": "Asha"}, "summary": "All good"},
        context_data={"recipient_data": {"to_number": "+919876543210"}},
        tools={"whatsapp_agent": agent},
        whatsapp_response=None,
    )
    bound = types.MethodType(TaskManager._process_followup_task, me)
    await bound()

    payload = agent.execute.await_args.args[0]
    assert payload == {
        "extraction_details": {"name": "Asha"},
        "summary": "All good",
        "context_data": {"recipient_data": {"to_number": "+919876543210"}},
    }
    assert me.whatsapp_response == {"status": "success", "message_id": "wamid.x"}


def test_tools_config_accepts_whatsapp_task_config():
    config = ToolsConfig(
        whatsapp={
            "message_type": "template",
            "template_name": "call_followup",
            "template_parameters": ["{name}"],
            "recipient_phone_number": "+919876543210",
        }
    )
    assert config.whatsapp.message_type == "template"
    assert config.whatsapp.language_code == "en_US"
