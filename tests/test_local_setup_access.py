import asyncio
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from urllib.parse import quote, urlencode
from xml.etree import ElementTree

import httpx
import pytest
from plivo.utils.signature_v3 import construct_post_url, get_signature_v3
from twilio.request_validator import RequestValidator

LOCAL_SETUP = Path(__file__).resolve().parent.parent / "local_setup"
API_KEY = "test-api-key"
AUTH_TOKEN = "test-auth-token"
PUBLIC_HOST = "example.ngrok-free.app"
TUNNEL_HEADERS = {"host": PUBLIC_HOST, "x-forwarded-proto": "https"}
BOLNA_HOST = "wss://bolna.ngrok-free.app"
AGENT_ID = "00000000-0000-0000-0000-000000000001"
OTHER_AGENT_ID = "00000000-0000-0000-0000-000000000002"
RESERVED_CHARACTERS_AGENT_ID = "agent/1?a=<b>&c"
CALLBACK_PARAMS = {"CallSid": "CA00000000000000000000000000000001", "From": "+15550000001", "CallerZip": ""}
LOCAL_MODULES = ("local_auth", "twilio_api_server", "plivo_api_server", "quickstart_server")


@pytest.fixture
def local_setup(monkeypatch):
    """The example's server modules, imported fresh against test credentials."""
    for name, value in {
        "LOCAL_SETUP_API_KEY": API_KEY,
        "TWILIO_ACCOUNT_SID": "AC00000000000000000000000000000001",
        "TWILIO_AUTH_TOKEN": AUTH_TOKEN,
        "PLIVO_AUTH_ID": "MA000000000000000001",
        "PLIVO_AUTH_TOKEN": AUTH_TOKEN,
        "REDIS_URL": "redis://localhost:6379",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.syspath_prepend(str(LOCAL_SETUP))
    monkeypatch.syspath_prepend(str(LOCAL_SETUP / "telephony_server"))
    for name in LOCAL_MODULES:
        sys.modules.pop(name, None)
    yield {name: importlib.import_module(name) for name in LOCAL_MODULES}
    for name in LOCAL_MODULES:
        sys.modules.pop(name, None)


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver")


async def _websocket_answer(app, path_and_query):
    """The first message an app sends back to a websocket connect: websocket.accept or websocket.close."""
    path, _, query = path_and_query.partition("?")
    scope = {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "scheme": "ws",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": query.encode(),
        "headers": [(b"host", b"testserver")],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
        "subprotocols": [],
    }
    inbound = asyncio.Queue()
    inbound.put_nowait({"type": "websocket.connect"})
    sent = []

    async def send(message):
        sent.append(message)

    await asyncio.wait_for(app(scope, inbound.get, send), timeout=5)
    return sent[0]["type"]


def test_a_stream_token_opens_only_its_own_agent_until_it_expires(local_setup, monkeypatch):
    auth = local_setup["local_auth"]
    token = auth.stream_token(AGENT_ID)

    assert auth.is_stream_token(AGENT_ID, token)
    assert not auth.is_stream_token(OTHER_AGENT_ID, token)
    assert not auth.is_stream_token(AGENT_ID, token[:-1] + ("0" if token[-1] != "0" else "1"))
    assert not auth.is_stream_token(AGENT_ID, "not-a-token")

    later = auth.time.time() + auth.STREAM_TOKEN_TTL_SECONDS + 1
    monkeypatch.setattr(auth, "time", SimpleNamespace(time=lambda: later))
    assert not auth.is_stream_token(AGENT_ID, token)


@pytest.mark.parametrize("server", ["twilio_api_server", "plivo_api_server"])
@pytest.mark.parametrize("authorization", [None, "Bearer wrong-key", API_KEY])
async def test_placing_a_call_is_refused_without_the_api_key_as_a_bearer_token(local_setup, server, authorization):
    headers = {"authorization": authorization} if authorization else {}
    async with _client(local_setup[server].app) as client:
        response = await client.post(
            "/call", json={"agent_id": AGENT_ID, "recipient_phone_number": "+15550000002"}, headers=headers
        )

    assert response.status_code == 401


@pytest.mark.parametrize(
    "server, provider_client, url_argument",
    [("twilio_api_server", "twilio_client", "url"), ("plivo_api_server", "plivo_client", "answer_url")],
)
async def test_a_call_placed_with_the_key_points_the_provider_at_the_url_its_connect_route_checks(
    local_setup, monkeypatch, server, provider_client, url_argument
):
    module = local_setup[server]
    telephony_host = f"https://{PUBLIC_HOST}"
    monkeypatch.setattr(module, "populate_ngrok_tunnels", lambda: (telephony_host, BOLNA_HOST))
    calls = MagicMock()
    monkeypatch.setattr(module, provider_client, MagicMock(calls=calls))

    async with _client(module.app) as client:
        response = await client.post(
            "/call",
            json={"agent_id": AGENT_ID, "recipient_phone_number": "+15550000002"},
            headers={"authorization": f"Bearer {API_KEY}"},
        )

    assert response.status_code == 200
    assert calls.create.call_args.kwargs[url_argument] == module.connect_url(telephony_host, BOLNA_HOST, AGENT_ID)


async def test_twilio_connect_answers_only_a_request_twilio_signed_for_the_tunnel_url(local_setup):
    module = local_setup["twilio_api_server"]
    path = f"/twilio_connect?{urlencode({'bolna_host': BOLNA_HOST, 'agent_id': AGENT_ID})}"
    signature = RequestValidator(AUTH_TOKEN).compute_signature(f"https://{PUBLIC_HOST}{path}", CALLBACK_PARAMS)
    headers = {**TUNNEL_HEADERS, "X-Twilio-Signature": signature}

    async with _client(module.app) as client:
        signed = await client.post(path, data=CALLBACK_PARAMS, headers=headers)
        altered = await client.post(path, data={**CALLBACK_PARAMS, "From": "+15550000003"}, headers=headers)
        unsigned = await client.post(path, data=CALLBACK_PARAMS, headers=TUNNEL_HEADERS)

    assert signed.status_code == 200
    assert f"{BOLNA_HOST}/chat/v1/{AGENT_ID}/" in signed.text
    assert (altered.status_code, unsigned.status_code) == (403, 403)


async def test_plivo_connect_answers_only_a_request_plivo_signed_for_the_tunnel_url(local_setup):
    module = local_setup["plivo_api_server"]
    path = f"/plivo_connect?{urlencode({'bolna_host': BOLNA_HOST, 'agent_id': AGENT_ID})}"
    nonce = "12345678901234567890"
    signed_url = construct_post_url(f"https://{PUBLIC_HOST}{path}", dict(CALLBACK_PARAMS)).decode()
    signature = get_signature_v3(AUTH_TOKEN.encode(), signed_url, nonce.encode()).decode()
    headers = {**TUNNEL_HEADERS, "X-Plivo-Signature-V3": signature, "X-Plivo-Signature-V3-Nonce": nonce}

    async with _client(module.app) as client:
        signed = await client.post(path, data=CALLBACK_PARAMS, headers=headers)
        altered = await client.post(path, data={**CALLBACK_PARAMS, "From": "+15550000003"}, headers=headers)
        unsigned = await client.post(path, data=CALLBACK_PARAMS, headers=TUNNEL_HEADERS)

    assert signed.status_code == 200
    assert f"{BOLNA_HOST}/chat/v1/{AGENT_ID}/" in signed.text
    assert (altered.status_code, unsigned.status_code) == (403, 403)


async def test_twilio_connect_keeps_the_agent_id_one_segment_of_the_stream_url(local_setup):
    module, auth = local_setup["twilio_api_server"], local_setup["local_auth"]
    path = f"/twilio_connect?{urlencode({'bolna_host': BOLNA_HOST, 'agent_id': RESERVED_CHARACTERS_AGENT_ID})}"
    signature = RequestValidator(AUTH_TOKEN).compute_signature(f"https://{PUBLIC_HOST}{path}", CALLBACK_PARAMS)

    async with _client(module.app) as client:
        response = await client.post(
            path, data=CALLBACK_PARAMS, headers={**TUNNEL_HEADERS, "X-Twilio-Signature": signature}
        )

    stream_url = ElementTree.fromstring(response.content).find("Connect/Stream").get("url")
    agent_path, _, token = stream_url.rpartition("/")
    assert agent_path == f"{BOLNA_HOST}/chat/v1/{quote(RESERVED_CHARACTERS_AGENT_ID, safe='')}"
    assert auth.is_stream_token(RESERVED_CHARACTERS_AGENT_ID, token)


async def test_plivo_connect_keeps_the_agent_id_one_segment_of_the_stream_url(local_setup):
    module, auth = local_setup["plivo_api_server"], local_setup["local_auth"]
    path = f"/plivo_connect?{urlencode({'bolna_host': BOLNA_HOST, 'agent_id': RESERVED_CHARACTERS_AGENT_ID})}"
    nonce = "12345678901234567890"
    signed_url = construct_post_url(f"https://{PUBLIC_HOST}{path}", dict(CALLBACK_PARAMS)).decode()
    signature = get_signature_v3(AUTH_TOKEN.encode(), signed_url, nonce.encode()).decode()
    headers = {**TUNNEL_HEADERS, "X-Plivo-Signature-V3": signature, "X-Plivo-Signature-V3-Nonce": nonce}

    async with _client(module.app) as client:
        response = await client.post(path, data=CALLBACK_PARAMS, headers=headers)

    [stream] = ElementTree.fromstring(response.text)
    agent_path, _, token = stream.text.rpartition("/")
    assert stream.tag == "Stream"
    assert agent_path == f"{BOLNA_HOST}/chat/v1/{quote(RESERVED_CHARACTERS_AGENT_ID, safe='')}"
    assert auth.is_stream_token(RESERVED_CHARACTERS_AGENT_ID, token)


async def test_the_agent_routes_need_the_api_key(local_setup):
    async with _client(local_setup["quickstart_server"].app) as client:
        missing = await client.get("/all")
        wrong = await client.get("/all", headers={"authorization": "Bearer wrong-key"})
        delete = await client.delete(f"/agent/{AGENT_ID}")

    assert (missing.status_code, wrong.status_code, delete.status_code) == (401, 401, 401)


async def test_an_agent_id_that_is_not_a_uuid_is_refused(local_setup):
    module = local_setup["quickstart_server"]
    async with _client(module.app) as client:
        read = await client.get("/agent/not-an-agent", headers={"authorization": f"Bearer {API_KEY}"})
        delete = await client.delete("/agent/not-an-agent", headers={"authorization": f"Bearer {API_KEY}"})

    assert (read.status_code, delete.status_code) == (422, 422)
    assert await _websocket_answer(module.app, f"/chat/v1/not-an-agent?api_key={API_KEY}") == "websocket.close"


async def test_the_chat_websocket_opens_only_with_the_api_key_or_the_agents_stream_token(local_setup, monkeypatch):
    module, auth = local_setup["quickstart_server"], local_setup["local_auth"]

    async def run_agent(agent_id, websocket):
        await websocket.accept()
        await websocket.close()

    monkeypatch.setattr(module, "run_agent", run_agent)

    for refused in (
        f"/chat/v1/{AGENT_ID}",
        f"/chat/v1/{AGENT_ID}?api_key=wrong-key",
        f"/chat/v1/{AGENT_ID}/{auth.stream_token(OTHER_AGENT_ID)}",
    ):
        assert await _websocket_answer(module.app, refused) == "websocket.close", refused
    for opened in (f"/chat/v1/{AGENT_ID}?api_key={API_KEY}", f"/chat/v1/{AGENT_ID}/{auth.stream_token(AGENT_ID)}"):
        assert await _websocket_answer(module.app, opened) == "websocket.accept", opened
