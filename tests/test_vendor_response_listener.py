"""Every request to an LLM vendor on the shared HTTP clients reaches the vendor response listener: each attempt the
SDK retries and each one that got no response, tagged with whether Bolna's own key sent it, and a failing listener
never fails the request."""

import httpx
import pytest
from openai import AsyncOpenAI

from bolna.llms.http_client_pool import VendorResponse, _VendorReportingClient, set_vendor_response_listener

PLATFORM_KEY = "platform-key"
COMPLETION = {
    "id": "c1",
    "object": "chat.completion",
    "created": 0,
    "model": "sarvam-105b-conversations",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
}
RATE_LIMITED = {"error": {"message": "Rate limit exceeded", "code": "rate_limit_exceeded_error"}}


@pytest.fixture
def heard(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", PLATFORM_KEY)
    responses: list[VendorResponse] = []
    set_vendor_response_listener(responses.append)
    yield responses
    set_vendor_response_listener(None)


def _client(handler) -> httpx.AsyncClient:
    """The shared pool's client, on a transport that answers locally."""
    return _VendorReportingClient(transport=httpx.MockTransport(handler))


async def test_each_retried_attempt_is_heard(heard):
    statuses = iter([429, 200])

    def handler(request):
        status = next(statuses)
        body = RATE_LIMITED if status == 429 else COMPLETION
        return httpx.Response(status, json=body, headers={"retry-after-ms": "1"})

    llm = AsyncOpenAI(base_url="https://api.sarvam.ai/v1", api_key=PLATFORM_KEY, http_client=_client(handler))
    await llm.with_options(max_retries=1).chat.completions.create(model="sarvam-105b-conversations", messages=[])

    assert heard == [
        VendorResponse("sarvam", "/v1/chat/completions", 429, True),
        VendorResponse("sarvam", "/v1/chat/completions", 200, True),
    ]


@pytest.mark.parametrize(
    "url, headers, expected",
    [
        ("https://api.sarvam.ai/v1/chat/completions", {"authorization": f"Bearer {PLATFORM_KEY}"}, True),
        ("https://api.sarvam.ai/v2/systemone", {"api-subscription-key": PLATFORM_KEY}, True),
        ("https://api.sarvam.ai/v1/chat/completions", {"authorization": "Bearer customer-key"}, False),
        ("https://llm.example.com/v1/chat/completions", {"authorization": f"Bearer {PLATFORM_KEY}"}, None),
    ],
    ids=["platform-bearer", "platform-subscription-key", "customer-key", "not-a-vendor"],
)
async def test_key_owner_is_told_apart(heard, url, headers, expected):
    async with _client(lambda request: httpx.Response(429)) as client:
        await client.post(url, headers=headers)

    assert [response.platform_key for response in heard] == ([] if expected is None else [expected])


async def test_a_request_without_a_response_is_heard_once(heard):
    def timed_out(request):
        raise httpx.ReadTimeout("no answer", request=request)

    async with _client(timed_out) as client:
        with pytest.raises(httpx.ReadTimeout):
            await client.post("https://api.sarvam.ai/v2/systemone", headers={"api-subscription-key": PLATFORM_KEY})

    assert heard == [VendorResponse("sarvam", "/v2/systemone", None, True)]


async def test_a_path_bolna_does_not_call_is_heard_as_other(heard):
    async with _client(lambda request: httpx.Response(404)) as client:
        await client.post("https://api.sarvam.ai/anything/a-customer/chose")

    assert heard == [VendorResponse("sarvam", "other", 404, False)]


async def test_a_failing_listener_does_not_fail_the_request(heard):
    def broken(response):
        raise RuntimeError("listener down")

    set_vendor_response_listener(broken)
    async with _client(lambda request: httpx.Response(200, json=COMPLETION)) as client:
        response = await client.post("https://api.sarvam.ai/v1/chat/completions")

    assert response.status_code == 200
