import os
import threading
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from bolna.constants import LLM_VENDOR_ENDPOINTS
from bolna.helpers.function_calling_helpers import ResponseTooLarge, guarded_transport, redacted_url
from bolna.helpers.limits import MAX_CUSTOM_LLM_RESPONSE_BYTES, describe_bytes
from bolna.helpers.logger_config import configure_logger

logger = configure_logger(__name__)

_pool: dict[tuple, httpx.AsyncClient] = {}
_lock = threading.Lock()

# host -> (provider, env var holding the platform key), for every vendor in LLM_VENDOR_ENDPOINTS.
_VENDOR_HOSTS = {
    urlparse(url).hostname: (provider, key_env) for provider, (url, key_env) in LLM_VENDOR_ENDPOINTS.items()
}


# A custom LLM's base_url can put any path on a vendor's host; the rest are reported as "other".
_KNOWN_PATHS = frozenset({"/v1/chat/completions", "/v2/systemone", "/v1/models"})
_REPORTED = "bolna_vendor_reported"


@dataclass(frozen=True, slots=True)
class VendorResponse:
    """How one request to a vendor in LLM_VENDOR_ENDPOINTS ended. Each attempt the SDK retries is its own request."""

    provider: str
    path: str  # one of _KNOWN_PATHS, else "other"
    status: int | None  # None with no response: timed out, cancelled or never connected
    platform_key: bool  # sent with the key in the vendor's env var, not a customer's


_vendor_response_listener: Callable[[VendorResponse], None] | None = None


def set_vendor_response_listener(listener: Callable[[VendorResponse], None] | None) -> None:
    """Pass every vendor request on the shared clients to `listener`. It runs on the request path: it must not block."""
    global _vendor_response_listener
    _vendor_response_listener = listener


def _sent_platform_key(request: httpx.Request, key_env: str) -> bool:
    key = os.getenv(key_env)
    bearer = request.headers.get("authorization", "").removeprefix("Bearer ")
    return bool(key) and key in (request.headers.get("api-subscription-key"), bearer)


def _report(request: httpx.Request, status: int | None) -> None:
    listener = _vendor_response_listener
    vendor = _VENDOR_HOSTS.get(request.url.host)
    if listener is None or vendor is None or request.extensions.get(_REPORTED):
        return
    request.extensions[_REPORTED] = True
    provider, key_env = vendor
    path = request.url.path if request.url.path in _KNOWN_PATHS else "other"
    try:
        listener(VendorResponse(provider, path, status, _sent_platform_key(request, key_env)))
    except Exception:
        # The listener belongs to the host process; its failure must never fail the LLM request.
        logger.exception("Vendor response listener failed")


async def _report_response(response: httpx.Response) -> None:
    _report(response.request, response.status_code)


class _VendorReportingClient(httpx.AsyncClient):
    """Reports each request to an LLM vendor to the vendor response listener, answered or not."""

    def __init__(self, **kwargs):
        super().__init__(event_hooks={"response": [_report_response]}, **kwargs)

    async def send(self, request, **kwargs):
        try:
            return await super().send(request, **kwargs)
        except BaseException:
            _report(request, None)  # already reported if the response arrived and its body failed
            raise


def _bound_body(response):
    """Refuse the body once it passes the limit decompressed: httpx reads text, lines and whole bodies through aiter_bytes."""
    read = response.aiter_bytes

    async def aiter_bytes(chunk_size=None):
        max_bytes = MAX_CUSTOM_LLM_RESPONSE_BYTES.current()
        received = 0
        async for chunk in read(chunk_size):
            received += len(chunk)
            if received > max_bytes:
                MAX_CUSTOM_LLM_RESPONSE_BYTES.exceeded(received, redacted_url(response.url))
                raise ResponseTooLarge(f"the LLM server's response is larger than {describe_bytes(max_bytes)}")
            yield chunk

    response.aiter_bytes = aiter_bytes


class _BoundedResponseClient(_VendorReportingClient):
    """Client for a customer's endpoint, whose responses are held to MAX_CUSTOM_LLM_RESPONSE_BYTES."""

    async def send(self, request, *, stream=False, **kwargs):
        # Opened as a stream either way, so a body the caller wants whole is counted while it is read.
        response = await super().send(request, stream=True, **kwargs)
        _bound_body(response)
        if not stream:
            try:
                await response.aread()
            finally:
                await response.aclose()
        return response


def get_shared_http_client(base_url: str | None = None, http2: bool = True, guarded: bool = False) -> httpx.AsyncClient:
    """``guarded`` for a customer-supplied base_url: the client dials only allowed addresses and bounds each response."""
    key = (base_url, http2, guarded)
    client = _pool.get(key)
    if client is None:
        with _lock:
            client = _pool.get(key)
            if client is None:
                limits = httpx.Limits(max_connections=200, max_keepalive_connections=200, keepalive_expiry=30)
                timeout = httpx.Timeout(600.0, connect=10.0)
                if guarded:
                    transport = guarded_transport(limits=limits, http2=http2)
                    client = _BoundedResponseClient(timeout=timeout, transport=transport)
                else:
                    client = _VendorReportingClient(limits=limits, timeout=timeout, http2=http2)
                _pool[key] = client
    return client


_sync_pool: dict[tuple, httpx.Client] = {}


def get_shared_sync_http_client(base_url: str | None = None, http2: bool = True) -> httpx.Client:
    """Sync twin of get_shared_http_client, for SDK clients that reject an AsyncClient."""
    key = (base_url, http2)
    client = _sync_pool.get(key)
    if client is None:
        with _lock:
            client = _sync_pool.get(key)
            if client is None:
                limits = httpx.Limits(max_connections=200, max_keepalive_connections=200, keepalive_expiry=30)
                client = httpx.Client(limits=limits, timeout=httpx.Timeout(600.0, connect=10.0), http2=http2)
                _sync_pool[key] = client
    return client
