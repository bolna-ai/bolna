import threading
import httpx

from bolna.helpers.function_calling_helpers import ResponseTooLarge, guarded_transport, redacted_url
from bolna.helpers.limits import describe_bytes, limit, log_limit_exceeded

# A customer's LLM server decides how much it answers one request with; past this the response is refused.
MAX_CUSTOM_LLM_RESPONSE_BYTES = 32 * 1024 * 1024

_pool: dict[tuple, httpx.AsyncClient] = {}
_lock = threading.Lock()


def _bound_body(response):
    """Refuse the body once it passes the limit decompressed: httpx reads text, lines and whole bodies through aiter_bytes."""
    read = response.aiter_bytes

    async def aiter_bytes(chunk_size=None):
        max_bytes = limit("MAX_CUSTOM_LLM_RESPONSE_BYTES", MAX_CUSTOM_LLM_RESPONSE_BYTES)
        received = 0
        async for chunk in read(chunk_size):
            received += len(chunk)
            if received > max_bytes:
                log_limit_exceeded("MAX_CUSTOM_LLM_RESPONSE_BYTES", max_bytes, received, redacted_url(response.url))
                raise ResponseTooLarge(f"the LLM server's response is larger than {describe_bytes(max_bytes)}")
            yield chunk

    response.aiter_bytes = aiter_bytes


class _BoundedResponseClient(httpx.AsyncClient):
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
                    client = httpx.AsyncClient(limits=limits, timeout=timeout, http2=http2)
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
