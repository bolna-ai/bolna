"""Access checks shared by the local example's servers: the API key, stream tokens and the public request URL."""

import hashlib
import hmac
import os
import time
from typing import Optional
from urllib.parse import quote

from dotenv import load_dotenv
from fastapi import Header, HTTPException, Request

load_dotenv()

STREAM_TOKEN_TTL_SECONDS = 60

API_KEY = os.getenv("LOCAL_SETUP_API_KEY", "")
if not API_KEY:
    raise RuntimeError("Set LOCAL_SETUP_API_KEY in local_setup/.env: every request to the example must carry it")


def is_api_key(value: Optional[str]) -> bool:
    """Whether a presented value is the example's API key."""
    return bool(value) and hmac.compare_digest(value.encode(), API_KEY.encode())


def require_api_key(authorization: Optional[str] = Header(None)):
    """Rejects an HTTP request that does not carry the API key as a bearer token."""
    scheme, _, credentials = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not is_api_key(credentials):
        raise HTTPException(status_code=401, detail="Missing or wrong API key")


def _stream_signature(agent_id: str, expires: int) -> str:
    return hmac.new(API_KEY.encode(), f"{agent_id}.{expires}".encode(), hashlib.sha256).hexdigest()


def stream_token(agent_id: str) -> str:
    """A short-lived token that lets a telephony provider open the agent's audio stream."""
    expires = int(time.time()) + STREAM_TOKEN_TTL_SECONDS
    return f"{expires}.{_stream_signature(agent_id, expires)}"


def stream_url(bolna_host: str, agent_id: str) -> str:
    """The URL of the agent's audio stream, with a fresh stream token, for a telephony provider to open."""
    return f"{bolna_host}/chat/v1/{quote(agent_id, safe='')}/{stream_token(agent_id)}"


def is_stream_token(agent_id: str, token: str) -> bool:
    """Whether a token was handed out for this agent and has not expired."""
    expires, _, signature = token.partition(".")
    if not expires.isdigit() or int(expires) < time.time():
        return False
    return hmac.compare_digest(signature, _stream_signature(agent_id, int(expires)))


def public_base_url(request: Request) -> str:
    """The scheme and host the caller used, as a provider signed them, also behind a tunnel or proxy."""
    scheme = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    return f"{scheme}://{request.headers.get('host', request.url.netloc)}"
