"""Which ElevenLabs API host a call dials."""

import os
import re

from bolna.helpers.logger_config import configure_logger

logger = configure_logger(__name__)

DEFAULT_ELEVENLABS_API_HOST = "api.elevenlabs.io"
# The global host or a data-residency one such as api.in.residency.elevenlabs.io, with nothing before or after it.
ELEVENLABS_API_HOST_PATTERN = re.compile(r"api(?:\.[a-z]+\.residency)?\.elevenlabs\.io")


def elevenlabs_api_host(call_host, call_key):
    """The call's own host when it comes with the call's own key and is an ElevenLabs API host, else the configured one."""
    configured = os.getenv("ELEVENLABS_API_HOST", DEFAULT_ELEVENLABS_API_HOST)
    # The deployment's key stays on the configured host.
    if not call_host or call_key is None:
        return configured
    if not isinstance(call_host, str) or not ELEVENLABS_API_HOST_PATTERN.fullmatch(call_host):
        logger.warning(f"Ignoring per-call ElevenLabs host {call_host!r:.120}: not an ElevenLabs API host")
        return configured
    return call_host
