"""Every input limit: how much another party may send in one go, and how long a call waits on it."""

import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache

from bolna.helpers.logger_config import configure_logger

logger = configure_logger(__name__)

# Every refusal under a limit logs this prefix, so one search or alert covers them all.
LIMIT_EXCEEDED = "INPUT_LIMIT_EXCEEDED"

MIB = 1024 * 1024
# A width or precision of four digits pads one value past any prompt's or request's need, and formatting allocates it
# up front.
OVERSIZED_FORMAT_NUMBER = re.compile(r"\d{4,}")
# A web caller's audio is 16 kHz 16-bit mono: this many bytes a second when it arrives in real time.
WEB_CALL_AUDIO_BYTES_PER_SECOND = 32_000


# An override counts only when it is a positive number; a limit counted in bytes or characters takes whole numbers.
@lru_cache(maxsize=None)
def _override(name, raw, whole):
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not 0 < value < math.inf:
        logger.error(f"Ignoring BOLNA_{name}={raw!r}: not a positive number")
        return None
    if whole:
        if not value.is_integer():
            logger.error(f"Ignoring BOLNA_{name}={raw!r}: not a whole number")
            return None
        return int(value)
    return value


@dataclass(frozen=True)
class Limit:
    """A named input limit: its default, unless BOLNA_<name> in the environment overrides it."""

    name: str
    default: int | float

    def current(self):
        """The limit in force, read each time it is checked."""
        raw = os.getenv(f"BOLNA_{self.name}")
        value = _override(self.name, raw, isinstance(self.default, int)) if raw else None
        return self.default if value is None else value

    def exceeded(self, measured, source=None):
        """Log one refusal under this limit, in the same shape for every limit."""
        logger.warning(
            f"{LIMIT_EXCEEDED} {self.name}={self.current()}: {measured}" + (f" ({source})" if source else "")
        )


def describe_bytes(size):
    """A byte limit as people write it: whole mebibytes as MiB, anything else in bytes."""
    return f"{size // MIB} MiB" if size % MIB == 0 else f"{size:,} bytes"


# A customer's tool, pre-call or transfer endpoint decides how big its response is. Counted decompressed.
MAX_RESPONSE_BYTES = Limit("MAX_RESPONSE_BYTES", 2 * MIB)
# A customer's LLM server decides how much it answers one request with. Counted decompressed.
MAX_CUSTOM_LLM_RESPONSE_BYTES = Limit("MAX_CUSTOM_LLM_RESPONSE_BYTES", 32 * MIB)
# A customer's speech server decides how much audio a request gets back and how slowly it arrives. Five minutes of
# 48 kHz 16-bit mono, more bytes than any format the pipeline asks for spends on that long a clip. A compressed clip
# is counted again once decoded.
CUSTOM_TTS_MAX_AUDIO_BYTES = Limit("CUSTOM_TTS_MAX_AUDIO_BYTES", 300 * 48_000 * 2)
CUSTOM_TTS_DEADLINE_SECONDS = Limit("CUSTOM_TTS_DEADLINE_SECONDS", 300.0)
# A web caller's client decides how much audio it sends and how fast. A frame past the frame cap, or audio arriving
# faster than the rate once the burst allowance is spent, is dropped before the recording and the transcriber.
MAX_INPUT_AUDIO_FRAME_BYTES = Limit("MAX_INPUT_AUDIO_FRAME_BYTES", 5 * WEB_CALL_AUDIO_BYTES_PER_SECOND)
MAX_INPUT_AUDIO_BYTES_PER_SECOND = Limit("MAX_INPUT_AUDIO_BYTES_PER_SECOND", 4 * WEB_CALL_AUDIO_BYTES_PER_SECOND)
INPUT_AUDIO_BURST_BYTES = Limit("INPUT_AUDIO_BURST_BYTES", 10 * WEB_CALL_AUDIO_BYTES_PER_SECOND)
# A chat client decides how long a typed message is. One past this never reaches the model.
MAX_CHAT_MESSAGE_CHARS = Limit("MAX_CHAT_MESSAGE_CHARS", 256_000)
# How long a transfer request waits on a customer's URL; the caller is on the line for all of it.
CUSTOMER_TRANSFER_WEBHOOK_TIMEOUT_S = Limit("CUSTOMER_TRANSFER_WEBHOOK_TIMEOUT_S", 20.0)
