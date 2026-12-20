import math
import os
from functools import lru_cache

from bolna.helpers.logger_config import configure_logger

logger = configure_logger(__name__)

# Every refusal under a limit logs this prefix, so one search or alert covers them all.
LIMIT_EXCEEDED = "INPUT_LIMIT_EXCEEDED"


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


def limit(name, default):
    """The limit in force: BOLNA_<name> when it holds a positive number of the default's kind, else the default."""
    raw = os.getenv(f"BOLNA_{name}")
    value = _override(name, raw, isinstance(default, int)) if raw else None
    return default if value is None else value


def describe_bytes(size):
    """A byte limit as people write it: whole mebibytes as MiB, anything else in bytes."""
    mib = 1024 * 1024
    return f"{size // mib} MiB" if size % mib == 0 else f"{size:,} bytes"


def log_limit_exceeded(name, allowed, measured, source=None):
    """One line per refusal, in the same shape for every limit."""
    logger.warning(f"{LIMIT_EXCEEDED} {name}: {measured} over {allowed}" + (f" ({source})" if source else ""))
