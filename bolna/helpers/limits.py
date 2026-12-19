import math
import os
from functools import lru_cache

from bolna.helpers.logger_config import configure_logger

logger = configure_logger(__name__)

# Every refusal under a limit logs this prefix, so one search or alert covers them all.
LIMIT_EXCEEDED = "INPUT_LIMIT_EXCEEDED"


@lru_cache(maxsize=None)
def _override(name, raw):
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not 0 < value < math.inf:
        logger.error(f"Ignoring BOLNA_{name}={raw!r}: not a positive number")
        return None
    return value


def limit(name, default):
    """The limit in force: BOLNA_<name> from the environment when it holds a positive number, else the default."""
    raw = os.getenv(f"BOLNA_{name}")
    value = _override(name, raw) if raw else None
    if value is None:
        return default
    return int(value) if isinstance(default, int) else value


def log_limit_exceeded(name, allowed, measured, source=None):
    """One line per refusal, in the same shape for every limit."""
    logger.warning(f"{LIMIT_EXCEEDED} {name}: {measured} over {allowed}" + (f" ({source})" if source else ""))
