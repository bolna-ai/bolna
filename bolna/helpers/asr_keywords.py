"""Parsing for the agent's comma-separated `keywords` field, shared by every transcriber."""

from typing import List, Optional, Tuple


def keyword_entries(keywords: Optional[str]) -> List[str]:
    """Entries as written, weights included, for engines that take the agent's own syntax."""
    return [entry.strip() for entry in (keywords or "").split(",") if entry.strip()]


def keyword_terms(keywords: Optional[str]) -> List[str]:
    """Entries with any `:weight` suffix dropped, for engines that take a bare term list."""
    return [term for term, _ in keyword_weights(keywords)]


def keyword_weights(keywords: Optional[str]) -> List[Tuple[str, Optional[float]]]:
    """Entries as (term, weight), the weight None when the entry has none, for engines with a boost of their own."""
    pairs = (_split_weight(entry) for entry in keyword_entries(keywords))
    return [(term, weight) for term, weight in pairs if term]


def _split_weight(entry: str) -> Tuple[str, Optional[float]]:
    """`bolna:2` becomes (`bolna`, 2.0). A colon that is not a weight belongs to the term, as in `3:30 pm`."""
    term, separator, weight = entry.rpartition(":")
    if not separator:
        return entry, None
    try:
        return term.strip(), float(weight)
    except ValueError:
        return entry, None
