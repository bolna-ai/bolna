"""Recognise the agent's own speech leaking back through the caller's line as a transcript."""

import os
import re
import unicodedata
from collections import deque
from itertools import product

ECHO_MATCH_THRESHOLD = 0.6
_MAX_SPOKEN_CHARS = 1500

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
# ASR and LLM disagree on these marks for the same sound.
_DEVANAGARI_VARIANTS = str.maketrans({"ँ": "ं", "़": None})
_CONTRACTIONS = [
    (re.compile(r"\bcan't\b"), "can not"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"n't\b"), " not"),
    (re.compile(r"\bi'm\b"), "i am"),
    (re.compile(r"'re\b"), " are"),
    (re.compile(r"'ll\b"), " will"),
    (re.compile(r"'ve\b"), " have"),
    (re.compile(r"'d\b"), " would"),
]
_DEVANAGARI_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n", "च": "ch", "छ": "chh", "ज": "j", "झ": "jh",
    "ञ": "n", "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n", "त": "t", "थ": "th", "द": "d",
    "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "र": "r", "ल": "l",
    "व": "v", "श": "sh", "ष": "sh", "स": "s", "ह": "h", "ं": "n",
}
_LATIN_SOUNDS = [("ch", "C"), ("ph", "f"), ("w", "v"), ("c", "k"), ("q", "k"), ("z", "j"), ("x", "ks"), ("C", "ch")]


def echo_guard_enabled() -> bool:
    return os.getenv("ECHO_GUARD_ENABLED", "false").strip().lower() in ("1", "true", "yes")


def _tokens(text: str) -> list:
    text = unicodedata.normalize("NFKC", text or "").lower().replace("’", "'")
    text = text.translate(_DEVANAGARI_DIGITS).translate(_DEVANAGARI_VARIANTS)
    for pattern, expansion in _CONTRACTIONS:
        text = pattern.sub(expansion, text)
    text = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in text)
    return text.split()


def _skeleton(token: str):
    """Consonant outline used to pair a Latin word with its Devanagari spelling (Neha / नेहा)."""
    if token.isascii():
        if not token.isalpha():
            return None
        script, out = "latn", token
        for src, dst in _LATIN_SOUNDS:
            out = out.replace(src, dst)
        out = re.sub(r"[aeiouy]", "", out).replace("f", "ph")
    else:
        script = "deva"
        out = "".join(_DEVANAGARI_CONSONANTS.get(ch, "") for ch in token)
    out = re.sub(r"(.)\1+", r"\1", out)
    return (script, out) if len(out) >= 2 else None


def _forms(token: str, as_heard: bool) -> list:
    """Exact token, plus its outline in the other script for a heard token / its own script for a spoken one."""
    skeleton = _skeleton(token)
    if skeleton is None:
        return [token]
    script, outline = skeleton
    if as_heard:
        script = "deva" if script == "latn" else "latn"
    return [token, f"\x00{script}:{outline}"]


def _gram_keys(tokens: list, n: int, as_heard: bool) -> list:
    forms = [_forms(t, as_heard) for t in tokens]
    return [set(product(*forms[i : i + n])) for i in range(len(tokens) - n + 1)]


def echo_score(heard: str, spoken: str) -> float:
    """Share of the heard transcript's word n-grams that also occur, in order, in what the agent spoke."""
    heard_tokens, spoken_tokens = _tokens(heard), _tokens(spoken)
    if len(heard_tokens) < 2 or not spoken_tokens:
        return 0.0
    n = 2 if len(heard_tokens) < 4 else 3
    spoken_keys = set().union(*_gram_keys(spoken_tokens, n, as_heard=False) or [set()])
    heard_keys = _gram_keys(heard_tokens, n, as_heard=True)
    hits = sum(1 for keys in heard_keys if keys & spoken_keys)
    # An interim often stops mid-word ("suit" for "suitable"): its last word may match as a prefix.
    if not heard_keys[-1] & spoken_keys:
        *head, tail = heard_tokens[-n:]
        if len(tail) >= 2 and any(
            spoken_tokens[i : i + n - 1] == head and spoken_tokens[i + n - 1].startswith(tail)
            for i in range(len(spoken_tokens) - n + 1)
        ):
            hits += 1
    return hits / len(heard_keys)


class EchoGuard:
    def __init__(self, enabled: bool = None, threshold: float = ECHO_MATCH_THRESHOLD):
        # Read per call, not at import: hosts load .env after bolna is imported.
        self.enabled = echo_guard_enabled() if enabled is None else enabled
        self.threshold = threshold
        self._spoken = deque()
        self._spoken_chars = 0

    def note_agent_text(self, text) -> None:
        if not self.enabled or not text or not str(text).strip():
            return
        text = str(text)
        self._spoken.append(text)
        self._spoken_chars += len(text)
        while len(self._spoken) > 1 and self._spoken_chars > _MAX_SPOKEN_CHARS:
            self._spoken_chars -= len(self._spoken.popleft())

    def reset(self) -> None:
        """A new user turn: only the reply to it can echo from here on."""
        self._spoken.clear()
        self._spoken_chars = 0

    def score(self, heard: str) -> float:
        if not self.enabled or not self._spoken:
            return 0.0
        return echo_score(heard, " ".join(self._spoken))
