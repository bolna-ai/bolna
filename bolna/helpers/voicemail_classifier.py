"""A small fine-tuned text classifier for voicemail, and the per-call split that tests it against the LLM check.

VOICEMAIL_CLASSIFIER_DIR is a folder with `model.onnx` (token ids and attention mask in, one logit out),
`tokenizer.json` and `cut.json` ({"cut": 0.3}, the score from which a text counts as voicemail).
VOICEMAIL_CLASSIFIER_PERCENT is the share of calls, 0-100, judged by it. Without both, there is no test.
"""

import hashlib
import json
import math
import os
import threading
import unicodedata
from pathlib import Path
from typing import Optional

from bolna.helpers.logger_config import configure_logger

logger = configure_logger(__name__)

ARM_LLM = "llm"
ARM_CLASSIFIER = "classifier"
MAX_TOKENS = 64  # the length the model is trained on

_loaded: dict = {}
_load_lock = threading.Lock()


def classifier_dir() -> str:
    return os.getenv("VOICEMAIL_CLASSIFIER_DIR", "").strip()


def assign_arm(run_id: Optional[str]) -> Optional[str]:
    """The arm this call is in, None when no test runs. Hashed, so every check of a call gets the same answer and
    raising the percentage only moves calls from the LLM to the classifier."""
    raw = os.getenv("VOICEMAIL_CLASSIFIER_PERCENT", "").strip()
    if not raw or not classifier_dir() or not run_id:
        return None
    try:
        percent = float(raw)
    except ValueError:
        percent = math.nan
    if not 0 <= percent <= 100:  # also refuses nan
        logger.error(f"VOICEMAIL_CLASSIFIER_PERCENT must be 0-100, got {raw!r}; the voicemail test is off")
        return None
    if percent == 0:
        return None
    bucket = int(hashlib.sha256(f"voicemail-classifier:{run_id}".encode()).hexdigest()[:8], 16) % 10_000
    return ARM_CLASSIFIER if bucket < percent * 100 else ARM_LLM


def normalise(text: str) -> str:
    """Lower-case letters, marks and digits only: the form the model is trained on, so change both together."""
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join("".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text).split())


class VoicemailClassifier:
    def __init__(self, folder: str):
        # Imported here so a deployment without the test never pays for them.
        import onnxruntime
        from tokenizers import Tokenizer

        path = Path(folder)
        self.cut = float(json.loads((path / "cut.json").read_text())["cut"])
        self._tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self._tokenizer.no_padding()
        self._tokenizer.enable_truncation(MAX_TOKENS)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1  # one short text at a time; more threads only take CPU from live calls
        self._session = onnxruntime.InferenceSession(
            str(path / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self._inputs = [i.name for i in self._session.get_inputs()]

    def score(self, text: str) -> float:
        """How likely the text is a voicemail greeting, 0-1."""
        text = normalise(text)
        if not text:
            return 0.0
        encoded = self._tokenizer.encode(text)
        ids, mask = self._inputs
        [logits] = self._session.run(None, {ids: [encoded.ids], mask: [encoded.attention_mask]})
        return 1 / (1 + math.exp(-float(logits[0][0])))


def classify(text: str) -> tuple[bool, float]:
    """(is voicemail, score). Blocking, and the first call in a process loads the model: run it in a thread."""
    folder = classifier_dir()
    with _load_lock:
        if folder not in _loaded:
            _loaded[folder] = VoicemailClassifier(folder)
        classifier = _loaded[folder]
    score = classifier.score(text)
    return score >= classifier.cut, score
