"""Language detection for text chats: Jev or Sarvam Prism reads each typed customer message, and the reply mirrors
it, in the same language and written the same way (that language's own script, or English letters)."""

import os

from bolna.constants import LANGUAGE_NAMES
from bolna.enums import ReplyScript
from bolna.helpers import sarvam_prism_language_switcher as sarvam_prism
from bolna.helpers.jev_language_switcher import (
    DRIFT_MIN_SECONDS,
    JEV_MODEL_PREFIX,
    SUBSTANTIVE_MIN,
    JevLanguageSwitcher,
    jev_code,
    names_language,
    profile_for,
    script_of,
    supports_labels,
)
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import spoken_word_count

logger = configure_logger(__name__)

# A one-word message ("சரி", "ok") is too little to move the chat to another language.
SCRIPT_DECISION_MIN_WORDS = 2


def script_decision(message: str, labels: list, active_label: str) -> dict | None:
    """The decision a message's script settles alone, so the reply need not wait for Jev: Tamil, Telugu, Bengali
    or Chinese characters belong to one language. None when Jev is still needed: a shared script (English letters,
    Devanagari), a language the agent does not have, or a message that names another of its languages."""
    profile = profile_for(labels)
    script = script_of(message)
    code = profile.script_to_lang.get(script) if profile else None
    label = next((label for label in labels if jev_code(label) == code), None) if code else None
    if label is None:
        return None
    if any(names_language(message, jev_code(other), profile.langs) for other in labels if other != label):
        return None
    # Treat line breaks and tabs in typed messages like spaces for the word threshold.
    substantive = spoken_word_count(" ".join(message.split())) >= SCRIPT_DECISION_MIN_WORDS
    target = label if substantive and label != active_label else None
    return {
        "detected_language": label,
        "detection_confidence": 1.0,
        "target_language": target,
        "target_confidence": 1.0 if target else 0.0,
        "explicit_request": False,
        "substance": 1.0 if substantive else 0.0,
        "reasoning": f"script: {script} is written only in {label}",
    }


def build_chat_language_switcher(
    tools_config: dict, run_id: str | None = None
) -> JevLanguageSwitcher | sarvam_prism.SarvamPrismLanguageSwitcher | None:
    """The chat's Jev or Sarvam Prism judge, or None when chat LID is off: the agent needs two or more languages, the
    LLM language switch, no language lock, and a Jev or Prism model. There is no LLM-judge fallback for chats."""
    labels = list(((tools_config.get("transcriber") or {}).get("multilingual") or {}).keys())
    model = tools_config.get("language_switch_llm") or ""
    if not tools_config.get("llm_language_switch") or tools_config.get("language_lock") or len(labels) < 2:
        return None
    if sarvam_prism.is_sarvam_prism_model(model):
        judge, key_env, covers = (
            sarvam_prism.SarvamPrismLanguageSwitcher,
            "SARVAM_API_KEY",
            sarvam_prism.supports_labels,
        )
    elif model.startswith(JEV_MODEL_PREFIX):
        judge, key_env, covers = JevLanguageSwitcher, "TYPESAFE_API_KEY", supports_labels
    else:
        return None
    if not os.getenv(key_env, "").strip():
        logger.warning(f"Chat language detection off: {key_env} not set")
        return None
    if not covers(labels):
        logger.warning(f"Chat language detection off: {model} does not cover all of {labels}")
        return None
    return judge(
        labels, run_id=run_id, model=model, explicit_only=bool(tools_config.get("language_switch_explicit_only"))
    )


def chat_judge_bars(judge) -> tuple[float, float]:
    """The chat judge's own bars, as (substance of a real message, seconds such a message counts for in drift)."""
    if isinstance(judge, sarvam_prism.SarvamPrismLanguageSwitcher):
        return sarvam_prism.SUBSTANTIVE_MIN, sarvam_prism.DRIFT_MIN_SECONDS
    return SUBSTANTIVE_MIN, DRIFT_MIN_SECONDS


def chat_reply_script(label: str, message: str) -> ReplyScript | None:
    """How the customer wrote `label`: in English letters or in its own script. None for English."""
    if jev_code(label) == "en":
        return None
    return ReplyScript.ROMAN if script_of(message) == "latin" else ReplyScript.NATIVE


def chat_language_directive(label: str, script: ReplyScript | None) -> str:
    """The chat's standing language order. Starts with the marker the task manager strips when it installs the next."""
    name = LANGUAGE_NAMES.get(label, label)
    if script == ReplyScript.ROMAN:
        how = (
            f", written in English letters the way people type {name} in a chat, never in the {name} script. Keep "
            f"the English words the customer uses (names of products, documents and services) in English."
        )
    elif script == ReplyScript.NATIVE:
        how = f", written in the {name} script, the way the customer writes."
    else:
        how = "."
    return (
        f"## Language note:\nThe customer is writing in {name} ('{label}'). From this point onward, reply only in "
        f"{name}{how} This instruction overrides all other language preferences, language-selection rules and "
        f"script variants in this prompt. If a {name} version of an answer is not provided, translate the available "
        f"version into clear, natural {name} while keeping its exact meaning. Never translate or alter proper nouns, "
        f"brand names, alphanumeric identifiers, digits, codes, or lines these instructions mark as verbatim/legal."
    )


def build_chat_lid_record(
    *, fired_at: float, now: float, active: str, message: str, decision: dict | None, outcome: str, reply_script=None
) -> dict:
    """One chat LID decision for lid_detection_events (persisted to lid_shadow_events), next to the voice records."""
    dec = decision or {}
    return {
        "flow": "chat",
        "fired_at": fired_at,
        "decide_latency_ms": round((now - fired_at) * 1000, 1),
        "active_language": active,
        "message": message,
        "message_script": script_of(message),
        "detected_language": dec.get("detected_language"),
        "detection_confidence": dec.get("detection_confidence"),
        "target_language": dec.get("target_language"),
        "target_confidence": dec.get("target_confidence"),
        "explicit_request": dec.get("explicit_request"),
        "request_status": dec.get("request_status"),
        "request_source": dec.get("request_source"),
        "substance": dec.get("substance"),
        "reasoning": (dec.get("reasoning") or "").strip(),
        "outcome": outcome,
        "reply_script": reply_script.value if reply_script else None,
        "ts": now,
    }
