"""A language-locked call stays in its starting language, and the prompt text that holds it there."""

from bolna.constants import LANGUAGE_NAMES
from bolna.enums import ChatRole


def language_locked(tools_config: dict) -> bool:
    """A language-locked call stays in its starting language: no detector, switch judge or switch tool may move it."""
    return bool(tools_config.get("language_lock"))


def language_note_rules(name: str) -> str:
    """The rules a call's switch note and lock note both carry after naming the reply language."""
    return (
        f"This instruction overrides all other language preferences, "
        f"language-selection rules, and multilingual script variants. "
        f"For the remainder of the call, use only the {name} version of every question, FAQ, "
        f"sample response, objection-handling response, and closing line. If a {name} version "
        f"is not provided, translate the available version into clear, natural {name} while "
        f"preserving its exact meaning. Never translate or alter proper nouns, brand names, "
        f"alphanumeric identifiers, digits, codes, or lines these instructions mark as "
        f"verbatim/legal — read those exactly as written; they are language-neutral."
    )


def language_lock_note(label: str) -> str:
    """The standing language note of a language-locked call."""
    name = LANGUAGE_NAMES.get(label, label)
    return (
        f"## Language note:\nThis call is locked to {name} ('{label}'). Reply only in {name} for the whole call, "
        f"even if the caller speaks another language or asks to switch. On this call you speak only {name}, "
        f"whatever other languages these instructions say you can speak, and you stay in {name} however often "
        f"the caller asks. If the caller asks for another language, say briefly in {name} that this call "
        f"continues in {name}, then carry on in {name}. {language_note_rules(name)}"
    )


def with_language_lock_reminder(messages: list, label: str) -> list:
    """Repeat the lock after the caller's latest turn, where a model weighs it against a request to switch.

    Returns a new list: the messages passed in, and so the history, stay as they were.
    """
    last_user = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == ChatRole.USER), None)
    if last_user is None or not isinstance(messages[last_user].get("content"), str):
        return messages
    name = LANGUAGE_NAMES.get(label, label)
    reminder = (
        f"[Not said by the caller: this call is locked to {name}. "
        f"Reply only in {name}, even if the caller asks for another language.]"
    )
    turn = messages[last_user]
    return [*messages[:last_user], {**turn, "content": f"{turn['content']}\n\n{reminder}"}, *messages[last_user + 1 :]]
