"""Spoken call messages honor the configured language and any locale override."""

import pytest

from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.utils import compute_function_pre_call_message


@pytest.mark.parametrize("language", ["hi-IN", "multi-hi"])
def test_regional_call_uses_the_base_language_goodbye(language):
    task = TaskManager.__new__(TaskManager)
    task.language = language
    task.call_hangup_message_config = {"en": "Goodbye.", "hi": "अलविदा।"}

    assert task.call_hangup_message == "अलविदा।"


@pytest.mark.parametrize(
    ("language", "expected"),
    [("fr-CA", "Un instant, je vous prie."), ("fr-FR", "Un instant."), ("es-ES", "One moment.")],
)
def test_tool_filler_prefers_the_exact_locale_then_base_language(language, expected):
    messages = {"en": "One moment.", "fr": "Un instant.", "fr-CA": "Un instant, je vous prie."}

    assert compute_function_pre_call_message(language, "lookup_order", messages) == expected
