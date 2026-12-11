"""%(name)s placeholders in a custom function's param."""

import json

import pytest

from bolna.helpers.function_calling_helpers import prepare_api_request

PARAM = json.dumps({"who": "%(who)s", "execution_id": "%(execution_id)s"})


def test_execution_id_is_substituted_when_present():
    out = prepare_api_request(PARAM, None, {}, who="Ravi", execution_id="exec-1")
    assert out["api_params"] == {"who": "Ravi", "execution_id": "exec-1"}


def test_missing_variable_error_names_it():
    with pytest.raises(KeyError) as err:
        prepare_api_request(PARAM, None, {}, who="Ravi")
    assert "%(execution_id)s" in str(err.value) and "who" in str(err.value)


class _Stop(Exception):
    pass


async def _drive_custom_tool(run_id, **llm_args):
    """Run __execute_function_call for a plain custom function up to the HTTP call."""
    from types import MethodType
    from unittest.mock import AsyncMock, MagicMock, patch

    from bolna.agent_manager.task_manager import TaskManager

    me = MagicMock()
    me.run_id = run_id
    me.kwargs = {"api_tools": {"tools_params": {"ask_owner": {}}}}
    me.hangup_triggered = False
    me.conversation_ended = False
    me._caller_disconnected = MagicMock(return_value=False)
    me.wait_for_current_message = AsyncMock()
    me._extract_api_call_runtime_args = TaskManager._extract_api_call_runtime_args
    trigger = AsyncMock(side_effect=_Stop)
    with patch("bolna.agent_manager.task_manager.trigger_api", trigger), pytest.raises(_Stop):
        await TaskManager._TaskManager__execute_function_call(
            me,
            "https://tool.example/ask",
            "POST",
            json.dumps({"who": "%(who)s", "execution_id": "%(execution_id)s"}),
            None,
            None,
            {},
            {"turn_id": 1, "sequence_id": 1},
            "llm",
            "ask_owner",
            model_response=[{"x": 1}],
            tool_call_id="tc-1",
            textual_response=None,
            **llm_args,
        )
    kwargs = trigger.call_args.kwargs
    return prepare_api_request(
        kwargs["param"],
        None,
        {},
        **{
            k: v
            for k, v in kwargs.items()
            if k
            not in {
                "url",
                "method",
                "param",
                "api_token",
                "headers_data",
                "meta_info",
                "run_id",
                "return_response_metadata",
                "called_fun",
                "model_response",
                "textual_response",
            }
        },
    )["api_params"]


async def test_custom_function_gets_execution_id_without_the_llm_sending_it():
    assert await _drive_custom_tool("exec-123", who="Ravi") == {"who": "Ravi", "execution_id": "exec-123"}


async def test_llm_invented_execution_id_is_still_overwritten():
    params = await _drive_custom_tool("exec-123", who="Ravi", execution_id="made-up")
    assert params["execution_id"] == "exec-123"
