"""A web call's init event always starts the welcome.

The welcome for a web call is started only from handle_init_event, and transcripts are held until
it plays. An init with no meta_data or no context_data, a call started without context_data, or a
graph agent (no system_prompt) raised before the welcome was scheduled, leaving the call silent.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.conversation_history import ConversationHistory
from bolna.helpers.observable_variable import ObservableVariable
from bolna.input_handlers.default import DefaultInputHandler


def make_task_manager(context_data, prompts):
    tm = TaskManager.__new__(TaskManager)
    tm.context_data = context_data
    tm.prompts = prompts
    tm.system_prompt = {"role": "system", "content": prompts.get("system_prompt", "")}
    tm.conversation_history = ConversationHistory()
    tm.conversation_history.setup_system_prompt(tm.system_prompt)
    tm.call_hangup_message_config = None
    tm.kwargs = {"agent_welcome_message": "Hi {name}"}
    tm.tools = {"output": MagicMock(send_init_acknowledgement=AsyncMock())}
    tm.first_message_task = None
    tm._TaskManager__first_message = AsyncMock()
    return tm


async def run_init(tm, meta):
    await tm.handle_init_event(meta)
    assert tm.first_message_task is not None
    await tm.first_message_task
    tm._TaskManager__first_message.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "context_data, prompts, meta",
    [
        (None, {"system_prompt": "Talk to {name}"}, {"context_data": {"name": "Asha"}}),
        ({}, {"system_prompt": "Talk to {name}"}, {"context_data": {"name": "Asha"}}),
        ({"recipient_data": {}}, {"system_prompt": "Talk to {name}"}, {}),
        ({"recipient_data": {}}, {"system_prompt": "Talk to {name}"}, None),
        ({"recipient_data": {}}, {}, {"context_data": {"name": "Asha"}}),
    ],
    ids=["no-context-data", "no-recipient-data", "no-init-context", "no-meta-data", "graph-agent"],
)
async def test_init_event_always_starts_welcome(context_data, prompts, meta):
    await run_init(make_task_manager(context_data, prompts), meta)


@pytest.mark.asyncio
async def test_init_event_renders_context_into_welcome_and_prompt():
    tm = make_task_manager({"recipient_data": {}}, {"system_prompt": "Talk to {name}"})
    await run_init(tm, {"context_data": {"name": "Asha"}})
    assert tm.kwargs["agent_welcome_message"] == "Hi Asha"
    assert tm.conversation_history.messages[0]["content"] == "Talk to Asha"


@pytest.mark.asyncio
async def test_second_init_does_not_greet_twice():
    tm = make_task_manager({"recipient_data": {}}, {"system_prompt": "x"})
    await run_init(tm, {"context_data": {"name": "Asha"}})
    await tm.handle_init_event({"context_data": {"name": "Ravi"}})
    tm._TaskManager__first_message.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("message", [{"type": "init"}, {"type": "init", "meta_data": None}])
async def test_init_without_meta_data_reaches_task_manager(message):
    seen = []

    async def observer(value):
        seen.append(value)

    observable = ObservableVariable(None)
    observable.add_observer(observer)
    handler = DefaultInputHandler.__new__(DefaultInputHandler)
    handler.observable_variables = {"init_event_observable": observable}

    await handler.process_message(message)
    await asyncio.sleep(0)
    assert seen == [{}]


@pytest.mark.asyncio
async def test_a_second_init_never_reaches_task_manager():
    seen = []

    async def observer(value):
        seen.append(value)

    observable = ObservableVariable(None)
    observable.add_observer(observer)
    handler = DefaultInputHandler.__new__(DefaultInputHandler)
    handler.observable_variables = {"init_event_observable": observable}

    await handler.process_message({"type": "init", "meta_data": {"context_data": {"name": "Asha"}}})
    await handler.process_message({"type": "init", "meta_data": {"context_data": {"name": "Ravi"}}})
    await asyncio.sleep(0)
    assert seen == [{"context_data": {"name": "Asha"}}]


@pytest.mark.asyncio
async def test_init_adds_new_variables_but_keeps_the_calls_own():
    tm = make_task_manager({"recipient_data": {"name": "Asha", "plan": "gold"}}, {"system_prompt": "x"})
    await run_init(tm, {"context_data": {"name": "Ravi", "call_sid": "CA-made-up", "city": "Pune"}})
    assert tm.context_data["recipient_data"] == {"name": "Asha", "plan": "gold", "city": "Pune"}
