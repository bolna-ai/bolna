"""A graph node's forced tool still runs when a required variable is 0 or False.

The force is dropped while a variable the prompt names has no value, so the model does not make one up.
0 and False counted as no value, so a caller owing 0 lost the tool call that a caller owing 5 got.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bolna.agent_types.graph_agent import GraphAgent
from bolna.llms.types import LatencyData, LLMStreamChunk

FORCED = {"type": "function", "function": {"name": "lookup"}}
USER = [{"role": "user", "content": "I owe nothing"}]


def _agent(prompt="Look up {{dues}}.", call_data=None, required=("dues",), start="lookup", api_params=None):
    nodes = [
        {
            "id": "ask",
            "prompt": "Ask what they owe.",
            "edges": [
                {
                    "to_node_id": "lookup",
                    "condition": "they answered",
                    "function_name": "go",
                    "parameters": {"dues": "number"},
                }
            ],
        },
        {"id": "lookup", "prompt": prompt, "function_call": "lookup", "edges": []},
    ]
    config = {
        "agent_information": "t",
        "model": "gpt-4o-mini",
        "current_node_id": start,
        "nodes": nodes,
        "context_data": {"recipient_data": call_data},
    }
    llm = MagicMock(trigger_function_call=True, api_params=api_params or {"lookup": {}})
    llm.tools = [
        {"type": "function", "function": {"name": "lookup", "parameters": {"required": list(required)}}},
        {"type": "function", "function": {"name": "other", "parameters": {}}},
    ]
    llm.requests = []

    async def generate_stream(messages, **kwargs):
        llm.requests.append({"messages": messages, "prompt": messages[0]["content"], **kwargs})
        yield LLMStreamChunk(data="ok", end_of_stream=True, latency=LatencyData(sequence_id=1))

    llm.generate_stream = generate_stream
    with (
        patch("bolna.agent_types.graph_agent.SUPPORTED_LLM_PROVIDERS", {"openai": MagicMock(return_value=llm)}),
        patch("bolna.agent_types.graph_agent.OpenAiLLM", return_value=MagicMock()),
    ):
        return GraphAgent(config), llm


async def _request(agent, llm, history=USER):
    async for _ in agent.generate(list(history), meta_info={"sequence_id": 1}):
        pass
    return llm.requests[-1]


@pytest.mark.parametrize(
    "value, shown", [(0, "0"), (0.0, "0.0"), (False, "False"), (5, "5"), (True, "True"), ("0", "0")]
)
async def test_a_value_in_the_call_data_keeps_the_tool_forced(value, shown):
    request = await _request(*_agent(call_data={"dues": value}))
    assert f"Look up {shown}." in request["prompt"]
    assert request["tool_choice"] == FORCED


@pytest.mark.parametrize("call_data", [{}, {"dues": None}, {"dues": ""}, {"dues": []}, {"dues": {}}, None])
async def test_no_value_still_drops_the_force(call_data):
    request = await _request(*_agent(call_data=call_data))
    assert request["tool_choice"] is None


@pytest.mark.parametrize("value", [0, False])
async def test_a_value_the_caller_gave_replaces_the_call_data(value):
    agent, llm = _agent(call_data={"dues": 7}, start="ask")
    agent.routing_llm = MagicMock(route=AsyncMock(return_value={"function_name": "go", "arguments": {"dues": value}}))
    request = await _request(agent, llm)
    assert agent.current_node_id == "lookup"
    assert f"Look up {value}." in request["prompt"]
    assert request["tool_choice"] == FORCED


async def test_an_injected_event_turn_keeps_the_tool_forced():
    agent, llm = _agent(call_data={"dues": 0})
    agent._event_triggered_generation = True
    request = await _request(agent, llm)
    assert request["messages"][-1]["content"].startswith("[Event:")
    assert request["tool_choice"] == FORCED


@pytest.mark.parametrize("value, forced", [(0, False), (False, False), ({}, False), ({"dues": 0}, True)])
async def test_a_path_needs_an_object_to_read_from(value, forced):
    request = await _request(*_agent("Look up {{account.dues}}.", {"account": value}, required=("account",)))
    assert request["tool_choice"] == (FORCED if forced else None)


async def test_one_missing_variable_drops_the_force_when_another_is_zero():
    agent, llm = _agent("Look up {{dues}} for {{name}}.", {"dues": 0}, required=("dues", "name"))
    assert (await _request(agent, llm))["tool_choice"] is None


async def test_a_forced_tool_scoped_to_another_node_is_offered():
    agent, llm = _agent(call_data={"dues": 0}, api_params={"lookup": {"scope": "node", "nodes": ["ask"]}, "other": {}})
    request = await _request(agent, llm)
    assert request["tools"] is None  # nothing filtered, so the model sees every tool


async def test_the_tool_is_forced_once_per_visit():
    history = [
        *USER,
        {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "lookup", "arguments": '{"dues": 0}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "{}"},
    ]
    agent, llm = _agent(call_data={"dues": 0})
    assert (await _request(agent, llm, history))["tool_choice"] is None
