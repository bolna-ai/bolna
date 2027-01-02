"""A graph node may name its own routing model; it runs on the agent's routing provider and
credentials. Nodes without one keep using the single agent-level routing LLM, so the default
path is unchanged.
"""

import asyncio
import os
import time
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bolna.agent_types.graph_agent import GraphAgent
from bolna.constants import default_reasoning_effort
from bolna.llms import LiteLLM

ENV = {
    "OPENAI_API_KEY": "platform-openai-key",
    "AZURE_OPENAI_BASE_URL": "https://platform.openai.azure.com",
    "AZURE_OPENAI_API_KEY": "platform-azure-key",
}
PROVIDERS = ["openai", "azure", "google", "groq"]


def _registry(real=None):
    def for_provider(name):
        def make(**kwargs):
            client = MagicMock()
            client.captured_kwargs = kwargs
            client.route = AsyncMock(return_value=None)
            return client

        return make

    reg = {p: for_provider(p) for p in PROVIDERS}
    reg.update(real or {})
    return reg


@contextmanager
def _agent(real_registry=None, **config_overrides):
    """Registry stays patched for the whole block: overrides are built lazily, after __init__."""
    config = {
        "agent_information": "Test agent",
        "model": "gpt-4.1-mini",
        "provider": "openai",
        "llm_key": "conv-key",
        "current_node_id": "start",
        "nodes": [{"id": "start", "prompt": "hi", "edges": []}],
    }
    config.update(config_overrides)
    with (
        patch.dict(os.environ, ENV, clear=True),
        patch("bolna.agent_types.graph_agent.SUPPORTED_LLM_PROVIDERS", _registry(real_registry)),
        patch("bolna.agent_types.graph_agent.OpenAiLLM", side_effect=lambda **kw: MagicMock()),
    ):
        yield GraphAgent(config)


# ------------------------------------------------------------------ resolution


def test_a_node_without_an_override_uses_the_agent_routing_llm_itself():
    with _agent() as agent:
        llm, model, effort = agent._routing_llm_for({"id": "n"})
        assert llm is agent.routing_llm
        assert (model, effort) == (agent.routing_model, agent._routing_reasoning_effort_used)


def test_an_override_builds_a_separate_llm_on_the_agents_provider_and_credentials():
    with _agent() as agent:
        llm, model, _ = agent._routing_llm_for({"id": "verify", "routing_model": "gpt-4.1"})
        assert llm is not agent.routing_llm
        assert model == "gpt-4.1"
        kw = llm.captured_kwargs
        base = agent.routing_llm.captured_kwargs
        assert kw["model"] == "gpt-4.1"
        assert kw["provider"] == base["provider"] == "openai"
        assert kw["llm_key"] == base["llm_key"] == "conv-key"  # creds ride along, never per node
        assert kw["temperature"] == 0 and kw["max_tokens"] == base["max_tokens"]


def test_the_override_is_cached_per_model_and_shared_across_nodes():
    with _agent() as agent:
        a, _, _ = agent._routing_llm_for({"id": "n1", "routing_model": "gpt-4.1"})
        b, _, _ = agent._routing_llm_for({"id": "n2", "routing_model": "gpt-4.1"})
        c, _, _ = agent._routing_llm_for({"id": "n3", "routing_model": "gpt-4o"})
        assert a is b
        assert c is not a
        assert set(agent._routing_llm_cache) == {("gpt-4.1", None), ("gpt-4o", None)}


def test_the_cache_is_bounded():
    with _agent() as agent:
        agent._routing_llm_cache_max_size = 2
        for m in ("m1", "m2", "m3"):
            agent._routing_llm_for({"id": m, "routing_model": m})
        assert len(agent._routing_llm_cache) == 2
        assert ("m1", None) not in agent._routing_llm_cache  # oldest evicted


def test_a_gpt5_override_gets_a_reasoning_effort_and_a_non_gpt5_one_does_not():
    with _agent(routing_model="gpt-4.1-mini") as agent:  # no effort at agent level
        assert agent._routing_reasoning_effort_used is None
        five, _, effort5 = agent._routing_llm_for({"id": "a", "routing_model": "gpt-5-mini"})
        four, _, effort4 = agent._routing_llm_for({"id": "b", "routing_model": "gpt-4o"})
        assert five.captured_kwargs["reasoning_effort"] == effort5 == default_reasoning_effort("gpt-5-mini")
        assert "reasoning_effort" not in four.captured_kwargs and effort4 is None


def test_an_agent_level_effort_is_inherited_by_a_gpt5_override():
    with _agent(routing_model="gpt-5-mini", routing_reasoning_effort="low") as agent:
        llm, _, effort = agent._routing_llm_for({"id": "a", "routing_model": "gpt-5"})
        assert llm.captured_kwargs["reasoning_effort"] == effort == "low"


def test_a_litellm_provider_qualifies_the_override_model():
    with _agent(real_registry={"groq": LiteLLM}, routing_provider="groq", routing_model="llama-3.1-8b") as agent:
        assert agent.routing_model == "groq/llama-3.1-8b"
        _, model, _ = agent._routing_llm_for({"id": "a", "routing_model": "llama-3.3-70b"})
        assert model == "groq/llama-3.3-70b"


# ------------------------------------------------------------------ the routing call and telemetry


def _intent_node(node_id, **extra):
    return {
        "id": node_id,
        "prompt": "p",
        "edges": [{"to_node_id": "next", "condition": "user wants next", "function_name": "go_next"}],
        **extra,
    }


async def test_routing_uses_the_nodes_override_and_reports_it():
    with _agent() as agent:
        node = _intent_node("verify", routing_model="gpt-4.1")
        await agent._decide_next_node_llm(
            node, node["edges"], [{"role": "user", "content": "next"}], time.perf_counter()
        )

        override_llm = agent._routing_llm_cache[("gpt-4.1", None)]
        assert override_llm.route.await_count == 1
        assert agent.routing_llm.route.await_count == 0
        assert agent._last_routing_model == "gpt-4.1"

        hop = agent._router_hop_info(
            "verify",
            routing_type="llm",
            latency_ms=1.0,
            started_at=0.0,
            reasoning=None,
            confidence=None,
            routing_messages=[{"role": "system", "content": "x"}],
        )
        assert hop["routing_model"] == "gpt-4.1"
        assert hop["routing_provider"] == "openai"


async def test_a_node_without_an_override_still_routes_on_the_agent_llm():
    with _agent() as agent:
        node = _intent_node("plain")
        await agent._decide_next_node_llm(
            node, node["edges"], [{"role": "user", "content": "next"}], time.perf_counter()
        )
        assert agent.routing_llm.route.await_count == 1
        assert agent._routing_llm_cache == {}
        assert agent._last_routing_model == agent.routing_model


async def test_a_routing_call_logs_its_request_and_passes_its_id_down(caplog):
    with _agent() as agent, caplog.at_level("INFO"):
        node = _intent_node("verify")
        await agent._decide_next_node_llm(
            node, node["edges"], [{"role": "user", "content": "yes"}], time.perf_counter()
        )

        request_id = agent.routing_llm.route.call_args.kwargs["meta_info"]["client_request_id"]
        assert (
            f"Routing request sent provider={agent.routing_provider} model={agent.routing_model} node=verify "
            f"client_request_id={request_id}"
        ) in caplog.text


async def test_a_routing_call_that_fails_logs_the_error_with_its_request_id(caplog):
    with _agent() as agent, caplog.at_level("INFO"):
        node = _intent_node("verify")
        agent.routing_llm.route.side_effect = TimeoutError("Request timed out.")
        await agent._decide_next_node_llm(
            node, node["edges"], [{"role": "user", "content": "yes"}], time.perf_counter()
        )

        request_id = agent.routing_llm.route.call_args.kwargs["meta_info"]["client_request_id"]
        error = next(r.message for r in caplog.records if r.message.startswith("Routing error: Request timed out."))
        assert error.endswith(f"client_request_id={request_id}")


@pytest.mark.parametrize("warn_after_s, level", [(60.0, "INFO"), (0.0, "WARNING")])
async def test_a_routing_call_cancelled_before_a_decision_warns_only_after_a_long_wait(
    caplog, monkeypatch, warn_after_s, level
):
    async def never_answers(*_args, **_kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr("bolna.agent_types.graph_agent.ROUTING_CANCEL_WARN_AFTER_S", warn_after_s)
    with _agent() as agent, caplog.at_level("INFO"):
        node = _intent_node("verify")
        agent.routing_llm.route = never_answers
        routing = asyncio.create_task(
            agent._decide_next_node_llm(node, node["edges"], [{"role": "user", "content": "yes"}], time.perf_counter())
        )
        await asyncio.sleep(0.01)
        routing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await routing

        sent, cancelled = [r for r in caplog.records if "client_request_id=" in r.message]
        assert cancelled.message.startswith("Routing cancelled before a decision after ")
        assert cancelled.levelname == level
        assert sent.message.split("client_request_id=")[1] == cancelled.message.split("client_request_id=")[1]


def test_a_turn_that_makes_no_routing_call_reports_the_agent_model():
    with _agent(routing_model="gpt-4.1-mini") as agent:
        agent._last_routing_model, agent._last_routing_effort = "gpt-4.1", "low"  # left over from an override
        agent._reset_routing_identity()
        assert (agent._last_routing_model, agent._last_routing_effort) == (agent.routing_model, None)


# ------------------------------------------------------------------ per-node routing effort


def test_a_node_may_override_only_the_routing_effort():
    # No routing_model: the agent's model stays, the node just thinks harder on the hop.
    with _agent(routing_model="gpt-5") as agent:
        llm, model, effort = agent._routing_llm_for({"id": "n1", "routing_reasoning_effort": "high"})
        assert llm is not agent.routing_llm
        assert model == "gpt-5"
        assert effort == "high"
        assert llm.captured_kwargs["reasoning_effort"] == "high"


def test_model_and_effort_can_be_overridden_together():
    with _agent() as agent:
        llm, model, effort = agent._routing_llm_for(
            {"id": "n1", "routing_model": "gpt-5", "routing_reasoning_effort": "minimal"}
        )
        assert model == "gpt-5"
        assert effort == "minimal"
        assert llm.captured_kwargs["model"] == "gpt-5"


def test_an_effort_override_is_ignored_for_a_non_reasoning_routing_model():
    with _agent() as agent:
        llm, _, effort = agent._routing_llm_for(
            {"id": "n1", "routing_model": "gpt-4.1-mini", "routing_reasoning_effort": "high"}
        )
        assert effort is None
        assert "reasoning_effort" not in llm.captured_kwargs


def test_the_same_routing_model_at_two_efforts_is_two_clients():
    with _agent(routing_model="gpt-5") as agent:
        low, _, _ = agent._routing_llm_for({"id": "n1", "routing_reasoning_effort": "low"})
        high, _, _ = agent._routing_llm_for({"id": "n2", "routing_reasoning_effort": "high"})
        assert low is not high
        assert set(agent._routing_llm_cache) == {("gpt-5", "low"), ("gpt-5", "high")}
