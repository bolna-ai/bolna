"""A model's own name can hold a slash, and a graph agent must send all of it.

vLLM serves "meta-llama/Llama-3.1-8B-Instruct", OpenRouter "openai/gpt-4o-mini" and Groq "openai/gpt-oss-120b". The
graph agent read that slash as a provider prefix whenever it derived another client from the agent's model: a custom
endpoint got a routing model it does not serve, so every routing call failed and the caller never left the node, and a
node that only changed the temperature asked OpenRouter for "gpt-4o-mini".
"""

import json
import os
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from bolna.agent_types.graph_agent import GraphAgent
from bolna.models import GraphAgentConfig

ENV = {
    "OPENAI_API_KEY": "platform-openai-key",
    "AZURE_OPENAI_BASE_URL": "https://platform.openai.azure.com",
    "AZURE_OPENAI_API_KEY": "platform-azure-key",
}
VLLM_MODEL = "meta-llama/Llama-3.1-8B-Instruct"


def _agent(node_llm_config=None, **overrides):
    config = {
        "agent_type": "graph_agent",
        "agent_information": "You book clinic visits.",
        "current_node_id": "greeting",
        "nodes": [
            {
                "id": "greeting",
                "prompt": "Ask if they want to book.",
                "llm_config": node_llm_config,
                "edges": [{"to_node_id": "booking", "condition": "caller wants to book"}],
            },
            {"id": "booking", "prompt": "Ask for a date."},
        ],
        **overrides,
    }
    config = {**GraphAgentConfig(**config).model_dump(), "llm_key": "conv-key", "base_url": overrides.get("base_url")}
    with patch.dict(os.environ, ENV, clear=True):
        return GraphAgent(config)


@pytest.fixture
def vllm_server():
    """An OpenAI-compatible server that serves one model, as vLLM does; yields the model each request named."""
    asked = []

    def serve(request):
        body = json.loads(request.content)
        asked.append(body["model"])
        if body["model"] != VLLM_MODEL:
            return httpx.Response(404, json={"error": {"message": f"The model `{body['model']}` does not exist."}})
        if not body.get("stream"):
            message = {"role": "assistant", "content": '{"hangup": "Yes"}'}
            choice = {"index": 0, "message": message, "finish_reason": "stop"}
            return httpx.Response(
                200, json={"id": "c", "object": "chat.completion", "created": 0, "model": "m", "choices": [choice]}
            )
        if body.get("tools"):
            function = {"name": "transition_to_booking", "arguments": '{"reasoning": "asked", "confidence": 1}'}
            delta = {"tool_calls": [{"index": 0, "id": "t", "type": "function", "function": function}]}
        else:
            delta = {"content": "Which date suits you?"}
        chunk = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m"}
        chunk["choices"] = [{"index": 0, "delta": delta, "finish_reason": None}]
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(serve))
    with (
        patch("bolna.llms.openai_llm.get_shared_http_client", return_value=client),
        patch("bolna.llms.openai_llm.guard_llm_base_url", AsyncMock()),
        patch("bolna.agent_types.graph_agent.guard_llm_base_url", AsyncMock()),
    ):
        yield asked


def _on_vllm(**overrides):
    return _agent(provider="custom", model=VLLM_MODEL, base_url="https://vllm.example.com/v1", **overrides)


async def test_a_caller_moves_on_when_the_custom_model_name_has_a_slash(vllm_server):
    agent = _on_vllm()
    history = [
        {"role": "assistant", "content": "Would you like to book a visit?"},
        {"role": "user", "content": "yes please"},
    ]

    spoken = "".join(
        [
            chunk.data
            async for chunk in agent.generate(history, meta_info={"sequence_id": 1})
            if not isinstance(chunk, dict)
        ]
    )

    assert agent.current_node_id == "booking"
    assert spoken == "Which date suits you?"
    assert set(vllm_server) == {VLLM_MODEL}


async def test_the_hangup_check_asks_the_custom_endpoint_for_its_own_model(vllm_server):
    agent = _on_vllm()

    result, _ = await agent.check_for_completion([{"role": "user", "content": "bye"}], "Is the call over?")

    assert result == {"hangup": "Yes"}


def test_an_azure_prefix_is_still_dropped_for_routing_and_the_hangup_check():
    agent = _agent(provider="azure", model="azure/gpt-4.1-mini", base_url="https://x.openai.azure.com")
    assert agent.conversation_completion_llm.model == "gpt-4.1-mini"

    follows = GraphAgent(
        {
            "provider": "azure",
            "model": "azure/gpt-4.1-mini",
            "llm_key": "k",
            "base_url": "https://x.openai.azure.com",
            "route_routing_to_conversation": True,
            "current_node_id": "a",
            "nodes": [{"id": "a", "prompt": "hi", "edges": []}],
        }
    )
    assert follows.routing_model == "gpt-4.1-mini"


def test_the_conversation_providers_prefix_does_not_reach_another_hangup_provider():
    agent = GraphAgent(
        {
            "provider": "azure",
            "model": "azure/gpt-4.1-mini",
            "aux_provider": "openai",
            "llm_key": "k",
            "current_node_id": "a",
            "nodes": [{"id": "a", "prompt": "hi", "edges": []}],
        }
    )
    assert agent.conversation_completion_llm.model == "gpt-4.1-mini"


async def _model_the_node_asks_for(agent):
    """The model name LiteLLM is asked for when the start node speaks."""
    stream = AsyncMock()
    stream.__aiter__.return_value = []
    with patch("bolna.llms.litellm.acompletion", AsyncMock(return_value=stream)) as acompletion:
        llm = agent._conversation_llm_for(agent.get_node_by_id("greeting"))
        assert llm is not agent.llm
        async for _ in llm.generate_stream([{"role": "user", "content": "hi"}], meta_info={"sequence_id": 1}):
            pass
    return acompletion.call_args.kwargs["model"]


@pytest.mark.parametrize(
    "provider, model",
    [
        ("openrouter", "openrouter/openai/gpt-4o-mini"),
        ("groq", "groq/openai/gpt-oss-120b"),
        ("together", "together_ai/meta-llama/Llama-3.3-70B-Instruct-Turbo"),
        ("groq", "groq/llama-3.3-70b-versatile"),
    ],
)
async def test_a_node_that_only_sets_the_temperature_keeps_the_agents_model(provider, model):
    agent = _agent({"temperature": 0.1}, provider=provider, model=model)
    assert await _model_the_node_asks_for(agent) == model


@pytest.mark.parametrize("prefix", ["", "openrouter/"])
async def test_a_node_model_is_sent_whole_with_or_without_the_provider_prefix(prefix):
    agent = _agent(
        {"model": f"{prefix}anthropic/claude-haiku-4.5"}, provider="openrouter", model="openrouter/openai/gpt-4o-mini"
    )
    assert await _model_the_node_asks_for(agent) == "openrouter/anthropic/claude-haiku-4.5"


async def test_a_node_on_another_provider_names_its_model_in_full():
    agent = _agent(provider="azure", model="azure/gpt-4.1-mini", base_url="https://x.openai.azure.com")
    agent.config["node_llm_credentials"] = {"greeting": {"llm_key": "node-key"}}

    _, kwargs = agent._build_conversation_llm({"provider": "openrouter", "model": "openai/gpt-4o-mini"}, "greeting")
    assert kwargs["model"] == "openrouter/openai/gpt-4o-mini"

    # With no model named, the agent's own provider prefix must not follow it to the new provider.
    _, kwargs = agent._build_conversation_llm({"provider": "openrouter"}, "greeting")
    assert kwargs["model"] == "openrouter/gpt-4.1-mini"
