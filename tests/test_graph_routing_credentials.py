"""Routing runs on an LLM built from the same registry as the conversation model.

Routing reuses the conversation credentials only when it shares the conversation's provider;
otherwise it names a different provider and each LLM class resolves its own platform key. This
is what stops a Gemini conversation from lending its key to an OpenAI router (BOLNA-2536).
"""

import os
from unittest.mock import MagicMock, patch

import pytest

from bolna.agent_types.graph_agent import GraphAgent

PLATFORM_ENV = {
    "OPENAI_API_KEY": "platform-openai-key",
    "AZURE_OPENAI_API_KEY": "platform-azure-key",
    "AZURE_OPENAI_ENDPOINT": "https://platform.openai.azure.com",
    "GOOGLE_API_KEY": "platform-google-key",
}

REGISTRY_PROVIDERS = ["openai", "azure", "azure-openai", "google", "custom", "ola", "groq", "cohere", "anthropic"]


def _registry(store):
    def for_provider(name):
        def make(**kwargs):
            client = MagicMock()
            client.captured_kwargs = kwargs
            store.append((name, kwargs))
            return client

        return make

    return {p: for_provider(p) for p in REGISTRY_PROVIDERS}


def _build(env=None, **config_overrides):
    config = {
        "agent_information": "Test agent",
        "model": "gpt-4o-mini",
        "provider": "openai",
        "llm_key": "conv-key",
        "current_node_id": "start",
        "nodes": [{"id": "start", "prompt": "hi", "edges": []}],
    }
    config.update(config_overrides)

    aux_calls = []

    def aux_factory(**kwargs):
        aux_calls.append(kwargs)
        return MagicMock()

    with (
        patch.dict(os.environ, env if env is not None else PLATFORM_ENV, clear=True),
        patch("bolna.agent_types.graph_agent.SUPPORTED_LLM_PROVIDERS", _registry([])),
        patch("bolna.agent_types.graph_agent.OpenAiLLM", side_effect=aux_factory),
    ):
        agent = GraphAgent(config)
    return agent, aux_calls


def _routing_kwargs(agent):
    return agent.routing_llm.captured_kwargs


def test_openai_conversation_reuses_its_own_routing_key():
    agent, _ = _build(provider="openai")
    kw = _routing_kwargs(agent)
    assert kw["provider"] == "openai"
    assert kw["llm_key"] == "conv-key"
    assert kw["temperature"] == 0
    assert kw["max_tokens"] == 250


def test_gemini_conversation_routes_on_platform_openai_key():
    agent, _ = _build(provider="google", model="gemini-3.5-flash-lite")
    kw = _routing_kwargs(agent)
    assert kw["provider"] == "openai"
    assert "llm_key" not in kw  # the OpenAI router resolves its own OPENAI_API_KEY, not the Gemini key


def test_route_routing_to_conversation_runs_routing_on_gemini():
    agent, _ = _build(provider="google", model="gemini-3.5-flash-lite", route_routing_to_conversation=True)
    kw = _routing_kwargs(agent)
    assert kw["provider"] == "google"
    assert kw["model"] == "gemini-3.5-flash-lite"
    assert kw["llm_key"] == "conv-key"


def test_route_routing_to_conversation_reuses_azure_creds():
    agent, _ = _build(
        provider="azure",
        llm_key="conv-key",
        base_url="https://conv.openai.azure.com",
        api_version="2024-12-01-preview",
        route_routing_to_conversation=True,
    )
    kw = _routing_kwargs(agent)
    assert kw["provider"] == "azure"
    assert kw["llm_key"] == "conv-key"
    assert kw["base_url"] == "https://conv.openai.azure.com"


def test_explicit_azure_routing_with_openai_conversation_uses_platform_creds():
    agent, _ = _build(provider="openai", routing_provider="azure")
    kw = _routing_kwargs(agent)
    assert kw["provider"] == "azure"
    assert "llm_key" not in kw
    assert "base_url" not in kw


def test_injected_routing_credentials_reach_the_routing_client():
    agent, _ = _build(
        provider="google",
        model="gemini-3.7-flash",
        routing_provider="azure",
        routing_model="azure/gpt-4.1-mini",
        routing_llm_key="routing-azure-key",
        routing_base_url="https://routing.openai.azure.com",
        routing_api_version="2024-12-01-preview",
    )
    kw = _routing_kwargs(agent)
    assert kw["provider"] == "azure"
    assert kw["llm_key"] == "routing-azure-key"
    assert kw["base_url"] == "https://routing.openai.azure.com"
    assert kw["api_version"] == "2024-12-01-preview"


def test_route_routing_to_conversation_overrides_injected_routing_credentials():
    # A PTU swap resolves routing creds for the original provider, then flips the conversation onto its
    # own deployment and sets route_routing_to_conversation. Routing must follow the conversation's
    # (PTU) credentials, not the standalone ones resolved before the swap.
    agent, _ = _build(
        provider="azure",
        llm_key="ptu-conv-key",
        base_url="https://ptu.openai.azure.com",
        route_routing_to_conversation=True,
        routing_provider="azure",
        routing_llm_key="standalone-azure-key",
        routing_base_url="https://standalone.openai.azure.com",
    )
    kw = _routing_kwargs(agent)
    assert kw["llm_key"] == "ptu-conv-key"
    assert kw["base_url"] == "https://ptu.openai.azure.com"


def test_injected_routing_credentials_win_over_conversation_inheritance():
    # Same provider on both hops, but the caller supplied a distinct routing endpoint: use it, not the
    # conversation's, so a routing hop on a different deployment is not silently sent to the conv one.
    agent, _ = _build(
        provider="azure",
        llm_key="conv-key",
        base_url="https://conv.openai.azure.com",
        routing_provider="azure",
        routing_model="azure/gpt-4.1-mini",
        routing_llm_key="routing-azure-key",
        routing_base_url="https://routing.openai.azure.com",
    )
    kw = _routing_kwargs(agent)
    assert kw["llm_key"] == "routing-azure-key"
    assert kw["base_url"] == "https://routing.openai.azure.com"


def test_routing_forwards_service_tier_and_reasoning_effort():
    agent, _ = _build(
        provider="openai", routing_model="gpt-5.4-mini", service_tier="priority", routing_reasoning_effort="low"
    )
    kw = _routing_kwargs(agent)
    assert kw["service_tier"] == "priority"
    assert kw["reasoning_effort"] == "low"


OVERFLOW = {"provider": "openai", "model": "gpt-4.1-mini", "llm_key": "eu-key"}


def test_routing_following_the_conversation_takes_its_tier_and_overflow():
    agent, _ = _build(
        provider="azure",
        base_url="https://ptu.openai.azure.com",
        route_routing_to_conversation=True,
        service_tier="priority",
        overflow_llm=OVERFLOW,
    )
    kw = _routing_kwargs(agent)
    assert kw["service_tier"] == "priority"
    assert kw["overflow_llm"] == OVERFLOW


def test_azure_routing_on_its_own_deployment_takes_no_conversation_tier_or_overflow():
    # A swap kept routing on the agent's Azure deployment (explicit creds); the conversation's priority
    # tier and PTU overflow belong to the conversation's backend, not this one.
    agent, _ = _build(
        provider="openai",
        service_tier="priority",
        overflow_llm=OVERFLOW,
        routing_provider="azure",
        routing_model="azure/gpt-4.1-mini",
        routing_llm_key="standard-azure-key",
        routing_base_url="https://standard.openai.azure.com",
    )
    kw = _routing_kwargs(agent)
    assert kw["llm_key"] == "standard-azure-key"
    assert "service_tier" not in kw
    assert "overflow_llm" not in kw


def test_routing_on_another_provider_takes_no_conversation_tier_or_overflow():
    agent, _ = _build(provider="azure", service_tier="priority", overflow_llm=OVERFLOW, routing_provider="google")
    kw = _routing_kwargs(agent)
    assert "service_tier" not in kw
    assert "overflow_llm" not in kw


def test_gemini_conversation_aux_llm_uses_platform_openai_key():
    _, aux_calls = _build(provider="google", model="gemini-3.5-flash-lite")
    assert aux_calls, "aux OpenAiLLM was never constructed"
    assert all(call["llm_key"] == "platform-openai-key" for call in aux_calls)


def test_openai_conversation_aux_llm_reuses_its_own_key():
    _, aux_calls = _build(provider="openai")
    assert all(call["llm_key"] == "conv-key" for call in aux_calls)


# Real construction (no registry mock) for the paths whose behavior depends on the concrete LLM class.
REAL_AGENT_ENV = {
    "OPENAI_API_KEY": "plat",
    "GOOGLE_API_KEY": "gg",
    "AZURE_OPENAI_BASE_URL": "https://platform.openai.azure.com",
    "AZURE_OPENAI_API_KEY": "platform-azure-key",
}


def _real_agent(env=None, **overrides):
    config = {
        "agent_information": "Test agent",
        "model": "gpt-4o-mini",
        "provider": "openai",
        "llm_key": "conv-key",
        "current_node_id": "start",
        "nodes": [{"id": "start", "prompt": "hi", "edges": []}],
    }
    config.update(overrides)
    with patch.dict(os.environ, env if env is not None else REAL_AGENT_ENV, clear=True):
        return GraphAgent(config)


def test_custom_conversation_routes_on_its_own_endpoint():
    from bolna.llms import OpenAiLLM

    agent = _real_agent(provider="custom", base_url="https://box/v1", llm_key="ck", model="my-llama")
    assert agent.routing_provider == "custom"
    assert agent.routing_model == "my-llama"  # its endpoint has no gpt-4.1-mini
    assert isinstance(agent.routing_llm, OpenAiLLM)


def test_explicit_litellm_routing_prefixes_bare_model():
    from bolna.llms import LiteLLM

    agent = _real_agent(routing_provider="groq", routing_model="llama-3.3-70b-versatile")
    assert agent.routing_model == "groq/llama-3.3-70b-versatile"
    assert isinstance(agent.routing_llm, LiteLLM)


def test_already_prefixed_litellm_model_not_doubled():
    from bolna.llms import LiteLLM

    agent = _real_agent(routing_provider="groq", routing_model="groq/llama-3.3-70b-versatile")
    assert agent.routing_model == "groq/llama-3.3-70b-versatile"
    assert isinstance(agent.routing_llm, LiteLLM)


def test_anthropic_routing_uses_the_native_provider():
    # anthropic is a native provider now, so a bare claude model is not prefixed the way a
    # LiteLLM backend's would be, and routing builds the Messages-API client directly.
    from bolna.llms import AnthropicLLM

    agent = _real_agent(routing_provider="anthropic", routing_model="claude-3-5-sonnet", routing_llm_key="ant-key")
    assert agent.routing_model == "claude-3-5-sonnet"
    assert isinstance(agent.routing_llm, AnthropicLLM)


AZURE_ROUTING = {"routing_provider": "azure", "routing_model": "azure/gpt-4.1-mini"}
# What the runtime carries: an Azure key, and no endpoint to spend it against.
AZURE_KEY_ONLY_ENV = {
    "OPENAI_API_KEY": "plat",
    "GOOGLE_API_KEY": "gg",
    "AZURE_OPENAI_API_KEY": "platform-azure-key",
    "AZURE_OPENAI_BASE_URL": "https://platform.openai.azure.com",
}


def test_injected_azure_routing_creds_build_the_real_client_without_a_platform_endpoint():
    """The fix: a Gemini conversation with caller-resolved Azure routing creds routes ON Azure,
    even though the runtime env carries no AZURE_OPENAI_ENDPOINT (the production shape)."""
    from bolna.llms import AzureLLM

    agent = _real_agent(
        env=AZURE_KEY_ONLY_ENV,
        provider="google",
        model="gemini-3.7-flash",
        routing_llm_key="routing-azure-key",
        routing_base_url="https://routing.openai.azure.com",
        routing_api_version="2024-12-01-preview",
        **AZURE_ROUTING,
    )
    assert isinstance(agent.routing_llm, AzureLLM)
    assert agent.routing_provider == "azure"
    assert agent.routing_llm.llm_host == "routing.openai.azure.com"


def test_azure_routing_without_resolvable_creds_surfaces_the_error():
    # No silent default: an Azure routing hop the caller could not resolve credentials for raises,
    # rather than quietly routing on a different provider.
    with pytest.raises(Exception):
        _real_agent(env=AZURE_KEY_ONLY_ENV, provider="google", model="gemini-3.7-flash", **AZURE_ROUTING)
