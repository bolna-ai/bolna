"""A customer's endpoint gets the key it was given or a placeholder, never an environment key."""

import pytest

from bolna.agent_types.graph_agent import GraphAgent
from bolna.constants import NO_API_KEY
from bolna.helpers.function_calling_helpers import environment_key
from bolna.llms import BedrockLLM
from bolna.llms.litellm import LiteLLM
from bolna.llms.openai_llm import OpenAiLLM
from bolna.synthesizer.openai_synthesizer import OPENAISynthesizer

BASE_URL = "https://llm.customer.example.com/v1"
PLATFORM_KEY = "platform-openai-key"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", PLATFORM_KEY)


def _custom_graph_agent(llm_key):
    node = {"id": "start", "node_type": "llm", "prompt": "Help the caller.", "edges": []}
    return GraphAgent(
        {
            "agent_information": "Test agent.",
            "provider": "custom",
            "model": "qwen3-8b",
            "current_node_id": "start",
            "nodes": [node],
            "llm_key": llm_key,
            "base_url": BASE_URL,
        }
    )


@pytest.mark.parametrize("llm_key", [None, ""])
def test_a_custom_llm_without_a_key_gets_the_placeholder(llm_key):
    llm = OpenAiLLM(model="qwen3-8b", provider="custom", base_url=BASE_URL, llm_key=llm_key)
    assert llm.async_client.api_key == NO_API_KEY


def test_a_custom_llm_gets_the_key_it_was_given():
    llm = OpenAiLLM(model="qwen3-8b", provider="custom", base_url=BASE_URL, llm_key="customer-key")
    assert llm.async_client.api_key == "customer-key"


def test_openai_without_a_key_still_runs_on_the_env_key():
    assert OpenAiLLM(model="gpt-4o-mini").async_client.api_key == PLATFORM_KEY


@pytest.mark.parametrize("llm_key", [None, ""])
def test_no_graph_agent_client_sends_the_env_key_to_a_custom_endpoint(llm_key):
    agent = _custom_graph_agent(llm_key)
    for llm in (agent.llm, agent.conversation_completion_llm, agent.routing_llm):
        assert str(llm.async_client.base_url).rstrip("/") == BASE_URL
        assert llm.async_client.api_key == NO_API_KEY


def test_an_openai_synthesizer_on_an_endpoint_never_gets_the_env_key():
    synth = OPENAISynthesizer(voice="voice-1", model="tts-model", endpoint="https://tts.customer.example.com/v1")
    assert synth.async_client.api_key == NO_API_KEY


@pytest.mark.parametrize(
    "url, gets_key",
    [
        (None, True),
        ("https://api.openai.com/v1", True),
        ("https://api.openai.com/v1/../v2?x=1", True),
        ("https://proxy.internal.example:4000/v1", True),
        ("https://api.openai.com@llm.customer.example.com/v1", False),
        ("http://api.openai.com/v1", False),
        ("https://api.openai.com:8443/v1", False),
        (BASE_URL, False),
        ("not a url", False),
    ],
)
def test_an_environment_key_goes_only_to_its_own_origins(url, gets_key):
    key = environment_key("env-key", url, "https://api.openai.com/v1", "https://proxy.internal.example:4000")
    assert key == ("env-key" if gets_key else NO_API_KEY)


@pytest.mark.parametrize("base_url, key", [(BASE_URL, NO_API_KEY), ("https://api.openai.com/v1", PLATFORM_KEY)])
def test_openai_sends_the_env_key_only_to_its_own_api(base_url, key):
    assert OpenAiLLM(model="gpt-4o-mini", provider="openai", base_url=base_url).async_client.api_key == key


@pytest.mark.parametrize(
    "base_url, env_base, key",
    [
        (BASE_URL, None, NO_API_KEY),
        ("https://openrouter.ai/api/v1/chat/completions", None, "litellm-env-key"),
        (BASE_URL, BASE_URL, "litellm-env-key"),
    ],
)
def test_litellm_sends_an_env_key_only_to_the_provider_or_the_env_endpoint(monkeypatch, base_url, env_base, key):
    monkeypatch.setenv("LITELLM_MODEL_API_KEY", "litellm-env-key")
    if env_base:
        monkeypatch.setenv("LITELLM_MODEL_API_BASE", env_base)
    llm = LiteLLM(model="openrouter/openai/gpt-4o", provider="openrouter", base_url=base_url)
    assert llm.model_args["api_key"] == key


def test_litellm_without_an_endpoint_leaves_the_key_to_the_provider_default(monkeypatch):
    monkeypatch.delenv("LITELLM_MODEL_API_KEY", raising=False)
    monkeypatch.delenv("LITELLM_MODEL_API_BASE", raising=False)
    assert "api_key" not in LiteLLM(model="anthropic/claude-haiku-4.5", provider="anthropic").model_args


@pytest.mark.parametrize("base_url, key", [(BASE_URL, NO_API_KEY), (None, "platform-bedrock-key")])
def test_bedrock_sends_the_env_key_only_to_bedrock(monkeypatch, base_url, key):
    monkeypatch.setenv("BEDROCK_API_KEY", "platform-bedrock-key")
    llm = BedrockLLM(model="bedrock/gpt-5.6-luna", provider="bedrock", base_url=base_url)
    assert llm.async_client.api_key == key
