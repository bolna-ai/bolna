"""A customer's endpoint gets the key it was given or a placeholder, never OPENAI_API_KEY."""

import pytest

from bolna.agent_types.graph_agent import GraphAgent
from bolna.constants import NO_API_KEY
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
