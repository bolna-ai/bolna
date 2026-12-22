"""The OpenAI transcriber and Azure LLM send an environment key only to the provider's or the environment's own host."""

import pytest

from bolna.constants import NO_API_KEY
from bolna.llms.azure_llm import AzureLLM
from bolna.transcriber.openai_transcriber import OpenAITranscriber


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    monkeypatch.setenv("OPENAI_API_KEY_EU", "env-key-eu")
    monkeypatch.delenv("OPENAI_REALTIME_HOST", raising=False)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "env-azure")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://ours.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_BASE_URL", "https://ours-too.openai.azure.com")


def _transcriber_key(**kwargs):
    return OpenAITranscriber("web_based_call", **kwargs).api_key


@pytest.mark.parametrize(
    "kwargs, key",
    [
        ({}, "env-key"),
        ({"transcriber_host": "in.api.openai.com"}, "env-key"),
        ({"transcriber_host": "us.api.openai.com"}, "env-key"),
        ({"transcriber_host": "eu.api.openai.com"}, "env-key-eu"),
        ({"transcriber_host": "asr.example"}, NO_API_KEY),
        ({"transcriber_host": "eu.asr.example"}, NO_API_KEY),
        ({"transcriber_host": "api.openai.com@asr.example"}, NO_API_KEY),
        ({"transcriber_host": "asr.example", "transcriber_key": "own"}, "own"),
    ],
)
def test_transcriber_key_follows_the_host(kwargs, key):
    assert _transcriber_key(**kwargs) == key


def test_a_host_from_the_environment_gets_the_environment_key(monkeypatch):
    monkeypatch.setenv("OPENAI_REALTIME_HOST", "proxy.example:8443")
    assert _transcriber_key() == "env-key"


@pytest.mark.parametrize(
    "kwargs, key",
    [
        ({}, "env-azure"),
        ({"base_url": "https://ours.openai.azure.com"}, "env-azure"),
        ({"base_url": "https://ours-too.openai.azure.com/"}, "env-azure"),
        ({"base_url": "https://other.openai.azure.com"}, NO_API_KEY),
        ({"base_url": "https://other.openai.azure.com", "llm_key": None}, NO_API_KEY),
        ({"base_url": "https://other.openai.azure.com", "llm_key": "own"}, "own"),
    ],
)
def test_azure_key_follows_the_endpoint(kwargs, key):
    assert AzureLLM(model="gpt-4.1-mini", **kwargs).async_client.api_key == key
