"""Each call queries the RAG server it was given, whichever call the process served first."""

import pytest

from bolna.agent_types.knowledgebase_agent import KnowledgeBaseAgent
from bolna.helpers.rag_service_client import RAGServiceClientSingleton


@pytest.fixture(autouse=True)
async def no_clients():
    await RAGServiceClientSingleton.close_client()
    yield
    await RAGServiceClientSingleton.close_client()


async def test_a_client_is_shared_per_server():
    first = await RAGServiceClientSingleton.get_client("http://one")
    second = await RAGServiceClientSingleton.get_client("http://two")
    assert (first.base_url, second.base_url) == ("http://one", "http://two")
    assert await RAGServiceClientSingleton.get_client("http://one") is first


def test_the_agent_uses_the_url_it_was_given(monkeypatch):
    monkeypatch.setenv("RAG_SERVER_URL", "http://env")
    config = {"model": "gpt-4.1-mini", "provider": "openai", "llm_key": "k"}
    assert KnowledgeBaseAgent({**config, "rag_server_url": "http://call"}).rag_server_url == "http://call"
    assert KnowledgeBaseAgent(config).rag_server_url == "http://env"
