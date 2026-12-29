"""A knowledge-base agent answers from its knowledge base when its rag_config lists no used_sources.

Only the platform fills used_sources in, at call time. A config that names its vector ids directly
left None in the agent's rag_config, so every retrieval that found context failed while matching
it to a source, and the agent answered without the knowledge base on every turn.
"""

from unittest.mock import patch

import pytest
from aiohttp import web

from bolna.agent_types.knowledgebase_agent import KnowledgeBaseAgent
from bolna.helpers.rag_service_client import RAGServiceClient
from bolna.llms.types import LLMStreamChunk

PROMPT = "You are a support agent."
DOCUMENTS = {
    "faq": "Refunds reach the original card within five working days.",
    "pricing": "The Pro plan costs 999 rupees a month.",
}


@pytest.fixture
async def rag_queries():
    """A stand-in rag-proxy-server that answers from the first collection asked for; yields the queries it got."""
    queries = []

    async def query(request):
        body = await request.json()
        queries.append(body)
        collection = body["collections"][0]
        document = {"text": DOCUMENTS[collection], "score": 0.82, "metadata": {"collection_id": collection}}
        return web.json_response({"documents": [document], "total_retrieved": 1, "query_time_ms": 4.0})

    app = web.Application()
    app.router.add_post("/conversation/query", query)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    client = RAGServiceClient(f"http://127.0.0.1:{runner.addresses[0][1]}")
    with patch(
        "bolna.agent_types.knowledgebase_agent.RAGServiceClientSingleton.get_client",
        side_effect=lambda _url: client,
    ):
        yield queries
    await client.close()
    await runner.cleanup()


class _RecordingLLM:
    """Stands in for the conversation LLM: keeps the messages it was asked to answer."""

    def __init__(self):
        self.messages = None

    async def generate_stream(self, messages, synthesize=True, meta_info=None):
        self.messages = messages
        yield LLMStreamChunk(data="Within five working days.", end_of_stream=True)


async def _reply(rag_config):
    agent = KnowledgeBaseAgent(
        {"provider": "openai", "model": "gpt-4.1-mini", "prompt": PROMPT, "rag_config": rag_config}
    )
    agent.llm = _RecordingLLM()
    messages = [{"role": "system", "content": PROMPT}, {"role": "user", "content": "When will I get my refund?"}]
    meta_info = {"sequence_id": 3}
    chunks = [chunk async for chunk in agent.generate(messages, meta_info=meta_info)]
    return agent.llm.messages, chunks, meta_info


@pytest.mark.parametrize(
    "rag_config, collections",
    [
        ({"vector_store": {"provider": "lancedb", "provider_config": {"vector_id": "faq"}}}, ["faq"]),
        (
            {"vector_store": {"provider": "lancedb", "provider_config": {"vector_ids": ["faq", "pricing"]}}},
            ["faq", "pricing"],
        ),
        (
            {"vector_store": {"provider": "lancedb", "provider_config": {"vector_id": "faq"}}, "used_sources": None},
            ["faq"],
        ),
    ],
    ids=["vector-id", "vector-ids", "null-used-sources"],
)
async def test_a_reply_uses_the_knowledge_base_without_listed_sources(rag_queries, rag_config, collections):
    llm_messages, chunks, meta_info = await _reply(rag_config)

    assert rag_queries[0]["collections"] == collections
    assert llm_messages[0]["content"].startswith(PROMPT)
    assert DOCUMENTS["faq"] in llm_messages[0]["content"]
    assert chunks[0] == {"messages": llm_messages}
    rag_info = meta_info["llm_metadata"]["rag_info"]
    assert rag_info["all_sources"] == []
    retrieval = rag_info["context_retrieval"]
    assert retrieval["status"] == "success"
    assert retrieval["retrieved_sources"] == []
    assert [(c["text"], c["score"]) for c in retrieval["contexts"]] == [(DOCUMENTS["faq"], 0.82)]
    assert meta_info["rag_latency"]["sequence_id"] == 3
    assert meta_info["rag_latency"]["results_count"] == 1


async def test_listed_sources_still_name_the_source_a_context_came_from(rag_queries):
    faq = {"rag_id": "rag-1", "vector_id": "faq", "source": "refunds.pdf"}
    pricing = {"rag_id": "rag-2", "vector_id": "pricing", "source": "plans.pdf"}
    rag_config = {
        "vector_store": {"provider": "lancedb", "provider_config": {"vector_id": "unused"}},
        "used_sources": [faq, pricing],
    }

    llm_messages, _, meta_info = await _reply(rag_config)

    assert rag_queries[0]["collections"] == ["faq", "pricing"]
    assert DOCUMENTS["faq"] in llm_messages[0]["content"]
    rag_info = meta_info["llm_metadata"]["rag_info"]
    assert rag_info["all_sources"] == [faq, pricing]
    retrieval = rag_info["context_retrieval"]
    assert retrieval["retrieved_sources"] == [faq]
    assert (retrieval["contexts"][0]["rag_id"], retrieval["contexts"][0]["source"]) == ("rag-1", "refunds.pdf")
