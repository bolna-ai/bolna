"""The knowledge base agent's history window never opens on a tool result.

It sends the system prompt and the last 49 messages. A cut between a tool call and its result left a
tool message with no matching tool_calls, which the LLM API rejects, and the call ended.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bolna.agent_types.knowledgebase_agent import KnowledgeBaseAgent
from bolna.helpers.rag_service_client import RAGContext, RAGResponse

WINDOW = 50


def _turns(count):
    return [{"role": "user" if i % 2 else "assistant", "content": f"message {i}"} for i in range(count)]


def _tool_call(results):
    ids = [f"call-{i}" for i in range(results)]
    calls = [{"id": id_, "type": "function", "function": {"name": "lookup", "arguments": "{}"}} for id_ in ids]
    return [
        {"role": "assistant", "content": None, "tool_calls": calls},
        *({"role": "tool", "tool_call_id": id_, "content": "ok"} for id_ in ids),
    ]


async def _messages_sent(history):
    sent = []

    async def generate_stream(messages, **kwargs):
        sent.extend(messages)
        yield "reply"

    agent = KnowledgeBaseAgent.__new__(KnowledgeBaseAgent)
    agent.config = {}
    agent.rag_config = {"collections": ["col-1"], "used_sources": []}
    agent.rag_server_url = "http://rag"
    agent.llm = SimpleNamespace(generate_stream=generate_stream)
    response = RAGResponse(
        contexts=[RAGContext(text="Refunds take 5 days.", score=0.9, metadata={})], total_results=1, processing_time=0.0
    )
    client = MagicMock(
        query_for_conversation=AsyncMock(return_value=response), format_context_for_prompt=AsyncMock(return_value="ctx")
    )
    with patch(
        "bolna.agent_types.knowledgebase_agent.RAGServiceClientSingleton.get_client", AsyncMock(return_value=client)
    ):
        async for _ in agent.generate(history, meta_info={}):
            pass
    return sent


@pytest.mark.parametrize("results, cut_on_result", [(1, 1), (3, 1), (3, 2), (3, 3)])
async def test_a_cut_on_a_tool_result_keeps_its_tool_call(results, cut_on_result):
    call = _tool_call(results)
    later = _turns(WINDOW - 1 - (results - cut_on_result + 1))
    history = [{"role": "system", "content": "PROMPT"}, *_turns(10), *call, *later]

    sent = await _messages_sent(history)

    assert sent[0]["role"] == "system"
    assert sent[1:] == [*call, *later]


@pytest.mark.parametrize("later", [WINDOW - 3, WINDOW - 1])
async def test_a_cut_elsewhere_keeps_the_window_size(later):
    history = [{"role": "system", "content": "PROMPT"}, *_turns(10), *_tool_call(1), *_turns(later)]

    sent = await _messages_sent(history)

    assert len(sent) == WINDOW
    assert sent[1:] == history[-(WINDOW - 1) :]
