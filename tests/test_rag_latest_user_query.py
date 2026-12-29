"""RAG queries on follow-up tool turns must search with the caller's latest message, not the tool result.

After a tool call, TaskManager invokes __do_llm_generation with a history ending in
assistant(tool_calls) -> tool(result). Searching the knowledge base with messages[-1] sent the
tool's JSON payload to RAG and dropped the knowledge-base context for the caller's question.
"""

from unittest.mock import AsyncMock, MagicMock, patch

from bolna.agent_types.graph_agent import GraphAgent
from bolna.agent_types.knowledgebase_agent import KnowledgeBaseAgent
from bolna.enums import ChatRole
from bolna.helpers.conversation_history import latest_user_message
from bolna.helpers.rag_service_client import RAGContext, RAGResponse


def _rag_client():
    client = MagicMock()
    client.query_for_conversation = AsyncMock(
        return_value=RAGResponse(
            contexts=[RAGContext(text="Cleaning is $90.", score=0.92, metadata={"collection_id": "col-1"})],
            total_results=1,
            processing_time=0.01,
            total_query_time_ms=10.0,
            server_processing_time_ms=5.0,
        )
    )
    client.format_context_for_prompt = AsyncMock(return_value="Cleaning is $90.")
    return client


def _graph_agent():
    node = {
        "id": "booking",
        "node_type": "llm",
        "prompt": "Answer booking and pricing questions.",
        "rag_config": {"vector_store": {"provider_config": {"vector_ids": ["col-1"]}}},
        "edges": [],
    }
    cfg = {
        "agent_information": "Clinic assistant",
        "model": "gpt-4o-mini",
        "current_node_id": "booking",
        "nodes": [node],
    }
    with (
        patch("bolna.agent_types.graph_agent.SUPPORTED_LLM_PROVIDERS", {"openai": MagicMock(return_value=MagicMock())}),
        patch("bolna.agent_types.graph_agent.OpenAiLLM", return_value=MagicMock()),
    ):
        return GraphAgent(cfg)


def _kb_agent():
    cfg = {
        "agent_information": "Clinic assistant",
        "model": "gpt-4o-mini",
        "rag_config": {
            "vector_store": {"provider_config": {"vector_ids": ["col-1"]}},
            "used_sources": [{"vector_id": "col-1", "rag_id": "rag-1", "source": "pricing.pdf"}],
        },
    }
    with (
        patch(
            "bolna.agent_types.knowledgebase_agent.SUPPORTED_LLM_PROVIDERS",
            {"openai": MagicMock(return_value=MagicMock())},
        ),
        patch("bolna.agent_types.knowledgebase_agent.OpenAiLLM", return_value=MagicMock()),
        patch("bolna.agent_types.knowledgebase_agent.AzureLLM", return_value=MagicMock()),
    ):
        return KnowledgeBaseAgent(cfg)


def test_latest_user_message_walks_past_tool_calls_and_results():
    history = [
        {"role": "user", "content": "Is Dr Rao free on Friday, and how much is a cleaning?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function"}]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"status": "success", "slots": ["10:00", "15:30"]}'},
    ]
    assert latest_user_message(history) == "Is Dr Rao free on Friday, and how much is a cleaning?"


def test_latest_user_message_picks_most_recent_caller_turn():
    history = [
        {"role": ChatRole.USER, "content": "What are your hours?"},
        {"role": ChatRole.ASSISTANT, "content": "9 AM to 5 PM."},
        {"role": ChatRole.USER, "content": "How much is a cleaning?"},
        {"role": ChatRole.ASSISTANT, "content": None, "tool_calls": [{"id": "call_2"}]},
        {"role": ChatRole.TOOL, "tool_call_id": "call_2", "content": '{"ok": true}'},
    ]
    assert latest_user_message(history) == "How much is a cleaning?"


def test_latest_user_message_skips_excluded_silence_nudge():
    history = [
        {"role": "user", "content": "What is the deductible?"},
        {"role": "assistant", "content": "Let me check that for you."},
        {"role": "user", "content": "[silence] User was silent for 12.0 seconds", "exclude_from_transcript": True},
    ]
    assert latest_user_message(history) == "What is the deductible?"


def test_latest_user_message_handles_empty_missing_and_none_content():
    assert latest_user_message(None) == ""
    assert latest_user_message([]) == ""
    no_user = [{"role": "system", "content": "Prompt"}, {"role": "assistant", "content": "Hello!"}]
    assert latest_user_message(no_user) == ""
    assert latest_user_message([{"role": "user", "content": None}]) == ""


async def test_graph_agent_queries_rag_with_caller_message_after_tool_call():
    agent = _graph_agent()
    client = _rag_client()
    history = [
        {"role": "user", "content": "Is Dr Rao free on Friday, and how much is a cleaning?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function"}]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"status": "success", "slots": ["10:00", "15:30"]}'},
    ]

    with patch("bolna.agent_types.graph_agent.RAGServiceClientSingleton.get_client", AsyncMock(return_value=client)):
        messages = await agent._build_messages(history, meta_info={"sequence_id": 2})

    client.query_for_conversation.assert_awaited_once()
    assert client.query_for_conversation.call_args.kwargs["query"] == (
        "Is Dr Rao free on Friday, and how much is a cleaning?"
    )
    assert any("Cleaning is $90." in m.get("content", "") for m in messages if m.get("role") == "system")


async def test_knowledgebase_agent_queries_rag_with_caller_message_after_tool_call():
    agent = _kb_agent()
    client = _rag_client()
    history = [
        {"role": "system", "content": "You are a helpful clinic assistant."},
        {"role": "user", "content": "Is Dr Rao free on Friday, and how much is a cleaning?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function"}]},
        {"role": "tool", "tool_call_id": "call_1", "content": '{"status": "success", "slots": ["10:00", "15:30"]}'},
    ]

    with patch(
        "bolna.agent_types.knowledgebase_agent.RAGServiceClientSingleton.get_client", AsyncMock(return_value=client)
    ):
        final_messages, metadata = await agent._add_rag_context(history)

    client.query_for_conversation.assert_awaited_once()
    assert client.query_for_conversation.call_args.kwargs["query"] == (
        "Is Dr Rao free on Friday, and how much is a cleaning?"
    )
    assert metadata["status"] == "success"
    assert "Cleaning is $90." in final_messages[0]["content"]
