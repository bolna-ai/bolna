"""An agent whose knowledge base is looked up before each reply and given to the model as a tool result."""

import asyncio
import json
from unittest.mock import MagicMock, patch

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from bolna.agent_manager.task_manager import TaskManager
from bolna.agent_types.graph_agent import GraphAgent
from bolna.agent_types.knowledgebase_agent import KnowledgeBaseAgent
from bolna.constants import KNOWLEDGE_BASE_TOOL_DEFINITION
from bolna.helpers.knowledge_lookup import KnowledgeLookup, lookup_tool_params, recent_messages
from bolna.llms.gemini_llm import GeminiLLM
from bolna.llms.openai_llm import OpenAiLLM
from bolna.llms.types import FunctionCallPayload, LLMStreamChunk
from bolna.prompts import KNOWLEDGE_LOOKUP_RULES
from tests.test_llm_verbosity_passthrough import _llm_agent_config, _task_config

RAG_CONFIG = {
    "retrieval": "lookup",
    "vector_store": {"provider": "lancedb", "provider_config": {"vector_ids": ["kb-1"]}},
    "used_sources": [{"rag_id": "r-1", "vector_id": "kb-1", "source": "prices.pdf"}],
}
BOOKING_TOOL = {
    "type": "function",
    "function": {"name": "book_visit", "parameters": {"type": "object", "properties": {}, "required": []}},
}
SYSTEM = {"role": "system", "content": "You sell garden sheds."}
CALL = [
    SYSTEM,
    {"role": "assistant", "content": "Hello, how can I help?"},
    {"role": "user", "content": "How much is the small shed?"},
]
PASSAGES = "Context 1:\nThe small shed costs 400.\n\nContext 2:\nDelivery takes a week.\n"


@pytest.fixture
async def search_service(monkeypatch):
    """A search service that records what it is asked. Set `status` or `delay` to make it fail."""
    service = MagicMock(asked=[], keys=[], status=200, delay=0)

    async def search(request):
        service.asked.append(await request.json())
        service.keys.append(request.headers.get("Authorization"))
        await asyncio.sleep(service.delay)
        passages = [
            {"kb_id": "kb-1", "position": 0, "text": "The small shed costs 400.", "score": 0.9},
            {"kb_id": "kb-1", "position": 7, "text": "Delivery takes a week.", "score": 0.4},
        ]
        return web.json_response({"passages": passages, "milliseconds": {"total": 12.0}}, status=service.status)

    app = web.Application()
    app.router.add_post("/v1/search", search)
    server = TestServer(app)
    await server.start_server()
    monkeypatch.setenv("KNOWLEDGE_SEARCH_URL", str(server.make_url("")))
    monkeypatch.setenv("KNOWLEDGE_SEARCH_KEY", "secret")
    yield service
    if KnowledgeLookup._session:
        await KnowledgeLookup._session.close()
    KnowledgeLookup._session = None
    await server.close()


class ScriptedLLM:
    """Answers each request with the next scripted chunks and keeps the requests."""

    def __init__(self, *replies, tools=(BOOKING_TOOL, KNOWLEDGE_BASE_TOOL_DEFINITION)):
        self.replies, self.tools, self.requests = list(replies), list(tools), []

    def invalidate_response_chain(self):
        pass

    async def generate_stream(self, messages, tool_choice=None, tools=None, **kwargs):
        self.requests.append({"messages": messages, "tool_choice": tool_choice, "tools": tools})
        for chunk in self.replies.pop(0):
            yield chunk


def says(text, **counts):
    return [LLMStreamChunk(data=text), LLMStreamChunk(data="", end_of_stream=True, **counts)]


def calls_lookup(query, after_saying=None, **counts):
    call = {
        "id": "own-1",
        "type": "function",
        "function": {"name": "knowledge_base", "arguments": json.dumps({"query": query})},
    }
    payload = FunctionCallPayload(
        called_fun="knowledge_base",
        model_response=[call],
        tool_call_id="own-1",
        textual_response=after_saying,
        arguments={"query": query},
    )
    return [
        LLMStreamChunk(data=payload, is_function_call=True, **counts),
        LLMStreamChunk(data="", end_of_stream=True, **counts),
    ]


def kb_agent(llm):
    agent = KnowledgeBaseAgent(
        {"model": "gpt-4.1-mini", "provider": "openai", "llm_key": "k", "rag_config": RAG_CONFIG}
    )
    agent.llm = llm
    return agent


async def reply(agent, messages):
    meta_info = {"sequence_id": 3}
    chunks = [c async for c in agent.generate(messages, meta_info=meta_info, synthesize=True)]
    return [c for c in chunks if isinstance(c, LLMStreamChunk)], meta_info


def spoken(chunks):
    return "".join(c.data for c in chunks if isinstance(c.data, str))


async def test_the_result_follows_the_callers_words_as_a_finished_tool_call(search_service):
    llm = ScriptedLLM(says("It costs 400."))
    chunks, meta_info = await reply(kb_agent(llm), CALL)

    assert spoken(chunks) == "It costs 400."
    assert llm.requests[0]["messages"] == [
        {"role": "system", "content": f"You sell garden sheds.\n\n{KNOWLEDGE_LOOKUP_RULES}"},
        *CALL[1:],
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_kb",
                    "type": "function",
                    "function": {"name": "knowledge_base", "arguments": '{"query": "How much is the small shed?"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_kb", "content": PASSAGES},
    ]
    assert search_service.keys == ["Bearer secret"]
    assert search_service.asked == [
        {
            "latest": "How much is the small shed?",
            "earlier": [{"speaker": "agent", "text": "Hello, how can I help?"}],
            "kb_ids": ["kb-1"],
        }
    ]
    found = meta_info["llm_metadata"]["rag_info"]["context_retrieval"]
    assert found["contexts"][0] == {
        "text": "The small shed costs 400.",
        "score": 0.9,
        "vector_id": "kb-1",
        "rag_id": "r-1",
        "source": "prices.pdf",
    }
    assert found["retrieved_sources"] == RAG_CONFIG["used_sources"]
    assert meta_info["rag_latency"]["sequence_id"] == 3
    assert meta_info["rag_latency"]["results_count"] == 2


async def test_a_tool_follow_up_and_a_silent_caller_reuse_the_result(search_service):
    booking = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "b-1", "function": {"name": "book_visit"}}]},
        {"role": "tool", "tool_call_id": "b-1", "content": "booked"},
    ]
    silence = {"role": "user", "content": "[silence] User was silent", "exclude_from_transcript": True}
    llm = ScriptedLLM(says("One moment."), says("Booked."), says("Are you there?"))
    agent = kb_agent(llm)
    for messages in (CALL, CALL + booking, [*CALL, {"role": "assistant", "content": "Booked."}, silence]):
        await reply(agent, messages)

    assert len(search_service.asked) == 1
    lookup = llm.requests[0]["messages"][3:5]
    assert llm.requests[1]["messages"][3:] == [*lookup, *booking]
    assert llm.requests[2]["messages"][3:] == [*lookup, {"role": "assistant", "content": "Booked."}, silence]


async def test_an_opening_with_no_caller_words_is_not_searched(search_service):
    llm = ScriptedLLM(says("Hello."))
    await reply(kb_agent(llm), [SYSTEM, {"role": "user", "content": "Start.", "exclude_from_transcript": True}])

    assert search_service.asked == []
    assert [m["role"] for m in llm.requests[0]["messages"]] == ["system", "user"]


@pytest.mark.parametrize("fault", [{"status": 502}, {"delay": 0.3}])
async def test_a_failed_search_still_gets_a_reply_and_is_tried_again(search_service, monkeypatch, fault):
    monkeypatch.setattr("bolna.helpers.knowledge_lookup.SEARCH_TIMEOUT", aiohttp.ClientTimeout(total=0.1))
    search_service.configure_mock(**fault)
    llm = ScriptedLLM(says("Let me check."), says("It costs 400."))
    agent = kb_agent(llm)
    chunks, meta_info = await reply(agent, CALL)

    assert spoken(chunks) == "Let me check."
    assert llm.requests[0]["messages"][-1]["content"] == "The search did not return anything."
    assert meta_info["llm_metadata"]["rag_info"]["context_retrieval"]["status"] == "error"

    search_service.configure_mock(status=200, delay=0)
    await reply(agent, CALL)
    assert llm.requests[1]["messages"][-1]["content"] == PASSAGES


async def test_the_models_own_call_in_place_of_a_reply_is_answered(search_service):
    llm = ScriptedLLM(calls_lookup("shed colours", input_tokens=100, output_tokens=9), says("Green.", input_tokens=150))
    chunks, _ = await reply(kb_agent(llm), CALL)

    assert spoken(chunks) == "Green."
    assert not any(c.is_function_call for c in chunks)
    assert chunks[-1].input_tokens == 250
    assert search_service.asked[1] == {
        "latest": "shed colours",
        "earlier": [
            {"speaker": "agent", "text": "Hello, how can I help?"},
            {"speaker": "caller", "text": "How much is the small shed?"},
        ],
        "kb_ids": ["kb-1"],
    }
    own_call, own_result = llm.requests[1]["messages"][-2:]
    assert own_call["tool_calls"][0]["id"] == own_result["tool_call_id"] == "own-1"
    assert own_result["content"] == PASSAGES
    assert llm.requests[1]["tools"] == [BOOKING_TOOL]


async def test_an_agent_without_other_tools_must_speak_after_its_own_call(search_service):
    llm = ScriptedLLM(calls_lookup("colours"), says("Green."), tools=[KNOWLEDGE_BASE_TOOL_DEFINITION])
    await reply(kb_agent(llm), CALL)

    assert (llm.requests[1]["tool_choice"], llm.requests[1]["tools"]) == ("none", None)


async def test_the_models_own_call_after_a_reply_is_dropped(search_service):
    spoke = LLMStreamChunk(data="It costs 400.", end_of_stream=True)
    llm = ScriptedLLM([spoke, *calls_lookup("price", after_saying="It costs 400.", input_tokens=100)])
    chunks, _ = await reply(kb_agent(llm), CALL)

    assert spoken(chunks) == "It costs 400."
    assert not any(c.is_function_call for c in chunks)
    assert chunks[-1].input_tokens == 100
    assert len(llm.requests) == len(search_service.asked) == 1


async def test_a_chained_request_resends_the_callers_words(search_service):
    llm = OpenAiLLM(model="gpt-5-mini", llm_key="k", use_responses_api=True)
    llm.previous_response_id = "resp_1"
    lookup = KnowledgeLookup()
    messages, _ = await lookup.add_result(CALL, ["kb-1"])
    sent = []

    async def generate_stream(messages, **kwargs):
        sent.extend(llm._build_responses_input(messages)[1])
        yield LLMStreamChunk(data="It costs 400.", end_of_stream=True)

    with patch.object(llm, "generate_stream", generate_stream):
        [chunk async for chunk in lookup.stream(llm, messages, ["kb-1"])]

    assert [item.get("content") or item["type"] for item in sent] == [
        "You sell garden sheds.",
        "Hello, how can I help?",
        "How much is the small shed?",
        "function_call",
        "function_call_output",
    ]


@pytest.mark.parametrize(
    "model, signature", [("gemini-3-flash", b"skip_thought_signature_validator"), ("gemini-2.5-flash", None)]
)
async def test_gemini_3_accepts_a_call_it_did_not_make(search_service, model, signature):
    messages, _ = await KnowledgeLookup().add_result(CALL, ["kb-1"])
    _, history = GeminiLLM(model=model, llm_key="k")._prepare_history(messages)

    assert history[-2].parts[0].function_call.name == "knowledge_base"
    assert history[-2].parts[0].thought_signature == signature
    assert history[-1].parts[0].function_response.response == {"result": PASSAGES}


def graph_agent(llm, current_node_id, **config):
    nodes = [
        {"id": "sell", "prompt": "Sell the shed.", "rag_config": RAG_CONFIG, "edges": []},
        {"id": "bye", "prompt": "Say goodbye.", "edges": []},
    ]
    config = {"agent_information": "t", "model": "m", "current_node_id": current_node_id, "nodes": nodes, **config}
    with (
        patch("bolna.agent_types.graph_agent.SUPPORTED_LLM_PROVIDERS", {"openai": MagicMock(return_value=llm)}),
        patch("bolna.agent_types.graph_agent.OpenAiLLM", return_value=MagicMock()),
    ):
        return GraphAgent(config)


async def test_a_graph_node_looks_up_its_own_knowledge_base(search_service):
    llm = ScriptedLLM(says("It costs 400."))
    chunks, meta_info = await reply(graph_agent(llm, "sell"), CALL)

    system, *rest = llm.requests[0]["messages"]
    assert system["content"].endswith(f"Sell the shed.\n\n{KNOWLEDGE_LOOKUP_RULES}\n\n## Conversation History")
    assert rest[:2] == CALL[1:]
    assert [m["role"] for m in rest[2:]] == ["assistant", "tool"]
    assert meta_info["rag_latency"]["results_count"] == 2


async def test_a_graph_nodes_own_lookup_call_never_reaches_the_call_loop(search_service):
    llm = ScriptedLLM(calls_lookup("colours"), says("Green."))
    chunks, _ = await reply(graph_agent(llm, "sell"), CALL)

    assert spoken(chunks) == "Green."
    assert not any(c.is_function_call for c in chunks)


async def test_a_graph_node_without_a_knowledge_base_is_left_alone(search_service):
    llm = ScriptedLLM(says("Goodbye."))
    await reply(graph_agent(llm, "bye"), CALL)

    assert search_service.asked == []
    assert llm.requests[0]["messages"][0]["content"].endswith("Say goodbye.\n\n## Conversation History")
    assert llm.requests[0]["messages"][1:] == CALL[1:]


def test_the_tool_is_offered_only_where_there_is_a_knowledge_base():
    today = {**RAG_CONFIG, "retrieval": None}
    nodes = [{"id": "sell", "rag_config": RAG_CONFIG}, {"id": "bye"}]
    assert lookup_tool_params({"rag_config": RAG_CONFIG}) == {}
    assert lookup_tool_params({"nodes": nodes}) == {"scope": "node", "nodes": ["sell"]}
    assert lookup_tool_params({"rag_config": today, "nodes": nodes}) == {}
    assert lookup_tool_params({"rag_config": today}) is None
    assert lookup_tool_params({}) is None


async def test_the_call_offers_the_tool_beside_the_agents_own():
    config = _task_config(_llm_agent_config(rag_config=RAG_CONFIG))
    config["tools_config"]["llm_agent"]["agent_type"] = "knowledgebase_agent"
    config["tools_config"]["api_tools"] = {
        "tools": [BOOKING_TOOL],
        "tools_params": {"book_visit": {"url": "https://a.b"}},
    }
    with patch("bolna.agent_manager.task_manager.KnowledgeBaseAgent") as built:
        TaskManager("agent", 0, config, MagicMock())
    api_tools = built.call_args.args[0]["api_tools"]
    assert api_tools["tools"] == [BOOKING_TOOL, KNOWLEDGE_BASE_TOOL_DEFINITION]
    assert api_tools["tools_params"] == {"book_visit": {"url": "https://a.b"}, "knowledge_base": {}}


def test_a_cut_history_never_opens_on_a_tool_result():
    history = [{"role": "user"}, {"role": "assistant"}, {"role": "tool"}, {"role": "tool"}, {"role": "user"}]
    assert recent_messages(history, 2) == history[1:]
    assert recent_messages(history, 1) == history[4:]
    assert recent_messages(history, 9) == history
