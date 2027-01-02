"""An agent whose knowledge base is looked up before each reply and given to the model as a tool result."""

import asyncio
import copy
import json
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from bolna.agent_manager.task_manager import TaskManager
from bolna.agent_types.graph_agent import GraphAgent
from bolna.agent_types.knowledgebase_agent import KnowledgeBaseAgent
from bolna.constants import KNOWLEDGE_BASE_TOOL_DEFINITION
from bolna.helpers.knowledge_lookup import KnowledgeLookup, KnowledgeSearchClient, recent_messages
from bolna.helpers.rag_service_client import FAILURE_THRESHOLD, RAGContext, RAGResponse
from bolna.llms.gemini_llm import GeminiLLM
from bolna.llms.openai_llm import OpenAiLLM
from bolna.llms.types import FunctionCallPayload, LatencyData, LLMStreamChunk
from bolna.models import KnowledgeAgentConfig
from bolna.prompts import KNOWLEDGE_LOOKUP_RULES
from tests.test_llm_verbosity_passthrough import _llm_agent_config, _task_config

RAG_CLIENT = "bolna.helpers.rag_service_client.RAGServiceClientSingleton"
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
TODAY = {key: value for key, value in RAG_CONFIG.items() if key != "retrieval"}
CALL = [
    SYSTEM,
    {"role": "assistant", "content": "Hello, how can I help?"},
    {"role": "user", "content": "How much is the small shed?"},
]
PASSAGES = "Context 1:\nThe small shed costs 400.\n\nContext 2:\nDelivery takes a week.\n"


@pytest.fixture
async def search_service(monkeypatch):
    """A search service that records what it is asked. Set `status`, `delay` or `answer` to make it fail."""
    service = MagicMock(asked=[], keys=[], status=200, delay=0, answer=None)

    async def search(request):
        service.asked.append(await request.json())
        service.keys.append(request.headers.get("Authorization"))
        await asyncio.sleep(service.delay)
        passages = [
            {"kb_id": "kb-1", "position": 0, "text": "The small shed costs 400.", "score": 0.9},
            {"kb_id": "kb-1", "position": 7, "text": "Delivery takes a week.", "score": 0.4},
        ]
        answer = service.answer or {"passages": passages, "milliseconds": {"total": 12.0}}
        return web.json_response(answer, status=service.status)

    app = web.Application()
    app.router.add_post("/v1/search", search)
    server = TestServer(app)
    await server.start_server()
    monkeypatch.setenv("KNOWLEDGE_SEARCH_URL", str(server.make_url("")))
    monkeypatch.setenv("KNOWLEDGE_SEARCH_KEY", "secret")
    service.client = KnowledgeSearchClient.shared()
    yield service
    await service.client.close()
    await server.close()


class ScriptedLLM:
    """Answers each request with the next scripted chunks and keeps the requests."""

    def __init__(self, *replies, tools=(BOOKING_TOOL, KNOWLEDGE_BASE_TOOL_DEFINITION)):
        self.replies, self.tools, self.requests = list(replies), list(tools), []

    def restart_response_chain(self):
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


def kb_agent(llm, rag_config=RAG_CONFIG):
    agent = KnowledgeBaseAgent(
        {"model": "gpt-4.1-mini", "provider": "openai", "llm_key": "k", "rag_config": rag_config}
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
            "message_category": "engine_tool_call",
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


@pytest.mark.parametrize(
    "fault",
    [
        {"status": 502},
        {"delay": 0.3},
        {"answer": {"detail": "moved"}},
        {"answer": {"passages": [{"kb_id": "kb-1", "text": None, "score": 1}], "milliseconds": {}}},
    ],
)
async def test_a_failed_search_still_gets_a_reply_and_is_tried_again(search_service, fault):
    search_service.client.timeout = aiohttp.ClientTimeout(total=0.1)
    search_service.configure_mock(**fault)
    llm = ScriptedLLM(says("Let me check."), says("It costs 400."))
    agent = kb_agent(llm)
    chunks, meta_info = await reply(agent, CALL)

    assert spoken(chunks) == "Let me check."
    assert llm.requests[0]["messages"][-1]["content"] == "The search did not return anything."
    assert meta_info["llm_metadata"]["rag_info"]["context_retrieval"]["status"] == "error"

    search_service.configure_mock(status=200, delay=0, answer=None)
    await reply(agent, CALL)
    assert llm.requests[1]["messages"][-1]["content"] == PASSAGES


async def test_a_refused_search_does_not_log_the_key(search_service, caplog):
    search_service.configure_mock(status=401)
    await KnowledgeLookup().add_result(CALL, ["kb-1"], 50)

    assert "ClientResponseError 401" in caplog.text
    assert "secret" not in caplog.text


async def test_a_service_that_is_down_is_left_alone_until_it_answers_again(search_service):
    search_service.configure_mock(status=503)
    for _ in range(FAILURE_THRESHOLD + 2):
        await KnowledgeLookup().add_result(CALL, ["kb-1"], 50)
    assert len(search_service.asked) == FAILURE_THRESHOLD

    # The wait is over and the one search let through is refused: a service that refuses is up.
    search_service.client.breaker.last_failure_time = 0
    search_service.configure_mock(status=422)
    for _ in range(FAILURE_THRESHOLD + 1):
        await KnowledgeLookup().add_result(CALL, ["kb-1"], 50)
    assert len(search_service.asked) == 2 * FAILURE_THRESHOLD + 1

    search_service.configure_mock(status=200)
    messages, _ = await KnowledgeLookup().add_result(CALL, ["kb-1"], 50)
    assert messages[-1]["content"] == PASSAGES


async def test_a_follow_up_on_a_long_call_searches_once_with_the_whole_call(search_service):
    turns = [{"role": role, "content": f"{role} {n}"} for n in range(40) for role in ("assistant", "user")]
    booking = [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "b-1", "function": {"name": "book_visit"}}]},
        {"role": "tool", "tool_call_id": "b-1", "content": "booked"},
    ]
    llm = ScriptedLLM(says("One moment."), says("Booked."))
    agent = kb_agent(llm)
    await reply(agent, [SYSTEM, *turns])
    await reply(agent, [SYSTEM, *turns, *booking])

    assert len(search_service.asked) == 1
    assert len(search_service.asked[0]["earlier"]) == len(turns) - 1
    system, *rest = llm.requests[1]["messages"]
    assert rest[:-4] == turns[-47:]
    assert rest[-2:] == booking


async def test_the_models_own_call_in_place_of_a_reply_is_answered(search_service):
    second = says("Green.", input_tokens=150, latency=LatencyData(first_token_latency_ms=200))
    llm = ScriptedLLM(calls_lookup("shed colours", input_tokens=100, output_tokens=9), second)
    chunks, _ = await reply(kb_agent(llm), CALL)

    assert spoken(chunks) == "Green."
    assert not any(c.is_function_call for c in chunks)
    assert chunks[-1].input_tokens == 250
    assert chunks[-1].latency.first_token_latency_ms > 200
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


async def test_a_second_call_beside_the_models_own_is_not_left_without_a_result(search_service):
    first = calls_lookup("colours")
    first[0].data.model_response.append({"id": "b-1", "type": "function", "function": {"name": "book_visit"}})
    llm = ScriptedLLM(first, says("Green."))
    await reply(kb_agent(llm), CALL)

    assert [call["id"] for call in llm.requests[1]["messages"][-2]["tool_calls"]] == ["own-1"]


@pytest.mark.parametrize("said_before, repeated_after", [(True, False), (True, True), (False, True)])
async def test_the_models_own_call_after_a_reply_is_dropped(search_service, said_before, repeated_after):
    spoke = [LLMStreamChunk(data="It costs 400.", end_of_stream=True)] if said_before else []
    filler = LLMStreamChunk(data="Just a moment.", end_of_stream=True, function_name="knowledge_base")
    call, last = calls_lookup("price", after_saying="It costs 400.", input_tokens=100)
    last.data = "It costs 400." if repeated_after else ""
    llm = ScriptedLLM([*spoke, filler, call, last])
    chunks, _ = await reply(kb_agent(llm), CALL)

    assert spoken(chunks) == "It costs 400."
    assert not any(c.is_function_call for c in chunks)
    assert chunks[-1].input_tokens == 100
    assert len(llm.requests) == len(search_service.asked) == 1


async def test_a_request_on_a_chain_is_sent_in_full_and_still_says_what_the_caller_heard(search_service):
    llm = OpenAiLLM(model="gpt-5-mini", llm_key="k", use_responses_api=True)
    llm.previous_response_id = "resp_1"
    llm.set_interruption_hint("Hello, how")
    lookup = KnowledgeLookup()
    messages, _ = await lookup.add_result(CALL, ["kb-1"], 50)
    sent = []

    async def generate_stream(messages, **kwargs):
        sent.extend(llm._build_responses_input(messages)[1])
        yield LLMStreamChunk(data="It costs 400.", end_of_stream=True)

    with patch.object(llm, "generate_stream", generate_stream):
        [chunk async for chunk in lookup.stream(llm, messages, ["kb-1"])]

    assert [item.get("content") or item["type"] for item in sent] == [
        "You sell garden sheds.",
        "Hello, how can I help?",
        '[Your previous response was interrupted. The user only heard: "Hello, how". Adapt accordingly.]',
        "How much is the small shed?",
        "function_call",
        "function_call_output",
    ]


@pytest.mark.parametrize(
    "model, signature", [("gemini-3-flash", b"skip_thought_signature_validator"), ("gemini-2.5-flash", None)]
)
async def test_only_the_engines_own_call_is_signed_for_gemini_3(search_service, model, signature):
    booking = {"id": "b-1", "type": "function", "function": {"name": "book_visit", "arguments": "{}"}}
    past = [{"role": "assistant", "content": None, "tool_calls": [booking]}, {"role": "tool", "tool_call_id": "b-1"}]
    messages, _ = await KnowledgeLookup().add_result([*past, *CALL], ["kb-1"], 50)
    _, history = GeminiLLM(model=model, llm_key="k")._prepare_history(messages)

    assert history[-2].parts[0].function_call.name == "knowledge_base"
    assert history[-2].parts[0].thought_signature == signature
    assert history[-1].parts[0].function_response.response == {"result": PASSAGES}
    assert history[0].parts[0].function_call.name == "book_visit"
    assert history[0].parts[0].thought_signature is None


def graph_agent(llm, current_node_id, sell_with=RAG_CONFIG, **config):
    nodes = [
        {"id": "sell", "prompt": "Sell the shed.", "rag_config": sell_with, "edges": []},
        {"id": "old", "prompt": "Talk about old sheds.", "rag_config": TODAY, "edges": []},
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


def test_a_node_is_offered_the_tool_only_when_it_looks_up():
    agent = graph_agent(MagicMock(tools=[BOOKING_TOOL, KNOWLEDGE_BASE_TOOL_DEFINITION], api_params={}), "sell")
    offered = {}
    for agent.current_node_id in ("sell", "old", "bye"):
        offered[agent.current_node_id] = agent._tools_for_node(agent.get_node_by_id(agent.current_node_id))
    assert offered == {"sell": None, "old": [BOOKING_TOOL], "bye": [BOOKING_TOOL]}


@pytest.mark.parametrize(
    "agent",
    [
        lambda llm: kb_agent(llm, TODAY),
        lambda llm: graph_agent(llm, "sell", sell_with=TODAY),
        lambda llm: graph_agent(llm, "old"),
    ],
    ids=["knowledge base", "graph", "node of a graph that looks up elsewhere"],
)
async def test_without_the_setting_the_knowledge_stays_in_the_prompt(search_service, agent):
    rag_service = MagicMock(
        query_for_conversation=AsyncMock(return_value=RAGResponse([RAGContext("It costs 400.", 0.9)], 1, 0.0)),
        format_context_for_prompt=AsyncMock(return_value="It costs 400."),
    )
    llm = ScriptedLLM(says("It costs 400."))
    with patch(f"{RAG_CLIENT}.get_client", AsyncMock(return_value=rag_service)):
        await reply(agent(llm), CALL)

    assert search_service.asked == []
    rag_service.query_for_conversation.assert_awaited_once()
    messages = llm.requests[0]["messages"]
    assert "It costs 400." in "".join(m["content"] for m in messages)
    assert KNOWLEDGE_LOOKUP_RULES not in messages[0]["content"]
    assert not any(m.get("tool_calls") for m in messages)


def built_agent_config(agent_type, tool, rag_config=RAG_CONFIG):
    """The config the call gives its agent when the customer's own tool is `tool`."""
    config = _task_config(_llm_agent_config(rag_config=copy.deepcopy(rag_config)))
    config["tools_config"]["llm_agent"]["agent_type"] = agent_type
    name = tool["function"]["name"]
    config["tools_config"]["api_tools"] = {"tools": [tool], "tools_params": {name: {"url": "https://a.b"}}}
    with patch("bolna.agent_manager.task_manager.KnowledgeBaseAgent") as built:
        manager = TaskManager("agent", 0, config, MagicMock())
    return built.call_args.args[0] if built.call_args else {"api_tools": manager.kwargs["api_tools"]}


async def test_the_call_offers_the_tool_beside_the_agents_own():
    api_tools = built_agent_config("knowledgebase_agent", BOOKING_TOOL)["api_tools"]
    assert api_tools["tools"] == [BOOKING_TOOL, KNOWLEDGE_BASE_TOOL_DEFINITION]
    assert api_tools["tools_params"] == {"book_visit": {"url": "https://a.b"}, "knowledge_base": {}}


@pytest.mark.parametrize("agent_type, rag_config", [("knowledgebase_agent", TODAY), ("simple_llm_agent", RAG_CONFIG)])
async def test_the_call_offers_the_tool_to_no_other_agent(agent_type, rag_config):
    assert built_agent_config(agent_type, BOOKING_TOOL, rag_config)["api_tools"]["tools"] == [BOOKING_TOOL]


async def test_an_agents_own_tool_of_that_name_is_kept_and_the_lookup_turned_off():
    own = {"type": "function", "function": {"name": "knowledge_base", "parameters": {}}}
    config = built_agent_config("knowledgebase_agent", own)
    assert config["api_tools"] == {"tools": [own], "tools_params": {"knowledge_base": {"url": "https://a.b"}}}
    assert config["rag_config"] == TODAY


def test_a_misspelt_setting_is_refused():
    assert KnowledgeAgentConfig(rag_config=RAG_CONFIG).rag_config == RAG_CONFIG
    with pytest.raises(ValueError, match="look_up"):
        KnowledgeAgentConfig(rag_config={**RAG_CONFIG, "retrieval": "look_up"})


def test_a_cut_history_never_opens_on_a_tool_result():
    history = [{"role": "user"}, {"role": "assistant"}, {"role": "tool"}, {"role": "tool"}, {"role": "user"}]
    assert recent_messages(history, 2) == history[1:]
    assert recent_messages(history, 1) == history[4:]
    assert recent_messages(history, 9) == history
