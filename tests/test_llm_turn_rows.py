"""Each LLM generation's latency row describes that generation.

A tool-call follow-up runs on a copy of its parent's meta_info, so it reported the parent's start time and had no
row until it finished (none at all when cancelled). A row's ASR turn was read when generation finished, after the
caller may have started a new turn, and its response text went to whichever row was last. A graph node on its own
model was labelled with the agent's.
"""

import asyncio
import os
import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bolna.agent_manager.models import ComponentLatencies
from bolna.agent_manager.task_manager import TaskManager
from bolna.agent_types.graph_agent import GraphAgent
from bolna.constants import NODE_LLM_MODEL
from bolna.llms.types import LatencyData, LLMStreamChunk

CALL_START_S = 1_000.0
AGENT_MODEL = "gpt-4.1-mini"


def row_task_manager(asr_turn=5):
    tm = TaskManager.__new__(TaskManager)
    tm.conversation_start_init_ts = CALL_START_S * 1000
    tm.llm_latencies = ComponentLatencies()
    tm.llm_config = {"model": AGENT_MODEL}
    tm.tools = {"transcriber": SimpleNamespace(turn_counter=asr_turn)}
    return tm


def rows_for(tm, sequence_id):
    return [row for row in tm.llm_latencies.turn_latencies if row.get("sequence_id") == sequence_id]


# ------------------------------------------------------------------ tool-call follow-ups


@pytest.mark.asyncio
async def test_a_follow_up_records_its_own_start_not_its_parents():
    tm = row_task_manager()
    parent = {"sequence_id": 3, "turn_id": 3, "llm_start_time": CALL_START_S + 10}
    tm.llm_latencies.turn_latencies.append({"sequence_id": 3, "llm_start_ms": 10_000})
    followup = {**parent, "sequence_id": 4, "turn_id": 4}  # spawned from a copy of the parent's meta_info
    tm._TaskManager__do_llm_generation = AsyncMock()

    with patch("time.time", return_value=CALL_START_S + 25):
        await tm.generate_followup([], followup, "synthesizer", should_trigger_function_call=True)

    [stub] = rows_for(tm, 4)
    assert stub["llm_start_ms"] == 25_000
    assert followup["llm_start_time"] == CALL_START_S + 25
    tm._TaskManager__do_llm_generation.assert_awaited_once_with(
        [], followup, "synthesizer", should_trigger_function_call=True
    )


@pytest.mark.asyncio
async def test_a_cancelled_follow_up_stamps_its_own_row():
    tm = row_task_manager()
    tm.llm_latencies.turn_latencies.append({"sequence_id": 3, "llm_start_ms": 10_000, "total_stream_duration_ms": 900})
    followup = {"sequence_id": 4, "turn_id": 4, "llm_start_time": CALL_START_S + 10}
    tm._TaskManager__do_llm_generation = AsyncMock(side_effect=asyncio.CancelledError)

    with patch("time.time", return_value=CALL_START_S + 31):
        with pytest.raises(asyncio.CancelledError):
            await tm.generate_followup([], followup, "synthesizer")

    [stub] = rows_for(tm, 4)
    assert stub["cancelled_at_ms"] == 31_000
    assert "cancelled_at_ms" not in rows_for(tm, 3)[0]


# ------------------------------------------------------------------ joins


def test_the_row_keeps_the_asr_turn_its_call_started_on():
    tm = row_task_manager(asr_turn=5)
    meta_info = {"sequence_id": 7, "turn_id": 7, "llm_start_time": CALL_START_S + 3}
    tm._append_eager_llm_stub(meta_info)
    tm.tools["transcriber"].turn_counter = 6  # the caller spoke again while the reply was generating

    latency_dict = {"sequence_id": 7}
    tm._stamp_llm_latency_dict(latency_dict, meta_info, 10, 5, 0, 0)

    assert latency_dict["asr_turn_id"] == 5


def test_a_row_without_a_stub_reads_the_live_asr_turn():
    tm = row_task_manager(asr_turn=6)
    latency_dict = {"sequence_id": 9}
    tm._stamp_llm_latency_dict(latency_dict, {"sequence_id": 9}, None, None, None, None)

    assert latency_dict["asr_turn_id"] == 6


def streaming_task_manager(generate):
    tm = row_task_manager()
    tm.hangup_triggered = False
    tm.conversation_ended = False
    tm.stream = True
    tm.turn_based_conversation = False
    tm.language = "en"
    tm.tools.update(
        {"input": MagicMock(reset_response_heard_by_user=MagicMock()), "llm_agent": MagicMock(generate=generate)}
    )
    tm._inject_language_instruction = lambda messages: messages
    tm.prompt_transcript_due = lambda speculative=False: False
    tm.language_lock_reminder_due = lambda: False
    tm._TaskManager__process_stop_words = lambda data, meta_info: data
    tm._TaskManager__store_into_history = MagicMock()
    return tm


@pytest.mark.asyncio
async def test_the_response_text_lands_on_its_own_row():
    async def generate(messages, synthesize, meta_info):
        latency = LatencyData(sequence_id=4, first_token_latency_ms=400.0)
        yield LLMStreamChunk(data="Your refund is approved.", end_of_stream=True, latency=latency)

    tm = streaming_task_manager(generate)

    async def newer_turn_starts(*args, **kwargs):
        tm._append_eager_llm_stub({"sequence_id": 5, "turn_id": 5, "llm_start_time": time.time()})

    tm._handle_llm_output = AsyncMock(side_effect=newer_turn_starts)
    meta_info = {"llm_start_time": time.time(), "sequence_id": 4, "turn_id": 4, "_non_fatal_errors": []}
    tm._append_eager_llm_stub(meta_info)

    await tm._TaskManager__do_llm_generation_impl([{"role": "user", "content": "hi"}], meta_info, "synthesizer")

    assert rows_for(tm, 4)[-1]["response_text"] == "Your refund is approved."
    assert "response_text" not in rows_for(tm, 5)[0]


# ------------------------------------------------------------------ model label


def test_a_graph_node_on_its_own_model_is_labelled_with_it():
    tm = row_task_manager()
    meta_info = {"sequence_id": 2, NODE_LLM_MODEL: "gpt-5"}
    tm._append_eager_llm_stub(meta_info)
    latency_dict = {"sequence_id": 2}

    tm._stamp_llm_latency_dict(latency_dict, meta_info, None, None, None, None)

    assert latency_dict["model"] == "gpt-5"
    assert rows_for(tm, 2)[0]["model"] == "gpt-5"


def test_the_agents_model_labels_a_turn_its_own_llm_served():
    tm = row_task_manager()
    latency_dict = {"sequence_id": 2}
    tm._stamp_llm_latency_dict(latency_dict, {"sequence_id": 2, NODE_LLM_MODEL: None}, None, None, None, None)

    assert latency_dict["model"] == AGENT_MODEL


def test_a_cancelled_node_turn_is_labelled_with_the_nodes_model():
    tm = row_task_manager()
    meta_info = {"sequence_id": 2, "llm_start_time": CALL_START_S + 1}
    tm._append_eager_llm_stub(meta_info)  # before the graph agent picked the node
    meta_info[NODE_LLM_MODEL] = "gpt-5"

    tm.stamp_llm_cancelled(meta_info)

    assert rows_for(tm, 2)[0]["model"] == "gpt-5"


def logged_response_model(meta_info):
    tm = row_task_manager()
    tm.task_id = 1
    tm.run_id = "run"
    tm._stage_assistant_history = MagicMock()
    tm.conversation_history = MagicMock()
    with patch("bolna.agent_manager.task_manager.convert_to_request_log") as log:
        tm._TaskManager__store_into_history(meta_info, [], "reply", input_tokens=10, output_tokens=2)
    return log.call_args.kwargs["model"]


def test_a_node_turns_response_row_names_the_nodes_model():
    # Billing reads token counts by this row's model, so the agent's name priced the node's tokens wrongly.
    assert logged_response_model({"sequence_id": 2, NODE_LLM_MODEL: "gpt-5"}) == "gpt-5"


def test_an_agent_turns_response_row_names_the_agents_model():
    assert logged_response_model({"sequence_id": 2, NODE_LLM_MODEL: None}) == AGENT_MODEL


def fallback_task_manager():
    tm = row_task_manager()
    tm.fallback_recorder = MagicMock()
    tm.kwargs = {}
    return tm


def test_a_node_that_fails_over_labels_the_turn_with_the_model_that_answered():
    tm = fallback_task_manager()
    meta_info = {NODE_LLM_MODEL: "gpt-5"}
    entry = SimpleNamespace(provider="azure", model="azure/gpt-4.1-mini", config=None)

    with patch("bolna.agent_manager.task_manager.is_provider_fault", return_value=False):
        tm._TaskManager__on_llm_fallback(ValueError("boom"), entry, meta_info, {"provider": "openai", "model": "gpt-5"})

    assert tm.llm_model_label(meta_info) == "azure/gpt-4.1-mini"


def test_a_node_that_fails_back_to_the_agents_model_labels_the_turn_with_it():
    tm = fallback_task_manager()
    meta_info = {NODE_LLM_MODEL: "gpt-5"}
    own = {"llm_config": {"model": AGENT_MODEL}, "meters": (None, None), "llm_key": None}
    entry = SimpleNamespace(provider="openai", model=AGENT_MODEL, config=own)

    with patch("bolna.agent_manager.task_manager.is_provider_fault", return_value=False):
        tm._TaskManager__on_llm_fallback(ValueError("boom"), entry, meta_info, {"provider": "openai", "model": "gpt-5"})

    assert tm.llm_model_label(meta_info) == AGENT_MODEL


ENV = {
    "OPENAI_API_KEY": "platform-openai-key",
    "AZURE_OPENAI_BASE_URL": "https://platform.openai.azure.com",
    "AZURE_OPENAI_API_KEY": "platform-azure-key",
}


def streaming_client(**kwargs):
    client = MagicMock()

    async def generate_stream(messages, **kw):
        yield {"data": "spoken", "end_of_llm_stream": True}

    client.generate_stream = generate_stream
    return client


@contextmanager
def graph_agent(node):
    config = {
        "agent_information": "Test agent",
        "model": AGENT_MODEL,
        "provider": "openai",
        "llm_key": "conv-key",
        "current_node_id": node["id"],
        "nodes": [node],
    }
    # Held for the whole test: a client built after the patches lifted would be a real one.
    with (
        patch.dict(os.environ, ENV, clear=True),
        patch("bolna.agent_types.graph_agent.SUPPORTED_LLM_PROVIDERS", {"openai": streaming_client}),
        patch("bolna.agent_types.graph_agent.OpenAiLLM", side_effect=lambda **kw: MagicMock()),
    ):
        agent = GraphAgent(config)
        agent._base_url_validated = True
        agent._should_hold_for_first_delivery = MagicMock(return_value=False)
        agent._build_messages = AsyncMock(return_value=[{"role": "user", "content": "hi"}])
        agent._get_tool_choice_for_node = MagicMock(return_value=None)
        agent._tools_for_node = MagicMock(return_value=[])
        agent.decide_next_node_with_functions = AsyncMock(return_value=(None, None, 0.0, None, None, None, None, None))
        yield agent


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [False, True])
async def test_the_graph_agent_names_the_model_its_node_ran_on(cached):
    node = {"id": "n1", "node_type": "llm", "prompt": "hi", "edges": [], "llm_config": {"model": "gpt-5"}}
    with graph_agent(node) as agent:
        if not cached:
            agent._conversation_llm_cache.clear()
            agent.conversation_llm_models.clear()
        meta_info = {}
        [chunk async for chunk in agent.generate([{"role": "user", "content": "hi"}], meta_info=meta_info)]

    assert meta_info[NODE_LLM_MODEL] == "gpt-5"


@pytest.mark.asyncio
async def test_a_follow_up_on_a_node_without_its_own_model_drops_the_inherited_label():
    node = {"id": "n1", "node_type": "llm", "prompt": "hi", "edges": []}
    with graph_agent(node) as agent:
        agent.llm.generate_stream = streaming_client().generate_stream
        meta_info = {NODE_LLM_MODEL: "gpt-5"}  # copied from a parent turn on another node
        [chunk async for chunk in agent.generate([{"role": "user", "content": "hi"}], meta_info=meta_info)]

    assert meta_info[NODE_LLM_MODEL] is None
