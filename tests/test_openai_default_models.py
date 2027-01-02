"""The OpenAI models bolna picks on its own, and the request shape they need.

OpenAI stops gpt-4.1-mini, gpt-4o and gpt-4o-mini on 14 January 2027. Their replacement is a reasoning model, so the
non-streaming call has to send an effort and leave temperature out, and still ask for JSON where the caller parses it.
"""

import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bolna.agent_manager.task_manager import TaskManager
from bolna.agent_types.graph_agent import GraphAgent
from bolna.agent_types.knowledgebase_agent import KnowledgeBaseAgent
from bolna.constants import LLM_DEFAULT_CONFIGS, MODEL_REASONING_EFFORT_MAP
from bolna.helpers.language_detector import LanguageDetector
from bolna.llms.openai_llm import OpenAiLLM
from bolna.prompts import SUMMARIZATION_PROMPT

REPLACEMENT = "gpt-6-luna"
ENV = {
    "OPENAI_API_KEY": "k",
    "AZURE_OPENAI_API_KEY": "k",
    "AZURE_OPENAI_BASE_URL": "https://platform.openai.azure.com",
}


@pytest.fixture(autouse=True)
def platform_env():
    with patch.dict(os.environ, ENV, clear=True):
        yield


def _answering(llm, content="{}"):
    """Stub the client with one answer; returns the mock that records what was sent."""
    message = SimpleNamespace(message=SimpleNamespace(content=content))
    llm.async_client = MagicMock()
    llm.async_client.chat.completions.create = AsyncMock(return_value=SimpleNamespace(choices=[message], usage=None))
    return llm.async_client.chat.completions.create


def _graph_agent(**overrides):
    return GraphAgent(
        {
            "agent_information": "Test agent",
            "model": "gpt-5.4-mini",
            "provider": "openai",
            "current_node_id": "start",
            "nodes": [{"id": "start", "prompt": "hi", "edges": []}],
            **overrides,
        }
    )


def _followup_llm(task_type, kwargs=None, **llm_config):
    """The LLM a post-call task is given, for an agent configured with llm_config."""
    tm = TaskManager.__new__(TaskManager)
    tm.task_config = {"task_type": task_type, "tools_config": {"llm_agent": {}}}
    tm.kwargs = kwargs or {}
    tm.language = "en"
    config = {"model": "gpt-5", "provider": "openai", "max_tokens": 100, "temperature": 0.1, **llm_config}
    return tm._TaskManager__setup_llm(config, task_id=1)


class TestGenerateRequestShape:
    @pytest.mark.parametrize("model, effort", [(REPLACEMENT, "none"), ("gpt-5", "minimal"), ("gpt-6-astra", "low")])
    async def test_a_reasoning_model_gets_its_effort_and_no_temperature(self, model, effort):
        llm = OpenAiLLM(model=model)
        create = _answering(llm)
        await llm.generate([{"role": "user", "content": "hi"}])
        assert create.call_args.kwargs["reasoning_effort"] == effort
        assert "temperature" not in create.call_args.kwargs

    async def test_other_models_stay_deterministic_and_get_no_effort(self):
        llm = OpenAiLLM(model="gpt-4.1-mini")
        create = _answering(llm)
        await llm.generate([{"role": "user", "content": "hi"}])
        assert create.call_args.kwargs["temperature"] == 0.0
        assert "reasoning_effort" not in create.call_args.kwargs

    @pytest.mark.parametrize("request_json, expected", [(True, "json_object"), (False, "text")])
    async def test_json_mode_follows_the_request(self, request_json, expected):
        llm = OpenAiLLM(model=REPLACEMENT)
        create = _answering(llm)
        await llm.generate([{"role": "user", "content": "Reply in JSON"}], request_json=request_json)
        assert create.call_args.kwargs["response_format"] == {"type": expected}


class TestDefaults:
    def test_post_call_tasks(self):
        assert LLM_DEFAULT_CONFIGS["summarization"]["model"] == REPLACEMENT
        assert LLM_DEFAULT_CONFIGS["extraction"]["model"] == REPLACEMENT

    async def test_language_detection(self):
        detector = LanguageDetector({"language_detection_turns": 1})
        create = _answering(detector._llm, json.dumps({"dominant_language": "hi"}))
        await detector.collect_transcript("namaste")
        await detector._task
        assert create.call_args.kwargs["model"] == REPLACEMENT
        assert create.call_args.kwargs["response_format"] == {"type": "json_object"}
        assert detector.dominant_language == "hi"

    def test_openai_routing(self):
        assert _graph_agent().routing_model == REPLACEMENT

    def test_azure_routing_keeps_its_deployment(self):
        """Azure retires models on its own dates, and the name has to be a deployment the account already has."""
        agent = _graph_agent(routing_provider="azure", routing_base_url=ENV["AZURE_OPENAI_BASE_URL"])
        assert agent.routing_model == "gpt-4.1-mini"

    def test_the_routing_override_still_wins(self, monkeypatch):
        monkeypatch.setenv("DEFAULT_ROUTING_MODEL_OPENAI", "gpt-5.4-mini")
        assert _graph_agent().routing_model == "gpt-5.4-mini"

    @pytest.mark.parametrize("source", ["agent", "node", "env"])
    def test_an_effort_saved_for_another_model_does_not_break_routing(self, source, monkeypatch):
        """gpt-4.1-mini ignored it. The config check passes 'minimal' on a gpt-5 agent, but the new default rejects it."""
        node = {"id": "start", "prompt": "hi", "edges": []}
        overrides = {"model": "gpt-5", "nodes": [node]}
        if source == "agent":
            overrides["routing_reasoning_effort"] = "minimal"
        elif source == "node":
            node["routing_reasoning_effort"] = "minimal"
        else:
            monkeypatch.setenv("GPT5_ROUTING_REASONING_EFFORT", "minimal")
        llm, model, effort = _graph_agent(**overrides)._routing_llm_for(node)
        assert (model, effort) == (REPLACEMENT, "low")
        assert llm.model_args["reasoning_effort"] == "low"

    @pytest.mark.parametrize("effort", ["none", "high"])
    def test_an_effort_the_default_router_accepts_is_kept(self, effort):
        agent = _graph_agent(routing_reasoning_effort=effort)
        assert agent.routing_llm.model_args["reasoning_effort"] == effort

    def test_agents_configured_without_a_model(self):
        assert _graph_agent(model=None).conversation_completion_llm.model == REPLACEMENT
        assert KnowledgeBaseAgent({"provider": "openai"}).llm.model == REPLACEMENT


# Extraction at 'none' leaves out dates the call agreed on.
POST_CALL_EFFORT = {"summarization": "none", "extraction": "low"}


class TestPostCallTasks:
    @pytest.mark.parametrize("task_type", ["summarization", "extraction"])
    @pytest.mark.parametrize("configured", ["minimal", "high"])
    def test_the_agents_effort_does_not_follow_the_model_swap(self, task_type, configured):
        """It was chosen for the configured model; the replacement rejects 'minimal' outright."""
        llm = _followup_llm(task_type, reasoning_effort=configured)
        accepted = [effort.value for effort in MODEL_REASONING_EFFORT_MAP[REPLACEMENT]]
        assert llm.model == REPLACEMENT
        assert llm.model_args["reasoning_effort"] == POST_CALL_EFFORT[task_type]
        assert llm.model_args["reasoning_effort"] in accepted

    @pytest.mark.parametrize("task_type", ["summarization", "extraction"])
    def test_an_effort_passed_by_the_caller_does_not_follow_it_either(self, task_type):
        llm = _followup_llm(task_type, kwargs={"reasoning_effort": "minimal"})
        assert llm.model_args["reasoning_effort"] == POST_CALL_EFFORT[task_type]

    async def test_reasoning_is_not_cut_off_by_the_agents_reply_limit(self):
        """The Responses API path caps output at the agent's max_tokens, and reasoning counts towards it."""
        llm = _followup_llm("extraction", use_responses_api=True, max_tokens=100)
        create = _answering(llm)
        await llm.generate([{"role": "user", "content": "hi"}], request_json=True)
        create.assert_awaited_once()
        assert create.call_args.kwargs["reasoning_effort"] == "low"
        assert not {"max_tokens", "max_completion_tokens"} & create.call_args.kwargs.keys()

    def test_summaries_are_asked_for_in_english(self):
        """The replacement answers in the language of the call unless told otherwise."""
        assert "Write the summary in English." in SUMMARIZATION_PROMPT
