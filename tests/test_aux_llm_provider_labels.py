"""Hangup, voicemail and language-detection rows name the provider and host of the client that ran the check.

They were hardcoded ("openai" for hangup and language detection, "azure" for voicemail) and the voicemail row's
host came only from metadata Azure never returns, so it was always null.
"""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from bolna.agent_manager.task_manager import TaskManager
from bolna.agent_manager.voicemail_handler import VoicemailHandler
from bolna.helpers.language_detector import LanguageDetector
from bolna.llms.azure_llm import AzureLLM
from bolna.llms.openai_llm import OpenAiLLM


def test_an_openai_client_names_its_provider(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert OpenAiLLM(model="gpt-4.1-mini").provider == "openai"
    custom = OpenAiLLM(model="m", provider="custom", base_url="https://llm.example.com/v1", llm_key="k")
    assert (custom.provider, custom.llm_host) == ("custom", "llm.example.com")


def test_an_azure_client_names_its_provider():
    llm = AzureLLM(model="gpt-4.1-mini", base_url="https://platform.openai.azure.com", llm_key="k")
    assert (llm.provider, llm.llm_host) == ("azure", "platform.openai.azure.com")


@pytest.mark.asyncio
async def test_the_hangup_row_names_the_client_that_ran_the_check():
    tm = TaskManager.__new__(TaskManager)
    tm.non_fatal_llm_error_events = []
    tm._get_next_step = MagicMock(return_value="synthesizer")
    tm._append_eager_llm_stub = MagicMock()
    tm.turn_based_conversation = False
    tm.has_transfer = False
    tm.conversation_history = MagicMock(get_copy=MagicMock(return_value=[]))
    tm._TaskManager__is_knowledgebase_agent = MagicMock(return_value=True)
    tm._TaskManager__is_graph_agent = MagicMock(return_value=False)
    tm.task_id = 1
    tm.use_llm_to_determine_hangup = True
    tm.hangup_judge = None
    tm.end_call_primary = False
    tm.conversation_ended = False
    tm.llm_latencies = SimpleNamespace(turn_latencies=[], other_latencies=[])
    tm.conversation_start_init_ts = time.time() * 1000
    tm.check_for_completion_llm = "llama-3.3"
    tm.check_for_completion_prompt = "prompt"
    tm.history = []
    tm.run_id = None
    tm.llm_processed_request_ids = set()
    tm.current_request_id = "r1"

    async def impl(messages, meta_info, *args):
        return None

    async def check_for_completion(messages, prompt, meta_info=None):
        return {"hangup": "No"}, {}  # a failed check returns no metadata

    tm._TaskManager__do_llm_generation_impl = impl
    tm.tools = {
        "llm_agent": SimpleNamespace(
            check_for_completion=check_for_completion,
            conversation_completion_llm=SimpleNamespace(provider="custom", llm_host="llm.example.com"),
        )
    }
    with patch("bolna.agent_manager.task_manager.convert_to_request_log"):
        await tm._process_conversation_task({"data": "hi"}, 0, {"sequence_id": 5, "turn_id": 7})

    [row] = tm.llm_latencies.other_latencies
    assert (row["type"], row["provider"], row["llm_host"]) == ("hangup_check", "custom", "llm.example.com")


@pytest.mark.parametrize("cancelled", [False, True])
def test_the_voicemail_row_names_the_client_that_ran_the_check(cancelled):
    tm = SimpleNamespace(
        conversation_start_init_ts=time.time() * 1000,
        llm_latencies=SimpleNamespace(other_latencies=[]),
        tools={"llm_agent": SimpleNamespace(voicemail_llm=SimpleNamespace(provider="azure", llm_host="vm.azure.com"))},
    )
    handler = VoicemailHandler(tm, {"voicemail": True}, output_tool_available=True)

    handler._record_latency(
        {"sequence_id": 2}, latency_ms=None if cancelled else 310.0, metadata={}, cancelled=cancelled
    )

    [row] = tm.llm_latencies.other_latencies
    assert (row["provider"], row["llm_host"]) == ("azure", "vm.azure.com")


def test_the_language_detection_row_names_its_client():
    detector = LanguageDetector({"language_detection_turns": 0})
    detector._llm = SimpleNamespace(model="gpt-4.1-mini", provider="openai", llm_host="gateway.example.com")
    detector._complete = True
    detector._latency_ms = 420.0

    row = detector.latency_data

    assert (row["provider"], row["llm_host"]) == ("openai", "gateway.example.com")
