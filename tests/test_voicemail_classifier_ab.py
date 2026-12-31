"""The A/B test of a small voicemail classifier against the LLM check.

A call stays in one arm, every check says which arm and model judged it, and a classifier that cannot answer hands
the check to the LLM rather than switching detection off. With no test configured, nothing changes.
"""

import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bolna.agent_manager import voicemail_handler
from bolna.agent_manager.voicemail_handler import VoicemailHandler
from bolna.enums import HangupReason
from bolna.helpers import voicemail_classifier
from bolna.helpers.voicemail_classifier import ARM_CLASSIFIER, ARM_LLM, VoicemailClassifier, assign_arm, normalise

GREETING = "You have reached the voicemail of someone, please leave a message."
RUNS = [f"run-{i}" for i in range(4000)]


@pytest.fixture
def ab_test(monkeypatch):
    def _start(percent):
        monkeypatch.setenv("VOICEMAIL_CLASSIFIER_DIR", "/models/voicemail-small-v1")
        monkeypatch.setenv("VOICEMAIL_CLASSIFIER_PERCENT", str(percent))

    monkeypatch.delenv("VOICEMAIL_CLASSIFIER_DIR", raising=False)
    monkeypatch.delenv("VOICEMAIL_CLASSIFIER_PERCENT", raising=False)
    monkeypatch.delenv("VOICEMAIL_DETECTION_LLM", raising=False)
    return _start


@pytest.fixture
def request_log(monkeypatch):
    log = MagicMock()
    monkeypatch.setattr(voicemail_handler, "convert_to_request_log", log)
    return log


def _handler(llm_says="No"):
    llm_agent = SimpleNamespace(
        check_for_voicemail=AsyncMock(return_value=({"is_voicemail": llm_says}, {"latency_ms": 300.0})),
        voicemail_llm=SimpleNamespace(provider="azure", llm_host="vm.azure.com"),
    )
    tm = SimpleNamespace(
        run_id="run-1",
        conversation_start_init_ts=time.time() * 1000,
        llm_latencies=SimpleNamespace(other_latencies=[]),
        tools={"llm_agent": llm_agent},
        hangup_detail=None,
        process_call_hangup=AsyncMock(),
    )
    return VoicemailHandler(tm, {"voicemail": True}, output_tool_available=True)


async def _check(handler):
    handler.trigger_check(GREETING, {"sequence_id": 1, "turn_id": 1})
    await handler.check_task
    [record] = handler.tm.llm_latencies.other_latencies
    return record


def test_there_is_no_test_until_both_settings_are_given(ab_test, monkeypatch):
    assert assign_arm("run-1") is None
    monkeypatch.setenv("VOICEMAIL_CLASSIFIER_PERCENT", "50")
    assert assign_arm("run-1") is None


@pytest.mark.parametrize("percent", ["0", "-1", "101", "nan", "half"])
def test_a_zero_or_unusable_percentage_runs_no_test(ab_test, percent):
    ab_test(percent)
    assert assign_arm("run-1") is None


def test_a_call_with_no_id_is_left_out(ab_test):
    """It could not be kept in one arm, or told apart afterwards."""
    ab_test(100)
    assert assign_arm(None) is None


def test_the_split_matches_the_percentage(ab_test):
    ab_test(20)
    share = sum(assign_arm(r) == ARM_CLASSIFIER for r in RUNS) / len(RUNS)
    assert share == pytest.approx(0.2, abs=0.03)


def test_raising_the_percentage_never_moves_a_call_back_to_the_llm(ab_test):
    ab_test(10)
    before = {r for r in RUNS if assign_arm(r) == ARM_CLASSIFIER}
    ab_test(50)
    assert before < {r for r in RUNS if assign_arm(r) == ARM_CLASSIFIER}


async def test_without_a_test_the_llm_judges_and_the_record_is_unchanged(ab_test, request_log):
    record = await _check(_handler())
    assert (record["model"], record["provider"]) == ("gpt-4.1-mini", "azure")
    assert not {"ab_arm", "ab_fallback", "score"} & record.keys()


async def test_the_llm_arm_is_judged_as_today_and_labelled(ab_test, request_log, monkeypatch):
    ab_test(50)
    monkeypatch.setattr(voicemail_handler, "assign_arm", lambda run_id: ARM_LLM)
    classify = MagicMock()
    monkeypatch.setattr(voicemail_handler, "classify", classify)
    handler = _handler(llm_says="Yes")
    record = await _check(handler)
    assert handler.detected
    assert (record["ab_arm"], record["ab_fallback"], record["model"]) == (ARM_LLM, False, "gpt-4.1-mini")
    classify.assert_not_called()


@pytest.mark.parametrize("is_voicemail", [True, False])
async def test_the_classifier_arm_never_asks_the_llm(ab_test, request_log, monkeypatch, is_voicemail):
    ab_test(100)
    monkeypatch.setattr(voicemail_handler, "classify", lambda text: (is_voicemail, 0.91234))
    handler = _handler()
    record = await _check(handler)

    handler.tm.tools["llm_agent"].check_for_voicemail.assert_not_awaited()
    assert handler.detected is is_voicemail
    assert handler.tm.hangup_detail == (HangupReason.VOICEMAIL_DETECTED if is_voicemail else None)
    assert handler.tm.process_call_hangup.await_count == int(is_voicemail)
    assert (record["ab_arm"], record["ab_fallback"], record["score"]) == (ARM_CLASSIFIER, False, 0.9123)
    assert (record["model"], record["provider"], record["llm_host"]) == ("voicemail-small-v1", "bolna", None)
    assert record["latency_ms"] >= 0


async def test_the_classifier_is_logged_as_costing_no_tokens(ab_test, request_log, monkeypatch):
    """Usage is billed from these rows by model name, so none may name the LLM that was never asked."""
    ab_test(100)
    monkeypatch.setattr(voicemail_handler, "classify", lambda text: (False, 0.01))
    await _check(_handler())
    request, response = [c.kwargs for c in request_log.call_args_list]
    assert request["model"] == response["model"] == "voicemail-small-v1"
    assert (response["input_tokens"], response["output_tokens"]) == (0, 0)


async def test_a_missing_model_falls_back_to_the_llm(ab_test, request_log):
    """The folder in the settings does not exist, so the real loader fails."""
    ab_test(100)
    handler = _handler(llm_says="Yes")
    record = await _check(handler)
    assert handler.detected
    assert (record["ab_arm"], record["ab_fallback"]) == (ARM_CLASSIFIER, True)
    assert (record["model"], record["provider"]) == ("gpt-4.1-mini", "azure")
    assert request_log.call_args.kwargs["model"] == "gpt-4.1-mini"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Please, leave a MESSAGE!", "please leave a message"),
        ("  Press 1 -- now ", "press 1 now"),
        ("कृपया संदेश छोड़ें।", "कृपया संदेश छोड़ें"),
        ("...", ""),
    ],
)
def test_text_is_normalised_as_in_training(text, expected):
    import unicodedata

    assert normalise(text) == unicodedata.normalize("NFKC", expected)


def test_the_model_folder_is_read_once_and_its_cut_decides(ab_test, tmp_path, monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "voicemail": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "cut.json").write_text(json.dumps({"cut": 0.4}))
    seen = []

    class Session:
        def __init__(self, *args, **kwargs):
            seen.append("loaded")

        def get_inputs(self):
            return [SimpleNamespace(name="ids"), SimpleNamespace(name="mask")]

        def run(self, _, feed):
            seen.append(len(feed["ids"][0]))
            return [[[0.0 if 1 in feed["ids"][0] else -3.0]]]  # scores 0.5 and 0.05

    monkeypatch.setattr("onnxruntime.InferenceSession", Session)
    monkeypatch.setattr(voicemail_classifier, "_loaded", {})
    monkeypatch.setenv("VOICEMAIL_CLASSIFIER_DIR", str(tmp_path))

    assert voicemail_classifier.classify("Voicemail!") == (True, 0.5)
    assert voicemail_classifier.classify("hello " * 200)[0] is False
    assert seen == ["loaded", 1, voicemail_classifier.MAX_TOKENS]


def test_text_with_no_words_is_a_person_without_asking_the_model():
    assert VoicemailClassifier.score(MagicMock(), " ... ") == 0.0
