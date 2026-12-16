"""The Jev hangup judge: on each caller turn Jev is asked the end_call question, and an end reason it picks with
enough confidence ends the call once the agent's reply has played."""

import asyncio
import copy
import json
import os
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from bolna.agent_manager.task_manager import TaskManager
from bolna.enums import HangupReason, LogComponent, LogDirection
from bolna.helpers.hangup_judge import HangupJudge, hangup_transcript
from bolna.helpers.utils import collect_usage_rows, convert_to_request_log
from tests.test_llm_verbosity_passthrough import _llm_agent_config, _task_config

INSTRUCTIONS = {
    "question": "The caller has just spoken. Should I end the call now?",
    "how_to_decide": ["Choose continue while the purpose of the call is still open."],
}
CRITERIA = {
    "continue": {"meaning": "the conversation is still open"},
    "caller_goodbye": {"meaning": "the caller says goodbye"},
    "wrong_number": {"meaning": "the caller says it is a wrong number"},
}
JUDGE_CONFIG = {"model": "jev-latest", "instructions": INSTRUCTIONS, "criteria": CRITERIA}

MESSAGES = [
    {"role": "system", "content": "You are an admissions agent."},
    {"role": "assistant", "content": "Hi, am I speaking with Avantika?"},
    {"role": "user", "content": "Yes."},
    {"role": "user", "content": "Who is this?"},
    {"role": "assistant", "content": None, "tool_calls": [{"id": "t1", "function": {"name": "lookup"}}]},
    {"role": "tool", "tool_call_id": "t1", "content": "{}"},
    {"role": "assistant", "content": "Calling from the university."},
    {"role": "user", "content": "Switch to Hindi", "exclude_from_transcript": True},
    {"role": "user", "content": "Wrong number, sorry."},
]
TRANSCRIPT = [
    {"turn": 1, "speaker": "agent", "text": "Hi, am I speaking with Avantika?"},
    {"turn": 2, "speaker": "caller", "text": "Yes."},
    {"turn": 3, "speaker": "caller", "text": "Who is this?"},
    {"turn": 4, "speaker": "agent", "text": "Calling from the university."},
    {"turn": 5, "speaker": "caller", "text": "Wrong number, sorry."},
]


def judge_answering(choice="continue", confidence=0.9, status=200, slow=False):
    """A judge whose Jev answers every request with `choice`, and the request bodies it was sent."""
    sent = []

    async def handler(request):
        sent.append(json.loads(request.content))
        if slow:
            await asyncio.sleep(1)
        answer = {"answers": {"end_call": {"type": "choice", "choice": choice, "confidence": confidence}}}
        return httpx.Response(status, json={**answer, "usage": {"input_tokens": 300, "output_tokens": 2}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with (
        patch.dict(os.environ, {"TYPESAFE_API_KEY": "ts-key"}),
        patch("bolna.llms.decision_model.get_shared_http_client", return_value=client),
    ):
        judge = HangupJudge.from_config(JUDGE_CONFIG)
    return judge, sent


async def decide(judge):
    with patch("bolna.helpers.hangup_judge.convert_to_request_log"):
        return await judge.decide(TRANSCRIPT, meta_info={"request_id": "r1"}, run_id="run-1")


def test_the_transcript_has_one_numbered_entry_per_spoken_message():
    assert hangup_transcript(MESSAGES) == TRANSCRIPT


async def test_jev_is_asked_the_end_call_question_about_the_transcript():
    judge, sent = judge_answering()

    await decide(judge)

    [body] = sent
    assert body["model"] == "jev-latest"
    assert body["state"] == {"transcript": TRANSCRIPT}
    assert body["questions"] == {"end_call": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": CRITERIA}}


@pytest.mark.parametrize(
    "choice, confidence, end_reason",
    [
        ("wrong_number", 0.9, "wrong_number"),
        ("wrong_number", 0.5, "wrong_number"),
        ("wrong_number", 0.3, None),
        ("wrong_number", None, None),
        ("continue", 0.99, None),
    ],
)
async def test_an_end_reason_counts_only_when_jev_is_confident(choice, confidence, end_reason):
    judge, _ = judge_answering(choice, confidence)

    assert (await decide(judge)).end_reason == end_reason


@pytest.mark.parametrize(
    "answer",
    [{"status": 500}, {"choice": "maybe"}, {"slow": True}],
    ids=["server-error", "not-a-choice", "timeout"],
)
async def test_a_failed_request_continues_the_call_and_costs_nothing(answer):
    judge, _ = judge_answering(**answer)

    with patch("bolna.llms.decision_model.DECISION_TIMEOUT_S", 0.05):
        verdict = await decide(judge)

    assert verdict.end_reason is None
    assert judge.usage() is None


async def test_the_calls_jev_usage_adds_up_over_its_turns():
    judge, _ = judge_answering()
    assert judge.usage() is None

    await decide(judge)
    await decide(judge)

    assert judge.usage() == {"model": "typesafe/jev-latest", "requests": 2, "input_tokens": 600, "output_tokens": 4}


@pytest.mark.parametrize(
    "config",
    [
        None,
        {},
        {**JUDGE_CONFIG, "criteria": {"wrong_number": {"meaning": "wrong number"}}},
        {**JUDGE_CONFIG, "criteria": {"continue": {"meaning": "still open"}}},
        {**JUDGE_CONFIG, "instructions": None},
    ],
    ids=["absent", "empty", "no-continue", "no-end-reason", "no-instructions"],
)
def test_a_call_without_a_usable_judge_config_gets_no_judge(config):
    with patch.dict(os.environ, {"TYPESAFE_API_KEY": "ts-key"}):
        assert HangupJudge.from_config(config) is None


def test_a_call_gets_no_judge_when_jev_has_no_key():
    with patch.dict(os.environ, {}, clear=True):
        assert HangupJudge.from_config(JUDGE_CONFIG) is None


async def test_jev_hangup_rows_never_reach_the_priced_usage_rows():
    tokens = {"input_tokens": 300, "output_tokens": 2, "run_id": "run-1"}
    with patch("bolna.helpers.utils.write_request_logs", AsyncMock()), collect_usage_rows("run-1") as rows:
        for component in (LogComponent.HANGUP_JUDGE, LogComponent.LLM_HANGUP):
            convert_to_request_log("{}", {"request_id": "r1"}, "m", component=component, **tokens)
        await asyncio.sleep(0)

    [row] = rows
    assert LogComponent.LLM_HANGUP.value in row and LogComponent.HANGUP_JUDGE.value not in row


# ── the call: setup ─────────────────────────────────────────────────────────

OLD_PROMPT = {
    "hangup_after_LLMCall": True,
    "call_cancellation_prompt": "End the call when the caller is done.",
    "end_call_tool_mode": "primary",
}


def build_tm(conversation_config, s2s=None, turn_based_conversation=False):
    config = _task_config(_llm_agent_config())
    config["task_config"] = conversation_config
    if s2s:
        config["tools_config"]["s2s"] = s2s
    with patch.dict(os.environ, {"TYPESAFE_API_KEY": "ts-key"}):
        return TaskManager("agent", 0, config, MagicMock(), turn_based_conversation=turn_based_conversation)


def offered_tools(tm):
    return [tool["function"]["name"] for tool in (tm.kwargs.get("api_tools") or {}).get("tools", [])]


async def test_a_call_without_a_judge_keeps_todays_hangup():
    tm = build_tm(OLD_PROMPT)

    assert tm.hangup_judge is None
    assert tm.end_call_primary and "end_call" in offered_tools(tm)


async def test_a_call_with_a_judge_never_runs_the_prompt_check_or_the_end_call_tool():
    tm = build_tm({**OLD_PROMPT, "hangup_judge": JUDGE_CONFIG})

    assert tm.hangup_judge is not None
    assert not tm.use_llm_to_determine_hangup and not tm.end_call_primary
    assert "end_call" not in offered_tools(tm)


async def test_a_speech_to_speech_call_keeps_todays_hangup_since_the_judge_never_runs_there():
    tm = build_tm(
        {**OLD_PROMPT, "hangup_judge": JUDGE_CONFIG}, s2s={"provider": "openai_realtime", "provider_config": {}}
    )

    assert tm.hangup_judge is None
    assert tm.use_llm_to_determine_hangup and tm.end_call_primary


async def test_a_text_chat_ends_through_the_end_call_tool_since_the_judge_never_runs_there():
    tm = build_tm({**OLD_PROMPT, "hangup_judge": JUDGE_CONFIG}, turn_based_conversation=True)

    assert tm.hangup_judge is None
    assert tm.end_call_primary and "end_call" in offered_tools(tm)


# ── the call: each caller turn ──────────────────────────────────────────────

AGENT_REPLY = {"role": "assistant", "content": "Sorry to have bothered you, have a good day."}


def bare_tm(judge, reply=None):
    """A TaskManager with just what _process_conversation_task reads; its LLM `reply`s by appending AGENT_REPLY."""
    tm = TaskManager.__new__(TaskManager)
    tm.non_fatal_llm_error_events = []
    tm._get_next_step = MagicMock(return_value="synthesizer")
    tm._append_eager_llm_stub = MagicMock()
    tm.stamp_llm_cancelled = MagicMock()
    tm.turn_based_conversation = False
    tm.has_transfer = False
    tm.conversation_history = MagicMock(get_copy=MagicMock(return_value=copy.deepcopy(MESSAGES)))
    tm._TaskManager__is_knowledgebase_agent = MagicMock(return_value=True)
    tm._TaskManager__is_graph_agent = MagicMock(return_value=False)
    tm._trunk_transfer_ringing = MagicMock(return_value=False)
    tm.task_id = 1
    tm.use_llm_to_determine_hangup = False
    tm.end_call_primary = False
    tm.hangup_judge = judge
    tm.hangup_condition = None
    tm.hangup_detail = None
    tm.hangup_triggered = False
    tm.conversation_ended = False
    tm.llm_latencies = SimpleNamespace(turn_latencies=[], other_latencies=[])
    tm.conversation_start_init_ts = time.time() * 1000
    tm.run_id = "run-1"
    tm.llm_processed_request_ids = set()
    tm.current_request_id = "r1"
    tm.process_call_hangup = AsyncMock()
    tm.interruption_manager = MagicMock(is_user_speaking=MagicMock(return_value=False))

    async def impl(messages, meta_info, *args):
        if reply is not None:
            await reply()
        messages.append(AGENT_REPLY)

    tm._TaskManager__do_llm_generation_impl = impl
    return tm


async def run_turn(tm):
    with patch("bolna.helpers.hangup_judge.convert_to_request_log"):
        await tm._process_conversation_task({"data": "Wrong number, sorry."}, 0, {"sequence_id": 5, "turn_id": 7})


async def test_jev_decides_on_the_callers_turn_without_the_agents_reply():
    judge, sent = judge_answering()

    await run_turn(bare_tm(judge))

    [body] = sent
    assert body["state"]["transcript"][-1] == {"turn": 5, "speaker": "caller", "text": "Wrong number, sorry."}


async def test_jev_is_asked_while_the_reply_is_written_not_before_it():
    judge, sent = judge_answering()
    asked_before_reply_finished = []

    async def reply():
        await asyncio.sleep(0.01)
        asked_before_reply_finished.append(bool(sent))

    await run_turn(bare_tm(judge, reply))

    assert asked_before_reply_finished == [True]


async def test_an_end_reason_hangs_up_after_the_agents_reply():
    judge, _ = judge_answering("wrong_number")
    tm = bare_tm(judge)

    await run_turn(tm)

    tm.process_call_hangup.assert_awaited_once()
    assert (tm.hangup_detail, tm.hangup_condition) == (HangupReason.LLM_PROMPTED_HANGUP, "wrong_number")
    [row] = tm.llm_latencies.other_latencies
    assert (row["type"], row["model"], row["provider"]) == ("hangup_check", "typesafe/jev-latest", "typesafe")
    assert row["latency_ms"] is not None


async def test_an_end_reason_is_dropped_once_the_caller_speaks_again():
    judge, _ = judge_answering("wrong_number")
    tm = bare_tm(judge)
    tm.interruption_manager.is_user_speaking.return_value = True

    await run_turn(tm)

    tm.process_call_hangup.assert_not_awaited()
    assert tm.hangup_condition is None


async def test_continue_keeps_the_call_going():
    judge, _ = judge_answering("continue")
    tm = bare_tm(judge)

    await run_turn(tm)

    tm.process_call_hangup.assert_not_awaited()
    assert tm.hangup_detail is None and "r1" in tm.llm_processed_request_ids


@pytest.mark.parametrize("state", ["conversation_ended", "has_transfer", "hangup_triggered", "trunk_transfer_ringing"])
async def test_an_end_reason_does_not_hang_up_a_call_that_is_already_ending_or_transferring(state):
    judge, _ = judge_answering("wrong_number")
    tm = bare_tm(judge)
    if state == "trunk_transfer_ringing":
        tm._trunk_transfer_ringing = MagicMock(return_value=True)
    else:
        setattr(tm, state, True)

    await run_turn(tm)

    tm.process_call_hangup.assert_not_awaited()


async def test_a_cancelled_turn_cancels_its_jev_request():
    request_cancelled = asyncio.Event()

    async def slow_decide(*args, **kwargs):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            request_cancelled.set()
            raise

    async def never_replies():
        await asyncio.sleep(10)

    tm = bare_tm(SimpleNamespace(decide=slow_decide, model="jev-latest"), never_replies)
    turn = asyncio.create_task(run_turn(tm))
    await asyncio.sleep(0.01)

    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    await asyncio.wait_for(request_cancelled.wait(), 1)


async def test_a_failed_reply_cancels_its_jev_request():
    request_cancelled = asyncio.Event()

    async def slow_decide(*args, **kwargs):
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            request_cancelled.set()
            raise

    async def fails():
        raise RuntimeError("provider down")

    tm = bare_tm(SimpleNamespace(decide=slow_decide, model="jev-latest"), fails)

    with pytest.raises(RuntimeError):
        await run_turn(tm)
    await asyncio.wait_for(request_cancelled.wait(), 1)
