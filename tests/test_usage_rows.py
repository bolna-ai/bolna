"""A run's usage rows: collected as they are logged, without the prompt, and dropped when the run ends."""

import asyncio
import csv
import json
import math

import pytest

import bolna.helpers.utils as utils
from bolna.agent_manager import assistant_manager
from bolna.agent_manager.assistant_manager import AssistantManager
from bolna.enums import LogComponent, LogDirection
from bolna.s2s.events import S2SUsage

DATA, INPUT_TOKENS, OUTPUT_TOKENS, METADATA = 6, 7, 8, 14
PROMPT = [{"role": "system", "content": "You are a courteous support agent. " * 5000}]
RAG = {"rag_info": {"context_retrieval": {"contexts": ["refund policy text " * 200]}}}


@pytest.fixture(autouse=True)
def log_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "_LOG_DIR", str(tmp_path))
    monkeypatch.setattr(utils, "_log_header_written", set())
    return tmp_path


async def _flush_writes():
    await asyncio.gather(*(task for task in asyncio.all_tasks() if task is not asyncio.current_task()))


async def _log_turn(run_id):
    """One LLM turn and its speech, each row written before the next is logged, as the network waits between them."""
    meta_info = {"request_id": "leg-1", "sequence_id": 1, "llm_metadata": dict(RAG)}
    utils.convert_to_request_log(
        PROMPT, meta_info, "gpt-4.1", LogComponent.LLM, direction=LogDirection.REQUEST, run_id=run_id
    )
    await _flush_writes()
    utils.convert_to_request_log(
        "Sure, let me check.",
        meta_info,
        "gpt-4.1",
        LogComponent.LLM,
        direction=LogDirection.RESPONSE,
        run_id=run_id,
        input_tokens=41_000,
        output_tokens=9,
        reasoning_tokens=4,
        cached_tokens=40_000,
        reasoning_content="The caller wants a refund.",
    )
    await _flush_writes()
    utils.convert_to_request_log("check my refund", {"request_id": "leg-1", "is_final": True}, "nova-3", run_id=run_id)
    await _flush_writes()
    utils.convert_to_request_log(
        "Sure, let me check.",
        {"request_id": "leg-1", "sequence_id": 1},
        "cartesia",
        LogComponent.SYNTHESIZER,
        direction=LogDirection.REQUEST,
        engine="sonic-3",
        run_id=run_id,
    )
    await _flush_writes()


def _file_rows(log_dir, run_id):
    previous = csv.field_size_limit(10 * 1024 * 1024)
    try:
        with open(log_dir / f"{run_id}.csv", newline="", encoding="utf-8") as fh:
            return list(csv.reader(fh))[1:]
    finally:
        csv.field_size_limit(previous)


async def test_rows_match_the_file_without_the_prompt(log_dir):
    with utils.collect_usage_rows("run-a") as rows:
        await _log_turn("run-a")

    usage_file_rows = [row for row in _file_rows(log_dir, "run-a") if row[1] != LogComponent.TRANSCRIBER]
    assert len(rows) == len(usage_file_rows) == 3
    for row, file_row in zip(rows, usage_file_rows):
        assert row[:DATA] + row[DATA + 1 : METADATA] == file_row[:DATA] + file_row[DATA + 1 : METADATA]
        assert row[DATA] == ""
        file_metadata = json.loads(file_row[METADATA]) if file_row[METADATA] else {}
        usage_metadata = {key: value for key, value in file_metadata.items() if key in utils._USAGE_METADATA_KEYS}
        assert (json.loads(row[METADATA]) if row[METADATA] else {}) == usage_metadata
    assert json.loads(rows[1][METADATA]) == {
        "reasoning_tokens": 4,
        "cached_tokens": 40_000,
        "usage_source": "api_reported",
    }
    assert "courteous" not in repr(rows) and "refund" not in repr(rows)


async def test_unregistered_run_is_a_no_op(log_dir):
    await _log_turn("run-nobody-collects")

    assert utils._usage_rows == {}
    assert len(_file_rows(log_dir, "run-nobody-collects")) == 4


async def test_rows_reach_only_their_own_run():
    with utils.collect_usage_rows("run-a") as rows_a, utils.collect_usage_rows("run-b") as rows_b:
        await _log_turn("run-b")

    assert rows_a == []
    assert len(rows_b) == 3


async def test_collection_ends_when_the_block_raises():
    with pytest.raises(RuntimeError), utils.collect_usage_rows("run-a"):
        raise RuntimeError("call crashed")

    assert utils._usage_rows == {}


@pytest.mark.parametrize(
    "counts",
    [
        pytest.param(
            {"input_tokens": -100_000, "output_tokens": -9, "reasoning_tokens": -4, "cached_tokens": -40_000},
            id="negative",
        ),
        pytest.param(
            {"input_tokens": "abc", "output_tokens": math.nan, "reasoning_tokens": math.inf, "cached_tokens": {"n": 1}},
            id="not-a-number",
        ),
        pytest.param({"input_tokens": 10**8, "output_tokens": 10**400}, id="too-large"),
    ],
)
async def test_malformed_token_counts_are_recorded_as_zero(counts):
    with utils.collect_usage_rows("run-a") as rows:
        utils.convert_to_request_log(
            "Sure, let me check.",
            {"request_id": "leg-1", "sequence_id": 1},
            "my-custom-llm",
            LogComponent.LLM,
            direction=LogDirection.RESPONSE,
            run_id="run-a",
            **counts,
        )
        await _flush_writes()

    assert [rows[0][INPUT_TOKENS], rows[0][OUTPUT_TOKENS]] == ["0", "0"]
    assert json.loads(rows[0][METADATA]) == {"usage_source": "api_reported"}


async def test_a_follow_up_response_keeps_none_of_the_first_responses_usage():
    meta_info = {"request_id": "leg-1", "sequence_id": 1, "llm_metadata": dict(RAG)}
    with utils.collect_usage_rows("run-a") as rows:
        # A tool call's follow-up runs on a shallow copy of the turn's meta_info.
        for reasoning_tokens, cached_tokens in ((4, 40_000), (None, 0)):
            utils.convert_to_request_log(
                "Sure, let me check.",
                meta_info.copy(),
                "gpt-4.1",
                LogComponent.LLM,
                direction=LogDirection.RESPONSE,
                run_id="run-a",
                input_tokens=41_000,
                output_tokens=9,
                reasoning_tokens=reasoning_tokens,
                cached_tokens=cached_tokens,
            )
        await _flush_writes()

    assert json.loads(rows[1][METADATA]) == {"usage_source": "api_reported"}
    assert meta_info["llm_metadata"] == RAG


def test_s2s_modality_split_is_kept():
    assert set(S2SUsage().modality_split()) <= utils._USAGE_METADATA_KEYS


class _TaskManager:
    """Logs one turn per task, as each task of a call does under the run's run_id."""

    fail = False

    def __init__(self, agent_name, task_id, task, ws, run_id=None, **kwargs):
        self.task_id, self.run_id = task_id, run_id

    async def load_prompt(self, *args, **kwargs):
        pass

    async def run(self):
        await _log_turn(self.run_id)
        if self.fail:
            raise RuntimeError("task crashed")
        return {"task_type": "conversation" if self.task_id == 0 else "summarization", "extracted_data": None}


@pytest.fixture
def manager(monkeypatch):
    monkeypatch.setattr(assistant_manager, "TaskManager", _TaskManager)
    tasks = [{"task_type": "conversation"}, {"task_type": "summarization"}]
    return AssistantManager({"agent_name": "agent", "tasks": tasks})


async def test_run_hands_its_rows_to_the_consumer_and_stops_collecting(manager):
    seen = []
    async for task_id, output in manager.run(run_id="run-a"):
        seen.append(len(output["usage_rows"]))
        if task_id == 0:
            # A task still winding down after the conversation output was handed over.
            await _log_turn("run-a")
            assert len(output["usage_rows"]) == 6

    assert seen == [3, 9]
    assert utils._usage_rows == {}


async def test_abandoned_run_stops_collecting(manager):
    async for _ in manager.run(run_id="run-a"):
        assert "run-a" in utils._usage_rows
        break
    # The event loop closes a dropped generator from a task of its own.
    for _ in range(3):
        await asyncio.sleep(0)

    assert utils._usage_rows == {}


async def test_crashed_run_stops_collecting(manager, monkeypatch):
    monkeypatch.setattr(_TaskManager, "fail", True)

    with pytest.raises(RuntimeError):
        async for _ in manager.run(run_id="run-a"):
            pass

    assert utils._usage_rows == {}
