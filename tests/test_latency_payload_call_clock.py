"""Latency rows carry epoch stamps while the call runs and are put on the call clock at teardown.

Only four named ASR keys used to be converted, and only when set: a null stamp stayed behind as a null
*_epoch_ms key with no call-relative twin, and Deepgram's cancellation stamp was never converted at all.
Caller speech the ASR heard start but returned no words for now reaches the transcriber payload too.
"""

import copy
from types import SimpleNamespace

from bolna.agent_manager.models import TranscriberLatencies
from bolna.agent_manager.task_manager import (
    TaskManager,
    strip_transcriber_latencies_to_master_shape,
    to_call_relative_ms,
)

CALL_START_MS = 1_000_000.0


def test_every_epoch_stamp_moves_to_the_call_clock():
    turn = {
        "turn_id": 2,
        "asr_start_epoch_ms": CALL_START_MS + 1500,
        "asr_finalized_epoch_ms": CALL_START_MS + 2400.256,
        "cancelled_at_epoch_ms": CALL_START_MS + 2600,
    }

    to_call_relative_ms(turn, CALL_START_MS)

    assert turn == {"turn_id": 2, "asr_start_ms": 1500, "asr_finalized_ms": 2400.26, "cancelled_at_ms": 2600}


def test_an_unknown_stamp_still_gets_its_call_relative_key():
    turn = {"turn_id": 3, "asr_start_epoch_ms": None, "user_speech_end_epoch_ms": None}

    to_call_relative_ms(turn, CALL_START_MS)

    assert turn == {"turn_id": 3, "asr_start_ms": None, "user_speech_end_ms": None}


def test_unheard_caller_speech_is_reported_on_the_call_clock():
    tm = TaskManager.__new__(TaskManager)
    tm.conversation_start_init_ts = CALL_START_MS
    events = [
        {"start_epoch_ms": CALL_START_MS + 32_770, "end_epoch_ms": CALL_START_MS + 34_100, "provider": "deepgram"},
        {"start_epoch_ms": CALL_START_MS + 50_000, "end_epoch_ms": None, "provider": "deepgram"},
    ]
    tm.tools = {"transcriber": SimpleNamespace(speech_without_transcript_events=events)}

    assert tm.unheard_caller_speech() == [
        {"start_ms": 32_770, "end_ms": 34_100, "provider": "deepgram"},
        {"start_ms": 50_000, "end_ms": None, "provider": "deepgram"},
    ]
    # The transcriber's own record is left as it was.
    assert events[0]["start_epoch_ms"] == CALL_START_MS + 32_770


def test_the_transcriber_payload_carries_unheard_speech():
    latencies = TranscriberLatencies()
    latencies.speech_without_transcript = [{"start_ms": 1.0, "end_ms": None, "provider": "soniox"}]

    dumped = latencies.model_dump()

    assert dumped["speech_without_transcript"] == [{"start_ms": 1.0, "end_ms": None, "provider": "soniox"}]
    assert TranscriberLatencies().model_dump()["speech_without_transcript"] == []


def test_latency_dict_keeps_masters_transcriber_shape_and_progression_data_keeps_the_rest():
    unheard = [{"start_ms": 1.0, "end_ms": 2.0, "provider": "deepgram"}]
    turn = {"turn_id": 1, "first_result_latency_ms": 120, "asr_start_ms": 10.0, "user_speech_end_ms": 900.0}
    latencies = TranscriberLatencies(turn_latencies=[turn], speech_without_transcript=unheard)
    latency_dict = latencies.model_dump()
    progression_data = copy.deepcopy(latency_dict)  # taken before the strip, as teardown does

    strip_transcriber_latencies_to_master_shape(latency_dict)

    assert latency_dict == {
        "connection_latency_ms": None,
        "turn_latencies": [{"turn_id": 1, "first_result_latency_ms": 120}],
        "other_latencies": [],
    }
    assert progression_data["speech_without_transcript"] == unheard
    assert progression_data["turn_latencies"][0]["user_speech_end_ms"] == 900.0
