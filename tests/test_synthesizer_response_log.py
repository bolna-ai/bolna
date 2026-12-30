import asyncio
from unittest.mock import MagicMock, patch

from bolna.agent_manager.task_manager import TaskManager
from bolna.enums import LogComponent, LogDirection

REPLY = "Sure, which day works best for you?"
NUDGE = "Are you still there?"


class ScriptedSynthesizer:
    def __init__(self, task_manager, packets):
        self.task_manager = task_manager
        self.packets = packets

    async def generate(self):
        for packet in self.packets:
            yield packet
        self.task_manager.conversation_ended = True

    def get_sleep_time(self):
        return 0

    def get_engine(self):
        return "bulbul:v3"

    async def cleanup(self):
        pass


def chunk(sequence_id, text=REPLY, data=b"\x01\x02", **meta):
    return {"data": data, "meta_info": {"sequence_id": sequence_id, "text": text, **meta}}


def eos(sequence_id, text=REPLY):
    return chunk(sequence_id, text, data=b"\x00", end_of_synthesizer_stream=True)


def synthesizer_response_rows(packets):
    tm = TaskManager.__new__(TaskManager)
    tm.conversation_ended = False
    tm.stream = True
    tm.run_id = "run"
    tm.synthesizer_provider = "sarvam"
    tm.yield_chunks = False
    tm.buffered_output_queue = asyncio.Queue()
    tm._response_captures = {}
    tm._synthesizer_turn_ended = False
    tm.interruption_manager = MagicMock()
    tm.interruption_manager.is_valid_sequence.return_value = True
    output = MagicMock()
    output.process_in_chunks.return_value = False
    tm.tools = {"synthesizer": ScriptedSynthesizer(tm, packets), "output": output}

    with patch("bolna.agent_manager.task_manager.convert_to_request_log") as log:
        asyncio.run(tm._TaskManager__listen_synthesizer())

    return [
        (call.kwargs["meta_info"]["sequence_id"], call.kwargs["message"])
        for call in log.call_args_list
        if call.kwargs["component"] == LogComponent.SYNTHESIZER and call.kwargs["direction"] == LogDirection.RESPONSE
    ]


def test_a_turn_repeating_an_earlier_reply_still_gets_its_response_row():
    packets = [chunk(3), chunk(3), eos(3), chunk(4), eos(4)]

    assert synthesizer_response_rows(packets) == [(3, REPLY), (4, REPLY)]


def test_a_chunk_without_text_writes_no_response_row():
    packets = [chunk(3), eos(3, text=""), chunk(4), eos(4, text="")]

    assert synthesizer_response_rows(packets) == [(3, REPLY), (4, REPLY)]


def test_a_fixed_line_said_twice_gets_a_row_each_time():
    packets = [chunk(-1, NUDGE, request_id="a"), chunk(-1, NUDGE, request_id="a"), chunk(-1, NUDGE, request_id="b")]

    assert synthesizer_response_rows(packets) == [(-1, NUDGE), (-1, NUDGE)]
