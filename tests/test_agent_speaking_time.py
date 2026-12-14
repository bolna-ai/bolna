"""agent_speaking_ms counts the agent audio the caller heard.

Fixed lines (welcome, idle prompt, hangup line) are spoken under sequence_id -1 and used to be left out,
so a call where only the welcome played reported 0. Replies were counted until TTS finished streaming,
which is far faster than real time, so a reply counted a fraction of its audio. A window now runs from
the first audio sent to the estimated end of playback, cut short by a barge-in, a clear, or the call
ending, and fixed lines never get a user_bot_latencies row.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bolna.agent_manager.interruption_manager import InterruptionManager
from bolna.agent_manager.task_manager import TaskManager
from bolna.constants import IS_USER_ONLINE_MESSAGE
from bolna.helpers.conversation_history import ConversationHistory
from bolna.helpers.mark_event_meta_data import MarkEventMetaData
from bolna.output_handlers.telephony_providers.plivo import PlivoOutputHandler

T0 = 1_000.0
ONE_SECOND_OF_MULAW = b"\x7f" * 8000


class Clock:
    def __init__(self, now=T0):
        self.now = now

    def __call__(self):
        return self.now


class Socket:
    """Each send moves the clock on, so streaming a line takes measurable time."""

    def __init__(self, clock, seconds_per_send=0.0):
        self.clock = clock
        self.seconds_per_send = seconds_per_send

    async def send_text(self, _payload):
        self.clock.now += self.seconds_per_send


class DrainSignallingQueue(asyncio.Queue):
    def __init__(self):
        super().__init__()
        self.drained = asyncio.Event()

    async def get(self):
        if self.empty():
            self.drained.set()
        return await super().get()


def speaking_task_manager(clock, seconds_per_send=0.0):
    mark = MarkEventMetaData()
    output = PlivoOutputHandler(websocket=Socket(clock, seconds_per_send), mark_event_meta_data=mark)
    output.stream_sid = "stream-1"
    tm = TaskManager.__new__(TaskManager)
    tm.mark_event_meta_data = mark
    tm.interruption_manager = InterruptionManager()
    tm.conversation_history = ConversationHistory()
    tm.tools = {"input": MagicMock(), "output": output}
    tm.tools["input"].welcome_message_played.return_value = True
    tm.task_config = {"task_type": "conversation", "tools_config": {}}
    tm.history = []
    tm._pending_assistant_history = {}
    tm._sent_audio_sequences = set()
    tm._committed_assistant_sequences = set()
    tm._rendered_before_failure = {}
    tm._blocked_sequences = set()
    tm._last_spoken_assistant = None
    tm._agent_end_timestamps = {}
    tm._turn_audio_flushed = asyncio.Event()
    tm.conversation_start_init_ts = T0 * 1000
    tm.response_in_pipeline = False
    tm._synthesis_awaiting_first_audio = False
    tm.asked_if_user_is_still_there = False
    tm.sampling_rate = 8000
    tm.should_record = False
    return tm


def line(sequence_id, seconds, category=""):
    """A spoken line as the synthesizer queues it: one-second mulaw chunks, the last ending the stream."""
    return [
        {
            "data": ONE_SECOND_OF_MULAW,
            "meta_info": {
                "type": "audio",
                "format": "mulaw",
                "cached": False,
                "sequence_id": sequence_id,
                "message_category": category,
                "end_of_llm_stream": True,
                "end_of_synthesizer_stream": index == seconds - 1,
            },
        }
        for index in range(seconds)
    ]


async def play(tm, messages):
    tm.buffered_output_queue = DrainSignallingQueue()
    for message in messages:
        tm.interruption_manager.revalidate_sequence_id(message["meta_info"]["sequence_id"])
        tm.buffered_output_queue.put_nowait(message)
    loop_task = asyncio.create_task(tm._TaskManager__process_output_loop())
    await asyncio.wait_for(tm.buffered_output_queue.drained.wait(), timeout=2)
    loop_task.cancel()
    await asyncio.gather(loop_task, return_exceptions=True)


def stats_at(tm, clock, now):
    clock.now = now
    return tm.interruption_manager.get_interruption_stats(call_start_ms=T0 * 1000)


@pytest.mark.asyncio
async def test_a_call_where_only_the_welcome_played_counts_the_welcome():
    clock = Clock()
    with patch("time.time", clock):
        tm = speaking_task_manager(clock)
        await play(tm, line(-1, 3, category="agent_welcome_message"))
        stats = stats_at(tm, clock, T0 + 30)

    assert stats["agent_speaking_ms"] == 3000
    assert stats["longest_agent_monologue_ms"] == 3000
    assert tm.interruption_manager.user_bot_latencies == []


@pytest.mark.asyncio
async def test_a_reply_counts_its_audio_not_the_time_it_took_to_stream():
    clock = Clock()
    with patch("time.time", clock):
        tm = speaking_task_manager(clock, seconds_per_send=0.05)  # 4 s of audio streamed in about 0.6 s
        await play(tm, line(1, 4))
        stats = stats_at(tm, clock, T0 + 30)

    assert stats["agent_speaking_ms"] == pytest.approx(4000, abs=100)


@pytest.mark.asyncio
async def test_a_barge_in_cuts_the_window_at_the_interruption():
    clock = Clock()
    with patch("time.time", clock):
        tm = speaking_task_manager(clock)
        await play(tm, line(1, 4))
        clock.now = T0 + 1.5
        tm.interruption_manager.on_interruption_triggered()
        stats = stats_at(tm, clock, T0 + 30)

    assert stats["agent_speaking_ms"] == 1500


@pytest.mark.asyncio
async def test_two_fixed_lines_in_a_row_are_both_counted():
    clock = Clock()
    with patch("time.time", clock):
        tm = speaking_task_manager(clock)
        await play(tm, line(-1, 2, category=IS_USER_ONLINE_MESSAGE))
        clock.now = T0 + 10
        await play(tm, line(-1, 3, category="agent_hangup"))
        stats = stats_at(tm, clock, T0 + 30)

    assert stats["agent_speaking_ms"] == 5000
    assert stats["longest_agent_monologue_ms"] == 3000


@pytest.mark.asyncio
async def test_a_call_that_ends_mid_reply_counts_only_what_played_and_counts_it_once():
    clock = Clock()
    with patch("time.time", clock):
        tm = speaking_task_manager(clock)
        await play(tm, line(1, 4))
        first = stats_at(tm, clock, T0 + 1.5)
        again = stats_at(tm, clock, T0 + 1.5)

    assert first["agent_speaking_ms"] == again["agent_speaking_ms"] == 1500


@pytest.mark.asyncio
async def test_a_line_queued_behind_audio_still_playing_extends_one_window():
    clock = Clock()
    with patch("time.time", clock):
        tm = speaking_task_manager(clock)
        await play(tm, line(1, 3))
        clock.now = T0 + 1  # the first reply has 2 s left to play
        await play(tm, line(2, 2))
        stats = stats_at(tm, clock, T0 + 30)

    assert stats["agent_speaking_ms"] == 5000
    assert stats["longest_agent_monologue_ms"] == 5000


def test_the_welcome_never_takes_the_callers_turn():
    im = InterruptionManager()
    with patch("time.time", return_value=T0):
        im.on_user_speech_started(user_start_ts_wall=T0 - 1.0)  # caller talked over the welcome
        im.on_user_speech_ended(user_stop_ts_wall=T0 - 0.5)
        im.on_agent_speech_started(-1)
    with patch("time.time", return_value=T0 + 1):
        im.on_agent_speech_started(1)

    (row,) = im.user_bot_latencies
    assert (row["sequence_id"], row["user_end_s"]) == (1, T0 - 0.5)


def test_a_clear_ends_the_window_before_its_playback_end():
    im = InterruptionManager()
    with patch("time.time", return_value=T0):
        im.on_agent_speech_started(1, playing_until=T0 + 4)
    with patch("time.time", return_value=T0 + 1):
        im.on_agent_speech_ended()
    with patch("time.time", return_value=T0 + 30):
        assert im.get_interruption_stats(call_start_ms=T0 * 1000)["agent_speaking_ms"] == 1000


def test_the_idle_prompt_moves_the_speaking_estimate_but_not_the_watchdogs():
    mark = MarkEventMetaData()
    with patch("time.time", return_value=T0):
        mark.update_data("m0", {"type": IS_USER_ONLINE_MESSAGE, "sequence_id": -1, "duration": 2.0})

    assert mark.get_all_audio_playing_until() == T0 + 2
    assert mark.get_audio_playing_until() == 0.0
    mark.drop_playout_estimate()
    assert mark.get_all_audio_playing_until() == 0.0


@pytest.fixture
def cleanup_task_manager(monkeypatch):
    monkeypatch.setattr(asyncio, "create_task", lambda coro: coro.close())
    tm = MagicMock()
    tm.tools = {"input": MagicMock(), "output": MagicMock(), "synthesizer": MagicMock()}
    tm.tools["output"].handle_interruption = AsyncMock()
    tm.tools["synthesizer"].handle_interruption = AsyncMock()
    tm.tools["synthesizer"].flush_synthesizer_stream = AsyncMock()
    tm._hangup_interruptible_window = False
    tm.regen_settle_armed = MagicMock(return_value=False)
    tm.sync_history = AsyncMock()
    tm.mark_event_meta_data = MarkEventMetaData()
    tm.eager_llm_task = None
    tm.first_message_task = None
    tm.synthesizer_tasks = []
    tm.buffered_output_queue = asyncio.Queue()
    tm._TaskManager__cleanup_downstream_tasks = TaskManager._TaskManager__cleanup_downstream_tasks.__get__(
        tm, TaskManager
    )
    return tm


@pytest.mark.asyncio
async def test_cleaning_up_downstream_ends_the_speaking_window(cleanup_task_manager):
    await cleanup_task_manager._TaskManager__cleanup_downstream_tasks()

    cleanup_task_manager.interruption_manager.on_agent_speech_ended.assert_called_once()
