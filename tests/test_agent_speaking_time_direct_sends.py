"""Agent audio handed to the output outside the output loop counts toward agent speaking time.

The cached welcome, a graph static-node clip on a default (web) output and the non-streaming synthesizer path
send straight to the output handler, so only audio that went through the output loop opened a speaking window:
a call where only the cached welcome played reported 0 ms.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bolna.agent_manager.interruption_manager import InterruptionManager
from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.mark_event_meta_data import MarkEventMetaData

T0 = 1_000.0
TWO_SECONDS_OF_MULAW = b"\x7f" * 16000
MOD = "bolna.agent_manager.task_manager"


class Clock:
    def __init__(self, now=T0):
        self.now = now

    def __call__(self):
        return self.now


class Output:
    """Hands audio over as an output handler does: books its playout on the mark data and reports it sent."""

    def __init__(self, mark, provider="plivo"):
        self.mark = mark
        self.provider = provider
        self.sent = []

    async def handle(self, packet):
        self.sent.append(packet)
        meta_info = packet["meta_info"]
        self.mark.update_data(
            f"mark-{len(self.sent)}",
            {
                "type": meta_info.get("message_category", ""),
                "sequence_id": meta_info.get("sequence_id"),
                "duration": len(packet["data"]) / 8000,
            },
        )
        return True

    def get_provider(self):
        return self.provider


def speaking_task_manager(output_provider="plivo"):
    tm = TaskManager.__new__(TaskManager)
    tm.mark_event_meta_data = MarkEventMetaData()
    tm.interruption_manager = InterruptionManager()
    tm.tools = {
        "output": Output(tm.mark_event_meta_data, output_provider),
        "input": MagicMock(),
        "synthesizer": MagicMock(),
    }
    tm.conversation_history = MagicMock()
    tm.conversation_start_init_ts = T0 * 1000
    tm.run_id = "run-1"
    tm.sampling_rate = 8000
    tm.should_record = False
    tm.synthesizer_provider = "elevenlabs"
    tm.static_audio_identities = {}
    tm._synthesizer_turn_ended = True
    return tm


def agent_speaking_ms(tm, clock, at):
    clock.now = at
    return tm.interruption_manager.get_interruption_stats(call_start_ms=T0 * 1000)["agent_speaking_ms"]


@pytest.mark.asyncio
async def test_the_cached_welcome_counts_toward_agent_speaking_time():
    clock = Clock()
    tm = speaking_task_manager()
    tm.welcome_message_delay = 0
    tm.kwargs = {"agent_welcome_message": "Hi, this is Asha from the clinic."}
    tm.task_config = {"tools_config": {"output": {"format": "mulaw"}}}
    tm.preloaded_welcome_audio = TWO_SECONDS_OF_MULAW
    tm.stream_sid = "stream-1"
    tm._TaskManager__await_stream_sid = AsyncMock(return_value=True)

    with patch("time.time", clock), patch(f"{MOD}.convert_to_request_log"):
        await tm._TaskManager__forced_first_message()
        assert len(tm.tools["output"].sent) == 1
        assert agent_speaking_ms(tm, clock, T0 + 30) == 2000

    assert tm.interruption_manager.user_bot_latencies == []


@pytest.mark.asyncio
async def test_a_static_node_clip_sent_to_a_web_output_counts():
    clock = Clock()
    tm = speaking_task_manager(output_provider="default")
    tm.yield_chunks = False
    tm.turn_based_conversation = False
    tm.task_config = {"tools_config": {"output": {"provider": "default", "format": "wav"}}}
    tm.assistant_name = "agent"
    tm.assistant_id = "agent-1"
    tm.is_local = False
    tm._turn_audio_flushed = MagicMock()
    meta_info = {"message_category": "event_proactive", "sequence_id": -1, "text": "Your booking is confirmed."}

    with patch("time.time", clock), patch(f"{MOD}.get_raw_audio_bytes", AsyncMock(return_value=TWO_SECONDS_OF_MULAW)):
        await tm._TaskManager__send_preprocessed_audio(meta_info, "clip-key")
        assert len(tm.tools["output"].sent) == 1
        assert agent_speaking_ms(tm, clock, T0 + 30) == 2000


class WebOutput(Output):
    """Books compressed audio as 0 s, as the default (web) output handler does so its watchdog never trusts it."""

    async def handle(self, packet):
        self.sent.append(packet)
        self.mark.update_data(f"mark-{len(self.sent)}", {"type": "", "sequence_id": -1, "duration": 0})
        return True


@pytest.mark.asyncio
async def test_a_static_node_mp3_clip_on_a_web_output_counts_its_length():
    clock = Clock()
    tm = speaking_task_manager(output_provider="default")
    tm.tools["output"] = WebOutput(tm.mark_event_meta_data, "default")
    tm.yield_chunks = False
    tm.turn_based_conversation = False
    tm.task_config = {"tools_config": {"output": {"provider": "default", "format": "wav"}}}
    tm.assistant_name = "agent"
    tm.assistant_id = "agent-1"
    tm.is_local = False
    tm._turn_audio_flushed = MagicMock()
    meta_info = {"message_category": "event_proactive", "sequence_id": -1, "text": "Your booking is confirmed."}
    clip = (b"\xff\xfb\x90\x00" + b"\x00" * 413) * 150  # MPEG-1 Layer III, 128 kbps

    with patch("time.time", clock), patch(f"{MOD}.get_raw_audio_bytes", AsyncMock(return_value=clip)):
        await tm._TaskManager__send_preprocessed_audio(meta_info, "clip-key")
        assert agent_speaking_ms(tm, clock, T0 + 30) == round(len(clip) * 8 / 128_000 * 1000)

    assert tm.mark_event_meta_data.get_audio_playing_until() == 0.0  # the watchdog's estimate still ignores it


@pytest.mark.asyncio
async def test_a_non_streamed_reply_counts():
    clock = Clock()
    tm = speaking_task_manager()
    tm.stream = False
    tm.conversation_ended = False
    tm._turn_audio_flushed = MagicMock()
    tm.tts_audio_monitor = MagicMock()
    tm.interruption_manager.revalidate_sequence_id(3)

    async def generate():
        yield {"data": TWO_SECONDS_OF_MULAW, "meta_info": {"sequence_id": 3, "text": "Sure.", "format": "mulaw"}}
        tm.conversation_ended = True

    tm.tools["synthesizer"] = SimpleNamespace(
        generate=generate, get_sleep_time=lambda: 0, get_engine=lambda: "eleven_turbo", cleanup=AsyncMock()
    )

    with patch("time.time", clock), patch(f"{MOD}.convert_to_request_log"):
        await tm._TaskManager__listen_synthesizer()
        assert len(tm.tools["output"].sent) == 1
        assert agent_speaking_ms(tm, clock, T0 + 30) == 2000
