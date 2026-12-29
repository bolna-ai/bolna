"""What the caller says while a tool call runs must still reach the LLM.

Starting a turn mid tool call would re-emit the tool, so those finals are held back. They
have to be delivered once the call settles, or the caller's words are lost for good.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from bolna.agent_manager.interruption_manager import InterruptionManager
from bolna.agent_manager.task_manager import TaskManager
from bolna.llms.types import FunctionCallPayload, LLMStreamChunk


def _final(content, **meta):
    return {
        "data": {"type": "transcript", "content": content},
        "meta_info": {"io": "plivo", "sequence_id": 2, "request_id": "req-1", **meta},
    }


def _llm_turn(tm):
    return TaskManager._TaskManager__do_llm_generation_impl(
        tm, [], {"turn_id": 1}, "synthesizer", should_trigger_function_call=True
    )


class _Call:
    """The real listener and LLM loop around a tool the test finishes by hand."""

    def __init__(self):
        self.audio_playing = False
        self.tool_started = asyncio.Event()
        self.tool_may_finish = asyncio.Event()
        self.tool_runs = 0
        self.tool_error = None
        self.events = []

        tm = self.tm = MagicMock()
        tm.hangup_triggered = False
        tm.conversation_ended = False
        tm._end_call_in_progress = False
        tm._hangup_interruptible_window = False
        tm.has_transfer = False
        tm.stream = True
        tm.history = []
        tm.response_in_pipeline = False
        tm.answer_speech_over_welcome = False
        tm._collecting_welcome_speech = False
        tm.function_call_in_flight = False
        tm._deferred_transcripts = []
        tm.output_task = MagicMock()
        tm.eager_llm_task = None
        tm.eager_meta_info = None
        tm.regen_settle_armed = MagicMock(return_value=False)
        tm._run_llm_task = AsyncMock()
        tm.transcriber_output_queue = asyncio.Queue()
        tm.process_transcriber_request = AsyncMock(return_value=0)
        tm._get_next_step = MagicMock(return_value="llm")
        tm.graph_node = MagicMock(return_value=None)
        tm.tools = {"input": MagicMock(), "transcriber": MagicMock(spec=[]), "llm_agent": MagicMock()}
        tm.tools["input"].welcome_message_played = MagicMock(return_value=True)
        tm.tools["input"].is_audio_being_played_to_user = MagicMock(side_effect=lambda: self.audio_playing)
        tm.tools["llm_agent"].generate = self._generate
        tm.interruption_manager = InterruptionManager(number_of_words_for_interruption=2)
        tm._maybe_update_tts_language = AsyncMock()
        tm._handle_transcriber_output = AsyncMock(side_effect=self._on_turn)
        tm._end_call_on_component_error = AsyncMock()
        tm._report_component_health = AsyncMock()
        tm.task_config = {"tools_config": {"transcriber": {"provider": "deepgram"}}}
        tm._TaskManager__get_updated_meta_info = MagicMock(side_effect=lambda m: m)
        tm._TaskManager__cleanup_downstream_tasks = AsyncMock()
        tm._TaskManager__execute_function_call = self._execute_tool
        for name in ("_should_ignore_transcriber_input", "_release_deferred_transcripts", "_listen_transcriber"):
            if method := getattr(TaskManager, name, None):
                setattr(tm, name, method.__get__(tm, TaskManager))

    async def _generate(self, *args, **kwargs):
        yield LLMStreamChunk(
            data=FunctionCallPayload(called_fun="refund"), is_function_call=True, function_name="refund"
        )

    async def _execute_tool(self, **kwargs):
        self.tool_runs += 1
        self.tool_started.set()
        await self.tool_may_finish.wait()
        if self.tool_error:
            raise self.tool_error
        self.events.append("tool result")

    async def _on_turn(self, next_task, transcriber_message, meta_info):
        self.events.append(transcriber_message)

    async def __aenter__(self):
        self.listener = asyncio.create_task(self.tm._listen_transcriber())
        self.llm_task = asyncio.create_task(_llm_turn(self.tm))
        await asyncio.wait_for(self.tool_started.wait(), 1)
        return self

    async def __aexit__(self, *exc):
        for task in (self.listener, self.llm_task):
            task.cancel()
        await asyncio.gather(self.listener, self.llm_task, return_exceptions=True)

    async def hear(self, *messages):
        for message in messages:
            self.tm.transcriber_output_queue.put_nowait(message)
        await self.settle()

    async def finish_tool(self):
        self.tool_may_finish.set()
        await asyncio.wait({self.llm_task}, timeout=1)
        await self.settle()

    async def settle(self):
        await asyncio.sleep(0.02)
        assert not self.listener.done()

    @property
    def turns(self):
        return [c.args[1] for c in self.tm._handle_transcriber_output.await_args_list]


async def test_words_during_tool_call_are_delivered_once_after_the_result():
    async with _Call() as call:
        await call.hear(_final("also change my delivery address"))
        assert call.turns == []
        assert not call.llm_task.done()

        await call.finish_tool()
        assert call.events == ["tool result", "also change my delivery address"]
        assert call.tool_runs == 1


async def test_several_sentences_become_one_turn_in_spoken_order():
    async with _Call() as call:
        await call.hear(_final("also change my address", user_energy_start_ts_wall=10.0))
        await call.hear(_final(" and cancel the other order ", user_stop_ts_wall=14.0))
        await call.finish_tool()

        assert call.turns == ["also change my address and cancel the other order"]
        meta = call.tm._handle_transcriber_output.await_args.args[2]
        assert meta["user_energy_start_ts_wall"] == 10.0
        assert meta["user_stop_ts_wall"] == 14.0


async def test_held_words_go_ahead_of_a_final_already_waiting():
    async with _Call() as call:
        await call.hear(_final("also change my address"))
        # The listener has not picked this one up yet when the call settles.
        call.listener.cancel()
        await asyncio.gather(call.listener, return_exceptions=True)
        call.tm.transcriber_output_queue.put_nowait(_final("are you still there"))
        call.tool_may_finish.set()
        await asyncio.wait({call.llm_task}, timeout=1)
        call.listener = asyncio.create_task(call.tm._listen_transcriber())
        await call.settle()

        assert call.turns == ["also change my address", "are you still there"]


@pytest.mark.parametrize("how", ["error", "cancelled"])
async def test_failed_tool_still_delivers_the_words(how):
    async with _Call() as call:
        await call.hear(_final("also change my address"))
        if how == "cancelled":
            call.llm_task.cancel()
        else:
            call.tool_error = RuntimeError("webhook timed out")
        await call.finish_tool()

        assert call.turns == ["also change my address"]
        assert call.tm.function_call_in_flight is False


@pytest.mark.parametrize("state", ["hangup_triggered", "_end_call_in_progress", "has_transfer"])
async def test_nothing_is_delivered_once_the_call_is_ending(state):
    async with _Call() as call:
        await call.hear(_final("also change my address"))
        setattr(call.tm, state, True)
        await call.finish_tool()
        assert call.turns == []


@pytest.mark.parametrize("audio_playing, turns", [(True, []), (False, ["okay"])])
async def test_short_okay_follows_the_false_interruption_rule(audio_playing, turns):
    async with _Call() as call:
        await call.hear(_final("okay"))
        call.audio_playing = audio_playing
        await call.finish_tool()
        assert call.turns == turns


async def test_silent_caller_adds_no_turn():
    async with _Call() as call:
        await call.finish_tool()
        assert call.turns == []
        assert call.tm.transcriber_output_queue.empty()


async def test_no_speculative_turn_starts_during_a_tool_call():
    # It would append a user row for words that are also held back, so the LLM would see them twice.
    async with _Call() as call:
        call.tm.tools["transcriber"].eager_end_of_turn = True
        await call.hear(
            {"data": {"type": "eager_end_of_turn", "content": "also change my address"}, "meta_info": {}},
            _final("also change my address"),
        )
        call.tm._run_llm_task.assert_not_called()
        assert call.tm.history == []

        await call.finish_tool()
        assert call.turns == ["also change my address"]


async def test_turn_a_speculative_reply_already_answers_is_not_repeated():
    # The speculative reply itself launched the tool: its user row is in history already.
    async with _Call() as call:
        call.tm.eager_llm_task = call.llm_task
        call.tm.eager_meta_info = {"eager_transcript": "refund my order please"}
        final = _final("refund my order please")
        final["data"]["was_eager"] = True
        await call.hear(final, _final("also change my address"))
        await call.finish_tool()
        assert call.turns == ["also change my address"]


async def test_blank_final_is_not_held():
    async with _Call() as call:
        await call.hear(_final("cancel my order"), _final(" "), _final("and call me back"))
        await call.finish_tool()
        assert call.turns == ["cancel my order and call me back"]


async def test_only_a_blank_final_adds_no_turn():
    async with _Call() as call:
        await call.hear(_final("  "))
        await call.finish_tool()
        assert call.turns == []


async def test_words_spoken_across_chained_tool_calls_wait_for_the_last_one():
    async with _Call() as call:
        run_tool = call.tm._TaskManager__execute_function_call
        second_started, second_may_finish = asyncio.Event(), asyncio.Event()

        async def second_tool(**kwargs):
            second_started.set()
            await second_may_finish.wait()
            call.events.append("second result")

        # The first tool has already been entered, so its follow-up is chained from the outside.
        async def chain():
            await run_tool()
            call.tm._TaskManager__execute_function_call = second_tool
            await _llm_turn(call.tm)

        call.llm_task.cancel()
        await asyncio.gather(call.llm_task, return_exceptions=True)
        call.events.clear()
        call.tm._TaskManager__execute_function_call = lambda **kwargs: chain()
        call.llm_task = asyncio.create_task(_llm_turn(call.tm))
        await call.hear(_final("change my address"))
        call.tool_may_finish.set()
        await asyncio.wait_for(second_started.wait(), 1)
        await call.hear(_final("and cancel the other one"))
        assert call.turns == []

        second_may_finish.set()
        await call.settle()
        assert call.events == ["tool result", "second result", "change my address and cancel the other one"]
