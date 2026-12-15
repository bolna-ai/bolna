"""Turn-based (dashboard / simulation) chat is a text channel: no STT/TTS objects, text delivery that does not
depend on a per-packet flag, and a lifetime bound to the LLM loop instead of a transcriber socket."""

import asyncio
import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import WebSocketDisconnect
from pydantic import ValidationError

import bolna.agent_manager.task_manager as task_manager_module
from bolna.agent_manager.models import ComponentLatencies
from bolna.agent_manager.task_manager import TaskManager
from bolna.enums import ChatFirstTurn, HangupReason, LogComponent, LogDirection
from bolna.helpers.conversation_history import ConversationHistory
from bolna.helpers.utils import _request_log_row, create_ws_data_packet, format_messages
from bolna.llms.message_models import strip_internal_keys
from bolna.models import ConversationConfig
from bolna.input_handlers.default import DefaultInputHandler
from bolna.output_handlers.default import DefaultOutputHandler

MOD = "bolna.agent_manager.task_manager"
SENTINEL = create_ws_data_packet(None, {"io": "default", "eos": True})


def make_chat_tm():
    tm = TaskManager.__new__(TaskManager)
    tm.turn_based_conversation = True
    tm.textual_chat_agent = False
    tm.stream = False
    tm.run_id = "run-1"
    tm.tools = {"output": MagicMock(handle=AsyncMock(), close=MagicMock())}
    tm.queues = {"llm": asyncio.Queue(), "transcriber": asyncio.Queue()}
    tm.conversation_ended = False
    tm._end_of_conversation_in_progress = False
    tm.hangup_detail = None
    tm.user_spoke = False
    tm._chat_turn_in_flight = False
    tm._chat_last_activity_ts = time.time()
    tm.start_time = time.time()
    tm._TaskManager__get_updated_meta_info = lambda meta_info=None: dict(meta_info or {})
    tm._chat_transfer_declined = False
    tm.chat_first_turn = ChatFirstTurn.WELCOME
    tm.chat_language_switcher = None
    tm._chat_lid_turns = []
    tm._chat_reply_script = None
    tm._chat_lid_events = []
    # A tool follow-up records its own LLM row.
    tm.llm_latencies = ComponentLatencies()
    tm.llm_config = {}
    tm.conversation_start_init_ts = 0
    return tm


@pytest.fixture(autouse=True)
def request_log():
    """The chat loop writes a trace row per customer message; keep it off disk and observable."""
    with patch(f"{MOD}.convert_to_request_log") as log:
        yield log


def sent_texts(tm):
    return [call.args[0]["data"] for call in tm.tools["output"].handle.await_args_list]


# --- construction -----------------------------------------------------------------------------------------------


def test_setup_text_chat_builds_no_transcriber_or_synthesizer():
    tm = make_chat_tm()
    tm.tools = {}
    tm.task_config = {
        "tools_config": {
            "llm_agent": {"agent_task": "conversation"},
            "transcriber": {"provider": "deepgram", "model": "nova-3"},
            "synthesizer": {"provider": "elevenlabs", "buffer_size": 40},
        }
    }
    llm_config = {"model": "gpt-4.1-mini"}
    tm._TaskManager__setup_text_chat(llm_config)
    assert "transcriber" not in tm.tools and "synthesizer" not in tm.tools
    assert tm.transcriber_provider is None and tm.synthesizer_provider is None and tm.synthesizer_voice is None
    assert llm_config["buffer_size"] == 40


def test_a_chat_on_an_agent_stored_with_a_channel_bolna_has_no_handler_for_still_starts():
    """The FS-SIP `trunk` plane is swapped for a media edge at call time; a chat never gets that swap."""
    tm = make_chat_tm()
    tm.tools = {}
    tm.websocket = MagicMock()
    tm.mark_event_meta_data = MagicMock()
    tm.is_web_based_call = False
    tm.observable_variables = {}
    tm.task_config = {
        "toolchain": {"pipelines": [["transcriber", "llm", "synthesizer"]]},
        "tools_config": {"input": {"provider": "trunk"}, "output": {"provider": "trunk"}},
    }
    tm._TaskManager__setup_input_handlers(True, asyncio.Queue(), False)
    tm._TaskManager__setup_output_handlers(True, asyncio.Queue())
    assert isinstance(tm.tools["input"], DefaultInputHandler)
    assert isinstance(tm.tools["output"], DefaultOutputHandler)


@pytest.mark.parametrize(
    "transcriber, language",
    [
        ({"provider": "deepgram", "model": "nova-3", "language": "hi"}, "hi"),
        ({"provider": "deepgram", "language": "en", "multilingual": {"en": {}, "ta": {}}, "active": "ta"}, "ta"),
        (None, "en"),
    ],
)
def test_a_chat_takes_the_language_a_call_of_the_same_agent_would(transcriber, language):
    tm = make_chat_tm()
    tm.language = "en"  # the default every task manager starts from
    tm.task_config = {"tools_config": {"llm_agent": None, "transcriber": transcriber}}
    tm._TaskManager__setup_text_chat()
    assert tm.language == language


async def test_a_dashboard_chat_runs_in_the_agent_language():
    task_config = {
        "task_type": "conversation",
        "toolchain": {"execution": "sequential", "pipelines": [["llm"]]},
        "tools_config": {
            "llm_agent": {
                "agent_type": "simple_llm_agent",
                "agent_flow_type": "streaming",
                "llm_config": {"model": "gpt-4.1-mini", "provider": "openai", "max_tokens": 100, "temperature": 0.2},
            },
            "synthesizer": {
                "provider": "elevenlabs",
                "provider_config": {"voice": "Nila", "voice_id": "test", "model": "eleven_turbo_v2_5"},
                "stream": True,
                "buffer_size": 100,
            },
            "transcriber": {"provider": "deepgram", "model": "nova-3", "language": "hi", "stream": True},
            "input": {"provider": "default"},
            "output": {"provider": "default"},
        },
        "task_config": {},
    }
    tm = TaskManager("agent", 0, task_config, MagicMock(), turn_based_conversation=True)
    assert tm.language == "hi"


# --- output -----------------------------------------------------------------------------------------------------


async def test_chat_reply_goes_out_as_text_even_when_the_pipeline_asks_for_synthesis():
    tm = make_chat_tm()
    tm._synthesize = AsyncMock()
    meta_info = {"llm_start_time": time.time(), "type": "text", "sequence_id": 1}
    await tm._handle_llm_output("synthesizer", "Thank you, goodbye.", False, meta_info)
    assert sent_texts(tm) == ["Thank you, goodbye."]
    tm._synthesize.assert_not_awaited()


async def test_chat_synthesize_emits_text_and_never_touches_a_synthesizer():
    tm = make_chat_tm()
    await tm._synthesize({"data": "Node text", "meta_info": {"sequence_id": 1}})
    await tm._synthesize({"data": "9f86d08", "meta_info": {"sequence_id": 2, "is_md5_hash": True, "text": "Welcome!"}})
    assert sent_texts(tm) == ["Node text", "Welcome!"]
    assert all(call.args[0]["meta_info"]["type"] == "text" for call in tm.tools["output"].handle.await_args_list)


# --- lifetime ---------------------------------------------------------------------------------------------------


async def test_llm_loop_ends_on_the_disconnect_sentinel_and_records_why():
    tm = make_chat_tm()
    tm._run_llm_task = AsyncMock()
    tm.queues["llm"].put_nowait(create_ws_data_packet("hi", {"type": "text", "bypass_synth": True}))
    tm.queues["llm"].put_nowait(SENTINEL)
    await asyncio.wait_for(tm._listen_llm_input_queue(), timeout=2)
    tm._run_llm_task.assert_awaited_once()
    assert sent_texts(tm) == ["<beginning_of_stream>", "<end_of_stream>"]
    assert tm.hangup_detail == HangupReason.CLIENT_DISCONNECTED
    assert tm._chat_turn_in_flight is False


async def test_a_failed_turn_flushes_end_of_stream_and_keeps_the_chat_alive():
    tm = make_chat_tm()
    tm._run_llm_task = AsyncMock(side_effect=[RuntimeError("llm down"), None])
    for text in ("first", "second"):
        tm.queues["llm"].put_nowait(create_ws_data_packet(text, {"type": "text"}))
    tm.queues["llm"].put_nowait(SENTINEL)
    await asyncio.wait_for(tm._listen_llm_input_queue(), timeout=2)
    assert tm._run_llm_task.await_count == 2
    assert sent_texts(tm).count("<end_of_stream>") == 2


async def test_llm_loop_stops_once_the_conversation_ended_inside_a_turn():
    tm = make_chat_tm()

    async def end_call_turn(message):
        tm.conversation_ended = True

    tm._run_llm_task = AsyncMock(side_effect=end_call_turn)
    tm.queues["llm"].put_nowait(create_ws_data_packet("bye", {"type": "text"}))
    await asyncio.wait_for(tm._listen_llm_input_queue(), timeout=2)
    assert tm.hangup_detail is None  # the end_call path owns the reason


async def test_end_of_conversation_hands_the_chat_loop_its_sentinel():
    tm = make_chat_tm()
    tm.wait_for_current_message = AsyncMock()
    tm.hangup_triggered = False
    tm.hangup_message_queued = False
    tm.conversation_history = MagicMock()
    tm.history = []
    tm.llm_task = None
    tm._end_call_hangup_task = None
    tm.tools["input"] = MagicMock(stop_handler=AsyncMock())
    tm.voicemail_handler = MagicMock()
    await tm._TaskManager__process_end_of_conversation()
    packet = tm.queues["llm"].get_nowait()
    assert packet["meta_info"]["eos"] is True
    assert tm.conversation_ended is True
    tm.tools["input"].stop_handler.assert_awaited_once()


async def test_client_disconnect_wakes_the_chat_loop():
    handler = DefaultInputHandler.__new__(DefaultInputHandler)
    handler.queues = {"transcriber": asyncio.Queue(), "llm": asyncio.Queue()}
    handler.queue = None
    handler.running = True
    handler.turn_based_conversation = True
    handler.mark_event_meta_data = None
    handler.websocket = MagicMock(receive_json=AsyncMock(side_effect=WebSocketDisconnect()))
    await handler._listen()
    assert handler.queues["llm"].get_nowait()["meta_info"]["eos"] is True
    assert handler.running is False


async def test_watchdog_ends_an_idle_chat_and_a_too_long_chat():
    for elapsed_idle, elapsed_total, expected in (
        (1000, 10, HangupReason.INACTIVITY_TIMEOUT),
        (1, 4000, HangupReason.WEB_CALL_MAX_DURATION_REACHED),
    ):
        tm = make_chat_tm()
        tm._chat_last_activity_ts = time.time() - elapsed_idle
        tm.start_time = time.time() - elapsed_total
        tm._TaskManager__process_end_of_conversation = AsyncMock()
        with patch.object(task_manager_module, "CHAT_WATCHDOG_TICK_S", 0.001):
            await asyncio.wait_for(tm._TaskManager__chat_watchdog(), timeout=2)
        assert tm.hangup_detail == expected
        tm._TaskManager__process_end_of_conversation.assert_awaited_once()


async def test_watchdog_does_not_count_a_running_turn_as_idle():
    tm = make_chat_tm()
    tm._chat_last_activity_ts = time.time() - 1000
    tm._chat_turn_in_flight = True
    tm._TaskManager__process_end_of_conversation = AsyncMock()
    with patch.object(task_manager_module, "CHAT_WATCHDOG_TICK_S", 0.001):
        task = asyncio.create_task(tm._TaskManager__chat_watchdog())
        await asyncio.sleep(0.05)
        tm.conversation_ended = True
        await asyncio.wait_for(task, timeout=2)
    tm._TaskManager__process_end_of_conversation.assert_not_awaited()
    assert tm.hangup_detail is None


# --- tools ------------------------------------------------------------------------------------------------------


async def test_transfer_call_in_chat_tells_the_model_instead_of_posting_a_transfer():
    tm = make_chat_tm()
    tm.check_if_user_online = True
    tm.has_transfer = False
    tm.conversation_history = MagicMock()
    tm.conversation_history.get_copy.return_value = [{"role": "user", "content": "transfer me"}]
    tm._spawn_followup_meta_info = lambda meta_info: dict(meta_info)
    tm._TaskManager__do_llm_generation = AsyncMock()
    tm._execute_transfer_call_webhook = AsyncMock()
    tm.execute_function_call_task = None
    with patch(f"{MOD}.convert_to_request_log"):
        await tm._TaskManager__execute_function_call(
            url=None,
            method=None,
            param=None,
            api_token=None,
            headers=None,
            model_args=None,
            meta_info={"turn_id": 2, "response_uid": "r2", "sequence_id": 2},
            next_step="synthesizer",
            called_fun="transfer_call",
            model_response={},
            tool_call_id="tool-1",
        )
    tool_result = json.loads(tm.conversation_history.append_tool_result.call_args.args[1])
    assert tool_result["status"] == "unavailable"
    assert tm.has_transfer is False
    tm._execute_transfer_call_webhook.assert_not_awaited()
    assert tm._TaskManager__do_llm_generation.await_args.kwargs["should_bypass_synth"] is True


# --- review follow-ups ------------------------------------------------------------------------------------------


def test_a_chat_owes_a_conversation_payload_without_speech_legs():
    tm = make_chat_tm()
    tm._is_conversation_task = lambda: True
    assert tm._owes_conversation_payload(has_asr_tts=False) is True
    voice = make_chat_tm()
    voice.turn_based_conversation = False
    voice._is_conversation_task = lambda: True
    assert voice._owes_conversation_payload(has_asr_tts=False) is False  # no legs, no s2s, no chat: nothing ran
    assert voice._owes_conversation_payload(has_asr_tts=True) is True


async def test_repeated_turn_failures_end_the_chat_with_a_reason():
    tm = make_chat_tm()
    tm._run_llm_task = AsyncMock(side_effect=RuntimeError("boom"))
    ended = asyncio.Event()

    async def end_conversation():
        tm.conversation_ended = True
        ended.set()

    tm._TaskManager__process_end_of_conversation = AsyncMock(side_effect=end_conversation)
    for _ in range(5):
        tm.queues["llm"].put_nowait(create_ws_data_packet("again", {"type": "text"}))
    with patch.object(task_manager_module, "CHAT_MAX_CONSECUTIVE_TURN_FAILURES", 3):
        await asyncio.wait_for(tm._listen_llm_input_queue(), timeout=2)
    assert tm._run_llm_task.await_count == 3 and ended.is_set()
    assert tm.hangup_detail == HangupReason.LLM_ERROR
    assert sent_texts(tm).count("<end_of_stream>") == 2  # flushed after the two tolerated failures only


async def test_transfer_in_chat_is_declined_once_and_logged():
    tm = make_chat_tm()
    tm.check_if_user_online = True
    tm.has_transfer = False
    tm.conversation_history = MagicMock()
    tm.conversation_history.get_copy.return_value = []
    tm._spawn_followup_meta_info = lambda meta_info: dict(meta_info)
    tm._TaskManager__do_llm_generation = AsyncMock()
    tm._execute_transfer_call_webhook = AsyncMock()
    tm.execute_function_call_task = None

    async def transfer():
        await tm._TaskManager__execute_function_call(
            url=None,
            method=None,
            param=None,
            api_token=None,
            headers=None,
            model_args=None,
            meta_info={"turn_id": 2, "response_uid": "r2", "sequence_id": 2},
            next_step="synthesizer",
            called_fun="transfer_call",
            model_response={},
            tool_call_id="tool-1",
        )

    with patch(f"{MOD}.convert_to_request_log") as log:
        await transfer()
        await transfer()
    assert tm._TaskManager__do_llm_generation.await_count == 1  # the re-emitted transfer gets no second follow-up
    assert tm.conversation_history.append_tool_result.call_count == 2
    assert "already declined" in tm.conversation_history.append_tool_result.call_args.args[1]
    directions = [c.kwargs.get("direction") for c in log.call_args_list]
    assert directions.count("request") == 2 and directions.count("response") == 2
    tm._execute_transfer_call_webhook.assert_not_awaited()


async def test_audio_frames_are_dropped_in_a_text_chat():
    handler = DefaultInputHandler.__new__(DefaultInputHandler)
    handler.queues = {"transcriber": asyncio.Queue(), "llm": asyncio.Queue()}
    handler.turn_based_conversation = True
    handler.conversation_recording = None
    handler.input_types = {"audio": 1}
    await handler.process_message({"type": "audio", "data": "AAAA"})
    assert handler.queues["transcriber"].empty()


# --- text that arrives WITH a tool call -----------------------------------------------------------------------------


async def _generation_with_tool_call(textual_response, turn_based):
    """Drive __do_llm_generation_impl with an LLM that answers with ONE function-call chunk carrying
    `textual_response` (what openai_base yields when synthesize=False buffered the words before the call)."""
    from types import SimpleNamespace

    from bolna.llms.types import FunctionCallPayload, LatencyData, LLMStreamChunk

    tm = make_chat_tm()
    tm.turn_based_conversation = turn_based
    tm.hangup_triggered = False
    tm.language = "en"
    tm.function_call_in_flight = False
    tm.llm_latencies = SimpleNamespace(turn_latencies=[])
    tm._stamp_llm_latency_dict = MagicMock()
    tm.tools["input"] = MagicMock(reset_response_heard_by_user=MagicMock())
    tm._inject_language_instruction = lambda messages: messages
    tm.prompt_transcript_due = lambda speculative=False: False
    tm.language_lock_reminder_due = lambda: False
    tm._TaskManager__store_into_history = MagicMock()
    tm._commit_staged_assistant_history = MagicMock()
    tm._TaskManager__execute_function_call = AsyncMock()

    payload = FunctionCallPayload(
        called_fun="end_call", tool_call_id="tc1", model_response=[], textual_response=textual_response
    )

    async def generate(messages, synthesize, meta_info):
        # Real function-call chunks always carry latency data; the text is only read when they do.
        yield LLMStreamChunk(
            data=payload,
            is_function_call=True,
            function_name="end_call",
            end_of_stream=True,
            latency=LatencyData(sequence_id=1, first_token_latency_ms=120.0),
        )

    tm.tools["llm_agent"] = MagicMock(generate=generate)
    meta_info = {"llm_start_time": time.time(), "type": "text", "sequence_id": 1, "turn_id": 1}
    await TaskManager._TaskManager__do_llm_generation_impl(
        tm, [{"role": "user", "content": "no thanks"}], meta_info, "synthesizer"
    )
    return tm


async def test_goodbye_sent_with_the_end_call_tool_call_reaches_the_chat_client():
    """openai_base streams nothing while a tool call is assembled when synthesize=False, so in chat the
    goodbye the model put in front of end_call only exists as the chunk's textual_response. It must go out
    as a text frame before the tool runs, otherwise the end_call branch (which assumes the words were
    already streamed) skips the follow-up goodbye and the client sees nothing."""
    tm = await _generation_with_tool_call("Thanks for your time, goodbye.", turn_based=True)
    assert sent_texts(tm) == ["Thanks for your time, goodbye."]
    tm._commit_staged_assistant_history.assert_called_once_with(1)  # the words the user read enter history
    tm._TaskManager__execute_function_call.assert_awaited_once()
    assert (
        tm._TaskManager__execute_function_call.await_args.kwargs["textual_response"] == "Thanks for your time, goodbye."
    )


async def test_tool_call_without_text_sends_nothing_before_the_tool_runs():
    tm = await _generation_with_tool_call(None, turn_based=True)
    assert sent_texts(tm) == []
    tm._TaskManager__execute_function_call.assert_awaited_once()


async def test_voice_does_not_resend_text_that_was_already_streamed_to_tts():
    tm = await _generation_with_tool_call("Thanks for your time, goodbye.", turn_based=False)
    assert sent_texts(tm) == []
    tm._commit_staged_assistant_history.assert_not_called()  # voice commits when the audio is sent


def test_committed_tool_call_text_is_the_turn_the_tool_call_attaches_to():
    """End to end over the real history object: the goodbye staged with end_call is committed in chat, so the
    tool call lands on that assistant row instead of an empty placeholder and the transcript keeps the words."""
    from bolna.helpers.conversation_history import ConversationHistory

    tm = make_chat_tm()
    tm.conversation_history = ConversationHistory()
    tm.conversation_history.append_user("no thanks", turn_id=7)
    tm._pending_assistant_history = {}
    tm._committed_assistant_sequences = set()
    tm._rendered_before_failure = {}
    tm._sent_audio_sequences = set()
    tm._blocked_sequences = set()
    tm._pending_user_input = None
    tm._turn_msg_map = {}
    meta_info = {"sequence_id": 3, "turn_id": 7, "response_uid": "u1"}
    tm._stage_assistant_history(meta_info, "Thanks for your time, goodbye.")
    tm._commit_staged_assistant_history(meta_info["sequence_id"])
    tool_call = [{"id": "call_1", "type": "function", "function": {"name": "end_call", "arguments": "{}"}}]
    tm.conversation_history.attach_tool_calls_to_turn(7, tool_call)
    assistant = [m for m in tm.conversation_history.messages if m["role"] == "assistant"]
    assert len(assistant) == 1
    assert assistant[0]["content"] == "Thanks for your time, goodbye." and assistant[0]["tool_calls"] == tool_call
    assert tm._pending_assistant_history == {}


# --- how the chat opens ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config, opening",
    [
        ({}, ChatFirstTurn.WELCOME),
        ({"chat_first_turn": None}, ChatFirstTurn.WELCOME),
        ({"chat_first_turn": "llm"}, ChatFirstTurn.LLM),
        ({"chat_first_turn": "none"}, ChatFirstTurn.NONE),
        ({"chat_first_turn": "greeting"}, ChatFirstTurn.WELCOME),
    ],
)
def test_chat_first_turn_reads_the_agent_setting(config, opening):
    assert task_manager_module.chat_first_turn_of(config) == opening


@pytest.mark.parametrize(
    "agent_type, opening",
    [
        ("simple_llm_agent", ChatFirstTurn.LLM),
        ("graph_agent", ChatFirstTurn.WELCOME),
        ("knowledgebase_agent", ChatFirstTurn.WELCOME),
        ("multiagent", ChatFirstTurn.WELCOME),
    ],
)
def test_an_llm_opening_is_for_simple_agents_only(agent_type, opening):
    """Other agents would read the opening's instruction as the customer's words (graph routing, retrieval)."""
    assert task_manager_module.chat_first_turn_of({"chat_first_turn": "llm"}, agent_type) == opening
    assert task_manager_module.chat_first_turn_of({"chat_first_turn": "none"}, agent_type) == ChatFirstTurn.NONE


def test_the_agent_model_takes_the_chat_first_turn():
    assert ConversationConfig().chat_first_turn == ChatFirstTurn.WELCOME
    assert ConversationConfig(chat_first_turn="llm").chat_first_turn == ChatFirstTurn.LLM
    with pytest.raises(ValidationError):
        ConversationConfig(chat_first_turn="greeting")


async def test_an_llm_opening_runs_before_the_customer_writes():
    tm = make_chat_tm()
    tm.chat_first_turn = ChatFirstTurn.LLM
    tm._run_llm_task = AsyncMock()
    tm.queues["llm"].put_nowait(create_ws_data_packet("mera RC kab aayega", {"type": "text"}))
    tm.queues["llm"].put_nowait(SENTINEL)
    await asyncio.wait_for(tm._listen_llm_input_queue(), timeout=2)
    opening, message = (call.args[0] for call in tm._run_llm_task.await_args_list)
    assert opening["data"] == task_manager_module.CHAT_OPENING_INSTRUCTION
    assert opening["meta_info"][task_manager_module.CHAT_OPENING_META_KEY] is True
    assert message["data"] == "mera RC kab aayega"
    assert task_manager_module.CHAT_OPENING_META_KEY not in message["meta_info"]
    assert sent_texts(tm) == ["<beginning_of_stream>", "<end_of_stream>"] * 2
    # The opening is the agent's turn, not the customer's.
    assert tm._chat_turn_in_flight is False


@pytest.mark.parametrize("opening", [ChatFirstTurn.WELCOME, ChatFirstTurn.NONE])
async def test_other_openings_wait_for_the_customer(opening):
    tm = make_chat_tm()
    tm.chat_first_turn = opening
    tm._run_llm_task = AsyncMock()
    tm.queues["llm"].put_nowait(create_ws_data_packet("hello", {"type": "text"}))
    tm.queues["llm"].put_nowait(SENTINEL)
    await asyncio.wait_for(tm._listen_llm_input_queue(), timeout=2)
    assert [call.args[0]["data"] for call in tm._run_llm_task.await_args_list] == ["hello"]


async def test_a_failed_llm_opening_still_serves_the_customer():
    tm = make_chat_tm()
    tm.chat_first_turn = ChatFirstTurn.LLM
    tm._run_llm_task = AsyncMock(side_effect=[RuntimeError("llm down"), None])
    tm.queues["llm"].put_nowait(create_ws_data_packet("hello", {"type": "text"}))
    tm.queues["llm"].put_nowait(SENTINEL)
    await asyncio.wait_for(tm._listen_llm_input_queue(), timeout=2)
    assert tm._run_llm_task.await_count == 2
    assert sent_texts(tm) == ["<beginning_of_stream>", "<end_of_stream>"] * 2


async def test_an_opening_that_cannot_be_sent_still_serves_the_customer():
    tm = make_chat_tm()
    tm.chat_first_turn = ChatFirstTurn.LLM
    tm._run_llm_task = AsyncMock()
    tm.tools["output"].handle = AsyncMock(side_effect=[ConnectionError("socket send failed"), None, None])
    tm.queues["llm"].put_nowait(create_ws_data_packet("hello", {"type": "text"}))
    tm.queues["llm"].put_nowait(SENTINEL)
    await asyncio.wait_for(tm._listen_llm_input_queue(), timeout=2)
    assert [call.args[0]["data"] for call in tm._run_llm_task.await_args_list] == ["hello"]
    assert tm._chat_turn_in_flight is False


def make_turn_tm():
    tm = make_chat_tm()
    tm.task_id = 1
    tm.task_config = {"task_type": "conversation", "tools_config": {"llm_agent": {"agent_type": "simple_llm_agent"}}}
    tm.llm_config = {"model": "gpt-4.1-mini"}
    tm.use_llm_to_determine_hangup = False
    tm.llm_processed_request_ids = set()
    tm.current_request_id = None
    tm.conversation_history = ConversationHistory([{"role": "system", "content": "You are an RC assistant."}])
    tm._get_next_step = MagicMock(return_value="output")
    tm._append_eager_llm_stub = MagicMock()
    tm._TaskManager__do_llm_generation = AsyncMock()
    return tm


async def test_the_opening_instruction_reaches_the_llm_but_never_the_transcript():
    tm = make_turn_tm()
    meta_info = {"type": "text", task_manager_module.CHAT_OPENING_META_KEY: True}
    with patch(f"{MOD}.convert_to_request_log"):
        await tm._process_conversation_task(
            create_ws_data_packet(task_manager_module.CHAT_OPENING_INSTRUCTION, meta_info), 0, meta_info
        )
    sent = tm._TaskManager__do_llm_generation.await_args.args[0]
    assert strip_internal_keys(sent)[-1] == {"role": "user", "content": task_manager_module.CHAT_OPENING_INSTRUCTION}
    assert task_manager_module.CHAT_OPENING_INSTRUCTION not in format_messages(tm.conversation_history.get_copy())


async def test_a_tool_call_in_the_opening_keeps_the_instruction_in_its_follow_up():
    tm = make_turn_tm()
    meta_info = {"type": "text", task_manager_module.CHAT_OPENING_META_KEY: True}
    with patch(f"{MOD}.convert_to_request_log"):
        await tm._process_conversation_task(
            create_ws_data_packet(task_manager_module.CHAT_OPENING_INSTRUCTION, meta_info), 0, meta_info
        )
    tool_call = {"id": "call-1", "type": "function", "function": {"name": "check_rc", "arguments": "{}"}}
    tm.conversation_history.append_assistant("", tool_calls=[tool_call])
    tm.conversation_history.append_tool_result("call-1", '{"status": "dispatched"}')
    # Tool-call follow-ups rebuild their request from the history, not from the opening's first request.
    follow_up = strip_internal_keys(tm.conversation_history.get_copy())
    assert [m["role"] for m in follow_up] == ["system", "user", "assistant", "tool"]
    assert follow_up[1]["content"] == task_manager_module.CHAT_OPENING_INSTRUCTION


async def test_a_customer_message_is_stored_as_before():
    tm = make_turn_tm()
    with patch(f"{MOD}.convert_to_request_log"):
        await tm._process_conversation_task(create_ws_data_packet("hello", {"type": "text"}), 0, {"type": "text"})
    assert tm.conversation_history.get_copy()[-1] == {"role": "user", "content": "hello"}


async def test_the_reply_language_is_settled_before_the_reply_is_written():
    tm = make_chat_tm()
    order = MagicMock()
    tm._TaskManager__chat_language_turn = AsyncMock(side_effect=lambda text: order("language", text))
    tm._run_llm_task = AsyncMock(side_effect=lambda packet: order("reply", packet["data"]))
    tm.queues["llm"].put_nowait(create_ws_data_packet("en RC eppo varum", {"type": "text"}))
    tm.queues["llm"].put_nowait(SENTINEL)
    await asyncio.wait_for(tm._listen_llm_input_queue(), timeout=2)
    assert [c.args for c in order.call_args_list] == [("language", "en RC eppo varum"), ("reply", "en RC eppo varum")]


# --- the customer's turn in the execution trace ----------------------------------------------------------------------


async def test_each_customer_message_is_a_trace_row(request_log):
    tm = make_chat_tm()
    tm._run_llm_task = AsyncMock()
    for text in ("mera RC kab aayega", "ok"):
        tm.queues["llm"].put_nowait(create_ws_data_packet(text, {"type": "text"}))
    tm.queues["llm"].put_nowait(SENTINEL)
    await asyncio.wait_for(tm._listen_llm_input_queue(), timeout=2)
    rows = [c.kwargs for c in request_log.call_args_list if c.kwargs["component"] == LogComponent.CHAT_MESSAGE]
    assert [row["message"] for row in rows] == ["mera RC kab aayega", "ok"]
    assert all(row["direction"] == LogDirection.REQUEST and row["run_id"] == "run-1" for row in rows)


async def test_the_llm_openings_instruction_is_not_a_customer_row(request_log):
    tm = make_chat_tm()
    tm.chat_first_turn = ChatFirstTurn.LLM
    tm._run_llm_task = AsyncMock()
    tm.queues["llm"].put_nowait(SENTINEL)
    await asyncio.wait_for(tm._listen_llm_input_queue(), timeout=2)
    assert not [c for c in request_log.call_args_list if c.kwargs["component"] == LogComponent.CHAT_MESSAGE]


def test_a_customer_row_keeps_its_text_in_the_trace_columns():
    log = {
        "time": "t",
        "direction": "request",
        "leg_id": "-",
        "sequence_id": 3,
        "model": None,
        "cached": False,
        "is_final": False,
        "engine": None,
    }
    chat_row = _request_log_row({**log, "component": LogComponent.CHAT_MESSAGE, "data": "mera RC kab aayega"})
    transcriber_row = _request_log_row({**log, "component": LogComponent.TRANSCRIBER, "data": "x"})
    assert chat_row[6] == "mera RC kab aayega"
    assert len(chat_row) == len(transcriber_row)
    assert LogComponent.CHAT_MESSAGE.display_name == "Customer message"
