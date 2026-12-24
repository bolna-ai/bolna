"""A caller who talks over the welcome is answered once it ends, as one turn, unless it was a voicemail greeting.

The welcome cannot be interrupted, so a "hello? who is this?" spoken over a long welcome used to be dropped, and
the agent then waited in silence for a caller who had already spoken. An account granted the change keeps that
speech while the agent's discard switch is off; with the switch on, or without the grant, it is still dropped.
"""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from bolna.agent_manager.interruption_manager import InterruptionManager
from bolna.agent_manager.task_manager import TaskManager
from bolna.agent_manager.voicemail_handler import VoicemailHandler

WELCOME = "Hello, this is Riya from Acme Clinic. Am I speaking with the patient?"


async def _never_answers(*args):
    await asyncio.Event().wait()


def _tm(monkeypatch, *, granted=True, discard=False, voicemail="No"):
    """A TaskManager built from config, so speech goes through the real turn path."""
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    monkeypatch.setattr("bolna.agent_manager.task_manager.convert_to_request_log", MagicMock())
    monkeypatch.setattr("bolna.agent_manager.voicemail_handler.convert_to_request_log", MagicMock())
    config = {
        "task_type": "conversation",
        "toolchain": {"execution": "sequential", "pipelines": [["transcriber", "llm", "synthesizer"]]},
        "tools_config": {
            "llm_agent": {
                "agent_type": "simple_llm_agent",
                "agent_flow_type": "streaming",
                "llm_config": {"model": "gpt-5.4-mini", "provider": "openai", "max_tokens": 150, "temperature": 1},
            },
            "synthesizer": {
                "provider": "elevenlabs",
                "provider_config": {"voice": "Nila", "voice_id": "test", "model": "eleven_turbo_v2_5"},
                "stream": True,
                "buffer_size": 100,
            },
            "transcriber": {"provider": "deepgram", "model": "nova-3", "language": "en", "stream": True},
            "input": {"provider": "default"},
            "output": {"provider": "default"},
        },
        "task_config": {"answer_speech_over_welcome": granted, "discard_pre_welcome_utterance": discard},
    }
    connected_caller = MagicMock(receive_json=AsyncMock(side_effect=_never_answers))  # sends nothing, never hangs up
    tm = TaskManager("agent", 0, config, connected_caller, agent_welcome_message=WELCOME)
    tm.conversation_history.append_welcome_message(WELCOME)
    tm.tools["input"].is_welcome_message_played = False
    tm.tools["transcriber"].meta_info = {"io": "default", "sequence": 0}
    tm.kickoff_llm_generation = MagicMock()
    tm.process_call_hangup = AsyncMock()
    tm.voicemail_handler.enabled = voicemail is not None
    tm.tools["llm_agent"].check_for_voicemail = AsyncMock(return_value=({"is_voicemail": voicemail or "No"}, {}))
    return tm


async def _final(tm, text):
    meta_info = tm._TaskManager__get_updated_meta_info({"io": "default", "sequence": 0})
    await tm._handle_transcriber_output("llm", text, meta_info)


async def _welcome_ends(tm):
    tm.tools["input"].is_welcome_message_played = True
    await asyncio.wait_for(tm._TaskManager__handle_accumulated_message(), timeout=2)


def _answered(tm):
    return [call.args[0] for call in tm.kickoff_llm_generation.call_args_list]


def _judged(tm):
    return [call.args[0] for call in tm.tools["llm_agent"].check_for_voicemail.call_args_list]


async def test_speech_over_the_welcome_is_answered_once_it_ends(monkeypatch):
    tm = _tm(monkeypatch)
    await _final(tm, " hello? who is this?")  # Deepgram finals start with a space
    assert _answered(tm) == []
    await _welcome_ends(tm)
    assert _answered(tm) == ["hello? who is this?"]
    assert [m["content"] for m in tm.conversation_history.messages if m["role"] == "user"] == ["hello? who is this?"]


async def test_everything_said_over_the_welcome_is_one_turn(monkeypatch):
    tm = _tm(monkeypatch)
    await _final(tm, " hello?")
    await _final(tm, " who is this?")
    await _welcome_ends(tm)
    assert _answered(tm) == ["hello? who is this?"]


async def test_a_sentence_running_past_the_welcome_joins_what_was_said_over_it(monkeypatch):
    tm = _tm(monkeypatch)
    await _final(tm, " hello, I wanted to ask")
    tm._welcome_sentence_ended.clear()  # an interim of the next words arrived over the welcome
    tm.tools["input"].is_welcome_message_played = True
    answering = asyncio.create_task(tm._TaskManager__handle_accumulated_message())
    await asyncio.sleep(0.3)
    assert _answered(tm) == []  # still waiting for the caller to finish
    await _final(tm, " about my appointment")
    await asyncio.wait_for(answering, timeout=2)
    assert _answered(tm) == ["hello, I wanted to ask about my appointment"]


async def test_no_timer_cuts_a_sentence_whose_final_is_slow(monkeypatch):
    # The transcriber ends every sentence itself, forcing a final when its provider stalls, so no clock guesses.
    tm = _tm(monkeypatch)
    await _final(tm, " hello?")
    tm._welcome_sentence_ended.clear()
    tm.interruption_manager.last_interim_ts = time.time() - 5  # no new words for seconds, final not here yet
    tm.tools["input"].is_welcome_message_played = True
    answering = asyncio.create_task(tm._TaskManager__handle_accumulated_message())
    await asyncio.sleep(0.3)
    assert _answered(tm) == []
    await _final(tm, " is anyone there")
    await asyncio.wait_for(answering, timeout=2)
    assert _answered(tm) == ["hello? is anyone there"]


def _judge_by_length(min_words):
    """A model that only recognises a greeting with at least min_words words, as with "hi" and "for calling"."""

    async def judge(text, prompt):
        return {"is_voicemail": "Yes" if len(text.split()) >= min_words else "No"}, {}

    return AsyncMock(side_effect=judge)


async def test_a_clear_greeting_still_ends_the_call_before_the_welcome_finishes(monkeypatch):
    # As before the change: voicemail ends the call without playing the rest of the welcome into it.
    tm = _tm(monkeypatch, voicemail="Yes")
    await _final(tm, " you have reached the voicemail of")
    await asyncio.sleep(0)
    tm.process_call_hangup.assert_awaited_once()
    assert tm.tools["input"].welcome_message_played() is False


async def test_a_greeting_that_reads_as_voicemail_only_whole_is_caught_when_the_welcome_ends(monkeypatch):
    tm = _tm(monkeypatch)
    tm.tools["llm_agent"].check_for_voicemail = _judge_by_length(3)
    for piece in (" hi", " for calling"):
        await _final(tm, piece)
        await asyncio.sleep(0)
    tm.process_call_hangup.assert_not_awaited()  # no piece alone looks like voicemail
    await _welcome_ends(tm)
    assert _judged(tm)[-1] == "hi for calling"
    tm.process_call_hangup.assert_awaited_once()
    assert _answered(tm) == []


async def test_speech_judged_not_voicemail_is_answered_without_a_second_check(monkeypatch):
    tm = _tm(monkeypatch, voicemail="No")
    await _final(tm, " hello?")
    await _welcome_ends(tm)
    assert [text.strip() for text in _judged(tm)] == ["hello?"]  # the piece check, reused for the same text
    assert _answered(tm) == ["hello?"]


async def test_a_reply_while_the_voicemail_check_runs_joins_the_held_turn(monkeypatch):
    tm = _tm(monkeypatch)

    async def judge(text, prompt):
        if text == "hello? are you there":
            await _final(tm, " yes")  # the caller answers the welcome's question while the whole text is judged
        return {"is_voicemail": "No"}, {}

    tm.tools["llm_agent"].check_for_voicemail = AsyncMock(side_effect=judge)
    await _final(tm, " hello?")
    await _final(
        tm, " are you there"
    )  # skipped by the one-check-at-a-time gate, so the whole text is judged at the end
    await _welcome_ends(tm)
    assert _answered(tm) == ["hello? are you there yes"]
    # "yes" came after the verdict, so the turn is checked again in the background like any turn.
    await asyncio.wait([tm.voicemail_handler.check_task], timeout=1)
    assert _judged(tm)[-1] == "hello? are you there yes"


async def test_a_stuck_voicemail_check_does_not_keep_the_caller_waiting(monkeypatch):
    tm = _tm(monkeypatch)
    monkeypatch.setattr("bolna.agent_manager.task_manager.WELCOME_SPEECH_VOICEMAIL_WAIT_S", 0.1)
    tm.tools["llm_agent"].check_for_voicemail = AsyncMock(side_effect=_never_answers)
    await _final(tm, " hello?")
    await _welcome_ends(tm)
    assert _answered(tm) == ["hello?"]
    await _final(tm, " can you hear me")
    assert len(_answered(tm)) == 2  # later speech is answered, not held
    tm.voicemail_handler.cancel_task()


async def test_held_speech_is_not_answered_once_teardown_cancels_its_check(monkeypatch):
    tm = _tm(monkeypatch)
    tm.tools["llm_agent"].check_for_voicemail = AsyncMock(side_effect=_never_answers)
    await _final(tm, " hello?")
    tm.tools["input"].is_welcome_message_played = True
    answering = asyncio.create_task(tm._TaskManager__handle_accumulated_message())
    await asyncio.sleep(0.05)
    tm.voicemail_handler.check_task.cancel()  # as run()'s teardown does
    await asyncio.wait([answering], timeout=1)
    assert _answered(tm) == []
    assert tm._collecting_welcome_speech is False


async def test_speech_after_the_held_turn_is_answered_not_held(monkeypatch):
    tm = _tm(monkeypatch)
    await _final(tm, " hello?")
    await _welcome_ends(tm)
    await _final(tm, " I wanted to book an appointment")
    # Answered, not held; the reply to "hello?" never played, so bolna's usual merge folds it in.
    assert len(_answered(tm)) == 2
    assert _answered(tm)[-1].endswith("I wanted to book an appointment")


async def test_the_welcome_heard_back_as_caller_speech_is_not_answered(monkeypatch):
    tm = _tm(monkeypatch)
    await _final(tm, " this is riya from acme clinic am i speaking")
    await _final(tm, " hello?")
    await _welcome_ends(tm)
    assert _answered(tm) == ["hello?"]


async def test_a_silent_caller_gets_no_reply_and_no_check(monkeypatch):
    tm = _tm(monkeypatch)
    await _welcome_ends(tm)
    assert _answered(tm) == []
    assert _judged(tm) == []


async def test_the_discard_switch_still_drops_speech_over_the_welcome(monkeypatch):
    tm = _tm(monkeypatch, discard=True)
    await _final(tm, " hello?")
    await _welcome_ends(tm)
    assert _answered(tm) == []


async def test_without_the_grant_speech_over_the_welcome_is_still_dropped(monkeypatch):
    tm = _tm(monkeypatch, granted=False)
    await _final(tm, " hello?")
    await _welcome_ends(tm)
    assert _answered(tm) == []


async def test_nothing_is_answered_once_a_hangup_is_under_way(monkeypatch):
    # process_call_hangup lets the welcome finish before its goodbye, so the welcome can end mid-hangup.
    tm = _tm(monkeypatch)
    await _final(tm, " hello?")
    await asyncio.sleep(0)  # its piece check runs during the welcome
    tm.hangup_triggered = True
    await _welcome_ends(tm)
    assert _answered(tm) == []
    assert [text.strip() for text in _judged(tm)] == ["hello?"]  # nothing more is judged once the call is ending


async def test_the_answer_is_not_timed_from_speech_over_the_welcome(monkeypatch):
    # Timed from the caller's words, the answer would report the rest of the welcome as response latency.
    tm = _tm(monkeypatch)
    tm.interruption_manager.on_user_speech_ended(user_stop_ts_wall=time.time() - 14)  # the listener, on the final
    await _final(tm, " hello?")
    await _welcome_ends(tm)
    tm.interruption_manager.on_agent_speech_started(sequence_id=5)  # the answer's first audio
    assert tm.interruption_manager.user_bot_latencies[-1]["latency_ms"] is None


async def test_a_failed_answer_is_logged_not_swallowed(monkeypatch, caplog):
    tm = _tm(monkeypatch)
    await _final(tm, " hello?")
    tm.tools["transcriber"].meta_info = None  # a transcriber swapped in by failover has none until its first packet
    with caplog.at_level("ERROR"):
        await _welcome_ends(tm)
    assert _answered(tm) == []
    assert any("held over the welcome" in r.message for r in caplog.records)


def _listener(*, welcome_played=False):
    """Only the attributes the transcriber loop reads, so one event can be driven through it."""
    tm = MagicMock()
    tm.hangup_triggered = False
    tm._end_call_in_progress = False
    tm.has_transfer = False
    tm.stream = True
    tm.answer_speech_over_welcome = True
    tm.discard_pre_welcome_utterance = False
    tm._welcome_sentence_ended = asyncio.Event()
    tm._welcome_sentence_ended.set()
    tm._collecting_welcome_speech = False
    tm.transcriber_output_queue = asyncio.Queue()
    tm.process_transcriber_request = AsyncMock(return_value=0)
    tm._get_next_step = MagicMock(return_value="llm")
    tm.tools = {"input": MagicMock(), "transcriber": MagicMock()}
    tm.tools["input"].welcome_message_played = MagicMock(return_value=welcome_played)
    tm.interruption_manager = InterruptionManager(number_of_words_for_interruption=2)
    tm._should_ignore_transcriber_input = TaskManager._should_ignore_transcriber_input.__get__(tm, TaskManager)
    tm._listen_transcriber = TaskManager._listen_transcriber.__get__(tm, TaskManager)
    return tm


async def _deliver(tm, data):
    await tm.transcriber_output_queue.put({"data": data, "meta_info": {"io": "plivo", "sequence_id": 2}})
    try:
        await asyncio.wait_for(tm._listen_transcriber(), timeout=0.3)
    except asyncio.TimeoutError:
        pass


async def test_an_interim_over_the_welcome_marks_the_caller_as_still_talking():
    tm = _listener()
    await _deliver(tm, {"type": "interim_transcript_received", "content": "hello I wanted"})
    assert not tm._welcome_sentence_ended.is_set()
    assert tm._collecting_welcome_speech is True
    tm._trigger_voicemail_check.assert_called_once()  # still checked as it comes, as before the change


async def test_an_utterance_end_closes_the_callers_sentence():
    tm = _listener(welcome_played=True)
    tm._welcome_sentence_ended.clear()
    await _deliver(tm, {"type": "speech_ended"})
    assert tm._welcome_sentence_ended.is_set()


async def test_a_final_dropped_as_a_false_interruption_still_ends_the_callers_sentence():
    # A short word over a prompt the agent is playing is dropped before it can join the held text.
    tm = _listener(welcome_played=True)
    tm._welcome_sentence_ended.clear()
    tm.tools["input"].is_audio_being_played_to_user = MagicMock(return_value=True)
    await _deliver(tm, {"type": "transcript", "content": "hmm"})
    assert tm._welcome_sentence_ended.is_set()
    tm._handle_transcriber_output.assert_not_called()


async def test_no_speculative_reply_starts_while_speech_over_the_welcome_is_held():
    # The reply would answer only the words after the welcome, and the held turn would answer again.
    tm = _listener(welcome_played=True)
    tm._collecting_welcome_speech = True
    tm.tools["transcriber"] = SimpleNamespace(eager_end_of_turn=True, eager_eot_threshold=None, current_turn_id=1)
    tm.tools["input"].is_audio_being_played_to_user = MagicMock(return_value=False)
    tm.response_in_pipeline = False
    tm.regen_settle_armed = MagicMock(return_value=False)
    tm.eager_llm_task = None
    tm.history = []
    tm._run_llm_task = AsyncMock()
    tm._TaskManager__get_updated_meta_info = MagicMock(side_effect=lambda m: dict(m))
    await _deliver(tm, {"type": "eager_end_of_turn", "content": "about my appointment", "confidence": None})
    assert tm.eager_llm_task is None


def _handler(check_for_voicemail):
    tm = MagicMock()
    tm.tools = {"llm_agent": MagicMock(check_for_voicemail=check_for_voicemail)}
    tm.conversation_start_init_ts = time.time() * 1000
    return VoicemailHandler(tm, {"voicemail": True}, True)


async def test_check_now_replaces_a_running_check_with_one_on_the_whole_text():
    handler = _handler(AsyncMock(return_value=({"is_voicemail": "No"}, {})))
    stale = asyncio.ensure_future(asyncio.Event().wait())  # a check on part of these words, still running
    handler.check_task = stale
    assert await handler.check_now("hi thanks for calling", {}, timeout=1) is False
    await asyncio.sleep(0)
    assert stale.cancelled()
    assert handler.tm.tools["llm_agent"].check_for_voicemail.await_args.args[0] == "hi thanks for calling"


async def test_check_now_waits_on_a_running_check_of_the_same_text_instead_of_asking_again():
    verdict = asyncio.Event()

    async def judge(text, prompt):
        await verdict.wait()
        return {"is_voicemail": "No"}, {}

    handler = _handler(AsyncMock(side_effect=judge))
    handler.trigger_check("hello?", {}, is_final=True)  # the piece check, still waiting on the model
    await asyncio.sleep(0)
    judging = asyncio.create_task(handler.check_now("hello?", {}, timeout=1))
    await asyncio.sleep(0.05)
    verdict.set()
    assert await asyncio.wait_for(judging, timeout=1) is False
    assert handler.tm.tools["llm_agent"].check_for_voicemail.await_count == 1


async def test_check_now_stops_waiting_at_the_timeout_and_leaves_the_check_running():
    handler = _handler(AsyncMock(side_effect=_never_answers))
    assert await asyncio.wait_for(handler.check_now("hello?", {}, timeout=0.05), timeout=1) is False
    assert not handler.check_task.done()  # a late "voicemail" still hangs up
    handler.cancel_task()
