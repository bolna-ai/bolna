"""The agent's own TTS leaking back through the caller's line must not barge in or become a user turn."""

from types import SimpleNamespace

import pytest

from bolna.agent_manager.echo_guard import EchoGuard, echo_score
from bolna.agent_manager.task_manager import TaskManager

INTRO = "Hello, am I speaking with Riya? This is Neha from Acme."
PITCH = "You had bought the Multi Active Roll-On from us. How are you liking it?"


@pytest.mark.parametrize(
    "heard,spoken",
    [
        ("hello am i speaking with", INTRO),
        ("hello am i", INTRO),
        ("you had bought the multi", PITCH),
        ("since we are speaking in", "Since we are speaking in English, I'll continue in English."),
        ("कोई बात नहीं आपसे कब", "कोई बात नहीं, आपसे कब बात हो सकती है?"),
        ("order ३ से ४ दिन", "आपका order 3 से 4 दिन में deliver हो जाएगा"),
        # ASR expands the contraction the LLM wrote
        ("i am sorry i can only", "I’m sorry, I can only speak English and Hindi."),
        # ASR writes Latin names in Devanagari and normalises हूँ -> हूं
        ("नमस्ते मैं नेहा हूं", "नमस्ते, मैं Neha हूँ, Monamaar से।"),
        ("क्या मैं प्रतिभा जी से बात", "क्या मैं Pratibha जी से बात कर रही हूँ?"),
        # interim cut mid-word, seen on staging: "suit" for "suitable"
        ("please suggest a suit", "No problem, please suggest a suitable date and time for the callback."),
        ("please sugg", "No problem, please suggest a suitable date and time for the callback."),
        # welcome echo seen on staging: ASR misspelt the name and the brand
        ("hi ria this is a demo call for bola's voice ai", "Hi Riya, this is a Demo call for Bolna's voice AI. Ready to get started?"),
    ],
)
def test_echo_of_agent_speech_scores_high(heard, spoken):
    assert echo_score(heard, spoken) >= 0.6


@pytest.mark.parametrize(
    "heard,spoken",
    [
        ("yes this is riya speaking", INTRO),
        ("no wrong number", INTRO),
        ("i haven't used it yet actually", PITCH),
        ("कल शाम को call कीजिए", "कोई बात नहीं, आपसे कब बात हो सकती है?"),
        ("why are you calling me again", PITCH),
        ("no wait stop", "Please wait while I check that for you."),
        # near-misses are allowed only on names, not on common words ("orders" / "order")
        ("i would like to place orders", "Would you like to place the order now?"),
        # a two-letter fragment is too weak to count as a cut word ("so" / "something"), seen in replay
        ("and so", "I can help with that and something else too."),
        ("हां बोलिए मैं प्रतिभा हूं", "नमस्ते, मैं Neha हूँ, Monamaar से। क्या मैं Pratibha जी से बात कर रही हूँ?"),
    ],
)
def test_real_reply_scores_low(heard, spoken):
    assert echo_score(heard, spoken) < 0.6


def test_single_word_is_never_echo():
    # One word can't tell echo from a genuine "hello"; the words-for-interruption rule handles those.
    assert echo_score("hello", INTRO) == 0.0


def test_disabled_guard_never_matches():
    guard = EchoGuard(enabled=False)
    guard.note_agent_text(INTRO)
    assert guard.score("hello am i speaking with") == 0.0


def test_guard_forgets_old_text():
    guard = EchoGuard(enabled=True)
    guard.note_agent_text(INTRO)
    for _ in range(40):
        guard.note_agent_text("Our sale ends tonight so please check the website soon. ")
    assert guard.score("hello am i speaking with") == 0.0
    assert guard.score("our sale ends tonight") >= 0.6


def test_new_user_turn_forgets_previous_reply():
    guard = EchoGuard(enabled=True)
    guard.note_agent_text("Would you like prepaid or cash on delivery?")
    guard.reset()
    guard.note_agent_text("Great, I will place the order now.")
    assert guard.score("cash on delivery") == 0.0


def _tm(playing, echo_utterance=False, played_ago_s=None, reply=INTRO):
    import time

    guard = EchoGuard(enabled=True)
    guard.note_agent_text(reply)
    return SimpleNamespace(
        tools={
            "input": SimpleNamespace(
                is_audio_being_played_to_user=lambda: playing,
                last_final_chunk_played_ts=None if played_ago_s is None else time.time() - played_ago_s,
            )
        },
        interruption_manager=SimpleNamespace(echo_guard=guard),
        _echo_utterance=echo_utterance,
    )


def test_echo_while_agent_audio_plays_marks_the_utterance():
    tm = _tm(playing=True)
    assert TaskManager._is_agent_echo(tm, "hello am i speaking with") is True
    assert tm._echo_utterance is True


def test_final_of_an_echo_utterance_after_playback_ends_is_still_echo():
    tm = _tm(playing=False, echo_utterance=True)
    assert TaskManager._is_agent_echo(tm, "hello am i speaking with riya") is True


def test_answer_after_agent_stops_is_never_echo_even_if_it_repeats_the_agent():
    # "Prepaid or cash on delivery?" -> "cash on delivery" must reach the LLM.
    tm = _tm(playing=False)
    assert TaskManager._is_agent_echo(tm, "hello am i speaking with") is False


def test_real_barge_in_still_interrupts():
    tm = _tm(playing=True)
    assert TaskManager._is_agent_echo(tm, "no wrong number please stop") is False
    assert tm._echo_utterance is False


def test_flag_is_read_when_the_guard_is_created(monkeypatch):
    monkeypatch.setenv("ECHO_GUARD_ENABLED", "true")
    assert EchoGuard().enabled is True
    monkeypatch.setenv("ECHO_GUARD_ENABLED", "false")
    assert EchoGuard().enabled is False
    monkeypatch.delenv("ECHO_GUARD_ENABLED")
    assert EchoGuard().enabled is False


def _listening_tm(welcome_played, audio_playing):
    import asyncio
    from unittest.mock import AsyncMock, MagicMock

    from bolna.helpers.conversation_history import ConversationHistory

    tm = MagicMock()
    tm.hangup_triggered = False
    tm._end_call_in_progress = False
    tm.function_call_in_flight = False
    tm.has_transfer = False
    tm.conversation_ended = False
    tm._hangup_interruptible_window = False
    tm.stream = True
    tm.response_in_pipeline = False
    tm.process_transcriber_request = AsyncMock(return_value=0)
    tm._set_call_details = MagicMock()
    tm._get_next_step = MagicMock(return_value="llm")
    tm._end_call_on_component_error = AsyncMock()
    tm.conversation_history = ConversationHistory([{"role": "system", "content": "prompt"}])
    tm.regen_settle_armed = MagicMock(return_value=False)
    tm.transcriber_output_queue = asyncio.Queue()
    tm.tools = {"input": MagicMock(), "transcriber": MagicMock()}
    tm.tools["input"].welcome_message_played = MagicMock(return_value=welcome_played)
    tm.tools["input"].is_audio_being_played_to_user = MagicMock(return_value=audio_playing)
    guard = EchoGuard(enabled=True)
    guard.note_agent_text(INTRO)
    tm.interruption_manager.echo_guard = guard
    tm._echo_utterance = False
    tm._TaskManager__cleanup_downstream_tasks = AsyncMock()
    tm.task_config = {"tools_config": {"transcriber": {"provider": "deepgram"}}}
    tm._should_ignore_transcriber_input = TaskManager._should_ignore_transcriber_input.__get__(tm, TaskManager)
    tm._is_agent_echo = TaskManager._is_agent_echo.__get__(tm, TaskManager)
    tm._listen_transcriber = TaskManager._listen_transcriber.__get__(tm, TaskManager)
    return tm


async def _feed(tm, content):
    import asyncio

    await tm.transcriber_output_queue.put(
        {"data": {"type": "interim_transcript_received", "content": content}, "meta_info": {"io": "freeswitch", "sequence_id": 2}}
    )
    try:
        await asyncio.wait_for(tm._listen_transcriber(), timeout=0.3)
    except asyncio.TimeoutError:
        pass


def test_welcome_echo_marks_the_utterance_so_its_late_final_is_dropped():
    import asyncio

    tm = _listening_tm(welcome_played=False, audio_playing=True)
    asyncio.run(_feed(tm, "hello am i speaking with riya"))
    assert tm._echo_utterance is True


def test_echo_interim_after_welcome_does_not_barge_in():
    import asyncio

    tm = _listening_tm(welcome_played=True, audio_playing=True)
    asyncio.run(_feed(tm, "hello am i speaking with riya"))
    tm._TaskManager__cleanup_downstream_tasks.assert_not_awaited()
    assert tm._echo_utterance is True


WELCOME = "Hi Riya, this is a Demo call for Bolna's voice AI. Ready to get started?"
OPTIONS = "Your total is four hundred rupees. Would you like prepaid or cash on delivery?"


def test_tail_echo_just_after_playback_is_echo():
    tm = _tm(playing=False, played_ago_s=0.6, reply=WELCOME)
    assert TaskManager._is_agent_echo(tm, "ready to get started") is True


def test_short_answer_repeating_the_options_is_never_echo():
    tm = _tm(playing=False, played_ago_s=0.6, reply=OPTIONS)
    assert TaskManager._is_agent_echo(tm, "cash on delivery") is False


def test_after_playback_only_the_replys_last_words_count():
    tm = _tm(playing=False, played_ago_s=0.6, reply=OPTIONS)
    assert TaskManager._is_agent_echo(tm, "your total is four hundred") is False


def test_tail_window_closes():
    tm = _tm(playing=False, played_ago_s=3.0, reply=WELCOME)
    assert TaskManager._is_agent_echo(tm, "ready to get started") is False


def test_short_tail_echo_final_within_a_second_is_echo():
    # staging: welcome ended 10:54:55.158, echo 'to get started' finalised 0.86s later
    tm = _tm(playing=False, played_ago_s=0.6, reply=WELCOME)
    assert TaskManager._is_agent_echo(tm, "to get started", is_final=True) is True


def test_short_tail_interim_is_not_judged():
    tm = _tm(playing=False, played_ago_s=0.6, reply=WELCOME)
    assert TaskManager._is_agent_echo(tm, "to get started") is False


def test_short_real_answer_finalised_later_is_the_user():
    tm = _tm(playing=False, played_ago_s=1.4, reply=OPTIONS)
    assert TaskManager._is_agent_echo(tm, "cash on delivery", is_final=True) is False
