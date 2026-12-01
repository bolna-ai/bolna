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


def _tm(playing, echo_utterance=False):
    guard = EchoGuard(enabled=True)
    guard.note_agent_text(INTRO)
    return SimpleNamespace(
        tools={"input": SimpleNamespace(is_audio_being_played_to_user=lambda: playing)},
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
