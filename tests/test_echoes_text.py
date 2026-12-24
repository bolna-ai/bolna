"""Telling the agent's own audio, transcribed as the caller, from a caller who happens to use some of its words."""

from bolna.helpers.utils import echoes_text

WELCOME = "Hello, this is Riya from Acme Clinic. Who is this call for? Am I speaking with the patient?"


def test_a_stretch_of_the_welcome_is_an_echo():
    assert echoes_text("this is riya from acme clinic", WELCOME)


def test_an_echo_with_a_misheard_word_is_still_an_echo():
    assert echoes_text("this is riya from acne clinic who is this", WELCOME)


def test_a_caller_using_scattered_words_of_the_welcome_is_not_an_echo():
    assert not echoes_text("hello who is this", WELCOME)


def test_a_short_reply_is_never_an_echo():
    assert not echoes_text("who is this", WELCOME)


def test_nothing_echoes_an_empty_welcome():
    assert not echoes_text("this is riya from acme clinic", "")
    assert not echoes_text("this is riya from acme clinic", None)
