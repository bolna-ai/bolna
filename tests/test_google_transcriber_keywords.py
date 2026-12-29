"""GoogleTranscriber sends the agent's keywords as phrase hints, with each keyword's weight as its boost."""

import asyncio
from unittest.mock import patch

import pytest

from bolna.constants import GOOGLE_MAX_PHRASE_CHARACTERS, GOOGLE_MAX_PHRASES, GOOGLE_MAX_TOTAL_PHRASE_CHARACTERS
from bolna.transcriber.google_transcriber import GoogleTranscriber


def _transcriber(keywords):
    with patch("bolna.transcriber.google_transcriber.speech.SpeechClient"):
        # No output queue, so the packet a finished stream sends is dropped instead of waiting on a loop.
        return GoogleTranscriber("twilio", input_queue=asyncio.Queue(), keywords=keywords)


def _sent_hints(transcriber):
    """The phrase hints in the recognition config the stream opens with, as (phrases, boost) pairs."""
    transcriber.client.streaming_recognize.return_value = iter(())
    transcriber._run_grpc_stream()
    streaming_config, _ = transcriber.client.streaming_recognize.call_args.args
    return [(list(context.phrases), context.boost) for context in streaming_config.config.speech_contexts]


def test_keywords_open_the_stream_as_phrase_hints():
    assert _sent_hints(_transcriber("Bolna, New Delhi, 3:30 pm")) == [(["Bolna", "New Delhi", "3:30 pm"], 0.0)]


def test_a_weight_becomes_the_boost_of_its_phrases():
    hints = _sent_hints(_transcriber("Bolna:5, Plivo, Twilio:5, Exotel:2.5"))
    assert hints == [(["Bolna", "Twilio"], 5.0), (["Plivo"], 0.0), (["Exotel"], 2.5)]


@pytest.mark.parametrize("entry", ["noise:-3", "hum:0", "buzz:inf", "hiss:nan", "rumble:1e39", "whisper:1e-50"])
def test_a_keyword_google_cannot_boost_is_left_out(entry):
    assert _sent_hints(_transcriber(f"Bolna, {entry}")) == [(["Bolna"], 0.0)]


def test_keywords_are_held_to_googles_phrase_limits():
    too_long = "x" * (GOOGLE_MAX_PHRASE_CHARACTERS + 1)
    keywords = ",".join([too_long, "Bolna"] + [f"term{i}" for i in range(GOOGLE_MAX_PHRASES)])
    [(phrases, _)] = _sent_hints(_transcriber(keywords))
    assert len(phrases) == GOOGLE_MAX_PHRASES
    assert phrases[:2] == ["Bolna", "term0"]
    assert too_long not in phrases


def test_keywords_are_held_to_googles_total_characters():
    longest = GOOGLE_MAX_PHRASE_CHARACTERS
    keywords = ",".join(f"{i:0>{longest}}" for i in range(GOOGLE_MAX_TOTAL_PHRASE_CHARACTERS // longest + 1))
    [(phrases, _)] = _sent_hints(_transcriber(keywords))
    assert sum(len(phrase) for phrase in phrases) == GOOGLE_MAX_TOTAL_PHRASE_CHARACTERS


@pytest.mark.parametrize("keywords", [None, "", " , "])
def test_no_phrase_hints_without_keywords(keywords):
    assert _sent_hints(_transcriber(keywords)) == []
