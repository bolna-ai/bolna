"""The FreeSWITCH client-event budget must count JSON wire bytes, not raw text."""

import json

import pytest

from bolna.helpers.transcript_events import CALLER_INTERIM, MAX_TEXT_BYTES, TranscriptEvents, fit_text


def wire_size(event):
    # Match FreeswitchOutputHandler.send_client_event's JSON frame.
    return len(json.dumps({"type": "clientEvent", "data": event}).encode("utf-8"))


@pytest.mark.parametrize(
    "text",
    [
        "漢" * 3000,
        "🙂" * 1500,
        '"' * 9000,
        "\\" * 9000,
        "x\t" * 7000,
        "a" * (MAX_TEXT_BYTES + 1),
    ],
    ids=["cjk", "emoji", "quotes", "backslashes", "control-characters", "ascii"],
)
@pytest.mark.parametrize("interim", [False, True], ids=["final", "interim"])
def test_transcript_event_text_fits_json_budget(text, interim):
    events = TranscriptEvents()
    if interim:
        events.set_interim(CALLER_INTERIM, "user", text)
        [event] = events.diff([])
    else:
        [event] = events.diff([{"role": "assistant", "content": text}])

    # The ellipsis and JSON escapes count toward the text budget too.
    assert len(json.dumps(event["text"]).encode("utf-8")) - 2 <= MAX_TEXT_BYTES
    assert wire_size(event) < 16 * 1024
    assert event["text"].endswith("…")
    assert text.startswith(event["text"][:-1])
    assert event["text"][:-1].strip()


@pytest.mark.parametrize("text", ["hello", 'a "quote" and a \\', "नमस्ते🙂", "a" * MAX_TEXT_BYTES])
def test_short_or_exact_fit_text_is_not_changed(text):
    assert fit_text(text) == text


def test_multibyte_boundary_keeps_complete_character():
    # A quote uses two JSON bytes; an emoji uses twelve UTF-16 escape bytes.
    prefix = '"' * ((MAX_TEXT_BYTES - len(json.dumps("…")) + 2) // 2)
    assert fit_text(prefix + "🙂" * 10) == prefix + "…"
