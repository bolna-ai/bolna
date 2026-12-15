"""Live transcript lines for the browser: what each history change sends."""

import pytest

from bolna.helpers.conversation_history import ConversationHistory
from bolna.helpers.transcript_events import CALLER_INTERIM, MAX_TEXT_BYTES, TranscriptEvents, reply_interim_key
from bolna.helpers.utils import format_messages


def _without_ts(events):
    return [{key: value for key, value in event.items() if key != "ts"} for event in events]


def test_a_new_caller_turn_becomes_a_line():
    events = TranscriptEvents()
    history = [{"role": "system", "content": "You are Asha."}, {"role": "user", "content": "I want to check my order"}]

    sent = events.diff(history)

    assert _without_ts(sent) == [
        {"type": "transcript", "seq": 1, "id": 1, "role": "user", "text": "I want to check my order"}
    ]
    assert isinstance(sent[0]["ts"], int)


def test_a_reply_cut_short_keeps_its_line_and_is_marked_interrupted():
    events = TranscriptEvents()
    reply = {"role": "assistant", "content": "Sure. Can you tell me the order number? It's in the email we sent."}
    history = [{"role": "user", "content": "I want to check my order"}, reply]
    events.diff(history)

    reply["content"] = "Sure. Can you tell me the order number?"

    assert _without_ts(events.diff(history)) == [
        {
            "type": "transcript",
            "seq": 3,
            "id": 2,
            "role": "assistant",
            "text": "Sure. Can you tell me the order number?",
            "interrupted": True,
        }
    ]


def test_a_reply_nobody_heard_is_removed():
    events = TranscriptEvents()
    history = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there, how can I help?"}]
    events.diff(history)

    history.pop()

    assert _without_ts(events.diff(history)) == [
        {"type": "transcript", "seq": 3, "id": 2, "role": "assistant", "removed": True}
    ]


def test_rows_the_call_log_hides_are_never_sent():
    events = TranscriptEvents()
    history = [
        {"role": "system", "content": "You are Asha."},
        {"role": "user", "content": "[silence]", "exclude_from_transcript": True},
        {"role": "assistant", "content": None, "turn_id": 3, "tool_calls": [{"id": "t1"}]},
        {"role": "tool", "tool_call_id": "t1", "content": '{"status": "shipped"}'},
        {"role": "assistant", "content": "   "},
    ]

    assert events.diff(history) == []


def test_a_split_utterance_merged_into_one_turn_replaces_the_fragment():
    events = TranscriptEvents()
    history = ConversationHistory()
    history.append_user("I want to")
    events.diff(history.messages)

    history.append_user(history.pop_and_merge_user("check my order"))

    assert _without_ts(events.diff(history.messages)) == [
        {"type": "transcript", "seq": 2, "id": 1, "role": "user", "removed": True},
        {"type": "transcript", "seq": 3, "id": 2, "role": "user", "text": "I want to check my order"},
    ]


def test_live_lines_end_up_matching_the_call_log_transcript():
    events, lines = TranscriptEvents(), {}
    history = ConversationHistory([{"role": "system", "content": "You are Asha."}])

    def send():
        for event in events.diff(history.messages):
            if event.get("removed"):
                lines.pop(event["id"])
            else:
                lines[event["id"]] = f"{event['role']}: {event['text']}"

    history.append_welcome_message("Hi, this is Asha. How can I help?")
    send()
    history.append_user("I want to")
    send()
    history.append_user(history.pop_and_merge_user("check my order"))
    send()
    history.append_assistant("Sure. Can you tell me the order number? It's in the email we sent.", response_uid="r1")
    send()
    history.sync_response_after_interruption("r1", "Sure. Can you tell me the order number?", lambda _, heard: heard)
    send()
    history.append_user("It's 4521")
    send()

    assert (
        list(lines.values())
        == format_messages(history.messages).splitlines()
        == [
            "assistant: Hi, this is Asha. How can I help?",
            "user: I want to check my order",
            "assistant: Sure. Can you tell me the order number?",
            "user: It's 4521",
        ]
    )


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_an_interim_line_becomes_the_saved_line_under_the_same_id():
    events = TranscriptEvents(clock=FakeClock())
    events.set_interim(CALLER_INTERIM, "user", "I want to")
    while_speaking = events.diff([])

    saved = events.diff([{"role": "user", "content": "I want to move my booking"}])

    assert _without_ts(while_speaking) == [
        {"type": "transcript", "seq": 1, "id": 1, "role": "user", "text": "I want to", "interim": True}
    ]
    assert _without_ts(saved) == [
        {"type": "transcript", "seq": 2, "id": 1, "role": "user", "text": "I want to move my booking"}
    ]


def test_each_diff_sends_an_interim_lines_latest_text_once():
    events = TranscriptEvents(clock=FakeClock())
    events.set_interim(CALLER_INTERIM, "user", "I")
    events.diff([])
    events.set_interim(CALLER_INTERIM, "user", "I want")
    events.set_interim(CALLER_INTERIM, "user", "I want to")

    sent = events.diff([])

    assert [(event["id"], event["text"]) for event in sent] == [(1, "I want to")]
    assert events.diff([]) == []


def test_an_interim_that_never_becomes_a_line_is_removed():
    clock = FakeClock()
    events = TranscriptEvents(clock=clock)
    events.set_interim(CALLER_INTERIM, "user", "hmm")
    events.diff([])

    clock.now += 10
    expired = events.diff([])

    assert [(event["id"], event.get("removed")) for event in expired] == [(1, True)]
    assert events.diff([]) == []


def test_a_dropped_interim_reply_is_removed():
    events = TranscriptEvents(clock=FakeClock())
    events.set_interim(reply_interim_key("r1"), "assistant", "Sure.")
    events.diff([])

    events.drop_interim(reply_interim_key("r1"))

    assert [(event["id"], event.get("removed")) for event in events.diff([])] == [(1, True)]


def test_a_saved_reply_takes_its_interim_line_id():
    events = TranscriptEvents(clock=FakeClock())
    events.set_interim(reply_interim_key("r1"), "assistant", "Sure.")
    events.diff([])

    reply = {"role": "assistant", "content": "Sure. Which date would you like?", "response_uid": "r1"}
    saved = events.diff([reply])

    assert [(event["id"], event["text"], event.get("interim")) for event in saved] == [
        (1, "Sure. Which date would you like?", None)
    ]


def test_a_merged_caller_line_takes_the_interim_line_and_drops_the_first_half():
    events = TranscriptEvents(clock=FakeClock())
    first_half = {"role": "user", "content": "I want to"}
    events.diff([first_half])
    events.set_interim(CALLER_INTERIM, "user", "move my booking")
    events.diff([first_half])

    merged = events.diff([{"role": "user", "content": "I want to move my booking"}])

    assert [(event["id"], event.get("removed"), event.get("text")) for event in merged] == [
        (1, True, None),
        (2, None, "I want to move my booking"),
    ]


def test_a_sentence_reaching_tts_after_its_reply_was_saved_starts_no_new_line():
    events = TranscriptEvents(clock=FakeClock())
    reply = {"role": "assistant", "content": "Sure. Which date?", "response_uid": "r1"}
    events.set_interim(reply_interim_key("r1"), "assistant", "Sure.")
    events.diff([reply])

    events.set_interim(reply_interim_key("r1"), "assistant", "Sure. Which date?")

    assert events.diff([reply]) == []


def test_a_held_reply_goes_out_when_released_marked_interrupted_only_if_it_was_cut():
    events = TranscriptEvents(clock=FakeClock())
    playing = {"r1": True, "r2": True}
    events.hold = lambda message: playing.get(message.get("response_uid"), False)
    cut = {"role": "assistant", "content": "Sure. Your booking is moved to Friday.", "response_uid": "r1"}
    whole = {"role": "assistant", "content": "Anything else?", "response_uid": "r2"}
    while_playing = events.diff([cut, whole])

    cut["content"] = "Sure. Your booking"
    playing.update(r1=False, r2=False)
    released = events.diff([cut, whole])

    assert while_playing == []
    assert [(event["text"], event.get("interrupted")) for event in released] == [
        ("Sure. Your booking", True),
        ("Anything else?", None),
    ]


def test_a_line_too_long_for_one_client_event_is_cut_to_fit():
    events = TranscriptEvents(clock=FakeClock())
    long_reply = "नमस्ते आपका ऑर्डर कल तक पहुँच जाएगा। " * 600

    [event] = events.diff([{"role": "assistant", "content": long_reply}])

    assert len(event["text"].encode()) <= MAX_TEXT_BYTES + len("…".encode())
    assert event["text"].endswith("…")
    assert long_reply.startswith(event["text"][:-1])
