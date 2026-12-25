"""Text-chat language detection: Jev reads each typed message, and the reply mirrors the customer's language and the
way they write it (that language's own script, or English letters)."""

from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from bolna.agent_manager.task_manager import TaskManager
from bolna.enums import ReplyScript
from bolna.helpers.chat_language import (
    build_chat_language_switcher,
    build_chat_lid_record,
    chat_language_directive,
    chat_reply_script,
    script_decision,
)
from bolna.helpers.conversation_history import ConversationHistory
from bolna.helpers.jev_language_switcher import (
    CHAT_ENGLISH_FRAME,
    CHAT_HINDI_OR_MARATHI,
    CHAT_LANGUAGE_QUESTION,
    HINDI_OR_MARATHI,
    LANGS,
    MANDARIN_PROFILE,
    JevLanguageSwitcher,
    build_jev_chat_request,
)
from bolna.helpers.sarvam_prism_language_switcher import SarvamPrismLanguageSwitcher

JEV_MODEL = "typesafe/jev-1.13.0"
REQUEST_LOG = "bolna.helpers.language_switcher.convert_to_request_log"
BASE_PROMPT = "You are Spinny's RC assistant."


def _answers(lang, conf=0.95, clause=0.95, filler=0.05, english=0.05, wants=None):
    raw = {
        "language": {"type": "choice", "choice": lang, "confidence": conf, "probabilities": {lang: conf}},
        "has_clause": {"type": "noul", "noul": clause},
        "filler_only": {"type": "noul", "noul": filler},
        "data_readout": {"type": "noul", "noul": 0.02},
        "english_frame": {"type": "noul", "noul": english},
    }
    for code in LANGS:
        raw[f"wants_{code}"] = {"type": "noul", "noul": 0.9 if code == wants else 0.02}
        raw[f"refuses_{code}"] = {"type": "noul", "noul": 0.02}
    return raw


def _switcher(monkeypatch, labels=("hi", "en", "ta"), explicit_only=False):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-test")
    return JevLanguageSwitcher(list(labels), model=JEV_MODEL, explicit_only=explicit_only)


# --- request -----------------------------------------------------------------------------------------------------


def test_chat_request_asks_the_typed_text_questions():
    payload = build_jev_chat_request("jev-1.13.0", "en RC eppo varum", ["hi", "en", "ta"])
    questions = payload["questions"]
    assert payload["state"] == {"turn": {"transcript": "en RC eppo varum"}}
    assert questions["language"] is CHAT_LANGUAGE_QUESTION
    assert questions["english_frame"] is CHAT_ENGLISH_FRAME
    assert {"has_clause", "filler_only", "data_readout", "wants_ta", "refuses_hi"} <= set(questions)
    assert "eppo" in CHAT_LANGUAGE_QUESTION["criteria"]["ta"]["telltale_words_and_endings"]


@pytest.mark.parametrize(
    "message, labels, asked",
    [
        ("मेरा RC कब आएगा", ["hi", "en"], True),
        ("majha RC kadhi yeil", ["hi", "mr", "en"], True),
        # A Hindi-only agent: a wrong Marathi answer on romanised Hindi would keep the chat in English.
        ("mera RC kab aayega", ["hi", "en"], False),
        ("என் RC எப்போ வரும்", ["hi", "mr", "ta"], False),
    ],
)
def test_hindi_or_marathi_is_asked_for_devanagari_and_for_latin_when_the_agent_has_both(message, labels, asked):
    questions = build_jev_chat_request("jev-1.13.0", message, labels)["questions"]
    assert (questions.get("hindi_or_marathi") is CHAT_HINDI_OR_MARATHI) is asked
    assert CHAT_HINDI_OR_MARATHI["criteria"] == HINDI_OR_MARATHI["criteria"]


def test_explicit_only_chat_request_reads_the_message_as_both_transcripts():
    payload = build_jev_chat_request("jev-1.13.0", "Tamil la pesunga", ["hi", "ta"], True, "How can I help?")
    assert payload["state"]["turn"] == {"transcript": "Tamil la pesunga", "live_transcript": "Tamil la pesunga"}
    assert payload["state"]["agent_turn"] == "How can I help?"
    assert {"has_clause", "filler_only", "selects_ta"} <= set(payload["questions"])


def test_mandarin_agents_keep_their_own_questions():
    questions = build_jev_chat_request("jev-1.13.0", "wo yao cha dingdan", ["en", "zh"])["questions"]
    assert questions["language"] is MANDARIN_PROFILE.language_question
    assert questions["has_clause"] is MANDARIN_PROFILE.has_clause


# --- reply script and directive ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label, message, script",
    [
        ("hi", "mera RC kab aayega", ReplyScript.ROMAN),
        ("hi", "मेरा RC कब आएगा", ReplyScript.NATIVE),
        ("ta", "en RC eppo varum", ReplyScript.ROMAN),
        ("ta", "என் RC எப்போ வரும்", ReplyScript.NATIVE),
        ("te", "naa RC eppudu vastundi", ReplyScript.ROMAN),
        ("en", "when will my RC arrive", None),
    ],
)
def test_the_reply_is_written_the_way_the_customer_wrote(label, message, script):
    assert chat_reply_script(label, message) == script


def test_directives_carry_the_marker_and_the_script():
    roman = chat_language_directive("hi", ReplyScript.ROMAN)
    native = chat_language_directive("ta", ReplyScript.NATIVE)
    english = chat_language_directive("en", None)
    assert all(d.startswith("## Language note:\n") for d in (roman, native, english))
    assert "reply only in Hindi, written in English letters" in roman and "never in the Hindi script" in roman
    assert "reply only in Tamil, written in the Tamil script" in native
    assert "reply only in English." in english and "letters" not in english


def test_record_holds_the_message_script_and_the_reply_script():
    decision = {"detected_language": "ta", "target_language": "ta", "substance": 0.95, "reasoning": "jev: x "}
    record = build_chat_lid_record(
        fired_at=10.0,
        now=10.25,
        active="hi",
        message="en RC eppo varum",
        decision=decision,
        outcome="switch",
        reply_script=ReplyScript.ROMAN,
    )
    assert record["flow"] == "chat" and record["outcome"] == "switch"
    assert (record["message_script"], record["reply_script"]) == ("latin", "roman")
    assert record["decide_latency_ms"] == 250.0 and record["reasoning"] == "jev: x"


# --- which chats get a judge -----------------------------------------------------------------------------------------


def _tools_config(**overrides):
    config = {
        "transcriber": {"multilingual": {"hi": {}, "en": {}}, "active": "hi"},
        "llm_language_switch": True,
        "language_switch_llm": JEV_MODEL,
    }
    return {**config, **overrides}


def test_a_multilingual_jev_agent_gets_a_chat_judge(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-test")
    switcher = build_chat_language_switcher(_tools_config(language_switch_explicit_only=True), "run-1")
    assert isinstance(switcher, JevLanguageSwitcher)
    assert switcher.available_labels == ["hi", "en"] and switcher.explicit_only is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"llm_language_switch": False},
        {"language_lock": True},
        {"transcriber": {"language": "hi"}},
        {"transcriber": {"multilingual": {"hi": {}}, "active": "hi"}},
        # Chats run on Jev only: an agent on the LLM judge gets no chat LID.
        {"language_switch_llm": "azure/gpt-4.1-mini"},
        {"transcriber": {"multilingual": {"hi": {}, "fr": {}}, "active": "hi"}},
    ],
)
def test_chat_lid_is_off_without_every_condition(monkeypatch, overrides):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-test")
    assert build_chat_language_switcher(_tools_config(**overrides)) is None


def test_chat_lid_is_off_without_a_jev_key(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    assert build_chat_language_switcher(_tools_config()) is None


def test_a_prism_agent_gets_a_chat_judge_on_the_sarvam_key(monkeypatch):
    prism = _tools_config(language_switch_llm="sarvam/sarvam-prism")
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-test")
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    assert build_chat_language_switcher(prism) is None

    monkeypatch.setenv("SARVAM_API_KEY", "sv-test")
    switcher = build_chat_language_switcher(prism)
    assert isinstance(switcher, SarvamPrismLanguageSwitcher) and switcher.model == "sarvam/sarvam-prism"


# --- the judge ---------------------------------------------------------------------------------------------------------


async def test_decide_chat_switches_on_romanised_tamil_and_reports_substance(monkeypatch):
    switcher = _switcher(monkeypatch)
    switcher._post = AsyncMock(return_value={"answers": _answers("ta"), "usage": {"input_tokens": 900}})
    with patch(REQUEST_LOG):
        result = await switcher.decide_chat("en RC eppo varum", "hi")
    assert (result["detected_language"], result["target_language"]) == ("ta", "ta")
    assert result["substance"] == 0.95
    assert switcher._post.await_args.args[0]["questions"]["language"] is CHAT_LANGUAGE_QUESTION
    assert switcher.usage_totals["requests"] == 1


async def test_decide_chat_failures_never_leave_jev(monkeypatch):
    switcher = _switcher(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    switcher._post = AsyncMock(side_effect=aiohttp.ClientError("unavailable"))
    with patch(REQUEST_LOG):
        for _ in range(3):
            assert await switcher.decide_chat("mera RC kab aayega", "hi") is None
    assert switcher.model == JEV_MODEL and switcher._runtime_fallback_done is False
    assert switcher._post.await_count == 3


async def test_decide_chat_skips_an_empty_message(monkeypatch):
    switcher = _switcher(monkeypatch)
    switcher._post = AsyncMock()
    assert await switcher.decide_chat("   ", "hi") is None
    switcher._post.assert_not_awaited()


# --- the chat turn in the task manager -----------------------------------------------------------------------------------


def make_chat_tm(switcher=None, language="hi", multilingual_prompts=None):
    tm = TaskManager.__new__(TaskManager)
    tm.call_memory = None
    tm.language_detector = None
    tm._language = language
    tm.tools = {}
    tm.language_switch_events = []
    tm.multilingual_prompts = multilingual_prompts or {}
    tm.system_prompt = {"role": "system", "content": BASE_PROMPT}
    tm.conversation_history = ConversationHistory([dict(tm.system_prompt)])
    tm._invalidate_response_chain = MagicMock()
    tm.chat_language_switcher = switcher
    tm._chat_lid_turns = []
    tm._chat_reply_script = None
    tm._chat_lid_events = []
    return tm


def fake_switcher(*decisions, explicit_only=False, labels=("hi", "en", "ta")):
    switcher = MagicMock(explicit_only=explicit_only, model=JEV_MODEL, models_used=[JEV_MODEL])
    switcher.available_labels = list(labels)
    switcher.usage_totals = {"requests": len(decisions), "input_tokens": 1800, "output_tokens": 40, "cached_tokens": 0}
    switcher.usage_by_model = {JEV_MODEL: switcher.usage_totals}
    switcher.decide_chat = AsyncMock(side_effect=list(decisions))
    return switcher


def decision(detected, target=None, confidence=0.0, substance=0.95, **extra):
    return {
        "detected_language": detected,
        "target_language": target,
        "target_confidence": confidence,
        "substance": substance,
        "reasoning": "jev: test",
        **extra,
    }


async def chat(tm, message):
    await tm._TaskManager__chat_language_turn(message)
    return tm._chat_lid_events[-1]["outcome"]


def system_prompt(tm):
    return tm.conversation_history.get_copy()[0]["content"]


async def test_romanised_hindi_in_a_hindi_chat_gets_replies_in_english_letters():
    tm = make_chat_tm(fake_switcher(decision("hi")))
    assert await chat(tm, "mera RC kab aayega") == "script"
    assert tm.language == "hi" and tm._chat_reply_script == ReplyScript.ROMAN
    assert system_prompt(tm) == f"{BASE_PROMPT}\n\n{chat_language_directive('hi', ReplyScript.ROMAN)}"
    assert tm.language_switch_events == []


async def test_switching_to_devanagari_changes_the_script_without_a_language_switch():
    tm = make_chat_tm(fake_switcher(decision("hi"), decision("hi")))
    await chat(tm, "mera RC kab aayega")
    assert await chat(tm, "मेरा RC कब आएगा") == "script"
    assert tm._chat_reply_script == ReplyScript.NATIVE
    # The note is replaced, not stacked.
    assert system_prompt(tm).count("## Language note:") == 1
    assert "written in the Hindi script" in system_prompt(tm)


async def test_romanised_tamil_switches_the_language_and_keeps_english_letters():
    tm = make_chat_tm(fake_switcher(decision("ta", "ta", 0.92)), multilingual_prompts={"ta": "Tamil prompt"})
    assert await chat(tm, "en RC eppo varum") == "switch"
    assert tm.language == "ta" and tm._chat_reply_script == ReplyScript.ROMAN
    assert tm.language_switch_events[-1]["triggered_by"] == "lid_chat"
    assert tm.language_switch_events[-1]["from_label"] == "hi"
    assert system_prompt(tm) == f"Tamil prompt\n\n{chat_language_directive('ta', ReplyScript.ROMAN)}"


async def test_a_short_message_changes_neither_the_language_nor_the_script():
    tm = make_chat_tm(fake_switcher(decision("hi"), decision("en", substance=0.1)))
    await chat(tm, "mera RC kab aayega")
    prompt = system_prompt(tm)
    assert await chat(tm, "ok") == "stay"
    assert tm.language == "hi" and tm._chat_reply_script == ReplyScript.ROMAN and system_prompt(tm) == prompt


async def test_a_switch_below_the_confidence_bar_stays():
    tm = make_chat_tm(fake_switcher(decision("ta", "ta", 0.5)))
    assert await chat(tm, "en RC") == "stay"
    assert tm.language == "hi" and tm.language_switch_events == []


async def test_english_gets_no_script_note():
    tm = make_chat_tm(fake_switcher(decision("en", "en", 0.95)))
    assert await chat(tm, "When will my RC arrive?") == "switch"
    assert tm.language == "en" and tm._chat_reply_script is None
    assert system_prompt(tm).endswith(chat_language_directive("en", None))


async def test_explicit_only_agents_switch_only_on_a_request():
    tm = make_chat_tm(
        fake_switcher(
            decision("ta", "ta", 0.95, request_status="no_request", explicit_request=False),
            decision("en", "ta", 0.95, request_status="switch", explicit_request=True),
            explicit_only=True,
        )
    )
    assert await chat(tm, "en RC eppo varum") == "stay"
    assert tm.language == "hi"
    assert await chat(tm, "please reply in Tamil") == "switch"
    assert tm.language == "ta"


async def test_a_failed_judgement_keeps_everything_and_is_recorded():
    tm = make_chat_tm(fake_switcher(None))
    assert await chat(tm, "mera RC kab aayega") == "error"
    assert tm.language == "hi" and system_prompt(tm) == BASE_PROMPT


async def test_earlier_messages_are_kept_as_turns_for_the_drift_rule():
    tm = make_chat_tm(fake_switcher(decision("hi"), decision("en", substance=0.1), decision("ta", "ta", 0.95)))
    for message in ("mera RC kab aayega", "ok", "en RC eppo varum"):
        await chat(tm, message)
    assert tm._chat_lid_turns == [("hi", 1.0, False), ("en", 0.0, False), ("ta", 1.0, True)]
    assert tm.chat_language_switcher.decide_chat.await_args_list[1].args[2] is tm._chat_lid_turns


async def test_a_prism_chat_is_held_to_prisms_own_bar_for_a_real_message(monkeypatch):
    monkeypatch.setattr("bolna.helpers.sarvam_prism_language_switcher.SUBSTANTIVE_MIN", 0.99)
    monkeypatch.setattr("bolna.helpers.sarvam_prism_language_switcher.DRIFT_MIN_SECONDS", 2.0)
    prism = fake_switcher(decision("hi", substance=0.95), decision("hi", substance=1.0))
    prism.__class__ = SarvamPrismLanguageSwitcher
    tm = make_chat_tm(prism)
    for message in ("mera RC kab aayega", "mera RC kab aayega please"):
        await chat(tm, message)
    assert tm._chat_lid_turns == [("hi", 0.0, False), ("hi", 2.0, False)]


async def test_chat_records_and_judge_spend_reach_the_snapshot():
    tm = make_chat_tm(fake_switcher(decision("hi")))
    await chat(tm, "mera RC kab aayega")
    events = tm._TaskManager__snapshot_lid_events()
    assert [e.get("flow") or e["type"] for e in events] == ["chat", "lid_usage"]
    assert events[1]["judge_requests"] == 1 and events[1]["judge_input_tokens"] == 1800
    # Idempotent: the snapshot is taken twice (task_output and progression).
    assert len(tm._TaskManager__snapshot_lid_events()) == 2


async def test_a_chat_without_a_judge_does_nothing():
    tm = make_chat_tm(None)
    await tm._TaskManager__chat_language_turn("mera RC kab aayega")
    assert tm._chat_lid_events == [] and tm._TaskManager__snapshot_lid_events() == []


def test_text_chat_setup_builds_the_chat_judge(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-test")
    tm = TaskManager.__new__(TaskManager)
    tm.call_memory = None
    tm.run_id = "run-1"
    tm.tools = {}
    tm.task_config = {"tools_config": {"llm_agent": None, **_tools_config()}}
    tm._TaskManager__setup_text_chat()
    assert isinstance(tm.chat_language_switcher, JevLanguageSwitcher)
    assert tm.language == "hi"


# --- messages whose script settles the language skip Jev -------------------------------------------------------------


@pytest.mark.parametrize(
    "message, labels, active, detected, target",
    [
        ("என் RC எப்போ வரும்", ["hi", "en", "ta"], "hi", "ta", "ta"),
        ("నా RC ఎప్పుడు వస్తుంది", ["en", "te"], "te", "te", None),
        ("వివరాలు చెప్పండి", ["en", "te"], "en", "te", "te"),
        ("వివరాలు\nచెప్పండి", ["en", "te"], "en", "te", "te"),
        ("వివరాలు\tచెప్పండి", ["en", "te"], "en", "te", "te"),
        ("ମୋର RC କେବେ ଆସିବ", ["en", "od"], "en", "od", "od"),
        ("我的订单什么时候到", ["en", "zh"], "en", "zh", "zh"),
        # One word says how the customer writes, but is too little to move the chat.
        ("சரி", ["hi", "ta"], "hi", "ta", None),
    ],
)
def test_a_script_of_one_language_settles_it_without_jev(message, labels, active, detected, target):
    decision = script_decision(message, labels, active)
    assert (decision["detected_language"], decision["target_language"]) == (detected, target)
    assert decision["substance"] == (1.0 if target or active == detected else 0.0)


@pytest.mark.parametrize(
    "message, labels",
    [
        ("mera RC kab aayega", ["hi", "en"]),
        ("मेरा RC कब आएगा", ["hi", "mr", "en"]),
        # Tamil script on an agent without Tamil.
        ("என் RC எப்போ வரும்", ["hi", "en"]),
        # Asks for English in Tamil script: a request only Jev reads.
        ("இங்கிலீஷ்ல பேசுங்க", ["en", "ta"]),
    ],
)
def test_jev_still_decides_shared_scripts_and_requests(message, labels):
    assert script_decision(message, labels, labels[0]) is None


async def test_a_native_script_message_switches_without_waiting_for_jev():
    tm = make_chat_tm(fake_switcher())
    assert await chat(tm, "என் RC எப்போ வரும்") == "switch"
    assert tm.language == "ta" and tm._chat_reply_script == ReplyScript.NATIVE
    tm.chat_language_switcher.decide_chat.assert_not_awaited()
    assert tm._chat_lid_events[-1]["reasoning"].startswith("script:")


async def test_explicit_only_agents_still_ask_jev_about_a_native_script_message():
    tm = make_chat_tm(fake_switcher(decision("ta", request_status="no_request"), explicit_only=True))
    assert await chat(tm, "என் RC எப்போ வரும்") == "stay"
    tm.chat_language_switcher.decide_chat.assert_awaited_once()
    assert tm.language == "hi"
