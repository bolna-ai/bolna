"""Sarvam Prism language-switch judge: the questions and rules, the decide() path, the API call, fallback and
selection."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import httpx
import pytest
from aiohttp import web

from bolna.constants import LANGUAGE_SWITCH_DECIDE_TIMEOUT_S
from bolna.llms.http_client_pool import VendorResponse, _VendorReportingClient, set_vendor_response_listener
from bolna.helpers.sarvam_prism_language_switcher import (
    CHAT_ENGLISH_FRAME,
    CHAT_LANGUAGE_QUESTION,
    INDIAN_PROFILE,
    LANGS,
    MANDARIN_LANGS,
    MANDARIN_PROFILE,
    SARVAM_PRISM_MODEL,
    SARVAM_PRISM_TIMEOUT_S,
    SarvamPrismLanguageSwitcher,
    build_prism_chat_request,
    build_prism_explicit_request,
    build_prism_request,
    build_sarvam_prism_language_switcher,
    data_tokens,
    decide_explicit_from_answers,
    decide_from_answers,
    flatten_answers,
    is_sarvam_prism_model,
    names_language,
    profile_for,
    supports_labels,
)

MOD = "bolna.helpers.sarvam_prism_language_switcher"
BASE = "bolna.helpers.language_switcher"
REQUEST_LOG = f"{BASE}.convert_to_request_log"


def _answers(
    lang, conf=0.95, clause=0.95, filler=0.05, data=0.02, english=0.05, wants=None, refuses=None, devanagari=None
):
    a = {
        "language": {"choice": lang, "confidence": conf, "probabilities": {lang: conf}},
        "has_clause": clause,
        "filler_only": filler,
        "data_readout": data,
        "english_frame": english,
    }
    for code in LANGS:
        a[f"wants_{code}"] = 0.9 if code == wants else 0.02
        a[f"refuses_{code}"] = 0.9 if code == refuses else 0.02
    if devanagari:
        a["hindi_or_marathi"] = {"choice": devanagari, "confidence": 0.9, "probabilities": {}}
    return a


FILLER = dict(clause=0.05, filler=0.95)

CASES = [
    ("greeting-alone-stays", "good morning", "", "hi", ["hi", "en"], _answers("en", **FILLER), None, None, "filler"),
    (
        "english-sentence-switches",
        "Can you check my order status",
        "",
        "ta",
        ["ta", "en"],
        _answers("en"),
        None,
        "en",
        "speaking English",
    ),
    (
        "named-request-switches",
        "English please",
        "",
        "hi",
        ["hi", "en"],
        _answers("en", clause=0.4, filler=0.6, wants="en"),
        None,
        "en",
        "asked for English",
    ),
    (
        "weak-request-without-a-language-name-is-ignored",
        "हाँ जी, बताइए क्या करना है",
        "",
        "en",
        ["en", "hi"],
        {**_answers("hi"), "wants_en": 0.55},
        None,
        "hi",
        "ignored an unnamed request for English",
    ),
    (
        "strong-request-with-an-inflected-name-switches",
        "இங்கிலீஷில் பேசுங்க",
        "",
        "ta",
        ["ta", "en"],
        {**_answers("ta"), "wants_en": 0.98},
        None,
        "en",
        "asked for English",
    ),
    (
        "inflected-language-name-is-a-request",
        "ദയവായി മലയാളത്തിൽ പറയൂ",
        "",
        "en",
        ["en", "ml"],
        _answers("ml", wants="ml"),
        None,
        "ml",
        "asked for Malayalam",
    ),
    (
        "asking-for-active-stays",
        "Hindi please",
        "",
        "hi",
        ["hi", "en"],
        _answers("hi", wants="hi"),
        None,
        None,
        "already active",
    ),
    (
        "digit-readout-beats-drift",
        "mera number 98765 43210",
        "",
        "hi",
        ["hi", "ta"],
        _answers("hi"),
        [("ta", 2.4, None)],
        None,
        "readout",
    ),
    (
        "number-words-readout-stays",
        "ಒಂಬತ್ತು ಎಂಟು ಏಳು ಆರು",
        "",
        "en",
        ["en", "kn"],
        _answers("kn", clause=0.05, data=0.9),
        None,
        None,
        "readout",
    ),
    (
        "sentence-around-number-words-is-not-a-readout",
        "माझा नंबर नऊ आठ सात सहा पाच आहे.",
        "",
        "hi",
        ["en", "hi", "mr"],
        _answers("mr", clause=0.85, data=0.95, devanagari="mr"),
        None,
        "mr",
        "speaking Marathi",
    ),
    (
        "indic-lead-in-with-digits-is-a-readout",
        "मेरा नंबर है 98765 43210",
        "",
        "en",
        ["en", "hi"],
        _answers("hi", data=0.3),
        None,
        None,
        "readout",
    ),
    (
        "english-sentence-is-not-a-readout",
        "I won't go.",
        "",
        "hi",
        ["hi", "en"],
        _answers("en"),
        None,
        "en",
        "speaking English",
    ),
    (
        "sentence-with-a-few-number-words-is-not-a-readout",
        "हाँ जी, आप ये नोट कर लीजिए, two three four",
        "",
        "en",
        ["en", "hi"],
        _answers("hi", data=0.6),
        None,
        "hi",
        "speaking Hindi",
    ),
    (
        "named-refusal-stays",
        "मुझे हिंदी नहीं आती",
        "",
        "en",
        ["en", "hi"],
        _answers("hi", refuses="hi"),
        None,
        None,
        "refused Hindi",
    ),
    (
        "refusal-named-in-marathi-stays",
        "मला इंग्रजी येत नाही",
        "",
        "mr",
        ["mr", "en"],
        {**_answers("mr", devanagari="mr"), "wants_en": 0.6, "refuses_en": 0.9},
        None,
        None,
        "active language",
    ),
    (
        "request-outweighs-a-weak-refusal",
        "Can you speak Hindi? I don't understand you.",
        "",
        "en",
        ["en", "hi", "ta", "te"],
        {**_answers("hi"), "wants_hi": 0.96, "refuses_hi": 0.55},
        None,
        "hi",
        "asked for Hindi",
    ),
    (
        "refusal-without-name-ignored",
        "मुझे नहीं आती",
        "",
        "en",
        ["en", "hi"],
        _answers("hi", refuses="hi"),
        None,
        "hi",
        "speaking Hindi",
    ),
    (
        "script-overrides-hindi-label",
        "আমার order কবে আসবে?",
        "",
        "ta",
        ["ta", "bn"],
        _answers("hi"),
        None,
        "bn",
        "speaking Bengali",
    ),
    (
        "bengali-script-is-assamese-on-an-assamese-agent",
        "মোৰ order কেতিয়া আহিব?",
        "",
        "en",
        ["en", "as"],
        _answers("hi"),
        None,
        "as",
        "speaking Assamese",
    ),
    (
        "bengali-answer-is-assamese-on-an-assamese-agent",
        "মোৰ order কেতিয়া আহিব?",
        "",
        "en",
        ["en", "as"],
        _answers("bn"),
        None,
        "as",
        "speaking Assamese",
    ),
    (
        "bengali-script-stays-bengali-when-the-agent-has-both",
        "আমার order কবে আসবে?",
        "",
        "en",
        ["en", "as", "bn"],
        _answers("hi"),
        None,
        "bn",
        "speaking Bengali",
    ),
    (
        "english-frame-over-hindi-fillers",
        "Theek hai, please send me the invoice",
        "",
        "hi",
        ["hi", "en"],
        _answers("hi", english=0.8),
        None,
        "en",
        "speaking English",
    ),
    (
        "english-frame-with-hindi-fillers-near-the-bar",
        "Haan, I need the invoice copy yaar",
        "",
        "hi",
        ["hi", "en"],
        _answers("hi", english=0.57),
        None,
        "en",
        "speaking English",
    ),
    (
        "marathi-not-hindi",
        "मी बरा आहे",
        "",
        "hi",
        ["hi", "mr"],
        _answers("hi", devanagari="mr"),
        None,
        "mr",
        "speaking Marathi",
    ),
    (
        "ack-after-real-drift-stays",
        "சரி",
        "",
        "en",
        ["en", "ta"],
        _answers("ta", **FILLER),
        [("ta", 1.4, None)],
        None,
        "filler",
    ),
    (
        "sentence-after-real-drift-switches",
        "நான் நாளைக்கு வருவேன்",
        "",
        "en",
        ["en", "ta"],
        _answers("ta"),
        [("ta", 1.4, None)],
        "ta",
        "sustained Tamil",
    ),
    (
        "ack-after-subsecond-turns-stays",
        "சரி",
        "",
        "en",
        ["en", "ta"],
        _answers("ta", **FILLER),
        [("ta", 0.4, None), ("ta", 0.3, None)],
        None,
        "filler",
    ),
    (
        "drift-before-a-switch-is-stale",
        "சரி",
        "",
        "pa",
        ["pa", "ta"],
        _answers("ta", **FILLER),
        [("ta", 1.9, None), ("ta", 1.4, "pa"), ("pa", 2.1, None)],
        None,
        "filler",
    ),
    (
        "flapping-tags-stable-live-stays",
        "ഞാൻ നന്നായിരിക്കുന്നു",
        "నేను బాగున్నాను",
        "te",
        ["te", "ml"],
        _answers("ml"),
        [("ml", 1.5, None), ("ta", 1.2, None)],
        None,
        "tags unstable",
    ),
    (
        "english-after-unrelated-tags-switches",
        "Please send the receipt to my email",
        "प्लीज़ सेंड द रिसीट टू माय ईमेल",
        "hi",
        ["hi", "en"],
        _answers("en"),
        [("hi", 2.0, None), ("pa", 1.5, None)],
        "en",
        "speaking English",
    ),
    ("unsupported-language-stays", "আমি ঠিক আছি", "", "hi", ["hi", "en"], _answers("bn"), None, None, "not supported"),
    (
        "active-language-stays",
        "मेरा order status check करो",
        "",
        "hi",
        ["hi", "en"],
        _answers("hi"),
        None,
        None,
        "active language",
    ),
    ("unclear-language-stays", "Ravi", "", "hi", ["hi", "en"], _answers("other"), None, None, "unclear"),
    (
        "acknowledgement-in-the-active-language-stays",
        "Okay",
        "Okay.",
        "en",
        ["en", "hi"],
        _answers("en", **FILLER),
        None,
        None,
        "short acknowledgement",
    ),
    (
        "weak-request-in-the-active-language-stays",
        "इंग्लिश में भी बात कर लेते हैं क्या आप",
        "",
        "hi",
        ["hi", "en"],
        {**_answers("hi"), "wants_en": 0.6},
        None,
        None,
        "request for English below 0.7",
    ),
    (
        "weak-request-for-the-active-language-still-stays",
        "बस English में ही रहने दो",
        "",
        "en",
        ["en", "hi"],
        {**_answers("hi"), "wants_en": 0.6},
        None,
        None,
        "already active",
    ),
]


@pytest.mark.parametrize(
    "transcript, live, active, labels, answers, recent_turns, target, reason",
    [case[1:] for case in CASES],
    ids=[case[0] for case in CASES],
)
def test_rules_follow_the_switch_prompt(transcript, live, active, labels, answers, recent_turns, target, reason):
    result = decide_from_answers(answers, transcript, live, active, labels, recent_turns)
    assert result["target_language"] == target
    assert reason in result["reasoning"]


def test_named_request_is_explicit_with_its_own_confidence():
    result = decide_from_answers(_answers("hi", wants="ta"), "Tamil la pesunga", "", "hi", ["hi", "ta"])
    assert result["explicit_request"] is True
    assert result["target_confidence"] == 0.9


def test_weak_request_in_the_requested_language_switches_on_what_was_spoken():
    result = decide_from_answers({**_answers("hi"), "wants_hi": 0.6}, "हिंदी में समझाइए ना थोड़ा", "", "en", ["en", "hi"])
    assert result["target_language"] == "hi"
    assert result["target_confidence"] >= 0.7
    assert "speaking Hindi (request for Hindi below 0.7)" in result["reasoning"]


def test_language_choice_reports_its_probability():
    answers = _answers("ta")
    answers["language"] = {"choice": "ta", "confidence": 0.62, "probabilities": {"ta": 0.65, "te": 0.35}}
    result = decide_from_answers(answers, "நான் நாளைக்கு கூப்பிடுறேன்", "", "en", ["en", "ta"])
    assert result["detection_confidence"] == 0.65


def test_hindi_or_marathi_reports_the_choice_probability():
    answers = _answers("hi")
    answers["hindi_or_marathi"] = {"choice": "mr", "confidence": 0.36, "probabilities": {"hi": 0.32, "mr": 0.68}}
    result = decide_from_answers(answers, "मी उद्या परत फोन करतो.", "", "hi", ["hi", "mr"])
    assert result["detected_language"] == "mr"
    assert result["detection_confidence"] == 0.68


def test_odia_label_keeps_the_backend_code():
    result = decide_from_answers(_answers("or"), "ମୋ ଟିକେଟ କେବେ ଆସିବ", "", "en", ["en", "od"])
    assert result["target_language"] == "od"
    assert result["detected_language"] == "od"


def test_data_tokens_count_digits_number_words_and_spelled_letters():
    assert data_tokens("G P one five one two five S") == (8, 8)
    assert data_tokens("where is my order") == (0, 4)


def test_data_tokens_keep_words_whole_and_weigh_digit_groups():
    assert data_tokens("I won't go.") == (0, 3)
    assert data_tokens("मेरा नंबर है 98765 43210") == (4, 7)
    assert data_tokens("The card expires in 2027") == (2, 6)


def test_request_sends_only_the_transcript_and_asks_per_label():
    body = build_prism_request("sarvam-prism", "where is my bill", ["hi", "en", "od"])
    questions = body["questions"]
    assert body["model"] == "sarvam-prism"
    assert body["state"] == {"turn": {"transcript": "where is my bill"}}
    assert {"language", "has_clause", "filler_only", "data_readout", "english_frame"} <= set(questions)
    assert {"wants_hi", "refuses_hi", "wants_en", "refuses_en", "wants_or", "refuses_or"} <= set(questions)
    assert "hindi_or_marathi" not in questions
    assert set(questions["language"]["criteria"]) == set(LANGS) - {"as"} | {"other"}


ELEVEN_INDIAN = ["as", "bn", "gu", "hi", "kn", "ml", "mr", "od", "pa", "ta", "te"]


def test_assamese_is_asked_about_only_on_an_agent_that_has_it():
    assert supports_labels(ELEVEN_INDIAN)
    without = build_prism_request("sarvam-prism", "আমাৰ লগত কথা পাতক", ["bn", "hi"])["questions"]
    assert "as" not in without["language"]["criteria"] and "wants_as" not in without

    auto = build_prism_request("sarvam-prism", "আমাৰ লগত কথা পাতক", ELEVEN_INDIAN)["questions"]
    assert list(auto["language"]["criteria"])[-2:] == ["as", "other"]
    assert {"wants_as", "refuses_as"} <= set(auto)
    explicit = build_prism_explicit_request("sarvam-prism", "অসমীয়াত কওক", "", "Which language?", ELEVEN_INDIAN)
    assert "as" in explicit["questions"]["agent_offer"]["criteria"] and "selects_as" in explicit["questions"]
    chat = build_prism_chat_request("sarvam-prism", "moi ketiya pam", ELEVEN_INDIAN)["questions"]
    assert "as" in chat["language"]["criteria"]


def test_a_caller_asking_for_assamese_switches_to_it():
    answers = _explicit(lang="bn", wants=("as",))
    result = decide_explicit_from_answers(answers, "অসমীয়াত কওক", "অসমীয়াত কওক", "hi", ELEVEN_INDIAN)
    assert (result["request_status"], result["target_language"]) == ("switch", "as")


def test_devanagari_turns_get_the_hindi_or_marathi_question():
    assert "hindi_or_marathi" in build_prism_request("sarvam-prism", "मी बरा आहे", ["hi", "mr"])["questions"]


def test_questions_say_how_requests_refusals_and_marathi_read():
    questions = build_prism_request("sarvam-prism", "मला इंग्रजी येत नाही", ["hi", "mr", "en"])["questions"]
    assert "request, never a refusal" in questions["refuses_en"]["criteria"]["false"]
    assert "prefer" in questions["wants_en"]["criteria"]["true"]
    assert "आहे" in questions["hindi_or_marathi"]["criteria"]["mr"]["signs"]
    assert "only बोला" in questions["hindi_or_marathi"]["instructions"]["how_to_decide"]
    assert "कोण" in questions["hindi_or_marathi"]["criteria"]["mr"]["signs"]
    explicit = build_prism_explicit_request("sarvam-prism", "Hindi is better for me", "", "", ["hi", "en"])["questions"]
    assert "prefer" in explicit["wants_hi"]["criteria"]["true"]


def test_flatten_answers_reads_the_api_shape():
    flat = flatten_answers(
        {
            "has_clause": {"type": "noul", "noul": 0.97},
            "language": {"type": "choice", "choice": "en", "confidence": 0.9, "probabilities": {"en": 0.93}},
        }
    )
    assert flat["has_clause"] == 0.97
    assert flat["language"] == {"choice": "en", "confidence": 0.9, "probabilities": {"en": 0.93}}


def _explicit(lang="en", offer=None, yes=0.05, wants=(), selects=(), refuses=None):
    a = {"language": {"choice": lang, "confidence": 0.9, "probabilities": {lang: 0.9}}, "english_frame": 0.05}
    if offer:
        a["agent_offer"] = {"choice": offer, "confidence": 0.9, "probabilities": {}}
        a["says_yes"] = yes
    for code in LANGS:
        a[f"wants_{code}"] = 0.9 if code in wants else 0.02
        a[f"selects_{code}"] = 0.9 if code in selects else 0.02
        a[f"refuses_{code}"] = 0.9 if code == refuses else 0.02
    return a


EXPLICIT_CASES = [
    (
        "live-only-selection-switches",
        "Okay.",
        "Odia.",
        "en",
        ["en", "od"],
        _explicit(offer="several", selects=("or",)),
        ("switch", "od", "agent_prompted_selection"),
    ),
    (
        "yes-to-one-offered-language-switches",
        "Yes.",
        "yes",
        "en",
        ["en", "hi"],
        _explicit(offer="hi", yes=0.95),
        ("switch", "hi", "agent_prompted_selection"),
        "Shall we continue in Hindi?",
    ),
    (
        "yes-to-several-languages-is-ambiguous",
        "Yes.",
        "yes",
        "en",
        ["en", "hi"],
        _explicit(offer="several", yes=0.95),
        ("ambiguous", None, "none"),
    ),
    (
        "live-only-request-switches",
        "Hmm.",
        "Please talk in Hindi.",
        "en",
        ["en", "hi"],
        _explicit(wants=("hi",)),
        ("switch", "hi", "direct_request"),
    ),
    (
        "weak-direct-request-stays",
        "हाँ जी, हाँ जी।",
        "",
        "hi",
        ["en", "hi"],
        {**_explicit(lang="hi"), "wants_en": 0.6},
        ("no_request", None, "none"),
    ),
    (
        "choosing-the-active-language",
        "Okay.",
        "Hindi.",
        "hi",
        ["en", "hi"],
        _explicit(offer="several", selects=("hi",)),
        ("already_active", None, "agent_prompted_selection"),
    ),
    (
        "named-refusal-stays",
        "मुझे हिंदी नहीं आती",
        "मुझे हिंदी नहीं आती",
        "en",
        ["en", "hi"],
        _explicit(lang="hi", wants=("hi",), refuses="hi"),
        ("no_request", None, "none"),
    ),
    (
        "speaking-another-language-stays",
        "मेरा order कहाँ है?",
        "",
        "en",
        ["en", "hi"],
        _explicit(lang="hi"),
        ("no_request", None, "none"),
    ),
    (
        "two-languages-is-ambiguous",
        "Hindi or English, either is fine.",
        "",
        "en",
        ["en", "hi"],
        _explicit(lang="hi", wants=("hi", "en")),
        ("ambiguous", None, "none"),
    ),
    (
        "named-weak-request-switches",
        "Okay, English.",
        "",
        "hi",
        ["en", "hi"],
        {**_explicit(), "wants_en": 0.8},
        ("switch", "en", "direct_request"),
    ),
    (
        "two-named-languages-stay-ambiguous",
        "Hindi ya Tamil, koi bhi chalega",
        "",
        "en",
        ["en", "hi", "ta"],
        {**_explicit(lang="hi"), "wants_hi": 0.9, "wants_ta": 0.7},
        ("ambiguous", None, "none"),
    ),
    (
        "choice-of-a-language-the-agent-named-switches",
        "The second one.",
        "",
        "en",
        ["en", "hi"],
        _explicit(offer="several", selects=("hi",)),
        ("switch", "hi", "agent_prompted_selection"),
        "English or Hindi, which do you prefer?",
    ),
    (
        "yes-to-a-question-that-named-no-language-stays",
        "അതെ.",
        "അതെ.",
        "ml",
        ["ml", "ta", "kn"],
        _explicit(lang="ml", offer="ta", yes=0.97),
        ("no_request", None, "none"),
        "നിങ്ങളാണോ സംസാരിക്കുന്നത്?",
    ),
    (
        "choice-of-a-language-nobody-named-stays",
        "ಹಾ.",
        "",
        "te",
        ["te", "kn", "ta"],
        _explicit(lang="kn", offer="te", yes=0.83, selects=("kn",)),
        ("no_request", None, "none"),
        "సరే, మా team వాళ్ళు ఒకసారి check చేస్తారు. ఇంకేమైనా అడగాలా?",
    ),
    (
        "yes-to-hindi-offered-in-assamese-switches",
        "হয়।",
        "",
        "as",
        ["as", "bn", "hi"],
        _explicit(lang="as", offer="hi", yes=0.9),
        ("switch", "hi", "agent_prompted_selection"),
        "আপুনি হিন্দীত কথা পাতিব নেকি?",
    ),
    (
        "yes-to-hindi-offered-in-tamil-switches",
        "ஆமாம்.",
        "",
        "ta",
        ["ta", "hi"],
        _explicit(lang="ta", offer="hi", yes=0.95),
        ("switch", "hi", "agent_prompted_selection"),
        "நாம் இந்தியில் பேசலாமா?",
    ),
]


def test_other_spellings_name_a_language_but_india_does_not_name_hindi():
    assert names_language("Kya aap angrezi mein baat karenge?", "en")
    assert names_language("நாம் ஆங்கிலத்தில் தொடரலாமா?", "en")
    assert names_language("হিন্দীত কওক", "hi")
    assert not names_language("நான் இந்தியாவில் இருக்கேன்", "hi")


@pytest.mark.parametrize(
    "transcript, live, active, labels, answers, expected, agent_turn",
    [(*case[1:7], case[7] if len(case) > 7 else "") for case in EXPLICIT_CASES],
    ids=[case[0] for case in EXPLICIT_CASES],
)
def test_explicit_rules_follow_the_explicit_prompt(transcript, live, active, labels, answers, expected, agent_turn):
    result = decide_explicit_from_answers(answers, transcript, live, active, labels, agent_turn)
    assert (result["request_status"], result["target_language"], result["request_source"]) == expected
    assert result["explicit_request"] is (expected[0] in ("switch", "already_active"))


def test_explicit_request_sends_both_transcripts_and_the_agent_turn():
    body = build_prism_explicit_request("sarvam-prism", "Okay.", "Hindi.", "Hindi or English?", ["hi", "en"])
    questions = body["questions"]
    assert body["state"] == {
        "turn": {"transcript": "Okay.", "live_transcript": "Hindi."},
        "agent_turn": "Hindi or English?",
    }
    assert {"language", "agent_offer", "says_yes", "wants_hi", "selects_hi", "refuses_en"} <= set(questions)
    assert "has_clause" not in questions
    assert set(questions["agent_offer"]["criteria"]) == {"none", "several", "hi", "en"}
    assert "how_to_read" in questions["refuses_hi"]["instructions"]

    no_turn = build_prism_explicit_request("sarvam-prism", "Hindi please", "", "", ["hi", "en"])["questions"]
    assert "agent_offer" not in no_turn and "selects_hi" not in no_turn and "wants_hi" in no_turn


def _switcher(monkeypatch, labels=("hi", "en"), explicit_only=False):
    monkeypatch.setenv("SARVAM_API_KEY", "sv-test")
    return SarvamPrismLanguageSwitcher(list(labels), model=SARVAM_PRISM_MODEL, explicit_only=explicit_only)


def _raw(answers):
    raw = {}
    for key, value in answers.items():
        if isinstance(value, dict):
            raw[key] = {"type": "choice", **value}
        else:
            raw[key] = {"type": "noul", "noul": value}
    return raw


async def test_decide_maps_prism_answers_and_tallies_usage(monkeypatch):
    switcher = _switcher(monkeypatch)
    switcher._post = AsyncMock(
        return_value={
            "answers": _raw(_answers("hi", english=0.8)),
            "usage": {"input_tokens": 1900, "output_tokens": 60},
        }
    )
    with patch(REQUEST_LOG):
        result = await switcher.decide("Theek hai, please send me the invoice", "", "hi")
    assert result["target_language"] == "en"
    payload = switcher._post.await_args.args[0]
    assert payload["model"] == "sarvam-prism"
    assert payload["state"] == {"turn": {"transcript": "Theek hai, please send me the invoice"}}
    assert switcher.usage_totals["input_tokens"] == 1900
    assert switcher.usage_totals["requests"] == 1
    assert switcher.models_used == [SARVAM_PRISM_MODEL]
    assert switcher.latency_ms is not None


async def test_explicit_decide_returns_the_explicit_verdict(monkeypatch):
    switcher = _switcher(monkeypatch, labels=("en", "od"), explicit_only=True)
    switcher._post = AsyncMock(return_value={"answers": _raw(_explicit(offer="several", selects=("or",)))})
    with patch(REQUEST_LOG):
        result = await switcher.decide("Okay.", "Odia.", "en", None, "Which language would you like?")
    assert (result["request_status"], result["target_language"]) == ("switch", "od")
    assert result["explicit_request"] is True
    state = switcher._post.await_args.args[0]["state"]
    assert state["agent_turn"] == "Which language would you like?"
    assert state["turn"]["live_transcript"] == "Odia."


async def test_request_row_shows_what_prism_was_sent(monkeypatch):
    explicit = _switcher(monkeypatch, labels=("en", "hi"), explicit_only=True)
    explicit._post = AsyncMock(return_value={"answers": _raw(_explicit(offer="hi", yes=0.95))})
    with patch(REQUEST_LOG) as log:
        await explicit.decide("Yes.", "Yes, please.", "en", None, "Shall we continue in Hindi?")
    row = log.call_args_list[0].kwargs["message"]
    assert row["agent_turn"] == "Shall we continue in Hindi?"
    assert row["live_transcript"] == "Yes, please."

    auto = _switcher(monkeypatch)
    auto._post = AsyncMock(return_value={"answers": _raw(_answers("hi"))})
    with patch(REQUEST_LOG) as log:
        await auto.decide("namaste ji", "", "hi", None, "Hello?")
    assert set(log.call_args_list[0].kwargs["message"]) == {"transcript", "available_languages"}


async def test_decide_skips_prism_without_a_detector_transcript(monkeypatch):
    switcher = _switcher(monkeypatch)
    switcher._post = AsyncMock()
    assert await switcher.decide("   ", "live text", "hi") is None
    switcher._post.assert_not_awaited()


BACKUP_JUDGE = "bedrock/in.anthropic.claude-haiku-4-5-20251001-v1:0"


def _backup_llm(monkeypatch, usage=None):
    """The pod's default judge (LANGUAGE_SWITCH_LLM), answering English."""
    monkeypatch.setenv("LANGUAGE_SWITCH_LLM", BACKUP_JUDGE)
    monkeypatch.setenv("LANGUAGE_SWITCH_HEDGE_AFTER_S", "0")
    llm = MagicMock()
    llm.generate = AsyncMock(return_value=('{"target_language": "en", "detected_language": "en"}', usage or {}))
    return llm


def _rate_limited():
    request = httpx.Request("POST", "https://api.sarvam.ai/v2/systemone")
    return httpx.HTTPStatusError("Too Many Requests", request=request, response=httpx.Response(429, request=request))


async def test_a_rate_limited_turn_is_answered_by_the_default_judge_and_reported(monkeypatch):
    switcher = _switcher(monkeypatch)
    llm = _backup_llm(monkeypatch)
    switcher._http = _VendorReportingClient(transport=httpx.MockTransport(lambda request: httpx.Response(429)))
    heard: list[VendorResponse] = []
    set_vendor_response_listener(heard.append)
    try:
        with patch(f"{BASE}.LiteLLM", return_value=llm) as built, patch(REQUEST_LOG):
            for _ in range(3):
                assert (await switcher.decide("can you speak english", "", "hi"))["target_language"] == "en"
    finally:
        set_vendor_response_listener(None)
    # Every turn still asked Prism: a rate limit never moves the call to the default judge.
    assert heard == [VendorResponse("sarvam", "/v2/systemone", 429, True)] * 3
    assert built.call_count == 1 and built.call_args.kwargs["model"] == BACKUP_JUDGE


async def test_two_prism_errors_move_the_rest_of_the_call_to_the_default_judge(monkeypatch):
    switcher = _switcher(monkeypatch)
    llm = _backup_llm(monkeypatch)
    switcher._post = AsyncMock(side_effect=aiohttp.ClientError("unavailable"))
    with patch(f"{BASE}.LiteLLM", return_value=llm), patch(REQUEST_LOG):
        for _ in range(3):
            assert (await switcher.decide("can you speak english", "", "hi"))["target_language"] == "en"
    assert switcher._post.await_count == 2
    assert llm.generate.await_count == 3


async def test_a_prism_error_is_logged_with_its_type(monkeypatch):
    switcher = _switcher(monkeypatch)
    llm = _backup_llm(monkeypatch)
    switcher._post = AsyncMock(side_effect=[TimeoutError(), aiohttp.ClientError("unavailable")])
    with patch(f"{BASE}.LiteLLM", return_value=llm), patch(REQUEST_LOG) as log:
        await switcher.decide("can you speak english", "", "hi")
        assert await switcher.decide_chat("mera RC kab aayega", "hi") is None
    errors = [c.kwargs["message"] for c in log.call_args_list if "error" in (c.kwargs["message"] or {})]
    assert errors == [{"error": "TimeoutError"}, {"error": "ClientError: unavailable"}]


def test_prism_gives_up_in_time_for_the_default_judge_to_answer_inside_the_decide_cap():
    # The default judge hedges at 1.8 s and its second reply takes ~1.4 s; the rest covers a cold client.
    assert LANGUAGE_SWITCH_DECIDE_TIMEOUT_S - SARVAM_PRISM_TIMEOUT_S >= 4.0


async def test_a_timed_out_prism_turn_is_still_decided_inside_the_decide_cap(monkeypatch):
    release = asyncio.Event()

    async def hang(request):
        await release.wait()
        return web.Response(text="{}")

    app = web.Application()
    app.router.add_post("/v2/systemone", hang)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    switcher = _switcher(monkeypatch)
    llm = _backup_llm(monkeypatch)
    api_base = f"http://127.0.0.1:{runner.addresses[0][1]}"
    try:
        with (
            patch(f"{MOD}.SARVAM_PRISM_API_BASE", api_base),
            patch(f"{MOD}.SARVAM_PRISM_TIMEOUT_S", 0.2),
            patch(f"{BASE}.LiteLLM", return_value=llm),
        ):
            with patch(REQUEST_LOG):
                result = await asyncio.wait_for(switcher.decide("can you speak english", "", "hi"), timeout=1.0)
    finally:
        release.set()
        await runner.cleanup()
    assert result["target_language"] == "en"
    assert llm.generate.await_count == 1


async def test_prism_stays_on_when_the_default_judge_has_no_credentials(monkeypatch):
    switcher = _switcher(monkeypatch)
    monkeypatch.setenv("LANGUAGE_SWITCH_LLM", "anthropic/claude-haiku-4-5-20251001")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("LANGUAGE_SWITCH_LLM_API_KEY", raising=False)
    keyless = MagicMock()
    keyless.generate = AsyncMock(side_effect=Exception("no api key"))
    switcher._post = AsyncMock(
        side_effect=[aiohttp.ClientError("unavailable")] * 3 + [{"answers": _raw(_answers("en"))}]
    )
    with patch(f"{BASE}.LiteLLM", return_value=keyless), patch(REQUEST_LOG):
        for _ in range(3):
            assert await switcher.decide("can you speak english", "", "hi") is None
        result = await switcher.decide("can you speak english", "", "hi")
    assert switcher._post.await_count == 4
    assert result["target_language"] == "en"


async def test_usage_is_kept_per_model_when_the_default_judge_answers(monkeypatch):
    switcher = _switcher(monkeypatch)
    llm = _backup_llm(monkeypatch, usage={"input_tokens": 5000, "output_tokens": 50, "cached_tokens": 4000})
    switcher._post = AsyncMock(
        side_effect=[{"answers": _raw(_answers("hi")), "usage": {"input_tokens": 1900}}, _rate_limited()]
    )
    with patch(f"{BASE}.LiteLLM", return_value=llm), patch(REQUEST_LOG):
        await switcher.decide("namaste ji", "", "hi")
        await switcher.decide("can you speak english", "", "hi")
    assert switcher.usage_by_model == {
        SARVAM_PRISM_MODEL: {"input_tokens": 1900, "output_tokens": 0, "cached_tokens": 0, "requests": 1},
        BACKUP_JUDGE: {"input_tokens": 5000, "output_tokens": 50, "cached_tokens": 4000, "requests": 1},
    }
    assert switcher.models_used == [SARVAM_PRISM_MODEL, BACKUP_JUDGE]


def test_prism_judge_is_chosen_only_when_it_can_judge_the_call(monkeypatch):
    with patch("bolna.helpers.language_switcher.LiteLLM"):
        monkeypatch.setenv("SARVAM_API_KEY", "sv-test")
        assert isinstance(
            build_sarvam_prism_language_switcher(["hi", "en", "od"], model=SARVAM_PRISM_MODEL),
            SarvamPrismLanguageSwitcher,
        )
        explicit = build_sarvam_prism_language_switcher(["hi", "en"], model=SARVAM_PRISM_MODEL, explicit_only=True)
        assert isinstance(explicit, SarvamPrismLanguageSwitcher) and explicit.explicit_only

        judge = build_sarvam_prism_language_switcher(["hi", "fr"], model=SARVAM_PRISM_MODEL)
        assert not isinstance(judge, SarvamPrismLanguageSwitcher)
        assert not is_sarvam_prism_model(judge.model)

        monkeypatch.delenv("SARVAM_API_KEY")
        assert not isinstance(
            build_sarvam_prism_language_switcher(["hi", "en"], model=SARVAM_PRISM_MODEL), SarvamPrismLanguageSwitcher
        )
        assert not isinstance(build_sarvam_prism_language_switcher(["hi", "en"]), SarvamPrismLanguageSwitcher)


class _Session:
    """Stands in for the shared HTTP client: records each POST and answers with `body`."""

    def __init__(self, body):
        self.body, self.sent, self.headers = body, [], None

    async def post(self, url, headers, json):
        self.sent.append((url, json))
        self.headers = headers
        return httpx.Response(200, json=self.body, request=httpx.Request("POST", url))


async def test_prism_is_called_on_sarvams_api_with_the_subscription_key(monkeypatch):
    switcher = _switcher(monkeypatch)
    switcher._http = _Session({"answers": _raw(_answers("hi", english=0.8)), "usage": {"input_tokens": 2400}})
    with patch(REQUEST_LOG):
        result = await switcher.decide("Theek hai, please send me the invoice", "", "hi")
    assert result["target_language"] == "en"
    assert result["reasoning"].startswith("prism: ")
    ((url, sent),) = switcher._http.sent
    assert (url, sent["model"]) == ("https://api.sarvam.ai/v2/systemone", "sarvam-prism")
    assert switcher._http.headers == {"api-subscription-key": "sv-test"}
    assert switcher.usage_totals["input_tokens"] == 2400 and switcher.models_used == [SARVAM_PRISM_MODEL]


async def test_prism_is_sent_each_option_described_in_text(monkeypatch):
    switcher = _switcher(monkeypatch)
    switcher._http = _Session({"answers": _raw(_answers("hi"))})
    with patch(REQUEST_LOG):
        await switcher.decide("namaste ji", "", "hi")
    ((_, sent),) = switcher._http.sent
    built = build_prism_request("sarvam-prism", "namaste ji", ["hi", "en"])
    assert sent["state"] == built["state"] and sent["questions"].keys() == built["questions"].keys()
    for key, question in built["questions"].items():
        assert sent["questions"][key]["instructions"] == question["instructions"]
        for option, meaning in question["criteria"].items():
            text = sent["questions"][key]["criteria"][option]
            assert text == meaning if isinstance(meaning, str) else json.loads(text) == meaning
    assert not isinstance(built["questions"]["language"]["criteria"]["hi"], str)


def test_only_the_prism_model_is_prism():
    assert is_sarvam_prism_model("sarvam/sarvam-prism")
    assert not is_sarvam_prism_model("sarvam/sarvam-m")
    assert not is_sarvam_prism_model("typesafe/jev-1.13.0")
    assert not is_sarvam_prism_model(None)


# ── English + Mandarin agents ────────────────────────────────────────────────────


def mandarin_answers(lang, conf=0.95, clause=0.95, filler=0.05, data=0.02, english=0.05, wants=None, refuses=None):
    a = {
        "language": {"choice": lang, "confidence": conf, "probabilities": {lang: conf}},
        "has_clause": clause,
        "filler_only": filler,
        "data_readout": data,
        "english_frame": english,
    }
    for code in MANDARIN_LANGS:
        a[f"wants_{code}"] = 0.9 if code == wants else 0.02
        a[f"refuses_{code}"] = 0.9 if code == refuses else 0.02
    return a


def test_the_family_follows_the_agents_languages():
    assert profile_for(["en", "zh"]) is MANDARIN_PROFILE
    assert profile_for(["zh-CN", "en"]) is MANDARIN_PROFILE
    assert profile_for(["hi", "en"]) is INDIAN_PROFILE
    assert profile_for(["en"]) is INDIAN_PROFILE
    assert profile_for(["en", "zh", "hi"]) is None
    assert profile_for([]) is None


def test_prism_judges_english_and_mandarin_agents_but_not_mixed_families(monkeypatch):
    with patch("bolna.helpers.language_switcher.LiteLLM"):
        monkeypatch.setenv("SARVAM_API_KEY", "sv-test")
        assert isinstance(
            build_sarvam_prism_language_switcher(["en", "zh"], model=SARVAM_PRISM_MODEL), SarvamPrismLanguageSwitcher
        )
        assert not isinstance(
            build_sarvam_prism_language_switcher(["zh", "hi"], model=SARVAM_PRISM_MODEL), SarvamPrismLanguageSwitcher
        )


def test_a_mandarin_agent_is_asked_the_mandarin_questions():
    questions = build_prism_request("sarvam-prism", "我要check一下booking", ["en", "zh"])["questions"]
    assert set(questions["language"]["criteria"]) == {"en", "zh", "other"}
    assert any(
        "我要check一下booking is Chinese" in rule for rule in questions["language"]["instructions"]["how_to_decide"]
    )
    assert any(
        "I work at 阿里巴巴 is English" in rule for rule in questions["language"]["instructions"]["how_to_decide"]
    )
    assert "I work at 阿里巴巴" in questions["english_frame"]["criteria"]["true"]["examples"]
    assert "中文" in questions["wants_zh"]["instructions"]["language_name_can_be_written_as"]
    assert "英文" in questions["refuses_en"]["instructions"]["language_name_can_be_written_as"]
    assert "好的" in questions["filler_only"]["criteria"]["true"]["what"]
    assert "我要check一下我的booking" in questions["english_frame"]["criteria"]["false"]["examples"]
    assert "hindi_or_marathi" not in questions
    assert not {"wants_hi", "refuses_hi"} & set(questions)


def test_an_explicit_mandarin_request_uses_the_mandarin_yes_words():
    body = build_prism_explicit_request("sarvam-prism", "好的", "okay", "要不要用中文？", ["en", "zh"])
    assert "好的" in body["questions"]["says_yes"]["criteria"]["true"]["what"]
    assert (
        body["questions"]["agent_offer"]["criteria"]["zh"]["what"]
        == "Offers, or asks to confirm, only Mandarin Chinese"
    )


def test_data_tokens_weigh_chinese_character_by_character():
    assert data_tokens("我要订3张票，明天下午的") == (1, 11)
    assert data_tokens("一二三四五") == (5, 5)
    assert data_tokens("我的号码是一三八") == (3, 8)


MANDARIN_CASES = [
    (
        "chinese-sentence-with-a-digit-switches",
        "我要订3张票，明天下午的",
        "en",
        mandarin_answers("zh"),
        "zh",
        "speaking Mandarin Chinese",
    ),
    (
        "named-request-switches",
        "可以说中文吗",
        "en",
        mandarin_answers("zh", wants="zh"),
        "zh",
        "asked for Mandarin Chinese",
    ),
    (
        "english-words-in-chinese-stay",
        "我要check一下booking",
        "zh",
        mandarin_answers("zh"),
        None,
        "speaking the active language",
    ),
    (
        "chinese-acknowledgement-stays",
        "好的",
        "en",
        mandarin_answers("zh", clause=0.05, filler=0.9),
        None,
        "filler",
    ),
    (
        "english-after-a-chinese-filler-switches",
        "嗯, I want to pay the bill",
        "zh",
        mandarin_answers("zh", english=0.9),
        "en",
        "speaking English",
    ),
    (
        "another-language-stays",
        "मुझे हिंदी में बात करनी है",
        "en",
        mandarin_answers("other", conf=0.9),
        None,
        "language unclear",
    ),
    (
        "chinese-number-readout-stays",
        "一三八一二三四五六七八",
        "en",
        mandarin_answers("zh", clause=0.05, data=0.9),
        None,
        "readout",
    ),
    (
        "a-language-name-alone-asks-for-it",
        "中文",
        "en",
        mandarin_answers("zh", clause=0.05, filler=0.6),
        "zh",
        "named Mandarin Chinese",
    ),
    (
        "english-named-alone-asks-for-it",
        "English.",
        "zh",
        mandarin_answers("en", clause=0.05, filler=0.6),
        "en",
        "named English",
    ),
    (
        "naming-the-active-language-stays",
        "中文。",
        "zh",
        mandarin_answers("zh", clause=0.05, filler=0.6),
        None,
        "already active",
    ),
    (
        "saying-their-chinese-is-poor-in-chinese-switches",
        "我中文不好",
        "zh",
        mandarin_answers("zh", refuses="zh"),
        "en",
        "can't follow Mandarin Chinese",
    ),
    (
        "saying-their-chinese-is-poor-while-in-english-stays",
        "我中文不好",
        "en",
        mandarin_answers("zh", refuses="zh"),
        None,
        "refused Mandarin Chinese",
    ),
]


@pytest.mark.parametrize(
    "transcript, active, answers, target, reason",
    [case[1:] for case in MANDARIN_CASES],
    ids=[case[0] for case in MANDARIN_CASES],
)
def test_mandarin_rules_follow_the_switch_prompt(transcript, active, answers, target, reason):
    result = decide_from_answers(answers, transcript, "", active, ["en", "zh"])
    assert result["target_language"] == target
    assert reason in result["reasoning"]


def test_a_bare_language_name_switches_with_an_explicit_confident_request():
    result = decide_from_answers(mandarin_answers("zh", clause=0.05, filler=0.6), "中文", "", "en", ["en", "zh"])
    assert result["explicit_request"] is True
    assert result["target_confidence"] >= 0.7


def test_refusing_the_active_language_clears_the_switch_bar_even_when_soft():
    answers = mandarin_answers("zh")
    answers["refuses_zh"] = 0.6
    result = decide_from_answers(answers, "我中文不好", "", "zh", ["en", "zh"])
    assert result["target_language"] == "en"
    assert result["target_confidence"] == 0.7


def test_the_two_language_rules_stay_off_for_indian_agents():
    named = decide_from_answers(_answers("hi", clause=0.05, filler=0.6), "Hindi", "", "en", ["hi", "en"])
    refused = decide_from_answers(_answers("hi", refuses="hi"), "मुझे हिंदी नहीं आती", "", "hi", ["hi", "en"])
    assert named["target_language"] is None
    assert refused["target_language"] is None


# ── Typed chat messages ──────────────────────────────────────────────────────────


def test_chat_request_asks_the_typed_text_questions():
    payload = build_prism_chat_request("sarvam-prism", "en RC eppo varum", ["hi", "en", "ta"])
    questions = payload["questions"]
    assert payload["state"] == {"turn": {"transcript": "en RC eppo varum"}}
    assert questions["language"] is CHAT_LANGUAGE_QUESTION
    assert questions["english_frame"] is CHAT_ENGLISH_FRAME
    assert {"has_clause", "filler_only", "data_readout", "wants_ta", "refuses_hi"} <= set(questions)


async def test_decide_chat_asks_sarvam_and_reports_substance(monkeypatch):
    switcher = _switcher(monkeypatch, labels=("hi", "en", "ta"))
    switcher._http = _Session({"answers": _raw(_answers("ta")), "usage": {"input_tokens": 900}})
    with patch(REQUEST_LOG):
        result = await switcher.decide_chat("en RC eppo varum", "hi")
    assert (result["detected_language"], result["target_language"]) == ("ta", "ta")
    assert result["substance"] == 0.95 and result["reasoning"].startswith("prism: ")
    ((url, sent),) = switcher._http.sent
    assert url == "https://api.sarvam.ai/v2/systemone"
    assert json.loads(sent["questions"]["language"]["criteria"]["ta"]) == CHAT_LANGUAGE_QUESTION["criteria"]["ta"]


async def test_decide_chat_failures_never_leave_prism(monkeypatch):
    switcher = _switcher(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    switcher._post = AsyncMock(side_effect=aiohttp.ClientError("unavailable"))
    with patch(REQUEST_LOG):
        for _ in range(3):
            assert await switcher.decide_chat("mera RC kab aayega", "hi") is None
    assert switcher.model == SARVAM_PRISM_MODEL and switcher._runtime_fallback_done is False
    assert switcher._post.await_count == 3
