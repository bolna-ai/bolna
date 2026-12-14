import json
import os
from unittest.mock import patch

import httpx
import pytest

from bolna.llms.decision_model import DecisionError, DecisionModel

KEYS = {"TYPESAFE_API_KEY": "ts-key", "OPENAI_API_KEY": "oa-key", "GOOGLE_API_KEY": "g-key", "SARVAM_API_KEY": "sv-key"}
CHOICES = {"yes": "the caller agreed", "no": "the caller declined"}


def decision_model(provider, reply, status=200):
    sent = []

    def handler(request):
        sent.append(request)
        return httpx.Response(status, json=reply)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with (
        patch.dict(os.environ, KEYS),
        patch("bolna.llms.decision_model.get_shared_http_client", return_value=client),
    ):
        return DecisionModel(provider), sent


def keyed(choice):
    return {"answers": {"decision": {"choice": choice, "confidence": 0.9}}, "usage": {"input_tokens": 120}}


async def test_jev_is_asked_one_choice_question_about_the_context():
    model, sent = decision_model("typesafe", keyed("yes"))

    decision = await model.choose("Agent: shall I book it?\nCaller: go ahead", "Did the caller agree?", CHOICES)

    body = json.loads(sent[0].content)
    assert str(sent[0].url) == "https://api.typesafe.ai/v1/systemone"
    assert sent[0].headers["authorization"] == "Bearer ts-key"
    assert body["state"] == "Agent: shall I book it?\nCaller: go ahead"
    assert body["questions"]["decision"] == {
        "type": "choice",
        "instructions": "Did the caller agree?",
        "criteria": CHOICES,
    }
    assert (decision.choice, decision.confidence, decision.usage["input_tokens"]) == ("yes", 0.9, 120)


async def test_gemini_takes_the_same_question_under_its_own_key_and_fields():
    reply = {**keyed("no"), "usage": {"total_input_tokens": 103, "total_output_tokens": 0}}
    model, sent = decision_model("gemini-decisions", reply)

    decision = await model.choose("ctx", "q", CHOICES)

    body = json.loads(sent[0].content)
    assert sent[0].headers["x-goog-api-key"] == "g-key"
    assert body["model"] == "gemini-decision-1" and body["input"] == "ctx" and "state" not in body
    assert decision.usage == {"input_tokens": 103, "output_tokens": 0}


async def test_sarvam_prism_takes_the_jev_question_under_its_own_url_key_and_model():
    reply = {
        "model": "sarvam-prism",
        "answers": {
            "decision": {
                "type": "choice",
                "choice": "yes",
                "confidence": 0.9,
                "probabilities": {"yes": 0.95, "no": 0.05},
            }
        },
        "usage": {"input_tokens": 120, "output_tokens": 0},
    }
    model, sent = decision_model("sarvam-decisions", reply)

    decision = await model.choose("ctx", "Did the caller agree?", CHOICES)

    body = json.loads(sent[0].content)
    assert str(sent[0].url) == "https://api.sarvam.ai/v2/systemone"
    assert sent[0].headers["api-subscription-key"] == "sv-key"
    assert body["model"] == "sarvam-prism" and body["state"] == "ctx"
    assert body["questions"]["decision"] == {
        "type": "choice",
        "instructions": "Did the caller agree?",
        "criteria": CHOICES,
    }
    assert (decision.choice, decision.confidence) == ("yes", 0.9)
    assert decision.usage == {"input_tokens": 120, "output_tokens": 0}


async def test_openai_decisions_lists_its_questions_and_answers():
    reply = {"answers": [{"name": "decision", "type": "choice", "choice": "no", "confidence": 0.7}]}
    model, sent = decision_model("openai-decisions", reply)

    decision = await model.choose("ctx", "q", CHOICES)

    question = json.loads(sent[0].content)["questions"][0]
    assert question["choices"][0] == {"value": "yes", "description": "the caller agreed"}
    assert (decision.choice, decision.confidence) == ("no", 0.7)


@pytest.mark.parametrize(
    "provider, reply",
    [
        ("typesafe", keyed("maybe")),
        ("openai-decisions", {"answers": [{"name": "decision", "type": "refusal", "refusal": "cannot say"}]}),
    ],
)
async def test_an_answer_that_is_not_one_of_the_choices_is_an_error(provider, reply):
    model, _ = decision_model(provider, reply)

    with pytest.raises(DecisionError):
        await model.choose("ctx", "q", CHOICES)


def test_a_provider_without_its_key_is_unavailable():
    with patch.dict(os.environ, {}, clear=True):
        assert not DecisionModel("typesafe").available
        assert DecisionModel("typesafe", key="ts-key").available


async def test_a_named_question_carries_a_structured_context_instructions_and_criteria():
    criteria = {"continue": {"meaning": "still open"}, "goodbye": {"meaning": "the caller says bye"}}
    instructions = {"question": "Should I end the call now?", "how_to_decide": ["Continue while it is open."]}
    reply = {"answers": {"end_call": {"choice": "goodbye", "confidence": 0.8}}, "usage": {"input_tokens": 90}}
    model, sent = decision_model("typesafe", reply)

    decision = await model.choose(
        {"transcript": [{"turn": 1, "speaker": "caller", "text": "bye"}]},
        instructions,
        criteria,
        question_name="end_call",
    )

    body = json.loads(sent[0].content)
    assert body["state"] == {"transcript": [{"turn": 1, "speaker": "caller", "text": "bye"}]}
    assert body["questions"] == {"end_call": {"type": "choice", "instructions": instructions, "criteria": criteria}}
    assert (decision.choice, decision.confidence) == ("goodbye", 0.8)
