"""The OpenAI synthesizer warns about TTS models OpenAI shuts down on January 6, 2027, and only on OpenAI's own API."""

import logging
from unittest.mock import MagicMock

import pytest

from bolna.synthesizer import openai_synthesizer
from bolna.synthesizer.openai_synthesizer import OPENAISynthesizer

SHUTDOWN = "January 6, 2027"


@pytest.fixture(autouse=True)
def fresh_process(monkeypatch):
    """Each test starts as a new process would: nothing warned yet, no OPENAI_BASE_URL."""
    monkeypatch.setattr(openai_synthesizer, "_warned_retiring_models", set())
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)


def _synth(**kwargs):
    return OPENAISynthesizer(voice="alloy", synthesizer_key="test-key", task_manager_instance=MagicMock(), **kwargs)


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and SHUTDOWN in r.getMessage()]


@pytest.mark.parametrize("model", [None, "tts-1", "tts-1-hd", "gpt-4o-mini-tts", "gpt-4o-mini-tts-2025-12-15"])
def test_warns_about_a_retiring_model_on_openai(model, caplog):
    kwargs = {} if model is None else {"model": model}
    with caplog.at_level(logging.WARNING):
        _synth(**kwargs)

    (message,) = _warnings(caplog)
    assert (model or "tts-1") in message


def test_warns_on_an_openai_regional_host(caplog, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://eu.api.openai.com/v1")
    with caplog.at_level(logging.WARNING):
        _synth(model="tts-1")

    assert len(_warnings(caplog)) == 1


def test_warns_once_per_model_not_once_per_call(caplog):
    with caplog.at_level(logging.WARNING):
        for model in ("tts-1", "tts-1", "tts-1-hd", "tts-1"):
            _synth(model=model)

    assert len(_warnings(caplog)) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"endpoint": "https://tts.example.com/v1"},
        {"endpoint": "https://speech.internal/v1", "response_format": "pcm", "platform_endpoint": True},
    ],
    ids=["customer endpoint", "platform endpoint"],
)
def test_other_servers_keep_their_own_model_names(kwargs, caplog):
    with caplog.at_level(logging.WARNING):
        _synth(model="tts-1", **kwargs)

    assert _warnings(caplog) == []


def test_openai_base_url_elsewhere_is_another_server(caplog, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://tts.example.com/v1")
    with caplog.at_level(logging.WARNING):
        _synth(model="tts-1")

    assert _warnings(caplog) == []
