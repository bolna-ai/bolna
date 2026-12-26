"""Deprecation warnings for OpenAI TTS models scheduled for shutdown.

OpenAI's deprecations page schedules tts-1, tts-1-hd and gpt-4o-mini-tts for
shutdown on January 6, 2027, and /v1/audio/speech is served only by these
models - so every OpenAI TTS request fails after the cutoff. Agents pinning
one of these models should hear about it at config time, before calls start
failing in production. No network."""

from bolna.synthesizer.openai_synthesizer import (
    OPENAI_TTS_SHUTDOWN_DATE,
    OPENAI_TTS_SHUTDOWN_MODELS,
    OPENAISynthesizer,
    openai_tts_deprecation_warning,
)


def _task_manager():
    from unittest.mock import MagicMock

    return MagicMock()


def test_warning_fires_for_every_model_on_the_deprecations_page():
    for model in ("tts-1", "tts-1-hd", "gpt-4o-mini-tts"):
        assert model in OPENAI_TTS_SHUTDOWN_MODELS
        warning = openai_tts_deprecation_warning(model)
        assert warning is not None
        assert "January 6, 2027" in warning
        assert model in warning
        assert OPENAI_TTS_SHUTDOWN_DATE in warning


def test_no_warning_for_models_not_on_the_deprecations_page():
    assert openai_tts_deprecation_warning("gpt-realtime-2.1-mini") is None
    assert openai_tts_deprecation_warning("") is None


def test_synthesizer_initialises_without_crashing_on_a_deprecated_model():
    # The warning is a log line, not a raise: existing agents must keep
    # loading so they have time to migrate.
    synth = OPENAISynthesizer(
        voice="alloy",
        model="tts-1",
        task_manager_instance=_task_manager(),
    )
    assert synth.model == "tts-1"
