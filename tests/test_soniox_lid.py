"""SonioxLID: tokens fold into one segment per utterance (flushed on <end>); lang = dominant tag,
prob = None always. Soniox reports no language score, and the token-share proxy we tried reads
exactly 1.0 on essentially every segment (Soniox tags an utterance's tokens uniformly — verified
across all prod QA calls, including a full English→Telugu-script transliteration), so it carried
no information while trivially passing the detector-corroboration threshold."""

import pytest

from bolna.constants import SONIOX_DEFAULT_MULTILINGUAL_HINTS, SONIOX_ENDPOINT_TOKEN
from bolna.lid.provider import LIDProvider
from bolna.lid.sarvam import SarvamLID
from bolna.lid.soniox import SonioxLID


def _detector():
    # on_language=None, empty config → no network; we only exercise message handling.
    return SonioxLID(on_language=None, config={})


def _tok(text, lang=None, is_final=True, start_ms=None, end_ms=None):
    t = {"text": text, "is_final": is_final}
    if lang:
        t["language"] = lang
    if start_ms is not None:
        t["start_ms"] = start_ms
    if end_ms is not None:
        t["end_ms"] = end_ms
    return t


def test_finals_accumulate_and_flush_on_endpoint():
    d = _detector()
    d._handle_message({"tokens": [_tok("Travel", "en", start_ms=0, end_ms=500), _tok(" again", "en", end_ms=1100)]})
    assert d.take_turn_transcript() == ("", None)  # nothing buffered until <end>
    d._handle_message({"tokens": [_tok(SONIOX_ENDPOINT_TOKEN)]})
    text, lang = d.take_turn_transcript()
    assert text == "Travel again"
    assert lang == "en"


def test_an_utterance_is_pending_until_its_endpoint():
    d = _detector()
    assert not d.utterance_pending()
    d._handle_message({"tokens": [_tok("Can get", "en", is_final=False)]})
    assert d.utterance_pending()  # words still unconfirmed
    d._handle_message({"tokens": [_tok("Can get on a call.", "en", start_ms=0, end_ms=700)]})
    assert d.utterance_pending()  # confirmed, but not buffered before <end>
    d._handle_message({"tokens": [_tok(SONIOX_ENDPOINT_TOKEN)]})
    assert not d.utterance_pending()
    assert d.take_turn_transcript() == ("Can get on a call.", "en")


def test_a_reconnect_forgets_the_dead_sockets_unconfirmed_words():
    d = _detector()
    d._handle_message({"tokens": [_tok("Can get", "en", is_final=False)]})
    d._on_reconnect_reset()
    assert not d.utterance_pending()


def test_sarvam_buffers_each_utterance_so_nothing_is_pending():
    assert not SarvamLID(on_language=None, config={}).utterance_pending()


def test_segment_duration_spans_utterance_not_tokens():
    # The substance gate needs utterance-level audio_s: 0→1800ms = 1.8s, not per-token slivers.
    d = _detector()
    d._handle_message({"tokens": [_tok("ఇంకేం", "te", start_ms=0, end_ms=700)]})
    d._handle_message({"tokens": [_tok(" సంగతులు", "te", end_ms=1800), _tok(SONIOX_ENDPOINT_TOKEN)]})
    assert d.buffer_max_segment_seconds() == 1.8
    segs = d.buffer_segments()
    assert len(segs) == 1
    assert segs[0]["lang"] == "te"
    assert segs[0]["prob"] is None  # soniox never reports a usable language probability
    assert segs[0]["ts"] is not None


def test_dominant_language_wins_segment_tag():
    d = _detector()
    d._handle_message(
        {
            "tokens": [
                _tok("mera", "hi", start_ms=0, end_ms=300),
                _tok(" number", "en", end_ms=600),
                _tok(" nau", "hi", end_ms=900),
                _tok(" aath", "hi", end_ms=1200),
                _tok(SONIOX_ENDPOINT_TOKEN),
            ]
        }
    )
    text, lang = d.take_turn_transcript()
    assert lang == "hi"  # 3 hi vs 1 en


def test_non_final_tokens_ignored():
    d = _detector()
    d._handle_message({"tokens": [_tok("hell", "en", is_final=False), _tok("Hello", "en", end_ms=500)]})
    d._handle_message({"tokens": [_tok(SONIOX_ENDPOINT_TOKEN)]})
    text, _ = d.take_turn_transcript()
    assert text == "Hello"


def test_multiple_utterances_become_multiple_segments():
    d = _detector()
    d._handle_message({"tokens": [_tok("హలో", "te", start_ms=0, end_ms=600), _tok(SONIOX_ENDPOINT_TOKEN)]})
    d._handle_message({"tokens": [_tok("Why English", "en", start_ms=2000, end_ms=3600), _tok(SONIOX_ENDPOINT_TOKEN)]})
    segs = d.buffer_segments()
    assert [s["lang"] for s in segs] == ["te", "en"]
    assert d.buffer_language() == "en"  # latest
    assert d.buffer_language_confidence() is None  # soniox segments never carry a prob


def test_region_tagged_language_normalized():
    d = _detector()
    d._handle_message({"tokens": [_tok("नमस्ते", "hi-IN", end_ms=500), _tok(SONIOX_ENDPOINT_TOKEN)]})
    assert d.take_turn_transcript()[1] == "hi"


def test_stop_flush_preserves_pending_utterance():
    # Finals without a trailing <end> at teardown must still reach the buffer.
    d = _detector()
    d._handle_message({"tokens": [_tok("bye", "en", start_ms=0, end_ms=400)]})
    d._flush_pending_segment()
    assert d.take_turn_transcript() == ("bye", "en")


def test_server_error_raises_connection_error():
    d = _detector()
    try:
        d._handle_message({"error_code": 401, "error_message": "bad key"})
        raise AssertionError("expected ConnectionError")
    except ConnectionError as e:
        assert "401" in str(e)


def test_factory_creates_soniox_and_falls_back_to_sarvam():
    assert isinstance(LIDProvider.create("soniox", None, {}), SonioxLID)
    assert isinstance(LIDProvider.create("sarvam", None, {}), SarvamLID)
    # Removed/unknown providers (azure, elevenlabs_scribe) fall back to sarvam.
    assert isinstance(LIDProvider.create("azure", None, {}), SarvamLID)
    assert isinstance(LIDProvider.create("elevenlabs_scribe", None, {}), SarvamLID)


def test_soniox_inherits_turn_buffer_api():
    # The pool's new-flow inertness check requires the per-turn buffer API.
    d = _detector()
    for method in (
        "take_turn_transcript",
        "buffer_age_seconds",
        "buffer_language",
        "buffer_event",
        "buffer_language_streak",
        "buffer_language_confidence",
        "buffer_segments",
        "buffer_max_segment_seconds",
    ):
        assert callable(getattr(d, method))


def test_telephony_audio_params():
    """Encoding and sample rate follow the telephony provider; web calls default to 16k PCM."""
    plivo = SonioxLID(None, {"telephony_provider": "plivo"})
    assert (plivo._audio_format, plivo._input_sr) == ("pcm_s16le", 8000)
    twilio = SonioxLID(None, {"telephony_provider": "twilio"})
    assert (twilio._audio_format, twilio._input_sr) == ("mulaw", 8000)
    web = SonioxLID(None, {})
    assert (web._audio_format, web._input_sr) == ("pcm_s16le", 16000)


def test_prob_stays_none_even_with_uniform_tags():
    # Deliberate: prob stays None so detector corroboration is Sarvam-only. Uniform tagging
    # makes the token-share proxy read 1.0 on nearly every segment, including transliterations,
    # so it reports maximal confidence exactly where it is least earned. lang still resolves to
    # the dominant tag.
    d = _detector()
    d._handle_message(
        {
            "tokens": [
                _tok("mala", "mr", start_ms=0, end_ms=400),
                _tok(" samajla", "mr", end_ms=800),
                _tok(" nahi", "mr", end_ms=1200),
                _tok(" okay", "en", end_ms=1600),
                _tok(SONIOX_ENDPOINT_TOKEN),
            ]
        }
    )
    segs = d.buffer_segments()
    assert segs[0]["lang"] == "mr"
    assert segs[0]["prob"] is None
    assert d.buffer_language_confidence() is None


def test_mixed_tokens_also_leave_prob_none():
    # Evenly split segments carry no prob either — the corroboration path must see "no signal",
    # never a number it could compare against a threshold.
    d = _detector()
    d._handle_message(
        {
            "tokens": [
                _tok("haan", "hi", start_ms=0, end_ms=500),
                _tok(" okay", "en", end_ms=1100),
                _tok(SONIOX_ENDPOINT_TOKEN),
            ]
        }
    )
    assert d.buffer_language_confidence() is None


def test_missing_timestamps_warn_and_zero_audio(caplog):
    # audio_s=0 reads as short audio at every substance gate, which silently disables switching —
    # it must be loud.
    d = _detector()
    with caplog.at_level("WARNING"):
        d._handle_message({"tokens": [_tok("haan", "hi"), _tok(SONIOX_ENDPOINT_TOKEN)]})
    assert d.buffer_max_segment_seconds() == 0.0
    assert any("no token timestamps" in r.message for r in caplog.records)


def test_untagged_tokens_leave_prob_none():
    # No language tags at all → no evidence, not low confidence. Callers must distinguish these.
    d = _detector()
    d._handle_message({"tokens": [_tok("hello", start_ms=0, end_ms=1200), _tok(SONIOX_ENDPOINT_TOKEN)]})
    assert d.buffer_language_confidence() is None


def test_an_agent_with_a_language_outside_the_default_set_hints_only_its_own():
    # A Mandarin agent shouldn't steer Soniox toward the Indian languages it doesn't speak.
    assert SonioxLID.hints_for(["en", "zh"]) == ["en", "zh"]
    assert SonioxLID.hints_for(["zh-CN", "en"]) == ["zh", "en"]
    config = SonioxLID(on_language=None, config={"labels": ["en", "zh"]})._build_config()
    assert config["language_hints"] == ["en", "zh"]


def test_indian_agents_keep_the_default_hints():
    assert SonioxLID.hints_for(["hi", "en"]) == SONIOX_DEFAULT_MULTILINGUAL_HINTS
    assert SonioxLID.hints_for(None) == SONIOX_DEFAULT_MULTILINGUAL_HINTS
    assert _detector()._build_config()["language_hints"] == SONIOX_DEFAULT_MULTILINGUAL_HINTS


@pytest.mark.parametrize("labels", [["hi", "od"], ["as", "en"], ["ne", "hi"], ["kok", "en"], ["multi"], ["zh", "or"]])
def test_labels_soniox_rejects_as_hints_keep_the_default_hints(labels):
    # Soniox answers an unsupported hint with 400 Invalid language hint, which would mute the detector all call.
    assert SonioxLID.hints_for(labels) == SONIOX_DEFAULT_MULTILINGUAL_HINTS


def test_the_tap_uses_the_calls_soniox_region_and_its_key(monkeypatch):
    # Soniox keys are region-bound: the India key on the global host is refused with 401.
    monkeypatch.setenv("SONIOX_API_KEY", "global-key")
    monkeypatch.setenv("SONIOX_IN_API_KEY", "india-key")
    monkeypatch.setenv("SONIOX_EU_API_KEY", "eu-key")
    detector = SonioxLID(None, {"soniox_regions": ["in", "eu"]})
    assert (detector._host, detector._api_key) == ("stt-rt.in.soniox.com", "india-key")


@pytest.mark.parametrize("error_code", [401, 429])
def test_a_region_that_refuses_the_session_moves_the_tap_to_the_calls_next_region(monkeypatch, error_code):
    monkeypatch.setenv("SONIOX_IN_API_KEY", "india-key")
    monkeypatch.setenv("SONIOX_EU_API_KEY", "eu-key")
    detector = SonioxLID(None, {"soniox_regions": ["in", "eu"]})
    with pytest.raises(ConnectionError):
        detector._handle_message({"error_code": error_code, "error_message": "refused"})
    detector._on_reconnect_reset()
    assert (detector._host, detector._api_key) == ("stt-rt.eu.soniox.com", "eu-key")


def test_a_dropped_socket_reconnects_to_the_same_region(monkeypatch):
    # A network blip on an India call shouldn't send the rest of the call abroad.
    monkeypatch.setenv("SONIOX_IN_API_KEY", "india-key")
    monkeypatch.setenv("SONIOX_EU_API_KEY", "eu-key")
    detector = SonioxLID(None, {"soniox_regions": ["in", "eu"]})
    detector._on_reconnect_reset()
    assert detector._host == "stt-rt.in.soniox.com"
    with pytest.raises(ConnectionError):
        detector._handle_message({"error_code": 500, "error_message": "internal"})
    detector._on_reconnect_reset()
    assert detector._host == "stt-rt.in.soniox.com"


def test_without_regions_the_tap_uses_the_env_host_and_key(monkeypatch):
    monkeypatch.setenv("SONIOX_HOST", "stt-rt.in.soniox.com")
    monkeypatch.setenv("SONIOX_API_KEY", "default-key")
    detector = SonioxLID(None, {})
    assert (detector._host, detector._api_key) == ("stt-rt.in.soniox.com", "default-key")
