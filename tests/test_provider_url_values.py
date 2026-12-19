"""A voice or model from an agent's config fills its own slot in a provider URL and adds nothing to it."""

from urllib.parse import parse_qs, urlsplit

import pytest

from bolna.helpers.utils import url_part
from bolna.synthesizer.deepgram_synthesizer import DeepgramSynthesizer
from bolna.synthesizer.elevenlabs_synthesizer import ElevenlabsSynthesizer
from bolna.synthesizer.gemini_synthesizer import GeminiSynthesizer
from bolna.synthesizer.sarvam_synthesizer import SarvamSynthesizer
from bolna.transcriber.deepgram_transcriber import DeepgramTranscriber

HOSTILE = "../voices/x?a=b&c=d#frag@other.example"


@pytest.mark.parametrize(
    "value", ["eleven_flash_v2_5", "aura-2-thalia-en", "21m00Tcm4TlvDq8ikWAM", "en-IN", "bulbul:v3"]
)
def test_an_ordinary_value_is_unchanged(value):
    assert url_part(value) == value


def test_a_value_stays_one_part():
    assert not set("/?&#@ ") & set(url_part(HOSTILE))


def test_a_sarvam_model_keeps_its_colon(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "k")
    synth = SarvamSynthesizer(model="bulbul:v3", voice_id="v", language="hi-IN")

    assert synth.ws_url == "wss://api.sarvam.ai/text-to-speech/ws?model=bulbul:v3&send_completion_event=true"


def test_an_elevenlabs_voice_cannot_change_the_path_or_the_query(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "k")
    synth = ElevenlabsSynthesizer(voice=HOSTILE, voice_id=HOSTILE, model=HOSTILE)

    for url in (synth.ws_url, synth.api_url):
        parts = urlsplit(url)
        assert parts.path.startswith("/v1/text-to-speech/") and parts.path.count("/") == 4
        assert not parts.fragment
        assert set(parse_qs(parts.query)) <= {
            "model_id",
            "output_format",
            "inactivity_timeout",
            "sync_alignment",
            "optimize_streaming_latency",
        }
    assert parse_qs(urlsplit(synth.ws_url).query)["model_id"] == [HOSTILE]


def test_a_deepgram_voice_model_cannot_add_query_parameters(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_AUTH_TOKEN", "k")
    synth = DeepgramSynthesizer(
        voice_id="x", voice="x", model=f"aura-2-x&callback=https://other.example#", run_id="a#b"
    )

    for url in (synth.ws_url, synth._http_url()):
        query = parse_qs(urlsplit(url).query)
        assert "callback" not in query and not urlsplit(url).fragment
        assert query["model"] == ["aura-2-x&callback=https://other.example#"]
        assert query["tag"] == ["a#b"]


async def test_a_deepgram_transcriber_model_cannot_add_query_parameters(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_AUTH_TOKEN", "k")
    transcriber = DeepgramTranscriber(
        telephony_provider="plivo", model="nova-3&callback=https://other.example#", language="en", stream=False
    )

    await transcriber.session.close()

    query = parse_qs(urlsplit(transcriber.api_url).query)
    assert "callback" not in query
    assert query["model"] == ["nova-3&callback=https://other.example#"]


def test_a_gemini_voice_model_cannot_choose_another_method():
    synth = GeminiSynthesizer.__new__(GeminiSynthesizer)
    synth.model = "x:predict?alt=sse#"

    parts = urlsplit(synth._endpoint("project/../other"))
    assert parts.path.endswith(":generateContent") and parts.path.count("/") == 9
    assert not parts.query and not parts.fragment
