"""Rime streams Mist v3 and Coda over /ws3; /ws2 serves only the retired mist and mistv2."""

from urllib.parse import parse_qs, urlsplit

import pytest

from bolna.synthesizer.rime_synthesizer import RimeSynthesizer


def _stream_url(model, **kwargs):
    synth = RimeSynthesizer(
        voice_id="astra", voice="astra", model=model, stream=True, caching=False, synthesizer_key="k", **kwargs
    )
    url = urlsplit(synth.ws_url)
    return url, {k: v[0] for k, v in parse_qs(url.query).items()}


@pytest.mark.parametrize("model", ["coda", "mistv3", "mist", "mistv2"])
def test_streams_over_ws3(model):
    url, _ = _stream_url(model)
    assert (url.scheme, url.netloc, url.path) == ("wss", "users-ws.rime.ai", "/ws3")


@pytest.mark.parametrize(
    ("model", "sent"), [("coda", "coda"), ("mistv3", "mistv3"), ("mist", "mistv3"), ("MistV2", "mistv3")]
)
def test_retired_models_stream_as_mistv3(model, sent):
    _, query = _stream_url(model)
    assert query["modelId"] == sent


def test_query_keeps_speaker_format_rate_and_time_scale():
    _, query = _stream_url("coda", sampling_rate=16000, time_scale_factor=1.2)
    assert query == {
        "speaker": "astra",
        "modelId": "coda",
        "audioFormat": "mulaw",
        "samplingRate": "16000",
        "timeScaleFactor": "1.2",
    }


def test_http_keeps_the_configured_model():
    synth = RimeSynthesizer(voice_id="astra", voice="astra", model="mistv2", caching=False, synthesizer_key="k")
    assert synth._http_payload("hi")["modelId"] == "mistv2"
