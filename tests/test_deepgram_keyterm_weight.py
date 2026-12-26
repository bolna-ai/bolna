"""Deepgram keyterm (Nova-3, Flux) must receive plain terms without :weight suffixes.

The agent's keywords field uses `term:weight` syntax (e.g. `bolna:2`).  On Nova-2,
Deepgram's `keywords` parameter accepts weights.  On Nova-3 and Flux the same entries
go to `keyterm`, which takes plain terms only — sending `bolna:2` asks Deepgram to
boost the literal string "bolna:2" instead of the word "bolna".
"""

from urllib.parse import parse_qs, urlparse

from bolna.transcriber.deepgram_transcriber import DeepgramTranscriber


def _make(model, **kwargs):
    return DeepgramTranscriber(
        telephony_provider="twilio",
        model=model,
        language="en",
        stream=True,
        **kwargs,
    )


def _params(url):
    return parse_qs(urlparse(url).query, keep_blank_values=True)


def test_nova3_ws_keyterm_strips_weight():
    t = _make("nova-3-general", keywords="bolna:2, account number:3")
    p = _params(t._get_nova_ws_url())
    assert sorted(p["keyterm"]) == ["account number", "bolna"]


def test_nova2_ws_keywords_keeps_weight():
    t = _make("nova-2-general", keywords="bolna:2")
    p = _params(t._get_nova_ws_url())
    assert p["keywords"] == ["bolna:2"]


def test_flux_keyterm_strips_weight():
    t = _make("flux-general-en", keywords="bolna:2, 3:30 pm")
    p = _params(t._get_flux_ws_url())
    assert "bolna" in p["keyterm"]
    assert "3:30 pm" in p["keyterm"]


async def test_nova3_nonstreaming_keyterm_strips_weight():
    t = DeepgramTranscriber(
        telephony_provider="twilio",
        model="nova-3-general",
        language="en",
        stream=False,
        keywords="bolna:2",
    )
    assert "keyterm=bolna" in t.api_url
    assert "keyterm=bolna%3A2" not in t.api_url
