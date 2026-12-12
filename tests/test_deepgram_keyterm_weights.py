"""Deepgram's keyterm (Nova-3, Flux) takes plain terms: a `term:weight` entry, valid for Nova-2's keywords,
must reach it without the weight. Keywords keep the agent's own syntax."""

from urllib.parse import parse_qs, urlparse

import pytest

from bolna.transcriber.deepgram_transcriber import DeepgramTranscriber

KEYWORDS = "bolna:2, account number:3, 3:30 pm"


def _make(model, stream=True):
    return DeepgramTranscriber(telephony_provider="plivo", model=model, stream=stream, keywords=KEYWORDS)


def _query(url):
    return parse_qs(urlparse(url).query)


def test_nova3_stream_keyterms_drop_weights():
    assert _query(_make("nova-3")._get_nova_ws_url())["keyterm"] == ["bolna", "account number", "3:30 pm"]


def test_flux_keyterms_drop_weights():
    assert _query(_make("flux-general-en")._get_flux_ws_url())["keyterm"] == ["bolna", "account number", "3:30 pm"]


def test_nova2_keywords_keep_weights():
    assert _query(_make("nova-2")._get_nova_ws_url())["keywords"] == ["bolna:2", "account number:3", "3:30 pm"]


@pytest.mark.parametrize(
    "model, param, expected",
    [
        ("nova-3", "keyterm", ["bolna", "account number", "3:30 pm"]),
        ("nova-2", "keywords", ["bolna:2", "account number:3", "3:30 pm"]),
    ],
)
async def test_http_url_keyword_params(model, param, expected):
    transcriber = _make(model, stream=False)
    try:
        assert _query(transcriber.api_url)[param] == expected
    finally:
        await transcriber.session.close()
