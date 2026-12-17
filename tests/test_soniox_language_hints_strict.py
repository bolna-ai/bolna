import asyncio

import pytest

from bolna.transcriber.soniox_transcriber import SonioxTranscriber


@pytest.mark.parametrize(
    "kwargs, hints, strict",
    [
        ({"language": "en", "language_hints_strict": True}, ["en"], True),
        ({"language": "en"}, ["en"], None),
        ({"language": "en", "language_hints_strict": False}, ["en"], None),
        ({"language": "en", "language_hints_strict": True, "language_hints": [""]}, None, None),
    ],
)
def test_soniox_sends_strict_hints_only_when_asked(kwargs, hints, strict):
    config = SonioxTranscriber("plivo", output_queue=asyncio.Queue(), **kwargs)._build_config()
    assert config.get("language_hints") == hints
    assert config.get("language_hints_strict") == strict
