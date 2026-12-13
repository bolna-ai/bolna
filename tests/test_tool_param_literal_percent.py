"""Guards the legacy ``%(name)s`` tool param template against literal percent signs.

A ``%`` that is not a placeholder ("10% off", "%20", "%Y-%m-%d") used to make the % operator
raise, so the tool call never went out. Placeholders and ``%%`` must still resolve exactly as
the % operator resolves them.
"""

import json

import pytest
from aiohttp import web

from bolna.helpers import function_calling_helpers as fch
from bolna.helpers.function_calling_helpers import prepare_api_request, trigger_api

LITERAL_PERCENT_PARAM = json.dumps(
    {
        "booking_id": "%(booking_id)s",
        "note": "10% off",
        "redirect": "https://example.com/a%20b",
        "date_format": "%Y-%m-%d",
    }
)


def test_literal_percent_signs_are_kept_and_placeholders_filled():
    prepared = prepare_api_request(LITERAL_PERCENT_PARAM, None, None, booking_id="B-42")

    assert prepared["api_params"] == {
        "booking_id": "B-42",
        "note": "10% off",
        "redirect": "https://example.com/a%20b",
        "date_format": "%Y-%m-%d",
    }


@pytest.mark.parametrize(
    "template, values",
    [
        ('{"name": "%(name)s"}', {"name": "Asha"}),
        ('{"count": %(count)d, "ratio": "%(ratio).2f"}', {"count": 3, "ratio": 0.456}),
        ('{"discount": "50%%", "name": "%(name)s"}', {"name": "Asha"}),
        ('{"slots": %(slots)s}', {"slots": json.dumps(["10:00", "11:00"])}),
        ('{"padded": "%(code)05d", "repr": "%(name)r"}', {"code": 42, "name": "Asha"}),
        ('{"same": "%(name)s and %(name)s"}', {"name": "Asha"}),
    ],
)
def test_templates_the_percent_operator_accepted_resolve_the_same(template, values):
    assert fch._fill_legacy_placeholders(template, values) == template % values


def test_a_missing_placeholder_value_still_raises_key_error():
    with pytest.raises(KeyError):
        prepare_api_request('{"name": "%(name)s"}', None, None)


@pytest.fixture
async def recording_server():
    received = []

    async def handle(request):
        received.append(await request.json())
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_post("/book", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "localhost", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    yield f"http://localhost:{port}/book", received
    await runner.cleanup()


async def test_tool_call_with_a_literal_percent_reaches_the_api(monkeypatch, recording_server):
    url, received = recording_server
    monkeypatch.setattr(fch, "_ALLOWLISTED_HOSTS", frozenset({"localhost"}))
    monkeypatch.setattr(fch, "convert_to_request_log", lambda *a, **k: None)

    result = await trigger_api(
        url,
        "post",
        LITERAL_PERCENT_PARAM,
        None,
        None,
        meta_info={},
        run_id=None,
        return_response_metadata=True,
        booking_id="B-42",
    )

    assert result["status_code"] == 200
    assert received == [
        {
            "booking_id": "B-42",
            "note": "10% off",
            "redirect": "https://example.com/a%20b",
            "date_format": "%Y-%m-%d",
        }
    ]
