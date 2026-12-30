"""Ending a Vobiz call deletes the call the media stream named, and only that call."""

from types import SimpleNamespace

import pytest

from bolna.input_handlers.telephony_providers import vobiz
from bolna.input_handlers.telephony_providers.vobiz import VobizInputHandler

AUTH_ID = "MA000000000000000001"
CALL_URL = f"https://api.vobiz.ai/api/v1/Account/{AUTH_ID}/Call/"


@pytest.fixture
def deleted(monkeypatch):
    """The URLs disconnect_stream sends a DELETE to."""
    urls = []

    def delete(url, **kwargs):
        urls.append(url)
        return SimpleNamespace(status_code=204, text="")

    monkeypatch.setattr(vobiz, "requests", SimpleNamespace(delete=delete))
    return urls


async def _disconnect(call_id):
    handler = VobizInputHandler(queues={}, auth_credentials={"auth_id": AUTH_ID, "auth_token": "test-auth-token"})
    handler.call_sid = call_id
    await handler.disconnect_stream()


@pytest.mark.parametrize(
    "call_id, path_segment",
    [
        ("00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000001"),
        ("call/1?a=b#c", "call%2F1%3Fa%3Db%23c"),
    ],
)
async def test_the_call_id_is_one_path_segment_of_the_delete_url(deleted, call_id, path_segment):
    await _disconnect(call_id)

    assert deleted == [f"{CALL_URL}{path_segment}/"]


@pytest.mark.parametrize("call_id", [None, ""])
async def test_no_delete_is_sent_without_a_call_id(deleted, call_id):
    await _disconnect(call_id)

    assert deleted == []
