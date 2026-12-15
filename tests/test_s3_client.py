"""bolna's S3 helpers share one client per event loop instead of making one per request."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from botocore.exceptions import ReadTimeoutError

from bolna.helpers import utils


@pytest.fixture(autouse=True)
def no_clients():
    utils._s3_clients.clear()
    yield
    utils._s3_clients.clear()


@pytest.mark.asyncio
async def test_concurrent_first_uses_share_one_client():
    client = object()
    opener = AsyncMock(return_value=client)
    with patch.object(utils, "_open_s3_client", opener):
        first = await asyncio.gather(*(utils.s3_client() for _ in range(5)))
        later = await utils.s3_client()
    assert first == [client] * 5 and later is client
    opener.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_open_is_retried_on_next_use():
    client = object()
    opener = AsyncMock(side_effect=[RuntimeError("no credentials"), client])
    with patch.object(utils, "_open_s3_client", opener):
        with pytest.raises(RuntimeError):
            await utils.s3_client()
        assert await utils.s3_client() is client
    assert opener.await_count == 2


@pytest.mark.asyncio
async def test_a_cancelled_open_is_retried_on_next_use():
    client = object()
    opener = AsyncMock(return_value=client)
    with patch.object(utils, "_open_s3_client", opener):
        utils._s3_clients[asyncio.get_running_loop()] = cancelled = asyncio.get_running_loop().create_future()
        cancelled.cancel()
        assert await utils.s3_client() is client
    opener.assert_awaited_once()


def test_each_event_loop_gets_its_own_client_and_closed_loops_are_dropped():
    opener = AsyncMock(side_effect=lambda: object())
    with patch.object(utils, "_open_s3_client", opener):
        first = asyncio.run(utils.s3_client())
        second = asyncio.run(utils.s3_client())
    assert first is not second
    assert len(utils._s3_clients) == 1


@pytest.mark.asyncio
async def test_get_s3_file_reads_through_the_shared_client():
    body = AsyncMock()
    body.__aenter__.return_value = body
    body.read.return_value = b"clip"
    client = AsyncMock()
    client.get_object.return_value = {"Body": body}
    with patch.object(utils, "_open_s3_client", AsyncMock(return_value=client)):
        assert await utils.get_s3_file("bucket", "a") == b"clip"
        assert await utils.get_s3_file("bucket", "b") == b"clip"
    assert [call.kwargs["Key"] for call in client.get_object.await_args_list] == ["a", "b"]
    assert body.__aexit__.await_count == 2


@pytest.mark.asyncio
async def test_a_closed_loop_s_client_is_dropped_while_this_loop_keeps_its_own():
    closed = asyncio.new_event_loop()
    closed.close()
    opener = AsyncMock(side_effect=lambda: object())
    with patch.object(utils, "_open_s3_client", opener):
        mine = await utils.s3_client()
        utils._s3_clients[closed] = asyncio.get_running_loop().create_future()
        assert await utils.s3_client() is mine
    assert list(utils._s3_clients) == [asyncio.get_running_loop()]


@pytest.mark.asyncio
async def test_an_error_reading_the_body_reads_as_missing():
    body = AsyncMock()
    body.__aenter__.return_value = body
    body.read.side_effect = ReadTimeoutError(endpoint_url="https://s3")
    client = AsyncMock()
    client.get_object.return_value = {"Body": body}
    with patch.object(utils, "_open_s3_client", AsyncMock(return_value=client)):
        assert await utils.get_s3_file("bucket", "a") is None
