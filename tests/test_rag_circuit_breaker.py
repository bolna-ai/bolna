"""A failing knowledge base must not hold up the conversation, nor switch retrieval off for others.

Every turn of a KB agent queries RAG before the LLM runs, so a failing query would add its timeout
to each turn. After a run of failures on one set of collections, the client stops querying that set
and returns an empty context, so the agent answers without it rather than leaving dead air. Other
collections keep being queried. Only failures to connect, which mean the service itself is down,
stop every query in the process. Recovery is probed by a single request, not by every concurrent
turn at once.
"""

import asyncio
import time

import aiohttp
from aiohttp.client_reqrep import ConnectionKey

from bolna.helpers.rag_service_client import COOLDOWN_SECONDS, FAILURE_THRESHOLD, RAGServiceClient, _Breaker

SLOW = ["kb-slow"]
HEALTHY = ["kb-healthy"]
ANSWER = {
    "documents": [{"text": "We open at nine.", "score": 0.91, "metadata": {"source": "faq"}}],
    "total_retrieved": 1,
    "query_time_ms": 120.0,
}


class _FakeResponse:
    def __init__(self, status=200, payload=None):
        self.status = status
        self._payload = payload or {}

    async def json(self):
        return self._payload

    async def text(self):
        return "error body"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


class _FakeSession:
    """Stands in for aiohttp.ClientSession: post() answers per set of collections."""

    def __init__(self, outcomes=None, default=None):
        self._outcomes = outcomes or {}
        self._default = default if default is not None else _FakeResponse(200, ANSWER)
        self.queried = []

    def post(self, *args, json=None, **kwargs):
        collections = tuple(json["collections"])
        self.queried.append(collections)
        outcome = self._outcomes.get(collections, self._default)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    async def close(self):
        pass


def _connection_refused():
    key = ConnectionKey("rag.invalid", 80, False, True, None, None, None, None)
    return aiohttp.ClientConnectorError(connection_key=key, os_error=ConnectionRefusedError("refused"))


def _client(session=None):
    client = RAGServiceClient("http://rag.invalid")
    client.session = session or _FakeSession()
    return client


def _open(at=None):
    return _Breaker(failures=FAILURE_THRESHOLD, last_failure_time=time.time() if at is None else at)


async def _query(client, collections):
    return await client.query_for_conversation("what are your hours", collections)


def test_a_fresh_breaker_admits():
    assert _Breaker().admits(time.time()) is True


def test_failures_below_the_threshold_do_not_open_the_breaker():
    assert _Breaker(failures=FAILURE_THRESHOLD - 1, last_failure_time=time.time()).admits(time.time()) is True


def test_the_breaker_opens_at_the_threshold():
    assert _open().admits(time.time()) is False


def test_the_breaker_admits_a_probe_after_the_cooldown():
    assert _open(at=time.time() - COOLDOWN_SECONDS - 1).admits(time.time()) is True


async def test_only_one_probe_gets_through():
    """Otherwise every concurrent turn retries the failing knowledge base at once."""
    session = _FakeSession({tuple(SLOW): asyncio.TimeoutError()})
    client = _client(session)
    client._knowledge_bases[frozenset(SLOW)] = _open(at=time.time() - COOLDOWN_SECONDS - 1)

    await _query(client, SLOW)
    await _query(client, SLOW)

    assert session.queried == [tuple(SLOW)]


async def test_repeated_timeouts_stop_queries_on_that_knowledge_base_only():
    session = _FakeSession({tuple(SLOW): asyncio.TimeoutError()})
    client = _client(session)

    for _ in range(FAILURE_THRESHOLD + 2):
        await _query(client, SLOW)
    response = await _query(client, HEALTHY)

    assert session.queried.count(tuple(SLOW)) == FAILURE_THRESHOLD
    assert [c.text for c in response.contexts] == ["We open at nine."]


async def test_an_error_in_a_200_counts_against_the_knowledge_base():
    failing = _FakeResponse(200, {"documents": [], "total_retrieved": 0, "error": "embedding failed"})
    client = _client(_FakeSession({tuple(SLOW): failing}))

    response = await _query(client, SLOW)

    assert response.contexts == []
    assert client._knowledge_bases[frozenset(SLOW)].failures == 1
    assert client._service.failures == 0


async def test_a_non_200_counts_against_the_knowledge_base():
    client = _client(_FakeSession({tuple(SLOW): _FakeResponse(503)}))

    response = await _query(client, SLOW)

    assert response.contexts == []
    assert client._knowledge_bases[frozenset(SLOW)].failures == 1


async def test_failures_to_connect_stop_queries_on_every_knowledge_base():
    session = _FakeSession(default=_connection_refused())
    client = _client(session)

    for _ in range(FAILURE_THRESHOLD):
        await _query(client, SLOW)
    await _query(client, HEALTHY)

    assert session.queried == [tuple(SLOW)] * FAILURE_THRESHOLD
    assert frozenset(SLOW) not in client._knowledge_bases


async def test_a_slow_probe_after_an_outage_does_not_keep_other_knowledge_bases_blocked():
    """The service answered the probe late rather than refusing it, so it is up again."""
    session = _FakeSession({tuple(SLOW): asyncio.TimeoutError()})
    client = _client(session)
    client._service = _open(at=time.time() - COOLDOWN_SECONDS - 1)

    await _query(client, SLOW)
    response = await _query(client, HEALTHY)

    assert [c.text for c in response.contexts] == ["We open at nine."]


async def test_a_success_closes_the_knowledge_base_breaker():
    client = _client()
    client._knowledge_bases[frozenset(SLOW)] = _Breaker(failures=FAILURE_THRESHOLD - 1, last_failure_time=time.time())

    response = await _query(client, SLOW)

    assert [c.text for c in response.contexts] == ["We open at nine."]
    assert response.contexts[0].score == 0.91
    assert response.total_results == 1
    assert frozenset(SLOW) not in client._knowledge_bases


async def test_the_breaker_is_keyed_on_the_set_of_collections_not_their_order():
    session = _FakeSession()
    client = _client(session)
    client._knowledge_bases[frozenset(["kb-a", "kb-b"])] = _open()

    response = await _query(client, ["kb-b", "kb-a"])

    assert response.contexts == []
    assert session.queried == []
