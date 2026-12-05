"""Outbound aiohttp sessions verify TLS against the certifi-backed trust store (#1228, #1230)."""

import ast
from pathlib import Path

from bolna.helpers.rag_service_client import RAGServiceClient
from bolna.helpers.ssl_context import get_ssl_context, tcp_connector

PACKAGE = Path(__file__).resolve().parent.parent / "bolna"


def _is_none(node):
    return isinstance(node, ast.Constant) and node.value is None


def _sessions_without_trust_store():
    """Every aiohttp.ClientSession(...) call whose connector is missing or may be None.

    Without a connector, aiohttp builds a default context that reads only the OS store.
    """
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name != "ClientSession":
                continue
            connector = next((kw.value for kw in node.keywords if kw.arg == "connector"), None)
            if (
                connector is None
                or _is_none(connector)
                or (isinstance(connector, ast.IfExp) and (_is_none(connector.body) or _is_none(connector.orelse)))
            ):
                found.append(f"{path.relative_to(PACKAGE.parent)}:{node.lineno}")
    return found


def test_every_client_session_is_given_a_connector():
    missing = _sessions_without_trust_store()
    assert not missing, (
        "aiohttp.ClientSession without a connector verifies against the OS store only; "
        "pass connector=tcp_connector() (or outbound_connector(url) for user-supplied URLs):\n" + "\n".join(missing)
    )


async def test_tcp_connector_uses_the_certifi_context():
    connector = tcp_connector()
    try:
        assert connector._ssl is get_ssl_context()
    finally:
        await connector.close()


async def test_rag_client_session_uses_the_certifi_context():
    async with RAGServiceClient("https://rag.example.test") as client:
        assert client.session.connector._ssl is get_ssl_context()
