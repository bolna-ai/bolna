"""Tests for the shared certifi-backed SSL context and aiohttp TCPConnector helper."""

import ast
import ssl
from pathlib import Path

import aiohttp

from bolna.helpers.ssl_context import get_ssl_context, tcp_connector

BOLNA_ROOT = Path(__file__).resolve().parent.parent / "bolna"


def test_get_ssl_context_returns_singleton_for_default_and_wss():
    ctx_default = get_ssl_context()
    ctx_wss = get_ssl_context("wss://api.example.com/stream")
    assert isinstance(ctx_default, ssl.SSLContext)
    assert ctx_default is ctx_wss
    assert ctx_default.cert_store_stats()["x509_ca"] > 0


def test_get_ssl_context_returns_none_for_non_wss_url():
    assert get_ssl_context("ws://localhost:8000/ws") is None
    assert get_ssl_context("http://example.com") is None


async def test_tcp_connector_uses_shared_ssl_context():
    connector = tcp_connector()
    try:
        assert isinstance(connector, aiohttp.TCPConnector)
        assert connector._ssl is get_ssl_context()
    finally:
        await connector.close()


async def test_tcp_connector_forwards_kwargs_and_allows_ssl_override():
    custom_ctx = ssl.create_default_context()
    connector = tcp_connector(limit=12, ssl=custom_ctx)
    try:
        assert connector.limit == 12
        assert connector._ssl is custom_ctx
    finally:
        await connector.close()


def _is_none_expr(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and node.value is None:
        return True
    if isinstance(node, ast.IfExp):
        return _is_none_expr(node.body) or _is_none_expr(node.orelse)
    return False


def test_no_bare_aiohttp_client_session():
    """Every aiohttp.ClientSession call in bolna/ must pass a non-None connector."""
    violations: list[str] = []
    for path in sorted(BOLNA_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(BOLNA_ROOT.parent).as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            is_client_session = (isinstance(fn, ast.Attribute) and fn.attr == "ClientSession") or (
                isinstance(fn, ast.Name) and fn.id == "ClientSession"
            )
            if not is_client_session:
                continue
            connector_kw = next((kw for kw in node.keywords if kw.arg == "connector"), None)
            if connector_kw is None:
                violations.append(f"{rel}:{node.lineno}: aiohttp.ClientSession() missing connector=")
            elif _is_none_expr(connector_kw.value):
                violations.append(f"{rel}:{node.lineno}: aiohttp.ClientSession() can pass connector=None")

    assert not violations, "Found bare aiohttp.ClientSession calls:\n" + "\n".join(violations)
