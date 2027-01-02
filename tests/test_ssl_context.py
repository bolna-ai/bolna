import ast
import datetime
import ipaddress
import pathlib
import ssl

import aiohttp
import certifi
import pytest
from aiohttp import web

from bolna.helpers import ssl_context, web_search

PACKAGE_ROOT = pathlib.Path(ssl_context.__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _fresh_context(monkeypatch):
    monkeypatch.setattr(ssl_context, "_ssl_context", None)


def test_context_trusts_certifi_roots():
    context = ssl_context.get_ssl_context()
    assert isinstance(context, ssl.SSLContext)
    certifi_ca_count = ssl.create_default_context(cafile=certifi.where()).cert_store_stats()["x509_ca"]
    assert context.cert_store_stats()["x509_ca"] >= certifi_ca_count


def test_plain_http_url_gets_no_context():
    assert ssl_context.get_ssl_context("ws://example.com") is None


async def test_tcp_connector_uses_shared_context():
    connector = ssl_context.tcp_connector()
    try:
        assert isinstance(connector, aiohttp.TCPConnector)
        assert connector._ssl is ssl_context.get_ssl_context()
    finally:
        await connector.close()


def _connector_problem(call: ast.Call) -> str | None:
    for kw in call.keywords:
        if kw.arg == "connector":
            value = kw.value
            if isinstance(value, ast.Constant) and value.value is None:
                return "passes connector=None"
            if isinstance(value, ast.IfExp) and any(
                isinstance(branch, ast.Constant) and branch.value is None for branch in (value.body, value.orelse)
            ):
                return "can pass connector=None"
            return None
    if any(kw.arg is None for kw in call.keywords):
        return "hides the connector behind **kwargs"
    return "has no connector"


def test_every_client_session_in_package_sets_a_connector():
    """A session without a connector verifies against the OS store only, which is what #1228 set out to stop."""
    offenders = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name != "ClientSession":
                continue
            problem = _connector_problem(node)
            if problem:
                offenders.append(f"{path.relative_to(PACKAGE_ROOT.parent)}:{node.lineno} {problem}")
    assert not offenders, "\n".join(offenders)


def test_every_websocket_connect_in_package_passes_ssl():
    """#1228 gave wss:// connects the shared context; later providers (S2S, Gemini STT) skipped it."""
    offenders = []
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (
                isinstance(func, ast.Attribute)
                and func.attr == "connect"
                and isinstance(func.value, ast.Name)
                and func.value.id == "websockets"
            ):
                continue
            if not any(kw.arg == "ssl" for kw in node.keywords):
                offenders.append(
                    f"{path.relative_to(PACKAGE_ROOT.parent)}:{node.lineno} websockets.connect without ssl="
                )
    assert not offenders, "\n".join(offenders)


def _issue_certs(tmp_path: pathlib.Path):
    """A throwaway root CA and a localhost server cert it signed. The OS store has never seen this CA."""
    x509 = pytest.importorskip("cryptography.x509")
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    now = datetime.datetime.now(datetime.timezone.utc)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "bolna-test-root")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_cert_sign=True,
                crl_sign=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    server_key = ec.generate_private_key(ec.SECP256R1())
    server_cert = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")]))
        .issuer_name(ca_name)
        .public_key(server_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
            critical=False,
        )
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    ca_file = tmp_path / "ca.pem"
    ca_file.write_bytes(ca_cert.public_bytes(serialization.Encoding.PEM))
    cert_file = tmp_path / "server.pem"
    cert_file.write_bytes(server_cert.public_bytes(serialization.Encoding.PEM))
    key_file = tmp_path / "server.key"
    key_file.write_bytes(
        server_key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
    )
    return ca_file, cert_file, key_file


@pytest.fixture
async def https_server_signed_by_certifi_only_root(tmp_path, monkeypatch):
    ca_file, cert_file, key_file = _issue_certs(tmp_path)
    # Stands in for a root that a current certifi bundle ships but a stale OS store lacks.
    monkeypatch.setattr(certifi, "where", lambda: str(ca_file))

    async def search(request):
        return web.json_response({"echo": await request.json()})

    app = web.Application()
    app.router.add_post("/search", search)
    runner = web.AppRunner(app)
    await runner.setup()
    server_ssl = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    server_ssl.load_cert_chain(cert_file, key_file)
    site = web.TCPSite(runner, "127.0.0.1", 0, ssl_context=server_ssl)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    try:
        yield f"https://localhost:{port}/search"
    finally:
        await runner.cleanup()


async def test_non_tool_session_completes_handshake_on_certifi_only_root(https_server_signed_by_certifi_only_root):
    url = https_server_signed_by_certifi_only_root

    # A bare session trusts the OS store alone, so it cannot verify this server.
    async with aiohttp.ClientSession() as bare:
        with pytest.raises(aiohttp.ClientConnectorCertificateError):
            await bare.post(url, json={})

    # Web search is neither a tool call nor a websocket, so #1228 did not reach it.
    result = await web_search._post_json(url, {}, {"query": "weather in pune"}, timeout_s=5)
    assert result == {"echo": {"query": "weather in pune"}}
