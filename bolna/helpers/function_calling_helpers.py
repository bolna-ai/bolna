import asyncio
import copy
import errno
import ipaddress
import json
import os
import re
import socket
from urllib.parse import parse_qsl, quote, urlsplit, urlunsplit

import aiohttp
import httpcore
import httpx
from yarl import URL
from bolna.constants import NO_API_KEY
from bolna.helpers.json_template import fill_json_template
from bolna.helpers.limits import MAX_RESPONSE_BYTES, describe_bytes
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.ssl_context import get_ssl_context
from bolna.enums import LogComponent, LogDirection
from bolna.helpers.utils import SERVER_OWNED_CALL_IDENTIFIERS, convert_to_request_log, format_error_message

logger = configure_logger(__name__)

# Ids the server holds for every call; a tool request gets the call's own, never the model's.
CALL_ID_ARGUMENTS = ("execution_id", *sorted(SERVER_OWNED_CALL_IDENTIFIERS))

ALLOWED_URL_SCHEMES = ("http", "https")

# Hosts in BOLNA_TOOL_URL_HOST_ALLOWLIST (comma-separated) bypass the SSRF block,
# for deployments that legitimately call an internal endpoint from a tool.
_ALLOWLISTED_HOSTS = frozenset(
    h.strip().lower() for h in os.getenv("BOLNA_TOOL_URL_HOST_ALLOWLIST", "").split(",") if h.strip()
)


def _parse_blocked_networks(cidrs):
    networks = []
    for cidr in filter(None, (c.strip() for c in cidrs.split(","))):
        try:
            networks.append(ipaddress.ip_network(cidr, strict=False))
        except ValueError:
            logger.error(f"Ignoring invalid OUTBOUND_BLOCKED_CIDRS entry {cidr!r}")
    return tuple(networks)


def _own_network():
    """The /16 around this host's own IPv4 address when that address counts as public, else nothing."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))  # a UDP connect only picks the source address; nothing is sent
            address = probe.getsockname()[0]
    except OSError:
        return ()
    if not ipaddress.ip_address(address).is_global:
        return ()
    # shortcut: /16 is a guess, since a container often sees its own address as a /32; set the variable if it is wrong.
    network = ipaddress.ip_network(f"{address}/16", strict=False)
    logger.warning(f"OUTBOUND_BLOCKED_CIDRS is not set; blocking outbound requests to this host's network {network}")
    return (network,)


# Comma-separated CIDRs treated as internal on top of the non-public ranges. They replace the default, which is
# this host's own network: an internal network can be numbered from public address space.
_BLOCKED_NETWORKS = _parse_blocked_networks(os.getenv("OUTBOUND_BLOCKED_CIDRS", "")) or _own_network()


class SSRFError(ValueError):
    """Raised when an outbound request targets a non-public address or a blocked domain."""


_URL_CREDENTIALS = re.compile(r"//[^/?#@]*@")
_URL_ORIGIN = re.compile(r"[^/?#]*(?://[^/?#]*)?")
_HIDDEN_PATH = "/..."


def redacted_url(url, keep_path=False):
    """URL with query values, any user:password and the path dropped: a tool's key can sit in any of them.

    A Slack incoming webhook carries its key in the path. keep_path is only for the call's request log,
    where the customer reads which of their endpoints failed.
    """
    try:
        parts = urlsplit(str(url or ""))
    except ValueError:
        url = _URL_CREDENTIALS.sub("//", str(url).partition("?")[0])
        return url if keep_path else _URL_ORIGIN.match(url).group(0) + _HIDDEN_PATH
    path = parts.path if keep_path or parts.path in ("", "/") else _HIDDEN_PATH
    if not parts.query and "@" not in parts.netloc and path == parts.path:
        return url
    names = ",".join(sorted({k for k, _ in parse_qsl(parts.query, keep_blank_values=True)}))
    query = f"redacted={names}" if parts.query else ""
    return urlunsplit((parts.scheme, parts.netloc.rpartition("@")[2], path, query, ""))


_URL_IN_TEXT = re.compile(r"\b(?:https?|wss?)://[^\s'\"<>]+", re.IGNORECASE)


def redact_urls(text, keep_path=False):
    """Text with every URL in it passed through redacted_url: an HTTP client's error often quotes the request URL."""
    return _URL_IN_TEXT.sub(lambda match: redacted_url(match.group(0), keep_path), str(text))


class ResponseTooLarge(Exception):
    """Raised when a response body passes its size limit."""


async def read_response_text(response):
    """The body as response.text() decodes it, refused once it passes MAX_RESPONSE_BYTES decompressed."""
    max_bytes = MAX_RESPONSE_BYTES.current()
    body = bytearray()
    async for chunk in response.content.iter_any():
        body += chunk
        if len(body) > max_bytes:
            MAX_RESPONSE_BYTES.exceeded(len(body), redacted_url(response.url))
            raise ResponseTooLarge(f"the response is larger than {describe_bytes(max_bytes)}")
    try:
        encoding = response.get_encoding()
    except RuntimeError:
        # No charset was declared and the body is not JSON: aiohttp's own fallback is UTF-8.
        encoding = "utf-8"
    return body.decode(encoding)


def header_names(headers):
    """Header keys only: the values carry the tool's bearer token."""
    return sorted(headers or {})


def field_names(body):
    """A body's top-level keys only: the values are what a caller said or what a customer's system holds."""
    return sorted(body, key=str) if isinstance(body, dict) else type(body).__name__


def tool_names(custom_tools):
    """Tool names only: every tools_params entry carries that tool's api_token and headers."""
    return sorted((custom_tools or {}).get("tools_params") or {})


# Custom tool names carry this prefix; a model may call one without it.
CUSTOM_TOOL_PREFIX = "custom_task_"


def resolve_tool_name(name, tools_params):
    """Return the tools_params key a model-emitted tool name refers to.

    An exact key wins. Otherwise the name is matched with surrounding whitespace and any
    namespace removed, with or without the custom tool prefix, then ignoring case. If no
    single key matches, the name is returned unchanged.
    """
    if not name or not tools_params or name in tools_params:
        return name
    bare = name.strip().rsplit(".", 1)[-1]
    candidates = (bare, CUSTOM_TOOL_PREFIX + bare)
    resolved = next((candidate for candidate in candidates if candidate in tools_params), None)
    if resolved is None:
        wanted = {candidate.lower() for candidate in candidates}
        matches = [key for key in tools_params if key.lower() in wanted]
        if len(matches) != 1:
            return name
        resolved = matches[0]
    logger.warning(f"Model called tool {name!r}; resolved to configured tool {resolved!r}")
    return resolved


def declared_parameters(tools, name):
    """The argument names the named tool's schema offers the model."""
    for tool in json.loads(tools) if isinstance(tools, str) else tools or []:
        spec = tool.get("function", tool) if isinstance(tool, dict) else {}
        if spec.get("name") == name:
            return set((spec.get("parameters") or {}).get("properties") or {})
    return set()


def dispatchable_tool_names(tools, tools_params):
    """The configured tools a turn's tool list offers, whether its entries are nested under "function" or flat."""
    specs = (tool.get("function", tool) for tool in tools or [] if isinstance(tool, dict))
    offered = {resolve_tool_name(spec.get("name"), tools_params) for spec in specs if isinstance(spec, dict)}
    return offered & (tools_params or {}).keys()


def with_own_call_ids(arguments, param, own_id):
    """The model's arguments with each call id they or the tool's request name set to `own_id(name)`, or ""."""
    request = str(param)
    named = [name for name in CALL_ID_ARGUMENTS if name in arguments or name in request]
    if not named:
        return arguments
    own = {name: own_id(name) or "" for name in named}
    replaced = sorted(name for name in named if name in arguments and arguments[name] != own[name])
    if replaced:
        logger.warning(f"Replacing call ids the model wrote with the call's own: {replaced}")
    return {**arguments, **own}


def strip_server_owned_ids(tools):
    """Drop server-owned ids (call_sid/stream_sid) from each tool schema so the model can't echo them."""
    cleaned = []
    for tool in tools:
        spec = tool.get("function", tool) if isinstance(tool, dict) else None
        params = spec.get("parameters") if isinstance(spec, dict) else None
        props = params.get("properties") if isinstance(params, dict) else None
        if not isinstance(props, dict) or not SERVER_OWNED_CALL_IDENTIFIERS & props.keys():
            cleaned.append(tool)
            continue
        tool = copy.deepcopy(tool)
        params = tool.get("function", tool)["parameters"]
        for key in SERVER_OWNED_CALL_IDENTIFIERS:
            params["properties"].pop(key, None)
            if isinstance(params.get("required"), list) and key in params["required"]:
                params["required"].remove(key)
        cleaned.append(tool)
    return cleaned


def record_unresolved_tool_call(name, meta_info, model):
    """Log a dropped tool call that names no tool offered this turn and record it as a non-fatal LLM error."""
    logger.warning(f"Model called tool {name!r}, which is not a tool offered this turn; dropping the call")
    if isinstance(meta_info, dict):
        meta_info.setdefault("_non_fatal_errors", []).append(
            {"error_type": "unresolved_tool_call", "error": name, "model": model}
        )


def _is_disallowed_ip(ip):
    """True if ``ip`` (an ``ipaddress`` object) is not safe to connect to."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    # ``is_global`` is the authoritative "publicly routable" check; the explicit
    # flags are belt-and-suspenders across Python/ipaddress versions.
    return (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local  # 169.254.0.0/16 (AWS/GCP metadata) and fe80::/10
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
        or any(ip in network for network in _BLOCKED_NETWORKS)
    )


async def _ipv4_first(lookup):
    """Resolve IPv4 first and IPv6 only for a host with no IPv4 address. A combined lookup waits on the AAAA
    answer, and a nameserver that never sends one stalls every lookup until the resolver times out."""
    try:
        return await lookup(socket.AF_INET)
    except OSError:
        return await lookup(socket.AF_INET6)


class _IPv4FirstResolver(aiohttp.ThreadedResolver):
    """aiohttp resolver that applies ``_ipv4_first`` to the connector's family-agnostic lookups."""

    async def resolve(self, host, port=0, family=socket.AF_INET):
        resolve = super().resolve
        if family != socket.AF_UNSPEC:
            return await resolve(host, port, family)
        return await _ipv4_first(lambda ip_family: resolve(host, port, ip_family))


def _guarded_socket(addr_info):
    """aiohttp socket factory that refuses to dial a disallowed address."""
    family, type_, proto, _, sockaddr = addr_info
    if _is_disallowed_ip(ipaddress.ip_address(sockaddr[0])):
        logger.warning(f"Blocked outbound connection to non-public address {sockaddr[0]}")
        # aiohttp's connect error names the host and this reason, never the resolved address.
        raise OSError(errno.EACCES, "blocked by outbound URL policy")
    return socket.socket(family=family, type=type_, proto=proto)


def outbound_connector(url):
    """Connector that checks the address it dials, so DNS changed after the pre-flight check cannot
    reach an internal host. An allowlisted host skips the address check."""
    host = (urlsplit(url).hostname or "").lower()
    if host in _ALLOWLISTED_HOSTS:
        return aiohttp.TCPConnector(resolver=_IPv4FirstResolver(), ssl=get_ssl_context())
    return aiohttp.TCPConnector(resolver=_IPv4FirstResolver(), socket_factory=_guarded_socket, ssl=get_ssl_context())


_HAPPY_EYEBALLS_DELAY_S = 0.25


class _GuardedNetworkBackend(httpcore.AsyncNetworkBackend):
    """Resolves the host itself and dials only an allowed address; TLS still verifies the requested hostname."""

    def __init__(self, inner):
        self._inner = inner

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        options = {"timeout": timeout, "local_address": local_address, "socket_options": socket_options}
        try:
            loop = asyncio.get_running_loop()
            infos = await asyncio.wait_for(
                _ipv4_first(lambda family: loop.getaddrinfo(host, port, family=family, type=socket.SOCK_STREAM)),
                timeout,
            )
        except asyncio.TimeoutError:
            raise httpcore.ConnectTimeout(f"Timed out resolving {host}") from None
        except OSError as e:
            raise httpcore.ConnectError(f"Could not resolve {host}: {e}") from None
        addresses = list(dict.fromkeys(info[4][0] for info in infos))
        if host.lower() in _ALLOWLISTED_HOSTS:
            return await self._connect_first(addresses, port, options)
        allowed = [address for address in addresses if not _is_disallowed_ip(ipaddress.ip_address(address))]
        if not allowed:
            logger.warning(f"Blocked outbound connection to {host}, which resolves to non-public {addresses}")
            raise httpcore.ConnectError("blocked by outbound URL policy")
        return await self._connect_first(allowed, port, options)

    async def _connect_first(self, addresses, port, options):
        """Happy eyeballs: stagger the attempts, keep the first connection and close the rest."""
        pending, winner, error = set(), None, None
        try:
            for index, address in enumerate(addresses):
                pending.add(asyncio.create_task(self._inner.connect_tcp(address, port, **options)))
                more = index < len(addresses) - 1
                while pending:
                    done, pending = await asyncio.wait(
                        pending, timeout=_HAPPY_EYEBALLS_DELAY_S if more else None, return_when=asyncio.FIRST_COMPLETED
                    )
                    for attempt in done:
                        if attempt.exception() is not None:
                            error = attempt.exception()
                        elif winner is None:
                            winner = attempt.result()
                        else:
                            await attempt.result().aclose()
                    if winner is not None:
                        return winner
                    if more:
                        break
            raise error
        finally:
            for attempt in pending:
                attempt.cancel()

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise httpcore.ConnectError("blocked by outbound URL policy")

    async def sleep(self, seconds):
        await self._inner.sleep(seconds)


def guarded_transport(**kwargs):
    """httpx counterpart of ``outbound_connector``, for clients that call a customer-supplied base_url."""
    transport = httpx.AsyncHTTPTransport(**kwargs)
    # httpx exposes no network-backend option; fail closed if its pool stops looking like this.
    pool = getattr(transport, "_pool", None)
    if not isinstance(getattr(pool, "_network_backend", None), httpcore.AsyncNetworkBackend):
        raise RuntimeError("Cannot guard outbound connections with this httpx version")
    pool._network_backend = _GuardedNetworkBackend(pool._network_backend)
    return transport


# Special-use names that only ever reach an internal host. ".invalid" is left to DNS: it is the
# reserved placeholder name, and integrations save it before they know the real URL.
_NON_PUBLIC_SUFFIXES = (".localhost", ".local", ".internal")
_HOSTNAME = re.compile(r"[a-z0-9_-]+(\.[a-z0-9_-]+)*\.?")


def _dialed_host(host):
    """The host as an HTTP client dials it: IDNA-encoded and lower-cased, so look-alike dots such as U+3002
    are already dots. Raises ``SSRFError`` for a host no client could dial."""
    if ":" in host:
        return host.lower()
    try:
        dialed = host.encode("idna").decode("ascii").lower()
    except UnicodeError:
        raise SSRFError(f"Request URL host {host!r} is not a valid hostname") from None
    if not _HOSTNAME.fullmatch(dialed):
        raise SSRFError(f"Request URL host {host!r} is not a valid hostname")
    return dialed


def _parse_blocked_domains(domains):
    suffixes = []
    for entry in filter(None, (d.strip() for d in domains.split(","))):
        try:
            name = _dialed_host(entry.lstrip("*."))
        except SSRFError:
            name = ""
        if _HOSTNAME.fullmatch(name):
            suffixes.append(f".{name.rstrip('.')}")
        else:
            logger.error(f"Ignoring invalid OUTBOUND_BLOCKED_DOMAINS entry {entry!r}")
    return tuple(suffixes)


# Comma-separated public domains to refuse, each with its subdomains.
_BLOCKED_DOMAINS = _parse_blocked_domains(os.getenv("OUTBOUND_BLOCKED_DOMAINS", ""))


def is_blocked_domain(host):
    """Whether the host, as clients dial it, is in OUTBOUND_BLOCKED_DOMAINS or under a domain that is."""
    return f".{host.rstrip('.').lower()}".endswith(_BLOCKED_DOMAINS)


def _literal_ip(host):
    """The address a host names directly, including legacy IPv4 forms such as 127.1 or 2130706433."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:
        return ipaddress.ip_address(socket.inet_aton(host))
    except OSError:
        return None


def check_outbound_url(url):
    """The DNS-free half of the SSRF guard, also run when a URL is saved.

    Raises ``SSRFError`` for a URL that is blocked whatever its host resolves to: a non-http(s)
    scheme, a malformed URL, a missing or undialable host, an invalid port, a non-public IP literal, a
    name that can only reach an internal host, or a domain in OUTBOUND_BLOCKED_DOMAINS. Returns
    ``(host, port)``, the host as clients dial it, when it still has to be resolved, else ``None``.
    """
    if not isinstance(url, str) or not url.strip():
        raise SSRFError("Missing or invalid request URL")

    try:
        parsed = urlsplit(url.strip())
    except ValueError:
        raise SSRFError("Request URL is malformed") from None
    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_URL_SCHEMES:
        raise SSRFError(f"Blocked URL scheme {scheme!r}; only http/https are allowed")

    if not parsed.hostname:
        raise SSRFError("Request URL has no host")

    try:
        port = parsed.port
    except ValueError:
        raise SSRFError("Request URL has an invalid port")

    host = _dialed_host(parsed.hostname)
    if host in _ALLOWLISTED_HOSTS:
        return None

    ip = _literal_ip(host)
    if ip is not None:
        if _is_disallowed_ip(ip):
            raise SSRFError(f"Blocked request to non-public address {host}")
        return None

    name = host.rstrip(".")
    if "." not in name or name.endswith(_NON_PUBLIC_SUFFIXES):
        raise SSRFError(f"Host {host!r} is not a public domain name")
    if is_blocked_domain(name):
        raise SSRFError(f"Host {host!r} is on a blocked domain")
    return host, port


async def validate_outbound_url(url):
    """SSRF guard for user-supplied URLs, run before the request.

    Runs ``check_outbound_url``, then rejects a host that resolves to a non-public address
    (loopback, RFC-1918, link-local incl. the 169.254.169.254 cloud metadata endpoint, reserved,
    etc.) or into OUTBOUND_BLOCKED_CIDRS. Raises ``SSRFError`` on a blocked URL. Pair it with
    ``outbound_connector``, which repeats the check on the address actually dialed.
    """
    target = check_outbound_url(url)
    if target is None:
        return
    host, port = target

    loop = asyncio.get_running_loop()
    try:
        infos = await asyncio.wait_for(
            _ipv4_first(lambda family: loop.getaddrinfo(host, port, family=family, type=socket.SOCK_STREAM)),
            timeout=5,
        )
    except asyncio.TimeoutError:
        raise SSRFError(f"DNS resolution for host {host!r} timed out")
    except socket.gaierror as exc:
        raise SSRFError(f"Could not resolve host {host!r}: {exc}")

    for info in infos:
        addr = info[4][0]
        try:
            ip = ipaddress.ip_address(addr)
        except ValueError:
            raise SSRFError(f"Could not validate resolved address {addr!r} for host {host!r}")
        if _is_disallowed_ip(ip):
            raise SSRFError(f"Blocked request to non-public address {addr} (resolved from {host})")


def _origin(url):
    """(scheme, host, port) an HTTP client dials for a URL, or None when it names no host."""
    try:
        parsed = httpx.URL(url.strip())
    except (httpx.InvalidURL, AttributeError, TypeError):
        return None
    if not parsed.host:
        return None
    return parsed.scheme, parsed.host, parsed.port or {"https": 443, "http": 80}.get(parsed.scheme)


def environment_key(key, url, *own_urls):
    """``key`` from the environment when ``url`` is unset or on the origin of one of ``own_urls``, else the placeholder."""
    if not url:
        return key
    origin = _origin(url)
    if origin is not None and origin in {_origin(own) for own in own_urls if own}:
        return key
    return NO_API_KEY


async def guard_llm_base_url(base_url):
    """Validate a customer-supplied LLM base_url, raising with the resolved address scrubbed."""
    if not base_url:
        return
    try:
        await validate_outbound_url(base_url)
    except SSRFError as e:
        logger.warning(f"Blocked custom LLM base_url: {e}")
        raise SSRFError("Blocked outbound request to a non-public LLM endpoint") from None


def _contains_var_markers(obj):
    """
    Check if object contains any {"$var": ...} markers.

    Args:
        obj: JSON object (dict, list, or primitive)

    Returns:
        True if $var markers are found, False otherwise
    """
    if isinstance(obj, dict):
        if "$var" in obj:
            return True
        return any(_contains_var_markers(v) for v in obj.values())
    elif isinstance(obj, list):
        return any(_contains_var_markers(item) for item in obj)
    return False


def substitute_var_markers(obj, values):
    """
    Recursively substitute {"$var": "name"} markers with actual values.

    This provides type-safe JSON substitution where arrays remain arrays
    and objects remain objects, without string manipulation.

    Args:
        obj: JSON object (dict, list, or primitive)
        values: dict of variable names to values

    Returns:
        Object with markers replaced by actual values

    Example:
        obj = {"products": {"$var": "products"}, "static": "value"}
        values = {"products": [{"code": "123"}]}
        result = {"products": [{"code": "123"}], "static": "value"}
    """
    if isinstance(obj, dict):
        # Check if this is a $var marker
        if len(obj) == 1 and "$var" in obj:
            var_name = obj["$var"]
            if var_name in values:
                return values[var_name]
            else:
                # Keep marker if no value provided (for debugging)
                logger.warning(f"No value provided for $var marker: {var_name}")
                return obj
        # Recursively process dict values
        return {k: substitute_var_markers(v, values) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [substitute_var_markers(item, values) for item in obj]
    else:
        return obj  # Primitives returned as-is


def prepare_api_request(param, api_token, headers_data, arguments=None, **kwargs):
    """The request a tool sends: `param` filled from `arguments`, a dict so that an argument may carry any name."""
    kwargs = {**kwargs, **(arguments or {})}
    request_body, api_params = None, None
    if param:
        # NEW FORMAT: Check for $var markers (type-safe JSON substitution)
        if isinstance(param, dict) and _contains_var_markers(param):
            api_params = substitute_var_markers(param, kwargs)
            request_body = json.dumps(api_params)
            logger.info("Using $var marker substitution for param")
        else:
            # LEGACY FORMAT: String template with %(field)s placeholders
            if isinstance(param, dict):
                param = json.dumps(param)

            request_body = fill_json_template(param, kwargs)
            api_params = json.loads(request_body)

    headers = {"Content-Type": "application/json"}
    content_type = "json"
    if api_token:
        headers["Authorization"] = api_token

    if headers_data and isinstance(headers_data, dict):
        for k, v in headers_data.items():
            headers[k] = v

    if headers.get("Content-Type").lower().startswith("application/x-www-form-urlencoded"):
        content_type = "form"

    return {
        "request_body": request_body,
        "api_params": api_params,
        "headers": headers,
        "content_type": content_type,
    }


def build_get_url(url, api_params):
    """Assemble the final GET URL, treating the base url as already in wire form.

    The base url is sent verbatim (encoded=True) so a pre-encoded value such as a nested
    callback URL (e.g. an Ozonetel appURL) keeps its %3F/%3A/%2F instead of being decoded
    to a literal ?/:/ that receivers truncate at. Param values are percent-encoded once and
    appended, so plain values are unchanged and any param that is itself a URL is encoded
    correctly rather than left with a query-splitting literal '?'.
    """
    final_url = url
    if api_params:
        sep = "&" if "?" in url else "?"
        final_url = (
            url + sep + "&".join(f"{quote(str(k), safe='')}={quote(str(v), safe='')}" for k, v in api_params.items())
        )
    return URL(final_url, encoded=True)


async def trigger_api(
    url,
    method,
    param,
    api_token,
    headers_data,
    meta_info,
    run_id,
    return_response_metadata=False,
    called_fun=None,
    arguments=None,
    **kwargs,
):
    timeout_seconds = 10
    try:
        await validate_outbound_url(url)
        prepared_request = prepare_api_request(
            param, api_token, headers_data, arguments={**kwargs, **(arguments or {})}
        )
        request_body = prepared_request["request_body"]
        api_params = prepared_request["api_params"]
        headers = prepared_request["headers"]
        content_type = prepared_request["content_type"]
        convert_to_request_log(
            request_body,
            meta_info,
            None,
            LogComponent.FUNCTION_CALL,
            direction=LogDirection.REQUEST,
            is_cached=False,
            run_id=run_id,
            tool_name=called_fun,
        )
        async with aiohttp.ClientSession(
            connector=outbound_connector(url), timeout=aiohttp.ClientTimeout(total=timeout_seconds)
        ) as session:
            response = None
            response_text = None
            if method.lower() == "get":
                get_url = build_get_url(url, api_params)
                logger.info(
                    "Sending request fields=%s, %s, header_keys=%s",
                    field_names(api_params),
                    redacted_url(url),
                    header_names(headers),
                )
                # allow_redirects=False: the URL is validated pre-flight, but a redirect
                # hop is not re-validated and would reopen the SSRF path (e.g. 302 -> IMDS).
                async with session.get(get_url, headers=headers, allow_redirects=False) as response:
                    response_text = await read_response_text(response)
            elif method.lower() == "post":
                logger.info(
                    "Sending request fields=%s, %s, header_keys=%s",
                    field_names(api_params),
                    redacted_url(url),
                    header_names(headers),
                )
                if content_type == "json":
                    async with session.post(url, json=api_params, headers=headers, allow_redirects=False) as response:
                        response_text = await read_response_text(response)
                elif content_type == "form":
                    normalized_api_params = normalize_for_form(api_params)
                    async with session.post(
                        url, data=normalized_api_params, headers=headers, allow_redirects=False
                    ) as response:
                        response_text = await read_response_text(response)
                else:
                    raise ValueError(
                        f"Unsupported Content-Type for POST: {headers.get('Content-Type')!r}. "
                        "Only 'application/json' and 'application/x-www-form-urlencoded' are supported."
                    )
            else:
                raise ValueError(f"Unsupported HTTP method: {method!r}. Only 'GET' and 'POST' are supported.")

            if response is not None:
                logger.info("Final URL: %s", redacted_url(response.url))

            if return_response_metadata:
                return {
                    "status_code": response.status if response is not None else None,
                    "body": response_text if response_text is not None else "",
                    "content_type": response.headers.get("Content-Type") if response is not None else None,
                }

            return response_text if response_text is not None else ""
    except SSRFError as e:
        # Log the full reason server-side, but return a generic message: the resolved
        # IP/host in the SSRFError text would otherwise flow back to the LLM and hand a
        # non-blind SSRF probe the exact internal address it was trying to discover.
        logger.warning(f"Blocked outbound request to {redacted_url(url)}: {e}")
        message = "ERROR CALLING API: request blocked by outbound URL policy"
        if run_id:
            convert_to_request_log(
                format_error_message(
                    "function_call", redacted_url(url, keep_path=True), "blocked by outbound URL policy"
                ),
                meta_info,
                model=None,
                component=LogComponent.WARNING,
                direction=LogDirection.WARNING,
                is_cached=False,
                run_id=run_id,
                tool_name=called_fun,
            )
        if return_response_metadata:
            return {
                "status_code": None,
                "body": message,
                "content_type": None,
                "error": "blocked by outbound URL policy",
            }
        return message
    except asyncio.TimeoutError:
        message = f"ERROR CALLING API: Request timed out after {timeout_seconds} seconds"
        logger.debug(f"Request to {redacted_url(url)} timed out after {timeout_seconds} seconds")
        if run_id:
            convert_to_request_log(
                format_error_message(
                    "function_call", redacted_url(url, keep_path=True), f"Timed out after {timeout_seconds} seconds"
                ),
                meta_info,
                model=None,
                component=LogComponent.WARNING,
                direction=LogDirection.WARNING,
                is_cached=False,
                run_id=run_id,
                tool_name=called_fun,
            )
        if return_response_metadata:
            return {
                "status_code": None,
                "body": message,
                "content_type": None,
                "error": f"Timed out after {timeout_seconds} seconds",
            }
        return message
    except Exception as e:
        error = redact_urls(e, keep_path=True)
        message = f"ERROR CALLING API: Please check your API: {error}"
        logger.debug("ERROR CALLING API: Please check your API: %s", redact_urls(e))
        if run_id:
            convert_to_request_log(
                format_error_message("function_call", redacted_url(url, keep_path=True), error),
                meta_info,
                model=None,
                component=LogComponent.WARNING,
                direction=LogDirection.WARNING,
                is_cached=False,
                run_id=run_id,
                tool_name=called_fun,
            )
        if return_response_metadata:
            return {
                "status_code": None,
                "body": message,
                "content_type": None,
                "error": error,
            }
        return message


async def computed_api_response(response):
    get_res_keys, get_res_values = None, None
    try:
        get_res_keys = list(json.loads(response).keys())
        get_res_values = list(json.loads(response).values())
    except Exception as e:
        pass

    return get_res_keys, get_res_values


def normalize_for_form(data: dict) -> dict:
    return {k: json.dumps(v) if isinstance(v, (dict, list)) else str(v) for k, v in data.items()}
