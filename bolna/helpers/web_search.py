import asyncio
import json
import os
from dataclasses import dataclass
from urllib.parse import urlparse

import aiohttp
from openai import AsyncOpenAI

from bolna.constants import default_reasoning_effort, is_reasoning_model
from bolna.enums import ReasoningEffort
from bolna.helpers.logger_config import configure_logger
from bolna.llms.http_client_pool import get_shared_http_client

logger = configure_logger(__name__)

SEARCH_UNAVAILABLE = json.dumps({"status": "error", "message": "Search is unavailable right now."})
NO_RESULTS = json.dumps({"status": "success", "message": "The search returned no results."})

FIRECRAWL_SEARCH_URL = "https://api.firecrawl.dev/v2/search"
EXA_SEARCH_URL = "https://api.exa.ai/search"
PARALLEL_SEARCH_URL = "https://api.parallel.ai/v1/search"
YOUCOM_SEARCH_URL = "https://ydc-index.io/v1/search"
YOUCOM_MCP_URL = "https://api.you.com/mcp/free"

PROVIDER_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "firecrawl": "FIRECRAWL_API_KEY",
    "exa": "EXA_API_KEY",
    "parallel": "PARALLEL_API_KEY",
    "youcom": "YDC_API_KEY",
}


@dataclass
class SearchHit:
    title: str
    url: str
    snippet: str


def _domain(url: str) -> str:
    host = urlparse(url or "").netloc.lower()
    return host[4:] if host.startswith("www.") else host


def _clip(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def format_hits(query: str, hits: list[SearchHit], max_results: int, max_snippet_chars: int) -> str:
    hits = [h for h in hits if h.snippet or h.title][:max_results]
    if not hits:
        return NO_RESULTS
    lines = [f'Search results for "{query}":']
    for i, hit in enumerate(hits, 1):
        snippet = _clip(hit.snippet, max_snippet_chars)
        title = _clip(hit.title, 120)
        source = _domain(hit.url)
        body = f"{title} - {snippet}" if title and snippet else (title or snippet)
        lines.append(f"{i}. {body}" + (f" (source: {source})" if source else ""))
    lines.append("Answer briefly using these results. Mention a source only if the caller asks.")
    return "\n".join(lines)


async def _post_json(url: str, headers: dict, body: dict, timeout_s: float) -> dict:
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_s)) as session:
        async with session.post(url, headers={"Content-Type": "application/json", **headers}, json=body) as resp:
            if resp.status >= 400:
                detail = (await resp.text())[:200]
                raise RuntimeError(f"HTTP {resp.status}: {detail}")
            return await resp.json(content_type=None)


async def _search_firecrawl(query, api_key, cfg, timeout_s) -> list[SearchHit]:
    # No scrapeOptions: full-page markdown is too large for a spoken follow-up turn.
    data = await _post_json(
        FIRECRAWL_SEARCH_URL,
        {"Authorization": f"Bearer {api_key}"},
        {"query": query, "limit": cfg.max_results},
        timeout_s,
    )
    payload = data.get("data") or {}
    results = payload.get("web") if isinstance(payload, dict) else payload
    return [
        SearchHit(
            title=r.get("title") or "",
            url=r.get("url") or "",
            snippet=r.get("description") or r.get("markdown") or "",
        )
        for r in (results or [])
        if isinstance(r, dict)
    ]


async def _search_exa(query, api_key, cfg, timeout_s) -> list[SearchHit]:
    data = await _post_json(
        EXA_SEARCH_URL,
        {"x-api-key": api_key},
        {
            "query": query,
            "type": "instant",
            "numResults": cfg.max_results,
            "contents": {"highlights": {"maxCharacters": cfg.max_snippet_chars}},
        },
        timeout_s,
    )
    return [
        SearchHit(
            title=r.get("title") or "",
            url=r.get("url") or "",
            snippet=" ".join(r.get("highlights") or []) or r.get("text") or "",
        )
        for r in (data.get("results") or [])
        if isinstance(r, dict)
    ]


async def _search_parallel(query, api_key, cfg, timeout_s) -> list[SearchHit]:
    # mode "fast" stays under a second; the default "advanced" takes about 3s.
    data = await _post_json(
        PARALLEL_SEARCH_URL,
        {"x-api-key": api_key},
        {
            "search_queries": [query],
            "mode": "fast",
            "max_results": cfg.max_results,
            "advanced_settings": {"excerpt_settings": {"max_chars_per_result": cfg.max_snippet_chars}},
        },
        timeout_s,
    )
    return [
        SearchHit(
            title=r.get("title") or "",
            url=r.get("url") or "",
            snippet=" ".join(r.get("excerpts") or []),
        )
        for r in (data.get("results") or [])
        if isinstance(r, dict)
    ]


def _youcom_hits(data) -> list[SearchHit]:
    results = data.get("results") if isinstance(data, dict) else None
    if not isinstance(results, dict):
        return []
    # News hits only fill in when there are fewer web hits than requested.
    items = [r for section in ("web", "news") for r in (results.get(section) or []) if isinstance(r, dict)]
    hits = []
    for r in items:
        snippets = r.get("snippets")
        snippet = r.get("description") or (
            " ".join(s for s in snippets if isinstance(s, str)) if isinstance(snippets, list) else ""
        )
        hits.append(SearchHit(title=r.get("title") or "", url=r.get("url") or "", snippet=snippet))
    return hits


async def _get_json(url: str, headers: dict, params: dict, timeout_s: float) -> dict:
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_s)) as session:
        async with session.get(url, headers=headers, params=params) as resp:
            if resp.status >= 400:
                detail = (await resp.text())[:200]
                raise RuntimeError(f"HTTP {resp.status}: {detail}")
            return await resp.json(content_type=None)


def _mcp_response_message(body: str, request_id: int) -> dict:
    """Pick the JSON-RPC response for request_id out of a JSON or SSE (text/event-stream) body."""
    stripped = body.strip()
    if stripped.startswith("{"):
        candidates = [stripped]
    else:
        # An SSE event can carry its payload across several data: lines, joined by newlines.
        candidates, data_lines = [], []
        for line in body.splitlines() + [""]:
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
            elif not line.strip() and data_lines:
                candidates.append("\n".join(data_lines))
                data_lines = []
    for raw in candidates:
        try:
            message = json.loads(raw)
        except ValueError:
            continue
        # Server notifications (no id) can arrive before the response, so skip them.
        if (
            isinstance(message, dict)
            and message.get("id") == request_id
            and ("result" in message or "error" in message)
        ):
            return message
    raise RuntimeError("Invalid You.com MCP response")


async def _search_youcom_mcp(query, cfg, timeout_s) -> list[SearchHit]:
    # Stateless JSON-RPC call to the keyless MCP profile; no key is sent.
    request_id = 1
    payload = {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {"name": "you-search", "arguments": {"query": query, "count": cfg.max_results}},
    }
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout_s)) as session:
        async with session.post(YOUCOM_MCP_URL, headers=headers, json=payload) as resp:
            body = await resp.text()
            if resp.status >= 400:
                raise RuntimeError(f"HTTP {resp.status}: {body[:200]}")

    message = _mcp_response_message(body, request_id)
    if message.get("error"):
        error = message["error"]
        detail = error.get("message") if isinstance(error, dict) else error
        raise RuntimeError(f"You.com MCP error: {str(detail)[:200]}")
    result = message.get("result")
    if not isinstance(result, dict):
        raise RuntimeError("Invalid You.com MCP response")
    blocks = result.get("content")
    text = (
        next((b.get("text") for b in blocks if isinstance(b, dict) and b.get("type") == "text"), None)
        if isinstance(blocks, list)
        else None
    )
    if result.get("isError"):
        raise RuntimeError(f"You.com MCP tool error: {str(text or '')[:200]}")
    data = result.get("structuredContent")
    if not isinstance(data, dict):
        try:
            data = json.loads(text) if isinstance(text, str) else None
        except ValueError:
            data = None
    if not isinstance(data, dict):
        raise RuntimeError("Invalid You.com MCP search payload")
    return _youcom_hits(data)


async def _search_youcom(query, api_key, cfg, timeout_s) -> list[SearchHit]:
    # With a key, use the keyed Search API; without one, fall back to the keyless MCP profile.
    if not api_key:
        return await _search_youcom_mcp(query, cfg, timeout_s)
    data = await _get_json(
        YOUCOM_SEARCH_URL,
        {"X-API-Key": api_key},
        {"query": query, "count": cfg.max_results},
        timeout_s,
    )
    return _youcom_hits(data)


def _openai_citations(response) -> list[str]:
    urls: list[str] = []
    for item in getattr(response, "output", None) or []:
        for content in getattr(item, "content", None) or []:
            for annotation in getattr(content, "annotations", None) or []:
                url = getattr(annotation, "url", None)
                if url and url not in urls:
                    urls.append(url)
    return urls


def _search_reasoning_effort(model: str) -> str:
    effort = default_reasoning_effort(model)
    # OpenAI rejects web_search with minimal effort, so low is the floor there.
    return ReasoningEffort.LOW.value if effort == ReasoningEffort.MINIMAL.value else effort


async def _search_openai(query, api_key, cfg, timeout_s) -> list[SearchHit]:
    client = AsyncOpenAI(api_key=api_key, timeout=timeout_s, http_client=get_shared_http_client(http2=False))
    request = {
        "model": cfg.model,
        "input": query,
        "tools": [{"type": "web_search", "search_context_size": "low"}],
        "tool_choice": {"type": "web_search"},
    }
    if is_reasoning_model(cfg.model):
        request["reasoning"] = {"effort": _search_reasoning_effort(cfg.model)}
    response = await client.responses.create(**request)
    answer = getattr(response, "output_text", None) or ""
    if not answer.strip():
        return []
    citations = _openai_citations(response)
    hits = [SearchHit(title="", url=citations[0] if citations else "", snippet=answer)]
    hits.extend(SearchHit(title=_domain(u), url=u, snippet="") for u in citations[1 : cfg.max_results])
    return hits


_ADAPTERS = {
    "openai": _search_openai,
    "firecrawl": _search_firecrawl,
    "exa": _search_exa,
    "parallel": _search_parallel,
    "youcom": _search_youcom,
}


def resolve_api_key(cfg, fallback_openai_key: str | None = None) -> str | None:
    if cfg.api_key:
        return cfg.api_key
    if cfg.provider == "openai" and fallback_openai_key:
        return fallback_openai_key
    return os.getenv(PROVIDER_KEY_ENV[cfg.provider])


async def run_web_search(query: str, cfg, *, fallback_openai_key: str | None = None, run_id=None) -> str:
    """Return text for the tool result. Never raises: failures become an apology-friendly error string."""
    query = (query or "").strip()
    adapter = _ADAPTERS.get(cfg.provider)
    if not query or adapter is None:
        return SEARCH_UNAVAILABLE

    api_key = resolve_api_key(cfg, fallback_openai_key)
    # youcom works without a key through the keyless MCP profile.
    if not api_key and cfg.provider != "youcom":
        logger.warning(f"web_search skipped: no API key for provider={cfg.provider} {run_id=}")
        return SEARCH_UNAVAILABLE

    timeout_s = cfg.timeout_seconds

    try:
        hits = await asyncio.wait_for(adapter(query, api_key, cfg, timeout_s), timeout=timeout_s)
    except asyncio.TimeoutError:
        logger.warning(f"web_search timed out provider={cfg.provider} timeout_s={timeout_s} {run_id=}")
        return SEARCH_UNAVAILABLE
    except Exception as e:
        logger.error(f"web_search failed provider={cfg.provider} error={type(e).__name__}: {e} {run_id=}")
        return SEARCH_UNAVAILABLE

    logger.info(
        f"web_search provider={cfg.provider} query={query!r} hits={len(hits)} "
        f"sources={[_domain(h.url) for h in hits if h.url]} {run_id=}"
    )
    return format_hits(query, hits, cfg.max_results, cfg.max_snippet_chars)
