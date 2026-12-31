"""Knowledge-base search run before each reply and given to the model as the result of a tool call."""

import asyncio
import json
import os
import time
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import aiohttp

from bolna.constants import KNOWLEDGE_BASE_FUNCTION_NAME
from bolna.enums import ChatRole, KnowledgeRetrieval, ToolScope
from bolna.helpers.logger_config import configure_logger

logger = configure_logger(__name__)

SEARCH_TIMEOUT = aiohttp.ClientTimeout(total=0.6)
NOTHING_FOUND = "The search did not return anything."
LOOKUP_CALL_ID = "call_kb"
SPEAKERS = {ChatRole.USER: "caller", ChatRole.ASSISTANT: "agent"}
TOKEN_COUNTS = ("input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens")


def uses_lookup(rag_config: Optional[dict]) -> bool:
    return (rag_config or {}).get("retrieval") == KnowledgeRetrieval.LOOKUP


def lookup_tool_params(llm_config: dict) -> Optional[dict]:
    """Where an agent offers the lookup: everywhere, or on the nodes that have a knowledge base. None if it has none."""
    own = llm_config.get("rag_config")
    on_nodes = {node["id"]: node["rag_config"] for node in llm_config.get("nodes") or [] if node.get("rag_config")}
    if not any(uses_lookup(rag_config) for rag_config in (own, *on_nodes.values())):
        return None
    return {} if own else {"scope": ToolScope.NODE.value, "nodes": list(on_nodes)}


def recent_messages(messages: List[dict], limit: int) -> List[dict]:
    """The last messages, never opening on a tool result cut off from its call, which LLM APIs reject."""
    start = max(0, len(messages) - limit)
    while start > 0 and messages[start].get("role") == ChatRole.TOOL:
        start -= 1
    return messages[start:]


def _spoken_turns(messages: List[dict]) -> List[dict]:
    """What was said on the call, without the user messages the engine writes itself."""
    return [
        {"speaker": SPEAKERS[m["role"]], "text": m["content"]}
        for m in messages
        if m.get("role") in SPEAKERS and m.get("content") and not m.get("exclude_from_transcript")
    ]


def _latest_caller_index(messages: List[dict]) -> Optional[int]:
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == ChatRole.USER and _spoken_turns([messages[i]]):
            return i
    return None


def _as_text(passages: List[dict]) -> str:
    return "\n".join(line for n, p in enumerate(passages, 1) for line in (f"Context {n}:", p["text"], ""))


class KnowledgeLookup:
    """One call's searches. Each region's servers point at their own search service through the environment."""

    _session: Optional[aiohttp.ClientSession] = None

    def __init__(self, used_sources: Optional[List[dict]] = None):
        self.url = os.getenv("KNOWLEDGE_SEARCH_URL", "http://localhost:8000").rstrip("/")
        self.key = os.getenv("KNOWLEDGE_SEARCH_KEY")
        self.sources = {source.get("vector_id"): source for source in used_sources or []}
        self._last_question: Optional[tuple] = None
        self._last_passages: List[dict] = []

    async def _search(self, question: Tuple[str, List[dict], List[str]]) -> Tuple[List[dict], Optional[dict]]:
        """The passages found and how long it took. A failed search finds nothing, so the reply still goes out."""
        latest, earlier, kb_ids = question
        cls = type(self)
        if cls._session is None or cls._session.closed:
            cls._session = aiohttp.ClientSession(timeout=SEARCH_TIMEOUT)
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        started = time.perf_counter()
        try:
            async with cls._session.post(
                f"{self.url}/v1/search",
                json={"latest": latest, "earlier": earlier, "kb_ids": kb_ids},
                headers=headers,
            ) as response:
                response.raise_for_status()
                answer = await response.json()
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as error:
            logger.error(f"Knowledge search failed after {1000 * (time.perf_counter() - started):.0f} ms: {error!r}")
            return [], None
        passages = answer["passages"]
        latency = {
            "total_query_time_ms": 1000 * (time.perf_counter() - started),
            "server_processing_time_ms": answer["milliseconds"]["total"],
            "collections_count": len(kb_ids),
            "results_count": len(passages),
        }
        logger.info(f"Knowledge search: {len(passages)} passages in {latency['total_query_time_ms']:.0f} ms")
        return passages, latency

    def _describe(self, passages: List[dict], latency: Optional[dict]) -> Dict[str, Any]:
        if not passages:
            found = {"status": "error", "message": "No knowledgebase contexts found"}
        else:
            found_in = {passage["kb_id"] for passage in passages}
            contexts = []
            for passage in passages:
                source = self.sources.get(passage["kb_id"], {})
                contexts.append(
                    {
                        "text": passage["text"],
                        "score": passage["score"],
                        "vector_id": passage["kb_id"],
                        "rag_id": source.get("rag_id"),
                        "source": source.get("source"),
                    }
                )
            found = {
                "status": "success",
                "retrieved_sources": [source for kb_id, source in self.sources.items() if kb_id in found_in],
                "contexts": contexts,
            }
        return {**found, "latency": latency} if latency else found

    async def add_result(self, messages: List[dict], kb_ids: List[str]) -> Tuple[List[dict], Dict[str, Any]]:
        """The request with the search for the caller's latest words right after them, and what the search found.

        A tool follow-up or a silent caller brings no new words, so the last result stands and nothing is searched.
        """
        at = _latest_caller_index(messages)
        if at is None:
            return messages, {}
        latest = messages[at]["content"]
        question = (latest, _spoken_turns(messages[:at]), kb_ids)
        latency = None
        if question != self._last_question:
            passages, latency = await self._search(question)
            self._last_question, self._last_passages = question if latency else None, passages
        passages = self._last_passages
        call = {
            "id": LOOKUP_CALL_ID,
            "type": "function",
            "function": {
                "name": KNOWLEDGE_BASE_FUNCTION_NAME,
                "arguments": json.dumps({"query": latest}, ensure_ascii=False),
            },
        }
        lookup = [
            {"role": ChatRole.ASSISTANT.value, "content": None, "tool_calls": [call]},
            self._result(LOOKUP_CALL_ID, passages),
        ]
        return [*messages[: at + 1], *lookup, *messages[at + 1 :]], self._describe(passages, latency)

    @staticmethod
    def _result(call_id: str, passages: List[dict]) -> dict:
        return {
            "role": ChatRole.TOOL.value,
            "tool_call_id": call_id,
            "content": _as_text(passages) or NOTHING_FOUND,
        }

    async def stream(
        self, llm, messages: List[dict], kb_ids: List[str], tool_choice=None, tools=None, **kwargs
    ) -> AsyncGenerator:
        """The reply to a request that carries a lookup.

        Told not to, the model still calls the lookup itself now and then. After a spoken reply that call adds
        nothing and is dropped; in place of one it is answered here, so the caller is not left in silence.
        """
        # A chained request would resend only what follows the lookup call, without the caller's words.
        llm.invalidate_response_chain()
        own_call, spent = None, dict.fromkeys(TOKEN_COUNTS)
        async for chunk in llm.generate_stream(messages, tool_choice=tool_choice, tools=tools, **kwargs):
            if chunk.function_name == KNOWLEDGE_BASE_FUNCTION_NAME:
                continue
            if chunk.is_function_call and chunk.data.called_fun == KNOWLEDGE_BASE_FUNCTION_NAME:
                if not chunk.data.textual_response:
                    own_call = chunk.data
                chunk = chunk.model_copy(update={"data": "", "end_of_stream": True, "is_function_call": False})
            if own_call is None:
                yield chunk
                continue
            for name in TOKEN_COUNTS:
                if getattr(chunk, name) is not None:
                    spent[name] = getattr(chunk, name)
        if own_call is None:
            return

        query = own_call.arguments.get("query") or ""
        logger.info(f"The model called the knowledge lookup itself: {query!r}")
        passages, _ = await self._search((query, _spoken_turns(messages), kb_ids)) if query.strip() else ([], None)
        messages = [
            *messages,
            {"role": ChatRole.ASSISTANT.value, "content": None, "tool_calls": own_call.model_response},
            self._result(own_call.tool_call_id, passages or self._last_passages),
        ]
        yield {"messages": messages}
        offered = tools if tools is not None else llm.tools
        offered = json.loads(offered) if isinstance(offered, str) else offered
        others = [tool for tool in offered if tool["function"]["name"] != KNOWLEDGE_BASE_FUNCTION_NAME]
        # Not offered again, so it cannot be called in a loop; a provider rejects tool calls with no tools at all.
        rest = {"tool_choice": tool_choice, "tools": others} if others else {"tool_choice": "none", "tools": tools}
        async for chunk in llm.generate_stream(messages, **rest, **kwargs):
            for name in TOKEN_COUNTS:
                if getattr(chunk, name) is not None and spent[name]:
                    setattr(chunk, name, getattr(chunk, name) + spent[name])
            yield chunk
