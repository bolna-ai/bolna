"""Knowledge-base search run before each reply and given to the model as the result of a tool call."""

import asyncio
import json
import os
import time
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import aiohttp
from pydantic import BaseModel

from bolna.constants import ENGINE_TOOL_CALL_MESSAGE, KNOWLEDGE_BASE_FUNCTION_NAME
from bolna.enums import ChatRole, KnowledgeRetrieval
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.rag_service_client import Breaker
from bolna.llms.types import LatencyData

logger = configure_logger(__name__)

SEARCH_TIMEOUT = aiohttp.ClientTimeout(total=0.4)
# The id of the lookup written into a request here. A call the model makes has the provider's own id.
LOOKUP_CALL_ID = "call_kb"
NOTHING_FOUND = "The search did not return anything."
SPEAKERS = {ChatRole.USER: "caller", ChatRole.ASSISTANT: "agent"}
TOKEN_COUNTS = ("input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens")


class Passage(BaseModel):
    kb_id: str
    text: str
    score: float


class SearchAnswer(BaseModel):
    """The search service's answer: passages, best first, and what each step took, with their "total"."""

    passages: List[Passage]
    milliseconds: Dict[str, float]


def _rag_configs(llm_config: dict) -> List[dict]:
    """The agent's own knowledge-base config and those of its nodes."""
    holders = (llm_config, *(llm_config.get("nodes") or []))
    return [holder["rag_config"] for holder in holders if holder.get("rag_config")]


def uses_lookup(rag_config: Optional[dict]) -> bool:
    return (rag_config or {}).get("retrieval") == KnowledgeRetrieval.LOOKUP


def wants_lookup(llm_config: dict) -> bool:
    return any(uses_lookup(rag_config) for rag_config in _rag_configs(llm_config))


def turn_off_lookup(llm_config: dict) -> None:
    for rag_config in _rag_configs(llm_config):
        rag_config.pop("retrieval", None)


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


def _as_text(passages: List[Passage]) -> str:
    return "\n".join(line for n, passage in enumerate(passages, 1) for line in (f"Context {n}:", passage.text, ""))


def _is_outage(error: Exception) -> bool:
    """The service gave no answer or failed to serve, as opposed to refusing this one request."""
    unreachable = isinstance(error, (aiohttp.ClientConnectionError, asyncio.TimeoutError))
    return unreachable or getattr(error, "status", 0) >= 500


def _later(latency: LatencyData, by_ms: float) -> LatencyData:
    """The same latency counted from by_ms earlier."""
    since_start = ("first_token_latency_ms", "total_stream_duration_ms")
    known = {name: getattr(latency, name) for name in since_start if getattr(latency, name) is not None}
    return latency.model_copy(update={name: value + by_ms for name, value in known.items()})


class KnowledgeLookup:
    """One call's searches against the service at KNOWLEDGE_SEARCH_URL. All calls share its connections and breaker."""

    _session: Optional[aiohttp.ClientSession] = None
    _breaker = Breaker()

    def __init__(self, used_sources: Optional[List[dict]] = None):
        self.url = os.getenv("KNOWLEDGE_SEARCH_URL", "http://localhost:8002").rstrip("/")
        self.key = os.getenv("KNOWLEDGE_SEARCH_KEY")
        self.sources = {source.get("vector_id"): source for source in used_sources or []}
        self._last_question: Optional[tuple] = None
        self._last_passages: List[Passage] = []

    async def _search(self, question: Tuple[str, List[dict], List[str]]) -> Tuple[List[Passage], Optional[dict]]:
        """The passages found and how long it took. A failed search finds nothing, so the reply still goes out."""
        latest, earlier, kb_ids = question
        cls = KnowledgeLookup
        if not latest.strip() or not kb_ids:
            return [], None
        if not cls._breaker.admits(time.time()):
            logger.warning("Knowledge search skipped: the service is not answering")
            return [], None
        cls._breaker.claim_probe(time.time())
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
                answer = SearchAnswer.model_validate_json(await response.read())
        except Exception as error:
            if _is_outage(error):
                cls._breaker.record_failure()
            # The repr of a refused request carries its headers, and so the key.
            reason = f"{type(error).__name__} {error}"
            logger.error(f"Knowledge search failed after {1000 * (time.perf_counter() - started):.0f} ms: {reason}")
            return [], None
        cls._breaker = Breaker()
        latency = {
            "total_query_time_ms": 1000 * (time.perf_counter() - started),
            "server_processing_time_ms": answer.milliseconds.get("total"),
            "collections_count": len(kb_ids),
            "results_count": len(answer.passages),
        }
        logger.info(f"Knowledge search: {len(answer.passages)} passages in {latency['total_query_time_ms']:.0f} ms")
        return answer.passages, latency

    def _describe(self, passages: List[Passage], latency: Optional[dict]) -> Dict[str, Any]:
        if not passages:
            found = {"status": "error", "message": "No knowledgebase contexts found"}
        else:
            found_in = {passage.kb_id for passage in passages}
            contexts = []
            for passage in passages:
                source = self.sources.get(passage.kb_id, {})
                contexts.append(
                    {
                        "text": passage.text,
                        "score": passage.score,
                        "vector_id": passage.kb_id,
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

    async def add_result(self, history: List[dict], kb_ids: List[str], limit: int) -> Tuple[List[dict], Dict[str, Any]]:
        """The last messages with the search for the caller's latest words right after them, and what it found.

        A tool follow-up or a silent caller brings no new words, so the last result stands and nothing is searched.
        """
        recent = recent_messages(history, limit)
        at = _latest_caller_index(recent)
        if at is None:
            return recent, {}
        latest = recent[at]["content"]
        # From the whole call: what the cut leaves out changes with every message added.
        earlier = _spoken_turns(history[: len(history) - len(recent) + at])
        question = (latest, earlier, kb_ids)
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
            {
                "role": ChatRole.ASSISTANT.value,
                "content": None,
                "tool_calls": [call],
                "message_category": ENGINE_TOOL_CALL_MESSAGE,
            },
            self._result(LOOKUP_CALL_ID, passages),
        ]
        return [*recent[: at + 1], *lookup, *recent[at + 1 :]], self._describe(passages, latency)

    @staticmethod
    def _result(call_id: str, passages: List[Passage]) -> dict:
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
        # On a chain, the results of every earlier turn would stay in the request.
        llm.restart_response_chain()
        started = time.perf_counter()
        own_call, dropped, said, spent = None, False, False, dict.fromkeys(TOKEN_COUNTS)
        async for chunk in llm.generate_stream(messages, tool_choice=tool_choice, tools=tools, **kwargs):
            if chunk.function_name == KNOWLEDGE_BASE_FUNCTION_NAME:
                continue
            if chunk.is_function_call and chunk.data.called_fun == KNOWLEDGE_BASE_FUNCTION_NAME:
                if chunk.data.textual_response:
                    dropped = True
                else:
                    own_call = chunk.data
                chunk = chunk.model_copy(update={"data": "", "end_of_stream": said, "is_function_call": False})
            elif dropped and said and not chunk.is_function_call:
                # A chat reply is repeated whole at the end, for a reader that stopped at the call.
                chunk = chunk.model_copy(update={"data": ""})
            if own_call is None:
                said = said or bool(chunk.data)
                yield chunk
                continue
            for name in TOKEN_COUNTS:
                if getattr(chunk, name) is not None:
                    spent[name] = getattr(chunk, name)
        if own_call is None:
            return

        query = own_call.arguments.get("query") or ""
        logger.info(f"The model called the knowledge lookup itself: {query!r}")
        passages, _ = await self._search((query, _spoken_turns(messages), kb_ids))
        # Only the calls answered here: a provider rejects one left without a result.
        answered = [part for part in own_call.model_response if part.get("id") in (None, own_call.tool_call_id)]
        messages = [
            *messages,
            {"role": ChatRole.ASSISTANT.value, "content": None, "tool_calls": answered},
            self._result(own_call.tool_call_id, passages or self._last_passages),
        ]
        yield {"messages": messages}
        offered = tools if tools is not None else llm.tools
        offered = json.loads(offered) if isinstance(offered, str) else offered
        others = [tool for tool in offered if tool["function"]["name"] != KNOWLEDGE_BASE_FUNCTION_NAME]
        # Not offered again, so it cannot be called in a loop; a provider rejects tool calls with no tools at all.
        rest = {"tool_choice": tool_choice, "tools": others} if others else {"tool_choice": "none", "tools": tools}
        waited_ms = 1000 * (time.perf_counter() - started)
        async for chunk in llm.generate_stream(messages, **rest, **kwargs):
            for name in TOKEN_COUNTS:
                if getattr(chunk, name) is not None and spent[name]:
                    setattr(chunk, name, getattr(chunk, name) + spent[name])
            if chunk.latency:
                chunk.latency = _later(chunk.latency, waited_ms)
            yield chunk
