"""Knowledge-base search run before each reply and given to the model as the result of a tool call."""

import json
import os
import time
from dataclasses import dataclass, field
from typing import AsyncGenerator, AsyncIterator, Dict, List, NamedTuple, Optional, Tuple

import aiohttp
from pydantic import BaseModel, ValidationError

from bolna.constants import ENGINE_TOOL_CALL_MESSAGE, KNOWLEDGE_BASE_FUNCTION_NAME
from bolna.enums import ChatRole, KnowledgeRetrieval
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.rag_service_client import Breaker
from bolna.llms.types import FunctionCallPayload, LatencyData, LLMStreamChunk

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


class Found(NamedTuple):
    """Passages, best first, and the latency record of the search that found them on this turn, if one ran."""

    passages: List[Passage]
    latency: Optional[dict] = None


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


def _call_message(query: str) -> dict:
    call = {
        "id": LOOKUP_CALL_ID,
        "type": "function",
        "function": {
            "name": KNOWLEDGE_BASE_FUNCTION_NAME,
            "arguments": json.dumps({"query": query}, ensure_ascii=False),
        },
    }
    return {
        "role": ChatRole.ASSISTANT.value,
        "content": None,
        "tool_calls": [call],
        "message_category": ENGINE_TOOL_CALL_MESSAGE,
    }


def _result_message(call_id: str, passages: List[Passage]) -> dict:
    return {"role": ChatRole.TOOL.value, "tool_call_id": call_id, "content": _as_text(passages) or NOTHING_FOUND}


def _was_answered(error: Exception) -> bool:
    """The service replied, with a refusal or a body that cannot be read, so it is up."""
    refused = isinstance(error, aiohttp.ClientResponseError) and error.status < 500
    return refused or isinstance(error, ValidationError)


def _later(latency: LatencyData, by_ms: float) -> LatencyData:
    """The same latency counted from by_ms earlier."""
    since_start = ("first_token_latency_ms", "total_stream_duration_ms")
    known = {name: getattr(latency, name) for name in since_start if getattr(latency, name) is not None}
    return latency.model_copy(update={name: value + by_ms for name, value in known.items()})


@dataclass
class _OwnCall:
    """The model's own call of the lookup made in place of a reply, and the tokens its request spent."""

    payload: Optional[FunctionCallPayload] = None
    spent: Dict[str, Optional[int]] = field(default_factory=lambda: dict.fromkeys(TOKEN_COUNTS))


async def _without_own_call(reply: AsyncIterator[LLMStreamChunk], own: _OwnCall) -> AsyncIterator[LLMStreamChunk]:
    """The reply without the model's own call of the lookup, which it makes now and then though told not to."""
    said = dropped = False
    async for chunk in reply:
        if chunk.function_name == KNOWLEDGE_BASE_FUNCTION_NAME:
            continue
        if chunk.is_function_call and chunk.data.called_fun == KNOWLEDGE_BASE_FUNCTION_NAME:
            # After a spoken reply the call adds nothing and is dropped; in place of one it is kept to be answered.
            if chunk.data.textual_response:
                dropped = True
            else:
                own.payload = chunk.data
            chunk = chunk.model_copy(update={"data": "", "end_of_stream": said, "is_function_call": False})
        elif dropped and said and not chunk.is_function_call:
            # A chat reply is repeated whole at the end, for a reader that stopped at the call.
            chunk = chunk.model_copy(update={"data": ""})
        if own.payload is None:
            said = said or bool(chunk.data)
            yield chunk
            continue
        for name in TOKEN_COUNTS:
            if getattr(chunk, name) is not None:
                own.spent[name] = getattr(chunk, name)


def _tools_after_own_call(llm, tools, tool_choice) -> dict:
    """The tool settings of the request that follows the model's own call."""
    offered = tools if tools is not None else llm.tools
    offered = json.loads(offered) if isinstance(offered, str) else offered
    others = [tool for tool in offered if tool["function"]["name"] != KNOWLEDGE_BASE_FUNCTION_NAME]
    # Not offered again, so it cannot be called in a loop; a provider rejects tool calls with no tools at all.
    return {"tool_choice": tool_choice, "tools": others} if others else {"tool_choice": "none", "tools": tools}


def _as_one_reply(chunk: LLMStreamChunk, spent: Dict[str, Optional[int]], waited_ms: float) -> LLMStreamChunk:
    """The chunk with the first request's tokens added and its latency counted from the start of the turn."""
    for name in TOKEN_COUNTS:
        if getattr(chunk, name) is not None and spent[name]:
            setattr(chunk, name, getattr(chunk, name) + spent[name])
    if chunk.latency:
        chunk.latency = _later(chunk.latency, waited_ms)
    return chunk


class KnowledgeSearchClient:
    """The search service at one address. Every call that uses it shares its connections and its breaker."""

    _clients: Dict[Tuple[str, Optional[str]], "KnowledgeSearchClient"] = {}

    def __init__(self, url: str, key: Optional[str] = None, timeout: aiohttp.ClientTimeout = SEARCH_TIMEOUT):
        self.url = url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.timeout = timeout
        self.breaker = Breaker()
        self._session: Optional[aiohttp.ClientSession] = None

    @classmethod
    def shared(cls) -> "KnowledgeSearchClient":
        """The process's one client for the service the environment names."""
        address = (os.getenv("KNOWLEDGE_SEARCH_URL", "http://localhost:8002"), os.getenv("KNOWLEDGE_SEARCH_KEY"))
        if address not in cls._clients:
            cls._clients[address] = cls(*address)
        return cls._clients[address]

    async def close(self) -> None:
        if self._session:
            await self._session.close()
            self._session = None

    async def search(self, latest: str, earlier: List[dict], kb_ids: List[str]) -> Optional[Found]:
        """What the service found, or None when it was not asked or gave no answer, so the reply still goes out."""
        if not latest.strip() or not kb_ids:
            return None
        now = time.time()
        if not self.breaker.admits(now):
            logger.warning("Knowledge search skipped: the service is not answering")
            return None
        self.breaker.claim_probe(now)
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self.timeout)
        started = time.perf_counter()
        try:
            async with self._session.post(
                f"{self.url}/v1/search",
                json={"latest": latest, "earlier": earlier, "kb_ids": kb_ids},
                headers=self.headers,
            ) as response:
                response.raise_for_status()
                answer = SearchAnswer.model_validate_json(await response.read())
        except Exception as error:
            took_ms = 1000 * (time.perf_counter() - started)
            # The repr of a refused request carries its headers, and so the key.
            reason = f"{type(error).__name__} {error}"
            if _was_answered(error):
                # A service that turns a request down is up, so the searches after this one go through.
                self.breaker = Breaker()
                logger.error(f"Knowledge search was refused or unreadable after {took_ms:.0f} ms: {reason}")
            else:
                self.breaker.record_failure()
                logger.error(f"Knowledge search failed after {took_ms:.0f} ms: {reason}")
            return None
        self.breaker = Breaker()
        latency = {
            "total_query_time_ms": 1000 * (time.perf_counter() - started),
            "server_processing_time_ms": answer.milliseconds.get("total"),
            "collections_count": len(kb_ids),
            "results_count": len(answer.passages),
        }
        logger.info(f"Knowledge search: {len(answer.passages)} passages in {latency['total_query_time_ms']:.0f} ms")
        return Found(answer.passages, latency)


class KnowledgeLookup:
    """One call's lookups. The last result stands until the caller says something new."""

    def __init__(self):
        self.client = KnowledgeSearchClient.shared()
        self._last_question: Optional[tuple] = None
        self._last_passages: List[Passage] = []

    async def add_result(
        self, history: List[dict], kb_ids: List[str], limit: int
    ) -> Tuple[List[dict], Optional[Found]]:
        """The last messages with the lookup for the caller's latest words right after them, and what it found."""
        recent = recent_messages(history, limit)
        at = _latest_caller_index(recent)
        if at is None:
            return recent, None
        latest = recent[at]["content"]
        # From the whole call: what the cut leaves out changes with every message added.
        question = (latest, _spoken_turns(history[: len(history) - len(recent) + at]), kb_ids)
        latency = None
        # A tool follow-up or a silent caller brings no new words, so nothing is searched.
        if question != self._last_question:
            searched = await self.client.search(*question)
            if searched is None:
                # An unanswered search is not kept, so the next turn asks again.
                self._last_question, self._last_passages = None, []
            else:
                self._last_question, self._last_passages, latency = question, searched.passages, searched.latency
        found = Found(self._last_passages, latency)
        lookup = [_call_message(latest), _result_message(LOOKUP_CALL_ID, found.passages)]
        return [*recent[: at + 1], *lookup, *recent[at + 1 :]], found

    async def _with_own_call_answered(
        self, messages: List[dict], own_call: FunctionCallPayload, kb_ids: List[str]
    ) -> List[dict]:
        """The request with the model's own call and the result of searching for what it asked."""
        query = own_call.arguments.get("query") or ""
        logger.info(f"The model called the knowledge lookup itself: {query!r}")
        found = await self.client.search(query, _spoken_turns(messages), kb_ids)
        passages = (found.passages if found is not None else []) or self._last_passages
        # Only the calls answered here: a provider rejects one left without a result.
        answered = [part for part in own_call.model_response if part.get("id") in (None, own_call.tool_call_id)]
        return [
            *messages,
            {"role": ChatRole.ASSISTANT.value, "content": None, "tool_calls": answered},
            _result_message(own_call.tool_call_id, passages),
        ]

    async def stream(
        self, llm, messages: List[dict], kb_ids: List[str], tool_choice=None, tools=None, **kwargs
    ) -> AsyncGenerator:
        """The reply to a request that carries a lookup. The model's own call in place of a reply is answered here."""
        # On a chain, the results of every earlier turn would stay in the request.
        llm.restart_response_chain()
        started = time.perf_counter()
        own = _OwnCall()
        first = llm.generate_stream(messages, tool_choice=tool_choice, tools=tools, **kwargs)
        async for chunk in _without_own_call(first, own):
            yield chunk
        if own.payload is None:
            return
        messages = await self._with_own_call_answered(messages, own.payload, kb_ids)
        yield {"messages": messages}
        rest = _tools_after_own_call(llm, tools, tool_choice)
        waited_ms = 1000 * (time.perf_counter() - started)
        async for chunk in llm.generate_stream(messages, **rest, **kwargs):
            yield _as_one_reply(chunk, own.spent, waited_ms)
