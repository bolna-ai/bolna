import aiohttp  # type: ignore
import asyncio
import json
import logging
import time
import uuid
from typing import List, Dict, Any, FrozenSet, Optional
from dataclasses import dataclass, field
from bolna.helpers.ssl_context import tcp_connector

FAILURE_THRESHOLD = 3
COOLDOWN_SECONDS = 30.0


@dataclass
class RAGContext:
    text: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RAGResponse:
    contexts: List[RAGContext]
    total_results: int
    processing_time: float
    total_query_time_ms: float = 0.0
    server_processing_time_ms: float = 0.0


@dataclass
class _Breaker:
    """Consecutive failures, and when the last one or the last probe happened."""

    failures: int = 0
    last_failure_time: float = 0.0

    def admits(self, now: float) -> bool:
        """Closed, or open with the cooldown over so one probe may go through."""
        return self.failures < FAILURE_THRESHOLD or now - self.last_failure_time >= COOLDOWN_SECONDS

    def claim_probe(self, now: float):
        """Start a new cooldown when an open breaker lets its probe through, so concurrent turns don't all retry."""
        if self.failures >= FAILURE_THRESHOLD:
            self.last_failure_time = now

    def record_failure(self):
        self.failures += 1
        self.last_failure_time = time.time()


class RAGServiceClient:
    """
    Client for communicating with rag-proxy-server.
    This replaces all local RAG functionality in bolna agents.
    """

    def __init__(self, rag_server_url: str, timeout: int = 5):
        """
        Initialize the RAG service client.

        Args:
            rag_server_url: Base URL of the rag-proxy-server
            timeout: Request timeout in seconds
        """
        self.base_url = rag_server_url.rstrip("/")
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.session: Optional[aiohttp.ClientSession] = None
        self.logger = logging.getLogger(__name__)

        # Skip RAG queries after repeated failures instead of blocking the LLM pipeline. The service
        # breaker counts only failures to connect; anything else is counted against the call's
        # knowledge bases, so one slow or broken knowledge base does not switch retrieval off for others.
        self._service = _Breaker()
        self._knowledge_bases: Dict[FrozenSet[str], _Breaker] = {}

    async def __aenter__(self):
        """Async context manager entry."""
        self.session = aiohttp.ClientSession(connector=tcp_connector(), timeout=self.timeout)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        if self.session:
            await self.session.close()

    async def _ensure_session(self):
        """Ensure session exists."""
        if not self.session:
            self.session = aiohttp.ClientSession(connector=tcp_connector(), timeout=self.timeout)

    def _skip_reason(self, knowledge_base: FrozenSet[str]) -> Optional[str]:
        """Why a query on these collections is skipped, or None to send it, claiming any probe it makes."""
        now = time.time()
        breaker = self._knowledge_bases.get(knowledge_base)
        if not self._service.admits(now):
            return f"service down, {self._service.failures} failed connections"
        if breaker and not breaker.admits(now):
            return f"knowledge base failing, {breaker.failures} failed queries"
        self._service.claim_probe(now)
        if breaker:
            breaker.claim_probe(now)
        return None

    def _record_outcome(self, knowledge_base: FrozenSet[str], failed: bool):
        """Anything but a failure to connect shows the service is up; the outcome counts for or against these collections."""
        if self._service.failures:
            self.logger.info(f"RAG service recovered after {self._service.failures} failed connections")
        self._service = _Breaker()
        if failed:
            self._knowledge_bases.setdefault(knowledge_base, _Breaker()).record_failure()
        elif knowledge_base in self._knowledge_bases:
            failures = self._knowledge_bases.pop(knowledge_base).failures
            self.logger.info(f"RAG knowledge base recovered after {failures} failed queries")

    async def health_check(self) -> Dict[str, Any]:
        """
        Check if the RAG service is healthy.

        Returns:
            Dict containing health status
        """
        await self._ensure_session()

        try:
            session = self.session
            assert session is not None
            async with session.get(f"{self.base_url}/") as response:
                if response.status == 200:
                    return await response.json()
                else:
                    return {"status": "unhealthy", "error": f"HTTP {response.status}"}
        except Exception as e:
            self.logger.error(f"Health check failed: {e}")
            return {"status": "error", "error": str(e)}

    async def check_collection_health(self, collection_id: str) -> Dict[str, Any]:
        """
        Check if a specific collection is accessible.

        Args:
            collection_id: ID of the collection to check

        Returns:
            Dict containing collection health status
        """
        await self._ensure_session()

        try:
            session = self.session
            assert session is not None
            async with session.get(f"{self.base_url}/collections/{collection_id}/health") as response:
                return await response.json()
        except Exception as e:
            self.logger.error(f"Collection health check failed: {e}")
            return {"collection_id": collection_id, "status": "error", "accessible": False, "error": str(e)}

    async def query_for_conversation(
        self, query: str, collections: List[str], max_results: int = 15, similarity_threshold: float = 0.0
    ) -> RAGResponse:
        """
        Query multiple collections for conversation context.
        This is the main method used by bolna agents.

        Args:
            query: The user's query/message
            collections: List of collection IDs to search
            max_results: Maximum number of results to return
            similarity_threshold: Minimum similarity score threshold

        Returns:
            RAGResponse with contextualized results
        """
        await self._ensure_session()
        query_id = str(uuid.uuid4())
        query_preview = query[:100] + "..." if len(query) > 100 else query
        knowledge_base = frozenset(collections)

        skip_reason = self._skip_reason(knowledge_base)
        if skip_reason:
            self.logger.warning(
                f"RAG query SKIPPED ({skip_reason}) | query_id: {query_id} | collections: {collections}"
            )
            return RAGResponse(contexts=[], total_results=0, processing_time=0.0)

        self.logger.info(
            f"RAG query started | query_id: {query_id} | collections: {collections} | query: {query_preview!r} | max_results: {max_results}"
        )

        # Track client-side timing (includes network latency)
        start_time = time.time()

        payload = {
            "query": query,
            "collections": collections,
            "max_results": max_results,
            "similarity_threshold": similarity_threshold,
        }

        try:
            session = self.session
            assert session is not None
            async with session.post(
                f"{self.base_url}/conversation/query",
                json=payload,
                headers={"Content-Type": "application/json", "X-Query-ID": query_id},
            ) as response:
                if response.status != 200:
                    error_text = await response.text()
                    self.logger.error(
                        f"RAG query failed | query_id: {query_id} | status: {response.status} | error: {error_text}"
                    )
                    self._record_outcome(knowledge_base, failed=True)
                    return RAGResponse(contexts=[], total_results=0, processing_time=0.0)

                data = await response.json()
                total_query_time_ms = (time.time() - start_time) * 1000

                if data.get("error"):
                    self.logger.error(f"RAG query failed | query_id: {query_id} | error: {data['error']}")
                    self._record_outcome(knowledge_base, failed=True)
                    return RAGResponse(contexts=[], total_results=0, processing_time=0.0)

                # rag-proxy-server returns { documents, total_retrieved, query_time_ms, ... }
                documents = data.get("documents", [])
                contexts = [
                    RAGContext(text=doc.get("text", ""), score=doc.get("score", 0.0), metadata=doc.get("metadata", {}))
                    for doc in documents
                ]

                total_results = data.get("total_retrieved", len(contexts))
                server_processing_time_ms = float(data.get("query_time_ms", 0.0))
                processing_time = server_processing_time_ms / 1000.0
                self.logger.info(
                    f"RAG query completed | query_id: {query_id} | results: {total_results} | server_time: {processing_time:.3f}s | total_time: {total_query_time_ms:.1f}ms"
                )

                self._record_outcome(knowledge_base, failed=False)

                return RAGResponse(
                    contexts=contexts,
                    total_results=total_results,
                    processing_time=processing_time,
                    total_query_time_ms=total_query_time_ms,
                    server_processing_time_ms=server_processing_time_ms,
                )

        except aiohttp.ClientConnectorError as e:
            self.logger.error(f"RAG query error | query_id: {query_id} | could not connect: {e}")
            self._service.record_failure()
            return RAGResponse(contexts=[], total_results=0, processing_time=0.0)
        except asyncio.TimeoutError:
            self.logger.error(f"RAG query timeout | query_id: {query_id} | collections: {collections}")
            self._record_outcome(knowledge_base, failed=True)
            return RAGResponse(contexts=[], total_results=0, processing_time=0.0)
        except Exception as e:
            self.logger.error(f"RAG query error | query_id: {query_id} | error: {e}")
            self._record_outcome(knowledge_base, failed=True)
            return RAGResponse(contexts=[], total_results=0, processing_time=0.0)

    async def format_context_for_prompt(self, contexts: List[RAGContext]) -> str:
        """
        Format RAG contexts into a string suitable for LLM prompts.

        Args:
            contexts: List of RAG contexts

        Returns:
            Formatted context string
        """
        if not contexts:
            return ""

        context_parts = []
        for i, ctx in enumerate(contexts, 1):
            context_parts.append(f"Context {i} (relevance: {ctx.score:.3f}):")
            context_parts.append(ctx.text)
            context_parts.append("")  # Empty line for separation

        return "\n".join(context_parts)

    async def get_enhanced_prompt(
        self, original_prompt: str, user_query: str, collections: List[str], max_results: int = 5
    ) -> str:
        """
        Get an enhanced prompt with RAG context integrated.

        Args:
            original_prompt: The original system prompt
            user_query: The user's query
            collections: Collections to search
            max_results: Maximum contexts to include

        Returns:
            Enhanced prompt with RAG context
        """
        # Query RAG for context
        rag_response = await self.query_for_conversation(
            query=user_query, collections=collections, max_results=max_results
        )

        if not rag_response.contexts:
            return original_prompt

        # Format context
        context_text = await self.format_context_for_prompt(rag_response.contexts)

        # Integrate context into prompt
        enhanced_prompt = f"""{original_prompt}

RELEVANT CONTEXT:
{context_text}

Please respond to the user's query using the above context when relevant. If the context doesn't contain relevant information, respond based on your general knowledge."""

        return enhanced_prompt

    async def close(self):
        """Close the client session."""
        if self.session:
            await self.session.close()
            self.session = None


class RAGServiceClientSingleton:
    """
    One RAG service client per server URL, so calls to a server share its session.
    """

    _clients: Dict[str, RAGServiceClient] = {}

    @classmethod
    async def get_client(cls, rag_server_url: str) -> RAGServiceClient:
        """
        Get or create a RAG service client instance.

        Args:
            rag_server_url: Base URL of the rag-proxy-server

        Returns:
            RAGServiceClient instance
        """
        if rag_server_url not in cls._clients:
            cls._clients[rag_server_url] = RAGServiceClient(rag_server_url)
        return cls._clients[rag_server_url]

    @classmethod
    async def close_client(cls):
        """Close every client."""
        while cls._clients:
            _, client = cls._clients.popitem()
            await client.close()
