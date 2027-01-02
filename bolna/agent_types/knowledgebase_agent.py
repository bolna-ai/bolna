import os
import asyncio
import json
import time
from typing import List, Tuple, AsyncGenerator, Optional, Dict

from bolna.models import *
from bolna.agent_types.base_agent import BaseAgent
from bolna.helpers.knowledge_lookup import Found, KnowledgeLookup, uses_lookup
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.rag_service_client import RAGServiceClientSingleton
from bolna.helpers.function_calling_helpers import guard_llm_base_url
from bolna.helpers.utils import format_messages
from bolna.providers import SUPPORTED_LLM_PROVIDERS
from bolna.llms import AzureLLM, OpenAiLLM
from bolna.llms.llm import BaseLLM
from bolna.prompts import KNOWLEDGE_LOOKUP_RULES, VOICEMAIL_DETECTION_PROMPT

logger = configure_logger(__name__)

MAX_MESSAGES = 50


class KnowledgeBaseAgent(BaseAgent):
    """
    Knowledge-based conversational agent with RAG (Retrieval Augmented Generation) support.

    This agent:
    - Fetches relevant context from a knowledge base before responding
    - Supports function calling (API tools) just like the simple LLM agent
    - Supports hangup detection via check_for_completion()
    """

    # Set when the agent's knowledge base is looked up before each reply instead of added to the prompt.
    knowledge_lookup: Optional[KnowledgeLookup] = None

    def __init__(self, config: Dict, wrap_llm=None):
        super().__init__()
        self.config = config
        self.agent_information = self.config.get("agent_information", "Knowledge-based AI assistant")
        self.context_data = self.config.get("context_data", {})
        self.llm_model = self.config.get("model", "gpt-4o")
        self._base_url_validated = False

        # Main LLM for conversation
        self.llm = self._initialize_llm()
        if wrap_llm is not None and isinstance(self.llm, BaseLLM):
            self.llm = wrap_llm(self.llm)

        # Separate LLM for checking if call should end
        self.conversation_completion_llm = OpenAiLLM(model=os.getenv("CHECK_FOR_COMPLETION_LLM", self.llm_model))
        self.voicemail_llm = AzureLLM(
            model=os.getenv("VOICEMAIL_DETECTION_LLM", "gpt-4.1-mini"),
            base_url=os.getenv("AZURE_OPENAI_BASE_URL") or os.getenv("AZURE_OPENAI_ENDPOINT"),
        )
        # RAG configuration
        self.rag_config = self._initialize_rag_config()
        self.rag_server_url = self.config.get("rag_server_url") or os.getenv("RAG_SERVER_URL", "http://localhost:8000")
        if uses_lookup(self.config.get("rag_config")):
            self.knowledge_lookup = KnowledgeLookup()

        logger.info(f"KnowledgeBaseAgent initialized with RAG collections: {self.rag_config.get('collections', [])}")

    def _initialize_llm(self):
        """Initialize the LLM instance with all necessary config (including api_tools for function calling)."""
        try:
            provider = self.config.get("provider") or self.config.get("llm_provider", "openai")

            if provider not in SUPPORTED_LLM_PROVIDERS:
                logger.warning(f"Unknown provider: {provider}, using openai")
                provider = "openai"

            llm_kwargs = {
                "model": self.llm_model,
                "temperature": self.config.get("temperature", 0.7),
                "max_tokens": self.config.get("max_tokens", 150),
                "provider": provider,
                "run_id": self.config.get("execution_id"),
            }

            for key in [
                "llm_key",
                "base_url",
                "api_version",
                "language",
                "api_tools",
                "buffer_size",
                "reasoning_effort",
                "verbosity",
                "reasoning_summary",
                "service_tier",
                "use_responses_api",
                "compact_threshold",
                "overflow_llm",
                "extra_body",
                "openai_model_endpoints",
            ]:
                if self.config.get(key, None):
                    llm_kwargs[key] = self.config[key]

            llm_class = SUPPORTED_LLM_PROVIDERS[provider]
            return llm_class(**llm_kwargs)

        except Exception as e:
            logger.error(f"Failed to create LLM: {e}, falling back to basic OpenAI")
            from openai import OpenAI

            return OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    def _initialize_rag_config(self) -> Dict:
        """Initialize RAG configuration from the provided config."""
        rag_config = self.config.get("rag_config", {})

        if not rag_config:
            logger.warning("No RAG config provided")
            return {}

        collections = []
        used_sources = rag_config.get("used_sources", None)

        if "vector_store" in rag_config:
            provider_config = rag_config["vector_store"].get("provider_config", {})

            if used_sources:
                for source in used_sources:
                    vector_id = source.get("vector_id")
                    if vector_id:
                        collections.append(vector_id)

            else:
                # Support both formats: vector_ids (list) and vector_id (single)
                vector_ids = provider_config.get("vector_ids")
                if vector_ids and isinstance(vector_ids, list):
                    collections.extend(vector_ids)
                elif vector_id := provider_config.get("vector_id"):
                    collections.append(vector_id)
                else:
                    logger.error("No vector_id or vector_ids found in rag_config")
        else:
            logger.error("No vector_store in rag_config")

        return {
            "collections": collections,
            "similarity_top_k": rag_config.get("similarity_top_k", 10),
            "used_sources": used_sources,
        }

    async def check_for_completion(self, messages, check_for_completion_prompt, meta_info=None):
        """Check if the conversation should end (used for auto-hangup feature)."""
        try:
            prompt = [
                {"role": "system", "content": check_for_completion_prompt},
                {"role": "user", "content": format_messages(messages)},
            ]
            start_time = time.time()
            response, metadata = await self.conversation_completion_llm.generate(
                prompt, request_json=True, ret_metadata=True, meta_info=meta_info
            )
            latency_ms = (time.time() - start_time) * 1000

            result = json.loads(response)
            metadata["latency_ms"] = latency_ms
            return result, metadata
        except Exception as e:
            logger.error(f"check_for_completion error: {e}")
            return {"hangup": "No"}, {}

    async def check_for_voicemail(self, user_message, voicemail_detection_prompt=None):
        """
        Check if the user message indicates a voicemail system.

        Args:
            user_message: The transcribed message from the user
            voicemail_detection_prompt: Custom prompt for voicemail detection (optional)

        Returns:
            dict with 'is_voicemail': 'Yes' or 'No', 'latency_ms': float
        """
        try:
            detection_prompt = voicemail_detection_prompt or VOICEMAIL_DETECTION_PROMPT
            prompt = [
                {
                    "role": "system",
                    "content": detection_prompt
                    + """
                    Respond only in this JSON format:
                    {
                      "is_voicemail": "Yes" or "No"
                    }
                """,
                },
                {"role": "user", "content": f"User message: {user_message}"},
            ]

            start_time = time.time()
            response, metadata = await self.voicemail_llm.generate(prompt, request_json=True, ret_metadata=True)
            latency_ms = (time.time() - start_time) * 1000

            result = json.loads(response)
            metadata["latency_ms"] = latency_ms
            return result, metadata
        except Exception as e:
            logger.error("check_for_voicemail exception: {}".format(str(e)))
            return {"is_voicemail": "No"}, {}

    async def _add_knowledge_lookup(self, messages: List[dict]) -> Tuple[List[dict], dict]:
        system_prompt = self.config.get("prompt", f"You are {self.agent_information}.")
        if messages and messages[0].get("role") == "system":
            system_prompt, messages = messages[0]["content"], messages[1:]
        system = {"role": "system", "content": f"{system_prompt}\n\n{KNOWLEDGE_LOOKUP_RULES}"}
        recent, found = await self.knowledge_lookup.add_result(
            messages, self.rag_config["collections"], MAX_MESSAGES - 1
        )
        return [system, *recent], self._lookup_report(found)

    def _lookup_report(self, found: Optional[Found]) -> dict:
        """What a lookup found, in the shape _add_rag_context reports it."""
        if found is None:
            return {}
        if not found.passages:
            report = {"status": "error", "message": "No knowledgebase contexts found"}
        else:
            sources = {source.get("vector_id"): source for source in self.rag_config.get("used_sources") or []}
            found_in = {passage.kb_id for passage in found.passages}
            report = {
                "status": "success",
                "retrieved_sources": [source for kb_id, source in sources.items() if kb_id in found_in],
                "contexts": [
                    {
                        "text": passage.text,
                        "score": passage.score,
                        "vector_id": passage.kb_id,
                        "rag_id": sources.get(passage.kb_id, {}).get("rag_id"),
                        "source": sources.get(passage.kb_id, {}).get("source"),
                    }
                    for passage in found.passages
                ],
            }
        return {**report, "latency": found.latency} if found.latency else report

    async def _add_rag_context(self, messages: List[dict]) -> Tuple[List[dict], dict]:
        """
        Add relevant knowledge base context to the messages.
        Returns the original messages if RAG is not configured or fails.
        """
        if not self.rag_config.get("collections"):
            return messages, {"status": "error", "message": "No knowledgebases configured"}

        try:
            client = await RAGServiceClientSingleton.get_client(self.rag_server_url)

            # After a tool call the last message is its result, so search with the caller's own words.
            latest_message = next((m.get("content") or "" for m in reversed(messages) if m.get("role") == "user"), "")

            rag_response = await client.query_for_conversation(
                query=latest_message,
                collections=self.rag_config["collections"],
                max_results=self.rag_config.get("similarity_top_k", 10),
                similarity_threshold=0.0,
            )

            # Capture latency data from RAG response
            rag_latency_data = {
                "total_query_time_ms": rag_response.total_query_time_ms,
                "server_processing_time_ms": rag_response.server_processing_time_ms,
                "collections_count": len(self.rag_config["collections"]),
                "results_count": rag_response.total_results,
            }

            if not rag_response.contexts:
                return messages, {
                    "status": "error",
                    "message": "No knowledgebase contexts found",
                    "latency": rag_latency_data,
                }

            used_vector_ids = set()
            for context in rag_response.contexts:
                metadata = context.metadata
                vector_id = metadata.get("collection_id", None)
                if vector_id:
                    used_vector_ids.add(vector_id)

            retrieved_sources = []
            for source in self.rag_config.get("used_sources", []):
                vector_id = source.get("vector_id")
                if vector_id in used_vector_ids:
                    retrieved_sources.append(source)

            # Build a mapping from vector_id to source info
            vector_id_to_source = {}
            for source in self.rag_config.get("used_sources", []):
                vid = source.get("vector_id")
                if vid:
                    vector_id_to_source[vid] = source

            # Build contexts list with text and source info
            retrieved_contexts = []
            for context in rag_response.contexts:
                vector_id = context.metadata.get("collection_id", None)
                source_info = vector_id_to_source.get(vector_id, {})
                context_entry = {
                    "text": context.text,
                    "score": context.score,
                    "vector_id": source_info.get("vector_id"),
                    "rag_id": source_info.get("rag_id"),
                    "source": source_info.get("source"),
                }
                retrieved_contexts.append(context_entry)

            logger.info(
                f"RAG: Found {rag_response.total_results} contexts, top score: {rag_response.contexts[0].score:.3f}"
            )

            rag_context = await client.format_context_for_prompt(rag_response.contexts)

            if messages and messages[0].get("role") == "system":
                system_prompt = messages[0]["content"]
                other_messages = messages[1:]
            else:
                system_prompt = self.config.get("prompt", f"You are {self.agent_information}.")
                other_messages = messages

            # Add RAG context to system prompt
            enhanced_system_prompt = f"""{system_prompt}

You have access to relevant information from the knowledge base:

{rag_context}

Use this information naturally when it helps answer the user's questions. Don't force references if not relevant to the conversation."""

            # Build final messages
            final_messages = [{"role": "system", "content": enhanced_system_prompt}] + other_messages

            # Limit history size
            if len(final_messages) > MAX_MESSAGES:
                final_messages = [final_messages[0]] + final_messages[-(MAX_MESSAGES - 1) :]

            return final_messages, {
                "status": "success",
                "retrieved_sources": retrieved_sources,
                "contexts": retrieved_contexts,
                "latency": rag_latency_data,
            }

        except asyncio.TimeoutError:
            logger.error("RAG service timeout")
            return messages, {"status": "error", "message": "Internal Service Error"}
        except Exception as e:
            logger.error(f"RAG error: {e}")
            return messages, {"status": "error", "message": "Internal Service Error"}

    async def generate(
        self, message: List[dict], **kwargs
    ) -> AsyncGenerator[Union[Tuple[str, bool, Optional[Dict], bool, None, None], Dict], None]:
        """
        Generate a streaming response with RAG context
        """
        meta_info = kwargs.get("meta_info")
        synthesize = kwargs.get("synthesize", True)

        meta_info["llm_metadata"] = meta_info.get("llm_metadata", {})
        meta_info["llm_metadata"]["rag_info"] = {}
        meta_info["llm_metadata"]["rag_info"]["all_sources"] = self.rag_config.get("used_sources", [])

        # Ahead of the try so a blocked endpoint ends the call instead of being spoken.
        provider = self.config.get("provider") or self.config.get("llm_provider")
        base_url = self.config.get("base_url") if provider == "custom" else None
        if base_url and not self._base_url_validated:
            await guard_llm_base_url(base_url)
            self._base_url_validated = True

        try:
            add_knowledge = self._add_knowledge_lookup if self.knowledge_lookup else self._add_rag_context
            messages_with_context, metadata = await add_knowledge(message)

            meta_info["llm_metadata"]["rag_info"]["context_retrieval"] = metadata

            # Set rag_latency for task_manager to collect
            if metadata.get("latency"):
                meta_info["rag_latency"] = {"sequence_id": meta_info.get("sequence_id"), **metadata["latency"]}

            yield {"messages": messages_with_context}

            if self.knowledge_lookup:
                reply = self.knowledge_lookup.stream(
                    self.llm,
                    messages_with_context,
                    self.rag_config["collections"],
                    synthesize=synthesize,
                    meta_info=meta_info,
                )
            else:
                reply = self.llm.generate_stream(messages_with_context, synthesize=synthesize, meta_info=meta_info)
            async for chunk in reply:
                yield chunk

        except Exception as e:
            # Never yield the error as text: a chunk here is indistinguishable from model output
            # and gets spoken. Propagate so the task manager ends the call with an LLMError.
            logger.error(f"generate() error: {e}")
            raise
