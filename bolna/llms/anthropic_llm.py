"""Native Anthropic (Claude) provider over the Messages API.

Claude models are a common pick for voice agents — fast streaming and strong tool use — so they
get a first-class client rather than a LiteLLM hop. Provider-specific settings (an extended
thinking budget, a customer endpoint) therefore have a real home in the agent's LLM config, and
the provider joins the same fallback chain, health reporting and latency bookkeeping as the other
native providers.
"""

import inspect
import json
import os
import uuid
from typing import Optional
from urllib.parse import urlparse

from anthropic import (
    APIConnectionError,
    APIError,
    APIStatusError,
    AsyncAnthropic,
    AuthenticationError,
    BadRequestError,
    PermissionDeniedError,
    RateLimitError,
)

from bolna.constants import DEFAULT_LANGUAGE_CODE
from bolna.helpers.function_calling_helpers import (
    guard_llm_base_url,
    record_unresolved_tool_call,
    resolve_tool_name,
    strip_server_owned_ids,
    tool_names,
)
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import compute_function_pre_call_message, convert_to_request_log, now_ms
from .first_chunk_deadline import anthropic_event_has_output
from .llm import BaseLLM
from .types import FunctionCallPayload, LLMStreamChunk, LatencyData

logger = configure_logger(__name__)

# Fast and cheap, matching the model the platform already uses for its own Claude judge.
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"
_KEY_ENV = "ANTHROPIC_API_KEY"
DEFAULT_ANTHROPIC_HOST = "api.anthropic.com"

# Anthropic rejects thinking beside a temperature other than 1, and the budget must stay under
# max_tokens; both are enforced when the request is built rather than trusted from config.
_JSON_INSTRUCTION = "Respond with a single valid JSON object and nothing else."
_CONTINUATION_NUDGE = "(continuing the conversation)"


class AnthropicLLM(BaseLLM):
    def __init__(
        self,
        max_tokens=100,
        buffer_size=40,
        model=DEFAULT_ANTHROPIC_MODEL,
        temperature=0.1,
        language=DEFAULT_LANGUAGE_CODE,
        **kwargs,
    ):
        super().__init__(max_tokens, buffer_size)
        self.model = self._bare_model(model)
        self.temperature = temperature
        self.language = language
        self.run_id = kwargs.get("run_id")
        self.started_streaming = False
        # Anthropic requires a positive output cap; a 0 would be rejected outright.
        if not self.max_tokens or self.max_tokens < 1:
            self.max_tokens = 100

        api_key = kwargs.get("llm_key") or os.getenv(_KEY_ENV)
        if not api_key:
            # Otherwise the SDK raises a bare "api_key is required" far from the config that caused it.
            raise ValueError("No API key for LLM provider anthropic: pass llm_key or set ANTHROPIC_API_KEY")

        # A customer-supplied endpoint is SSRF-guarded before the first request; the platform host is not.
        base_url = kwargs.get("base_url")
        self._base_url = base_url
        self._base_url_validated = False
        self.llm_host = urlparse(base_url).netloc if base_url else DEFAULT_ANTHROPIC_HOST

        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url
        self.async_client = AsyncAnthropic(**client_kwargs)
        # anthropic>=2 removed `temperature` from Messages.create (and the API no longer lists it);
        # older SDKs still accept it. Inspect the installed client so neither version gets a bad kwarg.
        try:
            self._supports_temperature = (
                "temperature" in inspect.signature(self.async_client.messages.create).parameters
            )
        except (TypeError, ValueError):
            self._supports_temperature = True

        self.custom_tools = kwargs.get("api_tools")
        logger.info("API Tools %s", tool_names(self.custom_tools))
        if self.custom_tools is not None:
            self.trigger_function_call = True
            self.api_params = self.custom_tools["tools_params"]
            self.tools = self.custom_tools["tools"]
        else:
            self.trigger_function_call = False

        # Extended thinking is opt-in; `thinking_budget` rides the same reasoning settings the
        # fallback chain already carries, so a fallback Claude keeps its budget.
        self.thinking_budget = kwargs.get("thinking_budget") or 0
        self._interruption_hint: Optional[str] = None
        self._init_first_chunk_deadline()

    # ------------------------------------------------------------------ lifecycle

    def fail_fast(self):
        """A fallback serves the turn, so this client stops retrying in place."""
        super().fail_fast()
        self.async_client.max_retries = 0

    async def close(self):
        try:
            await self.async_client.close()
        except Exception as e:
            logger.debug(f"Error closing Anthropic client: {e}")

    def set_interruption_hint(self, heard_text: Optional[str]) -> None:
        """Record what the caller heard before barge-in; consumed by the next request."""
        self._interruption_hint = "" if heard_text is None else heard_text

    async def _ensure_base_url_allowed(self):
        """SSRF-guard a customer-supplied base_url once before the first outbound request."""
        if self._base_url_validated:
            return
        await guard_llm_base_url(self._base_url)
        self._base_url_validated = True

    # ------------------------------------------------------------------ request shaping

    @staticmethod
    def _bare_model(model) -> str:
        """The API takes a bare model id; a stored `anthropic/` prefix is dropped."""
        name = (model or DEFAULT_ANTHROPIC_MODEL).split("/", 1)[-1].strip()
        return name or DEFAULT_ANTHROPIC_MODEL

    @staticmethod
    def _system_texts(content) -> list:
        """The text of a system message, which may be a plain string or a list of blocks."""
        if content is None:
            return []
        if isinstance(content, str):
            return [content] if content else []
        texts = []
        for block in content if isinstance(content, list) else []:
            if isinstance(block, str):
                texts.append(block)
            elif isinstance(block, dict) and block.get("type", "text") == "text" and block.get("text"):
                texts.append(block["text"])
        return texts

    @staticmethod
    def _tool_input(arguments):
        """An assistant tool call's arguments as a dict for a tool_use block."""
        if isinstance(arguments, dict):
            return arguments
        if isinstance(arguments, str) and arguments.strip():
            try:
                parsed = json.loads(arguments)
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}

    @staticmethod
    def _merge_consecutive(turns: list) -> list:
        """Merge neighbouring same-role turns: the API requires alternating roles."""
        merged = []
        for turn in turns:
            if merged and merged[-1]["role"] == turn["role"]:
                merged[-1]["content"] = [*merged[-1]["content"], *turn["content"]]
            else:
                merged.append({"role": turn["role"], "content": list(turn["content"])})
        return merged

    def _prepare_history(self, messages) -> tuple:
        """Bolna's OpenAI-shaped history as (system texts, alternating Messages turns)."""
        system_texts = []
        turns = []
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content")

            if role == "system":
                system_texts.extend(self._system_texts(content))
            elif role == "assistant":
                blocks = []
                if content:
                    blocks.append({"type": "text", "text": content})
                for call in msg.get("tool_calls") or []:
                    fn = call.get("function") or {}
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": call.get("id") or f"toolu_{uuid.uuid4().hex[:24]}",
                            "name": fn.get("name", ""),
                            "input": self._tool_input(fn.get("arguments")),
                        }
                    )
                if blocks:
                    turns.append({"role": "assistant", "content": blocks})
            elif role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": msg.get("tool_call_id") or "",
                    "content": content or "",
                }
                # Tool results belong in the user message answering the tool_use; keep them ahead of
                # any text the caller said in the same turn.
                if (
                    turns
                    and turns[-1]["role"] == "user"
                    and any(b.get("type") == "tool_result" for b in turns[-1]["content"])
                ):
                    turns[-1]["content"].append(block)
                else:
                    turns.append({"role": "user", "content": [block]})
            elif content:
                turns.append({"role": "user", "content": [{"type": "text", "text": content}]})

        turns = self._merge_consecutive(turns)
        if turns and turns[0]["role"] != "user":
            # The API requires the first turn to be the user's; a history that opens with the agent's
            # own welcome would otherwise be rejected outright.
            logger.warning("Anthropic history opens with an assistant turn; prepending a user turn")
            turns.insert(0, {"role": "user", "content": [{"type": "text", "text": _CONTINUATION_NUDGE}]})
        return system_texts, turns

    def _system_blocks(self, system_texts, request_json=False, include_hint=True, consume_hint=True) -> list:
        blocks = [{"type": "text", "text": text} for text in system_texts if text]
        if request_json:
            blocks.append({"type": "text", "text": _JSON_INSTRUCTION})
        hint = self._interruption_hint if include_hint else None
        if consume_hint:
            self._interruption_hint = None
        if hint:
            blocks.append(
                {
                    "type": "text",
                    "text": f'[Your previous response was interrupted. The user only heard: "{hint.strip()}". '
                    "Adapt accordingly.]",
                }
            )
        if blocks:
            # Cache the static prefix so repeated turns read it back instead of paying full price.
            blocks[-1]["cache_control"] = {"type": "ephemeral"}
        return blocks

    def _thinking_config(self):
        """The enabled thinking block, or None; the budget must leave room for the reply."""
        if not self.thinking_budget or self.thinking_budget <= 0:
            return None
        budget = min(int(self.thinking_budget), max(self.max_tokens - 1, 1))
        return {"type": "enabled", "budget_tokens": budget}

    def _parse_tools(self, tools=None) -> list:
        """Chat-shaped tools visible this turn, with server-owned ids stripped."""
        if not self.trigger_function_call:
            return []
        src = tools if tools is not None else self.tools
        parsed = json.loads(src) if isinstance(src, str) else src
        return strip_server_owned_ids(parsed or [])

    @staticmethod
    def _anthropic_tools(chat_tools) -> list:
        """Chat-Completions tools as Messages API tools (input_schema)."""
        out = []
        for tool in chat_tools or []:
            fn = tool.get("function") if tool.get("type") == "function" else tool
            if not fn or not fn.get("name"):
                continue
            entry = {
                "name": fn["name"],
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            }
            if fn.get("description"):
                entry["description"] = fn["description"]
            out.append(entry)
        return out

    @staticmethod
    def _anthropic_tool_choice(tool_choice):
        """Map a Chat-Completions tool_choice onto the Messages API's; None keeps the API default."""
        if tool_choice is None or tool_choice == "auto":
            return None
        if tool_choice == "required":
            # Anthropic has no "required": "any" is the same "must call one of these tools".
            return {"type": "any"}
        if tool_choice == "none":
            return {"type": "none"}
        if isinstance(tool_choice, dict):
            name = (tool_choice.get("function") or {}).get("name")
            if name:
                return {"type": "tool", "name": name}
        return None

    def _build_params(self, turns, system_texts, request_json, tool_choice, tools) -> dict:
        params = {"model": self.model, "max_tokens": self.max_tokens, "messages": turns}
        system = self._system_blocks(system_texts, request_json)
        if system:
            params["system"] = system
        thinking = self._thinking_config()
        if thinking is not None:
            # Thinking pins temperature to 1; sending any other value is a 400.
            params["thinking"] = thinking
        elif self._supports_temperature:
            params["temperature"] = self.temperature
        anthropic_tools = self._anthropic_tools(self._parse_tools(tools))
        if anthropic_tools:
            params["tools"] = anthropic_tools
            choice = self._anthropic_tool_choice(tool_choice)
            if choice is not None:
                params["tool_choice"] = choice
        return params

    # ------------------------------------------------------------------ usage

    @staticmethod
    def _merge_usage(acc: dict, usage) -> dict:
        """Fold a usage object (start or delta) into the turn's running counts."""
        if usage is None:
            return acc
        for key in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            value = getattr(usage, key, None)
            if value is not None:
                acc[key] = value
        details = getattr(usage, "output_tokens_details", None)
        thinking = getattr(details, "thinking_tokens", None) if details is not None else None
        if thinking is not None:
            acc["thinking_tokens"] = thinking
        return acc

    @staticmethod
    def _usage_kwargs(acc: dict) -> dict:
        kwargs = {}
        if acc.get("input_tokens") is not None:
            kwargs["input_tokens"] = acc["input_tokens"]
        if acc.get("output_tokens") is not None:
            kwargs["output_tokens"] = acc["output_tokens"]
        if acc.get("thinking_tokens") is not None:
            kwargs["reasoning_tokens"] = acc["thinking_tokens"]
        if acc.get("cache_read_input_tokens") is not None:
            kwargs["cached_tokens"] = acc["cache_read_input_tokens"]
        return kwargs

    # ------------------------------------------------------------------ streaming

    def _build_function_call_chunk(
        self, block, parsed_tools, meta_info, answer, received_textual, latency_data, usage_kwargs
    ):
        """A completed tool_use block as the pipeline's FunctionCallPayload, or None when unresolved."""
        name = resolve_tool_name(block["name"], self.api_params)
        if name not in self.api_params:
            record_unresolved_tool_call(name, meta_info, self.model)
            return None

        arguments = block["json"] or "{}"
        func_conf = self.api_params[name]
        method = func_conf.get("method")
        logger.info("Payload to send %s func=%s url=%s method=%s", arguments, name, func_conf.get("url"), method)
        payload = FunctionCallPayload(
            url=func_conf.get("url"),
            method=method.lower() if method else None,
            param=func_conf.get("param"),
            api_token=func_conf.get("api_token"),
            headers=func_conf.get("headers"),
            model_args={"model": self.model},
            # A caller that drives generate_stream without meta_info still needs a dict here.
            meta_info=meta_info or {},
            called_fun=name,
            model_response=[
                {
                    "index": 0,
                    "id": block["id"],
                    "function": {"name": name, "arguments": arguments},
                    "type": "function",
                }
            ],
            tool_call_id=block["id"],
            textual_response=answer.strip() if received_textual else None,
        )

        tool_spec = next((t for t in parsed_tools if t.get("function", {}).get("name") == name), None)
        if tool_spec is None:
            payload.resp = None
            return LLMStreamChunk(
                data=payload, end_of_stream=False, latency=latency_data, is_function_call=True, **usage_kwargs
            )
        try:
            parsed_args = json.loads(arguments)
            parameters = tool_spec["function"].get("parameters")
            required_keys = (parameters or {}).get("required", [])
            if parameters is not None and all(k in parsed_args for k in required_keys):
                convert_to_request_log(
                    arguments,
                    meta_info or {},
                    self.model,
                    "llm",
                    direction="response",
                    is_cached=False,
                    run_id=self.run_id,
                )
                payload.arguments = dict(parsed_args)
            else:
                payload.resp = None
        except (json.JSONDecodeError, KeyError) as e:
            logger.error(f"Error parsing function arguments: {e}")
            payload.resp = None

        return LLMStreamChunk(
            data=payload, end_of_stream=False, latency=latency_data, is_function_call=True, **usage_kwargs
        )

    async def generate_stream(
        self, messages, synthesize=True, request_json=False, meta_info=None, tool_choice=None, tools=None
    ):
        await self._ensure_base_url_allowed()
        if not messages:
            raise ValueError("No messages provided")

        system_texts, turns = self._prepare_history(messages)
        if not turns:
            raise ValueError("No messages provided")

        params = self._build_params(turns, system_texts, request_json, tool_choice, tools)
        parsed_tools = self._parse_tools(tools)

        answer, buffer = "", ""
        reasoning_parts = []
        tool_blocks = {}  # content-block index -> {"id", "name", "json"}
        gave_pre_call_msg = False
        received_textual = False

        start_time = now_ms()
        first_token_time = None
        latency_data = None
        service_tier = None
        usage = {}
        stop_reason = None

        def open_stream():
            return self.async_client.messages.create(stream=True, **params)

        try:
            stream, opened_at = await self._open_stream_with_deadline(
                open_stream, open_stream, meta_info, anthropic_event_has_output
            )
        except AuthenticationError as e:
            logger.error(f"Anthropic authentication failed: Invalid or expired API key - {e}")
            raise
        except PermissionDeniedError as e:
            logger.error(f"Anthropic permission denied (403): {e}")
            raise
        except RateLimitError as e:
            logger.error(f"Anthropic rate limit exceeded: {e}")
            raise
        except BadRequestError as e:
            logger.error(f"Anthropic bad request: {e}")
            raise
        except APIConnectionError as e:
            logger.error(f"Anthropic connection error: {e}")
            raise
        except APIStatusError as e:
            logger.error(f"Anthropic API status error ({e.status_code}): {e}")
            raise
        except APIError as e:
            logger.error(f"Anthropic API error: {e}")
            raise
        except Exception as e:
            logger.error(f"Anthropic unexpected error: {e}")
            raise

        try:
            async for event in stream:
                now = now_ms()
                event_type = getattr(event, "type", None)

                if event_type == "message_start":
                    message = event.message
                    self._merge_usage(usage, getattr(message, "usage", None))
                    service_tier = getattr(getattr(message, "usage", None), "service_tier", None)
                    self._log_llm_request_id(response_id=getattr(message, "id", None))
                    # The connection cost is the open call's, not the first event's.
                    connection_latency_ms = round((opened_at or now) - start_time, 2)
                    if latency_data is None:
                        latency_data = LatencyData(
                            sequence_id=meta_info.get("sequence_id") if meta_info else None,
                            connection_latency_ms=connection_latency_ms,
                            llm_host=self.llm_host,
                        )
                    else:
                        latency_data.connection_latency_ms = connection_latency_ms

                elif event_type == "content_block_start":
                    block = event.content_block
                    if getattr(block, "type", None) == "tool_use":
                        # Any spoken text belongs before the call; flush it so the filler doesn't play over it.
                        if buffer:
                            yield LLMStreamChunk(data=buffer, end_of_stream=True, latency=latency_data)
                            buffer = ""
                        tool_blocks[event.index] = {"id": block.id, "name": block.name, "json": ""}
                        if not gave_pre_call_msg and not received_textual and self.trigger_function_call:
                            name = resolve_tool_name(block.name, self.api_params)
                            # An unconfigured tool is dropped later, so a filler would promise a reply that never comes.
                            if name in self.api_params:
                                gave_pre_call_msg = True
                                pre_msg_config = self.api_params.get(name, {}).get("pre_call_message")
                                active_language = (
                                    meta_info.get("detected_language") if meta_info else None
                                ) or self.language
                                pre_msg = compute_function_pre_call_message(active_language, name, pre_msg_config)
                                if pre_msg:
                                    yield LLMStreamChunk(
                                        data=pre_msg,
                                        end_of_stream=True,
                                        latency=latency_data,
                                        function_name=name,
                                        function_message=pre_msg_config,
                                    )

                elif event_type == "content_block_delta":
                    if not first_token_time:
                        first_token_time = now
                        self.started_streaming = True
                        latency_data = LatencyData(
                            sequence_id=meta_info.get("sequence_id") if meta_info else None,
                            first_token_latency_ms=first_token_time - start_time,
                            total_stream_duration_ms=None,
                            service_tier=service_tier,
                            llm_host=self.llm_host,
                        )
                    delta = event.delta
                    delta_type = getattr(delta, "type", None)
                    if delta_type == "text_delta":
                        received_textual = True
                        text = delta.text
                        answer += text
                        buffer += text
                        if synthesize and len(buffer) >= self.buffer_size:
                            split = buffer.rsplit(" ", 1)
                            yield LLMStreamChunk(data=split[0], end_of_stream=False, latency=latency_data)
                            buffer = split[1] if len(split) > 1 else ""
                    elif delta_type == "input_json_delta":
                        tool_block = tool_blocks.get(event.index)
                        if tool_block is not None:
                            tool_block["json"] += delta.partial_json or ""
                    elif delta_type == "thinking_delta":
                        thinking = getattr(delta, "thinking", "") or ""
                        if thinking:
                            reasoning_parts.append(thinking)

                elif event_type == "message_delta":
                    stop_reason = getattr(event.delta, "stop_reason", None) or stop_reason
                    self._merge_usage(usage, getattr(event, "usage", None))
        finally:
            self.started_streaming = False

        if latency_data:
            latency_data.total_stream_duration_ms = now_ms() - start_time
            if service_tier:
                latency_data.service_tier = service_tier
        if isinstance(meta_info, dict):
            meta_info["llm_finish_reason"] = stop_reason

        usage_kwargs = self._usage_kwargs(usage)

        # Emitted once the stream has fully drained, so the turn's usage is complete by then.
        for index in sorted(tool_blocks):
            chunk = self._build_function_call_chunk(
                tool_blocks[index], parsed_tools, meta_info, answer, received_textual, latency_data, usage_kwargs
            )
            if chunk is not None:
                yield chunk

        reasoning_content = "\n".join(part for part in reasoning_parts if part) or None
        if synthesize:
            yield LLMStreamChunk(
                data=buffer,
                end_of_stream=True,
                latency=latency_data,
                reasoning_content=reasoning_content,
                **usage_kwargs,
            )
        else:
            yield LLMStreamChunk(
                data=answer,
                end_of_stream=True,
                latency=latency_data,
                reasoning_content=reasoning_content,
                **usage_kwargs,
            )

    # ------------------------------------------------------------------ one-shot

    async def generate(self, messages, request_json=False, ret_metadata=False, meta_info=None):
        await self._ensure_base_url_allowed()
        if not messages:
            raise ValueError("No messages provided")

        system_texts, turns = self._prepare_history(messages)
        if not turns:
            raise ValueError("No messages provided")

        params = {"model": self.model, "max_tokens": self.max_tokens, "messages": turns}
        system = self._system_blocks(system_texts, request_json)
        if system:
            params["system"] = system
        thinking = self._thinking_config()
        if thinking is not None:
            params["thinking"] = thinking
        elif self._supports_temperature:
            # Deterministic for the classification hops (completion, voicemail, extraction).
            params["temperature"] = 0.0

        try:
            response = await self.async_client.messages.create(**params)
        except AuthenticationError as e:
            logger.error(f"Anthropic authentication failed: Invalid or expired API key - {e}")
            raise
        except PermissionDeniedError as e:
            logger.error(f"Anthropic permission denied (403): {e}")
            raise
        except RateLimitError as e:
            logger.error(f"Anthropic rate limit exceeded: {e}")
            raise
        except BadRequestError as e:
            logger.error(f"Anthropic bad request: {e}")
            raise
        except APIConnectionError as e:
            logger.error(f"Anthropic connection error: {e}")
            raise
        except APIError as e:
            logger.error(f"Anthropic API error: {e}")
            raise

        text = "".join(block.text for block in (response.content or []) if getattr(block, "type", None) == "text")
        if not ret_metadata:
            return text
        metadata = {
            "llm_host": self.llm_host,
            "service_tier": getattr(response.usage, "service_tier", None),
        }
        metadata.update(self._usage_kwargs(self._merge_usage({}, response.usage)))
        return text, metadata

    # ------------------------------------------------------------------ routing

    async def route(self, messages, tools, tool_choice="required", meta_info=None):
        """One forced tool call for graph routing, returned as the normalized routing dict."""
        await self._ensure_base_url_allowed()
        parsed_tools = json.loads(tools) if isinstance(tools, str) else tools
        anthropic_tools = self._anthropic_tools(parsed_tools)
        if not anthropic_tools:
            return None

        system_texts, turns = self._prepare_history(messages)
        if not turns:
            return None

        params = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": turns,
            "tools": anthropic_tools,
            # "any" is Anthropic's "required": the model must call one of the offered tools.
            "tool_choice": {"type": "any"},
            "temperature": 0.0,
        }
        # The interruption hint belongs to the conversation turn, not to a routing hop.
        system = self._system_blocks(system_texts, include_hint=False)
        if system:
            params["system"] = system

        response = await self.async_client.messages.create(**params)
        usage = self._usage_kwargs(self._merge_usage({}, response.usage))
        for block in response.content or []:
            if getattr(block, "type", None) == "tool_use":
                return {
                    "function_name": block.name,
                    "arguments": dict(block.input or {}),
                    "usage": usage,
                    "service_tier": getattr(response.usage, "service_tier", None),
                    "overflowed": False,
                    "routing_tail": None,
                }
        logger.warning("No tool call in the routing response")
        return None
