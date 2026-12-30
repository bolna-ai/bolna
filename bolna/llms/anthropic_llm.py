import json
import os
from types import SimpleNamespace
from typing import AsyncIterable

from anthropic import APIError, AsyncAnthropic

from bolna.helpers.function_calling_helpers import strip_server_owned_ids
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import now_ms
from .llm import BaseLLM
from .message_models import strip_internal_keys
from .routing_stream import read_routing_stream
from .tool_call_accumulator import ToolCallAccumulator
from .types import LatencyData, LLMStreamChunk

logger = configure_logger(__name__)

# Current mid-tier Sonnet model ID per https://docs.anthropic.com/en/docs/about-claude/models/overview
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-6"

_NON_OUTPUT_EVENTS = frozenset({"ping", "message_start"})


def _event_has_output(event) -> bool:
    """False for Anthropic preamble/keepalive events sent before model output begins."""
    return getattr(event, "type", None) not in _NON_OUTPUT_EVENTS


def _usage_kwargs(input_tokens=None, output_tokens=None, cached_tokens=None) -> dict:
    """Map Anthropic token counts onto LLMStreamChunk fields."""
    usage = {}
    if input_tokens is not None:
        usage["input_tokens"] = input_tokens
    if output_tokens is not None:
        usage["output_tokens"] = output_tokens
    if cached_tokens is not None:
        usage["cached_tokens"] = cached_tokens
    return usage


def _convert_tools(tools: list | str | None) -> list[dict]:
    """Convert Bolna/OpenAI chat-format tools to Anthropic's flat input_schema format."""
    if not tools:
        return []
    parsed = json.loads(tools) if isinstance(tools, str) else tools
    if not isinstance(parsed, list):
        return []
    converted = []
    for tool in strip_server_owned_ids(parsed):
        if tool.get("type") == "function" and "function" in tool:
            func = tool["function"]
            converted.append(
                {
                    "name": func["name"],
                    "description": func.get("description", ""),
                    "input_schema": func.get("parameters") or {"type": "object", "properties": {}},
                }
            )
        elif "name" in tool:
            converted.append(
                {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "input_schema": tool.get("input_schema")
                    or tool.get("parameters")
                    or {"type": "object", "properties": {}},
                }
            )
    return converted


def _convert_tool_choice(tool_choice) -> dict | None:
    """Map Bolna/OpenAI tool_choice values to Anthropic Messages API tool_choice."""
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        if tool_choice == "required":
            return {"type": "any"}
        if tool_choice in ("auto", "any", "none"):
            return {"type": tool_choice}
        return None
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function" and "function" in tool_choice:
            return {"type": "tool", "name": tool_choice["function"]["name"]}
        return tool_choice
    return None


def _as_blocks(content) -> list[dict]:
    """Normalize string or block-list message content to a list of Anthropic content blocks."""
    if content is None:
        return []
    if isinstance(content, list):
        return list(content)
    return [{"type": "text", "text": str(content)}] if content else []


def _append_or_merge(history: list[dict], role: str, content) -> None:
    """Append a message or merge into the previous message if roles match (Anthropic alternation rule)."""
    if not content:
        return
    if history and history[-1]["role"] == role:
        prev = _as_blocks(history[-1]["content"])
        prev.extend(_as_blocks(content))
        history[-1]["content"] = prev
    else:
        history.append({"role": role, "content": content})


async def _anthropic_events_as_chat_chunks(events):
    """Adapt an Anthropic Messages API stream into the chat-completion chunks RoutingStreamReader reads."""
    input_tokens = None
    output_tokens = None
    cached_tokens = None
    tool_indices: dict[int, int] = {}

    try:
        async for event in events:
            event_type = getattr(event, "type", None)
            if event_type == "message_start":
                usage = getattr(getattr(event, "message", None), "usage", None)
                if usage is not None:
                    input_tokens = getattr(usage, "input_tokens", None)
                    cached_tokens = getattr(usage, "cache_read_input_tokens", None)
            elif event_type == "content_block_start":
                block = getattr(event, "content_block", None)
                if getattr(block, "type", None) == "tool_use":
                    block_index = getattr(event, "index", 0)
                    tool_idx = tool_indices.setdefault(block_index, len(tool_indices))
                    tc = SimpleNamespace(
                        index=tool_idx,
                        id=getattr(block, "id", ""),
                        function=SimpleNamespace(name=getattr(block, "name", ""), arguments=""),
                    )
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(tool_calls=[tc]))],
                        usage=None,
                        service_tier=None,
                    )
            elif event_type == "content_block_delta":
                delta = getattr(event, "delta", None)
                if getattr(delta, "type", None) == "input_json_delta":
                    block_index = getattr(event, "index", 0)
                    tool_idx = tool_indices.get(block_index)
                    partial = getattr(delta, "partial_json", "")
                    if tool_idx is not None and partial:
                        tc = SimpleNamespace(
                            index=tool_idx,
                            id=None,
                            function=SimpleNamespace(name=None, arguments=partial),
                        )
                        yield SimpleNamespace(
                            choices=[SimpleNamespace(delta=SimpleNamespace(tool_calls=[tc]))],
                            usage=None,
                            service_tier=None,
                        )
            elif event_type == "message_delta":
                usage = getattr(event, "usage", None)
                if usage is not None:
                    output_tokens = getattr(usage, "output_tokens", None)
                prompt_details = (
                    SimpleNamespace(cached_tokens=cached_tokens) if cached_tokens is not None else None
                )
                yield SimpleNamespace(
                    choices=[],
                    usage=SimpleNamespace(
                        prompt_tokens=input_tokens or 0,
                        completion_tokens=output_tokens or 0,
                        completion_tokens_details=None,
                        prompt_tokens_details=prompt_details,
                    ),
                    service_tier=None,
                )
    finally:
        close = getattr(events, "close", None) or getattr(events, "aclose", None)
        if close is not None:
            await close()


class AnthropicLLM(BaseLLM):
    def __init__(
        self,
        max_tokens=100,
        buffer_size=40,
        model=DEFAULT_ANTHROPIC_MODEL,
        temperature=0.1,
        **kwargs,
    ):
        super().__init__(max_tokens, buffer_size)

        if model.startswith("anthropic/"):
            model = model[len("anthropic/") :]
        self.model = model
        self.temperature = temperature

        api_key = kwargs.get("llm_key") or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Anthropic API key is required. Pass llm_key or set ANTHROPIC_API_KEY.")

        client_kwargs = {"api_key": api_key}
        if kwargs.get("base_url"):
            client_kwargs["base_url"] = kwargs["base_url"]
        self.client = AsyncAnthropic(**client_kwargs)

        self.api_params = kwargs.get("api_tools", {}).get("tools_params", {})
        bolna_tools = kwargs.get("api_tools", {}).get("tools", [])
        if isinstance(bolna_tools, str):
            try:
                bolna_tools = json.loads(bolna_tools)
            except json.JSONDecodeError:
                logger.error("Failed to parse tool definitions as JSON")
                bolna_tools = []
        bolna_tools = strip_server_owned_ids(bolna_tools) if isinstance(bolna_tools, list) else []
        self.bolna_tools_raw = bolna_tools
        self.tools = self.bolna_tools_raw
        self.trigger_function_call = bool(self.bolna_tools_raw)

        self.run_id = kwargs.get("run_id", None)
        self.language = kwargs.get("language", "en")
        self.started_streaming = False
        self._init_first_chunk_deadline()
        tool_names = [t.get("function", t).get("name") for t in self.bolna_tools_raw] if self.bolna_tools_raw else None
        logger.info(f"[AnthropicLLM] Initialized model={self.model} tools={tool_names}")

    async def close(self):
        close = getattr(self.client, "close", None)
        if close is not None:
            await close()

    def _prepare_history(self, messages: list[dict]) -> tuple[str, list[dict]]:
        """Translate Bolna/OpenAI-style messages to Anthropic Messages API (system, messages)."""
        cleaned = strip_internal_keys(messages)
        system_parts: list[str] = []
        history: list[dict] = []

        for msg in cleaned:
            role = msg["role"]
            content = msg.get("content")
            tool_calls = msg.get("tool_calls")

            if role == "system":
                if content:
                    system_parts.append(content if isinstance(content, str) else str(content))
                continue

            if role == "assistant":
                blocks = _as_blocks(content)
                if tool_calls:
                    for tc in tool_calls:
                        fn = tc.get("function", {})
                        raw_args = fn.get("arguments", {})
                        if isinstance(raw_args, str):
                            try:
                                parsed_args = json.loads(raw_args) if raw_args else {}
                            except json.JSONDecodeError:
                                parsed_args = {}
                        elif isinstance(raw_args, dict):
                            parsed_args = raw_args
                        else:
                            parsed_args = {}
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": tc.get("id", ""),
                                "name": fn.get("name", ""),
                                "input": parsed_args,
                            }
                        )
                if blocks:
                    msg_content = content if (isinstance(content, str) and not tool_calls) else blocks
                    _append_or_merge(history, "assistant", msg_content)
            elif role == "tool":
                result_content = (
                    content if isinstance(content, str) else json.dumps(content) if content is not None else ""
                )
                tool_result_block = {
                    "type": "tool_result",
                    "tool_use_id": msg.get("tool_call_id", ""),
                    "content": result_content,
                }
                _append_or_merge(history, "user", [tool_result_block])
            elif role == "user":
                if content:
                    _append_or_merge(history, "user", content)

        system = "\n\n".join(system_parts)
        return system, history

    def _build_request(
        self,
        system: str,
        history: list[dict],
        tools: list | str | None = None,
        tool_choice=None,
        stream: bool = False,
    ) -> dict:
        """Build kwargs for AsyncAnthropic.messages.create."""
        request: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": history,
        }
        if system:
            request["system"] = system
        if stream:
            request["stream"] = True

        raw_tools = self.bolna_tools_raw if tools is None else tools
        anthropic_tools = _convert_tools(raw_tools)
        if anthropic_tools:
            request["tools"] = anthropic_tools
            mapped_choice = _convert_tool_choice(tool_choice)
            if mapped_choice is not None:
                request["tool_choice"] = mapped_choice

        return request

    async def route(self, messages, tools, tool_choice="required", meta_info=None):
        """One forced tool-call for graph routing, reusing read_routing_stream."""
        parsed_tools = json.loads(tools) if isinstance(tools, str) else tools
        system, history = self._prepare_history(messages)
        request = self._build_request(system, history, tools=parsed_tools, tool_choice=tool_choice, stream=True)
        request["temperature"] = 0.0
        stream = await self.client.messages.create(**request)
        return await read_routing_stream(_anthropic_events_as_chat_chunks(stream), parsed_tools)

    async def generate_stream(
        self,
        messages,
        synthesize=True,
        meta_info=None,
        tool_choice=None,
        tools=None,
        _dropped_turn=None,
        _start_time=None,
    ) -> AsyncIterable[LLMStreamChunk]:
        system, history = self._prepare_history(messages)
        if _dropped_turn:
            history.extend(_dropped_turn)
        raw_tools = self.bolna_tools_raw if tools is None else tools
        parsed_tools = json.loads(raw_tools) if isinstance(raw_tools, str) else raw_tools
        active_tools = parsed_tools if isinstance(parsed_tools, list) else []
        request = self._build_request(system, history, tools=active_tools, tool_choice=tool_choice, stream=True)

        accumulator = ToolCallAccumulator(self.api_params, active_tools, self.language, self.model, self.run_id)

        start_time = _start_time or now_ms()
        first_token_time = None
        latency_data = None

        answer, buffer = "", ""
        self.started_streaming = False
        stop_reason = None
        input_tokens = None
        output_tokens = None
        cached_tokens = None
        tool_indices: dict[int, int] = {}

        def open_stream():
            return self.client.messages.create(**request)

        try:
            response_stream = (
                await self._open_stream_with_deadline(open_stream, open_stream, meta_info, _event_has_output)
            )[0]
            async for event in response_stream:
                now = now_ms()
                event_type = getattr(event, "type", None)

                if not first_token_time and event_type not in ("ping",):
                    first_token_time = now
                    self.started_streaming = True
                    msg_id = getattr(getattr(event, "message", None), "id", None)
                    latency_data = LatencyData(
                        sequence_id=meta_info.get("sequence_id") if meta_info else None,
                        first_token_latency_ms=first_token_time - start_time,
                    )
                    self._log_llm_request_id(response_stream, response_id=msg_id)

                if event_type == "message_start":
                    usage = getattr(getattr(event, "message", None), "usage", None)
                    if usage is not None:
                        input_tokens = getattr(usage, "input_tokens", None)
                        cached_tokens = getattr(usage, "cache_read_input_tokens", None)

                elif event_type == "content_block_start":
                    block = getattr(event, "content_block", None)
                    if getattr(block, "type", None) == "tool_use":
                        if synthesize and buffer.strip():
                            accumulator.note_sent(buffer)
                            yield LLMStreamChunk(data=buffer, end_of_stream=True, latency=latency_data)
                            buffer = ""

                        block_index = getattr(event, "index", 0)
                        tool_idx = tool_indices.setdefault(block_index, len(tool_indices))
                        delta_tc = SimpleNamespace(
                            index=tool_idx,
                            id=getattr(block, "id", ""),
                            function=SimpleNamespace(name=getattr(block, "name", ""), arguments=""),
                        )
                        accumulator.process_delta([delta_tc])

                        pre_call = accumulator.get_pre_call_message(meta_info)
                        if pre_call:
                            yield LLMStreamChunk(
                                data=pre_call[0],
                                end_of_stream=True,
                                latency=latency_data,
                                function_name=pre_call[1],
                                function_message=pre_call[2],
                            )

                elif event_type == "content_block_delta":
                    delta = getattr(event, "delta", None)
                    delta_type = getattr(delta, "type", None)

                    if delta_type == "text_delta":
                        text_chunk = getattr(delta, "text", "")
                        if text_chunk:
                            accumulator.note_content(text_chunk)
                            answer += text_chunk
                            buffer += text_chunk

                            if synthesize and len(buffer) >= self.buffer_size:
                                split = buffer.rsplit(" ", 1)
                                accumulator.note_sent(split[0])
                                yield LLMStreamChunk(data=split[0], end_of_stream=False, latency=latency_data)
                                buffer = split[1] if len(split) > 1 else ""

                    elif delta_type == "input_json_delta":
                        partial_json = getattr(delta, "partial_json", "")
                        block_index = getattr(event, "index", 0)
                        tool_idx = tool_indices.get(block_index)
                        if tool_idx is not None and partial_json:
                            delta_tc = SimpleNamespace(
                                index=tool_idx,
                                id=None,
                                function=SimpleNamespace(name=None, arguments=partial_json),
                            )
                            accumulator.process_delta([delta_tc])

                elif event_type == "content_block_stop":
                    pass

                elif event_type == "message_delta":
                    delta = getattr(event, "delta", None)
                    if getattr(delta, "stop_reason", None):
                        stop_reason = delta.stop_reason
                    usage = getattr(event, "usage", None)
                    if usage is not None:
                        output_tokens = getattr(usage, "output_tokens", None)

                elif event_type == "message_stop":
                    pass

        except APIError as e:
            logger.error(f"Anthropic API error: {e}")
            raise
        except Exception as e:
            logger.error(f"Anthropic unexpected error: {e}")
            raise
        finally:
            self.started_streaming = False

        if latency_data and latency_data.total_stream_duration_ms is None:
            latency_data.total_stream_duration_ms = now_ms() - start_time
        if isinstance(meta_info, dict):
            meta_info["llm_finish_reason"] = stop_reason

        overflowed = stop_reason == "max_tokens"
        usage_kwargs = _usage_kwargs(input_tokens, output_tokens, cached_tokens)
        tool_dispatched = False

        if (stop_reason == "tool_use" or accumulator.final_tool_calls) and accumulator.final_tool_calls:
            model_args = {"model": self.model}
            api_call_payload = accumulator.build_api_payload(model_args, meta_info or {}, answer)
            if api_call_payload:
                words = accumulator.words_after_call(buffer) if synthesize else None
                if words:
                    yield LLMStreamChunk(data=words, end_of_stream=True, latency=latency_data)
                    buffer = ""
                tool_dispatched = True
                yield LLMStreamChunk(
                    data=api_call_payload,
                    end_of_stream=False,
                    latency=latency_data,
                    is_function_call=True,
                    overflowed=overflowed,
                    **usage_kwargs,
                )

        if synthesize and (buffer.strip() or (overflowed and not tool_dispatched)):
            yield LLMStreamChunk(
                data=buffer,
                end_of_stream=True,
                latency=latency_data,
                overflowed=overflowed,
                **usage_kwargs,
            )
        elif not synthesize:
            yield LLMStreamChunk(
                data=answer,
                end_of_stream=True,
                latency=latency_data,
                overflowed=overflowed,
                **usage_kwargs,
            )

    async def generate(self, messages, request_json=False, ret_metadata=False):
        """Non-streaming — used for voicemail detection and completion checks."""
        system, history = self._prepare_history(messages)
        request = self._build_request(system, history, stream=False)

        response = await self.client.messages.create(**request)
        res = "".join(
            block.text for block in (getattr(response, "content", None) or []) if getattr(block, "type", None) == "text"
        )
        return (res, {}) if ret_metadata else res
