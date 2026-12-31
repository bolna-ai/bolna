import json
import re
from typing import Optional

from openai import BadRequestError, APIError

from bolna.constants import (
    END_CALL_FUNCTION_PREFIX,
    IS_USER_ONLINE_MESSAGE,
    LOOKUP_CALL_ID,
    ROUTING_REASONING_ALLOWANCE,
    is_reasoning_model,
)
from bolna.enums import ChatRole, ReasoningEffort, ResponseStreamEvent, ResponseItemType, LogComponent, LogDirection
from bolna.helpers.utils import (
    convert_to_request_log,
    compute_function_pre_call_message,
    now_ms,
)
from .first_chunk_deadline import responses_event_has_output
from .llm import BaseLLM
from .message_models import MessageFormatAdapter, strip_internal_keys
from .routing_stream import read_routing_stream, responses_as_chat_chunks
from .schema_forced_tool_call import force_tools_by_schema
from .tool_call_accumulator import words_after_tool_call
from .types import APIParams, LLMStreamChunk, LatencyData, FunctionCallPayload
from bolna.helpers.function_calling_helpers import (
    dispatchable_tool_names,
    record_unresolved_tool_call,
    redacted_url,
    resolve_tool_name,
    strip_server_owned_ids,
)
from bolna.helpers.logger_config import configure_logger

logger = configure_logger(__name__)

_NARRATED_PREFIX = "functions."
# Where reading a narrated call's name has got to: no prefix read, the prefix read, in the name, in the whitespace
# after the name.
_NO_PREFIX, _NAME_DUE, _IN_NAME, _AFTER_NAME = range(4)


class NarratedCallEnd:
    """Where a narrated tool call closes, functions.x(...) or a leading {...}, reading a streamed reply once."""

    def __init__(self):
        self._read = 0
        # How much of the prefix the reply's last characters spell.
        self._spelled = 0
        self._stage = _NO_PREFIX
        self._named = False
        self._only_whitespace = True
        self._counting = False
        self._depth = 0
        self._in_string = self._escaped = False

    def feed(self, piece):
        """Index in the whole reply just past the call's closing bracket, or -1 while the call is still open."""
        start = 0
        if not self._named:
            bracket = self._opening_bracket(piece)
            if bracket != -1:
                # A named call outranks a leading object, so the count starts over at its bracket.
                start = bracket
                self._named = self._counting = True
                self._depth, self._in_string, self._escaped = 0, False, False
            elif self._only_whitespace and (ink := piece.lstrip()):
                self._only_whitespace = False
                if ink[0] == "{":
                    start = len(piece) - len(ink)
                    self._counting = True
        end = self._count(piece, start) if self._counting else -1
        self._read += len(piece)
        return end

    def _opening_bracket(self, piece):
        """Index in the piece of the bracket that follows functions.x and any whitespace, or -1."""
        spelled, stage = self._spelled, self._stage
        bracket = -1
        for i, char in enumerate(piece):
            if stage >= _IN_NAME and char in "({":
                bracket = i
                break
            if stage in (_NAME_DUE, _IN_NAME) and (char == "_" or char.isalnum()):
                stage = _IN_NAME
            elif stage >= _IN_NAME and char.isspace():
                stage = _AFTER_NAME
            else:
                stage = _NO_PREFIX
            spelled = spelled + 1 if char == _NARRATED_PREFIX[spelled] else int(char == _NARRATED_PREFIX[0])
            if spelled == len(_NARRATED_PREFIX):
                spelled, stage = 0, _NAME_DUE
        self._spelled, self._stage = spelled, stage
        return bracket

    def _count(self, piece, start):
        """Brackets inside double-quoted strings are not counted."""
        depth, in_string, escaped = self._depth, self._in_string, self._escaped
        end = -1
        for i in range(start, len(piece)):
            char = piece[i]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char in "({":
                depth += 1
            elif char in ")}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    if end < len(piece) and piece[end] == ";":
                        end += 1
                    end += self._read
                    break
        self._depth, self._in_string, self._escaped = depth, in_string, escaped
        return end


def _clean_rescue_answer(answer: str) -> str | None:
    """Strip leftover 'functions' / 'functions.xxx' tokens from a rescue textual_response."""
    cleaned = re.sub(r"\bfunctions(\.\w+)?\b", "", answer).strip()
    return cleaned if cleaned else None


# end_call written into the reply instead of called: its name in any form, or its reason argument as a JSON key.
_END_CALL_NAME_AS_TEXT = re.compile(
    rf"(?:[\[(`][^\[\]()`\n]{{0,40}}?)?(?:\bdef\s+)?(?:\bfunctions\.|(?<![\w.]))(?:{END_CALL_FUNCTION_PREFIX}|endCall)(?!\w)"
)
_END_CALL_AS_TEXT = re.compile(rf'{_END_CALL_NAME_AS_TEXT.pattern}|[{{`]?\s*"reason"\s*:')


def _written_end_call(offered):
    """How end_call reads when written as text: a bare "reason" key is end_call's only if no other tool takes one."""
    for tool in offered:
        function = tool.get("function") or {}
        properties = (function.get("parameters") or {}).get("properties") or {}
        if function.get("name") != END_CALL_FUNCTION_PREFIX and "reason" in properties:
            return _END_CALL_NAME_AS_TEXT
    return _END_CALL_AS_TEXT


def _new_items_start(messages):
    """Index of the first message after the last assistant message, where a chained request begins."""
    for i in range(len(messages) - 1, -1, -1):
        # The "are you still there" nudge and the engine's own lookup never came from the model.
        if (
            messages[i].get("role") == ChatRole.ASSISTANT
            and messages[i].get("message_category") != IS_USER_ONLINE_MESSAGE
            and not any(call.get("id") == LOOKUP_CALL_ID for call in messages[i].get("tool_calls") or [])
        ):
            return i + 1
    return 0


def _system_prompt(messages):
    return messages[0].get("content") if messages and messages[0].get("role") == ChatRole.SYSTEM else None


def _last_assistant_turn_end(messages):
    """Index past the last assistant message and the tool outputs answering it."""
    i = _new_items_start(messages)
    while i < len(messages) and messages[i].get("role") == ChatRole.TOOL:
        i += 1
    return i


class OpenAICompatibleLLM(BaseLLM):
    """Base class for OpenAI-API-compatible LLM providers.

    Subclasses must:
    - Call _init_responses_api() during __init__
    - Override _responses_client property if they need a different client
    """

    # Both are set by subclasses whose self.model is a deployment name rather than the model itself.
    _request_log_model = None
    _model_family = None

    # Set by subclasses whose backend cannot force tool_choice (SCHEMA_FORCED_TOOL_PROVIDERS).
    _forces_tools_by_schema = False

    # Set by subclasses whose router thinks on the Responses API (routes_thinking_on_responses).
    _routes_on_responses = False

    # Set by subclasses whose provider traces a routing request by another id header (AzureLLM).
    _client_request_id_headers = ("X-Client-Request-Id",)

    # The system prompt the Responses chain was built on; None until a request records one.
    _chain_system_prompt = None

    # A reasoning summary streams ahead of the answer text, so it is opt-in: requesting one costs
    # time to first spoken token on a live call. Set from config by subclasses; None omits it.
    reasoning_summary = None

    @property
    def request_log_model(self):
        """Provider-qualified model name, so request logs key the same way the task manager records."""
        return self._request_log_model or self.model

    @property
    def model_family(self):
        """Model self.model actually serves; family checks must use this, not the deployment name."""
        return self._model_family or self.model

    @staticmethod
    def _find_tool_call_end(text):
        """Return the index after the closing brace/paren of a text tool call
        (functions.x(...), a leading name(...) or name{...}, or a bare {...} object), or -1 if
        incomplete. Brackets inside double-quoted strings are not counted."""
        m = re.search(r"functions\.\w+\s*[({]", text) or re.match(r"[\s`\[(]*\w+\s*[({]", text)
        if m:
            start = m.end() - 1
        elif text.lstrip().startswith("{"):
            start = text.index("{")
        else:
            return -1
        depth = 0
        in_string = escaped = False
        for i in range(start, len(text)):
            if in_string:
                if escaped:
                    escaped = False
                elif text[i] == "\\":
                    escaped = True
                elif text[i] == '"':
                    in_string = False
            elif text[i] == '"':
                in_string = True
            elif text[i] in "({":
                depth += 1
            elif text[i] in ")}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    while end < len(text) and text[end] in ";]`":
                        end += 1
                    return end
        return -1

    @staticmethod
    def _find_offered_tool_name(text, offered):
        """Earliest offered tool name in text (longest wins on a tie, to prefer the most specific),
        or None. Used to recover which tool a captured narration fragment refers to."""
        best, best_i = None, len(text) + 1
        for t in offered or []:
            name = (t.get("function") or {}).get("name")
            if not name or (i := text.find(name)) == -1:
                continue
            if i < best_i or (i == best_i and len(name) > len(best or "")):
                best, best_i = name, i
        return best

    @staticmethod
    def _find_text_tool_call_start(text, offered, tool_choice=None):
        """Earliest index where a narrated tool call begins: a `functions.` prefix, or an offered
        tool name that sits inside an unclosed { } wrapper (e.g. {type:transfer_call_..}). A bare
        tool name in plain text is left as speech, so a tool named like a common word ('book') never
        triggers on an ordinary sentence. Under a forced function, a reply that opens with { is
        the call's arguments written as text. Returns -1 if none."""
        if isinstance(tool_choice, dict) and text.lstrip().startswith("{"):
            return 0
        idx = -1
        m = re.search(r"functions\.\w", text)
        if m:
            idx = m.start()
        for t in offered or []:
            name = (t.get("function") or {}).get("name")
            if not name or (i := text.find(name)) == -1:
                continue
            brace = text.rfind("{", 0, i)
            if brace == -1 or "}" in text[brace:i]:
                continue  # not inside a { } wrapper -> ordinary speech, not a tool call
            if idx == -1 or brace < idx:
                idx = brace
        return idx

    @staticmethod
    def _parse_text_tool_call(text):
        """Parse functions.name({...}) or functions.name { ... } from text.

        Returns (func_name, args_json_str) or None if unparseable.
        Handles both strict JSON and JS-style unquoted keys.
        """
        m = re.search(r"functions\.(\w+)\s*([({])", text)
        if not m:
            return None

        func_name = m.group(1)
        start = m.start(2)
        depth = 0
        end = -1
        for i in range(start, len(text)):
            if text[i] in "({":
                depth += 1
            elif text[i] in ")}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break

        if end == -1:
            return None

        raw = text[start:end]
        if raw.startswith("("):
            raw = raw[1:-1].strip()
        if not raw:
            return func_name, "{}"

        try:
            json.loads(raw)
            return func_name, raw
        except json.JSONDecodeError:
            pass

        # Fix JS-style unquoted keys: notes: "..." → "notes": "..."
        fixed = re.sub(r'(?<!["\w])([a-zA-Z_]\w*)\s*:', r'"\1":', raw)
        try:
            json.loads(fixed)
            return func_name, fixed
        except json.JSONDecodeError:
            logger.warning(f"Could not parse text tool call args for {func_name}: {raw[:100]}")
            return None

    @staticmethod
    def _parse_forced_arguments(text, tool_choice):
        """(func_name, args_json_str) when a forced function's arguments come back as a bare JSON
        object, or None. Constrained Gemma can pad whitespace after a value until max_tokens; an
        object cut off in that padding is closed, as every value before the padding is whole."""
        name = (tool_choice.get("function") or {}).get("name") if isinstance(tool_choice, dict) else None
        body = text.strip()
        if not name or not body.startswith("{"):
            return None
        candidates = [body, body.rstrip(",") + "}"] if text[-1:].isspace() and body != "{" else [body]
        for candidate in candidates:
            try:
                args = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            inner = args.get("arguments", args.get("parameters"))
            # An endpoint that ignores tool_choice may wrap the call as {"name", "arguments" or "parameters"}.
            if args.get("name") == name and isinstance(inner, dict):
                return name, json.dumps(inner)
            return name, candidate
        return None

    def _try_rescue_text_tool_call(self, text, model_args, meta_info, answer, latency_data):
        """Attempt to execute a tool call that was output as plain text instead of delta.tool_calls.

        Parses the text, builds FunctionCallPayload directly from api_params, and returns an
        LLMStreamChunk with is_function_call=True. Returns None if rescue is not possible
        (no tools registered, unknown function, or unparseable args) so the caller can fall
        back to sending the raw text to TTS.
        """
        if not self.trigger_function_call:
            return None

        # Respect per-call tool visibility (node scoping): only rescue a tool offered this turn.
        offered = model_args.get("tools") or []
        if isinstance(offered, str):
            offered = json.loads(offered)

        if re.search(r"\bdef\s+\w+\s*\(", text):
            logger.warning(f"Text tool call rescue: a tool definition was written out, dropping: {text[:60]!r}")
            return None

        parsed = self._parse_text_tool_call(text)
        forced = None if parsed else self._parse_forced_arguments(text, model_args.get("tool_choice"))
        if parsed or forced:
            func_name, args_str = parsed or forced
            args_recovered = False
        else:
            # No functions.NAME(...) form — e.g. a {type:transfer_call_..} shape, a truncated call,
            # or a mangled wrapper. Recover by matching any offered tool name; fire only if it needs
            # no model args (the required-args gate below).
            func_name = self._find_offered_tool_name(text, offered)
            if not func_name and _written_end_call(offered).search(text):
                func_name = END_CALL_FUNCTION_PREFIX
            if not func_name:
                return None
            args_str, args_recovered = "{}", True

        func_name = resolve_tool_name(func_name, self.api_params)
        if func_name not in self.api_params:
            logger.warning(f"Text tool call rescue: '{func_name}' not in api_params, falling back to TTS")
            return None

        tool_spec = next((t for t in offered if t.get("function", {}).get("name") == func_name), None)
        if tool_spec is None:
            logger.warning(f"Text tool call rescue: '{func_name}' not offered this turn, falling back to TTS")
            return None

        # end_call needs only its reason; hanging up beats leaving a goodbye with an open call.
        if func_name == END_CALL_FUNCTION_PREFIX and '"reason"' not in args_str:
            reason = re.search(r"reason\W{1,8}(\w+)", text)
            args_str = json.dumps({"reason": reason.group(1) if reason else "written_as_text"})
            args_recovered = False

        if args_recovered and (tool_spec["function"].get("parameters") or {}).get("required"):
            logger.warning(f"Text tool call rescue: '{func_name}' recovered by name but needs model args, dropping")
            return None

        required = (tool_spec["function"].get("parameters") or {}).get("required") or []
        if forced and not set(required) <= json.loads(args_str).keys():
            logger.warning(f"Text tool call rescue: '{func_name}' was cut off before its required args, dropping")
            return None

        func_conf = self.api_params[func_name]
        method = func_conf.get("method")

        api_call_payload = FunctionCallPayload(
            url=func_conf.get("url"),
            method=method.lower() if method else None,
            param=func_conf.get("param"),
            api_token=func_conf.get("api_token"),
            headers=func_conf.get("headers"),
            model_args=model_args,
            meta_info=meta_info,
            called_fun=func_name,
            model_response=[
                {
                    "index": 0,
                    "id": f"rescued_{func_name}",
                    "function": {"name": func_name, "arguments": args_str},
                    "type": "function",
                }
            ],
            tool_call_id=f"rescued_{func_name}",
            textual_response=_clean_rescue_answer(answer),
        )

        # Mirror ToolCallAccumulator.build_api_payload: validate required keys against the tool spec
        try:
            parsed_args = json.loads(args_str)
            if tool_spec and tool_spec["function"].get("parameters") is not None:
                required_keys = tool_spec["function"]["parameters"].get("required", [])
                missing = [k for k in required_keys if k not in parsed_args]
                if missing:
                    logger.warning(
                        f"Text tool call rescue: '{func_name}' missing required args {missing}, zeroing resp"
                    )
                    api_call_payload.resp = None
                    return LLMStreamChunk(
                        data=api_call_payload, end_of_stream=False, latency=latency_data, is_function_call=True
                    )
            api_call_payload.arguments = dict(parsed_args)
            logger.info(f"Text tool call rescue succeeded: {func_name}")
        except Exception as e:
            logger.error(f"Text tool call rescue: failed to apply args for {func_name}: {e}")
            api_call_payload.resp = None

        return LLMStreamChunk(data=api_call_payload, end_of_stream=False, latency=latency_data, is_function_call=True)

    async def _hold_written_end_call(self, chunks, tools, synthesize, meta_info):
        """Pass a turn's chunks on, keeping an end_call the model wrote into its words out of speech, and run it.

        Words from a written end_call on are held to the end of the turn, where end_call runs with the reason they
        give, unless the stream made a tool call itself. The task manager stops reading at a call, so the words
        passed on are ended with end_of_stream first, and only those words go into the turn's history."""
        offered = self._parse_tools(tools)
        if not any((t.get("function") or {}).get("name") == END_CALL_FUNCTION_PREFIX for t in offered):
            async for chunk in chunks:
                yield chunk
            return
        written = _written_end_call(offered)
        spoken, held, turn_open, last, called = "", None, False, None, False
        async for chunk in chunks:
            if chunk.is_function_call and not called:
                if turn_open:
                    yield LLMStreamChunk(data="", end_of_stream=True, latency=chunk.latency)
                if synthesize and (held is not None or str(chunk.data.tool_call_id or "").startswith("rescued_")):
                    chunk.data.textual_response = _clean_rescue_answer(spoken)
                held, called = None, True
            if called or chunk.function_name or not isinstance(chunk.data, str):
                yield chunk
                continue
            last, text = chunk, chunk.data
            if held is None and (m := written.search(text)):
                held, text = text[m.start() :], text[: m.start()]
            elif held is not None:
                held, text = f"{held} {text}", ""
            spoken = f"{spoken} {text}" if text else spoken
            if held is None:
                turn_open = (turn_open or bool(text)) and not chunk.end_of_stream
                yield chunk
            elif text and synthesize:
                turn_open = True
                yield chunk.model_copy(update={"data": text, "end_of_stream": False})
        if held is None:
            return
        end = self._find_tool_call_end(held)
        call, after = (held, "") if end == -1 else (held[:end], held[end:])
        if m := written.search(after):
            after = after[: m.start()]
        rescue = self._try_rescue_text_tool_call(call, {"tools": offered}, meta_info, f"{spoken} {after}", last.latency)
        if rescue is None:
            logger.warning(f"Written end_call could not run, dropping it: {call[:80]!r}")
            yield last.model_copy(update={"data": "" if synthesize else spoken.strip(), "end_of_stream": True})
            return
        if synthesize:
            yield LLMStreamChunk(data=after, end_of_stream=True, latency=last.latency)
        if self.use_responses_api:
            # The stored response never made this call, so the next request cannot chain from it.
            self.invalidate_response_chain()
        usage = ("input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens", "reasoning_content")
        yield rescue.model_copy(update={field: getattr(last, field) for field in usage})

    def _init_first_chunk_deadline(self):
        """Reasoning models think before their first chunk, so they never get the deadline."""
        if not is_reasoning_model(self.model_family):
            super()._init_first_chunk_deadline()

    def _init_responses_api(self, use_responses_api: bool = False, compact_threshold: Optional[int] = None):
        self.use_responses_api = use_responses_api
        self.previous_response_id = None
        self._in_flight_response_id: Optional[str] = None
        self._pending_call_ids: set[str] = set()
        self.compact_threshold = compact_threshold
        self._interruption_hint: Optional[str] = None

    def fail_fast(self):
        super().fail_fast()
        for name in ("async_client", "_responses_api_client"):
            client = getattr(self, name, None)
            if client is not None:
                setattr(self, name, client.with_options(max_retries=0))

    @property
    def _responses_client(self):
        """Return the async client for Responses API calls.

        Default: ``self.async_client``. Override in subclasses that need a
        different client (e.g. Azure v1 endpoint).
        """
        return self.async_client

    def _build_responses_input(self, messages):
        """Build (instructions, input_items): chained when the head completed and tool outputs are in, else full history."""
        hint = self._interruption_hint
        self._interruption_hint = None

        chained = bool(self.previous_response_id)
        if chained and self.previous_response_id == self._in_flight_response_id:
            logger.info("Chain head never completed, sending full context")
            self.previous_response_id = None
            self._pending_call_ids = set()
            chained = False
        if chained and self._pending_call_ids:
            completed = {m.get("tool_call_id") for m in messages if m.get("role") == ChatRole.TOOL}
            if not self._pending_call_ids.issubset(completed):
                logger.info("Pending tool call outputs missing, sending full context")
                self.previous_response_id = None
                chained = False
        system_prompt = _system_prompt(messages)
        if chained and self._chain_system_prompt is not None and system_prompt != self._chain_system_prompt:
            # A chained request does not resend the system prompt, so a changed one needs the full context.
            logger.info("System prompt changed since the chain began, sending full context")
            self.previous_response_id = None
            self._pending_call_ids = set()
            chained = False
        self._chain_system_prompt = system_prompt
        if chained:
            instructions, new_items = self._extract_new_input(messages)
            history_items = []
        else:
            split = _last_assistant_turn_end(messages)
            instructions, history_items = MessageFormatAdapter.chat_to_responses_input(messages[:split])
            _, new_items = MessageFormatAdapter.chat_to_responses_input(messages[split:])
            # Full history holds only what was heard, so a reply nobody heard leaves nothing to qualify.
            if hint is not None and not hint.strip():
                hint = None
        hint_items = [] if hint is None else [self._build_interruption_hint_item(hint)]
        return instructions, [*history_items, *hint_items, *new_items]

    @staticmethod
    def _build_interruption_hint_item(heard_text: str) -> dict:
        heard = (heard_text or "").strip()
        return {
            "type": ResponseItemType.MESSAGE,
            "role": "developer",
            "content": (
                f'[Your previous response was interrupted. The user only heard: "{heard}". Adapt accordingly.]'
            ),
        }

    def set_interruption_hint(self, heard_text: Optional[str]) -> None:
        """Record what the user heard before barge-in. Consumed on next build."""
        self._interruption_hint = "" if heard_text is None else heard_text

    def _extract_new_input(self, messages):
        """Send only items after the last assistant; prior context (including system) lives on the chain."""
        _, input_items = MessageFormatAdapter.chat_to_responses_input(messages[_new_items_start(messages) :])
        return "", input_items

    @staticmethod
    def _is_stale_response_error(error):
        """Check if an API error is likely due to a stale previous_response_id.

        All known stale-response errors from OpenAI are BadRequestError
        (HTTP 400). Since this is only called when previous_response_id is
        set, a BadRequestError is most likely caused by it. The retry is
        self-limiting: it clears the ID, so a second failure will raise the
        real error.
        """
        return isinstance(error, BadRequestError)

    def _parse_tools(self, tools=None):
        """Parse tools from string or list format. ``tools`` overrides ``self.tools`` when given."""
        if not self.trigger_function_call:
            return []
        src = tools if tools is not None else self.tools
        parsed = json.loads(src) if isinstance(src, str) else src
        return strip_server_owned_ids(parsed)

    async def _route_completion(self, model_args):
        """Issue the routing completion. Returns (completion, overflowed). Azure overrides for PTU overflow."""
        return await self.async_client.chat.completions.create(**model_args), False

    async def route(self, messages, tools, tool_choice="required", meta_info=None):
        # Sent so the provider can trace a routing call that never answered; the graph agent logs the same id.
        client_request_id = (meta_info or {}).get("client_request_id")
        # Same SSRF guard the streaming path runs before reaching a customer base_url.
        guard = getattr(self, "_ensure_base_url_allowed", None)
        if guard:
            await guard()
        parsed_tools = json.loads(tools) if isinstance(tools, str) else tools
        model_args = {
            **self.model_args,
            "messages": strip_internal_keys(messages),
            "tools": parsed_tools,
            "tool_choice": tool_choice,
            "parallel_tool_calls": False,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if client_request_id:
            model_args["extra_headers"] = dict.fromkeys(self._client_request_id_headers, client_request_id)
        if self._routes_on_responses and model_args.get("reasoning_effort") not in (None, ReasoningEffort.NONE.value):
            return await read_routing_stream(await self._route_responses(model_args), parsed_tools)
        if "reasoning_effort" in model_args:  # gpt-5 family fixes temperature, so leave it unset
            model_args.pop("temperature", None)
        else:
            model_args["temperature"] = 0.0
        forced = force_tools_by_schema(model_args, reason_first=True) if self._forces_tools_by_schema else None
        stream, overflowed = await self._route_completion(model_args)
        if forced:
            stream = forced.stream(stream)
        return await read_routing_stream(stream, parsed_tools, overflowed)

    async def _route_responses(self, model_args):
        """Route on the Responses API: Chat Completions refuses tools beside a reasoning effort."""
        _, input_items = MessageFormatAdapter.chat_to_responses_input(model_args["messages"])
        create_kwargs = {
            "model": model_args["model"],
            "input": input_items,
            "tools": MessageFormatAdapter.chat_tools_to_responses_tools(model_args["tools"]),
            "tool_choice": MessageFormatAdapter.chat_tool_choice_to_responses(model_args["tool_choice"]),
            "parallel_tool_calls": False,
            "reasoning": {"effort": model_args["reasoning_effort"]},
            "store": False,
            "stream": True,
            "extra_headers": model_args.get("extra_headers"),
        }
        if model_args.get("service_tier"):
            create_kwargs["service_tier"] = model_args["service_tier"]
        cap = model_args.get("max_completion_tokens") or model_args.get("max_tokens")
        if cap:
            create_kwargs["max_output_tokens"] = cap + ROUTING_REASONING_ALLOWANCE
        return responses_as_chat_chunks(await self._responses_client.responses.create(**create_kwargs))

    def restart_response_chain(self):
        self.previous_response_id = None
        self._in_flight_response_id = None
        self._pending_call_ids = set()

    def invalidate_response_chain(self):
        self.restart_response_chain()
        self._interruption_hint = None

    def _on_response_created(self, response_id):
        self.previous_response_id = response_id
        self._in_flight_response_id = response_id

    def _on_response_completed(self, response_id, call_ids):
        if response_id:
            self.previous_response_id = response_id
        self._in_flight_response_id = None
        self._pending_call_ids = set(call_ids)

    def _build_function_call_chunk(
        self,
        func_call_args,
        func_call_names,
        func_call_ids,
        responses_tools,
        create_kwargs,
        meta_info,
        answer,
        received_textual,
        latency_data,
    ):
        """Build LLMStreamChunk with FunctionCallPayload from accumulated function call data, or None."""
        if not (func_call_args and self.trigger_function_call):
            return None

        first_item_id = next(iter(func_call_args))
        func_name = func_call_names[first_item_id]
        call_id = func_call_ids[first_item_id]
        arguments_str = func_call_args[first_item_id]

        if func_name not in dispatchable_tool_names(responses_tools, self.api_params):
            record_unresolved_tool_call(func_name, meta_info, self.model)
            return None

        func_conf = APIParams.model_validate(self.api_params[func_name])
        logger.info(
            "Payload to send %s func=%s url=%s method=%s",
            arguments_str,
            func_name,
            redacted_url(func_conf.url),
            func_conf.method,
        )

        api_call_payload = FunctionCallPayload(
            url=func_conf.url,
            method=func_conf.method.lower() if func_conf.method else None,
            param=func_conf.param,
            api_token=func_conf.api_token,
            headers=func_conf.headers,
            model_args=create_kwargs,
            meta_info=meta_info,
            called_fun=func_name,
            model_response=[
                {
                    "index": 0,
                    "id": call_id,
                    "function": {"name": func_name, "arguments": arguments_str},
                    "type": "function",
                }
            ],
            tool_call_id=call_id,
            textual_response=answer.strip() if received_textual else None,
        )

        tool_spec = next(t for t in responses_tools if resolve_tool_name(t["name"], self.api_params) == func_name)
        try:
            parsed_args = json.loads(arguments_str)
            required_keys = tool_spec.get("parameters", {}).get("required", [])
            if tool_spec.get("parameters") is not None and all(k in parsed_args for k in required_keys):
                convert_to_request_log(
                    arguments_str,
                    meta_info,
                    self.request_log_model,
                    LogComponent.LLM,
                    direction=LogDirection.RESPONSE,
                    is_cached=False,
                    run_id=self.run_id,
                )
                api_call_payload.arguments = dict(parsed_args)
            else:
                api_call_payload.resp = None
        except (json.JSONDecodeError, KeyError) as e:
            logger.error(f"Error parsing function arguments: {e}")
            api_call_payload.resp = None

        return LLMStreamChunk(data=api_call_payload, end_of_stream=False, latency=latency_data, is_function_call=True)

    def _build_responses_create_kwargs(
        self, messages, meta_info, request_json, tool_choice, *, store=True, stream=None, tools=None
    ):
        """Build create kwargs common to both HTTP SSE and WebSocket streaming paths."""
        _, input_items = self._build_responses_input(messages)
        responses_tools = MessageFormatAdapter.chat_tools_to_responses_tools(self._parse_tools(tools))

        create_kwargs = {
            "model": self.model,
            "input": input_items,
            "store": store,
            "truncation": "auto",
            "max_output_tokens": self.max_tokens,
            "temperature": self.temperature,
        }

        if stream is not None:
            create_kwargs["stream"] = stream

        if self.compact_threshold:
            create_kwargs["context_management"] = [{"type": "compaction", "compact_threshold": self.compact_threshold}]

        service_tier = self.model_args.get("service_tier")
        if service_tier:
            create_kwargs["service_tier"] = service_tier

        if is_reasoning_model(self.model_family):
            create_kwargs["temperature"] = 1
            reasoning_effort = self.model_args.get("reasoning_effort")
            reasoning_config = {}
            if reasoning_effort:
                reasoning_config["effort"] = reasoning_effort
            if self.reasoning_summary:
                reasoning_config["summary"] = self.reasoning_summary
            create_kwargs["reasoning"] = reasoning_config
            verbosity = self.model_args.get("verbosity")
            if verbosity:
                create_kwargs.setdefault("text", {})["verbosity"] = verbosity
            # Preserves reasoning across full-history fallbacks; no-op when chain is alive.
            create_kwargs["include"] = ["reasoning.encrypted_content"]

        if self.previous_response_id:
            create_kwargs["previous_response_id"] = self.previous_response_id

        if responses_tools:
            create_kwargs["tools"] = responses_tools
            create_kwargs["tool_choice"] = MessageFormatAdapter.chat_tool_choice_to_responses(tool_choice or "auto")
            create_kwargs["parallel_tool_calls"] = False

        if request_json:
            create_kwargs.setdefault("text", {})["format"] = {"type": "json_object"}

        return create_kwargs, responses_tools

    async def _generate_stream_responses(
        self,
        messages,
        synthesize=True,
        request_json=False,
        meta_info=None,
        tool_choice=None,
        tools=None,
        retry_on_empty=True,
        started_at=None,
    ):
        """``started_at`` carries a retried turn's original start so its latency includes the failed attempt."""
        if not messages:
            raise ValueError("No messages provided")

        create_kwargs, responses_tools = self._build_responses_create_kwargs(
            messages, meta_info, request_json, tool_choice, store=True, stream=True, tools=tools
        )

        answer, buffer = "", ""
        func_call_args = {}
        func_call_names = {}
        func_call_ids = {}
        gave_pre_call_msg = False
        received_textual = False
        spoke_before_call = False
        filler_given = False
        sent_after_call = False
        reasoning_summary_parts = []

        start_time = started_at if started_at is not None else now_ms()
        first_token_time = None
        latency_data = None
        service_tier = None
        llm_host = getattr(self, "llm_host", None)
        response_usage = None
        incomplete = False
        incomplete_reason = None

        def open_stream():
            return self._responses_client.responses.create(**create_kwargs)

        try:
            stream, opened_at = await self._open_stream_with_deadline(
                open_stream, open_stream, meta_info, responses_event_has_output
            )
        except Exception as e:
            if self.previous_response_id and self._is_stale_response_error(e):
                logger.warning(f"Stale previous_response_id, retrying with full history: {e}")
                if isinstance(meta_info, dict):
                    meta_info.setdefault("_non_fatal_errors", []).append(
                        {"error_type": "stale_response_id", "error": str(e), "model": self.model}
                    )
                self.previous_response_id = None
                async for chunk in self._generate_stream_responses(
                    messages,
                    synthesize,
                    request_json,
                    meta_info,
                    tool_choice,
                    tools,
                    retry_on_empty=retry_on_empty,
                    started_at=start_time,
                ):
                    yield chunk
                return
            logger.error(f"Responses API error: {e}")
            raise

        # From the open, not response.created: the first-chunk read-ahead replays that event only at first output.
        connection_latency_ms = round(opened_at - start_time, 2)
        async for event in stream:
            now = now_ms()

            if event.type == ResponseStreamEvent.CREATED:
                self._on_response_created(event.response.id)
                self._log_llm_request_id(stream, event.response.id)
                service_tier = getattr(event.response, "service_tier", None)
                if latency_data is None:
                    latency_data = LatencyData(
                        sequence_id=meta_info.get("sequence_id") if meta_info else None,
                        connection_latency_ms=connection_latency_ms,
                    )
                else:
                    latency_data.connection_latency_ms = connection_latency_ms
                continue

            if event.type == ResponseStreamEvent.FAILED:
                error_info = getattr(event.response, "error", None) or getattr(event.response, "last_error", None)
                logger.error(f"Responses API stream failed: {error_info}")
                self.invalidate_response_chain()
                raise APIError(message=f"Response failed: {error_info}", request=None, body=None)

            if event.type == ResponseStreamEvent.INCOMPLETE:
                incomplete = True
                incomplete_reason = getattr(getattr(event.response, "incomplete_details", None), "reason", None)
                logger.warning(f"Responses API stream incomplete, reason={incomplete_reason}")
                self.invalidate_response_chain()
                break

            if not first_token_time and event.type in (
                ResponseStreamEvent.OUTPUT_TEXT_DELTA,
                ResponseStreamEvent.FUNCTION_CALL_ARGS_DELTA,
            ):
                first_token_time = now
                self.started_streaming = True
                latency_data = LatencyData(
                    sequence_id=meta_info.get("sequence_id") if meta_info else None,
                    first_token_latency_ms=first_token_time - start_time,
                    total_stream_duration_ms=None,
                    connection_latency_ms=connection_latency_ms,
                    service_tier=service_tier,
                    llm_host=llm_host,
                    reasoning_effort=self.model_args.get("reasoning_effort"),
                    verbosity=self.model_args.get("verbosity"),
                )

            if event.type == ResponseStreamEvent.OUTPUT_TEXT_DELTA:
                received_textual = True
                answer += event.delta
                buffer += event.delta
                if synthesize and len(buffer) >= self.buffer_size:
                    split = buffer.rsplit(" ", 1)
                    sent_after_call = sent_after_call or bool(func_call_args and split[0].strip())
                    yield LLMStreamChunk(data=split[0], end_of_stream=False, latency=latency_data)
                    buffer = split[1] if len(split) > 1 else ""

            elif event.type == ResponseStreamEvent.OUTPUT_ITEM_ADDED:
                item = event.item
                if item.type == ResponseItemType.FUNCTION_CALL:
                    if buffer:
                        sent_after_call = sent_after_call or bool(func_call_args and buffer.strip())
                        yield LLMStreamChunk(data=buffer, end_of_stream=True, latency=latency_data)
                        buffer = ""
                    if not func_call_args:
                        spoke_before_call = bool(answer.strip())
                    func_call_args[item.id] = ""
                    func_name = resolve_tool_name(item.name, self.api_params)
                    func_call_names[item.id] = func_name
                    func_call_ids[item.id] = item.call_id

                    # A tool not offered this turn is dropped later, so a filler would promise a reply that never comes.
                    if (
                        not gave_pre_call_msg
                        and not received_textual
                        and self.trigger_function_call
                        and func_name in dispatchable_tool_names(responses_tools, self.api_params)
                    ):
                        gave_pre_call_msg = True
                        func_params = self.api_params.get(func_name)
                        api_tool_pre_call_message = (
                            APIParams.model_validate(func_params).pre_call_message if func_params else None
                        )
                        detected_lang = meta_info.get("detected_language") if meta_info else None
                        active_language = detected_lang or self.language
                        pre_msg = compute_function_pre_call_message(
                            active_language, func_name, api_tool_pre_call_message
                        )
                        filler_given = pre_msg is not None
                        if pre_msg:
                            yield LLMStreamChunk(
                                data=pre_msg,
                                end_of_stream=True,
                                latency=latency_data,
                                function_name=func_name,
                                function_message=api_tool_pre_call_message,
                            )

            elif event.type == ResponseStreamEvent.FUNCTION_CALL_ARGS_DELTA:
                func_call_args[event.item_id] = func_call_args.get(event.item_id, "") + event.delta

            elif event.type == ResponseStreamEvent.REASONING_SUMMARY_TEXT_DELTA:
                reasoning_summary_parts.append(event.delta)

            elif event.type == ResponseStreamEvent.COMPLETED:
                self._on_response_completed(getattr(event.response, "id", None), func_call_ids.values())
                service_tier = service_tier or getattr(event.response, "service_tier", None)
                if hasattr(event.response, "usage") and event.response.usage:
                    response_usage = event.response.usage
                break

        # Nothing was yielded yet, so a retry cannot duplicate speech.
        if incomplete and not answer and not func_call_args and retry_on_empty:
            logger.warning(f"Responses API returned no output (reason={incomplete_reason}), retrying once")
            if isinstance(meta_info, dict):
                meta_info.setdefault("_non_fatal_errors", []).append(
                    {"error_type": "incomplete_empty_response", "error": incomplete_reason, "model": self.model}
                )
            async for chunk in self._generate_stream_responses(
                messages,
                synthesize,
                request_json,
                meta_info,
                tool_choice,
                tools,
                retry_on_empty=False,
                started_at=start_time,
            ):
                yield chunk
            return

        if latency_data:
            latency_data.total_stream_duration_ms = now_ms() - start_time
            if service_tier:
                latency_data.service_tier = service_tier

        fc_chunk = self._build_function_call_chunk(
            func_call_args,
            func_call_names,
            func_call_ids,
            responses_tools,
            create_kwargs,
            meta_info,
            answer,
            received_textual,
            latency_data,
        )
        if fc_chunk:
            words = (
                words_after_tool_call(buffer, spoke_before_call, filler_given, sent_after_call) if synthesize else None
            )
            if words:
                yield LLMStreamChunk(data=words, end_of_stream=True, latency=latency_data)
                buffer = ""
            if response_usage:
                fc_chunk.input_tokens = getattr(response_usage, "input_tokens", None)
                fc_chunk.output_tokens = getattr(response_usage, "output_tokens", None)
                _od = getattr(response_usage, "output_tokens_details", None)
                if _od:
                    fc_chunk.reasoning_tokens = getattr(_od, "reasoning_tokens", None)
                _id = getattr(response_usage, "input_tokens_details", None)
                if _id:
                    fc_chunk.cached_tokens = getattr(_id, "cached_tokens", None)
            yield fc_chunk

        usage_kwargs = {}
        if response_usage:
            usage_kwargs["input_tokens"] = getattr(response_usage, "input_tokens", None)
            usage_kwargs["output_tokens"] = getattr(response_usage, "output_tokens", None)
            output_details = getattr(response_usage, "output_tokens_details", None)
            if output_details:
                usage_kwargs["reasoning_tokens"] = getattr(output_details, "reasoning_tokens", None)
            input_details = getattr(response_usage, "input_tokens_details", None)
            if input_details:
                usage_kwargs["cached_tokens"] = getattr(input_details, "cached_tokens", None)

        reasoning_content = "".join(reasoning_summary_parts) if reasoning_summary_parts else None
        if reasoning_content:
            usage_kwargs["reasoning_content"] = reasoning_content

        if synthesize:
            yield LLMStreamChunk(data=buffer, end_of_stream=True, latency=latency_data, **usage_kwargs)
        else:
            yield LLMStreamChunk(data=answer, end_of_stream=True, latency=latency_data, **usage_kwargs)

        self.started_streaming = False

    async def _generate_responses(self, messages, request_json=False, ret_metadata=False, meta_info=None):
        _, input_items = self._build_responses_input(messages)

        create_kwargs = {
            "model": self.model,
            "input": input_items,
            "store": True,
            "truncation": "auto",
            "max_output_tokens": self.max_tokens,
            "temperature": 0.0,  # Intentional: non-streaming uses deterministic output
        }

        if self.compact_threshold:
            create_kwargs["context_management"] = [{"type": "compaction", "compact_threshold": self.compact_threshold}]

        service_tier = self.model_args.get("service_tier")
        if service_tier:
            create_kwargs["service_tier"] = service_tier

        if is_reasoning_model(self.model_family):
            create_kwargs["temperature"] = 1
            reasoning_config = {}
            reasoning_effort = self.model_args.get("reasoning_effort")
            if reasoning_effort:
                reasoning_config["effort"] = reasoning_effort
            if self.reasoning_summary:
                reasoning_config["summary"] = self.reasoning_summary
            create_kwargs["reasoning"] = reasoning_config
            verbosity = self.model_args.get("verbosity")
            if verbosity:
                create_kwargs.setdefault("text", {})["verbosity"] = verbosity
            create_kwargs["include"] = ["reasoning.encrypted_content"]

        if self.previous_response_id:
            create_kwargs["previous_response_id"] = self.previous_response_id

        if request_json:
            create_kwargs.setdefault("text", {})["format"] = {"type": "json_object"}

        llm_host = getattr(self, "llm_host", None)

        try:
            response = await self._responses_client.responses.create(**create_kwargs)
            self.previous_response_id = response.id
            res = response.output_text

            if ret_metadata:
                metadata = {
                    "llm_host": llm_host,
                    "service_tier": getattr(response, "service_tier", None),
                }
                if hasattr(response, "usage") and response.usage:
                    metadata["input_tokens"] = getattr(response.usage, "input_tokens", None)
                    metadata["output_tokens"] = getattr(response.usage, "output_tokens", None)
                    output_details = getattr(response.usage, "output_tokens_details", None)
                    if output_details:
                        metadata["reasoning_tokens"] = getattr(output_details, "reasoning_tokens", None)
                    input_details = getattr(response.usage, "input_tokens_details", None)
                    if input_details:
                        metadata["cached_tokens"] = getattr(input_details, "cached_tokens", None)

                reasoning_texts = []
                if hasattr(response, "output") and response.output:
                    for item in response.output:
                        if getattr(item, "type", None) == "reasoning" and hasattr(item, "summary"):
                            for part in item.summary or []:
                                if getattr(part, "text", None):
                                    reasoning_texts.append(part.text)
                if reasoning_texts:
                    metadata["reasoning_content"] = "\n".join(reasoning_texts)

                return res, metadata
            return res
        except Exception as e:
            if self.previous_response_id and self._is_stale_response_error(e):
                logger.warning(f"Stale previous_response_id, retrying with full history: {e}")
                if isinstance(meta_info, dict):
                    meta_info.setdefault("_non_fatal_errors", []).append(
                        {"error_type": "stale_response_id", "error": str(e), "model": self.model}
                    )
                self.previous_response_id = None
                return await self._generate_responses(messages, request_json, ret_metadata, meta_info)
            logger.error(f"Responses API error: {e}")
            raise
