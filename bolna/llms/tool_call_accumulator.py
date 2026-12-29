import json
from bolna.constants import END_CALL_FUNCTION_PREFIX
from bolna.helpers.function_calling_helpers import (
    dispatchable_tool_names,
    record_unresolved_tool_call,
    redacted_url,
    resolve_tool_name,
)
from bolna.helpers.utils import convert_to_request_log, compute_function_pre_call_message
from bolna.helpers.logger_config import configure_logger
from .types import FunctionCallPayload

logger = configure_logger(__name__)


def words_after_tool_call(
    buffer: str, spoke_before_call: bool, filler_given: bool, sent_after_call: bool
) -> str | None:
    """The model's words left after its tool call, to yield before the call itself.

    Every provider yields the function call before the text still in its buffer, and the task
    manager acts on the call and stops reading, so words written after the call were never
    spoken (after end_call the line hung up in silence). Yielded first, they take the path that
    words written before the call already take.

    Once some words after the call went out mid-stream (past buffer_size), the rest always
    follows, so a sentence is never cut. Otherwise they are held when the model spoke before the
    call, whose turn already ended, or when the call was given a filler: a spoken one already
    covered the wait, and switch_language's silent one means the words may be in the next
    language, which must not play on the current voice.
    """
    if not buffer.strip():
        return None
    if sent_after_call or not (spoke_before_call or filler_given):
        return buffer
    return None


class ToolCallAccumulator:
    """Accumulates streamed tool-call deltas into complete function-call payloads.

    Used by OpenAI, Azure, and LiteLLM providers to consolidate the identical
    tool-call streaming logic that was previously duplicated across each provider.
    """

    def __init__(self, api_params: dict, tools: list, language: str, model: str, run_id: str):
        self.api_params = api_params
        self.tools = tools
        self.dispatchable = dispatchable_tool_names(tools, api_params)
        self.language = language
        self.model = model
        self.run_id = run_id
        self.final_tool_calls = {}
        self.called_fun = None
        self._gave_pre_call_msg = False
        self.received_textual = False
        self.spoke_before_call = False
        self.filler_given = False
        self.sent_after_call = False

    def note_content(self, text: str) -> None:
        """Spoken text replaces the filler; an empty or whitespace-only chunk says nothing, so it does not."""
        if text and text.strip():
            self.received_textual = True

    def note_sent(self, text: str) -> None:
        """Words handed on after the call started: the rest of them must follow, or the sentence is cut."""
        if self.final_tool_calls and text and text.strip():
            self.sent_after_call = True

    def process_delta(self, tool_calls_delta) -> None:
        """Accumulate streamed tool-call chunks into ``final_tool_calls``."""
        for tool_call in tool_calls_delta or []:
            idx = tool_call.index
            if not self.final_tool_calls:
                self.spoke_before_call = self.received_textual
            if idx not in self.final_tool_calls:
                self.called_fun = resolve_tool_name(tool_call.function.name, self.api_params)
                logger.info(f"Function given by LLM to trigger is - {self.called_fun}")
                self.final_tool_calls[idx] = {
                    "index": tool_call.index,
                    "id": tool_call.id,
                    "function": {"name": self.called_fun, "arguments": tool_call.function.arguments or ""},
                    "type": "function",
                }
            else:
                self.final_tool_calls[idx]["function"]["arguments"] += tool_call.function.arguments or ""

    def get_pre_call_message(self, meta_info: dict) -> tuple[str, str | None, str | None] | None:
        """Return a user-facing filler message for the first detected function call.

        Returns ``(message, function_name, raw_pre_call_config)`` once, then
        ``None`` on subsequent calls.
        """
        if self._gave_pre_call_msg or self.received_textual or not self.called_fun:
            return None
        if self.called_fun.startswith(END_CALL_FUNCTION_PREFIX):
            return None
        # A tool not offered this turn is dropped in build_api_payload, so a filler would promise a reply that never comes.
        if self.called_fun not in self.dispatchable:
            return None
        self._gave_pre_call_msg = True
        api_tool_pre_call_message = self.api_params.get(self.called_fun, {}).get("pre_call_message", None)
        detected_lang = meta_info.get("detected_language") if meta_info else None
        active_language = detected_lang or self.language
        pre_msg = compute_function_pre_call_message(active_language, self.called_fun, api_tool_pre_call_message)
        self.filler_given = pre_msg is not None
        return pre_msg, self.called_fun, api_tool_pre_call_message

    def words_after_call(self, buffer: str) -> str | None:
        return words_after_tool_call(buffer, self.spoke_before_call, self.filler_given, self.sent_after_call)

    def build_api_payload(self, model_args: dict, meta_info: dict, answer: str) -> FunctionCallPayload | None:
        """Build the final API call payload from accumulated tool-call data.

        Validates required parameters against the tool spec and merges parsed
        arguments into the payload. Returns ``None`` if no tool calls or the
        function isn't in ``api_params``.
        """
        if not self.final_tool_calls:
            return None

        first_func_name = self.final_tool_calls[0]["function"]["name"]
        if first_func_name not in self.dispatchable:
            record_unresolved_tool_call(first_func_name, meta_info, self.model)
            return None

        func_conf = self.api_params[first_func_name]
        arguments_received = self.final_tool_calls[0]["function"]["arguments"]

        logger.info(
            "Payload to send %s func=%s url=%s method=%s",
            arguments_received,
            first_func_name,
            redacted_url(func_conf.get("url")),
            func_conf.get("method"),
        )
        self._gave_pre_call_msg = False

        method = func_conf.get("method")
        api_call_payload = FunctionCallPayload(
            url=func_conf.get("url"),
            method=method.lower() if method else None,
            param=func_conf.get("param"),
            api_token=func_conf.get("api_token"),
            headers=func_conf.get("headers"),
            model_args=model_args,
            meta_info=meta_info,
            called_fun=first_func_name,
            model_response=list(self.final_tool_calls.values()),
            tool_call_id=self.final_tool_calls[0].get("id", ""),
            textual_response=answer.strip() if self.received_textual else None,
        )

        # Chat Completions tools use nested {"function": {"name": ..., "parameters": ...}}
        tool_spec = next(
            t for t in self.tools if resolve_tool_name(t["function"]["name"], self.api_params) == first_func_name
        )

        try:
            parsed_args = json.loads(arguments_received)
            if not isinstance(parsed_args, dict):
                raise TypeError(f"Expected JSON object for function arguments, got {type(parsed_args).__name__}")
            required_keys = tool_spec["function"].get("parameters", {}).get("required", [])
            if tool_spec["function"].get("parameters") is not None and all(k in parsed_args for k in required_keys):
                convert_to_request_log(
                    arguments_received,
                    meta_info,
                    self.model,
                    "llm",
                    direction="response",
                    is_cached=False,
                    run_id=self.run_id,
                )
                api_call_payload.arguments = dict(parsed_args)
            else:
                api_call_payload.resp = None
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            logger.error(f"Error parsing function arguments: {e}")
            api_call_payload.resp = None

        return api_call_payload
