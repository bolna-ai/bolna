import os

from bolna.constants import LLM_FIRST_CHUNK_TIMEOUT_S
from bolna.helpers.logger_config import configure_logger
from bolna.helpers.utils import now_ms
from .first_chunk_deadline import FirstChunkTimeout, read_first_chunk

logger = configure_logger(__name__)


class BaseLLM:
    # Seconds a turn's stream may send nothing before it is re-issued; None waits indefinitely.
    _first_chunk_timeout_s = None
    # In a fallback chain a silent turn moves to the next model instead of being re-issued on this one.
    _reissues_silent_turn = True

    def __init__(self, max_tokens=100, buffer_size=40):
        self.buffer_size = buffer_size
        self.max_tokens = max_tokens

    async def respond_back_with_filler(self, messages):
        """Generate a short filler response while the main LLM response streams."""
        pass

    async def generate(self, messages, stream=True, ret_metadata=False):
        """Generate an LLM response for the given message history."""
        pass

    async def route(self, messages, tools, tool_choice="required", meta_info=None):
        """One forced tool-call for graph routing.

        Returns a normalized dict {function_name, arguments, usage, service_tier, overflowed}, or
        None when the model emitted no tool call. Overridden per provider.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support graph routing")

    def fail_fast(self):
        """Stop retrying a failed request in place: a fallback model serves the turn instead."""
        self._reissues_silent_turn = False

    def _init_first_chunk_deadline(self):
        """Arm the first-chunk deadline from LLM_FIRST_CHUNK_TIMEOUT_S; 0 leaves it off."""
        timeout_s = float(os.getenv("LLM_FIRST_CHUNK_TIMEOUT_S", str(LLM_FIRST_CHUNK_TIMEOUT_S)))
        if timeout_s > 0:
            self._first_chunk_timeout_s = timeout_s

    async def _open_stream_with_deadline(self, open_stream, reissue, meta_info, has_output, has_spare=None):
        """(stream, opened_at): open_stream(), or reissue() once when it sends no model output within the
        first-chunk deadline. opened_at is now_ms() when the served stream's open call returned.

        In a fallback chain the FirstChunkTimeout is raised instead, so the chain moves the turn to its next model,
        unless has_spare() says reissue() still has another deployment of this model to send it to.
        """
        opened_at = None

        async def stamped(open_fn):
            nonlocal opened_at
            stream = await open_fn()
            opened_at = now_ms()
            return stream

        if not self._first_chunk_timeout_s:
            stream = await stamped(open_stream)
            return stream, opened_at
        try:
            # Stamped inside the read-ahead, which otherwise runs on to the first output chunk.
            stream = await read_first_chunk(lambda: stamped(open_stream), self._first_chunk_timeout_s, has_output)
            return stream, opened_at
        except FirstChunkTimeout as e:
            if not (self._reissues_silent_turn or (has_spare is not None and has_spare())):
                raise
            logger.warning(
                f"LLM sent no output within {self._first_chunk_timeout_s}s, re-issuing the turn "
                f"model={getattr(self, 'model', None)} run_id={getattr(self, 'run_id', None)}"
            )
            if isinstance(meta_info, dict):
                meta_info.setdefault("_non_fatal_errors", []).append(
                    {
                        "error_type": "first_chunk_timeout",
                        "error": str(e),
                        "model": getattr(self, "model", None),
                        "reissued": True,
                    }
                )
        stream = await stamped(reissue)
        return stream, opened_at

    def invalidate_response_chain(self):
        """Reset stateful response chaining (e.g., previous_response_id).

        No-op by default. Override in providers that support server-side
        conversation state (e.g., OpenAI Responses API).
        """
        pass

    def restart_response_chain(self):
        """Send the next request in full, still telling the model what the user heard before a barge-in."""
        pass

    def set_interruption_hint(self, heard_text):
        """Record what the user heard before barge-in. Consumed on next request."""
        pass

    def cancel_in_flight_response(self):
        """Stop continuing from the response the caller interrupted. No-op by default."""
        pass

    async def close(self):
        """Release resources (HTTP clients, WebSocket connections, etc.).

        No-op by default. Override in subclasses that hold closeable resources.
        """
        pass

    def _log_llm_request_id(self, stream=None, response_id=None):
        """Log the provider's request/response id once per turn so it is greppable for support."""
        try:
            request_id = None
            headers = getattr(getattr(stream, "response", None), "headers", None)
            if headers:
                request_id = next(
                    (headers.get(k) for k in ("x-request-id", "apim-request-id", "x-ms-request-id") if headers.get(k)),
                    None,
                )
            if request_id or response_id:
                logger.info(
                    f"LLM request_id={request_id} response_id={response_id} model={getattr(self, 'model', None)}"
                )
        except Exception:
            pass
