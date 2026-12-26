import asyncio

from bolna.enums import ResponseStreamEvent

_RESPONSES_PREAMBLE = (ResponseStreamEvent.CREATED, ResponseStreamEvent.IN_PROGRESS)


class FirstChunkTimeout(Exception):
    """The provider sent no model output within the first-chunk deadline."""


def chat_chunk_has_output(chunk):
    """Keep waiting through prompt filters, role announcements and empty deltas."""
    choices = getattr(chunk, "choices", None)
    if not choices:
        return False

    # Both chat providers consume only the first choice. A filtered reply can end without any text.
    choice = choices[0]
    if getattr(choice, "finish_reason", None):
        return True
    delta = getattr(choice, "delta", None)
    return bool(
        (getattr(delta, "content", None) or "").strip()
        or getattr(delta, "tool_calls", None)
        or getattr(delta, "function_call", None)
        or getattr(delta, "refusal", None)
    )


def responses_event_has_output(event):
    """False for the events a response sends before the model produces anything."""
    return event.type not in _RESPONSES_PREAMBLE


def gemini_chunk_has_output(chunk):
    """False for a chunk with no candidate, such as one carrying only usage or prompt feedback."""
    return bool(getattr(chunk, "candidates", None))


async def close_stream(stream):
    """Close an SDK stream, or the async generator a Gemini stream is."""
    close = getattr(stream, "close", None) or stream.aclose
    await close()


class PrimedStream:
    """A provider stream read ahead to its first output; iterating replays what was read, then the rest."""

    def __init__(self, stream, iterator, head, error=None, ended=False):
        self.response = getattr(stream, "response", None)
        self._stream, self._iterator, self._head = stream, iterator, head
        self._error, self._ended = error, ended

    async def __aiter__(self):
        for chunk in self._head:
            yield chunk
        if self._error is not None:
            raise self._error
        if self._ended:
            return
        async for chunk in self._iterator:
            yield chunk

    async def close(self):
        await close_stream(self._stream)


async def read_first_chunk(open_stream, timeout_s, has_output):
    """Open a stream and read up to its first output chunk, closing it and raising FirstChunkTimeout past timeout_s."""

    async def opened():
        stream = await open_stream()
        iterator = aiter(stream)
        head, error, ended = [], None, False
        try:
            while True:
                chunk = await anext(iterator)
                head.append(chunk)
                if has_output(chunk):
                    break
        except StopAsyncIteration:
            ended = True
        except asyncio.CancelledError:
            await close_stream(stream)
            raise
        except Exception as e:
            # Raised again when the stream is iterated, where a caller handles a stream that fails mid-way.
            error = e
        return PrimedStream(stream, iterator, head, error, ended)

    try:
        return await asyncio.wait_for(opened(), timeout_s)
    except asyncio.TimeoutError as e:
        raise FirstChunkTimeout(f"no response within {timeout_s}s") from e
