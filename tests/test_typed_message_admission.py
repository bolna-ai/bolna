"""A typed message reaches the model only in a chat, and only as text."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from starlette.status import WS_1009_MESSAGE_TOO_BIG
from starlette.websockets import WebSocketDisconnect

from bolna.input_handlers.default import DefaultInputHandler


def _handler(chat):
    queues = {"transcriber": asyncio.Queue(), "llm": asyncio.Queue()}
    return DefaultInputHandler(queues=queues, input_types={"audio": 0}, turn_based_conversation=chat)


async def test_a_chat_message_reaches_the_model():
    handler = _handler(chat=True)
    await handler.process_message({"type": "text", "data": "hello"})
    assert handler.queues["llm"].get_nowait()["data"] == "hello"


async def test_a_voice_session_holds_no_typed_messages():
    handler = _handler(chat=False)
    await handler.process_message({"type": "text", "data": "hello"})
    assert handler.queues["llm"].empty()


@pytest.mark.parametrize("data", [["a"] * 5, {"text": "a"}, 7, None])
async def test_a_chat_message_that_is_not_text_is_ignored(data):
    handler = _handler(chat=True)
    await handler.process_message({"type": "text", "data": data})
    assert handler.queues["llm"].empty()
    assert handler.running


async def test_a_typed_message_past_the_limit_closes_a_voice_session_as_it_closes_a_chat(monkeypatch):
    monkeypatch.setenv("BOLNA_MAX_CHAT_MESSAGE_CHARS", "10")
    handler = _handler(chat=False)
    handler.websocket = AsyncMock()

    with pytest.raises(WebSocketDisconnect):
        await handler.process_message({"type": "text", "data": "a" * 11})

    assert handler.websocket.close.await_args.kwargs["code"] == WS_1009_MESSAGE_TOO_BIG
    assert handler.queues["llm"].empty()
