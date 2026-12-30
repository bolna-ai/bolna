"""A typed message past MAX_CHAT_MESSAGE_CHARS never reaches the model and ends the chat; a socket closes as too big."""

import asyncio
import logging
from unittest.mock import AsyncMock

from starlette.status import WS_1009_MESSAGE_TOO_BIG

import bolna.input_handlers.default as default_handler
from bolna.helpers.limits import LIMIT_EXCEEDED
from bolna.input_handlers.default import DefaultInputHandler


def _chat_handler(websocket=None, queue=None):
    queues = {"transcriber": asyncio.Queue(), "llm": asyncio.Queue()}
    return DefaultInputHandler(
        queues=queues, websocket=websocket, queue=queue, input_types={"audio": 0}, turn_based_conversation=True
    )


def _socket(*messages):
    return AsyncMock(receive_json=AsyncMock(side_effect=list(messages)))


def _text(size):
    return {"type": "text", "data": "a" * size}


async def test_a_message_at_the_limit_reaches_the_model(monkeypatch):
    monkeypatch.setenv("BOLNA_MAX_CHAT_MESSAGE_CHARS", "10")
    handler = _chat_handler(websocket=_socket())
    await handler.process_message(_text(10))
    assert handler.queues["llm"].get_nowait()["data"] == "a" * 10


async def test_a_message_past_the_limit_closes_the_socket_and_ends_the_chat(monkeypatch):
    monkeypatch.setenv("BOLNA_MAX_CHAT_MESSAGE_CHARS", "10")
    websocket = _socket(_text(11), _text(1))
    handler = _chat_handler(websocket=websocket)

    await handler._listen()

    websocket.close.assert_awaited_once()
    assert websocket.close.await_args.kwargs["code"] == WS_1009_MESSAGE_TOO_BIG
    assert websocket.receive_json.await_count == 1
    ended = handler.queues["llm"].get_nowait()
    assert ended["data"] is None and ended["meta_info"]["eos"]
    assert handler.queues["llm"].empty()
    assert not handler.running

    await handler.stop_handler()
    websocket.close.assert_awaited_once()


async def test_a_message_past_the_limit_from_a_queue_ends_the_chat(monkeypatch):
    monkeypatch.setenv("BOLNA_MAX_CHAT_MESSAGE_CHARS", "10")
    queue = asyncio.Queue()
    for message in (_text(11), _text(3)):
        queue.put_nowait(message)
    handler = _chat_handler(queue=queue)

    await handler._listen()

    ended = handler.queues["llm"].get_nowait()
    assert ended["data"] is None and ended["meta_info"]["eos"]
    assert handler.queues["llm"].empty()
    assert queue.qsize() == 1
    assert not handler.running


async def test_the_environment_raises_the_limit(monkeypatch):
    monkeypatch.setenv("BOLNA_MAX_CHAT_MESSAGE_CHARS", "20")
    handler = _chat_handler(websocket=_socket())
    await handler.process_message(_text(11))
    assert handler.queues["llm"].qsize() == 1


async def test_a_refusal_is_logged_under_the_shared_prefix(monkeypatch, caplog):
    monkeypatch.setenv("BOLNA_MAX_CHAT_MESSAGE_CHARS", "10")
    queue = asyncio.Queue()
    queue.put_nowait(_text(11))
    handler = _chat_handler(queue=queue)
    with caplog.at_level(logging.WARNING, logger="bolna.helpers.limits"):
        await handler._listen()
    assert caplog.messages == [f"{LIMIT_EXCEEDED} MAX_CHAT_MESSAGE_CHARS=10: 11"]


async def test_a_long_message_is_logged_by_its_length_and_start_only(caplog):
    handler = _chat_handler(websocket=_socket())
    with caplog.at_level(logging.INFO, logger="bolna.input_handlers.default"):
        await handler.process_message({"type": "text", "data": "start " + "a" * 5000})
    received = [message for message in caplog.messages if message.startswith("Received text")]
    assert len(received) == 1 and "5006 characters" in received[0] and "start " in received[0]
    assert len(received[0]) < 300
