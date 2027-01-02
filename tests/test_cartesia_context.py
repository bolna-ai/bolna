"""Cartesia keeps pending lines together and opens a fresh context after the closing frame."""

import asyncio
import base64
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from websockets.protocol import State

from bolna.synthesizer.cartesia_synthesizer import CartesiaSynthesizer


def _push(s, meta):
    s._on_push(meta, meta.get("text", "x"))


def test_handoff_defers_finalize_so_reply_continues_same_context():
    s = streaming_voice()
    handoff_meta = {"sequence_id": -1, "end_of_llm_stream": True, "message_category": "handoff"}
    _push(s, handoff_meta)
    ctx_handoff = s.context_id
    assert handoff_meta["end_of_llm_stream"] is False  # deferred
    assert s.context_finalized is False
    _push(s, {"sequence_id": -1, "end_of_llm_stream": True, "message_category": "language_switch_followup"})
    assert s.context_id == ctx_handoff  # reply continues the same context
    assert s.context_finalized is True


def test_non_handoff_back_to_back_eot_gets_fresh_context():
    s = streaming_voice()
    _push(s, {"sequence_id": -1, "end_of_llm_stream": True})
    ctx_a = s.context_id
    _push(s, {"sequence_id": -1, "end_of_llm_stream": True})
    ctx_b = s.context_id
    assert ctx_a and ctx_b
    assert ctx_a != ctx_b


def test_reuses_context_within_a_streaming_turn():
    # A streaming turn (only the last chunk is end_of_llm_stream) keeps one context; next turn gets a new one.
    s = streaming_voice()
    _push(s, {"sequence_id": 1, "turn_id": 1, "end_of_llm_stream": False})
    c1 = s.context_id
    _push(s, {"sequence_id": 1, "turn_id": 1, "end_of_llm_stream": False})
    _push(s, {"sequence_id": 1, "turn_id": 1, "end_of_llm_stream": True})  # final chunk
    assert s.context_id == c1  # same context across the whole turn

    _push(s, {"sequence_id": 2, "turn_id": 2, "end_of_llm_stream": False})  # next turn
    assert s.context_id != c1


def test_turn_change_still_opens_new_context_midstream():
    # A turn/sequence change still opens a new context even if the previous wasn't finalized.
    s = streaming_voice()
    _push(s, {"sequence_id": 1, "turn_id": 1, "end_of_llm_stream": False})
    c1 = s.context_id
    _push(s, {"sequence_id": 2, "turn_id": 2, "end_of_llm_stream": False})
    assert s.context_id != c1


def interrupted_synth(websocket):
    s = streaming_voice()
    s.websocket = websocket
    s.context_id = "ctx-1"
    s.open_contexts.add(s.context_id)
    s.current_turn_start_time = 1.0
    return s


async def test_barge_in_before_the_socket_connects_still_starts_a_fresh_turn():
    # A multilingual voice opened at the switch can still be connecting when the caller barges in.
    s = interrupted_synth(websocket=None)
    await CartesiaSynthesizer.handle_interruption(s)
    assert s.context_id is None
    assert s.current_turn_start_time is None
    assert "ctx-1" in s.context_ids_to_ignore


async def test_barge_in_on_a_connected_socket_cancels_the_context():
    socket = MagicMock()
    socket.state = State.OPEN
    socket.send = AsyncMock()
    s = interrupted_synth(websocket=socket)
    await CartesiaSynthesizer.handle_interruption(s)
    socket.send.assert_awaited_once()
    assert '"cancel": true' in socket.send.await_args.args[0]
    assert s.context_id is None and s.current_turn_start_time is None


def streaming_voice():
    manager = MagicMock()
    manager.is_sequence_id_in_current_ids.return_value = True
    return CartesiaSynthesizer("voice", "test", synthesizer_key="test", task_manager_instance=manager)


def packet(text, sequence_id, final=True):
    return {"data": text, "meta_info": {"sequence_id": sequence_id, "end_of_llm_stream": final}}


@pytest.mark.parametrize("sequence_id", [1, -1])
async def test_interrupted_sender_waiting_for_the_socket_cannot_speak_on_the_next_context(sequence_id):
    synth = streaming_voice()
    await synth.push(packet("Old", sequence_id))
    old = synth.sender_task
    await asyncio.sleep(0)  # Let the sender pass the sequence check and wait for the socket.
    assert not old.done()

    await synth.handle_interruption()
    await synth.push(packet("New", 2 if sequence_id == 1 else -1))
    synth.websocket = AsyncMock(state=State.OPEN)
    synth.websocket_ready.set()
    await asyncio.wait_for(asyncio.gather(old, synth.sender_task), timeout=2)

    sent = [json.loads(call.args[0]) for call in synth.websocket.send.await_args_list]
    assert [(p["context_id"], p["transcript"]) for p in sent] == [(synth.context_id, "New"), (synth.context_id, "")]


async def test_interruption_during_a_text_send_cannot_end_the_next_reply():
    synth = streaming_voice()
    sending, release = asyncio.Event(), asyncio.Event()

    async def send(raw):
        if json.loads(raw).get("transcript") == "Old":
            sending.set()
            await release.wait()

    synth.websocket = AsyncMock(state=State.OPEN)
    synth.websocket.send.side_effect = send
    await synth.push(packet("Old", 1))
    old = synth.sender_task
    await asyncio.wait_for(sending.wait(), timeout=2)
    await synth.handle_interruption()
    await synth.push(packet("New", 2, final=False))
    release.set()
    await asyncio.wait_for(asyncio.gather(old, synth.sender_task), timeout=2)

    sent = [json.loads(call.args[0]) for call in synth.websocket.send.await_args_list]
    assert [p["transcript"] for p in sent if p["context_id"] == synth.context_id] == ["New"]
    assert not synth.last_text_sent


async def test_queued_fixed_lines_share_one_context_and_close_once_in_push_order():
    synth = streaming_voice()
    await synth.push(packet("First", -1))
    first, context = synth.sender_task, synth.context_id
    await asyncio.sleep(0)
    await synth.push(packet("Second", -1))
    synth.websocket = AsyncMock(state=State.OPEN)
    synth.websocket_ready.set()
    await asyncio.wait_for(asyncio.gather(first, synth.sender_task), timeout=2)

    sent = [json.loads(call.args[0]) for call in synth.websocket.send.await_args_list]
    assert [(p["context_id"], p["transcript"]) for p in sent] == [
        (context, "First"),
        (context, "Second"),
        (context, ""),
    ]
    await synth.push(packet("Third", -1))
    await synth.sender_task
    assert synth.context_id != context


@pytest.mark.parametrize("handoff", [False, True], ids=["fixed", "handoff"])
@pytest.mark.parametrize("turn_id", [0, 3], ids=["same-turn", "new-turn"])
async def test_queued_line_and_next_sequence_share_context_through_later_reply_chunks(handoff, turn_id):
    synth = streaming_voice()
    line = packet("Switching", -1)
    if handoff:
        line["meta_info"]["message_category"] = "handoff"
    await synth.push(line)
    first, context = synth.sender_task, synth.context_id
    await asyncio.sleep(0)  # The first line is waiting for the socket.

    reply = packet("Hello", 2, final=False)
    reply["meta_info"]["turn_id"] = turn_id
    await synth.push(reply)
    synth.websocket = AsyncMock(state=State.OPEN)
    synth.websocket_ready.set()
    await asyncio.wait_for(asyncio.gather(first, synth.sender_task), timeout=2)

    # With no send pending, the reply's IDs must still identify the shared context.
    last = packet("there", 2)
    last["meta_info"]["turn_id"] = turn_id
    await synth.push(last)
    await synth.sender_task

    sent = [json.loads(call.args[0]) for call in synth.websocket.send.await_args_list]
    assert [(p["context_id"], p["transcript"]) for p in sent] == [
        (context, "Switching"),
        (context, "Hello"),
        (context, "there"),
        (context, ""),
    ]


@pytest.mark.parametrize("blocked_frame", ["First", ""], ids=["text", "close"])
async def test_later_line_waits_for_a_blocked_send(blocked_frame):
    synth = streaming_voice()
    sending, release = asyncio.Event(), asyncio.Event()

    async def send(raw):
        if json.loads(raw)["transcript"] == blocked_frame:
            sending.set()
            await release.wait()

    synth.websocket = AsyncMock(state=State.OPEN)
    synth.websocket.send.side_effect = send
    await synth.push(packet("First", -1))
    first, context = synth.sender_task, synth.context_id
    await asyncio.wait_for(sending.wait(), timeout=2)
    count = synth.websocket.send.await_count
    await synth.push(packet("Second", -1))
    await asyncio.sleep(0)
    assert synth.websocket.send.await_count == count
    release.set()
    await asyncio.wait_for(asyncio.gather(first, synth.sender_task), timeout=2)
    sent = [json.loads(call.args[0]) for call in synth.websocket.send.await_args_list]
    if blocked_frame == "":
        assert synth.context_id != context
        assert [p["transcript"] for p in sent] == ["First", "", "Second", ""]
    else:
        assert synth.context_id == context
        assert [p["transcript"] for p in sent] == ["First", "Second", ""]


@pytest.mark.parametrize("retired", [1, 2])
async def test_retiring_one_queued_sequence_preserves_the_other_line_and_its_close(retired):
    synth = streaming_voice()
    await synth.push(packet("First", 1))
    first, context = synth.sender_task, synth.context_id
    await asyncio.sleep(0)
    await synth.push(packet("Second", 2))
    synth.task_manager_instance.is_sequence_id_in_current_ids.side_effect = lambda seq: seq != retired
    synth.websocket = AsyncMock(state=State.OPEN)
    synth.websocket_ready.set()
    await asyncio.wait_for(asyncio.gather(first, synth.sender_task), timeout=2)

    sent = [json.loads(call.args[0]) for call in synth.websocket.send.await_args_list]
    expected = "Second" if retired == 1 else "First"
    assert [(p["context_id"], p["transcript"]) for p in sent] == [(context, expected), (context, "")]


async def test_sequence_retired_while_connecting_sends_nothing():
    synth = streaming_voice()
    await synth.push(packet("Eager reply", 1))
    await asyncio.sleep(0)
    synth.task_manager_instance.is_sequence_id_in_current_ids.return_value = False
    synth.websocket = AsyncMock(state=State.OPEN)
    synth.websocket_ready.set()
    await asyncio.wait_for(synth.sender_task, timeout=2)
    await synth.handle_interruption()
    synth.websocket.send.assert_not_awaited()


async def test_connect_failure_drops_the_queue_and_preserves_the_original_error():
    synth = streaming_voice()
    await synth.push(packet("First", -1))
    first = synth.sender_task
    await asyncio.sleep(0)
    await synth.push(packet("Second", 2))
    synth.connection_error = "Connection failed"
    synth.websocket_ready.set()
    await asyncio.wait_for(asyncio.gather(first, synth.sender_task), timeout=2)
    assert synth.connection_error == "Connection failed"
    assert not synth.open_contexts
    assert not synth._pending_senders


async def test_disconnect_between_queued_lines_skips_the_deferred_close():
    synth = streaming_voice()
    synth.websocket = AsyncMock(state=State.OPEN)

    async def disconnect_after_first_line(raw):
        synth.websocket.state = State.CLOSED
        synth.connection_error = "Socket dropped"

    synth.websocket.send.side_effect = disconnect_after_first_line
    await synth.push(packet("First", -1))
    first = synth.sender_task
    await synth.push(packet("Second", 2))
    await asyncio.wait_for(asyncio.gather(first, synth.sender_task), timeout=2)

    synth.websocket.send.assert_awaited_once()
    assert json.loads(synth.websocket.send.await_args.args[0])["transcript"] == "First"
    assert not synth.last_text_sent


async def test_reconnected_socket_sends_the_next_reply_despite_a_previous_send_error():
    synth = streaming_voice()
    synth.websocket = AsyncMock(state=State.OPEN)
    synth.websocket.send.side_effect = ConnectionError("Socket dropped")
    await synth.push(packet("Old", 1))
    await synth.sender_task
    assert synth.connection_error == "Socket dropped"

    synth.websocket.state = State.CLOSED
    replacement = AsyncMock(state=State.OPEN)
    synth.establish_connection = AsyncMock(return_value=replacement)
    monitor = asyncio.create_task(synth.monitor_connection())
    try:
        await asyncio.wait_for(synth.websocket_ready.wait(), timeout=2)
        await synth.push(packet("New", 2))
        await asyncio.wait_for(synth.sender_task, timeout=2)
    finally:
        monitor.cancel()
        await asyncio.gather(monitor, return_exceptions=True)

    sent = [json.loads(call.args[0]) for call in replacement.send.await_args_list]
    assert [(p["context_id"], p["transcript"]) for p in sent] == [(synth.context_id, "New"), (synth.context_id, "")]
    # The receiver still needs the original error to trigger fallback.
    replacement.recv.return_value = json.dumps({"context_id": synth.context_id, "done": True})
    with pytest.raises(Exception, match="Socket dropped"):
        await asyncio.wait_for(anext(synth.generate()), timeout=2)


async def test_barge_in_cancels_handoff_and_reply_but_skips_completed_context():
    synth = streaming_voice()
    synth.websocket = AsyncMock(state=State.OPEN)
    await synth.push(packet("Done", 1))
    await synth.sender_task
    synth.websocket.recv.return_value = json.dumps({"context_id": synth.context_id, "done": True})
    assert await anext(synth.receiver()) == b"\x00"

    handoff = packet("Switching", -1)
    handoff["meta_info"]["message_category"] = "handoff"
    await synth.push(handoff)
    await synth.sender_task
    first = synth.context_id
    await synth.push(packet("Reply", 2))
    await synth.sender_task
    second = synth.context_id
    assert first != second

    synth.websocket.send.reset_mock()
    await synth.handle_interruption()
    cancelled = [json.loads(call.args[0]) for call in synth.websocket.send.await_args_list]
    assert {p["context_id"] for p in cancelled if p["cancel"]} == {first, second}
    assert synth.context_ids_to_ignore == {first, second}
    assert not synth.open_contexts

    # Late audio and done frames from either interrupted context must not leak into the new reply.
    await synth.push(packet("New", 3))
    await synth.sender_task
    synth.websocket.recv.side_effect = [
        json.dumps({"context_id": first, "data": base64.b64encode(b"old").decode()}),
        json.dumps({"context_id": second, "done": True}),
        json.dumps({"context_id": synth.context_id, "data": base64.b64encode(b"new").decode()}),
    ]
    assert await asyncio.wait_for(anext(synth.receiver()), timeout=2) == b"new"
