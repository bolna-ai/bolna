"""Cartesia context_id rules: a finalized utterance closes its context, next push opens a fresh
one — except the handoff doesn't finalize, so the reply continues it."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from websockets.protocol import State

from bolna.synthesizer.cartesia_synthesizer import CartesiaSynthesizer


def _synth():
    s = MagicMock()
    s.context_id = None
    s.turn_id = 0
    s.sequence_id = 0
    s.context_finalized = False
    s.ws_request_id = None
    # Bind the real _update_context so it actually mints a uuid context_id on the mock.
    s._update_context = CartesiaSynthesizer._update_context.__get__(s, CartesiaSynthesizer)
    return s


def _push(s, meta):
    CartesiaSynthesizer._on_push.__get__(s, CartesiaSynthesizer)(meta, meta.get("text", "x"))


def test_handoff_defers_finalize_so_reply_continues_same_context():
    s = _synth()
    handoff_meta = {"sequence_id": -1, "end_of_llm_stream": True, "message_category": "handoff"}
    _push(s, handoff_meta)
    ctx_handoff = s.context_id
    assert handoff_meta["end_of_llm_stream"] is False  # deferred
    assert s.context_finalized is False
    _push(s, {"sequence_id": -1, "end_of_llm_stream": True, "message_category": "language_switch_followup"})
    assert s.context_id == ctx_handoff  # reply continues the same context
    assert s.context_finalized is True


def test_non_handoff_back_to_back_eot_gets_fresh_context():
    s = _synth()
    _push(s, {"sequence_id": -1, "end_of_llm_stream": True})
    ctx_a = s.context_id
    _push(s, {"sequence_id": -1, "end_of_llm_stream": True})
    ctx_b = s.context_id
    assert ctx_a and ctx_b
    assert ctx_a != ctx_b


def test_reuses_context_within_a_streaming_turn():
    # A streaming turn (only the last chunk is end_of_llm_stream) keeps one context; next turn gets a new one.
    s = _synth()
    _push(s, {"sequence_id": 1, "turn_id": 1, "end_of_llm_stream": False})
    c1 = s.context_id
    _push(s, {"sequence_id": 1, "turn_id": 1, "end_of_llm_stream": False})
    _push(s, {"sequence_id": 1, "turn_id": 1, "end_of_llm_stream": True})  # final chunk
    assert s.context_id == c1  # same context across the whole turn

    _push(s, {"sequence_id": 2, "turn_id": 2, "end_of_llm_stream": False})  # next turn
    assert s.context_id != c1


def test_turn_change_still_opens_new_context_midstream():
    # A turn/sequence change still opens a new context even if the previous wasn't finalized.
    s = _synth()
    _push(s, {"sequence_id": 1, "turn_id": 1, "end_of_llm_stream": False})
    c1 = s.context_id
    _push(s, {"sequence_id": 2, "turn_id": 2, "end_of_llm_stream": False})
    assert s.context_id != c1


def interrupted_synth(websocket):
    s = CartesiaSynthesizer.__new__(CartesiaSynthesizer)
    s.websocket = websocket
    s.context_id = "ctx-1"
    s.context_ids_to_ignore = set()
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


async def test_queued_fixed_lines_keep_the_context_each_push_opened():
    synth = streaming_voice()
    synth.websocket = AsyncMock(state=State.OPEN)
    await synth.push(packet("First", -1))
    first, first_context = synth.sender_task, synth.context_id
    await synth.push(packet("Second", -1))
    await asyncio.gather(first, synth.sender_task)

    sent = [json.loads(call.args[0]) for call in synth.websocket.send.await_args_list]
    assert [(p["context_id"], p["transcript"]) for p in sent] == [
        (first_context, "First"),
        (first_context, ""),
        (synth.context_id, "Second"),
        (synth.context_id, ""),
    ]
