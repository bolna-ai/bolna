"""Murf Falcon frames: one frame per LLM chunk, cut space restored, Falcon's buffer defaults kept,
and only fatal errors end the synthesizer."""

import json
from unittest.mock import AsyncMock, MagicMock

from websockets.exceptions import ConnectionClosedOK
from websockets.protocol import State

from bolna.models import MurfConfig
from bolna.synthesizer.murf_synthesizer import MurfSynthesizer


def _synth(**kwargs):
    s = MurfSynthesizer(synthesizer_key="test-key", **kwargs)
    socket = MagicMock()
    socket.state = State.OPEN
    socket.send = AsyncMock()
    s.websocket = socket
    s.should_synthesize_response = lambda sequence_id: True
    return s, socket


def _sent(socket):
    return [json.loads(call.args[0]) for call in socket.send.await_args_list]


def test_defaults_are_falcon_21_anisha_lenient():
    s = MurfSynthesizer(synthesizer_key="test-key")
    assert s.voice == "Anisha"
    assert "model=falcon-2.1" in s.ws_url
    assert s.predictive_chunking == "lenient"

    config = MurfConfig()
    assert (config.voice, config.model, config.predictive_chunking) == ("Anisha", "falcon-2.1", "lenient")
    assert config.min_buffer_size is None and config.max_buffer_delay_in_ms is None


async def test_chunk_is_sent_as_one_frame_with_cut_space_restored():
    s, socket = _synth()
    s._update_context({"turn_id": 1, "sequence_id": 1})

    await s.sender(s._sender_text("Hello there, how are"), sequence_id=1)

    config, text = _sent(socket)
    assert config["voice_config"]["voice_id"] == "Anisha"
    assert text["text"] == "Hello there, how are "
    assert text["end"] is False


async def test_unset_buffers_are_omitted_so_falcon_defaults_apply():
    s, socket = _synth()
    s._update_context({"turn_id": 1, "sequence_id": 1})

    await s.sender("Hi.", sequence_id=1, end_of_llm_stream=True)

    for frame in _sent(socket):
        assert frame["predictive_chunking"] == "lenient"
        assert "min_buffer_size" not in frame
        assert "max_buffer_delay_in_ms" not in frame
    assert _sent(socket)[-1] == {"context_id": s.context_id, "text": "", "end": True, "predictive_chunking": "lenient"}


async def test_explicit_buffers_are_sent_beside_text():
    s, socket = _synth(min_buffer_size=50, max_buffer_delay_in_ms=200)
    s._update_context({"turn_id": 1, "sequence_id": 1})

    await s.sender("Hi.", sequence_id=1)

    text = _sent(socket)[-1]
    assert text["min_buffer_size"] == 50
    assert text["max_buffer_delay_in_ms"] == 200


async def _receive(s, frames):
    s.websocket.recv = AsyncMock(side_effect=[json.dumps(f) for f in frames] + [ConnectionClosedOK(None, None)])
    return [chunk async for chunk in s.receiver()]


async def test_non_fatal_error_keeps_synthesizer_alive():
    s, _ = _synth()
    out = await _receive(
        s,
        [
            {"error": "bad text", "error_code": "X", "fatal": False},
            {"warning": "default voice", "warning_code": "NO_VOICE_CONFIG"},
            {"audio": "AAA=", "final": True},
        ],
    )
    assert s.connection_error is None
    assert out == [b"\x00\x00", b"\x00"]


async def test_fatal_error_sets_connection_error():
    s, _ = _synth()
    await _receive(s, [{"error": "Invalid voice", "error_code": "INVALID_VOICE", "fatal": True}])
    assert s.connection_error == "Invalid voice"
