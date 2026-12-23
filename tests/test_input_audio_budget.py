"""A web caller's audio reaches the recording and the transcriber only within the frame cap and per-second budget."""

import asyncio
import base64
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import bolna.input_handlers.default as default_handler
from bolna.helpers.limits import INPUT_AUDIO_BURST_BYTES, MAX_INPUT_AUDIO_BYTES_PER_SECOND, MAX_INPUT_AUDIO_FRAME_BYTES
from bolna.input_handlers.default import DefaultInputHandler
from bolna.input_handlers.telephony_providers.freeswitch import FreeSwitchInputHandler


@pytest.fixture
def clock(monkeypatch):
    """The handler's monotonic clock, moved by hand."""
    now = [1000.0]
    monkeypatch.setattr(default_handler, "time", SimpleNamespace(monotonic=lambda: now[0], time=time.time))
    return now


def _recording():
    return {"metadata": {"started": 0}, "input": {"data": b""}}


def _web_handler():
    queues = {"transcriber": asyncio.Queue(), "llm": asyncio.Queue()}
    return DefaultInputHandler(queues=queues, input_types={"audio": 0}, conversation_recording=_recording())


def _send(handler, size):
    handler._DefaultInputHandler__process_audio(base64.b64encode(bytes(size)).decode())


def test_a_frame_past_the_cap_is_neither_recorded_nor_transcribed(clock):
    handler = _web_handler()
    _send(handler, MAX_INPUT_AUDIO_FRAME_BYTES.default + 1)
    assert handler.queues["transcriber"].empty()
    assert handler.conversation_recording["input"]["data"] == b""


def test_audio_faster_than_the_budget_is_dropped_until_it_refills(clock):
    handler = _web_handler()
    frame = 3200
    for _ in range(INPUT_AUDIO_BURST_BYTES.default // frame):
        _send(handler, frame)
    _send(handler, frame)
    admitted = handler.queues["transcriber"].qsize()
    assert admitted == INPUT_AUDIO_BURST_BYTES.default // frame

    clock[0] += 1
    for _ in range(MAX_INPUT_AUDIO_BYTES_PER_SECOND.default // frame + 1):
        _send(handler, frame)
    assert handler.queues["transcriber"].qsize() == admitted + MAX_INPUT_AUDIO_BYTES_PER_SECOND.default // frame


def test_real_time_audio_is_never_dropped(clock):
    handler = _web_handler()
    for _ in range(3000):
        clock[0] += 0.1
        _send(handler, 3200)
    assert handler.queues["transcriber"].qsize() == 3000


def test_a_frame_far_too_long_to_fit_the_cap_is_dropped_undecoded(clock, monkeypatch):
    handler = _web_handler()
    encoded = base64.b64encode(bytes(3 * MAX_INPUT_AUDIO_FRAME_BYTES.default)).decode()
    monkeypatch.setattr(default_handler.base64, "b64decode", MagicMock(side_effect=AssertionError("decoded")))
    handler._DefaultInputHandler__process_audio(encoded)
    assert handler.queues["transcriber"].empty()


def test_a_frame_within_the_cap_sent_with_line_breaks_is_kept(clock):
    handler = _web_handler()
    handler._DefaultInputHandler__process_audio(base64.encodebytes(bytes(MAX_INPUT_AUDIO_FRAME_BYTES.default)).decode())
    assert handler.queues["transcriber"].qsize() == 1


def test_the_environment_raises_the_frame_cap(clock, monkeypatch):
    monkeypatch.setenv("BOLNA_MAX_INPUT_AUDIO_FRAME_BYTES", str(2 * MAX_INPUT_AUDIO_FRAME_BYTES.default))
    handler = _web_handler()
    _send(handler, MAX_INPUT_AUDIO_FRAME_BYTES.default + 3)
    assert handler.queues["transcriber"].qsize() == 1


def test_a_freeswitch_frame_past_the_cap_is_dropped(clock):
    queues = {"transcriber": asyncio.Queue(), "dtmf": asyncio.Queue()}
    handler = FreeSwitchInputHandler(
        queues=queues, input_types={"audio": 0}, websocket=MagicMock(), conversation_recording=_recording()
    )
    handler.ingest_audio(bytes(MAX_INPUT_AUDIO_FRAME_BYTES.default + 1))
    assert handler.ingest_buffer == b""
    assert handler.conversation_recording["input"]["data"] == b""
    handler.ingest_audio(bytes(FreeSwitchInputHandler.INGEST_CHUNK_BYTES))
    assert queues["transcriber"].qsize() == 1
