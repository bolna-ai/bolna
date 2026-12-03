"""Exotel AgentStream input/output handler tests for lifecycle, audio formats, marks, and disconnects."""

import asyncio
import audioop
import base64
import io
import json
import wave
from unittest.mock import patch

from starlette.websockets import WebSocketDisconnect

from bolna.enums import AudioPlaybackReason
from bolna.helpers.mark_event_meta_data import MarkEventMetaData
from bolna.helpers.observable_variable import ObservableVariable
from bolna.input_handlers.telephony_providers.exotel import ExotelInputHandler
from bolna.output_handlers.telephony_providers.exotel import ExotelOutputHandler


class _ScriptedWebSocket:
    def __init__(self, events):
        self._events = list(events)
        self.sent = []

    async def receive_text(self):
        if not self._events:
            raise WebSocketDisconnect(code=1000)
        item = self._events.pop(0)
        if isinstance(item, BaseException):
            raise item
        return json.dumps(item)

    async def send_text(self, payload):
        self.sent.append(json.loads(payload))


def _wav_bytes(pcm_bytes: bytes, sample_rate: int = 8000, sampwidth: int = 2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _input_handler(events):
    queues = {"transcriber": asyncio.Queue(), "dtmf": asyncio.Queue()}
    marks = MarkEventMetaData()
    observables = {
        "final_chunk_played_observable": ObservableVariable(False),
        "agent_hangup_observable": ObservableVariable(False),
    }
    handler = ExotelInputHandler(
        queues=queues,
        websocket=_ScriptedWebSocket(events),
        input_types={"audio": 0},
        mark_event_meta_data=marks,
        observable_variables=observables,
    )
    return handler, queues, marks


def _media_event(chunk_num: int, pcm_bytes: bytes, timestamp: str | None = "100"):
    media = {"chunk": str(chunk_num), "payload": base64.b64encode(pcm_bytes).decode("ascii")}
    if timestamp is not None:
        media["timestamp"] = timestamp
    return {"event": "media", "stream_sid": "stream-1", "media": media}


async def test_exotel_start_and_media_buffering_including_tail_flush_on_stop():
    pcm = b"\x01\x02" * 160
    events = [
        {
            "event": "start",
            "stream_sid": "stream-top",
            "start": {
                "stream_sid": "stream-1",
                "call_sid": "call-1",
                "media_format": {"encoding": "raw", "bit_rate": "16", "sample_rate": "8000"},
            },
        },
        *[_media_event(i, pcm, timestamp=None if i == 1 else str(i * 20)) for i in range(1, 13)],
        {"event": "stop", "stream_sid": "stream-1"},
    ]
    handler, queues, _ = _input_handler(events)

    await handler._listen()

    assert handler.call_sid == "call-1"
    assert handler.stream_sid == "stream-1"
    assert handler.stream_sid_ready.is_set()
    assert handler.media_format["sample_rate"] == "8000"

    packets = []
    while not queues["transcriber"].empty():
        packets.append(queues["transcriber"].get_nowait())

    assert len(packets) == 3  # 10-chunk batch + 2-chunk short tail flushed on stop + eos
    assert packets[0]["data"] == pcm * 10
    assert packets[0]["meta_info"]["io"] == "exotel"
    assert packets[0]["meta_info"]["call_sid"] == "call-1"
    assert packets[0]["meta_info"]["stream_sid"] == "stream-1"
    assert packets[1]["data"] == pcm * 2
    assert packets[2]["meta_info"]["eos"] is True


async def test_exotel_start_falls_back_to_top_level_ids():
    events = [
        {"event": "start", "call_sid": "call-top", "stream_sid": "stream-top", "start": {}},
        {"event": "stop"},
    ]
    handler, _, _ = _input_handler(events)

    await handler._listen()

    assert handler.call_sid == "call-top"
    assert handler.stream_sid == "stream-top"


async def test_exotel_dtmf_accumulates_until_hash():
    events = [
        {"event": "dtmf", "dtmf": {"digit": "4"}},
        {"event": "dtmf", "dtmf": {"digit": "2"}},
        {"event": "dtmf", "dtmf": {"digit": "#"}},
        {"event": "stop"},
    ]
    handler, queues, _ = _input_handler(events)
    handler.is_dtmf_active = True

    await handler._listen()

    assert queues["dtmf"].get_nowait() == "42"
    assert queues["dtmf"].empty()


async def test_exotel_disconnect_1006_flushes_tail_and_ends_stream_cleanly():
    pcm = b"\x03\x04" * 80
    events = [
        {"event": "start", "start": {"call_sid": "call-9", "stream_sid": "stream-9"}},
        _media_event(1, pcm),
        WebSocketDisconnect(code=1006),
    ]
    handler, queues, marks = _input_handler(events)

    await handler._listen()

    packets = []
    while not queues["transcriber"].empty():
        packets.append(queues["transcriber"].get_nowait())

    assert [p["data"] for p in packets] == [pcm, None]
    assert packets[1]["meta_info"]["eos"] is True
    assert handler.input_stream_ended is True
    assert marks.mark_changed.is_set()


async def test_exotel_output_converts_mulaw_strips_wav_header_and_pads_odd_pcm():
    ws = _ScriptedWebSocket([])
    handler = ExotelOutputHandler(websocket=ws, mark_event_meta_data=MarkEventMetaData())
    handler.stream_sid = "stream-out"

    mulaw_bytes = b"\x80\x90"
    msg_mulaw = await handler.form_media_message(mulaw_bytes, "mulaw")
    assert msg_mulaw == {
        "event": "media",
        "stream_sid": "stream-out",
        "media": {"payload": base64.b64encode(audioop.ulaw2lin(mulaw_bytes, 2)).decode("ascii")},
    }

    raw_pcm = b"\x11\x22\x33\x44"
    wav_payload = _wav_bytes(raw_pcm)
    msg_wav = await handler.form_media_message(wav_payload, "wav")
    assert base64.b64decode(msg_wav["media"]["payload"]) == raw_pcm

    msg_odd = await handler.form_media_message(b"\x11\x22\x33", "pcm")
    assert base64.b64decode(msg_odd["media"]["payload"]) == b"\x11\x22\x33\x00"


async def test_exotel_output_and_mark_lifecycle_with_clear_interruption():
    ws = _ScriptedWebSocket([])
    marks = MarkEventMetaData()
    out_handler = ExotelOutputHandler(websocket=ws, mark_event_meta_data=marks)

    # Interruption before stream_sid is set still clears marks without sending invalid clear frame.
    marks.update_data("stale-pre", {"type": "pre_mark_message", "sequence_id": 0})
    await out_handler.handle_interruption()
    assert ws.sent == []
    assert marks.fetch_data("stale-pre") == {}

    packet = {
        "data": b"\x05\x06" * 80,
        "meta_info": {
            "stream_sid": "stream-7",
            "sequence_id": 1,
            "turn_id": 1,
            "response_uid": "resp-1",
            "response_group_uid": "grp-1",
            "text_synthesized": "Hello caller.",
            "end_of_llm_stream": True,
            "end_of_synthesizer_stream": True,
            "format": "pcm",
            "mark_id": "final-mark-1",
        },
    }
    sent = await out_handler.handle(packet)
    assert sent is True
    assert [m["event"] for m in ws.sent] == ["mark", "media", "mark"]
    pre_mark_id = ws.sent[0]["mark"]["name"]
    post_mark_id = ws.sent[2]["mark"]["name"]
    assert post_mark_id == "final-mark-1"

    # Ack marks through ExotelInputHandler.
    in_handler, _, _ = _input_handler([])
    in_handler.mark_event_meta_data = marks
    in_handler.observable_variables = {
        "final_chunk_played_observable": ObservableVariable(False),
        "agent_hangup_observable": ObservableVariable(False),
    }

    in_handler.process_mark_message({"event": "mark", "mark": {"name": pre_mark_id}})
    assert in_handler.is_audio_being_played_to_user() is True

    in_handler.process_mark_message({"event": "mark", "mark": {"name": post_mark_id}})
    assert in_handler.is_audio_being_played_to_user() is False
    assert in_handler.get_response_heard_for_turn(1) == "Hello caller."
    assert in_handler.get_response_heard_by_user() == "Hello caller."

    # Interruption after media sends clear and invalidates any late mark echoes.
    ws.sent.clear()
    marks.update_data("late-mark", {"type": "conversation", "sequence_id": 2, "text_synthesized": "Ignored"})
    await out_handler.handle_interruption()
    assert ws.sent == [{"event": "clear", "stream_sid": "stream-7"}]

    in_handler.process_mark_message({"event": "mark", "mark": {"name": "late-mark"}})
    assert in_handler.get_response_heard_by_user() == ""
    assert in_handler.get_mark_event_meta_data_obj({"event": "mark"}) == {}

    # Closing audio playback state remains explicit.
    in_handler.update_is_audio_being_played(False, AudioPlaybackReason.FINAL_CHUNK_ACK)
    assert in_handler.is_audio_being_played_to_user() is False


async def test_exotel_output_handles_8bit_wav_without_closing_handler():
    ws = _ScriptedWebSocket([])
    marks = MarkEventMetaData()
    handler = ExotelOutputHandler(websocket=ws, mark_event_meta_data=marks)

    wav_8bit = _wav_bytes(b"\x80\xff\x00", sampwidth=1)
    packet_8bit = {
        "data": wav_8bit,
        "meta_info": {
            "stream_sid": "stream-8bit",
            "sequence_id": 1,
            "format": "wav",
            "mark_id": "m-8bit",
        },
    }

    # wav_bytes_to_pcm returns None for 8-bit uint8 WAV; ExotelOutputHandler must convert it and stay open.
    with patch("bolna.output_handlers.telephony_providers.exotel.wav_bytes_to_pcm", return_value=None):
        sent_first = await handler.handle(packet_8bit)

    assert sent_first is True
    assert handler.is_closed() is False
    media_msgs = [m for m in ws.sent if m.get("event") == "media"]
    assert len(media_msgs) == 1
    assert base64.b64decode(media_msgs[0]["media"]["payload"]) == b"\x00\x00\x00\x7f\x00\x80"

    # Subsequent chunks continue to send normally.
    sent_next = await handler.handle(
        {
            "data": b"\x01\x02" * 40,
            "meta_info": {"stream_sid": "stream-8bit", "sequence_id": 2, "format": "pcm", "mark_id": "m-pcm"},
        }
    )
    assert sent_next is True
    assert handler.is_closed() is False
