"""Vonage Voice API WebSocket: raw L16 both ways as binary messages, JSON events and commands as text."""

import asyncio
import audioop
import json
import time

import pytest

from bolna.enums import TelephonyProvider
from bolna.helpers.mark_event_meta_data import MarkEventMetaData
from bolna.helpers.utils import pcm_to_wav_bytes
from bolna.input_handlers import dtmf as dtmf_module
from bolna.input_handlers.telephony_providers.vonage import VonageInputHandler
from bolna.models import IOModel
from bolna.output_handlers.telephony_providers import vonage as vonage_output
from bolna.output_handlers.telephony_providers.vonage import VonageOutputHandler
from bolna.transcriber.gladia_transcriber import GladiaTranscriber
from bolna.transcriber.openai_transcriber import OpenAITranscriber
from bolna.transcriber.pixa_transcriber import PixaTranscriber

CONNECTED = {"event": "websocket:connected", "content-type": "audio/l16;rate=8000", "uuid": "call-1"}
FRAME = bytes(range(1, 161)) * 2  # 20 ms of 8 kHz L16, none of it zero


class VonageSocket:
    """Stands in for the accepted starlette socket: replays what Vonage sends and records what it receives."""

    def __init__(self, *incoming):
        self.incoming = asyncio.Queue()
        for message in incoming:
            self.deliver(message)
        self.sent = []

    def deliver(self, message):
        if isinstance(message, bytes):
            self.incoming.put_nowait({"type": "websocket.receive", "bytes": message})
        elif isinstance(message, int):
            self.incoming.put_nowait({"type": "websocket.disconnect", "code": message})
        else:
            self.incoming.put_nowait({"type": "websocket.receive", "text": json.dumps(message)})

    async def receive(self):
        return await self.incoming.get()

    async def send_text(self, payload):
        await asyncio.sleep(0)
        self.sent.append(json.loads(payload))

    async def send_bytes(self, payload):
        await asyncio.sleep(0)
        self.sent.append(payload)

    @property
    def audio(self):
        return [message for message in self.sent if isinstance(message, bytes)]

    @property
    def commands(self):
        return [message["action"] for message in self.sent if isinstance(message, dict)]


def _input(socket, marks=None):
    return VonageInputHandler(
        {"transcriber": asyncio.Queue(), "dtmf": asyncio.Queue()},
        websocket=socket,
        input_types={"audio": 0},
        mark_event_meta_data=marks or MarkEventMetaData(),
        observable_variables={},
    )


def _output(socket, marks=None):
    handler = VonageOutputHandler(websocket=socket, mark_event_meta_data=marks or MarkEventMetaData())
    handler.stream_sid = "call-1"
    return handler


def _packet(audio, audio_format="pcm", final=False, **meta):
    return {
        "data": audio,
        "meta_info": {
            "format": audio_format,
            "sequence_id": 1,
            "turn_id": 1,
            "end_of_llm_stream": final,
            "end_of_synthesizer_stream": final,
            **meta,
        },
    }


def _drain(queue):
    return [queue.get_nowait() for _ in range(queue.qsize())]


# ---------------------------------------------------------------- registration


def test_vonage_is_a_linear16_telephony_provider():
    assert IOModel(provider="vonage").provider == "vonage"
    assert "vonage" in TelephonyProvider.telephony_values()
    assert "vonage" not in TelephonyProvider.mulaw_values()


@pytest.mark.parametrize("cls, rate", [(GladiaTranscriber, "sample_rate"), (PixaTranscriber, "input_sampling_rate")])
async def test_transcribers_that_list_carriers_by_name_read_vonage_as_8k(cls, rate):
    vonage, plivo = (cls(p, output_queue=asyncio.Queue(), sampling_rate=16000) for p in ("vonage", "plivo"))
    assert getattr(vonage, rate) == 8000
    assert vonage.encoding == plivo.encoding


async def test_openai_transcriber_reads_vonage_as_8k_linear16():
    transcriber = OpenAITranscriber("vonage", output_queue=asyncio.Queue(), sampling_rate=16000)
    assert (transcriber.encoding, transcriber.input_sampling_rate) == ("linear16", 8000)


# ---------------------------------------------------------------- input


async def test_connected_event_gives_the_call_and_stream_ids():
    handler = _input(VonageSocket(CONNECTED, 1000))
    await handler._listen()

    assert handler.get_call_sid() == "call-1"
    assert handler.get_stream_sid() == "call-1"
    assert handler.stream_sid_ready.is_set()


async def test_a_call_connected_without_a_uuid_can_still_play_audio():
    handler = _input(VonageSocket({"event": "websocket:connected", "content-type": "audio/l16;rate=8000"}, 1000))
    handler.set_fallback_call_sid("from-call-record")
    await handler._listen()

    assert handler.get_stream_sid()  # the output handler drops every packet until this is set
    assert handler.get_call_sid() == "from-call-record"


async def test_caller_audio_reaches_the_transcriber_in_200ms_packets_and_the_rest_at_hangup():
    frames = [bytes([i]) * 320 for i in range(1, 13)]
    handler = _input(VonageSocket(CONNECTED, *frames, 1000))
    await handler._listen()

    first, rest, eos = _drain(handler.queues["transcriber"])
    assert first["data"] == b"".join(frames[:10])
    assert (first["meta_info"]["io"], first["meta_info"]["call_sid"]) == ("vonage", "call-1")
    assert rest["data"] == b"".join(frames[10:])
    assert eos["data"] is None and eos["meta_info"]["eos"] is True
    assert handler.input_stream_ended is True


async def test_digits_are_collected_only_when_the_agent_takes_them(monkeypatch):
    monkeypatch.setattr(dtmf_module, "DTMF_INTERDIGIT_TIMEOUT_S", 0.02)
    presses = [{"event": "websocket:dtmf", "digit": digit, "duration": 260} for digit in "12"]
    handler = _input(VonageSocket(*presses, 1000))
    await handler._listen()
    await asyncio.sleep(0.05)
    assert handler.queues["dtmf"].empty()

    handler = _input(VonageSocket(*presses, 1000))
    handler.is_dtmf_active = True
    await handler._listen()
    await asyncio.sleep(0.05)
    assert _drain(handler.queues["dtmf"]) == ["12"]


async def test_an_unreadable_event_does_not_end_the_callers_audio():
    socket = VonageSocket(CONNECTED, {"event": "websocket:notify"}, ["not", "an", "event"])
    socket.incoming.put_nowait({"type": "websocket.receive", "text": "not json"})
    socket.deliver(FRAME * 10)
    socket.deliver(1000)
    handler = _input(socket)
    await handler._listen()

    assert _drain(handler.queues["transcriber"])[0]["data"] == FRAME * 10


# ---------------------------------------------------------------- output


async def test_audio_goes_out_as_binary_20ms_frames_between_two_notifies():
    socket = VonageSocket()
    assert await _output(socket).handle(_packet(FRAME * 3, mark_id="m1")) is True

    pre_mark, *frames, post_mark = socket.sent
    assert frames == [FRAME] * 3
    assert pre_mark["action"] == "notify"
    assert post_mark == {"action": "notify", "payload": {"name": "m1"}}


@pytest.mark.parametrize("audio_format", ["mulaw", "ulaw"])
async def test_mulaw_is_decoded_and_timed_as_l16(audio_format):
    marks = MarkEventMetaData()
    socket = VonageSocket()
    mulaw = bytes([0x9C, 0x1C] * 80)
    await _output(socket, marks).handle(_packet(mulaw, audio_format, mark_id="m1"))

    assert socket.audio == [audioop.ulaw2lin(mulaw, 2)]
    assert marks.mark_event_meta_data["m1"]["duration"] == 0.02


async def test_a_wav_header_is_not_played():
    socket = VonageSocket()
    await _output(socket).handle(_packet(pcm_to_wav_bytes(FRAME, sample_rate=8000), "wav"))
    assert socket.audio == [FRAME]


async def test_an_unreadable_wav_chunk_costs_only_its_own_audio():
    socket = VonageSocket()
    handler = _output(socket)
    await handler.handle(_packet(pcm_to_wav_bytes(FRAME, sample_rate=8000)[:101], "wav", mark_id="bad"))
    await handler.handle(_packet(FRAME))

    assert {"action": "notify", "payload": {"name": "bad"}} in socket.sent
    assert socket.audio == [FRAME]


async def test_a_partial_frame_is_carried_into_the_next_chunk_without_a_gap():
    speech = FRAME * 3
    marks = MarkEventMetaData()
    socket = VonageSocket()
    handler = _output(socket, marks)
    for chunk in (speech[:101], speech[101:500], speech[500:]):
        await handler.handle(_packet(chunk))

    assert socket.audio == [FRAME] * 3
    # The first chunk was shorter than a frame, so only its mark went out; its text still has to be acknowledged.
    assert [mark["duration"] for mark in marks._mark_history.values()] == [0, 0.02, 0.04]


@pytest.mark.parametrize("ending", [[(FRAME[:100], True)], [(FRAME[:100], False), (b"\x00", True)]])
async def test_the_end_of_a_reply_is_padded_to_a_full_frame(ending):
    socket = VonageSocket()
    handler = _output(socket)
    await handler.handle(_packet(FRAME))
    for audio, final in ending:
        await handler.handle(_packet(audio, final=final, mark_id="last" if final else None))

    assert socket.audio == [FRAME, FRAME[:100] + b"\x00" * 220]
    assert socket.sent[-1]["payload"] == {"name": "last"}


async def test_the_end_sentinel_alone_sends_only_its_mark():
    socket = VonageSocket()
    assert not await _output(socket).handle(_packet(b"\x00", final=True, mark_id="last"))
    assert socket.sent == [{"action": "notify", "payload": {"name": "last"}}]


async def test_an_interruption_clears_the_queue_and_drops_the_partial_frame():
    marks = MarkEventMetaData()
    socket = VonageSocket()
    handler = _output(socket, marks)
    await handler.handle(_packet(FRAME[:100]))
    await handler.handle_interruption()
    await handler.handle(_packet(FRAME))

    assert socket.commands.count("clear") == 1
    assert socket.audio == [FRAME]
    assert len(marks.mark_event_meta_data) == 2  # only the new chunk's marks are still waited for


async def test_an_interruption_never_lands_inside_a_chunk():
    marks = MarkEventMetaData()
    socket = VonageSocket()
    handler = _output(socket, marks)
    sending = asyncio.create_task(handler.handle(_packet(FRAME * 50)))
    while len(socket.audio) < 5:
        await asyncio.sleep(0)
    await handler.handle_interruption()
    await sending

    assert socket.sent[-1] == {"action": "clear"}
    assert marks.mark_event_meta_data == {}


async def test_an_interruption_does_not_wait_for_the_rest_of_the_reply():
    socket = VonageSocket()
    handler = _output(socket)
    sending = asyncio.create_task(handler.handle(_packet(FRAME * 50)))
    while len(socket.audio) < 5:
        await asyncio.sleep(0)
    next_chunk = asyncio.create_task(handler.handle(_packet(FRAME * 2)))
    await asyncio.sleep(0)
    await handler.handle_interruption()
    await sending

    assert not await next_chunk
    assert len(socket.audio) < 10
    assert socket.sent[-1] == {"action": "clear"}


async def test_a_chunk_that_arrives_while_clear_goes_out_is_not_played():
    socket = VonageSocket()
    handler = _output(socket)
    clearing = asyncio.create_task(handler.handle_interruption())
    await asyncio.sleep(0)  # clear is on its way out
    assert not await handler.handle(_packet(FRAME))
    await clearing

    assert socket.sent == [{"action": "clear"}]


async def test_a_long_reply_waits_for_room_in_vonages_queue(monkeypatch):
    monkeypatch.setattr(vonage_output, "MAX_QUEUED_AUDIO_S", 0.2)
    marks = MarkEventMetaData()
    socket = VonageSocket()
    handler = _output(socket, marks)
    await handler.handle(_packet(FRAME * 25))  # 0.5 s
    started = time.time()
    await handler.handle(_packet(FRAME))

    assert time.time() - started == pytest.approx(0.3, abs=0.15)
    assert len(socket.audio) == 26


async def test_a_chunk_still_waiting_when_the_caller_interrupts_is_not_played(monkeypatch):
    monkeypatch.setattr(vonage_output, "MAX_QUEUED_AUDIO_S", 0.2)
    socket = VonageSocket()
    handler = _output(socket)
    await handler.handle(_packet(FRAME * 500))
    waiting = asyncio.create_task(handler.handle(_packet(FRAME)))
    await asyncio.sleep(0.01)
    await handler.handle_interruption()

    assert not await asyncio.wait_for(waiting, timeout=1)
    assert socket.sent[-1] == {"action": "clear"}


async def test_a_chunk_longer_than_vonages_queue_is_sent_as_it_plays(monkeypatch):
    monkeypatch.setattr(vonage_output, "QUEUE_LIMIT_S", 0.2)
    socket = VonageSocket()
    started = time.time()
    await _output(socket).handle(_packet(FRAME * 25, mark_id="m1"))  # 0.5 s

    assert time.time() - started == pytest.approx(0.3, abs=0.15)
    assert socket.audio == [FRAME] * 25
    assert socket.sent[-1] == {"action": "notify", "payload": {"name": "m1"}}


async def test_a_chunk_sent_as_it_plays_is_timed_from_its_first_frame(monkeypatch):
    monkeypatch.setattr(vonage_output, "QUEUE_LIMIT_S", 0.2)
    marks = MarkEventMetaData()
    socket = VonageSocket()
    started = time.time()
    sending = asyncio.create_task(_output(socket, marks).handle(_packet(FRAME * 25, mark_id="m1")))  # 0.5 s
    await asyncio.sleep(0.1)
    assert "m1" in marks.mark_event_meta_data  # a hangup waits for the chunk while it is still going out
    await sending

    assert marks.get_audio_playing_until() - started == pytest.approx(0.5, abs=0.1)


async def test_an_interruption_does_not_wait_for_a_long_chunk_to_fit(monkeypatch):
    monkeypatch.setattr(vonage_output, "QUEUE_LIMIT_S", 0.2)
    socket = VonageSocket()
    handler = _output(socket)
    sending = asyncio.create_task(handler.handle(_packet(FRAME * 500)))  # 10 s
    await asyncio.sleep(0.05)
    await asyncio.wait_for(handler.handle_interruption(), timeout=0.5)
    await sending

    assert len(socket.audio) < 20
    assert socket.sent[-1] == {"action": "clear"}


# ---------------------------------------------------------------- both


async def test_a_notify_coming_back_marks_the_reply_as_heard():
    marks = MarkEventMetaData()
    socket = VonageSocket(CONNECTED)
    listener, speaker = _input(socket, marks), _output(socket, marks)
    await speaker.handle(_packet(FRAME, final=True, text_synthesized="Hello there. "))

    pre_mark, _, post_mark = socket.sent
    for command in (pre_mark, post_mark):
        socket.deliver({"event": "websocket:notify", "payload": command["payload"]})
    socket.deliver(1000)
    await listener._listen()

    assert listener.get_response_heard_for_turn(1) == "Hello there."
    assert listener.is_audio_being_played_to_user() is False
    assert marks.mark_event_meta_data == {}
