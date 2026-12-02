"""A TTS provider rejecting the call ends it with the provider's reason; a passing failure keeps it going."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import websockets
import websockets.protocol
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosedOK, InvalidStatus
from websockets.frames import Close
from websockets.http11 import Response

from bolna.exceptions import SynthesizerError
from bolna.synthesizer import stream_synthesizer
from bolna.synthesizer.base_synthesizer import raise_if_rejected
from bolna.synthesizer.cartesia_synthesizer import CartesiaSynthesizer
from bolna.synthesizer.deepgram_synthesizer import DeepgramSynthesizer
from bolna.synthesizer.elevenlabs_synthesizer import ElevenlabsSynthesizer, ElevenlabsV3Synthesizer
from bolna.synthesizer.navana_synthesizer import NavanaSynthesizer
from bolna.synthesizer.pixa_synthesizer import PixaSynthesizer
from bolna.synthesizer.rime_synthesizer import RimeSynthesizer
from bolna.synthesizer.sarvam_synthesizer import SarvamSynthesizer
from bolna.synthesizer.smallest_synthesizer import SmallestSynthesizer
from bolna.synthesizer.soniox_synthesizer import SonioxSynthesizer
from bolna.synthesizer.stream_synthesizer import StreamSynthesizer
from bolna.synthesizer.synthesizer_pool import SynthesizerPool

INVALID_KEY = Close(1008, "API key is invalid.")
OPEN = "open"


@pytest.fixture
def instant_sleep(monkeypatch):
    real_sleep = asyncio.sleep

    async def no_wait(_):
        await real_sleep(0)

    monkeypatch.setattr(stream_synthesizer.asyncio, "sleep", no_wait)


class Socket:
    """Open for `open_ticks` checks, then closed by the server with `close` (None: no close frame)."""

    def __init__(self, close, open_ticks=0, closed_by_us=False):
        self.close, self.open_ticks = close, open_ticks
        self.protocol = SimpleNamespace(
            close_rcvd=None if close is OPEN else close, close_rcvd_then_sent=False if closed_by_us else True
        )

    @property
    def state(self):
        if self.close is OPEN or self.open_ticks > 0:
            self.open_ticks -= 1
            return websockets.protocol.State.OPEN
        return websockets.protocol.State.CLOSED


class Redialling(StreamSynthesizer):
    """Each dial returns the next socket in `sockets`."""

    def __init__(self, sockets):
        super().__init__(provider_name="elevenlabs")
        self.sockets = list(sockets)

    async def establish_connection(self):
        return self.sockets.pop(0) if self.sockets else None


@pytest.mark.parametrize(
    "close",
    [INVALID_KEY, Close(1003, "unsupported data"), Close(4001, "unauthorized"), Close(4999, "suspended")],
)
async def test_a_provider_closing_every_socket_with_a_rejection_ends_the_call(instant_sleep, close):
    synth = Redialling([Socket(close) for _ in range(5)])

    await asyncio.wait_for(synth.monitor_connection(), timeout=1)

    assert synth.connection_error == f"elevenlabs closed the connection ({close.code}): {close.reason}"
    assert len(synth.sockets) == 2, "the monitor kept redialling after giving up"


@pytest.mark.parametrize("code", [1002, 1011, 1012, 1013, 1014])
async def test_a_provider_failing_or_restarting_keeps_being_redialled(instant_sleep, code):
    synth = Redialling([Socket(Close(code, "service restart")) for _ in range(5)] + [Socket(OPEN)])

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(synth.monitor_connection(), timeout=0.05)

    assert synth.connection_error is None
    assert synth.sockets == [], "the monitor stopped redialling"


@pytest.mark.parametrize(
    "sockets",
    [
        [Socket(INVALID_KEY), Socket(INVALID_KEY), Socket(None), Socket(INVALID_KEY), Socket(OPEN)],
        [Socket(INVALID_KEY), Socket(INVALID_KEY), Socket(Close(1012, "")), Socket(INVALID_KEY), Socket(OPEN)],
        [Socket(Close(1008, "idle timeout"), open_ticks=1) for _ in range(4)] + [Socket(OPEN)],
        [Socket(INVALID_KEY, closed_by_us=True) for _ in range(4)] + [Socket(OPEN)],
        [Socket(Close(1005, "")) for _ in range(4)] + [Socket(OPEN)],
    ],
    ids=[
        "rejections broken by a dropped socket",
        "rejections broken by a restart",
        "idle closes of sockets that served",
        "our own close",
        "empty close",
    ],
)
async def test_closes_that_are_not_a_rejection_keep_the_call(instant_sleep, sockets):
    synth = Redialling(sockets)

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(synth.monitor_connection(), timeout=0.05)

    assert synth.connection_error is None


class FailingSynth:
    """Its first receiver ends on a dropped socket; the next one finds the rejection."""

    connection_time = 0
    conversation_ended = False
    calls = 0

    async def generate(self):
        self.calls += 1
        if self.calls > 1:
            raise SynthesizerError("Cartesia rejected the request (402): out of credits")
        yield {"meta_info": {}, "data": b"\x00"}


async def test_a_pool_passes_the_active_synthesizers_failure_to_the_call():
    pool = SynthesizerPool({"en": FailingSynth()}, "en", {})
    pool._gen_task = asyncio.create_task(pool._run_generate("en"))

    stream = pool.generate()
    await asyncio.wait_for(anext(stream), timeout=1)
    with pytest.raises(SynthesizerError, match="out of credits"):
        await asyncio.wait_for(anext(stream), timeout=1)


@pytest.mark.parametrize("status", [401, 402, 403, 404])
def test_a_rejected_request_ends_the_call(status):
    with pytest.raises(SynthesizerError, match=f"Gemini rejected the request \\({status}\\): denied"):
        raise_if_rejected("Gemini", status, "denied")


@pytest.mark.parametrize("status", [400, 429, 500, 503])
def test_a_request_that_may_pass_next_turn_does_not_end_the_call(status):
    raise_if_rejected("Gemini", status, "busy")


class Frames:
    """Serves `frames` to one synthesizer, then ends the call."""

    def __init__(self, synth, frames):
        self.synth, self.frames = synth, list(frames)
        self.state = websockets.protocol.State.OPEN

    async def recv(self):
        if self.frames:
            return json.dumps(self.frames.pop(0))
        self.synth.conversation_ended = True
        raise ConnectionClosedOK(Close(1000, ""), None)


async def received(synth, frames):
    synth.websocket = Frames(synth, frames)

    async def collect():
        return [chunk async for chunk in synth.receiver()]

    return await asyncio.wait_for(collect(), timeout=1)


def sarvam():
    return SarvamSynthesizer(
        voice_id="shubh",
        model="bulbul:v3",
        language="hi-IN",
        stream=True,
        synthesizer_key="test-key",
        task_manager_instance=MagicMock(),
    )


def sarvam_error(code, message):
    return {"type": "error", "data": {"message": message, "code": code}}


@pytest.mark.parametrize(
    "code, message",
    [
        (408, "Websocket was left open without any messages for too long."),
        (400, "Text must contain at least one character from the allowed languages."),
        (422, "400: Text must contain at least one character from the allowed languages."),
    ],
)
async def test_sarvam_idle_or_unspeakable_text_keeps_the_call(code, message):
    synth = sarvam()
    audio_after = {"type": "audio", "data": {"audio": "AAAA"}}

    chunks = await received(synth, [sarvam_error(code, message), audio_after])

    assert chunks == [b"\x00\x00\x00"]
    assert synth.connection_error is None


@pytest.mark.parametrize(
    "code, message",
    [
        (402, "Credits exhausted."),
        (422, "400: Speaker 'anushka' is not compatible with model bulbul:v3"),
    ],
)
async def test_sarvam_rejections_end_the_call(code, message):
    synth = sarvam()
    audio_after = {"type": "audio", "data": {"audio": "AAAA"}}

    chunks = await received(synth, [sarvam_error(code, message), audio_after])

    assert chunks == []
    assert message in synth.connection_error


def soniox():
    return SonioxSynthesizer(voice="Adrian", synthesizer_key="test-key", stream=True, task_manager_instance=MagicMock())


def soniox_error(stream_id, code, message):
    return {"stream_id": stream_id, "error_type": "rejected", "error_code": code, "error_message": message}


async def test_soniox_rejecting_the_key_ends_the_call():
    synth = soniox()
    synth.stream_id, synth._stream_open = "s1", True

    chunks = await received(synth, [soniox_error("s1", 401, "Invalid API key")])

    assert chunks == []
    assert synth.connection_error == "Soniox rejected the request (401): Invalid API key"


@pytest.mark.parametrize(
    "frames_before",
    [[], [{"stream_id": "s1", "terminated": True}]],
    ids=["cancel still pending", "cancel crossed the stream's end"],
)
async def test_soniox_failing_a_cancelled_stream_keeps_the_call(frames_before):
    synth = soniox()
    synth.stream_id, synth._stream_open = "s1", True
    await synth.handle_interruption()
    synth.stream_id, synth._stream_open = "s2", True
    live_audio = {"stream_id": "s2", "audio": "AAAA"}
    synth.websocket = Frames(synth, [*frames_before, soniox_error("s1", 404, "Stream not found"), live_audio])

    assert await asyncio.wait_for(anext(synth.receiver()), timeout=1) == b"\x00\x00\x00"
    assert synth.connection_error is None


async def test_cartesia_out_of_credits_ends_the_call():
    synth = CartesiaSynthesizer(
        voice_id="v", voice="v", synthesizer_key="test-key", stream=True, task_manager_instance=MagicMock()
    )
    rejection = {"type": "error", "status_code": 402, "done": True, "error": "Insufficient credits"}

    chunks = await received(synth, [rejection])

    assert chunks == []
    assert synth.connection_error == "Cartesia rejected the request (402): Insufficient credits"


async def test_cartesia_rejecting_a_deleted_dictionary_on_every_message_keeps_the_call():
    # A turn sent in one go carries the dictionary on its text and closing messages, and each comes back rejected.
    tm = MagicMock()
    synth = CartesiaSynthesizer(
        voice_id="v",
        voice="v",
        synthesizer_key="test-key",
        stream=True,
        task_manager_instance=tm,
        pronunciation_dict_id="pdict_1",
    )
    rejection = {
        "type": "error",
        "context_id": "ctx-1",
        "status_code": 404,
        "done": True,
        "error": "Pronunciation dictionary not found",
    }

    await received(synth, [rejection, rejection])

    assert synth.connection_error is None
    assert synth.pronunciation_dict_id is None
    tm.record_non_fatal_synthesizer_error.assert_called_once()


async def test_cartesia_rejection_mentioning_pronunciation_after_a_dropped_dictionary_ends_the_call():
    synth = CartesiaSynthesizer(
        voice_id="v",
        voice="v",
        synthesizer_key="test-key",
        stream=True,
        task_manager_instance=MagicMock(),
        pronunciation_dict_id="pdict_1",
    )
    dictionary_rejection = {
        "type": "error",
        "context_id": "ctx-1",
        "status_code": 404,
        "done": True,
        "error": "Pronunciation dictionary not found",
    }
    unrelated = {
        "type": "error",
        "context_id": "ctx-2",
        "status_code": 404,
        "done": True,
        "error": "Voice not found for this pronunciation request",
    }

    chunks = await received(synth, [dictionary_rejection, unrelated])

    assert chunks == [b"\x00"]
    assert (
        synth.connection_error == "Cartesia rejected the request (404): Voice not found for this pronunciation request"
    )


def deepgram():
    return DeepgramSynthesizer(voice_id="aura-2-thalia-en", voice="Thalia", synthesizer_key="test-key", stream=True)


def rime():
    return RimeSynthesizer(voice_id="astra", voice="Astra", model="mistv2", synthesizer_key="test-key", stream=True)


def smallest():
    return SmallestSynthesizer(voice_id="meher", synthesizer_key="test-key", stream=True)


def cartesia():
    return CartesiaSynthesizer(voice_id="v", voice="v", synthesizer_key="test-key", stream=True)


def elevenlabs_v1():
    return ElevenlabsSynthesizer(voice="v", voice_id="vid", synthesizer_key="test-key", caching=False)


def elevenlabs_v3():
    return ElevenlabsV3Synthesizer(voice="v", voice_id="vid", synthesizer_key="test-key", caching=False)


def pixa():
    return PixaSynthesizer(voice_id="v", voice="v", synthesizer_key="test-key")


def navana():
    return NavanaSynthesizer(
        voice="Default Female", voice_id="default_female", synthesizer_key="test-key", stream=True, caching=False
    )


@pytest.mark.parametrize(
    "make, provider",
    [
        (deepgram, "Deepgram"),
        (rime, "Rime"),
        (smallest, "Smallest"),
        (sarvam, "Sarvam"),
        (soniox, "Soniox"),
        (cartesia, "Cartesia"),
        (elevenlabs_v1, "ElevenLabs"),
        (elevenlabs_v3, "ElevenLabs"),
        (pixa, "Pixa"),
        (navana, "Navana"),
    ],
)
@pytest.mark.parametrize("status, fatal", [(401, True), (402, True), (503, False)])
async def test_a_rejected_handshake_ends_the_call_with_the_providers_reason(monkeypatch, make, provider, status, fatal):
    synth = make()

    async def reject(*args, **kwargs):
        raise InvalidStatus(Response(status, "rejected", Headers(), b'{"detail": "Insufficient credits"}'))

    monkeypatch.setattr(websockets, "connect", reject)

    assert await synth.establish_connection() is None
    expected = f'{provider} rejected the request ({status}): {{"detail": "Insufficient credits"}}' if fatal else None
    assert synth.connection_error == expected


@pytest.mark.parametrize("make, provider", [(pixa, "Pixa"), (elevenlabs_v3, "elevenlabs")])
async def test_own_reconnect_loops_end_the_call_on_repeated_rejections(instant_sleep, make, provider):
    synth = make()
    sockets = [Socket(INVALID_KEY) for _ in range(5)]

    async def dial():
        return sockets.pop(0) if sockets else None

    synth.establish_connection = dial

    await asyncio.wait_for(synth.monitor_connection(), timeout=1)

    assert synth.connection_error == f"{provider} closed the connection (1008): API key is invalid."
    assert len(sockets) == 2, "the monitor kept redialling after giving up"


def elevenlabs():
    return ElevenlabsSynthesizer(
        voice="v", voice_id="vid", synthesizer_key="test-key", caching=False, task_manager_instance=MagicMock()
    )


ELEVENLABS_AUDIO = {"audio": "AAAA"}


async def test_elevenlabs_running_out_of_quota_ends_the_call():
    synth = elevenlabs()
    quota = {"message": "This request exceeds your quota.", "error": "quota_exceeded", "code": 1008}

    chunks = await received(synth, [quota, ELEVENLABS_AUDIO])

    assert chunks == []
    assert synth.connection_error == "ElevenLabs quota_exceeded: This request exceeds your quota."


async def test_other_elevenlabs_errors_keep_the_call():
    synth = elevenlabs()
    idle = {"message": "No text input within the timeout.", "error": "input_timeout_exceeded", "code": 1008}

    chunks = await received(synth, [idle, ELEVENLABS_AUDIO])

    assert chunks == [(b"\x00\x00\x00", "")]
    assert synth.connection_error is None
