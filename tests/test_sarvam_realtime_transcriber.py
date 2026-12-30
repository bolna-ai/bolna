"""saaras:v4 on Sarvam's realtime socket (/speech-to-text-realtime/ws).

The socket closes with 4000 on a parameter it doesn't take, and it names things differently from
the legacy socket (language_code, auto, or-IN), so the URL is pinned here.
"""

import asyncio
import base64
import json
from urllib.parse import parse_qs, urlparse

import pytest

from bolna.transcriber.sarvam_transcriber import SarvamRealtimeTranscriber


def _realtime(telephony_provider="plivo", language="hi-IN", **kwargs):
    return SarvamRealtimeTranscriber(
        telephony_provider=telephony_provider,
        model="saaras:v4",
        language=language,
        stream=True,
        transcriber_key="test-key",
        **kwargs,
    )


def _endpoint_and_params(transcriber):
    url = urlparse(transcriber.ws_url)
    return f"{url.scheme}://{url.netloc}{url.path}", {key: values[0] for key, values in parse_qs(url.query).items()}


def test_a_plivo_call_streams_its_8khz_linear16_audio_to_the_realtime_socket():
    endpoint, params = _endpoint_and_params(_realtime())

    assert endpoint == "wss://api.sarvam.ai/speech-to-text-realtime/ws"
    assert params == {
        "model": "saaras:v4",
        "language_code": "hi-IN",
        "sample_rate": "8000",
        "encoding": "linear16",
        "silence_duration_ms": "100",
    }


@pytest.mark.parametrize(("language", "language_code"), [("od-IN", "or-IN"), ("unknown", "auto"), ("ta-IN", "ta-IN")])
def test_the_language_is_named_the_way_the_realtime_socket_names_it(language, language_code):
    assert _endpoint_and_params(_realtime(language=language))[1]["language_code"] == language_code


@pytest.mark.parametrize(
    ("telephony_provider", "sampling_rate", "sample_rate", "encoding"),
    [
        ("plivo", 16000, "8000", "linear16"),
        ("twilio", 16000, "8000", "mulaw"),
        ("web_based_call", 16000, "16000", "linear16"),
        ("web_based_call", 24000, "16000", "linear16"),
    ],
)
def test_audio_goes_out_at_a_rate_and_encoding_the_realtime_socket_takes(
    telephony_provider, sampling_rate, sample_rate, encoding
):
    params = _endpoint_and_params(_realtime(telephony_provider=telephony_provider, sampling_rate=sampling_rate))[1]

    assert (params["sample_rate"], params["encoding"]) == (sample_rate, encoding)


def test_keyterms_context_and_hinglish_carry_over_to_the_realtime_socket():
    transcriber = _realtime(keywords="order status, धन्यवाद:2", context="billing support", hinglish_mode=True)
    params = _endpoint_and_params(transcriber)[1]

    assert json.loads(params["keyterms"]) == ["order status", "धन्यवाद"]
    assert params["prompt"] == "billing support"
    assert params["mode"] == "codemix"


class ReplaySocket:
    def __init__(self, events):
        self.messages = [json.dumps(event) for event in events]

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.messages:
            raise StopAsyncIteration
        return self.messages.pop(0)


def _receive(transcriber, events):
    transcriber.meta_info = {}

    async def receive():
        return [packet async for packet in transcriber.receiver(ReplaySocket(events))]

    return asyncio.run(receive())


@pytest.mark.parametrize("audio_duration_s", [12.5, "12.5"])
def test_a_turn_reaches_bolna_as_the_packets_the_legacy_socket_gives_and_bills_sarvams_seconds(audio_duration_s):
    transcriber = _realtime()
    packets = _receive(
        transcriber,
        [
            {"event": "session.begin", "request_id": "req-1", "config": {"silence_duration_ms": 100}},
            {"event": "vad.speech_start", "utterance_idx": 0},
            {"event": "vad.speech_end", "utterance_idx": 0},
            {"event": "transcript.final", "utterance_idx": 0, "text": "हाँ, बताइए।"},
            {"event": "session.end", "request_id": "req-1", "audio_duration_s": audio_duration_s},
        ],
    )

    assert [packet["data"] for packet in packets] == [
        "speech_started",
        "speech_ended",
        {"type": "interim_transcript_received", "content": "हाँ, बताइए।"},
        {"type": "transcript", "content": "हाँ, बताइए।"},
    ]
    assert transcriber.billed_audio_s() == 12.5


def test_only_a_fatal_error_marks_the_connection_failed():
    survives = _realtime()
    packets = _receive(
        survives,
        [
            {"event": "error", "code": "chunk_too_large", "is_fatal": False, "message": "frame over the cap"},
            {"event": "transcript.final", "utterance_idx": 0, "text": "हाँ"},
        ],
    )
    assert survives.connection_error is None
    assert {"type": "transcript", "content": "हाँ"} in [packet["data"] for packet in packets]

    rejected = _realtime()
    _receive(
        rejected,
        [
            {
                "event": "error",
                "code": "invalid_request",
                "is_fatal": True,
                "message": "bad sample_rate",
                "status_code": 400,
            }
        ],
    )
    assert rejected.connection_error == "invalid_request: bad sample_rate"


@pytest.mark.parametrize(("language", "detected_language_code"), [("ta-IN", "ta-IN"), ("or-IN", "od-IN")])
def test_auto_detect_hands_the_detected_language_to_bolna(language, detected_language_code):
    transcriber = _realtime(language="unknown")
    packets = _receive(
        transcriber,
        [
            {
                "event": "transcript.final",
                "utterance_idx": 0,
                "text": "வணக்கம்",
                "language": language,
                "language_confidence": 0.93,
            }
        ],
    )

    transcript = next(p for p in packets if isinstance(p["data"], dict) and p["data"]["type"] == "transcript")
    assert transcript["meta_info"]["detected_language_code"] == detected_language_code


@pytest.mark.parametrize("frame", ["not json", "[1, 2]"])
def test_a_malformed_frame_is_skipped_and_the_session_goes_on(frame):
    transcriber = _realtime()
    socket = ReplaySocket([{"event": "transcript.final", "utterance_idx": 0, "text": "हाँ"}])
    socket.messages.insert(0, frame)
    transcriber.meta_info = {}

    async def receive():
        return [packet async for packet in transcriber.receiver(socket)]

    assert {"type": "transcript", "content": "हाँ"} in [packet["data"] for packet in asyncio.run(receive())]


class RecordingSocket:
    def __init__(self):
        self.sent = []
        self.closed = False

    async def send(self, message):
        self.sent.append(json.loads(message))

    async def close(self):
        self.closed = True


def _send(transcriber, packets):
    for packet in packets:
        transcriber.input_queue.put_nowait(packet)
    socket = RecordingSocket()
    asyncio.run(transcriber.sender_stream(socket))
    return socket


def _audio(data):
    return {"data": data, "meta_info": {}}


END_OF_STREAM = {"data": None, "meta_info": {"eos": True}}


@pytest.mark.parametrize("telephony_provider", ["plivo", "twilio"])
def test_telephony_audio_goes_out_unchanged_as_audio_input(telephony_provider):
    frame = bytes(range(256)) * 12 + bytes(128)
    transcriber = _realtime(telephony_provider=telephony_provider, input_queue=asyncio.Queue())

    socket = _send(transcriber, [_audio(frame), END_OF_STREAM])

    assert socket.sent[0] == {"event": "audio_input", "audio": base64.b64encode(frame).decode()}


def test_at_hangup_the_socket_is_closed_right_away():
    transcriber = _realtime(input_queue=asyncio.Queue())

    socket = _send(transcriber, [END_OF_STREAM])

    assert socket.sent == []
    assert socket.closed


def test_a_frame_that_cannot_be_converted_is_skipped_and_the_stream_goes_on():
    transcriber = _realtime(telephony_provider="web_based_call", sampling_rate=24000, input_queue=asyncio.Queue())

    socket = _send(transcriber, [_audio(bytes(4801)), _audio(bytes(4800)), END_OF_STREAM])

    assert len(socket.sent) == 1
    assert socket.closed


def test_audio_at_a_rate_the_socket_refuses_goes_out_as_16khz():
    transcriber = _realtime(telephony_provider="web_based_call", sampling_rate=24000, input_queue=asyncio.Queue())
    tenth_of_a_second_at_24khz = bytes(4800)

    socket = _send(transcriber, [_audio(tenth_of_a_second_at_24khz), END_OF_STREAM])

    sent_bytes = len(base64.b64decode(socket.sent[0]["audio"]))
    assert abs(sent_bytes - 3200) <= 4
