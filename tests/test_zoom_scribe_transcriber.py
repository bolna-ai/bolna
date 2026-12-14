import asyncio
import json

import pytest
import websockets

from bolna.models import Transcriber
from bolna.providers import SUPPORTED_TRANSCRIBER_PROVIDERS
from bolna.transcriber.zoom_scribe_transcriber import MULTILINGUAL, ZoomScribeTranscriber


@pytest.mark.parametrize(
    ("model", "language", "locale"),
    [
        ("zoom-scribe-en", "en", "en-US"),
        ("zoom-scribe-en-pro", "en", "en-US"),
        ("zoom-scribe-zh", "zh", "zh-CN"),
        ("zoom-scribe-fr", "fr", "fr-FR"),
        ("zoom-scribe-it", "it", "it-IT"),
        ("zoom-scribe-pt", "pt_PT", "pt-PT"),
        ("zoom-scribe-ja", "ja", "ja-JP"),
        ("zoom-scribe-ar", "ar-ae", "ar-AE"),
        (MULTILINGUAL, "ko", "ko-KR"),
        ("zoom-scribe-de", "de", "de-DE"),
        ("zoom-scribe-es", "es", "es-ES"),
        (MULTILINGUAL, "auto", None),
        (MULTILINGUAL, "en", "en-US"),
    ],
)
def test_agent_configuration(model, language, locale):
    config = Transcriber(provider="zoom_scribe", model=model, language=language)
    provider = SUPPORTED_TRANSCRIBER_PROVIDERS[config.provider]
    session = provider("default", model=config.model, language=config.language).session_update()
    assert session["config"]["model"] == model
    assert session["config"].get("language") == locale
    if model != MULTILINGUAL:
        assert "language_detection" not in session["config"]
    elif language == "ko":
        assert session["config"]["language_detection"] == {"mode": "continuous", "candidate_languages": ["ko-KR"]}
    else:
        assert session["config"]["language_detection"] == {"mode": "continuous"}


def test_multilingual_defaults_to_continuous_detection_without_a_language():
    config = ZoomScribeTranscriber("default").session_update()["config"]
    assert config["model"] == MULTILINGUAL
    assert "language" not in config
    assert config["language_detection"] == {"mode": "continuous"}


@pytest.mark.parametrize(("model", "language"), [("whisper", "en"), (MULTILINGUAL, "hi"), ("zoom-scribe-en-pro", "zh")])
def test_models_and_languages_outside_the_selected_scope_are_rejected(model, language):
    with pytest.raises(ValueError, match="Unsupported"):
        ZoomScribeTranscriber("default", model=model, language=language)


@pytest.mark.parametrize(("provider", "audio"), [("default", bytes(3200)), ("twilio", b"\xff" * 800)])
async def test_scribe_streams_binary_pcm_and_delivers_final_results_before_close(monkeypatch, provider, audio):
    received = []

    async def serve(ws):
        assert ws.subprotocol == "live-asr"
        assert ws.request.headers["Authorization"] == "Bearer test-key"
        config = json.loads(await ws.recv())
        assert config["audio"] == {"format": "pcm16"}
        assert config["config"]["model"] == "zoom-scribe-en-pro"
        await ws.send(json.dumps({"type": "session.updated", "model": "zoom-scribe-en-pro"}))
        async for frame in ws:
            if isinstance(frame, bytes):
                received.append(frame)
                continue
            assert json.loads(frame) == {"type": "session.close"}
            for event in [
                {"type": "input_audio_buffer.speech_started", "item_id": "1"},
                {"type": "transcription.delta", "item_id": "1", "delta": "a cat"},
                {"type": "transcription.delta", "item_id": "1", "delta": "a cab"},
                {"type": "transcription.completed", "item_id": "1", "transcript": "a cab", "language": "en"},
                {"type": "transcription.completed", "item_id": "2", "transcript": "please"},
                {"type": "session.closed"},
            ]:
                await ws.send(json.dumps(event))

    inq, outq = asyncio.Queue(), asyncio.Queue()
    async with websockets.serve(serve, "127.0.0.1", 0, subprotocols=["live-asr"]) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr("bolna.transcriber.zoom_scribe_transcriber.LIVE_URL", f"ws://127.0.0.1:{port}")
        t = ZoomScribeTranscriber(
            provider, model="zoom-scribe-en-pro", transcriber_key="test-key", input_queue=inq, output_queue=outq
        )
        await inq.put({"data": audio, "meta_info": {"io": provider}})
        await inq.put({"meta_info": {"eos": True}})
        await asyncio.wait_for(t.transcribe(), timeout=5)
    assert b"".join(received) == bytes(3200)
    packets = [outq.get_nowait() for _ in range(outq.qsize())]
    assert packets[0]["data"] == "speech_started"
    assert [p["data"]["content"] for p in packets[1:-1]] == ["a cat", "a cab", "a cab", "please"]
    assert [p["data"]["type"] for p in packets[1:-1]] == ["interim_transcript_received"] * 2 + ["transcript"] * 2
    assert packets[-3]["meta_info"]["transcriber_detected_language"] == "en"
    assert "transcriber_detected_language" not in packets[-2]["meta_info"]
    assert packets[-1]["data"] == "transcriber_connection_closed"
    assert packets[-1]["meta_info"]["transcriber_duration"] == 0.1
    assert "connection_error" not in packets[-1]["meta_info"]


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        ({"type": "error", "error": {"code": "MODEL_NOT_ALLOWED", "message": "premium access"}}, "MODEL_NOT_ALLOWED"),
        ({"type": "session.updated", "model": "zoom-scribe-en"}, "expected 'zoom-scribe-en-pro'"),
        ({"type": "session.updated"}, "expected 'zoom-scribe-en-pro'"),
    ],
)
async def test_pro_errors_are_surfaced_without_falling_back(monkeypatch, reply, message):
    async def serve(ws):
        await ws.recv()
        await ws.send(json.dumps(reply))
        await ws.wait_closed()

    async with websockets.serve(serve, "127.0.0.1", 0, subprotocols=["live-asr"]) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr("bolna.transcriber.zoom_scribe_transcriber.LIVE_URL", f"ws://127.0.0.1:{port}")
        t = ZoomScribeTranscriber("default", model="zoom-scribe-en-pro", transcriber_key="test-key")
        with pytest.raises(ConnectionError, match=message):
            await t.connect()
