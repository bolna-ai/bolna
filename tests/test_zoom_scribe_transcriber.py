import asyncio
import json
from uuid import UUID

import pytest
import websockets

from bolna import __version__
from bolna.models import Transcriber
from bolna.providers import SUPPORTED_TRANSCRIBER_PROVIDERS
from bolna.transcriber.transcriber_pool import TranscriberPool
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
        ("zoom-scribe-ko", "ko", "ko-KR"),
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
    session = provider("default", **config.model_dump()).session_update()
    assert session["turn_detection"] == {"silence_duration_ms": 350}
    assert session["config"]["interim_results"] is True
    assert session["config"]["model"] == model
    assert session["config"].get("language") == locale
    if model != MULTILINGUAL:
        assert "language_detection" not in session["config"]
    else:
        assert session["config"]["language_detection"] == {"mode": "continuous"}


@pytest.mark.parametrize("language", [None, "", "auto", "multi", "multilingual", "unknown", " MULTI "])
def test_multilingual_defaults_to_continuous_detection_without_a_language(language):
    config = ZoomScribeTranscriber("default", language=language).session_update()["config"]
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
        assert ws.request.headers["User-Agent"] == f"bolna/{__version__}"
        tracking_id = ws.request.headers["x-zm-trackingid"]
        assert tracking_id.startswith("zoom_ai_community_bolna_")
        assert UUID(tracking_id.removeprefix("zoom_ai_community_bolna_")).version == 4
        config = json.loads(await ws.recv())
        assert config["turn_detection"] == {"silence_duration_ms": 350}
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
    assert len(t.caller_frame_levels) == 1
    assert t.caller_frame_levels[0][1] < -80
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


@pytest.mark.parametrize(
    "endpointing, expected", [(None, 350), (0, 200), (150, 200), (500, 500), (900, 900), (3000, 2000)]
)
def test_zoom_endpointing_and_watchdog(endpointing, expected):
    agent = Transcriber(provider="zoom_scribe", model=MULTILINGUAL, endpointing=endpointing)
    t = ZoomScribeTranscriber("default", **agent.model_dump())
    assert t.session_update()["turn_detection"] == {"silence_duration_ms": expected}
    assert t.stuck_turn_s == pytest.approx(t.STUCK_TURN_S + max(0, expected - 350) / 1000)
    assert Transcriber(provider="bolna").endpointing == 500


@pytest.mark.parametrize(
    "language,hints,candidates",
    [
        ("auto", ["en", "fr", "en-GB", ""], ["en-US", "fr-FR"]),
        ("de", ["en"], ["en-US", "de-DE"]),
        ("pt-PT", ["pt_PT", "ar-ae"], ["pt-PT", "ar-AE"]),
    ],
)
def test_language_hints_include_preferred_locale(language, hints, candidates):
    t = ZoomScribeTranscriber("default", language=language, language_hints=hints)
    config = t.session_update()["config"]
    assert config["language_detection"] == {"mode": "continuous", "candidate_languages": candidates}
    assert "language" not in config or config["language"] in candidates


def test_language_hints_stay_within_core_ten():
    with pytest.raises(ValueError, match="Unsupported"):
        ZoomScribeTranscriber("default", language_hints=["en", "hi"])


def test_keywords_and_run_id():
    t = ZoomScribeTranscriber("default", keywords=" Bolna:2, , 3:30 pm, 北京 ", context="private", run_id="call-123")
    update = t.session_update()
    assert update["config"]["vocabulary"] == {"phrases": ["Bolna", "3:30 pm", "北京"]}
    assert "private" not in json.dumps(update)
    assert update["reference_id"] == "call-123"
    empty = ZoomScribeTranscriber("default", keywords=" , ").session_update()
    assert "vocabulary" not in empty["config"]
    assert "reference_id" not in empty


def test_keyword_limit(caplog):
    terms = [f"term{i}" for i in range(101)]
    t = ZoomScribeTranscriber("default", keywords=",".join(terms))
    assert t.session_update()["config"]["vocabulary"]["phrases"] == terms[:100]
    assert "100 keywords" in caplog.text
    assert "term100" not in caplog.text


def test_language_is_scoped_to_one_final_and_empty_speech_is_attributed_to_zoom():
    t = ZoomScribeTranscriber("default")
    (final,) = t.handle_event(
        {"type": "transcription.completed", "item_id": "1", "language": "es", "transcript": "hola"}
    )
    assert final["meta_info"]["transcriber_detected_language"] == "es"
    (partial,) = t.handle_event({"type": "transcription.delta", "item_id": "2", "delta": "hello"})
    assert "transcriber_detected_language" not in partial["meta_info"]
    t.handle_event({"type": "transcription.completed", "item_id": "3", "transcript": ""})
    assert t.speech_without_transcript_events[-1]["provider"] == "zoom_scribe"


async def test_unexpected_close_reports_error_and_reconnect_changes_tracking_id(monkeypatch, caplog):
    ids = []

    async def serve(ws):
        ids.append(ws.request.headers["x-zm-trackingid"])
        await ws.recv()
        await ws.send(json.dumps({"type": "session.updated", "model": MULTILINGUAL}))
        if len(ids) == 1:
            await ws.send(json.dumps({"type": "session.closed", "reason": "idle"}))
        else:
            assert await ws.recv() == bytes(3200)
            assert json.loads(await ws.recv()) == {"type": "session.close"}
            await ws.send(json.dumps({"type": "transcription.completed", "item_id": "1", "transcript": "again"}))
            await ws.send(json.dumps({"type": "session.closed"}))
        await ws.wait_closed()

    async with websockets.serve(serve, "127.0.0.1", 0, subprotocols=["live-asr"]) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr("bolna.transcriber.zoom_scribe_transcriber.LIVE_URL", f"ws://127.0.0.1:{port}")
        output = asyncio.Queue()
        t = ZoomScribeTranscriber(
            "default", input_queue=asyncio.Queue(), output_queue=output, transcriber_key="test-key"
        )
        await asyncio.wait_for(t.transcribe(), timeout=5)
        packet = output.get_nowait()
        assert packet["data"] == "transcriber_connection_closed"
        error = packet["meta_info"]["connection_error"]
        assert "idle" in error and ids[0] in caplog.text

        pool = TranscriberPool(
            transcribers={"en": t},
            shared_input_queue=asyncio.Queue(),
            output_queue=asyncio.Queue(),
            active_label="en",
            multilingual_config={},
        )
        await t.input_queue.put({"data": bytes(3200)})
        await t.input_queue.put({"meta_info": {"eos": True}})
        assert await pool.recover_active(error, t)
        await asyncio.wait_for(t.transcription_task, timeout=5)
        assert output.get_nowait()["data"]["content"] == "again"
        assert "connection_error" not in output.get_nowait()["meta_info"]
        assert t.session_closed.is_set()
    assert ids[0] != ids[1]
