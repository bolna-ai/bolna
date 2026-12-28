import asyncio
import json
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pytest
import websockets

from bolna import __version__
from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.conversation_history import ConversationHistory
from bolna.helpers.utils import resample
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


@pytest.mark.parametrize("endpointing", [0, 100, 900, None])
def test_agent_endpointing_is_independent_of_scribe_turn_silence(endpointing):
    agent = Transcriber(provider="zoom_scribe", endpointing=endpointing)
    assert agent.endpointing == endpointing
    assert agent.model == MULTILINGUAL
    t = ZoomScribeTranscriber("default", **agent.model_dump())
    assert t.session_update()["turn_detection"] == {"silence_duration_ms": 350}
    assert Transcriber(provider="zoom_scribe").endpointing == 500
    assert Transcriber().model == "nova-2"


def test_zoom_specific_silence_and_watchdog():
    agent = Transcriber(provider="zoom_scribe", zoom_scribe_config={"silence_duration_ms": 850})
    t = ZoomScribeTranscriber("default", **agent.model_dump())
    assert t.session_update()["turn_detection"] == {"silence_duration_ms": 850}
    assert t.stuck_turn_s == pytest.approx(t.STUCK_TURN_S + 0.5)


@pytest.mark.parametrize(
    "invalid",
    [
        {"model": "nova-2"},
        {"language": "hi"},
        {"model": "zoom-scribe-en", "language": "es"},
        {"language_hints": ["en", "hi"]},
        {"model": "zoom-scribe-en", "language_hints": ["hi"]},
        {"zoom_scribe_config": {"silence_duration_ms": 199}},
        {"zoom_scribe_config": {"silence_duration_ms": 2001}},
    ],
)
def test_bad_zoom_settings_fail_on_save_including_pool_and_fallbacks(invalid):
    zoom = {"provider": "zoom_scribe", **invalid}
    with pytest.raises(ValueError):
        Transcriber(**zoom)
    with pytest.raises(ValueError):
        Transcriber(fallbacks=[zoom])
    with pytest.raises(ValueError, match=r"multilingual.en"):
        Transcriber(multilingual={"en": zoom})
    with pytest.raises(ValueError, match=r"multilingual.en.fallbacks"):
        Transcriber(multilingual={"en": {"fallbacks": [zoom]}})


def test_pool_default_model_and_validated_silence_survive_serialization():
    zoom = {"provider": "zoom_scribe", "zoom_scribe_config": {"silence_duration_ms": "600"}, "custom": True}
    leg = Transcriber(multilingual={"en": zoom}).model_dump()["multilingual"]["en"]
    assert leg["model"] == MULTILINGUAL
    assert leg["zoom_scribe_config"]["silence_duration_ms"] == 600
    assert leg["custom"] is True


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


def test_empty_speech_is_attributed_to_zoom():
    t = ZoomScribeTranscriber("default")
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


@pytest.mark.parametrize("provider,rate", [("plivo", 8000), ("default", 16000)])
async def test_linear16_preserves_split_samples_and_drops_only_an_incomplete_tail(provider, rate):
    q = asyncio.Queue()
    t = ZoomScribeTranscriber(provider, input_queue=q)
    t.watchdog_task = MagicMock()
    t.session_closed.set()
    ws = AsyncMock()
    pcm = bytes(range(256)) * 9
    for part in (pcm[:1], pcm[1:303], pcm[303:810], pcm[810:] + b"x"):
        q.put_nowait({"data": part})
    q.put_nowait({"meta_info": {"eos": True}})
    await t.sender_stream(ws)
    frames = [call.args[0] for call in ws.send.await_args_list]
    assert json.loads(frames.pop()) == {"type": "session.close"}
    assert all(len(frame) % 2 == 0 for frame in frames)
    expected = resample(pcm, 16000, format="pcm", original_sample_rate=rate) if rate == 8000 else pcm
    assert b"".join(frames) == expected
    assert t.connection_error is None


async def test_idle_keepalive_then_audio_and_normal_hangup_without_close_ack(monkeypatch):
    received = []
    q, out = asyncio.Queue(), asyncio.Queue()

    async def serve(ws):
        await ws.recv()
        await ws.send(json.dumps({"type": "session.updated", "model": MULTILINGUAL}))
        received.append(await ws.recv())
        q.put_nowait({"data": b"\x01\x02" * 160, "meta_info": {"io": "default"}})
        q.put_nowait({"meta_info": {"eos": True}})
        async for packet in ws:
            received.append(packet)

    async with websockets.serve(serve, "127.0.0.1", 0, subprotocols=["live-asr"]) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr("bolna.transcriber.zoom_scribe_transcriber.LIVE_URL", f"ws://127.0.0.1:{port}")
        t = ZoomScribeTranscriber("default", input_queue=q, output_queue=out, transcriber_key="test-key")
        t.KEEPALIVE_S = 0.05
        t.EOS_DRAIN_S = 0.02
        await asyncio.wait_for(t.transcribe(), timeout=5)
    assert received[:2] == [bytes(3200), b"\x01\x02" * 160]
    assert len(received) == 3 and json.loads(received[-1]) == {"type": "session.close"}
    assert len(t.caller_frame_levels) == 1
    assert t.audio_cursor_s == pytest.approx(0.11)
    closed = out.get_nowait()
    assert closed["data"] == "transcriber_connection_closed"
    assert "connection_error" not in closed["meta_info"]


async def test_language_switch_before_playback_supersedes_unheard_reply(monkeypatch):
    # Two items in one caller utterance. Exercise Bolna's normal split-utterance handling.
    t = ZoomScribeTranscriber("default")
    tm = MagicMock()
    tm.tools = {"input": MagicMock(), "transcriber": t}
    tm._speech_started_before_welcome = False
    tm.answer_speech_over_welcome = False
    tm.voicemail_handler.detected = False
    tm.language_detector.collect_transcript = AsyncMock()
    tm.conversation_history = ConversationHistory()
    tm._TaskManager__cleanup_downstream_tasks = AsyncMock()
    tm.regen_settle_armed.return_value = False
    tm.regen_settle_can_fire = TaskManager.regen_settle_can_fire.__get__(tm)
    monkeypatch.setattr("bolna.agent_manager.task_manager.convert_to_request_log", MagicMock())
    t.handle_event({"type": "input_audio_buffer.speech_started", "item_id": "1"})
    for i, (language, text) in enumerate([("en", "Book a flight"), ("es", "a Madrid")], 1):
        tm._inflight_response_activity.return_value = dict(
            response_in_pipeline=i == 2,
            audio_playing=False,
            pending_marks=False,
            pending_sequences=False,
            pending_generation=False,
        )
        event = {"type": "transcription.completed", "item_id": str(i), "language": language, "transcript": text}
        (final,) = t.handle_event(event)
        assert t.handle_event(event) == []
        await TaskManager._handle_transcriber_output(tm, "llm", final["data"]["content"], final["meta_info"])
    tm.kickoff_llm_generation.assert_called_once()
    tm._TaskManager__cleanup_downstream_tasks.assert_awaited_once()
    tm.arm_regen_settle.assert_called_once()
    assert tm.arm_regen_settle.call_args.args[0] == "Book a flight a Madrid"
    assert [row["content"] for row in tm.conversation_history.messages] == ["Book a flight a Madrid"]


async def test_keepalive_flushes_resampled_speech_before_silence():
    q = asyncio.Queue()
    t = ZoomScribeTranscriber("plivo", input_queue=q)
    t.watchdog_task = MagicMock()
    t.KEEPALIVE_S = 0.02
    t.session_closed.set()
    pcm = b"\xff\x07" * 6
    q.put_nowait({"data": pcm})
    frames = []

    async def collect(frame):
        if isinstance(frame, bytes):
            frames.append(frame)
            if frame == bytes(3200):
                q.put_nowait({"meta_info": {"eos": True}})

    ws = AsyncMock()
    ws.send.side_effect = collect
    await asyncio.wait_for(t.sender_stream(ws), 2)
    assert frames == [resample(pcm, 16000, format="pcm", original_sample_rate=8000), bytes(3200)]
    assert len(t.caller_frame_levels) == 1
