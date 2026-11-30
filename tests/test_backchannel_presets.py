"""Voice calls only schedule backchannel audio when a usable preset exists."""

import asyncio
import wave
from unittest.mock import AsyncMock, MagicMock

import pytest

from bolna.agent_manager.task_manager import TaskManager
from bolna.synthesizer.elevenlabs_synthesizer import ElevenlabsSynthesizer


def _call_with_presets(monkeypatch, root, **kwargs):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    monkeypatch.setattr(ElevenlabsSynthesizer, "monitor_connection", AsyncMock())
    task = {
        "task_type": "conversation",
        "toolchain": {"execution": "sequential", "pipelines": [["transcriber", "llm", "synthesizer"]]},
        "tools_config": {
            "llm_agent": {
                "agent_type": "simple_llm_agent",
                "agent_flow_type": "streaming",
                "llm_config": {"model": "gpt-4.1-mini", "provider": "openai", "max_tokens": 150, "temperature": 1},
            },
            "synthesizer": {
                "provider": "elevenlabs",
                "provider_config": {"voice": "Nila", "voice_id": "test", "model": "eleven_turbo_v2_5"},
                "stream": True,
                "buffer_size": 100,
            },
            "transcriber": {"provider": "deepgram", "model": "nova-3", "language": "en", "stream": True},
            "input": {"provider": "default"},
            "output": {"provider": "default"},
        },
        "task_config": {"backchanneling": True},
    }
    return TaskManager("agent", 0, task, MagicMock(), backchanneling_audio_location=root, **kwargs)


async def test_backchannel_is_disabled_when_voice_preset_directory_is_empty(monkeypatch, tmp_path):
    (tmp_path / "nila").mkdir()

    manager = _call_with_presets(monkeypatch, tmp_path)

    assert not manager.should_backchannel


async def test_turn_based_streaming_does_not_enable_backchannel_playback(monkeypatch, tmp_path):
    voice_dir = tmp_path / "nila"
    voice_dir.mkdir()
    (voice_dir / "ack.wav").touch()

    manager = _call_with_presets(monkeypatch, tmp_path, turn_based_conversation=True, enforce_streaming=True)

    assert not manager.should_backchannel


async def test_backchannel_discovery_ignores_non_audio_files_and_directories(monkeypatch, tmp_path):
    voice_dir = tmp_path / "nila"
    voice_dir.mkdir()
    (voice_dir / ".DS_Store").write_bytes(b"metadata")
    (voice_dir / "other.WAV").mkdir()
    with wave.open(str(voice_dir / "ack.WAV"), "wb") as preset:
        preset.setparams((1, 2, 8000, 1, "NONE", "not compressed"))
        preset.writeframes(b"\x01\x02")

    manager = _call_with_presets(monkeypatch, tmp_path)

    assert manager.should_backchannel
    assert manager.filenames == ["ack.WAV"]

    manager.tools["transcriber"].meta_info = {"request_id": "speaking-user"}
    manager.interruption_manager.is_user_speaking = lambda: True
    manager.interruption_manager.get_user_speaking_duration = lambda: 6
    output = AsyncMock(side_effect=asyncio.CancelledError)
    manager.tools["output"].handle = output
    with pytest.raises(asyncio.CancelledError):
        await manager._TaskManager__check_for_backchanneling()
    assert output.await_args.args[0]["data"] == b"\x01\x02"
