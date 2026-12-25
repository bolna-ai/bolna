"""Every TTS provider leaves one latency row per turn, in the streaming providers' shape, and a first-audio time
that was never measured is written as None, not 0."""

import asyncio
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import websockets

from bolna.synthesizer.azure_synthesizer import AzureSynthesizer
from bolna.synthesizer.deepgram_synthesizer import DeepgramSynthesizer
from bolna.synthesizer.gemini_synthesizer import GeminiSynthesizer
from bolna.synthesizer.openai_synthesizer import OPENAISynthesizer
from bolna.synthesizer.pixa_synthesizer import PixaSynthesizer
from bolna.synthesizer.polly_synthesizer import PollySynthesizer
from bolna.synthesizer.stream_synthesizer import StreamSynthesizer

EOS = b"\x00"
AUDIO = b"\x01\x02"
TEXT = "Your order has shipped."
META = {"sequence_id": 1, "turn_id": "t1", "tts_start_ms": 1000.0, "end_of_llm_stream": True}
AZURE_SDK = "bolna.synthesizer.azure_synthesizer.speechsdk.SpeechSynthesizer"


class CurrentSequences:
    conversation_start_init_ts = 0

    def is_sequence_id_in_current_ids(self, sequence_id):
        return True


class ScriptedStreamSynth(StreamSynthesizer):
    """Streams scripted frames; `stamps_send` says whether the sender starts the first-audio clock."""

    def __init__(self, frames, stamps_send):
        super().__init__(provider_name="scripted", task_manager_instance=CurrentSequences())
        self.frames, self.stamps_send = frames, stamps_send

    async def sender(self, text, sequence_id, end_of_llm_stream=False):
        if self.stamps_send and self.ws_send_time is None:
            self.ws_send_time = time.perf_counter()
        if end_of_llm_stream:
            self.last_text_sent = True

    async def receiver(self):
        for frame in self.frames:
            yield frame


async def streamed_row(frames, stamps_send=True):
    synth = ScriptedStreamSynth(frames, stamps_send)
    await synth.push({"data": TEXT, "meta_info": dict(META)})
    await synth.sender_task
    [packet async for packet in synth.generate()]
    (row,) = synth.turn_latencies
    return row


@pytest.mark.asyncio
async def test_a_streamed_turn_whose_first_audio_was_not_timed_records_none():
    row = await streamed_row([AUDIO, EOS], stamps_send=False)

    assert "total_stream_duration_ms" in row, "the turn completed"
    assert row["first_result_latency_ms"] is None


@pytest.mark.asyncio
async def test_a_streamed_turn_that_got_only_its_end_of_stream_records_no_first_audio():
    row = await streamed_row([EOS])

    assert "total_stream_duration_ms" in row, "the turn completed"
    assert row["first_result_latency_ms"] is None


class OpenPixaSocket:
    state = websockets.protocol.State.OPEN

    def __init__(self):
        self.sent = []

    async def send(self, data):
        self.sent.append(json.loads(data))


def pixa():
    synth = PixaSynthesizer(voice_id="v", voice="v", synthesizer_key="k", task_manager_instance=CurrentSequences())
    synth.websocket_holder["websocket"] = OpenPixaSocket()
    return synth


async def pixa_push(synth, text, end):
    await synth.push({"data": text, "meta_info": {**META, "end_of_llm_stream": end}})
    await synth.sender_task


async def play_pixa(synth, frames):
    async def receiver():
        for frame in frames:
            yield frame

    synth.receiver = receiver
    return [packet async for packet in synth.generate()]


@pytest.mark.asyncio
async def test_a_pixa_turn_whose_first_audio_was_not_timed_records_none():
    synth = pixa()
    synth.current_turn_start_time = time.perf_counter()
    synth.current_sequence_id = 1

    await play_pixa(synth, [EOS])

    (row,) = synth.turn_latencies
    assert row["first_result_latency_ms"] is None


PUSH_GAP_S = 0.1


@pytest.mark.asyncio
async def test_pixa_times_first_audio_from_the_turns_first_send_not_its_latest_push():
    synth = pixa()
    await pixa_push(synth, "Your order", end=False)
    first_send = synth.ws_send_time
    await asyncio.sleep(PUSH_GAP_S)
    await pixa_push(synth, "has shipped.", end=True)

    assert synth.ws_send_time == first_send
    await play_pixa(synth, [AUDIO, EOS])

    (row,) = synth.turn_latencies
    assert row["first_result_latency_ms"] >= PUSH_GAP_S * 1000 * 0.9


@pytest.mark.asyncio
async def test_an_interrupted_pixa_turn_does_not_hand_its_clock_to_the_next_turn():
    synth = pixa()
    await pixa_push(synth, "Your order", end=False)
    await synth.handle_interruption()

    assert synth.ws_send_time is None


def polly():
    return PollySynthesizer(voice="Joanna", language="en-US", caching=False, task_manager_instance=CurrentSequences())


def gemini():
    return GeminiSynthesizer(project="p", caching=False, task_manager_instance=CurrentSequences())


def deepgram_http_mode():
    synth = DeepgramSynthesizer(voice_id="asteria", voice="Asteria", stream=False, caching=False, synthesizer_key="k")
    synth.task_manager_instance = CurrentSequences()
    return synth


def openai():
    return OPENAISynthesizer(voice="alloy", synthesizer_key="k", task_manager_instance=CurrentSequences())


ONE_SHOT_SYNTHS = [polly, gemini, deepgram_http_mode, openai]


@pytest.mark.asyncio
@pytest.mark.parametrize("make_synth", ONE_SHOT_SYNTHS)
async def test_a_one_shot_render_writes_the_streaming_row(make_synth):
    synth = make_synth()
    synth._generate_http = AsyncMock(return_value=AUDIO)
    synth._process_http_audio = lambda audio: audio

    await synth.push({"data": TEXT, "meta_info": dict(META)})
    await synth.generate().__anext__()

    (row,) = synth.turn_latencies
    assert row.keys() == (await streamed_row([AUDIO, EOS])).keys()
    assert (row["sequence_id"], row["turn_id"], row["tts_start_ms"], row["characters"]) == (1, "t1", 1000.0, len(TEXT))
    assert 0 <= row["first_result_latency_ms"] <= row["total_stream_duration_ms"]


@pytest.mark.asyncio
@pytest.mark.parametrize("make_synth", ONE_SHOT_SYNTHS)
async def test_a_failed_one_shot_render_records_no_first_audio(make_synth):
    synth = make_synth()
    synth._generate_http = AsyncMock(return_value=None)
    synth._process_http_audio = lambda audio: audio

    await synth.push({"data": TEXT, "meta_info": dict(META)})
    packet = await synth.generate().__anext__()

    assert packet["data"] == EOS
    (row,) = synth.turn_latencies
    assert row["characters"] == len(TEXT)
    assert row["first_result_latency_ms"] is None


class FakeAzureSpeech:
    """Calls back from its own thread as the SDK does: two audio chunks GAP_S apart, then completion.
    A text in `silent` completes after GAP_S with no audio, as a cancelled synthesis does."""

    GAP_S = 0.1
    silent = frozenset()

    def __init__(self, **kwargs):
        self.synthesizing = SimpleNamespace(connect=lambda cb: setattr(self, "on_audio", cb))
        self.synthesis_completed = SimpleNamespace(connect=lambda cb: setattr(self, "on_done", cb))
        self.synthesis_canceled = SimpleNamespace(connect=lambda cb: None)

    def speak_text_async(self, text):
        def play():
            if text not in self.silent:
                self.on_audio(SimpleNamespace(result=SimpleNamespace(audio_data=AUDIO)))
            time.sleep(self.GAP_S)
            if text not in self.silent:
                self.on_audio(SimpleNamespace(result=SimpleNamespace(audio_data=AUDIO)))
            self.on_done(None)

        threading.Thread(target=play).start()


def azure():
    synth = AzureSynthesizer(voice="Jenny", language="en-US", synthesizer_key="k", region="eastus")
    synth.task_manager_instance = CurrentSequences()
    return synth


async def play_azure(synth, audio_packets, silent=frozenset()):
    with patch(AZURE_SDK, FakeAzureSpeech), patch.object(FakeAzureSpeech, "silent", silent):
        packets = synth.generate()
        for _ in range(audio_packets):
            assert (await packets.__anext__())["data"] == AUDIO
        assert (await packets.__anext__())["data"] == EOS
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(packets.__anext__(), timeout=0.5)


@pytest.mark.asyncio
async def test_an_azure_turn_writes_the_streaming_row_with_its_first_chunk_as_first_audio():
    synth = azure()
    await synth.push({"data": TEXT, "meta_info": dict(META)})

    await play_azure(synth, audio_packets=2)

    (row,) = synth.turn_latencies
    assert row.keys() == (await streamed_row([AUDIO, EOS])).keys()
    assert (row["sequence_id"], row["turn_id"], row["tts_start_ms"], row["characters"]) == (1, "t1", 1000.0, len(TEXT))
    assert row["first_result_latency_ms"] < FakeAzureSpeech.GAP_S * 1000 / 2
    assert row["total_stream_duration_ms"] >= FakeAzureSpeech.GAP_S * 1000 * 0.9


@pytest.mark.asyncio
async def test_an_azure_render_with_no_audio_records_no_first_audio():
    synth = azure()
    await synth.push({"data": TEXT, "meta_info": dict(META)})

    await play_azure(synth, audio_packets=0, silent={TEXT})

    (row,) = synth.turn_latencies
    assert row["characters"] == len(TEXT)
    assert row["first_result_latency_ms"] is None


@pytest.mark.asyncio
async def test_an_azure_turn_takes_first_audio_from_the_first_request_that_had_audio():
    synth = azure()
    await synth.push({"data": "One moment.", "meta_info": {**META, "end_of_llm_stream": False}})
    await synth.push({"data": TEXT, "meta_info": dict(META)})

    await play_azure(synth, audio_packets=2, silent={"One moment."})

    (row,) = synth.turn_latencies
    assert row["characters"] == len("One moment.") + len(TEXT)
    # From the second request's start: the silent first request's wait is not first audio.
    assert row["first_result_latency_ms"] < FakeAzureSpeech.GAP_S * 1000 / 2


@pytest.mark.asyncio
async def test_an_azure_turn_after_a_barge_in_still_records_its_first_audio():
    synth = azure()
    # A barged-in turn never reaches its end-of-stream chunk, so the flag it set is still on.
    synth.first_chunk_generated = True
    await synth.push({"data": TEXT, "meta_info": dict(META)})

    await play_azure(synth, audio_packets=2)

    (row,) = synth.turn_latencies
    assert row["first_result_latency_ms"] is not None
    assert row["first_result_latency_ms"] < FakeAzureSpeech.GAP_S * 1000 / 2
