"""OpenAI streams a transcript as word fragments; each interim carries the utterance so far, as other transcribers'
interims do, so the interruption gate judges what the caller said rather than its last word."""

import asyncio
import json

from bolna.transcriber.openai_transcriber import OpenAITranscriber


class ReplaySocket:
    def __init__(self, events):
        self.events = [json.dumps(event) for event in events]

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.events:
            raise StopAsyncIteration
        return self.events.pop(0)


def delta(item_id, text):
    return {"type": "conversation.item.input_audio_transcription.delta", "item_id": item_id, "delta": text}


def interims(events):
    transcriber = OpenAITranscriber("twilio", output_queue=asyncio.Queue())
    transcriber.meta_info = {}

    async def receive():
        return [packet async for packet in transcriber.receiver(ReplaySocket(events))]

    packets = asyncio.run(receive())
    return [p["data"]["content"] for p in packets if p["data"].get("type") == "interim_transcript_received"]


def test_each_interim_carries_the_utterance_so_far():
    assert interims([delta("a", "Okay"), delta("a", ","), delta("a", " bye")]) == ["Okay", "Okay,", "Okay, bye"]


def test_a_new_item_starts_its_own_utterance():
    events = [
        delta("a", " That's"),
        delta("a", " all"),
        {"type": "conversation.item.input_audio_transcription.completed", "item_id": "a", "transcript": "That's all"},
        delta("b", " Bye"),
    ]

    assert interims(events) == ["That's", "That's all", "Bye"]
