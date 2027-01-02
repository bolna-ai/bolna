"""An Azure turn always ends with a packet marked final, whatever audio came back and whenever Azure reports it done."""

import asyncio
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from bolna.synthesizer.azure_synthesizer import AzureSynthesizer

AZURE_SDK = "bolna.synthesizer.azure_synthesizer.speechsdk.SpeechSynthesizer"
AUDIO = b"\x01\x02"
EOS = b"\x00"


def fake_azure(done_delay_s=0.0, silent=(), requested=None):
    """An SDK synthesizer that sends two chunks from its own thread, then reports completion after done_delay_s."""

    class FakeAzure:
        def __init__(self, **kwargs):
            self.synthesizing = SimpleNamespace(connect=lambda cb: setattr(self, "on_audio", cb))
            self.synthesis_completed = SimpleNamespace(connect=lambda cb: setattr(self, "on_done", cb))
            self.synthesis_canceled = SimpleNamespace(connect=lambda cb: None)

        def speak_text_async(self, text):
            if requested is not None:
                requested.append(text)

            def play():
                if text not in silent:
                    for _ in range(2):
                        self.on_audio(SimpleNamespace(result=SimpleNamespace(audio_data=AUDIO)))
                time.sleep(done_delay_s)
                self.on_done(None)

            threading.Thread(target=play).start()

    return FakeAzure


async def play(sdk, *pieces):
    """The packets for (text, is_last, sequence_id) pieces, read until the synthesizer goes quiet."""
    synth = AzureSynthesizer(voice="Jenny", language="en-US", synthesizer_key="k", region="eastus")
    synth.task_manager_instance = SimpleNamespace(
        is_sequence_id_in_current_ids=lambda sequence_id: True, conversation_start_init_ts=0
    )
    for text, is_last, sequence_id in pieces:
        await synth.push({"data": text, "meta_info": {"sequence_id": sequence_id, "end_of_llm_stream": is_last}})
    packets = []
    with patch(AZURE_SDK, sdk):
        stream = synth.generate()
        while True:
            try:
                packets.append(await asyncio.wait_for(stream.__anext__(), timeout=0.4))
            except asyncio.TimeoutError:
                return packets


def finals(packets):
    return [p for p in packets if p["meta_info"].get("end_of_synthesizer_stream")]


def heard(packets):
    return "".join(p["meta_info"]["text_synthesized"] for p in packets)


@pytest.mark.parametrize("done_delay_s", [0.0, 0.05])
async def test_a_turn_ends_once_and_keeps_its_text_however_late_azure_reports_done(done_delay_s):
    packets = await play(fake_azure(done_delay_s), ("Confirm for 8 pm?", True, 1))

    assert [p["data"] for p in packets] == [AUDIO, AUDIO, EOS]
    assert finals(packets) == [packets[-1]]
    assert heard(packets) == "Confirm for 8 pm? "


@pytest.mark.parametrize("done_delay_s", [0.0, 0.05])
async def test_a_bare_end_marker_ends_the_turn_without_a_request(done_delay_s):
    requested = []
    packets = await play(fake_azure(done_delay_s, requested=requested), ("Sure.", False, 1), ("", True, 1))

    assert requested == ["Sure."]
    assert finals(packets) == [packets[-1]]
    assert packets[-1]["data"] == EOS
    assert packets[-1]["meta_info"]["end_of_llm_stream"] is True
    assert heard(packets) == "Sure. "


async def test_a_turn_with_no_audio_still_ends_and_claims_nothing_was_heard():
    packets = await play(fake_azure(silent={"Hello."}), ("Hello.", True, 1))

    assert [p["data"] for p in packets] == [EOS]
    assert len(finals(packets)) == 1
    assert heard(packets) == ""


async def test_a_turn_ends_when_the_request_cannot_be_made():
    def refuse(**kwargs):
        raise RuntimeError("bad region")

    packets = await play(refuse, ("Hello.", True, 1))

    assert len(finals(packets)) == 1
    assert heard(packets) == ""


@pytest.mark.parametrize("done_delay_s", [0.0, 0.05])
async def test_a_reply_in_several_pieces_reports_each_piece_once_in_order(done_delay_s):
    packets = await play(fake_azure(done_delay_s), ("One.", False, 1), ("Two.", False, 1), ("Three.", True, 1))

    assert finals(packets) == [packets[-1]]
    assert heard(packets) == "One. Two. Three. "


async def test_text_left_from_a_cut_off_turn_does_not_reach_the_next():
    packets = await play(fake_azure(0.05), ("Old reply.", False, 1), ("New reply.", True, 2))

    assert heard([p for p in packets if p["meta_info"]["sequence_id"] == 2]) == "New reply. "
