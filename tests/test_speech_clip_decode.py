"""A speech clip decodes off the event loop."""

import asyncio
import threading

from bolna.synthesizer.base_synthesizer import BaseSynthesizer


class _AlwaysCurrent:
    def is_sequence_id_in_current_ids(self, sequence_id):
        return True


class _HeldDecode(BaseSynthesizer):
    """Its decode returns once the event loop has run a callback, so it can only finish off the loop."""

    def __init__(self):
        super().__init__(task_manager_instance=_AlwaysCurrent(), stream=False)
        self.loop_ran = threading.Event()

    async def _generate_http(self, text):
        return b"clip"

    def _process_http_audio(self, audio):
        return b"decoded" if self.loop_ran.wait(timeout=2) else b"the loop was blocked"


async def test_the_event_loop_runs_while_a_clip_decodes():
    synth = _HeldDecode()
    await synth.push({"data": "hello", "meta_info": {"sequence_id": 1, "end_of_llm_stream": True}})
    asyncio.get_running_loop().call_soon(synth.loop_ran.set)

    packet = await synth._generate_http_loop().__anext__()

    assert packet["data"] == b"decoded"
