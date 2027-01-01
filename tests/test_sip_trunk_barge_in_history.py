"""A barge-in on a sip-trunk call must leave only the words the caller heard in the history.

sync_history finds the interrupted reply through the turn_id and response_uid on its audio marks. The sip-trunk
marks carried neither, so the reply was kept whole and the LLM went on as if the caller had heard all of it.
"""

import asyncio

import pytest

from bolna.agent_manager.interruption_manager import InterruptionManager
from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.conversation_history import ConversationHistory
from bolna.helpers.mark_event_meta_data import MarkEventMetaData
from bolna.helpers.observable_variable import ObservableVariable
from bolna.input_handlers.telephony_providers.sip_trunk import SipTrunkInputHandler
from bolna.output_handlers.telephony_providers import sip_trunk
from bolna.output_handlers.telephony_providers.sip_trunk import SipTrunkOutputHandler

HEARD = "Your order has shipped. "
UNHEARD = "It costs two thousand rupees, payable on delivery."
EARLIER_REPLY = "Hello, how can I help?"
ONE_SECOND = b"\xff" * 8000


class _AsteriskSocket:
    def __init__(self):
        self.texts = []

    async def send_text(self, text):
        self.texts.append(text)

    async def send_bytes(self, data):
        pass

    def mark_ids(self):
        return [text.split(" ", 1)[1] for text in self.texts if text.startswith("MARK_MEDIA ")]


class _Call:
    """A sip-trunk call's real handlers, marks and history, with only the Asterisk socket faked."""

    def __init__(self):
        self.socket = _AsteriskSocket()
        self.marks = MarkEventMetaData()
        self.input = SipTrunkInputHandler(
            queues={"transcriber": asyncio.Queue(), "dtmf": asyncio.Queue()},
            websocket=self.socket,
            input_types={"audio": 0},
            mark_event_meta_data=self.marks,
            is_welcome_message_played=True,
            observable_variables={"final_chunk_played_observable": ObservableVariable(False)},
        )
        self.output = SipTrunkOutputHandler(
            websocket=self.socket, mark_event_meta_data=self.marks, input_handler=self.input
        )

        tm = TaskManager.__new__(TaskManager)
        tm.interruption_manager = InterruptionManager()
        tm.conversation_history = ConversationHistory()
        tm.conversation_history.append_user("hi")
        tm.conversation_history.append_assistant(EARLIER_REPLY, turn_id=1, response_uid="r1")
        tm.conversation_history.append_user("where is my order")
        tm.tools = {"input": self.input, "output": self.output}
        tm.mark_event_meta_data = self.marks
        tm._turn_msg_map = {}
        tm._pending_assistant_history = {}
        tm._last_spoken_assistant = None
        self.tm = tm

    async def say(self, text, *, final=False):
        await self.output.handle(
            {
                "data": ONE_SECOND,
                "meta_info": {
                    "format": "ulaw",
                    "sequence_id": 2,
                    "turn_id": 2,
                    "response_uid": "r2",
                    "response_group_uid": "g2",
                    "text_synthesized": text,
                    "end_of_llm_stream": final,
                    "end_of_synthesizer_stream": final,
                },
            }
        )

    async def play(self, mark_id):
        """Asterisk reports that the audio ahead of this mark has been played."""
        await self.input._handle_control_message(f"MEDIA_MARK_PROCESSED {mark_id}")

    async def barge_in(self, seconds_into_playback=0.0):
        await self.output.handle_interruption()
        cleared = self.marks.fetch_cleared_mark_event_data()
        sent = [mark["sent_ts"] for mark in cleared.values()]
        acked = self.marks.get_last_ack_ts_for_turn(2)
        started = acked if acked is not None else min(sent, default=0)
        await self.tm.sync_history(cleared.items(), started + seconds_into_playback, extend_with_playback_estimate=True)

    def commit_reply(self):
        self.tm.conversation_history.append_assistant(HEARD + UNHEARD, turn_id=2, response_uid="r2")

    def assistant_messages(self):
        return [m["content"] for m in self.tm.conversation_history.messages if m["role"] == "assistant"]


@pytest.fixture(autouse=True)
def _no_send_pacing(monkeypatch):
    monkeypatch.setattr(sip_trunk, "MAX_SEND_RATE_FACTOR", 0)


async def test_barge_in_keeps_only_the_sentence_asterisk_reported_played():
    call = _Call()
    call.commit_reply()
    await call.say(HEARD)
    await call.say(UNHEARD, final=True)
    await call.play(call.socket.mark_ids()[0])

    await call.barge_in()

    assert call.assistant_messages() == [EARLIER_REPLY, HEARD.strip()]


async def test_barge_in_before_the_first_mark_comes_back_keeps_the_part_played_so_far():
    call = _Call()
    call.commit_reply()
    await call.say(HEARD + UNHEARD, final=True)

    await call.barge_in(seconds_into_playback=0.5)

    earlier, interrupted = call.assistant_messages()
    assert earlier == EARLIER_REPLY
    assert interrupted
    assert interrupted != HEARD + UNHEARD
    assert (HEARD + UNHEARD).startswith(interrupted)


async def test_barge_in_while_the_first_chunk_is_still_being_sent_records_what_was_played(monkeypatch):
    # Sends are paced, so the reply is still staged, not yet in the history, while its first chunk goes out.
    monkeypatch.setattr(sip_trunk, "MAX_SEND_RATE_FACTOR", 1.5)
    call = _Call()
    call.tm._pending_assistant_history[2] = {"content": HEARD + UNHEARD, "turn_id": 2, "response_uid": "r2"}
    sending = asyncio.create_task(call.say(HEARD + UNHEARD))
    await asyncio.sleep(0.01)
    assert not sending.done()

    await call.barge_in(seconds_into_playback=0.5)
    await sending

    earlier, *interrupted = call.assistant_messages()
    assert earlier == EARLIER_REPLY
    assert len(interrupted) == 1
    assert (HEARD + UNHEARD).startswith(interrupted[0])


async def test_a_reply_played_to_the_end_is_kept_whole():
    call = _Call()
    call.commit_reply()
    await call.say(HEARD)
    await call.say(UNHEARD, final=True)
    for mark_id in call.socket.mark_ids():
        await call.play(mark_id)

    await call.barge_in()

    assert call.assistant_messages() == [EARLIER_REPLY, HEARD + UNHEARD]
