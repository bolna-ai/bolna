"""Bell around a streaming transcriber: eager ends of turn on Bell's guesses, and the call unchanged when Bell is off.

Rabel's API is a local stand-in on 127.0.0.1; no network.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import websockets
from pydantic import ValidationError

from bolna.agent_manager.interruption_manager import InterruptionManager
from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.utils import create_ws_data_packet
from bolna.models import Transcriber
from bolna.providers import SUPPORTED_TRANSCRIBER_PROVIDERS
from bolna.transcriber import DeepgramTranscriber
from bolna.transcriber.bell_transcriber import _Tap

GOOD_KEY = "test-key"


class StandIn:
    """Rabel's API, as much of it as the transcriber uses: hello, ready, the words in, guesses out."""

    def __init__(self):
        self.received = []
        self.ws = None
        self.hellos = 0

    async def handler(self, ws):
        self.received.append(json.loads(await ws.recv()))
        self.hellos += 1
        await ws.send(
            json.dumps({"type": "ready", "v": 3, "agent": "test-agent", "min_chance": None, "calls_heard": 5})
        )
        self.ws = ws
        async for raw in ws:
            self.received.append(json.loads(raw))

    def process_request(self, connection, request):
        if request.headers.get("Authorization") != f"Bearer {GOOD_KEY}":
            return connection.respond(401, json.dumps({"status": 401, "error": "bad_key"}))
        return None

    def of_type(self, kind):
        return [m for m in self.received if m.get("type") == kind]

    async def guess(self, text, heard, chance=0.9):
        await self.ws.send(
            json.dumps({"type": "guess", "turn": 0, "id": 1, "text": text, "heard": heard, "chance": chance})
        )


@pytest.fixture
async def api(monkeypatch):
    stand_in = StandIn()
    async with websockets.serve(stand_in.handler, "127.0.0.1", 0, process_request=stand_in.process_request) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setenv("RABEL_API_URL", f"ws://127.0.0.1:{port}")
        yield stand_in


def make(key=GOOD_KEY, model="nova-3", **bell):
    out = asyncio.Queue()
    t = SUPPORTED_TRANSCRIBER_PROVIDERS["bell"](
        "default",
        input_queue=asyncio.Queue(),
        output_queue=out,
        model=model,
        stream=True,
        provider="bell",
        bell_config={"transcriber": "deepgram", "agent": "test-agent", **bell},
        rabel_api_key=key,
    )
    t.meta_info = {"request_id": "r1"}
    return t, out


async def until(condition, timeout=2.0):
    for _ in range(int(timeout / 0.01)):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("timed out")


async def interim(t, segment, final=False):
    """What Deepgram's receiver sends: the words since its last is_final result; final ones join final_transcript."""
    await t.transcriber_output_queue.put(
        create_ws_data_packet({"type": "interim_transcript_received", "content": segment}, t.meta_info)
    )
    if final:
        t.final_transcript += f" {segment}"


async def end_turn(t):
    text, t.final_transcript = t.final_transcript, ""
    await t.transcriber_output_queue.put(create_ws_data_packet({"type": "transcript", "content": text}, t.meta_info))


def drain(q):
    items = []
    while not q.empty():
        items.append(q.get_nowait())
    return items


def kinds(packets):
    return [p["data"]["type"] if isinstance(p["data"], dict) else p["data"] for p in packets]


async def started(t, api):
    t._bell_start()
    await until(lambda: t._bell_conv is not None)


# ---------------------------------------------------------------------- what it is


def test_bell_is_the_wrapped_transcriber_with_an_eager_end_of_turn():
    t, out = make()
    assert isinstance(t, DeepgramTranscriber)
    # task_manager reads class names (its regen-settle exclusion); Bell's keeps the wrapped one's
    assert type(t).__name__.lower().startswith("deepgram")
    assert t.eager_end_of_turn is True and t.eager_eot_threshold is None
    assert isinstance(t.transcriber_output_queue, _Tap) and t.transcriber_output_queue.queue is out


def test_the_config_names_a_transcriber_to_wrap():
    cfg = Transcriber(provider="bell", model="nova-3", stream=True, bell_config={"agent": "front-desk"})
    assert cfg.bell_config.transcriber == "deepgram" and cfg.bell_config.min_chance is None
    with pytest.raises(ValidationError):
        Transcriber(provider="bell", bell_config={"transcriber": "bell"})
    with pytest.raises(ValidationError):
        Transcriber(provider="bell", bell_config={"transcriber": "nobody"})
    with pytest.raises(ValidationError):
        Transcriber(provider="bell", bell_config={"agent": "Front Desk"})
    with pytest.raises(ValidationError):
        Transcriber(provider="bell", bell_config={"min_chance": 0.5})


@pytest.mark.parametrize(
    "key,model,agent,why",
    [
        ("", "nova-3", "test-agent", "key"),
        (GOOD_KEY, "flux-general-en", "test-agent", "eager ends of turn of its own"),
        (GOOD_KEY, "nova-3", "Not A Name", "agent"),
    ],
)
def test_off_is_the_wrapped_transcriber_alone(monkeypatch, key, model, agent, why):
    monkeypatch.delenv("RABEL_API_KEY", raising=False)
    t, out = make(key=key, model=model, agent=agent)
    alone = DeepgramTranscriber("default", input_queue=asyncio.Queue(), output_queue=asyncio.Queue(), model=model)
    assert why in t.bell_off
    assert t.transcriber_output_queue is out
    assert t.eager_end_of_turn == alone.eager_end_of_turn


# ---------------------------------------------------------------------- guesses


async def test_a_right_guess_starts_the_reply_and_the_final_keeps_it(api):
    t, out = make()
    await started(t, api)
    await interim(t, "I want to", final=True)
    await interim(t, "check my")
    await until(lambda: any(m.get("text") == "I want to check my" for m in api.of_type("heard")))
    await api.guess("i want to check my balance", "I want to check my", 0.91)
    await until(lambda: "eager_end_of_turn" in kinds(list(out._queue)))
    await interim(t, "check my balance", final=True)
    await end_turn(t)

    packets = drain(out)
    assert kinds(packets) == [
        "interim_transcript_received",
        "interim_transcript_received",
        "eager_end_of_turn",
        "interim_transcript_received",
        "transcript",
    ]
    eager = packets[2]["data"]
    assert eager == {"type": "eager_end_of_turn", "content": "I want to check my balance", "confidence": 0.91}
    assert packets[-1]["data"]["was_eager"] is True
    await until(lambda: api.of_type("end_of_turn"))
    report = api.of_type("end_of_turn")[0]
    assert report["guess"] == "kept" and report["head_start_ms"] >= 0
    assert [m["text"] for m in api.of_type("heard")] == [
        "I want to",
        "I want to check my",
        "I want to check my balance",
    ]
    assert t.bell_stats["kept"] == 1 and t.bell_stats["resumed"] == 0
    await t._bell_stop(polite=True)


async def test_words_that_leave_the_guess_withdraw_it_at_once(api):
    t, out = make()
    await started(t, api)
    await interim(t, "check my")
    await until(lambda: api.of_type("heard"))
    await api.guess("check my balance", "check my")
    await until(lambda: "eager_end_of_turn" in kinds(list(out._queue)))
    await interim(t, "check my card", final=True)
    await end_turn(t)

    packets = drain(out)
    assert kinds(packets) == [
        "interim_transcript_received",
        "eager_end_of_turn",
        "turn_resumed",
        "interim_transcript_received",
        "transcript",
    ]
    assert "was_eager" not in packets[-1]["data"]
    await until(lambda: api.of_type("end_of_turn"))
    assert api.of_type("end_of_turn")[0]["guess"] == "dropped"
    await t._bell_stop(polite=True)


async def test_a_final_that_is_not_the_guess_withdraws_it_first(api):
    t, out = make()
    await started(t, api)
    await interim(t, "check my", final=True)
    await until(lambda: api.of_type("heard"))
    await api.guess("check my balance", "check my")
    await until(lambda: "eager_end_of_turn" in kinds(list(out._queue)))
    await end_turn(t)  # the caller stopped before the guessed word

    packets = drain(out)
    assert kinds(packets)[-2:] == ["turn_resumed", "transcript"]
    assert packets[-1]["data"] == {"type": "transcript", "content": " check my"}
    await t._bell_stop(polite=True)


async def test_a_discarded_turn_withdraws_its_guess(api):
    t, out = make()
    await started(t, api)
    await interim(t, "check my")
    await until(lambda: api.of_type("heard"))
    await api.guess("check my balance", "check my")
    await until(lambda: "eager_end_of_turn" in kinds(list(out._queue)))
    await t.discard_open_turn()  # a multilingual pool switching language away mid-turn
    assert kinds(drain(out))[-1] == "turn_resumed"
    assert not t._bell_in_turn and t._bell_pending is None
    await t._bell_stop(polite=True)


async def test_a_guess_after_the_turn_or_from_other_words_is_not_used(api):
    t, out = make()
    await started(t, api)
    await interim(t, "check my", final=True)
    await until(lambda: api.of_type("heard"))
    await end_turn(t)
    await api.guess("check my balance", "check my")  # the turn is over
    await interim(t, "hello")
    await until(lambda: len(api.of_type("heard")) == 2)
    await api.guess("good morning to you", "good morning")  # words this call never sent, and not these words
    await asyncio.sleep(0.2)
    assert "eager_end_of_turn" not in kinds(drain(out))
    await t._bell_stop(polite=True)


# ---------------------------------------------------------------------- failing open


async def _the_same_packets(t, out):
    sent = [
        create_ws_data_packet({"type": "interim_transcript_received", "content": "check my"}, t.meta_info),
        create_ws_data_packet({"type": "transcript", "content": " check my balance"}, t.meta_info),
        create_ws_data_packet("transcriber_connection_closed", t.meta_info),
    ]
    for p in sent:
        await t.transcriber_output_queue.put(p)
    assert drain(out) == sent


async def test_a_refused_key_leaves_the_call_as_it_was(api):
    t, out = make(key="wrong-key")
    t._bell_start()
    await until(lambda: "refused_401" in t.bell_stats["failures"])
    await until(lambda: t._bell_tasks[1].done())  # 401 is final: no retry
    await _the_same_packets(t, out)
    assert api.hellos == 0
    await t._bell_stop(polite=True)


async def test_an_unreachable_api_leaves_the_call_as_it_was(monkeypatch):
    monkeypatch.setenv("RABEL_API_URL", "ws://127.0.0.1:9")
    t, out = make()
    t._bell_start()
    await until(lambda: "down" in t.bell_stats["failures"])
    await _the_same_packets(t, out)
    await t._bell_stop(polite=False)


async def test_stop_closes_politely_after_the_last_words(api):
    t, out = make()
    await started(t, api)
    await interim(t, "thank you", final=True)
    await end_turn(t)
    await t._bell_stop(polite=True)
    await until(lambda: api.of_type("end_of_turn"))
    assert t._bell_conv is None and not t._bell_tasks


# ---------------------------------------------------------------------- task_manager's own gate


def _task_manager(transcriber):
    tm = MagicMock()
    tm.hangup_triggered = False
    tm._end_call_in_progress = False
    tm.has_transfer = False
    tm.stream = True
    tm.history = []
    tm.response_in_pipeline = False
    tm.function_call_in_flight = False
    tm.output_task = MagicMock()
    tm.eager_llm_task = None
    tm.transcriber_output_queue = asyncio.Queue()
    tm.process_transcriber_request = AsyncMock(return_value=0)
    tm._set_call_details = MagicMock()
    tm._get_next_step = MagicMock(return_value="llm")
    tm.tools = {"input": MagicMock(), "transcriber": transcriber}
    tm.tools["input"].welcome_message_played = MagicMock(return_value=True)
    tm.tools["input"].is_audio_being_played_to_user = MagicMock(return_value=False)
    tm.interruption_manager = InterruptionManager(number_of_words_for_interruption=2)
    tm.regen_settle_armed = MagicMock(return_value=False)
    tm._run_llm_task = AsyncMock()
    tm._TaskManager__get_updated_meta_info = MagicMock(side_effect=lambda m: dict(m))
    tm.task_config = {"tools_config": {"transcriber": {"provider": "bell"}}}
    tm._should_ignore_transcriber_input = TaskManager._should_ignore_transcriber_input.__get__(tm, TaskManager)
    tm._listen_transcriber = TaskManager._listen_transcriber.__get__(tm, TaskManager)
    return tm


async def _listen(tm, *messages):
    for m in messages:
        await tm.transcriber_output_queue.put(m)
    try:
        await asyncio.wait_for(tm._listen_transcriber(), timeout=0.3)
    except asyncio.TimeoutError:
        pass


META = {"io": "default", "sequence_id": 2, "request_id": "req-1"}


async def test_task_manager_starts_its_speculative_reply_on_bells_eager_end_of_turn():
    t, _ = make()
    tm = _task_manager(t)
    eager = {"data": {"type": "eager_end_of_turn", "content": "check my balance", "confidence": 0.9}, "meta_info": META}
    await _listen(tm, eager)
    assert tm.eager_llm_task is not None
    assert tm.history[-1]["content"] == "check my balance"


async def test_task_manager_withdraws_it_on_bells_turn_resumed():
    t, _ = make()
    tm = _task_manager(t)
    eager = {"data": {"type": "eager_end_of_turn", "content": "check my balance", "confidence": 0.9}, "meta_info": META}
    resumed = {"data": {"type": "turn_resumed"}, "meta_info": META}
    await _listen(tm, eager, resumed)
    assert tm.eager_llm_task is None
    assert tm.history == []


async def test_without_bell_task_manager_never_speculates_on_deepgram():
    alone = DeepgramTranscriber("default", input_queue=asyncio.Queue(), output_queue=asyncio.Queue(), model="nova-3")
    tm = _task_manager(SimpleNamespace(eager_end_of_turn=alone.eager_end_of_turn, eager_eot_threshold=None))
    eager = {"data": {"type": "eager_end_of_turn", "content": "check my balance", "confidence": 0.9}, "meta_info": META}
    await _listen(tm, eager)
    assert tm.eager_llm_task is None
