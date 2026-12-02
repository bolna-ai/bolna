"""The playout wait gives up only a grace period after all queued audio should have finished playing."""

import asyncio
import time
import uuid
from types import SimpleNamespace

from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.mark_event_meta_data import MarkEventMetaData


def _task_manager(grace):
    tm = TaskManager.__new__(TaskManager)
    tm.mark_event_meta_data = MarkEventMetaData()
    tm.conversation_ended = False
    tm.hangup_mark_event_timeout = grace
    tm.tools = {"input": SimpleNamespace(input_stream_ended=False)}
    tm._turn_audio_flushed = asyncio.Event()
    tm._turn_audio_flushed.set()
    return tm


def _queue_audio(tm, count, duration):
    mark_ids = [str(uuid.uuid4()) for _ in range(count)]
    for mark_id in mark_ids:
        tm.mark_event_meta_data.update_data(
            mark_id,
            {"type": "agent_response", "text_synthesized": "Goodbye. ", "duration": duration, "sent_ts": time.time()},
        )
    return mark_ids


async def _ack_in_real_time(tm, mark_ids, duration):
    for mark_id in mark_ids:
        await asyncio.sleep(duration)
        tm.mark_event_meta_data.fetch_data(mark_id)


async def test_a_goodbye_acked_in_real_time_is_waited_out_to_its_last_mark():
    tm = _task_manager(grace=0.4)
    mark_ids = _queue_audio(tm, count=10, duration=0.1)
    waiter = asyncio.create_task(tm.wait_for_current_message())

    await _ack_in_real_time(tm, mark_ids[:-1], duration=0.1)
    assert not waiter.done()

    await _ack_in_real_time(tm, mark_ids[-1:], duration=0.1)
    await asyncio.wait_for(waiter, timeout=0.2)


async def test_acks_that_stop_midway_end_the_wait_at_playout_plus_grace():
    tm = _task_manager(grace=0.2)
    mark_ids = _queue_audio(tm, count=10, duration=0.1)
    started = time.monotonic()
    waiter = asyncio.create_task(tm.wait_for_current_message())

    await _ack_in_real_time(tm, mark_ids[:5], duration=0.1)
    await asyncio.wait_for(waiter, timeout=1.5)

    assert time.monotonic() - started >= 1.0


async def test_audio_queued_during_the_wait_extends_the_deadline():
    tm = _task_manager(grace=0.2)
    _queue_audio(tm, count=1, duration=0.1)
    waiter = asyncio.create_task(tm.wait_for_current_message())

    await asyncio.sleep(0.2)
    _queue_audio(tm, count=1, duration=0.5)
    await asyncio.sleep(0.4)
    assert not waiter.done()

    await asyncio.wait_for(waiter, timeout=1.0)
