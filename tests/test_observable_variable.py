"""Tests for ObservableVariable async observer scheduling (bolna-ai/bolna#1004).

The event loop only weakly references tasks, so a scheduled observer whose
return handle is discarded can be garbage-collected mid-flight. The repro is
deterministic: an observer suspended on a future nobody else holds forms a
reference cycle (task -> coroutine frame -> future -> task.__wakeup -> task)
that only the cyclic collector can reclaim, so gc.collect() destroys it on the
unfixed implementation. TaskManager registers hangup, teardown and web-call
init as such observers, so a collected task silently drops those events.
"""

import asyncio
import gc
import weakref

from bolna.helpers.observable_variable import ObservableVariable


async def test_async_observer_survives_gc_until_it_finishes():
    completed = []
    gate_ref = None

    async def observer(value):
        nonlocal gate_ref
        # Awaited only from inside the coroutine: the task is then reachable
        # solely through a reference cycle, which gc.collect() reclaims when
        # nothing keeps a strong reference to the task.
        gate = asyncio.get_running_loop().create_future()
        gate_ref = weakref.ref(gate)
        await gate
        completed.append(value)

    var = ObservableVariable(0)
    var.add_observer(observer)
    var.value = 1  # schedules the observer; the fixed code keeps a strong ref

    await asyncio.sleep(0.05)  # let the observer start and suspend on the gate
    gc.collect()

    gate = gate_ref()
    assert gate is not None, "observer task was garbage-collected mid-flight"
    gate.set_result(None)
    await asyncio.sleep(0.05)
    assert completed == [1]


async def test_finished_observer_tasks_are_not_retained():
    seen = []

    async def observer(value):
        seen.append(value)

    var = ObservableVariable(0)
    var.add_observer(observer)
    for i in range(5):
        var.value = i + 1
    await asyncio.sleep(0.05)

    assert seen == [1, 2, 3, 4, 5]
    assert len(var._background_tasks) == 0


async def test_sync_observers_still_run_inline():
    seen = []
    var = ObservableVariable(0)
    var.add_observer(lambda value: seen.append(value * 2))
    var.value = 21
    assert seen == [42]


async def test_no_notification_when_value_is_unchanged():
    seen = []

    async def observer(value):
        seen.append(value)

    var = ObservableVariable(1)
    var.add_observer(observer)
    var.value = 1
    await asyncio.sleep(0.05)
    assert seen == []
