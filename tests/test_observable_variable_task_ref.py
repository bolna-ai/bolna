"""ObservableVariable must hold strong references to async observer tasks."""

import asyncio
import gc

from bolna.helpers.observable_variable import ObservableVariable


async def test_async_observer_survives_garbage_collection():
    """#1004 — fire-and-forget create_task loses the only strong reference."""
    received = []

    async def observer(value):
        await asyncio.sleep(0)
        received.append(value)

    var = ObservableVariable(False)
    var.add_observer(observer)

    var.value = True
    gc.collect()
    await asyncio.sleep(0.05)

    assert received == [True], "observer task was garbage-collected before it ran"


async def test_finished_tasks_are_discarded():
    """Completed tasks should not accumulate in _background_tasks."""
    var = ObservableVariable(0)

    async def observer(value):
        pass

    var.add_observer(observer)
    var.value = 1
    await asyncio.sleep(0.05)

    assert len(var._background_tasks) == 0
