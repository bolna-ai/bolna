"""ObservableVariable must hold strong references to async observer tasks."""

import asyncio

from bolna.helpers.observable_variable import ObservableVariable


async def test_async_observer_task_is_retained():
    """The fix stores the task in _background_tasks; verify that reference exists
    immediately after assignment, before the event loop runs the task."""
    received = []

    async def observer(value):
        await asyncio.sleep(0)
        received.append(value)

    var = ObservableVariable(False)
    var.add_observer(observer)

    var.value = True

    assert len(var._background_tasks) > 0, (
        "task must be retained in _background_tasks to prevent GC"
    )

    await asyncio.sleep(0.05)

    assert received == [True], "observer task did not run to completion"


async def test_finished_tasks_are_discarded():
    """Completed tasks should not accumulate in _background_tasks."""
    var = ObservableVariable(0)

    async def observer(value):
        pass

    var.add_observer(observer)
    var.value = 1
    await asyncio.sleep(0.05)

    assert len(var._background_tasks) == 0
