"""Request-log writes are held by a strong reference until they finish: the event loop only weakly
references tasks, so an unreferenced write suspended on file IO can be garbage-collected mid-write
and its billing row silently lost."""

import asyncio
import gc

from bolna.helpers import utils


async def test_write_task_is_retained_until_it_completes(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "_LOG_DIR", str(tmp_path))
    utils._log_header_written.discard("retention-run")

    utils.convert_to_request_log(
        message="billing-row", meta_info={"request_id": "r1"}, model="m", run_id="retention-run"
    )
    assert len(utils._log_write_tasks) == 1

    for _ in range(100):
        if not utils._log_write_tasks:
            break
        await asyncio.sleep(0.01)

    assert not utils._log_write_tasks
    assert "billing-row" in (tmp_path / "retention-run.csv").read_text()


async def test_suspended_write_task_survives_gc(monkeypatch):
    async def suspended_write(log, run_id):
        await asyncio.get_running_loop().create_future()

    monkeypatch.setattr(utils, "write_request_logs", suspended_write)
    utils.convert_to_request_log(message="x", meta_info={"request_id": "r1"}, model="m", run_id="gc-run")

    await asyncio.sleep(0)
    await asyncio.sleep(0)
    gc.collect()
    assert len(utils._log_write_tasks) == 1

    task = next(iter(utils._log_write_tasks))
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert not utils._log_write_tasks
