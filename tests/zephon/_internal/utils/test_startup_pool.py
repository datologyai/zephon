"""Cancellation and failure handling in startup executors."""

import multiprocessing as mp
import os
import time
from concurrent.futures.process import BrokenProcessPool

import pytest

from zephon._internal.utils.startup_pool import StartupProcessPool


@pytest.mark.parametrize(
    "method",
    [method for method in ("spawn", "fork") if method in mp.get_all_start_methods()],
)
def test_interrupt_reaps_running_worker(method: str) -> None:
    with pytest.raises(KeyboardInterrupt):
        with StartupProcessPool(
            max_workers=1, mp_context=mp.get_context(method)
        ) as pool:
            future = pool.submit(os.getpid)
            # Discovery and calibration protect this first submit: a fork-context
            # executor must have started its worker before returning to the caller.
            children = {child.pid for child in mp.active_children()}
            pid = future.result(timeout=15)
            if method == "fork":
                assert pid in children
            worker = next(p for p in mp.active_children() if p.pid == pid)
            pool.submit(time.sleep, 30)
            raise KeyboardInterrupt
    assert not worker.is_alive()


def test_abrupt_worker_exit_reaches_caller() -> None:
    with pytest.raises(BrokenProcessPool):
        with StartupProcessPool(
            max_workers=1, mp_context=mp.get_context("spawn")
        ) as pool:
            pool.submit(os._exit, 3).result(timeout=15)
