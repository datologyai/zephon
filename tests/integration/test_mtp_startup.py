"""MTP startup through the public pipeline API."""

import ctypes
import multiprocessing as mp
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

from zephon import Pipeline
from zephon.io import Dataset, InMemoryShard
from zephon.work import StaticMixtureWorkSource

pytestmark = pytest.mark.integration


def _pipeline(n_rows: int = 8, *, mtp_mode: bool = True, **options: Any) -> Pipeline:
    ds = Dataset.from_dict(
        "events", {0: InMemoryShard([{"id": i} for i in range(n_rows)])}
    )
    source = StaticMixtureWorkSource([ds], {"events": 1.0}, chunk_size=1)
    return Pipeline(source).options(mtp_mode=mtp_mode, max_workers=1, **options)


@pytest.mark.parametrize("worker_ctx", ["fork", "forkserver"])
def test_spawn_mtp_starts_operator_in_requested_context(worker_ctx: str) -> None:
    if worker_ctx not in mp.get_all_start_methods():
        pytest.skip(f"{worker_ctx} unavailable")
    pipe = _pipeline(1, runner="process", mtp_mp_context="spawn", mp_context=worker_ctx)
    pipe.map_transform(lambda _: {"method": mp.get_start_method()})
    assert [row.payload["method"] for row in pipe] == [worker_ctx]


_CUDA_UNAVAILABLE = 77


def _exercise_cuda_trainer() -> None:
    # Run in a fresh trainer so cuInit has no effect on other tests.
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        raise SystemExit(_CUDA_UNAVAILABLE) from None

    def run_pipeline(mtp_context: str | None) -> list[str]:
        pipe = _pipeline(
            1,
            runner="process",
            mtp_mode=mtp_context is not None,
            mtp_mp_context=mtp_context,
            mp_context="fork",
        )
        pipe.map_transform(lambda _: {"method": mp.get_start_method()})
        return [row.payload["method"] for row in pipe]

    status = driver.cuDeviceGetCount(ctypes.byref(ctypes.c_int()))
    if status != 3:  # CUDA_ERROR_NOT_INITIALIZED
        raise SystemExit(_CUDA_UNAVAILABLE)
    warning = "Zephon is forking after CUDA initialization"
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=warning, category=RuntimeWarning)
        assert run_pipeline("fork") == ["fork"]
    status = driver.cuInit(0)
    if status != 0:
        raise SystemExit(_CUDA_UNAVAILABLE)
    # Container procfs implementations may omit process flags. Zephon then skips
    # the native probe because the driver could have been inherited across fork.
    flags = int(Path("/proc/self/stat").read_bytes().rsplit(b") ", 1)[1].split()[6])
    # Both the MTP fork and a worker forked directly by the trainer can do CPU work.
    for mtp_context in ("fork", None):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            assert run_pipeline(mtp_context) == ["fork"]
        assert any(warning in str(w.message) for w in caught) == (
            flags != 0 and not flags & 0x40
        )
    # The trainer spawns MTP, so the trainer should emit no CUDA fork warning.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=warning, category=RuntimeWarning)
        assert run_pipeline("spawn") == ["fork"]


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux NVIDIA driver")
def test_mtp_start_methods_in_cuda_trainer() -> None:
    trainer = mp.get_context("spawn").Process(target=_exercise_cuda_trainer)
    trainer.start()
    try:
        trainer.join(timeout=120)
        if trainer.exitcode == _CUDA_UNAVAILABLE:
            pytest.skip("requires an uninitialized, usable NVIDIA driver")
        assert trainer.exitcode == 0, (
            f"CUDA trainer failed or timed out: {trainer.exitcode}"
        )
    finally:
        if trainer.is_alive():
            trainer.kill()
        trainer.join()
        trainer.close()
