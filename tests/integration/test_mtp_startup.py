"""MTP startup through the public pipeline API."""

import ctypes
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pytest

from zephon import Pipeline
from zephon.io import Dataset, InMemoryShard
from zephon.work import StaticMixtureWorkSource

pytestmark = pytest.mark.integration


def _pipeline(n_rows: int = 8, **options: Any) -> Pipeline:
    ds = Dataset.from_dict(
        "events", {0: InMemoryShard([{"id": i} for i in range(n_rows)])}
    )
    source = StaticMixtureWorkSource([ds], {"events": 1.0}, chunk_size=1)
    return Pipeline(source).options(mtp_mode=True, max_workers=1, **options)


@pytest.mark.parametrize("worker_ctx", ["fork", "forkserver"])
def test_spawn_mtp_starts_operator_in_requested_context(worker_ctx: str) -> None:
    if worker_ctx not in mp.get_all_start_methods():
        pytest.skip(f"{worker_ctx} unavailable")
    pipe = _pipeline(1, runner="process", mtp_mp_context="spawn", mp_context=worker_ctx)
    pipe.map_transform(lambda _: {"method": mp.get_start_method()})
    assert [row.payload["method"] for row in pipe] == [worker_ctx]


def _exercise_cuda_trainer() -> str | None:
    # Run in a fresh trainer so cuInit has no effect on other tests.
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return "NVIDIA driver unavailable"

    def run_pipeline(mtp_context: str) -> list[str]:
        pipe = _pipeline(
            1, runner="process", mtp_mp_context=mtp_context, mp_context="fork"
        )
        pipe.map_transform(lambda _: {"method": mp.get_start_method()})
        return [row.payload["method"] for row in pipe]

    status = driver.cuDeviceGetCount(ctypes.byref(ctypes.c_int()))
    if status != 3:  # CUDA_ERROR_NOT_INITIALIZED
        return f"test requires a cold NVIDIA driver (cuDeviceGetCount returned {status})"
    assert run_pipeline("fork") == ["fork"]
    status = driver.cuInit(0)
    if status != 0:
        return f"cuInit unavailable (CUDA error {status})"
    with pytest.raises(RuntimeError, match="Cannot fork MTP.*CUDA driver"):
        run_pipeline("fork")
    assert run_pipeline("spawn") == ["fork"]
    return None


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux NVIDIA driver")
def test_mtp_start_methods_in_cuda_trainer() -> None:
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
        unavailable = pool.submit(_exercise_cuda_trainer).result(timeout=120)
    if unavailable:
        pytest.skip(unavailable)
