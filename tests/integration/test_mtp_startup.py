"""MTP startup through the public pipeline API."""

import ctypes
import multiprocessing as mp
import sys
import time
import warnings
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
    assert run_pipeline("fork") == ["fork"]
    status = driver.cuInit(0)
    if status != 0:
        raise SystemExit(_CUDA_UNAVAILABLE)
    warning = "Zephon is forking after CUDA initialization"
    # Both the MTP fork and a worker forked directly by the trainer can do CPU work.
    for mtp_context in ("fork", None):
        with pytest.warns(RuntimeWarning, match=warning):
            assert run_pipeline(mtp_context) == ["fork"]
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


def test_warmup_prefetches_and_checkpoint_preserves_first_record() -> None:
    pipe = _pipeline(mtp_prefetch=2)
    try:
        pipe.start()
        deadline = time.monotonic() + 30
        while True:
            stats = pipe.mtp_queue_stats()
            assert stats is not None
            if stats.prefetch_depth:
                break
            assert time.monotonic() < deadline, "no batch arrived before iteration"
            time.sleep(0.01)
        checkpoint = pipe.checkpoint()
        expected = [row.payload["id"] for row in pipe]
    finally:
        pipe.close()
    assert expected == list(range(8))
    restored = _pipeline()
    restored.restore(checkpoint)
    assert [row.payload["id"] for row in restored] == expected


def test_restore_and_close_before_consuming_warmup() -> None:
    pipe = _pipeline(6)
    existing = set(mp.active_children())
    try:
        rows = iter(pipe)
        next(rows)
        checkpoint = pipe.checkpoint()
        expected = [row.payload["id"] for row in rows]
        assert expected == list(range(1, 6))

        pipe.start()
        pipe.restore(checkpoint)
        assert pipe.mtp_queue_stats() is None
        assert set(mp.active_children()) <= existing
        pipe.start()
        assert pipe.checkpoint() == checkpoint
        pipe.close()
        assert set(mp.active_children()) <= existing
        pipe.start()
        assert [row.payload["id"] for row in pipe] == expected
    finally:
        pipe.close()


def test_child_exit_before_consumption_surfaces_during_iteration() -> None:
    pipe = _pipeline()
    existing = set(mp.active_children())
    try:
        pipe.start()
        (child,) = (
            proc
            for proc in set(mp.active_children()) - existing
            if proc.name == "zephon-mtp-worker"
        )
        child.kill()
        child.join(10)
        with pytest.raises(RuntimeError, match="MTP subprocess"):
            list(pipe)
    finally:
        pipe.close()
    assert pipe.mtp_queue_stats() is None
