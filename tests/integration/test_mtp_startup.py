"""MTP startup through the public pipeline API."""

import ctypes
import multiprocessing as mp
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from zephon import Pipeline
from zephon.io import Dataset, InMemoryShard
from zephon.pipeline import CollatedPipeline
from zephon.types import SampleRecord
from zephon.work import StaticMixtureWorkSource
from zephon.work.token_estimation import TokenEstimation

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


def test_warmup_pins_records_from_lazy_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    pinned = []
    monkeypatch.setattr("zephon._internal.pin_memory.pin_item", pinned.append)

    (tmp_path / "events.jsonl").write_text('{"text":"hello"}\n', encoding="utf-8")
    dataset = Dataset.from_path("events", str(tmp_path), fmt="jsonl")
    source = StaticMixtureWorkSource([dataset], {"events": 1.0}, chunk_size=1)
    pipe = Pipeline(source).decode_text().options(mtp_mode=True, pin_memory=True)
    try:
        assert dataset._needs_catalog_pin()
        pipe.start()
        records = list(pipe)
        assert [record.payload["text"] for record in records] == ["hello"]
        assert pinned == records
        assert not dataset._needs_catalog_pin()
    finally:
        pipe.close()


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


@pytest.mark.skipif(
    "fork" not in mp.get_all_start_methods(), reason="inherits the liveness probe"
)
def test_finished_warmup_can_checkpoint_after_the_trainer_pauses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    idle = mp.get_context("fork").Event()
    trainer_pid, kill = os.getpid(), os.kill

    def probe(pid: int, sig: int) -> None:
        kill(pid, sig)
        if pid == trainer_pid and sig == 0:
            idle.set()

    monkeypatch.setattr("zephon._internal.mtp._PARENT_POLL_S", 0.01)
    monkeypatch.setattr(os, "kill", probe)
    pipe = _pipeline(1, runner="inline", mtp_mp_context="fork", mtp_prefetch=8)
    try:
        pipe.start()
        assert idle.wait(30), "the finished worker never checked its idle trainer"
        assert pipe.checkpoint()["lane_emitted"] == {0: 0}
        assert [row.payload["id"] for row in pipe] == [0]
    finally:
        pipe.close()


@pytest.mark.parametrize("collated", [False, True], ids=["raw", "collated"])
@pytest.mark.parametrize("warm_second_rank", [True, False], ids=["warm", "cold"])
def test_restored_rank_checkpoints_before_its_first_record(
    tmp_path: Path, warm_second_rank: bool, collated: bool
) -> None:
    options = dict(
        runner="inline",
        canonical_replicas=2,
        aggregate_dir=str(tmp_path),
        aggregate_timeout_s=30,
        run_id="mtp-restore",
    )

    def output(**kwargs: Any) -> Pipeline | CollatedPipeline[SampleRecord]:
        pipe = _pipeline(16, **options, **kwargs)
        return (
            pipe.batch(1).collate(lambda batch: batch.records[0]) if collated else pipe
        )

    seed = output(mtp_mode=False)
    try:
        saved = seed.checkpoint()
    finally:
        seed.close()

    def collect(rank_id: int) -> tuple[int, dict, dict, dict]:
        rank = output(world_size=2, global_rank=rank_id)
        first = None
        try:
            rank.restore(saved)
            if rank_id == 0:
                rows = iter(rank)
                first = next(rows).payload["id"]
            elif warm_second_rank:
                rank.start()
            initial = rank.checkpoint()
            if rank_id == 1:
                rank.close()
            # Checkpoint through the raw pipeline before choosing a view to consume.
            checkpointer = rank.pipeline if isinstance(rank, CollatedPipeline) else rank
            final = checkpointer.checkpoint()
            if rank_id == 1:
                # The checkpoint implicitly restarted this rank with no records consumed.
                rows = iter(rank)
                first = next(rows).payload["id"]
            assert first is not None
            return first, initial, final, rank.checkpoint()
        finally:
            rank.close()

    with ThreadPoolExecutor(2) as executor:
        rank_zero, rank_one = executor.map(collect, range(2))
    first, initial, left, after = rank_zero
    second, other_initial, right, other_after = rank_one
    assert after == other_after and after["lane_emitted"] == {0: 1, 1: 1}
    assert initial == other_initial and left == right
    assert left["world"]["world_size"] == 2
    assert initial["lane_emitted"] == left["lane_emitted"] == {0: 1, 1: 0}

    resumed = output(mtp_mode=False)
    try:
        for checkpoint, consumed in [(left, [first]), (after, [first, second])]:
            resumed.restore(checkpoint)
            remaining = [row.payload["id"] for row in resumed]
            assert sorted(consumed + remaining) == list(range(16))
    finally:
        resumed.close()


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
        pending_rows = iter(pipe)
        pipe.restore(checkpoint)
        assert pipe.mtp_queue_stats() is None
        assert set(mp.active_children()) <= existing
        pipe.start()
        assert pipe.checkpoint() == checkpoint
        assert [row.payload["id"] for row in pending_rows] == expected
        pipe.restore(checkpoint)
        pipe.start()
        pipe.close()
        assert set(mp.active_children()) <= existing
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


def test_two_unadvanced_iterators_cannot_share_warmed_stream() -> None:
    pipe = _pipeline(4)
    try:
        pipe.start()
        first, second = iter(pipe), iter(pipe)
        assert next(first).payload["id"] == 0
        with pytest.raises(RuntimeError, match="already being iterated"):
            next(second)
        assert [row.payload["id"] for row in first] == [1, 2, 3]
    finally:
        pipe.close()


def _consume_in_forked_loader(pipe: Pipeline) -> None:
    assert pipe.mtp_queue_stats() is None
    try:
        with pytest.warns(RuntimeWarning, match="daemon"):
            rows = iter(pipe)
            assert next(rows).payload["id"] == 0
        checkpoint = pipe.checkpoint()
        rows.close()
        pipe.restore(checkpoint)
        with pytest.warns(RuntimeWarning, match="daemon"):
            assert [row.payload["id"] for row in pipe] == [1, 2]
    finally:
        pipe.close()


@pytest.mark.skipif("fork" not in mp.get_all_start_methods(), reason="requires fork")
def test_forked_loader_cannot_consume_or_close_warmed_parent() -> None:
    pipe = _pipeline(3, runner="inline", mtp_mp_context="spawn")
    try:
        pipe.start()
        loader = mp.get_context("fork").Process(
            target=_consume_in_forked_loader, args=(pipe,), daemon=True
        )
        loader.start()
        try:
            loader.join(30)
            assert loader.exitcode == 0
        finally:
            if loader.is_alive():
                loader.kill()
                loader.join()
            loader.close()
        assert [row.payload["id"] for row in pipe] == [0, 1, 2]
    finally:
        pipe.close()


def test_failed_launch_preserves_exhausted_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipe = _pipeline(6)
    resumed = _pipeline(6)
    try:
        assert [r.payload["id"] for r in pipe] == list(range(6))
        checkpoint = pipe.checkpoint()

        def fail_start(*args: Any, **kwargs: Any) -> None:
            raise OSError("could not launch MTP")

        with monkeypatch.context() as patch:
            patch.setattr("zephon._internal.mtp.MTPPipeline", fail_start)
            with pytest.raises(OSError, match="could not launch MTP"):
                pipe.start()
        assert pipe.checkpoint() == checkpoint
        resumed.restore(checkpoint)
        assert list(resumed) == []
    finally:
        pipe.close()
        resumed.close()


def _block_startup_worker(*_args: Any) -> int:
    marker = Path(os.environ["ZEPHON_TEST_STARTUP_PID"])
    temporary = marker.with_suffix(".tmp")
    temporary.write_text(str(os.getpid()))
    temporary.replace(marker)
    time.sleep(45)
    raise AssertionError("startup worker was never stopped")


class _BlockingDiscoveryDataset(Dataset):
    def _resolve(self) -> Any:
        _block_startup_worker()
        return super()._resolve()


@pytest.mark.skipif("fork" not in mp.get_all_start_methods(), reason="requires fork")
@pytest.mark.parametrize("phase", ["discovery", "calibration"])
def test_cancel_warmup_reaps_blocked_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    marker = tmp_path / "worker.pid"
    monkeypatch.setenv("ZEPHON_TEST_STARTUP_PID", str(marker))
    baseline = _pipeline(mtp_mode=False)
    try:
        checkpoint = baseline.checkpoint()
    finally:
        baseline.close()
    estimation = None
    if phase == "discovery":
        ds = _BlockingDiscoveryDataset.from_path(
            "demo", "s3://bucket/data", fmt="jsonl"
        )
    else:
        data = tmp_path / "dataset"
        data.mkdir()
        (data / "shard.jsonl").write_text('{"text":"hello"}\n')
        ds = Dataset.from_path("demo", str(data))
        estimation = TokenEstimation(
            measure=_block_startup_worker,
            calibration_samples=1,
            calibration_shards_min=1,
            calibration_shards_max=1,
        )
    ws = StaticMixtureWorkSource(
        [ds], {"demo": 1.0}, chunk_size=1, token_estimation=estimation
    )
    pipe = Pipeline(ws).options(
        mtp_mode=True,
        mtp_mp_context="spawn",
        max_workers=1,
        runner="process" if phase == "discovery" else "inline",
        mp_context="fork" if phase == "discovery" else "spawn",
        io_options={"cache": {"root": str(tmp_path / "cache")}},
    )
    try:
        pipe.start()
        deadline = time.monotonic() + 25
        while not marker.exists():
            assert time.monotonic() < deadline, f"{phase} never entered its worker"
            time.sleep(0.02)
        worker_pid = int(marker.read_text())
        assert worker_pid not in {p.pid for p in mp.active_children()}
        if phase == "discovery":
            pipe.close()
        else:
            pipe.restore(checkpoint)
        with pytest.raises(ProcessLookupError):
            os.kill(worker_pid, 0)
    finally:
        pipe.close()
