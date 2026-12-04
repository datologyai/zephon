"""MTP startup through the public pipeline API."""

import multiprocessing as mp
import time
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
