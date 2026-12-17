# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Integration tests for ``CacheOptions.shared_root``.

Each node is a process with its own shard cache. The nodes share one directory
and nothing else, as containers that mount one volume do.
"""

import os
import random
import signal
import threading
import time
from multiprocessing import Process, Queue
from pathlib import Path

import pytest

from tests._catalog_helpers import catalog_set_from_locators
from zephon import Pipeline
from zephon._internal.io.resolvers.cache import CacheManager
from zephon._internal.io.storage import ReadThroughStorageBackend, RouterStorageBackend
from zephon._internal.io.types import ShardFile, ShardLocator
from zephon.io.dataset import Dataset
from zephon.work import StaticMixtureWorkSource

pytestmark = pytest.mark.integration

SHARDS = 16
SHARD_BYTES = 256 * 1024
EVERY_SHARD = list(range(SHARDS))


class _Origin(RouterStorageBackend):
    """The bucket: logs each fetch, and can stall one with half its bytes written."""

    fetch_log: Path
    stall: Path | None

    def download(self, src: str, dst: str, timeout: float | None = None) -> None:
        fd = os.open(self.fetch_log, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
        os.write(fd, f"{src}\n".encode())
        os.close(fd)
        if self.stall is not None:
            Path(dst).write_bytes(Path(src).read_bytes()[: SHARD_BYTES // 2])
            self.stall.write_text("stalled")
            time.sleep(3600)
        super().download(src, dst, timeout)


class _NodeStorage(ReadThroughStorageBackend, _Origin):
    """The backend under test, with the logging origin as its parent router."""


def _shard(index: int) -> bytes:
    return random.Random(index).randbytes(SHARD_BYTES)


def _bucket(path: Path) -> list[ShardLocator]:
    path.mkdir(parents=True)
    for index in EVERY_SHARD:
        (path / f"s{index:03d}.bin").write_bytes(_shard(index))
    return [
        ShardLocator(
            dataset="ds",
            shard_id=index,
            format="dummy",
            root=str(path),
            raw=ShardFile(f"s{index:03d}.bin", SHARD_BYTES, {}),
        )
        for index in EVERY_SHARD
    ]


def _node(
    results: Queue,
    root: Path,
    shared: Path,
    fetch_log: Path,
    locators: list[ShardLocator],
    order: list[int],
    limit_bytes: int | None = None,
    stall: Path | None = None,
    persist_state: bool = False,
) -> None:
    """Resolve shards in ``order`` on one node and report how many had wrong bytes."""
    storage = _NodeStorage(shared)
    storage.fetch_log = fetch_log
    storage.stall = stall
    manager = CacheManager(
        root,
        storage,
        catalog_set=catalog_set_from_locators(
            locators, root.with_name(f"{root.name}-catalogs")
        ),
        limit_bytes=limit_bytes,
        persist_state=persist_state,
    )
    try:
        wrong = 0
        for index in order:
            ref = manager.resolve(locators[index])
            try:
                got = ref.raw.path.read_bytes()
            except FileNotFoundError:
                # A peer on this node evicted the file between resolve and read.
                got = manager.resolve(locators[index]).raw.path.read_bytes()
            wrong += got != _shard(index)
        results.put(wrong)
    except BaseException as exc:
        results.put(repr(exc))
        raise
    finally:
        manager.close()


def _run(*nodes: tuple) -> list[int | str]:
    """Run the nodes together and return each one's count of wrong shards."""
    results: Queue = Queue()
    processes = [Process(target=_node, args=(results, *node)) for node in nodes]
    for process in processes:
        process.start()
    reported = [results.get(timeout=300) for _ in processes]
    for process in processes:
        process.join(30)
    return reported


def _fetches(fetch_log: Path) -> list[str]:
    return fetch_log.read_text().splitlines()


def _files(shared: Path) -> list[Path]:
    return sorted(p for p in shared.rglob("*") if p.is_file())


def _sources(locators: list[ShardLocator]) -> list[str]:
    return [os.path.join(loc.root, loc.raw.basename) for loc in locators]


@pytest.mark.parametrize("persist_state", [False, True], ids=["wiped", "resumed"])
def test_later_node_fetches_nothing(tmp_path: Path, persist_state: bool) -> None:
    locators = _bucket(tmp_path / "bucket")
    shared, log = tmp_path / "shared", tmp_path / "fetches"

    assert _run((tmp_path / "node1", shared, log, locators, EVERY_SHARD)) == [0]
    kept = _files(shared)
    assert sorted(p.read_bytes() for p in kept) == sorted(map(_shard, EVERY_SHARD))
    assert sorted(_fetches(log)) == _sources(locators)

    # Another node, then node 1 again: a new run wipes its local cache unless it
    # resumes, and the shared directory lies outside what it wipes.
    again = (tmp_path / "node1", shared, log, locators, EVERY_SHARD, None, None)
    assert _run((tmp_path / "node2", shared, log, locators, EVERY_SHARD)) == [0]
    assert _run((*again, persist_state)) == [0]

    assert sorted(_fetches(log)) == _sources(locators)
    assert _files(shared) == kept


def test_first_wave_publishes_one_whole_entry_per_shard(tmp_path: Path) -> None:
    locators = _bucket(tmp_path / "bucket")
    shared, log = tmp_path / "shared", tmp_path / "fetches"

    nodes = [
        (tmp_path / f"node{k}", shared, log, locators, EVERY_SHARD) for k in range(8)
    ]
    assert _run(*nodes) == [0] * 8

    entries = sorted(p.read_bytes() for p in _files(shared))
    assert entries == sorted(map(_shard, EVERY_SHARD))


def test_one_node_fetches_each_shard_once(tmp_path: Path) -> None:
    locators = _bucket(tmp_path / "bucket")
    shared, log = tmp_path / "shared", tmp_path / "fetches"

    # Eight processes on one local root: the shard cache admits one preparer.
    node = (tmp_path / "node", shared, log, locators, EVERY_SHARD)
    assert _run(*[node] * 8) == [0] * 8

    assert sorted(_fetches(log)) == _sources(locators)


def test_killed_preparer_leaves_no_entry(tmp_path: Path) -> None:
    locators = _bucket(tmp_path / "bucket")
    shared, log, stall = tmp_path / "shared", tmp_path / "fetches", tmp_path / "stall"
    node = (tmp_path / "node", shared, log, locators, [0])
    # Held here: the child opens the queue by name after this process pickles it.
    unread: Queue = Queue()
    victim = Process(target=_node, args=(unread, *node, None, stall))
    victim.start()
    deadline = time.monotonic() + 60
    while not stall.exists():
        assert victim.is_alive() and time.monotonic() < deadline
        time.sleep(0.02)
    assert victim.pid is not None
    os.kill(victim.pid, signal.SIGKILL)
    victim.join()
    assert [p.stat().st_size for p in _files(shared)] == [SHARD_BYTES // 2]

    # A peer on the node takes over through the shard cache's lock.
    assert _run(node) == [0]

    sizes = {p.stat().st_size: p for p in _files(shared)}
    assert sorted(sizes) == [SHARD_BYTES // 2, SHARD_BYTES]
    assert sizes[SHARD_BYTES].read_bytes() == _shard(0)


def test_sweeps_and_local_evictions_never_serve_wrong_bytes(tmp_path: Path) -> None:
    locators = _bucket(tmp_path / "bucket")
    shared, log = tmp_path / "shared", tmp_path / "fetches"
    stop = threading.Event()
    swept: list[Path] = []

    def sweep() -> None:
        while not stop.is_set():
            for entry in _files(shared):
                # A real sweeper removes only old files, so it never takes a
                # download in flight.
                if not entry.name.endswith(".tmp"):
                    entry.unlink(missing_ok=True)
                    swept.append(entry)
            time.sleep(0.005)

    sweeper = threading.Thread(target=sweep)
    sweeper.start()
    orders = random.Random(7)
    # Room for three shards, so every node evicts while the sweeper deletes.
    limit = 3 * SHARD_BYTES + 2 * 1024 * 1024
    nodes = [
        (
            tmp_path / f"node{k}",
            shared,
            log,
            locators,
            [orders.randrange(SHARDS) for _ in range(150)],
            limit,
        )
        for k in range(4)
    ]
    try:
        assert _run(*nodes) == [0] * 4
    finally:
        stop.set()
        sweeper.join()

    assert swept


def _numbers(dataset_dir: Path, cache_root: Path, shared_root: Path) -> list[int]:
    dataset = Dataset.from_path("numbers", str(dataset_dir), fmt="parquet")
    source = StaticMixtureWorkSource(
        [dataset],
        {"numbers": 1.0},
        chunk_size=32,
        seed=123,
        shuffle_shards=True,
        shuffle_within_shard=True,
    )
    pipe = (
        Pipeline(source)
        .prefetch(buffer_size=64, parallelism=2)
        .fetch()
        .options(
            runner="process",
            deterministic=True,
            max_workers=2,
            io_options={
                "cache": {"root": str(cache_root), "shared_root": str(shared_root)}
            },
        )
    )
    try:
        return [int(record.payload["number"]) for record in pipe]
    finally:
        pipe.close()


def test_second_pipeline_reads_everything_from_the_shared_directory(
    tmp_path: Path,
) -> None:
    pa = pytest.importorskip("pyarrow", reason="pyarrow not installed")
    import pyarrow.parquet as pq

    dataset_dir = tmp_path / "bucket"
    dataset_dir.mkdir()
    for part in range(4):
        table = pa.table({"number": list(range(part * 64, part * 64 + 64))})
        pq.write_table(table, str(dataset_dir / f"part-{part}.parquet"))
    shared = tmp_path / "shared"

    first = _numbers(dataset_dir, tmp_path / "node1", shared)
    kept = _files(shared)
    second = _numbers(dataset_dir, tmp_path / "node2", shared)

    assert sorted(first) == list(range(4 * 64))
    assert second == first
    assert sorted(p.read_bytes() for p in kept) == sorted(
        p.read_bytes() for p in dataset_dir.glob("*.parquet")
    )
    assert _files(shared) == kept
