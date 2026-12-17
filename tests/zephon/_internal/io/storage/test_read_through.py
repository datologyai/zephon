"""Tests for the read-through backend over a shared directory."""

import gzip
import os
import threading
import time
from pathlib import Path
from typing import Any

import obstore as obs
import pytest
from obstore.store import MemoryStore

from tests._catalog_helpers import catalog_set_from_locators
from zephon._internal.io.resolvers.cache import CacheManager, PermanentSourceMissing
from zephon._internal.io.storage import ReadThroughStorageBackend, RouterStorageBackend
from zephon._internal.io.storage import router as router_mod
from zephon._internal.io.storage.obstore import ObstoreBackend
from zephon._internal.io.types import ShardFile, ShardLocator


@pytest.fixture
def fetched(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Sources fetched from the origin, in order."""
    calls: list[str] = []
    fetch = RouterStorageBackend.download

    def counted(
        self: RouterStorageBackend, src: str, dst: str, timeout: float | None = None
    ) -> None:
        calls.append(src)
        fetch(self, src, dst, timeout)

    monkeypatch.setattr(RouterStorageBackend, "download", counted)
    return calls


def _source(
    tmp_path: Path, name: str = "shard.bin", data: bytes = b"shard bytes " * 512
) -> tuple[str, bytes]:
    path = tmp_path / "origin" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path), data


def _files(shared: Path) -> list[Path]:
    return sorted(p for p in shared.rglob("*") if p.is_file())


def _locator(src: str, size: int, *, packed: ShardFile | None = None) -> ShardLocator:
    return ShardLocator(
        dataset="ds",
        shard_id=0,
        format="dummy",
        root=str(Path(src).parent),
        raw=ShardFile(Path(src).name, size, {}),
        zip=packed,
        compression="gzip" if packed else None,
        extra=None,
    )


def _manager(
    tmp_path: Path, node: str, shared: Path, locator: ShardLocator, **kwargs: Any
) -> CacheManager:
    """A node's own shard cache over the shared directory."""
    return CacheManager(
        tmp_path / node / "cache",
        ReadThroughStorageBackend(shared),
        catalog_set=catalog_set_from_locators([locator], tmp_path / node / "catalogs"),
        **kwargs,
    )


def test_miss_fetches_once_and_publishes_the_whole_object(
    tmp_path: Path, fetched: list[str]
) -> None:
    src, data = _source(tmp_path)
    shared = tmp_path / "shared"
    dst = tmp_path / "node" / "out.bin"

    ReadThroughStorageBackend(shared).download(src, str(dst))

    assert fetched == [src]
    assert dst.read_bytes() == data
    assert [p.read_bytes() for p in _files(shared)] == [data]


def test_hit_fetches_nothing_and_records_the_use(
    tmp_path: Path, fetched: list[str]
) -> None:
    src, data = _source(tmp_path)
    shared = tmp_path / "shared"
    ReadThroughStorageBackend(shared).download(src, str(tmp_path / "node1.bin"))
    (entry,) = _files(shared)
    os.utime(entry, (1_000_000, 1_000_000))
    before = int(time.time())

    # A second backend is a second node: they share only the directory.
    ReadThroughStorageBackend(shared).download(src, str(tmp_path / "node2.bin"))

    assert fetched == [src]
    assert (tmp_path / "node2.bin").read_bytes() == data
    assert _files(shared) == [entry]
    assert entry.stat().st_mtime >= before


@pytest.mark.parametrize(
    "new,mtime_shift_ns",
    [(b"b" * 4096, 10**10), (b"b" * 5000, 0)],
    ids=["later-mtime", "new-size"],
)
def test_replaced_source_gets_a_new_entry(
    tmp_path: Path, fetched: list[str], new: bytes, mtime_shift_ns: int
) -> None:
    src, old = _source(tmp_path, data=b"a" * 4096)
    shared = tmp_path / "shared"
    backend = ReadThroughStorageBackend(shared)
    backend.download(src, str(tmp_path / "old.bin"))
    (old_entry,) = _files(shared)
    written = Path(src).stat()
    Path(src).write_bytes(new)
    os.utime(src, ns=(written.st_atime_ns, written.st_mtime_ns + mtime_shift_ns))

    backend.download(src, str(tmp_path / "new.bin"))

    assert fetched == [src, src]
    assert (tmp_path / "new.bin").read_bytes() == new
    assert old_entry.read_bytes() == old
    assert len(_files(shared)) == 2


def test_source_that_changes_during_the_fetch_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, _ = _source(tmp_path)
    shared = tmp_path / "shared"
    fetch = RouterStorageBackend.download

    def grown(
        self: RouterStorageBackend, src: str, dst: str, timeout: float | None = None
    ) -> None:
        fetch(self, src, dst, timeout)
        with open(dst, "ab") as out:
            out.write(b"!")

    monkeypatch.setattr(RouterStorageBackend, "download", grown)

    with pytest.raises(OSError, match="changed while it was downloaded"):
        ReadThroughStorageBackend(shared).download(src, str(tmp_path / "out.bin"))

    assert _files(shared) == []
    assert not (tmp_path / "out.bin").exists()


def test_failed_fetch_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, data = _source(tmp_path)
    shared = tmp_path / "shared"

    def torn(
        self: RouterStorageBackend, src: str, dst: str, timeout: float | None = None
    ) -> None:
        Path(dst).write_bytes(data[: len(data) // 2])
        raise ConnectionError("reset")

    monkeypatch.setattr(RouterStorageBackend, "download", torn)

    with pytest.raises(ConnectionError):
        ReadThroughStorageBackend(shared).download(src, str(tmp_path / "out.bin"))

    assert _files(shared) == []
    assert not (tmp_path / "out.bin").exists()


def test_half_fetched_object_is_not_served_to_another_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, data = _source(tmp_path)
    shared = tmp_path / "shared"
    fetch = RouterStorageBackend.download
    served: list[bytes] = []

    def paused_halfway(
        self: RouterStorageBackend, src: str, dst: str, timeout: float | None = None
    ) -> None:
        monkeypatch.setattr(RouterStorageBackend, "download", fetch)
        Path(dst).write_bytes(data[: len(data) // 2])
        other = tmp_path / "other.bin"
        ReadThroughStorageBackend(shared).download(src, str(other))
        served.append(other.read_bytes())
        Path(dst).write_bytes(data)

    monkeypatch.setattr(RouterStorageBackend, "download", paused_halfway)

    ReadThroughStorageBackend(shared).download(src, str(tmp_path / "out.bin"))

    assert served == [data]
    assert (tmp_path / "out.bin").read_bytes() == data
    assert [p.read_bytes() for p in _files(shared)] == [data]


def test_entry_removed_before_the_copy_raises_and_the_next_call_refetches(
    tmp_path: Path, fetched: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    src, data = _source(tmp_path)
    backend = ReadThroughStorageBackend(tmp_path / "shared")
    backend.download(src, str(tmp_path / "first.bin"))
    touch = os.utime

    def swept(path: Path) -> None:
        touch(path)
        path.unlink()

    with monkeypatch.context() as patch:
        patch.setattr(os, "utime", swept)
        with pytest.raises(FileNotFoundError):
            backend.download(src, str(tmp_path / "second.bin"))

    backend.download(src, str(tmp_path / "second.bin"))

    assert fetched == [src, src]
    assert (tmp_path / "second.bin").read_bytes() == data


def test_concurrent_downloads_publish_one_whole_entry(tmp_path: Path) -> None:
    src, data = _source(tmp_path, data=bytes(range(256)) * 4096)
    shared = tmp_path / "shared"
    start = threading.Barrier(8)
    errors: list[BaseException] = []

    def node(index: int) -> None:
        try:
            start.wait()
            ReadThroughStorageBackend(shared).download(
                src, str(tmp_path / f"node{index}.bin")
            )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=node, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert [(tmp_path / f"node{i}.bin").read_bytes() for i in range(8)] == [data] * 8
    assert [p.read_bytes() for p in _files(shared)] == [data]


def test_sources_without_an_mtime_are_told_apart_by_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, a = _source(tmp_path, "a.bin", b"a" * 1024)
    second, b = _source(tmp_path, "b.bin", b"b" * 1024)
    # The hf backend reports mtime 0.0 for every file.
    monkeypatch.setattr(
        RouterStorageBackend, "stat", lambda self, path: {"size": 1024, "mtime": 0.0}
    )
    backend = ReadThroughStorageBackend(tmp_path / "shared")

    backend.download(first, str(tmp_path / "a.out"))
    backend.download(second, str(tmp_path / "b.out"))

    assert (tmp_path / "a.out").read_bytes() == a
    assert (tmp_path / "b.out").read_bytes() == b


class _MemoryObjectStore(ObstoreBackend):
    valid_schemes = frozenset({"s3"})

    def __init__(self) -> None:
        super().__init__()
        self.store = MemoryStore()

    def _get_store(self, bucket: str) -> MemoryStore:
        return self.store


def test_object_store_source_is_fetched_once_for_two_nodes(
    tmp_path: Path, fetched: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    origin = _MemoryObjectStore()
    data = b"first\x00second" * 1024
    obs.put(origin.store, "data/shard.bin", data)
    monkeypatch.setattr(router_mod, "_make_s3_backend", lambda: origin)
    src = "s3://bucket/data/shard.bin"
    shared = tmp_path / "shared"

    for node in ("node1", "node2"):
        ReadThroughStorageBackend(shared).download(src, str(tmp_path / node))

    assert fetched == [src]
    assert (tmp_path / "node1").read_bytes() == data
    assert (tmp_path / "node2").read_bytes() == data


def test_deleted_source_fails_the_shard_even_with_an_entry(tmp_path: Path) -> None:
    src, data = _source(tmp_path)
    shared = tmp_path / "shared"
    locator = _locator(src, len(data))
    first = _manager(tmp_path, "node1", shared, locator)
    try:
        assert first.resolve(locator).raw.path.read_bytes() == data
    finally:
        first.close()
    Path(src).unlink()

    second = _manager(tmp_path, "node2", shared, locator)
    try:
        with pytest.raises(PermanentSourceMissing):
            second.resolve(locator)
    finally:
        second.close()


def test_unusable_shared_root_fails_the_shard_after_the_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, data = _source(tmp_path)
    blocker = tmp_path / "a-file"
    blocker.write_bytes(b"")
    attempts: list[str] = []
    download = ReadThroughStorageBackend.download

    def counted(
        self: ReadThroughStorageBackend,
        src: str,
        dst: str,
        timeout: float | None = None,
    ) -> None:
        attempts.append(src)
        download(self, src, dst, timeout)

    monkeypatch.setattr(ReadThroughStorageBackend, "download", counted)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    locator = _locator(src, len(data))
    manager = _manager(tmp_path, "node", blocker / "shared", locator, download_retry=2)

    try:
        with pytest.raises(NotADirectoryError):
            manager.resolve(locator)
    finally:
        manager.close()

    assert attempts == [src, src]


def test_compressed_shard_is_shared_as_the_compressed_object(tmp_path: Path) -> None:
    payload = b"sample payload\n" * 200
    src, packed = _source(tmp_path, "raw.txt.gz", gzip.compress(payload))
    shared = tmp_path / "shared"
    locator = _locator(
        src.removesuffix(".gz"),
        len(payload),
        packed=ShardFile("raw.txt.gz", len(packed), {}),
    )
    manager = _manager(tmp_path, "node", shared, locator)

    try:
        assert manager.resolve(locator).raw.path.read_bytes() == payload
    finally:
        manager.close()

    assert [p.read_bytes() for p in _files(shared)] == [packed]
