# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""JSONL shard format support."""

import io
import json
import os
import threading
from collections import defaultdict
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Mapping, cast

import numpy as np

from zephon._internal.io.formats.base import FormatHandler, ShardOpener, register_format
from zephon._internal.io.formats.locators import build_file_locators
from zephon._internal.io.formats.metadata_cache import MetadataCache, file_cache_key
from zephon._internal.io.index import find_and_load_index, warn_missing_index
from zephon._internal.io.index.index_types import ShardIndex, is_shard_index
from zephon._internal.io.index.shard_index import (
    is_nonnegative_int64,
    shard_index_counts,
    validate_shard_index,
)
from zephon._internal.io.protocols import RandomAccessShard
from zephon._internal.io.storage import StorageBackend
from zephon._internal.io.suffixes import JSONL_SUFFIXES
from zephon._internal.io.types import LocalShardRef, ShardLocator
from zephon._internal.utils.compression import compression_for_name, open_decompressed

if TYPE_CHECKING:
    from zephon._internal.io.catalog import CatalogSet
    from zephon.io.dataset import Dataset
    from zephon.io.options import StoreOptions

_INDEX_CHUNK_BYTES = 1 << 20
_COALESCE_GAP_BYTES = 4096
_MAX_COALESCED_READ_BYTES = 1 << 20
_ASCII_WS_BYTES = b" \t\n\r\x0b\x0c\x1c\x1d\x1e\x1f"
# True iff byte < 0x80 and not ASCII whitespace; guarantees line.isspace() is False.
_ASCII_NON_WS_LUT = np.array(
    [b < 0x80 and not chr(b).isspace() for b in range(256)],
    dtype=np.bool_,
)
_EMPTY_INT64 = np.empty(0, dtype=np.int64)
_EMPTY_INT64.setflags(write=False)
_HAS_PREAD = hasattr(os, "pread")


def _scan_chunk_bounds(buf: bytes, base: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(starts, ends)`` byte bounds of non-blank lines in ``buf``."""
    n = len(buf)
    if n == 0:
        return _EMPTY_INT64, _EMPTY_INT64

    arr = np.frombuffer(buf, dtype=np.uint8)
    # Match TextIOWrapper universal newlines: \n, \r\n, and standalone \r.
    if b"\r" in buf:
        terms = np.flatnonzero((arr == 10) | (arr == 13))
    else:
        terms = np.flatnonzero(arr == 10)

    has_trailing = terms.size == 0 or int(terms[-1]) != n - 1
    num_lines = terms.size + (1 if has_trailing else 0)
    ends = np.empty(num_lines, dtype=np.int64)
    if terms.size:
        ends[: terms.size] = terms + 1
    if has_trailing:
        ends[-1] = n

    starts = np.empty(num_lines, dtype=np.int64)
    starts[0] = 0
    if num_lines > 1:
        starts[1:] = ends[:-1]

    # Drop 1-byte empty lines (bare \n, bare \r, and the \n following \r in \r\n).
    first = arr[starts]
    non_empty = (first != 10) & (first != 13)
    if not bool(non_empty.all()):
        starts = starts[non_empty]
        ends = ends[non_empty]
        first = first[non_empty]
        if starts.size == 0:
            return _EMPTY_INT64, _EMPTY_INT64

    keep = _ASCII_NON_WS_LUT[first]
    if not bool(keep.all()):
        for idx in np.flatnonzero(~keep):
            s = int(starts[idx])
            e = int(ends[idx])
            stripped = buf[s:e].strip(_ASCII_WS_BYTES)
            if not stripped:
                continue
            if stripped[0] < 0x80 or not stripped.decode("utf-8").isspace():
                keep[idx] = True
        starts = starts[keep]
        ends = ends[keep]
        if starts.size == 0:
            return _EMPTY_INT64, _EMPTY_INT64

    if base:
        starts += base
        ends += base
    return starts, ends


# Use os.pread to avoid lseek + BufferedReader 8 KiB read-ahead thrashing on seeks.
def _pread_fd(handle: BinaryIO) -> int | None:
    """Return a file descriptor usable with ``os.pread``, or ``None``."""
    if not _HAS_PREAD:
        return None
    try:
        return handle.fileno()
    except (AttributeError, io.UnsupportedOperation, OSError):
        return None


def _pread_exact(fd: int, offset: int, length: int) -> bytes:
    """Read ``length`` bytes starting at ``offset`` via ``os.pread``."""
    data = os.pread(fd, length, offset)
    if len(data) == length or not data:
        return data
    chunks = [data]
    remaining = length - len(data)
    pos = offset + len(data)
    while remaining > 0:
        piece = os.pread(fd, remaining, pos)
        if not piece:
            break
        chunks.append(piece)
        pos += len(piece)
        remaining -= len(piece)
    return b"".join(chunks)


def _read_at(handle: BinaryIO, fd: int | None, offset: int, length: int) -> bytes:
    """Read ``length`` bytes starting at ``offset`` without relying on cursor state."""
    if fd is not None:
        return _pread_exact(fd, offset, length)
    handle.seek(offset)
    return handle.read(length)


class _JsonlLineIndex:
    """Lazy, thread-safe byte-offset index for non-blank JSONL records.

    Extends incrementally in fixed-size binary chunks up to the highest
    requested record index (or EOF when computing length). Published
    ``(starts, ends, complete)`` snapshots are immutable tuples of read-only
    views so cache hits are lock-free and atomic.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._starts_buf = _EMPTY_INT64
        self._ends_buf = _EMPTY_INT64
        self._count = 0
        self._scanned_offset = 0
        self._snapshot: tuple[np.ndarray, np.ndarray, bool] = (
            _EMPTY_INT64,
            _EMPTY_INT64,
            False,
        )

    def ensure_indexed(
        self, target: int | None, handle: BinaryIO
    ) -> tuple[np.ndarray, np.ndarray]:
        """Ensure records up to ``target`` (or EOF if ``None``) are indexed."""
        starts, ends, complete = self._snapshot
        if complete or (target is not None and target < starts.size):
            return starts, ends

        with self._lock:
            starts, ends, complete = self._snapshot
            if complete or (target is not None and target < starts.size):
                return starts, ends
            self._scan_locked(target, handle)
            starts, ends, _ = self._snapshot
            return starts, ends

    def _append_locked(self, starts: np.ndarray, ends: np.ndarray) -> None:
        n = starts.size
        if n == 0:
            return
        needed = self._count + n
        if needed > self._starts_buf.size:
            new_cap = max(needed, max(1024, self._starts_buf.size * 2))
            new_starts = np.empty(new_cap, dtype=np.int64)
            new_ends = np.empty(new_cap, dtype=np.int64)
            if self._count:
                new_starts[: self._count] = self._starts_buf[: self._count]
                new_ends[: self._count] = self._ends_buf[: self._count]
            self._starts_buf = new_starts
            self._ends_buf = new_ends
        self._starts_buf[self._count : needed] = starts
        self._ends_buf[self._count : needed] = ends
        self._count = needed

    def _scan_locked(self, target: int | None, handle: BinaryIO) -> None:
        handle.seek(self._scanned_offset)
        pending = bytearray()
        pending_base = self._scanned_offset
        reached_eof = False

        try:
            while True:
                chunk = handle.read(_INDEX_CHUNK_BYTES)
                if not chunk:
                    if pending:
                        starts, ends = _scan_chunk_bounds(bytes(pending), pending_base)
                        self._append_locked(starts, ends)
                        self._scanned_offset = pending_base + len(pending)
                    reached_eof = True
                    break

                last_nl = chunk.rfind(b"\n")
                last_cr = chunk.rfind(b"\r")
                split = last_nl if last_nl > last_cr else last_cr

                if split < 0:
                    pending.extend(chunk)
                    continue

                prefix_end = split + 1
                if pending:
                    pending.extend(chunk[:prefix_end])
                    segment = bytes(pending)
                    pending.clear()
                else:
                    segment = chunk[:prefix_end]

                starts, ends = _scan_chunk_bounds(segment, pending_base)
                self._append_locked(starts, ends)
                next_base = pending_base + len(segment)
                self._scanned_offset = next_base

                if target is not None and self._count > target:
                    break

                tail = chunk[prefix_end:]
                pending_base = next_base
                if tail:
                    pending.extend(tail)
        finally:
            if reached_eof:
                final_starts = self._starts_buf[: self._count].copy()
                final_ends = self._ends_buf[: self._count].copy()
                final_starts.setflags(write=False)
                final_ends.setflags(write=False)
                self._starts_buf = _EMPTY_INT64
                self._ends_buf = _EMPTY_INT64
                self._snapshot = (final_starts, final_ends, True)
            elif self._count > self._snapshot[0].size:
                s_view = self._starts_buf[: self._count].view()
                e_view = self._ends_buf[: self._count].view()
                s_view.setflags(write=False)
                e_view.setflags(write=False)
                self._snapshot = (s_view, e_view, False)


def _extract_length(local_ref: LocalShardRef) -> int | None:
    if not local_ref.extra or "length" not in local_ref.extra:
        return None
    length_value = local_ref.extra["length"]
    if isinstance(length_value, Integral):
        return int(length_value)
    if isinstance(length_value, str):
        try:
            return int(length_value)
        except ValueError:
            return None
    return None


class JsonlShard(RandomAccessShard):
    """Random access shard backed by a JSONL file."""

    def __init__(
        self,
        path: Path,
        *,
        length: int | None = None,
        _line_index: _JsonlLineIndex | None = None,
    ) -> None:
        self._path = path
        self._length = length
        self._line_index = _line_index if _line_index is not None else _JsonlLineIndex()

    def __getitem__(self, index: int) -> dict[str, object]:
        if index < 0:
            raise IndexError(index)
        if self._length is not None and index >= self._length:
            raise IndexError(index)
        return self.getsamples([index])[0]

    def __len__(self) -> int:
        if self._length is not None:
            return self._length
        with self._path.open("rb") as handle:
            starts, _ = self._line_index.ensure_indexed(None, handle)
            self._length = int(starts.size)
        return self._length

    def close(self) -> None:
        return None

    @staticmethod
    def _read_sorted_unique(
        handle: BinaryIO,
        starts: np.ndarray,
        ends: np.ndarray,
        unique_indices: list[int],
    ) -> list[dict[str, object]]:
        """Read and parse sorted unique indices, coalescing nearby byte spans."""
        fd = _pread_fd(handle)
        out: list[dict[str, object]] = []
        run_start = -1
        run_end = -1
        run_spans: list[tuple[int, int]] = []

        def _flush_run() -> None:
            buf = _read_at(handle, fd, run_start, run_end - run_start)
            if len(run_spans) == 1:
                out.append(json.loads(buf.decode("utf-8").strip()))
            else:
                for s, e in run_spans:
                    raw = buf[s - run_start : e - run_start]
                    out.append(json.loads(raw.decode("utf-8").strip()))

        for idx in unique_indices:
            s = int(starts[idx])
            e = int(ends[idx])
            if not run_spans:
                run_start = s
                run_end = e
                run_spans.append((s, e))
            elif (
                s - run_end <= _COALESCE_GAP_BYTES
                and e - run_start <= _MAX_COALESCED_READ_BYTES
            ):
                if e > run_end:
                    run_end = e
                run_spans.append((s, e))
            else:
                _flush_run()
                run_start = s
                run_end = e
                run_spans = [(s, e)]

        if run_spans:
            _flush_run()
        return out

    def getsamples(self, indices: list[int]) -> list[dict[str, object]]:
        if not indices:
            return []
        # Validate known bounds before opening the file.
        length = self._length
        strictly_sorted = True
        prev = -1
        max_idx = -1
        for raw_idx in indices:
            idx = int(raw_idx)
            if idx < 0 or (length is not None and idx >= length):
                raise IndexError(raw_idx)
            if idx <= prev:
                strictly_sorted = False
            prev = idx
            if idx > max_idx:
                max_idx = idx

        with self._path.open("rb") as handle:
            starts, ends = self._line_index.ensure_indexed(max_idx, handle)
            if max_idx >= starts.size:
                missing = min(int(i) for i in indices if int(i) >= starts.size)
                raise IndexError(missing)

            if strictly_sorted:
                unique = [int(i) for i in indices]
                return self._read_sorted_unique(handle, starts, ends, unique)

            waiting: defaultdict[int, list[int]] = defaultdict(list)
            for pos, raw_idx in enumerate(indices):
                waiting[int(raw_idx)].append(pos)
            unique = sorted(waiting)
            decoded = self._read_sorted_unique(handle, starts, ends, unique)

        out: list[dict[str, object] | None] = [None] * len(indices)
        for idx, obj in zip(unique, decoded, strict=True):
            for pos in waiting[idx]:
                out[pos] = obj
        # Every slot is filled here; a JSON ``null`` row is a legit None value.
        return cast(list[dict[str, object]], out)


class JsonlShardOpener:
    """Share line byte-offset indices across a store's JSONL readers."""

    def __init__(self, *, metadata_cache_entries: int) -> None:
        self._index_cache = MetadataCache[str, _JsonlLineIndex](metadata_cache_entries)

    def open_shard(
        self, locator: ShardLocator, local_ref: LocalShardRef
    ) -> RandomAccessShard:
        """Open a JSONL shard with this store's line-offset cache."""
        path = local_ref.raw.path
        line_index = self._index_cache.get_or_load(
            file_cache_key(path), _JsonlLineIndex
        )
        return JsonlShard(
            path,
            length=_extract_length(local_ref),
            _line_index=line_index,
        )

    def close(self) -> None:
        """Release retained line-offset indices."""
        self._index_cache.clear()


# Suffix of the decoded copy of a compressed shard. The local resolver writes it
# next to the data, so it must not be a JSONL suffix that discovery would list.
_DECODED_SUFFIX = ".raw"


def _count_records(stream: BinaryIO) -> int:
    """Count the non-blank lines :class:`JsonlShard` indexes as records."""
    text = io.TextIOWrapper(stream, encoding="utf-8")
    try:
        return sum(1 for line in text if not line.isspace())
    finally:
        text.detach()  # leave ``stream`` open for the caller


class JsonlFormat(FormatHandler):
    """Format handler for JSON Lines datasets, optionally compressed per shard."""

    kind = "jsonl"

    @contextmanager
    def create_opener(
        self,
        catalog_set: "CatalogSet | None",
        options: "StoreOptions",
        storage: StorageBackend,
    ) -> Generator[ShardOpener, None, None]:
        """Provide a store-scoped opener sharing line-offset indices across reads."""
        opener = JsonlShardOpener(metadata_cache_entries=options.metadata_cache_entries)
        try:
            yield opener
        finally:
            opener.close()

    def discover(
        self, path: str, storage: StorageBackend
    ) -> tuple[Mapping[int, int], Mapping[int, Mapping[str, object]]]:
        """Return indexed shard metadata, falling back to scanning files."""
        result = find_and_load_index(path, storage)
        if is_shard_index(result) and self._is_valid_jsonl_index(result):
            return self._discover_from_index_data(result)

        return self._discover_from_files(path, storage)

    def _is_valid_jsonl_index(self, data: ShardIndex) -> bool:
        """Check JSONL suffixes and decoded sizes in a Zephon shard index."""
        try:
            validate_shard_index(data)
        except ValueError:
            return False
        for shard in data["shards"]:
            name = shard["basename"]
            if not name.endswith(JSONL_SUFFIXES):
                return False
            if compression_for_name(name) is not None:
                if not is_nonnegative_int64(shard.get("extra", {}).get("raw_bytes")):
                    return False
        return True

    def _discover_from_index_data(
        self, data: ShardIndex
    ) -> tuple[Mapping[int, int], Mapping[int, Mapping[str, object]]]:
        """Build discovery metadata without opening the indexed shards."""
        shard_index: dict[int, int] = {}
        shard_meta: dict[int, dict[str, object]] = {}

        for shard_id, shard in enumerate(data["shards"]):
            count = shard["num_rows"]
            shard_index[shard_id] = count
            name = shard["basename"]
            compression = compression_for_name(name)
            file_meta = {
                "basename": name,
                "bytes": shard["bytes"],
                "hashes": shard.get("hashes", {}),
            }
            meta: dict[str, object] = {
                "raw": file_meta,
                "extra": {"length": count},
            }
            if compression is not None:
                meta["raw"] = {
                    "basename": name + _DECODED_SUFFIX,
                    "bytes": shard["extra"]["raw_bytes"],
                    "hashes": {},
                }
                meta["zip"] = file_meta
                meta["compression"] = compression
            shard_meta[shard_id] = meta

        return shard_index, shard_meta

    def _discover_from_files(
        self, path: str, storage: StorageBackend
    ) -> tuple[Mapping[int, int], Mapping[int, Mapping[str, object]]]:
        """Scan JSONL files and retain their counts and locator metadata."""
        shard_index: dict[int, int] = {}
        shard_meta: dict[int, dict[str, object]] = {}
        for shard_id, (count, meta) in enumerate(self._scan_files(path, storage)):
            shard_index[shard_id] = count
            shard_meta[shard_id] = meta
        return shard_index, shard_meta

    def _scan_files(
        self, path: str, storage: StorageBackend
    ) -> Iterator[tuple[int, dict[str, object]]]:
        """Yield each shard's count and metadata without retaining prior shards."""
        # Sort so shard_id assignment is reproducible across processes/machines
        # (cache JOIN, cross-node Ray). Re-numbers existing jsonl datasets once.
        entries = sorted(
            name for name in storage.listdir(path) if name.endswith(JSONL_SUFFIXES)
        )
        if not entries:
            raise ValueError(
                f"No JSONL shards ({', '.join(JSONL_SUFFIXES)}) found under {path}"
            )
        warn_missing_index(path, self.kind, num_shards=len(entries))

        # Without a usable index, exact row counts require reading every shard.
        # Build index.json to avoid this scan on subsequent discoveries.
        for name in entries:
            full = os.path.join(path, name)
            stats = storage.stat(full)
            size = int(stats.get("size", 0))
            compression = compression_for_name(name)
            with storage.open(full, "rb") as handle:
                if compression is None:
                    count = _count_records(cast(BinaryIO, handle))
                    raw_bytes = size
                else:
                    with open_decompressed(cast(BinaryIO, handle), compression) as src:
                        count = _count_records(src)
                        raw_bytes = src.tell()
            meta: dict[str, object] = {
                "raw": {
                    "basename": name if compression is None else name + _DECODED_SUFFIX,
                    "bytes": raw_bytes,
                    "hashes": {},
                },
                "extra": {"length": count},
            }
            if compression is not None:
                # As for compressed MDS/LitData shards: resolvers decode the archive
                # once into the raw file that JsonlShard reads.
                meta["zip"] = {"basename": name, "bytes": size, "hashes": {}}
                meta["compression"] = compression
            yield count, meta

    def discover_counts(
        self, path: str, storage: StorageBackend
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read per-shard row counts directly from an index when available."""
        result = find_and_load_index(path, storage)
        if is_shard_index(result) and self._is_valid_jsonl_index(result):
            return shard_index_counts(result)
        counts = np.fromiter(
            (count for count, _ in self._scan_files(path, storage)),
            dtype=np.int64,
        )
        return np.arange(counts.size, dtype=np.int64), counts

    def build_locators(self, dataset: "Dataset") -> Mapping[int, ShardLocator]:
        """Build locators from normalized shard metadata."""
        return build_file_locators(dataset, format_kind=self.kind)

    def open_shard(
        self, locator: ShardLocator, local_ref: LocalShardRef
    ) -> RandomAccessShard:
        return JsonlShard(local_ref.raw.path, length=_extract_length(local_ref))


register_format(JsonlFormat())

__all__ = ["JsonlFormat", "JsonlShard", "JsonlShardOpener"]
