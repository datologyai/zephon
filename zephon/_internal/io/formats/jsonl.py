# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""JSONL shard format support."""

import io
import json
import os
import threading
from array import array
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from itertools import pairwise
from operator import index as as_index
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, Mapping, cast

import numpy as np

from zephon._internal.io.formats.base import FormatHandler, ShardOpener, register_format
from zephon._internal.io.formats.locators import build_file_locators, shard_length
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
from zephon.types import SamplePayload

if TYPE_CHECKING:
    from zephon._internal.io.catalog import CatalogSet
    from zephon.io.dataset import Dataset
    from zephon.io.options import StoreOptions

_INDEX_CHUNK_BYTES = 1 << 20
_MAX_COALESCED_READ_BYTES = 1 << 20
_UINT32_LIMIT = 1 << 32
_HAS_PREAD = hasattr(os, "pread")


def _blocks(handle: BinaryIO) -> Iterator[bytes]:
    """Yield blocks ending at CR, LF or EOF, including an unterminated final row."""
    pending = bytearray()
    while chunk := handle.read(_INDEX_CHUNK_BYTES):
        split = max(chunk.rfind(b"\r"), chunk.rfind(b"\n")) + 1
        if split:
            if pending:
                pending.extend(chunk[:split])
                yield bytes(pending)
                pending.clear()
            else:
                yield chunk[:split]
        pending.extend(chunk[split:])
    if pending:
        yield bytes(pending)


def _scan_chunk_bounds(
    buf: bytes,
    base: int,
    dtype: type[np.uint32] | type[np.uint64] = np.uint64,
) -> np.ndarray:
    """Return the absolute end of each nonblank record in a complete block."""
    if not buf:
        return np.empty(0, dtype=dtype)
    data = np.frombuffer(buf, dtype=np.uint8)
    breaks = data == 10
    if b"\r" in buf:
        breaks |= data == 13
    breaks[-1] = True  # The last line can end at EOF.
    ends = np.flatnonzero(breaks) + 1
    starts = np.empty_like(ends)
    starts[0] = 0
    starts[1:] = ends[:-1]

    # Printable ASCII other than space proves the line is nonblank. CR and LF
    # at the start are empty lines, including the second byte of CRLF.
    first = data[starts]
    keep = (first > 32) & (first < 128)
    if not keep.all():
        for i in np.flatnonzero(~keep & (first != 10) & (first != 13)):
            keep[i] = not buf[int(starts[i]) : int(ends[i])].decode("utf-8").isspace()
        ends = ends[keep]
    return ends.astype(dtype, copy=False) + dtype(base)


class _JsonlLineIndex:
    """Index complete blocks lazily, keeping one end offset per nonblank record.

    Row i spans offsets[i] through offsets[i + 1] (exclusive). Any preceding
    blank lines are stripped when decoding. Track the scan cursor separately
    because a block can end with blank lines or consist entirely of them.
    Uses uint32 offsets (4 bytes/record) when the uncompressed shard size is
    below 4 GiB, falling back to uint64 (8 bytes/record) for larger or
    unsized shards.
    """

    def __init__(self, *, file_size: int | None = None) -> None:
        use_u32 = file_size is not None and 0 <= file_size < _UINT32_LIMIT
        self._dtype: type[np.uint32] | type[np.uint64] = (
            np.uint32 if use_u32 else np.uint64
        )
        self._offsets: array[int] = array("I" if use_u32 else "Q", [0])
        self._scanned = 0
        self._complete = False
        self._lock = threading.Lock()

    def _extend(self, handle: BinaryIO, target: int | None) -> None:
        if self._complete or (target is not None and target + 1 < len(self._offsets)):
            return
        handle.seek(self._scanned)
        for block in _blocks(handle):
            next_scanned = self._scanned + len(block)
            if self._dtype is np.uint32 and next_scanned >= _UINT32_LIMIT:
                self._offsets = array("Q", self._offsets)
                self._dtype = np.uint64
            ends = _scan_chunk_bounds(block, self._scanned, self._dtype)
            self._offsets.frombytes(ends.tobytes())
            self._scanned = next_scanned
            if target is not None and target + 1 < len(self._offsets):
                return
        self._complete = True

    def count(self, handle: BinaryIO) -> int:
        """Finish indexing when discovery supplied no row count."""
        with self._lock:
            self._extend(handle, None)
            return len(self._offsets) - 1

    def spans(self, handle: BinaryIO, wanted: list[int]) -> list[tuple[int, int]]:
        """Copy just the requested spans so the caller can read outside the lock."""
        with self._lock:
            self._extend(handle, wanted[-1])
            offsets = self._offsets
            if wanted[-1] + 1 >= len(offsets):
                raise IndexError(next(i for i in wanted if i + 1 >= len(offsets)))
            return [(offsets[i], offsets[i + 1]) for i in wanted]


def _read_at(handle: BinaryIO, start: int, size: int) -> bytes:
    """Raise a retryable error before a short read can be decoded as valid JSON."""
    try:
        fd = handle.fileno() if _HAS_PREAD else None
    except (AttributeError, io.UnsupportedOperation):
        fd = None
    if fd is None:
        handle.seek(start)
        data = handle.read(size)
    else:
        data = os.pread(fd, size, start)
    if len(data) != size:
        raise OSError(f"Expected {size} bytes at {start}, got {len(data)}")
    return data


def _read_rows(
    handle: BinaryIO, spans: list[tuple[int, int]]
) -> Iterator[SamplePayload]:
    """Read consecutive rows together, then decode each requested row once."""
    i = 0
    while i < len(spans):
        start, end = spans[i]
        stop = i + 1
        while stop < len(spans):
            left, right = spans[stop]
            if left != end or right - start > _MAX_COALESCED_READ_BYTES:
                break
            end = right
            stop += 1
        data = _read_at(handle, start, end - start)
        for left, right in spans[i:stop]:
            yield json.loads(data[left - start : right - start].decode("utf-8").strip())
        i = stop


class JsonlShard(RandomAccessShard):
    """Short-lived file reader with a shareable byte-offset index."""

    def __init__(
        self,
        path: Path,
        *,
        length: int | None = None,
        file_size: int | None = None,
        _line_index: _JsonlLineIndex | None = None,
    ) -> None:
        self._path = path
        self._length = length
        self._line_index = (
            _line_index
            if _line_index is not None
            else _JsonlLineIndex(file_size=file_size)
        )

    def __len__(self) -> int:
        if self._length is None:
            with self._path.open("rb") as handle:
                self._length = self._line_index.count(handle)
        return self._length

    def __getitem__(self, index: int) -> SamplePayload:
        return self.getsamples([index])[0]

    def getsamples(self, indices: list[int]) -> list[SamplePayload]:
        """Read each requested row once and preserve request order and duplicates."""
        if not indices:
            return []
        ids = [as_index(i) for i in indices]
        for i in ids:
            if i < 0 or (self._length is not None and i >= self._length):
                raise IndexError(i)
        # FetchOp already sorts per shard. Avoid a set and dictionary in that case.
        ordered = all(a < b for a, b in pairwise(ids))
        wanted = ids if ordered else sorted(set(ids))
        with self._path.open("rb") as handle:
            spans = self._line_index.spans(handle, wanted)
            rows = _read_rows(handle, spans)
            if ordered:
                return list(rows)
            decoded = dict(zip(wanted, rows, strict=True))
        return [decoded[i] for i in ids]

    def close(self) -> None:
        return None


class JsonlShardOpener:
    """Share line byte-offset indices across a store's JSONL readers."""

    def __init__(self, *, metadata_cache_entries: int) -> None:
        self._index_cache = MetadataCache[str, _JsonlLineIndex](metadata_cache_entries)

    def open_shard(
        self, locator: ShardLocator, local_ref: LocalShardRef
    ) -> RandomAccessShard:
        """Open a JSONL shard with this store's line-offset cache."""
        path = local_ref.raw.path
        file_size = local_ref.raw.bytes
        line_index = self._index_cache.get_or_load(
            file_cache_key(path),
            lambda: _JsonlLineIndex(file_size=file_size),
        )
        return JsonlShard(
            path,
            length=shard_length(local_ref),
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
        return JsonlShard(
            local_ref.raw.path,
            length=shard_length(local_ref),
            file_size=local_ref.raw.bytes,
        )


register_format(JsonlFormat())

__all__ = ["JsonlFormat", "JsonlShard", "JsonlShardOpener"]
