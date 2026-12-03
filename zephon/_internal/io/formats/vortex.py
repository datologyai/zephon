# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Vortex shard discovery and indexed sample reads."""

import posixpath
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Generator, Iterable, Mapping

import numpy as np

from zephon._internal.io.formats.arrow_rows import (
    arrow_array_to_samples,
    configure_pyarrow,
    copy_array_views,
    require_pyarrow,
    samples_from_columns,
)
from zephon._internal.io.formats.base import FormatHandler, ShardOpener, register_format
from zephon._internal.io.formats.locators import build_file_locators, shard_length
from zephon._internal.io.formats.metadata_cache import MetadataCache, file_cache_key
from zephon._internal.io.index import find_and_load_index, warn_missing_index
from zephon._internal.io.index.index_types import (
    ShardIndex,
    ShardInfoDict,
    is_shard_index,
)
from zephon._internal.io.index.shard_index import (
    shard_index_counts,
    shard_index_metadata,
    validate_shard_index,
)
from zephon._internal.io.protocols import RandomAccessShard
from zephon._internal.io.storage import StorageBackend
from zephon._internal.io.suffixes import VORTEX_SUFFIXES
from zephon._internal.io.types import LocalShardRef, ShardLocator
from zephon._internal.utils.thread_utils import configure_vortex_threads
from zephon.types import SamplePayload

if TYPE_CHECKING:
    from zephon._internal.io.catalog import CatalogSet
    from zephon.io.dataset import Dataset
    from zephon.io.options import StoreOptions

try:
    import vortex as _vortex
except ImportError:
    _vortex = None


def _require_vortex() -> ModuleType:
    """Return Vortex with scan export and mapped reads, or explain how to upgrade."""
    # Older releases have no ArrayIterator.to_arrow_array or open(memory_map=...).
    iterator = getattr(_vortex, "ArrayIterator", None)
    if _vortex is None or not hasattr(iterator, "to_arrow_array"):
        raise ImportError(
            "Vortex support requires vortex-data>=0.90.0; "
            + 'install or upgrade with: pip install -U "zephon[vortex]"'
        )
    return _vortex


@dataclass(slots=True)
class _VortexReader:
    """Adapt an existing backend to Vortex's ``ReadBytesAt`` protocol.

    The backend owns path resolution and authentication. Vortex can call
    ``read_at`` concurrently, so its ``read_range`` must be safe across threads.
    """

    storage: StorageBackend
    path: str
    file_size: int
    error: Exception | None = field(default=None, init=False)

    def size(self) -> int:
        """Return the size already obtained during discovery."""
        return self.file_size

    def read_at(self, offset: int, length: int) -> bytes | memoryview:
        """Read a positional range without sharing a mutable seek position."""
        # Some backends (including obstore) reject empty range requests.
        if length == 0:
            return b""
        try:
            return self.storage.read_range(self.path, offset, length=length)
        except Exception as exc:
            # Vortex's native bridge otherwise retains only the error's text.
            self.error = exc
            raise


def _read_vortex_row_count(path: str, storage: StorageBackend, file_size: int) -> int:
    """Read the row count from Vortex metadata through the supplied backend."""
    vortex = _require_vortex()
    reader = _VortexReader(storage=storage, path=path, file_size=file_size)
    try:
        return len(vortex.open_readable(reader, without_segment_cache=True))
    except Exception:
        if reader.error is not None:
            raise reader.error
        raise


@dataclass(frozen=True)
class _VortexMetadata:
    """Footer and Arrow export schema shared across readers of one file."""

    footer: Any
    export_type: Any
    text_only: bool


def _open_vortex_file(
    path: Path,
    metadata_cache: MetadataCache[str, _VortexMetadata],
    segment_cache: Any | None,
    *,
    memory_map: bool = False,
) -> tuple[Any, _VortexMetadata]:
    """Open a reader using the store's footer and segment caches."""
    vortex = _require_vortex()
    key = file_cache_key(path)
    options: dict[str, Any]
    if memory_map:
        # The page cache serves a mapped file, so it needs no segment cache.
        options = {"memory_map": True}
    elif segment_cache is not None:
        options = {"segment_cache": segment_cache, "cache_key": key}
    else:
        options = {"without_segment_cache": True}
    file = None

    def load_metadata() -> _VortexMetadata:
        nonlocal file
        file = vortex.open(str(path), **options)
        pa = require_pyarrow()
        export_type = _list_view_type(file.dtype.to_arrow_type(), pa)
        text_only = pa.types.is_struct(export_type) and all(
            pa.types.is_string(field.type)
            or pa.types.is_large_string(field.type)
            or pa.types.is_string_view(field.type)
            or pa.types.is_binary(field.type)
            or pa.types.is_large_binary(field.type)
            or pa.types.is_binary_view(field.type)
            for field in export_type
        )
        return _VortexMetadata(file.footer, export_type, text_only)

    metadata = metadata_cache.get_or_load(key, load_metadata)
    # Reuse the reader opened on a footer-cache miss.
    if file is None:
        file = vortex.open(str(path), footer=metadata.footer, **options)
    return file, metadata


@contextmanager
def _local_io_errors(path: Path) -> Generator[None, None, None]:
    """Expose filesystem errors for missing or inaccessible shards."""
    try:
        yield
    except RuntimeError as exc:
        # Vortex wraps IO errors in RuntimeError; only path failures are retryable.
        try:
            path.stat()
        except OSError as io_error:
            raise io_error from exc
        raise


class VortexShard(RandomAccessShard):
    """Random access shard backed by a Vortex file."""

    def __init__(
        self,
        path: Path,
        *,
        length: int | None = None,
        metadata_cache: MetadataCache[str, _VortexMetadata] | None = None,
        segment_cache: Any | None = None,
        memory_map: bool = False,
        copy_mapped_arrays: bool = True,
    ) -> None:
        self._path = path
        # Arrays exported from a mapped file can point into the map.
        self._copy_arrays = memory_map and copy_mapped_arrays
        if metadata_cache is None:
            metadata_cache = MetadataCache(0)
        with _local_io_errors(path):
            self._file, metadata = _open_vortex_file(
                path, metadata_cache, segment_cache, memory_map=memory_map
            )
        self._length = length if length is not None else len(self._file)
        self._export_type = metadata.export_type
        self._text_only = metadata.text_only

    def __getitem__(self, index: int) -> "SamplePayload":
        return self.getsamples([index])[0]

    def __len__(self) -> int:
        return self._length

    def close(self) -> None:
        self._file = None
        self._export_type = None
        self._text_only = False

    def getsamples(self, indices: list[int]) -> list["SamplePayload"]:
        """Bulk read rows in request order, preserving duplicate indices."""
        if not indices:
            return []
        for i in indices:
            if i < 0 or i >= self._length:
                raise IndexError(i)
        if self._file is None:
            raise RuntimeError("VortexShard has been closed")

        # Vortex scans require strictly increasing indices, even when callers
        # request rows out of order or more than once.
        positions: Iterable[int]
        if all(a < b for a, b in zip(indices, indices[1:])):
            sorted_unique = indices
            positions = range(len(indices))
        else:
            sorted_unique = sorted(set(indices))
            index_to_pos = {idx: pos for pos, idx in enumerate(sorted_unique)}
            positions = map(index_to_pos.__getitem__, indices)

        # Native ranges avoid converting Python index lists through Arrow.
        contiguous = sorted_unique[-1] - sorted_unique[0] + 1 == len(sorted_unique)
        selected = (
            range(sorted_unique[0], sorted_unique[-1] + 1)
            if contiguous
            else sorted_unique
        )
        with _local_io_errors(self._path):
            # TODO(MaxiBoether): Follow up upstream on retained-reader point-read
            # setup costs. Reproduction and baseline live in
            # our internal dataloader arena.
            scan = self._file.scan(indices=_require_vortex().array(selected))

            if self._text_only and len(sorted_unique) == 1:
                batch = scan.read_all()

                # Scalar access avoids exporting a whole string dictionary.
                row = batch.scalar_at(0).as_py()
                if row is not None:
                    return samples_from_columns(
                        {name: [value] for name, value in row.items()}, positions
                    )
                # Null structs need Arrow's per-field null conversion.
                # Vortex's writer rejects nullable root structs; keep this
                # guard for native arrays supplied by other readers or writers.
                arrow_array = batch.to_arrow_array(arrow_type=self._export_type)
            else:
                # Unlike read_all().to_arrow_array(), this iterator method reads
                # and exports under one GIL release.
                #
                # Combine scattered results to reduce per-chunk export overhead.
                # Preserve contiguous results' chunks to avoid concatenation copies.
                arrow_array = scan.to_arrow_array(
                    arrow_type=self._export_type, combine_chunks=not contiguous
                )

        samples = arrow_array_to_samples(arrow_array, positions)
        if self._copy_arrays:
            # A view into the map keeps the whole file on disk after the shard
            # cache evicts it, and the cache no longer counts that space.
            return copy_array_views(samples)
        return samples


def _list_view_type(kind: Any, pa: Any) -> Any:
    """Use ListView for variable-length lists, preserving fields and fixed shapes."""
    if pa.types.is_struct(kind):
        return pa.struct(
            [field.with_type(_list_view_type(field.type, pa)) for field in kind]
        )
    if pa.types.is_list(kind) or pa.types.is_large_list(kind):
        child = kind.value_field.with_type(_list_view_type(kind.value_type, pa))
        return (
            pa.list_view(child) if pa.types.is_list(kind) else pa.large_list_view(child)
        )
    if pa.types.is_fixed_size_list(kind):
        return pa.list_(
            kind.value_field.with_type(_list_view_type(kind.value_type, pa)),
            kind.list_size,
        )
    return kind


class VortexShardOpener:
    """Share footer and segment caches across a store's Vortex readers."""

    def __init__(self, options: "StoreOptions") -> None:
        vortex = _require_vortex()
        configure_vortex_threads(vortex, options.vortex)
        configure_pyarrow(options.arrow)
        self._metadata_cache = MetadataCache[str, _VortexMetadata](
            options.metadata_cache_entries
        )
        self._memory_map = options.vortex.memory_map
        self._safe_mmap = options.vortex.safe_mmap
        self._segment_cache = (
            vortex.SegmentCache(options.vortex.segment_cache_bytes)
            if options.vortex.segment_cache_bytes and not self._memory_map
            else None
        )

    def open_shard(
        self, locator: ShardLocator, local_ref: LocalShardRef
    ) -> RandomAccessShard:
        """Open a shard with this store's caches."""
        return VortexShard(
            local_ref.raw.path,
            length=shard_length(local_ref),
            metadata_cache=self._metadata_cache,
            segment_cache=self._segment_cache,
            memory_map=self._memory_map,
            copy_mapped_arrays=self._safe_mmap,
        )

    def close(self) -> None:
        """Clear the store's Vortex caches."""
        self._metadata_cache.clear()
        if self._segment_cache is not None:
            self._segment_cache.clear()


class VortexFormat(FormatHandler):
    """Format handler for Vortex datasets."""

    kind = "vortex"

    @contextmanager
    def create_opener(
        self,
        catalog_set: "CatalogSet | None",
        options: "StoreOptions",
        storage: StorageBackend,
    ) -> Generator[ShardOpener, None, None]:
        """Provide a store-scoped opener and clear its caches on exit."""
        opener = VortexShardOpener(options)
        try:
            yield opener
        finally:
            opener.close()

    def _load_index(self, path: str, storage: StorageBackend) -> ShardIndex | None:
        index = find_and_load_index(path, storage)
        if not is_shard_index(index):
            return None
        validate_shard_index(index)
        for i, shard in enumerate(index["shards"]):
            if not shard["basename"].endswith(VORTEX_SUFFIXES):
                raise ValueError(f"Invalid Vortex index basename for shard {i}")
            length = shard.get("extra", {}).get("length", shard["num_rows"])
            if type(length) is not int or length != shard["num_rows"]:
                raise ValueError(f"Inconsistent Vortex index length for shard {i}")
        return index

    def _index(self, path: str, storage: StorageBackend) -> ShardIndex:
        index = self._load_index(path, storage)
        return self._scan_files(path, storage) if index is None else index

    def discover(
        self, path: str, storage: StorageBackend
    ) -> tuple[Mapping[int, int], Mapping[int, Mapping[str, Any]]]:
        """Read the index, or inspect each shard's metadata."""
        return shard_index_metadata(self._index(path, storage))

    def discover_counts(
        self, path: str, storage: StorageBackend
    ) -> tuple[np.ndarray, np.ndarray]:
        """Read counts without constructing locator metadata."""
        return shard_index_counts(self._index(path, storage))

    def _scan_files(self, path: str, storage: StorageBackend) -> ShardIndex:
        _require_vortex()
        entries = sorted(
            name for name in storage.listdir(path) if name.endswith(VORTEX_SUFFIXES)
        )
        if not entries:
            raise ValueError(f"No .vortex shards found under {path}")
        warn_missing_index(path, self.kind, num_shards=len(entries))

        def read_metadata(name: str) -> ShardInfoDict:
            full = posixpath.join(path, name)
            try:
                size = int(storage.stat(full)["size"])
                count = _read_vortex_row_count(full, storage, size)
                return ShardInfoDict(
                    basename=name, bytes=size, num_rows=count, hashes={}, extra={}
                )
            except Exception as exc:
                raise ValueError(f"Failed to read Vortex shard {full}: {exc}") from exc

        with ThreadPoolExecutor(
            max_workers=min(32, (len(entries) + 4) // 5)
        ) as executor:
            shards = list(executor.map(read_metadata, entries))
        return ShardIndex(format_version=1, shards=shards)

    def build_locators(self, dataset: "Dataset") -> Mapping[int, ShardLocator]:
        """Build locators from discovered shard metadata."""
        return build_file_locators(dataset, format_kind=self.kind)

    def open_shard(
        self, locator: ShardLocator, local_ref: LocalShardRef
    ) -> RandomAccessShard:
        """Open a Vortex shard for random access reading."""
        return VortexShard(local_ref.raw.path, length=shard_length(local_ref))


register_format(VortexFormat())

__all__ = ["VortexFormat", "VortexShard"]
