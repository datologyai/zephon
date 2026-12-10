"""User-facing dataset descriptors and detectors."""

from __future__ import annotations

import urllib.parse
from _thread import LockType
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from zephon._internal.io.catalog import (
    DatasetHeader as _DatasetHeader,
)
from zephon._internal.io.catalog import (
    ShardCatalogHandle as _ShardCatalogHandle,
)
from zephon._internal.io.formats import (
    ensure_builtin_formats as _ensure_builtin_formats,
)
from zephon._internal.io.formats.base import (
    FormatHandler as _FormatHandler,
)
from zephon._internal.io.formats.base import (
    get_format as _get_format,
)
from zephon._internal.io.formats.lance_support.manifest import (
    is_lance_dataset as _is_lance_dataset,
)
from zephon._internal.io.formats.lance_support.manifest import (
    is_manifest_path as _is_lance_manifest,
)
from zephon._internal.io.index import find_and_load_index as _find_and_load_index
from zephon._internal.io.index.index_types import IndexData as _IndexData
from zephon._internal.io.storage import (
    RouterStorageBackend as _RouterStorageBackend,
)
from zephon._internal.io.storage import (
    StorageBackend as _StorageBackend,
)
from zephon._internal.io.suffixes import detect_format as _detect_format
from zephon._internal.io.suffixes import format_of as _format_of
from zephon._internal.utils.fork_safety import new_discovery_lock
from zephon.io.memory import InMemoryShard


@dataclass(frozen=True)
class _DatasetMetadata:
    backend: Mapping[str, object]
    path: str | None
    # File-backed discovery supplies a handle to the node-local shard catalog.
    handle: _ShardCatalogHandle | None = field(default=None, compare=False)
    # The driver plans with these arrays before the full catalog exists. Pickling a
    # resolved dataset omits them. Workers map the catalog arrays or derive IDs and
    # counts from their in-memory shards on each read.
    ids: np.ndarray | None = field(default=None, compare=False, repr=False)
    counts: np.ndarray | None = field(default=None, compare=False, repr=False)

    def inmem_shards(self) -> Mapping[int, InMemoryShard]:
        shards = self.backend.get("shards")
        assert self.backend.get("kind") == "inmem" and isinstance(shards, Mapping)
        return shards

    @classmethod
    def from_catalog(
        cls,
        handle: _ShardCatalogHandle,
        ids: np.ndarray | None = None,
        counts: np.ndarray | None = None,
    ) -> _DatasetMetadata:
        header = handle.dataset
        return cls(
            {"kind": header.format, "path": header.root},
            header.path,
            handle,
            ids,
            counts,
        )


class _DatasetFields:
    """Provide lazy properties for the fields of the frozen Dataset dataclass.

    Dataset inherits these properties and caches discovered metadata in this process.
    """

    _source: tuple[str, str | None] | None = None
    _metadata: _DatasetMetadata | None = None
    _lock: LockType | None = None

    def _resolve(self) -> _DatasetMetadata:
        raise NotImplementedError

    @property
    def backend(self) -> Mapping[str, object]:
        """Resolved backend configuration, discovering file-backed sources on demand."""
        return self._resolve().backend

    @property
    def path(self) -> str | None:
        """Resolved and version-pinned path for a file-backed source."""
        return self._resolve().path

    @property
    def _catalog_handle(self) -> _ShardCatalogHandle | None:
        return self._resolve().handle

    @property
    def _ids(self) -> np.ndarray | None:
        return self._resolve().ids

    @property
    def _counts(self) -> np.ndarray | None:
        return self._resolve().counts


@dataclass(frozen=True, init=False, repr=False)
class Dataset(_DatasetFields):
    """Descriptor for a dataset with index and backend info.

    Instances are created via ``from_path`` (file-backed) or ``from_dict``
    (in-memory/testing). They always provide:

    - ``name``: a user-facing identifier used in mixtures
    - ``backend``: opaque metadata that lets FetchOp build a reader later
    - ``path``: resolved dataset path if file-backed, otherwise ``None``

    File-backed datasets also carry a few-KB handle to the node-local shard
    catalog after discovery; this is what travels in ctx, not
    ``shard_meta``.

    Shard counts are not stored as a mapping; read them via :meth:`ids` /
    :meth:`counts` / :meth:`total` / :meth:`max_count` / :meth:`shard_count`.

    Backend kinds used by the internal store builder:

    - ``litdata``/``mds``/``jsonl``/``parquet``/``vortex``/``array_record``/``lance``:
      ``kind`` and ``path`` (no per-shard ``shards`` graph — that lives in the catalog now)
    - ``inmem``: ``kind`` and ``shards`` (``dict[int, InMemoryShard]``)

    Note: this class does not expose any method to fetch rows; IO is delegated
    to an internal shard store owned by the FetchOp.
    """

    # field() leaves the inherited metadata properties in place while preserving
    # the public dataclass layout, including equality, hash and dataclasses.replace.
    name: str
    backend: Mapping[str, object] = field()
    path: str | None = field()
    _catalog_handle: _ShardCatalogHandle | None = field(kw_only=True, compare=False)
    _ids: np.ndarray | None = field(compare=False, repr=False)
    _counts: np.ndarray | None = field(compare=False, repr=False)

    def _resolve(self) -> _DatasetMetadata:
        metadata = self._metadata
        if metadata is None:
            assert self._lock is not None
            with self._lock:
                metadata = self._metadata
                if metadata is None:
                    assert self._source is not None
                    metadata = _discover(self.name, *self._source)
                    object.__setattr__(self, "_metadata", metadata)
        return metadata

    def _source_path(self) -> str | None:
        """Return a location for routing without triggering discovery."""
        return self._source[0] if self._source is not None else self.path

    def _needs_catalog_pin(self) -> bool:
        metadata = self._metadata
        return metadata is None or (
            metadata.handle is not None and metadata.handle.fingerprint is None
        )

    def _pin_catalog(self, handle: _ShardCatalogHandle, directory: Path) -> None:
        """Attach the producing process's catalog locally before publishing its handle."""
        assert handle.fingerprint is not None and self._lock is not None
        with self._lock:
            current = self._metadata
            if current is not None and (
                current.handle is None
                or current.handle.dataset != handle.dataset
                or current.handle.fingerprint not in (None, handle.fingerprint)
            ):
                raise RuntimeError(
                    f"Dataset {self.name!r} changed during catalog discovery."
                )
            catalog = handle.attach_locally(directory)
            if catalog is None:
                raise FileNotFoundError(
                    f"Discovery finished for {self.name!r}, but its catalog "
                    f"{handle.fingerprint} could not be opened in {directory}"
                )
            if current is not None and (
                (
                    current.ids is not None
                    and not np.array_equal(current.ids, catalog.ids())
                )
                or (
                    current.counts is not None
                    and not np.array_equal(current.counts, catalog.num_rows())
                )
            ):
                raise RuntimeError(
                    f"Dataset {self.name!r} changed during catalog discovery. "
                    "The catalog's shard IDs or row counts differ from the cached metadata."
                )
            # Counts come from the same pinned catalog as the process that finalized it.
            object.__setattr__(self, "_metadata", _DatasetMetadata.from_catalog(handle))

    def __repr__(self) -> str:
        metadata = self._metadata
        if metadata is not None:
            path = metadata.path
        else:
            path = self._source[0] if self._source is not None else None
        return f"Dataset(name={self.name!r}, path={path!r})"

    def __init__(
        self,
        name: str,
        backend: Mapping[str, object],
        path: str | None = None,
        _ids: np.ndarray | None = None,
        _counts: np.ndarray | None = None,
        *,
        _catalog_handle: _ShardCatalogHandle | None = None,
    ) -> None:
        # dataclasses.replace supplies the handle with the other fields. Only
        # copies of the same file-backed source can share its catalog.
        if _catalog_handle is not None:
            header = _catalog_handle.dataset
            if (header.format, header.root, header.path) != (
                backend.get("kind"),
                backend.get("path"),
                path,
            ):
                _catalog_handle = None
            elif header.name != name:
                _catalog_handle = replace(
                    _catalog_handle, dataset=replace(header, name=name)
                )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "_lock", new_discovery_lock())
        object.__setattr__(
            self,
            "_metadata",
            _DatasetMetadata(backend, path, _catalog_handle, _ids, _counts),
        )

    def ids(self) -> np.ndarray:
        """Return the sorted shard ids as an ``int64`` array."""
        metadata = self._resolve()
        if metadata.ids is not None:
            return metadata.ids
        if metadata.handle is not None:
            return metadata.handle.ensure_attached().ids()
        return _inmem_ids_counts(metadata.inmem_shards())[0]

    def counts(self) -> np.ndarray:
        """Return per-shard sample counts (``int64``), aligned with :meth:`ids`."""
        metadata = self._resolve()
        if metadata.counts is not None:
            return metadata.counts
        if metadata.handle is not None:
            return metadata.handle.ensure_attached().num_rows()
        return _inmem_ids_counts(metadata.inmem_shards())[1]

    def raw_bytes(self) -> np.ndarray:
        """Return per-shard byte sizes (``int64``), aligned with :meth:`ids`.

        File-backed datasets read the catalog's on-disk shard sizes; in-memory
        shards size their resident payloads lazily (:attr:`InMemoryShard.raw_bytes`).
        """
        metadata = self._resolve()
        if metadata.handle is not None:
            return metadata.handle.ensure_attached().raw_bytes()
        shards = metadata.inmem_shards()
        return np.array([shards[i].raw_bytes for i in sorted(shards)], dtype=np.int64)

    def total(self) -> int:
        """Total sample count across all shards."""
        return int(self.counts().sum())

    def max_count(self) -> int:
        """Largest single-shard sample count (0 when empty)."""
        return int(self.counts().max(initial=0))

    def shard_count(self) -> int:
        """Number of shards."""
        return self.ids().size

    def __len__(self) -> int:
        return self.total()

    def __getstate__(self) -> dict[str, object]:
        metadata = self._metadata
        if metadata is None:
            return {"name": self.name, "_source": self._source}
        # Workers recover IDs and counts from the catalog or the in-memory shards.
        return {
            "name": self.name,
            "backend": metadata.backend,
            "path": metadata.path,
            "_catalog_handle": metadata.handle,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Rebuild the descriptor without performing discovery."""
        object.__setattr__(self, "name", state["name"])
        object.__setattr__(self, "_lock", new_discovery_lock())
        if "_source" in state:
            # Undiscovered file-backed dataset: keep (path, format) for first access.
            object.__setattr__(self, "_source", state["_source"])
            return

        # Resolved dataset: the handle locates a file-backed catalog, or the
        # in-memory backend carries the shards themselves.
        metadata = _DatasetMetadata(
            state["backend"], state.get("path"), state.get("_catalog_handle")
        )
        object.__setattr__(self, "_metadata", metadata)

    def __deepcopy__(self, memo: dict[int, Any]) -> "Dataset":
        # Share, don't copy: a base-WorkSource deepcopy-clone must not duplicate
        # the (immutable) handle and count arrays.
        memo[id(self)] = self
        return self

    @classmethod
    def from_path(cls, name: str, path: str, *, fmt: str | None = None) -> "Dataset":
        """Construct a file-backed dataset descriptor.

        Store the location without reading it. Pipeline startup (or the first
        explicit metadata access, including len(dataset)) resolves and pins the
        source. Missing paths and invalid formats are reported at that point.

        Discovery retains only the shard IDs and row counts the work source needs
        for planning. The engine builds the full shard catalog once per node, or
        the store builder finalizes it on demand when used without an engine.

        Args:
            name: Logical dataset name used in mixtures and debugging.
            path: Filesystem directory containing the dataset.
            fmt: Optional explicit format. When ``None``, auto-detects.

        Supported formats:

        - ``litdata`` directories containing ``index.json`` structured with
          ``config`` and ``chunks``
        - ``mds`` directories containing ``index.json`` structured with
          ``shards``
        - ``jsonl`` directories where ``*.jsonl`` files act as shards, with an
          optional Zephon ``index.json`` for fast discovery
        - ``array_record`` directories where ``*.array_record`` files act as
          shards, with an optional Zephon ``index.json`` for fast discovery.
          Each sample is the record's bytes; use ``Pipeline.map_transform``
          to decode them with the serializer used when writing the dataset.
        - ``lance`` dataset directories, one shard per fragment. Discovery pins
          the dataset to its latest version and ``path`` becomes that version's
          manifest; pass a ``_versions/*.manifest`` path to pin an earlier one.

        Special URI schemes:

        - ``hf://org/name[@rev]/[config/]split`` is served through the
          HuggingFace backend: the split's uploaded files when their format is
          readable, else HuggingFace's Parquet conversion when it is complete
          and built from the requested commit. ``fmt`` picks the source in that
          format; appending ``~original`` or ``~parquet`` to the revision
          (``hf://org/name@~parquet/split``) forces one. A partial conversion is
          used only with ``ZEPHON_HF_ALLOW_PARTIAL=1``. Uploaded files are read
          as stored: the dataset card's reader options and ``features`` casting
          are not applied. The dataset's ``path`` becomes a URI pinned to the
          resolved commit, source and config.

        Returns:
            Dataset: a descriptor for later discovery.

        Discovery raises FileNotFoundError for a missing path and ValueError for
        an invalid dataset directory or unsupported format.
        """
        # Anchor relative paths at construction so changing directory preserves the source.
        source = path if "://" in path else str(Path(path).absolute())
        dataset = object.__new__(cls)
        dataset.__setstate__({"name": name, "_source": (source, fmt)})
        return dataset

    @classmethod
    def from_dict(cls, name: str, shards: Mapping[int, InMemoryShard]) -> "Dataset":
        """Construct an in-memory dataset descriptor."""
        norm = {int(sid): shard for sid, shard in shards.items()}
        backend: Mapping[str, object] = {"kind": "inmem", "shards": norm}
        ids, counts = _inmem_ids_counts(norm)
        return cls(name=name, backend=backend, path=None, _ids=ids, _counts=counts)


def _discover(name: str, path: str, fmt: str | None) -> _DatasetMetadata:
    url = urllib.parse.urlparse(path)
    is_remote = bool(url.scheme)

    root_path: Path | None = None
    if not is_remote:
        root_path = Path(path)
        if not root_path.exists():
            raise FileNotFoundError(f"Dataset path does not exist: {root_path}")
        # A Lance manifest is the one file that names a dataset root: it
        # pins a version.
        if not root_path.is_dir() and not _is_lance_manifest(str(root_path)):
            raise ValueError(f"Dataset path must be a directory: {root_path}")
        root_path = root_path.resolve()
        root_str = str(root_path)
    else:
        root_str = path.rstrip("/") or path

    storage = _RouterStorageBackend()
    root_str = storage.canonical_root(root_str, fmt=fmt)
    kind = fmt
    if kind is None:
        kind = _auto_detect_format(storage, root_str, root_path)
    if kind is None:
        raise ValueError(f"Unsupported dataset format at path: {root_str}")

    _ensure_builtin_formats(required={kind})
    handler = _get_format(kind)
    root_str = handler.resolve_root(root_str, storage)
    ids, counts = _discover_counts(handler, root_str, storage)
    # ids()/counts() hand these arrays out shared (the work-source cursor
    # gathers from them in place); freeze them so an in-place edit fails loud.
    ids.setflags(write=False)
    counts.setflags(write=False)

    header = _DatasetHeader(name=name, root=root_str, format=kind, path=root_str)
    handle = _ShardCatalogHandle(dataset=header)
    return _DatasetMetadata.from_catalog(handle, ids, counts)


def _inmem_ids_counts(
    shards: Mapping[int, InMemoryShard],
) -> tuple[np.ndarray, np.ndarray]:
    """Derive aligned ``(ids, counts)`` from resident in-memory shards."""
    ids = np.array(sorted(int(k) for k in shards), dtype=np.int64)
    counts = np.array([len(shards[int(i)]) for i in ids], dtype=np.int64)
    # Handed out shared (same contract as the from_path arrays): freeze them.
    ids.setflags(write=False)
    counts.setflags(write=False)
    return ids, counts


def _discover_counts(
    handler: _FormatHandler, path: str, storage: _StorageBackend
) -> tuple[np.ndarray, np.ndarray]:
    """Obtain ``(ids, counts)`` without materializing per-shard ``shard_meta``.

    ``FormatHandler.discover_counts`` gives index formats a metadata-only fast
    path; the protocol default runs the full ``discover()`` and keeps only the
    counts, so the heavy graph is at most transiently built, never retained.
    Results are normalized to ``int64`` arrays.
    """
    ids, counts = handler.discover_counts(path, storage)
    return np.asarray(ids, dtype=np.int64), np.asarray(counts, dtype=np.int64)


__all__ = ["Dataset"]


def _auto_detect_format(
    storage: _RouterStorageBackend, root_str: str, root_path: Path | None
) -> str | None:
    if _is_lance_manifest(root_str):
        return "lance"
    result = _find_and_load_index(root_str, storage)
    if result is not None:
        return _classify_index_payload(result)

    if root_path is not None:
        entries = [p.name for p in root_path.iterdir() if p.is_file()]
    else:
        try:
            entries = storage.listdir(root_str)
        except Exception:
            entries = []

    detected = _detect_format(entries)
    # A Lance dataset directory holds only subdirectories, so nothing above it
    # matches; probe for its version directory last.
    if detected is None and _is_lance_dataset(storage, root_str):
        return "lance"
    return detected


def _classify_index_payload(data: _IndexData) -> str:
    if isinstance(data, dict):
        if "chunks" in data and "config" in data:
            return "litdata"
        if "shards" in data:
            # Could be MDS, JSONL, Parquet, Vortex, or ArrayRecord index.
            # Check if shards have Parquet-specific fields in extra
            shards = data.get("shards", [])
            if shards:
                first_shard = shards[0] if isinstance(shards, list) else shards.get(0)
                if isinstance(first_shard, dict):
                    extra = first_shard.get("extra", {})
                    if isinstance(extra, dict) and "row_groups" in extra:
                        return "parquet"
                    # Zephon-built indexes name the data file; MDS shards
                    # (``*.mds``) match no auto-detected suffix.
                    basename = first_shard.get("basename")
                    kind = _format_of(basename) if isinstance(basename, str) else None
                    if kind is not None:
                        return kind
            return "mds"
    return "mds"
