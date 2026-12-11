from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator
from unittest.mock import Mock

import numpy as np
import pytest

from tests._catalog_helpers import catalog_set_from_locators
from tests.helpers.storage import MemoryStorage
from zephon._internal.io.catalog import CatalogSet, clear_registry, set_catalog_dir
from zephon._internal.io.formats.base import ShardOpener
from zephon._internal.io.formats.jsonl import JsonlFormat
from zephon._internal.io.resolvers.cache.manager import CacheManager
from zephon._internal.io.resolvers.direct import DirectResolver
from zephon._internal.io.storage import RouterStorageBackend, StorageBackend
from zephon._internal.io.storage.local import LocalFSBackend
from zephon._internal.io.stores import multi as multi_store
from zephon._internal.io.stores.file_backed import FileBackedDatasetShardView
from zephon._internal.io.stores.multi import (
    build_catalog_set,
    build_multi_dataset_store,
    build_resolver,
    build_resolver_with_locators,
    finalize_dataset_catalogs,
    has_cacheable_dataset,
    validate_store_cache_disk_space,
)
from zephon._internal.io.stores.registry import DatasetStoreRegistry
from zephon._internal.io.types import ShardFile, ShardLocator
from zephon._internal.utils import fork_safety
from zephon._internal.utils.disk import InsufficientCacheSpaceError
from zephon.io import InMemoryShard
from zephon.io.dataset import Dataset
from zephon.io.options import (
    CacheOptions,
    ParquetOptions,
    ParquetRGCacheOptions,
    StoreOptions,
)

GiB = 1024**3


def _mk_jsonl_dataset(tmp_path: Path, *, name: str = "demo") -> Dataset:
    tmp_path.mkdir(parents=True, exist_ok=True)
    f0 = tmp_path / "s0.jsonl"
    f1 = tmp_path / "s1.jsonl"
    f0.write_text('{"a": 1}\n{"a": 2}\n', encoding="utf-8")
    f1.write_text('{"a": 3}\n', encoding="utf-8")
    return Dataset.from_path(name, str(tmp_path))


def test_build_multi_dataset_store_inmem_only() -> None:
    ds = Dataset.from_dict("mem", {0: InMemoryShard([{"x": 1}])})
    store = build_multi_dataset_store({7: ds})
    assert isinstance(store, DatasetStoreRegistry)
    view = store.for_dataset(7)
    # opening inmem shard returns the same shard object
    shard, reused = view.open(0)
    assert reused is True
    assert len(shard) == 1


def test_build_multi_dataset_store_file_backed_resolvers(tmp_path: Path) -> None:
    ds = _mk_jsonl_dataset(tmp_path)

    # No cache -> DirectResolver
    store = build_multi_dataset_store(
        {0: ds}, options=StoreOptions(cache=CacheOptions(enabled=False))
    )
    view = store.for_dataset(0)
    assert isinstance(view, FileBackedDatasetShardView)
    assert isinstance(getattr(view, "_resolver"), DirectResolver)

    # With cache -> CacheManager
    store_cached = build_multi_dataset_store(
        {0: ds}, options=StoreOptions(cache=CacheOptions(enabled=True, root=tmp_path))
    )
    view_cached = store_cached.for_dataset(0)
    assert isinstance(view_cached, FileBackedDatasetShardView)
    assert isinstance(getattr(view_cached, "_resolver"), CacheManager)


def test_build_multi_dataset_store_unknown_backend_kind_raises(tmp_path: Path) -> None:
    ds = Dataset(name="x", backend={"kind": "unknown"}, path=str(tmp_path))
    with pytest.raises(ValueError):
        _ = build_multi_dataset_store({0: ds})


@pytest.mark.parametrize(
    "root", ["s3://bucket/data", "gs://bucket/data", "hf://datasets/org/repo"]
)
@pytest.mark.parametrize("explicit_storage", [False, True])
@pytest.mark.parametrize("disable_explicitly", [False, True])
def test_remote_root_requires_shard_cache(
    tmp_path: Path, root: str, explicit_storage: bool, disable_explicitly: bool
) -> None:
    # Include a local dataset first: every catalog root must be checked.
    catalogs = catalog_set_from_locators(
        [
            ShardLocator(
                dataset=name,
                shard_id=0,
                format="jsonl",
                root=path,
                raw=ShardFile("data.jsonl", 2, {}),
            )
            for name, path in (("local", str(tmp_path)), ("remote", root))
        ],
        tmp_path / "catalogs",
    )
    storage = MemoryStorage(root, {}) if explicit_storage else None

    with pytest.raises(ValueError, match=r"set cache\.enabled=True") as exc:
        build_resolver(
            catalogs,
            options=(
                StoreOptions(cache=CacheOptions(enabled=False))
                if disable_explicitly
                else None
            ),
            storage=storage,
        )
    assert root in str(exc.value)


def test_nonlocal_storage_requires_shard_cache() -> None:
    with pytest.raises(ValueError, match=r"set cache\.enabled=True"):
        build_resolver(
            None,
            options=StoreOptions(cache=CacheOptions(enabled=False)),
            storage=RouterStorageBackend(),
        )


def test_remote_shard_downloads_with_explicit_cache_root(tmp_path: Path) -> None:
    class DownloadStorage(MemoryStorage):
        def exists(self, path: str) -> bool:
            return path in self.files

        def download(self, src: str, dst: str, timeout: float | None = None) -> None:
            Path(dst).write_bytes(self.files[src])

    root = "s3://bucket/data"
    data = b'{"text": "hello"}\n'
    locator = ShardLocator(
        dataset="remote",
        shard_id=0,
        format="jsonl",
        root=root,
        raw=ShardFile("data.jsonl", len(data), {}),
    )
    catalogs = catalog_set_from_locators([locator], tmp_path / "catalogs")
    cache_root = tmp_path / "cache"
    resolver = build_resolver(
        catalogs,
        options=StoreOptions(cache=CacheOptions(root=cache_root, limit_bytes=1 << 20)),
        storage=DownloadStorage(root, {"data.jsonl": data}),
    )
    try:
        resolved = resolver.resolve(locator)
        assert resolved.raw.path.read_bytes() == data
        assert resolved.raw.path.is_relative_to(cache_root)
    finally:
        resolver.close()


def test_build_multi_dataset_store_mixed_inmem_and_file_backed(tmp_path: Path) -> None:
    file_ds = _mk_jsonl_dataset(tmp_path)
    mem_ds = Dataset.from_dict("mem", {0: InMemoryShard([{"x": 1}])})
    store = build_multi_dataset_store({0: file_ds, 1: mem_ds})

    file_view = store.for_dataset(0)
    assert isinstance(file_view, FileBackedDatasetShardView)
    shard, reused = file_view.open(0)
    assert reused is False
    assert len(shard) == 2  # length served from the catalog's num_rows column

    mem_shard, mem_reused = store.for_dataset(1).open(0)
    assert mem_reused is True
    assert len(mem_shard) == 1


def test_finalize_dataset_catalogs_bakes_fingerprints(tmp_path: Path) -> None:
    ds = _mk_jsonl_dataset(tmp_path)
    handle = ds._catalog_handle
    assert handle is not None
    assert handle.fingerprint is None

    options = StoreOptions.from_any({"cache": {"root": str(tmp_path / "cache")}})
    directory = finalize_dataset_catalogs({0: ds}, options)
    assert directory.is_absolute()
    clear_registry()  # Reopen from disk, as a spawned trainer would.
    assert handle.attach_locally(directory) is not None
    baked = handle.fingerprint
    assert baked is not None

    # Idempotent: a second call (e.g. another rank on the node) keeps the bake.
    finalize_dataset_catalogs({0: ds}, StoreOptions())
    assert handle.fingerprint == baked


def test_finalize_dataset_catalogs_skips_inmem() -> None:
    ds = Dataset.from_dict("mem", {0: InMemoryShard([{"x": 1}])})
    finalize_dataset_catalogs({0: ds})  # no handle -> nothing to build
    assert ds._catalog_handle is None


def test_build_catalog_set_cross_checks_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A discover_counts()/discover() divergence must fail loud, not mis-map."""
    ds = _mk_jsonl_dataset(tmp_path)
    monkeypatch.setattr(
        JsonlFormat,
        "discover_counts",
        lambda *args: (np.array([0, 1]), np.array([99, 99])),
    )
    with pytest.raises(RuntimeError, match="disagrees with count-only"):
        build_catalog_set({0: ds})


def test_catalog_locators_lazy_map(tmp_path: Path) -> None:
    ds = _mk_jsonl_dataset(tmp_path)
    _resolver, locators = build_resolver_with_locators(
        {3: ds}, options=StoreOptions(cache=CacheOptions(enabled=False))
    )

    assert len(locators) == 2
    assert set(locators) == {(3, 0), (3, 1)}

    loc = locators[(3, 0)]
    assert loc.dataset == "demo"
    assert loc.shard_id == 0
    assert loc.raw.basename.endswith("s0.jsonl")

    # Misses: unknown shard in a known dataset, and unknown dataset.
    assert locators.get((3, 99)) is None
    assert locators.get((9, 0)) is None
    with pytest.raises(KeyError):
        _ = locators[(3, 99)]


def test_cache_manager_blocks_on_insufficient_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Fresh cache (existing=0): the limit must fit in free space alone, and
    # 10GiB free < 50GiB limit, so CacheManager construction fails fast.
    ds = _mk_jsonl_dataset(tmp_path)
    monkeypatch.setattr(
        "zephon._internal.utils.disk.device_space", lambda path: (100 * GiB, 10 * GiB)
    )
    with pytest.raises(InsufficientCacheSpaceError):
        build_multi_dataset_store(
            {0: ds},
            options=StoreOptions(
                cache=CacheOptions(
                    enabled=True, root=tmp_path / "cache", limit_bytes=50 * GiB
                )
            ),
        )


def test_inmem_only_skips_disk_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # In-memory only: no CacheManager is built, so the disk check never runs —
    # even with the device reported nearly full.
    monkeypatch.setattr(
        "zephon._internal.utils.disk.device_space", lambda path: (100 * GiB, 1 * GiB)
    )
    ds = Dataset.from_dict("mem", {0: InMemoryShard([{"x": 1}])})
    store = build_multi_dataset_store(
        {0: ds},
        options=StoreOptions(cache=CacheOptions(enabled=True, limit_bytes=50 * GiB)),
    )
    _shard, reused = store.for_dataset(0).open(0)
    assert reused is True


def test_store_preflight_combines_derived_rg_limit_on_shared_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "zephon._internal.utils.disk.device_space", lambda path: (100 * GiB, 10 * GiB)
    )
    dataset = Dataset(name="pq", backend={"kind": "parquet"}, path="/data")
    options = StoreOptions(
        cache=CacheOptions(
            enabled=True,
            root=tmp_path / "cache",
            limit_bytes=8 * GiB,
        )
    )

    assert options.resolved_parquet_rg_cache().limit_bytes == 4 * GiB
    with pytest.raises(InsufficientCacheSpaceError):
        validate_store_cache_disk_space({0: dataset}, options)


def test_decoded_only_preflight_never_probes_raw_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    probed: list[Path] = []
    monkeypatch.setattr(
        "zephon._internal.utils.disk.device_id",
        lambda path: probed.append(Path(path)) or 1,
    )
    monkeypatch.setattr(
        "zephon._internal.utils.disk.device_space", lambda path: (100 * GiB, 10 * GiB)
    )
    dataset = Dataset(name="pq", backend={"kind": "parquet"}, path="/data")
    options = StoreOptions(
        parquet=ParquetOptions(
            rg_cache=ParquetRGCacheOptions(
                enabled=True,
                root=tmp_path / "decoded",
                limit_bytes=4 * GiB,
            )
        )
    )

    validate_store_cache_disk_space({0: dataset}, options)
    assert probed == [options.parquet.rg_cache.root]


def test_has_cacheable_dataset(tmp_path: Path) -> None:
    inmem = Dataset.from_dict("mem", {0: InMemoryShard([{"x": 1}])})
    file_backed = _mk_jsonl_dataset(tmp_path)
    assert has_cacheable_dataset({}) is False
    assert has_cacheable_dataset({0: inmem}) is False
    assert has_cacheable_dataset({0: inmem, 1: file_backed}) is True


def test_jsonl_store_ignores_parquet_cache_root(tmp_path: Path) -> None:
    ds = _mk_jsonl_dataset(tmp_path / "dataset")
    raw_root = tmp_path / "raw-cache"
    # Overlap validation is intentionally Parquet-only: JSONL never opens the
    # decoded row-group cache.
    store = build_multi_dataset_store(
        {0: ds},
        options=StoreOptions(
            cache=CacheOptions(enabled=True, root=raw_root),
            parquet=ParquetOptions(
                rg_cache=ParquetRGCacheOptions(root=raw_root / "custom-child")
            ),
        ),
    )
    store.close()


@pytest.fixture
def opener_dependencies(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock, Mock]:
    """Isolate store construction from catalogs, storage, and shard readers."""
    catalog_set = Mock(spec=CatalogSet)
    resolver = Mock(spec=CacheManager)
    views = Mock(side_effect=lambda **kwargs: Mock(spec=FileBackedDatasetShardView))
    monkeypatch.setattr(multi_store, "build_catalog_set", lambda datasets: catalog_set)
    monkeypatch.setattr(multi_store, "build_resolver", lambda *args, **kwargs: resolver)
    monkeypatch.setattr(multi_store, "FileBackedDatasetShardView", views)
    return catalog_set, resolver, views


def test_format_opener_shared_and_closed_once(
    monkeypatch: pytest.MonkeyPatch, opener_dependencies: tuple[Mock, Mock, Mock]
) -> None:
    catalog_set, resolver, views = opener_dependencies
    datasets = {
        i: Dataset(name=name, backend={"kind": "jsonl"})
        for i, name in enumerate(("first", "second"))
    }
    opener = Mock(spec=ShardOpener)
    backend = Mock(spec=StorageBackend)
    events: list[str] = []

    @contextmanager
    def create_opener(
        self: JsonlFormat,
        catalogs: CatalogSet | None,
        options: StoreOptions,
        storage: StorageBackend,
    ) -> Iterator[ShardOpener]:
        assert catalogs is catalog_set
        assert storage is backend
        events.append("open")
        try:
            yield opener
        finally:
            events.append("close")

    monkeypatch.setattr(JsonlFormat, "create_opener", create_opener)
    store = build_multi_dataset_store(datasets, storage=backend)
    try:
        assert events == ["open"]
        assert views.call_count == 2
        assert all(call.kwargs["opener"] is opener for call in views.call_args_list)
        assert all(call.kwargs["resolver"] is resolver for call in views.call_args_list)
    finally:
        store.close()
        store.close()
    assert events == ["open", "close"]
    resolver.close.assert_called_once_with()


def _local_shard(tmp_path: Path) -> tuple[CatalogSet, ShardLocator, bytes]:
    data = b'{"text": "hello"}\n'
    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "data.jsonl").write_bytes(data)
    locator = ShardLocator(
        dataset="ds",
        shard_id=0,
        format="jsonl",
        root=str(origin),
        raw=ShardFile("data.jsonl", len(data), {}),
    )
    return catalog_set_from_locators([locator], tmp_path / "catalogs"), locator, data


@pytest.mark.parametrize("shared", [False, True])
def test_shared_root_keeps_a_copy_of_each_downloaded_shard(
    tmp_path: Path, shared: bool
) -> None:
    catalogs, locator, data = _local_shard(tmp_path)
    shared_root = tmp_path / "shared"
    cache = CacheOptions(
        root=tmp_path / "cache", shared_root=shared_root if shared else None
    )

    resolver = build_resolver(catalogs, options=StoreOptions(cache=cache))
    try:
        assert resolver.resolve(locator).raw.path.read_bytes() == data
    finally:
        resolver.close()

    kept = [p.read_bytes() for p in shared_root.rglob("*") if p.is_file()]
    assert kept == ([data] if shared else [])


@pytest.mark.parametrize(
    "root,shared_root",
    [("a", "a"), ("a", "a/shared"), ("a/cache", "a")],
    ids=["same", "shared-inside-root", "root-inside-shared"],
)
def test_shared_root_and_cache_root_must_not_contain_each_other(
    tmp_path: Path, root: str, shared_root: str
) -> None:
    catalogs, _, _ = _local_shard(tmp_path)
    # Each path arrives in its own options layer, as a caller's overrides do.
    options = StoreOptions(cache=CacheOptions(root=tmp_path / root)).merge(
        StoreOptions(cache=CacheOptions(shared_root=tmp_path / shared_root))
    )

    with pytest.raises(ValueError, match="must not contain each other") as exc:
        build_resolver(catalogs, options=options)

    assert repr(str((tmp_path / root).resolve())) in str(exc.value)
    assert repr(str((tmp_path / shared_root).resolve())) in str(exc.value)
    assert not (tmp_path / "a").exists()


def test_shared_root_requires_the_shard_cache(tmp_path: Path) -> None:
    options = StoreOptions(
        cache=CacheOptions(enabled=False, shared_root=tmp_path / "shared")
    )

    with pytest.raises(ValueError, match=r"set cache\.enabled=True"):
        build_resolver(None, options=options)


@pytest.mark.parametrize("cache_enabled", [False, True], ids=["direct", "cached"])
def test_default_storage_is_shared_by_resolver_and_openers(
    monkeypatch: pytest.MonkeyPatch,
    opener_dependencies: tuple[Mock, Mock, Mock],
    cache_enabled: bool,
) -> None:
    """Each backend builds its remote clients lazily, so a second one doubles them."""
    _, resolver, _ = opener_dependencies
    resolver_storage: list[StorageBackend] = []
    opener_storage: list[StorageBackend] = []

    def build_resolver(*args: Any, storage: StorageBackend, **kwargs: Any) -> Mock:
        resolver_storage.append(storage)
        return resolver

    @contextmanager
    def create_opener(
        self: JsonlFormat,
        catalogs: CatalogSet | None,
        options: StoreOptions,
        storage: StorageBackend,
    ) -> Iterator[ShardOpener]:
        opener_storage.append(storage)
        yield Mock(spec=ShardOpener)

    monkeypatch.setattr(multi_store, "build_resolver", build_resolver)
    monkeypatch.setattr(JsonlFormat, "create_opener", create_opener)
    store = build_multi_dataset_store(
        {0: Dataset(name="ds", backend={"kind": "jsonl"})},
        options=StoreOptions(cache=CacheOptions(enabled=cache_enabled)),
    )
    store.close()

    assert len(resolver_storage) == len(opener_storage) == 1
    assert resolver_storage[0] is opener_storage[0]
    expected = RouterStorageBackend if cache_enabled else LocalFSBackend
    assert isinstance(resolver_storage[0], expected)


@pytest.mark.parametrize("failed_kind", ["jsonl", "parquet"])
def test_failed_opener_initialization_closes_resources(
    failed_kind: str,
    monkeypatch: pytest.MonkeyPatch,
    opener_dependencies: tuple[Mock, Mock, Mock],
) -> None:
    """Failure closes the resolver and any previously initialized format opener."""
    _, resolver, _ = opener_dependencies
    datasets = {
        i: Dataset(name=kind, backend={"kind": kind})
        for i, kind in enumerate(("jsonl", "parquet"))
    }
    events: list[str] = []
    resolver.close.side_effect = lambda: events.append("resolver.close")

    def get_format(kind: str) -> SimpleNamespace:
        @contextmanager
        def create_opener(
            catalogs: CatalogSet | None, options: StoreOptions, storage: StorageBackend
        ) -> Iterator[ShardOpener]:
            if kind == failed_kind:
                raise RuntimeError("opener initialization failed")
            events.append(f"{kind}.open")
            try:
                yield Mock(spec=ShardOpener)
            finally:
                events.append(f"{kind}.close")

        return SimpleNamespace(create_opener=create_opener)

    monkeypatch.setattr(multi_store, "get_format", get_format)
    with pytest.raises(RuntimeError, match="opener initialization failed"):
        build_multi_dataset_store(datasets)
    expected = [] if failed_kind == "jsonl" else ["jsonl.open", "jsonl.close"]
    assert events == [*expected, "resolver.close"]
    resolver.close.assert_called_once_with()


@pytest.fixture
def clean_fork_parent(monkeypatch: pytest.MonkeyPatch) -> None:
    # The helper is mocked in these tests; its caller models a fresh trainer.
    monkeypatch.setattr(fork_safety, "_obstore_pid", None)


@pytest.mark.usefixtures("clean_fork_parent")
def test_prepare_cloud_catalogs_skips_local_and_huggingface(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    helper = Mock(side_effect=AssertionError("unexpected discovery helper"))
    monkeypatch.setattr(multi_store, "StartupProcessPool", helper)
    datasets = {
        0: Dataset.from_path("local", str(tmp_path / "missing")),
        1: Dataset.from_path("hf", "hf://org/example/train"),
    }
    multi_store.prepare_cloud_catalogs_for_fork(datasets, StoreOptions())
    helper.assert_not_called()
    assert all(ds._metadata is None for ds in datasets.values())


@pytest.mark.usefixtures("clean_fork_parent")
def test_prepare_cloud_catalogs_reuses_pinned_local_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = Dataset.from_path("demo", "s3://bucket/data")
    resolved = _mk_jsonl_dataset(tmp_path)
    finalize_dataset_catalogs({0: resolved}, StoreOptions())
    handle = resolved._catalog_handle
    assert handle is not None
    ds._pin_catalog(handle, tmp_path)
    helper = Mock(side_effect=AssertionError("unexpected discovery helper"))
    monkeypatch.setattr(multi_store, "StartupProcessPool", helper)

    multi_store.prepare_cloud_catalogs_for_fork({0: ds}, StoreOptions())

    helper.assert_not_called()


@pytest.mark.usefixtures("clean_fork_parent")
def test_prepare_cloud_catalogs_skips_resolved_dataset_without_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds = Dataset("mem", {"kind": "inmem", "shards": {}}, path="s3://bucket/data")
    helper = Mock(side_effect=AssertionError("unexpected discovery helper"))
    monkeypatch.setattr(multi_store, "StartupProcessPool", helper)

    multi_store.prepare_cloud_catalogs_for_fork({0: ds}, StoreOptions())

    helper.assert_not_called()


@pytest.mark.usefixtures("clean_fork_parent")
def test_prepare_cloud_catalogs_fails_if_helper_output_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = Dataset.from_path("demo", "s3://bucket/data")
    resolved = _mk_jsonl_dataset(tmp_path / "source")
    handle = resolved._catalog_handle
    assert handle is not None
    handle.fingerprint = "missing-fingerprint"
    pool = Mock()
    pool.submit.return_value.result.return_value = (
        tmp_path / "catalogs",
        {0: resolved},
    )
    monkeypatch.setattr(
        multi_store, "StartupProcessPool", lambda **_: nullcontext(pool)
    )
    monkeypatch.setenv("ZEPHON_CATALOG_DIR", str(tmp_path / "catalogs"))

    with pytest.raises(FileNotFoundError, match="demo.*missing-fingerprint.*catalogs"):
        multi_store.prepare_cloud_catalogs_for_fork({0: dataset}, StoreOptions())

    pool.submit.assert_called_once()
    assert dataset._metadata is None


@pytest.mark.usefixtures("clean_fork_parent")
def test_prepare_cloud_catalogs_attaches_from_helper_after_directory_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ZEPHON_CATALOG_DIR", str(tmp_path / "requested"))
    dataset = Dataset.from_path("demo", "s3://bucket/data")
    resolved = _mk_jsonl_dataset(tmp_path / "source")
    options = StoreOptions()

    def helper_result() -> tuple[Path, dict[int, Dataset]]:
        directory = finalize_dataset_catalogs({0: resolved}, options)
        clear_registry()  # The helper and trainer have separate mmap registries.
        monkeypatch.setenv("ZEPHON_CATALOG_DIR", str(tmp_path / "other"))
        set_catalog_dir(options)  # Another engine starts before the trainer attaches.
        return directory, {0: resolved}

    pool = Mock()
    pool.submit.return_value.result.side_effect = helper_result
    monkeypatch.setattr(
        multi_store, "StartupProcessPool", lambda **_: nullcontext(pool)
    )
    multi_store.prepare_cloud_catalogs_for_fork({0: dataset}, options)

    assert len(dataset) == 3
    assert not (tmp_path / "other").exists()


def test_required_fork_fails_before_launching_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fork_safety, "_obstore_pid", 1)
    helper = Mock()
    monkeypatch.setattr(multi_store, "StartupProcessPool", helper)
    ds = Dataset.from_path("demo", "s3://bucket/data")
    with pytest.raises(fork_safety.UnsafeForkError):
        multi_store.prepare_cloud_catalogs_for_fork({0: ds}, StoreOptions())
    helper.assert_not_called()
    assert ds._metadata is None
