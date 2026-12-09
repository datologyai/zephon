# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the catalog handle's build-timing logs.

A first-contact ``finalize()`` runs full discovery (which can take minutes on a
remote root), so it announces the build up front and then reports how long it
took.
"""

import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import zephon._internal.io.catalog.handle as handle_mod
from zephon._internal.io.catalog import (
    DatasetHeader,
    ShardCatalogHandle,
    clear_registry,
    finalize,
    set_catalog_dir,
)
from zephon._internal.io.catalog.builder import BuiltCatalog, build_catalog
from zephon.io.options import StoreOptions


@pytest.fixture
def catalog_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ZEPHON_CATALOG_DIR", str(tmp_path))
    set_catalog_dir(StoreOptions())
    clear_registry()
    yield tmp_path
    clear_registry()


def _make_jsonl(root: Path, shards: dict[str, int]) -> None:
    for name, count in shards.items():
        path = root / f"{name}.jsonl"
        path.write_text(
            "".join(json.dumps({"i": i}) + "\n" for i in range(count)),
            encoding="utf-8",
        )


def _header(root: Path, name: str = "ds") -> DatasetHeader:
    return DatasetHeader(name=name, root=str(root), format="jsonl", path=str(root))


def test_finalize_brackets_build_with_timing_logs(
    catalog_dir: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A first-contact build emits the start line, then a completion line with a
    real elapsed time."""
    root = tmp_path / "ds"
    root.mkdir()
    _make_jsonl(root, {"a": 3, "b": 5})

    with caplog.at_level(logging.INFO, logger="zephon._internal.io.catalog.handle"):
        finalize(ShardCatalogHandle(dataset=_header(root)))

    timing = [
        r.getMessage()
        for r in caplog.records
        if "shard catalog for dataset 'ds'" in r.getMessage()
    ]
    assert len(timing) == 2
    assert timing[0].startswith("Building shard catalog for dataset 'ds'")
    assert str(root) in timing[0]
    assert re.fullmatch(r"Built shard catalog for dataset 'ds' in \d+\.\d+s", timing[1])


def test_only_discovery_inputs_key_a_scan_catalog(
    catalog_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Decoded copies written beside the shards must not force a rebuild."""
    builds: list[BuiltCatalog] = []

    def _counting_build(header: DatasetHeader) -> BuiltCatalog:
        builds.append(build_catalog(header))
        return builds[-1]

    monkeypatch.setattr(handle_mod, "build_catalog", _counting_build)
    root = tmp_path / "ds"
    root.mkdir()
    _make_jsonl(root, {"a": 3})
    finalize(ShardCatalogHandle(dataset=_header(root)))
    assert len(builds) == 1

    (root / "b.jsonl.gz.raw").write_text("decoded copy\n", encoding="utf-8")
    finalize(ShardCatalogHandle(dataset=_header(root)))
    assert len(builds) == 1

    _make_jsonl(root, {"c": 2})  # a new shard does change the dataset
    finalize(ShardCatalogHandle(dataset=_header(root)))
    assert len(builds) == 2


def test_attach_locally_pins_catalog_from_selected_directory(
    catalog_dir: Path, tmp_path: Path
) -> None:
    root = tmp_path / "data"
    root.mkdir()
    _make_jsonl(root, {"records": 1})
    handle = ShardCatalogHandle(dataset=_header(root))
    other_dir = tmp_path / "other"
    assert handle.attach_locally(catalog_dir) is None
    catalog = handle.ensure_attached()
    assert handle.attach_locally(other_dir) is catalog
    clear_registry()
    assert handle.attach_locally(other_dir) is None
    mapped = handle.attach_locally(catalog_dir)
    assert mapped is not None
    assert handle.attach_locally(other_dir) is mapped


def test_concurrent_finalizations_keep_their_catalog_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Both builds proceed only after the process-global directory has been set twice.
    barrier = threading.Barrier(2)
    build_file = handle_mod._ensure_catalog_file

    def synchronized_build(*args, **kwargs):
        barrier.wait(timeout=10)
        return build_file(*args, **kwargs)

    monkeypatch.setattr(handle_mod, "_ensure_catalog_file", synchronized_build)

    def build(name: str) -> None:
        root = tmp_path / name
        root.mkdir()
        _make_jsonl(root, {name: 1})
        options = StoreOptions.from_any(
            {"cache": {"root": str(root), "limit_bytes": 1 << 20}}
        )
        directory = set_catalog_dir(options)
        handle = ShardCatalogHandle(dataset=_header(root, name))
        handle.ensure_attached(directory)
        assert (handle_mod._schema_dir(directory) / handle.fingerprint).is_file()

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(build, ["one", "two"]))


def test_finalize_retries_catalog_evicted_before_mmap(
    catalog_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = catalog_dir / "dataset"
    root.mkdir()
    _make_jsonl(root, {"a": 3})
    load = handle_mod.catalog_io.load_mmap
    opened: list[Path] = []

    def evict_once(path: Path):
        if not opened:
            path.unlink()
        opened.append(path)
        return load(path)

    monkeypatch.setattr(handle_mod.catalog_io, "load_mmap", evict_once)
    handle = ShardCatalogHandle(dataset=_header(root))
    fp = handle.finalize()
    assert len(opened) == 2
    assert opened[0] == opened[1]
    assert opened[1].name == fp
