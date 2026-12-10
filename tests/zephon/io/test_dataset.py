import gzip
import json
import multiprocessing as mp
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tests._catalog_helpers import attach_catalog, catalog_locators
from tests._helpers import counts_dict, zstd
from tests.helpers.storage import _install_obstore_stubs
from zephon.io.dataset import Dataset, _DatasetMetadata


@pytest.mark.parametrize("backend_kind", ["local", "s3", "gcs"])  # MDS discovery
def test_dataset_from_path_mds_parametrized(
    backend_kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = {
        "shards": [
            {
                "samples": 3,
                "raw": {
                    "basename": "shard0.mds",
                    "bytes": 12,
                    "hashes": {"md5": "abc"},
                },
            }
        ]
    }

    if backend_kind == "local":
        (tmp_path / "index.json").write_text(json.dumps(index), encoding="utf-8")
        path = str(tmp_path)
    elif backend_kind == "s3":
        state = _install_obstore_stubs(monkeypatch)
        state["objects"][("bucket", "dataset/index.json")] = json.dumps(index).encode(
            "utf-8"
        )
        path = "s3://bucket/dataset"
    else:  # gcs
        state = _install_obstore_stubs(monkeypatch)
        state["objects"][("bucket", "dataset/index.json")] = json.dumps(index).encode(
            "utf-8"
        )
        path = "gs://bucket/dataset"

    dataset = Dataset.from_path("demo", path)
    assert dataset.backend["kind"] == "mds"
    assert counts_dict(dataset) == {0: 3}
    _, locators = catalog_locators(dataset)
    assert locators[0].raw.basename == "shard0.mds"


@pytest.mark.parametrize("backend_kind", ["local", "s3", "gcs"])  # JSONL discovery
def test_dataset_from_path_jsonl_parametrized(
    backend_kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if backend_kind == "local":
        root = tmp_path
        (root / "shard0.jsonl").write_text('{"id":1}\n{"id":2}\n', encoding="utf-8")
        (root / "shard1.jsonl").write_text('{"id":3}\n{"id":4}\n', encoding="utf-8")
        path = str(root)
    elif backend_kind == "s3":
        state = _install_obstore_stubs(monkeypatch)
        state["objects"][("bucket", "json/shard0.jsonl")] = b'{"id":1}\n{"id":2}\n'
        state["objects"][("bucket", "json/shard1.jsonl")] = b'{"id":3}\n{"id":4}\n'
        path = "s3://bucket/json"
    else:  # gcs
        state = _install_obstore_stubs(monkeypatch)
        state["objects"][("bucket", "json/shard0.jsonl")] = b'{"id":1}\n{"id":2}\n'
        state["objects"][("bucket", "json/shard1.jsonl")] = b'{"id":3}\n{"id":4}\n'
        path = "gs://bucket/json"

    dataset = Dataset.from_path("jsonl", path)
    assert dataset.backend["kind"] == "jsonl"
    assert counts_dict(dataset) == {0: 2, 1: 2}
    _, locators = catalog_locators(dataset)
    assert locators[0].raw.basename.endswith("shard0.jsonl")


def test_dataset_from_path_remote_gcs_jsonl(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _install_obstore_stubs(monkeypatch)
    state["objects"][("bucket", "json/shard0.jsonl")] = '{"id": 1}\n{"id": 2}\n'.encode(
        "utf-8"
    )
    state["objects"][("bucket", "json/shard1.jsonl")] = '{"id": 3}\n{"id": 4}\n'.encode(
        "utf-8"
    )

    dataset = Dataset.from_path("remote-jsonl", "gs://bucket/json")

    assert dataset.backend["kind"] == "jsonl"
    assert counts_dict(dataset) == {0: 2, 1: 2}
    _, locators = catalog_locators(dataset)
    assert locators[0].raw.basename == "shard0.jsonl"


@pytest.mark.parametrize("backend_kind", ["local", "s3"])
def test_dataset_from_path_detects_compressed_jsonl(
    backend_kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shards = {
        "shard0.jsonl.gz": gzip.compress(b'{"id":1}\n{"id":2}\n'),
        "shard1.jsonl.zst": zstd.compress(b'{"id":3}\n'),
    }
    if backend_kind == "local":
        for name, data in shards.items():
            (tmp_path / name).write_bytes(data)
        path = str(tmp_path)
    else:
        state = _install_obstore_stubs(monkeypatch)
        for name, data in shards.items():
            state["objects"][("bucket", f"json/{name}")] = data
        path = "s3://bucket/json"

    dataset = Dataset.from_path("compressed", path)

    assert dataset.backend["kind"] == "jsonl"
    assert counts_dict(dataset) == {0: 2, 1: 1}
    _, locators = catalog_locators(dataset)
    assert [locators[i].compression for i in (0, 1)] == ["gzip", "zstd"]
    for i, (name, data) in enumerate(shards.items()):
        zip_file = locators[i].zip
        assert zip_file is not None
        assert (zip_file.basename, zip_file.bytes) == (name, len(data))
        assert locators[i].raw.basename == f"{name}.raw"
    assert [locators[i].raw.bytes for i in (0, 1)] == [18, 9]  # decoded sizes


def test_dataset_from_path_discovers_the_canonical_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The backend's canonical root replaces the given path before discovery."""
    from zephon._internal.io.storage.router import RouterStorageBackend

    state = _install_obstore_stubs(monkeypatch)
    state["objects"][("bucket", "pinned/shard0.jsonl")] = b'{"id":1}\n{"id":2}\n'
    seen: list[tuple[str, str | None]] = []

    def canonical_root(self, path: str, fmt: str | None = None) -> str:
        seen.append((path, fmt))
        return "s3://bucket/pinned"

    monkeypatch.setattr(RouterStorageBackend, "canonical_root", canonical_root)
    dataset = Dataset.from_path("pinned", "s3://bucket/alias", fmt="jsonl")

    assert seen == []
    assert dataset.path == "s3://bucket/pinned"
    assert seen == [("s3://bucket/alias", "jsonl")]
    assert counts_dict(dataset) == {0: 2}


def test_from_path_dataset_pickle_is_small(tmp_path: Path) -> None:
    """A file-backed Dataset must pickle to KB (handle only; no shard graph)."""
    import pickle

    root = tmp_path
    for i in range(50):
        (root / f"shard{i:03d}.jsonl").write_text(
            '{"id":1}\n{"id":2}\n{"id":3}\n', encoding="utf-8"
        )
    ds = Dataset.from_path("many", str(root))
    assert ds.total() == 150
    blob = pickle.dumps(ds)
    assert len(blob) < 4096, f"Dataset pickle too large: {len(blob)} bytes"

    restored = pickle.loads(blob)
    assert restored._metadata is not None
    assert "shards" not in restored.backend  # no per-shard graph travels
    assert restored._ids is None  # count arrays dropped
    assert restored._catalog_handle is not None


def test_dataset_from_path_detects_jsonl(tmp_path: Path) -> None:
    shard0 = tmp_path / "shard0.jsonl"
    shard1 = tmp_path / "shard1.jsonl"
    shard0.write_text(
        "\n".join(json.dumps({"text": f"sample {i}", "value": i}) for i in range(3)),
        encoding="utf-8",
    )
    shard1.write_text(
        "\n".join(json.dumps({"text": f"sample {i}", "value": i}) for i in range(3, 5)),
        encoding="utf-8",
    )
    ds = Dataset.from_path("demo", str(tmp_path))
    assert ds.backend["kind"] == "jsonl"
    # from_path is count-only: no per-shard metadata graph, just the handle.
    assert "shards" not in ds.backend
    assert ds._catalog_handle is not None
    assert ds._catalog_handle.fingerprint is None  # baked later by the Engine
    # The array fast path is ordered, aligned, and consistent with the counts.
    assert ds.ids().tolist() == [0, 1]
    assert ds.counts().tolist() == [3, 2]
    assert counts_dict(ds) == {0: 3, 1: 2}
    assert ds.total() == 5
    # The accessors hand out shared arrays; they must be frozen.
    assert not ds.ids().flags.writeable
    assert not ds.counts().flags.writeable


def test_dataset_accessors_dict_backed() -> None:
    """ids/counts/total/max_count/shard_count/__len__ on a dict-backed Dataset."""
    from zephon.io import InMemoryShard

    shards = {
        2: InMemoryShard([{"v": i} for i in range(3)]),
        0: InMemoryShard([{"v": i} for i in range(5)]),
        1: InMemoryShard([{"v": i} for i in range(2)]),
    }
    ds = Dataset.from_dict("demo", shards)

    # ids() is sorted and int64.
    ids = ds.ids()
    assert ids.dtype == np.int64
    assert ids.tolist() == [0, 1, 2]

    # counts() is aligned with ids() (sorted order), int64.
    counts = ds.counts()
    assert counts.dtype == np.int64
    assert counts.tolist() == [5, 2, 3]

    # Shared arrays are frozen — same contract as the from_path arrays.
    assert not ids.flags.writeable
    assert not counts.flags.writeable

    assert ds.total() == 10
    assert ds.max_count() == 5
    assert ds.shard_count() == 3
    assert len(ds) == 10


def test_dataset_accessors_empty() -> None:
    """Accessors are well-defined for an empty dict-backed Dataset."""
    ds = Dataset.from_dict("empty", {})
    assert ds.ids().dtype == np.int64
    assert ds.ids().tolist() == []
    assert ds.counts().tolist() == []
    assert ds.total() == 0
    assert ds.max_count() == 0
    assert ds.shard_count() == 0
    assert len(ds) == 0


def test_dataset_raw_bytes_dict_backed() -> None:
    from zephon.io import InMemoryShard

    shards = {
        2: InMemoryShard([{"text": "ab"} for _ in range(3)]),  # 2 * 3
        0: InMemoryShard([{"text": "abcd"} for _ in range(5)]),  # 4 * 5
        1: InMemoryShard([{"text": "x"} for _ in range(2)]),  # 1 * 2
    }
    ds = Dataset.from_dict("demo", shards)

    raw = ds.raw_bytes()
    assert raw.dtype == np.int64
    assert ds.ids().tolist() == [0, 1, 2]
    assert raw.tolist() == [20, 2, 6]


def test_dataset_raw_bytes_empty() -> None:
    ds = Dataset.from_dict("empty", {})
    assert ds.raw_bytes().dtype == np.int64
    assert ds.raw_bytes().tolist() == []


def test_dataset_raw_bytes_file_backed_matches_catalog(tmp_path: Path) -> None:
    (tmp_path / "shard0.jsonl").write_text('{"id":1}\n{"id":2}\n', encoding="utf-8")
    (tmp_path / "shard1.jsonl").write_text('{"id":3}\n', encoding="utf-8")
    ds = Dataset.from_path("demo", str(tmp_path))

    catalog = attach_catalog(ds)
    raw = ds.raw_bytes()
    assert raw.dtype == np.int64
    assert ds.ids().tolist() == catalog.ids().tolist()
    assert raw.tolist() == catalog.raw_bytes().tolist()
    # jsonl shard bytes are the on-disk file sizes.
    assert raw.tolist() == [
        (tmp_path / "shard0.jsonl").stat().st_size,
        (tmp_path / "shard1.jsonl").stat().st_size,
    ]


@pytest.mark.parametrize(
    ("first_shard", "expected"),
    [
        ({"basename": "a.jsonl.zst", "num_rows": 1}, "jsonl"),
        ({"basename": "a.vortex", "num_rows": 1}, "vortex"),
        ({"basename": "a.array_record", "num_rows": 1}, "array_record"),
        ({"basename": "a.parquet", "extra": {"row_groups": []}}, "parquet"),
        ({"samples": 3, "raw": {"basename": "shard.00000.mds"}}, "mds"),
    ],
)
def test_index_payload_classified_by_data_file_suffix(
    first_shard: dict[str, object], expected: str
) -> None:
    """Zephon-built indexes identify their format by the shards they name."""
    from zephon.io.dataset import _classify_index_payload

    assert _classify_index_payload({"shards": [first_shard]}) == expected


def test_unresolved_dataset_survives_pickle_and_retries_discovery(
    tmp_path: Path,
) -> None:
    import pickle

    root = tmp_path / "later"
    dataset = Dataset.from_path("events", str(root))
    assert str(root) in repr(dataset)
    restored = pickle.loads(pickle.dumps(dataset))
    assert restored._metadata is None
    with pytest.raises(FileNotFoundError):
        len(restored)
    root.mkdir()
    (root / "0.jsonl").write_text('{"x":1}\n')
    assert len(restored) == 1


def test_repr_switches_from_supplied_path_to_resolved_path(tmp_path: Path) -> None:
    import pickle

    alias = tmp_path / "current"
    root = tmp_path / "dataset"
    alias.symlink_to(root, target_is_directory=True)
    ds = Dataset.from_path("events", str(alias))
    assert repr(ds) == f"Dataset(name='events', path={str(alias)!r})"

    root.mkdir()
    (root / "data.jsonl").write_text('{"v":1}\n')
    assert len(ds) == 1
    assert ds.path == str(root.resolve())
    assert repr(ds) == f"Dataset(name='events', path={ds.path!r})"
    assert repr(pickle.loads(pickle.dumps(ds))) == repr(ds)


def test_resolved_dataset_compares_equal_after_pickle(tmp_path: Path) -> None:
    import pickle

    (tmp_path / "records.jsonl").write_text('{"x": 1}\n')
    ds = Dataset.from_path("x", str(tmp_path))
    assert len(ds) == 1
    assert replace(ds, name="alias").path == ds.path
    assert pickle.loads(pickle.dumps(ds)) == ds
    assert Dataset.from_path("x", str(tmp_path)) == ds


@pytest.mark.skipif("fork" not in mp.get_all_start_methods(), reason="requires fork")
def test_forked_child_can_discover_while_parent_holds_dataset_lock(
    tmp_path: Path,
) -> None:
    (tmp_path / "records.jsonl").write_text('{"v":1}\n')
    ds = Dataset.from_path("events", str(tmp_path), fmt="jsonl")
    child = mp.get_context("fork").Process(target=len, args=(ds,))
    assert ds._lock is not None
    with ds._lock:
        child.start()
        try:
            child.join(timeout=10)
            assert child.exitcode == 0, "child could not finish dataset discovery"
        finally:
            if child.is_alive():
                child.kill()
            child.join()
            child.close()


def test_catalog_pin_rejects_concurrent_discovery_of_another_source(
    tmp_path: Path,
) -> None:
    for name in ("a", "b"):
        root = tmp_path / name
        root.mkdir()
        (root / "records.jsonl").write_text('{"v":1}\n')
    alias = tmp_path / "current"
    alias.symlink_to(tmp_path / "a", target_is_directory=True)
    trainer = Dataset.from_path("events", str(alias))
    child = Dataset.from_path("events", str(alias))
    handle = child._catalog_handle
    assert handle is not None
    handle.finalize()
    alias.unlink()
    alias.symlink_to(tmp_path / "b", target_is_directory=True)
    assert len(trainer) == 1
    with pytest.raises(RuntimeError, match="changed during catalog discovery"):
        trainer._pin_catalog(handle, tmp_path)


@pytest.mark.parametrize(
    ("ids", "counts"), [([1, 2], None), (None, [2, 1])], ids=["shard-ids", "row-counts"]
)
def test_catalog_pin_checks_each_cached_array(
    tmp_path: Path, ids: list[int] | None, counts: list[int] | None
) -> None:
    (tmp_path / "a.jsonl").write_text('{"v":0}\n')
    (tmp_path / "b.jsonl").write_text('{"v":1}\n{"v":2}\n')
    ds = Dataset.from_path("events", str(tmp_path))
    trainer = replace(
        ds,
        _ids=np.array(ids) if ids is not None else None,
        _counts=np.array(counts) if counts is not None else None,
    )
    handle = Dataset.from_path("events", str(tmp_path))._catalog_handle
    assert handle is not None
    handle.finalize()
    before = trainer._metadata
    with pytest.raises(RuntimeError, match="changed during catalog discovery"):
        trainer._pin_catalog(handle, tmp_path)
    assert trainer._metadata is before


@pytest.mark.parametrize("accessor,expected", [("ids", [0]), ("counts", [2])])
def test_dataset_read_keeps_one_snapshot_during_pinning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, accessor: str, expected: list[int]
) -> None:
    (tmp_path / "records.jsonl").write_text('{"v":1}\n{"v":2}\n')
    ds = Dataset.from_path("events", str(tmp_path))
    peer = Dataset.from_path("events", str(tmp_path))
    handle = peer._catalog_handle
    assert handle is not None
    handle.finalize()
    resolve = Dataset._resolve

    def resolve_then_pin(dataset: Dataset) -> _DatasetMetadata:
        metadata = resolve(dataset)
        # Force the interleaving where MTP adopts the pin just after this read.
        if metadata.counts is not None:
            dataset._pin_catalog(handle, tmp_path)
        return metadata

    monkeypatch.setattr(Dataset, "_resolve", resolve_then_pin)
    assert getattr(ds, accessor)().tolist() == expected
    assert getattr(ds, accessor)().tolist() == expected
