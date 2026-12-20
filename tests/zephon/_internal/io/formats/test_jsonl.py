import bz2
import gzip
import io
import json
import lzma
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import zephon._internal.io.formats.jsonl as jsonl_mod
import zephon._internal.io.resolvers.cache.manager as manager_mod
import zephon._internal.io.resolvers.direct as direct_mod
from tests._helpers import counts_dict
from zephon._internal.io.formats.jsonl import JsonlFormat, JsonlShard, JsonlShardOpener
from zephon._internal.io.index.jsonl_index import JsonlIndexBuilder
from zephon._internal.io.storage.local import LocalFSBackend
from zephon._internal.io.stores.multi import build_multi_dataset_store
from zephon._internal.io.types import (
    LocalShardFile,
    LocalShardRef,
    ShardFile,
    ShardLocator,
)
from zephon._internal.utils.compression import decompress_file, zstd
from zephon.io.dataset import Dataset
from zephon.io.options import CacheOptions, StoreOptions

_WRITERS = {"gzip": gzip.open, "bz2": bz2.open, "xz": lzma.open, "zstd": zstd.open}
_SUFFIXES = {"gzip": ".gz", "bz2": ".bz2", "xz": ".xz", "zstd": ".zst"}


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _write_compressed_jsonl(
    path: Path, rows: list[dict[str, object]], compression: str, *, blank: bool = False
) -> None:
    """Write ``rows`` as two streamed frames/members, optionally with a blank line."""
    lines = [json.dumps(r) + "\n" for r in rows]
    if blank:
        lines.insert(len(lines) // 2, "\n")
    half = len(lines) // 2
    with _WRITERS[compression](path, "wt", encoding="utf-8") as fh:
        fh.write("".join(lines[:half]))
    with _WRITERS[compression](path, "at", encoding="utf-8") as fh:
        fh.write("".join(lines[half:]))


def test_jsonl_create_index(tmp_path: Path) -> None:
    """The builder writes sorted shard metadata and ignores blank lines."""
    (tmp_path / "b.jsonl").write_text('{"i": 1}\n\n  \n{"i": 2}\n', encoding="utf-8")
    _write_jsonl(tmp_path / "a.jsonl", [{"i": 0}])

    result = JsonlIndexBuilder().create_index(tmp_path, progress=False)
    data = json.loads(Path(result).read_text(encoding="utf-8"))

    assert data["format_version"] == 1
    assert [shard["basename"] for shard in data["shards"]] == [
        "a.jsonl",
        "b.jsonl",
    ]
    assert [shard["num_rows"] for shard in data["shards"]] == [1, 2]
    assert [shard["extra"] for shard in data["shards"]] == [{}, {}]
    assert data["shards"][1]["bytes"] == (tmp_path / "b.jsonl").stat().st_size


def test_jsonl_create_index_rejects_empty_directory(tmp_path: Path) -> None:
    """Building an index requires at least one JSONL shard."""
    with pytest.raises(ValueError, match=r"No \*\.jsonl.* files found"):
        JsonlIndexBuilder().create_index(tmp_path, progress=False)


def test_jsonl_discover_local(tmp_path: Path) -> None:
    shard0 = tmp_path / "a.jsonl"
    shard1 = tmp_path / "b.jsonl"
    _write_jsonl(shard0, [{"i": i} for i in range(2)])
    _write_jsonl(shard1, [{"i": i} for i in range(3)])

    handler = JsonlFormat()
    shard_index, shard_meta = handler.discover(str(tmp_path), LocalFSBackend(tmp_path))

    # Assert counts sum and per-shard entries present
    assert sum(int(v) for v in shard_index.values()) == 5
    assert len(shard_meta) == len(shard_index)
    # Ensure basic metadata captured
    for meta in shard_meta.values():
        assert isinstance(meta.get("raw"), dict)
        assert isinstance(meta.get("extra"), dict)


def test_jsonl_discover_assigns_shard_ids_in_sorted_basename_order(
    tmp_path: Path,
) -> None:
    """Shard ids follow sorted basenames regardless of directory order."""
    # Created out of lexical order on purpose; distinct row counts identify files.
    _write_jsonl(tmp_path / "c.jsonl", [{"i": i} for i in range(1)])
    _write_jsonl(tmp_path / "a.jsonl", [{"i": i} for i in range(2)])
    _write_jsonl(tmp_path / "b.jsonl", [{"i": i} for i in range(3)])

    handler = JsonlFormat()
    shard_index, shard_meta = handler.discover(str(tmp_path), LocalFSBackend(tmp_path))

    basenames = [shard_meta[sid]["raw"]["basename"] for sid in sorted(shard_meta)]
    assert basenames == ["a.jsonl", "b.jsonl", "c.jsonl"]
    assert dict(shard_index) == {0: 2, 1: 3, 2: 1}


def test_jsonl_discover_and_counts_use_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Indexed discovery obtains counts without scanning shard contents again."""
    _write_jsonl(tmp_path / "a.jsonl", [{"i": 0}, {"i": 1}])
    _write_jsonl(tmp_path / "b.jsonl", [{"i": 2}])
    (tmp_path / "c.jsonl").write_text(" \n\t\u00a0", encoding="utf-8")
    JsonlIndexBuilder().create_index(tmp_path, progress=False)

    handler = JsonlFormat()
    monkeypatch.setattr(
        handler,
        "_discover_from_files",
        lambda *_args: pytest.fail("indexed discovery scanned JSONL shards"),
    )
    storage = LocalFSBackend(tmp_path)

    shard_index, shard_meta = handler.discover(str(tmp_path), storage)
    ids, counts = handler.discover_counts(str(tmp_path), storage)

    assert dict(shard_index) == {0: 2, 1: 1, 2: 0}
    assert ids.tolist() == [0, 1, 2]
    assert counts.tolist() == [2, 1, 0]
    assert shard_meta[0]["raw"]["basename"] == "a.jsonl"
    assert shard_meta[0]["extra"] == {"length": 2}


def test_jsonl_discover_ignores_non_jsonl_shard_index(tmp_path: Path) -> None:
    """An index for another format does not replace JSONL file discovery."""
    _write_jsonl(tmp_path / "data.jsonl", [{"i": 0}, {"i": 1}])
    (tmp_path / "index.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "shards": [
                    {
                        "basename": "data.parquet",
                        "bytes": 1,
                        "num_rows": 99,
                        "hashes": {},
                        "extra": {"row_groups": []},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    shard_index, _ = JsonlFormat().discover(str(tmp_path), LocalFSBackend(tmp_path))

    assert dict(shard_index) == {0: 2}


def test_jsonl_discover_rescans_when_index_lacks_row_counts(tmp_path: Path) -> None:
    """An index entry without a usable num_rows falls back to scanning."""
    _write_jsonl(tmp_path / "data.jsonl", [{"i": 0}, {"i": 1}])
    (tmp_path / "index.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "shards": [{"basename": "data.jsonl", "bytes": 1, "hashes": {}}],
            }
        ),
        encoding="utf-8",
    )
    handler = JsonlFormat()
    storage = LocalFSBackend(tmp_path)

    shard_index, _ = handler.discover(str(tmp_path), storage)
    _, counts = handler.discover_counts(str(tmp_path), storage)

    assert dict(shard_index) == {0: 2}
    assert counts.tolist() == [2]


def test_jsonl_auto_detects_from_index(tmp_path: Path) -> None:
    """A Zephon shard index with JSONL basenames identifies the format."""
    _write_jsonl(tmp_path / "data.jsonl", [{"i": 0}, {"i": 1}])
    JsonlIndexBuilder().create_index(tmp_path, progress=False)

    dataset = Dataset.from_path("indexed", str(tmp_path))

    assert dataset.backend["kind"] == "jsonl"
    assert dataset.ids().tolist() == [0]
    assert dataset.counts().tolist() == [2]


def test_jsonl_build_locators_and_open(tmp_path: Path) -> None:
    shard0 = tmp_path / "shard0.jsonl"
    _write_jsonl(shard0, [{"x": 1}, {"x": 2}])

    handler = JsonlFormat()
    shard_index, shard_meta = handler.discover(str(tmp_path), LocalFSBackend(tmp_path))

    ds = Dataset(
        name="demo",
        backend={"kind": "jsonl", "path": str(tmp_path), "shards": shard_meta},
        path=str(tmp_path),
    )

    locators = handler.build_locators(ds)
    assert set(locators.keys()) == set(shard_index.keys())
    loc = next(iter(locators.values()))

    # Open without extra length: __len__ must scan and then cache
    ref = LocalShardRef(raw=LocalShardFile(path=shard0, bytes=shard0.stat().st_size))
    shard = handler.open_shard(loc, ref)
    assert len(shard) == 2
    # __getitem__ returns parsed JSON
    assert shard[0] == {"x": 1}
    assert shard[1] == {"x": 2}
    with pytest.raises(IndexError):
        _ = shard[-1]
    with pytest.raises(IndexError):
        _ = shard[2]
    shard.close()

    # Open with extra length hint
    ref2 = LocalShardRef(
        raw=LocalShardFile(path=shard0, bytes=shard0.stat().st_size),
        extra={"length": 2},
    )
    shard2 = handler.open_shard(loc, ref2)
    assert len(shard2) == 2
    shard2.close()


@pytest.mark.parametrize(
    "bad_shards",
    [
        # Missing raw
        {0: {}},
        # Missing basename
        {0: {"raw": {"bytes": 1}}},
        # Missing bytes
        {0: {"raw": {"basename": "shard0.jsonl"}}},
        # Invalid bytes type
        {0: {"raw": {"basename": "shard0.jsonl", "bytes": object()}}},
    ],
)
def test_jsonl_build_locators_rejects_bad_metadata(tmp_path: Path, bad_shards) -> None:
    ds = Dataset(
        name="bad",
        backend={"kind": "jsonl", "path": str(tmp_path), "shards": bad_shards},
        path=str(tmp_path),
    )
    handler = JsonlFormat()
    with pytest.raises(ValueError):
        _ = handler.build_locators(ds)


def test_jsonl_shard_getsamples_unsorted_and_duplicates(tmp_path: Path) -> None:
    p = tmp_path / "shard.jsonl"
    rows = [{"v": i} for i in range(6)]
    p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    shard = JsonlShard(p)

    out = shard.getsamples([4, 1, 4, 0])
    assert [r["v"] for r in out] == [4, 1, 4, 0]

    assert shard.getsamples([]) == []

    with pytest.raises(IndexError):
        _ = shard.getsamples([10])


@pytest.mark.parametrize("compression", sorted(_WRITERS))
def test_jsonl_discover_compressed_shard(tmp_path: Path, compression: str) -> None:
    name = f"a.jsonl{_SUFFIXES[compression]}"
    _write_compressed_jsonl(
        tmp_path / name, [{"i": i} for i in range(5)], compression, blank=True
    )

    shard_index, shard_meta = JsonlFormat().discover(
        str(tmp_path), LocalFSBackend(tmp_path)
    )

    with _WRITERS[compression](tmp_path / name, "rb") as fh:
        decoded = fh.read()
    assert dict(shard_index) == {0: 5}  # the blank line is not a record
    # zip = the compressed file; raw = its decoded copy, as for MDS/LitData.
    assert shard_meta[0]["zip"] == {
        "basename": name,
        "bytes": (tmp_path / name).stat().st_size,
        "hashes": {},
    }
    assert shard_meta[0]["raw"] == {
        "basename": f"{name}.raw",
        "bytes": len(decoded),
        "hashes": {},
    }
    assert shard_meta[0]["compression"] == compression
    assert shard_meta[0]["extra"] == {"length": 5}


def test_jsonl_discover_mixes_plain_and_compressed_shards(tmp_path: Path) -> None:
    _write_jsonl(tmp_path / "b.jsonl", [{"i": i} for i in range(2)])
    _write_compressed_jsonl(
        tmp_path / "a.jsonl.zst", [{"i": i} for i in range(3)], "zstd"
    )
    (tmp_path / "c.json").write_text('{"i": 0}\n', encoding="utf-8")  # not JSONL

    shard_index, shard_meta = JsonlFormat().discover(
        str(tmp_path), LocalFSBackend(tmp_path)
    )

    assert [shard_meta[sid]["raw"]["basename"] for sid in sorted(shard_meta)] == [
        "a.jsonl.zst.raw",
        "b.jsonl",
    ]
    assert dict(shard_index) == {0: 3, 1: 2}
    assert "zip" not in shard_meta[1]


@pytest.mark.parametrize(
    "cache_enabled,indexed",
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_compressed_jsonl_reads_through_store(
    tmp_path: Path, cache_enabled: bool, indexed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    rows = [{"i": i} for i in range(6)]
    _write_compressed_jsonl(data / "s0.jsonl.zst", rows[:4], "zstd")
    _write_compressed_jsonl(data / "s1.jsonl.gz", rows[4:], "gzip")

    if indexed:
        JsonlIndexBuilder().create_index(data, progress=False)

    decoded_shards: list[str] = []

    def _counting_decompress(src: Path, dst: Path, compression: str) -> None:
        decoded_shards.append(src.name.split(".")[0])
        decompress_file(src, dst, compression)

    for resolver_mod in (manager_mod, direct_mod):
        monkeypatch.setattr(resolver_mod, "decompress_file", _counting_decompress)

    ds = Dataset.from_path("demo", str(data))
    cache_root = tmp_path / "cache"
    store = build_multi_dataset_store(
        {0: ds},
        options=StoreOptions(
            cache=CacheOptions(enabled=cache_enabled, root=cache_root)
        ),
    )
    try:
        view = store.for_dataset(0)
        # The store wraps shards in ResilientShard, which returns (rows, stats).
        shard0, _ = view.open(0)
        assert len(shard0) == 4
        assert shard0.getsamples([3, 0, 3])[0] == [rows[3], rows[0], rows[3]]
        assert shard0[1][0] == rows[1]
        shard1, _ = view.open(1)
        assert shard1.getsamples([1])[0] == [rows[5]]
    finally:
        store.close()

    # Each shard is decoded once, however often it is read, into its raw file:
    # in the cache when enabled, otherwise next to the data (as for MDS/LitData).
    assert sorted(decoded_shards) == ["s0", "s1"]
    decoded_dir = cache_root / "demo" if cache_enabled else data
    decoded = sorted(p.name for p in decoded_dir.iterdir() if p.suffix == ".raw")
    assert decoded == ["s0.jsonl.zst.raw", "s1.jsonl.gz.raw"]
    assert (decoded_dir / "s0.jsonl.zst.raw").read_text(encoding="utf-8") == "".join(
        json.dumps(r) + "\n" for r in rows[:4]
    )
    # Decoded copies are not shards: rediscovery sees the same dataset.
    assert counts_dict(Dataset.from_path("demo", str(data))) == {0: 4, 1: 2}


def test_jsonl_shard_getsamples_uses_logical_indices_across_blank_lines(
    tmp_path: Path,
) -> None:
    """Blank lines do not shift JSONL record indices during bulk reads."""
    path = tmp_path / "shard.jsonl"
    path.write_text(
        '{"v": 0}\n\n  \n{"v": 1}\n{"v": 2}\n',
        encoding="utf-8",
    )

    shard = JsonlShard(path, length=3)

    assert shard.getsamples([2, 0, 1]) == [{"v": 2}, {"v": 0}, {"v": 1}]


def test_jsonl_shard_getsamples_keeps_null_rows_aligned(tmp_path: Path) -> None:
    """A JSON ``null`` record keeps its slot instead of shifting later rows."""
    path = tmp_path / "shard.jsonl"
    path.write_text('{"v": 0}\nnull\n{"v": 2}\n', encoding="utf-8")

    shard = JsonlShard(path, length=3)

    assert shard.getsamples([2, 1, 0]) == [{"v": 2}, None, {"v": 0}]


@pytest.mark.parametrize("compression", sorted(_WRITERS))
def test_jsonl_index_keeps_compressed_shards(
    tmp_path: Path, compression: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Indexing a mixed dataset keeps its rows and decompression metadata."""
    name = f"a.jsonl{_SUFFIXES[compression]}"
    _write_compressed_jsonl(
        tmp_path / name, [{"i": i} for i in range(3)], compression, blank=True
    )
    _write_jsonl(tmp_path / "b.jsonl", [{"i": 3}])
    handler = JsonlFormat()
    storage = LocalFSBackend(tmp_path)
    expected = handler.discover(str(tmp_path), storage)
    JsonlIndexBuilder().create_index(tmp_path, progress=False)

    monkeypatch.setattr(
        JsonlFormat,
        "_discover_from_files",
        lambda *_args: pytest.fail("indexed discovery scanned JSONL shards"),
    )
    assert handler.discover(str(tmp_path), storage) == expected
    ids, counts = handler.discover_counts(str(tmp_path), storage)
    assert ids.tolist() == [0, 1]
    assert counts.tolist() == [3, 1]
    dataset = Dataset.from_path("indexed", str(tmp_path))
    assert dataset.backend["kind"] == "jsonl"
    assert dataset.counts().tolist() == [3, 1]


@pytest.mark.parametrize("raw_size", [None, False, -1, 1 << 63])
def test_jsonl_index_rescans_invalid_compressed_raw_size(
    tmp_path: Path, raw_size: object
) -> None:
    """Incomplete compression metadata must not bypass file discovery."""
    _write_compressed_jsonl(tmp_path / "a.jsonl.gz", [{"i": 0}], "gzip")
    index_path = Path(JsonlIndexBuilder().create_index(tmp_path, progress=False))
    data = json.loads(index_path.read_text(encoding="utf-8"))
    if raw_size is None:
        del data["shards"][0]["extra"]["raw_bytes"]
    else:
        data["shards"][0]["extra"]["raw_bytes"] = raw_size
    data["shards"][0]["num_rows"] = 99
    index_path.write_text(json.dumps(data), encoding="utf-8")

    handler = JsonlFormat()
    storage = LocalFSBackend(tmp_path)
    counts, metadata = handler.discover(str(tmp_path), storage)
    assert dict(counts) == {0: 1}
    assert metadata[0]["compression"] == "gzip"
    assert handler.discover_counts(str(tmp_path), storage)[1].tolist() == [1]


@pytest.mark.parametrize(
    "invalid_fields",
    [
        {"num_rows": False},
        {"num_rows": True},
        {"num_rows": -1},
        {"num_rows": 1.5},
        {"num_rows": 1 << 63},
        {"bytes": None},
        {"bytes": False},
        {"hashes": []},
    ],
)
def test_jsonl_index_rescans_invalid_metadata(
    tmp_path: Path, invalid_fields: dict[str, object]
) -> None:
    _write_jsonl(tmp_path / "data.jsonl", [{"i": 0}, {"i": 1}])
    index_path = Path(JsonlIndexBuilder().create_index(tmp_path, progress=False))
    data = json.loads(index_path.read_text(encoding="utf-8"))
    data["shards"][0].update({"num_rows": 99, **invalid_fields})
    index_path.write_text(json.dumps(data), encoding="utf-8")

    handler = JsonlFormat()
    storage = LocalFSBackend(tmp_path)
    assert dict(handler.discover(str(tmp_path), storage)[0]) == {0: 2}
    assert handler.discover_counts(str(tmp_path), storage)[1].tolist() == [2]


@pytest.mark.parametrize("shards", [{"0": {}}, [None]])
def test_jsonl_index_rescans_invalid_shard_containers(
    tmp_path: Path, shards: object
) -> None:
    _write_jsonl(tmp_path / "data.jsonl", [{"i": 0}])
    (tmp_path / "index.json").write_text(
        json.dumps({"format_version": 1, "shards": shards}), encoding="utf-8"
    )
    handler = JsonlFormat()
    storage = LocalFSBackend(tmp_path)
    assert dict(handler.discover(str(tmp_path), storage)[0]) == {0: 1}
    assert handler.discover_counts(str(tmp_path), storage)[1].tolist() == [1]


@pytest.mark.parametrize("index_state", ["missing", "invalid", "valid"])
def test_jsonl_counts_probe_each_index_once(tmp_path: Path, index_state: str) -> None:
    _write_jsonl(tmp_path / "data.jsonl", [{"i": 0}])
    if index_state != "missing":
        index_path = Path(JsonlIndexBuilder().create_index(tmp_path, progress=False))
        if index_state == "invalid":
            data = json.loads(index_path.read_text(encoding="utf-8"))
            del data["shards"][0]["num_rows"]
            index_path.write_text(json.dumps(data), encoding="utf-8")

    storage = LocalFSBackend(tmp_path)
    with (
        patch.object(storage, "exists", wraps=storage.exists) as exists,
        patch.object(storage, "open", wraps=storage.open) as opened,
    ):
        assert JsonlFormat().discover_counts(str(tmp_path), storage)[1].tolist() == [1]

    probes = [Path(call.args[0]).name for call in exists.call_args_list]
    reads = [Path(call.args[0]).name for call in opened.call_args_list]
    assert probes == (
        ["index.json", "_index.json"] if index_state == "missing" else ["index.json"]
    )
    assert reads.count("index.json") == (0 if index_state == "missing" else 1)
    assert reads.count("data.jsonl") == (0 if index_state == "valid" else 1)


def test_jsonl_getsamples_stops_after_last_requested_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    chunks_read: list[bytes] = []

    class TrackedBinaryStream(io.BytesIO):
        def __init__(self, initial_bytes: bytes) -> None:
            super().__init__(initial_bytes)
            self.max_offset = 0

        def read(self, size: int | None = -1) -> bytes:
            data = super().read(size)
            chunks_read.append(data)
            self.max_offset = max(self.max_offset, self.tell())
            return data

    prefix = b' {"i": 0} \n\nnull\n'
    tail = b"".join(f'{{"i": {i}}}\n'.encode("utf-8") for i in range(2, 10))
    payload = prefix + tail
    stream = TrackedBinaryStream(payload)
    monkeypatch.setattr(jsonl_mod, "_INDEX_CHUNK_BYTES", 16)
    with patch.object(Path, "open", return_value=stream):
        assert JsonlShard(tmp_path / "data.jsonl").getsamples([1, 0, 1]) == [
            None,
            {"i": 0},
            None,
        ]
    assert stream.max_offset < len(payload)
    assert all(b'"i": 4' not in chunk for chunk in chunks_read)


def test_jsonl_getsamples_rejects_known_out_of_bounds_before_open(
    tmp_path: Path,
) -> None:
    shard = JsonlShard(tmp_path / "missing.jsonl", length=2)
    with pytest.raises(IndexError, match="2"):
        shard.getsamples([0, 2])


@pytest.mark.parametrize("use_pread", [True, False])
def test_jsonl_shard_byte_index_handles_line_endings_whitespace_and_chunk_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_pread: bool
) -> None:
    """Byte-offset indexing matches TextIOWrapper across endings, Unicode WS, and tiny chunks."""
    content = (
        "\n"
        '  {"i": 0, "text": "café"}  \r\n'
        " \t\u00a0\u2003 \r\n"
        '\u00a0{"i": 1, "long": "' + ("x" * 64) + '"}\x0b\r'
        "null\r"
        "\r\n"
        '{"i": 3, "emoji": "🚀"}\x0c\n'
        "0"
    )
    path = tmp_path / "tricky.jsonl"
    path.write_bytes(content.encode("utf-8"))

    with path.open("r", encoding="utf-8") as fh:
        expected = [json.loads(line.strip()) for line in fh if not line.isspace()]
    assert len(expected) == 5

    # Prime-sized chunk forces splits across \r\n, multi-byte UTF-8, and long lines.
    monkeypatch.setattr(jsonl_mod, "_INDEX_CHUNK_BYTES", 13)
    monkeypatch.setattr(jsonl_mod, "_HAS_PREAD", use_pread)

    shard = JsonlShard(path)
    assert shard.getsamples([4, 1, 4, 0, 2, 3]) == [
        expected[4],
        expected[1],
        expected[4],
        expected[0],
        expected[2],
        expected[3],
    ]
    assert shard.getsamples([0, 1, 2, 3, 4]) == expected
    assert [shard[i] for i in range(5)] == expected
    # Before length is cached, out-of-range reports the smallest missing index.
    with pytest.raises(IndexError, match="5"):
        shard.getsamples([7, 5, 6])
    assert len(shard) == 5
    # Once length is known, upfront validation rejects the first out-of-range index.
    with pytest.raises(IndexError, match="7"):
        shard.getsamples([7, 5, 6])


def test_jsonl_shard_index_builds_incrementally_and_reuses_without_rescanning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Partial indexing stops once target is reached and never rescans covered chunks."""
    path = tmp_path / "incremental.jsonl"
    rows = [{"i": i, "pad": "a" * 40} for i in range(40)]
    _write_jsonl(path, rows)

    monkeypatch.setattr(jsonl_mod, "_INDEX_CHUNK_BYTES", 256)
    scan_calls = 0
    real_scan = jsonl_mod._scan_chunk_bounds

    def counting_scan(*args, **kwargs):
        nonlocal scan_calls
        scan_calls += 1
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(jsonl_mod, "_scan_chunk_bounds", counting_scan)

    shard = JsonlShard(path)
    assert shard[0] == rows[0]
    first_scans = scan_calls
    assert first_scans == 1  # Stopped after the first 256-byte chunk.

    # Re-reading indexed records performs zero scans.
    assert shard.getsamples([0, 1]) == [rows[0], rows[1]]
    assert scan_calls == first_scans

    # Requesting the last record scans only the remaining chunks once.
    assert shard[39] == rows[39]
    scans_after_end = scan_calls
    assert scans_after_end > first_scans

    # Subsequent shuffled reads reuse the cached index with zero scans.
    assert shard.getsamples([35, 12, 0, 39]) == [rows[35], rows[12], rows[0], rows[39]]
    assert scan_calls == scans_after_end


@pytest.mark.parametrize("metadata_entries", [0, 4])
def test_jsonl_shard_opener_shares_line_index_respecting_metadata_cache_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metadata_entries: int
) -> None:
    """JsonlShardOpener reuses line-offset indices across shard reopens when cached."""
    path = tmp_path / "data.jsonl"
    rows = [{"i": i} for i in range(16)]
    _write_jsonl(path, rows)
    locator = ShardLocator(
        dataset="demo",
        shard_id=0,
        format="jsonl",
        root=str(tmp_path),
        raw=ShardFile(basename=path.name, bytes=path.stat().st_size, hashes={}),
    )
    local_ref = LocalShardRef(
        raw=LocalShardFile(path=path, bytes=path.stat().st_size),
        extra={"length": len(rows)},
    )

    scans = 0
    real_scan = jsonl_mod._scan_chunk_bounds

    def counting_scan(*args, **kwargs):
        nonlocal scans
        scans += 1
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(jsonl_mod, "_scan_chunk_bounds", counting_scan)

    opener = JsonlShardOpener(metadata_cache_entries=metadata_entries)
    try:
        first = opener.open_shard(locator, local_ref)
        assert first.getsamples([0, 15]) == [rows[0], rows[15]]
        first.close()

        # Simulate cache eviction and re-download of an immutable shard at the same path.
        replacement = path.with_suffix(".replacement")
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)

        second = opener.open_shard(locator, local_ref)
        assert second.getsamples([1, 14]) == [rows[1], rows[14]]
        second.close()
        assert scans == (1 if metadata_entries else 2)
    finally:
        opener.close()

    # Closing the opener releases retained indices so a later open rescans.
    after_close = opener.open_shard(locator, local_ref)
    assert after_close.getsamples([2]) == [rows[2]]
    after_close.close()
    assert scans == (2 if metadata_entries else 3)


@pytest.mark.parametrize("payload", [b"", " \r\n\t\u00a0\r".encode("utf-8")])
def test_jsonl_shard_handles_empty_and_whitespace_only_files(
    tmp_path: Path, payload: bytes
) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_bytes(payload)

    shard = JsonlShard(path)
    assert len(shard) == 0
    with pytest.raises(IndexError, match="0"):
        _ = shard[0]
    with pytest.raises(IndexError, match="0"):
        _ = shard.getsamples([0])


def test_jsonl_shard_thread_safe_concurrent_index_and_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent readers sharing a cached line index see consistent records."""
    path = tmp_path / "concurrent.jsonl"
    rows = [{"i": i, "v": f"row-{i:04d}"} for i in range(600)]
    _write_jsonl(path, rows)

    monkeypatch.setattr(jsonl_mod, "_INDEX_CHUNK_BYTES", 2048)
    locator = ShardLocator(
        dataset="demo",
        shard_id=0,
        format="jsonl",
        root=str(tmp_path),
        raw=ShardFile(basename=path.name, bytes=path.stat().st_size, hashes={}),
    )
    local_ref = LocalShardRef(
        raw=LocalShardFile(path=path, bytes=path.stat().st_size),
        extra={"length": len(rows)},
    )
    opener = JsonlShardOpener(metadata_cache_entries=4)

    def worker(offset: int) -> None:
        for step in range(8):
            indices = [
                ((offset * 37 + step * 53 + j * 11) % len(rows)) for j in range(12)
            ]
            shard = opener.open_shard(locator, local_ref)
            try:
                got = shard.getsamples(indices)
            finally:
                shard.close()
            assert got == [rows[idx] for idx in indices]

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker, range(8)))
    finally:
        opener.close()


def test_jsonl_shard_partial_scan_exception_preserves_consistent_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An I/O failure mid-scan publishes prior chunks cleanly so retries recover."""
    path = tmp_path / "flaky.jsonl"
    rows = [{"i": i, "pad": "z" * 40} for i in range(30)]
    _write_jsonl(path, rows)

    monkeypatch.setattr(jsonl_mod, "_INDEX_CHUNK_BYTES", 256)
    real_open = Path.open
    fail_once = True

    class FlakyBinaryHandle:
        def __init__(self, inner: io.BufferedReader) -> None:
            self._inner = inner
            self._reads = 0

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def seek(self, offset: int) -> int:
            return self._inner.seek(offset)

        def read(self, size: int = -1) -> bytes:
            nonlocal fail_once
            self._reads += 1
            if fail_once and self._reads == 2:
                fail_once = False
                raise OSError("transient read error")
            return self._inner.read(size)

        def fileno(self) -> int:
            return self._inner.fileno()

    def flaky_open(self: Path, mode: str = "r", *args, **kwargs):
        handle = real_open(self, mode, *args, **kwargs)
        if self == path and "b" in mode:
            return FlakyBinaryHandle(handle)
        return handle

    shard = JsonlShard(path)
    with patch.object(Path, "open", flaky_open):
        with pytest.raises(OSError, match="transient read error"):
            shard.getsamples([29])

    # Partial progress is valid for early records and resuming succeeds for later ones.
    assert shard[0] == rows[0]
    assert shard.getsamples([29, 15, 0]) == [rows[29], rows[15], rows[0]]


@pytest.mark.parametrize("use_pread", [True, False])
def test_jsonl_shard_short_read_raises_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_pread: bool
) -> None:
    """A short read raises OSError instead of decoding truncated valid JSON."""
    path = tmp_path / "numbers.jsonl"
    path.write_bytes(b"1234\n5678\n")
    monkeypatch.setattr(jsonl_mod, "_HAS_PREAD", use_pread)

    shard = JsonlShard(path, file_size=path.stat().st_size)
    assert shard.getsamples([0, 1]) == [1234, 5678]

    # Truncating after indexing leaves b"56" at record 1's offset, which would
    # decode as valid JSON (56) if short reads were not rejected.
    path.write_bytes(b"1234\n56")
    with pytest.raises(OSError, match="Expected 5 bytes"):
        shard.getsamples([1])


@pytest.mark.parametrize("metadata_entries", [0, 4])
def test_jsonl_store_reuses_line_index_across_resilient_reopens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metadata_entries: int
) -> None:
    """build_multi_dataset_store wires JsonlFormat.create_opener across ResilientShard reopens."""
    rows = [{"i": i} for i in range(16)]
    _write_jsonl(tmp_path / "shard0.jsonl", rows)
    dataset = Dataset.from_path("demo", str(tmp_path))

    scans = 0
    real_scan = jsonl_mod._scan_chunk_bounds

    def counting_scan(*args, **kwargs):
        nonlocal scans
        scans += 1
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(jsonl_mod, "_scan_chunk_bounds", counting_scan)

    store = build_multi_dataset_store(
        {0: dataset},
        options=StoreOptions(metadata_cache_entries=metadata_entries),
    )
    try:
        view = store.for_dataset(0)
        shard, _ = view.open(0)
        assert shard.getsamples([0, 15])[0] == [rows[0], rows[15]]
        assert shard.getsamples([1, 14])[0] == [rows[1], rows[14]]
        assert shard[2][0] == rows[2]

        reopened, _ = view.open(0)
        assert reopened.getsamples([3, 12])[0] == [rows[3], rows[12]]
        assert scans == (1 if metadata_entries else 4)
    finally:
        store.close()


def test_jsonl_line_index_selects_uint32_under_4gib_and_uint64_above(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offset width is 4 bytes for shards under 4 GiB and 8 bytes at/above 4 GiB."""
    path = tmp_path / "widths.jsonl"
    rows = [{"i": i, "text": "x" * 20} for i in range(6)]
    _write_jsonl(path, rows)
    actual_size = path.stat().st_size

    small_idx = jsonl_mod._JsonlLineIndex(file_size=(1 << 32) - 1)
    assert small_idx._offsets.typecode == "I"
    assert small_idx._offsets.itemsize == 4
    assert JsonlShard(path, _line_index=small_idx).getsamples([0, 5]) == [
        rows[0],
        rows[5],
    ]

    large_idx = jsonl_mod._JsonlLineIndex(file_size=1 << 32)
    assert large_idx._offsets.typecode == "Q"
    assert large_idx._offsets.itemsize == 8
    assert JsonlShard(path, _line_index=large_idx).getsamples([0, 5]) == [
        rows[0],
        rows[5],
    ]

    unsized_idx = jsonl_mod._JsonlLineIndex()
    assert unsized_idx._offsets.typecode == "Q"
    assert unsized_idx._offsets.itemsize == 8

    # Opener chooses offset width from the uncompressed shard size in LocalShardRef.
    locator = ShardLocator(
        dataset="demo",
        shard_id=0,
        format="jsonl",
        root=str(tmp_path),
        raw=ShardFile(basename=path.name, bytes=actual_size, hashes={}),
    )
    opener = JsonlShardOpener(metadata_cache_entries=4)
    try:
        opened = opener.open_shard(
            locator,
            LocalShardRef(
                raw=LocalShardFile(path=path, bytes=actual_size),
                extra={"length": np.int64(len(rows))},
            ),
        )
        assert isinstance(opened, JsonlShard)
        assert len(opened) == len(rows)
        assert opened._line_index._offsets.typecode == "I"
        assert opened.getsamples([np.int64(0), np.int64(5)]) == [rows[0], rows[5]]
    finally:
        opener.close()

    # Offsets past 4 GiB remain exact under uint64.
    base = 1 << 32
    ends = jsonl_mod._scan_chunk_bounds(b'{"a":1}\n', base, np.uint64)
    assert ends.dtype == np.uint64
    assert ends.tolist() == [base + 8]

    # If a shard ever grows past the uint32 threshold during scanning, promote cleanly.
    monkeypatch.setattr(jsonl_mod, "_UINT32_LIMIT", 64)
    monkeypatch.setattr(jsonl_mod, "_INDEX_CHUNK_BYTES", 32)
    promoted = JsonlShard(path, file_size=32)
    assert promoted._line_index._offsets.typecode == "I"
    assert promoted.getsamples([0, 5]) == [rows[0], rows[5]]
    assert promoted._line_index._offsets.typecode == "Q"


def test_jsonl_coalesces_only_consecutive_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Consecutive records coalesce into one read; non-consecutive records do not."""
    path = tmp_path / "coalesce.jsonl"
    rows = [{"i": i} for i in range(6)]
    _write_jsonl(path, rows)

    shard = JsonlShard(path, file_size=path.stat().st_size)
    assert shard[5] == rows[5]  # Pre-populate the index.

    reads: list[tuple[int, int]] = []
    real_read_at = jsonl_mod._read_at

    def recording_read_at(handle, start: int, size: int) -> bytes:
        reads.append((start, size))
        return real_read_at(handle, start, size)

    monkeypatch.setattr(jsonl_mod, "_read_at", recording_read_at)

    # Consecutive rows issue a single coalesced read.
    assert shard.getsamples([1, 2, 3]) == [rows[1], rows[2], rows[3]]
    assert len(reads) == 1

    # Non-consecutive rows issue separate reads without reading the skipped row.
    reads.clear()
    assert shard.getsamples([0, 2, 4]) == [rows[0], rows[2], rows[4]]
    assert len(reads) == 3
