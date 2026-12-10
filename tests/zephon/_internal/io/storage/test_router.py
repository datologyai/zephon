from io import BytesIO
from pathlib import Path

import pytest

from zephon._internal.io.storage import (
    AzureBackend,
    GCSBackend,
    RouterStorageBackend,
    S3Backend,
)
from zephon._internal.io.storage.obstore import ObstoreBackend


class _DummyBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.walk_yields: list[tuple[str, int]] = []

    def open(self, path: str, mode: str = "rb", **kwargs):
        self.calls.append(("open", path))
        return path

    def exists(self, path: str) -> bool:
        self.calls.append(("exists", path))
        return True

    def download(self, src: str, dst: str, timeout: float | None = None) -> None:
        self.calls.append(("download", src))
        Path(dst).write_text("data", encoding="utf-8")

    def listdir(self, path: str) -> list[str]:
        self.calls.append(("listdir", path))
        return ["entry"]

    def stat(self, path: str):
        self.calls.append(("stat", path))
        return {"size": 1}

    def walk(self, path: str):
        self.calls.append(("walk", path))
        yield from self.walk_yields


class _RangeCapableBackend:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def read_range(
        self,
        path: str,
        start: int,
        *,
        end: int | None = None,
        length: int | None = None,
    ) -> bytes:
        self.calls.append(("read_range", path))
        data = b"0123456789"
        if end is not None:
            return data[start:end]
        if length is not None:
            return data[start : start + length]
        return data[start:]


class _NoRangeBackend:
    def __init__(self, payload: bytes = b"abcdefghij") -> None:
        self.calls: list[tuple[str, str]] = []
        self.payload = payload

    def open(self, path: str, mode: str = "rb", **kwargs):
        del kwargs
        self.calls.append(("open", path))
        assert mode == "rb"
        return BytesIO(self.payload)


class _NotImplementedRangeBackend(_NoRangeBackend):
    def read_range(
        self,
        path: str,
        start: int,
        *,
        end: int | None = None,
        length: int | None = None,
    ) -> bytes:
        del path, start, end, length
        raise NotImplementedError


def test_router_selects_s3(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = _DummyBackend()
    router = RouterStorageBackend()
    monkeypatch.setitem(router._backends, S3Backend, dummy)
    router.exists("s3://bucket/file")
    router.listdir("s3://bucket/")
    assert dummy.calls == [("exists", "s3://bucket/file"), ("listdir", "s3://bucket/")]


def test_router_selects_gcs(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = _DummyBackend()
    router = RouterStorageBackend()
    monkeypatch.setitem(router._backends, GCSBackend, dummy)
    router.stat("gs://bucket/file")
    assert dummy.calls == [("stat", "gs://bucket/file")]


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("s3://bucket/file", True),
        ("gs://bucket/file", True),
        ("gcs://bucket/file", True),
        ("az://container/file", True),
        ("azure://container/file", True),
        ("abfs://container/file", True),
        ("abfss://container/file", True),
        ("hf://org/dataset", False),
        ("dataset:v1/file", False),
        ("ftp://host/file", False),
    ],
)
def test_uses_obstore_identifies_routes_without_opening_storage(
    path: str, expected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_init(self) -> None:
        pytest.fail("classifying a path constructed an obstore backend")

    monkeypatch.setattr(ObstoreBackend, "__init__", unexpected_init)
    assert RouterStorageBackend.uses_obstore(path) is expected


def test_router_defaults_to_local(tmp_path: Path) -> None:
    router = RouterStorageBackend(local_root=tmp_path)
    local_file = tmp_path / "file.txt"
    local_file.write_text("local", encoding="utf-8")

    with router.open(str(local_file), "r", encoding="utf-8") as handle:
        assert handle.read() == "local"


def test_router_local_path_delegates_without_materializing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = RouterStorageBackend(local_root=tmp_path)
    assert router.local_path("part") == tmp_path / "part"
    remote = _DummyBackend()
    monkeypatch.setitem(router._backends, S3Backend, remote)
    assert router.local_path("s3://bucket/part") is None
    assert remote.calls == []


def test_router_delegates_custom_local_path_capability(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class MountedBackend:
        def local_path(self, path: str) -> Path:
            assert path == "s3://bucket/part"
            return tmp_path / "mounted-part"

    router = RouterStorageBackend()
    monkeypatch.setitem(router._backends, S3Backend, MountedBackend())
    assert router.local_path("s3://bucket/part") == tmp_path / "mounted-part"


@pytest.mark.parametrize(
    "path",
    [
        "az://cont/file",
        "azure://cont/file",
        "abfs://cont/file",
        "abfss://c@a.dfs.core.windows.net/f",
    ],
)
def test_router_selects_azure(monkeypatch: pytest.MonkeyPatch, path: str) -> None:
    dummy = _DummyBackend()
    router = RouterStorageBackend()
    monkeypatch.setitem(router._backends, AzureBackend, dummy)
    router.stat(path)
    assert router.is_cloud_path(path) is True
    assert dummy.calls == [("stat", path)]


def test_router_rejects_unknown_scheme(tmp_path: Path) -> None:
    router = RouterStorageBackend(local_root=tmp_path)

    with pytest.raises(ValueError, match="Unsupported storage URL scheme 'ftp'"):
        router.exists("ftp://host/path/file.bin")
    assert not (tmp_path / "ftp:").exists()


@pytest.mark.parametrize("path", ["dataset:v1/part.jsonl", "C:\\data\\file.bin"])
def test_router_treats_colon_paths_as_local(tmp_path: Path, path: str) -> None:
    router = RouterStorageBackend(local_root=tmp_path)
    assert router.is_cloud_path(path) is False


def test_router_reads_local_file_with_colon(tmp_path: Path) -> None:
    (tmp_path / "dataset:v1").mkdir()
    (tmp_path / "dataset:v1" / "part.jsonl").write_text("{}")

    router = RouterStorageBackend(local_root=tmp_path)
    assert router.exists("dataset:v1/part.jsonl") is True


def test_router_read_range_uses_backend_when_supported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy = _RangeCapableBackend()
    router = RouterStorageBackend()
    monkeypatch.setitem(router._backends, S3Backend, dummy)

    out = router.read_range("s3://bucket/file.bin", 2, length=4)

    assert out == b"2345"
    assert dummy.calls == [("read_range", "s3://bucket/file.bin")]


def test_router_read_range_falls_back_when_method_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy = _NoRangeBackend()
    router = RouterStorageBackend()
    monkeypatch.setitem(router._backends, S3Backend, dummy)

    out = router.read_range("s3://bucket/payload.bin", 3, length=3)

    assert out == b"def"
    assert dummy.calls == [("open", "s3://bucket/payload.bin")]


def test_router_read_range_falls_back_when_not_implemented(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dummy = _NotImplementedRangeBackend()
    router = RouterStorageBackend()
    monkeypatch.setitem(router._backends, S3Backend, dummy)

    out = router.read_range("s3://bucket/payload2.bin", 4, end=8)

    assert out == b"efgh"
    assert dummy.calls == [("open", "s3://bucket/payload2.bin")]


def test_router_read_range_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = _RangeCapableBackend()
    router = RouterStorageBackend()
    monkeypatch.setitem(router._backends, S3Backend, dummy)

    with pytest.raises(ValueError, match="start must be non-negative"):
        router.read_range("s3://bucket/file.bin", -1, length=2)

    with pytest.raises(ValueError, match="Specify at most one of end or length"):
        router.read_range("s3://bucket/file.bin", 0, end=2, length=1)


# ---------- walk() ---------- #


def test_router_walk_delegates_to_s3(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = _DummyBackend()
    dummy.walk_yields = [("tokenizer.json", 8), ("config.json", 4)]
    router = RouterStorageBackend()
    monkeypatch.setitem(router._backends, S3Backend, dummy)
    out = list(router.walk("s3://bucket/tok/"))

    assert out == [("tokenizer.json", 8), ("config.json", 4)]
    assert dummy.calls == [("walk", "s3://bucket/tok/")]


def test_router_walk_delegates_to_gcs(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy = _DummyBackend()
    dummy.walk_yields = [("file.json", 12)]
    router = RouterStorageBackend()
    monkeypatch.setitem(router._backends, GCSBackend, dummy)
    assert list(router.walk("gs://bucket/dir/")) == [("file.json", 12)]
    assert dummy.calls == [("walk", "gs://bucket/dir/")]

    dummy.calls.clear()
    assert list(router.walk("gcs://bucket/dir/")) == [("file.json", 12)]
    assert dummy.calls == [("walk", "gcs://bucket/dir/")]


def test_router_walk_routes_local_paths_to_local_backend(tmp_path: Path) -> None:
    """Local paths walk the filesystem via ``Path.rglob``."""
    (tmp_path / "a.txt").write_text("hi", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.json").write_text("12", encoding="utf-8")

    router = RouterStorageBackend(local_root=tmp_path)
    out = sorted(router.walk(str(tmp_path)))
    assert out == [("a.txt", 2), ("sub/b.json", 2)]


def test_router_walk_rejects_unknown_scheme(tmp_path: Path) -> None:
    router = RouterStorageBackend(local_root=tmp_path)
    with pytest.raises(ValueError, match="Unsupported storage URL scheme"):
        list(router.walk("ftp://host/path"))


def test_router_walk_is_lazy(monkeypatch: pytest.MonkeyPatch) -> None:
    """The returned iterator must not drain the backend eagerly."""
    yielded_so_far: list[tuple[str, int]] = []

    def slow_walk(self, path: str):  # noqa: ARG001
        for item in [("a", 1), ("b", 2), ("c", 3)]:
            yielded_so_far.append(item)
            yield item

    dummy = _DummyBackend()
    dummy.walk = slow_walk.__get__(dummy, _DummyBackend)  # type: ignore[method-assign]
    router = RouterStorageBackend()
    monkeypatch.setitem(router._backends, S3Backend, dummy)
    it = router.walk("s3://bucket/p/")

    assert next(it) == ("a", 1)
    assert yielded_so_far == [("a", 1)]
    # And the rest only arrive when asked.
    assert list(it) == [("b", 2), ("c", 3)]


def test_router_canonical_root_is_identity_for_local_and_object_stores(
    tmp_path: Path,
) -> None:
    pytest.importorskip("obstore")
    router = RouterStorageBackend(local_root=tmp_path)
    assert router.canonical_root(str(tmp_path), fmt="jsonl") == str(tmp_path)
    assert router.canonical_root("s3://bucket/data") == "s3://bucket/data"
    assert (
        router.canonical_root("gs://bucket/data", fmt="parquet") == "gs://bucket/data"
    )
