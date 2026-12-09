"""Exercise real obstore metadata and shard reads across process boundaries."""

from __future__ import annotations

import multiprocessing as mp
import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

import pytest

from zephon import Pipeline
from zephon._internal.io.catalog import ShardCatalogHandle, set_catalog_dir
from zephon._internal.io.catalog.io import SCHEMA_VERSION
from zephon.build_index import build_index
from zephon.io.dataset import Dataset
from zephon.io.options import StoreOptions
from zephon.work.static_mixture import StaticMixtureWorkSource
from zephon.work.token_estimation import TokenEstimation

pytestmark = pytest.mark.integration


def _read_cloud(
    cache: Path, worker_ctx: str, mtp_ctx: str | None, scenario: str
) -> None:
    dataset = Dataset.from_path("demo", "s3://bucket/data", fmt="jsonl")
    if scenario in {"after_count", "reject_fork_after_count"}:
        assert len(dataset) == 2
    pinned = scenario == "daemon_pinned"
    work = StaticMixtureWorkSource(
        [dataset],
        {"demo": 1.0},
        chunk_size=2,
        token_estimation=TokenEstimation(primer=1.0) if pinned else None,
    )
    pipe = (
        Pipeline(work)
        .decode_text()
        .options(
            runner="inline" if pinned else "process",
            max_workers=1,
            mtp_mode=mtp_ctx is not None,
            mp_context=worker_ctx,
            mtp_mp_context=mtp_ctx,
            io_options={"cache": {"root": str(cache), "limit_bytes": 1 << 20}},
        )
    )
    if scenario == "reject_fork_after_count":
        with pytest.raises(RuntimeError, match="Cannot fork after Zephon used obstore"):
            list(pipe)
        return
    if scenario == "catalog_removed":
        attach = ShardCatalogHandle.attach_locally
        parent = os.getpid()
        removed = []

        def remove_before_attach(handle, directory):
            if os.getpid() == parent and handle.fingerprint and not removed:
                removed.append(handle.fingerprint)
                (directory / f"v{SCHEMA_VERSION}" / handle.fingerprint).unlink()
                # Simulate another engine selecting its own cache in this process.
                set_catalog_dir(
                    StoreOptions.from_any(
                        {"cache": {"root": str(cache.parent / "other")}}
                    )
                )
            return attach(handle, directory)

        with patch.object(ShardCatalogHandle, "attach_locally", remove_before_attach):
            records = list(pipe)
        assert len(removed) == 1
    else:
        records = list(pipe)
    assert sorted(r.payload["text"] for r in records) == ["hello", "world"]


@pytest.mark.skipif("fork" not in mp.get_all_start_methods(), reason="requires fork")
@pytest.mark.parametrize(
    ("worker_ctx", "mtp_ctx", "scenario"),
    [
        ("fork", None, "cold"),
        ("fork", None, "daemon_pinned"),
        ("fork", None, "catalog_removed"),
        ("fork", "spawn", "cold"),
        ("fork", "fork", "cold"),
        ("spawn", None, "cold"),
        ("fork", "spawn", "after_count"),
        ("fork", None, "reject_fork_after_count"),
    ],
)
def test_cloud_pipeline_startup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    worker_ctx: str,
    mtp_ctx: str | None,
    scenario: str,
) -> None:
    pytest.importorskip("obstore")
    root = tmp_path / "bucket" / "data"
    root.mkdir(parents=True)
    (root / "data.jsonl").write_text('{"text":"hello"}\n{"text":"world"}\n')
    build_index("jsonl", root, progress=False)
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=tmp_path)
    )
    monkeypatch.setenv("S3_ENDPOINT_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    # Fresh interpreter with no pytest plugins or HTTP server threads to inherit.
    proc = mp.get_context("spawn").Process(
        target=_read_cloud,
        args=(tmp_path / "cache", worker_ctx, mtp_ctx, scenario),
        daemon=scenario == "daemon_pinned",
    )
    try:
        proc.start()
        proc.join(45)
        assert proc.exitcode == 0
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join()
        server.shutdown()
        server.server_close()
        thread.join()
