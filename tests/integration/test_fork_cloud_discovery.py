"""Exercise real obstore metadata and shard reads across process boundaries."""

from __future__ import annotations

import multiprocessing as mp
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from zephon import Pipeline
from zephon.build_index import build_index
from zephon.io.dataset import Dataset
from zephon.work.static_mixture import StaticMixtureWorkSource
from zephon.work.token_estimation import TokenEstimation

pytestmark = pytest.mark.integration


def _one_token(payload: object) -> int:
    return 1


def _read_cloud(
    cache: Path, worker_ctx: str, mtp_ctx: str | None, scenario: str
) -> None:
    fmt = None if scenario == "space_inferred" else "jsonl"
    dataset = Dataset.from_path("demo", "s3://bucket/data", fmt=fmt)
    if scenario in {
        "after_count",
        "checkpoint_after_count",
        "reject_fork_after_count",
        "ratio_hit",
        "ratio_miss",
        "dirty_mtp",
    }:
        assert len(dataset) == 2
    datasets = [dataset]
    estimation = None
    if scenario in {
        "daemon_pinned",
        "checkpoint_pinned",
        "dirty_mtp",
        "space_during_priming",
    }:
        estimation = TokenEstimation(primer=1.0)
    elif scenario in {"seed_ratios", "ratio_hit", "ratio_miss"}:
        estimation = TokenEstimation(
            measure=_one_token, calibration_samples=2, calibration_shards_min=1
        )
    if scenario.startswith("space_"):
        datasets.append(
            Dataset.from_path("local", str(cache.parent / "parquet"), fmt="parquet")
        )
    work = StaticMixtureWorkSource(
        datasets,
        dict.fromkeys((ds.name for ds in datasets), 1.0 / len(datasets)),
        chunk_size=2,
        token_estimation=estimation,
    )
    pipe = (
        Pipeline(work)
        .decode_text()
        .options(
            runner="inline" if scenario == "daemon_pinned" else "process",
            max_workers=1,
            mtp_mode=mtp_ctx is not None,
            mp_context=worker_ctx,
            mtp_mp_context=mtp_ctx,
            io_options={
                "cache": {"root": str(cache), "limit_bytes": 1 << 20},
                "parquet": {"rg_cache": {"enabled": True, "limit_bytes": 1 << 60}}
                if scenario.startswith("space_")
                else {},
            },
        )
    )
    if scenario.startswith("space_"):
        with pytest.raises(
            RuntimeError, match="Configured cache limit does not fit"
        ) as error:
            list(pipe)
        assert str(cache) in str(error.value)
        assert not list(cache.rglob("*.fp"))
        assert (cache.parent / "requests.log").exists() == (
            scenario == "space_inferred"
        )
        return
    if scenario.startswith("checkpoint_"):
        assert pipe.checkpoint()
    if scenario in {"reject_fork_after_count", "ratio_miss", "dirty_mtp"} or (
        scenario == "checkpoint_after_count" and (mtp_ctx or worker_ctx) == "fork"
    ):
        with pytest.raises(RuntimeError, match="Cannot fork after Zephon used obstore"):
            list(pipe)
        return
    records = list(pipe)
    assert sorted(r.payload["text"] for r in records) == ["hello", "world"]
    if mtp_ctx is not None:
        requests = cache.parent / "requests.log"
        before = requests.stat().st_size
        assert len(dataset) == 2
        assert requests.stat().st_size == before


@pytest.mark.skipif("fork" not in mp.get_all_start_methods(), reason="requires fork")
@pytest.mark.parametrize(
    ("worker_ctx", "mtp_ctx", "scenario"),
    [
        ("fork", None, "cold"),
        ("fork", None, "daemon_pinned"),
        ("fork", "spawn", "cold"),
        ("fork", "fork", "cold"),
        ("spawn", None, "cold"),
        ("fork", "spawn", "after_count"),
        ("fork", "spawn", "checkpoint_after_count"),
        ("fork", None, "checkpoint_after_count"),
        ("fork", "fork", "checkpoint_after_count"),
        ("fork", None, "reject_fork_after_count"),
        ("fork", "spawn", "checkpoint_pinned"),
        ("spawn", "fork", "checkpoint_pinned"),
        ("spawn", "fork", "checkpoint_samples"),
        ("fork", "spawn", "checkpoint_samples"),
        ("fork", None, "checkpoint_samples"),
        ("spawn", "fork", "dirty_mtp"),
        ("fork", "spawn", "ratio_hit"),
        ("fork", "spawn", "ratio_miss"),
        ("fork", None, "space_at_engine"),
        ("fork", None, "space_inferred"),
        ("fork", None, "space_during_priming"),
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

    if scenario.startswith("space_"):
        import pyarrow as pa
        import pyarrow.parquet as pq

        local = tmp_path / "parquet"
        local.mkdir()
        pq.write_table(pa.table({"text": ["alpha", "beta"]}), local / "part.parquet")

    class Handler(SimpleHTTPRequestHandler):
        def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
            with (tmp_path / "requests.log").open("a") as log:
                print(self.requestline, file=log)

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=tmp_path))
    monkeypatch.setenv("S3_ENDPOINT_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    # Fresh interpreter with no pytest plugins or HTTP server threads to inherit.
    try:
        scenarios = ["seed_ratios", scenario] if scenario == "ratio_hit" else [scenario]
        for run in scenarios:
            proc = mp.get_context("spawn").Process(
                target=_read_cloud,
                args=(tmp_path / "cache", worker_ctx, mtp_ctx, run),
                daemon=run == "daemon_pinned",
            )
            proc.start()
            try:
                proc.join(45)
                assert proc.exitcode == 0
            finally:
                if proc.is_alive():
                    proc.kill()
                    proc.join()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
