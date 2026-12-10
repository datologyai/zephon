from __future__ import annotations

import json
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import Iterable

import pytest

from tests._helpers import zstd
from zephon import Pipeline as PublicPipeline
from zephon.io.dataset import Dataset
from zephon.work.base import MixtureReadConfig, MixtureReadMode
from zephon.work.static_mixture import StaticMixtureWorkSource

pytestmark = pytest.mark.integration


def test_jsonl_explicit_cache_root_enables_staging(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.mkdir()
    shard = source / "data.jsonl"
    shard.write_text('{"text": "hello"}\n{"text": "world"}\n', encoding="utf-8")
    dataset = Dataset.from_path("demo", str(source), fmt="jsonl")
    work = StaticMixtureWorkSource(
        [dataset], {"demo": 1.0}, chunk_size=2, shuffle_shards=False
    )
    cache_root = tmp_path / "cache"
    pipeline = (
        PublicPipeline(work)
        .decode_text()
        .options(
            runner="inline",
            mtp_mode=False,
            io_options={"cache": {"root": str(cache_root), "limit_bytes": 1 << 20}},
        )
    )

    records = list(pipeline)

    assert sorted(record.payload["text"] for record in records) == ["hello", "world"]
    assert (cache_root / "demo" / "data.jsonl").read_bytes() == shard.read_bytes()


def _write_jsonl_dir(
    root: Path,
    shard_files: int,
    values: Iterable[int],
    language: str,
    zstd_compressed: bool = False,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    vals = list(values)
    # Split values across shard_files as evenly as possible
    per = len(vals) // shard_files
    extra = len(vals) % shard_files
    offset = 0
    for f in range(shard_files):
        take = per + (1 if f < extra else 0)
        chunk = vals[offset : offset + take]
        offset += take
        lines = []
        for v in chunk:
            meta = {
                "language": language,
                # Alternate license deterministically to exercise metadata shape
                "license": "MIT" if (v // 2) % 2 == 0 else "CC",
            }
            lines.append(json.dumps({"text": int(v), "meta": meta}))
        text = "\n".join(lines) + "\n"
        if not zstd_compressed:
            (root / f"data_{f}.jsonl").write_text(text, encoding="utf-8")
            continue
        with zstd.open(root / f"data_{f}.jsonl.zst", "wt", encoding="utf-8") as fh:
            fh.write(text)


def _prepare_datasets(
    tmp: Path, total: int = 600, files: int = 6, zstd_compressed: bool = False
) -> tuple[Dataset, Dataset]:
    # Even numbers → JavaScript; odd numbers → HTML
    js_vals = list(range(0, total, 2))
    html_vals = list(range(1, total, 2))

    js_dir = tmp / "js"
    html_dir = tmp / "html"
    _write_jsonl_dir(js_dir, files, js_vals, "JavaScript", zstd_compressed)
    _write_jsonl_dir(html_dir, files, html_vals, "HTML", zstd_compressed)

    ds_js = Dataset.from_path("JavaScript", str(js_dir), fmt="jsonl")
    ds_html = Dataset.from_path("HTML", str(html_dir), fmt="jsonl")
    return ds_js, ds_html


def _project_items(pipe: PublicPipeline) -> list[tuple[str, int]]:
    from zephon.types import SampleRecord

    id_to_name: dict[int, str] = {
        i: ds.name for i, ds in pipe.ws.datasets_by_id.items()
    }
    out: list[tuple[str, int]] = []
    for rec in pipe:
        assert isinstance(rec, SampleRecord)
        ds_id = int(rec.meta.sample_id[0])
        name = id_to_name.get(ds_id, str(ds_id))
        payload = rec.payload
        assert isinstance(payload, dict)
        val = int(payload.get("text", 0))
        out.append((name, val))
    return out


def _run_pipeline(
    datasets: tuple[Dataset, Dataset],
    *,
    deterministic: bool,
    workers: int,
    chunk_size: int,
    mode: MixtureReadMode,
    cache_enabled: bool = False,
    cache_root: Path | None = None,
    stage_prefetch: int = 0,
    final_prefetch: int = 0,
    runner_kind: str = "threads",
) -> list[tuple[str, int]]:
    ds_js, ds_html = datasets
    mixture = {ds_js.name: 0.6, ds_html.name: 0.4}
    work = StaticMixtureWorkSource(
        [ds_js, ds_html],
        mixture,
        chunk_size=chunk_size,
        seed=123,
        shuffle_shards=True,
        shuffle_within_shard=True,
    )

    pipe = PublicPipeline(work)
    pipe = pipe.decode_text()
    pipe = pipe._delay(max_delay_ms=2.0, parallelism=8)
    pipe = pipe.tokenize(
        tokenizer_id="__fallback__",
        field="text",
        parallelism=8,
        preserve_upstream_payload=True,
    )
    pipe = pipe.options(
        deterministic=deterministic,
        runner=runner_kind,
        max_workers=workers,
        default_stage_prefetch=stage_prefetch,
        prefetch_batches=final_prefetch,
        mixture_config=MixtureReadConfig(mode=mode, seed=999),
        io_options={
            "cache": {
                "enabled": cache_enabled,
                "root": str(cache_root) if cache_root else None,
            }
        },
    )
    return _project_items(pipe)


def _build_repro_param_cases() -> list[pytest.ParameterSet]:
    chunk_sizes = [32]
    worker_counts = [2, 8]
    cases: list[pytest.ParameterSet] = []

    def add_cases(
        runner_kind: str,
        modes: Iterable[MixtureReadMode],
        cache_options: Iterable[bool],
        stage_prefetch_values: Iterable[int],
        final_prefetch_values: Iterable[int],
    ) -> None:
        for (
            chunk_size,
            workers,
            mode,
            cache_enabled,
            stage_prefetch,
            final_prefetch,
        ) in product(
            chunk_sizes,
            worker_counts,
            modes,
            cache_options,
            stage_prefetch_values,
            final_prefetch_values,
        ):
            case_id = (
                f"{runner_kind}-w{workers}-mode-{mode.name}-cache-"
                f"{'on' if cache_enabled else 'off'}-stage{stage_prefetch}-final{final_prefetch}"
            )
            cases.append(
                pytest.param(
                    chunk_size,
                    workers,
                    mode,
                    cache_enabled,
                    stage_prefetch,
                    final_prefetch,
                    runner_kind,
                    id=case_id,
                )
            )

    add_cases(
        "threads",
        [MixtureReadMode.WEIGHTED_ROUND_ROBIN, MixtureReadMode.WEIGHTED_RANDOM],
        [False, True],
        [0, 4],
        [0, 16],
    )
    add_cases(
        "inline",
        [MixtureReadMode.WEIGHTED_ROUND_ROBIN],
        [True],
        [0],
        [0],
    )
    add_cases(
        "process",
        [MixtureReadMode.WEIGHTED_ROUND_ROBIN],
        [True],
        [0],
        [0],
    )
    return cases


_JSONL_REPRO_CASES = _build_repro_param_cases()


@pytest.mark.parametrize("runner_kind", ["threads", "inline", "process"])
def test_jsonl_integration_filter_js_and_html(tmp_path: Path, runner_kind: str) -> None:
    ds_js, ds_html = _prepare_datasets(tmp_path, total=200, files=4)

    # Only JS dataset using public API
    work_js = StaticMixtureWorkSource([ds_js], {ds_js.name: 1.0}, chunk_size=32, seed=1)
    pipe_js = (
        PublicPipeline(work_js)
        .decode_text()
        ._delay(max_delay_ms=2.0, parallelism=8)
        .tokenize(
            tokenizer_id="__fallback__",
            field="text",
            parallelism=8,
            preserve_upstream_payload=True,
        )
    )
    pipe_js = pipe_js.options(
        deterministic=True,
        runner=runner_kind,
        mixture_config=MixtureReadConfig(
            mode=MixtureReadMode.WEIGHTED_ROUND_ROBIN, seed=7
        ),
    )
    out_js = _project_items(pipe_js)
    assert out_js, "No outputs for JS"
    assert all(name == "JavaScript" and (val % 2 == 0) for name, val in out_js)

    # Only HTML dataset using public API
    work_html = StaticMixtureWorkSource(
        [ds_html], {ds_html.name: 1.0}, chunk_size=32, seed=2
    )
    pipe_html = (
        PublicPipeline(work_html)
        .decode_text()
        ._delay(max_delay_ms=2.0, parallelism=8)
        .tokenize(
            tokenizer_id="__fallback__",
            field="text",
            parallelism=8,
            preserve_upstream_payload=True,
        )
    )
    pipe_html = pipe_html.options(
        deterministic=True,
        runner=runner_kind,
        mixture_config=MixtureReadConfig(
            mode=MixtureReadMode.WEIGHTED_ROUND_ROBIN, seed=7
        ),
    )
    out_html = _project_items(pipe_html)
    assert out_html, "No outputs for HTML"
    assert all(name == "HTML" and (val % 2 == 1) for name, val in out_html)


@pytest.mark.parametrize(
    "chunk_size, workers, mode, cache_enabled, stage_prefetch, final_prefetch, runner_kind",
    _JSONL_REPRO_CASES,
)
def test_jsonl_integration_reproducibility(
    tmp_path: Path,
    chunk_size: int,
    workers: int,
    mode: MixtureReadMode,
    cache_enabled: bool,
    stage_prefetch: int,
    final_prefetch: int,
    repro_iters: int,
    runner_kind: str,
) -> None:
    datasets = _prepare_datasets(tmp_path, total=300, files=3)

    # Run N times with base workers and N times with doubled workers
    runs_a: list[list[tuple[str, int]]] = []
    runs_b: list[list[tuple[str, int]]] = []

    for _ in range(repro_iters):
        out_a = _run_pipeline(
            datasets,
            deterministic=True,
            workers=workers,
            chunk_size=chunk_size,
            mode=mode,
            cache_enabled=cache_enabled,
            cache_root=tmp_path / ".cache",
            stage_prefetch=stage_prefetch,
            final_prefetch=final_prefetch,
            runner_kind=runner_kind,
        )
        runs_a.append(out_a)

    for _ in range(repro_iters):
        out_b = _run_pipeline(
            datasets,
            deterministic=True,
            workers=workers * 2,
            chunk_size=chunk_size,
            mode=mode,
            cache_enabled=cache_enabled,
            cache_root=tmp_path / ".cache",
            stage_prefetch=stage_prefetch,
            final_prefetch=final_prefetch,
            runner_kind=runner_kind,
        )
        runs_b.append(out_b)

    for i in range(1, len(runs_a)):
        assert runs_a[i] == runs_a[0]
    for i in range(1, len(runs_b)):
        assert runs_b[i] == runs_b[0]
    assert runs_a[0] == runs_b[0]


@pytest.mark.parametrize("runner_kind", ["process", "inline"])
def test_jsonl_runner_threads_parity(tmp_path: Path, runner_kind: str) -> None:
    datasets = _prepare_datasets(tmp_path, total=120, files=4)
    common_kwargs = dict(
        deterministic=True,
        workers=4,
        chunk_size=32,
        mode=MixtureReadMode.WEIGHTED_ROUND_ROBIN,
        cache_enabled=False,
        cache_root=tmp_path / ".cache",
        stage_prefetch=2,
        final_prefetch=8,
    )
    out_threads = _run_pipeline(datasets, runner_kind="threads", **common_kwargs)
    out_inline = _run_pipeline(datasets, runner_kind=runner_kind, **common_kwargs)
    assert out_threads == out_inline


def test_compressed_jsonl_matches_plain(tmp_path: Path) -> None:
    common_kwargs = dict(
        deterministic=True,
        workers=4,
        chunk_size=32,
        mode=MixtureReadMode.WEIGHTED_ROUND_ROBIN,
        cache_enabled=True,
        stage_prefetch=0,
        final_prefetch=0,
        runner_kind="threads",
    )
    plain = _run_pipeline(
        _prepare_datasets(tmp_path / "plain", total=240, files=3),
        cache_root=tmp_path / "plain-cache",
        **common_kwargs,
    )
    compressed = _run_pipeline(
        _prepare_datasets(
            tmp_path / "compressed", total=240, files=3, zstd_compressed=True
        ),
        cache_root=tmp_path / "compressed-cache",
        **common_kwargs,
    )
    assert plain
    assert compressed == plain


@pytest.mark.xfail(
    reason=(
        "StaticMixtureWorkSource currently drops the remainder when count % chunk_size != 0. "
        "We want to allow generating a final chunk smaller than chunk_size "
        "(exhausted policy: 'emit_partial')."
    ),
    strict=True,
)
def test_jsonl_emits_partial_final_chunk_xfail(tmp_path: Path) -> None:
    # Use existing helpers to build datasets; pick a total that leaves remainder
    # for the JS side (evens 0..256 → 129 items; 129 % 16 == 1).
    ds_js, _ = _prepare_datasets(tmp_path, total=257, files=3)

    chunk_size = 16

    # Single-dataset mixture; no shuffling so reasoning is straightforward.
    work = StaticMixtureWorkSource(
        [ds_js],
        {ds_js.name: 1.0},
        chunk_size=chunk_size,
        seed=123,
        shuffle_shards=False,
        shuffle_within_shard=False,
    )

    pipe = (
        PublicPipeline(work)
        .decode_text()
        .tokenize(
            tokenizer_id="__fallback__",
            field="text",
            parallelism=2,
            preserve_upstream_payload=True,
        )
        .options(
            deterministic=True,
            canonical_replicas=1,
            world_size=1,
            global_rank=0,
            dp_degree=1,
            dp_group_id=0,
            mapping_strategy="contiguous",
            max_workers=4,
        )
    )

    out = _project_items(pipe)  # -> List[Tuple[name, val]]

    # Desired future behavior: do NOT drop the tail; emit a 1-sample final chunk.
    expected_js_count = (257 + 1) // 2  # evens in [0..256] => 129
    assert len(out) == expected_js_count, (
        f"expected {expected_js_count}, got {len(out)}"
    )

    # And the last even (256) should be present.
    values = [v for _, v in out]
    assert 256 in values, "final remainder sample (256) should not be dropped"


def test_pipeline_reads_dataset_created_after_configuration(tmp_path: Path) -> None:
    root = tmp_path / "events"
    dataset = Dataset.from_path("events", str(root))
    source = StaticMixtureWorkSource([dataset], {"events": 1.0}, chunk_size=1)
    pipeline = (
        PublicPipeline(source).decode_text().options(runner="inline", mtp_mode=False)
    )
    root.mkdir()
    (root / "0.jsonl").write_text('{"text":"ready"}\n')
    assert [row.payload["text"] for row in pipeline] == ["ready"]


def test_mtp_restore_keeps_discovered_dataset_when_symlink_moves(
    tmp_path: Path,
) -> None:
    for name in ("A", "B"):
        root = tmp_path / name
        root.mkdir()
        (root / "records.jsonl").write_text(
            "".join(json.dumps({"text": f"{name}{i}"}) + "\n" for i in range(3))
        )
    alias = tmp_path / "current"
    alias.symlink_to(tmp_path / "A", target_is_directory=True)
    dataset = Dataset.from_path("events", str(alias))
    work = StaticMixtureWorkSource(
        [dataset],
        {"events": 1.0},
        chunk_size=1,
        shuffle_shards=False,
        shuffle_within_shard=False,
    )
    pipeline = (
        PublicPipeline(work)
        .decode_text()
        .options(runner="inline", mtp_mode=True, mp_context="spawn")
    )
    it = iter(pipeline)
    try:
        assert next(it).payload["text"] == "A0"
        checkpoint = pipeline.checkpoint()
    finally:
        it.close()
    alias.unlink()
    alias.symlink_to(tmp_path / "B", target_is_directory=True)
    pipeline.restore(checkpoint)
    assert [record.payload["text"] for record in pipeline] == ["A1", "A2"]
    assert dataset.path == str((tmp_path / "A").resolve())

    renamed = replace(dataset, name="renamed")
    assert len(renamed) == 3
    copied_pipeline = (
        PublicPipeline(
            StaticMixtureWorkSource(
                [renamed],
                {"renamed": 1.0},
                chunk_size=1,
                shuffle_shards=False,
                shuffle_within_shard=False,
            )
        )
        .decode_text()
        .options(runner="inline", mtp_mode=False)
    )
    assert [record.payload["text"] for record in copied_pipeline] == ["A0", "A1", "A2"]


def test_mtp_length_reuses_child_catalog_after_eager_count(tmp_path: Path) -> None:
    source = tmp_path / "data"
    source.mkdir()
    shard = source / "records.jsonl"
    shard.write_text('{"text":"one"}\n{"text":"two"}\n')
    dataset = Dataset.from_path("events", str(source))
    assert len(dataset) == 2
    pipe = (
        PublicPipeline(
            StaticMixtureWorkSource([dataset], {"events": 1.0}, chunk_size=1)
        )
        .decode_text()
        .options(
            runner="inline",
            mtp_mode=True,
            mp_context="spawn",
            io_options={
                "cache": {"root": str(tmp_path / "cache"), "limit_bytes": 1 << 20}
            },
        )
    )
    assert sorted(row.payload["text"] for row in pipe) == ["one", "two"]
    # The trainer can read the child's catalog even when the source is unavailable.
    shard.unlink()
    assert len(dataset) == 2


def test_mtp_rejects_shard_growth_after_mixture_planning(tmp_path: Path) -> None:
    shard = tmp_path / "records.jsonl"
    shard.write_text('{"text":"one"}\n{"text":"two"}\n')
    dataset = Dataset.from_path("events", str(tmp_path))
    work = StaticMixtureWorkSource([dataset], {"events": 1.0}, chunk_size=1)
    pipe = (
        PublicPipeline(work)
        .decode_text()
        .options(runner="inline", mtp_mode=True, mp_context="spawn")
    )
    assert len(pipe.ws) == 2
    with shard.open("a") as out:
        out.write('{"text":"three"}\n')

    with pytest.raises(RuntimeError, match="changed during catalog discovery"):
        next(iter(pipe))
    assert len(dataset) == len(pipe.ws) == 2
