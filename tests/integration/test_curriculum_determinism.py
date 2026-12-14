# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Curriculum schedules produce the same stream under any execution config.

Every test compares a candidate run against an inline, unprefetched,
single-worker reference built from the same datasets, seed, schedule,
``chunk_size`` and ``canonical_replicas``.
"""

from __future__ import annotations

import functools
import hashlib
import random
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import pytest

from zephon import Pipeline
from zephon.io import Dataset, InMemoryShard
from zephon.types import SampleBatch, SampleRecord
from zephon.work import (
    MixtureSchedule,
    PiecewiseConstantSchedule,
    PiecewiseLinearSchedule,
    ScheduledMixtureWorkSource,
    StepMixturePlan,
    TokenEstimation,
)

# Several tests cut checkpoints mid-window on purpose.
pytestmark = [
    pytest.mark.integration,
    pytest.mark.filterwarnings("ignore:.*Checkpoint taken mid-window.*:RuntimeWarning"),
]

CANONICAL_REPLICAS = 4
CHUNK_SIZE = 8
ROUND_SIZE = CANONICAL_REPLICAS * CHUNK_SIZE
# batch(1) with 8 records per step is 2 batches per lane per step; a round is
# 4 steps, so a phase at step 5 or 27 lands mid-round and one at 16 on a round.
SAMPLES_PER_STEP = 8
NAMES = ("alpha", "beta", "gamma")
ROUNDS_TO_CONSUME = 13
RECORDS_TO_CONSUME = ROUNDS_TO_CONSUME * ROUND_SIZE

SINGLE_PASS_APIS = ("single_pass", "single_pass_tokens", "token_positions")
APIS = ["chunk_rounds", "step_phases", "step_ramps", *SINGLE_PASS_APIS]
CHUNK_ROUND_APIS = ("chunk_rounds", *SINGLE_PASS_APIS)

INLINE: dict[str, Any] = {}
THREADS_RACY: dict[str, Any] = {
    "runner": "threads",
    "max_workers": 8,
    "default_stage_prefetch": 16,
    "prefetch_batches": 64,
    "op_queue_capacity": 1,
}
THREADS_SMALL: dict[str, Any] = {
    "runner": "threads",
    "max_workers": 3,
    "default_stage_prefetch": 1,
    "prefetch_batches": 1,
}
PROCESS: dict[str, Any] = {
    "runner": "process",
    "max_workers": 3,
    "default_stage_prefetch": 4,
    "prefetch_batches": 8,
}
MTP: dict[str, Any] = {
    "mtp_mode": True,
    "max_workers": 8,
    "default_stage_prefetch": 8,
    "prefetch_batches": 32,
}

RecordKey = tuple[int, int, int, tuple[int, ...], tuple[tuple[int, int], ...], str]


def _make_dataset(name: str, sample_count: int = 4_096, shards: int = 4) -> Dataset:
    per_shard = sample_count // shards
    return Dataset.from_dict(
        name,
        {
            shard: InMemoryShard(
                [
                    {
                        "text": f"{name}-{shard * per_shard + i}",
                        "n": shard * per_shard + i,
                    }
                    for i in range(per_shard)
                ]
            )
            for shard in range(shards)
        },
    )


def _default_datasets() -> list[Dataset]:
    return [_make_dataset(name) for name in NAMES]


def _chunk_round_schedule() -> MixtureSchedule:
    # Changes at rounds 2, 5, 9 and 12, with a ramp over rounds 3..7.
    return MixtureSchedule(
        {
            "alpha": PiecewiseLinearSchedule([(0, 0.7), (3, 0.7), (7, 0.1), (12, 0.4)]),
            "beta": PiecewiseConstantSchedule([(0, 0.2), (2, 0.5), (9, 0.1)]),
            "gamma": PiecewiseConstantSchedule([(0, 0.1), (5, 0.6), (12, 0.2)]),
        }
    )


# A forward curriculum over datasets of unequal document length, read once:
# each dataset runs dry mid-run and redistribution hands its share on.
SINGLE_PASS_LENGTHS = {"alpha": 8, "beta": 24, "gamma": 64}
SINGLE_PASS_RECORDS = 128
# token_positions: phase starts in estimated tokens, near rounds 4 and 8.
TOKEN_PHASE_STARTS = (1_000, 3_000)


def _single_pass_datasets() -> list[Dataset]:
    shards = 4
    per_shard = SINGLE_PASS_RECORDS // shards
    return [
        Dataset.from_dict(
            name,
            {
                shard: InMemoryShard(
                    [
                        {
                            "text": f"{name}-{shard * per_shard + i}".ljust(
                                length, "."
                            ),
                            "n": shard * per_shard + i,
                        }
                        for i in range(per_shard)
                    ]
                )
                for shard in range(shards)
            },
        )
        for name, length in SINGLE_PASS_LENGTHS.items()
    ]


def _single_pass_schedule(api: str) -> MixtureSchedule:
    def lead(name: str) -> dict[str, float]:
        return {other: 90.0 if other == name else 5.0 for other in NAMES}

    if api == "token_positions":
        beta, gamma = TOKEN_PHASE_STARTS
        return MixtureSchedule(
            phases=[(0, lead("alpha")), (beta, lead("beta")), (gamma, lead("gamma"))],
            unit="token",
        )
    return MixtureSchedule(
        phases=[(0, lead("alpha")), (4, lead("beta")), (8, lead("gamma"))]
    )


def _schedule(api: str) -> MixtureSchedule | StepMixturePlan:
    if api == "chunk_rounds":
        return _chunk_round_schedule()
    if api in SINGLE_PASS_APIS:
        return _single_pass_schedule(api)
    return _step_plan(api)


def _step_plan(api: str) -> StepMixturePlan:
    if api == "step_phases":
        return StepMixturePlan(
            phases=[
                (0, {"alpha": 0.8, "beta": 0.1, "gamma": 0.1}),
                (5, {"alpha": 0.2, "beta": 0.7, "gamma": 0.1}),
                (16, {"alpha": 0.1, "beta": 0.2, "gamma": 0.7}),
                (27, {"alpha": 0.5, "beta": 0.25, "gamma": 0.25}),
            ],
            total_steps=200,
        )
    return StepMixturePlan(
        schedules={
            "alpha": PiecewiseLinearSchedule([(0, 0.8), (13, 0.1), (30, 0.5)]),
            "beta": PiecewiseConstantSchedule([(0, 0.1), (7, 0.6), (21, 0.2)]),
            "gamma": PiecewiseLinearSchedule([(0, 0.1), (25, 0.6)]),
        },
        total_steps=200,
        on_misaligned_breakpoint="warn",
    )


def _jitter(payload: Any) -> Any:
    # Heavy-tailed, unseeded sleeps make workers and lanes race.
    time.sleep(random.random() ** 3 * 0.002)
    return payload


def _drop_every_fifth(payload: Any) -> Any:
    if payload["n"] % 5 == 0:
        return None
    return _jitter(payload)


def _with_tokens(payload: Any) -> Any:
    return {"tokens": [payload["n"]] * (payload["n"] % 13 + 1)}


def _racy_map(pipe: Pipeline) -> Pipeline:
    return pipe.map_transform(_jitter, drop_none=False, parallelism=8)


def _build(
    api: str,
    *,
    options: dict[str, Any] | None = None,
    ops: Callable[[Pipeline], Pipeline] = _racy_map,
    batch: int | None = 1,
    samples_per_step: int = SAMPLES_PER_STEP,
    datasets: Callable[[], list[Dataset]] = _default_datasets,
    work_kwargs: dict[str, Any] | None = None,
) -> Pipeline:
    # single_pass redistributes by record; the others add token estimation.
    single_pass: dict[str, Any] = (
        {
            "exhausted_policy": "redistribute",
            **(
                {}
                if api == "single_pass"
                else {"token_estimation": TokenEstimation(primer=1.0)}
            ),
        }
        if api in SINGLE_PASS_APIS
        else {}
    )
    work_kwargs = {
        "seed": 7,
        "shuffle_shards": True,
        "shuffle_within_shard": True,
        **single_pass,
        **(work_kwargs or {}),
    }
    if api in SINGLE_PASS_APIS and datasets is _default_datasets:
        datasets = _single_pass_datasets
    work_kwargs.setdefault("chunk_size", CHUNK_SIZE)
    work_source = ScheduledMixtureWorkSource(datasets(), _schedule(api), **work_kwargs)
    pipe = ops(Pipeline(work_source))
    if batch is not None:
        pipe = pipe.batch(batch)
    return pipe.options(
        **{
            "deterministic": True,
            "canonical_replicas": CANONICAL_REPLICAS,
            "default_stage_prefetch": 0,
            "prefetch_batches": 0,
            "max_workers": 1,
            "mtp_mode": False,
            **(
                {}
                if api in CHUNK_ROUND_APIS
                else {"global_batch_size": samples_per_step}
            ),
            **(options or {}),
        }
    )


def _rank_options(dp_degree: int, rank: int, aggregate_dir: Path) -> dict[str, Any]:
    return {
        "world_size": dp_degree,
        "global_rank": rank,
        "dp_degree": dp_degree,
        "dp_group_id": rank,
        "aggregate_dir": str(aggregate_dir),
        "mtp_auto_checkpoint": False,
    }


def _record_key(record: SampleRecord) -> RecordKey:
    payload = record.payload
    assert isinstance(payload, dict)
    if "text" in payload:
        content = str(payload["text"])
    else:
        content = hashlib.sha256(repr(sorted(payload.items())).encode()).hexdigest()
    return (
        int(record.meta.lane_id),
        int(record.meta.chunk_id),
        int(record.meta.chunk_offset),
        tuple(int(part) for part in record.meta.sample_id),
        tuple(sorted(record.meta.component_sample_counts.items())),
        content,
    )


def _consume(
    pipe: Pipeline,
    limit: int | None,
    *,
    checkpoint: bool = False,
    consumer_sleep_s: float = 0.0,
    timeout_s: float = 120.0,
) -> tuple[list[RecordKey], dict[str, Any] | None]:
    """Pull ``limit`` pipeline items (``None`` drains), flattening batches."""
    deadline = time.monotonic() + timeout_s
    pause = random.Random(0)
    records: list[RecordKey] = []
    state = None
    iterator = iter(pipe)
    try:
        pulled = 0
        while limit is None or pulled < limit:
            assert time.monotonic() < deadline, "pipeline consumption timed out"
            try:
                item = next(iterator)
            except StopIteration:
                break
            pulled += 1
            batch = item.records if isinstance(item, SampleBatch) else [item]
            for record in batch:
                assert isinstance(record, SampleRecord)
                records.append(_record_key(record))
            if consumer_sleep_s:
                time.sleep(pause.random() * consumer_sleep_s)
        if checkpoint:
            state = pipe.checkpoint()
    finally:
        iterator.close()
    return records, state


def _consume_checkpoint(
    pipe: Pipeline, limit: int
) -> tuple[list[RecordKey], dict[str, Any]]:
    records, state = _consume(pipe, limit, checkpoint=True)
    assert state is not None
    return records, state


def _consume_ranks(
    builders: list[Callable[[], Pipeline]],
    limit: int | None,
    *,
    checkpoint: bool = False,
) -> list[tuple[list[RecordKey], dict[str, Any] | None]]:
    # Ranks run concurrently so their collective checkpoint can aggregate.
    results: list[Any] = [None] * len(builders)
    errors: list[BaseException] = []

    def run(rank: int) -> None:
        try:
            results[rank] = _consume(builders[rank](), limit, checkpoint=checkpoint)
        except BaseException as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=run, args=(rank,), daemon=True)
        for rank in range(len(builders))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=150)
    if errors:
        raise errors[0]
    assert not any(thread.is_alive() for thread in threads), "rank thread hung"
    return results


def _by_lane(records: list[RecordKey]) -> dict[int, list[RecordKey]]:
    lanes: dict[int, list[RecordKey]] = defaultdict(list)
    for record in records:
        lanes[record[0]].append(record)
    return dict(lanes)


def _assert_lane_prefixes(
    got: dict[int, list[RecordKey]], reference: list[RecordKey]
) -> None:
    expected = _by_lane(reference)
    assert set(got) == set(expected)
    for lane, records in got.items():
        assert len(records) <= len(expected[lane])
        assert records == expected[lane][: len(records)], f"lane {lane} diverged"


def _elastic_chain(
    build: Callable[[dict[str, Any]], Pipeline],
    segments: list[tuple[int, int]],
    tmp_path: Path,
) -> list[list[list[RecordKey]]]:
    """Run (dp_degree, items per rank) segments, restoring each from the last."""
    state: dict[str, Any] | None = None
    streams: list[list[list[RecordKey]]] = []
    for index, (dp_degree, budget) in enumerate(segments):

        def builder(
            rank: int, dp_degree: int = dp_degree, index: int = index
        ) -> Callable[[], Pipeline]:
            def run() -> Pipeline:
                options = dict(THREADS_RACY if rank % 2 == 0 else INLINE)
                if dp_degree > 1:
                    options.update(
                        _rank_options(dp_degree, rank, tmp_path / f"segment-{index}")
                    )
                pipe = build(options)
                if state is not None:
                    pipe.restore(state)
                return pipe

            return run

        outputs = _consume_ranks(
            [builder(rank) for rank in range(dp_degree)], budget, checkpoint=True
        )
        streams.append([records for records, _ in outputs])
        state = outputs[0][1]
    return streams


@functools.lru_cache(maxsize=None)
def _reference(api: str, limit: int = RECORDS_TO_CONSUME) -> list[RecordKey]:
    return _consume(_build(api), limit)[0]


# -- execution config -------------------------------------------------------


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize(
    "options,consumer_sleep_s",
    [
        pytest.param(THREADS_RACY, 0.0, id="threads-w8-deep-prefetch-q1"),
        pytest.param(THREADS_SMALL, 0.003, id="threads-w3-slow-consumer"),
        pytest.param(MTP, 0.0, id="mtp-deep-prefetch"),
        pytest.param({**MTP, "runner": "process"}, 0.002, id="mtp-process-slow"),
    ],
)
def test_stream_is_independent_of_execution_config(
    api: str, options: dict[str, Any], consumer_sleep_s: float
) -> None:
    candidate, _ = _consume(
        _build(
            api,
            options=options,
            ops=lambda p: _racy_map(p).map_transform(
                _jitter, drop_none=False, parallelism=3
            ),
        ),
        RECORDS_TO_CONSUME,
        consumer_sleep_s=consumer_sleep_s,
    )
    assert candidate == _reference(api)


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize(
    "dp_degree,mapping_strategy",
    [(2, "interleaved"), (4, "contiguous")],
    ids=["dp2-interleaved", "dp4-contiguous"],
)
def test_lane_streams_are_independent_of_dp_degree(
    api: str, dp_degree: int, mapping_strategy: str, tmp_path: Path
) -> None:
    def builder(rank: int) -> Callable[[], Pipeline]:
        return lambda: _build(
            api,
            options={
                **THREADS_RACY,
                **_rank_options(dp_degree, rank, tmp_path),
                "mapping_strategy": mapping_strategy,
            },
        )

    outputs = _consume_ranks(
        [builder(rank) for rank in range(dp_degree)], RECORDS_TO_CONSUME // dp_degree
    )
    merged: dict[int, list[RecordKey]] = {}
    for records, _ in outputs:
        for lane, lane_records in _by_lane(records).items():
            assert lane not in merged
            merged[lane] = lane_records
    assert merged == _by_lane(_reference(api))


# -- checkpoint / resume ----------------------------------------------------


def _cut_points(api: str) -> list[int]:
    if api == "chunk_rounds":
        transitions = [5 * ROUND_SIZE, 9 * ROUND_SIZE]
    elif api in SINGLE_PASS_APIS:
        # Phase changes; in single_pass, alpha runs dry during round 4 and beta
        # during round 8.
        transitions = [4 * ROUND_SIZE, 8 * ROUND_SIZE]
    else:
        # Steps 5 and 27 start mid-round; step 16 starts on a round.
        transitions = [5 * SAMPLES_PER_STEP, 27 * SAMPLES_PER_STEP]
    # At, just before, and mid-chunk and mid-round after each transition.
    offsets = (0, -1, CHUNK_SIZE + 1)
    cuts = {t + d for t in transitions for d in offsets}
    if api not in CHUNK_ROUND_APIS:
        cuts.add(16 * SAMPLES_PER_STEP)
    return sorted(cuts)


@pytest.mark.parametrize("api", APIS)
def test_resume_at_transitions_with_changed_execution(api: str) -> None:
    reference = _reference(api)
    for index, cut in enumerate(_cut_points(api)):
        prefix, state = _consume_checkpoint(
            _build(api, options=THREADS_RACY if index % 2 else INLINE), cut
        )
        restored = _build(api, options=INLINE if index % 2 else THREADS_RACY)
        restored.restore(state)
        suffix, _ = _consume(restored, RECORDS_TO_CONSUME - cut)
        assert prefix + suffix == reference, f"cut={cut}"


@pytest.mark.parametrize("api", APIS)
def test_resume_twice_across_runners(api: str) -> None:
    reference = _reference(api)
    first_cut, second_cut = 3 * ROUND_SIZE + 5, 9 * ROUND_SIZE + CHUNK_SIZE + 2
    prefix, state = _consume_checkpoint(_build(api, options=THREADS_RACY), first_cut)
    middle_pipe = _build(api, options=MTP)
    middle_pipe.restore(state)
    middle, state = _consume_checkpoint(middle_pipe, second_cut - first_cut)
    final_pipe = _build(api, options=PROCESS)
    final_pipe.restore(state)
    suffix, _ = _consume(final_pipe, RECORDS_TO_CONSUME - second_cut)
    assert prefix + middle + suffix == reference


# Step plans also get an optimizer-step elastic chain below.
@pytest.mark.parametrize("api", ["chunk_rounds", "step_ramps", *SINGLE_PASS_APIS])
def test_elastic_resume_chain_keeps_lane_streams(api: str, tmp_path: Path) -> None:
    # (dp_degree, items per rank); budgets leave lanes at unequal frontiers.
    segments = [(1, 61), (2, 37), (4, 23), (1, 101)]
    collected: dict[int, list[RecordKey]] = defaultdict(list)
    for rank_streams in _elastic_chain(
        lambda options: _build(api, options=options), segments, tmp_path
    ):
        for records in rank_streams:
            for lane, lane_records in _by_lane(records).items():
                collected[lane].extend(lane_records)
    # Every lane crossed several schedule transitions.
    assert min(len(records) for records in collected.values()) > 6 * CHUNK_SIZE
    _assert_lane_prefixes(dict(collected), _reference(api))


@pytest.mark.parametrize("api", SINGLE_PASS_APIS)
def test_single_pass_reads_every_record_once(api: str) -> None:
    records, _ = _consume(_build(api), None)
    if api == "single_pass_tokens":
        assert records != _consume(_build("single_pass"), None)[0]
    texts = [record[-1] for record in records]
    assert len(texts) == len(set(texts)) == len(NAMES) * SINGLE_PASS_RECORDS


def _document_tokens(payload: Any) -> Any:
    # Token length follows document length: gamma documents are 8x alpha's.
    return {
        "text": payload["text"],
        "tokens": [payload["n"]] * (len(payload["text"]) // 4),
    }


def _pack_documents(pipe: Pipeline) -> Pipeline:
    return pipe.map_transform(_document_tokens, parallelism=4).pack_sequences(
        32, num_bins=3, tokens_field="tokens"
    )


def _build_packed(api: str, options: dict[str, Any]) -> Pipeline:
    return _build(api, ops=_pack_documents, batch=None, options=options)


def _packed_documents(pipe: Pipeline) -> list[str]:
    texts: list[str] = []
    iterator = iter(pipe)
    try:
        for record in iterator:
            assert isinstance(record, SampleRecord)
            assert isinstance(record.payload, dict)
            texts.extend(seg["text"] for seg in record.payload["packed_samples"])
    finally:
        iterator.close()
    return texts


@pytest.mark.parametrize("api", SINGLE_PASS_APIS)
def test_single_pass_packs_every_document_once(api: str) -> None:
    texts = _packed_documents(_build_packed(api, INLINE))
    assert len(texts) == len(set(texts)) == len(NAMES) * SINGLE_PASS_RECORDS


@pytest.mark.parametrize(
    "options", [THREADS_RACY, MTP, PROCESS], ids=["threads", "mtp", "process"]
)
@pytest.mark.parametrize("api", SINGLE_PASS_APIS)
def test_single_pass_packing_is_execution_independent(
    api: str, options: dict[str, Any]
) -> None:
    reference, _ = _consume(_build_packed(api, INLINE), None)
    candidate, _ = _consume(_build_packed(api, options), None)
    assert candidate == reference
    cut = len(reference) // 2 + 1
    prefix, state = _consume_checkpoint(_build_packed(api, options), cut)
    restored = _build_packed(api, INLINE)
    restored.restore(state)
    suffix, _ = _consume(restored, None)
    assert prefix + suffix == reference


@pytest.mark.parametrize("api", SINGLE_PASS_APIS)
def test_single_pass_packing_survives_dp_and_an_elastic_chain(
    api: str, tmp_path: Path
) -> None:
    reference, _ = _consume(_build_packed(api, INLINE), None)
    outputs = _consume_ranks(
        [
            lambda rank=rank: _build_packed(
                api, {**THREADS_RACY, **_rank_options(2, rank, tmp_path / "dp2")}
            )
            for rank in range(2)
        ],
        None,
    )
    merged: dict[int, list[RecordKey]] = {}
    for records, _ in outputs:
        for lane, lane_records in _by_lane(records).items():
            assert lane not in merged
            merged[lane] = lane_records
    assert merged == _by_lane(reference)

    collected: dict[int, list[RecordKey]] = defaultdict(list)
    # The last segment drains the source, past every phase change and every
    # dataset running dry.
    segments = [(1, 25), (2, 12), (4, 6), (1, 10_000)]
    for rank_streams in _elastic_chain(
        lambda options: _build_packed(api, options), segments, tmp_path / "chain"
    ):
        for records in rank_streams:
            for lane, lane_records in _by_lane(records).items():
                collected[lane].extend(lane_records)
    assert dict(collected) == _by_lane(reference)


# Microbatches of 3 against 8-record chunks: per-lane step windows cross
# chunk boundaries, and a round is 4/3 steps.
STEP_BATCH = 3
STEP_RECORDS = 24
STEPS_TO_CONSUME = 16


def _steps(rank_streams: list[list[RecordKey]]) -> list[list[RecordKey]]:
    # A trainer step takes the same number of records from every DP rank.
    per_rank = STEP_RECORDS // len(rank_streams)
    count = min(len(stream) for stream in rank_streams) // per_rank
    return [
        sorted(
            record
            for stream in rank_streams
            for record in stream[step * per_rank : (step + 1) * per_rank]
        )
        for step in range(count)
    ]


def _step_build(api: str, options: dict[str, Any]) -> Pipeline:
    return _build(api, batch=STEP_BATCH, samples_per_step=STEP_RECORDS, options=options)


@functools.lru_cache(maxsize=None)
def _step_reference(api: str) -> list[list[RecordKey]]:
    batches = STEPS_TO_CONSUME * STEP_RECORDS // STEP_BATCH
    records, _ = _consume(_step_build(api, INLINE), batches)
    steps = _steps([records])
    assert len(steps) == STEPS_TO_CONSUME
    return steps


@pytest.mark.parametrize("api", ["step_phases", "step_ramps"])
@pytest.mark.parametrize("dp_degree", [2, 4])
def test_optimizer_steps_hold_the_same_records_for_any_dp_degree(
    api: str, dp_degree: int, tmp_path: Path
) -> None:
    def builder(rank: int) -> Callable[[], Pipeline]:
        return lambda: _step_build(
            api, {**THREADS_RACY, **_rank_options(dp_degree, rank, tmp_path)}
        )

    batches = STEPS_TO_CONSUME * STEP_RECORDS // STEP_BATCH // dp_degree
    outputs = _consume_ranks([builder(rank) for rank in range(dp_degree)], batches)
    assert _steps([records for records, _ in outputs]) == _step_reference(api)


@pytest.mark.parametrize("api", ["step_phases", "step_ramps"])
def test_optimizer_steps_survive_an_elastic_resume_chain(
    api: str, tmp_path: Path
) -> None:
    # (dp_degree, optimizer steps); each segment checkpoints on a step boundary.
    per_step = STEP_RECORDS // STEP_BATCH
    segments = [
        (dp_degree, step_count * per_step // dp_degree)
        for dp_degree, step_count in [(1, 5), (2, 4), (4, 3), (1, 4)]
    ]
    steps = [
        step
        for rank_streams in _elastic_chain(
            lambda options: _step_build(api, options), segments, tmp_path
        )
        for step in _steps(rank_streams)
    ]
    assert steps == _step_reference(api)


# -- downstream operators ---------------------------------------------------


def _shuffle(pipe: Pipeline) -> Pipeline:
    return _racy_map(pipe).shuffle(24, seed=3)


def _ensure_mixture(pipe: Pipeline) -> Pipeline:
    return _racy_map(pipe).ensure_mixture(weight_by="samples")


def _pack_sequences(pipe: Pipeline) -> Pipeline:
    return pipe.map_transform(_with_tokens).pack_sequences(
        24, num_bins=3, tokens_field="tokens"
    )


def _pack_wrap(pipe: Pipeline) -> Pipeline:
    return pipe.map_transform(_with_tokens).pack_sequences(
        20, algorithm="wrap", tokens_field="tokens"
    )


def _pack_flat(pipe: Pipeline) -> Pipeline:
    return pipe.map_transform(_with_tokens).pack_flat(
        24, num_bins=2, tokens_field="tokens", pad_token_id=0
    )


def _filter_then_shuffle(pipe: Pipeline) -> Pipeline:
    return pipe.map_transform(_drop_every_fifth, parallelism=8).shuffle(10, seed=1)


def _pack_flush_every(k: int) -> dict[str, Any]:
    return {
        "ops": _pack_sequences,
        "batch": None,
        "options": {"flush_every_k_chunks": k},
    }


@pytest.mark.parametrize(
    "api,variant",
    [
        pytest.param("chunk_rounds", {"ops": _shuffle}, id="shuffle"),
        pytest.param(
            "chunk_rounds", {"ops": _ensure_mixture, "batch": 3}, id="ensure_mixture"
        ),
        pytest.param(
            "chunk_rounds", {"ops": _pack_sequences, "batch": None}, id="pack_sequences"
        ),
        pytest.param("chunk_rounds", _pack_flush_every(1), id="pack-flush-every-1"),
        pytest.param("chunk_rounds", _pack_flush_every(3), id="pack-flush-every-3"),
        pytest.param("chunk_rounds", {"ops": _pack_wrap, "batch": 2}, id="pack_wrap"),
        pytest.param("chunk_rounds", {"ops": _pack_flat, "batch": 3}, id="pack_flat"),
        pytest.param(
            "chunk_rounds",
            {"ops": _filter_then_shuffle, "batch": 5},
            id="filter-shuffle",
        ),
        pytest.param(
            "chunk_rounds",
            {"work_kwargs": {"lane_assignment": "modulo"}},
            id="chunk-modulo",
        ),
        pytest.param(
            "step_ramps",
            {"work_kwargs": {"lane_assignment": "modulo"}},
            id="step-modulo",
        ),
        *(
            pytest.param(
                api, {"batch": batch, "samples_per_step": step}, id=f"{api}-{name}"
            )
            for api in ("step_phases", "step_ramps")
            for name, batch, step in (
                ("batch2", 2, SAMPLES_PER_STEP),
                ("batch3", 3, 12),
            )
        ),
    ],
)
def test_variants_are_execution_independent(api: str, variant: dict[str, Any]) -> None:
    extra_options = variant.get("options", {})

    def build(options: dict[str, Any]) -> Pipeline:
        return _build(api, **{**variant, "options": {**options, **extra_options}})

    items = 10 * ROUND_SIZE // (variant.get("batch", 1) or 1)
    reference, _ = _consume(build(INLINE), items)
    candidate, _ = _consume(build(THREADS_RACY), items)
    assert candidate == reference

    cut = items // 2 + 1
    prefix, state = _consume_checkpoint(build(THREADS_RACY), cut)
    restored = build(MTP)
    restored.restore(state)
    suffix, _ = _consume(restored, items - cut)
    assert prefix + suffix == reference


def test_ensure_mixture_emits_each_round_on_its_scheduled_mixture() -> None:
    records, _ = _consume(_build("chunk_rounds", ops=_ensure_mixture), 16 * ROUND_SIZE)
    by_lane: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for lane, chunk_id, *_, text in records:
        by_lane[lane].append((chunk_id, text.partition("-")[0]))
    assert len(by_lane) == CANONICAL_REPLICAS
    schedule = _chunk_round_schedule()
    # Rounds with the same scheduled mixture share one target, like a fixed
    # mixture; a new target starts a new segment.
    segment_of: dict[int, int] = {}
    segment = 0
    for chunk_round in range(16):
        if chunk_round and schedule.weights_at(chunk_round) != schedule.weights_at(
            chunk_round - 1
        ):
            segment += 1
        segment_of[chunk_round] = segment
    for lane, emitted in by_lane.items():
        # A lane's chunk id is its chunk round: no record may trail past a
        # change of target into a later segment's output.
        segments = [segment_of[chunk_id] for chunk_id, _ in emitted]
        assert segments == sorted(segments), lane
        # Each round is one chunk of this lane's output, so a segment's records
        # sit at its rounds' positions; within a segment the mixture is
        # balanced over the whole segment, as for a fixed mixture.
        names = [name for _, name in emitted]
        for seg in sorted(set(segment_of.values())):
            rounds = [r for r, s in segment_of.items() if s == seg]
            window = Counter(
                names[rounds[0] * CHUNK_SIZE : (rounds[-1] + 1) * CHUNK_SIZE]
            )
            for name in NAMES:
                target = sum(schedule.weights_at(r)[name] for r in rounds) * CHUNK_SIZE
                assert abs(window[name] - target) <= 2, (lane, rounds, name)


@pytest.mark.parametrize(
    "api,variant,match",
    [
        pytest.param(
            "chunk_rounds",
            {
                "ops": lambda p: p.ensure_mixture(
                    weight_by="samples",
                    mixture={"alpha": 0.4, "beta": 0.3, "gamma": 0.3},
                )
            },
            "cannot be combined with a curriculum",
            id="ensure-override",
        ),
        *(
            pytest.param(
                "step_phases",
                {"ops": ops},
                "cursor-order-preserving",
                id=f"step-{name}",
            )
            for name, ops in (
                ("shuffle", lambda p: p.shuffle(8)),
                ("ensure_mixture", lambda p: p.ensure_mixture(weight_by="samples")),
                ("pack_sequences", _pack_sequences),
            )
        ),
    ],
)
def test_schedules_reject_unsupported_pipelines(
    api: str, variant: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _consume(_build(api, **variant), 1)


def _step_work() -> ScheduledMixtureWorkSource:
    return ScheduledMixtureWorkSource(
        _default_datasets(),
        _step_plan("step_phases"),
        chunk_size=CHUNK_SIZE,
        seed=7,
        exhausted_policy="repeat",
    )


_STEP_OPTIONS = {
    "canonical_replicas": CANONICAL_REPLICAS,
    "global_batch_size": STEP_RECORDS,
    "mtp_mode": False,
}


@pytest.mark.parametrize("runner", [THREADS_RACY, PROCESS], ids=["threads", "process"])
def test_nondeterministic_delivery_is_rejected_only_for_step_plans(
    runner: dict[str, Any],
) -> None:
    options = {**runner, "deterministic": False}
    with pytest.raises(ValueError, match="StepMixturePlan requires deterministic=True"):
        _consume(_build("step_phases", options=options), 1)
    records, _ = _consume(_build("chunk_rounds", options=options), 1)
    assert records


def test_step_plan_compiles_against_global_batch_size() -> None:
    work = _step_work()
    iterator = iter(Pipeline(work).batch(STEP_BATCH).options(**_STEP_OPTIONS))
    try:
        next(iterator)
    finally:
        iterator.close()
    assert work._compiled_for == {
        "samples_per_step": STEP_RECORDS,
        "chunk_size": CHUNK_SIZE,
        "canonical_replicas": CANONICAL_REPLICAS,
    }


def test_reused_source_still_rejects_an_incompatible_pipeline() -> None:
    work = _step_work()
    iterator = iter(Pipeline(work).batch(STEP_BATCH).options(**_STEP_OPTIONS))
    try:
        next(iterator)
    finally:
        iterator.close()
    pipe = Pipeline(work).shuffle(16).batch(STEP_BATCH).options(**_STEP_OPTIONS)
    with pytest.raises(ValueError, match="cursor-order-preserving pipeline"):
        next(iter(pipe))


# -- exhaustion policies ----------------------------------------------------


def _small_repeat_datasets() -> list[Dataset]:
    return [
        _make_dataset("alpha"),
        _make_dataset("beta", 64, shards=2),
        _make_dataset("gamma", 48, shards=3),
    ]


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("reshuffle", [False, True], ids=["fixed", "reshuffle"])
def test_repeating_datasets_wrap_deterministically(api: str, reshuffle: bool) -> None:
    def build(options: dict[str, Any]) -> Pipeline:
        return _build(
            api,
            options=options,
            datasets=_small_repeat_datasets,
            work_kwargs={
                "exhausted_policy": "repeat",
                "reshuffle_on_repeat": reshuffle,
            },
        )

    reference, _ = _consume(build(INLINE), RECORDS_TO_CONSUME)
    # The small datasets wrap several times inside the consumed range.
    assert (
        max(Counter(text for *_, text in reference if "alpha" not in text).values())
        >= 3
    )
    candidate, _ = _consume(build(THREADS_RACY), RECORDS_TO_CONSUME)
    assert candidate == reference
    for cut in (3 * ROUND_SIZE + 3, 7 * ROUND_SIZE + CHUNK_SIZE + 1):
        prefix, state = _consume_checkpoint(build(THREADS_RACY), cut)
        restored = build(INLINE)
        restored.restore(state)
        suffix, _ = _consume(restored, RECORDS_TO_CONSUME - cut)
        assert prefix + suffix == reference, f"cut={cut}"


def _stop_datasets() -> list[Dataset]:
    return [
        _make_dataset("alpha", 400, 2),
        _make_dataset("beta", 120, 2),
        _make_dataset("gamma", 90, 3),
    ]


@pytest.mark.parametrize("api", ["chunk_rounds", "step_phases", "step_ramps"])
@pytest.mark.parametrize(
    "policy",
    [
        pytest.param({}, id="stop_after_passes"),
        pytest.param(
            {
                "exhausted_policy": {
                    "alpha": "repeat",
                    "beta": "stop",
                    "gamma": "repeat",
                }
            },
            id="stop-on-beta",
        ),
        pytest.param(
            {
                "exhausted_policy": "repeat",
                "max_repeats": {"alpha": None, "beta": None, "gamma": 2},
            },
            id="max_repeats",
        ),
    ],
)
def test_terminating_policies_end_mid_schedule_deterministically(
    api: str, policy: dict[str, Any], tmp_path: Path
) -> None:
    def build(options: dict[str, Any]) -> Pipeline:
        return _build(api, options=options, datasets=_stop_datasets, work_kwargs=policy)

    reference, _ = _consume(build(INLINE), None)
    # The stream ends after several schedule transitions but before the plan does.
    assert 8 * ROUND_SIZE < len(reference) < 40 * ROUND_SIZE
    candidate, _ = _consume(build(THREADS_RACY), None)
    assert candidate == reference

    outputs = _consume_ranks(
        [
            lambda rank=rank: build(
                {**THREADS_RACY, **_rank_options(2, rank, tmp_path)}
            )
            for rank in range(2)
        ],
        None,
    )
    merged: dict[int, list[RecordKey]] = {}
    for records, _ in outputs:
        merged.update(_by_lane(records))
    assert merged == _by_lane(reference)

    cut = len(reference) * 2 // 3 + 1
    prefix, state = _consume_checkpoint(build(THREADS_RACY), cut)
    restored = build(MTP)
    restored.restore(state)
    suffix, _ = _consume(restored, None)
    assert prefix + suffix == reference


# -- other knobs ------------------------------------------------------------


@pytest.mark.parametrize("api", ["chunk_rounds", "step_phases"])
def test_torch_dataloader_workers_keep_the_stream(api: str) -> None:
    torch_data = pytest.importorskip("torch.utils.data")
    limit = 8 * ROUND_SIZE
    loader = torch_data.DataLoader(
        _build(api, options={"default_stage_prefetch": 2}).to_torch_dataset(),
        batch_size=None,
        num_workers=2,
    )
    records: list[RecordKey] = []
    deadline = time.monotonic() + 120
    for item in loader:
        batch = item.records if isinstance(item, SampleBatch) else [item]
        records.extend(_record_key(record) for record in batch)
        if len(records) >= limit or time.monotonic() > deadline:
            break
    del loader
    assert records[:limit] == _reference(api)[:limit]


# -- shuffled control -------------------------------------------------------

CONTROL_UNITS = ("chunk_round", "token")


def _leftover_schedule(unit: str) -> MixtureSchedule:
    # Each phase reads only its lead dataset, and alpha's and beta's phases end
    # before they run dry, so leftover_policy="drop" leaves records unread.
    def lead(name: str) -> dict[str, float]:
        return {other: float(other == name) for other in NAMES}

    # Rounds of 32 records; alpha, beta and gamma records cost 8, 24 and 64.
    beta, gamma = (3, 6) if unit == "chunk_round" else (800, 3_000)
    return MixtureSchedule(
        phases=[(0, lead("alpha")), (beta, lead("beta")), (gamma, lead("gamma"))],
        unit=unit,
    )


def _build_control(
    unit: str,
    order: Literal["schedule", "shuffled"],
    options: dict[str, Any] | None = None,
    ops: Callable[[Pipeline], Pipeline] = _racy_map,
    batch: int | None = 1,
) -> Pipeline:
    work_source = ScheduledMixtureWorkSource(
        _single_pass_datasets(),
        _leftover_schedule(unit),
        chunk_size=CHUNK_SIZE,
        seed=7,
        shuffle_within_shard=True,
        exhausted_policy="redistribute",
        leftover_policy="drop",
        token_estimation=TokenEstimation(primer=1.0) if unit == "token" else None,
        order=order,
    )
    pipe = ops(Pipeline(work_source))
    if batch is not None:
        pipe = pipe.batch(batch)
    return pipe.options(
        **{
            "deterministic": True,
            "canonical_replicas": CANONICAL_REPLICAS,
            "default_stage_prefetch": 0,
            "prefetch_batches": 0,
            "max_workers": 1,
            "mtp_mode": False,
            **(options or {}),
        }
    )


@functools.lru_cache(maxsize=None)
def _control_reference(
    unit: str, order: Literal["schedule", "shuffled"]
) -> tuple[RecordKey, ...]:
    return tuple(_consume(_build_control(unit, order), None)[0])


def _texts(records: Any) -> Counter[str]:
    return Counter(record[-1] for record in records)


@pytest.mark.parametrize(
    "options",
    [INLINE, THREADS_RACY, PROCESS, MTP],
    ids=["inline", "threads", "process", "mtp"],
)
@pytest.mark.parametrize("unit", CONTROL_UNITS)
def test_shuffled_control_reads_the_curriculum_documents(
    unit: str, options: dict[str, Any]
) -> None:
    curriculum = _control_reference(unit, "schedule")
    control, _ = _consume(_build_control(unit, "shuffled", options), None)
    assert _texts(control) == _texts(curriculum)
    assert max(_texts(control).values()) == 1
    # Records are left unread, and the control reads them in another order.
    assert len(control) < len(NAMES) * SINGLE_PASS_RECORDS
    assert [r[-1] for r in control] != [r[-1] for r in curriculum]
    assert control == list(_control_reference(unit, "shuffled"))


@pytest.mark.parametrize("unit", CONTROL_UNITS)
def test_shuffled_control_survives_dp_and_an_elastic_chain(
    unit: str, tmp_path: Path
) -> None:
    reference = list(_control_reference(unit, "shuffled"))
    outputs = _consume_ranks(
        [
            lambda rank=rank: _build_control(
                unit,
                "shuffled",
                {**THREADS_RACY, **_rank_options(2, rank, tmp_path / "dp2")},
            )
            for rank in range(2)
        ],
        None,
    )
    merged: dict[int, list[RecordKey]] = {}
    for records, _ in outputs:
        for lane, lane_records in _by_lane(records).items():
            assert lane not in merged
            merged[lane] = lane_records
    assert merged == _by_lane(reference)

    collected: dict[int, list[RecordKey]] = defaultdict(list)
    segments = [(1, 41), (2, 23), (4, 11), (1, 1_000)]
    for rank_streams in _elastic_chain(
        lambda options: _build_control(unit, "shuffled", options),
        segments,
        tmp_path / "elastic",
    ):
        for records in rank_streams:
            for lane, lane_records in _by_lane(records).items():
                collected[lane].extend(lane_records)
    assert dict(collected) == _by_lane(reference)


@pytest.mark.parametrize("unit", CONTROL_UNITS)
def test_shuffled_control_packs_the_curriculum_documents(unit: str) -> None:
    def packed(order: Literal["schedule", "shuffled"]) -> list[str]:
        return _packed_documents(
            _build_control(unit, order, ops=_pack_documents, batch=None)
        )

    assert Counter(packed("shuffled")) == Counter(packed("schedule"))
