"""Tests for cursor initialization and step-plan binding in scheduled work sources."""

import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest

from zephon.io import Dataset, InMemoryShard
from zephon.work import (
    ConstantSchedule,
    MixtureSchedule,
    ScheduledMixtureWorkSource,
    StepMixturePlan,
    TokenEstimation,
    WorkChunk,
    WorkSource,
)
from zephon.work.curriculum import CompiledStepPlan


def test_total_samples_initializes_repeat_schedule_on_demand(tmp_path: Path) -> None:
    root = tmp_path / "events"
    ds = Dataset.from_path("events", str(root))
    source = ScheduledMixtureWorkSource(
        [ds],
        MixtureSchedule({"events": ConstantSchedule(1.0)}),
        chunk_size=1,
        exhausted_policy="repeat",
        max_repeats=None,
        stop_after_passes=None,
    )
    with pytest.raises(FileNotFoundError):
        _ = source.total_samples
    root.mkdir()
    (root / "records.jsonl").write_text('{"v":1}\n')
    assert source.total_samples == math.inf


def test_independent_step_plans_bind_concurrently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = StepMixturePlan({"events": 1.0}, total_steps=1)
    dataset = Dataset.from_dict("events", {0: InMemoryShard([{"v": 1}])})
    sources = [
        ScheduledMixtureWorkSource([dataset], plan, chunk_size=1) for _ in range(2)
    ]
    compiling = Barrier(2, timeout=5)
    compile_plan = StepMixturePlan._compile

    def concurrent_compile(plan: StepMixturePlan, **layout: int) -> CompiledStepPlan:
        compiling.wait()
        return compile_plan(plan, **layout)

    monkeypatch.setattr(StepMixturePlan, "_compile", concurrent_compile)
    with ThreadPoolExecutor(max_workers=2) as threads:
        bindings = [
            threads.submit(
                source._bind_execution_layout, canonical_replicas=1, global_batch_size=1
            )
            for source in sources
        ]
        for binding in bindings:
            binding.result()


def _make_dataset(name: str, n: int) -> Dataset:
    return Dataset.from_dict(
        name, {0: InMemoryShard([{"text": f"{name}-{i}"} for i in range(n)])}
    )


def _drain(lane: WorkSource) -> list[WorkChunk]:
    chunks: list[WorkChunk] = []
    while (chunk := lane.next_chunk()) is not None:
        chunks.append(chunk)
    return chunks


def _drawn(chunks: list[WorkChunk]) -> list[str]:
    return [
        name for chunk in chunks for name, ids in chunk.components.items() for _ in ids
    ]


def _counts(chunk: WorkChunk) -> dict[str, int]:
    return {name: len(ids) for name, ids in chunk.components.items() if ids}


def test_drop_leftovers_stops_with_zero_weight_records_unread(
    caplog: pytest.LogCaptureFixture,
) -> None:
    work = ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 100), _make_dataset("beta", 100)],
        MixtureSchedule(
            phases=[(0, {"alpha": 1, "beta": 1}), (2, {"alpha": 1, "beta": 0})]
        ),
        chunk_size=10,
        exhausted_policy="redistribute",
        leftover_policy="drop",
    ).clone_for_lane(0, 1)
    drawn = Counter(_drawn(_drain(work)))
    # Two shared rounds read 10 of beta; alpha then reads alone until dry.
    assert drawn == {"alpha": 100, "beta": 10}
    assert "beta: 90" in caplog.text


def test_drop_leftovers_stops_when_only_zero_weight_data_is_left(
    caplog: pytest.LogCaptureFixture,
) -> None:
    work = ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 20), _make_dataset("beta", 100)],
        MixtureSchedule(
            phases=[(0, {"alpha": 1, "beta": 0}), (100, {"alpha": 1, "beta": 1})]
        ),
        chunk_size=10,
        exhausted_policy="redistribute",
        leftover_policy="drop",
    ).clone_for_lane(0, 1)
    assert [_counts(chunk) for chunk in _drain(work)] == [{"alpha": 10}] * 2
    assert "beta: 100" in caplog.text


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"leftover_policy": "drain", "exhausted_policy": "redistribute"},
            "'error' or 'drop'",
        ),
        ({"leftover_policy": "drop", "exhausted_policy": "repeat"}, "only applies"),
    ],
)
def test_leftover_policy_is_validated(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ScheduledMixtureWorkSource(
            [_make_dataset("alpha", 100), _make_dataset("beta", 100)],
            MixtureSchedule({"alpha": 1, "beta": 1}),
            chunk_size=10,
            **kwargs,
        )


def test_estimated_tokens_size_phases_that_end_where_each_dataset_runs_dry() -> None:
    # Records cost their byte length under primer=1.0, so the estimate is exact.
    lengths = {"short": 20, "long": 100}
    datasets = [
        Dataset.from_dict(
            name,
            {
                shard: InMemoryShard(
                    [{"text": f"{i:06d}".ljust(n, "x")} for i in range(100)]
                )
                for shard in range(2)
            },
        )
        for name, n in lengths.items()
    ]

    def build(schedule: MixtureSchedule) -> ScheduledMixtureWorkSource:
        work = ScheduledMixtureWorkSource(
            datasets,
            schedule,
            chunk_size=10,
            exhausted_policy="redistribute",
            token_estimation=TokenEstimation(primer=1.0),
        )
        work.prime()
        return work

    tokens = build(MixtureSchedule({"short": 1, "long": 1})).estimated_tokens()
    assert tokens == {ds.name: float(ds.raw_bytes().sum()) for ds in datasets}
    schedule = MixtureSchedule(
        phases=[
            (0, {"short": 1, "long": 0}),
            (round(tokens["short"]), {"short": 0, "long": 1}),
        ],
        unit="token",
    )
    drawn = _drawn(_drain(build(schedule).clone_for_lane(0, 1)))
    # Sized right, each phase reads its own dataset in full: nothing is left
    # for the default leftover_policy="error" to raise on.
    assert drawn == ["short"] * 200 + ["long"] * 200


def test_estimated_tokens_needs_token_estimation() -> None:
    work = ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 10)], MixtureSchedule({"alpha": 1}), chunk_size=5
    )
    with pytest.raises(ValueError, match="needs a work source with token_estimation"):
        work.estimated_tokens()
