"""Tests for cursor initialization and step-plan binding in scheduled work sources."""

import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from zephon.io import Dataset, InMemoryShard
from zephon.work import (
    ConstantSchedule,
    MixtureSchedule,
    ScheduledMixtureWorkSource,
    StepMixturePlan,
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
