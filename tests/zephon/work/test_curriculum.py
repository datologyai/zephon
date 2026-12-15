# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

import copy
import functools
import json
import math
import operator
import pickle
import random
import threading
from collections import Counter
from decimal import Decimal
from typing import Any, Literal, cast

import numpy as np
import pytest

from zephon.io import Dataset, InMemoryShard
from zephon.work import (
    ConstantSchedule,
    MixtureSchedule,
    MixtureSpec,
    PiecewiseConstantSchedule,
    PiecewiseLinearSchedule,
    ScheduledMixtureWorkSource,
    StaticMixtureWorkSource,
    StepMixturePlan,
    TokenEstimation,
    WorkChunk,
    WorkSource,
    static_mixture,
)
from zephon.work.curriculum import CompiledStepPlan, _Curriculum


def _make_dataset(name: str, n: int) -> Dataset:
    rows = [{"text": f"{name}-{idx}"} for idx in range(n)]
    return Dataset.from_dict(name, {0: InMemoryShard(rows)})


def _two_dataset_work(
    samples: int,
    chunk_size: int,
    schedule: MixtureSchedule | None = None,
    **kwargs: Any,
) -> StaticMixtureWorkSource | ScheduledMixtureWorkSource:
    # Endless by default: the crossfades below leave alpha at weight 0, which
    # a terminating source rejects.
    kwargs.setdefault("exhausted_policy", "repeat")
    datasets = [_make_dataset("alpha", samples), _make_dataset("beta", samples)]
    common: dict[str, Any] = {
        "chunk_size": chunk_size,
        "seed": 0,
        "shuffle_shards": False,
    }
    if schedule is None:
        return StaticMixtureWorkSource(
            datasets, {"alpha": 0.5, "beta": 0.5}, **common, **kwargs
        )
    return ScheduledMixtureWorkSource(datasets, schedule, **common, **kwargs)


def _crossfade(total_rounds: int) -> MixtureSchedule:
    return MixtureSchedule(
        {
            "alpha": PiecewiseLinearSchedule([(0, 1.0), (total_rounds, 0.0)]),
            "beta": PiecewiseLinearSchedule([(0, 0.0), (total_rounds, 1.0)]),
        }
    )


def _make_curriculum_work() -> StaticMixtureWorkSource | ScheduledMixtureWorkSource:
    # A fast crossfade makes any cross-lane weight leak change sample ids.
    return _two_dataset_work(4000, chunk_size=10, schedule=_crossfade(20))


def test_piecewise_linear_schedule_interpolates_and_holds() -> None:
    schedule = PiecewiseLinearSchedule([(10, 1.0), (110, 0.0)])
    assert schedule.value(0) == 1.0
    assert math.isclose(schedule.value(60), 0.5)
    assert schedule.value(110) == 0.0
    assert schedule.value(500) == 0.0
    assert schedule.max_weight() == 1.0


@pytest.mark.parametrize("cls", [PiecewiseConstantSchedule, PiecewiseLinearSchedule])
def test_breakpoint_schedule_round_trip(cls: type) -> None:
    schedule = cls([(0, 0.8), (250, 0.2)])
    payload = schedule.to_dict()
    assert payload == {"type": cls.__name__, "breakpoints": [[0, 0.8], [250, 0.2]]}
    assert cls.from_dict(payload) == schedule


def test_mixture_schedule_normalizes() -> None:
    assert _crossfade(10).weights_at(3) == pytest.approx({"alpha": 0.7, "beta": 0.3})


@pytest.mark.parametrize(
    "components,position",
    [
        ({"a": 0.0, "b": 0.0}, 0),
        (
            {
                "a": PiecewiseConstantSchedule([(0, 1.0), (10, 0.0)]),
                "b": PiecewiseLinearSchedule([(0, 1.0), (10, 0.0)]),
            },
            10,
        ),
        # The ramps cross zero together between breakpoints at round 4.
        (
            {
                "a": PiecewiseLinearSchedule([(0, 1.0), (4, 0.0), (8, 1.0)]),
                "b": PiecewiseConstantSchedule([(0, 1.0), (4, 0.0), (5, 1.0)]),
            },
            4,
        ),
    ],
    ids=["from-start", "later-breakpoint", "between-ramps"],
)
def test_mixture_schedule_rejects_zero_totals_on_construction(
    components: dict[str, Any], position: int
) -> None:
    with pytest.raises(ValueError, match=f"position {position} must have a positive"):
        MixtureSchedule(components)


class _ValueOnly:
    def value(self, position: int) -> float:
        return 1.0


# Peak scans, to_dict and step plans would treat this as a straight ramp.
class _Eased(PiecewiseLinearSchedule):  # pyright: ignore[reportGeneralTypeIssues]
    def value(self, position: int, /) -> float:
        return super().value(position) ** 2


@pytest.mark.parametrize(
    "components,message",
    [
        ({1: 1.0}, "names must be strings"),
        ({"a": True, "b": False}, "must be a number"),
        ({"alpha": _ValueOnly(), "beta": 1.0}, "must be a number, ConstantSchedule"),
        (
            {"alpha": _Eased([(0, 0.0), (10, 1.0)]), "beta": 1.0},
            "subclasses of the built-in",
        ),
    ],
    ids=["non-string-name", "bool", "custom-schedule", "schedule-subclass"],
)
def test_mixture_schedule_rejects_invalid_components(
    components: dict[Any, Any], message: str
) -> None:
    with pytest.raises(TypeError, match=message):
        MixtureSchedule(components)


def test_mixture_schedule_max_weight_is_normalized_peak() -> None:
    schedule = MixtureSchedule(
        {
            "alpha": PiecewiseConstantSchedule([(0, 1.0), (5, 3.0)]),
            "beta": PiecewiseLinearSchedule([(0, 1.0), (5, 3.0)]),
            "gamma": 0.0,
        }
    )
    # Beta peaks at round 4, the last round before alpha's jump: it has
    # ramped to 2.6 while alpha is still 1.0.
    assert schedule.max_weight("alpha") == pytest.approx(0.5)
    assert schedule.max_weight("beta") == pytest.approx(2.6 / 3.6)
    assert schedule.max_weight("gamma") == 0.0
    late = MixtureSchedule(
        {"alpha": PiecewiseConstantSchedule([(0, 0.0), (5, 3.0)]), "beta": 1.0}
    )
    assert late.max_weight("alpha") == pytest.approx(0.75)
    assert late.max_weight("beta") == 1.0
    ramp = MixtureSchedule(
        {"alpha": PiecewiseLinearSchedule([(0, 0.0), (10, 1.0)]), "beta": 1.0}
    )
    assert ramp.max_weight("alpha") == pytest.approx(0.5)


def test_flat_interpolation_returns_its_stored_weight() -> None:
    schedule = MixtureSchedule(
        {"a": PiecewiseLinearSchedule([(0, 0.1), (10, 0.1)]), "b": 0.1}
    )
    # Interpolating 0.1 to 0.1 gives 0.5000000000000001 at round 2, and a
    # 16-record share of 8.000000000000002 rounds up to 9.
    assert {schedule.weights_at(r)["a"] for r in range(12)} == {0.5}
    assert schedule.max_weight("a") == 0.5


@pytest.mark.parametrize(
    "start,scale,rounds",
    [
        (1.0, 2.0, 7),
        (0.1, 3.0, 10),
        (0.31791893133823645, 0.8327564571490031, 6),
        (0.7, 0.2, 50),
    ],
)
def test_max_weight_bounds_proportional_interpolations(
    start: float, scale: float, rounds: int
) -> None:
    # Both weights change by the same factor, so the mixture never changes;
    # normalizing each round separately would round it up and down by an ulp.
    schedule = MixtureSchedule(
        {
            "a": PiecewiseLinearSchedule([(0, start), (rounds, start * scale)]),
            "b": PiecewiseLinearSchedule([(0, 2 * start), (rounds, 2 * start * scale)]),
        }
    )
    mixtures = {tuple(schedule.weights_at(r).values()) for r in range(rounds + 2)}
    assert len(mixtures) == 1
    assert not schedule._varies
    for name in ("a", "b"):
        assert all(
            schedule.weights_at(r)[name] <= schedule.max_weight(name)
            for r in range(rounds + 2)
        )


def test_max_weight_uses_held_share_before_jump() -> None:
    schedule = MixtureSchedule(
        {
            "a": PiecewiseLinearSchedule([(0, 1), (5, 3)]),
            "b": PiecewiseLinearSchedule([(0, 3), (5, 9)]),
            "c": PiecewiseConstantSchedule([(0, 0), (5, 1)]),
        }
    )
    # The first two weights stay in a 1:3 ratio until c enters at round 5.
    observed_peak = max(schedule.weights_at(r)["a"] for r in range(6))
    assert observed_peak == 0.25
    assert schedule.max_weight("a") == observed_peak


def test_a_share_that_stays_constant_while_others_change_stays_exact() -> None:
    # The total stays 4, so a's share is 0.25 throughout; normalizing round 2
    # on its own gives 0.25000000000000006.
    schedule = MixtureSchedule(
        {
            "a": 1.0,
            "b": PiecewiseLinearSchedule([(0, 0.0), (5, 1.0)]),
            "c": PiecewiseLinearSchedule([(0, 3.0), (5, 2.0)]),
        }
    )
    assert {schedule.weights_at(r)["a"] for r in range(7)} == {0.25}
    assert schedule.max_weight("a") == 0.25


@pytest.mark.parametrize("divisor", [1, 10, 13])
def test_rescaling_a_ramp_preserves_its_integral_chunk_share(divisor: int) -> None:
    schedules = {
        name: PiecewiseLinearSchedule([(0, first / divisor), (20, last / divisor)])
        for name, first, last in zip("abc", (1, 1, 8), (4, 33, 3))
    }
    schedule = MixtureSchedule(schedules)
    assert schedule.max_weight("a") == 0.1
    assert {schedule.weights_at(i)["a"] for i in range(21)} == {0.1}


def test_exactly_proportional_weights_have_identical_peaks() -> None:
    # Doubling a float is exact. Both triples have identical relative weights.
    for unit in (1.0, 0.7):
        schedule = MixtureSchedule({"a": unit, "b": 2 * unit, "c": 4 * unit})
        assert schedule.max_weight("a") == 1 / 7
        assert schedule.weights_at(0)["a"] == 1 / 7


def test_round_queries_reuse_exact_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    schedules = {
        name: PiecewiseLinearSchedule([(0, first / 13), (20, last / 13)])
        for name, first, last in zip("abc", (1, 1, 8), (4, 33, 3))
    }
    schedule = MixtureSchedule(schedules)

    def unexpected_normalization(*args: Any) -> None:
        pytest.fail("exact normalization repeated after construction")

    monkeypatch.setattr(
        "zephon.work.curriculum._normalized_shares", unexpected_normalization
    )
    assert {schedule.weights_at(i)["a"] for i in range(22)} == {0.1}


def test_a_tiny_positive_share_stays_positive() -> None:
    schedule = MixtureSchedule(
        {"a": PiecewiseLinearSchedule([(0, 0.0), (10, 1e-15)]), "b": 1.0}
    )
    assert all(schedule.weights_at(r)["a"] > 0.0 for r in range(1, 12))


@pytest.mark.parametrize(
    "a,evaluations",
    [
        (PiecewiseLinearSchedule([(0, 1), (5, 2), (10, 3), (15, 4)]), 4),
        # Each jump also needs the round before it.
        (PiecewiseConstantSchedule([(0, 1), (5, 2), (10, 3), (15, 4)]), 7),
    ],
    ids=["linear", "jumps"],
)
def test_construction_normalizes_each_scanned_position_once(
    a: PiecewiseLinearSchedule | PiecewiseConstantSchedule,
    evaluations: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    positions: list[int] = []
    normalized_at = _Curriculum.normalized_at

    def counting(self: _Curriculum, position: int) -> tuple[float, ...]:
        positions.append(position)
        return normalized_at(self, position)

    monkeypatch.setattr(_Curriculum, "normalized_at", counting)
    MixtureSchedule({"a": a, "b": 1.0})
    assert len(positions) == len(set(positions)) == evaluations


@pytest.mark.parametrize(
    "components,position",
    [
        ({"a": 1e308, "b": 1e308}, 0),
        ({"a": PiecewiseConstantSchedule([(0, 1.0), (7, 1e308)]), "b": 1e308}, 7),
    ],
    ids=["from-start", "later-breakpoint"],
)
def test_mixture_schedule_rejects_overflowing_totals(
    components: dict[str, Any], position: int
) -> None:
    with pytest.raises(ValueError, match=f"position {position} must have a positive"):
        MixtureSchedule(components)


def test_single_lane_schedule_advances_per_chunk_round() -> None:
    work = _two_dataset_work(200, chunk_size=10, schedule=_crossfade(10))
    ws = work.clone_for_lane(0, canonical_replicas=1)

    chunks = [ws.next_chunk() for _ in range(11)]
    assert all(chunk is not None for chunk in chunks)
    assert chunks[0].components.keys() == {"alpha"}
    assert len(chunks[5].components["alpha"]) == 5
    assert len(chunks[5].components["beta"]) == 5
    assert chunks[10].components.keys() == {"beta"}


def test_chunk_round_indexing_across_lanes_agrees() -> None:
    # With canonical_replicas=2 the lanes split global chunks by parity but
    # share each chunk round, so both must install that round's weights.
    schedule = _crossfade(4)
    work = _two_dataset_work(400, chunk_size=10, schedule=schedule)
    lane0 = work.clone_for_lane(0, canonical_replicas=2)
    lane1 = work.clone_for_lane(1, canonical_replicas=2)

    for chunk_round in range(4):
        assert lane0.next_chunk() is not None
        assert lane1.next_chunk() is not None
        expected = schedule.weights_at(chunk_round)
        assert lane0._strategy.weights == expected
        assert lane1._strategy.weights == expected


def test_schedule_deterministic_under_out_of_lockstep_lanes() -> None:
    ref_lane0 = _make_curriculum_work().clone_for_lane(0, canonical_replicas=2)
    reference = [ref_lane0.next_chunk().components for _ in range(8)]

    work = _make_curriculum_work()
    lane0 = work.clone_for_lane(0, canonical_replicas=2)
    lane1 = work.clone_for_lane(1, canonical_replicas=2)
    # Lane 0's next internal draw is a round-0 discard that skips re-applying
    # the schedule; lane 1 racing ahead must not change the weights it uses.
    got = [lane0.next_chunk().components]
    for _ in range(12):
        assert lane1.next_chunk() is not None
    got.extend(lane0.next_chunk().components for _ in range(7))

    assert got == reference


def test_schedule_deterministic_under_lanes_per_worker() -> None:
    references = []
    for lane_id in (0, 1):
        lane = _make_curriculum_work().clone_for_lane(lane_id, canonical_replicas=2)
        references.append([lane.next_chunk().components for _ in range(6)])

    work = _make_curriculum_work()
    lanes = [work.clone_for_lane(lane_id, canonical_replicas=2) for lane_id in (0, 1)]
    got: list[list[Any]] = [[], []]
    for lane_id in [0, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0]:
        got[lane_id].append(lanes[lane_id].next_chunk().components)

    assert got == references


@pytest.mark.parametrize(
    "names", [("alpha", "gamma"), ("alpha",), ("alpha", "beta", "gamma")]
)
def test_schedule_rejects_mismatched_components(names: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="must match work source dataset names"):
        _two_dataset_work(
            20, chunk_size=5, schedule=MixtureSchedule(dict.fromkeys(names, 1.0))
        )


_FORWARD_SIZES = {"easy": 300, "mid": 200, "hard": 100}


def _lead(name: str) -> dict[str, float]:
    return {other: 95.0 if other == name else 2.5 for other in _FORWARD_SIZES}


def _forward_curriculum(**kwargs: Any) -> ScheduledMixtureWorkSource:
    # Each phase runs one dataset dry before the schedule moves on.
    return ScheduledMixtureWorkSource(
        [_make_dataset(name, n) for name, n in _FORWARD_SIZES.items()],
        MixtureSchedule(
            phases=[(0, _lead("easy")), (6, _lead("mid")), (12, _lead("hard"))]
        ),
        chunk_size=10,
        seed=0,
        exhausted_policy="redistribute",
        **kwargs,
    )


def _drain(lane: WorkSource) -> list[WorkChunk]:
    chunks: list[WorkChunk] = []
    while (chunk := lane.next_chunk()) is not None:
        chunks.append(chunk)
    return chunks


def _drawn(chunks: list[WorkChunk]) -> list[tuple[str, str]]:
    return [
        (name, str(sample_id))
        for chunk in chunks
        for name, ids in chunk.components.items()
        for sample_id in ids
    ]


@pytest.mark.parametrize("lanes", [1, 4])
def test_scheduled_redistribution_reads_every_record_once(lanes: int) -> None:
    work = _forward_curriculum()
    drawn = [
        key
        for lane in range(lanes)
        for key in _drawn(_drain(work.clone_for_lane(lane, lanes)))
    ]
    assert len(drawn) == len(set(drawn)) == sum(_FORWARD_SIZES.values())


def test_scheduled_redistribution_follows_the_schedule_until_datasets_run_dry() -> None:
    chunks = _drain(_forward_curriculum().clone_for_lane(0, 1))
    leads = [max(counts, key=counts.__getitem__) for counts in map(_counts, chunks)]
    assert leads[:12] == ["easy"] * 6 + ["mid"] * 6
    # hard runs dry during its phase; the remaining easy and mid records follow.
    assert "hard" not in _counts(chunks[-1])


@pytest.mark.parametrize("cut", [1, 5, 11, 20])
def test_scheduled_redistribution_restores_mid_run(cut: int) -> None:
    for lane_id in range(4):
        reference = _drawn(_drain(_forward_curriculum().clone_for_lane(lane_id, 4)))
        first = _forward_curriculum().clone_for_lane(lane_id, 4)
        head = [first.next_chunk() for _ in range(cut)]
        restored = _forward_curriculum().clone_for_lane(lane_id, 4)
        restored.load_state_dict(first.state_dict())
        chunks = [chunk for chunk in head if chunk is not None] + _drain(restored)
        assert _drawn(chunks) == reference


def test_scheduled_redistribution_sizes_repeat_datasets_by_survivor_share() -> None:
    # Once beta runs dry, alpha takes whole chunks: 10 records, not 2.
    datasets = [_make_dataset("alpha", 3), _make_dataset("beta", 100)]
    schedule = MixtureSchedule({"alpha": 0.1, "beta": 0.9})
    with pytest.raises(ValueError, match="'alpha' has 3 samples"):
        ScheduledMixtureWorkSource(
            datasets,
            schedule,
            chunk_size=10,
            exhausted_policy={"alpha": "repeat", "beta": "redistribute"},
        )
    ScheduledMixtureWorkSource(
        datasets, schedule, chunk_size=10, exhausted_policy="repeat"
    )


def _hand_over(policy: str, **kwargs: Any) -> WorkSource:
    # alpha's two records fill round 0; beta's four take over from round 1.
    return ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 2), _make_dataset("beta", 4)],
        MixtureSchedule(
            phases=[(0, {"alpha": 1, "beta": 0}), (1, {"alpha": 0, "beta": 1})]
        ),
        chunk_size=2,
        exhausted_policy={"alpha": policy, "beta": "redistribute"},
        **kwargs,
    )


def test_redistributing_dataset_drains_after_the_stopping_one_retires() -> None:
    work = _hand_over("stop", stop_after_passes=None)
    assert len(_drawn(_drain(work.clone_for_lane(0, 1)))) == 6


def test_repeat_dataset_idle_at_the_end_does_not_make_the_source_endless() -> None:
    work = _hand_over("repeat", stop_after_passes=None)
    with pytest.raises(RuntimeError, match="depends on the schedule"):
        work.total_samples
    assert len(_drawn(_drain(work.clone_for_lane(0, 1)))) == 6


def test_constant_schedule_sizes_redistribution_survivors_like_a_static_mixture() -> (
    None
):
    # alpha and beta draw 2 records per chunk until gamma runs dry, then 4.
    datasets = [
        _make_dataset("alpha", 4),
        _make_dataset("beta", 4),
        _make_dataset("gamma", 16),
    ]
    policy = {"alpha": "repeat", "beta": "repeat", "gamma": "redistribute"}
    weights = {"alpha": 1.0, "beta": 1.0, "gamma": 2.0}
    StaticMixtureWorkSource(datasets, weights, chunk_size=8, exhausted_policy=policy)
    work = ScheduledMixtureWorkSource(
        datasets, MixtureSchedule(weights), chunk_size=8, exhausted_policy=policy
    ).clone_for_lane(0, 1)
    assert [_counts(work.next_chunk()) for _ in range(4)] == (
        [{"alpha": 2, "beta": 2, "gamma": 4}] * 4
    )
    assert _counts(work.next_chunk()) == {"alpha": 4, "beta": 4}


def test_redistributing_dataset_held_at_zero_with_records_left_raises() -> None:
    work = ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 100), _make_dataset("beta", 100)],
        MixtureSchedule(
            phases=[(0, {"alpha": 1, "beta": 1}), (2, {"alpha": 1, "beta": 0})]
        ),
        chunk_size=10,
        exhausted_policy="redistribute",
    ).clone_for_lane(0, 1)
    # Planned before the first chunk, so it fails before reading any data.
    with pytest.raises(ValueError, match=r"\['beta'\] at weight 0 with records left"):
        work.next_chunk()


def test_source_raises_when_only_zero_weight_redistributing_data_is_left() -> None:
    # alpha runs dry in round 2 while beta waits for round 100.
    work = ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 20), _make_dataset("beta", 100)],
        MixtureSchedule(
            phases=[(0, {"alpha": 1, "beta": 0}), (100, {"alpha": 1, "beta": 1})]
        ),
        chunk_size=10,
        exhausted_policy="redistribute",
    ).clone_for_lane(0, 1)
    with pytest.raises(ValueError, match="every dataset with a positive weight"):
        work.next_chunk()


def test_token_schedule_mixes_tokens_not_records() -> None:
    lengths = {"short": 20, "long": 100}
    datasets = [
        Dataset.from_dict(
            name,
            {
                0: InMemoryShard(
                    [{"text": f"{i:06d}".ljust(n, "x")} for i in range(1000)]
                )
            },
        )
        for name, n in lengths.items()
    ]
    work = ScheduledMixtureWorkSource(
        datasets,
        MixtureSchedule(
            phases=[(0, {"short": 9, "long": 1}), (10, {"short": 1, "long": 9})]
        ),
        chunk_size=40,
        seed=0,
        exhausted_policy="redistribute",
        token_estimation=TokenEstimation(primer=1.0),
    )
    work.prime()
    lane = work.clone_for_lane(0, 1)
    rounds = [_counts(lane.next_chunk()) for _ in range(20)]

    def long_share(chunks: list[dict[str, int]]) -> float:
        tokens = {
            name: sum(counts.get(name, 0) * length for counts in chunks)
            for name, length in lengths.items()
        }
        return tokens["long"] / sum(tokens.values())

    assert long_share(rounds[:10]) == pytest.approx(0.1, abs=0.02)
    assert long_share(rounds[10:]) == pytest.approx(0.9, abs=0.02)


_LENGTHS = {"short": 20, "long": 100}


def _token_work(
    records: int, boundary: int, chunk_size: int = 40, **kwargs: Any
) -> ScheduledMixtureWorkSource:
    datasets = [
        Dataset.from_dict(
            name,
            {
                0: InMemoryShard(
                    [{"text": f"{i:06d}".ljust(n, "x")} for i in range(records)]
                )
            },
        )
        for name, n in _LENGTHS.items()
    ]
    work = ScheduledMixtureWorkSource(
        datasets,
        MixtureSchedule(
            phases=[(0, {"short": 9, "long": 1}), (boundary, {"short": 1, "long": 9})],
            unit="token",
        ),
        chunk_size=chunk_size,
        seed=0,
        token_estimation=TokenEstimation(primer=1.0),
        **kwargs,
    )
    work.prime()
    return work


def _tokens(counts: dict[str, int]) -> int:
    return sum(counts.get(name, 0) * length for name, length in _LENGTHS.items())


def test_token_schedule_switches_at_its_token_position() -> None:
    lane = _token_work(2000, 10_000, exhausted_policy="repeat").clone_for_lane(0, 1)
    rounds = [_counts(lane.next_chunk()) for _ in range(30)]
    switch = next(
        i
        for i, counts in enumerate(rounds)
        if counts.get("long", 0) > counts.get("short", 0)
    )
    before = rounds[:switch]
    # Full rounds until the boundary is near, then one shorter round to reach it.
    assert [sum(c.values()) for c in before[:-1]] == [40] * (switch - 1)
    assert 0 < sum(before[-1].values()) < 40
    assert sum(map(_tokens, before)) == pytest.approx(10_000, rel=0.02)
    assert sum(rounds[switch].values()) == 40


def test_token_schedule_keeps_token_shares() -> None:
    lane = _token_work(2000, 10_000, exhausted_policy="repeat").clone_for_lane(0, 1)
    rounds = [_counts(lane.next_chunk()) for _ in range(30)]

    def long_share(chunks: list[dict[str, int]]) -> float:
        return sum(c.get("long", 0) * 100 for c in chunks) / sum(map(_tokens, chunks))

    assert long_share(rounds[:10]) == pytest.approx(0.1, abs=0.02)
    assert long_share(rounds[-10:]) == pytest.approx(0.9, abs=0.02)


@pytest.mark.parametrize("cut", [1, 2, 4])
def test_token_schedule_restores_inside_the_split_round(cut: int) -> None:
    def build() -> ScheduledMixtureWorkSource:
        return _token_work(200, 5_000, exhausted_policy="redistribute")

    lanes = 4
    references = [
        _drawn(_drain(build().clone_for_lane(lane, lanes))) for lane in range(lanes)
    ]
    drawn = [key for reference in references for key in reference]
    assert len(drawn) == len(set(drawn)) == 400
    for lane_id in range(lanes):
        first = build().clone_for_lane(lane_id, lanes)
        head = [first.next_chunk() for _ in range(cut)]
        restored = build().clone_for_lane(lane_id, lanes)
        restored.load_state_dict(first.state_dict())
        chunks = [chunk for chunk in head if chunk is not None] + _drain(restored)
        assert _drawn(chunks) == references[lane_id]


def _unit_cost_source(
    sizes: dict[str, int], schedule: MixtureSchedule, **kwargs: Any
) -> ScheduledMixtureWorkSource:
    datasets = [
        Dataset.from_dict(n, {0: InMemoryShard([{"text": "x"}] * size)})
        for n, size in sizes.items()
    ]
    return ScheduledMixtureWorkSource(
        datasets, schedule, lane_assignment="modulo", shuffle_shards=False, **kwargs
    )


@pytest.mark.parametrize("lanes, next_size", [(1, 48), (2, 12)])
def test_redistribution_replans_an_incomplete_token_split(
    lanes: int, next_size: int
) -> None:
    work = _unit_cost_source(
        {"a": 1, "b": 200, "c": 200},
        MixtureSchedule(
            phases=[(0, {"a": 99, "b": 1, "c": 0}), (50, {"a": 0, "b": 1, "c": 99})],
            unit="token",
        ),
        chunk_size=100,
        exhausted_policy="redistribute",
        token_estimation=TokenEstimation(primer=1.0),
    )
    work.prime()
    lane = work.clone_for_lane(0, lanes)
    assert _counts(lane.next_chunk()) == {"a": 1, "b": 1}
    restored = work.clone_for_lane(0, lanes)
    restored.load_state_dict(lane.state_dict())
    for source in (lane, restored):
        # With two lanes, lane 1 still takes its planned 25 in round 0.
        # That leaves 23 tokens, or about 12 records per lane in round 1.
        assert _counts(source.next_chunk()) == {"b": next_size}
        chunk = source.next_chunk()
        assert chunk is not None and chunk.target_mixture == {"b": 0.01, "c": 0.99}


@pytest.mark.parametrize("boundary, expected_records", [(10, 5), (19, 10), (20, 10)])
def test_completed_token_split_advances_despite_cost_estimation_error(
    boundary: int, expected_records: int
) -> None:
    datasets = [
        Dataset.from_dict(
            "a",
            {
                0: InMemoryShard([{"text": "x"}] * 10),
                1: InMemoryShard([{"text": "xxx"}] * 10),
            },
        ),
        _make_dataset("b", 100),
    ]
    work = ScheduledMixtureWorkSource(
        datasets,
        MixtureSchedule(
            phases=[(0, {"a": 1, "b": 0}), (boundary, {"a": 0, "b": 1})], unit="token"
        ),
        chunk_size=10,
        shuffle_shards=False,
        exhausted_policy="repeat",
        token_estimation=TokenEstimation(primer=1.0),
    )
    work.prime()
    lane = work.clone_for_lane(0, 1)
    # The mean cost is two. Even when the boundary calls for a full chunk,
    # delivering all planned records from the cheaper shard completes the round.
    assert _counts(lane.next_chunk()) == {"a": expected_records}
    assert lane.state_dict()["schedule_state"]["tokens_drawn"] == expected_records
    assert _counts(lane.next_chunk()) == {"b": 10}


@pytest.mark.parametrize("policy", ["stop", "redistribute", "repeat"])
def test_scheduled_length_accounts_for_early_exhaustion(policy: str) -> None:
    work = _unit_cost_source(
        {"a": 2, "b": 100},
        MixtureSchedule(phases=[(0, {"a": 1, "b": 0}), (100, {"a": 0, "b": 1})]),
        chunk_size=2,
        exhausted_policy={"a": policy, "b": "repeat"},
        max_repeats={"a": 0, "b": None} if policy == "repeat" else None,
    )
    with pytest.raises(RuntimeError, match="depends on the schedule"):
        _ = work.total_samples
    lane = work.clone_for_lane(0, 1)
    assert _counts(lane.next_chunk()) == {"a": 2}
    assert lane.next_chunk() is None


def test_scheduled_length_with_a_repeat_in_every_phase_is_unbounded() -> None:
    work = _unit_cost_source(
        {"a": 100, "b": 100, "c": 1},
        MixtureSchedule(
            phases=[(0, {"a": 1, "b": 0, "c": 1}), (5, {"a": 0, "b": 1, "c": 1})]
        ),
        chunk_size=2,
        exhausted_policy={"a": "repeat", "b": "repeat", "c": "redistribute"},
    )
    assert work.total_samples == math.inf


@pytest.mark.parametrize("scheduled", [False, True])
def test_zero_debt_retirement_resets_survivor_rounding(scheduled: bool) -> None:
    weights = {"a": 1.0, "b": 1.0, "c": 1.0, "d": 6.0}
    datasets = [_make_dataset(n, 8 if n == "d" else 1) for n in weights]
    policies = {n: "redistribute" if n == "d" else "repeat" for n in weights}
    if scheduled:
        work = ScheduledMixtureWorkSource(
            datasets, MixtureSchedule(weights), chunk_size=3, exhausted_policy=policies
        )
    else:
        work = StaticMixtureWorkSource(
            datasets, weights, chunk_size=3, exhausted_policy=policies
        )
    lane = work.clone_for_lane(0, 1)
    for _ in range(4):
        assert _counts(lane.next_chunk())["d"] == 2
    restored = work.clone_for_lane(0, 1)
    restored.load_state_dict(lane.state_dict())
    for source in (lane, restored):
        for _ in range(3):
            assert _counts(source.next_chunk()) == {"a": 1, "b": 1, "c": 1}


def test_fractional_costs_are_charged_once_and_round_to_the_same_position(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    schedule = MixtureSchedule(
        {
            "a": PiecewiseLinearSchedule([(0, 1.0), (17, 0.0)]),
            "b": PiecewiseLinearSchedule([(0, 0.0), (17, 1.0)]),
        },
        unit="token",
    )
    work = _unit_cost_source(
        {"a": 100, "b": 100},
        schedule,
        chunk_size=10,
        exhausted_policy="repeat",
        token_estimation=TokenEstimation(primer=1.2),
    )
    work.prime()
    lane = work.clone_for_lane(0, 1)
    calls = 0
    original = static_mixture.PerShardTokenCost.cost

    def counted(self: Any, name: str, sample_id: Any) -> float:
        nonlocal calls
        calls += 1
        return original(self, name, sample_id)

    monkeypatch.setattr(static_mixture.PerShardTokenCost, "cost", counted)
    assert _counts(lane.next_chunk()) == {"a": 10}
    assert calls == 10
    assert lane.state_dict()["schedule_state"]["tokens_drawn"] == 12
    chunk = lane.next_chunk()
    assert chunk is not None and chunk.target_mixture == schedule.weights_at(12)


def test_terminal_token_attempt_does_not_charge_rolled_back_draws() -> None:
    work = _unit_cost_source(
        {"a": 12},
        MixtureSchedule({"a": 1.0}, unit="token"),
        chunk_size=10,
        exhausted_policy="stop",
        token_estimation=TokenEstimation(primer=1.0),
    )
    work.prime()
    lane = work.clone_for_lane(0, 1)
    assert _counts(lane.next_chunk()) == {"a": 10}
    assert lane.next_chunk() is None
    state = lane.state_dict()
    assert state["schedule_state"]["tokens_drawn"] == 10
    restored = work.clone_for_lane(0, 1)
    restored.load_state_dict(state)
    assert restored.next_chunk() is None
    assert restored.state_dict() == state


@pytest.mark.parametrize("available", [4, 5])
def test_token_split_validates_actual_repeat_draws(available: int) -> None:
    work = _unit_cost_source(
        {"a": available, "b": 100, "c": 100},
        MixtureSchedule(
            phases=[(0, {"a": 1, "b": 1, "c": 0}), (10, {"a": 0, "b": 0, "c": 1})],
            unit="token",
        ),
        chunk_size=100,
        exhausted_policy="repeat",
        token_estimation=TokenEstimation(primer=1.0),
    )
    work.prime()
    lane = work.clone_for_lane(0, 1)
    if available == 5:
        assert _counts(lane.next_chunk()) == {"a": 5, "b": 5}
        assert _counts(lane.next_chunk()) == {"c": 100}
    else:
        before = lane.state_dict()
        for _ in range(2):
            with pytest.raises(ValueError, match="requires at least 5"):
                lane.next_chunk()
            after = lane.state_dict()
            for key in ("cursor_states", "token_deficits", "global_chunk_index"):
                assert after[key] == before[key]
            assert after["schedule_state"]["tokens_drawn"] == 0


def test_undersized_token_repeat_fails_before_resetting_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = _unit_cost_source(
        {"a": 1, "b": 20_000},
        MixtureSchedule({"a": 1, "b": 1}, unit="token"),
        exhausted_policy="repeat",
        token_estimation=TokenEstimation(primer=1.0),
    )
    work.prime()
    lane = work.clone_for_lane(0, 1)

    def unexpected_reset(*args: Any, **kwargs: Any) -> None:
        pytest.fail("this chunk has already used a whole pass of a")

    monkeypatch.setattr(static_mixture._DatasetCursor, "reset", unexpected_reset)
    with pytest.raises(ValueError, match="'a' has 1 samples.*at least 2"):
        lane.next_chunk()
    assert lane.state_dict()["global_chunk_index"] == 0


def test_stop_can_terminate_a_token_chunk_after_a_repeat_overdraw() -> None:
    work = _unit_cost_source(
        {"a": 1, "b": 3},
        MixtureSchedule(
            phases=[(0, {"a": 0, "b": 1}), (2, {"a": 9, "b": 1})], unit="token"
        ),
        chunk_size=100,
        exhausted_policy={"a": "repeat", "b": "stop"},
        token_estimation=TokenEstimation(primer=1.0),
    )
    work.prime()
    lane = work.clone_for_lane(0, 1)
    assert _counts(lane.next_chunk()) == {"b": 2}
    before = lane.state_dict()
    assert lane.next_chunk() is None
    after = lane.state_dict()
    for key in ("cursor_states", "token_deficits", "global_chunk_index"):
        assert after[key] == before[key]
    assert after["schedule_state"]["tokens_drawn"] == 2


def test_token_split_ignores_an_unchanged_normalized_mixture() -> None:
    work = _unit_cost_source(
        {"a": 200, "b": 200},
        MixtureSchedule(
            phases=[
                (0, {"a": 1, "b": 1}),
                (2, {"a": 2, "b": 2}),
                (6, {"a": 0, "b": 1}),
            ],
            unit="token",
        ),
        chunk_size=10,
        exhausted_policy="repeat",
        token_estimation=TokenEstimation(primer=1.0),
    )
    work.prime()
    lane = work.clone_for_lane(0, 2)
    assert sum(_counts(lane.next_chunk()).values()) == 3
    restored = work.clone_for_lane(0, 2)
    restored.load_state_dict(lane.state_dict())
    assert _counts(restored.next_chunk()) == _counts(lane.next_chunk()) == {"b": 10}


@pytest.mark.parametrize("unit", ["chunk_round", "token"])
def test_length_after_a_successful_handoff_to_unbounded_repeat(
    unit: Literal["chunk_round", "token"],
) -> None:
    work = _unit_cost_source(
        {"a": 10, "b": 10},
        MixtureSchedule(
            phases=[
                (0, {"a": 1, "b": 0}),
                (10 if unit == "token" else 1, {"a": 0, "b": 1}),
            ],
            unit=unit,
        ),
        chunk_size=10,
        exhausted_policy={"a": "redistribute", "b": "repeat"},
        token_estimation=TokenEstimation(primer=1.0),
    )
    work.prime()
    lane = work.clone_for_lane(0, 1)
    with pytest.raises(RuntimeError, match="depends on the schedule"):
        _ = lane.total_samples
    assert _counts(lane.next_chunk()) == {"a": 10}
    assert _counts(lane.next_chunk()) == {"b": 10}
    assert lane.total_samples == math.inf
    restored = work.clone_for_lane(0, 1)
    restored.load_state_dict(lane.state_dict())
    assert restored.total_samples == math.inf


def test_step_plan_repeat_error_only_suggests_supported_policies() -> None:
    work = ScheduledMixtureWorkSource(
        [_make_dataset("a", 2)],
        StepMixturePlan(total_steps=8, phases=[(0, {"a": 1})]),
        chunk_size=4,
    )
    with pytest.raises(ValueError, match="Reduce chunk_size") as exc:
        _prepare_like_the_engine(
            work,
            canonical_replicas=1,
            output_batch_size=4,
            preserves_cursor_order=True,
            global_batch_size=4,
        )
    assert "redistribute" not in str(exc.value)


def test_token_schedule_rejects_a_repeat_too_small_for_its_split() -> None:
    work = _unit_cost_source(
        {"a": 9, "b": 500},
        MixtureSchedule(
            phases=[(0, {"a": 1, "b": 0}), (10, {"a": 0, "b": 1})], unit="token"
        ),
        chunk_size=100,
        exhausted_policy="repeat",
        token_estimation=TokenEstimation(primer=1.0),
    )
    work.prime()
    with pytest.raises(ValueError, match="'a' has 9 samples.*at least 10"):
        work.clone_for_lane(0, 1).next_chunk()


def test_token_schedule_rechecks_repeat_size_after_another_lane_retires_a_dataset() -> (
    None
):
    work = _unit_cost_source(
        {"a": 2, "b": 3},
        MixtureSchedule({"a": 1, "b": 9}, unit="token"),
        chunk_size=10,
        exhausted_policy={"a": "repeat", "b": "redistribute"},
        token_estimation=TokenEstimation(primer=1.0),
    )
    work.prime()
    assert _counts(work.clone_for_lane(0, 2).next_chunk()) == {"a": 1, "b": 3}
    # Lane 1 is still in round 0 but now draws its entire chunk from a.
    with pytest.raises(ValueError, match="'a' has 2 samples.*at least 10"):
        work.clone_for_lane(1, 2).next_chunk()


@pytest.mark.parametrize(
    "field,value",
    [
        ("chunk_round", 1),
        ("chunk_size", 0),
        ("chunk_size", 17),
        ("position", -1),
        ("position", True),
        ("position", 1_000_000),
        ("split_boundary", 7),
        ("split_boundary", True),
    ],
)
def test_restore_rejects_invalid_token_round(field: str, value: Any) -> None:
    work = _token_work(200, 1_000, chunk_size=16, exhausted_policy="repeat")
    lane = work.clone_for_lane(0, 2)
    lane.next_chunk()
    state = lane.state_dict()
    state["schedule_state"]["round"][field] = value
    with pytest.raises(RuntimeError, match="invalid checkpoint token round"):
        work.clone_for_lane(0, 2).load_state_dict(state)


def test_token_schedule_needs_token_estimation_and_a_matching_checkpoint() -> None:
    datasets = [_make_dataset("alpha", 100), _make_dataset("beta", 100)]
    tokens = MixtureSchedule({"alpha": 1.0, "beta": 1.0}, unit="token")
    with pytest.raises(ValueError, match="needs token_estimation"):
        ScheduledMixtureWorkSource(datasets, tokens)
    with pytest.raises(ValueError, match="unit must be"):
        MixtureSchedule({"alpha": 1.0}, unit="tokens")  # type: ignore[arg-type]
    assert MixtureSchedule.from_dict(tokens.to_dict()) == tokens
    rounds = MixtureSchedule({"alpha": 1.0, "beta": 1.0})
    assert rounds.to_dict()["unit"] == "chunk_round"
    assert rounds != tokens

    def build(schedule: MixtureSchedule) -> WorkSource:
        work = ScheduledMixtureWorkSource(
            datasets,
            schedule,
            chunk_size=10,
            token_estimation=TokenEstimation(primer=1.0),
        )
        work.prime()
        return work.clone_for_lane(0, 1)

    lane = build(tokens)
    lane.next_chunk()
    with pytest.raises(RuntimeError, match="unit"):
        build(rounds).load_state_dict(lane.state_dict())


def test_peak_shares_checks_position_before_step_jump() -> None:
    # At round 9 (just before beta jumps from 0.1 to 10.0), alpha's survivor
    # share is 0.9 / (0.9 + 0.1) = 0.9, vs 0 and 1/11 at breakpoints 0 and 10.
    with pytest.raises(ValueError, match="'alpha' has 5 samples"):
        ScheduledMixtureWorkSource(
            [
                _make_dataset("alpha", 5),
                _make_dataset("beta", 100),
                _make_dataset("gamma", 100),
            ],
            MixtureSchedule(
                {
                    "alpha": PiecewiseLinearSchedule([(0, 0.0), (10, 1.0)]),
                    "beta": PiecewiseConstantSchedule([(0, 0.1), (10, 10.0)]),
                    "gamma": 1.0,
                }
            ),
            chunk_size=10,
            exhausted_policy={
                "alpha": "repeat",
                "beta": "repeat",
                "gamma": "redistribute",
            },
        )


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"exhausted_policy": "redistribute"}, "redistribute"),
        ({"token_estimation": TokenEstimation(primer=1.0)}, "token_estimation"),
    ],
)
def test_step_plan_rejects_redistribution_and_token_mixtures(
    kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        ScheduledMixtureWorkSource(
            [_make_dataset("alpha", 100), _make_dataset("beta", 100)],
            _two_phase_plan(8),
            chunk_size=4,
            **kwargs,
        )


def test_schedule_rejects_never_active_components() -> None:
    with pytest.raises(ValueError, match="never active"):
        _two_dataset_work(
            20, chunk_size=5, schedule=MixtureSchedule({"alpha": 1.0, "beta": 0.0})
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"exhausted_policy": {"alpha": "stop", "beta": "repeat"}},
        {"exhausted_policy": "repeat", "max_repeats": {"alpha": 2, "beta": None}},
    ],
    ids=["stop-after-passes", "stop", "capped-repeat"],
)
def test_schedule_rejects_endless_terminating_source(
    kwargs: dict[str, Any],
) -> None:
    # alpha alone can end the run, and the schedule drops it to weight 0 from
    # round 5 with most of its pass left.
    work = ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 100), _make_dataset("beta", 100)],
        MixtureSchedule(
            {"alpha": PiecewiseConstantSchedule([(0, 1.0), (5, 0.0)]), "beta": 1.0}
        ),
        chunk_size=10,
        seed=0,
        shuffle_shards=False,
        **kwargs,
    )
    lane = work.clone_for_lane(0, canonical_replicas=1)
    for _ in range(5):
        assert lane.next_chunk() is not None
    # A retry on the same lane must not slip past the check.
    for _ in range(2):
        with pytest.raises(ValueError, match="From chunk round 5 on.*would never stop"):
            lane.next_chunk()


def test_dataset_that_finishes_before_its_weight_drops_to_zero_can_stop() -> None:
    # alpha completes its only pass in round 0, so ending at weight 0 still
    # lets stop_after_passes=1 end the run once beta has completed too.
    work = ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 4), _make_dataset("beta", 12)],
        MixtureSchedule(
            {
                "alpha": PiecewiseConstantSchedule([(0, 1.0), (1, 0.0)]),
                "beta": PiecewiseConstantSchedule([(0, 0.0), (1, 1.0)]),
            }
        ),
        chunk_size=4,
        seed=0,
    )
    lane = work.clone_for_lane(0, canonical_replicas=1)
    counts = []
    while (chunk := lane.next_chunk()) is not None:
        counts.append(_counts(chunk))
    assert counts == [{"alpha": 4}, {"beta": 4}, {"beta": 4}, {"beta": 4}]


def test_schedule_accepts_zero_weight_when_another_dataset_stops() -> None:
    work = ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 100), _make_dataset("beta", 100)],
        _crossfade(4),
        chunk_size=10,
        seed=0,
        shuffle_shards=False,
        exhausted_policy="stop",
    )
    lane = work.clone_for_lane(0, canonical_replicas=1)
    chunks = 0
    while lane.next_chunk() is not None:
        chunks += 1
    assert 0 < chunks < 20


class _FeedbackSchedule:
    # A mixture-level duck type, like a trainer-feedback controller.
    component_names = ("alpha", "beta")

    def max_weight(self, name: str) -> float:
        return 1.0

    def weights_at(self, chunk_round: int) -> dict[str, float]:
        return {"alpha": 0.0, "beta": 1.0}


class _ShiftedSchedule(MixtureSchedule):  # pyright: ignore[reportGeneralTypeIssues]
    def weights_at(self, chunk_round: int) -> dict[str, float]:
        return super().weights_at(chunk_round + 1)


class _ShiftedPlan(StepMixturePlan):  # pyright: ignore[reportGeneralTypeIssues]
    pass


@pytest.mark.parametrize(
    "schedule",
    [
        cast(MixtureSchedule, _FeedbackSchedule()),
        _ShiftedSchedule({"alpha": 1.0, "beta": 1.0}),
        _ShiftedPlan(schedules={"alpha": 1.0, "beta": 1.0}, total_steps=10),
    ],
    ids=["duck-typed", "schedule-subclass", "plan-subclass"],
)
def test_schedules_other_than_the_two_curriculum_types_are_rejected(
    schedule: MixtureSchedule | StepMixturePlan,
) -> None:
    with pytest.raises(TypeError, match="schedule must be a MixtureSchedule"):
        ScheduledMixtureWorkSource(
            [_make_dataset("alpha", 100), _make_dataset("beta", 100)],
            schedule,
            chunk_size=10,
            exhausted_policy="repeat",
        )


def test_proportional_interpolations_size_repeats_like_fixed_weights() -> None:
    # 1:2 throughout: a fixed 1/3, 2/3 mixture fits datasets of one and two
    # records in chunks of three, so the schedule must too.
    schedule = MixtureSchedule(
        {
            "alpha": PiecewiseLinearSchedule([(0, 1.0), (7, 2.0)]),
            "beta": PiecewiseLinearSchedule([(0, 2.0), (7, 4.0)]),
        }
    )
    datasets = [_make_dataset("alpha", 1), _make_dataset("beta", 2)]
    StaticMixtureWorkSource(
        datasets, {"alpha": 1.0, "beta": 2.0}, chunk_size=3, exhausted_policy="repeat"
    )
    ScheduledMixtureWorkSource(
        datasets, schedule, chunk_size=3, exhausted_policy="repeat"
    )


def test_a_dataset_dropping_out_does_not_starve_an_unchanged_one() -> None:
    # C alternates between 5% and 0 while B stays at 2%. Each time C drops
    # out, B must keep the fraction it has earned toward its next sample.
    phases = [
        (r, {"A": 93.0, "B": 2.0, "C": 5.0} if r % 2 == 0 else {"A": 98.0, "B": 2.0})
        for r in range(100)
    ]
    schedule = MixtureSchedule(
        {
            name: PiecewiseConstantSchedule([(r, w.get(name, 0.0)) for r, w in phases])
            for name in "ABC"
        }
    )
    work = ScheduledMixtureWorkSource(
        [_make_dataset(name, 1_000) for name in "ABC"],
        schedule,
        chunk_size=10,
        exhausted_policy="repeat",
    )
    lane = work.clone_for_lane(0, canonical_replicas=1)
    counts: Counter[str] = Counter()
    for _ in range(100):
        chunk = lane.next_chunk()
        assert chunk is not None
        for name, ids in chunk.components.items():
            counts[name] += len(ids)
    assert counts == {"A": 955, "B": 20, "C": 25}


def test_handed_on_debt_never_makes_a_chunk_overshoot() -> None:
    work = ScheduledMixtureWorkSource(
        [_make_dataset(name, 100) for name in "abcd"],
        MixtureSchedule(dict.fromkeys("abcd", 1.0)),
        chunk_size=1,
        exhausted_policy="repeat",
    )
    strategy = work._strategy
    assert isinstance(strategy, static_mixture.AccumulatorStrategy)
    # c and d were over-served: dropping both hands a debt of -1.2 on, which
    # leaves a's accumulator below -1 even after its share is added.
    strategy._accumulators = {"a": -0.95, "b": 2.15, "c": -0.6, "d": -0.6}
    strategy.set_weights({"a": 0.5, "b": 0.5, "c": 0.0, "d": 0.0})
    chunk = strategy.produce(work._cursors)
    assert chunk is not None
    assert sum(len(ids) for ids in chunk.values()) == 1


@pytest.mark.parametrize(
    ("chunk_size", "switch_round", "new_weights", "first_i_count"),
    [
        (1, 8, [0] * 8 + [9] + [1] * 7, 0),
        (8, 1, [1] * 8 + [8] + [0] * 7, 5),
    ],
    ids=["negative-carry", "positive-carry"],
)
def test_many_datasets_dropping_out_respects_chunk_and_repeat_bounds(
    chunk_size: int, switch_round: int, new_weights: list[int], first_i_count: int
) -> None:
    # After eight draws from sixteen equal datasets, the first eight are half
    # a draw ahead and the last eight are half a draw behind.
    schedule = MixtureSchedule(
        {
            name: PiecewiseConstantSchedule([(0, 1), (switch_round, weight)])
            for name, weight in zip("abcdefghijklmnop", new_weights)
        }
    )
    sizes = {
        name: min(chunk_size, math.ceil(schedule.max_weight(name) * chunk_size) + 1)
        for name in schedule.component_names
    }
    work = ScheduledMixtureWorkSource(
        [_make_dataset(name, size) for name, size in sizes.items()],
        schedule,
        chunk_size=chunk_size,
        exhausted_policy="repeat",
    )
    lane = work.clone_for_lane(0, canonical_replicas=1)
    for _ in range(switch_round):
        assert sum(_counts(lane.next_chunk()).values()) == chunk_size
    resumed = work.clone_for_lane(0, canonical_replicas=1)
    resumed.load_state_dict(lane.state_dict())
    for offset in range(16):
        chunk = lane.next_chunk()
        replayed = resumed.next_chunk()
        assert chunk is not None and replayed is not None
        counts = _counts(chunk)
        if offset == 0:
            assert counts.get("i", 0) == first_i_count
        assert sum(counts.values()) == chunk_size
        assert all(count <= sizes[name] for name, count in counts.items())
        assert replayed.components == chunk.components


def test_scheduled_source_has_no_length() -> None:
    plain = _two_dataset_work(100, chunk_size=10, exhausted_policy="stop")
    assert len(plain) == plain.total_samples == 200
    work = _two_dataset_work(
        100,
        chunk_size=10,
        schedule=MixtureSchedule({"alpha": 3.0, "beta": 1.0}),
        exhausted_policy="stop",
    )
    with pytest.raises(TypeError, match="scheduled work source"):
        len(work)
    with pytest.raises(RuntimeError, match="scheduled work source"):
        _ = work.total_samples


def test_schedule_survives_checkpoint_resume() -> None:
    work_save = _two_dataset_work(200, chunk_size=10, schedule=_crossfade(10))
    ws_save = work_save.clone_for_lane(0, canonical_replicas=1)
    for _ in range(5):
        assert ws_save.next_chunk() is not None
    state = ws_save.state_dict()
    assert state["schedule"] == _crossfade(10).to_dict()

    work_load = _two_dataset_work(200, chunk_size=10, schedule=_crossfade(10))
    ws_load = work_load.clone_for_lane(0, canonical_replicas=1)
    ws_load.load_state_dict(json.loads(json.dumps(state)))

    for _ in range(3):
        assert ws_load.next_chunk().components == ws_save.next_chunk().components


def test_in_place_restore_reapplies_scheduled_round() -> None:
    # Restoring into a lane that already cached a later round must not keep
    # that round's weights for the restored round.
    work = ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 40), _make_dataset("beta", 40)],
        MixtureSchedule(
            {
                "alpha": PiecewiseConstantSchedule([(0, 1.0), (2, 0.0)]),
                "beta": PiecewiseConstantSchedule([(0, 0.0), (2, 1.0)]),
            }
        ),
        chunk_size=4,
        seed=0,
        shuffle_shards=False,
        exhausted_policy="stop",
    )
    lane = work.clone_for_lane(0, canonical_replicas=1)
    for _ in range(2):
        assert lane.next_chunk().components.keys() == {"alpha"}
    state = copy.deepcopy(lane.state_dict())
    expected = lane.next_chunk().components
    assert expected.keys() == {"beta"}

    lane.load_state_dict(state)

    assert lane.next_chunk().components == expected


def test_repeat_guard_uses_schedule_peak_weight() -> None:
    # alpha peaks at 1.0, so one chunk can draw 10 alpha samples; it has 4.
    with pytest.raises(ValueError, match="schedule peak weight=100%") as excinfo:
        ScheduledMixtureWorkSource(
            [_make_dataset("alpha", 4), _make_dataset("beta", 200)],
            _crossfade(10),
            chunk_size=10,
            seed=0,
            shuffle_shards=False,
            exhausted_policy="repeat",
        )
    assert "exhausted_policy='redistribute'" in str(excinfo.value)


def _jump_to_half(chunk_size: int, c_samples: int) -> ScheduledMixtureWorkSource:
    return ScheduledMixtureWorkSource(
        [
            _make_dataset("a", 4 * chunk_size),
            _make_dataset("b", 4 * chunk_size),
            _make_dataset("c", c_samples),
        ],
        MixtureSchedule(
            {"a": 3.0, "b": 1.0, "c": PiecewiseConstantSchedule([(0, 1.0), (3, 4.0)])}
        ),
        chunk_size=chunk_size,
        seed=0,
        shuffle_shards=False,
        exhausted_policy="repeat",
    )


@pytest.mark.parametrize(
    "schedule",
    [
        MixtureSchedule({"a": 1.0, "b": 1.0}),
        # Proportional ramps keep the normalized mixture fixed.
        MixtureSchedule(
            {
                "a": PiecewiseLinearSchedule([(0, 1.0), (10, 3.0)]),
                "b": PiecewiseLinearSchedule([(0, 1.0), (10, 3.0)]),
            }
        ),
    ],
    ids=["constant", "proportional-ramps"],
)
def test_constant_mixture_schedule_uses_the_fixed_weight_bound(
    schedule: MixtureSchedule,
) -> None:
    datasets = [_make_dataset("a", 1), _make_dataset("b", 1)]
    kwargs: dict[str, Any] = {"chunk_size": 2, "seed": 0, "exhausted_policy": "repeat"}
    fixed = StaticMixtureWorkSource(datasets, {"a": 1, "b": 1}, **kwargs)
    scheduled = ScheduledMixtureWorkSource(datasets, schedule, **kwargs)
    fixed_lane = fixed.clone_for_lane(0, canonical_replicas=1)
    scheduled_lane = scheduled.clone_for_lane(0, canonical_replicas=1)
    for _ in range(4):
        assert _counts(scheduled_lane.next_chunk()) == _counts(fixed_lane.next_chunk())


def test_repeat_guard_covers_integral_peak_share_after_weight_change() -> None:
    # c jumps from 0.2 to exactly 0.5: the remainder carried from the 0.2
    # rounds lets round 3 draw 513 of c, one more than its 512 share.
    with pytest.raises(ValueError, match="schedule peak weight"):
        _jump_to_half(1024, 512)
    lane = _jump_to_half(1024, 513).clone_for_lane(0, canonical_replicas=1)
    for _ in range(10):
        assert lane.next_chunk() is not None


def test_allocation_tracks_a_moving_schedule_cumulatively() -> None:
    # The accumulator carries remainders across weight changes, so even a
    # component below 1/chunk_size gets its scheduled share over time.
    chunk_size = 16
    schedule = MixtureSchedule(
        {
            "a": PiecewiseLinearSchedule([(0, 0.01), (200, 0.3), (400, 0.02)]),
            "b": PiecewiseConstantSchedule([(0, 1.0), (150, 0.5), (300, 1.0)]),
            "c": 0.05,
        }
    )
    work = ScheduledMixtureWorkSource(
        [_make_dataset(name, 20_000) for name in ("a", "b", "c")],
        schedule,
        chunk_size=chunk_size,
        seed=0,
        exhausted_policy="repeat",
    )
    lane = work.clone_for_lane(0, canonical_replicas=1)
    target = dict.fromkeys("abc", 0.0)
    drawn = dict.fromkeys("abc", 0)
    for chunk_round in range(500):
        for name, weight in schedule.weights_at(chunk_round).items():
            target[name] += weight * chunk_size
        for name, ids in lane.next_chunk().components.items():
            drawn[name] += len(ids)
        assert all(abs(drawn[n] - target[n]) <= 1.0 for n in "abc"), chunk_round


def _pause_c(c_samples: int, resume_round: int | None) -> ScheduledMixtureWorkSource:
    # Binary fractions keep the rounding exact: round 0 owes c half a sample.
    c_weights = [(0, 0.5), (1, 0.0)]
    if resume_round is not None:
        c_weights.append((resume_round, 0.5))
    return ScheduledMixtureWorkSource(
        [
            _make_dataset("a", 100),
            _make_dataset("b", 100),
            _make_dataset("c", c_samples),
        ],
        MixtureSchedule(
            {
                "a": PiecewiseConstantSchedule([(0, 0.25), (1, 0.5)]),
                "b": PiecewiseConstantSchedule([(0, 0.25), (1, 0.5)]),
                "c": PiecewiseConstantSchedule(c_weights),
            }
        ),
        chunk_size=3,
        seed=0,
        shuffle_shards=False,
        exhausted_policy="stop",
    )


def _counts(chunk: WorkChunk | None) -> dict[str, int]:
    assert chunk is not None
    return {name: len(ids) for name, ids in chunk.components.items()}


def test_zero_weights_drop_out_without_renormalizing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Python before 3.12 sums floats left to right: 1/6 + 4/6 + 1/6 rounds to
    # 0.9999999999999999, so renormalizing would shift every weight.
    monkeypatch.setattr(
        static_mixture,
        "sum",
        lambda values: functools.reduce(operator.add, values, 0.0),
        raising=False,
    )
    schedule = MixtureSchedule(
        {
            "a": 1.0,
            "b": 4.0,
            "c": 1.0,
            "d": PiecewiseConstantSchedule([(0, 0.0), (5, 1.0)]),
        }
    )
    work = ScheduledMixtureWorkSource(
        [_make_dataset(name, 50) for name in "abcd"],
        schedule,
        chunk_size=1,
        seed=0,
        exhausted_policy="repeat",
    )
    lane = work.clone_for_lane(0, canonical_replicas=1)
    lane.next_chunk()
    active = lane._strategy._active_weights(lane._cursors)
    expected = {name: w for name, w in schedule.weights_at(0).items() if w > 0.0}
    assert dict(active) == expected


def test_zero_weight_component_takes_no_draws_until_reactivated() -> None:
    lane = _pause_c(100, resume_round=3).clone_for_lane(0, canonical_replicas=1)
    counts = [_counts(lane.next_chunk()) for _ in range(5)]
    assert counts[0] == {"a": 1, "b": 1, "c": 1}
    assert all("c" not in c and sum(c.values()) == 3 for c in counts[1:3])
    assert all(c.get("c", 0) >= 1 for c in counts[3:])


def test_exhausted_zero_weight_component_does_not_stop_the_source() -> None:
    lane = _pause_c(1, resume_round=None).clone_for_lane(0, canonical_replicas=1)
    assert _counts(lane.next_chunk())["c"] == 1
    for _ in range(10):
        assert "c" not in _counts(lane.next_chunk())


def test_replay_across_zero_weight_transitions() -> None:
    lane = _pause_c(100, resume_round=3).clone_for_lane(0, canonical_replicas=1)
    states, chunks = [], []
    for _ in range(6):
        states.append(copy.deepcopy(lane.state_dict()))
        chunks.append(lane.next_chunk())
    for start, state in enumerate(states):
        resumed = _pause_c(100, resume_round=3).clone_for_lane(0, canonical_replicas=1)
        resumed.load_state_dict(state)
        for expected in chunks[start:]:
            assert resumed.next_chunk().components == expected.components


def test_schedule_to_dict_round_trip() -> None:
    original = MixtureSchedule(
        {
            "alpha": PiecewiseLinearSchedule([(0, 1.0), (50, 0.0)]),
            "beta": PiecewiseConstantSchedule([(0, 0.1), (25, 1.0)]),
            "gamma": ConstantSchedule(0.25),
        }
    )
    blob = original.to_dict()
    assert json.loads(json.dumps(blob)) == blob
    assert {name: s["type"] for name, s in blob["schedules"].items()} == {
        "alpha": "PiecewiseLinearSchedule",
        "beta": "PiecewiseConstantSchedule",
        "gamma": "ConstantSchedule",
    }

    restored = MixtureSchedule.from_dict(blob)
    for r in (0, 10, 25, 49, 50, 500):
        assert restored.weights_at(r) == original.weights_at(r)


def test_piecewise_constant_schedule_holds_until_each_breakpoint() -> None:
    schedule = PiecewiseConstantSchedule([(0, 0.8), (250, 0.2), (500, 0.6)])

    assert schedule.value(0) == pytest.approx(0.8)
    assert schedule.value(249) == pytest.approx(0.8)
    assert schedule.value(250) == pytest.approx(0.2)
    assert schedule.value(499) == pytest.approx(0.2)
    assert schedule.value(500) == pytest.approx(0.6)
    assert schedule.value(5_000) == pytest.approx(0.6)
    assert schedule.max_weight() == pytest.approx(0.8)


@pytest.mark.parametrize("cls", [PiecewiseConstantSchedule, PiecewiseLinearSchedule])
@pytest.mark.parametrize(
    "breakpoints,error",
    [
        ([], ValueError),
        ([(0, 0.8), (0, 0.2)], ValueError),
        ([(1, 0.8), (0, 0.2)], ValueError),
        ([(-1, 0.8)], ValueError),
        ([(0.5, 0.8)], TypeError),
        ([(0, "0.8")], TypeError),
        ([(0, -0.1)], ValueError),
        ([(0, math.inf)], ValueError),
    ],
)
def test_breakpoint_schedules_reject_invalid_breakpoints(
    cls: type, breakpoints: list[tuple[Any, Any]], error: type[Exception]
) -> None:
    with pytest.raises(error):
        cls(breakpoints)


@pytest.mark.parametrize(
    "payload,error,match",
    [
        ({"type": "ConstantSchedule", "weight": 1.0, "junk": 2}, ValueError, "unknown"),
        ({"type": "PiecewiseLinearSchedule", "weight": 1.0}, ValueError, "expected a"),
        ({"type": "ConstantSchedule"}, ValueError, "missing"),
        (["ConstantSchedule"], TypeError, "mapping"),
    ],
)
def test_schedule_from_dict_is_strict(
    payload: Any, error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        ConstantSchedule.from_dict(payload)


def test_mixture_schedule_from_dict_is_strict() -> None:
    payload = MixtureSchedule({"alpha": 1.0}).to_dict()
    with pytest.raises(ValueError, match="unknown"):
        MixtureSchedule.from_dict({**payload, "extra": True})
    for version in (True, 1.0, "1", 2):
        with pytest.raises(ValueError, match="schema version"):
            MixtureSchedule.from_dict({**payload, "version": version})
    with pytest.raises(ValueError, match="Unknown schedule type"):
        MixtureSchedule.from_dict(
            {**payload, "schedules": {"alpha": {"type": "LinearSchedule"}}}
        )


def _scheduled_lane_state(schedule: MixtureSchedule) -> dict[str, Any]:
    work = _two_dataset_work(100, chunk_size=10, schedule=schedule)
    lane = work.clone_for_lane(0, canonical_replicas=1)
    for _ in range(3):
        lane.next_chunk()
    return lane.state_dict()


def _restore_into(schedule: MixtureSchedule | None, state: dict[str, Any]) -> None:
    work = _two_dataset_work(100, chunk_size=10, schedule=schedule)
    work.clone_for_lane(0, canonical_replicas=1).load_state_dict(state)


def test_checkpoint_records_the_schedule_config() -> None:
    state = _scheduled_lane_state(_crossfade(10))
    assert state["schedule"] == _crossfade(10).to_dict()

    _restore_into(_crossfade(10), state)
    with pytest.raises(RuntimeError, match="written by a ScheduledMixtureWorkSource"):
        _restore_into(None, state)
    # The error names the breakpoint that differs.
    with pytest.raises(
        RuntimeError, match=r"schedule\['schedules'\]\['alpha'\]\['breakpoints'\]"
    ):
        _restore_into(_crossfade(20), state)


@pytest.mark.parametrize("pre_v7", [False, True])
def test_static_checkpoint_rejects_a_scheduled_source(pre_v7: bool) -> None:
    lane = _two_dataset_work(100, chunk_size=10).clone_for_lane(0, canonical_replicas=1)
    lane.next_chunk()
    state = lane.state_dict()
    assert state["schedule"] is None
    if pre_v7:
        del state["schedule"]
        del state["schedule_state"]
        del state["_legacy_retirement_rounding"]
        state["version"] = 6
    _restore_into(None, state)
    with pytest.raises(RuntimeError, match="written by a StaticMixtureWorkSource"):
        _restore_into(_crossfade(10), state)


@pytest.mark.parametrize("field", ["schedule_state", "_legacy_retirement_rounding"])
def test_v7_checkpoint_requires_its_fields_even_for_a_static_source(field: str) -> None:
    lane = _two_dataset_work(100, chunk_size=10).clone_for_lane(0, canonical_replicas=1)
    state = lane.state_dict()
    del state[field]
    with pytest.raises(ValueError, match=f"{field}: missing"):
        lane.load_state_dict(state)


def test_static_source_points_schedules_to_the_scheduled_source() -> None:
    with pytest.raises(TypeError, match="use ScheduledMixtureWorkSource"):
        StaticMixtureWorkSource(
            [_make_dataset("alpha", 10), _make_dataset("beta", 10)],
            cast(Any, _crossfade(4)),
        )


# Both units share one input model: these run against each class.
_CURRICULA = [
    pytest.param(lambda **kw: MixtureSchedule(**kw), id="rounds"),
    pytest.param(lambda **kw: StepMixturePlan(**kw, total_steps=100), id="steps"),
]


@pytest.mark.parametrize("build", _CURRICULA)
def test_phases_and_schedules_request_the_same_held_mixture(build: Any) -> None:
    phases = build(phases=[(0, {"a": 8, "b": 2}), (10, {"a": 1, "b": 3})])
    schedules = build(
        schedules={
            "a": PiecewiseConstantSchedule([(0, 8), (10, 1)]),
            "b": PiecewiseConstantSchedule([(0, 2), (10, 3)]),
        }
    )
    for curriculum in (phases, schedules):
        values = curriculum._curriculum
        assert values.normalized_at(9) == pytest.approx((0.8, 0.2))
        assert values.normalized_at(10) == pytest.approx((0.25, 0.75))


@pytest.mark.parametrize("build", _CURRICULA)
def test_curricula_accept_shorthands_and_late_first_breakpoints(build: Any) -> None:
    curriculum = build(
        schedules={
            "a": 1.0,
            "b": ConstantSchedule(1.0),
            "c": PiecewiseLinearSchedule([(10, 2.0), (20, 0.0)]),
        }
    )._curriculum
    # The first weight holds before the first breakpoint.
    assert curriculum.normalized_at(0) == pytest.approx((0.25, 0.25, 0.5))
    assert curriculum.normalized_at(15) == pytest.approx((1 / 3, 1 / 3, 1 / 3))
    late = build(phases=[(5, {"a": 1.0, "b": 3.0}), (8, {"a": 1.0, "b": 1.0})])
    assert late._curriculum.normalized_at(0) == pytest.approx((0.25, 0.75))


@pytest.mark.parametrize("build", _CURRICULA)
@pytest.mark.parametrize(
    "kwargs,error,message",
    [
        ({}, ValueError, "exactly one"),
        ({"phases": [(0, {"a": 1})], "schedules": {"a": 1}}, ValueError, "exactly one"),
        ({"phases": []}, ValueError, "at least one phase"),
        ({"phases": {"a": 1}}, TypeError, "must be a sequence"),
        ({"phases": [(0, {"a": 1}, "x")]}, TypeError, "pairs"),
        ({"phases": [(0.5, {"a": 1})]}, TypeError, "must be integers"),
        ({"phases": [(0, {"a": 1}), (0, {"a": 1})]}, ValueError, "strictly increasing"),
        ({"phases": [(0, {"a": 1}), (5, {"b": 1})]}, ValueError, "component mismatch"),
        ({"phases": [(0, {"a": True})]}, TypeError, "must be a number"),
        ({"phases": [(0, {"a": -1.0})]}, ValueError, "non-negative"),
        ({"phases": [(0, {"a": math.inf})]}, ValueError, "finite"),
        ({"phases": [(0, {"a": 0.0, "b": 0.0})]}, ValueError, "more than zero"),
        ({"schedules": {"a": _Eased([(0, 0.0), (4, 1.0)])}}, TypeError, "_Eased"),
        (
            {
                "schedules": {
                    "a": PiecewiseLinearSchedule([(0, 1), (2, 0), (3, 1)]),
                    "b": PiecewiseConstantSchedule([(0, 0)]),
                }
            },
            ValueError,
            "position 2 must have a positive",
        ),
    ],
)
def test_curricula_reject_invalid_inputs(
    build: Any, kwargs: dict[str, Any], error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        build(**kwargs)


def test_token_positions_round_sums_of_estimates() -> None:
    schedule = MixtureSchedule(
        phases=[(0.0, {"a": 1, "b": 0}), (np.float64(1499.6), {"a": 0, "b": 1})],
        unit="token",
    )
    assert schedule.weights_at(1499) == {"a": 1.0, "b": 0.0}
    assert schedule.weights_at(1500) == {"a": 0.0, "b": 1.0}
    for bad, error in ((math.nan, ValueError), (-2.0, ValueError), (True, TypeError)):
        with pytest.raises(error):
            MixtureSchedule(phases=[(0, {"a": 1}), (bad, {"a": 1})], unit="token")


@pytest.mark.parametrize("build", _CURRICULA)
def test_phase_mixtures_reuse_mixture_spec(build: Any) -> None:
    spec = build(phases=[(0, MixtureSpec({"a": 8, "b": 2}))])
    plain = build(phases=[(0, {"a": 8, "b": 2})])
    assert spec == plain
    assert spec._curriculum.normalized_at(0) == pytest.approx((0.8, 0.2))


@pytest.mark.parametrize("build", _CURRICULA)
def test_curricula_do_not_follow_later_edits_to_their_inputs(build: Any) -> None:
    mixture = {"a": 0.25, "b": 0.75}
    schedules: dict[str, Any] = {"a": 0.25, "b": 0.75}
    by_phase = build(phases=[(0, mixture)])
    by_schedule = build(schedules=schedules)
    mixture["a"] = 0.75
    schedules["a"] = 5.0
    for curriculum in (by_phase, by_schedule):
        assert curriculum._curriculum.normalized_at(0) == (0.25, 0.75)
        restored = type(curriculum).from_dict(curriculum.to_dict())
        assert restored == curriculum


@pytest.mark.parametrize("form", ["phases", "schedules"])
@pytest.mark.parametrize("build", _CURRICULA)
def test_curricula_round_trip_both_forms_at_version_1(build: Any, form: str) -> None:
    if form == "phases":
        curriculum = build(phases=[(0, {"a": 0.3, "b": 0.7}), (8, {"a": 6, "b": 4})])
    else:
        curriculum = build(
            schedules={"a": PiecewiseLinearSchedule([(0, 0.2), (40, 0.6)]), "b": 0.5}
        )
    payload = curriculum.to_dict()
    assert json.loads(json.dumps(payload)) == payload
    assert payload["version"] == 1
    assert form in payload
    assert type(curriculum).from_dict(payload) == curriculum


@pytest.mark.parametrize("cls", [MixtureSchedule, StepMixturePlan])
def test_curriculum_from_dict_is_strict(cls: Any) -> None:
    if cls is MixtureSchedule:
        payload = MixtureSchedule(phases=[(0, {"a": 1.0})]).to_dict()
    else:
        payload = _two_phase_plan(8_000).to_dict()
    for version in (True, 1.0, "1", 2):
        with pytest.raises(ValueError, match="schema version"):
            cls.from_dict({**payload, "version": version})
    with pytest.raises(ValueError, match="unknown"):
        cls.from_dict({**payload, "extra": True})
    with pytest.raises(ValueError, match="exactly one of"):
        cls.from_dict({**payload, "schedules": {"a": {"type": "ConstantSchedule"}}})


def test_mixture_schedule_serializes_its_unit_and_schedules() -> None:
    schedule = MixtureSchedule({"a": PiecewiseConstantSchedule([(0, 1.0)]), "b": 1.0})
    assert schedule.to_dict() == {
        "type": "MixtureSchedule",
        "version": 1,
        "unit": "chunk_round",
        "schedules": {
            "a": {"type": "PiecewiseConstantSchedule", "breakpoints": [[0, 1.0]]},
            "b": {"type": "ConstantSchedule", "weight": 1.0},
        },
    }


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"phases": [(0, {"a": 1.0})], "total_steps": 0}, "positive integer"),
        (
            {"phases": [(0, {"a": 1.0}), (10, {"a": 1.0})], "total_steps": 10},
            "outside total_steps",
        ),
        (
            {
                "schedules": {"a": PiecewiseLinearSchedule([(0, 1), (9, 2)])},
                "total_steps": 8,
            },
            "outside total_steps",
        ),
        (
            {
                "phases": [(0, {"a": 1.0})],
                "total_steps": 8,
                "on_misaligned_breakpoint": "exact",
            },
            "on_misaligned_breakpoint must be one of",
        ),
    ],
)
def test_invalid_step_plan_is_rejected(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        StepMixturePlan(**kwargs)


def test_linear_step_schedule_may_end_at_total_steps() -> None:
    StepMixturePlan(
        schedules={"a": PiecewiseLinearSchedule([(0, 1), (8, 2)]), "b": 1.0},
        total_steps=8,
    )


def test_step_mixture_plan_repeat_guard_accepts_dataset_at_scheduled_bound() -> None:
    # alpha peaks at 0.8 of a 10-sample chunk; a varying weight can draw one more.
    work = ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 9), _make_dataset("beta", 9)],
        StepMixturePlan(
            phases=[
                (0, {"alpha": 0.8, "beta": 0.2}),
                (1, {"alpha": 0.2, "beta": 0.8}),
            ],
            total_steps=2,
        ),
        chunk_size=10,
        seed=0,
        shuffle_shards=False,
        exhausted_policy="repeat",
    )

    _prepare_like_the_engine(
        work,
        canonical_replicas=1,
        output_batch_size=10,
        preserves_cursor_order=True,
        global_batch_size=10,
    )


def test_step_mixture_plan_rejects_reordering_pipeline() -> None:
    work = ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 100), _make_dataset("beta", 100)],
        _two_phase_plan(8_000, on_misaligned_breakpoint="warn"),
        chunk_size=128,
        seed=0,
        shuffle_shards=False,
    )

    with pytest.raises(ValueError, match="cursor-order-preserving pipeline"):
        work._validate_execution(
            deterministic=True,
            records_changed_by=(),
            records_undeclared_by=(),
            output_batch_size=4,
            preserves_cursor_order=False,
            global_batch_size=32,
        )


def test_step_plan_switches_every_lane_at_the_same_step() -> None:
    plan = StepMixturePlan.from_dict(
        {
            "type": "StepMixturePlan",
            "version": 1,
            "total_steps": 4,
            "on_misaligned_breakpoint": "split",
            "phases": [[0, {"a": 1.0, "b": 0.0}], [2, {"a": 0.0, "b": 1.0}]],
        }
    )
    work = ScheduledMixtureWorkSource(
        [_make_dataset("a", 128), _make_dataset("b", 128)],
        plan,
        chunk_size=4,
        seed=0,
        shuffle_shards=True,
        shuffle_within_shard=True,
        exhausted_policy="stop",
    )
    _prepare_like_the_engine(
        work,
        canonical_replicas=8,
        output_batch_size=4,
        preserves_cursor_order=True,
        global_batch_size=32,
    )
    for lane_id in range(8):
        lane = work.clone_for_lane(lane_id, 8)
        assert [lane.next_chunk().components.keys() for _ in range(4)] == [
            {"a"},
            {"a"},
            {"b"},
            {"b"},
        ]


def test_repeat_guard_sizes_a_dataset_by_the_rounds_it_is_active_in() -> None:
    # a is active only in round 0, which the switch at step 3 cuts to 6
    # records per lane, so six records are enough.
    work = ScheduledMixtureWorkSource(
        [_make_dataset("a", 6), _make_dataset("b", 64)],
        StepMixturePlan(
            phases=[(0, {"a": 1.0, "b": 0.0}), (3, {"a": 0.0, "b": 1.0})],
            total_steps=20,
        ),
        chunk_size=16,
        seed=0,
        exhausted_policy="repeat",
    )
    _prepare_like_the_engine(
        work,
        canonical_replicas=4,
        output_batch_size=2,
        preserves_cursor_order=True,
        global_batch_size=8,
    )
    lane = work.clone_for_lane(0, 4)
    chunk = lane.next_chunk()
    assert chunk is not None
    assert {n: len(ids) for n, ids in chunk.components.items()} == {"a": 6}


def test_concurrent_bindings_publish_one_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = _plan_work()
    plan = work._curriculum
    assert isinstance(plan, StepMixturePlan)
    both_inside = threading.Barrier(2, timeout=0.5)
    compile_plan = StepMixturePlan._compile

    def slow_compile(self: StepMixturePlan, **layout: int) -> Any:
        try:
            # Unserialized, both bindings get here before either publishes.
            both_inside.wait()
        except threading.BrokenBarrierError:
            pass
        return compile_plan(self, **layout)

    monkeypatch.setattr(StepMixturePlan, "_compile", slow_compile)
    outcomes: dict[int, str] = {}

    def bind(global_batch_size: int) -> None:
        try:
            work._bind_execution_layout(
                canonical_replicas=1,
                canonical_replicas_set=True,
                global_batch_size=global_batch_size,
            )
            outcomes[global_batch_size] = "bound"
        except RuntimeError:
            outcomes[global_batch_size] = "rejected"

    threads = [threading.Thread(target=bind, args=(size,)) for size in (8, 16)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(outcomes.values()) == ["bound", "rejected"]
    (bound,) = (size for size, outcome in outcomes.items() if outcome == "bound")
    assert work._compiled_for is not None
    assert work._compiled_for["samples_per_step"] == bound


def test_split_round_gives_every_lane_a_shorter_chunk() -> None:
    # 8 steps of 8 records per round; the switch at step 11 ends round 1 after
    # 3 steps, 6 records per lane.
    plan = StepMixturePlan(
        phases=[(0, {"a": 1.0, "b": 0.0}), (11, {"a": 0.0, "b": 1.0})],
        total_steps=24,
    )
    work = ScheduledMixtureWorkSource(
        [_make_dataset("a", 64), _make_dataset("b", 64)],
        plan,
        chunk_size=16,
        seed=0,
        exhausted_policy="repeat",
    )
    _prepare_like_the_engine(
        work,
        canonical_replicas=4,
        output_batch_size=2,
        preserves_cursor_order=True,
        global_batch_size=8,
    )
    for lane_id in range(4):
        lane = work.clone_for_lane(lane_id, 4)
        chunks = [lane.next_chunk() for _ in range(3)]
        assert [
            {name: len(ids) for name, ids in chunk.components.items()}
            for chunk in chunks
        ] == [{"a": 16}, {"a": 6}, {"b": 16}]
    # Restored just before the short round, a lane applies its size.
    lane = work.clone_for_lane(1, 4)
    lane.next_chunk()
    restored = work.clone_for_lane(1, 4)
    restored.load_state_dict(lane.state_dict())
    chunk = restored.next_chunk()
    assert chunk is not None
    assert {n: len(ids) for n, ids in chunk.components.items()} == {"a": 6}


def test_step_plan_zero_weight_dataset_takes_no_records() -> None:
    # c has one record; drawing it again after its weight reaches 0 would
    # stop the whole source.
    plan = StepMixturePlan(
        phases=[
            (0, {"a": 0.25, "b": 0.25, "c": 0.5}),
            (1, {"a": 0.5, "b": 0.5, "c": 0.0}),
        ],
        total_steps=4,
    )
    work = ScheduledMixtureWorkSource(
        [_make_dataset("a", 100), _make_dataset("b", 100), _make_dataset("c", 1)],
        plan,
        chunk_size=3,
        seed=0,
        shuffle_shards=False,
        exhausted_policy="stop",
    )
    _prepare_like_the_engine(
        work,
        canonical_replicas=1,
        output_batch_size=1,
        preserves_cursor_order=True,
        global_batch_size=3,
    )
    lane = work.clone_for_lane(0, canonical_replicas=1)
    assert _counts(lane.next_chunk()) == {"a": 1, "b": 1, "c": 1}
    for _ in range(3):
        counts = _counts(lane.next_chunk())
        assert "c" not in counts and sum(counts.values()) == 3


def _two_phase_plan(boundary_step: int, **kwargs: Any) -> StepMixturePlan:
    return StepMixturePlan(
        phases=[
            (0, {"alpha": 0.8, "beta": 0.2}),
            (boundary_step, {"alpha": 0.2, "beta": 0.8}),
        ],
        total_steps=80_000,
        **kwargs,
    )


def _public(layout: dict[str, int]) -> dict[str, int]:
    public = dict(layout)
    public["global_batch_size"] = public.pop("samples_per_step")
    return public


_DOCS_LAYOUT = {"samples_per_step": 512, "chunk_size": 16384, "canonical_replicas": 8}


def test_split_ends_the_round_at_a_misaligned_breakpoint() -> None:
    # 256 steps per round, 64 records per lane per step.
    plan = StepMixturePlan(
        phases=[
            (0, {"a": 1.0, "b": 0.0}),
            (1000, {"a": 0.0, "b": 1.0}),
            (8192, {"a": 1.0, "b": 1.0}),
        ],
        total_steps=80_000,
    )
    assert plan.on_misaligned_breakpoint == "split"
    compiled = plan._compile(**_DOCS_LAYOUT)
    # Steps 768-999 end round 3; 1000-1255 start round 4 on a full chunk.
    assert compiled._chunk_size_at(2) == 16384
    assert compiled._chunk_size_at(3) == (1000 - 768) * 64
    assert compiled._chunk_size_at(4) == 16384
    assert compiled.weights_at(3) == {"a": 1.0, "b": 0.0}
    assert compiled.weights_at(4) == {"a": 0.0, "b": 1.0}
    # 8192 - 1000 = 28 rounds and 24 steps: round 32 holds steps 8168-8191.
    assert compiled._chunk_size_at(32) == 24 * 64
    assert compiled.weights_at(32) == {"a": 0.0, "b": 1.0}
    assert compiled.weights_at(33) == {"a": 0.5, "b": 0.5}
    assert compiled._chunk_size_at(33) == 16384
    assert compiled._varies
    assert plan.describe(**_public(_DOCS_LAYOUT)).splitlines()[1:] == [
        "  step 1000: splits chunk round 3, which ends early with 14848 records "
        "per lane; round 4 starts here",
        "  step 8192: splits chunk round 32, which ends early with 1536 records "
        "per lane; round 33 starts here",
    ]


def test_split_leaves_aligned_plans_unchanged() -> None:
    split = _two_phase_plan(8_192)._compile(**_DOCS_LAYOUT)
    warn = _two_phase_plan(8_192, on_misaligned_breakpoint="warn")._compile(
        **_DOCS_LAYOUT
    )
    assert not split.layout.has_short_rounds
    assert split.mixtures.change_rounds() == warn.mixtures.change_rounds() == [0, 32]
    assert split.mixtures._rows.tolist() == warn.mixtures._rows.tolist()


def test_split_requires_lanes_to_share_each_cut_evenly() -> None:
    with pytest.raises(ValueError, match="split evenly over 4 lanes"):
        _two_phase_plan(3)._compile(
            samples_per_step=3, chunk_size=8, canonical_replicas=4
        )


def test_describe_reports_resolution_and_blended_boundaries() -> None:
    layout = {"samples_per_step": 32, "chunk_size": 128, "canonical_replicas": 8}
    plan = _two_phase_plan(8_000, on_misaligned_breakpoint="warn")
    assert plan.describe(**_public(layout)).splitlines() == [
        "One chunk round is chunk_size=128 x canonical_replicas=8 = 1024 records "
        "= 32 optimizer steps of 32 records; the mixture changes once per round.",
        "  step 8000: aligned (starts chunk round 250)",
    ]
    blended = _two_phase_plan(1_000, on_misaligned_breakpoint="warn")
    (boundary,) = blended._blended_boundaries(**layout)
    assert (boundary.first_step, boundary.last_step) == (992, 1023)
    assert boundary.aligned_steps == (992, 1024)


def test_describe_reports_fractional_steps_per_round() -> None:
    layout = {"samples_per_step": 3, "chunk_size": 2, "canonical_replicas": 2}
    plan = _two_phase_plan(7, on_misaligned_breakpoint="warn")
    assert plan.describe(**_public(layout)).splitlines() == [
        "One chunk round is chunk_size=2 x canonical_replicas=2 = 4 records "
        "= 1.33333 optimizer steps of 3 records; the mixture changes once per round.",
        "  step 7: averaged over steps 6-7; the nearest aligned steps are 4 and 8",
    ]


def test_describe_says_error_rejects_a_misaligned_breakpoint() -> None:
    layout = {"samples_per_step": 3, "chunk_size": 2, "canonical_replicas": 2}
    plan = _two_phase_plan(7, on_misaligned_breakpoint="error")
    line = "  step 7: rejected: it falls inside the round of steps 6-7; the nearest aligned steps are 4 and 8"
    assert plan.describe(**_public(layout)).splitlines()[1] == line
    with pytest.raises(ValueError) as raised:
        plan._compile(**layout)
    assert line in str(raised.value)


def test_hint_lets_an_interpolation_end_at_total_steps() -> None:
    # The constructor accepts a ramp ending at total_steps, so step 32 is a
    # valid aligned endpoint for one ending at step 30.
    plan = StepMixturePlan(
        schedules={"a": PiecewiseLinearSchedule([(0, 1.0), (30, 0.0)]), "b": 1.0},
        total_steps=32,
        on_misaligned_breakpoint="error",
    )
    layout = {"samples_per_step": 1, "chunk_size": 32, "canonical_replicas": 1}
    (boundary,) = plan._blended_boundaries(**layout)
    assert boundary.aligned_steps == (32,)
    # A phase cannot start at total_steps, and step 0 is its previous phase.
    phase = StepMixturePlan(
        phases=[(0, {"a": 1.0, "b": 0.0}), (30, {"a": 0.0, "b": 1.0})],
        total_steps=32,
        on_misaligned_breakpoint="error",
    )
    (boundary,) = phase._blended_boundaries(**layout)
    assert boundary.aligned_steps == ()
    # Only a schedule's last breakpoint may move to total_steps: moving step 30
    # onto this ramp's breakpoint at 32 would merge the two.
    ramp = StepMixturePlan(
        schedules={
            "a": PiecewiseLinearSchedule([(0, 1.0), (30, 2.0), (32, 1.0)]),
            "b": 1.0,
        },
        total_steps=32,
        on_misaligned_breakpoint="error",
    )
    (boundary,) = ramp._blended_boundaries(**layout)
    assert boundary.aligned_steps == ()


def test_a_switch_to_a_tiny_positive_share_stays_positive() -> None:
    plan = StepMixturePlan(
        phases=[(0, {"a": 0.0, "b": 1.0}), (8, {"a": 1e-16, "b": 1.0})],
        total_steps=16,
    )
    compiled = plan._compile(samples_per_step=1, chunk_size=4, canonical_replicas=1)
    numerator, denominator = (1e-16).as_integer_ratio()
    share = numerator / (denominator + numerator)
    assert [compiled.weights_at(r)["a"] for r in range(4)] == [0.0, 0.0, share, share]


def test_describe_explains_ramp_averaging_even_when_aligned() -> None:
    plan = StepMixturePlan(
        schedules={"a": PiecewiseLinearSchedule([(0, 1.0), (64, 0.0)]), "b": 1.0},
        total_steps=64,
    )
    layout = {"global_batch_size": 32, "chunk_size": 128, "canonical_replicas": 8}
    lines = plan.describe(**layout).splitlines()
    assert lines[1] == "  step 64: aligned (starts chunk round 2)"
    assert "averaged over each round" in lines[-1]


def test_aligned_step_hints_stay_between_the_components_own_breakpoints() -> None:
    plan = StepMixturePlan(
        phases=[
            (0, {"a": 1.0, "b": 0.0}),
            (3, {"a": 0.0, "b": 1.0}),
            (5, {"a": 1.0, "b": 0.0}),
        ],
        total_steps=6,
        on_misaligned_breakpoint="warn",
    )
    layout = {"samples_per_step": 1, "chunk_size": 4, "canonical_replicas": 1}
    assert [b.aligned_steps for b in plan._blended_boundaries(**layout)] == [(4,), (4,)]
    crowded = StepMixturePlan(
        phases=[
            (0, {"a": 1.0, "b": 0.0}),
            (1, {"a": 0.0, "b": 1.0}),
            (2, {"a": 1.0, "b": 0.0}),
        ],
        total_steps=3,
        on_misaligned_breakpoint="warn",
    )
    blended = crowded._blended_boundaries(**layout)
    assert [b.aligned_steps for b in blended] == [(), ()]
    assert "no nearby step is aligned" in blended[0].describe(rejected=False)
    # Different components may switch together: A's hint may land on B's step.
    separate = StepMixturePlan(
        schedules={
            "a": PiecewiseConstantSchedule([(0, 1.0), (1020, 0.0)]),
            "b": PiecewiseConstantSchedule([(0, 0.5), (1024, 1.0)]),
        },
        total_steps=2048,
        on_misaligned_breakpoint="warn",
    )
    layout = {"samples_per_step": 1, "chunk_size": 32, "canonical_replicas": 1}
    (boundary,) = separate._blended_boundaries(**layout)
    assert boundary.aligned_steps == (992, 1024)


def test_error_policy_rejects_blended_breakpoints() -> None:
    layout = {"samples_per_step": 32, "chunk_size": 128, "canonical_replicas": 8}
    _two_phase_plan(8_000, on_misaligned_breakpoint="error")._compile(**layout)
    with pytest.raises(ValueError, match="nearest aligned steps are 992 and 1024"):
        _two_phase_plan(1_000, on_misaligned_breakpoint="error")._compile(**layout)


def test_step_plan_always_serializes_its_policy() -> None:
    assert _two_phase_plan(1_000).to_dict()["on_misaligned_breakpoint"] == "split"
    plan = _two_phase_plan(1_000, on_misaligned_breakpoint="warn")
    assert StepMixturePlan.from_dict(plan.to_dict()).on_misaligned_breakpoint == "warn"


def _warning_for(plan: StepMixturePlan, caplog: pytest.LogCaptureFixture) -> str:
    work = ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 100), _make_dataset("beta", 100)],
        plan,
        chunk_size=4,
        seed=0,
        exhausted_policy="repeat",
    )
    with caplog.at_level("WARNING", logger="zephon.work.static_mixture"):
        _prepare_like_the_engine(
            work,
            canonical_replicas=2,
            output_batch_size=2,
            preserves_cursor_order=True,
            global_batch_size=4,
        )
    return caplog.text


def test_blended_boundaries_warn(caplog: pytest.LogCaptureFixture) -> None:
    text = _warning_for(_two_phase_plan(3, on_misaligned_breakpoint="warn"), caplog)
    assert "averaged over steps 2-3" in text


def test_blended_boundary_warning_is_truncated(
    caplog: pytest.LogCaptureFixture,
) -> None:
    alternating = StepMixturePlan(
        phases=[
            (step, {"alpha": 0.2 + 0.6 * (step % 2), "beta": 0.8 - 0.6 * (step % 2)})
            for step in range(24)
        ],
        total_steps=24,
        on_misaligned_breakpoint="warn",
    )
    text = _warning_for(alternating, caplog)
    assert text.count("averaged over steps") == 10
    assert "... and 2 more" in text


def _prepare_like_the_engine(
    work: ScheduledMixtureWorkSource,
    *,
    canonical_replicas: int,
    output_batch_size: int | None,
    preserves_cursor_order: bool,
    global_batch_size: int | None,
) -> None:
    work._validate_execution(
        deterministic=True,
        records_changed_by=(),
        records_undeclared_by=(),
        output_batch_size=output_batch_size,
        preserves_cursor_order=preserves_cursor_order,
        global_batch_size=global_batch_size,
    )
    work._bind_execution_layout(
        canonical_replicas=canonical_replicas,
        canonical_replicas_set=True,
        global_batch_size=global_batch_size,
    )


def _plan_work(**kwargs: Any) -> ScheduledMixtureWorkSource:
    return ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 100), _make_dataset("beta", 100)],
        _two_phase_plan(8),
        chunk_size=4,
        seed=0,
        exhausted_policy="repeat",
        **kwargs,
    )


def test_compiled_step_plan_rejects_a_different_layout() -> None:
    work = _plan_work()
    work._bind_execution_layout(
        canonical_replicas_set=True, canonical_replicas=2, global_batch_size=8
    )
    work._bind_execution_layout(
        canonical_replicas_set=True, canonical_replicas=2, global_batch_size=8
    )
    with pytest.raises(RuntimeError, match="already compiled"):
        work._bind_execution_layout(
            canonical_replicas_set=True, canonical_replicas=4, global_batch_size=8
        )
    with pytest.raises(RuntimeError, match="already compiled"):
        work._bind_execution_layout(
            canonical_replicas_set=True, canonical_replicas=2, global_batch_size=16
        )


def test_equal_checkpoint_configs_compile_to_identical_tables() -> None:
    # Ramps whose normalized sums round differently by mapping order.
    weights = [("c", 0.6, 1.1), ("b", 0.3, 0.7), ("a", 0.1, 0.9)]

    def plan(order: list[tuple[str, float, float]]) -> StepMixturePlan:
        return StepMixturePlan(
            schedules={
                name: PiecewiseLinearSchedule([(0, w), (200, w), (207, end)])
                for name, w, end in order
            },
            total_steps=208,
            on_misaligned_breakpoint="warn",
        )

    layout = {"samples_per_step": 1, "chunk_size": 5, "canonical_replicas": 1}
    forward, reverse = plan(weights), plan(weights[::-1])
    # A restore compares configs as dicts, so mapping order does not count.
    assert forward._checkpoint_config(**layout) == reverse._checkpoint_config(**layout)
    first, second = forward._compile(**layout), reverse._compile(**layout)
    assert first.mixtures.change_rounds() == second.mixtures.change_rounds()
    assert first.mixtures._rows.tolist() == second.mixtures._rows.tolist()


def test_step_plan_requires_global_batch_size() -> None:
    with pytest.raises(ValueError, match=r"Pipeline.options\(global_batch_size"):
        _plan_work()._validate_execution(
            deterministic=True,
            records_changed_by=(),
            records_undeclared_by=(),
            output_batch_size=2,
            preserves_cursor_order=True,
            global_batch_size=None,
        )


# Step plans: compiled round weights against a logical-sample reference.


def _compile(plan: StepMixturePlan) -> CompiledStepPlan:
    return plan._compile(samples_per_step=32, chunk_size=128, canonical_replicas=8)


# Readable examples; the sample-oracle tests cover the rest.
@pytest.mark.parametrize(
    "schedule_type,points,expected",
    [
        # A switch at step 8 lands a quarter into round 0 (32 steps per round).
        (PiecewiseConstantSchedule, [(0, 0.3), (8, 0.6)], [0.525, 0.6]),
        (PiecewiseLinearSchedule, [(0, 0.2), (40, 0.6)], [0.355, 0.58875, 0.6]),
    ],
    ids=["switch-inside-round", "ramp"],
)
def test_round_weights_average_the_steps_they_cover(
    schedule_type: type[PiecewiseConstantSchedule | PiecewiseLinearSchedule],
    points: list[tuple[int, float]],
    expected: list[float],
) -> None:
    plan = StepMixturePlan(
        schedules={
            "a": schedule_type(points),
            "b": schedule_type([(step, 1 - weight) for step, weight in points]),
        },
        total_steps=64,
        on_misaligned_breakpoint="warn",
    )
    result = _compile(plan)
    assert [result.weights_at(r)["a"] for r in range(len(expected))] == pytest.approx(
        expected
    )


def test_split_averages_only_the_shortened_interval() -> None:
    # Ten steps per round, cut at step 15: round 1 averages steps 10-14 only.
    plan = StepMixturePlan(
        schedules={
            "a": PiecewiseLinearSchedule([(0, 0.0), (15, 15.0), (25, 15.0)]),
            "b": PiecewiseConstantSchedule([(0, 15.0), (15, 0.0)]),
        },
        total_steps=40,
    )
    compiled = plan._compile(samples_per_step=1, chunk_size=10, canonical_replicas=1)
    # Step k requests a = k / (k + 15) of the mixture.
    expected = sum(k / (k + 15) for k in range(10, 15)) / 5
    assert compiled.weights_at(1)["a"] == pytest.approx(expected)
    assert compiled._chunk_size_at(1) == 5
    assert compiled.weights_at(2) == {"a": 1.0, "b": 0.0}
    assert compiled._chunk_size_at(2) == 10


def test_plan_serialization_preserves_compiled_weights() -> None:
    plan = StepMixturePlan(
        schedules={
            "a": PiecewiseLinearSchedule([(0, 0.2), (40, 0.6)]),
            "b": PiecewiseLinearSchedule([(0, 0.8), (40, 0.4)]),
        },
        total_steps=64,
    )
    restored = StepMixturePlan.from_dict(plan.to_dict())
    assert restored == plan
    restored_table, table = _compile(restored), _compile(plan)
    assert restored_table.mixtures.change_rounds() == table.mixtures.change_rounds()
    assert restored_table.mixtures._rows.tolist() == table.mixtures._rows.tolist()


def test_large_constant_ranges_stay_sparse() -> None:
    plan = StepMixturePlan(
        phases=[(0, {"a": 0.3, "b": 0.7}), (100_000_001, {"a": 0.6, "b": 0.4})],
        total_steps=200_000_000,
        on_misaligned_breakpoint="warn",
    )
    assert _compile(plan).mixtures.change_rounds() == [0, 3_125_000, 3_125_001]


@pytest.mark.parametrize("a,b", [((1.0, 3.0), (2.0, 6.0)), ((0.1, 0.3), (0.2, 0.6))])
def test_proportional_ramps_compile_to_one_mixture(
    a: tuple[float, float], b: tuple[float, float]
) -> None:
    # The final hold must reuse the ramp's mixture, not round it anew.
    plan = StepMixturePlan(
        schedules={
            "a": PiecewiseLinearSchedule([(0, a[0]), (4096, a[1])]),
            "b": PiecewiseLinearSchedule([(0, b[0]), (4096, b[1])]),
        },
        total_steps=4096,
    )
    compiled = plan._compile(samples_per_step=1024, chunk_size=16, canonical_replicas=1)
    assert compiled.mixtures.stored_rows == 1
    assert not compiled._varies
    assert compiled.weights_at(10**6) == pytest.approx({"a": 1 / 3, "b": 2 / 3})


@pytest.mark.parametrize(
    "inputs",
    [
        {
            "schedules": {
                "A": PiecewiseLinearSchedule([(0, 10), (5, 90)]),
                "B": PiecewiseLinearSchedule([(0, 90), (5, 10)]),
            }
        },
        {
            "schedules": {
                "c": PiecewiseLinearSchedule([(0, 0.3), (3, 0.1), (9, 0.7)]),
                "a": PiecewiseConstantSchedule([(0, 0.2), (4, 0.5)]),
                "b": 0.35,
            }
        },
        {"phases": [(0, {"x": 1, "y": 8, "z": 1}), (3, {"x": 1, "y": 1, "z": 8})]},
        {
            "schedules": {
                "a": 1.0,
                "b": PiecewiseLinearSchedule([(0, 0.0), (5, 1.0)]),
                "c": PiecewiseLinearSchedule([(0, 3.0), (5, 2.0)]),
            }
        },
    ],
    ids=["two-ramps", "mixed", "phases", "one-share-constant"],
)
@pytest.mark.parametrize("rounds_per_step", [1, 3])
def test_aligned_rounds_take_the_step_mixture(
    inputs: dict[str, Any], rounds_per_step: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("zephon.work.curriculum._STEP_BLOCK", 2)
    schedule = MixtureSchedule(**inputs)
    plan = StepMixturePlan(**inputs, total_steps=12)
    compiled = plan._compile(
        samples_per_step=10 * rounds_per_step, chunk_size=5, canonical_replicas=2
    )
    expected = [
        schedule.weights_at(r // rounds_per_step) for r in range(14 * rounds_per_step)
    ]
    assert [compiled.weights_at(r) for r in range(len(expected))] == expected
    assert compiled.mixtures.change_rounds() == [
        i for i, row in enumerate(expected) if i == 0 or row != expected[i - 1]
    ]


def test_finite_weight_total_can_overflow_left_to_right_addition() -> None:
    largest = float.fromhex("0x1.fffffffffffffp+1023")
    ulp = math.ulp(largest)
    schedules = {
        "a": math.nextafter(largest, 0.0),
        "b": 0.51 * ulp,
        "c": PiecewiseLinearSchedule([(0, 0.51 * ulp), (4, 0.65 * ulp)]),
    }
    schedule = MixtureSchedule(schedules)
    plan = StepMixturePlan(schedules, total_steps=4)
    compiled = plan._compile(samples_per_step=1, chunk_size=1, canonical_replicas=1)
    for step in range(5):
        weights = schedule.weights_at(step)
        assert compiled.weights_at(step) == weights
        assert all(weight > 0.0 for weight in weights.values())
        assert math.fsum(weights.values()) == 1.0


@pytest.mark.parametrize("divisor", [1, 10, 13])
def test_rescaling_a_ramp_preserves_compiled_share_and_repeat_capacity(
    divisor: int,
) -> None:
    schedules = {
        name: PiecewiseLinearSchedule([(0, first / divisor), (20, last / divisor)])
        for name, first, last in zip("abc", (1, 1, 8), (4, 33, 3))
    }
    schedule = MixtureSchedule(schedules)
    compiled = StepMixturePlan(schedules, total_steps=20)._compile(
        samples_per_step=10, chunk_size=10, canonical_replicas=1
    )
    assert compiled.max_weight("a") == 0.1
    assert all(compiled.weights_at(i) == schedule.weights_at(i) for i in range(21))

    # An integral share of one in a varying mixture may require two records.
    source = ScheduledMixtureWorkSource(
        [_make_dataset("a", 2), _make_dataset("b", 100), _make_dataset("c", 100)],
        schedule,
        chunk_size=10,
        exhausted_policy="repeat",
    )
    lane = source.clone_for_lane(0, 1)
    for _ in range(21):
        assert _counts(lane.next_chunk())["a"] == 1


@pytest.mark.parametrize("block_size", [2, 3, 4])
def test_averaging_preserves_small_positive_weights(
    block_size: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Round 0 starts at 100% A. Round 1 contains tiny but positive shares
    # at steps 2 and 3, in one block or on opposite sides of a block boundary.
    monkeypatch.setattr("zephon.work.curriculum._STEP_BLOCK", block_size)
    plan = StepMixturePlan(
        {"a": 1.0, "b": PiecewiseLinearSchedule([(0, 0), (4, 4e16)])}, total_steps=4
    )
    compiled = plan._compile(samples_per_step=1, chunk_size=2, canonical_replicas=1)
    expected = (1 / (1 + 2e16) + 1 / (1 + 3e16)) / 2
    assert compiled.weights_at(1)["a"] == pytest.approx(expected, rel=1e-14, abs=0)


def test_a_component_constant_across_an_averaged_breakpoint_stays_exact() -> None:
    # A stays at 10% while B and C swap at step 41, inside the round of steps
    # 40-49. Averaging A's two equal pieces would give 0.10000000000000005.
    plan = StepMixturePlan(
        phases=[(0, {"A": 1, "B": 8, "C": 1}), (41, {"A": 1, "B": 1, "C": 8})],
        total_steps=100,
        on_misaligned_breakpoint="warn",
    )
    compiled = plan._compile(samples_per_step=1, chunk_size=10, canonical_replicas=1)
    assert compiled.max_weight("A") == 0.1
    assert compiled.weights_at(4)["A"] == 0.1
    assert compiled.weights_at(4)["B"] == pytest.approx(0.17)


def test_compiled_mixtures_are_indexed_not_iterated() -> None:
    compiled = _compile(_two_phase_plan(8_192, on_misaligned_breakpoint="warn"))
    with pytest.raises(TypeError, match="not iterated"):
        list(compiled.mixtures)
    assert compiled.mixtures.stored_rows == 2


def test_step_plan_takes_schedules_positionally_like_mixture_schedule() -> None:
    schedules = {"a": PiecewiseLinearSchedule([(0, 1.0), (10, 3.0)]), "b": 1.0}
    assert StepMixturePlan(schedules, total_steps=10).component_names == ("a", "b")
    assert MixtureSchedule(schedules).component_names == ("a", "b")


def test_phase_reads_the_weights_its_mixture_spec_validated() -> None:
    raw = {"a": 1.0, "b": 1.0}
    spec = MixtureSpec(raw)
    raw["a"] = 9.0
    spec.normalized["a"] = 0.9
    assert MixtureSchedule(phases=[(0, spec)]).weights_at(0) == spec.normalized


def test_flat_linear_segment_compiles_as_a_hold() -> None:
    flat = PiecewiseLinearSchedule([(0, 0.9), (1000, 0.9), (1001, 0.1)])
    plan = StepMixturePlan(
        schedules={"a": flat, "b": 0.1},
        total_steps=2000,
        on_misaligned_breakpoint="warn",
    )
    compiled = plan._compile(samples_per_step=1, chunk_size=10, canonical_replicas=1)
    assert compiled.mixtures.change_rounds()[:2] == [0, 100]


def test_rounds_inside_one_step_are_compiled_in_bulk() -> None:
    # 65536 records per step and 128 per round: 512 rounds per step. A
    # 40,000-step ramp covers 20 million rounds but needs at most one row per step.
    plan = StepMixturePlan(
        schedules={
            name: PiecewiseLinearSchedule([(0, 1.0 + i), (40_000, 8.0 - i)])
            for i, name in enumerate("abcdefgh")
        },
        total_steps=40_000,
    )
    compiled = plan._compile(
        samples_per_step=65_536, chunk_size=128, canonical_replicas=1
    )
    assert compiled.mixtures.stored_rows <= 40_001
    assert compiled.weights_at(512 * 7 + 3) == pytest.approx(
        dict(zip("abcdefgh", plan._curriculum.normalized_at(7)))
    )


def test_normalized_peaks_cover_both_sides_of_constant_jump() -> None:
    plan = StepMixturePlan(
        schedules={
            "a": PiecewiseLinearSchedule([(0, 1), (10, 2)]),
            "b": PiecewiseConstantSchedule([(0, 1), (5, 100)]),
        },
        total_steps=20,
    )
    assert plan.peak_proportions == pytest.approx({"a": 1.4 / 2.4, "b": 100 / 101.5})


def test_repeat_guard_uses_normalized_not_raw_peaks() -> None:
    plan = StepMixturePlan(
        schedules={
            "a": PiecewiseLinearSchedule([(0, 0.001), (4, 0.002)]),
            "b": PiecewiseConstantSchedule([(0, 0.001)]),
        },
        total_steps=8,
        on_misaligned_breakpoint="warn",
    )
    assert plan.peak_proportions["a"] == pytest.approx(2 / 3)
    datasets = [
        Dataset.from_dict(
            name, {0: InMemoryShard([{"text": str(i)} for i in range(size)])}
        )
        for name, size in (("a", 6), ("b", 20))
    ]
    work = ScheduledMixtureWorkSource(
        datasets, plan, chunk_size=8, exhausted_policy="repeat"
    )
    with pytest.raises(ValueError, match="schedule peak weight"):
        _prepare_like_the_engine(
            work,
            canonical_replicas=1,
            output_batch_size=1,
            preserves_cursor_order=True,
            global_batch_size=2,
        )


def test_interpolation_to_zero_into_a_jump_compiles() -> None:
    # Extended to step 5, a's interpolation and b's held 0 total 0, but every
    # step of the plan has a positive total.
    plan = StepMixturePlan(
        schedules={
            "a": PiecewiseLinearSchedule([(0, 1.0), (5, 0.0)]),
            "b": PiecewiseConstantSchedule([(0, 0.0), (5, 1.0)]),
        },
        total_steps=20,
    )
    compiled = plan._compile(samples_per_step=4, chunk_size=4, canonical_replicas=1)
    assert compiled.weights_at(4) == {"a": 1.0, "b": 0.0}
    assert compiled.weights_at(5) == {"a": 0.0, "b": 1.0}


def _random_plan(rng: random.Random, policy: str) -> StepMixturePlan:
    schedules: dict[str, Any] = {}
    for name in ("a", "b", "c"):
        positions = sorted(rng.sample(range(0, 15), rng.randint(1, 5)))
        points = [(position, rng.randint(1, 20) / 10) for position in positions]
        schedule_type = rng.choice([PiecewiseConstantSchedule, PiecewiseLinearSchedule])
        schedules[name] = schedule_type(points)
    return StepMixturePlan(
        schedules=schedules, total_steps=20, on_misaligned_breakpoint=policy
    )


def _reference_rounds(
    plan: StepMixturePlan, samples_per_step: int, round_size: int, cuts: bool
) -> list[tuple[int, int]]:
    # Round boundaries by direct tiling: a cut ends the round in progress.
    anchors = sorted(
        {
            position * samples_per_step
            for schedule in plan._curriculum.schedules
            for position, _ in getattr(schedule, "breakpoints", ())
            if position > 0
        }
        if cuts
        else set()
    )
    rounds = []
    start = 0
    end_of_plan = 22 * samples_per_step + 2 * round_size
    while start < end_of_plan:
        end = start + round_size
        end = min([end, *(a for a in anchors if start < a < end)])
        rounds.append((start, end))
        start = end
    return rounds


@pytest.mark.parametrize("policy", ["warn", "split"])
@pytest.mark.parametrize("seed", range(100))
def test_matches_independent_sample_oracle(policy: str, seed: int) -> None:
    rng = random.Random(seed)
    plan = _random_plan(rng, policy)
    canon = rng.randint(1, 4)
    # Split cuts at step boundaries, which the engine keeps lane-aligned.
    samples_per_step = (
        canon * rng.randint(1, 4) if policy == "split" else rng.randint(1, 13)
    )
    chunk_size = rng.randint(1, 9)
    result = plan._compile(
        samples_per_step=samples_per_step,
        chunk_size=chunk_size,
        canonical_replicas=canon,
    )
    schedules = dict(zip(plan.component_names, plan._curriculum.schedules))
    rounds = _reference_rounds(
        plan, samples_per_step, chunk_size * canon, cuts=policy == "split"
    )
    for round_index, (start, end) in enumerate(rounds):
        expected = {name: [] for name in schedules}
        for source_sample in range(start, end):
            step = source_sample // samples_per_step
            # Enumerate source-sample slots, independently of compiler splitting.
            values = {
                name: schedule.value(step) for name, schedule in schedules.items()
            }
            denominator = sum(values.values())
            for name in schedules:
                expected[name].append(values[name] / denominator)
        actual = result.weights_at(round_index)
        assert actual == pytest.approx(
            {name: math.fsum(v) / (end - start) for name, v in expected.items()},
            abs=1e-12,
        )
        assert result._chunk_size_at(round_index) * canon == end - start
        assert all(
            actual[name] <= plan.peak_proportions[name] + 1e-12 for name in schedules
        )


def test_chunk_size_changes_order_but_not_per_round_totals() -> None:
    # Rounds are chunk_size * canonical_replicas records, so a horizon that is
    # whole rounds for every chunk size compares like with like.
    plan = StepMixturePlan(
        phases=[
            (0, {"a": 0.75, "b": 0.25}),
            (16, {"a": 0.25, "b": 0.75}),
        ],
        total_steps=64,
        on_misaligned_breakpoint="warn",
    )
    totals, orders = [], []
    for chunk_size in (4, 8, 16):
        work = ScheduledMixtureWorkSource(
            [
                Dataset.from_dict(name, {0: InMemoryShard(list(range(1_000)))})
                for name in ("a", "b")
            ],
            plan,
            chunk_size=chunk_size,
            seed=0,
            exhausted_policy="repeat",
        )
        _prepare_like_the_engine(
            work,
            canonical_replicas=2,
            output_batch_size=2,
            preserves_cursor_order=True,
            global_batch_size=8,
        )
        lanes = [work.clone_for_lane(lane, 2) for lane in (0, 1)]
        drawn: list[str] = []
        while len(drawn) < 256:
            for lane in lanes:
                chunk = lane.next_chunk()
                drawn.extend(
                    name for name, ids in chunk.components.items() for _ in ids
                )
        totals.append({name: drawn[:256].count(name) for name in ("a", "b")})
        orders.append(drawn[:256])
    assert totals[0] == totals[1] == totals[2] == {"a": 128, "b": 128}
    assert orders[0] != orders[2]


@pytest.mark.parametrize(
    "inputs",
    [
        {
            "schedules": {
                "A": PiecewiseLinearSchedule([(0, 10), (5, 90)]),
                "B": PiecewiseLinearSchedule([(0, 90), (5, 10)]),
            }
        },
        {
            "phases": [
                (0, {"A": 1, "B": 8, "C": 1}),
                (3, {"A": 1, "B": 1, "C": 8}),
                (6, {"A": 4, "B": 4, "C": 2}),
            ]
        },
    ],
    ids=["two-ramps", "phases"],
)
def test_one_step_per_round_draws_the_same_chunks_in_both_units(
    inputs: dict[str, Any],
) -> None:
    # Five records per step and per chunk on one lane: step s is round s, so
    # both units must hand the allocator the same weights and draw the same.
    names = sorted(inputs.get("schedules") or inputs["phases"][0][1])

    def chunks(schedule: MixtureSchedule | StepMixturePlan) -> list[Any]:
        work = ScheduledMixtureWorkSource(
            [_make_dataset(name, 1_000) for name in names],
            schedule,
            chunk_size=5,
            exhausted_policy="repeat",
        )
        if isinstance(schedule, StepMixturePlan):
            _prepare_like_the_engine(
                work,
                canonical_replicas=1,
                output_batch_size=5,
                preserves_cursor_order=True,
                global_batch_size=5,
            )
        lane = work.clone_for_lane(0, canonical_replicas=1)
        drawn = []
        for _ in range(12):
            chunk = lane.next_chunk()
            assert chunk is not None
            drawn.append(dict(chunk.components))
        return drawn

    assert chunks(StepMixturePlan(**inputs, total_steps=12)) == chunks(
        MixtureSchedule(**inputs)
    )


def test_checkpoint_weights_are_the_installed_round() -> None:
    schedule = MixtureSchedule(
        {
            "alpha": PiecewiseConstantSchedule([(0, 1.0), (1, 0.0)]),
            "beta": PiecewiseConstantSchedule([(0, 0.0), (1, 1.0)]),
        }
    )
    lane = _two_dataset_work(10, chunk_size=2, schedule=schedule).clone_for_lane(0, 1)
    recorded = [lane.state_dict()["weights"]]
    for _ in range(2):
        lane.next_chunk()
        recorded.append(lane.state_dict()["weights"])
    assert recorded == [
        {"alpha": 1.0, "beta": 0.0},
        {"alpha": 1.0, "beta": 0.0},
        {"alpha": 0.0, "beta": 1.0},
    ]


def test_mixture_spec_weights_stay_as_validated() -> None:
    spec = MixtureSpec({"a": 1, "b": 1})
    with pytest.raises(TypeError):
        cast(dict[str, float], spec.weights)["a"] = 9
    assert pickle.loads(pickle.dumps(spec)) == spec
    assert copy.deepcopy(spec).normalized == spec.normalized


def test_decimal_weights_work_in_every_input_form() -> None:
    expected = {"a": 0.5, "b": 0.5}
    for schedules in (
        {"a": Decimal(1), "b": 1.0},
        {"a": ConstantSchedule(Decimal(1)), "b": 1.0},
        {"a": PiecewiseConstantSchedule([(0, Decimal(1))]), "b": 1.0},
    ):
        assert MixtureSchedule(schedules).weights_at(0) == expected
    assert (
        MixtureSchedule(phases=[(0, {"a": Decimal(1), "b": 1})]).weights_at(0)
        == expected
    )


def test_a_fixed_ratio_ramp_sizes_repeats_like_the_fixed_mixture() -> None:
    # 5.513999999999999 == 3 * 1.838: a and b stay 1:3 throughout.
    schedule = MixtureSchedule(
        {
            "a": PiecewiseLinearSchedule([(0, 0.2), (4, 1.838)]),
            "b": PiecewiseLinearSchedule([(0, 0.6), (4, 5.513999999999999)]),
        }
    )
    assert {schedule.weights_at(r)["a"] for r in range(7)} == {schedule.max_weight("a")}
    datasets = [_make_dataset("a", 4), _make_dataset("b", 100)]
    StaticMixtureWorkSource(
        datasets, {"a": 1, "b": 3}, chunk_size=16, exhausted_policy="repeat"
    )
    ScheduledMixtureWorkSource(
        datasets, schedule, chunk_size=16, exhausted_policy="repeat"
    )


@pytest.mark.parametrize("seed", range(3))
def test_max_weight_is_the_largest_weight_reached(seed: int) -> None:
    rng = random.Random(seed)

    def component() -> PiecewiseConstantSchedule | PiecewiseLinearSchedule:
        positions = sorted(rng.sample(range(12), rng.randint(1, 4)))
        values = [rng.choice([0.0, 0.1, 0.2, 1 / 3, 1.0, 3.0]) for _ in positions]
        kind = rng.choice([PiecewiseConstantSchedule, PiecewiseLinearSchedule])
        return kind(list(zip(positions, values)))

    for _ in range(500):
        schedules = {"a": component(), "b": component(), "c": 1.0}
        schedule = MixtureSchedule(schedules)
        for name in schedules:
            reached = max(schedule.weights_at(r)[name] for r in range(14))
            assert schedule.max_weight(name) == reached
