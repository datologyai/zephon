# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

import copy
import functools
import json
import math
import operator
import random
from collections import Counter
from typing import Any, cast

import pytest

from zephon.io import Dataset, InMemoryShard
from zephon.work import (
    ConstantSchedule,
    MixtureSchedule,
    PiecewiseConstantSchedule,
    PiecewiseLinearSchedule,
    ScheduledMixtureWorkSource,
    StaticMixtureWorkSource,
    WorkChunk,
    static_mixture,
)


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
    normalized_at = MixtureSchedule._normalized_at

    def counting(self: MixtureSchedule, position: int) -> tuple[float, ...]:
        positions.append(position)
        return normalized_at(self, position)

    monkeypatch.setattr(MixtureSchedule, "_normalized_at", counting)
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


def test_schedule_rejects_redistribution() -> None:
    with pytest.raises(ValueError, match="redistribute"):
        _two_dataset_work(
            20,
            chunk_size=5,
            schedule=_crossfade(4),
            exhausted_policy={"alpha": "redistribute", "beta": "repeat"},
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


@pytest.mark.parametrize(
    "schedule",
    [
        cast(MixtureSchedule, _FeedbackSchedule()),
        _ShiftedSchedule({"alpha": 1.0, "beta": 1.0}),
    ],
    ids=["duck-typed", "subclass"],
)
def test_schedules_other_than_mixture_schedule_are_rejected(
    schedule: MixtureSchedule,
) -> None:
    with pytest.raises(TypeError, match="schedule must be a MixtureSchedule"):
        _two_dataset_work(100, chunk_size=10, schedule=schedule)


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
    # Schedules reject redistribution, so the error must not suggest it.
    assert "redistribute" not in str(excinfo.value)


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
        state["version"] = 6
    _restore_into(None, state)
    with pytest.raises(RuntimeError, match="written by a StaticMixtureWorkSource"):
        _restore_into(_crossfade(10), state)


def test_static_source_points_schedules_to_the_scheduled_source() -> None:
    with pytest.raises(TypeError, match="use ScheduledMixtureWorkSource"):
        StaticMixtureWorkSource(
            [_make_dataset("alpha", 10), _make_dataset("beta", 10)],
            cast(Any, _crossfade(4)),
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
