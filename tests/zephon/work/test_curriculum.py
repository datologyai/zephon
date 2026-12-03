# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

import math
from typing import Any

import pytest

from zephon.work import (
    ConstantSchedule,
    MixtureSchedule,
    PiecewiseConstantSchedule,
    PiecewiseLinearSchedule,
)


def _crossfade(total_rounds: int) -> MixtureSchedule:
    return MixtureSchedule(
        {
            "alpha": PiecewiseLinearSchedule([(0, 1.0), (total_rounds, 0.0)]),
            "beta": PiecewiseLinearSchedule([(0, 0.0), (total_rounds, 1.0)]),
        }
    )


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
    [(0.1, 3.0, 10), (0.31791893133823645, 0.8327564571490031, 6), (0.7, 0.2, 50)],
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


def test_schedule_to_dict_round_trip() -> None:
    original = MixtureSchedule(
        {
            "alpha": PiecewiseLinearSchedule([(0, 1.0), (50, 0.0)]),
            "beta": PiecewiseConstantSchedule([(0, 0.1), (25, 1.0)]),
            "gamma": ConstantSchedule(0.25),
        }
    )
    blob = original.to_dict()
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
