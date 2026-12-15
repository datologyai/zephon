# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Curriculum mixtures that change over training.

A :class:`MixtureSchedule` is positioned in chunk rounds (``global_chunk_index
// canonical_replicas``): the chunks of one round, one per canonical lane, share
a mixture however the lanes are spread over workers and ranks. With
``unit="token"`` it is positioned in estimated source tokens instead. A
:class:`StepMixturePlan` takes the same inputs positioned in optimizer steps and
is compiled to chunk rounds when the engine starts.
"""

from __future__ import annotations

import math
import numbers
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from functools import cached_property
from itertools import pairwise
from typing import Any, ClassVar, Literal, final

import numpy as np

from zephon._internal.curriculum_rounds import (
    CompiledStepPlan,
    Pieces,
    RoundLayout,
    average_rounds,
    round_records,
)
from zephon.work.mixture import MixtureSpec, _validate_weights

__all__ = [
    "ConstantSchedule",
    "MixtureSchedule",
    "PiecewiseConstantSchedule",
    "PiecewiseLinearSchedule",
    "StepMixturePlan",
]


# Decimal is not a numbers.Real, but mixture weights have always taken it.
_NUMBERS = (numbers.Real, Decimal)


def _validate_finite_nonnegative(value: float, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, _NUMBERS):
        raise TypeError(f"{name} must be a number, got {value!r}")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    if parsed < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return parsed


def _validate_positive_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return value


def _payload(
    state: Any, type_name: str, *, required: Iterable[str]
) -> Mapping[str, Any]:
    if not isinstance(state, Mapping):
        raise TypeError(f"{type_name} payload must be a mapping, got {state!r}")
    if state.get("type") != type_name:
        raise ValueError(
            f"expected a {type_name} payload, got type={state.get('type')!r}"
        )
    required = set(required)
    unknown = sorted(set(state) - required - {"type"})
    if unknown:
        raise ValueError(f"unknown {type_name} fields: {unknown}")
    missing = sorted(required - set(state))
    if missing:
        raise ValueError(f"{type_name} payload is missing {missing}")
    return state


def _parse_breakpoints(
    breakpoints: Sequence[tuple[int, float]], *, owner: str
) -> tuple[tuple[int, float], ...]:
    if not breakpoints:
        raise ValueError(f"{owner} requires a breakpoint")
    parsed: list[tuple[int, float]] = []
    for position, raw_weight in breakpoints:
        if isinstance(position, bool) or not isinstance(position, int):
            raise TypeError(
                f"{owner} breakpoint positions must be integers, got {position!r}"
            )
        if position < 0:
            raise ValueError(
                f"{owner} breakpoint positions must be non-negative, got {position}"
            )
        if parsed and position <= parsed[-1][0]:
            raise ValueError(
                f"{owner} breakpoint positions must be strictly increasing"
            )
        weight = _validate_finite_nonnegative(raw_weight, name=f"{owner} weight")
        parsed.append((position, weight))
    return tuple(parsed)


@final
@dataclass(frozen=True)
class ConstantSchedule:
    """The same raw weight at every position."""

    weight: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "weight", _validate_finite_nonnegative(self.weight, name="weight")
        )

    def value(self, position: int, /) -> float:
        """Return the raw weight at ``position``."""
        del position
        return self.weight

    def max_weight(self) -> float:
        """Return the largest raw weight."""
        return self.weight

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible payload."""
        return {"type": "ConstantSchedule", "weight": self.weight}

    @classmethod
    def from_dict(cls, state: Mapping[str, Any]) -> ConstantSchedule:
        """Rebuild a schedule from :meth:`to_dict` output."""
        return cls(_payload(state, "ConstantSchedule", required=("weight",))["weight"])


@final
@dataclass(frozen=True)
class PiecewiseConstantSchedule:
    """Hold each ``(position, weight)`` breakpoint's weight until the next one.

    The first weight also applies before the first breakpoint. Positions are
    chunk rounds in a :class:`MixtureSchedule` and optimizer steps in a
    :class:`StepMixturePlan`.
    """

    breakpoints: Sequence[tuple[int, float]]
    _positions: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        parsed = _parse_breakpoints(self.breakpoints, owner="PiecewiseConstantSchedule")
        object.__setattr__(self, "breakpoints", parsed)
        object.__setattr__(self, "_positions", tuple(p for p, _ in parsed))

    def value(self, position: int, /) -> float:
        """Return the raw weight at ``position``."""
        index = max(bisect_right(self._positions, position) - 1, 0)
        return self.breakpoints[index][1]

    def max_weight(self) -> float:
        """Return the largest raw weight."""
        return max(weight for _, weight in self.breakpoints)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible payload."""
        return {
            "type": "PiecewiseConstantSchedule",
            "breakpoints": [list(point) for point in self.breakpoints],
        }

    @classmethod
    def from_dict(cls, state: Mapping[str, Any]) -> PiecewiseConstantSchedule:
        """Rebuild a schedule from :meth:`to_dict` output."""
        payload = _payload(
            state, "PiecewiseConstantSchedule", required=("breakpoints",)
        )
        return cls([tuple(point) for point in payload["breakpoints"]])


@final
@dataclass(frozen=True)
class PiecewiseLinearSchedule:
    """Interpolate linearly between ``(position, weight)`` breakpoints.

    The first and last weights hold outside the breakpoints. Positions are
    chunk rounds in a :class:`MixtureSchedule` and optimizer steps in a
    :class:`StepMixturePlan`.
    """

    breakpoints: Sequence[tuple[int, float]]
    _positions: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        parsed = _parse_breakpoints(self.breakpoints, owner="PiecewiseLinearSchedule")
        object.__setattr__(self, "breakpoints", parsed)
        object.__setattr__(self, "_positions", tuple(p for p, _ in parsed))

    def value(self, position: int, /) -> float:
        """Return the raw weight at ``position``."""
        index = bisect_right(self._positions, position) - 1
        if index < 0:
            return self.breakpoints[0][1]
        if index >= len(self.breakpoints) - 1:
            return self.breakpoints[-1][1]
        left, left_weight = self.breakpoints[index]
        right, right_weight = self.breakpoints[index + 1]
        if left_weight == right_weight:
            # Interpolating would round a flat segment away from its weight.
            return left_weight
        progress = (position - left) / (right - left)
        return (1.0 - progress) * left_weight + progress * right_weight

    def max_weight(self) -> float:
        """Return the largest raw weight."""
        return max(weight for _, weight in self.breakpoints)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible payload."""
        return {
            "type": "PiecewiseLinearSchedule",
            "breakpoints": [list(point) for point in self.breakpoints],
        }

    @classmethod
    def from_dict(cls, state: Mapping[str, Any]) -> PiecewiseLinearSchedule:
        """Rebuild a schedule from :meth:`to_dict` output."""
        payload = _payload(state, "PiecewiseLinearSchedule", required=("breakpoints",))
        return cls([tuple(point) for point in payload["breakpoints"]])


_Schedule = ConstantSchedule | PiecewiseConstantSchedule | PiecewiseLinearSchedule
_SCHEDULE_TYPES = (ConstantSchedule, PiecewiseConstantSchedule, PiecewiseLinearSchedule)

_SCHEDULE_FACTORIES: dict[str, Callable[[Mapping[str, Any]], _Schedule]] = {
    "ConstantSchedule": ConstantSchedule.from_dict,
    "PiecewiseConstantSchedule": PiecewiseConstantSchedule.from_dict,
    "PiecewiseLinearSchedule": PiecewiseLinearSchedule.from_dict,
}


def _schedule_from_dict(state: Any) -> _Schedule:
    if not isinstance(state, Mapping):
        raise TypeError(f"schedule payload must be a mapping, got {state!r}")
    factory = _SCHEDULE_FACTORIES.get(state.get("type"))
    if factory is None:
        raise ValueError(
            f"Unknown schedule type {state.get('type')!r}. Known types: "
            f"{sorted(_SCHEDULE_FACTORIES)}"
        )
    return factory(state)


def _breakpoint_positions(schedule: _Schedule) -> tuple[int, ...]:
    """Positions where a schedule's raw weight stops being affine."""
    if isinstance(schedule, ConstantSchedule):
        return (0,)
    return schedule._positions


def _normalized_shares(raw: Sequence[float], total: float) -> tuple[float, ...]:
    """Round each share once, even when the total itself rounded."""
    if math.fsum((*raw, -total)) == 0.0:
        return tuple(weight / total for weight in raw)
    # Binary floats have power-of-two denominators. Express all weights in
    # the same units so integer division rounds the final proportion directly.
    ratios = [weight.as_integer_ratio() for weight in raw]
    bits = max(den.bit_length() for _, den in ratios)
    units = [num << (bits - den.bit_length()) for num, den in ratios]
    total_units = sum(units)
    return tuple(weight / total_units for weight in units)


_Mixture = tuple[float, ...]

# Relative tolerance for treating a segment's mixture as constant. Proportional
# interpolations (1 -> 3 and 2 -> 6) normalize to the same mixture up to rounding.
_SAME_MIXTURE_REL_TOL = 1e-12


def _same_mixture(left: Sequence[float], right: Sequence[float]) -> bool:
    return all(
        # No absolute tolerance: a zero weight means inactive, so it never
        # matches a positive one, however small.
        math.isclose(a, b, rel_tol=_SAME_MIXTURE_REL_TOL)
        for a, b in zip(left, right)
    )


@dataclass(frozen=True)
class _Curriculum:
    """Validated curriculum input, shared by both position units.

    ``schedules`` holds one schedule per component in ``names`` order; a phase
    input is stored both as its phases (for serialization) and as the
    equivalent :class:`PiecewiseConstantSchedule` per component.
    """

    unit: str
    names: tuple[str, ...]
    schedules: tuple[_Schedule, ...]
    phases: tuple[tuple[int, tuple[float, ...]], ...] | None
    peaks: tuple[float, ...] = field(init=False, compare=False)
    varies: bool = field(init=False, compare=False)
    held: Mapping[int, _Mixture] = field(init=False, compare=False)
    ranges: Mapping[int, tuple[_Mixture, _Mixture]] = field(
        init=False, compare=False, repr=False
    )
    _breakpoints: tuple[int, ...] = field(init=False, compare=False, repr=False)
    endpoints: Mapping[int, _Mixture] = field(init=False, compare=False, repr=False)
    sum_order: tuple[int, ...] = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        merged = {0}.union(*(_breakpoint_positions(s) for s in self.schedules))
        object.__setattr__(self, "_breakpoints", tuple(sorted(merged)))
        order = sorted(range(len(self.names)), key=self.names.__getitem__)
        object.__setattr__(self, "sum_order", tuple(order))
        held, ranges, endpoints = self._scan_segments()
        object.__setattr__(self, "endpoints", endpoints)
        object.__setattr__(self, "held", held)
        object.__setattr__(self, "ranges", ranges)
        object.__setattr__(self, "peaks", tuple(map(max, zip(*endpoints.values()))))
        varies = any(not _same_mixture(m, endpoints[0]) for m in endpoints.values())
        object.__setattr__(self, "varies", varies)

    def normalized_at(self, position: int, *, exact: bool = True) -> _Mixture:
        raw = [schedule.value(position) for schedule in self.schedules]
        if not exact:
            # Interior rows use the same left-to-right sum as the compiler.
            total = 0.0
            for index in self.sum_order:
                total += raw[index]
            if 0.0 < total < math.inf:
                return tuple(weight / total for weight in raw)
        # Endpoints establish allocation bounds. Also check a nonfinite fast
        # sum here: rounding can overflow even when the true total is finite.
        try:
            total = math.fsum(raw)
        except OverflowError:
            total = math.inf
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError(
                f"mixture weights at {self.unit} position {position} must have a "
                f"positive finite total, got {total}"
            )
        return _normalized_shares(raw, total)

    def mixture_at(self, position: int) -> _Mixture:
        """The normalized mixture, bounded by its segment's ends."""
        starts = self.breakpoints()
        segment = starts[bisect_right(starts, position) - 1]
        held = self.held.get(segment)
        if held is not None:
            return held
        if position in self.endpoints:
            return self.endpoints[position]
        # Each normalized weight is monotone across its segment, so it lies
        # between its values at the segment's ends. Clamping keeps rounding
        # from lifting a weight above its peak or moving one that is the same
        # at both ends.
        low, high = self.ranges[segment]
        weights = self.normalized_at(position, exact=False)
        return tuple(
            min(max(weight, lo), hi) for weight, lo, hi in zip(weights, low, high)
        )

    def breakpoints(self) -> tuple[int, ...]:
        """Every component's breakpoint positions, merged, with 0."""
        return self._breakpoints

    @cached_property
    def token_boundaries(self) -> tuple[int, ...]:
        """Skip knots inside a single held mixture; retain ramp and phase boundaries."""
        return tuple(
            right
            for left, right in pairwise(self._breakpoints)
            if left not in self.held or self.held[left] != self.held.get(right)
        )

    def _jumps(self) -> set[int]:
        """Positions where a PiecewiseConstantSchedule weight can jump."""
        return {
            position
            for schedule in self.schedules
            if isinstance(schedule, PiecewiseConstantSchedule)
            for position in schedule._positions[1:]
        }

    def extreme_positions(self) -> tuple[int, ...]:
        """Positions where any ratio of the weights reaches its extremes.

        A ratio of affine weights is monotone between breakpoints, so it
        peaks at an end of its segment: a breakpoint, or the position before
        a jump.
        """
        before_jumps = {position - 1 for position in self._jumps()}
        return tuple(sorted(before_jumps.union(self._breakpoints)))

    def _scan_segments(
        self,
    ) -> tuple[
        dict[int, _Mixture], dict[int, tuple[_Mixture, _Mixture]], dict[int, _Mixture]
    ]:
        """Each segment's mixture at its ends, normalized once per position.

        Between breakpoints every raw weight is affine, so each normalized
        weight is monotone. A segment whose mixture is the same at both ends
        holds one mixture throughout; any other segment keeps the per-weight
        range its ends span. A linear or constant weight continues through the
        next breakpoint, so that breakpoint is the segment's far end; only a
        PiecewiseConstantSchedule jump needs the position before it. The total
        is affine on each segment too, so a positive total at every scanned
        position holds at every position. The segment after the last
        breakpoint never changes. A held segment with the same mixture as the
        held segment before it reuses that mixture, so rounding cannot make a
        mixture that holds across a breakpoint look like a change.

        Returns the held mixtures and the ranges, both by segment start, and
        the mixtures :meth:`mixture_at` returns where any weight peaks: a
        varying segment's ends and every held mixture.
        """
        starts = self._breakpoints
        jumps = self._jumps()
        firsts = [self.normalized_at(start) for start in starts]
        reached: dict[int, _Mixture] = {}
        held: dict[int, _Mixture] = {}
        ranges: dict[int, tuple[_Mixture, _Mixture]] = {}
        previous: _Mixture | None = None
        for index, (start, first) in enumerate(zip(starts, firsts)):
            last, before_jump = first, False
            if index + 1 < len(starts) and starts[index + 1] - 1 > start:
                end = starts[index + 1]
                before_jump = end in jumps
                last = self.normalized_at(end - 1) if before_jump else firsts[index + 1]
            if not _same_mixture(first, last):
                ranges[start] = (
                    tuple(map(min, first, last)),
                    tuple(map(max, first, last)),
                )
                # A linear end is the next segment's start, reached there.
                reached[start] = first
                if before_jump:
                    reached[starts[index + 1] - 1] = last
                previous = None
                continue
            if previous is not None and _same_mixture(previous, first):
                first = previous
            held[start] = previous = first
            reached[start] = first
        return held, ranges, reached

    def to_payload(self) -> dict[str, Any]:
        if self.phases is not None:
            return {
                "phases": [
                    [position, dict(zip(self.names, weights))]
                    for position, weights in self.phases
                ]
            }
        return {
            "schedules": {
                name: schedule.to_dict()
                for name, schedule in zip(self.names, self.schedules)
            }
        }


def _parse_position(position: Any, *, owner: str, unit: str) -> int:
    if (
        unit == "token"
        and isinstance(position, numbers.Real)
        and not isinstance(position, (bool, numbers.Integral))
    ):
        # Token positions are usually sums of estimates; the clock counts
        # whole tokens.
        if not math.isfinite(position):
            raise ValueError(f"{owner} token positions must be finite, got {position}")
        position = round(position)
    if isinstance(position, bool) or not isinstance(position, numbers.Integral):
        raise TypeError(f"{owner} {unit} positions must be integers, got {position!r}")
    position = int(position)
    if position < 0:
        raise ValueError(
            f"{owner} {unit} positions must be non-negative, got {position}"
        )
    return position


def _parse_phases(
    phases: Any, *, owner: str, unit: str
) -> tuple[tuple[str, ...], tuple[tuple[int, tuple[float, ...]], ...]]:
    if isinstance(phases, (str, bytes, Mapping)) or not isinstance(phases, Sequence):
        raise TypeError(f"{owner} phases must be a sequence, got {phases!r}")
    if not phases:
        raise ValueError(f"{owner} requires at least one phase")
    parsed: list[tuple[int, dict[str, float]]] = []
    for entry in phases:
        if (
            isinstance(entry, (str, bytes))
            or not isinstance(entry, Sequence)
            or len(entry) != 2
        ):
            raise TypeError(
                f"{owner} phases must be ({unit}, mixture) pairs, got {entry!r}"
            )
        raw_position, mixture = entry
        position = _parse_position(raw_position, owner=owner, unit=unit)
        if isinstance(mixture, MixtureSpec):
            mixture = mixture.weights
        weights = _validate_weights(
            mixture, owner=f"{owner} phase at {unit} {position}", allow_zero=True
        )
        if parsed and position <= parsed[-1][0]:
            raise ValueError(f"{owner} phase {unit}s must be strictly increasing")
        if parsed and set(weights) != set(parsed[0][1]):
            expected = set(parsed[0][1])
            raise ValueError(
                f"{owner} phase at {unit} {position} has component mismatch: "
                f"missing={sorted(expected - set(weights))}, "
                f"extra={sorted(set(weights) - expected)}"
            )
        parsed.append((position, weights))
    names = tuple(parsed[0][1])
    return names, tuple(
        (position, tuple(weights[name] for name in names))
        for position, weights in parsed
    )


def _parse_schedules(schedules: Any, *, owner: str) -> dict[str, _Schedule]:
    if not isinstance(schedules, Mapping):
        raise TypeError(f"{owner} schedules must be a mapping, got {schedules!r}")
    if not schedules:
        raise ValueError(f"{owner} requires at least one component")
    parsed: dict[str, _Schedule] = {}
    for name, raw in schedules.items():
        if not isinstance(name, str):
            raise TypeError(f"{owner} component names must be strings, got {name!r}")
        if not name:
            raise ValueError(f"{owner} component names must be non-empty")
        if isinstance(raw, _SCHEDULE_TYPES):
            # Peak bounds, serialization and step-plan compilation all rely
            # on these exact piecewise-constant and piecewise-linear shapes.
            if type(raw) not in _SCHEDULE_TYPES:
                raise TypeError(
                    f"{owner} component {name!r} is a {type(raw).__name__}; "
                    "subclasses of the built-in schedules are not supported"
                )
            parsed[name] = raw
        elif isinstance(raw, _NUMBERS) and not isinstance(raw, bool):
            parsed[name] = ConstantSchedule(raw)
        else:
            raise TypeError(
                f"{owner} component {name!r} must be a number, ConstantSchedule, "
                f"PiecewiseConstantSchedule or PiecewiseLinearSchedule, got {type(raw).__name__}"
            )
    return parsed


def _build_curriculum(
    *, owner: str, unit: str, schedules: Any, phases: Any
) -> _Curriculum:
    if (schedules is None) == (phases is None):
        raise ValueError(f"{owner}: supply exactly one of schedules and phases")
    if phases is not None:
        names, parsed_phases = _parse_phases(phases, owner=owner, unit=unit)
        curriculum = _Curriculum(
            unit=unit,
            names=names,
            schedules=tuple(
                PiecewiseConstantSchedule(
                    [(position, weights[i]) for position, weights in parsed_phases]
                )
                for i in range(len(names))
            ),
            phases=parsed_phases,
        )
    else:
        parsed = _parse_schedules(schedules, owner=owner)
        curriculum = _Curriculum(
            unit=unit,
            names=tuple(parsed),
            schedules=tuple(parsed.values()),
            phases=None,
        )
    return curriculum


def _curriculum_from_payload(
    payload: Mapping[str, Any], *, owner: str, unit: str
) -> _Curriculum:
    if "schedules" in payload:
        serialized = payload["schedules"]
        if not isinstance(serialized, Mapping):
            raise TypeError(f"{owner} schedules must be a mapping, got {serialized!r}")
        return _build_curriculum(
            owner=owner,
            unit=unit,
            schedules={
                name: _schedule_from_dict(sub) for name, sub in serialized.items()
            },
            phases=None,
        )
    return _build_curriculum(
        owner=owner, unit=unit, schedules=None, phases=payload["phases"]
    )


def _check_payload_fields(
    state: Any, type_name: str, *, required: Iterable[str]
) -> Mapping[str, Any]:
    """Check a versioned curriculum payload holding exactly one input form."""
    if not isinstance(state, Mapping):
        raise TypeError(f"{type_name} payload must be a mapping, got {state!r}")
    if state.get("type") != type_name:
        raise ValueError(
            f"expected a {type_name} payload, got type={state.get('type')!r}"
        )
    version = state.get("version")
    # Exact type: True and 1.0 compare equal to 1.
    if type(version) is not int or version != 1:
        raise ValueError(f"Unsupported {type_name} schema version {version!r}")
    forms = [key for key in ("schedules", "phases") if key in state]
    if len(forms) != 1:
        raise ValueError(f"{type_name} payload needs exactly one of schedules, phases")
    required = {"type", "version", *required, *forms}
    unknown = sorted(set(state) - required)
    if unknown:
        raise ValueError(f"unknown {type_name} fields: {unknown}")
    missing = sorted(required - set(state))
    if missing:
        raise ValueError(f"{type_name} payload is missing {missing}")
    return state


_Phases = Sequence[tuple[int, Mapping[str, float] | MixtureSpec]]
_ScheduleUnit = Literal["chunk_round", "token"]
_UNIT_NAMES: dict[str, str] = {"chunk_round": "chunk round", "token": "token"}


@final
class MixtureSchedule:
    """A mixture that changes over chunk rounds or estimated tokens.

    Give either ``schedules``, one :class:`ConstantSchedule`,
    :class:`PiecewiseConstantSchedule` or :class:`PiecewiseLinearSchedule` per dataset
    (plain numbers are wrapped in :class:`ConstantSchedule`) normalized
    together at every position, or ``phases``, ``(position, mixture)`` pairs that
    each hold a complete mixture until the next phase. Weights are relative:
    they are normalized at every position. Before the first breakpoint the
    first weights hold, and after the last the last ones do.

    ``unit`` says what positions count. ``"chunk_round"`` (the default) counts
    chunk rounds. ``"token"`` counts estimated source tokens drawn so far, and
    needs a work source with ``token_estimation``: each round takes the mixture
    at the tokens drawn before it, and the round that would cross a breakpoint
    gives every lane a shorter chunk so the switch lands near it.

    Every position must have a positive total weight; this is checked on
    construction.
    """

    def __init__(
        self,
        schedules: Mapping[str, _Schedule | float] | None = None,
        *,
        phases: _Phases | None = None,
        unit: _ScheduleUnit = "chunk_round",
    ) -> None:
        if unit not in _UNIT_NAMES:
            raise ValueError(
                f"MixtureSchedule unit must be 'chunk_round' or 'token', got {unit!r}"
            )
        self._unit: _ScheduleUnit = unit
        self._curriculum = _build_curriculum(
            owner="MixtureSchedule",
            unit=_UNIT_NAMES[unit],
            schedules=schedules,
            phases=phases,
        )

    @property
    def unit(self) -> _ScheduleUnit:
        """What positions count: ``"chunk_round"`` or ``"token"``."""
        return self._unit

    @property
    def component_names(self) -> tuple[str, ...]:
        """Component names in insertion order."""
        return self._curriculum.names

    def weights_at(self, position: int) -> dict[str, float]:
        """Return the normalized mixture at ``position``, in :attr:`unit`."""
        curriculum = self._curriculum
        return dict(zip(curriculum.names, curriculum.mixture_at(position)))

    def max_weight(self, name: str) -> float:
        """Return the largest normalized weight ``name`` reaches."""
        return self._curriculum.peaks[self._curriculum.names.index(name)]

    @property
    def _varies(self) -> bool:
        return self._curriculum.varies

    def _final_round(self) -> int:
        """The position from which the mixture no longer changes."""
        return self._curriculum.breakpoints()[-1]

    def _chunk_size_at(self, chunk_round: int) -> None:
        """Every round uses the work source's ``chunk_size``."""
        del chunk_round

    def _peak_by_chunk_size(self, name: str) -> dict[int | None, float]:
        """``name``'s peak, in full-size rounds: every round has the same size."""
        return {None: self.max_weight(name)}

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible payload."""
        return {
            "type": "MixtureSchedule",
            "version": 1,
            "unit": self._unit,
            **self._curriculum.to_payload(),
        }

    @classmethod
    def from_dict(cls, state: Mapping[str, Any]) -> MixtureSchedule:
        """Rebuild a schedule from :meth:`to_dict` output."""
        payload = _check_payload_fields(state, "MixtureSchedule", required=("unit",))
        unit = payload["unit"]
        if unit not in _UNIT_NAMES:
            raise ValueError(f"unknown MixtureSchedule unit {unit!r}")
        schedule = cls.__new__(cls)
        schedule._unit = unit
        schedule._curriculum = _curriculum_from_payload(
            payload, owner="MixtureSchedule", unit=_UNIT_NAMES[unit]
        )
        return schedule

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, MixtureSchedule):
            return NotImplemented
        return self._unit == other._unit and self._curriculum == other._curriculum

    __hash__: ClassVar[None] = None

    def __repr__(self) -> str:
        return f"MixtureSchedule.from_dict({self.to_dict()!r})"


_MisalignedPolicy = Literal["split", "warn", "error"]
_MISALIGNED_POLICIES = ("split", "warn", "error")
_LISTED_BOUNDARIES = 10
_STEP_BLOCK = 1 << 15


def _list_blended(blended: Sequence[_BlendedBoundary], *, rejected: bool) -> str:
    shown = [b.describe(rejected=rejected) for b in blended[:_LISTED_BOUNDARIES]]
    if len(blended) > _LISTED_BOUNDARIES:
        shown.append(f"... and {len(blended) - _LISTED_BOUNDARIES} more")
    return "".join(f"\n  {line}" for line in shown)


@final
class StepMixturePlan:
    """A predetermined curriculum in optimizer steps.

    Takes the same inputs as :class:`MixtureSchedule`, positioned in optimizer
    steps: either per-dataset ``schedules`` or complete-mixture ``phases``.
    The two forms request different mixtures between breakpoints: phases
    ``[(0, {"a": 0.8, "b": 0.2}), (1000, {"a": 0.2, "b": 0.8})]`` request 80/20
    at step 500, while linear schedules through the same points request 50/50.
    ``total_steps`` bounds the plan; it does not stop iteration.

    Pass it as ``ScheduledMixtureWorkSource(schedule=plan)`` and give the
    pipeline the trainer's ``global_batch_size``. At start the plan is compiled
    to chunk rounds of ``chunk_size * canonical_replicas`` records, and each
    round mixes the average of the mixtures its steps request. Constant
    stretches therefore come out exactly, while a linear interpolation advances
    once per round, in a staircase.

    ``on_misaligned_breakpoint`` decides what happens to a breakpoint that falls
    inside a round. ``"split"`` (the default) ends that round early at the
    breakpoint, giving every lane a shorter chunk, and starts full rounds again
    from there, so no round mixes steps from both sides of a breakpoint.
    ``"warn"`` keeps every round full and averages the breakpoint over its
    round, logging a warning. ``"error"`` refuses to start and names the
    nearest aligned steps. :meth:`describe` shows where every breakpoint lands.

    Every pipeline operator must keep one record per source record
    (``OpTraits(preserves_records=True)``) and preserve cursor order.
    """

    def __init__(
        self,
        schedules: Mapping[str, _Schedule | float] | None = None,
        *,
        phases: _Phases | None = None,
        total_steps: int,
        on_misaligned_breakpoint: _MisalignedPolicy = "split",
    ) -> None:
        if on_misaligned_breakpoint not in _MISALIGNED_POLICIES:
            raise ValueError(
                f"on_misaligned_breakpoint must be one of {_MISALIGNED_POLICIES}, "
                f"got {on_misaligned_breakpoint!r}"
            )
        _validate_positive_int(total_steps, name="total_steps")
        curriculum = _build_curriculum(
            owner="StepMixturePlan", unit="step", schedules=schedules, phases=phases
        )
        for name, schedule in zip(curriculum.names, curriculum.schedules):
            last = _breakpoint_positions(schedule)[-1]
            # An interpolation may end exactly at total_steps; a phase cannot start there.
            if last > total_steps or (
                not isinstance(schedule, PiecewiseLinearSchedule)
                and last == total_steps
            ):
                raise ValueError(
                    f"StepMixturePlan breakpoint at step {last} for {name!r} is "
                    f"outside total_steps={total_steps}"
                )
        self._curriculum = curriculum
        self._total_steps = total_steps
        self._policy: _MisalignedPolicy = on_misaligned_breakpoint

    @property
    def total_steps(self) -> int:
        """Optimizer steps the plan covers."""
        return self._total_steps

    @property
    def on_misaligned_breakpoint(self) -> _MisalignedPolicy:
        """What compilation does with a breakpoint that falls inside a round."""
        return self._policy

    @property
    def component_names(self) -> tuple[str, ...]:
        """Dataset names in the plan."""
        return self._curriculum.names

    @property
    def peak_proportions(self) -> dict[str, float]:
        """Largest normalized proportion each component reaches at any step."""
        return dict(zip(self._curriculum.names, self._curriculum.peaks))

    def validate_for(self, components: Sequence[str]) -> None:
        """Raise unless the plan names exactly ``components``."""
        expected = set(components)
        configured = set(self.component_names)
        if configured != expected:
            raise ValueError(
                "StepMixturePlan components must match work source dataset names: "
                f"missing={sorted(expected - configured)}, "
                f"extra={sorted(configured - expected)}"
            )

    def describe(
        self, *, global_batch_size: int, chunk_size: int, canonical_replicas: int
    ) -> str:
        """Explain how the plan maps onto chunk rounds for this configuration."""
        _validate_positive_int(global_batch_size, name="global_batch_size")
        _validate_positive_int(chunk_size, name="chunk_size")
        _validate_positive_int(canonical_replicas, name="canonical_replicas")
        layout_args = {
            "samples_per_step": global_batch_size,
            "chunk_size": chunk_size,
            "canonical_replicas": canonical_replicas,
        }
        per_round = round_records(chunk_size, canonical_replicas)
        steps_per_round = Fraction(per_round, global_batch_size)
        lines = [
            f"One chunk round is chunk_size={chunk_size} x canonical_replicas="
            f"{canonical_replicas} = {per_round} records = "
            f"{float(steps_per_round):g} optimizer steps of {global_batch_size} "
            "records; the mixture changes once per round."
        ]
        if self._policy == "split":
            layout = self._layout(**layout_args)
            short = dict(layout.short_rounds())
            for step in self._breakpoint_steps():
                (chunk_round,) = layout.round_of(
                    np.asarray([step * global_batch_size], dtype=np.int64)
                ).tolist()
                if chunk_round - 1 in short:
                    lines.append(
                        f"  step {step}: splits chunk round {chunk_round - 1}, which "
                        f"ends early with {short[chunk_round - 1]} records per lane; "
                        f"round {chunk_round} starts here"
                    )
                else:
                    lines.append(
                        f"  step {step}: aligned (starts chunk round {chunk_round})"
                    )
        else:
            blended = {b.step: b for b in self._blended_boundaries(**layout_args)}
            rejected = self._policy == "error"
            for step in self._breakpoint_steps():
                if step in blended:
                    lines.append(f"  {blended[step].describe(rejected=rejected)}")
                else:
                    chunk_round = step * global_batch_size // per_round
                    lines.append(
                        f"  step {step}: aligned (starts chunk round {chunk_round})"
                    )
        if self._has_interpolation():
            lines.append(
                "Linear segments are averaged over each round they cover, so the "
                "mixture follows them once per round."
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible payload."""
        return {
            "type": "StepMixturePlan",
            "version": 1,
            "total_steps": self._total_steps,
            "on_misaligned_breakpoint": self._policy,
            **self._curriculum.to_payload(),
        }

    @classmethod
    def from_dict(cls, state: Mapping[str, Any]) -> StepMixturePlan:
        """Rebuild a plan from :meth:`to_dict` output."""
        payload = _check_payload_fields(
            state,
            "StepMixturePlan",
            required=("total_steps", "on_misaligned_breakpoint"),
        )
        form = "phases" if "phases" in payload else "schedules"
        if form == "schedules":
            serialized = payload["schedules"]
            if not isinstance(serialized, Mapping):
                raise TypeError(
                    f"StepMixturePlan schedules must be a mapping, got {serialized!r}"
                )
            inputs: dict[str, Any] = {
                "schedules": {
                    name: _schedule_from_dict(sub) for name, sub in serialized.items()
                }
            }
        else:
            inputs = {"phases": payload["phases"]}
        return cls(
            **inputs,
            total_steps=payload["total_steps"],
            on_misaligned_breakpoint=payload["on_misaligned_breakpoint"],
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StepMixturePlan):
            return NotImplemented
        return (
            self._curriculum == other._curriculum
            and self._total_steps == other._total_steps
            and self._policy == other._policy
        )

    __hash__: ClassVar[None] = None

    def __repr__(self) -> str:
        return f"StepMixturePlan.from_dict({self.to_dict()!r})"

    def _breakpoint_steps(self) -> tuple[int, ...]:
        return tuple(step for step in self._curriculum.breakpoints() if step > 0)

    def _has_interpolation(self) -> bool:
        return bool(self._curriculum.ranges)

    def _neighbours(self, step: int) -> tuple[int, int]:
        """Open bounds on moving ``step`` without passing its own components' breakpoints."""
        lower, upper = -1, self._total_steps
        ends_interpolations = True
        for schedule in self._curriculum.schedules:
            positions = _breakpoint_positions(schedule)
            index = bisect_left(positions, step)
            if index == len(positions) or positions[index] != step:
                continue
            if index:
                lower = max(lower, positions[index - 1])
            if index + 1 < len(positions):
                upper = min(upper, positions[index + 1])
                ends_interpolations = False
            elif not isinstance(schedule, PiecewiseLinearSchedule):
                ends_interpolations = False
        if ends_interpolations:
            # As the constructor allows, an interpolation's last breakpoint may
            # sit at total_steps.
            upper += 1
        return lower, upper

    def _blended_boundaries(
        self, *, samples_per_step: int, chunk_size: int, canonical_replicas: int
    ) -> tuple[_BlendedBoundary, ...]:
        """Breakpoints inside a full-size round, for ``"warn"`` and ``"error"``."""
        per_round = round_records(chunk_size, canonical_replicas)
        quantum = per_round // math.gcd(per_round, samples_per_step)
        blended = []
        for step in self._breakpoint_steps():
            chunk_round, offset = divmod(step * samples_per_step, per_round)
            if not offset:
                continue
            first = Fraction(chunk_round * per_round, samples_per_step)
            last = Fraction((chunk_round + 1) * per_round, samples_per_step)
            lower, upper = self._neighbours(step)
            before = step // quantum * quantum
            blended.append(
                _BlendedBoundary(
                    step=step,
                    first_step=math.floor(first),
                    last_step=math.ceil(last) - 1,
                    aligned_steps=tuple(
                        s for s in (before, before + quantum) if lower < s < upper
                    ),
                )
            )
        return tuple(blended)

    def _layout(
        self, *, samples_per_step: int, chunk_size: int, canonical_replicas: int
    ) -> RoundLayout:
        anchors = (
            [step * samples_per_step for step in self._breakpoint_steps()]
            if self._policy == "split"
            else []
        )
        return RoundLayout(
            round_records(chunk_size, canonical_replicas), canonical_replicas, anchors
        )

    def _compile(
        self, *, samples_per_step: int, chunk_size: int, canonical_replicas: int
    ) -> CompiledStepPlan:
        """Lay out the chunk rounds, then average the requested mixture over each."""
        if self._policy == "error":
            blended = self._blended_boundaries(
                samples_per_step=samples_per_step,
                chunk_size=chunk_size,
                canonical_replicas=canonical_replicas,
            )
            if blended:
                raise ValueError(
                    "StepMixturePlan: these breakpoints fall inside a chunk round. "
                    "Move them to an aligned step, or set on_misaligned_breakpoint "
                    "to 'split' or 'warn':" + _list_blended(blended, rejected=True)
                )
        layout = self._layout(
            samples_per_step=samples_per_step,
            chunk_size=chunk_size,
            canonical_replicas=canonical_replicas,
        )
        # Sorted, so the floating-point result depends only on the checkpoint
        # config, not on mapping order.
        names = tuple(sorted(self._curriculum.names))
        mixtures = average_rounds(
            names,
            layout,
            self._requested_pieces(names, samples_per_step, layout),
            samples_per_step=samples_per_step,
        )
        return CompiledStepPlan(layout, mixtures)

    def _requested_pieces(
        self, names: tuple[str, ...], samples_per_step: int, layout: RoundLayout
    ) -> Iterator[Pieces]:
        """The requested mixture over source records, piece by piece.

        A constant segment is one piece; a varying segment has one piece per
        step, normalized on its own because normalized ratios of independent
        interpolations are not linear. Each step gets exactly the mixture a
        :class:`MixtureSchedule` with the same inputs gives that position.
        """
        curriculum = self._curriculum
        order = [curriculum.names.index(name) for name in names]
        schedules = [curriculum.schedules[i] for i in order]

        def held(step: int) -> np.ndarray:
            return np.asarray(curriculum.mixture_at(step))[order]

        def piece(start: int, length: int, row: np.ndarray) -> Pieces:
            return Pieces(
                np.asarray([start], dtype=np.int64),
                np.asarray([length], dtype=np.int64),
                row[None, :],
            )

        steps = curriculum.breakpoints()
        for left, right in zip(steps, steps[1:]):
            if left in curriculum.held:
                yield piece(
                    left * samples_per_step,
                    (right - left) * samples_per_step,
                    held(left),
                )
                continue
            # The same clamp as _Curriculum.mixture_at, element by element.
            low, high = (np.asarray(end)[order] for end in curriculum.ranges[left])
            for begin in range(left, right, _STEP_BLOCK):
                block = np.arange(
                    begin, min(right, begin + _STEP_BLOCK), dtype=np.int64
                )
                raw = np.stack(
                    [_segment_values(s, left, block) for s in schedules], axis=1
                )
                # ``names`` is sorted, so this sums in curriculum.sum_order.
                totals = raw[:, 0].copy()
                with np.errstate(over="ignore"):
                    for column in range(1, raw.shape[1]):
                        totals += raw[:, column]
                invalid = ~np.isfinite(totals) | (totals <= 0.0)
                for i in np.flatnonzero(invalid):
                    # Retry just this row using the scalar endpoint arithmetic.
                    raw[i] = np.asarray(curriculum.normalized_at(int(block[i])))[order]
                    totals[i] = 1.0
                np.divide(raw, totals[:, None], out=raw)
                mixtures = np.clip(raw, low, high, out=raw)
                # Use the same precomputed endpoints as scalar queries. These
                # are the positions that establish the allocation bounds.
                for index in (0, -1):
                    endpoint = curriculum.endpoints.get(int(block[index]))
                    if endpoint is not None:
                        mixtures[index] = np.asarray(endpoint)[order]
                yield Pieces(
                    block * samples_per_step,
                    np.full(len(block), samples_per_step, dtype=np.int64),
                    mixtures,
                )
        # Hold the final mixture through the round it starts in and one more.
        start = steps[-1] * samples_per_step
        _, end = layout.bounds(layout.round_of(np.asarray([start], dtype=np.int64)))
        yield piece(start, int(end[0]) - start + layout.round_size, held(steps[-1]))

    def _checkpoint_config(
        self, *, samples_per_step: int, chunk_size: int, canonical_replicas: int
    ) -> dict[str, Any]:
        """The plan and the layout it compiles against, as checkpoints store them."""
        return {
            "plan": self.to_dict(),
            "samples_per_step": samples_per_step,
            "chunk_size": chunk_size,
            "canonical_replicas": canonical_replicas,
        }


@dataclass(frozen=True)
class _BlendedBoundary:
    step: int
    first_step: int
    last_step: int
    aligned_steps: tuple[int, ...]

    def describe(self, *, rejected: bool) -> str:
        if not self.aligned_steps:
            hint = "no nearby step is aligned; lower chunk_size to make one"
        elif len(self.aligned_steps) == 1:
            hint = f"the nearest aligned step is {self.aligned_steps[0]}"
        else:
            hint = (
                f"the nearest aligned steps are {self.aligned_steps[0]} and "
                f"{self.aligned_steps[1]}"
            )
        fate = (
            "rejected: it falls inside the round of steps"
            if rejected
            else "averaged over steps"
        )
        return f"step {self.step}: {fate} {self.first_step}-{self.last_step}; {hint}"


def _segment_values(schedule: _Schedule, left: int, steps: np.ndarray) -> np.ndarray:
    """Raw weights at ``steps``, which lie between merged breakpoints from ``left`` on.

    No breakpoint of ``schedule`` lies strictly inside the steps' segment, so
    one pair of breakpoints covers them all; the arithmetic is
    :meth:`PiecewiseLinearSchedule.value`'s, element by element.
    """
    if not isinstance(schedule, PiecewiseLinearSchedule):
        return np.full(len(steps), schedule.value(left))
    index = bisect_right(schedule._positions, left) - 1
    if index < 0 or index >= len(schedule.breakpoints) - 1:
        return np.full(len(steps), schedule.value(left))
    lo, lo_weight = schedule.breakpoints[index]
    hi, hi_weight = schedule.breakpoints[index + 1]
    if lo_weight == hi_weight:
        return np.full(len(steps), lo_weight)
    progress = (steps - lo) / (hi - lo)
    return (1.0 - progress) * lo_weight + progress * hi_weight
