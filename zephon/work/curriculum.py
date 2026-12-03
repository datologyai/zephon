# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Curriculum schedules that change mixture weights over training.

Schedules are evaluated per chunk round (``global_chunk_index //
canonical_replicas``): the chunks of one round, one per canonical lane, share a
mixture however the lanes are spread over workers and ranks.
"""

from __future__ import annotations

import math
import numbers
from bisect import bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, final

__all__ = [
    "ConstantSchedule",
    "MixtureSchedule",
    "PiecewiseConstantSchedule",
    "PiecewiseLinearSchedule",
]


def _validate_finite_nonnegative(value: float, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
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
    chunk rounds in a :class:`MixtureSchedule`.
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
    chunk rounds in a :class:`MixtureSchedule`.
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


@final
class MixtureSchedule:
    """Per-dataset weight schedules normalized together into a mixture.

    Each component is a :class:`ConstantSchedule`, :class:`PiecewiseConstantSchedule`
    or :class:`PiecewiseLinearSchedule`; plain numbers are wrapped in
    :class:`ConstantSchedule`. Positions are chunk rounds. Every position must
    have a positive total weight; this is checked on construction.
    """

    def __init__(self, schedules: Mapping[str, _Schedule | float]) -> None:
        if not schedules:
            raise ValueError("MixtureSchedule requires at least one component")
        parsed: dict[str, _Schedule] = {}
        for name, raw in schedules.items():
            if not isinstance(name, str):
                raise TypeError(
                    f"MixtureSchedule component names must be strings, got {name!r}"
                )
            if not name:
                raise ValueError("MixtureSchedule component names must be non-empty")
            if isinstance(raw, _SCHEDULE_TYPES):
                # Peak bounds, serialization and step-plan compilation all rely
                # on these exact piecewise-constant and piecewise-linear shapes.
                if type(raw) not in _SCHEDULE_TYPES:
                    raise TypeError(
                        f"MixtureSchedule component {name!r} is a "
                        + f"{type(raw).__name__}; subclasses of the built-in "
                        + "schedules are not supported"
                    )
                parsed[name] = raw
            elif isinstance(raw, numbers.Real) and not isinstance(raw, bool):
                parsed[name] = ConstantSchedule(raw)
            else:
                raise TypeError(
                    f"MixtureSchedule component {name!r} must be a number, "
                    "ConstantSchedule, PiecewiseConstantSchedule or PiecewiseLinearSchedule, "
                    f"got {type(raw).__name__}"
                )
        self._endpoints: dict[int, _Mixture] = {}
        self._schedules = parsed
        self._breakpoints = tuple(
            sorted({0}.union(*(_breakpoint_positions(s) for s in parsed.values())))
        )
        self._held, self._ranges, reached = self._scan_segments()
        self._peaks = {name: max(column) for name, column in zip(parsed, zip(*reached))}
        self._varies = any(not _same_mixture(m, reached[0]) for m in reached)

    @property
    def component_names(self) -> tuple[str, ...]:
        """Component names in insertion order."""
        return tuple(self._schedules)

    def weights_at(self, chunk_round: int) -> dict[str, float]:
        """Return the normalized mixture at ``chunk_round``."""
        return dict(zip(self._schedules, self._mixture_at(chunk_round)))

    def _mixture_at(self, position: int) -> tuple[float, ...]:
        segment = self._breakpoints[bisect_right(self._breakpoints, position) - 1]
        held = self._held.get(segment)
        if held is not None:
            return held
        endpoint = self._endpoints.get(position)
        if endpoint is not None:
            return endpoint
        # Each normalized weight is monotone across its segment, so it lies
        # between its values at the segment's ends. Clamping keeps rounding
        # from lifting a weight above max_weight() or moving one that is the
        # same at both ends.
        low, high = self._ranges[segment]
        weights = self._normalized_at(position, endpoint=False)
        return tuple(
            min(max(weight, lo), hi) for weight, lo, hi in zip(weights, low, high)
        )

    def _normalized_at(self, position: int, *, endpoint: bool = True) -> _Mixture:
        raw = tuple(schedule.value(position) for schedule in self._schedules.values())
        try:
            # fsum: plain float sum() rounds differently from Python 3.12 on.
            total = math.fsum(raw)
        except OverflowError:
            total = math.inf
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError(
                f"MixtureSchedule weights at position {position} must have a "
                f"positive finite total, got {total}"
            )
        if endpoint:
            # Construction visits each endpoint once. Reuse its exact share
            # for both peak bounds and later lookups at this position.
            weights = _normalized_shares(raw, total)
            self._endpoints[position] = weights
            return weights
        return tuple(weight / total for weight in raw)

    def max_weight(self, name: str) -> float:
        """Return the largest normalized weight ``name`` reaches."""
        return self._peaks[name]

    def _final_round(self) -> int:
        """The position from which the mixture no longer changes."""
        return self._breakpoints[-1]

    def _scan_segments(
        self,
    ) -> tuple[
        dict[int, _Mixture], dict[int, tuple[_Mixture, _Mixture]], list[_Mixture]
    ]:
        """Each segment's mixture at its ends, normalized once per position.

        Between breakpoints every raw weight is affine, so each normalized
        weight is monotone. A segment whose mixture is the same at both ends
        holds one mixture throughout; any other segment keeps the per-weight
        range its ends span. A linear or constant weight continues through the
        next breakpoint, so that breakpoint is the segment's far end; only a
        PiecewiseConstantSchedule jump needs the position before it. The total is
        affine on each segment too, so a positive total at every scanned
        position holds at every position. The segment after the last
        breakpoint never changes. A held segment with the same mixture as the
        held segment before it reuses that mixture, so rounding cannot make a
        mixture that holds across a breakpoint look like a change.

        Returns the held mixtures and the ranges, both by segment start, and
        the mixtures :meth:`_mixture_at` returns where any weight peaks: a
        varying segment's ends and every held mixture.
        """
        starts = self._breakpoints
        jumps = {
            position
            for schedule in self._schedules.values()
            if isinstance(schedule, PiecewiseConstantSchedule)
            for position in schedule._positions[1:]
        }
        firsts = [self._normalized_at(start) for start in starts]
        reached: list[_Mixture] = []
        held: dict[int, _Mixture] = {}
        ranges: dict[int, tuple[_Mixture, _Mixture]] = {}
        previous: _Mixture | None = None
        for index, (start, first) in enumerate(zip(starts, firsts)):
            last, before_jump = first, None
            if index + 1 < len(starts) and starts[index + 1] - 1 > start:
                end = starts[index + 1]
                if end in jumps:
                    before_jump = end - 1
                    last = self._normalized_at(before_jump)
                else:
                    last = firsts[index + 1]
            if not _same_mixture(first, last):
                ranges[start] = (
                    tuple(map(min, first, last)),
                    tuple(map(max, first, last)),
                )
                # A linear end is the next segment's start, reached there.
                reached.append(first)
                if before_jump is not None:
                    reached.append(last)
                previous = None
                continue
            if previous is not None and _same_mixture(previous, first):
                first = previous
            held[start] = previous = first
            reached.append(first)
        return held, ranges, reached

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible payload."""
        return {
            "type": "MixtureSchedule",
            "version": 1,
            "schedules": {
                name: schedule.to_dict() for name, schedule in self._schedules.items()
            },
        }

    @classmethod
    def from_dict(cls, state: Mapping[str, Any]) -> MixtureSchedule:
        """Rebuild a schedule from :meth:`to_dict` output."""
        payload = _payload(state, "MixtureSchedule", required=("version", "schedules"))
        version = payload["version"]
        # Exact type: True and 1.0 compare equal to 1.
        if type(version) is not int or version != 1:
            raise ValueError(
                f"Unsupported MixtureSchedule schema version {payload['version']!r}"
            )
        schedules = payload["schedules"]
        if not isinstance(schedules, Mapping):
            raise TypeError(
                f"MixtureSchedule schedules must be a mapping, got {schedules!r}"
            )
        return cls({name: _schedule_from_dict(sub) for name, sub in schedules.items()})
