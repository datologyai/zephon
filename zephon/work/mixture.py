# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Utilities for validating and normalising mixture specifications."""

import math
import numbers
from collections.abc import ItemsView, Iterator
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
from functools import cached_property
from typing import Any, Iterable, Mapping


def _validate_weights(
    weights: Any, *, owner: str, allow_zero: bool
) -> dict[str, float]:
    """Check a mixture's component names and raw weights.

    Weights are relative and need not sum to 1. With ``allow_zero`` a weight
    may be 0 (the component sits out); at least one must be positive.
    """
    if not isinstance(weights, Mapping):
        raise TypeError(f"{owner} weights must be a mapping, got {weights!r}")
    if not weights:
        raise ValueError(f"{owner} must contain at least one component")
    parsed: dict[str, float] = {}
    for name, raw in weights.items():
        if not isinstance(name, str):
            raise TypeError(f"{owner} component names must be strings, got {name!r}")
        if not name:
            raise ValueError(f"{owner} component names must be non-empty")
        # Decimal is not a numbers.Real, but fixed mixtures have always taken it.
        if isinstance(raw, bool) or not isinstance(raw, (numbers.Real, Decimal)):
            raise TypeError(
                f"{owner} weight for component '{name}' must be a number, got {raw!r}"
            )
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"{owner} weight for component '{name}' must be finite")
        if value < 0.0 or (value == 0.0 and not allow_zero):
            requirement = "non-negative" if allow_zero else "positive"
            raise ValueError(
                f"{owner} weight for component '{name}' must be {requirement}"
            )
        parsed[name] = value
    if not any(value > 0.0 for value in parsed.values()):
        raise ValueError(f"{owner} weights must sum to more than zero")
    return parsed


class _ReadOnlyWeights(Mapping[str, float]):
    """Owned raw weights. dataclasses.asdict() deep-copies these to a plain dict."""

    __slots__ = ("_values",)

    def __init__(self, weights: Mapping[str, float]) -> None:
        self._values = dict(weights)

    def __getitem__(self, key: str) -> float:
        return self._values[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def items(self) -> ItemsView[str, float]:
        return self._values.items()

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return repr(self._values)

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, float]:
        return deepcopy(self._values, memo)


@dataclass(frozen=True)
class MixtureSpec:
    """Mixture weight specification with shared validation/normalisation logic."""

    weights: Mapping[str, float]

    def __post_init__(self) -> None:
        if isinstance(self.weights, Mapping):
            # Keep the weights as validated: no later change, to the caller's
            # mapping or to this one, may reach a spec that already reported
            # its mixture.
            object.__setattr__(self, "weights", _ReadOnlyWeights(self.weights))
        # Eagerly validate so bad specs fail on construction, not on first use.
        # This also populates the cached_property once.
        _ = self._normalized

    def __reduce__(self) -> "tuple[type[MixtureSpec], tuple[dict[str, float]]]":
        # Rebuild the read-only snapshot and its derived cache together.
        return (type(self), (dict(self.weights),))

    def validate_for(self, components: Iterable[str]) -> None:
        """Ensure this mixture matches the provided component names exactly."""
        ordered = list(components)
        normalized = self._normalized

        missing = [name for name in ordered if name not in normalized]
        if missing:
            raise ValueError(
                "MixtureSpec missing weights for components: " + ", ".join(missing)
            )

        component_set = set(ordered)
        extra = [name for name in normalized if name not in component_set]
        if extra:
            raise ValueError(
                "MixtureSpec contains unknown components: " + ", ".join(extra)
            )

    def normalized_for(self, components: Iterable[str]) -> dict[str, float]:
        """Return normalised weights ordered according to ``components``."""
        normalized = self._normalized
        ordered = list(components)
        missing = [name for name in ordered if name not in normalized]
        if missing:
            raise ValueError(
                "MixtureSpec missing weights for components: " + ", ".join(missing)
            )
        return {name: normalized[name] for name in ordered}

    @property
    def normalized(self) -> dict[str, float]:
        """Return an independent copy of the normalized weights."""
        return self._normalized.copy()

    @cached_property
    def _normalized(self) -> dict[str, float]:
        normalized = _validate_weights(
            self.weights, owner="MixtureSpec", allow_zero=False
        )
        # Left to right, as fixed mixtures always have: sum() compensates from
        # Python 3.12 on, and any other order moves existing weights by an ulp.
        total = 0.0
        for value in normalized.values():
            total += value
        return {name: value / total for name, value in normalized.items()}


__all__ = ["MixtureSpec"]
