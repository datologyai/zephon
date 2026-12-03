from __future__ import annotations

import pickle
from dataclasses import asdict
from decimal import Decimal

import pytest

from zephon.work.mixture import MixtureSpec


def test_normalized_preserves_insertion_order_and_returns_a_snapshot() -> None:
    spec = MixtureSpec({"beta": 2, "alpha": 1})

    first = spec.normalized
    assert list(first.keys()) == ["beta", "alpha"]
    assert first["beta"] == pytest.approx(2 / 3)
    assert first["alpha"] == pytest.approx(1 / 3)

    first.clear()
    assert spec.normalized == {"beta": 2 / 3, "alpha": 1 / 3}
    assert pickle.loads(pickle.dumps(spec)).normalized == spec.normalized


def test_validate_for_missing_component_raises() -> None:
    spec = MixtureSpec({"alpha": 1.0})
    with pytest.raises(
        ValueError, match="MixtureSpec missing weights for components: beta"
    ):
        spec.validate_for(["alpha", "beta"])


def test_validate_for_extra_component_raises() -> None:
    spec = MixtureSpec({"alpha": 1.0, "beta": 2.0})
    with pytest.raises(
        ValueError, match="MixtureSpec contains unknown components: beta"
    ):
        spec.validate_for(["alpha"])


def test_normalized_for_follows_component_order() -> None:
    spec = MixtureSpec({"alpha": 1, "beta": 3})
    ordered = spec.normalized_for(["beta", "alpha"])
    assert list(ordered.keys()) == ["beta", "alpha"]
    assert ordered["beta"] == pytest.approx(0.75)
    assert ordered["alpha"] == pytest.approx(0.25)


def test_normalized_for_missing_component_raises() -> None:
    spec = MixtureSpec({"alpha": 1})
    with pytest.raises(
        ValueError, match="MixtureSpec missing weights for components: beta"
    ):
        spec.normalized_for(["alpha", "beta"])


def test_non_positive_weights_raise() -> None:
    with pytest.raises(
        ValueError, match="MixtureSpec weight for component 'alpha' must be positive"
    ):
        MixtureSpec({"alpha": 0.0})
    with pytest.raises(
        ValueError, match="MixtureSpec weight for component 'beta' must be positive"
    ):
        MixtureSpec({"beta": -1})


def test_empty_weights_raise() -> None:
    with pytest.raises(
        ValueError, match="MixtureSpec must contain at least one component"
    ):
        MixtureSpec({})


def test_decimal_weights_are_accepted() -> None:
    spec = MixtureSpec({"alpha": Decimal("1"), "beta": Decimal("3")})
    assert spec.normalized == {"alpha": 0.25, "beta": 0.75}


def test_spec_keeps_the_weights_it_validated() -> None:
    raw = {"alpha": 1, "beta": 1}
    spec = MixtureSpec(raw)
    raw["alpha"] = 9
    assert spec.weights == {"alpha": 1, "beta": 1}
    assert spec.normalized == {"alpha": 0.5, "beta": 0.5}


def test_asdict_returns_an_independent_plain_dict_of_raw_weights() -> None:
    spec = MixtureSpec({"a": 2, "b": 3})
    state = asdict(spec)
    assert state == {"weights": {"a": 2, "b": 3}}
    assert type(state["weights"]) is dict
    state["weights"]["a"] = 9
    assert spec.weights["a"] == 2
