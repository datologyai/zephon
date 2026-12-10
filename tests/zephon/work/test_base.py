# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

import math
from collections import Counter
from typing import Any

import pytest

from zephon.work.base import (
    ComponentOrder,
    MixtureReadConfig,
    MixtureReadMode,
    WorkChunk,
    WorkSource,
)

# ----------------------------
# Helpers
# ----------------------------


def make_ids(ds, shard, n, start=0):
    """Create n SampleIds starting at local id 'start'."""
    return [(ds, shard, i) for i in range(start, start + n)]


def flatten(dict_of_lists):
    return [x for xs in dict_of_lists.values() for x in xs]


def comp_of(sample_id, comps):
    for name, ids in comps.items():
        if sample_id in ids:
            return name
    raise AssertionError("sample_id not found in components")


def comp_seq(samples, comps):
    return [comp_of(s, comps) for s in samples]


def extract_sample_ids(tuples):
    """Extract sample_ids from (sample_id, component_name) tuples."""
    return [t[0] for t in tuples]


def extract_components(tuples):
    """Extract component names from (sample_id, component_name) tuples."""
    return [t[1] for t in tuples]


# ----------------------------
# Core invariants
# ----------------------------


@pytest.mark.parametrize(
    "mode", [MixtureReadMode.WEIGHTED_ROUND_ROBIN, MixtureReadMode.WEIGHTED_RANDOM]
)
@pytest.mark.parametrize("within", [ComponentOrder.AS_IS, ComponentOrder.SHUFFLE])
def test_emits_every_sample_exactly_once_across_modes_and_orders(mode, within):
    comps = {
        "A": make_ids(0, 0, 7),
        "B": make_ids(1, 0, 5),
        "C": make_ids(2, 0, 3),
        "D": [],  # empty should be ignored
    }
    chunk = WorkChunk(components=comps, seed=123)
    cfg = MixtureReadConfig(mode=mode, seed=123, within_component=within)
    out = list(chunk.iter_samples(cfg))
    sample_ids = extract_sample_ids(out)
    # no losses/dupes
    assert Counter(sample_ids) == Counter(flatten(comps))
    # length matches
    assert len(out) == sum(len(v) for v in comps.values())
    # Each tuple should have (sample_id, component_name)
    for sample_id, comp_name in out:
        assert comp_name in comps
        assert sample_id in comps[comp_name]


def test_single_component_all_modes_emit_all_once_and_ordering_behaviour():
    comps = {"A": make_ids(0, 0, 6)}
    chunk = WorkChunk(components=comps, seed=999)

    # WRR (default) with AS_IS -> identical to input
    cfg_wrr_as_is = MixtureReadConfig(
        MixtureReadMode.WEIGHTED_ROUND_ROBIN,
        seed=None,
        within_component=ComponentOrder.AS_IS,
    )
    out = list(chunk.iter_samples(cfg_wrr_as_is))
    sample_ids = extract_sample_ids(out)
    assert sample_ids == comps["A"]
    # All should be component "A"
    assert all(comp == "A" for _, comp in out)

    # WRR with SHUFFLE -> same multiset, deterministic for same seed
    cfg_wrr_shuf = MixtureReadConfig(
        MixtureReadMode.WEIGHTED_ROUND_ROBIN,
        seed=777,
        within_component=ComponentOrder.SHUFFLE,
    )
    out1 = list(chunk.iter_samples(cfg_wrr_shuf))
    out2 = list(WorkChunk(components=comps, seed=chunk.seed).iter_samples(cfg_wrr_shuf))
    assert Counter(extract_sample_ids(out1)) == Counter(comps["A"])
    assert out1 == out2

    # With different seed, different
    cfg_wrr_shuf2 = MixtureReadConfig(
        MixtureReadMode.WEIGHTED_ROUND_ROBIN,
        seed=1234,
        within_component=ComponentOrder.SHUFFLE,
    )
    out3 = list(chunk.iter_samples(cfg_wrr_shuf2))
    assert out3 != out1


@pytest.mark.parametrize(
    "mode", [MixtureReadMode.WEIGHTED_ROUND_ROBIN, MixtureReadMode.WEIGHTED_RANDOM]
)
def test_empty_chunk_emits_nothing(mode):
    chunk = WorkChunk(components={}, seed=42)
    cfg = MixtureReadConfig(mode=mode, seed=17, within_component=ComponentOrder.AS_IS)
    assert list(chunk.iter_samples(cfg)) == []
    assert list(chunk) == []  # __iter__ path


# ----------------------------
# Small hard-coded WRR sequences
# ----------------------------


def test_wrr_two_equal_components_alternate():
    # Equal sizes -> alternate starting with first component
    a = make_ids(0, 0, 2)
    b = make_ids(1, 0, 2)
    comps = {"A": a, "B": b}
    chunk = WorkChunk(components=comps)
    cfg = MixtureReadConfig(
        MixtureReadMode.WEIGHTED_ROUND_ROBIN,
        seed=None,
        within_component=ComponentOrder.AS_IS,
    )
    out = list(chunk.iter_samples(cfg))
    sample_ids = extract_sample_ids(out)
    comp_names = extract_components(out)
    assert sample_ids == [a[0], b[0], a[1], b[1]]
    assert comp_names == ["A", "B", "A", "B"]


def test_wrr_three_vs_one_simple_pattern():
    # Counts: A=3, B=1 -> should emit 3 A's and 1 B in a balanced pattern
    # Deficit-based SWRR produces: A, B, A, A
    # (A has highest initial deficit, then B catches up, then A dominates)
    a = make_ids(0, 0, 3)
    b = make_ids(1, 0, 1)
    comps = {"A": a, "B": b}
    chunk = WorkChunk(components=comps)
    cfg = MixtureReadConfig(
        MixtureReadMode.WEIGHTED_ROUND_ROBIN,
        seed=None,
        within_component=ComponentOrder.AS_IS,
    )
    out = list(chunk.iter_samples(cfg))
    sample_ids = extract_sample_ids(out)
    comp_names = extract_components(out)
    # Deficit-based SWRR order: A, B, A, A
    assert sample_ids == [a[0], b[0], a[1], a[2]]
    assert comp_names == ["A", "B", "A", "A"]


def test_wrr_two_one_one_pattern():
    # Counts: A=2, B=1, C=1 → expected schedule: A, B, C, A
    a = make_ids(0, 0, 2)
    b = make_ids(1, 0, 1)
    c = make_ids(2, 0, 1)
    comps = {"A": a, "B": b, "C": c}
    chunk = WorkChunk(components=comps)
    cfg = MixtureReadConfig(
        MixtureReadMode.WEIGHTED_ROUND_ROBIN,
        seed=None,
        within_component=ComponentOrder.AS_IS,
    )
    out = list(chunk.iter_samples(cfg))
    sample_ids = extract_sample_ids(out)
    comp_names = extract_components(out)
    assert sample_ids == [a[0], b[0], c[0], a[1]]
    assert comp_names == ["A", "B", "C", "A"]


# ----------------------------
# Weighted-random properties
# ----------------------------


def test_weighted_random_is_seed_deterministic_and_consumes_all():
    comps = {"A": make_ids(0, 0, 5), "B": make_ids(1, 0, 5)}
    cfg = MixtureReadConfig(
        MixtureReadMode.WEIGHTED_RANDOM,
        seed=12345,
        within_component=ComponentOrder.AS_IS,
    )

    out1 = list(WorkChunk(components=comps).iter_samples(cfg))
    out2 = list(WorkChunk(components=comps).iter_samples(cfg))
    assert out1 == out2
    # Every sample exactly once
    assert Counter(extract_sample_ids(out1)) == Counter(flatten(comps))


def test_weighted_random_different_seeds_change_order_most_of_the_time():
    comps = {"A": make_ids(0, 0, 8), "B": make_ids(1, 0, 8)}
    cfg1 = MixtureReadConfig(
        MixtureReadMode.WEIGHTED_RANDOM, seed=1, within_component=ComponentOrder.AS_IS
    )
    cfg2 = MixtureReadConfig(
        MixtureReadMode.WEIGHTED_RANDOM, seed=2, within_component=ComponentOrder.AS_IS
    )
    out1 = list(WorkChunk(components=comps).iter_samples(cfg1))
    out2 = list(WorkChunk(components=comps).iter_samples(cfg2))
    assert out1 != out2
    assert Counter(extract_sample_ids(out1)) == Counter(flatten(comps))
    assert Counter(extract_sample_ids(out2)) == Counter(flatten(comps))


# ----------------------------
# Within-component shuffle properties
# ----------------------------


def test_within_component_shuffle_uses_chunk_seed_when_config_seed_none():
    comps = {"A": make_ids(0, 0, 8), "B": make_ids(1, 0, 8)}
    c1 = WorkChunk(components=comps, seed=99)
    c2 = WorkChunk(components=comps, seed=99)

    cfg = MixtureReadConfig(
        mode=MixtureReadMode.WEIGHTED_ROUND_ROBIN,
        seed=None,  # falls back to chunk.seed
        within_component=ComponentOrder.SHUFFLE,
    )
    o1 = list(c1.iter_samples(cfg))
    o2 = list(c2.iter_samples(cfg))
    assert o1 == o2


def test_within_component_shuffle_changes_with_different_config_seed():
    comps = {"A": make_ids(0, 0, 8), "B": make_ids(1, 0, 8)}
    chunk = WorkChunk(components=comps, seed=99)

    cfg1 = MixtureReadConfig(
        MixtureReadMode.WEIGHTED_ROUND_ROBIN,
        seed=123,
        within_component=ComponentOrder.SHUFFLE,
    )
    cfg2 = MixtureReadConfig(
        MixtureReadMode.WEIGHTED_ROUND_ROBIN,
        seed=456,
        within_component=ComponentOrder.SHUFFLE,
    )
    o1 = list(chunk.iter_samples(cfg1))
    o2 = list(chunk.iter_samples(cfg2))
    assert o1 != o2


# ----------------------------
# materialize_order / precompute / sample_at
# ----------------------------


def test_materialize_order_matches_iter_and_caches():
    comps = {"A": make_ids(0, 0, 5), "B": make_ids(1, 0, 3)}
    chunk = WorkChunk(components=comps, seed=321)

    cfg = MixtureReadConfig(
        MixtureReadMode.WEIGHTED_ROUND_ROBIN,
        seed=None,
        within_component=ComponentOrder.AS_IS,
    )
    m1 = chunk.materialize_order(cfg)
    m2 = chunk.materialize_order(cfg)
    assert m1 == m2  # cache hit path gives same values
    assert list(chunk.iter_samples(cfg)) == m1


def test_iter_with_precompute_true_equals_materialize_order():
    comps = {"A": make_ids(0, 0, 4), "B": make_ids(1, 0, 2)}
    chunk = WorkChunk(components=comps, seed=7)
    cfg_pre = MixtureReadConfig(
        MixtureReadMode.WEIGHTED_ROUND_ROBIN,
        seed=None,
        precompute=True,
        within_component=ComponentOrder.AS_IS,
    )
    it_list = list(chunk.iter_samples(cfg_pre))

    cfg_mat = MixtureReadConfig(
        MixtureReadMode.WEIGHTED_ROUND_ROBIN,
        seed=chunk.seed,
        precompute=False,
        within_component=ComponentOrder.AS_IS,
    )
    mat_list = chunk.materialize_order(cfg_mat)

    assert it_list == mat_list
    assert Counter(extract_sample_ids(it_list)) == Counter(flatten(comps))


def test_sample_at_matches_materialized_sequence():
    comps = {"A": make_ids(0, 0, 3), "B": make_ids(1, 0, 2)}
    chunk = WorkChunk(components=comps, seed=42)
    cfg = MixtureReadConfig(
        MixtureReadMode.WEIGHTED_ROUND_ROBIN,
        seed=None,
        within_component=ComponentOrder.AS_IS,
    )
    mat = chunk.materialize_order(cfg)
    for i in range(len(mat)):
        assert chunk.sample_at(i, cfg) == mat[i]


# ----------------------------
# Mixture property sanity (derived from counts)
# ----------------------------


def test_mixture_from_counts_skips_empty_and_normalizes():
    comps = {"A": make_ids(0, 0, 3), "B": make_ids(1, 0, 1), "C": []}
    chunk = WorkChunk(components=comps)
    mix = chunk.mixture
    assert set(mix) == {"A", "B"}
    assert math.isclose(sum(mix.values()), 1.0, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(mix["A"], 3 / 4)
    assert math.isclose(mix["B"], 1 / 4)


# ----------------------------
# Robustness with empty components
# ----------------------------


def test_empty_components_are_ignored_in_iteration():
    comps = {"A": make_ids(0, 0, 3), "B": [], "C": make_ids(2, 0, 2)}
    chunk = WorkChunk(components=comps, seed=11)
    cfg = MixtureReadConfig(
        MixtureReadMode.WEIGHTED_ROUND_ROBIN,
        seed=None,
        within_component=ComponentOrder.AS_IS,
    )
    out = list(chunk.iter_samples(cfg))
    sample_ids = extract_sample_ids(out)
    assert Counter(sample_ids) == Counter(comps["A"] + comps["C"])
    # Only A and C appear in component sequence
    comp_names = extract_components(out)
    assert set(comp_names) <= {"A", "C"}


# ----------------------------
# WorkChunk.state_dict / from_state
# ----------------------------


def test_workchunk_state_dict_roundtrip_preserves_components_and_seed():
    comps = {"A": make_ids(0, 0, 3), "B": make_ids(1, 5, 2)}
    chunk = WorkChunk(components=comps, seed=42)

    state = chunk.state_dict()
    restored = WorkChunk.from_state(state)

    assert restored.seed == 42
    assert restored.components["A"] == comps["A"]
    assert restored.components["B"] == comps["B"]
    assert restored._component_order == chunk._component_order


def test_workchunk_state_dict_preserves_target_mixture_exactly():
    # Normalizing 1/6, 4/6, 1/6 again rounds each weight down by an ulp.
    chunk = WorkChunk(
        components={"A": make_ids(0, 0, 1)}, target_mixture={"A": 1, "B": 4, "C": 1}
    )
    restored = WorkChunk.from_state(chunk.state_dict())
    assert restored.target_mixture == chunk.target_mixture


def test_workchunk_state_dict_preserves_none_seed():
    chunk = WorkChunk(components={"A": make_ids(0, 0, 1)}, seed=None)
    state = chunk.state_dict()
    assert state["seed"] is None
    restored = WorkChunk.from_state(state)
    assert restored.seed is None


def test_workchunk_state_dict_uses_typed_schema_version():
    """state_dict always writes the current schema version: a plain chunk
    carries ``target_mixture: None``, a stamped chunk carries the target."""
    from zephon._internal.checkpoint import WORK_CHUNK_VERSION

    chunk = WorkChunk(components={"A": make_ids(0, 0, 1)}, seed=1)
    state = chunk.state_dict()
    assert state["version"] == WORK_CHUNK_VERSION == 3
    assert state["target_mixture"] is None

    targeted = WorkChunk(
        components={"A": make_ids(0, 0, 1)}, seed=1, target_mixture={"A": 1.0}
    )
    state = targeted.state_dict()
    assert state["version"] == 3
    assert state["target_mixture"] == {"A": 1.0}


def test_workchunk_from_state_rejects_bad_sample_id_length():
    bad_state = {
        "version": 1,
        "seed": 1,
        "components": [("A", [[0, 0]])],  # 2-tuple, not 3
        "component_order": ["A"],
        "total_samples": 1,
    }
    with pytest.raises(ValueError, match="Bad SampleId"):
        WorkChunk.from_state(bad_state)


def test_workchunk_from_state_honors_serialized_component_order():
    """Component order in the state dict drives iteration order on rebuild."""
    comps_in_order = {"A": make_ids(0, 0, 1), "B": make_ids(1, 0, 1)}
    chunk = WorkChunk(components=comps_in_order, seed=1)
    state = chunk.state_dict()

    # Flip the order in the serialized payload.
    state = dict(state)
    state["components"] = list(reversed(state["components"]))
    state["component_order"] = list(reversed(state["component_order"]))

    restored = WorkChunk.from_state(state)
    assert tuple(restored.components.keys()) == ("B", "A")


def test_workchunk_from_state_rejects_total_samples_mismatch():
    bad_state = {
        "version": 1,
        "components": [("A", [[0, 0, 1], [0, 0, 2]])],
        "component_order": ["A"],
        "total_samples": 99,  # disk says 99, components say 2
    }
    with pytest.raises(ValueError, match="total_samples mismatch"):
        WorkChunk.from_state(bad_state)


def test_workchunk_from_state_accepts_missing_total_samples():
    """Older checkpoints predating total_samples load without raising."""
    state = {
        "version": 1,
        "components": [("A", [[0, 0, 1]])],
        "component_order": ["A"],
    }
    restored = WorkChunk.from_state(state)
    assert len(restored) == 1


def test_workchunk_from_state_rejects_empty_payload():
    """An empty dict is corruption, not 'old format' — from_state must raise."""
    with pytest.raises(ValueError, match="components: missing"):
        WorkChunk.from_state({})


def test_workchunk_from_state_rejects_missing_components_key():
    """``components`` and ``component_order`` are always-written; absence is corruption."""
    state = {"version": 1, "seed": 7}
    with pytest.raises(ValueError) as exc_info:
        WorkChunk.from_state(state)
    msg = str(exc_info.value)
    assert "components: missing" in msg
    assert "component_order: missing" in msg


# ---------------------------------------------------------------------------
# WorkChunk.target_mixture (v2 state)
# ---------------------------------------------------------------------------


def test_workchunk_target_mixture_round_trip():
    chunk = WorkChunk(
        components={"A": make_ids(0, 0, 2), "B": make_ids(1, 0, 1)},
        seed=5,
        target_mixture={"A": 0.5, "B": 0.5},
    )
    state = chunk.state_dict()
    assert state["version"] == 3
    restored = WorkChunk.from_state(state)
    assert restored.target_mixture == {"A": 0.5, "B": 0.5}
    assert restored.components == chunk.components
    # The counted mixture stays composition-derived, unaffected by the target.
    assert restored.mixture == pytest.approx({"A": 2 / 3, "B": 1 / 3})


@pytest.mark.parametrize("bad", [{}, {"A": 0.0}, {"A": -1.0}])
def test_workchunk_rejects_invalid_target_mixture(bad):
    """target_mixture is validated at construction (non-empty, positive weights)."""
    with pytest.raises(ValueError):
        WorkChunk(components={"A": make_ids(0, 0, 1)}, seed=1, target_mixture=bad)


def test_workchunk_normalizes_target_mixture_at_construction():
    """A raw stamped target is normalized to ratios on the chunk, like `mixture`."""
    chunk = WorkChunk(
        components={"A": make_ids(0, 0, 1), "B": make_ids(1, 0, 1)},
        seed=1,
        target_mixture={"A": 3.0, "B": 1.0},
    )
    assert chunk.target_mixture == {"A": 0.75, "B": 0.25}


def test_workchunk_v1_state_restores_with_none_target():
    v1_state = {
        "version": 1,
        "seed": 1,
        "components": [("A", [[0, 0, 0]])],
        "component_order": ["A"],
        "total_samples": 1,
    }
    restored = WorkChunk.from_state(v1_state)
    assert restored.target_mixture is None


def test_workchunk_target_mixture_does_not_affect_iteration():
    comps = {"A": make_ids(0, 0, 4), "B": make_ids(1, 0, 4)}
    plain = WorkChunk(components=dict(comps), seed=3)
    targeted = WorkChunk(
        components=dict(comps), seed=3, target_mixture={"A": 0.9, "B": 0.1}
    )
    # Within-chunk interleave must keep using the counted composition.
    assert list(plain.iter_samples()) == list(targeted.iter_samples())


def test_workchunk_from_state_preserves_target_through_reorder():
    """component_order in the payload reorders components; the target rides along."""
    state = {
        "version": 2,
        "seed": 1,
        "components": [("B", [[1, 0, 0]]), ("A", [[0, 0, 0]])],
        "component_order": ["A", "B"],
        "total_samples": 2,
        "target_mixture": {"A": 0.7, "B": 0.3},
    }
    restored = WorkChunk.from_state(state)
    assert restored._component_order == ("A", "B")
    assert restored.target_mixture == {"A": 0.7, "B": 0.3}


def test_workchunk_sample_mode_state_dict_is_current_with_null_target():
    """Sample-weighted chunks use the current schema with ``target_mixture: None``."""
    chunk = WorkChunk(
        components={"A": make_ids(0, 0, 2), "B": make_ids(1, 0, 1)}, seed=9
    )
    assert chunk.target_mixture is None
    assert chunk.state_dict() == {
        "version": 3,
        "seed": 9,
        "components": [("A", [[0, 0, 0], [0, 0, 1]]), ("B", [[1, 0, 0]])],
        "component_order": ["A", "B"],
        "total_samples": 3,
        "target_mixture": None,
        "source_exhausted": [],
    }


# ---------------------------------------------------------------------------
# WorkSource token-priming protocol (default no-op)
# ---------------------------------------------------------------------------


def test_workchunk_source_exhaustion_round_trip() -> None:
    chunk = WorkChunk(
        components={"A": make_ids(0, 0, 2)},
        source_exhausted=("A", "absent"),
        target_mixture={"A": 0.5, "absent": 0.5},
    )
    restored = WorkChunk.from_state(chunk.state_dict())
    assert restored.source_exhausted == ("A", "absent")
    assert list(restored) == list(chunk)
    assert restored.target_mixture == chunk.target_mixture


@pytest.mark.parametrize("version", [1, 2])
def test_old_chunks_restore_without_source_exhaustion(version: int) -> None:
    chunk = WorkChunk(components={"A": make_ids(0, 0, 1)}, target_mixture={"A": 1.0})
    state = chunk.state_dict()
    state["version"] = version
    del state["source_exhausted"]
    if version == 1:
        del state["target_mixture"]
    restored = WorkChunk.from_state(state)
    assert restored.source_exhausted == ()
    assert restored.components == chunk.components
    assert restored.target_mixture == (None if version == 1 else {"A": 1.0})


@pytest.mark.parametrize(
    "bad", [None, "A", [0], ["", "A"], [None], ["A", "A"], ["B", "A"]]
)
def test_workchunk_rejects_corrupt_exhaustion_stamp(bad: Any) -> None:
    state = WorkChunk(components={"A": make_ids(0, 0, 1)}).state_dict()
    state["source_exhausted"] = bad
    with pytest.raises(ValueError, match="source_exhausted"):
        WorkChunk.from_state(state)


def test_current_workchunk_requires_exhaustion_stamp() -> None:
    state = WorkChunk(components={"A": make_ids(0, 0, 1)}).state_dict()
    del state["source_exhausted"]
    with pytest.raises(ValueError, match="source_exhausted"):
        WorkChunk.from_state(state)


@pytest.mark.parametrize(
    "bad", [None, "A", [0], ["", "A"], [None], ["A", "A"], ["A", 0]]
)
def test_workchunk_rejects_invalid_exhaustion_at_construction(bad: Any) -> None:
    with pytest.raises(ValueError, match="source_exhausted"):
        WorkChunk(components={}, source_exhausted=bad)


def test_workchunk_canonicalizes_exhaustion_at_construction() -> None:
    chunk = WorkChunk(components={}, source_exhausted=["z", "a"])  # type: ignore[arg-type]
    assert chunk.source_exhausted == ("a", "z")
    assert WorkChunk.from_state(chunk.state_dict()).source_exhausted == ("a", "z")


class _PlainWorkSource(WorkSource):
    def next_chunk(self) -> WorkChunk | None:
        return None


def test_worksource_requires_token_priming_defaults_false():
    ws = _PlainWorkSource()
    assert ws.requires_token_priming is False
    assert ws._priming_may_start_workers is False


def test_worksource_prime_is_a_noop_accepting_keyword_context():
    ws = _PlainWorkSource()
    assert ws.prime(io_options=None, counting_spec=None) is None
    assert ws.prime() is None


def test_worksource_continuation_policy_defaults_empty() -> None:
    assert WorkSource().continues_after_exhaustion() == frozenset()


def test_checkpoint_canonicalizes_reassigned_exhaustion_stamp() -> None:
    chunk = WorkChunk(components={})
    chunk.source_exhausted = ("z", "a")
    assert WorkChunk.from_state(chunk.state_dict()).source_exhausted == ("a", "z")
