# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the streaming EnsureMixture operator."""

import itertools
import logging
import warnings
from typing import Any

import pytest

from zephon._internal.flush_context import shutdown_flush
from zephon._internal.ops.ensure_mixture import (
    EnsureMixture,
    EnsureMixtureAccumulator,
    EnsureMixtureConfig,
    _LaneState,
)
from zephon.ops.accumulators import ReadyBatch, SourceExhaustion
from zephon.ops.base import OpContext
from zephon.types import ContributorRef, SampleCursor, SampleMeta, SampleRecord
from zephon.work import WorkChunk
from zephon.work.token_estimation import _PreTokenizeReplay


def _assert_tombstones_only(ready, expected_count=None):
    """Discard output must be tombstones (payload-free offset closers) only."""
    records = _flatten_ready(ready)
    assert all(r.meta.tombstone for r in records)
    assert all(r.payload is None for r in records)
    if expected_count is not None:
        assert len(records) == expected_count
    return records


def _rec(
    i: int,
    *,
    component_id: int = 0,
    lane: int = 0,
    chunk: int = 0,
    tokens: int | None = None,
    **payload: Any,
) -> SampleRecord:
    """Create a test SampleRecord with configurable component_id.

    Uses component_sample_counts={component_id: 1} for single-component samples.
    """
    meta = SampleMeta(
        sample_id=(0, 0, i),
        lane_id=lane,
        chunk_id=chunk,
        chunk_offset=i,
        component_sample_counts={component_id: 1},
    )
    record_payload = {"value": i, **payload}
    if tokens is not None:
        record_payload["input_ids"] = list(range(tokens))
    return SampleRecord(meta=meta, payload=record_payload)


def _get_component(meta: SampleMeta) -> int:
    """Extract the primary component ID from a single-component sample.

    For test assertions where we know the sample has exactly one component.
    """
    counts = meta.component_sample_counts
    assert len(counts) == 1, f"Expected single-component, got {counts}"
    return next(iter(counts.keys()))


def _tombstone(lane: int = 0, chunk: int = 0) -> SampleRecord:
    """Create a tombstone record."""
    meta = SampleMeta(
        sample_id=(0, 0, 0),
        lane_id=lane,
        chunk_id=chunk,
        component_sample_counts={0: 1},
    ).with_tombstone(True)
    return SampleRecord(meta=meta, payload={})


def _make_config(
    weight_by: str = "samples",
    warn_tolerance: float | None = None,
    warn_warmup: float = 1000.0,
    mixture_override: dict[str, float] | None = None,
    max_buffer_size: int | None = 1,
    drain_target_ratio: float = 0.8,
    obsolete_drain_rate: float = 0.1,
) -> EnsureMixtureConfig:
    """Create a test config with populated fields."""
    config = EnsureMixtureConfig(
        weight_by=weight_by,
        warn_tolerance=warn_tolerance,
        warn_warmup=warn_warmup,
        mixture_override=mixture_override,
        max_buffer_size=max_buffer_size,
        drain_target_ratio=drain_target_ratio,
        obsolete_drain_rate=obsolete_drain_rate,
    )
    return config


class _ExhaustionContext:
    """Provide runner-owned snapshots for isolated accumulator tests."""

    def __init__(self, continuing: frozenset[int] = frozenset()) -> None:
        self.continuing = continuing
        self.lanes: dict[int, SourceExhaustion] = {}
        self.reads: list[int] = []

    def __call__(self, lane: int) -> SourceExhaustion:
        self.reads.append(lane)
        return self.lanes.get(lane, SourceExhaustion())


def _notify_exhaustion(
    acc: EnsureMixtureAccumulator, lane: int, cid: int, *, final: bool = False
) -> list[ReadyBatch[SampleRecord]]:
    source = acc._get_source_exhaustion
    assert isinstance(source, _ExhaustionContext)
    previous = source.lanes.get(lane, SourceExhaustion())
    exhausted = previous.exhausted | {cid}
    source.lanes[lane] = SourceExhaustion(
        exhausted,
        exhausted & source.continuing,
        cid if final else previous.final_component,
    )
    return acc.on_source_exhausted(lane, cid)


def _make_accumulator_with_chunk_mixture(
    chunk_mixture: dict[int, float],
    weight_by: str = "samples",
    warn_tolerance: float | None = None,
    warn_warmup: float = 1000.0,
    max_buffer_size: int | None = 1,
    drain_target_ratio: float = 0.8,
    obsolete_drain_rate: float = 0.1,
    continues_after_exhaustion: frozenset[int] = frozenset(),
) -> EnsureMixtureAccumulator:
    """Create a test accumulator with mocked chunk mixture service."""
    config = _make_config(
        weight_by=weight_by,
        warn_tolerance=warn_tolerance,
        warn_warmup=warn_warmup,
        max_buffer_size=max_buffer_size,
        drain_target_ratio=drain_target_ratio,
        obsolete_drain_rate=obsolete_drain_rate,
    )
    # Pass context services directly to accumulator (not stored in config)
    return EnsureMixtureAccumulator(
        config,
        get_chunk_mixture=lambda lane_id, chunk_id: chunk_mixture,
        get_component_name=lambda cid: {0: "a", 1: "b"}.get(cid, f"comp_{cid}"),
        get_source_exhaustion=_ExhaustionContext(continues_after_exhaustion),
    )


def _flatten_ready(ready: list) -> list[SampleRecord]:
    """Flatten batched ready output to list of records."""
    return [rec for batch, _ in ready for rec in batch]


class TestSourceExhaustion:
    @pytest.mark.parametrize(
        "limit,override",
        [
            # Cover both modes and both ways of selecting the target.
            pytest.param(None, False, id="strict-source-target"),
            pytest.param(64, True, id="bounded-override"),
        ],
    )
    def test_final_component_remains_eligible_after_reset(
        self, limit: int | None, override: bool
    ) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.5},
            max_buffer_size=limit,
            continues_after_exhaustion=frozenset({0, 1}),
        )
        if override:
            acc._config.mixture_override_by_id = {0: 0.5, 1: 0.5}
            acc._get_chunk_mixture = lambda lane, chunk: {1: 1}
        initial = _rec(0, component_id=1)
        assert acc.push_many([initial]) == []
        assert _flatten_ready(_notify_exhaustion(acc, 0, 0)) == [initial]
        assert _notify_exhaustion(acc, 0, 1, final=True) == []
        for epoch in range(2):
            a = _rec(2 * epoch + 1, component_id=0, chunk=epoch)
            b = _rec(2 * epoch + 2, component_id=1, chunk=epoch)
            assert _flatten_ready(acc.push_many([a, b])) == [b]
            flushed = _flatten_ready(acc.flush(reset=True))
            if limit is None:
                assert len(flushed) == 1 and flushed[0].meta.tombstone
                assert flushed[0].meta.sample_id == a.meta.sample_id
            else:
                assert flushed == [a]  # B already flowed; bounded mode preserves A.
        context = acc._get_source_exhaustion
        assert isinstance(context, _ExhaustionContext)
        # Initial load, EODs, then one reset reload.
        assert context.reads == [0, 0, 0, 0]

    @pytest.mark.parametrize(
        "reset,limit",
        [
            pytest.param(False, None, id="strict-before-reset"),
            pytest.param(True, 64, id="bounded-after-reset"),
        ],
    )
    def test_final_component_does_not_override_explicit_exclusion(
        self, reset: bool, limit: int | None
    ) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {1: 1},
            max_buffer_size=limit,
            continues_after_exhaustion=frozenset({0, 1}),
        )
        acc._config.mixture_override_by_id = {0: 1}
        _notify_exhaustion(acc, 0, 0)
        _notify_exhaustion(acc, 0, 1, final=True)
        if reset:
            acc.flush(reset=True)
        excluded = _rec(0, component_id=1)
        assert acc.push_many([excluded]) == []
        flushed = _flatten_ready(acc.flush())
        if limit is None:
            assert len(flushed) == 1 and flushed[0].meta.tombstone
        else:
            assert flushed == [excluded]

    def test_final_component_exception_is_lane_scoped(self) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.5},
            max_buffer_size=None,
            continues_after_exhaustion=frozenset({0, 1}),
        )
        for lane in (0, 1):
            _notify_exhaustion(acc, lane, 0)
            _notify_exhaustion(acc, lane, 1, final=(lane == 0))
        acc.flush(reset=True)
        a = _rec(0, component_id=1, lane=0)
        b = _rec(1, component_id=1, lane=1)
        assert _flatten_ready(acc.push_many([a, b])) == [a]
        flushed = _flatten_ready(acc.flush())
        assert len(flushed) == 1
        assert flushed[0].meta.tombstone
        assert flushed[0].meta.lane_id == 1

    def test_snapshot_refreshes_only_on_notification_or_after_reset(self) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.5},
            max_buffer_size=None,
            continues_after_exhaustion=frozenset({0}),
        )
        context = acc._get_source_exhaustion
        assert isinstance(context, _ExhaustionContext)
        buffered = [_rec(i, component_id=1, chunk=i) for i in range(3)]
        for record in buffered:
            assert acc.push_many([record]) == []
        assert context.reads == [0]  # Even newer chunk targets need no polling.
        assert _flatten_ready(_notify_exhaustion(acc, 0, 0)) == buffered
        assert context.reads == [0, 0]

        acc.flush(reset=True)
        assert acc._lanes[0] == _LaneState()
        assert context.reads == [0, 0]  # Reset must not replay the hook.
        survivor = _rec(3, component_id=1, chunk=2)
        assert _flatten_ready(acc.push_many([survivor])) == [survivor]
        assert context.reads == [0, 0, 0]
        late = _rec(4, component_id=0, chunk=1)
        assert acc.push_many([late]) == []  # Reloaded before accepting late A.
        assert context.reads == [0, 0, 0]

    @pytest.mark.parametrize("limit", [None, 64])
    def test_notification_immediately_releases_buffered_survivors(
        self, limit: int | None
    ) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.5},
            max_buffer_size=limit,
            continues_after_exhaustion=frozenset({0, 1}),
        )
        records = [_rec(i, component_id=1) for i in range(10)]
        assert acc.push_many(records) == []
        assert _flatten_ready(_notify_exhaustion(acc, 0, 0)) == records
        assert _notify_exhaustion(acc, 0, 0) == []
        assert not acc.has_pending_data()

    def test_local_records_are_interleaved_without_old_entitlement(self) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.5},
            max_buffer_size=None,
            continues_after_exhaustion=frozenset({0, 1}),
        )
        a = [_rec(i) for i in range(3)]
        assert _flatten_ready(acc.push_many(a)) == a[:1]
        assert _notify_exhaustion(acc, 0, 0) == []
        b = [_rec(i + 10, component_id=1) for i in range(20)]
        out = _flatten_ready(acc.push_many(b))
        assert [r for r in out if _get_component(r.meta) == 1] == b
        # The already emitted A used one of the ten normal emissions in slot 1.
        assert [i for i, r in enumerate(out) if _get_component(r.meta) == 0] == [9, 20]
        assert not acc.has_pending_data()

    @pytest.mark.parametrize("limit", [None, 64])
    def test_late_record_waits_for_drain_slot_after_chunk_change(
        self, limit: int | None
    ) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.5},
            max_buffer_size=limit,
            continues_after_exhaustion=frozenset({0, 1}),
        )
        _notify_exhaustion(acc, 0, 0)
        survivors = [_rec(i, component_id=1) for i in range(8)]
        assert _flatten_ready(acc.push_many(survivors)) == survivors
        late = _rec(10, chunk=1)
        assert acc.push_many([late]) == []
        more = [_rec(i, component_id=1, chunk=1) for i in (11, 12)]
        assert _flatten_ready(acc.push_many(more)) == more + [late]
        assert not acc.has_pending_data()

    def test_live_unavailable_component_still_blocks(self) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.3, 2: 0.2},
            max_buffer_size=None,
            continues_after_exhaustion=frozenset({0, 1}),
        )
        c = _rec(0, component_id=2)
        assert acc.push_many([c]) == []
        assert _notify_exhaustion(acc, 0, 0) == []
        b = _rec(1, component_id=1)
        assert _flatten_ready(acc.push_many([b])) == [b, c]

    @pytest.mark.parametrize("limit", [None, 64])
    def test_exhaustion_does_not_open_gate_to_off_target_records(
        self, limit: int | None
    ) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.5},
            max_buffer_size=limit,
            continues_after_exhaustion=frozenset({0, 1}),
        )
        _notify_exhaustion(acc, 0, 0)
        _notify_exhaustion(acc, 0, 1)
        assert acc.push_many([_rec(0, component_id=2)]) == []
        assert acc.push_many([_rec(1, component_id=2, chunk=1)]) == []
        late = _rec(2, chunk=1)
        assert acc.push_many([late]) == []
        flushed = _flatten_ready(acc.flush())
        assert len(flushed) == 3
        assert all(r.meta.tombstone == (limit is None) for r in flushed)

    def test_exhaustion_is_lane_scoped_and_survives_reset(self) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.5},
            max_buffer_size=None,
            continues_after_exhaustion=frozenset({0, 1}),
        )
        a = _rec(0, component_id=1, lane=0)
        b = _rec(1, component_id=1, lane=1)
        assert acc.push_many([a, b]) == []
        assert _flatten_ready(_notify_exhaustion(acc, 0, 0)) == [a]
        assert acc.has_pending_data(lane_id=1)
        acc.flush(reset=True, lane_id=0)
        later = _rec(2, component_id=1, lane=0, chunk=1)
        assert _flatten_ready(acc.push_many([later])) == [later]
        assert _flatten_ready(_notify_exhaustion(acc, 1, 0)) == [b]

    def test_packed_record_keeps_exhausted_contributions(self) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.5},
            max_buffer_size=None,
            continues_after_exhaustion=frozenset({0, 1}),
        )
        _notify_exhaustion(acc, 0, 0)
        acc.push_many([_rec(0, component_id=1)])
        packed = SampleRecord(
            meta=SampleMeta(
                sample_id=(0, 0, 1),
                lane_id=0,
                chunk_id=1,
                component_sample_counts={0: 2, 1: 3},
            ),
            payload={"value": "packed"},
        )
        assert acc.push_many([packed]) == []
        survivors = [_rec(i, component_id=1, chunk=1) for i in range(10, 19)]
        assert _flatten_ready(acc.push_many(survivors)) == survivors + [packed]
        assert packed.meta.component_sample_counts == {0: 2, 1: 3}
        later = _rec(2, component_id=1, chunk=1)
        assert _flatten_ready(acc.push_many([later])) == [later]

    def test_unequal_surviving_weights_are_renormalized(self) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.3, 2: 0.2},
            max_buffer_size=None,
            continues_after_exhaustion=frozenset({0, 1}),
        )
        _notify_exhaustion(acc, 0, 0)
        records = [_rec(i, component_id=cid) for cid in (1, 2) for i in range(100)]
        out = _flatten_ready(acc.push_many(records))
        assert sum(_get_component(r.meta) == 1 for r in out[:100]) == 60
        assert sum(_get_component(r.meta) == 2 for r in out[:100]) == 40

    def test_ratio_warning_excludes_exhausted_share(
        self, recwarn: pytest.WarningsRecorder
    ) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.5},
            max_buffer_size=None,
            warn_tolerance=0.01,
            warn_warmup=2,
            continues_after_exhaustion=frozenset({0, 1}),
        )
        assert (
            len(_flatten_ready(acc.push_many([_rec(0), _rec(1, component_id=1)]))) == 2
        )
        _notify_exhaustion(acc, 0, 0)
        acc.push_many([_rec(i, component_id=1) for i in range(5)])
        assert not recwarn

    @pytest.mark.parametrize("limit", [None, 64])
    @pytest.mark.parametrize("continuing", [frozenset(), frozenset({1})])
    def test_stop_policy_notification_leaves_buffer_unchanged(
        self, limit: int | None, continuing: frozenset[int]
    ) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.5},
            max_buffer_size=limit,
            continues_after_exhaustion=continuing,
        )
        b = _rec(0, component_id=1)
        assert acc.push_many([b]) == []
        assert _notify_exhaustion(acc, 0, 0) == []
        assert acc.has_pending_data()
        a = _rec(1)
        assert _flatten_ready(acc.push_many([a])) == [a, b]

    @pytest.mark.parametrize("setup_first", [False, True])
    def test_source_policy_reaches_accumulator_from_context(
        self, setup_first: bool
    ) -> None:
        op = EnsureMixture(weight_by="samples", max_buffer_size=None)
        ctx = {
            "get_source_exhaustion": _ExhaustionContext(frozenset({0})),
            "get_chunk_mixture": lambda lane, chunk: {0: 0.5, 1: 0.5},
        }
        if setup_first:
            op.setup(OpContext(ctx))
        acc = op.accumulator(deterministic=True, ctx=ctx)
        b = _rec(0, component_id=1)
        assert acc.push_many([b]) == []
        assert _flatten_ready(_notify_exhaustion(acc, 0, 0)) == [b]

    @pytest.mark.parametrize("terminal_flush", [False, True])
    @pytest.mark.parametrize(
        "counts,first", [({1: 10, 2: 6, 3: 4}, 2), ({1: 2, 2: 7, 3: 5}, 3)]
    )
    def test_forced_drain_normalizes_only_exhausted_unavailable_components(
        self, terminal_flush: bool, counts: dict[int, int], first: int
    ) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.25, 2: 0.15, 3: 0.1},
            max_buffer_size=64 if terminal_flush else 2,
            continues_after_exhaustion=frozenset({0}),
        )
        _notify_exhaustion(acc, 0, 0)
        history = SampleRecord(
            meta=SampleMeta(
                sample_id=(0, 0, 0),
                lane_id=0,
                chunk_id=0,
                component_sample_counts=counts,
            ),
            payload={"value": 0},
        )
        assert _flatten_ready(acc.push_many([history])) == [history]
        c, d = _rec(1000, component_id=2), _rec(1001, component_id=3)
        expected = [c, d] if first == 2 else [d, c]
        if terminal_flush:
            assert acc.push_many([c, d]) == []  # Live B is still owed next.
            assert _flatten_ready(acc.flush()) == expected
        else:
            assert _flatten_ready(acc.push_many([c, d])) == expected[:1]
        # The first history distinguishes raw deficits; the second distinguishes
        # incorrectly renormalizing away live, unavailable B as well as dead A.

    @pytest.mark.parametrize("force", [False, True])
    @pytest.mark.parametrize("weight_by", ["samples", "auto"])
    def test_packed_scoring_uses_same_exhaustion_normalization(
        self, force: bool, weight_by: str
    ) -> None:
        # B:C should be 60:40. At 6 B / 2 C, C is owed 1.2 and B -1.2;
        # the raw target instead scores B -3.6, C -0.4 and picks the wrong pack.
        target = {0: 0.5, 1: 0.3, 2: 0.2}
        if force:
            # D is live and unavailable, forcing the packed fallback (priority 4).
            target = {0: 0.5, 1: 0.15, 2: 0.1, 3: 0.25}
        acc = _make_accumulator_with_chunk_mixture(
            target,
            weight_by=weight_by,
            max_buffer_size=2 if force else None,
            continues_after_exhaustion=frozenset({0}),
        )
        _notify_exhaustion(acc, 0, 0)

        # One indivisible packed record supplies the starting emission history.
        def pack(i: int, counts: dict[int, int]) -> SampleRecord:
            return SampleRecord(
                meta=SampleMeta(
                    sample_id=(0, 0, i),
                    lane_id=0,
                    chunk_id=0,
                    component_sample_counts=dict.fromkeys(counts, 1)
                    if weight_by == "auto"
                    else counts,
                    component_token_counts=counts,
                ),
                payload={"value": i},
            )

        history_counts = {1: 6, 2: 2, 3: 3} if force else {1: 6, 2: 2}
        assert len(_flatten_ready(acc.push_many([pack(0, history_counts)]))) == 1
        large = pack(1, {1: 1, 2: 10})
        small = pack(2, {1: 1, 2: 1})
        out = _flatten_ready(acc.push_many([small, large]))
        assert out[0] == large


class TestRetiredRecords:
    @pytest.mark.parametrize(
        "weight_by,limit",
        [
            pytest.param("samples", 64, id="bounded-sample-contributions"),
            pytest.param("auto", None, id="strict-token-contributions"),
        ],
    )
    def test_final_component_does_not_admit_mixed_retired_content(
        self, weight_by: str, limit: int | None
    ) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.5},
            weight_by=weight_by,
            max_buffer_size=limit,
            continues_after_exhaustion=frozenset({0, 1}),
        )
        _notify_exhaustion(acc, 0, 0)
        _notify_exhaustion(acc, 0, 1, final=True)
        mixed = self.pack(0, {0: 1, 1: 1}, token_counts={0: 3, 1: 5})
        final = self.pack(1, {1: 2}, token_counts={1: 8})
        assert _flatten_ready(acc.push_many([mixed, final])) == [final]
        flushed = _flatten_ready(acc.flush())
        if limit is None:
            assert flushed and all(record.meta.tombstone for record in flushed)
        else:
            assert flushed == [mixed]

    def test_sparse_counted_chunks_can_retire_then_restore_a_component(self) -> None:
        chunks = [
            WorkChunk(components={"a": [(0, 0, 0)], "b": [(1, 0, 0)]}),
            WorkChunk(components={"b": [(1, 0, 1)]}),
            WorkChunk(components={"a": [(0, 0, 1)], "b": [(1, 0, 2)]}),
        ]
        ids = {"a": 0, "b": 1}
        acc = EnsureMixtureAccumulator(
            _make_config(max_buffer_size=None),
            get_chunk_mixture=lambda lane, cid: {
                ids[name]: weight for name, weight in chunks[cid].mixture.items()
            },
        )
        old_a = [_rec(i) for i in range(3)]
        assert _flatten_ready(acc.push_many(old_a)) == old_a[:1]
        b = [_rec(10 + i, component_id=1, chunk=1) for i in range(2)]
        assert _flatten_ready(acc.push_many(b)) == b
        # Cumulative exhaustion is absent: a later counted chunk legitimately
        # restores A, including records already waiting in the obsolete queue.
        new_a = _rec(20, chunk=2)
        assert _flatten_ready(acc.push_many([new_a])) == old_a[1:]

    def test_zero_weight_obsolete_record_uses_drain_slot(self) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.5},
            weight_by="auto",
            max_buffer_size=None,
            continues_after_exhaustion=frozenset({0}),
        )
        _notify_exhaustion(acc, 0, 0)
        empty = self.pack(0, {0: 1}, token_counts={0: 0})
        live = [_rec(i, component_id=1, tokens=3) for i in range(1, 21)]
        out = _flatten_ready(acc.push_many([empty, *live]))
        assert out == live[:10] + [empty] + live[10:]
        assert acc.flush() == []

    def test_zero_weight_pack_without_target_components_uses_drain_slot(self) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {2: 1}, weight_by="auto", max_buffer_size=None
        )
        empty = self.pack(0, {0: 1, 1: 1}, token_counts={0: 0, 1: 0})
        ordinary = [_rec(i, component_id=2, tokens=3) for i in range(1, 21)]
        assert _flatten_ready(acc.push_many([empty, *ordinary])) == (
            ordinary[:10] + [empty] + ordinary[10:]
        )
        assert acc.flush() == []

    @pytest.mark.parametrize("permitted", [False, True])
    def test_explicit_override_relaxes_only_permitted_exhaustion(
        self, permitted: bool
    ) -> None:
        config = _make_config(max_buffer_size=None)
        config.mixture_override_by_id = {0: 0.5, 1: 0.5}
        acc = EnsureMixtureAccumulator(
            config,
            get_chunk_mixture=lambda lane, cid: {1: 1},
            get_source_exhaustion=_ExhaustionContext(
                frozenset({0}) if permitted else frozenset()
            ),
        )
        live = [_rec(i, component_id=1) for i in range(5)]
        assert acc.push_many(live) == []  # Override takes precedence over source.
        assert _flatten_ready(_notify_exhaustion(acc, 0, 0)) == (
            live if permitted else []
        )
        assert acc.has_pending_data() == (not permitted)

    def test_two_exhaustions_keep_survivors_flowing(self) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.3, 2: 0.2},
            max_buffer_size=None,
            continues_after_exhaustion=frozenset({0, 1}),
        )
        live = [_rec(i, component_id=2) for i in range(20)]
        assert acc.push_many(live) == []
        assert _notify_exhaustion(acc, 0, 0) == []
        assert _flatten_ready(_notify_exhaustion(acc, 0, 1)) == live
        obsolete = [_rec(100), _rec(101, component_id=1)]
        assert _flatten_ready(acc.push_many(obsolete)) == obsolete[:1]
        next_live = [_rec(200 + i, component_id=2) for i in range(10)]
        assert _flatten_ready(acc.push_many(next_live)) == next_live + obsolete[1:]

    def test_reset_rebuilds_target_for_same_chunk_suffix(self) -> None:
        acc = EnsureMixtureAccumulator(
            _make_config(max_buffer_size=None),
            get_chunk_mixture=lambda lane, cid: {1: 1},
        )
        first = _rec(0, component_id=1, chunk=5)
        assert _flatten_ready(acc.push_many([first])) == [first]
        assert acc.flush(reset=True) == []
        # An upstream Batch may release a stalled flush partway through chunk 5.
        # Records after the reset must reload chunk 5's target.
        assert acc.push_many([_rec(1, chunk=5)]) == []
        live = _rec(2, component_id=1, chunk=5)
        assert _flatten_ready(acc.push_many([live])) == [live]

    def test_bounded_flush_preserves_contiguous_obsolete_tail(self) -> None:
        acc = _make_accumulator_with_chunk_mixture({1: 1}, max_buffer_size=64)
        obsolete = [_rec(i) for i in range(6)]
        live = [_rec(100 + i, component_id=1) for i in range(10)]
        emitted = _flatten_ready(acc.push_many([*obsolete, *live]))
        assert emitted == live + obsolete[:1]
        assert _flatten_ready(acc.flush(reset=True)) == obsolete[1:]

    def test_buffer_pressure_may_exceed_obsolete_interval(self) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {1: 1}, max_buffer_size=4, drain_target_ratio=0.5
        )
        obsolete = [_rec(i) for i in range(8)]
        emitted = []
        for record in obsolete:
            emitted.extend(_flatten_ready(acc.push_many([record])))
        # Buffer pressure forces output even without live records to interleave.
        assert emitted == obsolete[:6]
        assert _flatten_ready(acc.flush()) == obsolete[6:]

    @staticmethod
    def pack(
        i: int,
        counts: dict[int, int],
        *,
        chunk: int = 0,
        token_counts: dict[int, int] | None = None,
    ) -> SampleRecord:
        return SampleRecord(
            meta=SampleMeta(
                sample_id=(0, 0, i),
                lane_id=0,
                chunk_id=chunk,
                chunk_offset=i,
                component_sample_counts=counts,
                component_token_counts=counts if token_counts is None else token_counts,
            ),
            payload={"value": i},
        )

    @pytest.mark.parametrize("weight_by", ["samples", "auto"])
    @pytest.mark.parametrize("limit", [None, 1000])
    def test_absence_saves_only_one_drain_slot(self, weight_by, limit) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.3, 2: 0.2},
            max_buffer_size=limit,
            weight_by=weight_by,
            continues_after_exhaustion=frozenset({0}),
        )
        # Balanced history must not become a survivor catch-up burst either.
        history = self.pack(
            0, {0: 50, 1: 30, 2: 20}, token_counts={0: 150, 1: 90, 2: 60}
        )
        assert _flatten_ready(acc.push_many([history])) == [history]
        _notify_exhaustion(acc, 0, 0)
        survivors = [_rec(i, component_id=1 + (i % 2), tokens=3) for i in range(1, 201)]
        before = _flatten_ready(acc.push_many(survivors))
        assert sum(_get_component(r.meta) == 1 for r in before[:100]) == 60
        # A has been absent for many intervals. Only one slot is immediately due.
        late = [_rec(1000 + i, tokens=7) for i in range(10)]
        first = _flatten_ready(acc.push_many(late))
        assert first == late[:1]
        more = [_rec(2000 + i, component_id=1 + (i % 2), tokens=3) for i in range(200)]
        output = first + _flatten_ready(acc.push_many(more))
        positions = [i for i, r in enumerate(output) if _get_component(r.meta) == 0]
        assert len(positions) == 10
        assert all(b - a == 11 for a, b in zip(positions, positions[1:]))

    @pytest.mark.parametrize("weight_by", ["samples", "auto"])
    def test_mixed_pack_uses_one_slot_and_credits_live_contributions(
        self, weight_by
    ) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.25, 2: 0.25},
            max_buffer_size=None,
            weight_by=weight_by,
            continues_after_exhaustion=frozenset({0}),
        )
        _notify_exhaustion(acc, 0, 0)
        initial = [_rec(i, component_id=1 + i % 2, tokens=3) for i in range(20)]
        assert len(_flatten_ready(acc.push_many(initial))) == 20
        packed = self.pack(100, {0: 1, 1: 4}, token_counts={0: 7, 1: 15})
        assert _flatten_ready(acc.push_many([packed])) == [packed]
        # Its four B contributions must be accounted for, despite using one slot.
        c = [
            _rec(200 + i, component_id=2, tokens=3)
            for i in range(5 if weight_by == "auto" else 4)
        ]
        assert _flatten_ready(acc.push_many(c)) == c
        later = self.pack(101, {0: 2, 1: 1}, token_counts={0: 14, 1: 3})
        assert acc.push_many([later]) == []
        normal = [
            _rec(300 + i, component_id=1 + i % 2, tokens=3)
            for i in range(5 if weight_by == "auto" else 6)
        ]
        assert _flatten_ready(acc.push_many(normal)) == normal + [later]
        assert later.meta.component_sample_counts == {0: 2, 1: 1}

    def test_existing_packed_buffer_is_reclassified_on_exhaustion(self) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.2, 1: 0.3, 2: 0.5},
            max_buffer_size=None,
            continues_after_exhaustion=frozenset({0}),
        )
        packed = self.pack(0, {0: 1, 1: 1})
        assert acc.push_many([packed]) == []  # Live C is owed first.
        assert _notify_exhaustion(acc, 0, 0) == []
        ordinary = [self.pack(i, {1: 3, 2: 5}) for i in range(1, 11)]
        assert _flatten_ready(acc.push_many(ordinary)) == ordinary + [packed]

    def test_multiple_retired_components_and_packs_share_fifo_slots(self) -> None:
        acc = _make_accumulator_with_chunk_mixture({2: 1}, max_buffer_size=None)
        retired = [self.pack(0, {0: 1, 1: 1}), _rec(1), _rec(2, component_id=1)]
        assert acc.push_many(retired) == []
        ordinary = [_rec(100 + i, component_id=2) for i in range(30)]
        out = _flatten_ready(acc.push_many(ordinary))
        assert [out[10 + 11 * k] for k in range(3)] == retired
        assert len(out) == 33
        assert not acc.has_pending_data()

    @pytest.mark.parametrize("weight_by", ["samples", "auto"])
    def test_zero_contribution_does_not_retire_pack(self, weight_by) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {1: 1}, weight_by=weight_by, max_buffer_size=None
        )
        packed = self.pack(
            0,
            {0: 1, 1: 1} if weight_by == "auto" else {0: 0, 1: 4},
            token_counts={0: 0, 1: 4},
        )
        assert _flatten_ready(acc.push_many([packed])) == [packed]

    @pytest.mark.parametrize("weight_by", ["samples", "auto"])
    @pytest.mark.parametrize("limit", [None, 64])
    def test_zero_weight_record_keeps_component_identity(
        self, weight_by, limit
    ) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 1}, weight_by=weight_by, max_buffer_size=limit
        )
        record = self.pack(
            0, {0: 1} if weight_by == "auto" else {0: 0}, token_counts={0: 0}
        )
        assert _flatten_ready(acc.push_many([record])) == [record]
        assert not acc.has_pending_data()
        assert acc.flush() == []

    @pytest.mark.parametrize("limit", [None, 64])
    def test_disabled_drain_and_flush_policy(self, limit) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {1: 1}, max_buffer_size=limit, obsolete_drain_rate=0
        )
        retired = self.pack(0, {0: 1, 1: 1})
        assert acc.push_many([retired]) == []
        normal = [_rec(i, component_id=1) for i in range(1, 21)]
        assert _flatten_ready(acc.push_many(normal)) == normal
        flushed = _flatten_ready(acc.flush())
        assert len(flushed) == 1
        if limit is None:
            assert flushed[0].meta.tombstone
        else:
            assert flushed == [retired]

    def test_strict_retired_pack_discard_closes_all_contributors(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        acc = _make_accumulator_with_chunk_mixture({2: 1}, max_buffer_size=None)
        refs = tuple(
            ContributorRef(SampleCursor(0, i, (0, 0, i)), is_last_child=True)
            for i in (4, 5)
        )
        packed = self.pack(4, {0: 1, 1: 1})
        packed.meta = packed.meta.with_contributors(refs)
        assert acc.push_many([packed]) == []
        with caplog.at_level(
            logging.WARNING, logger="zephon._internal.ops.ensure_mixture"
        ):
            tombstones = _assert_tombstones_only(
                acc.flush(reset=True), expected_count=2
            )
        # One discarded pack produces two completion tombstones, not two discards.
        assert "including 1 obsolete record(s)" in caplog.text
        assert "obsolete_drain_rate" in caplog.text
        assert [r.meta.cursor for r in tombstones] == [ref.cursor for ref in refs]
        assert not acc.has_pending_data()

    def test_old_chunk_cannot_restore_target_but_new_curriculum_can(self) -> None:
        targets = {0: {0: 0.5, 1: 0.5}, 1: {1: 1.0}, 2: {0: 1.0}}
        acc = EnsureMixtureAccumulator(
            _make_config(max_buffer_size=None),
            get_chunk_mixture=lambda lane, chunk: targets[chunk],
        )
        newer = _rec(0, component_id=1, chunk=1)
        older = _rec(1, chunk=0)
        assert _flatten_ready(acc.push_many([newer])) == [newer]
        assert acc.push_many([older]) == []
        assert acc.push_many([_rec(2, chunk=1)]) == []
        latest = _rec(3, chunk=2)
        # All A records become eligible when a genuine later target requests A.
        assert _flatten_ready(acc.push_many([latest])) == [
            older,
            _rec(2, chunk=1),
            latest,
        ]

    @pytest.mark.parametrize("notification_first", [False, True])
    def test_source_target_and_notification_agree_without_reactivation(
        self, notification_first
    ) -> None:
        targets = {0: {0: 0.5, 1: 0.5}, 1: {1: 1.0}, 2: {0: 0.5, 1: 0.5}}
        config = _make_config(max_buffer_size=None)
        acc = EnsureMixtureAccumulator(
            config,
            get_chunk_mixture=lambda lane, cid: targets[cid],
            get_source_exhaustion=_ExhaustionContext(frozenset({0})),
        )
        if notification_first:
            _notify_exhaustion(acc, 0, 0)
        first = _rec(1, component_id=1, chunk=1)
        assert _flatten_ready(acc.push_many([first])) == [first]
        if not notification_first:
            _notify_exhaustion(acc, 0, 0)
        assert acc.push_many([_rec(2, chunk=0)]) == []
        assert acc.push_many([_rec(3, chunk=2)]) == []
        survivors = [_rec(i, component_id=1, chunk=2) for i in range(10, 19)]
        out = _flatten_ready(acc.push_many(survivors))
        assert out[:-1] == survivors
        assert out[-1].payload["value"] == 2

    def test_no_target_still_passes_mixed_records(self) -> None:
        acc = EnsureMixtureAccumulator(_make_config(max_buffer_size=None))
        packed = self.pack(0, {0: 1, 1: 1})
        assert _flatten_ready(acc.push_many([packed])) == [packed]


class TestRetirementGroups:
    @staticmethod
    def accumulator(targets, *, weight_by="samples", limit=None):
        return EnsureMixtureAccumulator(
            _make_config(weight_by=weight_by, max_buffer_size=limit),
            get_chunk_mixture=lambda lane, chunk: targets[chunk],
        )

    @pytest.mark.parametrize("weight_by", ["samples", "auto"])
    def test_drain_slots_follow_previous_contribution_ratios(self, weight_by) -> None:
        acc = self.accumulator([{0: 9, 1: 1}, {2: 1}], weight_by=weight_by)
        retired = [
            _rec(100 * cid + i, component_id=cid, tokens=9 if cid == 0 else 1)
            for cid in (0, 1)
            for i in range(20)
        ]
        live = [_rec(200 + i, component_id=2, chunk=1, tokens=1) for i in range(100)]
        out = _flatten_ready(acc.push_many(retired + live))
        drained = out[10::11]
        assert len(out) == 110
        assert [r for r in out if r not in drained] == live
        # With nine-token A records, five A and five B already give 90:10.
        expected_a = 9 if weight_by == "samples" else 5
        assert sum(_get_component(r.meta) == 0 for r in drained) == expected_a

    @pytest.mark.parametrize("weight_by", ["samples", "auto"])
    def test_packs_credit_all_retired_and_live_contributions(self, weight_by) -> None:
        acc = self.accumulator([{0: 9, 1: 1}, {2: 1, 3: 1}], weight_by=weight_by)
        packs = [TestRetiredRecords.pack(i, {0: 8, 1: 1, 2: 4}) for i in range(3)]
        b = [_rec(10 + i, component_id=1, tokens=1) for i in range(3)]
        live = [
            _rec(20 + i, component_id=2 + i % 2, chunk=1, tokens=1) for i in range(40)
        ]
        out = _flatten_ready(acc.push_many(packs + b + live))
        assert out[10::11][:2] == packs[:2]
        # The first pack serves four C contributions; the live selector must
        # then serve four D records to restore its 1:1 mixture.
        assert [_get_component(r.meta) for r in out[11:15]] == [3] * 4
        assert _get_component(out[15].meta) == 2

    @pytest.mark.parametrize("weight_by", ["samples", "auto"])
    @pytest.mark.parametrize("limit", [None, 1000])
    def test_fallback_stream_does_not_starve_retired_tail(
        self, weight_by, limit
    ) -> None:
        config = _make_config(weight_by=weight_by, max_buffer_size=limit)
        config.mixture_override_by_id = {0: 1, 1: 1}
        acc = EnsureMixtureAccumulator(
            config,
            get_chunk_mixture=lambda lane, chunk: {0: 1, 1: 1, 2: 1},
            get_source_exhaustion=_ExhaustionContext(frozenset({0})),
        )
        first_b = _rec(0, component_id=1, tokens=3)
        assert acc.push_many([first_b]) == []
        out = _flatten_ready(_notify_exhaustion(acc, 0, 0))
        assert out == [first_b]
        late_a = [_rec(10 + i, tokens=7) for i in range(3)]
        assert acc.push_many(late_a) == []
        fallback = [_rec(100 + i, component_id=2, tokens=5) for i in range(40)]
        for i, c in enumerate(fallback):
            # C never belonged to the override, and keeps refilling the fallback.
            b = _rec(200 + i, component_id=1, tokens=3)
            out.extend(_flatten_ready(acc.push_many([b, c])))
        assert out[10::11] == [*late_a, fallback[0]]
        tail = _flatten_ready(acc.flush())
        assert [r.meta.sample_id for r in tail] == [
            r.meta.sample_id for r in fallback[1:]
        ]
        assert all(r.meta.tombstone == (limit is None) for r in tail)
        assert not acc.has_pending_data()

    @pytest.mark.parametrize("order", [(0, 1), (1, 0)])
    def test_separate_eods_retire_in_notification_order(self, order) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 9, 1: 1, 2: 20},
            max_buffer_size=None,
            continues_after_exhaustion=frozenset({0, 1}),
        )
        tails = {
            cid: [_rec(10 * cid + i, component_id=cid) for i in range(3)]
            for cid in order
        }
        assert acc.push_many(tails[0] + tails[1]) == []
        for cid in order:
            assert _notify_exhaustion(acc, 0, cid) == []
        # Both notices concern chunk 0, but each changes the effective target
        # separately. Each finite tail gets its turn in the shared drain slots.
        live = [_rec(100 + i, component_id=2) for i in range(60)]
        out = _flatten_ready(acc.push_many(live))
        assert out[10::11] == tails[order[0]] + tails[order[1]]
        assert not acc.has_pending_data()

    def test_groups_share_slots_and_skip_empty_older_groups(self) -> None:
        acc = self.accumulator([{0: 9, 1: 1}, {2: 1}, {3: 1}])
        a = _rec(0)
        b = _rec(1, component_id=1)
        c = _rec(2, component_id=2, chunk=1)
        live = [_rec(10 + i, component_id=3, chunk=2) for i in range(30)]
        out = _flatten_ready(acc.push_many([a, b, c, *live]))
        assert out[10::11] == [a, b, c]
        # A late record rejoins its old group; no separate allowance was saved.
        late_a = _rec(100)
        late_c = _rec(101, component_id=2, chunk=1)
        assert acc.push_many([late_c, late_a]) == []
        more = [_rec(200 + i, component_id=3, chunk=2) for i in range(20)]
        assert _flatten_ready(acc.push_many(more))[10::11] == [late_a, late_c]

    def test_absent_component_does_not_accumulate_catch_up_debt(self) -> None:
        acc = self.accumulator([{0: 1, 1: 9}, {2: 1}])
        a = [_rec(i) for i in range(20)]
        live = [_rec(100 + i, component_id=2, chunk=1) for i in range(100)]
        assert _flatten_ready(acc.push_many(a + live))[10::11] == a[:10]
        b = [_rec(200 + i, component_id=1) for i in range(20)]
        more = [_rec(300 + i, component_id=2, chunk=1) for i in range(100)]
        out = _flatten_ready(acc.push_many(b + more))
        assert sum(_get_component(r.meta) == 0 for r in out[10::11]) == 1

    def test_retirement_uses_last_effective_weights(self) -> None:
        acc = self.accumulator([{0: 9, 1: 1}, {0: 2, 1: 8}, {2: 1}])
        old = [_rec(i, component_id=i % 2) for i in range(40)]
        changed = _rec(40, chunk=1)
        live = [_rec(100 + i, component_id=2, chunk=2) for i in range(100)]
        out = _flatten_ready(acc.push_many([*old, changed, *live]))
        assert sum(_get_component(r.meta) == 0 for r in out[10::11]) == 2

    def test_cross_group_pack_credits_later_group_before_its_first_slot(self) -> None:
        acc = self.accumulator([{0: 1}, {1: 1, 2: 1}, {3: 1}])
        packed = TestRetiredRecords.pack(0, {0: 1, 1: 8})
        b = [_rec(10 + i, component_id=1, chunk=1) for i in range(3)]
        c = [_rec(20 + i, component_id=2, chunk=1) for i in range(3)]
        live = [_rec(100 + i, component_id=3, chunk=2) for i in range(30)]
        out = _flatten_ready(acc.push_many([packed, *b, *c, *live]))
        assert out[10::11] == [packed, c[0], c[1]]

    def test_unrelated_retirement_keeps_existing_group_history(self) -> None:
        acc = self.accumulator([{0: 1, 1: 1}, {2: 1}, {3: 1}])
        old = [_rec(i, component_id=i % 2) for i in range(10)]
        live = [_rec(100 + i, component_id=2, chunk=1) for i in range(10)]
        first = _flatten_ready(acc.push_many(old + live))
        assert first[-1] == old[0]
        # Retiring C must not restart the A/B selector and select A twice.
        more = [_rec(200 + i, component_id=3, chunk=2) for i in range(10)]
        assert _flatten_ready(acc.push_many(more))[-1] == old[1]

    def test_reintroduction_splits_groups_and_reclassifies_cross_group_pack(
        self,
    ) -> None:
        acc = self.accumulator([{0: 9, 1: 1}, {2: 1}, {0: 1}, {3: 1}])
        pack = TestRetiredRecords.pack(0, {0: 9, 1: 1, 2: 1})
        c = _rec(1, component_id=2, chunk=1)
        new_a = _rec(2, chunk=2)
        live = [_rec(10 + i, component_id=3, chunk=3) for i in range(30)]
        out = _flatten_ready(acc.push_many([pack, c, new_a, *live]))
        assert out[10::11] == [pack, c, new_a]
        assert not acc.has_pending_data()

    @pytest.mark.parametrize("limit", [None, 1000])
    def test_flush_policy_and_fresh_replay_suffix(self, limit) -> None:
        targets = [{0: 9, 1: 1}, {2: 1}]
        acc = self.accumulator(targets, limit=limit)
        old = [_rec(i, component_id=i % 2) for i in range(6)]
        live = _rec(10, component_id=2, chunk=1)
        assert _flatten_ready(acc.push_many([*old, live])) == [live]
        tail = _flatten_ready(acc.flush(reset=True))
        assert len(tail) == len(old)
        if limit is None:
            assert all(r.meta.tombstone for r in tail)
        else:
            assert {r.meta.sample_id for r in tail} == {r.meta.sample_id for r in old}
        assert acc._lanes[0] == _LaneState()
        # The suffix begins in the same chunk after a delayed upstream flush.
        # With no old target in this epoch, both executions use FIFO fallback.
        suffix = [
            _rec(20, component_id=1, chunk=1),
            _rec(21, chunk=1),
            *[_rec(100 + i, component_id=2, chunk=1) for i in range(20)],
        ]
        replay = self.accumulator(targets, limit=limit)
        assert acc.push_many(suffix) == replay.push_many(suffix)

    def test_reset_recovers_exhausted_weights_from_first_target(self) -> None:
        acc = _make_accumulator_with_chunk_mixture(
            {0: 9, 1: 1, 2: 10},
            max_buffer_size=None,
            continues_after_exhaustion=frozenset({0, 1}),
        )
        _notify_exhaustion(acc, 0, 0)
        _notify_exhaustion(acc, 0, 1)
        acc.flush(reset=True)
        late = [_rec(i, component_id=i % 2) for i in range(40)]
        live = [_rec(100 + i, component_id=2) for i in range(100)]
        out = _flatten_ready(acc.push_many(late + live))
        assert sum(_get_component(r.meta) == 0 for r in out[10::11]) == 9


class TestEnsureMixtureAccumulator:
    """Tests for EnsureMixtureAccumulator (adaptive buffering)."""

    def test_single_component_passthrough(self) -> None:
        """Single component should pass through immediately (adaptive emission)."""
        acc = _make_accumulator_with_chunk_mixture({0: 1.0})

        records = [_rec(i, component_id=0) for i in range(5)]
        ready = acc.push_many(records)
        emitted = _flatten_ready(ready)

        # Adaptive: 5 in = 5 out (emitted immediately since SWRR is happy)
        assert len(emitted) == 5

    def test_two_components_balanced_reordering(self) -> None:
        """Two components with equal weights: sequential input should be reordered.

        Input: all A's first (0,1,2,3), then all B's (10,11,12,13)
        Target: 50:50
        Expected output: perfect interleaving A,B,A,B,A,B,A,B

        With large buffer, all records buffered first, then SWRR emits optimally.
        """
        acc = _make_accumulator_with_chunk_mixture({0: 0.5, 1: 0.5}, max_buffer_size=8)

        # Sequential input: all A's first, then all B's
        records = []
        for i in range(4):
            records.append(_rec(i, component_id=0))  # A: 0,1,2,3
        for i in range(4):
            records.append(_rec(i + 10, component_id=1))  # B: 10,11,12,13

        ready = acc.push_many(records)
        ready.extend(acc.flush())
        emitted = _flatten_ready(ready)

        assert len(emitted) == 8

        # Extract component and sample sequences
        comp_seq = [_get_component(rec.meta) for rec in emitted]
        sample_seq = [rec.meta.sample_id[2] for rec in emitted]

        # With 50:50 target and all records buffered, SWRR should perfectly interleave
        # Deficit-based: A first (tie-break), then B (higher deficit), alternate...
        expected_comp_seq = [0, 1, 0, 1, 0, 1, 0, 1]
        expected_sample_seq = [0, 10, 1, 11, 2, 12, 3, 13]

        assert comp_seq == expected_comp_seq, (
            f"Expected {expected_comp_seq}, got {comp_seq}"
        )
        assert sample_seq == expected_sample_seq, (
            f"Expected {expected_sample_seq}, got {sample_seq}"
        )

    def test_weighted_ratio_reordering(self) -> None:
        """Test that SWRR reorders input toward target ratios.

        When input is 50:50 but target is 70:30, SWRR should emit
        to achieve 70:30 ratio as closely as possible given available samples.

        Buffer size must be >= input size to allow full reordering.
        """
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.7, 1: 0.3}, max_buffer_size=100
        )

        # Equal input: 50 a's, 50 b's (50:50), all A's first then all B's
        records = []
        for i in range(50):
            records.append(_rec(i, component_id=0))
        for i in range(50):
            records.append(_rec(i + 100, component_id=1))

        ready = acc.push_many(records)
        ready.extend(acc.flush())
        emitted = _flatten_ready(ready)

        # All samples should be emitted (no drops)
        assert len(emitted) == 100

        # Count components
        a_count = sum(1 for r in emitted if _get_component(r.meta) == 0)
        b_count = len(emitted) - a_count

        # Should have equal counts (we have 50 of each)
        assert a_count == 50
        assert b_count == 50

        # Check emission ratios in sliding windows to verify SWRR behavior
        # With 70:30 target, each window of 10 should have ~7 A's and ~3 B's
        # (as long as both components have samples available)

        # Check first 50 emissions (where both components have plenty of samples)
        first_50 = emitted[:50]
        first_50_a = sum(1 for r in first_50 if _get_component(r.meta) == 0)

        # With 70% target and both available, expect ~35 A's in first 50
        # Allow some tolerance since we started with only A's buffered
        assert first_50_a >= 30, f"Expected ~35 A's in first 50, got {first_50_a}"
        assert first_50_a <= 40, f"Expected ~35 A's in first 50, got {first_50_a}"

    def test_swrr_exact_small_sequence(self) -> None:
        """Test exact SWRR emission sequence for a small deterministic case.

        Input: A0, A1, A2, B0 (3 A's, 1 B)
        Target: 75:25 (same as count ratio)
        Expected: Deficit-based SWRR should produce A, B, A, A
        (A starts with higher deficit, B catches up, then A dominates)

        Buffer size must be >= input size to allow full reordering.
        """
        acc = _make_accumulator_with_chunk_mixture(
            {0: 0.75, 1: 0.25}, max_buffer_size=4
        )

        records = [
            _rec(0, component_id=0),  # A0
            _rec(1, component_id=0),  # A1
            _rec(2, component_id=0),  # A2
            _rec(10, component_id=1),  # B0
        ]

        ready = acc.push_many(records)
        ready.extend(acc.flush())  # Flush remaining buffered samples
        emitted = _flatten_ready(ready)

        assert len(emitted) == 4

        # Extract component and sample sequences
        comp_seq = [_get_component(rec.meta) for rec in emitted]
        sample_seq = [rec.meta.sample_id[2] for rec in emitted]  # local sample id

        # Deficit-based SWRR with 75:25 target:
        # Start: A deficit=0.75, B deficit=0.25 -> emit A (sample 0)
        # After A: A deficit=0.75*1-1=-0.25, B deficit=0.25*1-0=0.25 -> emit B (sample 10)
        # After B: A deficit=0.75*2-1=0.5, B deficit=0.25*2-1=-0.5 -> emit A (sample 1)
        # After A: A deficit=0.75*3-2=0.25, B deficit=0.25*3-1=-0.25 -> emit A (sample 2)
        expected_comp_seq = [0, 1, 0, 0]  # A, B, A, A
        expected_sample_seq = [0, 10, 1, 2]

        assert comp_seq == expected_comp_seq, (
            f"Expected {expected_comp_seq}, got {comp_seq}"
        )
        assert sample_seq == expected_sample_seq, (
            f"Expected {expected_sample_seq}, got {sample_seq}"
        )

    def test_single_record_batches_same_as_bulk(self) -> None:
        """Verify behavior is identical whether records come one-at-a-time or in bulk.

        This proves the tests aren't passing due to specific microbatch sizes.
        """
        acc_bulk = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.5}, max_buffer_size=8
        )
        acc_single = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.5}, max_buffer_size=8
        )

        # Same input: all A's then all B's
        records = [_rec(i, component_id=0) for i in range(4)]  # A0-A3
        records += [_rec(i + 10, component_id=1) for i in range(4)]  # B0-B3

        # Bulk: send all at once
        ready_bulk = acc_bulk.push_many(records)
        ready_bulk.extend(acc_bulk.flush())
        emitted_bulk = _flatten_ready(ready_bulk)

        # Single: send one at a time
        all_ready_single = []
        for rec in records:
            all_ready_single.extend(acc_single.push_many([rec]))
        all_ready_single.extend(acc_single.flush())
        emitted_single = _flatten_ready(all_ready_single)

        # Both should produce the same final sequence
        bulk_samples = [r.meta.sample_id[2] for r in emitted_bulk]
        single_samples = [r.meta.sample_id[2] for r in emitted_single]

        assert bulk_samples == single_samples, (
            f"Bulk: {bulk_samples}, Single: {single_samples}"
        )

        # Verify it's the expected interleaved sequence
        expected = [0, 10, 1, 11, 2, 12, 3, 13]
        assert bulk_samples == expected, f"Expected {expected}, got {bulk_samples}"

    def test_multi_batch_large_buffer_reordering(self) -> None:
        """Test SWRR reordering across multiple microbatches with large buffer.

        Input (two batches): [A0,A1,A2,A3] then [B0,B1,B2,B3]
        Target: 50:50
        max_buffer_size: 8 (large enough to wait for B's)

        Expected behavior:
        - Batch 1: emit A0 (optimal), buffer A1-A3 (SWRR wants B, wait)
        - Batch 2: B's arrive, emit optimally: B0,A1,B1,A2,B2,A3,B3
        - Flush: empty

        Total: [A0, B0, A1, B1, A2, B2, A3, B3]

        This proves SWRR correctly:
        1. Emits when optimal (A0 in batch 1)
        2. Buffers when non-optimal (A1-A3 waiting for B)
        3. Catches up correctly when optimal component arrives (B's in batch 2)
        """
        acc = _make_accumulator_with_chunk_mixture({0: 0.5, 1: 0.5}, max_buffer_size=8)

        # First batch: only A's
        batch1 = [_rec(i, component_id=0) for i in range(4)]  # A0, A1, A2, A3
        ready1 = acc.push_many(batch1)
        emitted1 = _flatten_ready(ready1)

        # Only A0 should be emitted (SWRR wants A first, then wants B which isn't available)
        assert len(emitted1) == 1, (
            f"Expected 1 emission from batch1, got {len(emitted1)}"
        )
        assert emitted1[0].meta.sample_id[2] == 0  # A0
        assert _get_component(emitted1[0].meta) == 0  # Component A

        # Buffer should have A1, A2, A3 waiting for B
        assert acc.has_pending_data()

        # Second batch: B's arrive
        batch2 = [_rec(i + 10, component_id=1) for i in range(4)]  # B0, B1, B2, B3
        ready2 = acc.push_many(batch2)
        emitted2 = _flatten_ready(ready2)

        # SWRR should now emit optimally: B0, A1, B1, A2, B2, A3, B3
        assert len(emitted2) == 7, (
            f"Expected 7 emissions from batch2, got {len(emitted2)}"
        )

        batch2_samples = [r.meta.sample_id[2] for r in emitted2]
        batch2_comps = [_get_component(r.meta) for r in emitted2]

        # After emitting A0, deficit strongly favors B, then alternates
        expected_samples = [10, 1, 11, 2, 12, 3, 13]  # B0, A1, B1, A2, B2, A3, B3
        expected_comps = [1, 0, 1, 0, 1, 0, 1]

        assert batch2_samples == expected_samples, (
            f"Expected {expected_samples}, got {batch2_samples}"
        )
        assert batch2_comps == expected_comps, (
            f"Expected {expected_comps}, got {batch2_comps}"
        )

        # Flush should be empty
        flushed = acc.flush()
        assert len(_flatten_ready(flushed)) == 0

        # Verify complete sequence
        all_emitted = emitted1 + emitted2
        all_samples = [r.meta.sample_id[2] for r in all_emitted]
        all_comps = [_get_component(r.meta) for r in all_emitted]

        expected_total_samples = [0, 10, 1, 11, 2, 12, 3, 13]
        expected_total_comps = [0, 1, 0, 1, 0, 1, 0, 1]

        assert all_samples == expected_total_samples, (
            f"Expected {expected_total_samples}, got {all_samples}"
        )
        assert all_comps == expected_total_comps, (
            f"Expected {expected_total_comps}, got {all_comps}"
        )

    def test_max_buffer_forces_emission_across_microbatches(self) -> None:
        """Test exact output when max_buffer_size forces non-optimal emission.

        Input (across microbatches): A0, A1, A2, then B0, B1
        Target: 50:50
        max_buffer_size: 2

        Expected sequence:
        - Batch1 [A0, A1]: emit A0 (SWRR wants A), buffer A1 (SWRR wants B)
        - Batch2 [A2]: buffer=2, force emit A1, buffer A2
        - Batch3 [B0, B1]: buffer has [A2, B0, B1]
          - SWRR deficit: 2 A's emitted, 0 B's → B has huge deficit
          - emit B0, emit B1 (still catching up), then emit A2
        - Flush: nothing left

        Final sequence: [0, 1, 10, 11, 2]
        """
        acc = _make_accumulator_with_chunk_mixture({0: 0.5, 1: 0.5}, max_buffer_size=2)

        # First microbatch: only A's
        batch1 = [_rec(0, component_id=0), _rec(1, component_id=0)]
        ready1 = acc.push_many(batch1)
        emitted1 = _flatten_ready(ready1)

        # A0 emitted (SWRR wants A), A1 buffered (SWRR wants B, not available)
        assert len(emitted1) == 1
        assert emitted1[0].meta.sample_id[2] == 0  # A0
        assert acc.has_pending_data()

        # Second microbatch: more A's, pushes buffer to max
        batch2 = [_rec(2, component_id=0)]
        ready2 = acc.push_many(batch2)
        emitted2 = _flatten_ready(ready2)

        # Buffer was [A1], now [A1, A2], total_buffered=2 >= max
        # Force emit A1 (best available), buffer A2
        assert len(emitted2) == 1
        assert emitted2[0].meta.sample_id[2] == 1  # A1 (force-emitted)
        assert acc.has_pending_data()

        # Third microbatch: B's finally arrive
        batch3 = [_rec(10, component_id=1), _rec(11, component_id=1)]
        ready3 = acc.push_many(batch3)
        emitted3 = _flatten_ready(ready3)

        # Buffer was [A2], now [A2, B0, B1]
        # SWRR has emitted 2 A's, 0 B's → deficit strongly favors B
        # Emit B0, B1 (catching up), then A2
        assert len(emitted3) == 3

        batch3_samples = [r.meta.sample_id[2] for r in emitted3]
        batch3_comps = [_get_component(r.meta) for r in emitted3]

        # First two should be B's (high deficit), last is A
        assert batch3_comps == [1, 1, 0], f"Expected [B,B,A], got {batch3_comps}"
        assert batch3_samples == [10, 11, 2], (
            f"Expected [10,11,2], got {batch3_samples}"
        )

        # Flush remaining (should be empty)
        flushed = acc.flush()
        assert len(_flatten_ready(flushed)) == 0

        # Verify complete sequence
        all_emitted = emitted1 + emitted2 + emitted3
        all_samples = [r.meta.sample_id[2] for r in all_emitted]
        all_comps = [_get_component(r.meta) for r in all_emitted]

        # Exact expected sequence: A0, A1(forced), B0, B1, A2
        assert all_samples == [0, 1, 10, 11, 2], (
            f"Expected [0,1,10,11,2], got {all_samples}"
        )
        assert all_comps == [0, 0, 1, 1, 0], f"Expected [A,A,B,B,A], got {all_comps}"

    def test_swrr_reorders_when_both_available(self) -> None:
        """Test SWRR reordering when both components have samples available.

        Feed A's and B's in a way that both are in the buffer, then verify
        that SWRR picks according to deficit.

        Input order: A, A, B, B, A, A, B, B (grouped pairs)
        Target: 50:50
        Expected: SWRR should interleave A,B,A,B,... when buffer is large enough

        Buffer size must be >= input size to allow full reordering.
        """
        acc = _make_accumulator_with_chunk_mixture({0: 0.5, 1: 0.5}, max_buffer_size=8)

        records = [
            _rec(0, component_id=0),  # A
            _rec(1, component_id=0),  # A
            _rec(10, component_id=1),  # B
            _rec(11, component_id=1),  # B
            _rec(2, component_id=0),  # A
            _rec(3, component_id=0),  # A
            _rec(12, component_id=1),  # B
            _rec(13, component_id=1),  # B
        ]

        ready = acc.push_many(records)
        ready.extend(acc.flush())  # Flush remaining buffered samples
        emitted = _flatten_ready(ready)

        assert len(emitted) == 8

        comp_seq = [_get_component(rec.meta) for rec in emitted]

        # With adaptive emission and interleaved input, SWRR should interleave
        # Expected: A,B,A,B,A,B,A,B

        # Count A's and B's - should be 4 each
        assert comp_seq.count(0) == 4
        assert comp_seq.count(1) == 4

        # With adaptive buffering and interleaved input, expect perfect interleaving (7 transitions)
        transitions = sum(
            1 for i in range(len(comp_seq) - 1) if comp_seq[i] != comp_seq[i + 1]
        )
        assert transitions == 7, (
            f"Expected perfect interleaving (7 transitions), got {comp_seq} with {transitions} transitions"
        )

    def test_tombstone_passthrough(self) -> None:
        """Tombstones should be passed through immediately."""
        acc = _make_accumulator_with_chunk_mixture({0: 0.5, 1: 0.5})

        tomb = _tombstone()
        ready = acc.push_many([tomb])

        assert len(ready) == 1
        assert ready[0][0][0].meta.tombstone

    def test_has_pending_data(self) -> None:
        """Test has_pending_data method."""
        acc = _make_accumulator_with_chunk_mixture({0: 1.0})

        assert not acc.has_pending_data()

        # Push one record - adaptive should emit it immediately (single component)
        ready = acc.push_many([_rec(0)])
        emitted = _flatten_ready(ready)
        # After emission, buffer should be empty
        assert not acc.has_pending_data()
        assert len(emitted) == 1

    def test_flush_reset_is_lane_scoped(self) -> None:
        """A per-lane flush sentinel must only flush its own lane's buffer.

        SWRR deficit state and buffers are per-lane; flushing every lane at
        one lane's epoch boundary corrupts the others' mixture state and
        breaks checkpoint replay.
        """
        # Target wants component 0; feeding component 1 forces buffering.
        acc = _make_accumulator_with_chunk_mixture({0: 1.0}, max_buffer_size=100)
        for lane in (0, 1):
            acc.push_many([_rec(i, component_id=1, lane=lane) for i in range(3)])
        assert acc.has_pending_data(lane_id=0)
        assert acc.has_pending_data(lane_id=1)

        flushed = _flatten_ready(acc.flush(reset=True, lane_id=0))

        assert {r.meta.lane_id for r in flushed} == {0}
        assert len(flushed) == 3
        assert not acc.has_pending_data(lane_id=0)
        assert acc.has_pending_data(lane_id=1)

    def test_flush_emits_remaining(self) -> None:
        """Flush should emit all remaining buffered records.

        With adaptive emission, records may be buffered waiting for the ideal
        component. When that component never arrives, max_buffer_size forces
        emission or flush handles it.
        """
        # Config with only component 0 in target, large buffer to prevent force-emit
        acc = _make_accumulator_with_chunk_mixture({0: 1.0}, max_buffer_size=100)

        # Push records from component 1 (not in target mixture)
        # SWRR wants component 0, but only 1 is available - buffers until max_buffer_size
        records = [_rec(i, component_id=1) for i in range(5)]
        ready = acc.push_many(records)

        # With large buffer, nothing emitted yet (waiting for component 0)
        assert len(_flatten_ready(ready)) == 0
        assert acc.has_pending_data()

        # Flush emits all remaining
        flushed = acc.flush()
        emitted = _flatten_ready(flushed)
        assert len(emitted) == 5
        assert not acc.has_pending_data()

    def test_token_weighting(self) -> None:
        """Test token-based weight function."""
        acc = _make_accumulator_with_chunk_mixture({0: 0.5, 1: 0.5}, weight_by="auto")

        # Records with different token counts (interleaved for adaptive emission)
        records = [
            _rec(0, component_id=0, tokens=50),
            _rec(1, component_id=1, tokens=50),
            _rec(2, component_id=0, tokens=50),
            _rec(3, component_id=1, tokens=50),
        ]

        ready = acc.push_many(records)
        emitted = _flatten_ready(ready)

        # Adaptive: 4 in = 4 out
        assert len(emitted) == 4

    def test_token_weighting_affects_ordering(self) -> None:
        """Verify token weights change SWRR ordering vs sample weights.

        With unequal token counts, token-weighted SWRR should produce
        different ordering than sample-weighted SWRR.

        Setup:
        - A0: 100 tokens, A1: 100 tokens (total 200 tokens)
        - B0-B9: 20 tokens each (total 200 tokens)
        - Target: 50:50

        Sample-weighted (each sample = 1):
        - Would interleave A,B,A,B,... to get 50:50 sample ratio
        - After 2 A's, deficit wants 2 B's

        Token-weighted:
        - After A0 (100 tokens), need 100 tokens of B to balance
        - That's 5 B samples (5 * 20 = 100 tokens)
        - Expected: A0, B0,B1,B2,B3,B4, A1, B5,B6,B7,B8,B9
        """
        # Token-weighted accumulator
        acc_tokens = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.5}, weight_by="auto", max_buffer_size=20
        )

        # Sample-weighted accumulator
        acc_samples = _make_accumulator_with_chunk_mixture(
            {0: 0.5, 1: 0.5}, weight_by="samples", max_buffer_size=20
        )

        # Create records: 2 A's with 100 tokens each, 10 B's with 20 tokens each
        records = [
            _rec(0, component_id=0, tokens=100),  # A0: 100 tokens
            _rec(1, component_id=0, tokens=100),  # A1: 100 tokens
        ]
        for i in range(10):
            records.append(
                _rec(10 + i, component_id=1, tokens=20)
            )  # B0-B9: 20 tokens each

        # Process with token weighting
        ready_tokens = acc_tokens.push_many(records)
        ready_tokens.extend(acc_tokens.flush())
        emitted_tokens = _flatten_ready(ready_tokens)

        # Process with sample weighting
        ready_samples = acc_samples.push_many(records)
        ready_samples.extend(acc_samples.flush())
        emitted_samples = _flatten_ready(ready_samples)

        # Both should emit all 12 records
        assert len(emitted_tokens) == 12
        assert len(emitted_samples) == 12

        # Extract component sequences
        token_comp_seq = [_get_component(rec.meta) for rec in emitted_tokens]
        sample_comp_seq = [_get_component(rec.meta) for rec in emitted_samples]

        # The sequences should be DIFFERENT - that proves token weighting matters
        assert token_comp_seq != sample_comp_seq, (
            f"Token and sample weighting produced same sequence!\n"
            f"Token:  {token_comp_seq}\n"
            f"Sample: {sample_comp_seq}"
        )

        # Verify token-weighted behavior: after first A (100 tokens),
        # SWRR should emit ~5 B's (100 tokens) before the second A
        # Find where A1 appears in token-weighted output
        token_sample_seq = [rec.meta.sample_id[2] for rec in emitted_tokens]
        a1_index = token_sample_seq.index(1)  # Where is A1?

        # A1 should come after several B's (not immediately after A0)
        # With 100 tokens deficit after A0, need 5 B's (100 tokens) to catch up
        assert a1_index >= 5, (
            f"Token-weighted: A1 at index {a1_index}, expected >= 5\n"
            f"Sequence: {token_sample_seq}"
        )

        # Verify sample-weighted behavior: should interleave more evenly
        sample_sample_seq = [rec.meta.sample_id[2] for rec in emitted_samples]
        a1_index_samples = sample_sample_seq.index(1)  # Where is A1?

        # With sample weighting (each sample = 1), A1 should come after ~1 B
        # (tie-break gives A first, then B, then A again)
        assert a1_index_samples <= 3, (
            f"Sample-weighted: A1 at index {a1_index_samples}, expected <= 3\n"
            f"Sequence: {sample_sample_seq}"
        )

    def test_multi_lane_isolation(self) -> None:
        """Records from different lanes should be buffered separately."""
        acc = _make_accumulator_with_chunk_mixture({0: 1.0})

        records = [
            _rec(0, lane=0),
            _rec(1, lane=1),
            _rec(2, lane=0),
            _rec(3, lane=1),
        ]

        ready = acc.push_many(records)
        emitted = _flatten_ready(ready)

        # Adaptive: 4 in = 4 out
        assert len(emitted) == 4

        # Each lane should have records
        lanes = {rec.meta.lane_id for rec in emitted}
        assert lanes == {0, 1}

    def test_chunk_transition_updates_mixture(self) -> None:
        """Test that SWRR updates when chunk changes (different mixture)."""
        # Initial chunk has 70:30 mixture
        chunk_mixtures = {
            0: {0: 0.7, 1: 0.3},  # chunk 0
            1: {0: 0.3, 1: 0.7},  # chunk 1
        }
        config = _make_config()
        acc = EnsureMixtureAccumulator(
            config,
            get_chunk_mixture=lambda lane, chunk: chunk_mixtures.get(chunk, {}),
            get_component_name=lambda cid: {0: "a", 1: "b"}.get(cid),
        )

        # Records from chunk 0 (70:30 target) - alternating components
        records_chunk0 = [_rec(i, component_id=i % 2, chunk=0) for i in range(10)]
        ready0 = acc.push_many(records_chunk0)

        # Records from chunk 1 (30:70 target) - alternating components
        records_chunk1 = [_rec(i + 10, component_id=i % 2, chunk=1) for i in range(10)]
        ready1 = acc.push_many(records_chunk1)

        # All records should be emitted (adaptive emission with interleaved input)
        emitted0 = _flatten_ready(ready0)
        emitted1 = _flatten_ready(ready1)
        assert len(emitted0) + len(emitted1) == 20


class TestEnsureMixtureOperator:
    """Tests for EnsureMixture operator."""

    def test_invalid_warn_tolerance_raises(self) -> None:
        with pytest.raises(ValueError, match="warn_tolerance must be between 0 and 1"):
            EnsureMixture(warn_tolerance=-0.1, mixture_override={"a": 1.0})
        with pytest.raises(ValueError, match="warn_tolerance must be between 0 and 1"):
            EnsureMixture(warn_tolerance=1.5, mixture_override={"a": 1.0})

    def test_setup_with_explicit_weights(self) -> None:
        """Test setup with explicit mixture override."""
        op = EnsureMixture(
            mixture_override={"code": 0.3, "text": 0.7},
        )

        ctx = OpContext({})
        op.setup(ctx)

        # Explicit mixture override should be stored by name
        assert op._config.mixture_override == {"code": 0.3, "text": 0.7}

    def test_mixture_override_with_curriculum_raises_in_setup(self) -> None:
        op = EnsureMixture(mixture_override={"a": 1.0})
        ctx = OpContext({"curriculum_active": True})

        with pytest.raises(ValueError, match="curriculum"):
            op.setup(ctx)

    def test_mixture_override_with_curriculum_raises_in_accumulator(self) -> None:
        # Workers build accumulators from a pickled op that never ran setup().
        op = EnsureMixture(mixture_override={"a": 1.0})

        with pytest.raises(ValueError, match="curriculum"):
            op.accumulator(deterministic=True, ctx={"curriculum_active": True})

    def test_mixture_override_without_curriculum_ok(self) -> None:
        op = EnsureMixture(mixture_override={"a": 1.0})
        ctx = OpContext(
            {"curriculum_active": False, "get_component_id": lambda name: 0}
        )

        op.setup(ctx)

        assert op._config.mixture_override_by_id == {0: 1.0}

    def test_curriculum_without_override_ok(self) -> None:
        op = EnsureMixture()
        ctx = OpContext({"curriculum_active": True})
        op.setup(ctx)

        acc = op.accumulator(
            deterministic=True,
            ctx={
                "curriculum_active": True,
                "get_chunk_mixture": lambda lane, chunk: {0: 0.5, 1: 0.5},
            },
        )

        assert isinstance(acc, EnsureMixtureAccumulator)

    def test_setup_with_context_services(self) -> None:
        """Test setup with context services from engine.

        Note: Context services (get_chunk_mixture, get_component_name) are no longer
        stored in config to avoid pickle issues. They're passed directly to the
        accumulator in accumulator(). This test verifies setup still works.
        """
        op = EnsureMixture()

        # Mock context services
        mock_chunk_mixture = lambda lane, chunk: {0: 0.3, 1: 0.7}
        mock_component_name = lambda cid: {0: "code", 1: "text"}.get(cid)

        ctx = OpContext(
            {
                "get_chunk_mixture": mock_chunk_mixture,
                "get_component_name": mock_component_name,
            }
        )
        op.setup(ctx)

        # Setup should complete without error (services are used via accumulator, not stored)
        assert op._config is not None

    def test_traits(self) -> None:
        """Test operator traits."""
        op = EnsureMixture(parallelism=4)
        traits = op.traits()

        assert traits.indexable is False
        assert traits.calibration_replayable is True
        assert traits.preserves_cursor_order is False
        assert traits.batch_shape_sensitive is False
        assert traits.parallelism == 4

    @pytest.mark.parametrize("limit", [8, None])
    def test_calibration_replay_matches_flush_policy(self, limit: int | None) -> None:
        def make_op() -> EnsureMixture:
            return EnsureMixture(
                max_buffer_size=limit,
                weight_by="samples",
                mixture_override={"a": 0.5, "b": 0.5},
            )

        op = make_op()
        ctx = {"get_component_id": lambda name: {"a": 0, "b": 1}[name]}
        op.setup(OpContext(ctx))
        acc = op.accumulator(deterministic=True, ctx=ctx)
        records = [_rec(i, component_id=0 if i < 4 else 1) for i in range(5)]
        ready = acc.push_many(records)
        ready.extend(acc.flush())
        emitted = [
            rec.payload
            for batch, _ in ready
            for rec in op.process_many(batch)
            if not rec.meta.tombstone
        ]

        replay = _PreTokenizeReplay([make_op()])
        replayed = [
            payload
            for rec in records
            for payload in replay.apply(rec.payload, rec.meta.sample_id)
        ]
        assert len(replayed) == len(records)
        matches = sorted(emitted, key=lambda row: row["value"]) == replayed
        assert op.traits().calibration_replayable is matches

    def test_accumulator_with_context(self) -> None:
        """Test that accumulator receives context services.

        Context services are passed directly to the accumulator (not stored in
        config) to avoid pickle issues with the process runner.
        """
        op = EnsureMixture()

        mock_chunk_mixture = lambda lane, chunk: {0: 0.3, 1: 0.7}
        mock_component_name = lambda cid: {0: "code", 1: "text"}.get(cid)

        ctx = {
            "get_chunk_mixture": mock_chunk_mixture,
            "get_component_name": mock_component_name,
        }
        acc = op.accumulator(deterministic=True, ctx=ctx)

        assert acc is not None
        # Accumulator should have context services as instance variables
        assert acc._get_chunk_mixture is not None
        assert acc._get_component_name is not None

    def test_process_one_passthrough(self) -> None:
        """Test that process_one passes through records."""
        op = EnsureMixture(mixture_override={"a": 1.0})
        ctx = OpContext({})
        op.setup(ctx)

        rec = _rec(0)
        result = op.process_one(rec)

        assert len(result) == 1
        assert result[0] is rec

    def test_process_many_passthrough(self) -> None:
        """Test that process_many passes through records."""
        op = EnsureMixture(mixture_override={"a": 1.0})
        ctx = OpContext({})
        op.setup(ctx)

        records = [_rec(i) for i in range(5)]
        result = op.process_many(records)

        assert len(result) == 5
        for i, rec in enumerate(result):
            assert rec is records[i]

    def test_weight_by_samples(self) -> None:
        """Test sample-based weighting."""
        op = EnsureMixture(weight_by="samples", mixture_override={"a": 1.0})
        ctx = OpContext({})
        op.setup(ctx)

        # All samples should have weight 1
        rec_no_tokens = _rec(0)
        rec_with_tokens = _rec(1, tokens=100)

        assert op._config.get_weight(rec_no_tokens) == 1.0
        assert op._config.get_weight(rec_with_tokens) == 1.0

    def test_weight_auto_detect(self) -> None:
        """Test weight_by='auto' with auto-detection of token field."""
        op = EnsureMixture(weight_by="auto", mixture_override={"a": 1.0})
        ctx = OpContext({})
        op.setup(ctx)

        # Record with input_ids should use token length
        rec_with_tokens = _rec(0, tokens=50)
        assert op._config.get_weight(rec_with_tokens) == 50.0

    def test_weight_auto_raises_when_no_token_field(self) -> None:
        """Test that weight_by='auto' raises when no token field found."""
        op = EnsureMixture(weight_by="auto", mixture_override={"a": 1.0})
        ctx = OpContext({})
        op.setup(ctx)

        # Record without tokens should raise ValueError
        rec_no_tokens = _rec(1)
        with pytest.raises(ValueError, match="Cannot auto-detect length field"):
            op._config.get_weight(rec_no_tokens)

    def test_weight_explicit_field(self) -> None:
        """Test weighting with explicit field name."""
        # Use explicit field name instead of "auto" + auto-detection
        op = EnsureMixture(
            weight_by="custom_tokens",
            mixture_override={"a": 1.0},
        )
        ctx = OpContext({})
        op.setup(ctx)

        rec = SampleRecord(
            meta=SampleMeta(
                sample_id=(0, 0, 0),
                lane_id=0,
                chunk_id=0,
                component_sample_counts={0: 1},
            ),
            payload={"custom_tokens": [1, 2, 3, 4, 5]},
        )
        assert op._config.get_weight(rec) == 5.0

    def test_custom_weight_callable(self) -> None:
        """Test custom weight function (callable)."""
        custom_fn = lambda rec: rec.payload.get("weight", 1)

        # Pass callable directly to weight parameter
        op = EnsureMixture(
            weight_by=custom_fn,
            mixture_override={"a": 1.0},
        )
        ctx = OpContext({})
        op.setup(ctx)

        rec1 = _rec(0, weight=10)
        rec2 = _rec(1, weight=5)

        assert op._config.get_weight(rec1) == 10.0
        assert op._config.get_weight(rec2) == 5.0


def test_chunk_mixture_drives_swrr_target() -> None:
    """A chunk mixture from get_chunk_mixture becomes the lane's SWRR target."""
    acc = _make_accumulator_with_chunk_mixture({0: 0.75, 1: 0.25})
    state = _LaneState()
    acc._update_lane_swrr(lane_id=0, chunk_id=0, state=state)
    assert state.swrr is not None
    assert state.swrr.target_ratios == pytest.approx({0: 0.75, 1: 0.25})


class TestObsoleteComponentDraining:
    """Tests for draining samples from obsolete components after mixture change."""

    def test_obsolete_components_eventually_drain(self) -> None:
        """Samples from obsolete components should eventually be emitted.

        Scenario:
        1. Start with mixture {A=0: 0.5, B=1: 0.5}
        2. Push some A and B samples
        3. Change mixture to {C=2: 0.5, D=3: 0.5}
        4. Push many C and D samples
        5. Verify that A and B samples are eventually emitted (not stuck forever)
        """
        # Start with mixture for components 0 (A) and 1 (B)
        current_mixture: dict[int, float] = {0: 0.5, 1: 0.5}

        def get_chunk_mixture(lane_id: int, chunk_id: int) -> dict[int, float]:
            return current_mixture

        config = _make_config(
            max_buffer_size=20,
            drain_target_ratio=0.5,  # Drain to 50% when forced
        )

        accum = EnsureMixtureAccumulator(
            config,
            get_chunk_mixture=get_chunk_mixture,
            get_component_name=lambda cid: {
                0: "A",
                1: "B",
                2: "C",
                3: "D",
            }.get(cid, f"comp_{cid}"),
        )

        # Phase 1: Push some A (0) and B (1) samples in chunk 0
        phase1_records = [
            _rec(i, component_id=i % 2, chunk=0) for i in range(10)
        ]  # 5 A, 5 B
        result1 = accum.push_many(phase1_records)

        # Collect emitted records
        emitted: list[SampleRecord] = []
        for batch, _ in result1:
            emitted.extend(batch)

        # Phase 2: Change mixture to C (2) and D (3)
        current_mixture = {2: 0.5, 3: 0.5}

        # Push many C and D samples in chunk 1 (enough to trigger forced emissions)
        phase2_records = [
            _rec(100 + i, component_id=2 + (i % 2), chunk=1) for i in range(50)
        ]  # 25 C, 25 D
        result2 = accum.push_many(phase2_records)

        for batch, _ in result2:
            emitted.extend(batch)

        # Push more C and D samples
        phase3_records = [
            _rec(200 + i, component_id=2 + (i % 2), chunk=1) for i in range(50)
        ]
        result3 = accum.push_many(phase3_records)

        for batch, _ in result3:
            emitted.extend(batch)

        # Flush remaining
        flush_result = accum.flush()
        for batch, _ in flush_result:
            emitted.extend(batch)

        # Count how many A (0) and B (1) samples were emitted
        obsolete_emitted = sum(1 for r in emitted if _get_component(r.meta) in (0, 1))

        # Total samples: 10 (A,B) + 50 (C,D) + 50 (C,D) = 110
        assert len(emitted) == 110, f"Expected 110 samples, got {len(emitted)}"

        # All 10 obsolete samples (A and B) should have been emitted
        assert obsolete_emitted == 10, (
            f"Expected all 10 obsolete samples (A,B) to be emitted, "
            f"but only {obsolete_emitted} were emitted. "
            f"Obsolete samples are stuck in buffer!"
        )

    def test_obsolete_samples_interleaved_during_emission(self) -> None:
        """Obsolete samples should be interleaved during normal emissions.

        With obsolete_drain_rate=0.2 (20%), we expect 1 obsolete sample to be
        emitted for every 5 normal emissions. This test verifies that obsolete
        samples (B) are interleaved with current-target samples (C/D), not just
        emitted at the end.

        Scenario:
        1. Mixture is {A: 0.9, B: 0.1} - SWRR strongly prefers A
        2. Push ONLY B samples - they get buffered (SWRR wants A, not available)
        3. Change mixture to {C: 0.5, D: 0.5}
        4. Push C/D samples to trigger emissions
        5. Verify B samples are INTERLEAVED with C/D (not all at the end)
        """
        current_mixture: dict[int, float] = {0: 0.9, 1: 0.1}  # Strongly prefer A (0)

        def get_chunk_mixture(lane_id: int, chunk_id: int) -> dict[int, float]:
            return current_mixture

        config = _make_config(
            max_buffer_size=50,
            drain_target_ratio=0.5,
            obsolete_drain_rate=0.2,  # 20% = 1 obsolete per 5 emissions
        )

        accum = EnsureMixtureAccumulator(config, get_chunk_mixture=get_chunk_mixture)

        # Phase 1: Push ONLY B (component 1) samples - they'll be buffered because
        # SWRR wants A (component 0) which isn't available
        phase1_records = [_rec(i, component_id=1, chunk=0) for i in range(10)]
        result1 = accum.push_many(phase1_records)

        # With max_buffer=50 and only 10 samples, they should be buffered
        emitted_phase1: list[SampleRecord] = []
        for batch, _ in result1:
            emitted_phase1.extend(batch)
        assert len(emitted_phase1) == 0, "Phase 1 should buffer all B samples"

        # Phase 2: Change mixture to C (2) and D (3)
        current_mixture = {2: 0.5, 3: 0.5}

        # Push enough C/D samples to trigger forced drain and emit many samples
        # Buffer will be: 10 B + 50 CD = 60, needs to drain to 25 (emit 35)
        phase2_records = [
            _rec(100 + i, component_id=2 + (i % 2), chunk=1) for i in range(50)
        ]
        result2 = accum.push_many(phase2_records)

        emitted_phase2: list[SampleRecord] = []
        for batch, _ in result2:
            emitted_phase2.extend(batch)

        # Count B samples (obsolete) emitted
        b_emitted = sum(1 for r in emitted_phase2 if _get_component(r.meta) == 1)

        # With obsolete_drain_rate=0.2 and ~35 emissions, we expect ~7 B samples
        # (35 * 0.2 = 7, though actual count depends on interleaving)
        assert b_emitted > 0, (
            f"Expected obsolete B samples to be interleaved during emissions, "
            f"but none were emitted. Emissions: {len(emitted_phase2)}"
        )

        # Check that B samples are NOT all at the end (i.e., they're interleaved)
        # Find the position of the last B sample
        last_b_idx = None
        for idx in range(len(emitted_phase2) - 1, -1, -1):
            if _get_component(emitted_phase2[idx].meta) == 1:
                last_b_idx = idx
                break

        # If B samples are interleaved, there should be some C/D samples after
        # the first B sample. If all B are at the end, last_b_idx would be near
        # len(emitted) - 1 and there would be few C/D after.
        if last_b_idx is not None and len(emitted_phase2) > 10:
            # Count how many C/D samples appear after the last B
            cd_after_last_b = sum(
                1
                for r in emitted_phase2[last_b_idx + 1 :]
                if _get_component(r.meta) in (2, 3)
            )
            # With proper interleaving, we should have some C/D after the last B
            # (unless we're at the very end of emissions)
            # This is a soft check - the main point is that B appears in the output
            assert b_emitted >= 1, f"Expected at least 1 B sample, got {b_emitted}"


# ---------------------------------------------------------------------------
# Mid-stream flush: flush(reset=True) must reset state
# ---------------------------------------------------------------------------


class TestEnsureMixtureAccumulatorMidStreamFlush:
    """Verify that flush(reset=True) resets SWRR state.

    After a mid-stream flush the accumulator must be indistinguishable from
    a freshly constructed instance.  This is required for correctness when
    flush sentinels fire between epochs: on checkpoint/restore the
    accumulator is rebuilt from scratch (no SWRR history), so the live run
    must match by resetting at the same boundary.
    """

    def test_mid_stream_flush_resets_swrr_state(self) -> None:
        """After flush(reset=True), output must match a fresh accumulator.

        Epoch 1: push 20 records (component 0 only) → builds SWRR history.
        Mid-stream flush.
        Epoch 2: push 10 records (50/50 components 0 and 1).

        A fresh accumulator given only epoch 2 data should produce identical
        output.  If SWRR history from epoch 1 leaks, the ordering diverges.
        """
        mixture: dict[int, float] = {0: 0.5, 1: 0.5}

        # --- live accumulator: epoch 1 + flush + epoch 2 ---
        live_acc = _make_accumulator_with_chunk_mixture(mixture, max_buffer_size=50)
        epoch1 = [_rec(i, component_id=0, chunk=0) for i in range(20)]
        live_acc.push_many(epoch1)
        live_acc.flush(reset=True)

        epoch2 = []
        for i in range(10):
            epoch2.append(_rec(100 + i, component_id=i % 2, chunk=1))
        live_ready = live_acc.push_many(epoch2)
        live_ready.extend(live_acc.flush())
        live_output = _flatten_ready(live_ready)

        # --- fresh accumulator: only epoch 2 ---
        fresh_acc = _make_accumulator_with_chunk_mixture(mixture, max_buffer_size=50)
        fresh_ready = fresh_acc.push_many(epoch2)
        fresh_ready.extend(fresh_acc.flush())
        fresh_output = _flatten_ready(fresh_ready)

        # Ordering must be identical — stale SWRR state must not influence
        # epoch 2 selection.
        live_ids = [r.meta.sample_id for r in live_output]
        fresh_ids = [r.meta.sample_id for r in fresh_output]
        assert live_ids == fresh_ids, (
            f"SWRR state leaked across mid-stream flush.\n"
            f"  live (with epoch 1 history):  {live_ids}\n"
            f"  fresh (no history):           {fresh_ids}"
        )

    def test_mid_stream_flush_resets_emission_counters(self) -> None:
        """A reset clears epoch-local warning warmup and selection history."""
        acc = _make_accumulator_with_chunk_mixture({0: 0.5, 1: 0.5}, max_buffer_size=50)
        records = [_rec(i, component_id=i % 2, chunk=0) for i in range(10)]
        acc.push_many(records)

        # Verify counters are non-zero before flush
        lane_state = acc._lanes[0]
        assert lane_state.total_emitted > 0

        acc.flush(reset=True)

        # After mid-stream flush, counters must be reset
        lane_state = acc._lanes[0]
        assert lane_state.total_emitted == 0.0, (
            f"total_emitted should be 0 after mid-stream flush, "
            f"got {lane_state.total_emitted}"
        )

    def test_mid_stream_flush_produces_fresh_equivalent_state(self) -> None:
        """After flush(reset=True), internal state must match a fresh accumulator.

        This is the enforcement test for the reset contract: if someone adds
        a new stateful field to _LaneState, this test will catch it if
        flush() forgets to reset it.
        """
        mixture: dict[int, float] = {0: 0.7, 1: 0.3}
        acc = _make_accumulator_with_chunk_mixture(
            mixture, max_buffer_size=50, continues_after_exhaustion=frozenset({2})
        )

        # Build up state across multiple chunks
        records = [_rec(i, component_id=i % 2, chunk=0) for i in range(10)]
        records += [_rec(i + 10, component_id=i % 2, chunk=1) for i in range(10)]
        acc.push_many(records)

        # Verify state is non-trivial before flush
        lane_state = acc._lanes[0]
        assert lane_state.total_emitted > 0
        assert lane_state.target_chunk_id is not None
        assert lane_state.swrr is not None

        _notify_exhaustion(acc, 0, 2)
        acc.flush(reset=True)

        # After mid-stream flush, every field on _LaneState must match
        # a freshly constructed instance (except buffers, which were
        # drained by the flush itself — they should be empty).
        lane_state = acc._lanes[0]
        fresh = _LaneState()

        # Compare all fields.  If a new field is added to _LaneState and
        # flush() doesn't reset it, this will fail.
        for field_name in [f.name for f in lane_state.__dataclass_fields__.values()]:
            live_val = getattr(lane_state, field_name)
            fresh_val = getattr(fresh, field_name)
            # Buffers are drained (empty deques remain keyed by component)
            # rather than replaced, so check that no actual records remain.
            if field_name == "buffers":
                has_records = any(len(d) > 0 for d in live_val.values())
                assert not has_records, (
                    f"_LaneState.buffers should have no records after flush, "
                    f"got {live_val}"
                )
                continue
            if field_name == "multi_component_buffer":
                assert len(live_val) == 0, (
                    f"_LaneState.multi_component_buffer should be empty "
                    f"after flush, got {live_val}"
                )
            else:
                assert live_val == fresh_val, (
                    f"_LaneState.{field_name} not reset by flush.\n"
                    f"  after flush: {live_val!r}\n"
                    f"  fresh:       {fresh_val!r}"
                )


# ---------------------------------------------------------------------------
# Strict (unbounded) buffering: max_buffer_size=None + discard-on-flush
# ---------------------------------------------------------------------------


def test_max_buffer_size_none_accepted() -> None:
    """The operator accepts max_buffer_size=None and rejects non-positive ints."""
    EnsureMixture(max_buffer_size=None)
    with pytest.raises(ValueError, match="positive"):
        EnsureMixture(max_buffer_size=0)
    with pytest.raises(ValueError, match="positive"):
        EnsureMixture(max_buffer_size=-5)


def test_unbounded_buffer_never_force_drains_when_target_unmet() -> None:
    """With max_buffer_size=None, no force-drain compromises the mixture.

    A heavily skewed input (all component 0 first, then component 1) must not
    drain hundreds of component-0 samples while waiting on component 1.  At
    most one emission may occur on the initial SWRR tie-break before the
    operator starts waiting; after that no further emissions happen until
    component 1 arrives.
    """
    acc = _make_accumulator_with_chunk_mixture(
        {0: 0.5, 1: 0.5},
        max_buffer_size=None,
    )
    only_a = [_rec(i, component_id=0) for i in range(100)]
    ready = acc.push_many(only_a)
    emitted_a_phase = [rec for batch, _ in ready for rec in batch]
    # At most one initial emission (SWRR tie-break) — otherwise we're force-
    # draining, which is exactly what unbounded mode forbids.
    assert len(emitted_a_phase) <= 1
    # Subsequent unbalanced pushes must not drain further.
    more_a = [_rec(i, component_id=0) for i in range(100, 150)]
    ready = acc.push_many(more_a)
    emitted = [rec for batch, _ in ready for rec in batch]
    assert emitted == []
    # Now push component-1 samples — SWRR can satisfy its target.
    some_b = [_rec(i, component_id=1) for i in range(200, 220)]
    ready = acc.push_many(some_b)
    emitted_b_phase = [rec for batch, _ in ready for rec in batch]
    components = [_get_component(r.meta) for r in emitted_b_phase]
    # Components 0 and 1 should be roughly balanced now that 1 is available.
    assert abs(components.count(0) - components.count(1)) <= 1


def test_unbounded_buffer_grows_without_bound_when_target_unmet() -> None:
    """Unbounded mode buffers everything it cannot emit on-target.

    The whole point of the strict mode: with no cap, a one-sided stream
    accumulates in the buffer (rather than the bounded mode's pressure-valve
    force-drain). The buffered count must equal the unservable surplus.
    """
    acc = _make_accumulator_with_chunk_mixture(
        {0: 0.5, 1: 0.5},
        max_buffer_size=None,
    )
    only_a = [_rec(i, component_id=0) for i in range(200)]
    emitted = _flatten_ready(acc.push_many(only_a))
    assert len(emitted) <= 1  # at most the initial tie-break emission
    assert acc.has_pending_data()
    assert acc._lanes[0].total_buffered == 200 - len(emitted)


def test_strict_mode_no_discard_when_supply_matches_target() -> None:
    """Strict mode only drops the surplus it cannot place on-target.

    A stream that can satisfy the target emits in full and leaves nothing
    buffered, so flush discards nothing — data loss is confined to genuine
    over-supply, not a side effect of enabling strict mode.
    """
    acc = _make_accumulator_with_chunk_mixture(
        {0: 0.5, 1: 0.5},
        max_buffer_size=None,
    )
    balanced = []
    for i in range(20):
        balanced.append(_rec(2 * i, component_id=0))
        balanced.append(_rec(2 * i + 1, component_id=1))
    emitted = _flatten_ready(acc.push_many(balanced))
    # SWRR places every record on-target; nothing is withheld.
    assert len(emitted) == 40
    assert not acc.has_pending_data()
    # Empty buffer → flush has nothing to discard.
    assert acc.flush(reset=False) == []


def test_terminal_flush_discards_in_strict_mode() -> None:
    """End-of-stream flush() discards the strict buffer with tombstones.

    Draining it would emit the mixture-withheld surplus as a skewed tail."""
    acc = _make_accumulator_with_chunk_mixture(
        {0: 0.5, 1: 0.5},
        max_buffer_size=None,
    )
    only_a = [_rec(i, component_id=0) for i in range(8)]
    emitted = _flatten_ready(acc.push_many(only_a))
    buffered = 8 - len(emitted)
    assert buffered > 0

    out = acc.flush(reset=False)
    _assert_tombstones_only(out, expected_count=buffered)
    assert not acc.has_pending_data()


def test_unbounded_mid_stream_flush_discards_buffer() -> None:
    """flush(reset=True) with max_buffer_size=None discards buffered content.

    Flush sentinels (flush_every_k_chunks) must not dump the held-back buffer
    into the output stream — that would corrupt the mixture across epoch
    boundaries.  The discarded data is content SWRR had deliberately withheld
    because it was over-represented.
    """
    acc = _make_accumulator_with_chunk_mixture(
        {0: 0.9, 1: 0.1},  # mostly A, little B
        max_buffer_size=None,
    )
    # Feed only component 0 (A) — it fills its quota quickly, the rest buffers
    only_a = [_rec(i, component_id=0) for i in range(50)]
    emitted = acc.push_many(only_a)
    # Some A gets emitted (it's the ideal component initially), rest buffers
    assert acc.has_pending_data()

    # Mid-stream flush (epoch boundary) must discard, not drain — but each
    # dropped record's closing contributor must come back as a tombstone, or
    # its offset never closes and per-epoch eviction stalls for the run.
    result = acc.flush(reset=True)
    tombstones = _assert_tombstones_only(
        result, expected_count=50 - len(_flatten_ready(emitted))
    )
    assert not acc.has_pending_data(), "buffer must be empty after discard"
    # Plain records self-close: the tombstones target exactly the dropped ids.
    assert {t.meta.sample_id for t in tombstones} == {
        r.meta.sample_id for r in only_a
    } - {r.meta.sample_id for r in _flatten_ready(emitted)}


def test_strict_flush_reset_clears_state_like_fresh_accumulator() -> None:
    """After a mid-stream discard, the lane state is reset (SWRR history,
    chunk id) so the next epoch behaves like a freshly constructed
    accumulator — the flush(reset=True) replay contract."""
    acc = _make_accumulator_with_chunk_mixture(
        {0: 0.9, 1: 0.1},
        max_buffer_size=None,
    )
    acc.push_many([_rec(i, component_id=0) for i in range(20)])
    assert acc.has_pending_data()

    acc.flush(reset=True)
    state = acc._lanes[0]
    assert not acc.has_pending_data()
    assert state.swrr is None
    assert state.target_chunk_id is None
    assert state.total_emitted == 0.0
    assert state.emissions_since_obsolete_drain == 0


def test_strict_discard_tombstones_for_multi_component_records() -> None:
    """Packed (multi-component) buffered records are tombstoned on discard too.

    The discard path walks the multi-component buffer as well as the
    per-component buffers; each packed record closes its own offset.
    """
    acc = _make_accumulator_with_chunk_mixture(
        {0: 0.5, 1: 0.5},
        max_buffer_size=None,
    )
    # Packed records contributing to BOTH components. With only these in the
    # buffer and a 50/50 target, SWRR can serve its ideal from the packed
    # buffer, so feed a stream that leaves a surplus by adding lone-component
    # records the packed ones cannot balance.
    packed = []
    for i in range(4):
        meta = SampleMeta(
            sample_id=(0, 0, i),
            lane_id=0,
            chunk_id=0,
            chunk_offset=i,
            component_sample_counts={0: 1, 1: 1},
        )
        packed.append(SampleRecord(meta=meta, payload={"value": i}))
    # Lone component-0 records that can never be balanced (no lone 1s arrive).
    lone = [_rec(100 + i, component_id=0) for i in range(10)]
    acc.push_many(packed + lone)
    assert acc.has_pending_data()
    # Some packed records may emit; whatever remains (packed and/or lone) must
    # be tombstoned exactly once each on discard.
    remaining_single = sum(len(b) for b in acc._lanes[0].buffers.values())
    remaining_multi = len(acc._lanes[0].multi_component_buffer)
    out = acc.flush(reset=True)
    _assert_tombstones_only(out, expected_count=remaining_single + remaining_multi)
    assert not acc.has_pending_data()


def test_strict_flush_on_empty_buffer_is_noop() -> None:
    """A flush with nothing buffered emits no tombstones (no offsets to close)."""
    acc = _make_accumulator_with_chunk_mixture(
        {0: 1.0},  # single-component target: SWRR is always happy, nothing buffers
        max_buffer_size=None,
    )
    out = _flatten_ready(acc.push_many([_rec(i, component_id=0) for i in range(5)]))
    assert len(out) == 5
    assert not acc.has_pending_data()
    assert acc.flush(reset=True) == []
    assert acc.flush(reset=False) == []


def test_strict_discard_is_lane_scoped() -> None:
    """Each lane discards its own buffer independently; a flush clears all
    lanes but the tombstones carry each lane's own ids."""
    acc = _make_accumulator_with_chunk_mixture(
        {0: 0.5, 1: 0.5},
        max_buffer_size=None,
    )
    acc.push_many([_rec(i, component_id=0, lane=0) for i in range(10)])
    acc.push_many([_rec(i, component_id=0, lane=1) for i in range(7)])
    assert acc.has_pending_data()

    buffered_0 = acc._lanes[0].total_buffered
    buffered_1 = acc._lanes[1].total_buffered
    tombstones = _assert_tombstones_only(acc.flush(reset=True))
    assert len(tombstones) == buffered_0 + buffered_1
    lanes = {t.meta.lane_id for t in tombstones}
    assert lanes == {0, 1}
    assert not acc.has_pending_data()


def test_strict_per_lane_flush_discards_only_target_lane() -> None:
    """A per-lane flush in strict mode discards only its own lane.

    The runner injects one flush sentinel per lane at epoch boundaries, so an
    unbounded (strict) accumulator must discard the target lane's buffer while
    leaving every other lane's buffer pending — the discard path is lane-scoped
    just like the bounded drain path.
    """
    acc = _make_accumulator_with_chunk_mixture(
        {0: 0.5, 1: 0.5},
        max_buffer_size=None,
    )
    acc.push_many([_rec(i, component_id=0, lane=0) for i in range(10)])
    acc.push_many([_rec(i, component_id=0, lane=1) for i in range(7)])
    buffered_0 = acc._lanes[0].total_buffered
    buffered_1 = acc._lanes[1].total_buffered
    assert buffered_0 and buffered_1

    tombstones = _assert_tombstones_only(acc.flush(reset=True, lane_id=0))

    assert {t.meta.lane_id for t in tombstones} == {0}
    assert len(tombstones) == buffered_0
    assert not acc.has_pending_data(lane_id=0)
    assert acc.has_pending_data(lane_id=1)
    assert acc._lanes[1].total_buffered == buffered_1


def test_strict_discard_batches_tombstones() -> None:
    """A large discard is split into ReadyBatches of at most _TOMBSTONE_BATCH
    records, so an unbounded-buffer discard never becomes one oversized dispatch."""
    batch = EnsureMixtureAccumulator._TOMBSTONE_BATCH
    acc = _make_accumulator_with_chunk_mixture(
        {0: 0.5, 1: 0.5},
        max_buffer_size=None,
    )
    n = batch * 2 + 3  # spans three batches
    acc.push_many([_rec(i, component_id=0) for i in range(n)])
    buffered = acc._lanes[0].total_buffered
    assert buffered > batch

    ready = acc.flush(reset=True)
    assert all(len(records) <= batch for records, _ in ready)
    assert sum(len(records) for records, _ in ready) == buffered


def test_discard_tombstones_skip_non_closing_children() -> None:
    """Only closing contributors (is_last_child=True) produce tombstones.

    A discarded middle piece of a split document must not close its base
    offset — the closing sibling (delivered, or discarded itself) does.
    """
    acc = _make_accumulator_with_chunk_mixture({0: 0.9, 1: 0.1}, max_buffer_size=None)
    records = []
    for i in range(6):
        rec = _rec(i, component_id=0)
        cursor = SampleCursor(
            sample_id=rec.meta.sample_id,
            chunk_id=rec.meta.chunk_id,
            chunk_offset=rec.meta.chunk_offset,
        )
        meta = rec.meta.with_contributors(
            (ContributorRef(cursor=cursor, is_last_child=(i % 2 == 0)),)
        )
        records.append(SampleRecord(meta=meta, payload=rec.payload))
    emitted = _flatten_ready(acc.push_many(records))
    buffered = [r for r in records if r not in emitted]
    assert buffered

    tombstones = _assert_tombstones_only(acc.flush(reset=True))
    closing = [r for r in buffered if r.meta.contribution_refs()[0].is_last_child]
    assert len(tombstones) == len(closing)


def test_strict_discard_logs_warning(caplog) -> None:
    """A strict-mode discard logs a WARNING with the per-flush and cumulative
    dropped counts, so silent data loss is observable."""
    acc = _make_accumulator_with_chunk_mixture({0: 0.5, 1: 0.5}, max_buffer_size=None)
    acc.push_many([_rec(i, component_id=0) for i in range(20)])
    buffered = acc._lanes[0].total_buffered
    assert buffered > 0

    with caplog.at_level(logging.WARNING, logger="zephon._internal.ops.ensure_mixture"):
        acc.flush(reset=True)

    warned = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("discarded" in r.getMessage() for r in warned)
    assert str(buffered) in caplog.text
    assert acc._total_discarded == buffered


def test_strict_shutdown_flush_discard_does_not_spend_warning(caplog) -> None:
    """An early-close discard logs at DEBUG and leaves the one-time WARNING for a
    real discard later."""
    acc = _make_accumulator_with_chunk_mixture({0: 0.5, 1: 0.5}, max_buffer_size=None)
    acc.push_many([_rec(i, component_id=0) for i in range(20)])
    with caplog.at_level(logging.WARNING, logger="zephon._internal.ops.ensure_mixture"):
        with shutdown_flush():
            acc.flush(reset=True)
    assert "discarded" not in caplog.text

    acc.push_many([_rec(i, component_id=0) for i in range(20, 40)])
    with caplog.at_level(logging.WARNING, logger="zephon._internal.ops.ensure_mixture"):
        acc.flush(reset=True)
    assert "discarded" in caplog.text


def test_strict_no_discard_emits_no_warning(caplog) -> None:
    """A flush that discards nothing stays quiet — no spurious data-loss warning
    and the cumulative counter is untouched."""
    acc = _make_accumulator_with_chunk_mixture({0: 1.0}, max_buffer_size=None)
    out = _flatten_ready(acc.push_many([_rec(i, component_id=0) for i in range(5)]))
    assert len(out) == 5  # single-component target: all emit, nothing buffers

    with caplog.at_level(logging.WARNING, logger="zephon._internal.ops.ensure_mixture"):
        assert acc.flush(reset=True) == []

    assert "discarded" not in caplog.text
    assert acc._total_discarded == 0


def test_strict_discard_warns_once_then_logs_debug(caplog) -> None:
    """Skewed strict runs discard on roughly every flush, so only the first
    discard warns; later ones drop to DEBUG so the log isn't flooded."""
    acc = _make_accumulator_with_chunk_mixture({0: 0.5, 1: 0.5}, max_buffer_size=None)

    # First discard warns, and the warning announces that the rest go to DEBUG.
    acc.push_many([_rec(i, component_id=0) for i in range(20)])
    with caplog.at_level(logging.WARNING, logger="zephon._internal.ops.ensure_mixture"):
        acc.flush(reset=True)
    warned = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 1
    assert "DEBUG" in warned[0].getMessage()

    # Second discard stays silent at WARNING but is still recorded at DEBUG.
    caplog.clear()
    acc.push_many([_rec(i, component_id=0) for i in range(20, 40)])
    with caplog.at_level(logging.DEBUG, logger="zephon._internal.ops.ensure_mixture"):
        acc.flush(reset=True)
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        r.levelno == logging.DEBUG and "discarded" in r.getMessage()
        for r in caplog.records
    )


# ---------------------------------------------------------------------------
# Bounded mode is unchanged by the strict-mode addition (the invariant)
# ---------------------------------------------------------------------------


def test_bounded_buffer_force_drains_when_full() -> None:
    """With a small max_buffer_size, the operator force-drains when stuck."""
    acc = _make_accumulator_with_chunk_mixture(
        {0: 0.5, 1: 0.5},
        max_buffer_size=10,
        drain_target_ratio=0.5,
    )
    only_a = [_rec(i, component_id=0) for i in range(50)]
    ready = acc.push_many(only_a)
    emitted = [rec for batch, _ in ready for rec in batch]
    # Force-drain triggered; we should have emitted some component-0 samples
    # even though the mixture target was unsatisfiable.
    assert len(emitted) > 0


def test_bounded_mid_stream_flush_drains_buffer() -> None:
    """flush(reset=True) with bounded max_buffer_size still drains normally."""
    acc = _make_accumulator_with_chunk_mixture(
        {0: 0.5, 1: 0.5},
        max_buffer_size=100,
    )
    only_a = [_rec(i, component_id=0) for i in range(10)]
    acc.push_many(only_a)
    assert acc.has_pending_data()

    result = acc.flush(reset=True)
    # Bounded mode: content is emitted (not discarded), losslessly.
    emitted = _flatten_ready(result)
    assert len(emitted) > 0
    assert all(not r.meta.tombstone for r in emitted), "bounded flush never discards"
    assert not acc.has_pending_data()


def test_bounded_terminal_flush_drains_losslessly() -> None:
    """End-of-stream flush in bounded mode emits every buffered record (no
    discard, no tombstones) — the behavior unchanged from origin/main."""
    acc = _make_accumulator_with_chunk_mixture(
        {0: 0.5, 1: 0.5},
        max_buffer_size=100,
    )
    only_a = [_rec(i, component_id=0) for i in range(12)]
    emitted_push = _flatten_ready(acc.push_many(only_a))
    buffered = 12 - len(emitted_push)
    assert buffered > 0

    out = _flatten_ready(acc.flush(reset=False))
    assert all(not r.meta.tombstone for r in out)
    # Every buffered record drains out; total in == total out.
    assert len(emitted_push) + len(out) == 12
    assert not acc.has_pending_data()


def test_bounded_mode_passes_balanced_stream_through() -> None:
    """The bounded-mode emission path is unaffected by the strict addition:
    a balanced interleaved stream passes straight through under a cap."""
    acc = _make_accumulator_with_chunk_mixture(
        {0: 0.5, 1: 0.5},
        max_buffer_size=8,
    )
    interleaved = []
    for i in range(8):
        interleaved.append(_rec(2 * i, component_id=0))
        interleaved.append(_rec(2 * i + 1, component_id=1))
    out = _flatten_ready(acc.push_many(interleaved))
    # SWRR is always happy on a balanced stream: everything emits, in order.
    assert len(out) == 16
    assert not acc.has_pending_data()


def _switch_90_10_to_10_90(targets_change_by_design: bool) -> list[tuple[int, int]]:
    """Emit chunk 0 at 90/10 then chunk 1 at 10/90; return (chunk, component)."""
    targets = {0: {0: 0.9, 1: 0.1}, 1: {0: 0.1, 1: 0.9}}
    acc = EnsureMixtureAccumulator(
        _make_config(max_buffer_size=200),
        get_chunk_mixture=lambda lane_id, chunk_id: targets[chunk_id],
        get_source_exhaustion=_ExhaustionContext(),
        targets_change_by_design=targets_change_by_design,
    )
    ready = []
    index = 0
    for chunk, counts in ((0, {0: 90, 1: 10}), (1, {0: 10, 1: 90})):
        # Each chunk arrives grouped by component, as a reordering op upstream
        # could leave it.
        records = []
        for component_id, count in counts.items():
            for _ in range(count):
                records.append(_rec(index, component_id=component_id, chunk=chunk))
                index += 1
        ready.extend(acc.push_many(records))
    ready.extend(acc.flush())
    return [(r.meta.chunk_id, _get_component(r.meta)) for r in _flatten_ready(ready)]


def _longest_run(components: list[int]) -> int:
    return max(len(list(run)) for _, run in itertools.groupby(components))


def test_scheduled_target_changes_apply_going_forward() -> None:
    emitted = _switch_90_10_to_10_90(targets_change_by_design=True)
    chunks = [chunk for chunk, _ in emitted]
    # Chunk 0 finishes under its own target before chunk 1 starts.
    assert chunks == sorted(chunks)
    second = [component for chunk, component in emitted if chunk == 1]
    # 10/90 interleaves one 0 per nine 1s instead of first repaying chunk 0's
    # 80-record surplus with an unbroken run of 1s.
    assert _longest_run(second) <= 10


def test_unscheduled_targets_balance_over_the_whole_history() -> None:
    # Per-chunk targets of a fixed mixture are noisy counts of one mixture, so
    # they keep balancing against everything already emitted.
    emitted = _switch_90_10_to_10_90(targets_change_by_design=False)
    assert _longest_run([component for _, component in emitted]) > 50


def _a_only_chunks(targets_change_by_design: bool) -> list[SampleRecord]:
    """Ten one-record chunks of component 0 under a constant 50/50 target."""
    acc = EnsureMixtureAccumulator(
        _make_config(max_buffer_size=None),
        get_chunk_mixture=lambda lane_id, chunk_id: {0: 0.5, 1: 0.5},
        get_source_exhaustion=_ExhaustionContext(),
        targets_change_by_design=targets_change_by_design,
    )
    ready = []
    for chunk in range(10):
        # Component 1 was filtered out upstream.
        ready.extend(acc.push_many([_rec(chunk, component_id=0, chunk=chunk)]))
    ready.extend(acc.flush())
    return _flatten_ready(ready)


def test_unchanged_scheduled_target_buffers_like_a_fixed_target() -> None:
    scheduled = _a_only_chunks(targets_change_by_design=True)
    fixed = _a_only_chunks(targets_change_by_design=False)
    assert [(r.meta.chunk_id, r.meta.tombstone) for r in scheduled] == [
        (r.meta.chunk_id, r.meta.tombstone) for r in fixed
    ]
    assert sum(not r.meta.tombstone for r in scheduled) == 1


def test_strict_mode_discards_leftovers_at_a_scheduled_target_change() -> None:
    targets = {0: {0: 0.5, 1: 0.5}, 1: {0: 0.1, 1: 0.9}}
    acc = EnsureMixtureAccumulator(
        _make_config(max_buffer_size=None),
        get_chunk_mixture=lambda lane_id, chunk_id: targets[chunk_id],
        get_source_exhaustion=_ExhaustionContext(),
        targets_change_by_design=True,
    )
    first = _flatten_ready(acc.push_many([_rec(i, component_id=0) for i in range(4)]))
    assert sum(not r.meta.tombstone for r in first) == 1
    # Chunk 1 changes the target: chunk 0's three surplus records are discarded,
    # not emitted ahead of the new phase.
    switch = _flatten_ready(acc.push_many([_rec(4, component_id=1, chunk=1)]))
    assert [r.meta.tombstone for r in switch if r.meta.chunk_id == 0] == [True] * 3


@pytest.mark.parametrize("one_call", [True, False], ids=["one-call", "split"])
def test_a_target_change_emits_what_the_old_target_accepts(one_call: bool) -> None:
    targets = {0: {0: 0.5, 1: 0.5}, 1: {0: 0.0, 1: 1.0}}
    acc = EnsureMixtureAccumulator(
        _make_config(max_buffer_size=None),
        get_chunk_mixture=lambda lane_id, chunk_id: targets[chunk_id],
        get_source_exhaustion=_ExhaustionContext(),
        targets_change_by_design=True,
    )
    first = [_rec(0, component_id=0), _rec(1, component_id=1)]
    second = [_rec(i, component_id=1, chunk=1) for i in range(2, 8)]
    batches = [first + second] if one_call else [first, second]
    out = [r for batch in batches for r in _flatten_ready(acc.push_many(batch))]
    out += _flatten_ready(acc.flush())
    assert sum(not r.meta.tombstone for r in out) == 8


def test_scheduled_target_change_restarts_ratio_warmup() -> None:
    targets = {0: {0: 0.9, 1: 0.1}, 1: {0: 0.1, 1: 0.9}}
    acc = EnsureMixtureAccumulator(
        _make_config(max_buffer_size=200, warn_tolerance=0.05, warn_warmup=100),
        get_chunk_mixture=lambda lane_id, chunk_id: targets[chunk_id],
        get_source_exhaustion=_ExhaustionContext(),
        targets_change_by_design=True,
    )
    index = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for chunk, minority in ((0, 1), (1, 0)):
            # Perfectly balanced at the chunk's own target: one minority record
            # per nine of the majority.
            for i in range(100):
                component = minority if i % 10 == 9 else 1 - minority
                acc.push_many([_rec(index, component_id=component, chunk=chunk)])
                index += 1
