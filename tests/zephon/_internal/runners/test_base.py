# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Tests for BaseOperatorState and StageRunnerBase (via InlineStageRunner)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import pytest

from tests.helpers.branching import branch_point
from tests.zephon._internal.runners._branch_helpers import (
    _VIA,
    _branch_rec,
    _branched_stage,
    _mark,
    _paths,
    _shape,
    _Twice,
)
from tests.zephon._internal.runners._helpers import (
    _ctx_services,
    _resource_stage,
    _ResourceOp,
)
from zephon._internal.engine import Engine
from zephon._internal.graph import Graph, Node, Stage
from zephon._internal.ops.batch import Batch
from zephon._internal.ops.pack_sequences import PackSequences
from zephon._internal.runners.base import BaseOperatorState, build_accumulator
from zephon._internal.runners.inline import InlineStageRunner
from zephon.ops.accumulators import CountingAccumulator, PassthroughAccumulator
from zephon.ops.accumulators.base import Accumulator, ReadyBatch, SourceExhaustion
from zephon.ops.base import BaseOp, OpContext
from zephon.ops.traits import OpTraits
from zephon.types import SampleBatch, SampleMeta, SampleRecord


def _rec(value: int, *, chunk_id: int = 0, lane_id: int = 0) -> SampleRecord:
    """Create a record with a specific chunk_id."""
    meta = SampleMeta(
        sample_id=(0, 0, value),
        lane_id=lane_id,
        chunk_id=chunk_id,
        chunk_offset=value,
    )
    return SampleRecord(meta=meta, payload={"value": value, "length": 1})


def _flush_sentinel(*, lane_id: int = 0, boundary_cid: int = 0) -> SampleRecord:
    """Create a flush sentinel with boundary_cid."""
    meta = SampleMeta(
        sample_id=(0, 0, 0),
        lane_id=lane_id,
        chunk_id=0,
        chunk_offset=0,
        tags={"_flush_sentinel": True, "_boundary_cid": boundary_cid},
    )
    return SampleRecord(meta=meta, payload={})


# ---------------------------------------------------------------------------
# Runner / state helpers
# ---------------------------------------------------------------------------


def _make_pack_runner() -> InlineStageRunner:
    """Create a runner with PackSequences (preserves_cursor_order=False)."""
    op = PackSequences(
        max_length=10, num_bins=2, length_fn=lambda r: r.payload["length"]
    )
    node = Node(name="pack", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")
    return InlineStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )


def _make_batch_runner(batch_size: int = 3) -> InlineStageRunner:
    """Create a runner with Batch (preserves_cursor_order=True)."""
    op = Batch(batch_size, drop_last=True)
    node = Node(name="batch", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")
    return InlineStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )


def _sentinel_batches(
    batches: list[tuple[list[SampleRecord], int]],
) -> list[list[SampleRecord]]:
    """Extract flush-sentinel batches from enqueue output."""
    return [b for b, _ in batches if len(b) == 1 and b[0].meta.is_flush_sentinel]


# ---------------------------------------------------------------------------
# BaseOperatorState._epoch_floor tracking
# ---------------------------------------------------------------------------


def test_epoch_floor_tracks_min_chunk_id() -> None:
    """Floor tracks the minimum chunk_id from regular elements."""
    state = _make_pack_runner().ops[0]
    assert state._epoch_floor is None

    state.enqueue([_rec(0, chunk_id=3), _rec(1, chunk_id=1), _rec(2, chunk_id=5)])
    assert state._epoch_floor == 1


def test_epoch_floor_none_for_preserves_cursor_order() -> None:
    """Floor stays None for preserves_cursor_order=True ops (e.g. Batch)."""
    state = _make_batch_runner().ops[0]
    assert state._preserves_cursor_order is True

    state.enqueue([_rec(0, chunk_id=3), _rec(1, chunk_id=1)])
    assert state._epoch_floor is None


def test_epoch_floor_none_initially() -> None:
    """Floor is None before any records are pushed."""
    runner = _make_pack_runner()
    assert runner.ops[0]._epoch_floor is None
    assert runner.epoch_floor() is None


def test_reset_epoch_floor_clears() -> None:
    """reset_epoch_floor() sets floor back to None."""
    state = _make_pack_runner().ops[0]
    state.enqueue([_rec(0, chunk_id=5)])
    assert state._epoch_floor == 5

    state.reset_epoch_floor()
    assert state._epoch_floor is None


def test_epoch_floor_includes_tombstones() -> None:
    """Tombstones contribute to epoch floor — their chunk_id constrains eviction."""
    state = _make_pack_runner().ops[0]
    tomb_meta = SampleMeta(sample_id=(0, 0, 99), lane_id=0, chunk_id=3).with_tombstone(
        True
    )
    tomb = SampleRecord(meta=tomb_meta, payload={})

    state.enqueue([tomb, _rec(0, chunk_id=5)])
    assert state._epoch_floor == 3


# ---------------------------------------------------------------------------
# StageRunnerBase.epoch_floor() — min across ops
# ---------------------------------------------------------------------------


def test_runner_epoch_floor_min_across_ops() -> None:
    """Runner.epoch_floor() returns the minimum floor across all ops in the stage."""
    op1 = PackSequences(
        max_length=10, num_bins=2, length_fn=lambda r: r.payload["length"]
    )
    op2 = PackSequences(
        max_length=10, num_bins=2, length_fn=lambda r: r.payload["length"]
    )
    node1 = Node(name="pack1", op=op1)
    node2 = Node(name="pack2", op=op2)
    stage = Stage(name="s", nodes=[node1, node2], placement="auto", break_reason="test")

    runner = InlineStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )

    runner.ops[0].enqueue([_rec(0, chunk_id=5)])
    runner.ops[1].enqueue([_rec(0, chunk_id=3)])

    assert runner.epoch_floor() == 3


def test_runner_epoch_floor_skips_none_ops() -> None:
    """Runner.epoch_floor() skips ops with None floor (preserves_cursor_order)."""
    op1 = Batch(3)  # preserves_cursor_order=True
    op2 = PackSequences(
        max_length=10, num_bins=2, length_fn=lambda r: r.payload["length"]
    )
    node1 = Node(name="batch", op=op1)
    node2 = Node(name="pack", op=op2)
    stage = Stage(name="s", nodes=[node1, node2], placement="auto", break_reason="test")

    runner = InlineStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )

    runner.ops[0].enqueue([_rec(0, chunk_id=2)])  # Batch: floor stays None
    runner.ops[1].enqueue([_rec(0, chunk_id=7)])  # Pack: floor = 7

    assert runner.ops[0]._epoch_floor is None
    assert runner.epoch_floor() == 7


# ---------------------------------------------------------------------------
# Flush sentinel handling in enqueue()
# ---------------------------------------------------------------------------


def test_flush_sentinel_triggers_accumulator_flush() -> None:
    """Flush sentinel flushes the accumulator for non-preserves_cursor_order ops."""
    state = _make_pack_runner().ops[0]
    batches = state.enqueue(
        [_rec(0, chunk_id=1), _rec(1, chunk_id=1), _flush_sentinel()]
    )
    assert len(_sentinel_batches(batches)) == 1, "Flush sentinel should pass through"


def test_flush_sentinel_advances_epoch_floor() -> None:
    """Flush sentinel advances epoch floor to boundary_cid."""
    state = _make_pack_runner().ops[0]
    state.enqueue([_rec(0, chunk_id=3)])
    assert state._epoch_floor == 3

    state.enqueue([_flush_sentinel(boundary_cid=5)])
    assert state._epoch_floor == 5


def test_flush_sentinel_stalls_behind_batch_accumulator() -> None:
    """Batch(drop_last=True) explicitly stalls and releases later."""
    state = _make_batch_runner().ops[0]
    assert state._preserves_cursor_order is True

    batches = state.enqueue(
        [_rec(0, chunk_id=1), _rec(1, chunk_id=1), _flush_sentinel()]
    )
    assert batches == [], "Nothing should be emitted yet"
    assert len(state._stalled_sentinels) == 1

    # Push a third record — Batch(3) fills and emits.
    batches = state.enqueue([_rec(2, chunk_id=2)])
    assert len(batches) == 2
    assert len(batches[0][0]) == 3, "Full batch of 3 records"
    assert batches[1][0][0].meta.is_flush_sentinel, "Sentinel released after data"
    assert len(state._stalled_sentinels) == 0


def test_flush_sentinel_released_on_force_flush() -> None:
    """Stalled sentinels are released on force flush (end of stream)."""
    state = _make_batch_runner().ops[0]

    batches = state.enqueue([_rec(0, chunk_id=1), _flush_sentinel()])
    assert batches == []
    assert len(state._stalled_sentinels) == 1

    batches = state.enqueue([], force=True)
    assert len(_sentinel_batches(batches)) == 1, (
        "Stalled sentinel released on force flush"
    )


def test_multiple_stalled_sentinels_released_in_order() -> None:
    """Multiple sentinels accumulate and release in order when the buffer fills."""
    state = _make_batch_runner(batch_size=5).ops[0]

    flush1 = _flush_sentinel(boundary_cid=2)
    batches = state.enqueue([_rec(0, chunk_id=1), _rec(1, chunk_id=1), flush1])
    assert batches == []
    assert len(state._stalled_sentinels) == 1

    flush2 = _flush_sentinel(boundary_cid=4)
    batches = state.enqueue([_rec(2, chunk_id=3), flush2])
    assert batches == []
    assert len(state._stalled_sentinels) == 2

    # Push 2 more → buffer hits 5, emits batch, releases both sentinels.
    batches = state.enqueue([_rec(3, chunk_id=5), _rec(4, chunk_id=5)])
    assert len(batches) == 3, (
        f"Expected [data, sentinel1, sentinel2], got {len(batches)}"
    )
    assert len(batches[0][0]) == 5
    assert batches[1][0][0].meta.is_flush_sentinel
    assert batches[2][0][0].meta.is_flush_sentinel
    assert len(state._stalled_sentinels) == 0


def test_multiple_stalled_sentinels_released_on_force() -> None:
    """Force flush releases all stalled sentinels even when data is dropped."""
    state = _make_batch_runner(batch_size=5).ops[0]

    state.enqueue(
        [
            _rec(0, chunk_id=1),
            _flush_sentinel(boundary_cid=2),
            _rec(1, chunk_id=3),
            _flush_sentinel(boundary_cid=4),
        ]
    )
    assert len(state._stalled_sentinels) == 2

    batches = state.enqueue([], force=True)
    assert len(_sentinel_batches(batches)) == 2, "Both stalled sentinels released"
    assert len(state._stalled_sentinels) == 0


def test_stalled_sentinel_release_is_per_lane() -> None:
    """A blocked lane must not hold back another lane's ready sentinel.

    Both lanes stall at boundary_cid=2.  Lane 1 then drains its pre-boundary
    record (its batch fills and emits), so lane 1's sentinel becomes
    releasable while lane 0 — still holding a chunk_id=1 record — stays
    blocked.  The old all-lane ``try_epoch_reset()`` checked every buffer at
    once and stopped at the FIFO head, so lane 0 starved lane 1's release.
    """
    state = _make_batch_runner(batch_size=2).ops[0]

    # Each lane buffers one pre-boundary (chunk_id=1) record, then stalls.
    state.enqueue(
        [_rec(0, chunk_id=1, lane_id=0), _flush_sentinel(lane_id=0, boundary_cid=2)]
    )
    state.enqueue(
        [_rec(1, chunk_id=1, lane_id=1), _flush_sentinel(lane_id=1, boundary_cid=2)]
    )
    assert len(state._stalled_sentinels) == 2

    # A post-boundary record fills lane 1's batch (size 2), draining its
    # pre-boundary record; lane 1's sentinel releases, lane 0's stays stalled.
    batches = state.enqueue([_rec(2, chunk_id=2, lane_id=1)])

    released = _sentinel_batches(batches)
    assert len(released) == 1
    assert released[0][0].meta.lane_id == 1
    assert [s.meta.lane_id for s, _ in state._stalled_sentinels] == [0]


def test_stalled_batch_produces_cross_epoch_batches() -> None:
    """When Batch stalls, cross-epoch mixing in output is expected.

    The batch that triggers sentinel release naturally contains records
    from both epochs.  This is inherent to stalling — the whole point
    is to avoid dropping the partial batch at the boundary.
    """
    state = _make_batch_runner().ops[0]

    batches = state.enqueue(
        [_rec(0, chunk_id=1), _rec(1, chunk_id=1), _flush_sentinel(boundary_cid=2)]
    )
    assert batches == []

    batches = state.enqueue([_rec(2, chunk_id=2)])
    flat = [record for batch, _ in batches for record in batch]
    sentinel_idx = next(i for i, rec in enumerate(flat) if rec.meta.is_flush_sentinel)
    post_boundary = [rec for rec in flat[:sentinel_idx] if rec.meta.chunk_id >= 2]

    assert post_boundary, (
        "stalling Batch should produce cross-epoch output: post-boundary "
        "records appear before the sentinel (this is expected behavior)"
    )


def test_flush_sentinel_order_preservation() -> None:
    """enqueue([regular, flush_sentinel, regular]) processes in order."""
    state = _make_pack_runner().ops[0]

    batches = state.enqueue(
        [_rec(0, chunk_id=1), _flush_sentinel(boundary_cid=2), _rec(1, chunk_id=2)]
    )

    assert len(_sentinel_batches(batches)) == 1, "Flush sentinel must appear in output"
    assert state._epoch_floor == 2


def test_flush_sentinel_dummy_chunk_id_does_not_corrupt_floor() -> None:
    """Flush sentinels have dummy chunk_id=0 but use boundary_cid for floor."""
    state = _make_pack_runner().ops[0]

    state.enqueue([_rec(0, chunk_id=5)])
    assert state._epoch_floor == 5

    # Flush sentinel has chunk_id=0 in its meta, but boundary_cid=6 in tags.
    state.enqueue([_flush_sentinel(boundary_cid=6)])
    assert state._epoch_floor == 6


def test_source_exhaustion_bypasses_buffers_without_corrupting_epoch_floor() -> None:
    state = _make_pack_runner().ops[0]
    state.enqueue([_rec(0, chunk_id=5)])
    assert state.accumulator_impl.has_pending_data()
    sentinel = Engine._make_source_exhausted_sentinel(lane_id=0, component_id=7)
    assert state.enqueue([sentinel]) == [([sentinel], 0)]
    assert state.accumulator_impl.has_pending_data()
    assert state._epoch_floor == 5


def test_source_notification_bypasses_held_flush() -> None:
    state = _make_batch_runner(batch_size=2).ops[0]
    older = _rec(0, chunk_id=0)
    boundary = _flush_sentinel(boundary_cid=1)
    assert state.enqueue([older, boundary]) == []
    notification = Engine._make_source_exhausted_sentinel(lane_id=0, component_id=0)
    assert state.enqueue([notification]) == [([notification], 0)]
    # An unrelated record releases the earlier stalled flush. Records already
    # injected into later chunks can still be held in an upstream accumulator.
    survivor = _rec(1, chunk_id=1)
    ready = state.enqueue([survivor])
    assert [batch for batch, _ in ready] == [[older, survivor], [boundary]]
    later = _rec(2, chunk_id=1)
    assert state.enqueue([later]) == []
    assert state.accumulator_impl.has_pending_data()


# ---------------------------------------------------------------------------
# Per-lane flush sentinel scoping
# ---------------------------------------------------------------------------


def _emitted_lanes(batches: list[tuple[list[SampleRecord], int]]) -> set[int]:
    """Lane ids of the non-sentinel records emitted by enqueue()."""
    return {
        r.meta.lane_id for b, _ in batches for r in b if not r.meta.is_flush_sentinel
    }


def test_flush_sentinel_only_flushes_its_own_lane() -> None:
    """A per-lane flush sentinel must not flush other lanes' buffered state.

    The engine injects one flush sentinel per lane.  When lane 0's sentinel
    arrives, only lane 0's accumulator state may flush; lane 1's buffered
    records must survive until lane 1's own sentinel (or end of stream).
    Flushing every lane corrupts the other lanes' epochs mid-stream and
    breaks deterministic replay across checkpoint/restore.
    """
    state = _make_pack_runner().ops[0]

    # Each lane buffers a partial bin (length 1 << max_length=10).
    state.enqueue([_rec(0, chunk_id=1, lane_id=0), _rec(0, chunk_id=1, lane_id=1)])
    assert state.accumulator_impl.has_pending_data()

    batches = state.enqueue([_flush_sentinel(lane_id=0, boundary_cid=2)])

    assert _emitted_lanes(batches) == {0}, "lane-0 sentinel must flush only lane 0"
    assert len(_sentinel_batches(batches)) == 1, "sentinel still passes through"
    # Lane 1's bin is untouched and still pending.
    assert state.accumulator_impl.has_pending_data()


def test_each_lane_sentinel_flushes_independently() -> None:
    """Two lanes flush at their own sentinels, in order, exactly once each."""
    state = _make_pack_runner().ops[0]
    state.enqueue([_rec(0, chunk_id=1, lane_id=0), _rec(0, chunk_id=1, lane_id=1)])

    b0 = state.enqueue([_flush_sentinel(lane_id=0, boundary_cid=2)])
    assert _emitted_lanes(b0) == {0}

    b1 = state.enqueue([_flush_sentinel(lane_id=1, boundary_cid=2)])
    assert _emitted_lanes(b1) == {1}
    assert not state.accumulator_impl.has_pending_data()


# ---------------------------------------------------------------------------
# Epoch-boundary stalling (Batch(drop_last=True) only)
# ---------------------------------------------------------------------------


class _FlushTrackingAccumulator(Accumulator[SampleRecord]):
    """Accumulator that buffers records and tracks flush calls."""

    def __init__(self) -> None:
        self._buffer: list[SampleRecord] = []
        self.mid_stream_flush_called = False

    def push_many(
        self, elems: Sequence[SampleRecord]
    ) -> list[ReadyBatch[SampleRecord]]:
        self._buffer.extend(elems)
        ready: list[ReadyBatch[SampleRecord]] = []
        while len(self._buffer) >= 3:
            batch = self._buffer[:3]
            self._buffer = self._buffer[3:]
            ready.append((batch, 0))
        return ready

    def flush(
        self, *, reset: bool = False, lane_id: int | None = None
    ) -> list[ReadyBatch[SampleRecord]]:
        if reset:
            self.mid_stream_flush_called = True
        result: list[ReadyBatch[SampleRecord]] = []
        if self._buffer:
            result.append((list(self._buffer), 0))
            self._buffer.clear()
        return result

    def has_pending_data(self, lane_id: int | None = None) -> bool:
        return bool(self._buffer)

    def try_epoch_reset(
        self, boundary_chunk_id: int, lane_id: int | None = None
    ) -> bool:
        for rec in self._buffer:
            if rec.meta.chunk_id < boundary_chunk_id:
                return False
        return True


class _StallTrackingOp(BaseOp):
    """Minimal op that uses _FlushTrackingAccumulator."""

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=True)

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[SampleRecord]:
        return _FlushTrackingAccumulator()

    def process_one(self, elem: SampleRecord) -> list[SampleRecord]:
        return [elem]

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        return elems


class _BrokenFlushAccumulator(Accumulator[SampleRecord]):
    """Accumulator that violates the mid-stream flush contract."""

    def __init__(self) -> None:
        self._buffer: list[SampleRecord] = []

    def push_many(
        self, elems: Sequence[SampleRecord]
    ) -> list[ReadyBatch[SampleRecord]]:
        self._buffer.extend(elems)
        return []

    def flush(
        self, *, reset: bool = False, lane_id: int | None = None
    ) -> list[ReadyBatch[SampleRecord]]:
        return []

    def has_pending_data(self, lane_id: int | None = None) -> bool:
        return bool(self._buffer)


class _BrokenFlushOp(BaseOp):
    """Op whose accumulator leaves data behind after mid-stream flush."""

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=True)

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[SampleRecord]:
        return _BrokenFlushAccumulator()

    def process_one(self, elem: SampleRecord) -> list[SampleRecord]:
        return [elem]

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        return elems


def _make_tracking_runner() -> InlineStageRunner:
    op = _StallTrackingOp()
    node = Node(name="stall_test", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")
    return InlineStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )


def test_nonstalling_accumulator_flushes_on_epoch_boundary() -> None:
    """Non-stalling accumulators still flush and pass the sentinel through."""
    runner = _make_tracking_runner()
    state = runner.ops[0]
    acc = state.accumulator_impl
    assert isinstance(acc, _FlushTrackingAccumulator)

    # Push 2 records (not enough for a batch of 3) + flush sentinel.
    batches = state.enqueue(
        [_rec(0, chunk_id=1), _rec(1, chunk_id=1), _flush_sentinel(boundary_cid=5)]
    )

    assert acc.mid_stream_flush_called, "flush should be called when not stalling"
    assert len(_sentinel_batches(batches)) == 1, (
        "Sentinel should pass through after flush"
    )
    assert len(state._stalled_sentinels) == 0
    assert not acc.has_pending_data()


def test_epoch_boundary_flush_raises_if_pending_data_remains() -> None:
    """Non-Batch operators must not silently stall after mid-stream flush."""
    op = _BrokenFlushOp()
    node = Node(name="broken_flush", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")
    runner = InlineStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )

    with pytest.raises(RuntimeError, match="left pending data at an epoch boundary"):
        runner.ops[0].enqueue([_rec(0, chunk_id=1), _flush_sentinel(boundary_cid=2)])


def test_runner_derives_stalling_from_batch_drop_last() -> None:
    """Only Batch(drop_last=True) stalls; everything else flushes."""

    def _stalls(op: BaseOp) -> bool:
        node = Node(name="probe", op=op)
        stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")
        runner = InlineStageRunner(
            stage,
            ctx_services=_ctx_services(),
            max_workers=1,
            deterministic=True,
            stage_output_mode="stream_items",
        )
        return runner.ops[0]._stall_on_epoch_boundary

    assert _stalls(Batch(3, drop_last=True)) is True
    assert _stalls(Batch(3, drop_last=False)) is False
    assert _stalls(_StallTrackingOp()) is False


class _NonMonotoneFlushOp(BaseOp):
    """Non-stalling, non-monotone op for testing downstream sentinel ordering."""

    def __init__(self) -> None:
        super().__init__()

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=False)

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[SampleRecord]:
        return _FlushTrackingAccumulator()

    def process_one(self, elem: SampleRecord) -> list[SampleRecord]:
        return [elem]

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        return elems


def test_stalled_batch_sentinel_arrives_after_cross_epoch_output() -> None:
    """Downstream non-monotone op sees post-boundary records before the sentinel.

    When Batch stalls, the cross-epoch batch flows to the downstream op
    before the sentinel is released.  The downstream op processes new-epoch
    records with old-epoch state, then sees the sentinel and resets.  This
    is expected: checkpoint/restore correctness is ensured by the
    ReplayFilter (placed before Batch) and the batch-aligned cursor, not
    by strict sentinel ordering within the stage.
    """
    op1 = Batch(3, drop_last=True)
    op2 = _NonMonotoneFlushOp()
    node1 = Node(name="stalling_batch", op=op1)
    node2 = Node(name="downstream_flush", op=op2)
    stage = Stage(name="s", nodes=[node1, node2], placement="auto", break_reason="test")

    runner = InlineStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )

    outputs = runner._process_pipeline(
        [_rec(0, chunk_id=1), _rec(1, chunk_id=1), _flush_sentinel(boundary_cid=2)],
        force=False,
    )
    assert outputs == []

    outputs = runner._process_pipeline([_rec(2, chunk_id=2)], force=False)
    # Flatten: outputs may contain SampleBatch or SampleRecord or sentinels.
    flat: list[SampleRecord] = []
    for item in outputs:
        if isinstance(item, SampleBatch):
            flat.extend(item.records)
        else:
            flat.append(item)
    sentinel_idx = next(i for i, rec in enumerate(flat) if rec.meta.is_flush_sentinel)
    post_boundary = [rec for rec in flat[:sentinel_idx] if rec.meta.chunk_id >= 2]

    assert post_boundary, (
        "with stalling Batch upstream, the downstream op sees post-boundary "
        "records before the sentinel (this is expected behavior)"
    )


def test_public_source_hook_dispatches_output_through_operator() -> None:
    hooks: list[tuple[int, int]] = []
    observed: list[SourceExhaustion] = []

    class _HookAccumulator(_FlushTrackingAccumulator):
        def __init__(self, get_exhaustion: Callable[[int], SourceExhaustion]) -> None:
            super().__init__()
            self.get_exhaustion = get_exhaustion

        def push_many(
            self, elems: Sequence[SampleRecord]
        ) -> list[ReadyBatch[SampleRecord]]:
            observed.extend(self.get_exhaustion(r.meta.lane_id) for r in elems)
            return super().push_many(elems)

        def on_source_exhausted(
            self, lane_id: int, component_id: int
        ) -> list[ReadyBatch[SampleRecord]]:
            hooks.append((lane_id, component_id))
            assert component_id in self.get_exhaustion(lane_id).exhausted
            return self.flush(lane_id=lane_id)

    class _HookOp(_StallTrackingOp):
        def setup(self, ctx: OpContext) -> None:
            super().setup(ctx)
            assert ctx.get("continues_after_exhaustion") is None
            assert ctx.get("get_source_exhaustion") is None

        def accumulator(
            self, *, deterministic: bool, ctx: dict[str, Any]
        ) -> Accumulator[SampleRecord]:
            assert "continues_after_exhaustion" not in ctx
            return _HookAccumulator(ctx["get_source_exhaustion"])

        def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
            for elem in elems:
                elem.payload = {"processed": elem.payload["value"]}
            return elems

    node = Node(name="hook", op=_HookOp())
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")
    runner = InlineStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    notice = Engine._make_source_exhausted_sentinel(lane_id=3, component_id=7)
    record = _rec(5, lane_id=3)
    # The public hook fires even outside the continuation set. Its output takes
    # the normal worker path; the control record bypasses process_many.
    out = runner._apply_operator_state(runner.ops[0], [record, notice], force=False)
    assert out == [record, notice]
    assert record.payload == {"processed": 5}
    assert notice.payload is None
    assert observed == [SourceExhaustion()]  # Preceding data saw pre-EOD facts.
    state = runner.ops[0]
    snapshot = state._get_source_exhaustion(3)
    assert snapshot == SourceExhaustion(frozenset({7}))
    assert state.enqueue([notice]) == []
    assert hooks == [(3, 7)]  # Duplicates do not reach the accumulator.

    state.enqueue([_flush_sentinel(lane_id=3)])
    assert state._get_source_exhaustion(3) is snapshot
    assert hooks == [(3, 7)]  # No synthetic hook on epoch reset.
    permitted = Engine._make_source_exhausted_sentinel(
        lane_id=3, component_id=2, continues=True
    )
    state.enqueue([permitted, _rec(6, lane_id=3)])
    assert observed[-1] == SourceExhaustion(frozenset({2, 7}), frozenset({2}))
    assert snapshot == SourceExhaustion(frozenset({7}))  # Immutable old snapshot.
    assert state._get_source_exhaustion(4) == SourceExhaustion()

    state.reset_buffers()
    assert state._get_source_exhaustion(3) == SourceExhaustion()
    state.enqueue([notice])  # A fresh run reconstructs facts and dispatches again.
    assert hooks == [(3, 7), (3, 2), (3, 7)]


def test_setup_failure_releases_partial_and_previous_operators(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="setup failed"):
        InlineStageRunner(
            _resource_stage(
                _ResourceOp(tmp_path), _ResourceOp(tmp_path, fail_setup=True)
            ),
            _ctx_services(),
            max_workers=1,
        )
    assert not list(tmp_path.glob("*.live"))
    assert len(list(tmp_path.glob("*.closed"))) == 2


def test_teardown_failure_does_not_skip_remaining_operators(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class FailingTeardownOp(_ResourceOp):
        def teardown(self) -> None:
            super().teardown()
            raise RuntimeError("teardown failed")

    runner = InlineStageRunner(
        _resource_stage(_ResourceOp(tmp_path), FailingTeardownOp(tmp_path)),
        _ctx_services(),
        max_workers=1,
    )
    runner.close()

    assert not list(tmp_path.glob("*.live"))
    assert len(list(tmp_path.glob("*.closed"))) == 2
    assert "Failed to tear down operator FailingTeardownOp" in caplog.text
    assert "teardown failed" in caplog.text


def test_final_component_survives_flush_and_is_reconstructed_after_reset() -> None:
    state = BaseOperatorState(
        node=Node(name="hook", op=_StallTrackingOp()),
        deterministic=True,
        ctx_proto={},
    )
    notice = SampleRecord(
        meta=SampleMeta(
            sample_id=(0, 0, 0),
            lane_id=3,
            chunk_id=0,
            tags={
                "_source_exhausted": 2,
                "_source_exhaustion_continues": True,
                "_source_exhaustion_final": True,
            },
        ),
        payload=None,
    )
    state.enqueue([notice])
    expected = SourceExhaustion(frozenset({2}), frozenset({2}), 2)
    assert state._get_source_exhaustion(3) == expected
    state.enqueue([_flush_sentinel(lane_id=3)])
    assert state._get_source_exhaustion(3) == expected
    assert state._get_source_exhaustion(4) == SourceExhaustion()

    state.reset_buffers()
    assert state._get_source_exhaustion(3) == SourceExhaustion()
    state.enqueue([notice])
    assert state._get_source_exhaustion(3) == expected


class _FixedAccOp(BaseOp):
    """Op whose ``accumulator()`` returns a preset instance."""

    def __init__(self, acc: Accumulator[Any]) -> None:
        super().__init__()
        self._acc = acc

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=True)

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[Any]:
        return self._acc

    def process_many(self, elems: list[Any]) -> list[Any]:
        return elems


@pytest.mark.parametrize("retains_inputs", [False, True])
def test_enqueue_owns_opted_in_inputs_on_both_sides_of_flush(
    retains_inputs: bool,
) -> None:
    torch = pytest.importorskip("torch")
    seen: list[tuple[int, bool]] = []

    class ReadingAccumulator(CountingAccumulator[SampleRecord]):
        @property
        def reads_payload(self) -> bool:
            return True

        def push_many(
            self, elems: Sequence[SampleRecord]
        ) -> list[ReadyBatch[SampleRecord]]:
            seen.extend((e.payload.item(), e.payload.is_shared()) for e in elems)
            return super().push_many(elems)

    class TestOp(_FixedAccOp):
        def traits(self) -> OpTraits:
            return OpTraits(preserves_cursor_order=True, retains_inputs=retains_inputs)

    state = BaseOperatorState(
        node=Node(name="retainer", op=TestOp(ReadingAccumulator(max_batch=1))),
        deterministic=True,
        ctx_proto={},
    )
    before = SampleRecord(_rec(1).meta, torch.tensor(1).share_memory_())
    after = SampleRecord(_rec(2).meta, torch.tensor(2).share_memory_())
    sentinel = _flush_sentinel()

    ready = state.enqueue([before, sentinel, after])

    assert [batch[0] for batch, _ in ready] == [before, sentinel, after]
    assert seen == [(1, not retains_inputs), (2, not retains_inputs)]


@pytest.mark.parametrize(("deterministic", "expected"), [(True, None), (False, 5)])
def test_build_accumulator_drops_counting_latency_only_when_deterministic(
    deterministic: bool, expected: int | None
) -> None:
    acc = CountingAccumulator[Any](max_batch=4, max_latency_ms=5)
    built = build_accumulator(_FixedAccOp(acc), deterministic=deterministic, ctx={})
    assert built is acc
    assert acc._max_latency_ms == expected


def test_build_accumulator_leaves_custom_accumulators_alone() -> None:
    """The deterministic guard and the planned size only touch `CountingAccumulator`."""
    passthrough = PassthroughAccumulator[Any]()
    op = _FixedAccOp(passthrough)
    assert build_accumulator(op, deterministic=True, ctx={}) is passthrough
    assert build_accumulator(op, deterministic=True, ctx={}, max_batch=8) is passthrough


@pytest.mark.parametrize("deterministic", [True, False])
def test_build_accumulator_gives_a_counting_accumulator_the_planned_size(
    deterministic: bool,
) -> None:
    acc = CountingAccumulator[Any](max_batch=4, max_latency_ms=5)
    op = _FixedAccOp(acc)

    built = build_accumulator(op, deterministic=deterministic, ctx={}, max_batch=8)

    assert built is acc and acc._max_batch == 8


class _CountingOp(_FixedAccOp):
    """Op that builds a fresh ``CountingAccumulator`` of ``max_batch`` per call."""

    def __init__(self, max_batch: int) -> None:
        super().__init__(PassthroughAccumulator[Any]())
        self._max_batch = max_batch

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[Any]:
        return CountingAccumulator[Any](max_batch=self._max_batch)


def test_operator_state_keeps_its_planned_batch_size_across_runs() -> None:
    state = BaseOperatorState(
        node=Node(name="op", op=_CountingOp(max_batch=2)),
        deterministic=True,
        ctx_proto={},
    )

    state.set_max_batch(3)
    first = state.enqueue([_rec(i) for i in range(3)])
    # A new run rebuilds the accumulator with the same size.
    state.reset_buffers()
    second = state.enqueue([_rec(i) for i in range(3)])

    assert [len(batch) for batch, _ in first] == [3]
    assert [len(batch) for batch, _ in second] == [3]


def test_stage_runner_gives_each_op_its_stage_batch_size() -> None:
    first = Node(name="first", op=_CountingOp(max_batch=2))
    second = Node(name="second", op=_CountingOp(max_batch=2), inputs=[first])
    stage = Stage(
        name="s",
        nodes=[first, second],
        placement="auto",
        break_reason="start",
        batch_sizes={1: 5},
    )

    runner = InlineStageRunner(stage, _ctx_services(), max_workers=1)
    try:
        accumulators = [state.accumulator_impl for state in runner.ops]
    finally:
        runner.close()

    assert [
        acc._max_batch for acc in accumulators if isinstance(acc, CountingAccumulator)
    ] == [2, 5]


# -- branch points: the stage walk and run_one -------------------------------


def _inline(stage: Stage) -> InlineStageRunner:
    return InlineStageRunner(
        stage,
        _ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )


def test_run_one_takes_only_the_records_branch() -> None:
    runner = _inline(
        _branched_stage(
            {"text": _mark("text"), "chat": _mark("chat"), "image": None},
            j=_mark("j"),
        )
    )

    paths = {
        kind: runner.run_one(_branch_rec(0, kind)).payload["path"]
        for kind in ("text", "chat", "image")
    }

    assert paths == _VIA


def test_run_one_rejects_what_a_branch_point_cannot_route() -> None:
    graph = Graph()
    upstream = graph.add("u", _mark("u"))
    split, merge = branch_point(graph, upstream, {"text": _Twice(), "chat": None})
    stage = Stage(
        "text", graph.nodes[1:], "auto", "start", splits=[split], merges=[merge]
    )
    runner = _inline(stage)

    with pytest.raises(
        TypeError, match="split0 routes single records, got SampleBatch"
    ):
        runner.run_one(SampleBatch(records=[_branch_rec(0, "chat")]))
    with pytest.raises(RuntimeError, match="requires 1->1 ops"):
        runner.run_one(_branch_rec(0, "text"))
    assert runner.run_one(_branch_rec(1, "chat")).payload["path"] == ()


class _Unwrap(BaseOp):
    """Returns each record's payload instead of the record."""

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=True)

    def process_many(self, elems: list[SampleRecord]) -> list[Any]:
        return [record.payload for record in elems]


def test_run_one_rejects_a_branched_stage_that_returns_no_record() -> None:
    runner = _inline(_branched_stage({"text": None}, j=_Unwrap()))

    with pytest.raises(TypeError, match="unsupported element <class 'dict'>"):
        runner.run_one(_branch_rec(0, "text"))


def test_run_one_sends_a_dropped_record_straight_to_the_merge() -> None:
    # U drops the record, so its tombstone has no payload for the router. The
    # branch op would split it in two, which run_one rejects.
    runner = _inline(
        _branched_stage({"text": _Twice()}, u=_mark("u", drop=0), j=_mark("j"))
    )

    out = runner.run_one(_branch_rec(0, "text"))

    assert isinstance(out, SampleRecord)
    assert _shape([out]) == [("tombstone", 0)]


def _stage_with(nodes: str, *, merges: bool) -> Stage:
    graph = Graph()
    upstream = graph.add("u", _mark("u"))
    split, merge = branch_point(graph, upstream, {"text": _mark("text"), "chat": None})
    graph.add("j", _mark("j"), merge)
    by_name = {node.name: node for node in graph.nodes}
    return Stage(
        "s",
        [by_name[name] for name in nodes.split()],
        "auto",
        "start",
        splits=[split] if merges else [],
        merges=[merge] if merges else [],
    )


@pytest.mark.parametrize(
    ("nodes", "merges", "error"),
    [
        (
            "u j",
            True,
            "stage 's' runs merge0, but 'text' in its branch 'text' runs in "
            "another stage",
        ),
        (
            "u text",
            False,
            "stage 's': 'text' reads split0, which does not run right before it",
        ),
        (
            "u j",
            False,
            "stage 's': 'j' reads merge0, which does not run right before it",
        ),
        (
            "j u text",
            True,
            "stage 's': 'j' reads merge0, which does not run right before it",
        ),
    ],
    ids=["branch-op-elsewhere", "split-elsewhere", "merge-elsewhere", "merge-later"],
)
def test_runner_rejects_a_stage_it_cannot_walk(
    nodes: str, merges: bool, error: str
) -> None:
    with pytest.raises(RuntimeError, match=error):
        _inline(_stage_with(nodes, merges=merges))


def test_runner_rejects_a_stage_that_starts_with_two_branch_points() -> None:
    # Both splits read an op from an earlier stage, so both would come first.
    graph = Graph()
    split0, merge0 = branch_point(graph, graph.add("u", _mark("u")), {"a": _mark("a")})
    u2 = graph.add("u2", _mark("u2"), merge0)
    split1, merge1 = branch_point(graph, u2, {"b": _mark("b")}, index=1)
    by_name = {node.name: node for node in graph.nodes}
    stage = Stage(
        "s",
        [by_name["a"], by_name["b"]],
        "auto",
        "start",
        splits=[split0, split1],
        merges=[merge0, merge1],
    )

    with pytest.raises(
        RuntimeError, match="stage 's': split1 reads 'u2', which does not run"
    ):
        _inline(stage)


def test_runner_starts_a_stage_with_the_op_that_reads_an_earlier_merge() -> None:
    # The planner ends a stage at the merge before batch() or a new placement.
    runner = _inline(_stage_with("j", merges=False))

    out = list(runner.run(iter([_branch_rec(0, "text"), _branch_rec(1, "chat")])))

    assert _paths(out) == [(0, ("j",)), (1, ("j",))]


def test_runner_releases_ops_of_a_stage_it_cannot_walk(tmp_path: Path) -> None:
    stage = _stage_with("u j", merges=True)
    stage.nodes[0] = Node(name="u", op=_ResourceOp(tmp_path))

    with pytest.raises(RuntimeError, match="runs in another stage"):
        _inline(stage)

    assert not list(tmp_path.glob("*.live"))
    assert len(list(tmp_path.glob("*.closed"))) == 1
