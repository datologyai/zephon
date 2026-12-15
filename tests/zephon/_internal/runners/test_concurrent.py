# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for concurrent runner building blocks."""

import queue
import threading
from typing import Any

import pytest

from tests.zephon._internal.runners._branch_helpers import (
    _branch_rec,
    _branched_stage,
    _mark,
    _records,
    _shape,
    _Twice,
)
from tests.zephon._internal.runners._helpers import _ctx_services
from zephon._internal.engine import Engine
from zephon._internal.runners.branching import BRANCH_TAG, Part
from zephon._internal.runners.concurrent import RunnerResult, _InflightCounter
from zephon._internal.runners.threads import ThreadStageRunner
from zephon.ops.accumulators.counting import CountingAccumulator
from zephon.ops.base import BaseOp
from zephon.ops.children import spawn_child
from zephon.ops.traits import OpTraits
from zephon.types import SampleRecord


class TestInflightCounter:
    """Tests for _InflightCounter atomic operations."""

    def test_try_decrement_returns_false_when_zero(self) -> None:
        """try_decrement should return False without raising when count is 0."""
        counter = _InflightCounter()
        assert counter.is_zero()
        assert counter.try_decrement() is False
        assert counter.is_zero()

    def test_try_decrement_succeeds_when_nonzero(self) -> None:
        """try_decrement should return True and decrement when count > 0."""
        counter = _InflightCounter()
        counter.increment()
        counter.increment()
        assert counter.try_decrement() is True
        assert not counter.is_zero()
        assert counter.try_decrement() is True
        assert counter.is_zero()

    def test_force_zero_clears_count(self) -> None:
        """force_zero should atomically set count to 0 and return previous."""
        counter = _InflightCounter()
        counter.increment()
        counter.increment()
        counter.increment()
        old = counter.force_zero()
        assert old == 3
        assert counter.is_zero()

    def test_force_zero_on_zero_is_safe(self) -> None:
        """force_zero should be safe to call when already zero."""
        counter = _InflightCounter()
        old = counter.force_zero()
        assert old == 0
        assert counter.is_zero()

    def test_concurrent_try_decrements_no_underflow(self) -> None:
        """Many threads racing to decrement should never underflow."""
        counter = _InflightCounter()
        num_increments = 100

        for _ in range(num_increments):
            counter.increment()

        results: list[int] = []
        lock = threading.Lock()

        def try_decrement_loop() -> None:
            count = 0
            while counter.try_decrement():
                count += 1
            with lock:
                results.append(count)

        threads = [threading.Thread(target=try_decrement_loop) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert sum(results) == num_increments
        assert counter.is_zero()

    def test_decrement_still_raises_on_underflow(self) -> None:
        """Regular decrement should still raise on underflow."""
        counter = _InflightCounter()
        with pytest.raises(RuntimeError, match="underflowed"):
            counter.decrement()


def test_route_drops_the_open_groups_when_it_gives_up_on_a_stopping_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A window of one group, and a result of U that holds three: two data
    # groups around a flush. The run is stopping, so _route opens the first
    # and gives up on the others, which the routing edge has already
    # numbered. When the branch op then finishes the open group, U's next
    # result must not open a group out of order.
    stage = _branched_stage({"text": _mark("text"), "chat": None})
    runner = ThreadStageRunner(stage, _ctx_services(), max_workers=1)
    try:
        (point,) = runner._points
        monkeypatch.setattr(point, "window", lambda: 1)
        context = runner._create_context()
        runner._start_branch_points(context)
        first, last, later = (_branch_rec(i, "text") for i in (0, 2, 3))
        for record in (first, last, later):
            record.meta.tags[BRANCH_TAG] = 0
        context.stop_event.set()

        runner._route(
            point,
            [first, Engine._make_flush_sentinel(0, boundary_cid=1), last],
            context,
        )
        point.aggregator.put(Part(0, "text", 0, 1, [first]))
        runner._route(point, [later], context)

        assert point.aggregator.open_groups == 0
    finally:
        runner.close()


def _queued_slices(
    stage_branches: dict[str, Any], results: list[list[SampleRecord]]
) -> tuple[ThreadStageRunner, Any, Any, Any]:
    """A runner whose text op has U's ``results`` sliced on its queue, unread."""
    runner = ThreadStageRunner(
        _branched_stage(stage_branches), _ctx_services(), max_workers=1
    )
    (point,) = runner._points
    context = runner._create_context()
    runner._start_branch_points(context)
    for result in results:
        for record in result:
            if not record.meta.is_sentinel:
                record.meta.tags[BRANCH_TAG] = 0
        runner._route(point, result, context)
    return runner, point, point.ops["text"], context


def _drain(q: Any) -> list[Any]:
    items: list[Any] = []
    while True:
        try:
            items.append(q.get_nowait())
        except queue.Empty:
            return items


def test_a_branch_pump_combines_the_slices_queued_behind_one_up_to_max_batch() -> None:
    records = [_branch_rec(i, "text") for i in range(6)]
    flush = Engine._make_flush_sentinel(0, boundary_cid=1)
    # Groups 0 to 2 send 2, 1 and 3 text records; group 3 is a flush.
    runner, point, state, context = _queued_slices(
        {"text": _mark("text", max_batch=4, whole_batches=True), "chat": None},
        [records[:2], records[2:3], records[3:], [flush]],
    )
    try:
        ready = runner._take_slice(state, state.input_queue.get_nowait(), context)

        # Group 2 would make five records, more than max_batch: it waits.
        assert [_shape(batch) for batch, _ in ready] == [_shape(records[:3])]
        found = point.parts["text"][0]
        assert found.runs == ((0, 0, 1, 2), (1, 0, 1, 1))
        assert state.held_input.k == 2
        assert [piece.k for piece in _drain(state.input_queue)] == [3]

        # The worker counted nothing: the pump counts, then cuts the result
        # into one part per group.
        dropped = SampleRecord(meta=records[1].meta.with_tombstone(), payload={})
        outputs = [records[0], dropped, records[2]]
        runner._deposit(state, _result(0, outputs), context)

        assert _shape(_records(_drain(context.stage_out_queue))) == [
            (0, ()),
            ("tombstone", 1),
            (2, ()),
        ]
        assert point.aggregator.open_groups == 2
    finally:
        runner.close()


def test_a_branch_pump_cuts_a_slice_that_does_not_fit_and_counts_each_piece() -> None:
    records = [_branch_rec(i, "text") for i in range(4)]
    runner, point, state, context = _queued_slices(
        {"text": _mark("text", max_batch=2, whole_batches=True), "chat": None},
        [records[:1], records[1:4]],
    )
    try:
        ready = runner._take_slice(state, state.input_queue.get_nowait(), context)
        assert [_shape(batch) for batch, _ in ready] == [_shape(records[:1])]
        # Three records do not fit beside one in a batch of two.
        assert state.held_input.k == 1
        state.next_seq += len(ready)  # as scheduling the batch does
        ready = runner._take_slice(state, state.held_input, context)
        assert [_shape(batch) for batch, _ in ready] == [
            _shape(records[1:3]),
            _shape(records[3:]),
        ]
        assert point.parts["text"][1].runs == ((1, 0, 2, 2),)
        assert point.parts["text"][2].runs == ((1, 1, 2, 1),)

        # The worker's counts place record 1's children.
        children = [
            SampleRecord(
                meta=spawn_child(records[1].meta, i, is_last_child=i == 1), payload={}
            )
            for i in range(2)
        ]
        runner._deposit(state, _result(2, records[3:], (1,)), context)
        runner._deposit(state, _result(1, [*children, records[2]], (2, 1)), context)
        runner._deposit(state, _result(0, records[:1], (1,)), context)

        assert sorted(_shape(_records(_drain(context.stage_out_queue)))) == [
            (0, ()),
            (1, (0,)),
            (1, (1,)),
            (2, ()),
            (3, ()),
        ]
    finally:
        runner.close()


def test_a_branch_pump_combines_nothing_without_a_counting_accumulator() -> None:
    records = [_branch_rec(i, "text") for i in range(2)]
    runner, point, state, context = _queued_slices(
        {"text": _Twice(), "chat": None}, [records[:1], records[1:]]
    )
    try:
        ready = runner._take_slice(state, state.input_queue.get_nowait(), context)

        assert [_shape(batch) for batch, _ in ready] == [_shape(records[:1])]
        assert state.held_input is None
        assert [piece.k for piece in _drain(state.input_queue)] == [1]
    finally:
        runner.close()


class _PairsOnly(BaseOp):
    """Passes records on in batches of two, and drops a partial batch."""

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=True)

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> CountingAccumulator[Any]:
        return CountingAccumulator(2, drop_last=True)

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        return elems


def test_a_branch_pump_counts_inputs_its_accumulator_drops_as_giving_nothing() -> None:
    records = [_branch_rec(i, "text") for i in range(3)]
    runner, point, state, context = _queued_slices(
        {"text": _PairsOnly(), "chat": None}, [records]
    )
    try:
        ready = runner._take_slice(state, state.input_queue.get_nowait(), context)

        assert [_shape(batch) for batch, _ in ready] == [_shape(records[:2])]
        assert point.parts["text"][0].runs == ((0, 0, 2, 2),)
        runner._deposit(state, _result(0, records[:2]), context)

        assert _shape(_records(_drain(context.stage_out_queue))) == [(0, ()), (1, ())]
        assert point.aggregator.open_groups == 0
    finally:
        runner.close()


def _result(
    seq: int, payload: list[SampleRecord], counts: tuple[int, ...] | None = None
) -> RunnerResult:
    return RunnerResult(
        seq=seq,
        payload=payload,
        wait_ns=0,
        consumed_elements=len(payload),
        consumed_bytes=0,
        queue_depth_snapshot=0,
        proc_ns=0,
        output_counts=counts,
    )
