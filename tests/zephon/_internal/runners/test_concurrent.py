# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for concurrent runner building blocks."""

import threading

import pytest

from tests.helpers.holding import Children
from tests.zephon._internal.runners._branch_helpers import (
    _branch_rec,
    _branched_stage,
    _mark,
    _packer,
)
from tests.zephon._internal.runners._helpers import _ctx_services
from zephon._internal.engine import Engine
from zephon._internal.runners.branching import BRANCH_TAG, Part, Slice
from zephon._internal.runners.concurrent import _InflightCounter
from zephon._internal.runners.threads import ThreadStageRunner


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


def test_branch_point_links_each_op_to_the_next_of_its_branch() -> None:
    stage = _branched_stage(
        {"text": [_mark("text1"), _mark("text2")], "chat": _mark("chat"), "image": None}
    )
    runner = ThreadStageRunner(stage, _ctx_services(), max_workers=1)
    try:
        (point,) = runner._points
        _, text1, text2, chat = runner.ops

        assert point.heads == {"text": text1, "chat": chat}
        links = {index: (link.branch, link.next) for index, link in point.links.items()}
        assert links == {
            text1.op_index: ("text", text2),
            text2.op_index: ("text", None),
            chat.op_index: ("chat", None),
        }
        assert runner._branch_of == point.links
        assert [state.in_branch for state in runner.ops] == [False, True, True, True]
        # A group can wait in any op of a branch: in its queue or a worker.
        assert point.window() == sum(
            state.queue_capacity + state.parallelism for state in (text1, text2, chat)
        )
    finally:
        runner.close()


def test_branch_point_knows_which_ops_come_before_and_after_a_holding_op() -> None:
    stage = _branched_stage(
        {"a": [_mark("a"), _packer(), Children(), _mark("z")], "b": _mark("b")}
    )
    runner = ThreadStageRunner(stage, _ctx_services(), max_workers=1)
    try:
        (point,) = runner._points
        _, before, holding, children, last, b = runner.ops

        assert point.holders == {"a": 1}
        roles = {
            index: (link.ordered, link.holds, link.triggered)
            for index, link in point.links.items()
        }
        # Only ops up to the holding op take groups in order; the ops after
        # it take slices that carry triggers.
        assert roles == {
            before.op_index: (True, False, False),
            holding.op_index: (False, True, False),
            children.op_index: (False, False, True),
            last.op_index: (False, False, True),
            b.op_index: (False, False, False),
        }
        assert [state.holding_mode for state in runner.ops[1:]] == [
            False,
            True,
            False,
            False,
            False,
        ]
    finally:
        runner.close()


def test_branch_point_gathers_a_holding_op_s_pieces_with_their_triggers() -> None:
    stage = _branched_stage({"a": [_packer(), Children()], "b": None})
    runner = ThreadStageRunner(stage, _ctx_services(), max_workers=1)
    try:
        (point,) = runner._points
        _, holding, _ = runner.ops
        runner._start_branch_points(runner._create_context())
        first, second, third = [_branch_rec(i, "a") for i in range(3)]

        # The holding op released three batches for group 2: two triggered
        # by entry 1 and one by entry 4. It released nothing for group 3.
        point.expect(holding.op_index, 2, 3)
        point.expect(holding.op_index, 3, 1)
        assert point.gather(holding.op_index, 2, 2, [third], 4) == []
        assert point.gather(holding.op_index, 3, 0, []) == [Slice(3, [], (), ())]
        assert point.gather(holding.op_index, 2, 0, [first], 1) == []
        assert point.gather(holding.op_index, 2, 1, [second], 1) == [
            Slice(2, [first, second, third], (), (1, 1, 4))
        ]
    finally:
        runner.close()


def test_branch_point_gathers_a_group_s_pieces_in_order_for_the_next_op() -> None:
    stage = _branched_stage({"text": [_mark("text1"), _mark("text2")], "chat": None})
    runner = ThreadStageRunner(stage, _ctx_services(), max_workers=1)
    try:
        (point,) = runner._points
        _, first, _ = runner.ops
        runner._start_branch_points(runner._create_context())
        records = [_branch_rec(i, "text") for i in range(3)]

        # Only an op that another op follows gathers.
        assert set(point.gathering) == {first.op_index}
        # The op took group 4, cut into one piece, then group 5, into three.
        point.expect(first.op_index, 4, 1)
        point.expect(first.op_index, 5, 3)
        # Pieces of two groups come back out of order, and each group goes
        # on once it is whole.
        assert point.gather(first.op_index, 5, 2, records[2:]) == []
        assert point.gather(first.op_index, 5, 0, records[:1]) == []
        assert point.gather(first.op_index, 5, 1, records[1:2]) == [Slice(5, records)]
        assert point.gather(first.op_index, 4, 0, []) == [Slice(4, [])]
        assert point.gathering[first.op_index] == {}
    finally:
        runner.close()
