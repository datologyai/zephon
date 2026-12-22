import threading
from pathlib import Path
from typing import Any, Iterable, Literal

import pytest

from tests.helpers.holding import Hold
from tests.zephon._internal.runners._branch_helpers import (
    _AB_NAMES,
    _AFTER_OPS,
    _CHAINED_KINDS,
    _CHAINED_SHAPE,
    _CHILDREN_NAMES,
    _CLOSE_LANES,
    _HOLDING_OPS,
    _MODE_MISMATCHES,
    _REBUILT_REFUSED,
    _VIA,
    _WINDOW_NAMES,
    _ab_inputs,
    _ab_stage,
    _assert_window_names,
    _branch_rec,
    _branch_recs,
    _branched_stage,
    _chained_paths,
    _chained_stage,
    _children_stage,
    _close_lanes_inputs,
    _close_lanes_reference,
    _close_lanes_stage,
    _failing_stage,
    _held_chain_inputs,
    _held_chain_stage,
    _held_record_list,
    _held_reference_stage,
    _HoldsOnce,
    _mark,
    _merged_stage,
    _mode_stage,
    _names,
    _packable,
    _paths,
    _records,
    _Same,
    _shape,
    _split_stages,
    _texts_from,
    _Twice,
    _window_inputs,
    _window_stages,
)
from tests.zephon._internal.runners._helpers import (
    _assert_close_waits_for_operator_execution,
    _BlockingOp,
    _ctx_services,
    _extract_values,
    _mk_record,
    _mk_records,
    _probe_stage,
    _resource_stage,
    _ResourceOp,
)
from zephon._internal.engine import Engine
from zephon._internal.graph import Node, Stage
from zephon._internal.ops.batch import Batch
from zephon._internal.ops.delay import DelayById
from zephon._internal.runners.branching import BRANCH_TAG
from zephon._internal.runners.inline import InlineStageRunner
from zephon._internal.utils import cleanup
from zephon.observability.config import ExecutionTrackingMode
from zephon.types import SampleBatch, SampleMeta, SampleRecord


def _collect(runner: InlineStageRunner, data: Iterable[int]) -> list[int]:
    records = _mk_records(data)
    out_records = list(runner.run(iter(records)))
    return _extract_values(out_records)


def test_inline_runner_preserves_input_order() -> None:
    op = DelayById(max_delay_ms=2.0)
    node = Node(name="delay", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")

    runner = InlineStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    data = list(range(50))
    assert _collect(runner, data) == data


def test_inline_prefetch_iterator_close_is_clean() -> None:
    op = DelayById(max_delay_ms=0.0)
    node = Node(name="delay", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")
    runner = InlineStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        prefetch_capacity=4,
        stage_output_mode="stream_items",
    )

    iterator = runner.run(iter(_mk_records(range(20))))
    got: list[SampleRecord] = []
    for _ in range(3):
        got.append(next(iterator))
    assert _extract_values(got) == [0, 1, 2]
    if hasattr(iterator, "close"):
        iterator.close()  # type: ignore[call-arg]


def test_inline_close_hard() -> None:
    op = DelayById(max_delay_ms=0.0)
    node = Node(name="delay", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")
    runner = InlineStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    list(runner.run(iter(_mk_records(range(5)))))
    runner.close(hard=True)


def test_inline_passthrough_stage_forwards_stream() -> None:
    stage = Stage(name="empty", nodes=[], placement="auto", break_reason="test")
    runner = InlineStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    data = _mk_records(range(6))
    out = list(runner.run(iter(data)))
    assert out == data


def test_inline_sentinel_bypass_accumulator_and_process_many() -> None:
    """Sentinels bypass accumulator and process_many at the runner level.

    The Batch operator with microbatch_size=3 buffers regular records in its
    accumulator and wraps them into SampleBatch via process_many.  Sentinels
    (tombstones) must not be buffered or wrapped — they should pass through
    unchanged.
    """
    op = Batch(3)
    node = Node(name="batch", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")

    runner = InlineStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )

    tomb_meta = SampleMeta(sample_id=(0, 0, 99), lane_id=0, chunk_id=0).with_tombstone(
        True
    )
    tomb = SampleRecord(meta=tomb_meta, payload={})

    # Feed: 3 regular records, then a tombstone, then 3 more regular records.
    inputs: list[SampleRecord] = [_mk_record(i) for i in range(3)]
    inputs.append(tomb)
    inputs.extend(_mk_record(i) for i in range(3, 6))

    out = list(runner.run(iter(inputs)))

    # The tombstone must appear as a bare SampleRecord (not inside a SampleBatch).
    tombstones_out = [
        item for item in out if isinstance(item, SampleRecord) and item.meta.tombstone
    ]
    assert len(tombstones_out) == 1
    assert tombstones_out[0] is tomb

    # The 6 regular records should be batched into SampleBatches.
    from zephon.types import SampleBatch

    batches_out = [item for item in out if isinstance(item, SampleBatch)]
    total_regular = sum(len(b.records) for b in batches_out)
    assert total_regular == 6


def test_inline_runner_provides_stage_info_per_op() -> None:
    runner = InlineStageRunner(
        _probe_stage("first", "second"),
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_index=3,
        stage_output_mode="stream_items",
    )
    try:
        (out,) = list(runner.run(iter(_mk_records([7]))))
    finally:
        runner.close()
    assert out.payload["first"] == (3, "probe_stage", 0, False, False)
    assert out.payload["second"] == (3, "probe_stage", 1, False, False)


def test_inline_runner_collect_stats_flag_reaches_ops() -> None:
    runner = InlineStageRunner(
        _probe_stage("probe"),
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        tracking_mode=ExecutionTrackingMode.NODES,
        stage_output_mode="stream_items",
    )
    try:
        (out,) = list(runner.run(iter(_mk_records([7]))))
    finally:
        runner.close()
    assert out.payload["probe"] == (0, "probe_stage", 0, True, False)


@pytest.mark.parametrize("hard", [False, True])
def test_close_releases_operator_resources(tmp_path: Path, hard: bool) -> None:
    runner = InlineStageRunner(
        _resource_stage(_ResourceOp(tmp_path)),
        _ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    instances = list(runner.ops[0].instances)
    try:
        assert list(runner.run(_mk_records([1, 2]))) == _mk_records([1, 2])
    finally:
        runner.close(hard=hard)
    runner.close(hard=hard)

    assert instances and all(op.resource is None for op in instances)
    assert not list(tmp_path.glob("*.live"))
    assert len(list(tmp_path.glob("*.closed"))) == 1

    with pytest.raises(RuntimeError, match="Stage runner is closed"):
        runner.run_one(_mk_record(1))
    with pytest.raises(RuntimeError, match="Stage runner is closed"):
        list(runner.run(_mk_records([1])))


@pytest.mark.parametrize("hard", [False, True])
def test_close_waits_for_operator_execution(hard: bool) -> None:
    _assert_close_waits_for_operator_execution(InlineStageRunner, hard=hard)


@pytest.mark.parametrize("hard", [False, True])
def test_close_from_active_operator_defers_teardown(tmp_path: Path, hard: bool) -> None:
    class ClosingOp(_ResourceOp):
        def process_many(self, elems):
            runner.close(hard=hard)
            assert self.resource is not None
            return super().process_many(elems)

    runner = InlineStageRunner(
        _resource_stage(ClosingOp(tmp_path)),
        _ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    errors: list[BaseException] = []

    def consume() -> None:
        try:
            assert list(runner.run(_mk_records([1]))) == _mk_records([1])
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=consume, daemon=True)
    worker.start()
    worker.join(timeout=5)
    assert not worker.is_alive(), "close must not wait on its own active operator"
    assert not errors
    assert not list(tmp_path.glob("*.live"))
    assert len(list(tmp_path.glob("*.closed"))) == 1


def test_graceful_close_defers_after_execution_wait_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cleanup, "_GRACEFUL_TIMEOUT", 0.02)
    started, proceed, closed, finished = (threading.Event() for _ in range(4))
    runner = InlineStageRunner(
        _resource_stage(_BlockingOp()),
        _ctx_services({"started": started, "proceed": proceed, "closed": closed}),
        max_workers=1,
        prefetch_capacity=1,
    )
    errors: list[BaseException] = []

    def consume() -> None:
        try:
            list(runner.run(_mk_records([1])))
        except BaseException as exc:
            errors.append(exc)

    def close() -> None:
        try:
            runner.close()
        except BaseException as exc:
            errors.append(exc)
        finally:
            finished.set()

    consumer = threading.Thread(target=consume, daemon=True)
    closer = threading.Thread(target=close, daemon=True)
    consumer.start()
    try:
        assert started.wait(5)
        closer.start()
        assert finished.wait(1), "graceful close exceeded its execution-wait budget"
        assert not closed.is_set(), "teardown overlapped operator execution"
    finally:
        proceed.set()
        consumer.join(5)
        if closer.ident is not None:
            closer.join(5)
        runner.close(hard=True)
    assert not consumer.is_alive() and not closer.is_alive()
    assert closed.wait(5)
    assert not errors


# -- branch points ---------------------------------------------------------


def _inline(stage: Stage, **kwargs: Any) -> InlineStageRunner:
    kwargs.setdefault("stage_output_mode", "stream_items")
    return InlineStageRunner(
        stage, _ctx_services(), max_workers=1, deterministic=True, **kwargs
    )


def test_inline_runs_each_record_through_only_its_branch_in_input_order() -> None:
    # U cuts three records per batch, so the last two leave only at the end.
    stage = _branched_stage(
        {"text": _mark("text"), "chat": _mark("chat", max_batch=1), "image": None},
        u=_mark("u", max_batch=3),
        j=_mark("j", max_batch=1),
    )
    kinds = ["text", "chat", "image", "text", "chat", "text", "image", "chat"]

    out = list(_inline(stage).run(iter(_branch_recs(kinds))))

    assert _paths(out) == [(i, _VIA[kind]) for i, kind in enumerate(kinds)]
    assert all(BRANCH_TAG not in record.meta.tags for record in out)


def test_inline_keeps_input_order_when_u_gives_a_lane_twice_in_one_call() -> None:
    # U gives a result per record, so this call gives lane 0, lane 1, then
    # lane 0 again, as a timed flush can when the GIL is busy. As one group,
    # the text op, which batches by lane, would return record 2 before
    # record 1.
    stage = _branched_stage(
        {"text": _mark("text"), "chat": None}, u=_mark("u", max_batch=1)
    )

    out = list(_inline(stage).run(iter([_texts_from([0, 1, 0])])))

    assert _paths(out) == [(i, ("u", "text")) for i in range(3)]


def test_inline_cuts_a_group_where_the_lane_changes_in_a_result_of_u() -> None:
    # U keeps the default passthrough accumulator, so its one result is the
    # whole microbatch, lanes 0, 1, 0. As one group, the text op would return
    # record 2 before record 1.
    stage = _branched_stage({"text": _mark("text"), "chat": None}, u=_Same())

    out = list(_inline(stage).run(iter([_texts_from([0, 1, 0])])))

    assert _paths(out) == [(i, ("text",)) for i in range(3)]


def test_inline_keeps_input_order_of_a_microbatch_from_u_s_stage() -> None:
    # U ends the first stage and takes two records of a lane at a time, so
    # its results here are records 0 and 2, 1 and 3, then 4 and 5, and the
    # stage sends them on in one microbatch of lanes 0, 1, 0. The second
    # stage cuts it into a group per lane run.
    first, second = _split_stages(j=False)
    tagged = list(
        _inline(first, stage_output_mode="microbatches").run(
            iter([_texts_from([0, 1, 0, 1, 0, 0])])
        )
    )

    out = list(_inline(second).run(iter(tagged)))

    assert [[r.meta.chunk_offset for r in batch] for batch in tagged] == [
        [0, 2, 1, 3, 4, 5]
    ]
    assert _paths(out) == [(i, ("u", "text")) for i in (0, 2, 1, 3, 4, 5)]


def test_inline_keeps_drops_and_children_of_a_branch_in_input_order() -> None:
    stage = _branched_stage({"text": _mark("text", drop=2), "chat": _Twice()})

    out = list(_inline(stage).run(iter(_branch_recs(["text", "chat"] * 2))))

    assert _shape(out) == [
        (0, ()),
        (1, (0,)),
        (1, (1,)),
        ("tombstone", 2),
        (3, (0,)),
        (3, (1,)),
    ]


def test_inline_runs_each_branch_s_ops_in_order() -> None:
    out = list(_inline(_chained_stage()).run(iter(_branch_recs(_CHAINED_KINDS))))

    assert _shape(out) == _CHAINED_SHAPE
    assert _paths(r for r in out if not r.meta.tombstone) == _chained_paths()


def test_inline_passes_each_sentinel_through_every_op_of_a_branch() -> None:
    stage = _branched_stage(
        {"text": [_mark("text1"), _mark("text2")], "chat": None},
        u=_mark("u", max_batch=1),
    )
    runner = _inline(stage)
    inputs = [
        _branch_rec(0, "text"),
        Engine._make_flush_sentinel(0, boundary_cid=1),
        _branch_rec(1, "chat"),
        Engine._make_source_exhausted_sentinel(0, 0),
        _branch_rec(2, "text"),
    ]

    out = list(runner.run(iter(inputs)))

    assert _shape(out) == [(0, ()), ("flush",), (1, ()), ("eod",), (2, ())]
    assert _paths(r for r in out if not r.meta.is_sentinel) == [
        (0, ("u", "text1", "text2")),
        (1, ("u",)),
        (2, ("u", "text1", "text2")),
    ]
    _, first, second = runner.ops
    assert first._get_source_exhaustion(0).exhausted == {0}
    assert second._get_source_exhaustion(0).exhausted == {0}


def test_inline_sends_each_sentinel_once_after_every_branch_op_saw_it() -> None:
    stage = _branched_stage(
        {"text": _mark("text"), "chat": _mark("chat"), "image": None},
        u=_mark("u", max_batch=1),
    )
    runner = _inline(stage)
    dropped = SampleRecord(
        meta=_branch_rec(2, "text").meta.with_tombstone(), payload={}
    )
    inputs = [
        _branch_rec(0, "text"),
        Engine._make_flush_sentinel(0, boundary_cid=1),
        _branch_rec(1, "chat"),
        dropped,
        Engine._make_source_exhausted_sentinel(0, 0),
        _branch_rec(3, "image"),
    ]

    out = list(runner.run(iter(inputs)))

    assert _shape(out) == [
        (0, ()),
        ("flush",),
        (1, ()),
        ("tombstone", 2),
        ("eod",),
        (3, ()),
    ]
    _, text, chat = runner.ops
    assert text._get_source_exhaustion(0).exhausted == {0}
    assert chat._get_source_exhaustion(0).exhausted == {0}


def test_inline_routes_records_that_u_tagged_in_an_earlier_stage() -> None:
    first, second = _split_stages()

    tagged = list(
        _inline(first, stage_output_mode="microbatches").run(
            iter(_branch_recs(["chat", "text", "text"]))
        )
    )
    tags = [record.meta.tags[BRANCH_TAG] for record in _records(tagged)]
    assert tags == [1, 0, 0]

    out = list(_inline(second).run(iter(tagged)))

    assert _paths(out) == [
        (0, ("u", "j")),
        (1, ("u", "text", "j")),
        (2, ("u", "text", "j")),
    ]


def test_inline_keeps_the_microbatches_of_records_tagged_in_an_earlier_stage() -> None:
    # The second stage ends at the merge; each microbatch from U's stage is
    # one group, so it comes out whole.
    first, second = _split_stages(j=False)
    tagged = list(
        _inline(first, stage_output_mode="microbatches").run(
            iter(_branch_recs(["chat", "text", "text", "chat", "text"]))
        )
    )

    out = list(_inline(second, stage_output_mode="microbatches").run(iter(tagged)))

    assert [len(batch) for batch in tagged] == [2, 2, 1]
    assert [[r.meta.chunk_offset for r in batch] for batch in out] == [
        [0, 1],
        [2, 3],
        [4],
    ]


def test_inline_closes_a_group_whose_branch_op_already_heard_a_notice() -> None:
    # U ran in an earlier stage and passes on the same notice twice. The
    # branch op skips the second, which gives no batch, and the group still
    # completes.
    _, second = _split_stages()
    notice = Engine._make_source_exhausted_sentinel(0, 0)
    tagged = [
        _branch_rec(0, "text"),
        notice,
        _branch_rec(1, "chat"),
        notice,
        _branch_rec(2, "text"),
    ]
    tagged[0].meta.tags[BRANCH_TAG] = 0
    tagged[2].meta.tags[BRANCH_TAG] = 1
    tagged[4].meta.tags[BRANCH_TAG] = 0

    out = list(_inline(second).run(iter([[record] for record in tagged])))

    # J has heard the notice too, so it passes on only the first.
    assert _shape(out) == [(0, ()), ("eod",), (1, ()), (2, ())]


def test_inline_runs_a_branch_point_whose_branches_are_all_passthrough() -> None:
    stage = _branched_stage({"text": None, "chat": None}, j=_mark("j", max_batch=1))

    out = list(_inline(stage).run(iter(_branch_recs(["chat", "text"]))))

    assert _paths(out) == [(0, ("u", "j")), (1, ("u", "j"))]


def test_inline_routes_a_stage_whose_branches_are_all_passthrough() -> None:
    # U ran in an earlier stage and the merge ends this one, so no op runs
    # here, but the records still go through the branch point.
    first, second = _split_stages(j=False, text=False)
    tagged = list(
        _inline(first, stage_output_mode="microbatches").run(
            iter(_branch_recs(["chat", "text"]))
        )
    )

    out = list(_inline(second).run(iter(tagged)))

    assert _paths(out) == [(0, ("u",)), (1, ("u",))]
    assert all(BRANCH_TAG not in record.meta.tags for record in out)


def test_inline_drops_a_failed_group_and_runs_the_next_run_afresh() -> None:
    runner = _inline(_failing_stage())
    with pytest.raises(ValueError, match="branch op failed"):
        list(runner.run(iter(_branch_recs(["text"]))))
    (point,) = runner._points
    assert point.aggregator.open_groups == 0

    out = list(runner.run(iter(_branch_recs(["text", "chat"]))))

    assert _paths(out) == [(0, ("u", "text")), (1, ("u",))]


@pytest.mark.parametrize("flush", [False, True], ids=["end", "flush"])
def test_inline_puts_a_held_record_where_the_input_that_released_it_was(
    flush: bool,
) -> None:
    # a3 sends out the bin of a0 and a2, so it goes where a3 was. a3 waits
    # in the packer until the flush, or the end of the stream.
    out = list(_inline(_ab_stage()).run(iter(_ab_inputs(flush=flush))))

    assert _names(out) == _AB_NAMES + (["F"] if flush else [])


def test_inline_puts_what_a_child_released_where_its_parent_was() -> None:
    a0, b1, a2 = _packable(0, "a"), _packable(1, "b"), _packable(2, "a")

    out = list(_inline(_children_stage()).run(iter([[a0, b1, a2]])))

    assert _names(out) == _CHILDREN_NAMES


@pytest.mark.parametrize("holding", list(_HOLDING_OPS))
def test_inline_runs_a_branch_that_holds_records_as_one_op_would(holding: str) -> None:
    make = _HOLDING_OPS[holding]
    reference = _inline(_held_reference_stage(make()))
    expected = list(reference.run(iter(_held_chain_inputs())))

    out = list(_inline(_held_chain_stage(make())).run(iter(_held_chain_inputs())))

    assert _names(out) == _names(expected)
    assert _held_record_list(out) == _held_record_list(expected)


@pytest.mark.parametrize("after", list(_AFTER_OPS))
@pytest.mark.parametrize("holding", list(_HOLDING_OPS))
def test_inline_runs_the_ops_after_a_holding_op_as_one_chain_would(
    holding: str, after: str
) -> None:
    # The reference holds a's records in one op that passes the others
    # through, then runs the ops after the holding op on what it made alone.
    make, then = _HOLDING_OPS[holding], _AFTER_OPS[after]
    reference = _inline(_held_reference_stage(make(), after=then()))
    expected = list(reference.run(iter(_held_chain_inputs())))
    plain = list(_inline(_held_reference_stage(make())).run(iter(_held_chain_inputs())))
    runner = _inline(_held_chain_stage(make(), after=then()))

    out = list(runner.run(iter(_held_chain_inputs())))

    assert _names(out) == _names(expected)
    assert _held_record_list(out) == _held_record_list(expected)
    # The ops after the holding op changed what it made.
    assert _held_record_list(out) != _held_record_list(plain)


@pytest.mark.parametrize("max_batch", [1, 2, 64])
def test_inline_runs_a_close_flush_from_several_lanes_in_input_order(
    max_batch: int,
) -> None:
    # With batches of two, lane 1's two packs fill one before lane 0's pack,
    # which waits for the flush, unless each lane's run is flushed apart.
    expected = list(
        _inline(_close_lanes_reference(max_batch)).run(iter(_close_lanes_inputs()))
    )
    runner = _inline(_close_lanes_stage(max_batch))

    out = list(runner.run(iter(_close_lanes_inputs())))

    assert [record.meta.lane_id for record in out] == _CLOSE_LANES
    assert _held_record_list(out) == _held_record_list(expected)


@pytest.mark.parametrize("children", [False, True], ids=["last", "children-after"])
@pytest.mark.parametrize("algorithm", list(_WINDOW_NAMES))
def test_inline_sends_out_what_a_branch_holds_before_a_flush_and_at_the_end(
    algorithm: str, children: bool
) -> None:
    # With children, what the flush and the end release goes through the op
    # after the packer first, and still out before the flush, or last.
    first, second = _window_stages(algorithm, children=children)
    tagged = _inline(first, stage_output_mode="microbatches").run(
        iter(_window_inputs())
    )

    out = list(_inline(second).run(tagged))

    _assert_window_names(_names(out), algorithm, children=children)


class _HoldsInBatches(Hold):
    """Holds records like Hold, but returns each batch as one SampleBatch."""

    def process_many(self, elems: list[SampleRecord]) -> list[Any]:
        return [SampleBatch(tuple(elems))]


def test_inline_refuses_a_holding_op_that_returns_a_batch() -> None:
    # A misbehaving op's SampleBatch reaches the merge, which names the op's
    # branch, rather than failing on the way where no record has a lane.
    stage = _branched_stage({"a": _HoldsInBatches(2), "b": None}, u=_Same())
    records = [_branch_rec(offset, "a") for offset in range(3)]

    with pytest.raises(
        TypeError,
        match="holding branch 'a' returned a SampleBatch in group 0; branches "
        "merge single records",
    ):
        list(_inline(stage).run(iter([records])))


@pytest.mark.parametrize(("holds", "plan"), _MODE_MISMATCHES)
def test_inline_refuses_a_branch_op_whose_accumulator_disagrees_with_the_plan(
    holds: Literal["at_plan", "at_run"], plan: str
) -> None:
    with pytest.raises(
        RuntimeError,
        match=rf"branch op 'a': the plan says it {plan}, but .*_holds_per_lane the "
        r"same at plan time",
    ):
        _inline(_mode_stage(Hold(2, holds=holds)))


def test_inline_checks_the_accumulator_each_run_builds_before_any_data() -> None:
    runner = _inline(_mode_stage(_HoldsOnce()))
    outputs = runner.run(iter([[_packable(0, "a"), _packable(1, "b")]]))

    with pytest.raises(RuntimeError, match=_REBUILT_REFUSED):
        next(outputs)


@pytest.mark.parametrize(
    "after_holding", [False, True], ids=["alone", "after-holding-op"]
)
def test_inline_refuses_a_branch_op_that_merges_inputs_it_claims_to_keep_apart(
    after_holding: bool,
) -> None:
    # After a holding op, the merging op takes the two records it lets go
    # together, triggered by the second.
    runner = _inline(_merged_stage(after_holding=after_holding))

    with pytest.raises(RuntimeError, match="branch ops must be record-local"):
        list(runner.run(iter(_ab_inputs(flush=False))))
