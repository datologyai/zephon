import threading
from pathlib import Path
from typing import Any, Iterable

import pytest

from tests.helpers.branching import branch_point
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
from zephon._internal.graph import Graph, Node, Stage
from zephon._internal.ops.batch import Batch
from zephon._internal.ops.delay import DelayById
from zephon._internal.ops.map_transform import MapTransform
from zephon._internal.runners.branching import BRANCH_TAG
from zephon._internal.runners.inline import InlineStageRunner
from zephon._internal.utils import cleanup
from zephon.observability.config import ExecutionTrackingMode
from zephon.ops.base import BaseOp
from zephon.ops.children import spawn_child
from zephon.ops.traits import OpTraits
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


def _branch_rec(offset: int, kind: str) -> SampleRecord:
    meta = SampleMeta(
        sample_id=(0, 0, offset), lane_id=0, chunk_id=0, chunk_offset=offset
    )
    return SampleRecord(meta=meta, payload={"kind": kind, "id": offset, "path": ()})


def _mark(tag: str, *, drop: int | None = None, max_batch: int = 64) -> MapTransform:
    """An op that adds ``tag`` to each record's path and drops record ``drop``."""

    def mark(payload: dict[str, Any]) -> dict[str, Any] | None:
        if payload["id"] == drop:
            return None
        return {**payload, "path": (*payload["path"], tag)}

    return MapTransform(mark, max_batch=max_batch)


class _Twice(BaseOp):
    """Splits each record into two children."""

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=True)

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        return [
            SampleRecord(
                meta=spawn_child(record.meta, index, is_last_child=index == 1),
                payload=dict(record.payload),
            )
            for record in elems
            for index in range(2)
        ]


def _branched_stage(
    branches: dict[str, BaseOp | None],
    *,
    u: BaseOp | None = None,
    j: BaseOp | None = None,
) -> Stage:
    """U, one branch point and, if given, J, all in one stage."""
    graph = Graph()
    upstream = graph.add("u", u or _mark("u"))
    split, merge = branch_point(graph, upstream, branches)
    if j is not None:
        graph.add("j", j, merge)
    return Stage(
        name="s",
        nodes=graph.nodes,
        placement="auto",
        break_reason="start",
        splits=[split],
        merges=[merge],
        routes=[split],
    )


def _inline(stage: Stage, **kwargs: Any) -> InlineStageRunner:
    kwargs.setdefault("stage_output_mode", "stream_items")
    return InlineStageRunner(
        stage, _ctx_services(), max_workers=1, deterministic=True, **kwargs
    )


def _paths(records: Iterable[SampleRecord]) -> list[tuple[int, tuple[str, ...]]]:
    return [(record.meta.chunk_offset, record.payload["path"]) for record in records]


def _shape(records: Iterable[SampleRecord]) -> list[tuple[Any, ...]]:
    """Each record's offset and lineage, or what kind of sentinel it is."""
    shape: list[tuple[Any, ...]] = []
    for record in records:
        meta = record.meta
        if meta.is_flush_sentinel:
            shape.append(("flush",))
        elif meta.tombstone:
            shape.append(("tombstone", meta.chunk_offset))
        elif meta.is_sentinel:
            shape.append(("eod",))
        else:
            shape.append((meta.chunk_offset, meta.lineage))
    return shape


def test_inline_runs_each_record_through_only_its_branch_in_input_order() -> None:
    # U cuts three records per batch, so the last two leave only at the end.
    stage = _branched_stage(
        {"text": _mark("text"), "chat": _mark("chat", max_batch=1), "image": None},
        u=_mark("u", max_batch=3),
        j=_mark("j", max_batch=1),
    )
    kinds = ["text", "chat", "image", "text", "chat", "text", "image", "chat"]

    out = list(
        _inline(stage).run(iter([_branch_rec(i, k) for i, k in enumerate(kinds)]))
    )

    via = {"text": ("u", "text", "j"), "chat": ("u", "chat", "j"), "image": ("u", "j")}
    assert _paths(out) == [(i, via[kind]) for i, kind in enumerate(kinds)]
    assert all(BRANCH_TAG not in record.meta.tags for record in out)


def test_inline_keeps_drops_and_children_of_a_branch_in_input_order() -> None:
    stage = _branched_stage({"text": _mark("text", drop=2), "chat": _Twice()})
    kinds = ["text", "chat", "text", "chat"]

    out = list(
        _inline(stage).run(iter([_branch_rec(i, k) for i, k in enumerate(kinds)]))
    )

    assert _shape(out) == [
        (0, ()),
        (1, (0,)),
        (1, (1,)),
        ("tombstone", 2),
        (3, (0,)),
        (3, (1,)),
    ]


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
    graph = Graph()
    upstream = graph.add("u", _mark("u", max_batch=2))
    split, merge = branch_point(graph, upstream, {"text": _mark("text"), "chat": None})
    graph.add("j", _mark("j", max_batch=1), merge)
    first = Stage("u", [upstream], "auto", "start", routes=[split])
    second = Stage(
        "text",
        graph.nodes[1:],
        "auto",
        "placement-hint",
        splits=[split],
        merges=[merge],
    )
    kinds = ["chat", "text", "text"]

    tagged = list(
        _inline(first, stage_output_mode="microbatches").run(
            iter([_branch_rec(i, k) for i, k in enumerate(kinds)])
        )
    )
    tags = [record.meta.tags[BRANCH_TAG] for batch in tagged for record in batch]
    assert tags == [1, 0, 0]

    out = list(_inline(second).run(iter(tagged)))

    assert _paths(out) == [
        (0, ("u", "j")),
        (1, ("u", "text", "j")),
        (2, ("u", "text", "j")),
    ]


def test_inline_runs_a_branch_point_whose_branches_are_all_passthrough() -> None:
    stage = _branched_stage({"text": None, "chat": None}, j=_mark("j", max_batch=1))

    out = list(
        _inline(stage).run(iter([_branch_rec(0, "chat"), _branch_rec(1, "text")]))
    )

    assert _paths(out) == [(0, ("u", "j")), (1, ("u", "j"))]


def test_inline_drops_a_failed_group_and_runs_the_next_run_afresh() -> None:
    calls: list[int] = []

    def fail_once(payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(payload["id"])
        if len(calls) == 1:
            raise ValueError("branch op failed")
        return {**payload, "path": (*payload["path"], "text")}

    runner = _inline(
        _branched_stage(
            {"text": MapTransform(fail_once), "chat": None}, u=_mark("u", max_batch=1)
        )
    )
    with pytest.raises(ValueError, match="branch op failed"):
        list(runner.run(iter([_branch_rec(0, "text")])))
    (point,) = runner._points
    assert point.aggregator.open_groups == 0

    out = list(runner.run(iter([_branch_rec(0, "text"), _branch_rec(1, "chat")])))

    assert _paths(out) == [(0, ("u", "text")), (1, ("u",))]


def test_inline_run_one_takes_only_the_records_branch() -> None:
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

    assert paths == {
        "text": ("u", "text", "j"),
        "chat": ("u", "chat", "j"),
        "image": ("u", "j"),
    }


def test_inline_run_one_rejects_what_a_branch_point_cannot_route() -> None:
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


def test_inline_run_one_rejects_a_branched_stage_that_returns_no_record() -> None:
    runner = _inline(_branched_stage({"text": None}, j=_Unwrap()))

    with pytest.raises(TypeError, match="unsupported element <class 'dict'>"):
        runner.run_one(_branch_rec(0, "text"))


def test_inline_run_one_sends_a_dropped_record_straight_to_the_merge() -> None:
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
    ("stage", "error"),
    [
        (
            _stage_with("u j", merges=True),
            "stage 's' runs merge0, but 'text' in its branch 'text' runs in "
            "another stage",
        ),
        (
            _stage_with("u text", merges=False),
            "stage 's': 'text' reads split0, which does not run right before it",
        ),
        (
            _stage_with("u j", merges=False),
            "stage 's': 'j' reads merge0, which does not run right before it",
        ),
        (
            _stage_with("j u text", merges=True),
            "stage 's': 'j' reads merge0, which does not run right before it",
        ),
    ],
    ids=["branch-op-elsewhere", "split-elsewhere", "merge-elsewhere", "merge-later"],
)
def test_inline_rejects_a_stage_it_cannot_walk(stage: Stage, error: str) -> None:
    with pytest.raises(RuntimeError, match=error):
        _inline(stage)


def test_inline_starts_a_stage_with_the_op_that_reads_an_earlier_merge() -> None:
    # The planner ends a stage at the merge before batch() or a new placement.
    runner = _inline(_stage_with("j", merges=False))

    out = list(runner.run(iter([_branch_rec(0, "text"), _branch_rec(1, "chat")])))

    assert _paths(out) == [(0, ("j",)), (1, ("j",))]


def test_inline_releases_ops_of_a_stage_it_cannot_walk(tmp_path: Path) -> None:
    stage = _stage_with("u j", merges=True)
    stage.nodes[0] = Node(name="u", op=_ResourceOp(tmp_path))

    with pytest.raises(RuntimeError, match="runs in another stage"):
        _inline(stage)

    assert not list(tmp_path.glob("*.live"))
    assert len(list(tmp_path.glob("*.closed"))) == 1
