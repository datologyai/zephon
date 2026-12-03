# Copyright 2026 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Branch points on hand-built stages, run by each runner that supports them.

Every test runs on the inline runner, the reference, and on the thread
runner, which must give the same records in the same order. A runner joins
``RUNNERS`` in the change that wires branches into it.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.branching import branch_point, router
from tests.zephon._internal.runners._helpers import _ctx_services, _ResourceOp
from zephon._internal.engine import Engine
from zephon._internal.graph import Graph, Node, Stage
from zephon._internal.ops.map_transform import MapTransform
from zephon._internal.runners.base import StageRunnerBase
from zephon._internal.runners.branching import BRANCH_TAG
from zephon._internal.runners.concurrent import ConcurrentRunContext
from zephon._internal.runners.inline import InlineStageRunner
from zephon._internal.runners.threads import ThreadStageRunner
from zephon.ops.base import BaseOp
from zephon.ops.children import spawn_child
from zephon.ops.traits import OpTraits
from zephon.types import SampleBatch, SampleMeta, SampleRecord

RUNNERS = ["inline", "threads"]

Runner = StageRunnerBase[Any]
MakeRunner = Callable[..., Runner]


@pytest.fixture(params=RUNNERS)
def runner_type(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
def make_runner(runner_type: str) -> Iterator[MakeRunner]:
    """Build runners of ``runner_type`` for a stage, and close them afterwards."""
    built: list[Runner] = []

    def make(stage: Stage, **kwargs: Any) -> Runner:
        kwargs.setdefault("stage_output_mode", "stream_items")
        kwargs.setdefault("deterministic", True)
        runner: Runner
        if runner_type == "inline":
            runner = InlineStageRunner(stage, _ctx_services(), max_workers=1, **kwargs)
        else:
            kwargs.setdefault("queue_capacity", 2)
            runner = ThreadStageRunner(stage, _ctx_services(), max_workers=4, **kwargs)
        built.append(runner)
        return runner

    yield make
    for runner in built:
        runner.close()


def _rec(offset: int, kind: str) -> SampleRecord:
    meta = SampleMeta(
        sample_id=(0, 0, offset), lane_id=0, chunk_id=0, chunk_offset=offset
    )
    return SampleRecord(meta=meta, payload={"kind": kind, "id": offset, "path": ()})


def _recs(kinds: Iterable[str]) -> list[SampleRecord]:
    return [_rec(i, kind) for i, kind in enumerate(kinds)]


def _mark(
    tag: str,
    *,
    drop: int | None = None,
    max_batch: int = 64,
    slow_first: bool = False,
) -> MapTransform:
    """An op that adds ``tag`` to each record's path and drops record ``drop``.

    With ``slow_first``, earlier records take longer, so on a runner with
    several workers later batches finish first.
    """

    def mark(payload: dict[str, Any]) -> dict[str, Any] | None:
        if slow_first:
            time.sleep(max(0, 8 - payload["id"]) / 1000)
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


class _Nothing(BaseOp):
    """Gives no record for any batch, not even a dropped one."""

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=True)

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        return []


def _branched_stage(
    branches: dict[str, BaseOp | None],
    *,
    u: BaseOp | None = None,
    j: BaseOp | None = None,
    parallelism: int | None = None,
) -> Stage:
    """U, one branch point and, if given, J, all in one stage.

    ``parallelism`` sets every branch op's.
    """
    graph = Graph()
    upstream = graph.add("u", u or _mark("u"))
    split, merge = branch_point(graph, upstream, branches)
    if parallelism is not None:
        for tail in merge.branches.values():
            if isinstance(tail, Node):
                tail.parallelism = parallelism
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


def _records(items: Iterable[Any]) -> list[SampleRecord]:
    """Flatten a run's output, whether microbatches or single records."""
    records: list[SampleRecord] = []
    for item in items:
        records.extend(item if isinstance(item, list) else [item])
    return records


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


_VIA = {"text": ("u", "text", "j"), "chat": ("u", "chat", "j"), "image": ("u", "j")}


def test_each_record_goes_through_only_its_branch_in_input_order(
    make_runner: MakeRunner,
) -> None:
    # U cuts three records per batch, so the last two leave only at the end.
    stage = _branched_stage(
        {"text": _mark("text"), "chat": _mark("chat", max_batch=1), "image": None},
        u=_mark("u", max_batch=3),
        j=_mark("j", max_batch=1),
    )
    kinds = ["text", "chat", "image", "text", "chat", "text", "image", "chat"]

    out = list(make_runner(stage).run(iter(_recs(kinds))))

    assert _paths(out) == [(i, _VIA[kind]) for i, kind in enumerate(kinds)]
    assert all(BRANCH_TAG not in record.meta.tags for record in out)


def test_rebuilds_slices_cut_into_batches_that_finish_out_of_order(
    make_runner: MakeRunner,
) -> None:
    # One batch of U is one group. Each branch op cuts its slice into batches
    # of one, and earlier records take longer, so later batches finish first.
    stage = _branched_stage(
        {
            "text": _mark("text", max_batch=1, slow_first=True),
            "chat": _mark("chat", max_batch=1, slow_first=True),
            "image": None,
        },
        u=_mark("u", max_batch=8),
        j=_mark("j"),
        parallelism=3,
    )
    kinds = ["text", "chat", "text", "image", "text", "chat", "chat", "text"]

    out = list(make_runner(stage).run(iter(_recs(kinds))))

    assert _paths(out) == [(i, _VIA[kind]) for i, kind in enumerate(kinds)]


def test_without_determinism_every_record_comes_out_once(
    make_runner: MakeRunner,
) -> None:
    stage = _branched_stage(
        {
            "text": _mark("text", drop=3, max_batch=1, slow_first=True),
            "chat": _mark("chat", max_batch=2),
            "image": None,
        },
        u=_mark("u", max_batch=3),
        parallelism=3,
    )
    kinds = ["text", "chat", "image", "text", "chat", "text", "image", "chat"]

    out = list(make_runner(stage, deterministic=False).run(iter(_recs(kinds))))

    expected = [(i, _VIA[kind][:-1]) for i, kind in enumerate(kinds) if i != 3]
    assert sorted(_paths(r for r in out if not r.meta.tombstone)) == expected
    assert [r.meta.chunk_offset for r in out if r.meta.tombstone] == [3]


def test_without_determinism_a_branch_op_that_gives_nothing_closes_its_group(
    make_runner: MakeRunner,
) -> None:
    stage = _branched_stage({"text": _Nothing(), "chat": _mark("chat")})
    kinds = ["text", "chat", "text", "chat"]

    out = list(make_runner(stage, deterministic=False).run(iter(_recs(kinds))))

    assert sorted(_paths(out)) == [(1, ("u", "chat")), (3, ("u", "chat"))]


def test_drops_and_children_of_a_branch_stay_in_input_order(
    make_runner: MakeRunner,
) -> None:
    stage = _branched_stage({"text": _mark("text", drop=2), "chat": _Twice()})
    kinds = ["text", "chat", "text", "chat"]

    out = list(make_runner(stage).run(iter(_recs(kinds))))

    assert _shape(out) == [
        (0, ()),
        (1, (0,)),
        (1, (1,)),
        ("tombstone", 2),
        (3, (0,)),
        (3, (1,)),
    ]


def test_each_sentinel_goes_out_once_after_every_branch_op_saw_it(
    make_runner: MakeRunner,
) -> None:
    stage = _branched_stage(
        {"text": _mark("text"), "chat": _mark("chat"), "image": None},
        u=_mark("u", max_batch=1),
    )
    runner = make_runner(stage)
    dropped = SampleRecord(meta=_rec(2, "text").meta.with_tombstone(), payload={})
    inputs = [
        _rec(0, "text"),
        Engine._make_flush_sentinel(0, boundary_cid=1),
        _rec(1, "chat"),
        dropped,
        Engine._make_source_exhausted_sentinel(0, 0),
        _rec(3, "image"),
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


def _split_stages(*, j: bool = True) -> tuple[Stage, Stage]:
    """U alone in a stage, then the branch ops and, if ``j``, J in the next."""
    graph = Graph()
    upstream = graph.add("u", _mark("u", max_batch=2))
    split, merge = branch_point(graph, upstream, {"text": _mark("text"), "chat": None})
    if j:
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
    return first, second


def test_routes_records_that_u_tagged_in_an_earlier_stage(
    make_runner: MakeRunner,
) -> None:
    first, second = _split_stages()
    kinds = ["chat", "text", "text"]

    tagged = list(
        make_runner(first, stage_output_mode="microbatches").run(iter(_recs(kinds)))
    )
    tags = [record.meta.tags[BRANCH_TAG] for record in _records(tagged)]
    assert tags == [1, 0, 0]

    out = list(make_runner(second).run(iter(tagged)))

    assert _paths(out) == [
        (0, ("u", "j")),
        (1, ("u", "text", "j")),
        (2, ("u", "text", "j")),
    ]


def test_a_stage_that_routes_tagged_records_keeps_their_microbatches(
    make_runner: MakeRunner,
) -> None:
    # The second stage ends at the merge; each microbatch from U's stage is
    # one group, so it comes out whole.
    first, second = _split_stages(j=False)
    tagged = list(
        make_runner(first, stage_output_mode="microbatches").run(
            iter(_recs(["chat", "text", "text", "chat", "text"]))
        )
    )

    out = list(make_runner(second, stage_output_mode="microbatches").run(iter(tagged)))

    assert [len(batch) for batch in tagged] == [2, 2, 1]
    assert [[r.meta.chunk_offset for r in batch] for batch in out] == [
        [0, 1],
        [2, 3],
        [4],
    ]


def test_a_branch_op_that_already_heard_a_notice_still_closes_its_group(
    make_runner: MakeRunner,
) -> None:
    # U ran in an earlier stage and passes on the same notice twice. The
    # branch op skips the second, which gives no batch, and the group still
    # completes.
    _, second = _split_stages()
    notice = Engine._make_source_exhausted_sentinel(0, 0)
    tagged = [
        _rec(0, "text"),
        notice,
        _rec(1, "chat"),
        notice,
        _rec(2, "text"),
    ]
    tagged[0].meta.tags[BRANCH_TAG] = 0
    tagged[2].meta.tags[BRANCH_TAG] = 1
    tagged[4].meta.tags[BRANCH_TAG] = 0

    out = list(make_runner(second).run(iter([[record] for record in tagged])))

    # J has heard the notice too, so it passes on only the first.
    assert _shape(out) == [(0, ()), ("eod",), (1, ()), (2, ())]


def test_runs_a_branch_point_whose_branches_are_all_passthrough(
    make_runner: MakeRunner,
) -> None:
    stage = _branched_stage({"text": None, "chat": None}, j=_mark("j", max_batch=1))

    out = list(make_runner(stage).run(iter([_rec(0, "chat"), _rec(1, "text")])))

    assert _paths(out) == [(0, ("u", "j")), (1, ("u", "j"))]


def _failing_stage(calls: list[int]) -> Stage:
    """A branch op that fails on its first call only."""

    def fail_once(payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(payload["id"])
        if len(calls) == 1:
            raise ValueError("branch op failed")
        return {**payload, "path": (*payload["path"], "text")}

    return _branched_stage(
        {"text": MapTransform(fail_once), "chat": None}, u=_mark("u", max_batch=1)
    )


def test_a_failing_branch_op_ends_the_run_and_drops_open_groups(
    make_runner: MakeRunner,
) -> None:
    runner = make_runner(_failing_stage([]))

    with pytest.raises(ValueError, match="branch op failed"):
        list(runner.run(iter([_rec(0, "text"), _rec(1, "chat")])))

    (point,) = runner._points  # pyright: ignore[reportAttributeAccessIssue]
    assert point.aggregator.open_groups == 0


# The engine builds new runners for each run. The thread runner cannot run
# again after an error, with or without branches: its seq counters carry over.
@pytest.mark.parametrize("runner_type", ["inline"])
def test_the_next_run_starts_afresh_after_a_failed_group(
    make_runner: MakeRunner,
) -> None:
    runner = make_runner(_failing_stage([]))
    with pytest.raises(ValueError, match="branch op failed"):
        list(runner.run(iter([_rec(0, "text")])))

    out = list(runner.run(iter([_rec(0, "text"), _rec(1, "chat")])))

    assert _paths(out) == [(0, ("u", "text")), (1, ("u",))]


def test_run_one_takes_only_the_records_branch(make_runner: MakeRunner) -> None:
    runner = make_runner(
        _branched_stage(
            {"text": _mark("text"), "chat": _mark("chat"), "image": None},
            j=_mark("j"),
        )
    )

    paths = {
        kind: runner.run_one(_rec(0, kind)).payload["path"]  # pyright: ignore[reportAttributeAccessIssue]
        for kind in ("text", "chat", "image")
    }

    assert paths == _VIA


def test_run_one_rejects_what_a_branch_point_cannot_route(
    make_runner: MakeRunner,
) -> None:
    graph = Graph()
    upstream = graph.add("u", _mark("u"))
    split, merge = branch_point(graph, upstream, {"text": _Twice(), "chat": None})
    stage = Stage(
        "text", graph.nodes[1:], "auto", "start", splits=[split], merges=[merge]
    )
    runner = make_runner(stage)

    with pytest.raises(
        TypeError, match="split0 routes single records, got SampleBatch"
    ):
        runner.run_one(SampleBatch(records=[_rec(0, "chat")]))
    with pytest.raises(RuntimeError, match="requires 1->1 ops"):
        runner.run_one(_rec(0, "text"))
    assert runner.run_one(_rec(1, "chat")).payload["path"] == ()  # pyright: ignore[reportAttributeAccessIssue]


class _Unwrap(BaseOp):
    """Returns each record's payload instead of the record."""

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=True)

    def process_many(self, elems: list[SampleRecord]) -> list[Any]:
        return [record.payload for record in elems]


def test_run_one_rejects_a_branched_stage_that_returns_no_record(
    make_runner: MakeRunner,
) -> None:
    runner = make_runner(_branched_stage({"text": None}, j=_Unwrap()))

    with pytest.raises(TypeError, match="unsupported element <class 'dict'>"):
        runner.run_one(_rec(0, "text"))


def test_run_one_sends_a_dropped_record_straight_to_the_merge(
    make_runner: MakeRunner,
) -> None:
    # U drops the record, so its tombstone has no payload for the router. The
    # branch op would split it in two, which run_one rejects.
    runner = make_runner(
        _branched_stage({"text": _Twice()}, u=_mark("u", drop=0), j=_mark("j"))
    )

    out = runner.run_one(_rec(0, "text"))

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
def test_rejects_a_stage_it_cannot_walk(
    make_runner: MakeRunner, nodes: str, merges: bool, error: str
) -> None:
    with pytest.raises(RuntimeError, match=error):
        make_runner(_stage_with(nodes, merges=merges))


def test_starts_a_stage_with_the_op_that_reads_an_earlier_merge(
    make_runner: MakeRunner,
) -> None:
    # The planner ends a stage at the merge before batch() or a new placement.
    runner = make_runner(_stage_with("j", merges=False))

    out = list(runner.run(iter([_rec(0, "text"), _rec(1, "chat")])))

    assert _paths(out) == [(0, ("j",)), (1, ("j",))]


def test_releases_ops_of_a_stage_it_cannot_walk(
    make_runner: MakeRunner, tmp_path: Path
) -> None:
    stage = _stage_with("u j", merges=True)
    stage.nodes[0] = Node(name="u", op=_ResourceOp(tmp_path))

    with pytest.raises(RuntimeError, match="runs in another stage"):
        make_runner(stage)

    assert not list(tmp_path.glob("*.live"))
    assert len(list(tmp_path.glob("*.closed"))) == 1


# -- thread runner ----------------------------------------------------------


def _threads(stage: Stage, **kwargs: Any) -> ThreadStageRunner:
    kwargs.setdefault("stage_output_mode", "stream_items")
    kwargs.setdefault("deterministic", True)
    return ThreadStageRunner(stage, _ctx_services(), max_workers=4, **kwargs)


def test_threads_reject_a_branch_with_two_ops(tmp_path: Path) -> None:
    # Pipeline.branch() holds one op per branch; a hand-built graph can chain two.
    graph = Graph()
    upstream = graph.add("u", _mark("u"))
    split = graph.add_split("split0", upstream, router("text"))
    first = graph.add("first", _ResourceOp(tmp_path), split)
    second = graph.add("second", _mark("second"), first)
    merge = graph.add_merge("merge0", split, {"text": second})
    stage = Stage(
        "s",
        graph.nodes,
        "auto",
        "start",
        splits=[split],
        merges=[merge],
        routes=[split],
    )

    with pytest.raises(
        RuntimeError, match="runs 'first', 'second'; this runner runs at most one op"
    ):
        _threads(stage)
    assert not list(tmp_path.glob("*.live"))


@pytest.mark.timeout(60)
def test_threads_keep_records_in_order_when_one_rare_branch_is_slow() -> None:
    # Queues of one: U waits on the rare branch whenever it routes there,
    # while the common branch races ahead and its parts wait in the merge.
    def slow(payload: dict[str, Any]) -> dict[str, Any]:
        time.sleep(0.02)
        return {**payload, "path": (*payload["path"], "rare")}

    stage = _branched_stage(
        {"common": _mark("common", max_batch=1), "rare": MapTransform(slow)},
        u=_mark("u", max_batch=4),
        j=_mark("j", max_batch=1),
    )
    kinds = ["rare" if i % 50 == 7 else "common" for i in range(400)]
    runner = _threads(stage, queue_capacity=1)
    try:
        out = list(runner.run(iter(_recs(kinds))))
    finally:
        runner.close()

    assert _paths(out) == [(i, ("u", kind, "j")) for i, kind in enumerate(kinds)]


@pytest.mark.timeout(60)
def test_threads_end_a_run_closed_early_without_an_error() -> None:
    def endless() -> Iterator[SampleRecord]:
        offset = 0
        while True:
            yield _rec(offset, "text" if offset % 3 else "chat")
            offset += 1

    runner = _threads(
        _branched_stage(
            {"text": _mark("text", max_batch=1), "chat": None},
            u=_mark("u", max_batch=2),
        )
    )
    contexts: list[ConcurrentRunContext] = []
    create_context = runner._create_context

    def remember_context() -> ConcurrentRunContext:
        contexts.append(create_context())
        return contexts[-1]

    runner._create_context = remember_context  # type: ignore[method-assign]
    try:
        stream = runner.run(endless())
        first = [next(stream) for _ in range(3)]
        stream.close()  # pyright: ignore[reportAttributeAccessIssue]
    finally:
        runner.close()

    assert _paths(first) == [(0, ("u",)), (1, ("u", "text")), (2, ("u", "text"))]
    (context,) = contexts
    # Groups still open when the run stopped are dropped, not reported as
    # missing parts.
    assert context.error is None
    assert not any(pump.is_alive() for pump in context.pumps)
