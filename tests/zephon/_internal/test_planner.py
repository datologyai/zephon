from typing import Any, Callable

import pytest

from tests.helpers.branching import branch_point, router
from zephon._internal.graph import Graph, Node, Plan, Split, Stage
from zephon._internal.ops.batch import Batch
from zephon._internal.ops.delay import DelayById
from zephon._internal.ops.fetch import FetchOp
from zephon._internal.ops.map_transform import MapBatchTransform, MapTransform
from zephon._internal.ops.materialize import Materialize
from zephon._internal.ops.replay_filter import ReplayFilter
from zephon._internal.planner import Planner
from zephon.ops.accumulators import Accumulator, PassthroughAccumulator
from zephon.ops.base import BaseOp
from zephon.ops.traits import OpTraits


def test_planner_single_stage_explain_and_indexable_true() -> None:
    g = Graph()
    g.add("op0", DelayById(max_delay_ms=0.0))
    g.add("op1", DelayById(max_delay_ms=0.0), *g.nodes)
    plan = Planner().make_plan(g)

    assert len(plan.stages) == 1
    assert plan.indexable is True
    exp = plan.explain.splitlines()
    assert len(exp) == 1
    assert "Stage[0]" in exp[0]
    assert "place=auto" in exp[0]
    stage0_names = [nd.name for nd in plan.stages[0].nodes]
    assert stage0_names == ["op0", "op1", "op1_replay_filter"]


def test_planner_splits_on_placement_and_sets_indexable_false() -> None:
    g = Graph()
    g.add("a", DelayById(max_delay_ms=0.0))
    g.add("b", DelayById(max_delay_ms=0.0), *g.nodes, placement="local")
    # Add a non-indexable op to flip indexable flag
    g.add("c", Materialize(), *g.nodes, placement="local")
    plan = Planner().make_plan(g)

    assert len(plan.stages) == 2
    assert plan.stages[0].placement == "auto"
    assert plan.stages[1].placement == "local"
    # First stage break reason is from initial state (start), then placement-hint
    assert plan.stages[1].break_reason in {"placement-hint", "barrier"}
    assert plan.indexable is False
    assert plan.stages[1].nodes[-1].name == "c_replay_filter"


def test_planner_injects_filter_before_batch() -> None:
    g = Graph()
    upstream = g.add("upstream", DelayById(max_delay_ms=0.0))
    g.add("batch", Batch(microbatch_size=4), upstream)

    plan = Planner().make_plan(g)
    batch_stage = next(
        stage
        for stage in plan.stages
        if any(isinstance(nd.op, Batch) for nd in stage.nodes)
    )
    names = [nd.name for nd in batch_stage.nodes]
    assert names == ["batch_replay_filter", "batch"]
    assert isinstance(batch_stage.nodes[0].op, ReplayFilter)


def test_planner_merges_batch_with_post_batch_ops() -> None:
    """When post-batch ops exist, they merge into the batch stage (not inline)."""
    g = Graph()
    upstream = g.add("upstream", DelayById(max_delay_ms=0.0))
    batch = g.add("batch", Batch(microbatch_size=4), upstream)
    g.add("tail", DelayById(max_delay_ms=0.0), batch)

    plan = Planner().make_plan(g)
    assert len(plan.stages) == 2

    head_nodes = [nd.name for nd in plan.stages[0].nodes]
    batch_nodes = [nd.name for nd in plan.stages[1].nodes]

    assert head_nodes == ["upstream"]
    assert batch_nodes == ["batch_replay_filter", "batch", "tail"]

    # Threads (not inline/process) because post-batch ops create tensors
    assert plan.stages[1].runner_hint == "threads"


def test_planner_batch_terminal_stays_inline() -> None:
    """When batch is the last op (no post-batch ops), it stays inline."""
    g = Graph()
    upstream = g.add("upstream", DelayById(max_delay_ms=0.0))
    g.add("batch", Batch(microbatch_size=4), upstream)

    plan = Planner().make_plan(g)
    assert len(plan.stages) == 2

    head_nodes = [nd.name for nd in plan.stages[0].nodes]
    batch_nodes = [nd.name for nd in plan.stages[1].nodes]

    assert head_nodes == ["upstream"]
    assert batch_nodes == ["batch_replay_filter", "batch"]

    assert plan.stages[1].runner_hint == "inline"


class _OrderedOp(BaseOp):
    def __init__(self) -> None:
        super().__init__()

    def traits(self) -> OpTraits:
        return OpTraits(indexable=True, preserves_cursor_order=True, parallelism=1)

    def accumulator(self, *, deterministic: bool) -> Accumulator[int]:
        return PassthroughAccumulator[int]()

    def process_one(self, elem: int) -> list[int]:
        return [elem]

    def process_many(self, elems: list[int]) -> list[int]:
        return [out for e in elems for out in self.process_one(e)]


class _ReorderingOp(_OrderedOp):
    def traits(self) -> OpTraits:
        return OpTraits(indexable=True, preserves_cursor_order=False, parallelism=1)


def test_planner_marks_plan_cursor_order_when_all_ops_preserve() -> None:
    g = Graph()
    a = g.add("a", _OrderedOp())
    g.add("b", _OrderedOp(), a)
    plan = Planner().make_plan(g)
    assert plan.preserves_cursor_order is True


def test_planner_marks_plan_non_cursor_order_when_any_op_reorders() -> None:
    g = Graph()
    a = g.add("a", _OrderedOp())
    g.add("b", _ReorderingOp(), a)
    plan = Planner().make_plan(g)
    assert plan.preserves_cursor_order is False


class _RecordsOp(_OrderedOp):
    def __init__(self, preserves_records: bool | None) -> None:
        super().__init__()
        self._preserves_records = preserves_records

    def traits(self) -> OpTraits:
        return OpTraits(
            preserves_cursor_order=True, preserves_records=self._preserves_records
        )


@pytest.mark.parametrize(
    "declared,preserves,changed,undeclared",
    [
        ((True, True), True, (), ()),
        ((True, None), None, (), ("b",)),
        ((None, False), False, ("b",), ("a",)),
    ],
)
def test_planner_combines_preserves_records(
    declared: tuple[bool | None, bool | None],
    preserves: bool | None,
    changed: tuple[str, ...],
    undeclared: tuple[str, ...],
) -> None:
    g = Graph()
    a = g.add("a", _RecordsOp(declared[0]))
    g.add("b", _RecordsOp(declared[1]), a)
    plan = Planner().make_plan(g)
    assert plan.preserves_records is preserves
    assert plan.records_changed_by == changed
    assert plan.records_undeclared_by == undeclared


def test_optraits_requires_preserves_cursor_order() -> None:
    """OpTraits enforces the trait declaration at construction time."""
    with pytest.raises(TypeError):
        OpTraits()  # type: ignore[call-arg]


def test_planner_rejects_map_transform_after_batch() -> None:
    """map_transform() after batch() must raise ValueError."""
    g = Graph()
    upstream = g.add("upstream", DelayById(max_delay_ms=0.0))
    batch = g.add("batch", Batch(microbatch_size=4), upstream)
    g.add("map_transform", MapTransform(lambda p: p), batch)

    with pytest.raises(ValueError, match="map_transform.*after batch"):
        Planner().make_plan(g)


def test_planner_rejects_map_batch_before_batch() -> None:
    """map_batch() without a preceding batch() must raise ValueError."""
    g = Graph()
    upstream = g.add("upstream", DelayById(max_delay_ms=0.0))
    g.add("map_batch", MapBatchTransform(lambda b: b), upstream)

    with pytest.raises(ValueError, match="map_batch.*preceding batch"):
        Planner().make_plan(g)


def test_planner_accepts_map_transform_before_batch() -> None:
    """map_transform() before batch() is valid."""
    g = Graph()
    upstream = g.add("upstream", DelayById(max_delay_ms=0.0))
    mt = g.add("map_transform", MapTransform(lambda p: p), upstream)
    g.add("batch", Batch(microbatch_size=4), mt)

    plan = Planner().make_plan(g)
    assert plan is not None


def test_planner_accepts_map_batch_after_batch() -> None:
    """map_batch() after batch() is valid."""
    g = Graph()
    upstream = g.add("upstream", DelayById(max_delay_ms=0.0))
    batch = g.add("batch", Batch(microbatch_size=4), upstream)
    g.add("map_batch", MapBatchTransform(lambda b: b), batch)

    plan = Planner().make_plan(g)
    assert plan is not None


def _ops(explain_line: str) -> str:
    return explain_line.split(" ops=", 1)[1]


def test_planner_explains_each_split_before_its_branch_ops_and_merge_after() -> None:
    graph = Graph()
    upstream = graph.add("u", DelayById())
    split, merge = branch_point(
        graph, upstream, {"text": DelayById(), "chat": DelayById()}
    )
    graph.add("j", DelayById(), merge)

    plan = Planner().make_plan(graph)

    (stage,) = plan.stages
    assert _ops(plan.explain) == str(
        [
            "u@p8",
            "split0(text, chat)",
            "[split0.text] text@p8",
            "[split0.chat] chat@p8",
            "merge0",
            "j@p8",
            "j_replay_filter@p1",
        ]
    )
    assert stage.splits == [split] and stage.merges == [merge]
    # U runs in this stage too, so its workers route the split here.
    assert stage.routes == [split]


def test_planner_keeps_an_all_passthrough_branch_point_with_its_input() -> None:
    graph = Graph()
    upstream = graph.add("u", DelayById())
    split, merge = branch_point(graph, upstream, {"a": None, "b": None})

    plan = Planner().make_plan(graph)

    (stage,) = plan.stages
    assert _ops(plan.explain) == str(
        ["u@p8", "split0(a, b)", "merge0", "merge0_replay_filter@p1"]
    )
    assert stage.splits == [split] and stage.merges == [merge]
    assert stage.routes == [split]
    # The pipeline ends at the merge, so the tail replay filter reads it.
    replay_filter = stage.nodes[-1]
    assert replay_filter.inputs == [merge]


def test_planner_places_split_and_merge_with_their_branch_ops() -> None:
    graph = Graph()
    # U asks for a placement of its own, so it keeps its stage.
    upstream = graph.add("u", DelayById(), placement="local")
    split, merge = branch_point(
        graph,
        upstream,
        {"text": None, "chat": DelayById()},
        placements={"chat": "remote"},
    )

    plan = Planner().make_plan(graph)

    upstream_stage, branch_stage = plan.stages
    assert [node.name for node in upstream_stage.nodes] == ["u"]
    assert upstream_stage.splits == [] and upstream_stage.merges == []
    # U's workers route the split, so U's stage lists it in routes.
    assert upstream_stage.routes == [split]
    assert branch_stage.splits == [split] and branch_stage.merges == [merge]
    assert branch_stage.routes == []
    assert _ops(plan.explain.splitlines()[1]).startswith(
        "['split0(text, chat)', '[split0.chat] chat@p8', 'merge0'"
    )


@pytest.mark.parametrize("remote_first", [True, False])
def test_planner_gives_branch_ops_one_placement_whatever_their_order(
    remote_first: bool,
) -> None:
    graph = Graph()
    upstream = graph.add("u", DelayById(), placement="local")
    names = ["remote", "auto"] if remote_first else ["auto", "remote"]
    split, _ = branch_point(
        graph,
        upstream,
        {name: DelayById() for name in names},
        placements={"remote": "remote"},
    )

    plan = Planner().make_plan(graph)

    upstream_stage, branch_stage = plan.stages
    assert [node.name for node in upstream_stage.nodes] == ["u"]
    # The "auto" branch op joins the remote one instead of staying with u.
    assert [node.name for node in branch_stage.nodes][:2] == names
    assert branch_stage.placement == "remote"
    assert branch_stage.splits == [split]


def test_planner_runs_an_auto_u_in_its_branch_ops_stage() -> None:
    graph = Graph()
    before = graph.add("before", DelayById(), placement="local")
    upstream = graph.add("u", DelayById(), before)
    split, merge = branch_point(
        graph,
        upstream,
        {"text": None, "chat": DelayById()},
        placements={"chat": "remote"},
    )
    graph.add("j", DelayById(), merge)

    plan = Planner().make_plan(graph)

    before_stage, branch_stage = plan.stages
    assert [node.name for node in before_stage.nodes] == ["before"]
    assert before_stage.placement == "local"
    assert before_stage.routes == []
    # U takes the branch ops' placement, so it leaves the "local" stage for
    # theirs and routes the split there.
    assert [node.name for node in branch_stage.nodes][:2] == ["u", "chat"]
    assert branch_stage.placement == "remote"
    assert branch_stage.splits == [split] and branch_stage.merges == [merge]
    assert branch_stage.routes == [split]


def test_planner_keeps_an_auto_u_where_it_is_when_no_branch_op_asks() -> None:
    graph = Graph()
    before = graph.add("before", DelayById(), placement="local")
    upstream = graph.add("u", DelayById(), before)
    split, _ = branch_point(graph, upstream, {"text": None, "chat": DelayById()})

    plan = Planner().make_plan(graph)

    (stage,) = plan.stages
    assert [node.name for node in stage.nodes][:3] == ["before", "u", "chat"]
    assert stage.placement == "local"
    assert stage.routes == [split]


def test_planner_rejects_branches_that_ask_for_different_placements() -> None:
    graph = Graph()
    branch_point(
        graph,
        graph.add("u", DelayById()),
        {"text": DelayById(), "chat": DelayById()},
        placements={"text": "local", "chat": "remote"},
    )

    with pytest.raises(
        ValueError,
        match=r"the branches of split0 \(after 'u'\) ask for different placements: "
        r"\[split0.text\] text='local', \[split0.chat\] chat='remote'",
    ):
        Planner().make_plan(graph)


def test_planner_rejects_branch_ops_that_are_not_stateless() -> None:
    graph = Graph()
    branch_point(graph, graph.add("u", DelayById()), {"a": _ReorderingOp()})

    with pytest.raises(
        ValueError,
        match=r"op 'a' in branch 'a' of split0 cannot run in a branch: it does not "
        r"preserve cursor order .*add this op after the branch\(\) call",
    ):
        Planner().make_plan(graph)


@pytest.mark.parametrize("with_map_batch", [False, True])
def test_planner_rejects_a_branch_after_batch(with_map_batch: bool) -> None:
    graph = Graph()
    upstream: Node[Any] = graph.add(
        "batch", Batch(microbatch_size=2), graph.add("u", DelayById())
    )
    if with_map_batch:
        upstream = graph.add("map_batch", MapBatchTransform(lambda b: b), upstream)
    branch_point(graph, upstream, {"a": None})

    with pytest.raises(ValueError, match=r"branch\(\) cannot come after batch\(\)"):
        Planner().make_plan(graph)


def test_planner_replay_filter_before_batch_reads_the_merge() -> None:
    graph = Graph()
    _, merge = branch_point(
        graph, graph.add("u", DelayById()), {"a": DelayById(), "b": None}
    )
    graph.add("batch", Batch(microbatch_size=2), merge)

    plan = Planner().make_plan(graph)

    replay_filter, batch = plan.stages[-1].nodes
    assert (replay_filter.name, batch.name) == ("batch_replay_filter", "batch")
    assert replay_filter.inputs == [merge]


def test_planner_ops_after_a_copied_batch_read_the_copy() -> None:
    graph = Graph()
    graph_batch = graph.add(
        "batch", Batch(microbatch_size=2), graph.add("u", DelayById())
    )
    graph_map_batch = graph.add(
        "map_batch", MapBatchTransform(lambda b: b), graph_batch
    )

    plan = Planner().make_plan(graph)

    batch, map_batch = [node for stage in plan.stages for node in stage.nodes][-2:]
    # The planner copies Batch to put its replay filter in front, and the op
    # after it reads that copy, so every edge in the plan stays in the plan.
    assert batch is not graph_batch and batch.inputs[0].name == "batch_replay_filter"
    assert map_batch.inputs == [batch]
    # The graph keeps its own edges.
    assert graph_map_batch.inputs == [graph_batch]


def _split_without_merge(graph: Graph) -> None:
    split = graph.add_split("split0", graph.add("u", DelayById()), router("a"))
    graph.add("a", DelayById(), split)


def _merge_with_other_branches(graph: Graph) -> None:
    split = graph.add_split("split0", graph.add("u", DelayById()), router("a", "b"))
    graph.add_merge("merge0", split, {"a": graph.add("a", DelayById(), split)})


def _merge_of_a_split_outside_the_graph(graph: Graph) -> None:
    split = Split(name="split0", input=graph.add("u", DelayById()), router=router("a"))
    graph.add_merge("merge0", split, {"a": split})


def _split_of_an_op_outside_the_graph(graph: Graph) -> None:
    graph.add("u", DelayById())
    branch_point(graph, Node(name="outside", op=DelayById()), {"a": None})


def _stray_split_reader(graph: Graph) -> None:
    split, _ = branch_point(graph, graph.add("u", DelayById()), {"a": DelayById()})
    graph.add("stray", DelayById(), split)


def _merge_feeding_two_ops(graph: Graph) -> None:
    _, merge = branch_point(graph, graph.add("u", DelayById()), {"a": DelayById()})
    graph.add("j", DelayById(), merge)
    graph.add("k", DelayById(), merge)


def _branch_op_read_past_the_merge(graph: Graph) -> None:
    _, merge = branch_point(graph, graph.add("u", DelayById()), {"a": DelayById()})
    graph.add("j", DelayById(), merge)
    graph.add("stray", DelayById(), merge.branches["a"])


def _op_reading_merge_and_more(graph: Graph) -> None:
    upstream = graph.add("u", DelayById())
    _, merge = branch_point(graph, upstream, {"a": DelayById()})
    graph.add("j", DelayById(), merge, upstream)


def _branch_not_from_its_split(graph: Graph) -> None:
    upstream = graph.add("u", DelayById())
    split = graph.add_split("split0", upstream, router("a"))
    graph.add("a", DelayById(), split)
    graph.add_merge("merge0", split, {"a": upstream})


def _passthrough_from_another_split(graph: Graph) -> None:
    first, merge = branch_point(graph, graph.add("u", DelayById()), {"a": DelayById()})
    second = graph.add_split("split1", graph.add("j", DelayById(), merge), router("b"))
    graph.add_merge("merge1", second, {"b": first})


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (_split_without_merge, "has 0 merges"),
        (_merge_with_other_branches, r"rejoins branches \['a'\]"),
        (
            _merge_of_a_split_outside_the_graph,
            "rejoins split 'split0', which is not in the graph",
        ),
        (
            _split_of_an_op_outside_the_graph,
            "split 'split0' reads 'outside', which is not in the graph",
        ),
        (_stray_split_reader, "must feed the first op of each of its branches"),
        (_merge_feeding_two_ops, "merge 'merge0' feeds more than one op"),
        (_branch_op_read_past_the_merge, "reads branch op 'a' directly"),
        (_op_reading_merge_and_more, "reads 'merge0' and other inputs"),
        (_branch_not_from_its_split, "does not lead back to split 'split0'"),
        (
            _passthrough_from_another_split,
            "reads split 'split0', not its own split 'split1'",
        ),
    ],
)
def test_planner_checks_split_and_merge_pairing(
    build: Callable[[Graph], None], match: str
) -> None:
    graph = Graph()
    build(graph)

    with pytest.raises(ValueError, match=match):
        Planner().make_plan(graph)


def test_planner_rejects_branch_ops_that_land_in_different_stages() -> None:
    # Pipeline.branch() adds a split's branch ops next to each other; a graph
    # that puts a remote op between them breaks the stage there.
    graph = Graph()
    upstream = graph.add("u", DelayById())
    split = graph.add_split("split0", upstream, router("a", "b"))
    first = graph.add("a", DelayById(), split)
    graph.add("x", DelayById(), upstream, placement="remote")
    second = graph.add("b", DelayById(), split)
    graph.add(
        "j", DelayById(), graph.add_merge("merge0", split, {"a": first, "b": second})
    )

    with pytest.raises(
        ValueError,
        match=r"branch ops of split0 landed in different stages "
        r"\(\[split0.a\] a in 'u\+', \[split0.b\] b in 'x\+'\)",
    ):
        Planner().make_plan(graph)


def _same(payload: Any) -> Any:
    return payload


class _PassthroughOp(BaseOp):
    """A record-local op whose accumulator passes each push on as one batch."""

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=True)

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[Any]:
        return PassthroughAccumulator[Any]()

    def process_many(self, elems: list[Any]) -> list[Any]:
        return list(elems)


def _fetch_branches(
    fetch: FetchOp, branches: dict[str, BaseOp | None]
) -> tuple[Graph, Stage]:
    """Plan fetch, then a branch point with ``branches``, then one op."""
    graph = Graph()
    _, merge = branch_point(graph, graph.add("fetch", fetch), branches)
    graph.add("j", DelayById(), merge)
    (stage,) = Planner().make_plan(graph).stages
    return graph, stage


def _batch_sizes(stage: Stage) -> dict[str, int]:
    return {stage.nodes[i].name: size for i, size in stage.batch_sizes.items()}


def test_planner_sizes_fetch_batches_for_its_branch_ops() -> None:
    # Two branch ops of 64: fetch batches 128, so each gets about 64 from each
    # fetch batch, and each runs its slice whole.
    graph, stage = _fetch_branches(
        FetchOp(), {"text": MapTransform(_same), "chat": MapTransform(_same)}
    )

    assert _batch_sizes(stage) == {"fetch": 128, "text": 128, "chat": 128}
    assert _ops(Planner().make_plan(graph).explain).startswith(
        str(
            [
                "fetch@p4 max_batch=128",
                "split0(text, chat)",
                "[split0.text] text@p4 max_batch=128",
                "[split0.chat] chat@p4 max_batch=128",
            ]
        )[:-1]
    )


def test_planner_grows_a_branch_op_batch_to_at_most_twice_its_own() -> None:
    _, stage = _fetch_branches(
        FetchOp(),
        {
            "text": MapTransform(_same, max_batch=64),
            "chat": MapTransform(_same, max_batch=16),
        },
    )

    # Fetch batches 80; chat runs up to 32 records, text up to fetch's 80.
    assert _batch_sizes(stage) == {"fetch": 80, "text": 80, "chat": 32}


def test_planner_counts_no_batch_for_a_passthrough_branch() -> None:
    _, stage = _fetch_branches(
        FetchOp(), {"text": MapTransform(_same, max_batch=96), "chat": None}
    )

    # A slice holds at most one fetch batch of 96, so text keeps its own size.
    assert _batch_sizes(stage) == {"fetch": 96}


@pytest.mark.parametrize(
    "fetch",
    [
        # The user set fetch's max_batch, even to the default.
        FetchOp(max_batch=64),
        # Fetch already batches as much as the branch ops together.
        FetchOp(max_batch=256),
    ],
)
def test_planner_keeps_a_fetch_batch_size_the_user_set(fetch: FetchOp) -> None:
    _, stage = _fetch_branches(
        fetch, {"text": MapTransform(_same), "chat": MapTransform(_same)}
    )

    assert stage.batch_sizes == {}


@pytest.mark.parametrize(
    "branches",
    [
        # Together they batch no more than fetch's 64.
        {
            "text": MapTransform(_same, max_batch=32),
            "chat": MapTransform(_same, max_batch=32),
        },
        # A branch op that batches with another accumulator.
        {"text": MapTransform(_same), "chat": _PassthroughOp()},
        {"text": None, "chat": None},
    ],
    ids=["small", "passthrough-accumulator", "all-passthrough"],
)
def test_planner_keeps_fetch_batches_when_branch_ops_ask_no_more(
    branches: dict[str, BaseOp | None],
) -> None:
    _, stage = _fetch_branches(FetchOp(), branches)

    assert stage.batch_sizes == {}


def test_planner_sizes_no_batches_after_an_op_other_than_fetch() -> None:
    graph = Graph()
    _, merge = branch_point(
        graph,
        graph.add("u", MapTransform(_same)),
        {"text": MapTransform(_same), "chat": MapTransform(_same)},
    )
    graph.add("j", DelayById(), merge)

    (stage,) = Planner().make_plan(graph).stages

    assert stage.batch_sizes == {}


def test_planner_sizes_fetch_in_its_own_stage_and_branch_ops_in_theirs() -> None:
    graph = Graph()
    _, merge = branch_point(
        graph,
        graph.add("fetch", FetchOp(), placement="local"),
        {"text": MapTransform(_same), "chat": MapTransform(_same)},
        placements={"text": "remote"},
    )
    graph.add("j", DelayById(), merge)

    fetch_stage, branch_stage = Planner().make_plan(graph).stages

    assert _batch_sizes(fetch_stage) == {"fetch": 128}
    assert _batch_sizes(branch_stage) == {"text": 128, "chat": 128}


def test_planner_batch_sizes_leave_the_plan_id_as_it_was() -> None:
    def plan(fetch: FetchOp) -> Plan:
        graph = Graph()
        _, merge = branch_point(
            graph,
            graph.add("fetch", fetch),
            {"text": MapTransform(_same), "chat": MapTransform(_same)},
        )
        graph.add("j", DelayById(), merge)
        return Planner().make_plan(graph)

    sized, kept = plan(FetchOp()), plan(FetchOp(max_batch=64))

    # Checkpoints carry the plan id, so a run with the sized batches restores
    # one saved without them, and the other way round.
    assert sized.stages[0].batch_sizes and not kept.stages[0].batch_sizes
    assert sized.plan_id == kept.plan_id
