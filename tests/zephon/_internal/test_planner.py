from typing import Any, Callable

import pytest

from tests.helpers.branching import branch_point, router
from tests.helpers.holding import Combine, Hold
from zephon._internal.graph import Graph, Node, Split
from zephon._internal.ops.batch import Batch
from zephon._internal.ops.delay import DelayById
from zephon._internal.ops.ensure_mixture import EnsureMixture
from zephon._internal.ops.map_transform import MapBatchTransform, MapTransform
from zephon._internal.ops.materialize import Materialize
from zephon._internal.ops.pack_sequences import PackSequences
from zephon._internal.ops.replay_filter import ReplayFilter
from zephon._internal.ops.shuffle_buffer import ShuffleBuffer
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


class _SerialCombine(Combine):
    """Opts in to holding records but keeps serial state across calls."""

    def traits(self) -> OpTraits:
        return OpTraits(
            preserves_cursor_order=False,
            preserves_records=False,
            indexable=False,
            requires_serial_state=True,
        )


@pytest.mark.parametrize(
    "holding",
    [
        PackSequences(10, num_bins=1),
        Combine(2),
        Combine(2, keeps_order=True),
        Hold(2),
        Hold(2, holds="at_plan"),
    ],
    ids=[
        "pack-sequences",
        "opted-in",
        "opted-in-claims-order",
        "opted-in-indexable",
        "holds-at-plan-time",
    ],
)
def test_planner_lets_a_branch_end_in_an_op_that_holds_records(
    holding: BaseOp,
) -> None:
    graph = Graph()
    branch_point(
        graph,
        graph.add("u", DelayById()),
        {"a": [DelayById(), holding], "b": None, "c": DelayById()},
    )

    plan = Planner().make_plan(graph)

    # The merge puts a held record where the input that released it was,
    # after inputs that came later, so the plan cannot keep cursor order or
    # read a record by its position, whatever the op claims.
    assert plan.preserves_cursor_order is False
    assert plan.indexable is False
    # The runner runs branch a's last op in holding mode, as the plan does.
    assert [stage.holding for stage in plan.stages] == [{"merge0": ("a",)}]


@pytest.mark.parametrize(
    "op",
    [DelayById(), Hold(2, holds="at_run")],
    ids=["record-local", "holds-at-run-time"],
)
def test_planner_keeps_cursor_order_when_no_branch_holds_records(op: BaseOp) -> None:
    graph = Graph()
    branch_point(graph, graph.add("u", DelayById()), {"a": op, "b": None})

    plan = Planner().make_plan(graph)

    # The plan goes by the accumulator it builds with an empty ctx; a runner
    # refuses an op whose run-time accumulator answers otherwise.
    assert plan.preserves_cursor_order is True
    assert plan.indexable is True
    assert [stage.holding for stage in plan.stages] == [{}]


@pytest.mark.parametrize(
    "after",
    [[DelayById()], [DelayById(), MapTransform(lambda p: p)]],
    ids=["one-op", "two-ops"],
)
def test_planner_lets_record_local_ops_follow_an_op_that_holds_records(
    after: list[BaseOp],
) -> None:
    graph = Graph()
    branch_point(
        graph,
        graph.add("u", DelayById()),
        {"a": [DelayById(), PackSequences(10, num_bins=1), *after], "b": None},
    )

    plan = Planner().make_plan(graph)

    # The merge still puts what the ops after the packer make of a pack where
    # the input that released the pack was.
    assert plan.preserves_cursor_order is False
    assert plan.indexable is False
    assert [stage.holding for stage in plan.stages] == [{"merge0": ("a",)}]


@pytest.mark.parametrize(
    "second",
    [PackSequences(10, num_bins=1), Combine(2)],
    ids=["pack-sequences", "opted-in"],
)
def test_planner_rejects_a_second_op_that_holds_records_in_a_branch(
    second: BaseOp,
) -> None:
    graph = Graph()
    branch_point(
        graph,
        graph.add("u", DelayById()),
        {"a": [PackSequences(10, num_bins=1), DelayById(), second], "b": None},
    )

    with pytest.raises(
        ValueError,
        match=r"op 'a_2' in branch 'a' of split0 cannot run in a branch: it holds "
        r"records across groups, and 'a_0' before it in the branch already does; "
        r"a branch may hold one such op\. Branches take stateless, record-local "
        r"ops, and at most one op that holds records per lane \(a packer: "
        r"pack_sequences\(\) or pack_flat\(\) without a shuffle\), with "
        r"record-local ops before or after it; add this op after the branch\(\) "
        r"call",
    ):
        Planner().make_plan(graph)


class _Traits(DelayById):
    """A record-local op, but for the traits it is given."""

    def __init__(self, **traits: Any) -> None:
        super().__init__()
        self._traits = OpTraits(**{"preserves_cursor_order": True, **traits})

    def traits(self) -> OpTraits:
        return self._traits


@pytest.mark.parametrize(
    ("after", "reason"),
    [
        (ShuffleBuffer(buffer_size=4), "it does not preserve cursor order"),
        (Batch(microbatch_size=4), "its accumulator BatchAccumulator may hold"),
        (
            _Traits(requires_serial_state=True),
            r"it keeps serial state across calls \(requires_serial_state=True\)",
        ),
        (
            _Traits(batch_shape_sensitive=True),
            r"its output depends on batch shape \(batch_shape_sensitive=True\)",
        ),
    ],
    ids=["shuffle-buffer", "batch", "serial-state", "batch-shape"],
)
def test_planner_rejects_an_op_after_the_holding_op_that_is_not_record_local(
    after: BaseOp, reason: str
) -> None:
    graph = Graph()
    branch_point(
        graph,
        graph.add("u", DelayById()),
        {"a": [PackSequences(10, num_bins=1), after], "b": None},
    )

    with pytest.raises(
        ValueError,
        match=rf"op 'a_1' in branch 'a' of split0 cannot run in a branch: {reason}",
    ):
        Planner().make_plan(graph)


@pytest.mark.parametrize(
    ("last", "reason"),
    [
        (
            PackSequences(10, num_bins=1, shuffle_strategy="random"),
            "PackSequences with shuffle_strategy='random' reorders each batch",
        ),
        (
            PackSequences(10, num_bins=1, shuffle_strategy="length"),
            "PackSequences with shuffle_strategy='length' reorders each batch",
        ),
        (ShuffleBuffer(buffer_size=4), "it does not preserve cursor order"),
        (EnsureMixture(weight_by="samples"), "it does not preserve cursor order"),
        (Batch(microbatch_size=4), "its accumulator BatchAccumulator may hold"),
        (_SerialCombine(2), r"it keeps serial state across calls"),
    ],
    ids=[
        "random-shuffle",
        "length-shuffle",
        "shuffle-buffer",
        "ensure-mixture",
        "batch",
        "serial-state",
    ],
)
def test_planner_rejects_a_last_op_that_cannot_hold_records_in_a_branch(
    last: BaseOp, reason: str
) -> None:
    graph = Graph()
    branch_point(
        graph, graph.add("u", DelayById()), {"a": [DelayById(), last], "b": None}
    )

    with pytest.raises(
        ValueError,
        match=rf"op 'a_1' in branch 'a' of split0 cannot run in a branch: {reason}",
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
