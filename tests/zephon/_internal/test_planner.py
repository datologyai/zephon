import pytest

from zephon._internal.graph import Graph
from zephon._internal.ops.batch import Batch
from zephon._internal.ops.delay import DelayById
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
