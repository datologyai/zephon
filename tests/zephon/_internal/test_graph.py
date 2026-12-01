from typing import Any

import pytest

from zephon._internal.branching import Router
from zephon._internal.graph import Graph, Merge, Node, Plan, Split, Stage
from zephon._internal.ops.delay import DelayById
from zephon._internal.planner import Planner
from zephon.ops.base import BaseOp


def test_graph_add_defaults_and_ordering() -> None:
    g = Graph()
    n0 = g.add("a", DelayById())
    n1 = g.add("b", DelayById(), placement="local", parallelism=3, *g.nodes)

    # Graph preserves insertion order
    assert [n.name for n in g.nodes] == ["a", "b"]

    # Defaults: placement auto, parallelism from op.traits() (DelayById.parallelism=8)
    assert n0.placement == "auto"
    assert n0.parallelism == 8

    # Overrides respected
    assert n1.placement == "local"
    assert n1.parallelism == 3


def _make_plan(
    *,
    second_delay_ms: float = 2.0,
    second_placement: str = "auto",
) -> tuple[str, str]:
    graph = Graph()
    first = graph.add("first", DelayById(max_delay_ms=1.0))
    graph.add(
        "second",
        DelayById(max_delay_ms=second_delay_ms),
        first,
        placement=second_placement,
    )
    plan = Planner().make_plan(graph)
    return plan.fingerprint(), plan.plan_id


def test_plan_identifier_is_stable() -> None:
    fp_a, id_a = _make_plan()
    fp_b, id_b = _make_plan()

    assert fp_a == fp_b
    assert id_a == id_b
    assert id_a == fp_a[:16]


def test_plan_identifier_changes_for_different_plans() -> None:
    baseline_fp, baseline_id = _make_plan()
    different_op_fp, different_op_id = _make_plan(second_delay_ms=5.0)
    different_stage_fp, different_stage_id = _make_plan(second_placement="remote")

    assert baseline_fp != different_op_fp
    assert baseline_fp != different_stage_fp
    assert len({baseline_id, different_op_id, different_stage_id}) == 3


def _single_op_fingerprint(op: BaseOp) -> str:
    graph = Graph()
    graph.add("op", op)
    return Planner().make_plan(graph).fingerprint()


def test_plan_identifier_ignores_zephon_module_moves() -> None:
    moved_delay_type = type(
        "DelayById",
        (DelayById,),
        {"__module__": "zephon._internal.moved"},
    )

    assert DelayById.plan_identity() == "zephon.builtin.DelayById"
    assert _single_op_fingerprint(moved_delay_type()) == _single_op_fingerprint(
        DelayById()
    )


def test_plan_identifier_distinguishes_custom_modules() -> None:
    first_type = type("CustomDelay", (DelayById,), {"__module__": "first"})
    second_type = type("CustomDelay", (DelayById,), {"__module__": "second"})

    assert _single_op_fingerprint(first_type()) != _single_op_fingerprint(second_type())


def _by_field(payload: Any) -> str:
    return payload["kind"]


_ROUTER = Router(by=_by_field, branches=("a",))


def test_graph_records_splits_and_merges_apart_from_ops() -> None:
    graph = Graph()
    upstream = graph.add("u", DelayById())
    router = Router(by=_by_field, branches=("a", "b"))
    split = graph.add_split("u_split", upstream, router)
    op = graph.add("a", DelayById(), split)
    tails: dict[str, Node[Any] | Split] = {"a": op, "b": split}
    merge = graph.add_merge("u_merge", split, tails)
    after = graph.add("j", DelayById(), merge)

    assert [node.name for node in graph.nodes] == ["u", "a", "j"]
    assert graph.splits == [split] and graph.merges == [merge]
    assert (split.name, split.input, split.router) == ("u_split", upstream, router)
    assert op.inputs == [split] and after.inputs == [merge]
    # A passthrough branch maps to the split itself.
    assert merge.split is split and merge.branches == {"a": op, "b": split}
    # The merge keeps its own copy of the mapping it was given.
    tails.clear()
    assert merge.branches == {"a": op, "b": split}


def test_stages_start_without_branch_points() -> None:
    first = Stage(name="s", nodes=[], placement="auto", break_reason="start")
    second = Stage(name="t", nodes=[], placement="auto", break_reason="end")

    assert first.splits == first.merges == first.routes == []
    first.routes.append(Split(name="x", input=Node("u", DelayById()), router=_ROUTER))
    assert second.routes == []


def _branched(graph: Graph) -> tuple[Node[Any], Split, Node[Any], Merge]:
    upstream = graph.add("u", DelayById())
    split = graph.add_split("u_split", upstream, _ROUTER)
    op = graph.add("a", DelayById(), split)
    merge = graph.add_merge("u_merge", split, {"a": op})
    return upstream, split, op, merge


def _plan(branched: bool) -> Plan:
    graph = Graph()
    if branched:
        _, _, _, merge = _branched(graph)
        graph.add("j", DelayById(), merge)
    else:
        upstream = graph.add("u", DelayById())
        graph.add("j", DelayById(), graph.add("a", DelayById(), upstream))
    return Planner().make_plan(graph)


def test_chain_signature_keeps_its_shape() -> None:
    stages = _plan(branched=False)._signature()[0]

    # (name, placement, break reason, runner hint, nodes) per stage and
    # (name, placement, parallelism, op identity) per node, as before branches.
    assert {len(stage) for stage in stages} == {5}
    assert {len(node) for stage in stages for node in stage[4]} == {4}


def test_branched_signature_adds_edges_splits_and_merges() -> None:
    plan = _plan(branched=True)
    (stage,) = plan._signature()[0]

    nodes = {node[0]: node for node in stage[4]}
    names = [node[0] for node in stage[4]]
    assert nodes["u"][4] == ()
    assert nodes["a"][4] == (("split", 0),)
    assert nodes["j"][4] == (("merge", 0),)
    assert stage[5] == (("u_split", ("node", names.index("u")), _ROUTER.identity()),)
    assert stage[6] == (
        ("u_merge", ("split", 0), (("a", ("node", names.index("a"))),)),
    )
    # Same ops in the same order; only the split, merge and edges differ.
    assert plan.plan_id != _plan(branched=False).plan_id


def test_branched_signature_records_a_passthrough_as_the_split() -> None:
    graph = Graph()
    upstream = graph.add("u", DelayById())
    split = graph.add_split(
        "u_split", upstream, Router(by=_by_field, branches=("a", "b"))
    )
    op = graph.add("a", DelayById(), split)
    graph.add(
        "j", DelayById(), graph.add_merge("u_merge", split, {"a": op, "b": split})
    )

    (stage,) = Planner().make_plan(graph)._signature()[0]

    names = [node[0] for node in stage[4]]
    assert stage[6] == (
        (
            "u_merge",
            ("split", 0),
            (("a", ("node", names.index("a"))), ("b", ("split", 0))),
        ),
    )


def test_branched_signature_rejects_edges_that_leave_the_plan() -> None:
    upstream, split, op, merge = _branched(Graph())
    outside = Node(name="outside", op=DelayById())
    op.inputs = [outside]
    plan = Plan(
        stages=[
            Stage(
                name="s",
                nodes=[upstream, op],
                placement="auto",
                break_reason="start",
                splits=[split],
                merges=[merge],
            )
        ],
        explain="",
        indexable=True,
        preserves_cursor_order=True,
    )

    with pytest.raises(RuntimeError, match="'outside' is read by the plan"):
        plan.plan_id
