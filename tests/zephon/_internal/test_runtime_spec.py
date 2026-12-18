# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Tests for RuntimeSpec dataclasses and resolve_runtime_spec."""

from typing import Any

import pytest

from tests.helpers.branching import branch_point, router
from zephon._internal.graph import Graph, Plan
from zephon._internal.ops.delay import DelayById
from zephon._internal.planner import Planner
from zephon._internal.runtime_spec import (
    StageRuntimeSpec,
    apportion,
    resolve_runtime_spec,
    stage_parallelism,
)
from zephon._internal.utils.shm_coalesce import PayloadMemoryPolicy
from zephon.options import RuntimeOptions


def _mk_plan(pars=(2, 5, 1)):
    """Build a multi-stage plan by using placement changes to force stage breaks."""
    g = Graph()
    g.add("op0", DelayById(max_delay_ms=0.0), parallelism=pars[0])
    g.add(
        "op1",
        DelayById(max_delay_ms=0.0),
        *g.nodes,
        placement="local",
        parallelism=pars[1],
    )
    g.add(
        "op2",
        DelayById(max_delay_ms=0.0),
        *g.nodes,
        placement="local2",
        parallelism=pars[2],
    )
    return Planner().make_plan(g)


def _mk_simple_plan():
    """Single-stage plan with one op."""
    g = Graph()
    g.add("delay", DelayById(max_delay_ms=0.0), parallelism=3)
    return Planner().make_plan(g)


# ---------------------------------------------------------------------------
# RuntimeSpec dataclass tests
# ---------------------------------------------------------------------------


def test_runtime_spec_is_frozen():
    spec = resolve_runtime_spec(_mk_simple_plan(), RuntimeOptions())
    with pytest.raises(AttributeError):
        spec.deterministic = True  # type: ignore[misc]


def test_stage_runtime_spec_is_frozen():
    spec = resolve_runtime_spec(_mk_simple_plan(), RuntimeOptions())
    with pytest.raises(AttributeError):
        spec.stages[0].worker_cap = 999  # type: ignore[misc]


# ---------------------------------------------------------------------------
# resolve_runtime_spec — allocation modes
# ---------------------------------------------------------------------------


def test_fit_to_ops_allocation():
    plan = _mk_plan((2, 5, 1))
    spec = resolve_runtime_spec(plan, RuntimeOptions())
    assert spec.worker_allocation == "fit_to_ops"
    caps = [s.worker_cap for s in spec.stages]
    assert caps == [2, 5, 1]


def test_per_stage_fixed_allocation():
    plan = _mk_plan((2, 5, 1))
    opts = RuntimeOptions(worker_allocation="per_stage_fixed", max_workers=7)
    spec = resolve_runtime_spec(plan, opts)
    assert spec.worker_allocation == "per_stage_fixed"
    caps = [s.worker_cap for s in spec.stages]
    assert caps == [7, 7, 7]


def test_global_allocation():
    plan = _mk_plan((2, 5, 1))
    opts = RuntimeOptions(worker_allocation="global", max_workers=16)
    spec = resolve_runtime_spec(plan, opts)
    caps = [s.worker_cap for s in spec.stages]
    assert caps == [4, 10, 2]


def test_global_bumps_when_less_than_stages():
    plan = _mk_plan((2, 5, 1))
    with pytest.warns(RuntimeWarning):
        spec = resolve_runtime_spec(
            plan,
            RuntimeOptions(worker_allocation="global", max_workers=2),
        )
    caps = [s.worker_cap for s in spec.stages]
    assert caps == [1, 1, 1]


def test_autotune_raises():
    plan = _mk_simple_plan()
    with pytest.raises(NotImplementedError):
        resolve_runtime_spec(
            plan, RuntimeOptions(worker_allocation="autotune", max_workers=8)
        )


# ---------------------------------------------------------------------------
# Runner type selection
# ---------------------------------------------------------------------------


def test_default_runner_is_threads():
    plan = _mk_simple_plan()
    spec = resolve_runtime_spec(plan, RuntimeOptions())
    assert spec.stages[0].runner_type == "threads"
    assert not spec.uses_process_runner


def test_runner_override():
    plan = _mk_simple_plan()
    spec = resolve_runtime_spec(plan, RuntimeOptions(runner="process"))
    assert spec.stages[0].runner_type == "process"
    assert spec.uses_process_runner


def test_uses_process_runner_includes_per_stage_overrides() -> None:
    spec = resolve_runtime_spec(
        _mk_plan(), RuntimeOptions(per_stage_runner={1: "process"})
    )
    assert spec.stages[0].runner_type == "threads"
    assert spec.uses_process_runner


def test_inside_worker_demotes_process_to_threads():
    plan = _mk_simple_plan()
    spec = resolve_runtime_spec(
        plan, RuntimeOptions(runner="process"), inside_worker=True
    )
    assert spec.stages[0].runner_type == "threads"
    assert not spec.uses_process_runner


# ---------------------------------------------------------------------------
# Output mode
# ---------------------------------------------------------------------------


def test_last_stage_is_stream_items():
    plan = _mk_plan((2, 5, 1))
    spec = resolve_runtime_spec(plan, RuntimeOptions())
    assert spec.stages[-1].output_mode == "stream_items"
    # Non-last stages are microbatches
    for s in spec.stages[:-1]:
        assert s.output_mode == "microbatches"


# ---------------------------------------------------------------------------
# explain() format
# ---------------------------------------------------------------------------


def test_explain_contains_allocation_header():
    plan = _mk_simple_plan()
    spec = resolve_runtime_spec(plan, RuntimeOptions())
    text = spec.explain(plan)
    assert "Allocation=fit_to_ops" in text


def test_explain_contains_stage_info():
    plan = _mk_plan((2, 5, 1))
    spec = resolve_runtime_spec(plan, RuntimeOptions())
    text = spec.explain(plan)
    assert "Stage[0]" in text
    assert "Stage[1]" in text
    assert "Stage[2]" in text
    assert "pipeline_end" in text


def test_explain_contains_bookkeeping():
    plan = _mk_simple_plan()
    spec = resolve_runtime_spec(plan, RuntimeOptions())
    text = spec.explain(plan)
    assert "Bookkeeping=" in text


def _explain_ops(plan: Plan, stage_index: int, **options: Any) -> list[str]:
    """Return the lines ``RuntimeSpec.explain`` prints for one stage's ops."""
    spec = resolve_runtime_spec(plan, RuntimeOptions(op_queue_capacity=8, **options))
    lines = spec.explain(plan).splitlines()
    header = f"Stage[{stage_index}] "
    start = next(i for i, line in enumerate(lines) if line.startswith(header))
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("  --["))
    return lines[start + 1 : end]


@pytest.mark.parametrize(
    ("runner", "connector"), [("threads", " -[in_q=8]-> "), ("inline", " -> ")]
)
def test_explain_prints_an_unbranched_stage_as_one_chain(
    runner: str, connector: str
) -> None:
    graph = Graph()
    graph.add("b", DelayById(), graph.add("a", DelayById(), parallelism=2))

    plan = Planner().make_plan(graph)

    assert _explain_ops(plan, 0, runner=runner) == [
        "  " + connector.join(["a@p2", "b@p8", "b_replay_filter@p1"])
    ]


def test_explain_shows_each_branch_under_its_split() -> None:
    graph = Graph()
    upstream = graph.add("u", DelayById())
    _, merge = branch_point(graph, upstream, {"text": DelayById(), "chat": DelayById()})
    graph.add("j", DelayById(), merge)

    plan = Planner().make_plan(graph)

    # No queue before the split: U's workers route each record.
    assert _explain_ops(plan, 0, runner="threads") == [
        "  u@p8 -> split0(text, chat)",
        "    [split0.text] -[in_q=8]-> text@p8",
        "    [split0.chat] -[in_q=8]-> chat@p8",
        "  merge0 -[in_q=8]-> j@p8 -[in_q=8]-> j_replay_filter@p1",
    ]


def test_explain_shows_passthrough_branches() -> None:
    graph = Graph()
    upstream = graph.add("u", DelayById())
    _, merge = branch_point(graph, upstream, {"text": None, "chat": DelayById()})
    graph.add("j", DelayById(), merge)

    plan = Planner().make_plan(graph)

    assert _explain_ops(plan, 0, runner="inline") == [
        "  u@p8 -> split0(text, chat)",
        "    [split0.text] passthrough",
        "    [split0.chat] -> chat@p8",
        "  merge0 -> j@p8 -> j_replay_filter@p1",
    ]


def test_explain_starts_a_stage_at_the_split_when_u_runs_upstream() -> None:
    graph = Graph()
    # U asks for a placement of its own, so it keeps its stage.
    upstream = graph.add("u", DelayById(), placement="local")
    _, merge = branch_point(
        graph,
        upstream,
        {"text": None, "chat": DelayById()},
        placements={"chat": "remote"},
    )
    graph.add("j", DelayById(), merge)

    plan = Planner().make_plan(graph)

    # U's stage holds no branch op, so it prints as before.
    assert _explain_ops(plan, 0, runner="inline") == ["  u@p8"]
    assert _explain_ops(plan, 1, runner="inline") == [
        "  split0(text, chat)",
        "    [split0.text] passthrough",
        "    [split0.chat] -> chat@p8",
        "  merge0 -> j@p8 -> j_replay_filter@p1",
    ]


def test_explain_ends_a_stage_at_the_merge_when_the_next_op_runs_downstream() -> None:
    graph = Graph()
    upstream = graph.add("u", DelayById())
    _, merge = branch_point(graph, upstream, {"text": DelayById(), "chat": None})
    graph.add("j", DelayById(), merge, placement="local2")

    plan = Planner().make_plan(graph)

    assert _explain_ops(plan, 0, runner="threads") == [
        "  u@p8 -> split0(text, chat)",
        "    [split0.text] -[in_q=8]-> text@p8",
        "    [split0.chat] passthrough",
        "  merge0",
    ]
    assert _explain_ops(plan, 1, runner="threads") == [
        "  j@p8 -[in_q=8]-> j_replay_filter@p1"
    ]


def test_explain_walks_two_branch_points_and_a_branch_of_two_ops() -> None:
    graph = Graph()
    split = graph.add_split("split0", graph.add("u", DelayById()), router("a", "b"))
    first = graph.add("a1", DelayById(), split)
    merge = graph.add_merge(
        "merge0", split, {"a": graph.add("a2", DelayById(), first), "b": split}
    )
    between = graph.add("j", DelayById(), merge)
    _, merge1 = branch_point(
        graph, between, {"c": DelayById(), "d": DelayById()}, index=1
    )
    graph.add("k", DelayById(), merge1)

    plan = Planner().make_plan(graph)

    assert _explain_ops(plan, 0, runner="inline") == [
        "  u@p8 -> split0(a, b)",
        "    [split0.a] -> a1@p8 -> a2@p8",
        "    [split0.b] passthrough",
        "  merge0 -> j@p8 -> split1(c, d)",
        "    [split1.c] -> c@p8",
        "    [split1.d] -> d@p8",
        "  merge1 -> k@p8 -> k_replay_filter@p1",
    ]


# ---------------------------------------------------------------------------
# Pipeline-level flags
# ---------------------------------------------------------------------------


def test_deterministic_flag():
    plan = _mk_simple_plan()
    spec = resolve_runtime_spec(plan, RuntimeOptions(deterministic=True))
    assert spec.deterministic is True

    spec2 = resolve_runtime_spec(plan, RuntimeOptions(deterministic=False))
    assert spec2.deterministic is False


def test_shm_coalescing_defaults_on() -> None:
    plan = _mk_simple_plan()
    spec = resolve_runtime_spec(plan, RuntimeOptions())
    assert spec.stages[0].memory_policy.coalesce is True


def test_final_prefetch():
    plan = _mk_simple_plan()
    spec = resolve_runtime_spec(plan, RuntimeOptions(prefetch_batches=8))
    assert spec.final_prefetch == 8


# ---------------------------------------------------------------------------
# apportion edge cases
# ---------------------------------------------------------------------------


def test_apportion_zero_total():
    assert apportion(0, [1, 2, 3]) == [0, 0, 0]


def test_apportion_empty_weights():
    assert apportion(5, []) == []


def test_apportion_all_zero_weights():
    result = apportion(5, [0, 0, 0, 0])
    assert sum(result) == 5
    assert all(r >= 1 for r in result)


def test_apportion_negative_weights():
    # Non-positive weights → equal split
    result = apportion(5, [0, 0, -1, 0])
    assert sum(result) == 5
    assert all(r >= 1 for r in result)


def test_apportion_proportional():
    assert apportion(16, [2, 5, 1]) == [4, 10, 2]


# ---------------------------------------------------------------------------
# stage_parallelism
# ---------------------------------------------------------------------------


def test_stage_parallelism_sums_node_parallelism():
    g = Graph()
    g.add("a", DelayById(max_delay_ms=0.0), parallelism=3)
    g.add("b", DelayById(max_delay_ms=0.0), *g.nodes, parallelism=5)
    plan = Planner().make_plan(g)
    # Single stage with both ops
    assert len(plan.stages) == 1
    par = stage_parallelism(plan.stages[0])
    assert par == 8  # 3 + 5


# ---------------------------------------------------------------------------
# max_worker_retries plumbing (RuntimeOptions -> StageRuntimeSpec)
# ---------------------------------------------------------------------------


def test_max_worker_retries_default_and_override() -> None:
    """``RuntimeOptions.max_worker_retries`` defaults to 3 and accepts overrides."""
    assert RuntimeOptions().max_worker_retries == 3

    opts = RuntimeOptions()
    opts.max_worker_retries = 11
    assert opts.max_worker_retries == 11


def test_max_worker_retries_flows_through_runtime_spec() -> None:
    """``.options(max_worker_retries=N)`` lands in each ``StageRuntimeSpec``."""
    plan = _mk_plan((2, 5, 1))
    spec = resolve_runtime_spec(plan, RuntimeOptions(max_worker_retries=11))
    for stage_spec in spec.stages:
        assert stage_spec.max_worker_retries == 11


def test_stage_runtime_spec_default_max_worker_retries_is_zero() -> None:
    """Direct ``StageRuntimeSpec`` construction (no ``RuntimeOptions``) defaults to 0.

    This default keeps backwards compatibility for callers that build specs
    by hand — they opt into resilience by passing the field explicitly.
    """
    stage_spec = StageRuntimeSpec(
        stage_index=0,
        runner_type="threads",
        worker_cap=1,
        queue_capacity=1,
        prefetch_capacity=0,
        output_mode="microbatches",
        memory_policy=PayloadMemoryPolicy(coalesce=False, min_item_bytes=1),
    )
    assert stage_spec.max_worker_retries == 0


def test_payload_memory_policy_options_reach_process_stages() -> None:
    opts = RuntimeOptions(
        shm_min_item_bytes=128,
        shm_min_new_allocation_bytes=2048,
        shm_min_forward_bytes=1024,
        shm_coalesce=False,
        shm_compact_above_ratio=4,
        shm_compact_min_savings_bytes=1024,
        shm_max_coalesced_bytes=8192,
    )
    spec = resolve_runtime_spec(_mk_plan((2, 1, 1)), opts)
    for stage in spec.stages:
        assert stage.memory_policy is spec.stages[0].memory_policy
        assert stage.memory_policy.min_item_bytes == 128
        assert stage.memory_policy.min_new_allocation_bytes == 2048
        assert stage.memory_policy.min_forward_bytes == 1024
        assert not stage.memory_policy.coalesce
        assert stage.memory_policy.compact_above_ratio == 4
        assert stage.memory_policy.compact_min_savings_bytes == 1024
        assert stage.memory_policy.max_coalesced_bytes == 8192


def test_payload_memory_policy_values_are_validated_at_resolution() -> None:
    plan = _mk_plan((1, 1, 1))
    for name, value in (
        ("shm_min_item_bytes", None),
        ("shm_coalesce", None),
        ("shm_compact_above_ratio", 0.5),
    ):
        opts = RuntimeOptions(**{name: value})
        with pytest.raises(ValueError, match=name):
            resolve_runtime_spec(plan, opts)


def test_disabled_shm_bypasses_the_entire_process_policy() -> None:
    spec = resolve_runtime_spec(
        _mk_plan((2, 1, 1)), RuntimeOptions(shm_enabled=False, shm_coalesce=True)
    )
    assert all(stage.memory_policy is None for stage in spec.stages)
