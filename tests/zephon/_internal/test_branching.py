# Copyright 2026 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Router, stateless rule and runner check for branches."""

from __future__ import annotations

from typing import Any, Callable

import pytest

from tests.helpers.branching import branch_point
from zephon._internal.branching import (
    Router,
    require_runner_support,
    stateless_violation,
)
from zephon._internal.graph import Graph, Stage
from zephon._internal.ops.delay import DelayById
from zephon._internal.ops.map_transform import MapTransform
from zephon._internal.ops.shuffle_buffer import ShuffleBuffer
from zephon.ops.accumulators import (
    Accumulator,
    CountingAccumulator,
    PassthroughAccumulator,
)
from zephon.ops.base import BaseOp
from zephon.ops.traits import OpTraits


def _by_field(payload: Any) -> str:
    return payload["kind"]


def test_router_routes_by_payload_and_falls_back_to_default() -> None:
    router = Router(by=_by_field, branches=("text", "chat"), default="text")

    assert router.route({"kind": "chat"}) == "chat"
    assert router.route({"kind": "text"}) == "text"
    assert router.route({"kind": "image"}) == "text"


def test_router_index_points_into_its_branches() -> None:
    router = Router(by=_by_field, branches=("text", "chat"), default="text")

    assert router.index({"kind": "chat"}) == 1
    assert router.index({"kind": "image"}) == 0


def test_router_without_default_rejects_unknown_keys() -> None:
    router = Router(by=_by_field, branches=("text", "chat"))

    with pytest.raises(ValueError, match="returned 'image', which names no branch"):
        router.route({"kind": "image"})


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"branches": ()}, "at least one branch"),
        ({"branches": ("a", "a")}, "must be unique"),
        ({"branches": ("a",), "default": "b"}, "names no branch"),
    ],
)
def test_router_validates_its_branches(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Router(by=_by_field, **kwargs)


def test_router_identity_is_stable_and_hashable() -> None:
    first = Router(by=_by_field, branches=("a", "b"), default="b")
    second = Router(by=_by_field, branches=("a", "b"), default="b")
    reordered = Router(by=_by_field, branches=("b", "a"), default="b")

    assert first.identity() == second.identity()
    assert hash(first.identity()) == hash(second.identity())
    assert first.identity() != reordered.identity()
    assert first.identity()[:2] == (__name__, "_by_field")


def test_stateless_rule_accepts_record_local_ops_and_rejects_stateful_ones() -> None:
    graph = Graph()
    mapped = graph.add("map", MapTransform(lambda p: p))
    shuffled = graph.add("shuffle", ShuffleBuffer(buffer_size=4))

    assert stateless_violation(mapped) is None
    assert stateless_violation(shuffled) is not None


class _HoldingAccumulator(CountingAccumulator[Any]):
    """A subclass may hold records across batches, so branches reject it."""


def _broken_accumulator() -> Accumulator[Any]:
    raise RuntimeError("needs a runtime service")


class _Op(BaseOp):
    """An identity op with the given traits and accumulator."""

    def __init__(
        self,
        accumulator: Callable[[], Accumulator[Any]] = PassthroughAccumulator,
        **traits: Any,
    ) -> None:
        super().__init__()
        self._make_accumulator = accumulator
        self._traits = OpTraits(**{"preserves_cursor_order": True, **traits})

    def traits(self) -> OpTraits:
        return self._traits

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[Any]:
        return self._make_accumulator()

    def process_many(self, elems: list[Any]) -> list[Any]:
        return elems


@pytest.mark.parametrize(
    ("op", "reason"),
    [
        (_Op(), None),
        (_Op(accumulator=lambda: CountingAccumulator(max_batch=4)), None),
        (
            _Op(preserves_cursor_order=False),
            "it does not preserve cursor order (preserves_cursor_order=False)",
        ),
        (
            _Op(batch_shape_sensitive=True),
            "its output depends on batch shape (batch_shape_sensitive=True)",
        ),
        (
            _Op(requires_serial_state=True),
            "it keeps serial state across calls (requires_serial_state=True)",
        ),
        (
            _Op(accumulator=lambda: _HoldingAccumulator(max_batch=4)),
            "its accumulator _HoldingAccumulator may hold records across batches; "
            "branch ops need a CountingAccumulator or PassthroughAccumulator",
        ),
        (
            _Op(accumulator=_broken_accumulator),
            "its accumulator could not be built at plan time "
            "(RuntimeError('needs a runtime service'))",
        ),
    ],
    ids=[
        "passthrough-accumulator",
        "counting-accumulator",
        "reorders",
        "batch-shape",
        "serial-state",
        "holding-accumulator",
        "accumulator-fails",
    ],
)
def test_stateless_rule_names_why_an_op_cannot_run_in_a_branch(
    op: BaseOp, reason: str | None
) -> None:
    node = Graph().add("op", op)

    assert stateless_violation(node) == reason


def _branched_stages() -> tuple[Stage, Stage]:
    graph = Graph()
    upstream = graph.add("u", DelayById())
    split, merge = branch_point(graph, upstream, {"a": DelayById()})
    upstream_only = Stage(
        name="u",
        nodes=[upstream],
        placement="auto",
        break_reason="start",
        routes=[split],
    )
    with_branch = Stage(
        name="a",
        nodes=graph.nodes[1:],
        placement="auto",
        break_reason="end",
        splits=[split],
        merges=[merge],
    )
    return upstream_only, with_branch


def test_runner_check_rejects_stages_that_route_or_hold_a_split() -> None:
    upstream_only, with_branch = _branched_stages()
    plain = Stage(
        name="p", nodes=list(upstream_only.nodes), placement="auto", break_reason="s"
    )

    require_runner_support(plain, "remote")
    # U's workers run the router even when U ends an earlier stage.
    with pytest.raises(NotImplementedError, match="stage 'u' uses Pipeline.branch"):
        require_runner_support(upstream_only, "remote")
    with pytest.raises(NotImplementedError, match="'remote' runner cannot run yet"):
        require_runner_support(with_branch, "remote")


@pytest.mark.parametrize("runner", ["inline", "threads", "process"])
def test_runner_check_passes_the_runners_that_run_branches(runner: str) -> None:
    upstream_only, with_branch = _branched_stages()

    require_runner_support(upstream_only, runner)
    require_runner_support(with_branch, runner)
    with pytest.raises(
        NotImplementedError, match=r"supported runners: inline, process, threads\)"
    ):
        require_runner_support(with_branch, "remote")
