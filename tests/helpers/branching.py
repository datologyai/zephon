"""Branch points on a hand-built graph, shared by graph, planner and runner tests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from zephon._internal.branching import Router
from zephon._internal.graph import Graph, Merge, Node, Split
from zephon.ops.base import BaseOp


def by_kind(payload: Any) -> str:
    """Route a payload by its ``"kind"`` field."""
    return payload["kind"]


def router(*branches: str) -> Router:
    """Return a router over ``branches`` that routes by ``"kind"``."""
    return Router(by=by_kind, branches=branches)


def branch_point(
    graph: Graph,
    upstream: Node[Any],
    branches: Mapping[str, BaseOp | Sequence[BaseOp] | None],
    *,
    index: int = 0,
    placements: Mapping[str, str] | None = None,
) -> tuple[Split, Merge]:
    """Add ``split{index}``, each branch's ops and ``merge{index}`` after ``upstream``.

    This is the shape ``Pipeline.branch()`` builds: a branch's first op reads
    the split, each later op reads the one before, and the merge reads the
    last. ``None`` or no ops makes a passthrough branch, which the merge maps
    to the split. A branch of one op names it after the branch; the ops of a
    sequence are named ``<branch>_<i>``.

    Args:
        graph: The graph to add the split, branch ops and merge to.
        upstream: The op before the branches, which the split reads.
        branches: Branch name to its op or ops in order, or ``None`` for a
            passthrough.
        index: Numbers the split and merge as ``Pipeline.branch()`` does.
        placements: Branch name to its ops' placement; others are "auto".

    Returns:
        The split and the merge. ``merge.branches`` holds each branch's last
        op.
    """
    split = graph.add_split(f"split{index}", upstream, router(*branches))
    tails: dict[str, Node[Any] | Split] = {}
    for branch, ops in branches.items():
        placement = (placements or {}).get(branch, "auto")
        if ops is None or isinstance(ops, BaseOp):
            named = [] if ops is None else [(branch, ops)]
        else:
            named = [(f"{branch}_{i}", op) for i, op in enumerate(ops)]
        tail: Node[Any] | Split = split
        for name, op in named:
            tail = graph.add(name, op, tail, placement=placement)
        tails[branch] = tail
    return split, graph.add_merge(f"merge{index}", split, tails)
