"""Branch points on a hand-built graph, shared by graph, planner and runner tests."""

from __future__ import annotations

from collections.abc import Mapping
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
    branches: Mapping[str, BaseOp | None],
    *,
    index: int = 0,
    placements: Mapping[str, str] | None = None,
) -> tuple[Split, Merge]:
    """Add ``split{index}``, one op per branch and ``merge{index}`` after ``upstream``.

    This is the shape ``Pipeline.branch()`` builds: each branch op is named
    after its branch and reads the split, and ``None`` makes a passthrough
    branch, which the merge maps to the split.

    Args:
        graph: The graph to add the split, branch ops and merge to.
        upstream: The op before the branches, which the split reads.
        branches: Branch name to its op, or ``None`` for a passthrough.
        index: Numbers the split and merge as ``Pipeline.branch()`` does.
        placements: Branch name to its op's placement; others are "auto".

    Returns:
        The split and the merge. ``merge.branches`` holds each branch op.
    """
    split = graph.add_split(f"split{index}", upstream, router(*branches))
    tails: dict[str, Node[Any] | Split] = {}
    for branch, op in branches.items():
        if op is None:
            tails[branch] = split
        else:
            placement = (placements or {}).get(branch, "auto")
            tails[branch] = graph.add(branch, op, split, placement=placement)
    return split, graph.add_merge(f"merge{index}", split, tails)
