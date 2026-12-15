# Copyright 2026 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Records, ops and stages for the runners' branch-point tests."""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

import pytest

from tests.helpers.branching import branch_point
from zephon._internal.graph import Graph, Node, Stage
from zephon._internal.ops.map_transform import MapTransform
from zephon._internal.runners.concurrent import (
    ConcurrentRunContext,
    ConcurrentStageRunner,
)
from zephon.ops.base import BaseOp
from zephon.ops.children import spawn_child
from zephon.ops.traits import OpTraits
from zephon.types import SampleMeta, SampleRecord

# The ops each kind of record goes through in a stage from _branched_stage()
# with J.
_VIA = {"text": ("u", "text", "j"), "chat": ("u", "chat", "j"), "image": ("u", "j")}


def _branch_rec(offset: int, kind: str, *, lane: int = 0) -> SampleRecord:
    """A record of ``kind`` from ``lane``, in chunk ``lane``."""
    meta = SampleMeta(
        sample_id=(0, 0, offset), lane_id=lane, chunk_id=lane, chunk_offset=offset
    )
    return SampleRecord(meta=meta, payload={"kind": kind, "id": offset, "path": ()})


def _branch_recs(kinds: Iterable[str]) -> list[SampleRecord]:
    return [_branch_rec(i, kind) for i, kind in enumerate(kinds)]


def _texts_from(lanes: Iterable[int]) -> list[SampleRecord]:
    """Text records, record ``i`` from the ``i``-th lane in ``lanes``."""
    return [_branch_rec(i, "text", lane=lane) for i, lane in enumerate(lanes)]


def _mark(
    tag: str,
    *,
    drop: int | None = None,
    max_batch: int = 64,
    slow_first: bool = False,
    whole_batches: bool = False,
) -> MapTransform:
    """An op that adds ``tag`` to each record's path and drops record ``drop``.

    With ``slow_first``, earlier records take longer, so on a runner with
    several workers later batches finish first. With ``whole_batches``, the
    op waits for ``max_batch`` records even without determinism, instead of
    taking the records that came within 3 ms.
    """

    def mark(payload: dict[str, Any]) -> dict[str, Any] | None:
        if slow_first:
            time.sleep(max(0, 8 - payload["id"]) / 1000)
        if payload["id"] == drop:
            return None
        return {**payload, "path": (*payload["path"], tag)}

    return MapTransform(
        mark, max_batch=max_batch, max_latency_ms=None if whole_batches else 3
    )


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


class _Same(BaseOp):
    """Returns its input unchanged, on the default passthrough accumulator.

    So each of its results is a whole microbatch it was given, whatever lanes
    that holds.
    """

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=True)

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        return list(elems)


class _Stray(BaseOp):
    """Waits, then returns a record that is none of its inputs."""

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=True)

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        time.sleep(0.2)
        return [_branch_rec(99, "text") for _ in elems]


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


def _split_stages(*, j: bool = True, text: bool = True) -> tuple[Stage, Stage]:
    """U alone in a stage, then the branch ops and, if ``j``, J in the next.

    Without ``text``, both branches are passthrough.
    """
    graph = Graph()
    upstream = graph.add("u", _mark("u", max_batch=2))
    split, merge = branch_point(
        graph, upstream, {"text": _mark("text") if text else None, "chat": None}
    )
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


def _failing_stage() -> Stage:
    """A stage whose text branch op fails on its first call only."""
    calls: list[int] = []

    def fail_once(payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(payload["id"])
        if len(calls) == 1:
            raise ValueError("branch op failed")
        return {**payload, "path": (*payload["path"], "text")}

    return _branched_stage(
        {"text": MapTransform(fail_once), "chat": None}, u=_mark("u", max_batch=1)
    )


def _remember_contexts(
    runner: ConcurrentStageRunner[Any], monkeypatch: pytest.MonkeyPatch
) -> list[ConcurrentRunContext]:
    """Collect the context of each run ``runner`` starts."""
    contexts: list[ConcurrentRunContext] = []
    create_context = runner._create_context

    def remember_context() -> ConcurrentRunContext:
        contexts.append(create_context())
        return contexts[-1]

    monkeypatch.setattr(runner, "_create_context", remember_context)
    return contexts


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
