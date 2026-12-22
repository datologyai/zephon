# Copyright 2026 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Records, ops and stages for the runners' branch-point tests."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Literal

import pytest

from tests.helpers.branching import branch_point
from tests.helpers.holding import (
    ApplyTo,
    Children,
    Combine,
    Hold,
    HoldingCounting,
    PassOthers,
    combine,
)
from zephon._internal.branching import holds_records
from zephon._internal.engine import Engine
from zephon._internal.graph import Graph, Merge, Node, Stage
from zephon._internal.ops.map_transform import MapTransform
from zephon._internal.ops.pack_sequences import PackSequences
from zephon._internal.runners.concurrent import (
    ConcurrentRunContext,
    ConcurrentStageRunner,
    _BranchPoint,
)
from zephon.ops.accumulators import Accumulator, CountingAccumulator
from zephon.ops.base import BaseOp
from zephon.ops.children import spawn_child, tombstones_for_record
from zephon.ops.traits import OpTraits
from zephon.types import SampleCursor, SampleMeta, SampleRecord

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
    that holds. It drops record ``drop``, leaving a tombstone.
    """

    def __init__(self, *, drop: int | None = None) -> None:
        super().__init__()
        self.drop = drop

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=True)

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        out: list[SampleRecord] = []
        for record in elems:
            if record.payload["id"] == self.drop:
                out.extend(tombstones_for_record(record))
            else:
                out.append(record)
        return out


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


def planned_holding(merge: Merge) -> dict[str, tuple[str, ...]]:
    """``Stage.holding`` for a hand-built stage that runs ``merge``.

    As the planner does, it names the branches with an op that holds
    records (``holds_records``), in the router's order; empty when none does.
    """

    def holds(tail: Any) -> bool:
        while isinstance(tail, Node):
            if holds_records(tail.op):
                return True
            tail = tail.inputs[0]
        return False

    held = tuple(branch for branch, tail in merge.branches.items() if holds(tail))
    return {merge.name: held} if held else {}


def _branched_stage(
    branches: dict[str, BaseOp | Sequence[BaseOp] | None],
    *,
    u: BaseOp | None = None,
    j: BaseOp | None = None,
    parallelism: int | None = None,
) -> Stage:
    """U, one branch point and, if given, J, all in one stage.

    A branch holds one op, its ops in order, or ``None`` for a passthrough.
    ``parallelism`` sets every branch op's.
    """
    graph = Graph()
    upstream = graph.add("u", u or _mark("u"))
    split, merge = branch_point(graph, upstream, branches)
    if parallelism is not None:
        for node in graph.nodes:
            if node is not upstream:
                node.parallelism = parallelism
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
        holding=planned_holding(merge),
    )


# The records _chained_stage() runs, and what comes out of the stage: each
# record's offset and lineage, or a tombstone's offset.
_CHAINED_KINDS = ["text", "chat", "image", "text", "chat", "text", "image", "chat"]
_CHAINED_SHAPE: list[tuple[Any, ...]] = [
    (0, ()),
    (1, (0,)),
    (1, (1,)),
    (2, ()),
    ("tombstone", 3),
    (4, (0,)),
    (4, (1,)),
    ("tombstone", 5),
    (6, ()),
    ("tombstone", 7),
]
# The ops each record that comes out went through.
_CHAINED_VIA = {
    "text": ("u", "text1", "text2", "j"),
    "chat": ("u", "chat1", "chat2", "j"),
    "image": ("u", "j"),
}


def _chained_stage(*, parallelism: int = 3) -> Stage:
    """U, branches of several ops, then J, in one stage, for _CHAINED_KINDS.

    Texts go through two ops: the first drops record 3 and the second record
    5, so the second op takes a tombstone between the texts it runs. Chats go
    through three: the middle one gives each chat two children, and the last
    drops both children of chat 7, which leaves one tombstone. Images pass
    through. U waits for all eight records, so they make one group, and the
    branch ops cut their slices into batches of one or two in which earlier
    records take longer, so later batches finish first.
    """
    return _branched_stage(
        {
            "text": [
                _mark("text1", drop=3, max_batch=1, slow_first=True),
                _mark("text2", drop=5, max_batch=2),
            ],
            "chat": [
                _mark("chat1", max_batch=1, slow_first=True),
                _Twice(),
                _mark("chat2", drop=7, max_batch=2, slow_first=True),
            ],
            "image": None,
        },
        u=_mark("u", max_batch=8, whole_batches=True),
        j=_mark("j", max_batch=1),
        parallelism=parallelism,
    )


def _chained_paths() -> list[tuple[int, tuple[str, ...]]]:
    """What _paths() gives for the records _chained_stage() lets out."""
    return [
        (offset, _CHAINED_VIA[_CHAINED_KINDS[offset]])
        for offset, *_ in _CHAINED_SHAPE
        if isinstance(offset, int)
    ]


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


def _failing_stage(*, chained: bool = False) -> Stage:
    """A stage whose text branch op fails on its first call only.

    With ``chained``, that op is the second of the text branch, after one
    that marks records "first".
    """
    calls: list[int] = []

    def fail_once(payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(payload["id"])
        if len(calls) == 1:
            raise ValueError("branch op failed")
        return {**payload, "path": (*payload["path"], "text")}

    text: BaseOp | list[BaseOp] = MapTransform(fail_once)
    if chained:
        text = [_mark("first"), text]
    return _branched_stage({"text": text, "chat": None}, u=_mark("u", max_batch=1))


def _failing_midway_stage() -> Stage:
    """A stage whose text branch fails partway through a group, once.

    U passes four records at a time, so four text records make one group.
    The branch's first op takes them one at a time and fails on the fourth
    the first time it sees it, after the group's first three pieces are
    back. A second op, which marks records "second", follows it.
    """
    calls: list[int] = []

    def fail_on_fourth(payload: dict[str, Any]) -> dict[str, Any]:
        calls.append(payload["id"])
        if payload["id"] == 3 and calls.count(3) == 1:
            time.sleep(0.05)  # Let the pieces before it come back first.
            raise ValueError("branch op failed")
        return {**payload, "path": (*payload["path"], "first")}

    text = [MapTransform(fail_on_fourth, max_batch=1), _mark("second")]
    return _branched_stage(
        {"text": text, "chat": None},
        u=_mark("u", max_batch=4, whole_batches=True),
        parallelism=1,
    )


def _unreleased(point: _BranchPoint[Any]) -> dict[str, dict[int, dict[int, Any]]]:
    """The tables of ``point``'s branch ops that still hold something."""
    tables = {"parts": point.parts, "gathering": point.gathering}
    return {
        name: {index: held for index, held in table.items() if held}
        for name, table in tables.items()
        if any(table.values())
    }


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


# -- holding branches --------------------------------------------------------


def _packable(offset: int, kind: str, *, lane: int = 0) -> SampleRecord:
    """A record like _branch_rec()'s with four tokens; a _packer() bin holds two."""
    record = _branch_rec(offset, kind, lane=lane)
    payload = {**record.payload, "input_ids": [offset] * 4}
    return SampleRecord(meta=record.meta, payload=payload)


def _packer(algorithm: Literal["first_fit", "wrap"] = "first_fit") -> PackSequences:
    """Pack _packable() records, four tokens each, into bins of ten.

    ``first_fit`` keeps one bin per lane, so a lane's third record sends out
    its first two, and a flush sends out what the lane holds. ``wrap`` cuts
    each lane's tokens into bins of exactly ten, so a lane's third record
    completes a bin with half its tokens, and a flush drops the rest, with a
    tombstone that closes that record.
    """
    if algorithm == "wrap":
        return PackSequences(10, algorithm="wrap", tokens_field="input_ids")
    return PackSequences(10, num_bins=1, tokens_field="input_ids")


def _ab_stage() -> Stage:
    """U passes each microbatch whole; branch a packs, branch b passes through."""
    return _branched_stage({"a": _packer(), "b": None}, u=_Same())


def _ab_inputs(*, flush: bool) -> list[list[SampleRecord]]:
    """The groups (a0 b1 a2) and (a3 b4), then a flush if ``flush``.

    a3 sends out the bin of a0 and a2, so _ab_stage() gives b1, P0+2, b4,
    then P3, before the flush or, without one, at the end of the stream.
    """
    groups = [
        [_packable(0, "a"), _packable(1, "b"), _packable(2, "a")],
        [_packable(3, "a"), _packable(4, "b")],
    ]
    if flush:
        groups.append([Engine._make_flush_sentinel(0)])
    return groups


# What _ab_stage() gives for _ab_inputs(), without the flush.
_AB_NAMES = ["b1", "P0+2", "b4", "P3"]


def _children_stage() -> Stage:
    """U passes microbatches whole; branch a splits records, then joins pairs."""
    return _branched_stage({"a": [_Twice(), Combine(2)], "b": None}, u=_Same())


# What _children_stage() gives for the group (a0 b1 a2): a0's second child
# releases the pair of a0's children, which goes where a0 was, before b1.
_CHILDREN_NAMES = ["P0.0+0.1", "b1", "P2.0+2.1"]


def _at(cursor: SampleCursor) -> str:
    return ".".join(str(i) for i in (cursor.chunk_offset, *cursor.lineage))


def _names(records: Iterable[SampleRecord]) -> list[str]:
    """Name each record: its kind and offset, or ``P`` and what it packs.

    A tombstone is ``x`` and its offset, a flush ``F`` and an end-of-data
    sentinel ``E``. A child's lineage follows its offset, after a dot.
    """
    names: list[str] = []
    for record in records:
        meta = record.meta
        if meta.is_flush_sentinel:
            names.append("F")
        elif meta.tombstone:
            names.append(f"x{_at(meta.cursor)}")
        elif meta.is_sentinel:
            names.append("E")
        elif meta.contributors:
            names.append("P" + "+".join(_at(ref.cursor) for ref in meta.contributors))
        else:
            names.append(f"{record.payload['kind']}{_at(meta.cursor)}")
    return names


def _closed(records: Iterable[SampleRecord]) -> list[str]:
    """Each contributor ``records`` close, and each flush and end of data, sorted.

    Without determinism, a runner lets a sentinel overtake records, so a
    holding op may pack them differently, but it still closes each once.
    """
    closed: list[str] = []
    for record in records:
        meta = record.meta
        if meta.is_sentinel and not meta.tombstone:
            closed.extend(_names([record]))
        else:
            closed.extend(_at(ref.cursor) for ref in meta.contribution_refs())
    return sorted(closed)


def _closers(records: Iterable[SampleRecord]) -> list[str]:
    """Each contributor ``records`` close for good, and each sentinel, sorted.

    Unlike _closed(), it leaves out contributors a record names without
    closing them. Without determinism, a holding op may pack records
    differently, so an op after it that drops some packs may drop others,
    and a dropped pack leaves tombstones only for what it closed.
    """
    closed: list[str] = []
    for record in records:
        meta = record.meta
        if meta.is_sentinel and not meta.tombstone:
            closed.extend(_names([record]))
        else:
            refs = meta.contribution_refs()
            closed.extend(_at(ref.cursor) for ref in refs if ref.is_last_child)
    return sorted(closed)


def _is_a(payload: Any) -> bool:
    return isinstance(payload, dict) and payload.get("kind") == "a"


class _TwiceIfA(_Twice):
    """Splits each record of kind a into two children; passes the others."""

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        out: list[SampleRecord] = []
        for record in elems:
            if _is_a(record.payload):
                out.extend(super().process_many([record]))
            else:
                out.append(record)
        return out


def _by_kind(*, drop: int | None = None) -> MapTransform:
    """Add each record's kind to its path, as _held_chain_stage()'s branches do.

    It drops record ``drop``. One record a batch, so records of different
    lanes keep their order.
    """

    def mark(payload: dict[str, Any]) -> dict[str, Any] | None:
        if payload["id"] == drop:
            return None
        return {**payload, "path": (*payload["path"], payload["kind"])}

    return MapTransform(mark, max_batch=1)


# What _held_chain_stage()'s U and branch a drop.
_U_DROPS = 5
_A_DROPS = 9


def _held_chain_stage(
    holding: BaseOp,
    *,
    after: Sequence[BaseOp] = (),
    parallelism: int | None = None,
) -> Stage:
    """U, then branch a holds its records in ``holding`` and b marks its own.

    U passes each microbatch whole but drops record _U_DROPS. Branch a marks
    its records "a", dropping record _A_DROPS, splits each into two children,
    holds them in ``holding``, then runs what that releases through the ops
    ``after``. Branch b marks its records "b", slowly for the first.
    _held_reference_stage() is what it must match.
    """
    return _branched_stage(
        {
            "a": [_mark("a", drop=_A_DROPS, max_batch=2), _Twice(), holding, *after],
            "b": _mark("b", max_batch=1, slow_first=True),
        },
        u=_Same(drop=_U_DROPS),
        parallelism=parallelism,
    )


def _held_reference_stage(holding: BaseOp, *, after: Sequence[BaseOp] = ()) -> Stage:
    """The ops of _held_chain_stage() in one chain.

    PassOthers holds a's records in ``holding``'s accumulator and passes every
    other record through, and ApplyTo runs each op ``after`` on what
    ``holding`` made alone, so this gives what a branch that holds must give.
    """
    graph = Graph()
    node = graph.add("u", _Same(drop=_U_DROPS))
    node = graph.add("kind", _by_kind(drop=_A_DROPS), node)
    node = graph.add("twice", _TwiceIfA(), node)
    node = graph.add("holding", PassOthers(holding, _is_a), node)
    for index, op in enumerate(after):
        node = graph.add(f"after{index}", ApplyTo(op, _made_by_holding), node)
    return Stage(name="s", nodes=graph.nodes, placement="auto", break_reason="start")


def _held_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """The records a pack or a combined record holds, or the record alone."""
    return payload.get("packed_samples") or payload.get("combined") or [payload]


def _made_by_holding(payload: Any) -> bool:
    """Whether a payload is a pack or a combined record: a holding op made it."""
    return isinstance(payload, dict) and (
        "packed_samples" in payload or "combined" in payload
    )


def _label_held(payload: dict[str, Any]) -> dict[str, Any]:
    """Label what a holding op made with the ids it holds: a 1:1 map."""
    return {**payload, "label": [row["id"] for row in _held_rows(payload)]}


def _drop_held(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Drop what a holding op made when its first id is a multiple of three."""
    return None if _held_rows(payload)[0]["id"] % 3 == 0 else payload


# The ops that follow a holding op in the tests, by test id: a 1:1 map, a map
# that drops some packs, a 1:n op, and a 1:n op then the drop.
_AFTER_OPS: dict[str, Callable[[], list[BaseOp]]] = {
    "map": lambda: [MapTransform(_label_held, max_batch=2)],
    "drop": lambda: [MapTransform(_drop_held, max_batch=2)],
    "children": lambda: [Children(2)],
    "children-drop": lambda: [Children(2), MapTransform(_drop_held, max_batch=2)],
}


def _held_chain_inputs() -> list[list[SampleRecord]]:
    """Microbatches of kinds a and b from two lanes, a flush and an end of data.

    Each microbatch mixes lanes, so it makes several groups. The flush is
    lane 0's, and lane 1's source runs out while it holds a's children of
    record 11.
    """
    kinds = ["a", "b", "a", "a", "a", "b", "a", "b", "a", "a", "a", "a", "a", "b"]
    lanes = [0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0]
    records = [
        _packable(i, kind, lane=lane)
        for i, (kind, lane) in enumerate(zip(kinds, lanes, strict=True))
    ]
    return [
        records[0:4],
        records[4:8],
        [Engine._make_flush_sentinel(0, boundary_cid=1)],
        records[8:12],
        [Engine._make_source_exhausted_sentinel(1, 0)],
        records[12:],
    ]


def _close_lanes_packer() -> PackSequences:
    """Three bins of seven tokens a lane: a _packable() record fills one alone."""
    return PackSequences(7, num_bins=3, tokens_field="input_ids")


def _close_lanes_stage(max_batch: int, *, parallelism: int | None = None) -> Stage:
    """Branch a packs, then labels in batches of ``max_batch``; b passes.

    The packer holds each a record in a bin of its own until the end, so
    the close flush sends out packs of two lanes at once, one of lane 0's,
    then two of lane 1's. The label op batches each lane apart.
    _close_lanes_reference() is what it must match.
    """
    after = MapTransform(_label_held, max_batch=max_batch)
    return _branched_stage(
        {"a": [_close_lanes_packer(), after], "b": None},
        u=_Same(),
        parallelism=parallelism,
    )


def _close_lanes_reference(max_batch: int) -> Stage:
    """The ops of _close_lanes_stage() in one chain."""
    graph = Graph()
    node = graph.add("u", _Same())
    node = graph.add("holding", PassOthers(_close_lanes_packer(), _is_a), node)
    after = MapTransform(_label_held, max_batch=max_batch)
    graph.add("after", ApplyTo(after, _made_by_holding), node)
    return Stage(name="s", nodes=graph.nodes, placement="auto", break_reason="start")


def _close_lanes_inputs() -> list[list[SampleRecord]]:
    """a0 and b1 from lane 0, then a2 and a3 from lane 1."""
    lanes = [("a", 0), ("b", 0), ("a", 1), ("a", 1)]
    return [[_packable(i, kind, lane=lane) for i, (kind, lane) in enumerate(lanes)]]


# What _close_lanes_stage() gives, by lane: b1, then the close flush's packs
# in lane order, whatever batch size the label op takes.
_CLOSE_LANES = [0, 0, 1, 1]


def _held_record_list(records: Iterable[SampleRecord]) -> list[tuple[Any, Any]]:
    """Each record's meta and payload, so two runs can be compared whole."""
    return [(record.meta, record.payload) for record in records]


class _Merged(BaseOp):
    """Merges every two records of a lane into one, but claims to be record-local.

    Its accumulator does not set ``_holds_per_lane``, so the runner flushes it
    after every slice; a slice of two inputs still merges them.
    """

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=True, preserves_records=False)

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[SampleRecord]:
        return CountingAccumulator(2)

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        return [combine(elems)]


def _merged_stage(*, after_holding: bool = False) -> Stage:
    """U passes each microbatch whole, and branch a merges every two records.

    With ``after_holding``, the merging op follows one that holds two records
    of a lane, then lets them go together, triggered by the second.
    """
    a: BaseOp | list[BaseOp] = [Hold(2), _Merged()] if after_holding else _Merged()
    return _branched_stage({"a": a, "b": None}, u=_Same())


class _HoldsOnce(Hold):
    """Holds per lane at plan time and in its first run-time accumulator only.

    A runner builds the op's accumulator again when a run starts. That one
    does not hold, and the runner must refuse it before the op takes data.
    """

    def __init__(self) -> None:
        super().__init__(2)
        self.run_builds = 0

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[SampleRecord]:
        if ctx:
            self.run_builds += 1
            if self.run_builds > 1:
                return CountingAccumulator(self.size)
        return HoldingCounting(self.size)


def _mode_stage(op: BaseOp) -> Stage:
    """U passes each microbatch whole, and branch a is ``op`` alone."""
    return _branched_stage({"a": op, "b": None}, u=_Same())


# For each Hold(holds=...) that answers _holds_per_lane otherwise at run time,
# what the plan says the op does.
_MODE_MISMATCHES = [
    pytest.param("at_plan", "holds records across groups", id="holds-only-at-plan"),
    pytest.param("at_run", "runs record by record", id="holds-only-at-run"),
]
_REBUILT_REFUSED = (
    r"branch op 'a': the plan says it holds records across groups, but the "
    r"accumulator CountingAccumulator it built for this run does not set "
    r"_holds_per_lane"
)


# The holding ops the reference tests run, by test id: PackSequences, and an
# op that opts in, which also releases what a lane holds when its source runs
# out. (A wrapping packer slices every field of a payload, so it cannot pack
# these records, which carry their kind and path; _window_stages() run one.)
_HOLDING_OPS: dict[str, Callable[[], BaseOp]] = {
    "pack": _packer,
    "combine": lambda: Combine(3, flush_on_exhausted=True),
}


def _tokens_only(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep a record's tokens and id, so a wrapping packer can slice it."""
    return {"id": payload["id"], "input_ids": payload["input_ids"]}


def _slow_b(payload: dict[str, Any]) -> dict[str, Any]:
    """Pass a record, taking 0.3 s for records 0 and 5."""
    if payload["id"] in (0, 5):
        time.sleep(0.3)
    return payload


def _window_stages(
    algorithm: Literal["first_fit", "wrap"], *, children: bool = False
) -> tuple[Stage, Stage]:
    """U alone in a stage, then branch a, which packs, and b, which is slow.

    U passes microbatches whole. Without determinism, a runner lets a
    sentinel overtake batches still running, so U, which would let a flush
    overtake records, runs in a stage of its own. The branch point then
    routes its microbatches in order, each as one group. With ``children``,
    branch a splits each pack into two after the packer.
    """
    graph = Graph()
    upstream = graph.add("u", _Same())
    a: list[BaseOp] = [MapTransform(_tokens_only), _packer(algorithm)]
    if children:
        a.append(Children(2))
    split, merge = branch_point(
        graph, upstream, {"a": a, "b": MapTransform(_slow_b, max_batch=1)}
    )
    first = Stage("u", [upstream], "auto", "start", routes=[split])
    second = Stage(
        "branches",
        graph.nodes[1:],
        "auto",
        "placement-hint",
        splits=[split],
        merges=[merge],
        holding=planned_holding(merge),
    )
    return first, second


def _window_inputs() -> list[list[SampleRecord]]:
    """Groups (b0), (a1 a2), (a3), a flush, then (a4) and (b5).

    b0 and b5 are slow, so the groups after b0 complete first, and the end
    of the stream comes while b5 is still running.
    """
    return [
        [_packable(0, "b")],
        [_packable(1, "a"), _packable(2, "a")],
        [_packable(3, "a")],
        [Engine._make_flush_sentinel(0)],
        [_packable(4, "a")],
        [_packable(5, "b")],
    ]


# What _window_stages() give for _window_inputs(): the records before the
# flush, in input order (without determinism, in any order), what the flush
# sends out, which goes just before it, and what comes after it, in order.
# a3 sends out a first-fit bin of a1 and a2; the flush sends out a3, and the
# end of the stream a4, after b5. A wrapping packer's bin takes half of a3,
# and the flush and the end drop what is left, closing a3 and a4 with
# tombstones.
_WINDOW_NAMES = {
    "first_fit": (["b0", "P1+2"], ["P3"], ["b5", "P4"]),
    "wrap": (["b0", "P1+2+3"], ["x3"], ["b5", "x4"]),
}


def _assert_window_names(
    names: list[str],
    algorithm: str,
    *,
    deterministic: bool = True,
    children: bool = False,
) -> None:
    """Check what _window_stages() gave for _window_inputs() by its _names().

    Without determinism, the records before the flush may come in any order.
    With ``children``, each pack is two children, named as the pack.
    """

    def split(names: list[str]) -> list[str]:
        if not children:
            return names
        return [n for name in names for n in [name] * (2 if name[0] == "P" else 1)]

    before, flushed, after = (split(part) for part in _WINDOW_NAMES[algorithm])
    head, tail = names[: len(before)], names[len(before) :]
    if not deterministic:
        head, before = sorted(head), sorted(before)
    assert (head, tail) == (before, [*flushed, "F", *after])
