# Copyright 2026 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Branch tagging, the routing edge and the BranchAggregator, without a runner.

Mirrors ``zephon/_internal/runners/branching.py``.
"""

from __future__ import annotations

import queue
import random
import threading
import time
from collections import Counter
from dataclasses import replace
from typing import Any, cast

import pytest

from zephon._internal.branching import Router
from zephon._internal.graph import Graph
from zephon._internal.ops.delay import DelayById
from zephon._internal.runners import branching
from zephon._internal.runners.branching import (
    BRANCH_TAG,
    BranchAggregator,
    GroupHeader,
    Input,
    Part,
    RoutedGroup,
    RoutingEdge,
    Slice,
    batch_inputs,
    check_descent,
    entry_slots,
    tag_branches,
    trigger_runs,
)
from zephon.ops.children import pack_meta, spawn_child, tombstones_for_record
from zephon.types import ContributorRef, SampleBatch, SampleMeta, SampleRecord

BRANCHES = ("text", "chat")


def _kind(payload: Any) -> str:
    return payload["kind"]


def _field(record: SampleRecord, key: str) -> Any:
    return cast(dict[str, Any], record.payload)[key]


ROUTER = Router(by=_kind, branches=BRANCHES)


def _rec(
    offset: int, kind: str = "text", *, lineage: tuple[int, ...] = (), lane: int = 0
) -> SampleRecord:
    meta = SampleMeta(
        sample_id=(0, 0, offset),
        lane_id=lane,
        chunk_id=0,
        chunk_offset=offset,
        lineage=lineage,
    )
    return SampleRecord(meta=meta, payload={"kind": kind, "id": offset})


def _tombstone(offset: int, *, lane: int = 0) -> SampleRecord:
    return SampleRecord(meta=_rec(offset, lane=lane).meta.with_tombstone(), payload={})


def _flush() -> SampleRecord:
    meta = SampleMeta(
        sample_id=(0, 0, 0), lane_id=0, chunk_id=0, tags={"_flush_sentinel": True}
    )
    return SampleRecord(meta=meta, payload={})


def _child(record: SampleRecord, index: int) -> SampleRecord:
    payload = dict(cast(dict[str, Any], record.payload))
    return SampleRecord(meta=record.meta.child(index), payload=payload)


def _grandchild(offset: int) -> SampleRecord:
    """The last grandchild of base ``offset``; its parent is its closing contributor."""
    child = spawn_child(_rec(offset).meta, 1, is_last_child=True)
    meta = spawn_child(child, 0, is_last_child=True)
    return SampleRecord(meta=meta, payload={"kind": "text", "id": offset})


def _packed(offset: int) -> SampleRecord:
    """A record packed from bases ``offset`` to ``offset + 2``.

    The middle base continues in another pack, so only the outer two close.
    """
    refs = [
        ContributorRef(_rec(offset + step).meta.cursor, is_last_child=step != 1)
        for step in range(3)
    ]
    meta = pack_meta(
        _rec(offset).meta.cursor, refs, lane_id=0, component_sample_counts={0: 3}
    )
    return SampleRecord(meta=meta, payload={"kind": "text", "id": offset})


def _ids(records: list[SampleRecord]) -> list[tuple[int, tuple[int, ...]]]:
    return [(record.meta.chunk_offset, record.meta.lineage) for record in records]


class _Sink:
    """Collects what an aggregator forwards."""

    def __init__(self) -> None:
        self.batches: list[list[SampleRecord]] = []
        self.stops = 0

    def forward(self, records: list[SampleRecord]) -> None:
        self.batches.append(records)

    def stop(self) -> None:
        self.stops += 1

    @property
    def records(self) -> list[SampleRecord]:
        return [record for batch in self.batches for record in batch]


def _aggregator(
    sink: _Sink,
    *,
    deterministic: bool = True,
    branches: tuple[str, ...] = BRANCHES,
    producers: tuple[str, ...] = ("split0", *BRANCHES),
    max_open_groups: int | None = None,
    holding: tuple[str, ...] = (),
) -> BranchAggregator:
    return BranchAggregator(
        "merge0",
        branches,
        producers,
        deterministic=deterministic,
        forward=sink.forward,
        forward_stop=sink.stop,
        max_open_groups=max_open_groups,
        holding=holding,
    )


def _route(edge: RoutingEdge, records: list[SampleRecord]) -> RoutedGroup:
    (group,) = edge.route(tag_branches(records, ROUTER, "split0"))
    return group


# -- tagging ---------------------------------------------------------------


def test_tag_branches_writes_the_index_into_a_new_tags_dict() -> None:
    parent = _rec(1, "text")
    text, chat = _child(parent, 0), _child(parent, 1)
    cast(dict[str, Any], chat.payload)["kind"] = "chat"
    assert text.meta.tags is chat.meta.tags  # siblings share one dict

    tagged = tag_branches([text, chat], ROUTER, "split0")

    assert [record.meta.tags[BRANCH_TAG] for record in tagged] == [0, 1]
    assert BRANCH_TAG not in text.meta.tags
    assert tagged[0].payload is text.payload
    assert tagged[0].meta.cursor == text.meta.cursor


def test_tag_branches_skips_tombstones_and_sentinels() -> None:
    tombstone, flush = _tombstone(2), _flush()

    tagged = tag_branches([tombstone, flush], ROUTER, "split0")

    assert tagged[0] is tombstone and tagged[1] is flush


def test_tag_branches_names_the_split_when_the_router_fails() -> None:
    with pytest.raises(
        RuntimeError, match="the router of split0 failed on record"
    ) as info:
        tag_branches([_rec(1, "image")], ROUTER, "split0")

    assert isinstance(info.value.__cause__, ValueError)


def test_tag_branches_rejects_batches() -> None:
    with pytest.raises(
        TypeError, match="split0 routes single records, got SampleBatch"
    ):
        tag_branches([SampleBatch(records=(_rec(1),))], ROUTER, "split0")


# -- routing edge ------------------------------------------------------------


def test_routing_edge_cuts_a_result_into_a_header_slices_and_passthrough_parts() -> (
    None
):
    router = Router(by=_kind, branches=("text", "chat", "image"))
    edge = RoutingEdge("split0", router.branches, passthrough=("image",))
    r1, r2, r3, r4, r5 = (
        _rec(1),
        _rec(2, "image"),
        _rec(3, "chat"),
        _tombstone(4),
        _rec(5),
    )

    (group,) = edge.route(tag_branches([r1, r2, r3, r4, r5], router, "split0"))

    header = group.header
    assert header.k == 0 and header.sentinel is None
    assert header.expected == ("text", "chat", "image")
    assert header.entries == (
        Input(r1.meta.cursor, "text"),
        Input(r2.meta.cursor, "image"),
        Input(r3.meta.cursor, "chat"),
        r4,
        Input(r5.meta.cursor, "text"),
    )
    assert {name: _ids(piece.records) for name, piece in group.slices.items()} == {
        "text": [(1, ()), (5, ())],
        "chat": [(3, ())],
    }
    (part,) = group.parts
    assert (part.k, part.branch, part.index, part.count) == (0, "image", 0, 1)
    assert _ids(part.records) == [(2, ())]
    # The edge removes the index, so branch ops and J never see it.
    routed = [*group.parts[0].records]
    routed += [record for piece in group.slices.values() for record in piece.records]
    assert all(BRANCH_TAG not in record.meta.tags for record in routed)
    assert r1.meta.tags == {}  # the input's own tags were never touched


def test_routing_edge_numbers_groups_and_gives_each_sentinel_its_own() -> None:
    edge = RoutingEdge("split0", BRANCHES)
    flush = _flush()

    groups = edge.route(
        tag_branches([_rec(1), flush, _rec(2, "chat")], ROUTER, "split0")
    )
    (later,) = edge.route(tag_branches([_rec(3)], ROUTER, "split0"))

    assert [group.header.k for group in groups] == [0, 1, 2]
    assert later.header.k == 3
    sentinel = groups[1]
    assert sentinel.header.sentinel is flush
    assert sentinel.header.expected == BRANCHES
    assert {name: piece.records for name, piece in sentinel.slices.items()} == {
        "text": [flush],
        "chat": [flush],
    }


def _cut(groups: list[RoutedGroup]) -> list[list[tuple[int, ...] | int]]:
    """Each group's inputs: a data record's offset, or a tombstone's as a 1-tuple.

    A sentinel group is an empty list.
    """
    return [
        [
            (entry.meta.chunk_offset,)
            if isinstance(entry, SampleRecord)
            else entry.cursor.chunk_offset
            for entry in group.header.entries
        ]
        for group in groups
    ]


def test_routing_edge_cuts_a_group_where_the_lane_changes() -> None:
    edge = RoutingEdge("split0", BRANCHES)
    records = [
        _rec(1),
        _rec(2, "chat"),
        _rec(3, lane=1),
        _rec(4, "chat", lane=1),
        _rec(5),
    ]

    groups = edge.route(tag_branches(records, ROUTER, "split0"))

    assert [group.header.k for group in groups] == [0, 1, 2]
    assert _cut(groups) == [[1, 2], [3, 4], [5]]
    for group in groups:
        lanes = {
            record.meta.lane_id
            for piece in group.slices.values()
            for record in piece.records
        }
        assert len(lanes) == 1
    assert [group.header.expected for group in groups] == [
        BRANCHES,
        BRANCHES,
        ("text",),
    ]


def test_routing_edge_keeps_tombstones_in_the_group_they_fall_in() -> None:
    # A tombstone goes to no branch op, so its lane neither cuts a group nor
    # sets one: the leading lane-1 tombstone joins lane 0's group, and so does
    # the one between lane 0's records. Only record 5 starts a new group.
    edge = RoutingEdge("split0", BRANCHES)
    records = [
        _tombstone(0, lane=1),
        _rec(1),
        _tombstone(2, lane=1),
        _rec(3, "chat"),
        _tombstone(4),
        _rec(5, lane=1),
    ]

    groups = edge.route(tag_branches(records, ROUTER, "split0"))

    assert _cut(groups) == [[(0,), 1, (2,), 3, (4,)], [5]]


def test_routing_edge_tombstones_alone_make_one_group() -> None:
    edge = RoutingEdge("split0", BRANCHES)

    groups = edge.route([_tombstone(0), _tombstone(1, lane=1)])

    assert _cut(groups) == [[(0,), (1,)]]
    assert groups[0].header.expected == ()


def test_routing_edge_starts_a_lane_afresh_after_a_sentinel() -> None:
    # Record 2 follows the flush on another lane than record 1: it starts a
    # group, and no empty group comes between.
    edge = RoutingEdge("split0", BRANCHES)
    flush = _flush()
    records = [_rec(1), flush, _rec(2, lane=1), _rec(3, "chat", lane=1), _rec(4)]

    groups = edge.route(tag_branches(records, ROUTER, "split0"))

    assert [group.header.k for group in groups] == [0, 1, 2, 3]
    assert [group.header.sentinel for group in groups] == [None, flush, None, None]
    assert _cut(groups) == [[1], [], [2, 3], [4]]


def _by_lane(records: list[SampleRecord]) -> list[SampleRecord]:
    """What a forced flush of a lane-keyed accumulator gives: lane by lane."""
    lanes: dict[int, list[SampleRecord]] = {}
    for record in records:
        lanes.setdefault(record.meta.lane_id, []).append(record)
    return [record for lane in lanes.values() for record in lane]


def test_aggregator_rebuilds_groups_a_lane_batching_op_returned() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink)
    edge = RoutingEdge("split0", BRANCHES)
    records = [_rec(0), _rec(1, lane=1), _rec(2), _rec(3, "chat", lane=1)]
    # As one slice, the text op would return record 2 before record 1.
    assert _ids(_by_lane(records[:3])) == [(0, ()), (2, ()), (1, ())]

    for group in edge.route(tag_branches(records, ROUTER, "split0")):
        aggregator.register(group.header)
        for branch, piece in group.slices.items():
            aggregator.put(Part(piece.k, branch, 0, 1, _by_lane(piece.records)))

    assert _ids(sink.records) == [(offset, ()) for offset in range(4)]


def test_routing_edge_needs_a_branch_index_on_every_data_record() -> None:
    edge = RoutingEdge("split0", BRANCHES)

    with pytest.raises(RuntimeError, match="reached split0 with branch index None"):
        edge.route([_rec(1)])


def test_routing_edge_rejects_batches() -> None:
    with pytest.raises(
        TypeError, match="split0 routes single records, got SampleBatch"
    ):
        RoutingEdge("split0", BRANCHES).route([SampleBatch(records=(_rec(1),))])


def test_routing_edge_for_merge_treats_branches_read_from_the_split_as_passthrough() -> (
    None
):
    graph = Graph()
    split = graph.add_split("split0", graph.add("u", DelayById()), ROUTER)
    chat = graph.add("chat", DelayById(), split)
    merge = graph.add_merge("merge0", split, {"text": split, "chat": chat})

    group = _route(RoutingEdge.for_merge(merge), [_rec(1), _rec(2, "chat")])

    assert list(group.slices) == ["chat"]
    assert [part.branch for part in group.parts] == ["text"]


def test_routing_edge_rejects_unknown_passthrough_branches() -> None:
    with pytest.raises(ValueError, match=r"passthrough branches \['image'\]"):
        RoutingEdge("split0", BRANCHES, passthrough=("image",))


# -- aggregator: rebuilding ------------------------------------------------


def test_aggregator_rebuilds_the_worked_example_in_input_order() -> None:
    # Group 7 of the design doc: text splits r3 in two, chat passes records on.
    sink = _Sink()
    aggregator = _aggregator(sink)
    edge = RoutingEdge("split0", BRANCHES)
    r1, r2, r3, r4, r5, r6 = (
        _rec(1),
        _rec(2, "chat"),
        _rec(3),
        _tombstone(4),
        _rec(5, "chat"),
        _rec(6),
    )
    group = _route(edge, [r1, r2, r3, r4, r5, r6])
    text_in = group.slices["text"].records
    text_out = [text_in[0], _child(text_in[1], 0), _child(text_in[1], 1), text_in[2]]

    aggregator.register(group.header)
    aggregator.put(Part(0, "chat", 0, 1, group.slices["chat"].records))
    aggregator.put(Part(0, "text", 1, 2, text_out[2:]))
    assert sink.batches == []
    aggregator.put(Part(0, "text", 0, 2, text_out[:2]))

    assert _ids(sink.records) == [
        (1, ()),
        (2, ()),
        (3, (0,)),
        (3, (1,)),
        (4, ()),
        (5, ()),
        (6, ()),
    ]
    assert sink.records[4] is r4
    assert all(BRANCH_TAG not in record.meta.tags for record in sink.records)


def test_aggregator_keeps_a_branch_drop_in_place() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink)
    group = _route(RoutingEdge("split0", BRANCHES), [_rec(1), _rec(2, "chat"), _rec(3)])
    first, third = group.slices["text"].records
    dropped = SampleRecord(meta=first.meta.with_tombstone(), payload={})

    aggregator.register(group.header)
    aggregator.put(Part(0, "text", 0, 1, [dropped, third]))
    aggregator.put(Part(0, "chat", 0, 1, group.slices["chat"].records))

    assert _ids(sink.records) == [(1, ()), (2, ()), (3, ())]
    assert sink.records[0].meta.tombstone
    assert BRANCH_TAG not in sink.records[0].meta.tags


@pytest.mark.parametrize(
    ("make", "closers"),
    [(_grandchild, [(20, (1,))]), (_packed, [(20, ()), (22, ())])],
    ids=["grandchild", "packed-record"],
)
def test_aggregator_keeps_a_dropped_record_whose_tombstones_are_not_its_children(
    make: Any, closers: list[tuple[int, tuple[int, ...]]]
) -> None:
    # Dropping a record emits a tombstone per closing contributor. For these
    # records some of those are neither the record's cursor nor its children.
    sink = _Sink()
    aggregator = _aggregator(sink)
    dropped = make(20)
    group = _route(
        RoutingEdge("split0", BRANCHES), [_rec(1), dropped, _rec(30, "chat")]
    )
    (_, entry, _) = group.header.entries
    assert isinstance(entry, Input)
    assert [(c.chunk_offset, c.lineage) for c in entry.closers] == closers
    first, routed = group.slices["text"].records
    tombstones = tombstones_for_record(routed)

    aggregator.register(group.header)
    aggregator.put(Part(0, "text", 0, 1, [first, *tombstones]))
    aggregator.put(Part(0, "chat", 0, 1, group.slices["chat"].records))

    assert _ids(sink.records) == [(1, ()), *closers, (30, ())]
    assert all(record.meta.tombstone for record in sink.records[1:-1])


@pytest.mark.parametrize(
    ("make", "output", "stray"),
    [
        (
            _grandchild,
            # The parent's cursor, but a live record rather than a tombstone.
            lambda record: replace(record.meta, lineage=(1,)),
            r"chunk_offset=20, sample_id=\(0, 0, 20\), lineage=\(1,\)\)",
        ),
        (
            _packed,
            # The middle base does not close in this pack.
            lambda record: _tombstone(21).meta,
            r"chunk_offset=21, sample_id=\(0, 0, 21\), lineage=\(\)\)",
        ),
    ],
    ids=["live-record-at-a-closer", "tombstone-for-a-base-it-does-not-close"],
)
def test_aggregator_accepts_only_tombstones_for_closing_contributors(
    make: Any, output: Any, stray: str
) -> None:
    sink = _Sink()
    aggregator = _aggregator(sink, branches=("text",), producers=("split0", "text"))
    group = _route(RoutingEdge("split0", ("text",)), [make(20)])
    (routed,) = group.slices["text"].records
    aggregator.register(group.header)

    with pytest.raises(RuntimeError, match=rf"returned record SampleCursor\(.*{stray}"):
        aggregator.put(
            Part(0, "text", 0, 1, [SampleRecord(meta=output(routed), payload={})])
        )


def _sentinel_like(record: SampleRecord) -> SampleRecord:
    """A flush sentinel with ``record``'s cursor, so it looks like its output."""
    return SampleRecord(
        meta=replace(record.meta, tags={"_flush_sentinel": True}), payload={}
    )


@pytest.mark.parametrize(
    ("outputs", "stray"),
    [
        (lambda a, b: [a, _rec(99), b], 99),
        (lambda a, b: [b, a], 1),
        (lambda a, b: [_sentinel_like(a), a, b], 1),
    ],
    ids=["unknown-record", "reordered", "sentinel-in-a-data-part"],
)
def test_aggregator_raises_on_output_that_matches_no_input(
    outputs: Any, stray: int
) -> None:
    sink = _Sink()
    aggregator = _aggregator(sink, branches=("text",), producers=("split0", "text"))
    edge = RoutingEdge("split0", ("text",))
    group = _route(edge, [_rec(1), _rec(3)])
    aggregator.register(group.header)

    returned = outputs(*group.slices["text"].records)

    stray_cursor = rf"SampleCursor\(chunk_id=0, chunk_offset={stray},"
    with pytest.raises(
        RuntimeError, match=rf"branch 'text' returned record {stray_cursor}"
    ):
        aggregator.put(Part(0, "text", 0, 1, returned))


def test_aggregator_forwards_nothing_for_a_group_whose_records_all_dropped() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink, branches=("text",), producers=("split0", "text"))
    edge = RoutingEdge("split0", ("text",))
    first, second = _route(edge, [_rec(1)]), _route(edge, [_rec(2)])
    aggregator.register(first.header)
    aggregator.register(second.header)

    aggregator.put(Part(0, "text", 0, 1, []))
    assert sink.batches == []
    aggregator.put(Part(1, "text", 0, 1, second.slices["text"].records))

    assert [_ids(batch) for batch in sink.batches] == [[(2, ())]]
    assert aggregator.open_groups == 0


def test_aggregator_forwards_a_group_without_parts_at_register() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink)
    tombstone = _tombstone(1)

    aggregator.register(GroupHeader(0, (tombstone,), ()))

    assert sink.batches == [[tombstone]]


# -- aggregator: release order ---------------------------------------------


def _two_text_groups(aggregator: BranchAggregator) -> list[RoutedGroup]:
    edge = RoutingEdge("split0", BRANCHES)
    groups = [_route(edge, [_rec(1)]), _route(edge, [_rec(2)])]
    for group in groups:
        aggregator.register(group.header)
    return groups


def _finish(aggregator: BranchAggregator, group: RoutedGroup) -> None:
    for name, piece in group.slices.items():
        aggregator.put(Part(group.header.k, name, 0, 1, piece.records))


def test_aggregator_releases_groups_in_k_order_when_deterministic() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink)
    first, second = _two_text_groups(aggregator)

    _finish(aggregator, second)
    assert sink.batches == []
    _finish(aggregator, first)

    assert [_ids(batch) for batch in sink.batches] == [[(1, ())], [(2, ())]]


def test_aggregator_releases_complete_groups_first_when_not_deterministic() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink, deterministic=False)
    first, second = _two_text_groups(aggregator)

    _finish(aggregator, second)
    assert [_ids(batch) for batch in sink.batches] == [[(2, ())]]
    _finish(aggregator, first)

    assert [_ids(batch) for batch in sink.batches] == [[(2, ())], [(1, ())]]


def test_sentinel_group_waits_for_earlier_groups_and_holds_later_ones() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink, deterministic=False)
    edge = RoutingEdge("split0", BRANCHES)
    flush = _flush()
    before, sentinel, after = edge.route(
        tag_branches([_rec(1), flush, _rec(2)], ROUTER, "split0")
    )
    for group in (before, sentinel, after):
        aggregator.register(group.header)

    _finish(aggregator, after)
    _finish(aggregator, sentinel)
    assert sink.batches == []
    _finish(aggregator, before)

    assert sink.batches[1] == [flush]
    assert [_ids(batch) for batch in sink.batches] == [[(1, ())], [(0, ())], [(2, ())]]


def test_sentinel_group_releases_one_copy_of_the_sentinel() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink)
    flush = _flush()
    (group,) = RoutingEdge("split0", BRANCHES).route([flush])
    aggregator.register(group.header)

    aggregator.put(Part(0, "text", 0, 1, [flush]))
    aggregator.put(Part(0, "chat", 0, 1, [flush]))

    assert sink.batches == [[flush]]


def test_sentinel_group_rejects_data_in_a_part() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink, branches=("text",), producers=("split0", "text"))
    (group,) = RoutingEdge("split0", ("text",)).route([_flush()])
    aggregator.register(group.header)

    with pytest.raises(RuntimeError, match="for sentinel group 0"):
        aggregator.put(Part(0, "text", 0, 1, [_rec(1)]))


# -- aggregator: stops and errors ------------------------------------------


def test_aggregator_sends_one_stop_after_every_producer_and_group() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink)
    group = _route(RoutingEdge("split0", BRANCHES), [_rec(1), _rec(2, "chat")])
    aggregator.register(group.header)
    aggregator.put(Part(0, "text", 0, 1, group.slices["text"].records))

    aggregator.stop("split0")
    aggregator.stop("text")
    aggregator.put(Part(0, "chat", 0, 1, group.slices["chat"].records))
    assert sink.stops == 0 and len(sink.batches) == 1
    aggregator.stop("chat")

    assert sink.stops == 1 and aggregator.open_groups == 0


def test_aggregator_rejects_repeated_producers() -> None:
    with pytest.raises(
        ValueError,
        match=r"merge0: producers must be unique: \['split0', 'text', 'text'\]",
    ):
        _aggregator(_Sink(), producers=("split0", "text", "text"))


def test_aggregator_rejects_bad_stops() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink)
    aggregator.register(_route(RoutingEdge("split0", BRANCHES), [_rec(1)]).header)

    with pytest.raises(ValueError, match="'other' is not a producer"):
        aggregator.stop("other")
    aggregator.stop("split0")
    with pytest.raises(RuntimeError, match="'split0' stopped twice"):
        aggregator.stop("split0")
    aggregator.stop("chat")
    with pytest.raises(RuntimeError, match=r"groups \[0\] still miss parts"):
        aggregator.stop("text")


def test_aggregator_rejects_bad_deposits() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink)
    edge = RoutingEdge("split0", BRANCHES)
    first = _route(edge, [_rec(1)])
    records = first.slices["text"].records

    with pytest.raises(
        RuntimeError, match="got the header of group 1, expected group 0"
    ):
        aggregator.register(_route(edge, [_rec(2)]).header)
    with pytest.raises(
        RuntimeError, match=r"merge0: group 0 expects unknown branches \['image'\]"
    ):
        aggregator.register(GroupHeader(0, (), ("image",)))
    aggregator.register(first.header)
    with pytest.raises(RuntimeError, match="group 5, which is not open"):
        aggregator.put(Part(5, "text", 0, 1, records))
    with pytest.raises(
        RuntimeError, match="group 0 expects no part from branch 'chat'"
    ):
        aggregator.put(Part(0, "chat", 0, 1, records))
    aggregator.put(Part(0, "text", 0, 2, records))
    with pytest.raises(RuntimeError, match="piece 0 of group 0 twice"):
        aggregator.put(Part(0, "text", 0, 2, records))
    with pytest.raises(RuntimeError, match="which has 2 pieces"):
        aggregator.put(Part(0, "text", 1, 3, records))


@pytest.mark.parametrize(("index", "count"), [(0, 0), (-1, 1), (1, 1)])
def test_a_rejected_piece_changes_nothing(index: int, count: int) -> None:
    sink = _Sink()
    aggregator = _aggregator(sink)
    group = _route(RoutingEdge("split0", BRANCHES), [_rec(1)])
    records = group.slices["text"].records
    aggregator.register(group.header)

    with pytest.raises(
        RuntimeError, match=f"sent piece {index} of {count} for group 0"
    ):
        aggregator.put(Part(0, "text", index, count, records))
    assert sink.batches == []
    aggregator.put(Part(0, "text", 0, 1, records))

    assert [_ids(batch) for batch in sink.batches] == [[(1, ())]]


def test_abort_drops_open_groups_and_still_stops_once() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink)
    group = _route(RoutingEdge("split0", BRANCHES), [_rec(1)])
    aggregator.register(group.header)

    aggregator.abort()
    aggregator.put(Part(0, "text", 0, 1, group.slices["text"].records))
    aggregator.register(GroupHeader(1, (_tombstone(2),), ()))
    for producer in ("split0", *BRANCHES):
        aggregator.stop(producer)

    assert sink.batches == [] and sink.stops == 1 and aggregator.open_groups == 0


def test_abort_after_a_last_stop_that_raised_sends_the_stop_once() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink)
    aggregator.register(_route(RoutingEdge("split0", BRANCHES), [_rec(1)]).header)
    aggregator.stop("split0")
    aggregator.stop("chat")
    with pytest.raises(RuntimeError, match=r"groups \[0\] still miss parts"):
        aggregator.stop("text")
    with pytest.raises(RuntimeError, match="'text' stopped twice"):
        aggregator.stop("text")
    assert sink.stops == 0

    aggregator.abort()
    aggregator.abort()

    assert sink.batches == [] and sink.stops == 1 and aggregator.open_groups == 0


def test_abort_stops_an_emitter_forwarding_groups_it_took() -> None:
    entered, release = threading.Event(), threading.Event()
    forwarded: list[list[SampleRecord]] = []
    stops: list[None] = []

    def forward(records: list[SampleRecord]) -> None:
        if not entered.is_set():
            entered.set()
            release.wait(timeout=10)
        forwarded.append(records)

    aggregator = BranchAggregator(
        "merge0",
        BRANCHES,
        ("split0", *BRANCHES),
        deterministic=True,
        forward=forward,
        forward_stop=lambda: stops.append(None),
    )
    edge = RoutingEdge("split0", BRANCHES)
    groups = [_route(edge, [_rec(offset)]) for offset in (1, 2, 3)]
    for group in groups:
        aggregator.register(group.header)
    for group in groups[:0:-1]:
        _finish(aggregator, group)
    # Finishing group 0 releases all three; the emitter blocks on the first.
    emitter = threading.Thread(target=_finish, args=(aggregator, groups[0]))
    emitter.start()
    assert entered.wait(timeout=5)
    for producer in ("split0", *BRANCHES):
        aggregator.stop(producer)

    # The emitter is busy, so it, not abort(), sends the stop it owes.
    aggregator.abort()
    assert stops == []
    release.set()
    emitter.join(timeout=5)

    assert not emitter.is_alive()
    assert [_ids(batch) for batch in forwarded] == [[(1, ())]]
    assert len(stops) == 1


def test_a_deposit_does_not_wait_for_a_blocked_forward() -> None:
    entered, release = threading.Event(), threading.Event()
    forwarded: list[list[SampleRecord]] = []

    def forward(records: list[SampleRecord]) -> None:
        if not entered.is_set():
            entered.set()
            release.wait(timeout=10)
        forwarded.append(records)

    aggregator = BranchAggregator(
        "merge0",
        BRANCHES,
        ("split0", *BRANCHES),
        deterministic=True,
        forward=forward,
        forward_stop=lambda: None,
    )
    first, second = _tombstone(1), _tombstone(2)
    emitter = threading.Thread(
        target=aggregator.register, args=(GroupHeader(0, (first,), ()),)
    )
    emitter.start()
    assert entered.wait(timeout=5)  # the emitter is stuck forwarding group 0

    depositor = threading.Thread(
        target=aggregator.register, args=(GroupHeader(1, (second,), ()),)
    )
    depositor.start()
    depositor.join(timeout=5)
    assert not depositor.is_alive()
    assert forwarded == []
    release.set()
    emitter.join(timeout=5)

    assert forwarded == [[first], [second]]


# -- aggregator: open-group window -----------------------------------------


def test_wait_for_room_holds_while_the_window_is_full() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink, max_open_groups=2)
    first, second = _two_text_groups(aggregator)

    assert not aggregator.wait_for_room(lambda: True)
    # Complete, but held behind the first group: still open.
    _finish(aggregator, second)
    assert not aggregator.wait_for_room(lambda: True)
    _finish(aggregator, first)

    assert aggregator.wait_for_room(lambda: True)
    assert len(sink.batches) == 2


def test_wait_for_room_never_holds_without_a_window() -> None:
    aggregator = _aggregator(_Sink())
    _two_text_groups(aggregator)

    assert aggregator.wait_for_room(lambda: True)


@pytest.mark.parametrize("leave", ["forwarded", "aborted"])
def test_wait_for_room_wakes_when_a_group_leaves(leave: str) -> None:
    sink = _Sink()
    aggregator = _aggregator(sink, max_open_groups=1)
    group = _route(RoutingEdge("split0", BRANCHES), [_rec(1)])
    aggregator.register(group.header)
    waited: list[bool] = []
    # A poll this long means only the group leaving can end the wait in time.
    waiter = threading.Thread(
        target=lambda: waited.append(aggregator.wait_for_room(lambda: False, poll_s=30))
    )
    waiter.start()
    time.sleep(0.05)
    assert waiter.is_alive()

    if leave == "forwarded":
        _finish(aggregator, group)
    else:
        aggregator.abort()
    waiter.join(5)

    assert waited == [True]


def test_aggregator_rejects_a_window_below_one() -> None:
    with pytest.raises(ValueError, match="max_open_groups must be at least 1, got 0"):
        _aggregator(_Sink(), max_open_groups=0)


# -- holding branches ------------------------------------------------------


def _pair(records: list[SampleRecord]) -> SampleRecord:
    """Records merged into one, as a holding op releases them.

    Its cursor is the first record's child 9, so _ids() gives (offset, (9,)).
    """
    refs = [ref for record in records for ref in record.meta.contribution_refs()]
    meta = pack_meta(
        records[0].meta.cursor.child(9),
        refs,
        lane_id=0,
        component_sample_counts={0: len(records)},
    )
    return SampleRecord(meta=meta, payload={"kind": "pair"})


def test_holding_branch_output_goes_where_the_input_that_released_it_was() -> None:
    # Groups (t0 c1 t2) and (t3 c4), then a flush. Text holds pairs: t3
    # releases the pair of t0 and t2, and the flush releases t3.
    sink = _Sink()
    aggregator = _aggregator(sink, holding=("text",))
    edge = RoutingEdge("split0", BRANCHES)
    first = _route(edge, [_rec(0), _rec(1, "chat"), _rec(2)])
    second = _route(edge, [_rec(3), _rec(4, "chat")])
    flush = _flush()
    (sentinel,) = edge.route([flush])
    for group in (first, second, sentinel):
        aggregator.register(group.header)
    t0, t2 = first.slices["text"].records
    (t3,) = second.slices["text"].records

    aggregator.put(Part(0, "text", 0, 1, []))
    aggregator.put(Part(0, "chat", 0, 1, first.slices["chat"].records))
    aggregator.put(Part(1, "chat", 0, 1, second.slices["chat"].records))
    assert [_ids(batch) for batch in sink.batches] == [[(1, ())]]
    aggregator.put(Part(1, "text", 0, 1, [_pair([t0, t2])], trigger=0))
    aggregator.put(Part(2, "chat", 0, 1, [flush]))
    aggregator.put(Part(2, "text", 0, 1, [_pair([t3]), flush]))

    assert [_ids(batch) for batch in sink.batches] == [
        [(1, ())],
        [(0, (9,)), (4, ())],
        [(3, (9,)), (0, ())],
    ]
    assert sink.records[-1] is flush


def test_holding_branch_pieces_of_one_trigger_keep_their_push_order() -> None:
    # One push released two batches, and the next input two more; the pieces
    # come back in any order.
    sink = _Sink()
    aggregator = _aggregator(sink, holding=("text",))
    group = _route(RoutingEdge("split0", BRANCHES), [_rec(1), _rec(2, "chat"), _rec(3)])
    aggregator.register(group.header)
    first, third = group.slices["text"].records
    released = [_pair([first]), _pair([_rec(5)]), _pair([third]), _pair([_rec(7)])]

    for index in (3, 1, 0):
        trigger = 0 if index < 2 else 2
        aggregator.put(Part(0, "text", index, 4, [released[index]], trigger=trigger))
    aggregator.put(Part(0, "chat", 0, 1, group.slices["chat"].records))
    assert sink.batches == []
    aggregator.put(Part(0, "text", 2, 4, [released[2]], trigger=2))

    assert _ids(sink.records) == [(1, (9,)), (5, (9,)), (2, ()), (3, (9,)), (7, (9,))]


@pytest.mark.parametrize("deterministic", [True, False])
def test_close_group_goes_out_after_every_other_group(deterministic: bool) -> None:
    sink = _Sink()
    aggregator = _aggregator(sink, deterministic=deterministic, holding=("text",))
    edge = RoutingEdge("split0", BRANCHES)
    first = _route(edge, [_rec(1, "chat")])
    second = _route(edge, [_rec(2)])
    close = edge.close(("text",))
    for header in (first.header, second.header, close):
        aggregator.register(header)
    (r2,) = second.slices["text"].records

    aggregator.put(Part(close.k, "text", 0, 1, [_pair([r2])]))
    aggregator.put(Part(1, "text", 0, 1, []))
    assert sink.batches == []
    aggregator.put(Part(0, "chat", 0, 1, first.slices["chat"].records))

    assert close == GroupHeader(2, (), ("text",), close=True)
    assert close.barrier
    assert [_ids(batch) for batch in sink.batches] == [[(1, ())], [(2, (9,))]]
    assert aggregator.open_groups == 0


def test_close_group_holds_only_holding_branches_in_router_order() -> None:
    edge = RoutingEdge("split0", ("text", "chat", "image"))

    assert edge.close(("image", "text")).expected == ("text", "image")
    assert edge.close(()) == GroupHeader(1, (), (), close=True)


def test_sentinel_group_puts_each_holding_branch_s_records_in_branch_order() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink, holding=BRANCHES)
    flush = _flush()
    (group,) = RoutingEdge("split0", BRANCHES).route([flush])
    aggregator.register(group.header)

    aggregator.put(Part(0, "chat", 1, 2, [flush]))
    aggregator.put(Part(0, "chat", 0, 2, [_pair([_rec(2, "chat")])]))
    aggregator.put(Part(0, "text", 0, 1, [_pair([_rec(1)]), flush]))

    assert [_ids(batch) for batch in sink.batches] == [[(1, (9,)), (2, (9,)), (0, ())]]
    assert sink.records[-1] is flush


def test_sentinel_group_still_rejects_data_from_a_record_local_branch() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink, holding=("text",))
    flush = _flush()
    (group,) = RoutingEdge("split0", BRANCHES).route([flush])
    aggregator.register(group.header)
    aggregator.put(Part(0, "text", 0, 1, [_pair([_rec(1)]), flush]))

    with pytest.raises(RuntimeError, match="returned record .* for sentinel group 0"):
        aggregator.put(Part(0, "chat", 0, 1, [_rec(2, "chat"), flush]))


@pytest.mark.parametrize(
    ("branch", "trigger", "match"),
    [
        ("chat", 1, "only a holding branch's pieces of a data group have one"),
        ("text", None, "with trigger None, not an index of its 3 entries"),
        ("text", 3, "with trigger 3, not an index of its 3 entries"),
        ("text", -1, "with trigger -1, not an index of its 3 entries"),
        ("text", 1, "triggered by entry 1, which is not one of its inputs"),
    ],
    ids=["record-local", "none", "past-the-end", "negative", "other-branch"],
)
def test_aggregator_rejects_a_trigger_that_does_not_fit(
    branch: str, trigger: int | None, match: str
) -> None:
    sink = _Sink()
    aggregator = _aggregator(sink, holding=("text",))
    group = _route(RoutingEdge("split0", BRANCHES), [_rec(0), _rec(1, "chat"), _rec(2)])
    aggregator.register(group.header)
    t0, _ = group.slices["text"].records

    with pytest.raises(RuntimeError, match=match):
        aggregator.put(Part(0, branch, 0, 2, [_pair([t0])], trigger=trigger))

    # A rejected piece changes nothing, not even the piece count it claimed.
    aggregator.put(Part(0, "text", 0, 1, [_pair([t0])], trigger=0))
    aggregator.put(Part(0, "chat", 0, 1, group.slices["chat"].records))
    assert _ids(sink.records) == [(0, (9,)), (1, ())]


def test_aggregator_rejects_a_trigger_in_a_sentinel_group() -> None:
    aggregator = _aggregator(_Sink(), holding=("text",))
    flush = _flush()
    (group,) = RoutingEdge("split0", BRANCHES).route([flush])
    aggregator.register(group.header)

    with pytest.raises(RuntimeError, match="only a holding branch's pieces of a data"):
        aggregator.put(Part(0, "text", 0, 1, [flush], trigger=0))


def test_aggregator_rejects_a_batch_from_a_holding_branch() -> None:
    aggregator = _aggregator(_Sink(), holding=("text",))
    group = _route(RoutingEdge("split0", BRANCHES), [_rec(0)])
    aggregator.register(group.header)
    batch = SampleBatch(records=(_rec(0),))

    with pytest.raises(TypeError, match="holding branch 'text' returned a SampleBatch"):
        aggregator.put(Part(0, "text", 0, 1, [cast(Any, batch)], trigger=0))


def test_aggregator_rejects_a_close_group_for_a_branch_that_holds_nothing() -> None:
    aggregator = _aggregator(_Sink(), holding=("text",))

    with pytest.raises(
        RuntimeError, match=r"close group 0 expects branches \['chat'\]"
    ):
        aggregator.register(GroupHeader(0, (), ("text", "chat"), close=True))


def test_aggregator_rejects_holding_branches_it_does_not_have() -> None:
    with pytest.raises(ValueError, match=r"holding branches \['image'\] are not"):
        _aggregator(_Sink(), holding=("image",))


def test_routing_edge_gives_each_slice_the_group_s_entries() -> None:
    edge = RoutingEdge("split0", BRANCHES)
    packed = _packed(20)
    group = _route(edge, [_rec(1), _tombstone(2), packed, _rec(3, "chat")])

    text, _, entry, chat = group.header.entries
    assert isinstance(text, Input) and isinstance(entry, Input)
    assert entry.contributors == packed.meta.contribution_cursors()
    assert text.contributors == ()
    assert all(piece.entries == group.header.entries for piece in group.slices.values())
    (sentinel,) = edge.route([_flush()])
    assert sentinel.slices["text"].entries == ()


def test_entry_slots_puts_children_and_tombstones_at_their_input() -> None:
    group = _route(
        RoutingEdge("split0", BRANCHES),
        [_rec(1), _rec(2, "chat"), _tombstone(3), _rec(4), _grandchild(5), _rec(6)],
    )
    r1, r4, r5, r6 = group.slices["text"].records
    dropped = tombstones_for_record(r5)
    records = [r1, _child(r4, 0), _child(r4, 1), *dropped, _child(r6, 0)]

    slots = entry_slots(records, group.header.entries, "text", "text_1")

    assert slots == [0, 3, 3, *[4] * len(dropped), 5]


@pytest.mark.parametrize(
    ("records", "match"),
    [
        (lambda r1, r4: [r4, r1], "got record .* which is not one of its branch's"),
        (lambda r1, r4: [_rec(9)], "got record .* which is not one of its branch's"),
        (lambda r1, r4: [_rec(2, "chat")], "which is not one of its branch's inputs"),
        (lambda r1, r4: [_pair([r1, r4])], "branch ops must be record-local"),
    ],
    ids=["out-of-order", "unknown", "other-branch", "merged"],
)
def test_entry_slots_rejects_what_record_local_ops_cannot_return(
    records: Any, match: str
) -> None:
    group = _route(RoutingEdge("split0", BRANCHES), [_rec(1), _rec(2, "chat"), _rec(4)])
    r1, r4 = group.slices["text"].records

    with pytest.raises(RuntimeError, match=match):
        entry_slots(records(r1, r4), group.header.entries, "text", "text_1")


def test_input_describes_a_record_by_its_contributors() -> None:
    packed = _packed(20)

    assert Input.of(_rec(1), "text") == Input(_rec(1).meta.cursor, "text")
    assert Input.of(packed, "text") == Input(
        packed.meta.cursor,
        "text",
        closers=(_rec(20).meta.cursor, _rec(22).meta.cursor),
        contributors=packed.meta.contribution_cursors(),
    )


def test_trigger_runs_cut_a_slice_where_the_trigger_changes() -> None:
    records = [_rec(offset) for offset in range(5)]

    runs = trigger_runs(records, [2, 2, 4, 6, 6])

    assert [(trigger, _ids(run)) for trigger, run in runs] == [
        (2, [(0, ()), (1, ())]),
        (4, [(2, ())]),
        (6, [(3, ()), (4, ())]),
    ]
    assert trigger_runs([], []) == []
    # A sentinel or close group's records share no trigger.
    assert [len(run) for _, run in trigger_runs(records, [None] * 5)] == [5]


def test_trigger_runs_cut_a_close_flush_where_the_lane_changes() -> None:
    # The close group takes what every lane still holds, with no trigger. A
    # run of each lane is flushed apart, so no lane's batch overtakes another's.
    lanes = [0, 1, 1, 0]
    records = [_rec(offset, lane=lane) for offset, lane in enumerate(lanes)]

    runs = trigger_runs(records, [None] * 4)

    assert [_ids(run) for _, run in runs] == [
        [(0, ())],
        [(1, ()), (2, ())],
        [(3, ())],
    ]


def _packs() -> list[SampleRecord]:
    """Two packs a holding op released, and a tombstone it passed on."""
    return [_pair([_rec(1), _rec(3)]), _pair([_rec(4)]), _tombstone(5)]


def test_batch_inputs_leave_out_a_flush() -> None:
    first, second, dropped = _packs()

    inputs = batch_inputs([first, second, dropped, _flush()], "text")

    assert inputs == tuple(Input.of(r, "text") for r in (first, second, dropped))


def test_check_descent_lets_record_local_outputs_of_packs_pass() -> None:
    first, second, dropped = _packs()
    children = [
        SampleRecord(
            meta=spawn_child(first.meta, index, is_last_child=index == 1),
            payload=first.payload,
        )
        for index in range(2)
    ]
    # Children of the first pack, the second pack's tombstones (it was
    # dropped), the tombstone the holding op passed on, and a flush.
    outputs = [*children, *tombstones_for_record(second), dropped, _flush()]

    check_descent(outputs, batch_inputs(_packs(), "text"), "text", "after")


@pytest.mark.parametrize(
    ("outputs", "match"),
    [
        (
            lambda first, second: [_pair([first, second])],
            "takes contributor .* from another input",
        ),
        (
            lambda first, second: [second, first],
            "which is not one of its inputs",
        ),
        (lambda first, second: [_rec(9)], "which is not one of its inputs"),
    ],
    ids=["merged", "out-of-order", "unknown"],
)
def test_check_descent_refuses_what_a_record_local_op_cannot_return(
    outputs: Any, match: str
) -> None:
    first, second, _ = _packs()

    inputs = batch_inputs([first, second], "text")

    with pytest.raises(RuntimeError, match=match) as raised:
        check_descent(outputs(first, second), inputs, "text", "after")

    assert "branch ops must be record-local" in str(raised.value)


def _count_lookups(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Note how many contributors each input lookup built from here on has."""
    built: list[int] = []
    init = branching._Lookup.__init__

    def counting(
        self: Any, closers: tuple[Any, ...], contributors: tuple[Any, ...]
    ) -> None:
        built.append(len(contributors))
        init(self, closers, contributors)

    monkeypatch.setattr(branching._Lookup, "__init__", counting)
    return built


def _big_pack(size: int) -> SampleRecord:
    """A text record packed from ``size`` bases, each of which it closes."""
    pack = _pair([_rec(offset) for offset in range(size)])
    return SampleRecord(meta=pack.meta, payload={"kind": "text", "id": 0})


def test_check_descent_builds_a_dropped_pack_s_lookup_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Dropping a pack makes a tombstone per contributor. Each is matched
    # against the pack's closers and contributor counts, built once, so the
    # check takes time linear in the pack's size, not quadratic.
    built = _count_lookups(monkeypatch)
    pack = _big_pack(512)

    check_descent(
        tombstones_for_record(pack), batch_inputs([pack], "text"), "text", "after"
    )

    assert built == [512]


def test_aggregator_builds_a_dropped_pack_s_lookup_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The merge checks a record-local branch's outputs the same way; inputs
    # that name no contributor share one empty lookup.
    built = _count_lookups(monkeypatch)
    sink = _Sink()
    aggregator = _aggregator(sink)
    group = _route(
        RoutingEdge("split0", BRANCHES), [_rec(1000), _big_pack(512), _rec(2000)]
    )
    first, pack, last = group.slices["text"].records
    tombstones = tombstones_for_record(pack)

    aggregator.register(group.header)
    aggregator.put(Part(0, "text", 0, 1, [first, *tombstones, last]))

    assert built == [512]
    assert len(sink.records) == 514


def test_aggregator_refuses_a_record_local_output_that_merges_inputs() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink)
    group = _route(RoutingEdge("split0", BRANCHES), [_rec(1), _rec(2)])
    aggregator.register(group.header)
    r1, r2 = group.slices["text"].records

    with pytest.raises(RuntimeError, match="takes contributor .* from another input"):
        aggregator.put(Part(0, "text", 0, 1, [_pair([r1, r2])]))


def _grandchildren(offset: int) -> list[SampleRecord]:
    """Base ``offset``'s two children, each split in two again.

    Each grandchild inherits its parent's contributor, as after ExpandChat and
    then a chunking TokenizeText: the first two name child 0 and close
    nothing; the last two name child 1, and only the last closes it.
    """
    base = _rec(offset).meta
    records: list[SampleRecord] = []
    for index in range(2):
        child = spawn_child(base, index, is_last_child=index == 1)
        for grand in range(2):
            meta = spawn_child(child, grand, is_last_child=grand == 1)
            records.append(
                SampleRecord(meta=meta, payload={"kind": "text", "id": offset})
            )
    return records


# Outputs an undeclared n:1 op could make from sibling grandchildren g0 to g3.
# Each names only contributors its first input already named.
_SIBLING_MERGES = pytest.mark.parametrize(
    "merged",
    [
        lambda g: _pair([g[0], g[1]]),
        lambda g: _pair([g[2], g[3]]),
        lambda g: SampleRecord(
            meta=g[2].meta.with_contributors(g[3].meta.contributors),
            payload={"kind": "pair"},
        ),
    ],
    ids=["names-a-contributor-twice", "names-and-closes", "closes-a-contributor"],
)


@_SIBLING_MERGES
def test_entry_slots_refuses_siblings_merged_on_their_shared_contributor(
    merged: Any,
) -> None:
    group = _route(RoutingEdge("split0", BRANCHES), _grandchildren(1))
    records = group.slices["text"].records

    with pytest.raises(RuntimeError, match="takes contributor .* from another input"):
        entry_slots([merged(records)], group.header.entries, "text", "text_1")


@_SIBLING_MERGES
def test_aggregator_refuses_siblings_merged_on_their_shared_contributor(
    merged: Any,
) -> None:
    aggregator = _aggregator(_Sink())
    group = _route(RoutingEdge("split0", BRANCHES), _grandchildren(1))
    aggregator.register(group.header)

    with pytest.raises(RuntimeError, match="takes contributor .* from another input"):
        aggregator.put(Part(0, "text", 0, 1, [merged(group.slices["text"].records)]))


def test_record_local_ops_keep_the_contributors_siblings_share() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink)
    group = _route(RoutingEdge("split0", BRANCHES), _grandchildren(1))
    aggregator.register(group.header)
    g0, g1, g2, g3 = group.slices["text"].records
    split = [
        SampleRecord(
            meta=spawn_child(g2.meta, index, is_last_child=index == 1),
            payload=g2.payload,
        )
        for index in range(2)
    ]
    records = [g0, g1, *split, *tombstones_for_record(g3)]

    slots = entry_slots(records, group.header.entries, "text", "text_1")
    aggregator.put(Part(0, "text", 0, 1, records))

    assert slots == [0, 1, 2, 2, 3]
    assert [record.meta.cursor for record in sink.records] == [
        record.meta.cursor for record in records
    ]


def test_aggregator_lets_a_record_local_op_pass_a_packed_input() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink)
    packed = _packed(20)
    group = _route(RoutingEdge("split0", BRANCHES), [packed])
    aggregator.register(group.header)

    aggregator.put(Part(0, "text", 0, 1, list(group.slices["text"].records)))

    assert _ids(sink.records) == [(20, ())]


# -- stress -----------------------------------------------------------------


def _branch_op(records: list[SampleRecord]) -> list[SampleRecord]:
    """A record-local op: splits ids divisible by 3 in two, drops those by 5."""
    outputs: list[SampleRecord] = []
    for record in records:
        if _is_sentinel(record):
            outputs.append(record)
        elif _field(record, "id") % 5 == 0:
            outputs.append(SampleRecord(meta=record.meta.with_tombstone(), payload={}))
        elif _field(record, "id") % 3 == 0:
            outputs.extend([_child(record, 0), _child(record, 1)])
        else:
            outputs.append(record)
    return outputs


def _is_sentinel(record: SampleRecord) -> bool:
    return record.meta.is_sentinel and not record.meta.tombstone


def _stress_inputs(rng: random.Random) -> list[list[SampleRecord]]:
    """U's results: 1 to 8 records each, some tombstones, a flush every 25."""
    results: list[list[SampleRecord]] = []
    offset = 0
    for number in range(300):
        if number % 25 == 24:
            results.append([_flush()])
            continue
        result: list[SampleRecord] = []
        for _ in range(rng.randint(1, 8)):
            offset += 1
            if rng.random() < 0.1:
                result.append(_tombstone(offset))
            else:
                result.append(_rec(offset, rng.choice(("text", "chat", "image"))))
        results.append(result)
    return results


def _expected_batches(
    results: list[list[SampleRecord]],
) -> list[list[tuple[int, tuple[int, ...]]]]:
    """What the aggregator must forward: each result through the if/else chain."""
    batches: list[list[tuple[int, tuple[int, ...]]]] = []
    for result in results:
        if _is_sentinel(result[0]):
            batches.append([(0, ())])
            continue
        batch: list[SampleRecord] = []
        for record in result:
            if record.meta.tombstone or _field(record, "kind") == "image":
                batch.append(record)
            else:
                batch.extend(_branch_op([record]))
        batches.append(_ids(batch))
    return batches


@pytest.mark.parametrize("deterministic", [True, False])
def test_many_pumps_never_duplicate_drop_or_reorder(deterministic: bool) -> None:
    rng = random.Random(7)
    router = Router(by=_kind, branches=("text", "chat", "image"))
    edge = RoutingEdge("split0", router.branches, passthrough=("image",))
    results = _stress_inputs(rng)
    ops = ("text", "chat")

    forwarded: list[list[SampleRecord]] = []
    stop_at: list[int] = []
    emitting = threading.Lock()
    overlaps: list[int] = []

    def forward(records: list[SampleRecord]) -> None:
        if not emitting.acquire(blocking=False):
            overlaps.append(len(forwarded))
            return
        try:
            if rng.random() < 0.05:
                time.sleep(0.002)  # a full target queue
            forwarded.append(records)
        finally:
            emitting.release()

    aggregator = BranchAggregator(
        "merge0",
        router.branches,
        ("split0", *ops),
        deterministic=deterministic,
        forward=forward,
        forward_stop=lambda: stop_at.append(len(forwarded)),
    )
    queues: dict[str, queue.Queue[Any]] = {name: queue.Queue(maxsize=4) for name in ops}
    errors: list[BaseException] = []

    def branch_pump(name: str) -> None:
        local = random.Random(name)
        try:
            while (piece := queues[name].get()) is not None:
                # Cut the slice into up to three batches, as max_batch would.
                size = len(piece.records)
                cuts = sorted(local.sample(range(1, size), min(2, size - 1)))
                bounds = [0, *cuts, size]
                count = len(bounds) - 1
                parts = [
                    Part(piece.k, name, index, count, _branch_op(piece.records[lo:hi]))
                    for index, (lo, hi) in enumerate(zip(bounds, bounds[1:]))
                ]
                if not deterministic:
                    local.shuffle(parts)
                for part in parts:
                    aggregator.put(part)
            aggregator.stop(name)
        except BaseException as exc:  # noqa: BLE001 - surface in the main thread
            errors.append(exc)

    pumps = [threading.Thread(target=branch_pump, args=(name,)) for name in ops]
    for pump in pumps:
        pump.start()
    for result in results:
        for group in edge.route(tag_branches(result, router, "split0")):
            aggregator.register(group.header)
            for part in group.parts:
                aggregator.put(part)
            for name, piece in group.slices.items():
                queues[name].put(piece)
    aggregator.stop("split0")
    for name in ops:
        queues[name].put(None)
    for pump in pumps:
        pump.join(timeout=30)

    assert not errors and not overlaps
    assert stop_at == [len(forwarded)]
    expected = _expected_batches(results)
    got = [_ids(batch) for batch in forwarded]
    if deterministic:
        assert got == expected
    else:
        assert Counter(map(tuple, got)) == Counter(map(tuple, expected))
        flush = [(0, ())]
        # Data groups may pass each other, but never a sentinel.
        assert [i for i, batch in enumerate(got) if batch == flush] == [
            i for i, batch in enumerate(expected) if batch == flush
        ]


def _expected_with_pairs(
    results: list[list[SampleRecord]],
) -> list[list[tuple[int, tuple[int, ...]]]]:
    """What the aggregator must forward when chat pairs up its records.

    Text runs _branch_op(), and chat holds one record until the next comes,
    or a flush or the end lets it go alone; a pair goes where the record that
    completed it was. Groups that give nothing are not forwarded.
    """
    batches: list[list[tuple[int, tuple[int, ...]]]] = []
    held: list[SampleRecord] = []
    for result in results:
        batch: list[SampleRecord] = []
        if _is_sentinel(result[0]):
            if held:
                batch.append(_pair(held))
                held = []
            batch.append(result[0])
        for record in result if not _is_sentinel(result[0]) else []:
            if record.meta.tombstone or _field(record, "kind") == "image":
                batch.append(record)
            elif _field(record, "kind") == "text":
                batch.extend(_branch_op([record]))
            else:
                held.append(record)
                if len(held) == 2:
                    batch.append(_pair(held))
                    held = []
        if batch:
            batches.append(_ids(batch))
    if held:
        batches.append(_ids([_pair(held)]))
    return batches


@pytest.mark.parametrize("deterministic", [True, False])
def test_many_pumps_with_a_holding_branch_never_duplicate_drop_or_reorder(
    deterministic: bool,
) -> None:
    rng = random.Random(11)
    router = Router(by=_kind, branches=("text", "chat", "image"))
    edge = RoutingEdge("split0", router.branches, passthrough=("image",))
    results = _stress_inputs(rng)
    ops = ("text", "chat")
    forwarded: list[list[SampleRecord]] = []
    aggregator = BranchAggregator(
        "merge0",
        router.branches,
        ("split0", *ops),
        deterministic=deterministic,
        forward=forwarded.append,
        forward_stop=lambda: None,
        holding=("chat",),
    )
    queues: dict[str, queue.Queue[Any]] = {name: queue.Queue(maxsize=4) for name in ops}
    errors: list[BaseException] = []

    def text_pump() -> None:
        local = random.Random("text")
        while (piece := queues["text"].get()) is not None:
            size = len(piece.records)
            cuts = sorted(local.sample(range(1, size), min(2, size - 1)))
            bounds = [0, *cuts, size]
            parts = [
                Part(
                    piece.k, "text", i, len(bounds) - 1, _branch_op(piece.records[a:b])
                )
                for i, (a, b) in enumerate(zip(bounds, bounds[1:]))
            ]
            if not deterministic:
                local.shuffle(parts)
            for part in parts:
                aggregator.put(part)

    def chat_pump() -> None:
        # Pairs chat records as a holding op does: each push may release a
        # pair, tagged with the entry of the record that completed it.
        local = random.Random("chat")
        held: list[SampleRecord] = []
        while (piece := queues["chat"].get()) is not None:
            released: list[tuple[list[SampleRecord], int | None]] = []
            if piece.entries:
                slots = entry_slots(piece.records, piece.entries, "chat", "chat")
                for record, slot in zip(piece.records, slots, strict=True):
                    held.append(record)
                    if len(held) == 2:
                        released.append(([_pair(held)], slot))
                        held = []
            else:
                # A sentinel's slice, or the close group's, which is empty.
                released.append(([_pair(held)] if held else [], None))
                released[-1][0].extend(piece.records)
                held = []
            if not released:
                released.append(([], None))
            parts = [
                Part(piece.k, "chat", i, len(released), out, trigger=trigger)
                for i, (out, trigger) in enumerate(released)
            ]
            if not deterministic:
                local.shuffle(parts)
            for part in parts:
                aggregator.put(part)

    def run(pump: Any, name: str) -> None:
        try:
            pump()
            aggregator.stop(name)
        except BaseException as exc:  # noqa: BLE001 - surface in the main thread
            errors.append(exc)

    pumps = [
        threading.Thread(target=run, args=(pump, name))
        for pump, name in ((text_pump, "text"), (chat_pump, "chat"))
    ]
    for pump in pumps:
        pump.start()
    for result in results:
        for group in edge.route(tag_branches(result, router, "split0")):
            aggregator.register(group.header)
            for part in group.parts:
                aggregator.put(part)
            for name, piece in group.slices.items():
                queues[name].put(piece)
    close = edge.close(("chat",))
    aggregator.register(close)
    queues["chat"].put(Slice(close.k, []))
    aggregator.stop("split0")
    for name in ops:
        queues[name].put(None)
    for pump in pumps:
        pump.join(timeout=30)

    assert not errors
    expected = _expected_with_pairs(results)
    got = [_ids(batch) for batch in forwarded]
    if deterministic:
        assert got == expected
    else:
        assert Counter(map(tuple, got)) == Counter(map(tuple, expected))
        flush = (0, ())
        # Data groups may pass each other, but never a sentinel or the close.
        assert [i for i, batch in enumerate(got) if flush in batch] == [
            i for i, batch in enumerate(expected) if flush in batch
        ]
        assert got[-1] == expected[-1]
