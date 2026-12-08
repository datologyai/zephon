# Copyright 2026 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Branch routing in U's worker, the routing edge and the BranchAggregator.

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
from zephon._internal.runners.branching import (
    BRANCH_TAG,
    CONTROL_CODE,
    TOMBSTONE_CODE,
    BranchAggregator,
    GroupHeader,
    Input,
    Part,
    RoutedGroup,
    RoutingEdge,
    count_outputs_or_raise,
    output_counts,
    split_branches,
    tag_branches,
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
    offset: int, kind: str = "text", *, lineage: tuple[int, ...] = ()
) -> SampleRecord:
    meta = SampleMeta(
        sample_id=(0, 0, offset),
        lane_id=0,
        chunk_id=0,
        chunk_offset=offset,
        lineage=lineage,
    )
    return SampleRecord(meta=meta, payload={"kind": kind, "id": offset})


def _tombstone(offset: int) -> SampleRecord:
    return SampleRecord(meta=_rec(offset).meta.with_tombstone(), payload={})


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
) -> BranchAggregator:
    return BranchAggregator(
        "merge0",
        branches,
        producers,
        deterministic=deterministic,
        forward=sink.forward,
        forward_stop=sink.stop,
        max_open_groups=max_open_groups,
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


# -- cutting in U's worker ---------------------------------------------------


def test_split_branches_groups_each_run_by_branch_around_its_sentinels() -> None:
    r1, r2, t3, r4, flush, r5, r6 = (
        _rec(1),
        _rec(2, "chat"),
        _tombstone(3),
        _rec(4),
        _flush(),
        _rec(5, "chat"),
        _rec(6),
    )

    records, codes = split_branches([r1, r2, t3, r4, flush, r5, r6], ROUTER, "split0")

    assert records == [r1, r4, r2, t3, flush, r6, r5]
    assert all(a is b for a, b in zip(records, [r1, r4, r2, t3, flush, r6, r5]))
    assert list(codes) == [0, 1, TOMBSTONE_CODE, 0, CONTROL_CODE, 1, 0]
    assert all(BRANCH_TAG not in record.meta.tags for record in records)


def test_split_branches_names_the_split_when_the_router_fails() -> None:
    with pytest.raises(
        RuntimeError, match="the router of split0 failed on record"
    ) as info:
        split_branches([_rec(1, "image")], ROUTER, "split0")

    assert isinstance(info.value.__cause__, ValueError)


def test_split_branches_rejects_batches() -> None:
    with pytest.raises(
        TypeError, match="split0 routes single records, got SampleBatch"
    ):
        split_branches([SampleBatch(records=(_rec(1),))], ROUTER, "split0")


def _summary(groups: list[RoutedGroup]) -> list[Any]:
    """What a runner sees of routed groups, by ids, whichever way they were cut."""
    return [
        (
            group.header.k,
            group.header.expected,
            group.header.sentinel,
            {name: _ids(piece.records) for name, piece in group.slices.items()},
            [
                (part.branch, part.index, part.count, _ids(part.records))
                for part in group.parts
            ],
        )
        for group in groups
    ]


def test_route_split_makes_the_groups_route_makes() -> None:
    router = Router(by=_kind, branches=("text", "chat", "image"))
    result = [
        _rec(1),
        _rec(2, "image"),
        _tombstone(3),
        _rec(4, "chat"),
        _flush(),
        _flush(),
        _rec(5, "image"),
        _rec(6),
    ]
    tagged = RoutingEdge("split0", router.branches, passthrough=("image",))
    cut = RoutingEdge("split0", router.branches, passthrough=("image",))

    expected = tagged.route(tag_branches(result, router, "split0"))
    groups = cut.route_split(*split_branches(result, router, "split0"))

    assert _summary(groups) == _summary(expected)
    first, _, _, last = groups
    assert first.header.entries == ()
    assert list(cast(bytes, first.header.order)) == [0, 2, TOMBSTONE_CODE, 1]
    assert first.header.tombstones == (result[2],)
    assert [part.counts for part in first.parts] == [(1,)]
    assert list(cast(bytes, last.header.order)) == [2, 0]
    assert [part.counts for part in last.parts] == [(1,)]


@pytest.mark.parametrize(
    ("records", "codes", "message"),
    [
        ([_rec(1)], bytes([0, 0]), "sent route codes"),
        ([_rec(1)], bytes([7]), "sent route codes"),
        ([_rec(1), _rec(2)], bytes([0]), "cut 2 records but described 1"),
    ],
    ids=["too-few-records", "unknown-branch", "too-many-records"],
)
def test_route_split_rejects_codes_that_do_not_describe_the_records(
    records: list[SampleRecord], codes: bytes, message: str
) -> None:
    with pytest.raises(RuntimeError, match=f"split0: U's worker {message}"):
        RoutingEdge("split0", BRANCHES).route_split(records, codes)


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


def test_aggregator_rebuilds_a_group_cut_in_the_worker_from_counts() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink)
    r1, r2, r3, r4, r5, r6 = (
        _rec(1),
        _rec(2, "chat"),
        _rec(3),
        _tombstone(4),
        _rec(5, "chat"),
        _rec(6),
    )
    (group,) = RoutingEdge("split0", BRANCHES).route_split(
        *split_branches([r1, r2, r3, r4, r5, r6], ROUTER, "split0")
    )
    # text splits r3 in two and drops r6 without a trace; chat drops r5.
    t1, t3, t6 = group.slices["text"].records
    c2, c5 = group.slices["chat"].records
    dropped = SampleRecord(meta=c5.meta.with_tombstone(), payload={})

    aggregator.register(group.header)
    aggregator.put(Part(0, "chat", 0, 1, [c2, dropped], (1, 1)))
    aggregator.put(Part(0, "text", 1, 2, [], (0,)))
    assert sink.batches == []
    aggregator.put(Part(0, "text", 0, 2, [t1, _child(t3, 0), _child(t3, 1)], (1, 2)))

    assert _ids(sink.records) == [
        (1, ()),
        (2, ()),
        (3, (0,)),
        (3, (1,)),
        (4, ()),
        (5, ()),
    ]
    assert sink.records[4] is r4 and sink.records[5] is dropped


def test_aggregator_takes_counts_on_a_tagged_group_and_matches_the_rest() -> None:
    sink = _Sink()
    aggregator = _aggregator(sink)
    group = _route(RoutingEdge("split0", BRANCHES), [_rec(1), _rec(2, "chat"), _rec(3)])
    first, third = group.slices["text"].records

    aggregator.register(group.header)
    aggregator.put(
        Part(0, "text", 0, 1, [_child(first, 0), _child(first, 1), third], (2, 1))
    )
    aggregator.put(Part(0, "chat", 0, 1, group.slices["chat"].records))

    assert _ids(sink.records) == [(1, (0,)), (1, (1,)), (2, ()), (3, ())]


@pytest.mark.parametrize(
    ("records", "counts", "message"),
    [
        (2, (1,), "returned 2 records for group 0 with counts for 1 of its 2"),
        (2, (1, 2), "returned 2 records for group 0 with counts for 2 of its 2 "),
        (2, None, "sent no counts for group 0, whose header names no cursors"),
    ],
    ids=["too-few-counts", "wrong-total", "no-counts"],
)
def test_aggregator_rejects_counts_that_do_not_fit(
    records: int, counts: tuple[int, ...] | None, message: str
) -> None:
    sink = _Sink()
    aggregator = _aggregator(sink, branches=("text",), producers=("split0", "text"))
    router = Router(by=_kind, branches=("text",))
    (group,) = RoutingEdge("split0", ("text",)).route_split(
        *split_branches([_rec(1), _rec(2)], router, "split0")
    )
    aggregator.register(group.header)

    with pytest.raises(RuntimeError, match=f"merge0: branch 'text' {message}"):
        aggregator.put(
            Part(0, "text", 0, 1, group.slices["text"].records[:records], counts)
        )


# -- counting a branch op's outputs ------------------------------------------


def test_output_counts_counts_what_each_input_gave() -> None:
    r1, r2, r3 = _rec(1), _rec(2), _rec(3)
    dropped = SampleRecord(meta=r2.meta.with_tombstone(), payload={})

    assert output_counts([r1, r2, r3], [r1, r2, r3]) == (1, 1, 1)
    assert output_counts([r1, r2, r3], [_child(r1, 0), _child(r1, 1), dropped]) == (
        2,
        1,
        0,
    )
    assert output_counts([r1, r2], []) == (0, 0)


@pytest.mark.parametrize(
    "outputs",
    [
        lambda a, b: [a, _rec(99)],
        lambda a, b: [b, a],
        lambda a, b: [_flush()],
    ],
    ids=["unknown-record", "reordered", "sentinel"],
)
def test_output_counts_gives_none_for_an_output_with_no_input(outputs: Any) -> None:
    r1, r2 = _rec(1), _rec(2)

    assert output_counts([r1, r2], outputs(r1, r2)) is None


def test_count_outputs_or_raise_names_the_group_of_the_last_counted_input() -> None:
    r1, r2 = _rec(1), _rec(2)
    groups = [(3, 1), (4, 1)]

    assert count_outputs_or_raise("merge0", "text", groups, [r1, r2], [r2]) == (0, 1)
    with pytest.raises(RuntimeError, match="returned record .* in group 4,"):
        count_outputs_or_raise("merge0", "text", groups, [r1, r2], [r1, r2, _rec(9)])
    with pytest.raises(RuntimeError, match="returned record .* in group 3,"):
        count_outputs_or_raise("merge0", "text", groups, [r1, r2], [_rec(9)])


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


def _cut(
    edge: RoutingEdge, result: list[SampleRecord], router: Router, in_worker: bool
) -> list[RoutedGroup]:
    if in_worker:
        return edge.route_split(*split_branches(result, router, "split0"))
    return edge.route(tag_branches(result, router, "split0"))


def _piece(
    k: int, name: str, index: int, count: int, inputs: list[SampleRecord], counted: bool
) -> Part:
    """What a branch op's pump deposits for one batch of a slice."""
    outputs = _branch_op(inputs)
    if not counted or _is_sentinel(inputs[0]):
        return Part(k, name, index, count, outputs)
    return Part(k, name, index, count, outputs, output_counts(inputs, outputs))


@pytest.mark.parametrize("in_worker", [False, True], ids=["tagged", "cut-in-worker"])
@pytest.mark.parametrize("deterministic", [True, False])
def test_many_pumps_never_duplicate_drop_or_reorder(
    deterministic: bool, in_worker: bool
) -> None:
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
                    _piece(piece.k, name, index, count, piece.records[lo:hi], in_worker)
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
        for group in _cut(edge, result, router, in_worker):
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
