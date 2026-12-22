# Copyright 2026 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Runtime pieces of ``Pipeline.branch()``: tagging, routing and the join.

A branch point runs in three places:

- U's workers call :func:`tag_branches` right after ``process_many``: each
  record U outputs gets its branch index in its metadata. This happens
  wherever U runs, even when U is the fetch op or runs in an earlier stage
  than the branch ops.
- U's routing edge (:class:`RoutingEdge`), on a pump thread, reads and
  removes those indexes and cuts each result of U into groups, one per run
  of records from one lane, with each flush or end-of-data sentinel on its
  own. A group is a :class:`GroupHeader` for the aggregator, a
  :class:`Slice` for each branch op, and a finished :class:`Part` for each
  passthrough branch. Nothing after the edge sees the index.
- The :class:`BranchAggregator` collects each branch's parts, rebuilds every
  group in input order and forwards it to the op after the branches (J).

One op of a branch may hold records across groups, as a packer does: it runs
in holding mode. Its pump pushes a slice one record at a time and tags each
batch that a push releases with its trigger, the index in the group's header
of the input that record came from, so the merge places the batch's output
there. Record-local ops may follow it: each one runs every run of records
that share a trigger on its own and tags what comes back with that trigger,
so a pack's children, or the tombstones of a dropped pack, go where the pack
would have. A flush or end-of-data sentinel's group takes what the sentinel
releases, before the sentinel, and a last close group, after every other,
takes what each holding op still holds when the stream ends; both pass
through the ops after the holding op first.

Only :func:`tag_branches` reads a payload, and it runs in workers. The routing
edge and the aggregator read metadata alone, so payloads that reach a pump
still encoded (lazy) stay that way. This module owns no thread or queue: the
inline runner wires these pieces in, and the other runners follow in later
changes.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple

from zephon._internal.branching import Router
from zephon._internal.graph import Merge
from zephon.types import LaneId, SampleBatch, SampleCursor, SampleMeta, SampleRecord

BRANCH_TAG = "_branch"
"""Metadata tag that carries a record's branch index from U's worker to U's edge."""


def tag_branches(
    items: Iterable[SampleRecord | SampleBatch], router: Router, split: str
) -> list[SampleRecord]:
    """Return ``items`` with each data record tagged with its branch index.

    U's worker calls this right after ``process_many``, while payloads are
    decoded. Runners must call it wherever U runs: in the fetch stage when U
    is the fetch op, and in U's stage when the branch ops run in a later one
    (``Stage.routes`` lists the splits whose U runs in a stage). A tagged
    record gets its own tags dict, because
    ``SampleMeta.child()`` shares one dict between siblings; that also lets
    the routing edge remove the tag in place. Tombstones and sentinels skip
    the router and pass through untagged.

    Args:
        items: What U's ``process_many`` returned.
        router: The split's router.
        split: The split's name, for error messages.

    Returns:
        The records, in order, data records tagged.

    Raises:
        TypeError: If an item is not a ``SampleRecord``; a split never comes
            after a batch.
        RuntimeError: If the router fails on a record. The message names the
            split and the record's cursor.
    """
    tagged: list[SampleRecord] = []
    for item in items:
        if not isinstance(item, SampleRecord):
            raise TypeError(f"{split} routes single records, got {type(item).__name__}")
        if item.meta.is_sentinel:
            tagged.append(item)
            continue
        try:
            index = router.index(item.payload)
        except Exception as exc:
            raise RuntimeError(
                f"the router of {split} failed on record {item.meta.cursor}: {exc}"
            ) from exc
        tags = dict(item.meta.tags)
        tags[BRANCH_TAG] = index
        tagged.append(
            SampleRecord(meta=replace(item.meta, tags=tags), payload=item.payload)
        )
    return tagged


def _is_control(meta: SampleMeta) -> bool:
    """Whether ``meta`` is a flush or end-of-data sentinel, not a tombstone."""
    return meta.is_sentinel and not meta.tombstone


class Input(NamedTuple):
    """A data record in a group header.

    Attributes:
        cursor: The record's cursor.
        branch: The branch it took.
        closers: The cursors of its closing contributors. A branch op that
            drops the record emits a tombstone at each one
            (``tombstones_for_record``), and for a grandchild or a packed
            record they are not the record's cursor or its children.
        contributors: The cursors of all its contributors, one per
            contributor in its order, when it names them, as a packed record
            or a child does. An output of a record-local branch op may name
            each of these at most as often, and close it only as often as
            ``closers`` does, or name cursors that descend from the record's.
    """

    cursor: SampleCursor
    branch: str
    closers: tuple[SampleCursor, ...] = ()
    contributors: tuple[SampleCursor, ...] = ()

    @classmethod
    def of(cls, record: SampleRecord, branch: str) -> Input:
        """Describe ``record``, which takes ``branch``, by its metadata alone."""
        meta = record.meta
        refs = meta.contributors
        if not refs:
            return cls(meta.cursor, branch)
        closers = tuple(ref.cursor for ref in refs if ref.is_last_child)
        contributors = tuple(ref.cursor for ref in refs)
        return cls(meta.cursor, branch, closers, contributors)


@dataclass(frozen=True)
class GroupHeader:
    """What the aggregator needs to rebuild group ``k`` in input order.

    Attributes:
        k: Group number, in the order the routing edge cut U's results.
        entries: The group's inputs in input order: an :class:`Input` for each
            data record, or a tombstone record, which goes out unchanged.
        expected: Branches that return a part for this group, in the router's
            order.
        sentinel: For a sentinel group, the sentinel, which goes out once;
            ``None`` for a data group.
        close: Whether this is the close group, the last one, which takes
            what each holding branch still holds when the stream ends.
    """

    k: int
    entries: tuple[Input | SampleRecord, ...]
    expected: tuple[str, ...]
    sentinel: SampleRecord | None = None
    close: bool = False

    @property
    def barrier(self) -> bool:
        """Whether every earlier group goes out before this one, and no later one.

        A sentinel group is a barrier, so flushes land where they would in k
        order, and so is the close group.
        """
        return self.sentinel is not None or self.close


@dataclass(frozen=True)
class Slice:
    """The records of group ``k`` that go to one branch op, in input order.

    Attributes:
        k: The group.
        records: The records, in input order.
        entries: The group header's entries, which a holding op's pump finds
            each record's trigger in (:func:`entry_slots`); empty for a
            sentinel group.
        triggers: For a slice to an op after the holding op, each record's
            trigger, from the batch of the holding op it came from: ``None``
            in a sentinel or close group. ``None`` for any other slice.
    """

    k: int
    records: list[SampleRecord]
    entries: tuple[Input | SampleRecord, ...] = ()
    triggers: tuple[int | None, ...] | None = None


@dataclass(frozen=True)
class Part:
    """Piece ``index`` of ``count`` of one branch's output for group ``k``.

    A branch op can cut a slice into several batches, so its output for a
    group can come back in several pieces, in any order. A holding op's
    pieces are numbered in the order its pushes released them.

    Attributes:
        k: The group.
        branch: The branch.
        index: Which piece of the group's output it is.
        count: How many pieces the branch returns for the group.
        records: The piece's records, in order.
        trigger: For a holding branch's piece of a data group, the index in
            the group header's entries of the input whose push into the
            holding op released it, or released the batch it came from;
            ``None`` otherwise.
    """

    k: int
    branch: str
    index: int
    count: int
    records: list[SampleRecord]
    trigger: int | None = None


@dataclass(frozen=True)
class RoutedGroup:
    """One group cut by the routing edge.

    The runner registers ``header`` with the aggregator first, then puts
    ``parts`` into it and each slice on its branch op's queue.

    Attributes:
        header: The group's header.
        slices: Slice per branch op that got records, by branch name.
        parts: Finished parts of the passthrough branches that got records.
    """

    header: GroupHeader
    slices: dict[str, Slice]
    parts: list[Part]


class RoutingEdge:
    """Cuts U's results into groups for one split, on U's pump.

    Each result becomes one group per run of records from one lane (see
    :meth:`route`), numbered k in the order U emits them. The cuts depend on
    the result alone, so k is deterministic when U emits in seq order. The
    edge reads the branch index that :func:`tag_branches` wrote on each
    record and removes it, touching only metadata: branch ops, the
    aggregator and J see each record's original tags, and a payload is never
    read.
    """

    def __init__(
        self, split: str, branches: Sequence[str], passthrough: Collection[str] = ()
    ) -> None:
        """Build the edge for one split.

        Args:
            split: The split's name, for error messages.
            branches: Branch names in the router's order; a record's branch
                index points into this.
            passthrough: Branches with no op, whose records go straight to
                the aggregator.

        Raises:
            ValueError: If a passthrough name is not a branch.
        """
        unknown = sorted(set(passthrough) - set(branches))
        if unknown:
            raise ValueError(
                f"{split}: passthrough branches {unknown} are not branches"
            )
        self._split = split
        self._branches = tuple(branches)
        self._passthrough = frozenset(passthrough)
        self._ops = tuple(name for name in branches if name not in self._passthrough)
        self._next_k = 0

    @classmethod
    def for_merge(cls, merge: Merge) -> RoutingEdge:
        """Build the edge for ``merge``'s split, with its passthrough branches."""
        split = merge.split
        passthrough = [name for name, tail in merge.branches.items() if tail is split]
        return cls(split.name, split.router.branches, passthrough)

    def route(self, items: Sequence[SampleRecord | SampleBatch]) -> list[RoutedGroup]:
        """Cut one result of U into groups.

        A group is a run of data records from one lane, so a result whose
        lanes all match is one group. A new group starts wherever the lane
        changes: a branch op's accumulator batches by lane, and a forced
        flush emits lane by lane, so a slice holding lane 0, lane 1, then
        lane 0 again would come back out of input order. A flush or
        end-of-data sentinel is a group of its own that goes to every branch
        op, so a result holding one is cut around it.

        Tombstones stay in the header of the group they fall in, in input
        order, and their lane neither starts a group nor sets one. No branch
        op sees a tombstone, so its lane cannot reorder a slice, and the
        aggregator puts it back where it was; cutting there would only make
        smaller slices. An empty result makes no group.

        Raises:
            TypeError: If an item is not a ``SampleRecord``.
            RuntimeError: If a data record carries no branch index.
        """
        groups: list[RoutedGroup] = []
        run: list[SampleRecord] = []
        # The lane of the run's data records; None until the run has one.
        lane: LaneId | None = None
        for item in items:
            if not isinstance(item, SampleRecord):
                raise TypeError(
                    f"{self._split} routes single records, got {type(item).__name__}"
                )
            meta = item.meta
            if _is_control(meta):
                if run:
                    groups.append(self._data_group(run))
                    run = []
                    lane = None
                groups.append(self._sentinel_group(item))
                continue
            if not meta.tombstone:
                if lane is not None and meta.lane_id != lane:
                    groups.append(self._data_group(run))
                    run = []
                lane = meta.lane_id
            run.append(item)
        if run:
            groups.append(self._data_group(run))
        return groups

    def _take_k(self) -> int:
        k = self._next_k
        self._next_k += 1
        return k

    def _take_branch(self, record: SampleRecord) -> str:
        # tag_branches() gave the record its own tags dict, so removing the
        # tag in place changes no other record and copies nothing.
        index = record.meta.tags.pop(BRANCH_TAG, None)
        if not isinstance(index, int) or not 0 <= index < len(self._branches):
            raise RuntimeError(
                f"record {record.meta.cursor} reached {self._split} with branch "
                f"index {index!r}; U's worker must tag every record it outputs "
                f"with an index into {list(self._branches)}"
            )
        return self._branches[index]

    def _data_group(self, records: list[SampleRecord]) -> RoutedGroup:
        k = self._take_k()
        entries: list[Input | SampleRecord] = []
        by_branch: dict[str, list[SampleRecord]] = {}
        for record in records:
            if record.meta.tombstone:
                entries.append(record)
                continue
            branch = self._take_branch(record)
            entries.append(Input.of(record, branch))
            by_branch.setdefault(branch, []).append(record)
        expected = tuple(name for name in self._branches if name in by_branch)
        frozen = tuple(entries)
        slices = {
            name: Slice(k, by_branch[name], frozen)
            for name in expected
            if name not in self._passthrough
        }
        parts = [
            Part(k, name, 0, 1, by_branch[name])
            for name in expected
            if name in self._passthrough
        ]
        return RoutedGroup(GroupHeader(k, frozen, expected), slices, parts)

    def _sentinel_group(self, sentinel: SampleRecord) -> RoutedGroup:
        k = self._take_k()
        header = GroupHeader(k, (), self._ops, sentinel)
        return RoutedGroup(
            header, {name: Slice(k, [sentinel]) for name in self._ops}, []
        )

    def close(self, holding: Collection[str]) -> GroupHeader:
        """Number the close group, after every group :meth:`route` cut.

        Each holding op deposits there, through the ops after it in its
        branch, what it still holds when the stream ends, so it goes out
        last.

        Args:
            holding: The branches with an op that holds records.
        """
        expected = tuple(name for name in self._branches if name in holding)
        return GroupHeader(self._take_k(), (), expected, close=True)


class _Group:
    """An open group: its header and the pieces each branch has returned."""

    __slots__ = ("counts", "header", "pieces")

    def __init__(self, header: GroupHeader) -> None:
        self.header = header
        self.counts: dict[str, int] = {}
        self.pieces: dict[str, dict[int, Part]] = {name: {} for name in header.expected}

    def parts(self, branch: str) -> list[Part]:
        """Branch ``branch``'s pieces in piece order; the group is complete."""
        pieces = self.pieces[branch]
        return [pieces[index] for index in range(len(pieces))]

    def complete(self) -> bool:
        return all(
            name in self.counts and len(pieces) == self.counts[name]
            for name, pieces in self.pieces.items()
        )


def _descends(meta: SampleMeta | SampleCursor, cursor: SampleCursor) -> bool:
    """Whether ``meta`` is the record at ``cursor`` or one of its children."""
    lineage = cursor.lineage
    return (
        meta.chunk_id == cursor.chunk_id
        and meta.chunk_offset == cursor.chunk_offset
        and meta.sample_id == cursor.sample_id
        and meta.lineage[: len(lineage)] == lineage
    )


class _Lookup:
    """An input's closers and contributor counts, built once per input.

    A dropped pack becomes one tombstone per closing contributor, each
    matched against the pack: scanning the pack's cursors for each would
    take time quadratic in the pack's size.

    Attributes:
        closers: The input's closing contributors.
        named: How often the input names each contributor.
        closed: How often it closes each.
    """

    __slots__ = ("closed", "closers", "named")

    def __init__(
        self, closers: tuple[SampleCursor, ...], contributors: tuple[SampleCursor, ...]
    ) -> None:
        self.closers = frozenset(closers)
        self.named = Counter(contributors)
        self.closed = Counter(closers)

    @classmethod
    def of(cls, entry: Input) -> _Lookup:
        """Build ``entry``'s lookup; an input that names no contributor shares one."""
        if not entry.closers and not entry.contributors:
            return _PLAIN
        return cls(entry.closers, entry.contributors)


_PLAIN = _Lookup((), ())


def _belongs(meta: SampleMeta, entry: Input, lookup: _Lookup) -> bool:
    """Whether a branch op's output ``meta`` came from input ``entry``.

    It did if it is the input or one of its children, or a tombstone for one
    of the input's closing contributors, which is what a dropped input becomes.
    ``lookup`` is ``entry``'s.
    """
    if _is_control(meta):
        return False
    if _descends(meta, entry.cursor):
        return True
    return meta.tombstone and meta.cursor in lookup.closers


def _stray_contributor(
    meta: SampleMeta, entry: Input, lookup: _Lookup
) -> SampleCursor | None:
    """Return a contributor of ``meta`` that is not ``entry``'s, or ``None``.

    An output of a record-local op names, if any contributors, cursors that
    descend from its input's, or contributors the input inherited: an input
    can already be a pack or a child. The op keeps those (``spawn_child``
    copies them and only clears closing flags), so the output names each at
    most as often as the input does, and closes it only as often. Siblings
    of one parent inherit the same contributors, so an op that merges two
    names one twice, or closes one the first did not. That, or a contributor
    of another input, means the op merged records: it is n:1. ``lookup`` is
    ``entry``'s, so this takes time in ``meta``'s contributors alone.
    """
    inherited = [
        ref for ref in meta.contributors if not _descends(ref.cursor, entry.cursor)
    ]
    if not inherited:
        return None
    named: Counter[SampleCursor] = Counter()
    closed: Counter[SampleCursor] = Counter()
    for ref in inherited:
        cursor = ref.cursor
        named[cursor] += 1
        if named[cursor] > lookup.named[cursor]:
            return cursor
        if ref.is_last_child:
            closed[cursor] += 1
            if closed[cursor] > lookup.closed[cursor]:
                return cursor
    return None


def _not_record_local(where: str, meta: SampleMeta, cursor: SampleCursor) -> str:
    return (
        f"{where}: record {meta.cursor} takes contributor {cursor} from another "
        "input; branch ops must be record-local, apart from one op per branch "
        "that holds records (PackSequences without a shuffle)"
    )


def _match(
    records: Iterable[SampleRecord],
    entries: Sequence[Input | SampleRecord],
    branch: str,
    where: str,
    unmatched: str,
) -> list[int]:
    """Return, for each record, the index of the entry of ``branch`` it came from.

    Each record must be one of those entries, a child of one, or a tombstone
    for one's closing contributor, no earlier than the entry the record
    before it came from, and name no contributor of another entry.

    Raises:
        RuntimeError: If a record comes from no such entry, with
            ``unmatched`` after its cursor, or names a stray contributor.
    """
    slots: list[int] = []
    position = 0
    # The lookup of the entry at ``position``, built when first needed.
    lookup: _Lookup | None = None
    for record in records:
        meta = record.meta
        while position < len(entries):
            entry = entries[position]
            if isinstance(entry, Input) and entry.branch == branch:
                lookup = lookup or _Lookup.of(entry)
                if _belongs(meta, entry, lookup):
                    break
            position += 1
            lookup = None
        else:
            raise RuntimeError(f"{where} got record {meta.cursor}, {unmatched}")
        stray = _stray_contributor(meta, entry, lookup)
        if stray is not None:
            raise RuntimeError(_not_record_local(where, meta, stray))
        slots.append(position)
    return slots


def entry_slots(
    records: Sequence[SampleRecord],
    entries: Sequence[Input | SampleRecord],
    branch: str,
    where: str,
) -> list[int]:
    """Return, for each record, the index of the header entry it came from.

    A holding op's pump tags what each push releases with this index, its
    trigger. ``records`` are the op's input for one group, in input order:
    each is an input of ``branch`` in the group, a child of one, or a
    tombstone for one's closing contributor, as the record-local ops before
    it in the branch returned them. So every child of an input, and the
    tombstone of a dropped one, triggers at that input.

    Args:
        records: The holding op's slice, in input order.
        entries: The group header's entries.
        branch: The branch the op is in.
        where: Names the op and branch in errors.

    Raises:
        RuntimeError: If a record comes from no input of ``branch`` after
            the one the record before it came from, or names a contributor
            of another input. An op before the holding op is not
            record-local.
    """
    return _match(
        records,
        entries,
        branch,
        where,
        "which is not one of its branch's inputs, their child or a tombstone "
        "for one of their closing contributors, in input order; the ops before "
        "it in its branch must be record-local",
    )


def trigger_runs(
    records: Sequence[SampleRecord], triggers: Sequence[int | None]
) -> list[tuple[int | None, list[SampleRecord]]]:
    """Cut a slice to an op after the holding op into runs of one trigger and lane.

    The op runs each run as a slice of its own, so each batch it returns
    comes from records of one trigger and goes out at that trigger. A run
    ends at a change of lane too: the op batches each lane apart, so in one
    slice a later lane's records could fill a batch and go out before an
    earlier lane's, which wait for the flush, and the order would depend on
    the batch size. Within a group, triggers never decrease, and only the
    close group, which takes what every lane still holds, mixes lanes.

    Args:
        records: The slice's records, in order.
        triggers: Each record's trigger (:attr:`Slice.triggers`).

    Returns:
        Each run's trigger and records, in order; none for no records.
    """
    runs: list[tuple[int | None, list[SampleRecord]]] = []
    lane: int | None = None
    for record, trigger in zip(records, triggers, strict=True):
        # An op that returns a SampleBatch breaks its contract; it goes on in
        # a run of its own, and the merge refuses it (BranchAggregator).
        here = record.meta.lane_id if isinstance(record, SampleRecord) else None
        if runs and runs[-1][0] == trigger and here is not None and here == lane:
            runs[-1][1].append(record)
        else:
            runs.append((trigger, [record]))
        lane = here
    return runs


def batch_inputs(batch: Iterable[object], branch: str) -> tuple[Input, ...]:
    """Describe the data records of a batch an op after the holding op runs.

    :func:`check_descent` checks the batch's output against them once it is
    back. They hold cursors only, so a pump can keep them while the batch
    runs elsewhere. A flush or end-of-data sentinel, which passes through
    the op, is left out.
    """
    return tuple(
        Input.of(record, branch)
        for record in batch
        if isinstance(record, SampleRecord) and not _is_control(record.meta)
    )


def check_descent(
    outputs: Iterable[SampleRecord],
    inputs: Sequence[Input],
    branch: str,
    where: str,
) -> None:
    """Check what an op after the holding op returned for one batch.

    Each output must be one of the batch's inputs, as :func:`batch_inputs`
    described them, a child of one, or a tombstone for one's closing
    contributor, in input order, and take no contributor from another input,
    as the merge checks a record-local branch's outputs. An input there is a
    pack or a tombstone the holding op released. A flush or end-of-data
    sentinel passes.

    Raises:
        RuntimeError: If an output fails that: the op merges inputs, so it
            is not record-local.
    """
    records = (
        record
        for record in outputs
        if isinstance(record, SampleRecord) and not _is_control(record.meta)
    )
    _match(
        records,
        inputs,
        branch,
        where,
        "which is not one of its inputs, their child or a tombstone for one of "
        "their closing contributors, in input order; branch ops must be "
        "record-local, apart from one op per branch that holds records "
        "(PackSequences without a shuffle)",
    )


class BranchAggregator:
    """The merge at runtime: rebuilds each group in input order and forwards it.

    The pumps that deposit into it run it; it has no thread. ``register``,
    ``put`` and ``stop`` store under a short lock and never wait on anything
    else, and ``put`` never raises ``queue.Full``. After storing, the caller
    becomes the emitter if no other pump is: it takes ready groups under the
    lock and forwards each one outside it until none is ready, so ``forward``
    is never called by two pumps at once. Only ``forward`` may block, for
    backpressure, and :meth:`wait_for_room` waits for a group to leave.

    A group is ready when every branch in its header has returned all its
    pieces. Rebuilding walks the header in input order: a tombstone goes out
    as is, and a data input of a record-local branch takes the consecutive
    run of its branch's outputs that are it, its children, or tombstones for
    its closing contributors (what a branch op emits when it drops the
    input). A data input of a holding branch takes the pieces it triggered,
    in the order its push released them, as the ops after the holding op
    returned them. A sentinel group goes out as what
    each holding branch released at the sentinel, in branch order, then one
    copy of the sentinel; the close group, last, as what each holding branch
    released at the end.

    Runners must keep this contract:

    - ``forward`` must watch for cancellation and return when the run is
      cancelled. :meth:`abort` cannot wake a ``forward`` that is blocked.
    - Whatever registers groups while the branch ops still work on earlier
      ones must call :meth:`wait_for_room` before each :meth:`register`, or
      a slow branch lets the rest of the stream pile up in open groups. Only
      that caller waits there; the branch ops only :meth:`put`, so they
      still finish the open groups.
    - After any error, including one raised by this aggregator, call
      :meth:`abort`. The one stop still goes out, whether the abort comes
      before or after the last :meth:`stop`.
    - ``register``, ``put``, ``stop`` and ``abort`` raise whatever ``forward``
      or ``forward_stop`` raises when the calling pump is the emitter. The
      groups that emitter already took are lost, so treat that error as
      fatal.
    - :func:`tag_branches` must run wherever U runs, before the routing edge
      sees U's records. That includes U being the fetch op, and U sitting in
      an earlier stage than the branch ops.
    """

    def __init__(
        self,
        merge: str,
        branches: Sequence[str],
        producers: Sequence[str],
        *,
        deterministic: bool,
        forward: Callable[[list[SampleRecord]], None],
        forward_stop: Callable[[], None],
        max_open_groups: int | None = None,
        holding: Collection[str] = (),
    ) -> None:
        """Build the aggregator for one merge.

        Args:
            merge: The merge's name, for error messages.
            branches: Branch names in the router's order.
            producers: Everything that sends a stop: U's routing edge and each
                branch op.
            deterministic: Release groups strictly in k order. Otherwise a
                data group goes out once it is complete; a sentinel group
                still waits for every earlier group, and later groups wait
                for it.
            forward: Sends one rebuilt group to J's input queue or the stage
                output. It may block, but must return when the run is
                cancelled.
            forward_stop: Sends the one stop, after the last group.
            max_open_groups: How many groups :meth:`wait_for_room` lets be
                open at once; ``None`` for no limit.
            holding: Branches with an op that holds records across groups;
                their pieces of a data group carry a trigger.

        Raises:
            ValueError: If ``producers`` repeats a name, ``max_open_groups``
                is below 1, or ``holding`` names no branch.
        """
        if len(set(producers)) != len(producers):
            raise ValueError(f"{merge}: producers must be unique: {list(producers)}")
        unknown = sorted(set(holding) - set(branches))
        if unknown:
            raise ValueError(f"{merge}: holding branches {unknown} are not branches")
        if max_open_groups is not None and max_open_groups < 1:
            raise ValueError(
                f"{merge}: max_open_groups must be at least 1, got {max_open_groups}"
            )
        self._merge = merge
        self._branches = frozenset(branches)
        self._holding = frozenset(holding)
        self._producers = frozenset(producers)
        self._deterministic = deterministic
        self._forward = forward
        self._forward_stop = forward_stop
        self._max_open_groups = max_open_groups
        self._lock = threading.Lock()
        # Notified whenever groups leave, so wait_for_room() can go on.
        self._room = threading.Condition(self._lock)
        self._groups: dict[int, _Group] = {}
        self._next_header = 0
        self._next_release = 0
        self._stopped: set[str] = set()
        self._emitting = False
        self._stop_sent = False
        self._aborted = False

    @property
    def open_groups(self) -> int:
        """Number of groups registered and not yet forwarded."""
        with self._lock:
            return len(self._groups)

    def wait_for_room(
        self, cancelled: Callable[[], bool], *, poll_s: float = 0.1
    ) -> bool:
        """Wait until fewer than ``max_open_groups`` groups are open.

        Groups leave once they are forwarded or dropped by :meth:`abort`.

        Args:
            cancelled: Checked at least every ``poll_s`` seconds while
                waiting; the wait gives up once it returns true.
            poll_s: How long to wait between checks of ``cancelled``.

        Returns:
            False if ``cancelled`` returned true first, so the caller should
            register nothing more; True otherwise, including after an abort.
        """
        with self._room:
            while (
                self._max_open_groups is not None
                and not self._aborted
                and len(self._groups) >= self._max_open_groups
            ):
                if cancelled():
                    return False
                self._room.wait(poll_s)
        return True

    def register(self, header: GroupHeader) -> None:
        """Open group ``header.k``. Headers arrive in k order, before any part.

        Raises:
            RuntimeError: If the header is out of order or expects a branch
                this merge does not have.
        """
        with self._lock:
            if self._aborted:
                return
            if header.k != self._next_header:
                raise RuntimeError(
                    f"{self._merge}: got the header of group {header.k}, "
                    f"expected group {self._next_header}"
                )
            unknown = sorted(set(header.expected) - self._branches)
            if unknown:
                raise RuntimeError(
                    f"{self._merge}: group {header.k} expects unknown branches {unknown}"
                )
            if header.close and not self._holding.issuperset(header.expected):
                raise RuntimeError(
                    f"{self._merge}: close group {header.k} expects branches "
                    f"{sorted(set(header.expected) - self._holding)}, which hold "
                    "no records"
                )
            self._next_header += 1
            self._groups[header.k] = _Group(header)
        self._emit()

    def put(self, part: Part) -> None:
        """Store one piece of a branch's output. Never blocks on the target.

        Raises:
            RuntimeError: If the group is not open, does not expect this
                branch, already has this piece, or the piece is out of range,
                changes the piece count, or has a trigger it must not have:
                only a holding branch's piece of a data group has one, unless
                it is empty, and it names one of that branch's inputs. A
                rejected piece changes nothing.
        """
        with self._lock:
            if self._aborted:
                return
            group = self._groups.get(part.k)
            if group is None:
                raise RuntimeError(
                    f"{self._merge}: branch {part.branch!r} returned a part of "
                    f"group {part.k}, which is not open"
                )
            pieces = group.pieces.get(part.branch)
            if pieces is None:
                raise RuntimeError(
                    f"{self._merge}: group {part.k} expects no part from branch "
                    f"{part.branch!r}"
                )
            if not 0 <= part.index < part.count:
                raise RuntimeError(
                    f"{self._merge}: branch {part.branch!r} sent piece "
                    f"{part.index} of {part.count} for group {part.k}"
                )
            count = group.counts.get(part.branch, part.count)
            if count != part.count:
                raise RuntimeError(
                    f"{self._merge}: branch {part.branch!r} sent piece "
                    f"{part.index} of {part.count} for group {part.k}, which has "
                    f"{count} pieces"
                )
            if part.index in pieces:
                raise RuntimeError(
                    f"{self._merge}: branch {part.branch!r} sent piece "
                    f"{part.index} of group {part.k} twice"
                )
            self._check_trigger(group.header, part)
            # Only a piece that passed every check records anything.
            group.counts[part.branch] = part.count
            pieces[part.index] = part
        self._emit()

    def _check_trigger(self, header: GroupHeader, part: Part) -> None:
        """Raise unless ``part``'s trigger fits its branch and group."""
        trigger = part.trigger
        if header.barrier or part.branch not in self._holding:
            if trigger is not None:
                raise RuntimeError(
                    f"{self._merge}: branch {part.branch!r} sent piece "
                    f"{part.index} of group {header.k} with trigger {trigger}; "
                    "only a holding branch's pieces of a data group have one"
                )
            return
        entries = header.entries
        if trigger is None and not part.records:
            return  # A slice that released nothing.
        if trigger is None or not 0 <= trigger < len(entries):
            raise RuntimeError(
                f"{self._merge}: holding branch {part.branch!r} sent piece "
                f"{part.index} of group {header.k} with trigger {trigger}, not an "
                f"index of its {len(entries)} entries"
            )
        entry = entries[trigger]
        if not isinstance(entry, Input) or entry.branch != part.branch:
            raise RuntimeError(
                f"{self._merge}: holding branch {part.branch!r} sent piece "
                f"{part.index} of group {header.k} triggered by entry {trigger}, "
                "which is not one of its inputs"
            )

    def stop(self, producer: str) -> None:
        """Record a producer's stop; the last one lets the stop go out.

        This holds after :meth:`abort` too, so the target still gets its one
        stop.

        Raises:
            ValueError: If ``producer`` is not one of the producers.
            RuntimeError: If it already stopped, or every producer has stopped
                while a group still misses parts. In that case the stop is
                still recorded and the target's stop is still owed;
                :meth:`abort` sends it.
        """
        with self._lock:
            if producer not in self._producers:
                raise ValueError(
                    f"{self._merge}: {producer!r} is not a producer "
                    f"({sorted(self._producers)})"
                )
            if producer in self._stopped:
                raise RuntimeError(f"{self._merge}: {producer!r} stopped twice")
            self._stopped.add(producer)
            if self._all_stopped():
                incomplete = sorted(
                    k for k, group in self._groups.items() if not group.complete()
                )
                if incomplete:
                    raise RuntimeError(
                        f"{self._merge}: every producer stopped, but groups "
                        f"{incomplete} still miss parts"
                    )
        self._emit()

    def _all_stopped(self) -> bool:
        # stop() admits only producers, each once.
        return len(self._stopped) == len(self._producers)

    def abort(self) -> None:
        """Drop every open group after an error; later deposits are ignored.

        An emitter stops forwarding the groups it already took. Stops still
        count: once every producer has stopped, ``forward_stop`` fires once,
        so J shuts down as an op's next op does after an error today, when the
        pump drops its pending results and still sends its stop. If every
        producer has already stopped, as when the last :meth:`stop` raised
        because groups missed parts, this call sends the stop, unless another
        pump is emitting, which then sends it.
        """
        with self._lock:
            self._aborted = True
            self._groups.clear()
            self._room.notify_all()
        self._emit()

    def _emit(self) -> None:
        """Forward ready groups, then the stop, unless another pump is emitting."""
        with self._lock:
            if self._emitting:
                return
            self._emitting = True
        try:
            while True:
                with self._lock:
                    ready = self._take_ready()
                    if ready:
                        self._room.notify_all()
                    send_stop = (
                        not ready
                        and not self._groups
                        and self._all_stopped()
                        and not self._stop_sent
                    )
                    if send_stop:
                        self._stop_sent = True
                    if not ready and not send_stop:
                        self._emitting = False
                        return
                for group in ready:
                    with self._lock:
                        if self._aborted:
                            break
                    records = self._rebuild(group)
                    if records:
                        self._forward(records)
                if send_stop:
                    self._forward_stop()
        except BaseException:
            with self._lock:
                self._emitting = False
            raise

    def _take_ready(self) -> list[_Group]:
        """Remove and return the groups that may go out now, in order."""
        ready: list[_Group] = []
        if self._deterministic:
            while True:
                group = self._groups.get(self._next_release)
                if group is None or not group.complete():
                    return ready
                del self._groups[self._next_release]
                self._next_release += 1
                ready.append(group)
        waiting = False
        for k in sorted(self._groups):
            group = self._groups[k]
            if group.header.barrier:
                # A sentinel goes out after every earlier group, and later
                # groups wait for it, so flushes land where they would in k
                # order. The close group goes out last.
                if waiting or not group.complete():
                    return ready
            elif not group.complete():
                waiting = True
                continue
            del self._groups[k]
            ready.append(group)
        return ready

    def _rebuild(self, group: _Group) -> list[SampleRecord]:
        """Return ``group``'s records in input order."""
        header = group.header
        if header.barrier:
            return self._rebuild_barrier(group)
        # Each holding branch's records, by the entry that triggered them.
        held: dict[int, list[SampleRecord]] = {}
        outputs: dict[str, list[SampleRecord]] = {}
        for name in header.expected:
            if name in self._holding:
                for part in group.parts(name):
                    if part.trigger is not None:
                        held.setdefault(part.trigger, []).extend(
                            self._checked(name, header.k, part.records)
                        )
            else:
                outputs[name] = [
                    record for part in group.parts(name) for record in part.records
                ]
        position = dict.fromkeys(outputs, 0)
        rebuilt: list[SampleRecord] = []
        for slot, entry in enumerate(header.entries):
            if isinstance(entry, SampleRecord):
                rebuilt.append(entry)
                continue
            if entry.branch in self._holding:
                rebuilt.extend(held.get(slot, ()))
                continue
            records = outputs[entry.branch]
            index = position[entry.branch]
            lookup = _Lookup.of(entry)
            while index < len(records) and _belongs(records[index].meta, entry, lookup):
                meta = records[index].meta
                stray = _stray_contributor(meta, entry, lookup)
                if stray is not None:
                    where = f"{self._merge}: branch {entry.branch!r}"
                    raise RuntimeError(_not_record_local(where, meta, stray))
                rebuilt.append(records[index])
                index += 1
            position[entry.branch] = index
        for name, records in outputs.items():
            if position[name] < len(records):
                stray = records[position[name]]
                raise RuntimeError(
                    f"{self._merge}: branch {name!r} returned record "
                    f"{stray.meta.cursor} in group {header.k}, which is not one of "
                    "its inputs, their child or a tombstone for one of their "
                    "closing contributors, in input order; branch ops must be "
                    "record-local"
                )
        return rebuilt

    def _rebuild_barrier(self, group: _Group) -> list[SampleRecord]:
        """Return a sentinel group's or the close group's records.

        Each holding branch's records go first, in branch order, then the
        sentinel. A record-local branch op returns only the sentinel.
        """
        header = group.header
        rebuilt: list[SampleRecord] = []
        for name in header.expected:
            records = [record for part in group.parts(name) for record in part.records]
            if name in self._holding:
                rebuilt.extend(
                    record
                    for record in self._checked(name, header.k, records)
                    if not _is_control(record.meta)
                )
                continue
            for record in records:
                if not _is_control(record.meta):
                    raise RuntimeError(
                        f"{self._merge}: branch {name!r} returned record "
                        f"{record.meta.cursor} for sentinel group {header.k}"
                    )
        if header.sentinel is not None:
            rebuilt.append(header.sentinel)
        return rebuilt

    def _checked(
        self, branch: str, k: int, records: list[SampleRecord]
    ) -> list[SampleRecord]:
        """Return a holding branch's records, which must be single records.

        Raises:
            TypeError: If one is a ``SampleBatch``, which no merge can place.
        """
        for record in records:
            if not isinstance(record, SampleRecord):
                raise TypeError(
                    f"{self._merge}: holding branch {branch!r} returned a "
                    f"{type(record).__name__} in group {k}; branches merge single "
                    "records"
                )
        return records
