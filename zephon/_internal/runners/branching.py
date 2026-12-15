# Copyright 2026 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Runtime pieces of ``Pipeline.branch()``: routing, counting and the join.

A branch point runs in three places:

- U's workers route each record U outputs right after ``process_many``.
  When the branch ops run in U's stage on a concurrent runner, the worker
  cuts its result by branch (:func:`split_branches`): it returns the records
  grouped per branch, with one byte per record that says where each one
  goes. Otherwise (the inline runner, or U ending an earlier stage) the
  worker tags each record with its branch index in its metadata
  (:func:`tag_branches`). Either happens wherever U runs, even when U is the
  fetch op.
- U's routing edge (:class:`RoutingEdge`), on a pump thread or the feeder,
  cuts each result of U into a group: a :class:`GroupHeader` for the
  aggregator, a :class:`Slice` for each branch op, and a finished
  :class:`Part` for each passthrough branch. A result cut in the worker is
  only sliced into lists here; a tagged one is read record by record, and
  its tags removed. Nothing after the edge sees a tag.
- The :class:`BranchAggregator` collects each branch's parts, rebuilds every
  group in input order and forwards it to the op after the branches (J). A
  part may say how many records each of its inputs gave (``Part.counts``,
  which a branch op's worker works out with :func:`output_counts`); then the
  rebuild is one pass that reads no record. Without counts it matches each
  output to its input by cursor.

Only U's workers read a payload. The routing edge and the aggregator read
metadata alone, so payloads that reach a pump still encoded (lazy) stay that
way. This module owns no thread or queue: the runners wire these pieces in.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import NamedTuple, cast

from zephon._internal.branching import Router
from zephon._internal.graph import Merge
from zephon.types import SampleBatch, SampleCursor, SampleMeta, SampleRecord

BRANCH_TAG = "_branch"
"""Metadata tag that carries a record's branch index from U's worker to U's edge."""

TOMBSTONE_CODE = 254
"""Route code of a tombstone in a result cut by :func:`split_branches`."""

CONTROL_CODE = 255
"""Route code of a flush or end-of-data sentinel in a cut result."""

MAX_SPLIT_BRANCHES = TOMBSTONE_CODE
"""Most branches a split may have for :func:`split_branches`: one byte a record."""


def split_branches(
    items: Iterable[SampleRecord | SampleBatch], router: Router, split: str
) -> tuple[list[SampleRecord], bytes]:
    """Cut ``items`` by branch, for the routing edge's :meth:`RoutingEdge.route_split`.

    U's worker calls this right after ``process_many``, while payloads are
    decoded, when its routing edge runs in the same stage. It reads each
    data record's branch and changes no record.

    Args:
        items: What U's ``process_many`` returned.
        router: The split's router; it has at most
            :data:`MAX_SPLIT_BRANCHES` branches.
        split: The split's name, for error messages.

    Returns:
        The records and the route codes. The codes hold one byte per record
        in input order: its branch index, :data:`TOMBSTONE_CODE` or
        :data:`CONTROL_CODE`. Flush and end-of-data sentinels cut the
        records into runs, and each sentinel stays between its runs. Each
        run lists the records of branch 0 in input order, then those of
        branch 1 and so on, then its tombstones.

    Raises:
        TypeError: If an item is not a ``SampleRecord``; a split never comes
            after a batch.
        RuntimeError: If the router fails on a record. The message names the
            split and the record's cursor.
    """
    by_branch: list[list[SampleRecord]] = [[] for _ in router.branches]
    tombstones: list[SampleRecord] = []
    records: list[SampleRecord] = []
    codes = bytearray()

    def close_run() -> None:
        for branch in by_branch:
            records.extend(branch)
            branch.clear()
        records.extend(tombstones)
        tombstones.clear()

    for item in items:
        if not isinstance(item, SampleRecord):
            raise TypeError(f"{split} routes single records, got {type(item).__name__}")
        meta = item.meta
        if meta.is_sentinel:
            if meta.tombstone:
                tombstones.append(item)
                codes.append(TOMBSTONE_CODE)
            else:
                close_run()
                records.append(item)
                codes.append(CONTROL_CODE)
            continue
        try:
            index = router.index(item.payload)
        except Exception as exc:
            raise RuntimeError(
                f"the router of {split} failed on record {meta.cursor}: {exc}"
            ) from exc
        by_branch[index].append(item)
        codes.append(index)
    close_run()
    return records, bytes(codes)


def tag_branches(
    items: Iterable[SampleRecord | SampleBatch], router: Router, split: str
) -> list[SampleRecord]:
    """Return ``items`` with each data record tagged with its branch index.

    U's worker calls this right after ``process_many``, while payloads are
    decoded, unless it cuts its result with :func:`split_branches`. Runners
    must route wherever U runs: in the fetch stage when U is the fetch op,
    and in U's stage when the branch ops run in a later one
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
    """

    cursor: SampleCursor
    branch: str
    closers: tuple[SampleCursor, ...] = ()


@dataclass(frozen=True)
class GroupHeader:
    """What the aggregator needs to rebuild group ``k`` in input order.

    A header describes its inputs one of two ways. One cut from tagged
    records lists ``entries``. One cut in U's worker leaves ``entries`` empty
    and gives ``order`` and ``tombstones`` instead, which name no cursor, so
    every part of its group must carry counts.

    Attributes:
        k: Group number, in the order U emitted its results.
        entries: The group's inputs in input order: an :class:`Input` for each
            data record, or a tombstone record, which goes out unchanged.
        expected: Branches that return a part for this group, in the router's
            order.
        sentinel: For a sentinel group, the sentinel, which goes out once;
            ``None`` for a data group.
        order: For a header cut in U's worker, one byte per input in input
            order: the branch index of a data record (into the router's
            branches), or :data:`TOMBSTONE_CODE`.
        tombstones: With ``order``, the group's tombstones in input order.
    """

    k: int
    entries: tuple[Input | SampleRecord, ...]
    expected: tuple[str, ...]
    sentinel: SampleRecord | None = None
    order: bytes | None = None
    tombstones: tuple[SampleRecord, ...] = ()


@dataclass(frozen=True)
class Slice:
    """The records of group ``k`` that go to one branch op, in input order."""

    k: int
    records: list[SampleRecord]


@dataclass(frozen=True)
class Part:
    """Piece ``index`` of ``count`` of one branch's output for group ``k``.

    A branch op can cut a slice into several batches, so its output for a
    group can come back in several pieces, in any order. Each piece holds
    the outputs of a run of the slice's records, in input order.

    Attributes:
        k: Group number.
        branch: Branch name.
        index: Which piece this is, in the order of the slice's records.
        count: How many pieces the branch returns for the group.
        records: The piece's outputs, in input order.
        counts: How many outputs each input of the piece gave, in input
            order, if known; :func:`output_counts` works them out. ``None``
            makes the aggregator match outputs to inputs by cursor.
    """

    k: int
    branch: str
    index: int
    count: int
    records: list[SampleRecord]
    counts: tuple[int, ...] | None = None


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

    Each result becomes group k, numbered in the order U emits results, so k
    is deterministic when U emits in seq order. :meth:`route` reads the
    branch index that :func:`tag_branches` wrote on each record and removes
    it, touching only metadata: branch ops, the aggregator and J see each
    record's original tags, and a payload is never read.
    :meth:`route_split` takes a result :func:`split_branches` already cut,
    and only slices it.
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

        A result is one group. A flush or end-of-data sentinel is a group of
        its own that goes to every branch op, so a result holding one is cut
        around it. Tombstones stay in the header in input order. An empty
        result makes no group.

        Raises:
            TypeError: If an item is not a ``SampleRecord``.
            RuntimeError: If a data record carries no branch index.
        """
        groups: list[RoutedGroup] = []
        run: list[SampleRecord] = []
        for item in items:
            if not isinstance(item, SampleRecord):
                raise TypeError(
                    f"{self._split} routes single records, got {type(item).__name__}"
                )
            if _is_control(item.meta):
                if run:
                    groups.append(self._data_group(run))
                    run = []
                groups.append(self._sentinel_group(item))
            else:
                run.append(item)
        if run:
            groups.append(self._data_group(run))
        return groups

    def route_split(self, items: list[SampleRecord], codes: bytes) -> list[RoutedGroup]:
        """Cut one result of U that :func:`split_branches` cut into groups.

        It makes the same groups as :meth:`route` would from the tagged
        result, but reads no record: each run of data records and tombstones
        is one group, sliced from ``items`` by the counts in ``codes``, and
        each flush or end-of-data sentinel is a group of its own.

        Raises:
            RuntimeError: If ``codes`` does not describe ``items``.
        """
        groups: list[RoutedGroup] = []
        position = 0
        start = 0
        end_of_codes = len(codes)
        while start < end_of_codes:
            end = codes.find(CONTROL_CODE, start)
            if end < 0:
                end = end_of_codes
            if end > start:
                order = codes[start:end]
                groups.append(self._split_group(items, position, order))
                position += end - start
            if end < end_of_codes:
                groups.append(self._sentinel_group(items[position]))
                position += 1
            start = end + 1
        if position != len(items):
            raise RuntimeError(
                f"{self._split}: U's worker cut {len(items)} records but "
                f"described {position}"
            )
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
            entries.append(Input(record.meta.cursor, branch, _closers(record.meta)))
            by_branch.setdefault(branch, []).append(record)
        expected = tuple(name for name in self._branches if name in by_branch)
        slices = {
            name: Slice(k, by_branch[name])
            for name in expected
            if name not in self._passthrough
        }
        parts = [
            Part(k, name, 0, 1, by_branch[name])
            for name in expected
            if name in self._passthrough
        ]
        return RoutedGroup(GroupHeader(k, tuple(entries), expected), slices, parts)

    def _split_group(
        self, items: list[SampleRecord], position: int, order: bytes
    ) -> RoutedGroup:
        """Slice one run of a cut result, starting at ``position``, into a group.

        Raises:
            RuntimeError: If ``order`` holds a code that is no branch, or
                describes more records than ``items`` holds.
        """
        k = self._take_k()
        end = position + len(order)
        expected: list[str] = []
        slices: dict[str, Slice] = {}
        parts: list[Part] = []
        for index, name in enumerate(self._branches):
            size = order.count(index)
            if not size:
                continue
            records = items[position : position + size]
            position += size
            expected.append(name)
            if name in self._passthrough:
                parts.append(Part(k, name, 0, 1, records, (1,) * size))
            else:
                slices[name] = Slice(k, records)
        tombstones = tuple(items[position:end])
        if end > len(items) or position + order.count(TOMBSTONE_CODE) != end:
            raise RuntimeError(
                f"{self._split}: U's worker sent route codes {list(order)} that "
                f"do not describe its records; branches: {list(self._branches)}"
            )
        header = GroupHeader(k, (), tuple(expected), order=order, tombstones=tombstones)
        return RoutedGroup(header, slices, parts)

    def _sentinel_group(self, sentinel: SampleRecord) -> RoutedGroup:
        k = self._take_k()
        header = GroupHeader(k, (), self._ops, sentinel)
        return RoutedGroup(
            header, {name: Slice(k, [sentinel]) for name in self._ops}, []
        )


class _Group:
    """An open group: its header and the pieces each branch has returned."""

    __slots__ = ("header", "pieces", "totals")

    def __init__(self, header: GroupHeader) -> None:
        self.header = header
        # Branch name to how many pieces it returns, once one has arrived.
        self.totals: dict[str, int] = {}
        self.pieces: dict[str, dict[int, Part]] = {name: {} for name in header.expected}

    def complete(self) -> bool:
        return all(
            name in self.totals and len(pieces) == self.totals[name]
            for name, pieces in self.pieces.items()
        )


def _closers(meta: SampleMeta) -> tuple[SampleCursor, ...]:
    """The cursors of the closing contributors of the record with ``meta``."""
    return tuple(ref.cursor for ref in meta.contributors if ref.is_last_child)


def _descends(meta: SampleMeta, cursor: SampleCursor) -> bool:
    """Whether ``meta`` is the record at ``cursor`` or one of its children."""
    lineage = cursor.lineage
    return (
        meta.chunk_id == cursor.chunk_id
        and meta.chunk_offset == cursor.chunk_offset
        and meta.sample_id == cursor.sample_id
        and meta.lineage[: len(lineage)] == lineage
    )


def _belongs(
    meta: SampleMeta, cursor: SampleCursor, closers: tuple[SampleCursor, ...]
) -> bool:
    """Whether a branch op's output ``meta`` came from the input at ``cursor``.

    It did if it is the input or one of its children, or a tombstone for one
    of the input's closing contributors (``closers``), which is what a dropped
    input becomes.
    """
    if _is_control(meta):
        return False
    if _descends(meta, cursor):
        return True
    return meta.tombstone and meta.cursor in closers


_InputKey = tuple[SampleCursor, tuple[SampleCursor, ...]]
"""An input's cursor and the cursors of its closing contributors."""


def _attribute(
    inputs: Iterable[_InputKey], outputs: Sequence[SampleRecord]
) -> tuple[list[int], int]:
    """Match a branch op's outputs to its inputs, in input order.

    Each input takes the consecutive run of outputs that came from it.

    Args:
        inputs: Each input's cursor and closing contributors, in input order.
        outputs: What the op returned for them.

    Returns:
        How many outputs each input took, and how many outputs were taken
        in all. Fewer than ``len(outputs)`` means the next output came from
        none of the inputs, in input order.
    """
    counts: list[int] = []
    index = 0
    end = len(outputs)
    for cursor, closers in inputs:
        start = index
        while index < end and _belongs(outputs[index].meta, cursor, closers):
            index += 1
        counts.append(index - start)
    return counts, index


def _keys(records: Iterable[SampleRecord]) -> list[_InputKey]:
    return [(record.meta.cursor, _closers(record.meta)) for record in records]


def output_counts(
    inputs: Sequence[SampleRecord], outputs: Sequence[SampleRecord]
) -> tuple[int, ...] | None:
    """How many of ``outputs`` each of a branch op's ``inputs`` gave.

    A branch op's worker calls this after ``process_many`` on a batch of data
    records, so the merge can rebuild groups without reading records.

    Returns:
        One count per input, in input order, or ``None`` if an output came
        from none of the inputs in input order: then the op is not
        record-local, and the pump that deposits the result reports it.
    """
    if len(outputs) == len(inputs) and all(
        output.meta is record.meta for output, record in zip(outputs, inputs)
    ):
        # Each output kept its input's metadata: one record for each input.
        return (1,) * len(inputs)
    counts, taken = _attribute(_keys(inputs), outputs)
    return tuple(counts) if taken == len(outputs) else None


def count_outputs_or_raise(
    merge: str,
    branch: str,
    groups: Sequence[tuple[int, int]],
    inputs: Sequence[SampleRecord],
    outputs: Sequence[SampleRecord],
) -> tuple[int, ...]:
    """Count a branch op's outputs per input on the pump, when its worker did not.

    Args:
        merge: The merge's name, for error messages.
        branch: The branch's name, for error messages.
        groups: The group number and input count of each run of ``inputs``,
            in order; they cover every input.
        inputs: The batch the op ran on, data records only.
        outputs: What it returned.

    Returns:
        How many outputs each input gave, in input order.

    Raises:
        RuntimeError: If an output came from none of the inputs in input
            order. The message names the group of the last input that gave
            an output before it.
    """
    counts, taken = _attribute(_keys(inputs), outputs)
    if taken == len(outputs):
        return tuple(counts)
    k = groups[0][0]
    first = 0
    for group, size in groups:
        if any(counts[first : first + size]):
            k = group
        first += size
    raise stray_output(merge, branch, outputs[taken], k)


def stray_output(merge: str, branch: str, record: SampleRecord, k: int) -> RuntimeError:
    """The error for an output of ``branch`` in group ``k`` that has no input."""
    return RuntimeError(
        f"{merge}: branch {branch!r} returned record {record.meta.cursor} in "
        f"group {k}, which is not one of its inputs, their child or a "
        "tombstone for one of their closing contributors, in input order; "
        "branch ops must be record-local"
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
    as is, and a data input takes the consecutive run of its branch's outputs
    that are it, its children, or tombstones for its closing contributors
    (what a branch op emits when it drops the input). A sentinel group goes
    out as one copy of the sentinel.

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
    - U's worker must route wherever U runs, before the routing edge sees
      U's records: :func:`split_branches` when the edge runs in U's stage on
      a concurrent runner, :func:`tag_branches` otherwise. That includes U
      being the fetch op, and U sitting in an earlier stage than the branch
      ops.
    - A part of a group whose header has ``order`` must carry counts.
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

        Raises:
            ValueError: If ``producers`` repeats a name, or
                ``max_open_groups`` is below 1.
        """
        if len(set(producers)) != len(producers):
            raise ValueError(f"{merge}: producers must be unique: {list(producers)}")
        if max_open_groups is not None and max_open_groups < 1:
            raise ValueError(
                f"{merge}: max_open_groups must be at least 1, got {max_open_groups}"
            )
        self._merge = merge
        self._branches = frozenset(branches)
        # Branch names by route code, and route codes by name.
        self._names = tuple(branches)
        self._index = {name: index for index, name in enumerate(branches)}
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
            self._next_header += 1
            self._groups[header.k] = _Group(header)
        self._emit()

    def put(self, part: Part) -> None:
        """Store one piece of a branch's output. Never blocks on the target.

        Raises:
            RuntimeError: If the group is not open, does not expect this
                branch, already has this piece, or the piece is out of range
                or changes the piece count. A rejected piece changes nothing.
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
            count = group.totals.setdefault(part.branch, part.count)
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
            pieces[part.index] = part
        self._emit()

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
            if group.header.sentinel is not None:
                # A sentinel goes out after every earlier group, and later
                # groups wait for it, so flushes land where they would in k
                # order.
                if waiting or not group.complete():
                    return ready
            elif not group.complete():
                waiting = True
                continue
            del self._groups[k]
            ready.append(group)
        return ready

    def _rebuild(self, group: _Group) -> list[SampleRecord]:
        """Return ``group``'s records in input order.

        Each branch's pieces are joined in index order. A branch whose
        pieces all carry counts needs no matching; the others are matched to
        the header's entries by cursor, which checks that each output came
        from its input. Then one pass over the inputs in input order takes
        each one's outputs from its branch.

        Raises:
            RuntimeError: If a branch returned a record that came from none
                of its inputs in input order, or counts that do not fit its
                records.
        """
        header = group.header
        outputs: dict[str, list[SampleRecord]] = {}
        counts: dict[str, tuple[int, ...] | None] = {}
        for name, pieces in group.pieces.items():
            parts = [pieces[index] for index in range(len(pieces))]
            if len(parts) == 1:
                outputs[name] = parts[0].records
                counts[name] = parts[0].counts
            else:
                outputs[name] = [record for part in parts for record in part.records]
                counts[name] = (
                    None
                    if any(part.counts is None for part in parts)
                    else tuple(n for part in parts for n in cast(tuple, part.counts))
                )
        if header.sentinel is not None:
            for name, records in outputs.items():
                for record in records:
                    if not _is_control(record.meta):
                        raise RuntimeError(
                            f"{self._merge}: branch {name!r} returned record "
                            f"{record.meta.cursor} for sentinel group {header.k}"
                        )
            return [header.sentinel]
        if header.order is not None:
            order: Sequence[int] = header.order
            tombstones: Sequence[SampleRecord] = header.tombstones
        else:
            order, tombstones = self._order_of(header, outputs, counts)
        names = self._names
        by_index = [outputs.get(name, []) for name in names]
        counts_by_index: list[tuple[int, ...]] = []
        for index, name in enumerate(names):
            got = counts.get(name)
            if got is None:
                if name in outputs:
                    raise RuntimeError(
                        f"{self._merge}: branch {name!r} sent no counts for group "
                        f"{header.k}, whose header names no cursors"
                    )
                got = ()
            if len(got) != order.count(index) or sum(got) != len(by_index[index]):
                raise RuntimeError(
                    f"{self._merge}: branch {name!r} returned {len(by_index[index])} "
                    f"records for group {header.k} with counts for {len(got)} of "
                    f"its {order.count(index)} inputs that add up to {sum(got)}"
                )
            counts_by_index.append(got)
        return _interleave(order, tombstones, by_index, counts_by_index)

    def _order_of(
        self,
        header: GroupHeader,
        outputs: dict[str, list[SampleRecord]],
        counts: dict[str, tuple[int, ...] | None],
    ) -> tuple[list[int], list[SampleRecord]]:
        """Read a header's entries as route codes, matching uncounted outputs.

        Fills in ``counts`` for each branch that sent none by matching its
        outputs to its entries by cursor.

        Raises:
            RuntimeError: If an output came from none of its branch's inputs
                in input order.
        """
        index_of = self._index
        order: list[int] = []
        tombstones: list[SampleRecord] = []
        inputs: dict[str, list[_InputKey]] = {name: [] for name in outputs}
        for entry in header.entries:
            if isinstance(entry, SampleRecord):
                order.append(TOMBSTONE_CODE)
                tombstones.append(entry)
                continue
            order.append(index_of[entry.branch])
            keys = inputs.get(entry.branch)
            if keys is not None:
                keys.append((entry.cursor, entry.closers))
        for name, records in outputs.items():
            if counts[name] is not None:
                continue
            found, taken = _attribute(inputs[name], records)
            if taken < len(records):
                raise stray_output(self._merge, name, records[taken], header.k)
            counts[name] = tuple(found)
        return order, tombstones


def _interleave(
    order: Sequence[int],
    tombstones: Sequence[SampleRecord],
    outputs: Sequence[Sequence[SampleRecord]],
    counts: Sequence[tuple[int, ...]],
) -> list[SampleRecord]:
    """Put a group's outputs back in input order, in one pass over its inputs.

    Args:
        order: Each input's branch index, or :data:`TOMBSTONE_CODE`, in input
            order.
        tombstones: The group's tombstones, in input order.
        outputs: By branch index, the branch's outputs in input order.
        counts: By branch index, how many outputs each of its inputs gave;
            they add up to that branch's outputs.
    """
    if all(branch.count(1) == len(branch) for branch in counts):
        # Every input gave exactly one record: take them in turn.
        take = {index: iter(records).__next__ for index, records in enumerate(outputs)}
        take[TOMBSTONE_CODE] = iter(tombstones).__next__
        return [take[code]() for code in order]
    rebuilt: list[SampleRecord] = []
    position = [0] * len(outputs)
    seen = [0] * len(outputs)
    next_tombstone = 0
    for code in order:
        if code == TOMBSTONE_CODE:
            rebuilt.append(tombstones[next_tombstone])
            next_tombstone += 1
            continue
        given = counts[code][seen[code]]
        seen[code] += 1
        start = position[code]
        if given == 1:
            rebuilt.append(outputs[code][start])
        elif given:
            rebuilt.extend(outputs[code][start : start + given])
        position[code] = start + given
    return rebuilt
