"""Ops that hold records, for ``Pipeline.branch()`` holding-mode tests.

Public imports only, so tests outside ``tests/zephon/_internal`` can use
them. They opt in through ``Accumulator._holds_per_lane``, the internal hook
that lets an op other than ``PackSequences`` hold records in a branch:

- :class:`Combine` is an n:1 op that opts in to holding mode: its accumulator
  holds ``size`` records per lane, and ``process_many`` merges each batch it
  releases into one record.
- :class:`Hold` passes records on unchanged but holds ``size`` per lane, so
  in a branch the merge still emits later records of other branches first.
  It can also answer ``_holds_per_lane`` differently at plan time and at run
  time, which a runner must refuse.
- :class:`PassOthers` is the single-op reference a holding branch must
  match: it holds the records one branch takes in that branch's op's
  accumulator and passes every other record straight through.
- :class:`ApplyTo` runs a record-local op on the records it picks and passes
  the others through, so ``PassOthers`` followed by ``ApplyTo`` is what a
  branch with ops after its holding op must give.
- :class:`Children` splits each record into children, a 1:n record-local op.
- :func:`branch_op` gives the op a `Branch` method builds, such as
  ``pack_sequences``, for ``PassOthers`` or ``ApplyTo`` to wrap.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

from zephon.ops.accumulators import Accumulator, CountingAccumulator, ReadyBatch
from zephon.ops.base import BaseOp
from zephon.ops.children import pack_meta, spawn_child
from zephon.ops.traits import OpTraits
from zephon.pipeline import Branch
from zephon.types import SampleRecord


def branch_op(add: Callable[[Branch], Branch]) -> BaseOp:
    """Return the one op ``add`` puts in an empty `Branch`.

    A one-chain reference wraps it in :class:`PassOthers` or :class:`ApplyTo`,
    so it runs the op the branch it checks runs, built by the same method
    with the same arguments, as in ``branch_op(lambda b: b.pack_sequences(8))``.
    """
    (held,) = add(Branch("reference"))._held
    return held.op


class HoldingCounting(CountingAccumulator[SampleRecord]):
    """Batches ``max_batch`` records per lane and may hold them in a branch.

    With ``flush_on_exhausted``, a source-exhaustion notice for a lane
    releases what the lane holds.
    """

    def __init__(self, max_batch: int, *, flush_on_exhausted: bool = False) -> None:
        super().__init__(max_batch)
        self._flush_on_exhausted = flush_on_exhausted

    @property
    def _holds_per_lane(self) -> bool:
        return True

    def on_source_exhausted(
        self, lane_id: int, component_id: int
    ) -> list[ReadyBatch[SampleRecord]]:
        if not self._flush_on_exhausted:
            return []
        return self.flush(lane_id=lane_id)


def combine(
    records: Sequence[SampleRecord],
    join: Callable[[list[Any]], Any] | None = None,
) -> SampleRecord:
    """Merge one lane's records into one, which names each as a contributor.

    ``join`` builds its payload from theirs; by default it is
    ``{"combined": [...]}``.
    """
    first = records[0].meta
    counts: dict[int, int] = {}
    for record in records:
        for component, count in record.meta.component_sample_counts.items():
            counts[component] = counts.get(component, 0) + count
    meta = pack_meta(
        first.cursor.child(0),
        [ref for record in records for ref in record.meta.contribution_refs()],
        lane_id=first.lane_id,
        component_sample_counts=counts,
    )
    payloads = [record.payload for record in records]
    payload = {"combined": payloads} if join is None else join(payloads)
    return SampleRecord(meta=meta, payload=payload)


class Combine(BaseOp):
    """Merges every ``size`` records of a lane into one, holding the rest.

    Its accumulator sets ``_holds_per_lane``, so it may end a branch.

    Args:
        size: How many records make one.
        keeps_order: What ``preserves_cursor_order`` claims. A holding op
            emits B1 before a held A1 whatever it claims.
        flush_on_exhausted: Release a lane's held records when one of its
            sources runs out.
        join: Builds the merged record's payload from theirs; by default it
            is ``{"combined": [...]}``.
    """

    def __init__(
        self,
        size: int,
        *,
        keeps_order: bool = False,
        flush_on_exhausted: bool = False,
        join: Callable[[list[Any]], Any] | None = None,
    ) -> None:
        super().__init__()
        self.size = size
        self.keeps_order = keeps_order
        self.flush_on_exhausted = flush_on_exhausted
        self.join = join

    def traits(self) -> OpTraits:
        return OpTraits(
            preserves_cursor_order=self.keeps_order,
            preserves_records=False,
            indexable=False,
        )

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[SampleRecord]:
        return HoldingCounting(self.size, flush_on_exhausted=self.flush_on_exhausted)

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        return [combine(elems, self.join)]


class Hold(BaseOp):
    """Passes records on unchanged, ``size`` of a lane at a time.

    It keeps cursor order and is indexable, yet in a branch its accumulator
    holds records per lane, so the merge emits B1 before a held A1.

    Args:
        size: How many records of a lane each batch takes.
        holds: When its accumulator sets ``_holds_per_lane``: ``"always"``,
            or, misbehaving on purpose, only ``"at_plan"``, when built with
            the planner's empty ``ctx``, or only ``"at_run"``.
    """

    def __init__(
        self, size: int, *, holds: Literal["always", "at_plan", "at_run"] = "always"
    ) -> None:
        super().__init__()
        self.size = size
        self.holds = holds

    def traits(self) -> OpTraits:
        return OpTraits(
            preserves_cursor_order=True, preserves_records=True, indexable=True
        )

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[SampleRecord]:
        at_run = bool(ctx)
        holding = {"always": True, "at_plan": not at_run, "at_run": at_run}
        if holding[self.holds]:
            return HoldingCounting(self.size)
        return CountingAccumulator(self.size)

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        return list(elems)


class _OnlyTaken(Accumulator[SampleRecord]):
    """Holds the records ``takes`` picks in ``inner``; passes each other one."""

    def __init__(
        self,
        inner: Accumulator[SampleRecord],
        takes: Callable[[SampleRecord], bool],
    ) -> None:
        self._inner = inner
        self._takes = takes

    @property
    def reads_payload(self) -> bool:
        return True

    def push_many(
        self, elems: Sequence[SampleRecord]
    ) -> list[ReadyBatch[SampleRecord]]:
        ready: list[ReadyBatch[SampleRecord]] = []
        for elem in elems:
            if self._takes(elem):
                ready.extend(self._inner.push_many([elem]))
            else:
                ready.append(([elem], 0))
        return ready

    def flush(
        self, *, reset: bool = False, lane_id: int | None = None
    ) -> list[ReadyBatch[SampleRecord]]:
        return self._inner.flush(reset=reset, lane_id=lane_id)

    def has_pending_data(self, lane_id: int | None = None) -> bool:
        return self._inner.has_pending_data(lane_id)

    def on_source_exhausted(
        self, lane_id: int, component_id: int
    ) -> list[ReadyBatch[SampleRecord]]:
        return self._inner.on_source_exhausted(lane_id, component_id)


class PassOthers(BaseOp):
    """One op that runs ``inner`` on the records one branch takes.

    The records ``takes`` picks go into ``inner``'s accumulator one at a
    time; every other record is a batch of its own, which passes through.
    This is what a branch whose last op is ``inner`` must give, with the
    other branches' ops before it in the chain.

    Args:
        inner: The holding op.
        takes: Whether a record's payload goes to ``inner``'s branch.
    """

    def __init__(self, inner: BaseOp, takes: Callable[[Any], bool]) -> None:
        super().__init__()
        self.inner = inner
        self.takes = takes

    def traits(self) -> OpTraits:
        return OpTraits(
            preserves_cursor_order=False, preserves_records=False, indexable=False
        )

    def setup(self, ctx: Any) -> None:
        self.inner.setup(ctx)

    def teardown(self) -> None:
        self.inner.teardown()

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[SampleRecord]:
        inner = self.inner.accumulator(deterministic=deterministic, ctx=ctx)
        return _OnlyTaken(inner, self._taken)

    def _taken(self, record: SampleRecord) -> bool:
        payload = record.payload
        return isinstance(payload, dict) and self.takes(payload)

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        # A record passed through is alone in its batch, and the inner
        # accumulator's batches hold what the branch takes, or what it built
        # from them (a packer's deferred bins).
        if len(elems) == 1 and isinstance(elems[0].payload, dict):
            if not self.takes(elems[0].payload):
                return list(elems)
        return self.inner.process_many(elems)


class ApplyTo(BaseOp):
    """Runs a record-local op on the records ``takes`` picks; passes the others.

    After ``PassOthers``, with ``takes`` picking what the holding op made,
    this is what a branch must give whose holding op ``inner`` follows: the
    ops after a holding op run on its output alone.

    Args:
        inner: A record-local op.
        takes: Whether a record's payload goes to ``inner``.
    """

    def __init__(self, inner: BaseOp, takes: Callable[[Any], bool]) -> None:
        super().__init__()
        self.inner = inner
        self.takes = takes

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=True, indexable=False)

    def setup(self, ctx: Any) -> None:
        self.inner.setup(ctx)

    def teardown(self) -> None:
        self.inner.teardown()

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        out: list[SampleRecord] = []
        for record in elems:
            if self.takes(record.payload):
                out.extend(self.inner.process_many([record]))
            else:
                out.append(record)
        return out


class Children(BaseOp):
    """Splits each record into ``count`` children, numbered in ``"part"``.

    Each child copies its parent's payload; the last one closes what the
    parent closed.
    """

    def __init__(self, count: int = 2) -> None:
        super().__init__()
        self.count = count

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=True, indexable=False)

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        return [
            SampleRecord(
                meta=spawn_child(
                    record.meta, index, is_last_child=index == self.count - 1
                ),
                payload={**record.payload, "part": index},
            )
            for record in elems
            for index in range(self.count)
        ]
