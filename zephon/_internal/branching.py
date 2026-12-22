# Copyright 2026 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Routing metadata and plan-time rules for ``Pipeline.branch()``.

A ``branch()`` call adds a ``Split`` vertex after the op before the branches
(U) and a ``Merge`` vertex after the branches. The split holds a
:class:`Router`. Each branch op is an ordinary graph node whose only input is
the split. A passthrough branch has no op: the merge reads the split for it, so
its records go straight from the split to the merge. The op added after the
branches (J) takes the merge as its only input.

The router runs in U's workers: right after U's ``process_many``, each record
U outputs gets its branch. Payloads that reach a pump thread still encoded
(lazy) are never decoded there to route them.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from zephon._internal.ops.batch import Batch
from zephon._internal.ops.ensure_mixture import EnsureMixture
from zephon._internal.ops.map_transform import MapBatchTransform
from zephon._internal.ops.pack_sequences import PackSequences
from zephon._internal.ops.shuffle_buffer import ShuffleBuffer
from zephon.ops.accumulators import (
    Accumulator,
    CountingAccumulator,
    PassthroughAccumulator,
)
from zephon.ops.base import BaseOp
from zephon.types import SamplePayload

if TYPE_CHECKING:
    from zephon._internal.graph import Node

_BATCHING_ONLY_ACCUMULATORS = (CountingAccumulator, PassthroughAccumulator)
_BATCH_OUTPUT = "it outputs SampleBatch, and a branch merges single records"


@dataclass(frozen=True)
class Router:
    """Routes each record a split receives to exactly one named branch.

    Attributes:
        by: Returns a branch name for a record's payload. It runs in the
            workers of the op before the branch, so it must be deterministic,
            read only the payload, and pickle with cloudpickle like an op.
        branches: Branch names in declaration order.
        default: Branch for keys that name no branch; ``None`` raises.
    """

    by: Callable[[SamplePayload], str]
    branches: tuple[str, ...]
    default: str | None = None
    _names: frozenset[str] = field(init=False, repr=False, compare=False)
    _index: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Validate names and cache them for lookups."""
        if not self.branches:
            raise ValueError("a router needs at least one branch")
        names = frozenset(self.branches)
        if len(names) != len(self.branches):
            raise ValueError(f"branch names must be unique: {list(self.branches)}")
        if self.default is not None and self.default not in names:
            raise ValueError(
                f"default={self.default!r} names no branch; "
                f"branches: {list(self.branches)}"
            )
        object.__setattr__(self, "_names", names)
        index = {name: position for position, name in enumerate(self.branches)}
        object.__setattr__(self, "_index", index)

    def route(self, payload: SamplePayload) -> str:
        """Return the branch name for ``payload``."""
        key = self.by(payload)
        if key in self._names:
            return key
        if self.default is not None:
            return self.default
        raise ValueError(
            f"branch router returned {key!r}, which names no branch "
            f"(branches: {list(self.branches)}); return one of them or pass "
            "default= to branch()"
        )

    def index(self, payload: SamplePayload) -> int:
        """Return the position in ``branches`` of the branch for ``payload``."""
        return self._index[self.route(payload)]

    def identity(self) -> tuple[Any, ...]:
        """Return a stable, hashable description for plan fingerprints.

        ``by`` enters only by module and qualified name, so two lambdas in one
        scope look alike (``<lambda>``). That matches ``map_transform``, whose
        function stays out of the fingerprint entirely. Hashing the source or
        bytecode would tie plan ids to formatting and the Python version.
        """
        by = self.by
        return (
            getattr(by, "__module__", None),
            getattr(by, "__qualname__", type(by).__qualname__),
            self.branches,
            self.default,
        )


def record_local_violation(node: "Node[Any]") -> str | None:
    """Return why ``node`` cannot run inside a branch record by record, or ``None``.

    A record-local branch op must give the same output however the runner
    cuts its input into batches, because the runner flushes it after every
    slice: every output descends from one input in input order, its traits
    do not depend on batch shape or serial state, its accumulator only sets
    batch boundaries and keeps every record through a flush, and it outputs
    single records, which the merge places.
    Every branch op but the one that holds records, if any, runs this way,
    before or after that one.
    """
    traits = node.op.traits()
    if not traits.preserves_cursor_order:
        return "it does not preserve cursor order (preserves_cursor_order=False)"
    if traits.batch_shape_sensitive:
        return "its output depends on batch shape (batch_shape_sensitive=True)"
    if traits.requires_serial_state:
        return "it keeps serial state across calls (requires_serial_state=True)"
    accumulator = _plan_accumulator(node.op)
    if isinstance(accumulator, str):
        return accumulator
    if type(accumulator) not in _BATCHING_ONLY_ACCUMULATORS:
        return (
            f"its accumulator {type(accumulator).__name__} may hold records "
            "across batches; branch ops need a CountingAccumulator or "
            "PassthroughAccumulator"
        )
    if isinstance(node.op, (Batch, MapBatchTransform)):
        return _BATCH_OUTPUT
    if isinstance(accumulator, CountingAccumulator) and accumulator._drop_last:
        return (
            "its accumulator drops a partial batch at a flush (drop_last=True), "
            "and the runner flushes branch ops after every slice"
        )
    return None


def holds_records(op: BaseOp, accumulator: Accumulator[Any] | None = None) -> bool:
    """Whether ``op`` asks to hold records across groups in a branch.

    ``PackSequences`` does, and so does an op whose accumulator sets the
    internal ``Accumulator._holds_per_lane`` hook. Such an op runs in
    holding mode, one per branch (see :func:`holding_violation`).

    Args:
        op: The op.
        accumulator: The op's accumulator when the caller already built it;
            otherwise one is built as the planner does.
    """
    if isinstance(op, PackSequences):
        return True
    if accumulator is None:
        built = _plan_accumulator(op)
        if isinstance(built, str):
            return False
        accumulator = built
    return accumulator._holds_per_lane


def holding_violation(node: "Node[Any]") -> str | None:
    """Return why ``node`` cannot hold records in a branch, or ``None``.

    A holding op keeps its branch's records in its accumulator across groups,
    and the merge places each batch it releases, or what the record-local
    ops after it make of that batch, at the record whose push released it.
    That matches one op that holds one branch's records and passes the
    others through only if the accumulator's output does not depend on how
    many records each push brings, its state is per lane, and it emits
    records. ``PackSequences`` qualifies without a shuffle; a custom op opts
    in through its accumulator's internal ``_holds_per_lane`` hook.
    """
    op = node.op
    if isinstance(op, PackSequences) and op.shuffle_strategy is not None:
        return (
            f"PackSequences with shuffle_strategy={op.shuffle_strategy!r} reorders "
            "each batch pushed into it, and a branch pushes one record at a time; "
            "use shuffle_strategy=None"
        )
    if isinstance(op, (ShuffleBuffer, EnsureMixture)):
        return f"{type(op).__name__} reorders records across groups"
    if isinstance(op, (Batch, MapBatchTransform)):
        return _BATCH_OUTPUT
    if op.traits().requires_serial_state:
        return "it keeps serial state across calls (requires_serial_state=True)"
    if not holds_records(op):
        accumulator = _plan_accumulator(op)
        if isinstance(accumulator, str):
            return accumulator
        return (
            f"its accumulator {type(accumulator).__name__} does not set _holds_per_lane"
        )
    return None


def _plan_accumulator(op: BaseOp) -> Accumulator[Any] | str:
    """Build ``op``'s accumulator as the planner sees it, or say why it failed."""
    try:
        return op.accumulator(deterministic=True, ctx={})
    except Exception as exc:  # noqa: BLE001 - report any construction failure
        return f"its accumulator could not be built at plan time ({exc!r})"
