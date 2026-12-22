# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Shared utilities for local stage runners."""

from __future__ import annotations

import copy
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar, Generic, Sequence, TypeVar

from zephon._internal.branching import holds_records
from zephon._internal.graph import Merge, Node, Split, Stage, Vertex
from zephon._internal.notify import (
    is_sentinel,
    source_exhausted_component,
    source_exhaustion_continues,
    source_exhaustion_is_final,
)
from zephon._internal.observability.stopwatch import Stopwatch
from zephon._internal.ops.batch import Batch
from zephon._internal.stream import (
    Microbatch,
    RunnerStageIn,
    RunnerStreamIn,
    resolve_lazy_payloads,
)
from zephon._internal.utils.cleanup import cleanup_budget
from zephon._internal.utils.shm_coalesce import own_shared_payloads
from zephon.observability.config import ExecutionTrackingMode
from zephon.observability.stats import NodeMetricsDelta
from zephon.ops.accumulators import (
    Accumulator,
    CountingAccumulator,
    SourceExhaustion,
)
from zephon.ops.base import BaseOp, OpContext, StageInfo
from zephon.types import SampleBatch, SampleRecord, StreamItem

_NO_EXHAUSTION = SourceExhaustion()
logger = logging.getLogger(__name__)


def teardown_operator(instance: BaseOp) -> None:
    """Attempt cleanup without preventing other operators from being released."""
    try:
        instance.teardown()
    except Exception:
        logger.exception("Failed to tear down operator %s", type(instance).__name__)


def build_accumulator(
    op: BaseOp, *, deterministic: bool, ctx: dict[str, Any]
) -> Accumulator[Any]:
    """Build ``op``'s accumulator, enforcing count-only flushing if deterministic.

    Time-based flushing makes batch boundaries depend on wall-clock timing, so
    in deterministic mode the latency bound is dropped from any
    `CountingAccumulator` the operator returns. Custom `Accumulator`
    implementations are returned unchanged.
    """
    acc = op.accumulator(deterministic=deterministic, ctx=ctx)
    if deterministic and isinstance(acc, CountingAccumulator):
        acc._disable_latency_flush()
    return acc


@dataclass
class BaseOperatorState:
    """Common operator wiring shared across stage runners.

    Accumulators and Buffering
    --------------------------
    Each operator provides an accumulator via the ``accumulator()`` method.
    The accumulator runs on the pump thread and defines invocation batch
    boundaries for parallel workers. This ensures deterministic execution
    regardless of parallelism level.

    The ``enqueue()`` method delegates to the accumulator's ``push_many()``
    and ``flush()`` methods to determine when batches are ready.
    """

    node: Node
    deterministic: bool
    ctx_proto: dict[str, Any]
    stage_index: int = 0
    stage_name: str = ""
    op_index: int = 0
    collect_stats: bool = False
    instances: list[BaseOp] = field(init=False, default_factory=list)
    # The split this op feeds, when it is U: its workers tag each record it
    # outputs with the record's branch. The runner sets it.
    route: Split | None = field(init=False, default=None)
    # For a branch op, whether the plan runs it in holding mode; None for any
    # other op. Its branch point sets it.
    holding_mode: bool | None = field(init=False, default=None)
    parallelism: int = field(init=False)
    accumulator_impl: Accumulator[RunnerStreamIn] = field(init=False)
    _preserves_cursor_order: bool = field(init=False)
    _retains_inputs: bool = field(init=False)
    _stall_on_epoch_boundary: bool = field(init=False)
    _epoch_floor: int | None = field(init=False, default=None)
    _source_exhaustion: dict[int, SourceExhaustion] = field(
        init=False, default_factory=dict
    )
    _stalled_sentinels: list[tuple[SampleRecord, int]] = field(
        init=False, default_factory=list
    )

    def __post_init__(self) -> None:
        traits = self.node.op.traits()
        self._preserves_cursor_order = bool(traits.preserves_cursor_order)
        self._retains_inputs = bool(traits.retains_inputs)
        # Batch(drop_last=True) may carry a partial batch across an epoch boundary:
        # checkpoints are cut only after complete batches, and ReplayFilter removes
        # records already delivered before replay reaches Batch. Other operators would
        # need extra replay state; if we add that, make _stall_on_epoch_boundary an
        # explicit operator property again.
        op = self.node.op
        self._stall_on_epoch_boundary = isinstance(op, Batch) and op.drop_last
        self.parallelism = max(1, self.node.parallelism or traits.parallelism or 1)
        # Enforce parallelism=1 for operators that require serial state in deterministic mode
        if (
            self.deterministic
            and traits.requires_serial_state
            and self.parallelism != 1
        ):
            op_name = type(self.node.op).__name__
            raise RuntimeError(
                f"{op_name} operator must run with parallelism=1 in deterministic mode "
                + "because it requires serial state (requires_serial_state=True)"
            )

        base_ctx = dict(self.ctx_proto)
        base_ctx.setdefault("deterministic", self.deterministic)
        stage_info = StageInfo(
            stage_index=self.stage_index,
            stage_name=self.stage_name,
            op_index=self.op_index,
            collect_stats=self.collect_stats,
        )

        try:
            for _ in range(self.parallelism):
                instance = copy.deepcopy(self.node.op)
                self.instances.append(instance)
                instance.setup(OpContext(dict(base_ctx), stage_info))

            self._create_accumulator()
        except BaseException:
            self.teardown()
            raise

    def teardown(self) -> None:
        """Release local operator instances once their execution has stopped."""
        instances, self.instances = self.instances, []
        for instance in reversed(instances):
            teardown_operator(instance)

    def _get_source_exhaustion(self, lane_id: int) -> SourceExhaustion:
        """Read this operator's EOD sentinel state without IPC or copying."""
        return self._source_exhaustion.get(lane_id, _NO_EXHAUSTION)

    def _create_accumulator(self) -> None:
        # This service belongs only to the serial accumulator. Worker contexts
        # must not observe mutable stream position (or proxy it over IPC).
        ctx = dict(self.ctx_proto)
        ctx.setdefault("deterministic", self.deterministic)
        ctx["get_source_exhaustion"] = self._get_source_exhaustion
        self.accumulator_impl = build_accumulator(
            self.node.op, deterministic=self.deterministic, ctx=ctx
        )

    def _update_epoch_floor(self, elems: Sequence[RunnerStreamIn]) -> None:
        """Track the minimum chunk_id that entered this operator.

        Only tracked for ``preserves_cursor_order=False`` ops — order-preserving
        ops (Batch, passthrough) don't have the cross-chunk state problem.
        """
        if self._preserves_cursor_order:
            return
        for e in elems:
            cid: int | None = None
            if isinstance(e, SampleRecord):
                cid = e.meta.chunk_id
            elif isinstance(e, SampleBatch):
                for r in e.records:
                    c = r.meta.chunk_id
                    if self._epoch_floor is None or c < self._epoch_floor:
                        self._epoch_floor = c
                continue
            if cid is not None and (
                self._epoch_floor is None or cid < self._epoch_floor
            ):
                self._epoch_floor = cid

    def reset_epoch_floor(self) -> None:
        """Reset epoch floor after sentinel flush (new epoch starts)."""
        self._epoch_floor = None

    def _try_release_stalled_sentinels(
        self, ready: list[tuple[list[RunnerStreamIn], int]]
    ) -> None:
        """Release stalled sentinels whose pre-boundary records have drained.

        Sentinels are per-lane, so each is checked against its own lane via
        ``accumulator.try_epoch_reset(boundary_cid, lane_id)``.  Per-lane FIFO
        order is preserved (a lane's later sentinel waits for its earlier one),
        but lanes are independent: a blocked lane does not hold back another
        lane's ready sentinel.
        """
        if not self._stalled_sentinels:
            return  # common case: nothing stalled — skip the rebuild allocation

        blocked_lanes: set[int] = set()
        remaining: list[tuple[SampleRecord, int]] = []
        for sentinel, boundary_cid in self._stalled_sentinels:
            lane = sentinel.meta.lane_id
            if lane in blocked_lanes or not self.accumulator_impl.try_epoch_reset(
                boundary_cid, lane
            ):
                blocked_lanes.add(lane)
                remaining.append((sentinel, boundary_cid))
                continue
            ready.append(([sentinel], 0))
            # Advance epoch floor now that the reset is committed.
            if not self._preserves_cursor_order:
                self._epoch_floor = boundary_cid
        self._stalled_sentinels = remaining

    def _force_release_all_stalled_sentinels(
        self, ready: list[tuple[list[RunnerStreamIn], int]]
    ) -> None:
        """Unconditionally release all stalled sentinels (end-of-stream)."""
        for sentinel, _boundary_cid in self._stalled_sentinels:
            ready.append(([sentinel], 0))
        self._stalled_sentinels.clear()

    def check_holding_mode(self) -> None:
        """Fail unless the accumulator agrees with the plan about holding records.

        The planner decides, from an accumulator built with an empty
        ``ctx``, which branch ops hold records, and plans checkpoints by it.
        A runner calls this once the op has the accumulator it will run with,
        before the op takes any data: an accumulator that answers
        ``_holds_per_lane`` otherwise at run time would hold records the plan
        lets a checkpoint drop, or merge records a holding branch keeps
        apart.

        Raises:
            RuntimeError: If ``holding_mode`` is set and the accumulator
                holds records when the plan runs the op record by record, or
                the other way round.
        """
        if self.holding_mode is None:
            return
        accumulator = self.accumulator_impl
        holds = holds_records(self.node.op, accumulator)
        if holds == self.holding_mode:
            return
        if self.holding_mode:
            planned = "holds records across groups"
        else:
            planned = "runs record by record"
        answer = "sets" if holds else "does not set"
        raise RuntimeError(
            f"branch op {self.node.name!r}: the plan says it {planned}, but the "
            f"accumulator {type(accumulator).__name__} it built for this run "
            f"{answer} _holds_per_lane. An op's accumulator must answer "
            "_holds_per_lane the same at plan time (ctx={}) and at run time."
        )

    def reset_buffers(self) -> None:
        """Reset the accumulator by recreating it.

        This is called during shutdown cleanup to ensure no buffered state
        persists across runs when a runner is reused.
        """
        self._source_exhaustion.clear()
        self._create_accumulator()

    def _own_retained_inputs(self, items: list[RunnerStreamIn]) -> None:
        own_shared_payloads(items, for_process_queue=False)

    def _push_regular_inputs(
        self,
        items: list[RunnerStreamIn],
        ready: list[tuple[list[RunnerStreamIn], int]],
    ) -> None:
        if self._retains_inputs:
            self._own_retained_inputs(items)
        if self.accumulator_impl.reads_payload:
            resolve_lazy_payloads(items)
        self._update_epoch_floor(items)
        ready.extend(self.accumulator_impl.push_many(items))
        self._try_release_stalled_sentinels(ready)

    def enqueue(
        self, elems: Sequence[RunnerStreamIn], *, force: bool = False
    ) -> list[tuple[list[RunnerStreamIn], int]]:
        """Accumulate elements and return ready batches.

        Uses the operator's accumulator to determine batch boundaries.
        The accumulator runs on the pump thread (serial) and maintains
        any cross-invocation state needed for deterministic batching.

        Sentinels bypass ``push_many`` and ``process_many`` as individual batches.
        An EOD sentinel calls ``on_source_exhausted``, without flushing or resetting.

        Flush sentinels trigger ``accumulator.flush(reset=True, lane_id=lane)``
        to drain that lane's buffered data before the sentinel passes
        downstream.
        This is critical: if the sentinel overtakes buffered data,
        downstream stateful operators see the epoch boundary before the
        data, breaking deterministic replay.

        ``Batch(drop_last=True)`` is the exception: if it has pending data at an
        epoch boundary, it keeps the buffer and stalls the sentinel instead of flushing.

        Every other operator must fully flush at epoch boundaries.
        If ``flush(reset=True)`` returns while ``has_pending_data()``
        is still True, the flush contract has been violated and the runner
        raises. This keeps unsupported delayed-reset behavior from slipping
        past the checkpoint/replay contract.

        Stalling semantics ("delayed but guaranteed reset"):

        - The sentinel is held behind buffered data.
        - After each ``push_many()`` call, ``try_epoch_reset()`` checks
          whether all pre-boundary records have left the buffer.
        - Once they have, the accumulator resets its epoch-dependent
          ordering state and the sentinel is released downstream.

        Stalling is currently only supported for ``Batch(drop_last=True)``.
        Its replay story relies on Batch-specific properties: the consumer
        cursor is batch-aligned, the live Batch buffer is empty at every
        checkpoint cut, and the planner inserts ``ReplayFilter`` immediately
        before Batch.  Other stalled operators would need a replay capsule to
        reconstruct cross-epoch consumption state after eviction.

        For ``preserves_cursor_order=False`` ops, flush sentinels also
        advance the epoch floor to ``_boundary_cid``.

        Elements are processed in order — regular elements before a flush
        sentinel enter ``push_many()`` before the flush fires.  This
        preserves the invariant that pre-sentinel data is in the old epoch
        and post-sentinel data starts a new epoch.

        Args:
            elems: Input elements to accumulate.
            force: If True, flush all remaining buffered elements.

        Returns:
            List of (batch, wait_ns) tuples ready for worker dispatch.
        """
        ready: list[tuple[list[RunnerStreamIn], int]] = []

        if not elems and not force:
            return ready

        # Collect non-sentinel elements between sentinel boundaries.
        # When a sentinel is encountered, the preceding regular elements
        # are flushed through push_many() first so they enter the
        # accumulator before the sentinel triggers its flush/stall.
        pre_sentinel: list[RunnerStreamIn] = []

        for e in elems:
            if is_sentinel(e):
                # Flush preceding regular elements into the accumulator.
                if pre_sentinel:
                    self._push_regular_inputs(pre_sentinel, ready)
                    pre_sentinel = []

                # Tombstone chunk ids constrain epoch eviction even though they
                # bypass the accumulator. Flush and EOD have dummy cursors.
                if e.meta.tombstone:
                    self._update_epoch_floor([e])

                component_id = source_exhausted_component(e)
                if component_id is not None:
                    lane = e.meta.lane_id
                    previous = self._get_source_exhaustion(lane)
                    if component_id in previous.exhausted:
                        continue  # Do not repeat either the hook or the notice.
                    continuing = previous.continuing
                    if source_exhaustion_continues(e):
                        continuing = continuing | {component_id}
                    # Advance only after preceding data entered this accumulator.
                    # Epoch flushes retain these facts; restore replays notices.
                    self._source_exhaustion[lane] = SourceExhaustion(
                        exhausted=previous.exhausted | {component_id},
                        continuing=continuing,
                        final_component=component_id
                        if source_exhaustion_is_final(e)
                        else previous.final_component,
                    )
                    ready.extend(
                        self.accumulator_impl.on_source_exhausted(lane, component_id)
                    )
                    # Hook output may unblock a stalled flush. Release it only
                    # if the accumulator's normal reset condition is satisfied.
                    self._try_release_stalled_sentinels(ready)
                    ready.append(([e], 0))
                elif e.meta.is_flush_sentinel:
                    boundary_cid_tag = e.meta.tags.get("_boundary_cid")
                    bcid = int(boundary_cid_tag) if boundary_cid_tag is not None else 0
                    lane = e.meta.lane_id
                    stalled = False

                    if (
                        self._stall_on_epoch_boundary
                        and self.accumulator_impl.has_pending_data(lane)
                    ):
                        # Explicit stall: skip flush, preserve buffer across
                        # epoch boundary.  The sentinel is held behind the
                        # buffered data and released via try_epoch_reset()
                        # once all pre-boundary records have been emitted.
                        self._stalled_sentinels.append((e, bcid))
                        stalled = True
                    else:
                        # Flush accumulator to drain buffered data before the
                        # sentinel passes downstream.
                        flushed = self.accumulator_impl.flush(reset=True, lane_id=lane)
                        ready.extend(flushed)

                        if self.accumulator_impl.has_pending_data(lane):
                            op_name = type(self.node.op).__name__
                            raise RuntimeError(
                                f"{op_name}: flush(reset=True) left "
                                "pending data at an epoch boundary. "
                                "Intentional stalling is only supported for "
                                "Batch(drop_last=True); other operators must "
                                "fully flush and reset at the sentinel."
                            )
                        else:
                            ready.append(([e], 0))

                    # Epoch floor advance (preserves_cursor_order=False only).
                    # Only advance when the sentinel actually passes through.
                    # When stalled, the floor stays at the old value so that
                    # accum_floor blocks eviction until the delayed reset.
                    if not stalled and not self._preserves_cursor_order:
                        if boundary_cid_tag is not None:
                            self._epoch_floor = bcid
                        else:
                            self.reset_epoch_floor()
                else:
                    # Non-flush sentinels (tombstones) pass through immediately.
                    ready.append(([e], 0))
            else:
                pre_sentinel.append(e)

        # Process remaining regular elements after the last sentinel.
        if pre_sentinel:
            self._push_regular_inputs(pre_sentinel, ready)

        # Force-flush on upstream close.
        if force:
            ready.extend(self.accumulator_impl.flush())
            self._force_release_all_stalled_sentinels(ready)

        return ready

    def enqueue_slice(
        self, records: Sequence[RunnerStreamIn]
    ) -> list[tuple[list[RunnerStreamIn], int]]:
        """Cut a branch op's slice into batches whose outputs keep input order.

        The whole slice is flushed, so its group never waits for a later one.
        A tombstone passes the accumulator at once, ahead of the records it
        holds, so the records before each tombstone are flushed first. The
        first op of a branch sees no tombstone; a later op sees one for each
        record an op before it dropped.

        Args:
            records: The slice's records, in input order.

        Returns:
            List of (batch, wait_ns) tuples ready for worker dispatch, whose
            outputs, taken in order, follow the slice's order.
        """
        ready: list[tuple[list[RunnerStreamIn], int]] = []
        run: list[RunnerStreamIn] = []
        for record in records:
            if isinstance(record, SampleRecord) and record.meta.tombstone:
                if run:
                    ready.extend(self.enqueue(run, force=True))
                    run = []
                ready.extend(self.enqueue([record], force=True))
            else:
                run.append(record)
        if run or not ready:
            ready.extend(self.enqueue(run, force=True))
        return ready


StateT = TypeVar("StateT", bound=BaseOperatorState)


class BranchStep(Generic[StateT]):
    """A split, the ops of each of its branches, and its merge: one step of a stage.

    Runners subclass it to hold what they need to run the branch point.
    """

    def __init__(
        self,
        merge: Merge,
        chains: dict[str, list[StateT]],
        holding: tuple[str, ...] = (),
    ) -> None:
        """Gather ``merge``'s branch ops and check each one's accumulator.

        In each branch the plan runs in holding mode, the holding op is the
        one op the planner found to hold records (:func:`holds_records`,
        with the accumulator built for the plan); the planner admits one per
        branch. Every other branch op runs record by record.

        Args:
            merge: The merge; its split is ``merge.split``.
            chains: Branch name to its ops in order; a passthrough branch has
                none.
            holding: The branches with an op the plan runs in holding mode,
                in the router's order (``Stage.holding``).

        Raises:
            RuntimeError: If a holding branch has no op that holds records,
                or more than one, or a branch op's accumulator disagrees with
                the plan about holding records
                (:meth:`BaseOperatorState.check_holding_mode`).
        """
        self.split = merge.split
        self.merge = merge
        self.chains = chains
        self.holding = holding
        # A holding branch's name to its holding op's position in its chain.
        self.holders: dict[str, int] = {}
        for branch in holding:
            chain = chains.get(branch, [])
            found = [
                position
                for position, state in enumerate(chain)
                if holds_records(state.node.op)
            ]
            if len(found) != 1:
                raise RuntimeError(
                    f"the plan runs branch {branch!r} of {merge.split.name} in "
                    f"holding mode, but {len(found)} of its ops hold records; "
                    "it needs exactly one"
                )
            self.holders[branch] = found[0]
        for branch, chain in chains.items():
            for position, state in enumerate(chain):
                state.holding_mode = self.holders.get(branch) == position
                state.check_holding_mode()


class StageRunnerBase(Generic[StateT], ABC):
    """Skeleton for concrete stage runners."""

    # Whether payloads cross a process/host boundary, which makes byte metrics
    # worth their sizing cost by default.
    SHIPS_PAYLOADS: ClassVar[bool] = False

    def __init__(
        self,
        stage: Stage,
        ctx_services: dict[str, Any],
        max_workers: int,
        *,
        prefetch_capacity: int = 0,
        deterministic: bool = False,
        stage_index: int = 0,
        tracking_mode: ExecutionTrackingMode = ExecutionTrackingMode.OFF,
        measure_bytes: bool | None = None,
        stage_output_mode: str = "microbatches",
    ) -> None:
        if stage_output_mode not in {"microbatches", "stream_items"}:
            raise ValueError(f"Unsupported stage_output_mode '{stage_output_mode}'.")
        self._closed = False
        self._stage = stage
        self._deterministic = deterministic
        self._ctx_services = dict(ctx_services)
        self._max_workers = max(1, max_workers)
        self._prefetch_capacity = max(0, prefetch_capacity)
        self._stage_index = stage_index
        self._tracking_mode = tracking_mode
        if measure_bytes is None:
            measure_bytes = self.SHIPS_PAYLOADS
        self._measure_bytes = tracking_mode.collects_nodes and measure_bytes
        self._emit_microbatches = stage_output_mode == "microbatches"
        self._record_node_metrics: Callable[[NodeMetricsDelta], None] = (
            self._ctx_services["record_node_metrics"]
        )
        self._metrics_meta: list[tuple[int, str, int, str]] = []
        self._node_sw = Stopwatch(self._tracking_mode.collects_nodes)
        self._stage_name = stage.name or f"stage_{stage_index}"

        self.ops: list[StateT] = []
        collect_op_stats = self._tracking_mode.collects_nodes
        try:
            for op_index, node in enumerate(stage.nodes):
                state = self._make_operator_state(
                    node=node,
                    op_index=op_index,
                    deterministic=deterministic,
                    ctx_proto=self._ctx_services,
                    stage_index=stage_index,
                    stage_name=self._stage_name,
                    collect_op_stats=collect_op_stats,
                )
                state.route = next((s for s in stage.routes if s.input is node), None)
                self.ops.append(state)
                self._metrics_meta.append(
                    (self._stage_index, self._stage_name, op_index, node.name)
                )
            self._steps = self._walk_stage()
        except BaseException:
            self._teardown_operators()
            raise

    def _branch_step(
        self,
        merge: Merge,
        chains: dict[str, list[StateT]],
        holding: tuple[str, ...],
    ) -> BranchStep[StateT]:
        """Build the step for one branch point; runners return a subclass."""
        return BranchStep(merge, chains, holding)

    def _walk_stage(self) -> list[StateT | BranchStep[StateT]]:
        """Order the stage's ops and branch points along the graph's edges.

        A plain op feeds the next step. A branch point gathers the ops of its
        branches and runs right after U, or first when U ran in an earlier
        stage. When the merge ends an earlier stage (``batch()`` or a new
        placement starts one after it), the op that reads the merge comes
        first here.

        Raises:
            RuntimeError: If a branch op runs in another stage, an op reads a
                split or merge that does not run right before it, or a branch
                point neither comes first nor follows U. The planner never
                builds such a stage.
        """
        state_of = {id(state.node): state for state in self.ops}
        in_branches: set[int] = set()
        points: list[BranchStep[StateT]] = []
        for merge in self._stage.merges:
            chains: dict[str, list[StateT]] = {}
            for branch, tail in merge.branches.items():
                chain: list[StateT] = []
                vertex: Vertex = tail
                while vertex is not merge.split:
                    state = state_of.get(id(vertex))
                    if state is None:
                        raise RuntimeError(
                            f"stage {self._stage_name!r} runs {merge.name}, but "
                            f"{vertex.name!r} in its branch {branch!r} runs "
                            "in another stage"
                        )
                    chain.append(state)
                    in_branches.add(id(vertex))
                    vertex = state.node.inputs[0]
                chains[branch] = chain[::-1]
            holding = self._stage.holding.get(merge.name, ())
            points.append(self._branch_step(merge, chains, holding))

        after_u = {id(point.split.input): point for point in points}
        steps: list[StateT | BranchStep[StateT]] = [
            point for point in points if id(point.split.input) not in state_of
        ]
        for state in self.ops:
            if id(state.node) in in_branches:
                continue
            steps.append(state)
            if id(state.node) in after_u:
                steps.append(after_u[id(state.node)])

        previous: StateT | BranchStep[StateT] | None = None
        for step in steps:
            if isinstance(step, BranchStep):
                upstream = step.split.input
                if previous is not None and (
                    isinstance(previous, BranchStep) or previous.node is not upstream
                ):
                    raise RuntimeError(
                        f"stage {self._stage_name!r}: {step.split.name} reads "
                        f"{upstream.name!r}, which does not run right before it"
                    )
            else:
                for vertex in step.node.inputs:
                    if not self._feeds(vertex, previous):
                        raise RuntimeError(
                            f"stage {self._stage_name!r}: {step.node.name!r} reads "
                            f"{vertex.name}, which does not run right before it"
                        )
            previous = step
        return steps

    def _feeds(
        self, vertex: Vertex, previous: StateT | BranchStep[StateT] | None
    ) -> bool:
        """Whether an op that reads ``vertex`` may run right after ``previous``.

        Only branch ops read a split. A merge feeds the step after its branch
        point, or the first step when it ran in an earlier stage.
        """
        if isinstance(vertex, Split):
            return False
        if not isinstance(vertex, Merge):
            return True
        if isinstance(previous, BranchStep):
            return previous.merge is vertex
        return previous is None and all(m is not vertex for m in self._stage.merges)

    @abstractmethod
    def _make_operator_state(
        self,
        *,
        node: Node,
        op_index: int,
        deterministic: bool,
        ctx_proto: dict[str, Any],
        stage_index: int,
        stage_name: str,
        collect_op_stats: bool,
    ) -> StateT:
        """Instantiate a concrete operator state for this runner."""

    @staticmethod
    def _coerce_to_batch(elem: RunnerStageIn) -> Sequence[RunnerStreamIn]:
        if isinstance(elem, list):
            return elem
        return [elem]

    @staticmethod
    def _normalize_passthrough_batch(elem: RunnerStageIn) -> Microbatch:
        if isinstance(elem, list):
            batch = elem
            for item in batch:
                if not isinstance(item, (SampleRecord, SampleBatch)):
                    raise TypeError(
                        "Passthrough stage received unsupported element "
                        + f"{type(item)!r} inside microbatch"
                    )
            return batch
        if isinstance(elem, (SampleRecord, SampleBatch)):
            return [elem]
        raise TypeError(
            "Passthrough stage received unsupported element " + f"{type(elem)!r}"
        )

    def epoch_floor(self) -> int | None:
        """Return the minimum epoch floor across all operator states.

        The epoch floor is the lowest chunk_id that influenced any
        ``preserves_cursor_order=False`` accumulator since the last sentinel
        flush.  Chunks below this floor are safe to consider for eviction
        (subject to the ``all_done`` bitmap check).
        """
        floor: int | None = None
        for op_state in self.ops:
            wm = op_state._epoch_floor
            if wm is not None:
                floor = min(floor, wm) if floor is not None else wm
        return floor

    @abstractmethod
    def close(self, *, hard: bool = False) -> None:
        """Permanently close the runner and release resources after execution stops.

        Choose the shutdown mode on the first call. Repeated calls need not
        change that mode or wait for cleanup already in progress.

        Args:
            hard: Use short waits and defer cleanup of operators still executing.
        """

    def _teardown_operators(self, *, hard: bool = False) -> None:
        with cleanup_budget(hard=hard):
            for state in reversed(self.ops):
                state.teardown()

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("Stage runner is closed")

    def run_one(self, elem: RunnerStreamIn) -> StreamItem:
        """Evaluate synchronously; callers must not overlap this with run or close.

        At a branch point the record goes through the ops of its own branch
        only.
        """
        self._check_open()
        if not self._steps:
            if not isinstance(elem, (SampleRecord, SampleBatch)):
                raise TypeError(
                    f"Passthrough stage received unsupported element {type(elem)!r}"
                )
            return elem
        value: Any = elem
        for step in self._steps:
            if isinstance(step, BranchStep):
                states = self._branch_for(step, value)
            else:
                states = [step]
            for state in states:
                outputs = state.instances[0].process_one(value)
                if len(outputs) != 1:
                    raise RuntimeError(
                        "Indexable path requires 1->1 ops through the stage"
                    )
                value = outputs[0]
        if not isinstance(value, (SampleRecord, SampleBatch)):
            raise TypeError(
                f"Stage produced unsupported element {type(value)!r} in run_one()"
            )
        return value

    @staticmethod
    def _branch_for(step: BranchStep[StateT], value: Any) -> list[StateT]:
        """Return the ops of the branch ``value`` takes at ``step``'s split.

        Raises:
            TypeError: If ``value`` is not a ``SampleRecord``.
        """
        split = step.split
        if not isinstance(value, SampleRecord):
            raise TypeError(
                f"{split.name} routes single records, got {type(value).__name__}"
            )
        if value.meta.is_sentinel:
            # A tombstone has no payload to route; like the routing edge, send
            # it straight to the merge.
            return []
        return step.chains[split.router.route(value.payload)]
