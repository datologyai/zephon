# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Inline stage runner that executes operators synchronously.

The runner walks its stage along the graph's edges. A plain op feeds the next
one. A branch point (a split, the ops of its branches and its merge) runs as
one step: the routing edge cuts the output of the op before the branches (U)
into groups, each slice runs through its branch's ops, and the
``BranchAggregator`` rebuilds every group in input order for the op after the
merge (J). When U runs in this stage, it tags each record with its branch
right after ``process_many``. A branch with an op that holds records pushes
each slice into it one record at a time, runs what it releases through the
ops after it, one run of a trigger and lane at a time, and sends that op's
last flush, through the same ops, into a close group when the stream ends.
"""

import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generator, Iterable, Iterator, Literal, Sequence, cast

from zephon._internal.flush_context import shutdown_flush
from zephon._internal.graph import Merge, Node, Stage
from zephon._internal.notify import is_sentinel
from zephon._internal.observability.size_estimator import metric_bytes
from zephon._internal.runners.base import (
    BaseOperatorState,
    BranchStep,
    StageRunnerBase,
)
from zephon._internal.runners.branching import (
    BranchAggregator,
    Input,
    Part,
    RoutingEdge,
    batch_inputs,
    check_descent,
    entry_slots,
    tag_branches,
    trigger_runs,
)
from zephon._internal.stream import (
    Microbatch,
    RunnerStageIn,
    RunnerStageOut,
    RunnerStreamIn,
)
from zephon._internal.utils import buffered_iterable
from zephon._internal.utils.cleanup import cleanup_budget, remaining_cleanup_timeout
from zephon.observability.config import ExecutionTrackingMode
from zephon.observability.stats import NodeMetricsDelta
from zephon.ops.base import BaseOp
from zephon.types import SampleRecord, StreamItem


@dataclass
class _InlineOperatorState(BaseOperatorState):
    rr_cursor: int = field(init=False, default=0)

    def acquire_instance(self) -> BaseOp:
        instance = self.instances[self.rr_cursor]
        self.rr_cursor = (self.rr_cursor + 1) % len(self.instances)
        return instance


class _BranchPoint(BranchStep[_InlineOperatorState]):
    """A branch point with its routing edge and aggregator.

    Each group finishes before :meth:`InlineStageRunner._run_branch_point`
    returns, so the aggregator holds no group between calls and needs no
    stops: the stream ends when ``run()`` does.
    """

    def __init__(
        self,
        merge: Merge,
        chains: dict[str, list[_InlineOperatorState]],
        holding: tuple[str, ...],
    ) -> None:
        super().__init__(merge, chains, holding)
        self._rebuilt: list[SampleRecord] = []
        self.edge, self.aggregator = self._join()

    def reset(self) -> None:
        """Start a run: group numbers restart at 0 and nothing is pending."""
        self._rebuilt = []
        self.edge, self.aggregator = self._join()

    def _join(self) -> tuple[RoutingEdge, BranchAggregator]:
        aggregator = BranchAggregator(
            self.merge.name,
            self.split.router.branches,
            (self.split.name,),
            # Groups complete in k order here, so this costs nothing.
            deterministic=True,
            forward=self._forward,
            forward_stop=lambda: None,
            holding=self.holding,
        )
        return RoutingEdge.for_merge(self.merge), aggregator

    def _forward(self, records: list[SampleRecord]) -> None:
        self._rebuilt.extend(records)

    def take_rebuilt(self) -> list[SampleRecord]:
        """Return the records the aggregator forwarded since the last call."""
        rebuilt, self._rebuilt = self._rebuilt, []
        return rebuilt


class InlineStageRunner(StageRunnerBase[_InlineOperatorState]):
    """Run a stage synchronously without per-operator worker threads."""

    _OperatorState = _InlineOperatorState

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
        stage_output_mode: Literal["microbatches", "stream_items"] = "microbatches",
    ) -> None:
        self._context_lock = threading.Lock()
        self._execution_lock = threading.Lock()
        self._execution_thread_id: int | None = None
        self._hard_close = False
        self._active = False
        self._stop_event: threading.Event | None = None
        super().__init__(
            stage,
            ctx_services,
            max_workers,
            prefetch_capacity=prefetch_capacity,
            deterministic=deterministic,
            stage_index=stage_index,
            tracking_mode=tracking_mode,
            measure_bytes=measure_bytes,
            stage_output_mode=stage_output_mode,
        )
        self._points = [step for step in self._steps if isinstance(step, _BranchPoint)]

    def _branch_step(
        self,
        merge: Merge,
        chains: dict[str, list[_InlineOperatorState]],
        holding: tuple[str, ...],
    ) -> _BranchPoint:
        return _BranchPoint(merge, chains, holding)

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
    ) -> _InlineOperatorState:
        return _InlineOperatorState(
            node=node,
            deterministic=deterministic,
            ctx_proto=ctx_proto,
            stage_index=stage_index,
            stage_name=stage_name,
            op_index=op_index,
            collect_stats=collect_op_stats,
        )

    def _emit_stage_output(self, elements: Microbatch) -> Iterator[RunnerStageOut]:
        if not elements:
            return iter(())
        if self._emit_microbatches:
            return iter((elements,))
        return iter(elements)

    def _run_passthrough(
        self, upstream: Iterable[RunnerStageIn], stop_event: threading.Event
    ) -> Iterator[RunnerStageOut]:
        for elem in upstream:
            if stop_event.is_set():
                break
            batch = self._normalize_passthrough_batch(elem)
            yield from self._emit_stage_output(batch)

    def _apply_operator_state(
        self,
        state: _InlineOperatorState,
        inputs: Sequence[RunnerStreamIn],
        *,
        force: bool,
    ) -> Microbatch:
        return self._run_batches(state, state.enqueue(inputs, force=force))

    def _run_batches(
        self,
        state: _InlineOperatorState,
        ready: list[tuple[list[RunnerStreamIn], int]],
    ) -> Microbatch:
        """Run each ready batch through ``state``'s op and join the outputs."""
        outputs: Microbatch = []
        for batch, wait_ns in ready:
            # Sentinel batches bypass process_many — they are control signals
            # that operators should never see (unless they created them).
            if batch and is_sentinel(batch[0]):
                outputs.extend(cast(Microbatch, batch))
            else:
                outputs.extend(self._process_batch(state, batch, wait_ns))
        return outputs

    def _process_batch(
        self,
        state: _InlineOperatorState,
        batch: list[RunnerStreamIn],
        wait_ns: int,
    ) -> Microbatch:
        if not batch:
            return []
        instance = state.acquire_instance()

        collect_stats = self._tracking_mode.collects_nodes
        consumed_elements = len(batch) if collect_stats else 0
        consumed_bytes = metric_bytes(batch) if self._measure_bytes else 0
        metrics_meta = self._metrics_meta[state.op_index] if collect_stats else None

        start_ns = self._node_sw.start()
        try:
            outputs: Microbatch = instance.process_many(batch)
            if state.route is not None:
                # U's work, done while its outputs are decoded.
                outputs = cast(
                    Microbatch,
                    tag_branches(outputs, state.route.router, state.route.name),
                )
        finally:
            proc_ns = self._node_sw.elapsed(start_ns)

        if collect_stats and metrics_meta is not None:
            stage_index, stage_name, op_index, op_name = metrics_meta
            produced_elements = len(outputs)
            produced_bytes = metric_bytes(outputs) if self._measure_bytes else 0
            delta = NodeMetricsDelta(
                stage_index=stage_index,
                op_index=op_index,
                stage_name=stage_name,
                name=op_name,
                processed_ns=proc_ns,
                produced_elements=produced_elements,
                consumed_elements=consumed_elements,
                produced_bytes=produced_bytes,
                consumed_bytes=consumed_bytes,
                wait_ns=wait_ns,
                max_queue_depth=-1,
                min_processing_ns=proc_ns,
                max_processing_ns=proc_ns,
            )
            self._record_node_metrics(delta)

        return outputs

    def _process_pipeline(
        self,
        payloads: Sequence[RunnerStreamIn],
        *,
        force: bool,
    ) -> Microbatch:
        current: Sequence[RunnerStreamIn] = list(payloads)
        for step in self._steps:
            if isinstance(step, BranchStep):
                point = cast(_BranchPoint, step)
                current = self._run_branch_point(point, current, close=force)
            else:
                current = self._apply_operator_state(step, current, force=force)
        return cast(Microbatch, current)

    def _finalize_pipeline(self) -> Microbatch:
        return self._process_pipeline((), force=True)

    def _run_branch_point(
        self,
        point: _BranchPoint,
        inputs: Sequence[RunnerStreamIn],
        *,
        close: bool = False,
    ) -> Microbatch:
        """Route U's output, run each slice through its branch, and rebuild it.

        Each slice goes through its branch's ops in order, each op taking the
        previous op's whole output for the group, and is flushed through
        each, so a group never waits for a later one. The planner admits only
        branch ops whose output does not depend on how their input is cut
        into batches, except one op per branch that holds records: the slice
        goes into it one record at a time, and each batch it releases goes
        out at the record whose push released it. Each op after it runs
        every run of one trigger and lane on its own, so what it returns
        goes out there too, in input order.

        Args:
            point: The branch point.
            inputs: U's output.
            close: Whether the stream ends after ``inputs``: each holding op
                then deposits its last flush, through the ops after it, into
                the close group.
        """
        aggregator = point.aggregator
        try:
            records = cast(Sequence[SampleRecord], inputs)
            for group in point.edge.route(records):
                k = group.header.k
                aggregator.register(group.header)
                for part in group.parts:
                    aggregator.put(part)
                for branch, piece in group.slices.items():
                    chain = point.chains[branch]
                    holder = point.holders.get(branch)
                    current: Sequence[RunnerStreamIn] = piece.records
                    for state in chain if holder is None else chain[:holder]:
                        current = self._run_batches(state, state.enqueue_slice(current))
                    if holder is None:
                        outputs = cast(list[SampleRecord], current)
                        aggregator.put(Part(k, branch, 0, 1, outputs))
                        continue
                    held = cast(list[SampleRecord], current)
                    ready, triggers = self._held_batches(
                        point, branch, held, piece.entries
                    )
                    for part in self._held_parts(point, branch, k, ready, triggers):
                        aggregator.put(part)
            if close and point.holding:
                header = point.edge.close(point.holding)
                aggregator.register(header)
                for branch in point.holding:
                    state = point.chains[branch][point.holders[branch]]
                    ready = state.enqueue([], force=True)
                    nothing: list[int | None] = [None] * len(ready)
                    for part in self._held_parts(
                        point, branch, header.k, ready, nothing
                    ):
                        aggregator.put(part)
        except BaseException:
            aggregator.abort()
            raise
        return cast(Microbatch, point.take_rebuilt())

    @staticmethod
    def _where(point: _BranchPoint, branch: str, state: _InlineOperatorState) -> str:
        """Name ``state``'s op and its branch for errors."""
        return f"{state.node.name!r} in branch {branch!r} of {point.split.name}"

    def _held_batches(
        self,
        point: _BranchPoint,
        branch: str,
        records: list[SampleRecord],
        entries: tuple[Input | SampleRecord, ...],
    ) -> tuple[list[tuple[list[RunnerStreamIn], int]], list[int | None]]:
        """Push a holding op's slice one record at a time.

        Each batch a push releases is triggered by the header entry the
        pushed record came from. A sentinel group's slice, which has no
        entries, goes in whole.

        Returns:
            The batches the slice released, and each one's trigger.
        """
        state = point.chains[branch][point.holders[branch]]
        if not entries:
            ready = state.enqueue(records)
            return ready, [None] * len(ready)
        where = self._where(point, branch, state)
        released: list[tuple[list[RunnerStreamIn], int]] = []
        triggers: list[int | None] = []
        slots = entry_slots(records, entries, branch, where)
        for record, slot in zip(records, slots, strict=True):
            ready = state.enqueue([record])
            released.extend(ready)
            triggers.extend([slot] * len(ready))
        return released, triggers

    def _held_parts(
        self,
        point: _BranchPoint,
        branch: str,
        k: int,
        ready: list[tuple[list[RunnerStreamIn], int]],
        triggers: list[int | None],
    ) -> list[Part]:
        """Run what a holding op released, then the ops after it, as group ``k``.

        Each record keeps the trigger of the batch the holding op released it
        in, through every op after that one, and each run of one trigger and
        lane is one piece. No record makes one empty piece.
        """
        chain = point.chains[branch]
        holder = point.holders[branch]
        state = chain[holder]
        records: list[SampleRecord] = []
        tags: list[int | None] = []
        for batch, trigger in zip(ready, triggers, strict=True):
            outputs = cast(list[SampleRecord], self._run_batches(state, [batch]))
            records.extend(outputs)
            tags.extend([trigger] * len(outputs))
        for after in chain[holder + 1 :]:
            records, tags = self._run_triggered(point, branch, after, records, tags)
        runs = trigger_runs(records, tags)
        if not runs:
            return [Part(k, branch, 0, 1, [])]
        return [
            Part(k, branch, index, len(runs), run, trigger)
            for index, (trigger, run) in enumerate(runs)
        ]

    def _run_triggered(
        self,
        point: _BranchPoint,
        branch: str,
        state: _InlineOperatorState,
        records: list[SampleRecord],
        triggers: list[int | None],
    ) -> tuple[list[SampleRecord], list[int | None]]:
        """Run an op after the holding op on each run of one trigger and lane.

        Each run (:func:`trigger_runs`) is flushed as a slice of its own, and
        each batch's output must descend from its inputs
        (:func:`check_descent`).

        Returns:
            The op's output, and each record's trigger.
        """
        where = self._where(point, branch, state)
        outputs: list[SampleRecord] = []
        tags: list[int | None] = []
        for trigger, run in trigger_runs(records, triggers):
            for batch in state.enqueue_slice(run):
                inputs = batch_inputs(batch[0], branch)
                returned = cast(list[SampleRecord], self._run_batches(state, [batch]))
                check_descent(returned, inputs, branch, where)
                outputs.extend(returned)
                tags.extend([trigger] * len(returned))
        return outputs, tags

    def _cancel_upstream(self, upstream_iter: Iterator[RunnerStageIn] | None) -> None:
        if upstream_iter is None:
            return
        close = getattr(upstream_iter, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass

    def run(self, upstream: Iterable[RunnerStageIn]) -> Iterator[RunnerStageOut]:
        stop_event = threading.Event()
        upstream_holder: dict[str, Iterator[RunnerStageIn] | None] = {"iter": None}

        with self._context_lock:
            self._check_open()
            if self._active:
                raise RuntimeError("Stage runner already in use")
            self._active = True
            self._stop_event = stop_event

        def iterator() -> Iterator[RunnerStageOut]:
            upstream_iter = iter(upstream)
            upstream_holder["iter"] = upstream_iter
            try:
                # A branch point whose branches are all passthrough has no
                # ops but still routes.
                if not self._steps:
                    yield from self._run_passthrough(upstream_iter, stop_event)
                    return

                for state in self.ops:
                    state.reset_buffers()
                    state.check_holding_mode()
                for point in self._points:
                    point.reset()

                for elem in upstream_iter:
                    if stop_event.is_set():
                        break
                    batch = self._coerce_to_batch(elem)
                    if not batch:
                        continue
                    with self._executing_operators():
                        if self._closed:
                            break
                        outputs = self._process_pipeline(batch, force=False)
                    if outputs:
                        yield from self._emit_stage_output(outputs)

                with self._executing_operators():
                    with shutdown_flush(enabled=stop_event.is_set()):
                        tail = [] if self._closed else self._finalize_pipeline()
                if tail:
                    yield from self._emit_stage_output(tail)
            finally:
                stop_event.set()
                self._cancel_upstream(upstream_holder.get("iter"))
                upstream_holder["iter"] = None
                with self._context_lock:
                    self._active = False
                    self._stop_event = None

        stream = iterator()
        if self._prefetch_capacity > 0:

            def _on_stop() -> None:
                stop_event.set()
                self._cancel_upstream(upstream_holder.get("iter"))

            stream = buffered_iterable(
                stream,
                self._prefetch_capacity,
                on_stop=_on_stop,
            )
        return stream

    @contextmanager
    def _executing_operators(self) -> Generator[None, None, None]:
        with self._execution_lock:
            self._execution_thread_id = threading.get_ident()
            try:
                yield
            finally:
                try:
                    if self._closed:
                        self._teardown_operators(hard=self._hard_close)
                finally:
                    self._execution_thread_id = None

    def run_one(self, elem: RunnerStreamIn) -> StreamItem:
        with self._executing_operators():
            return super().run_one(elem)

    def close(self, *, hard: bool = False) -> None:
        with self._context_lock:
            self._closed = True
            self._hard_close = hard
            if self._stop_event is not None:
                self._stop_event.set()
        # Prefetch can execute inline operators on a background thread. After
        # a bounded wait, an active call performs its own teardown on return.
        if self._execution_thread_id == threading.get_ident():
            return  # The active call performs teardown after processing returns.
        with cleanup_budget(hard=hard):
            timeout = 0.0 if hard else remaining_cleanup_timeout()
            if self._execution_lock.acquire(timeout=timeout):
                self._execution_thread_id = threading.get_ident()
                try:
                    self._teardown_operators(hard=hard)
                finally:
                    self._execution_thread_id = None
                    self._execution_lock.release()
