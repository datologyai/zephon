# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Inline stage runner that executes operators synchronously.

The runner walks its stage along the graph's edges. A plain op feeds the next
one. A branch point (a split, the ops of its branches and its merge) runs as
one step: the routing edge cuts the output of the op before the branches (U)
into groups, each slice runs through its branch's ops, and the
``BranchAggregator`` rebuilds every group in input order for the op after the
merge (J). When U runs in this stage, it tags each record with its branch
right after ``process_many``.
"""

import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generator, Iterable, Iterator, Literal, Sequence, Union, cast

from zephon._internal.flush_context import shutdown_flush
from zephon._internal.graph import Merge, Node, Split, Stage, Vertex
from zephon._internal.notify import is_sentinel
from zephon._internal.observability.size_estimator import metric_bytes
from zephon._internal.runners.base import BaseOperatorState, StageRunnerBase
from zephon._internal.runners.branching import (
    BranchAggregator,
    Part,
    RoutingEdge,
    tag_branches,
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
from zephon.types import SampleBatch, SampleRecord, StreamItem


@dataclass
class _InlineOperatorState(BaseOperatorState):
    rr_cursor: int = field(init=False, default=0)
    # The split this op feeds, when it is U: its outputs get their branch.
    route: Split | None = None

    def acquire_instance(self) -> BaseOp:
        instance = self.instances[self.rr_cursor]
        self.rr_cursor = (self.rr_cursor + 1) % len(self.instances)
        return instance


class _BranchPoint:
    """A split, the ops of each of its branches, and its merge.

    Each group finishes before :meth:`InlineStageRunner._run_branch_point`
    returns, so the aggregator holds no group between calls and needs no
    stops: the stream ends when ``run()`` does.
    """

    def __init__(
        self, merge: Merge, chains: dict[str, list[_InlineOperatorState]]
    ) -> None:
        self.split = merge.split
        self.merge = merge
        # Branch name to its ops in order; a passthrough branch has none.
        self.chains = chains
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
        )
        return RoutingEdge.for_merge(self.merge), aggregator

    def _forward(self, records: list[SampleRecord]) -> None:
        self._rebuilt.extend(records)

    def take_rebuilt(self) -> list[SampleRecord]:
        """Return the records the aggregator forwarded since the last call."""
        rebuilt, self._rebuilt = self._rebuilt, []
        return rebuilt


_Step = Union[_InlineOperatorState, _BranchPoint]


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
        try:
            self._points, self._steps = self._build_steps()
        except BaseException:
            self._teardown_operators()
            raise

    def _build_steps(self) -> tuple[list[_BranchPoint], list[_Step]]:
        """Order the stage's ops and branch points along the graph's edges.

        A branch point gathers the ops of its branches and runs right after U,
        or first when U ran in an earlier stage. When the merge ends an
        earlier stage (``batch()`` or a new placement starts one after it),
        the op that reads the merge comes first here.

        Raises:
            RuntimeError: If a branch op runs in another stage, or an op reads
                a split or merge that does not run right before it. The
                planner never builds such a stage.
        """
        state_of = {id(state.node): state for state in self.ops}
        in_branches: set[int] = set()
        points: list[_BranchPoint] = []
        for merge in self._stage.merges:
            chains: dict[str, list[_InlineOperatorState]] = {}
            for branch, tail in merge.branches.items():
                chain: list[_InlineOperatorState] = []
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
            points.append(_BranchPoint(merge, chains))

        after_u = {id(point.split.input): point for point in points}
        steps: list[_Step] = [p for p in points if id(p.split.input) not in state_of]
        for state in self.ops:
            if id(state.node) in in_branches:
                continue
            steps.append(state)
            if id(state.node) in after_u:
                steps.append(after_u[id(state.node)])

        previous: _Step | None = None
        for step in steps:
            if isinstance(step, _InlineOperatorState):
                for vertex in step.node.inputs:
                    if not self._feeds(vertex, previous):
                        raise RuntimeError(
                            f"stage {self._stage_name!r}: {step.node.name!r} reads "
                            f"{vertex.name}, which does not run right before it"
                        )
            previous = step
        return points, steps

    def _feeds(self, vertex: Vertex, previous: _Step | None) -> bool:
        """Whether an op that reads ``vertex`` may run right after ``previous``.

        Only branch ops read a split. A merge feeds the step after its branch
        point, or the first step when it ran in an earlier stage.
        """
        if isinstance(vertex, Split):
            return False
        if not isinstance(vertex, Merge):
            return True
        if isinstance(previous, _BranchPoint):
            return previous.merge is vertex
        return previous is None and all(m is not vertex for m in self._stage.merges)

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
            route=next((s for s in self._stage.routes if s.input is node), None),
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
        ready = state.enqueue(inputs, force=force)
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
            if isinstance(step, _BranchPoint):
                current = self._run_branch_point(step, current)
            else:
                current = self._apply_operator_state(step, current, force=force)
        return cast(Microbatch, current)

    def _finalize_pipeline(self) -> Microbatch:
        return self._process_pipeline((), force=True)

    def _run_branch_point(
        self, point: _BranchPoint, inputs: Sequence[RunnerStreamIn]
    ) -> Microbatch:
        """Route U's output, run each slice through its branch, and rebuild it.

        Each slice is flushed through its branch's ops, so a group never waits
        for a later one. The planner admits only branch ops whose output does
        not depend on how their input is cut into batches.
        """
        aggregator = point.aggregator
        try:
            records = cast(Sequence[SampleRecord], inputs)
            for group in point.edge.route(records):
                aggregator.register(group.header)
                for part in group.parts:
                    aggregator.put(part)
                for branch, piece in group.slices.items():
                    current: Sequence[RunnerStreamIn] = piece.records
                    for state in point.chains[branch]:
                        current = self._apply_operator_state(state, current, force=True)
                    outputs = cast(list[SampleRecord], current)
                    aggregator.put(Part(group.header.k, branch, 0, 1, outputs))
        except BaseException:
            aggregator.abort()
            raise
        return cast(Microbatch, point.take_rebuilt())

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
                if not self.ops:
                    yield from self._run_passthrough(upstream_iter, stop_event)
                    return

                for state in self.ops:
                    state.reset_buffers()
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
            if not self._points:
                return super().run_one(elem)
            return self._run_one_routed(elem)

    def _run_one_routed(self, elem: RunnerStreamIn) -> StreamItem:
        """Run one element through the stage, taking only its branch at a split."""
        self._check_open()
        value: Any = elem
        for step in self._steps:
            if isinstance(step, _BranchPoint):
                split = step.split
                if not isinstance(value, SampleRecord):
                    raise TypeError(
                        f"{split.name} routes single records, got {type(value).__name__}"
                    )
                if value.meta.is_sentinel:
                    # A tombstone has no payload to route; like the routing
                    # edge, send it straight to the merge.
                    states = []
                else:
                    states = step.chains[split.router.route(value.payload)]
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
