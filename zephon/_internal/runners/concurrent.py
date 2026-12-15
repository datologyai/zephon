# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Building blocks shared by concurrent (thread/process) stage runners.

A stage with a branch point runs it on pump threads. U's workers cut each of
U's results by branch (``split_branches``), so U's pump only slices it into
groups with the routing edge, registers each group with the
``BranchAggregator`` and puts each slice on its branch op's queue; when U ran
in an earlier stage, its workers tagged its records and the feeder does this.
Each branch op's pump turns a slice, together with the slices already queued
behind it that fit in one batch, into batches, and each batch's worker counts
how many records each input gave (``output_counts``). The pump cuts each
batch's result back into one part per group, with those counts. Whichever
pump completes a group forwards it to the op after the merge (J), or out of
the stage.
"""

import queue
import threading
import time
from dataclasses import dataclass, field
from multiprocessing import queues as mp_queues
from typing import (
    Any,
    Callable,
    Generic,
    Iterable,
    Iterator,
    NamedTuple,
    Protocol,
    Sequence,
    TypeVar,
    cast,
)

from zephon._internal.flush_context import shutdown_flush
from zephon._internal.graph import Merge
from zephon._internal.observability.size_estimator import metric_bytes
from zephon._internal.runners.base import (
    BaseOperatorState,
    BranchStep,
    StageRunnerBase,
)
from zephon._internal.runners.branching import (
    MAX_SPLIT_BRANCHES,
    BranchAggregator,
    Part,
    RoutingEdge,
    Slice,
    count_outputs_or_raise,
)
from zephon._internal.runners.pump_timer import PumpTimer
from zephon._internal.stream import (
    Microbatch,
    RunnerStageIn,
    RunnerStageOut,
    RunnerStreamIn,
    resolve_lazy_payloads,
)
from zephon._internal.utils import buffered_iterable
from zephon.observability.stats import BackpressureDelta, NodeMetricsDelta
from zephon.ops.accumulators.counting import CountingAccumulator
from zephon.types import SampleBatch, SampleRecord

S = TypeVar("S", bound="ConcurrentOperatorState")
_T = TypeVar("_T")
_QItem = TypeVar("_QItem")

# -- Shutdown timeout constants (seconds) -----------------------------------
_GRACEFUL_THREAD_JOIN: float = 5.0
_HARD_THREAD_JOIN: float = 0.1


class _QueueLike(Protocol[_T]):
    def put(
        self, item: _T, /, block: bool = ..., timeout: float | None = ...
    ) -> None: ...
    def put_nowait(self, item: _T, /) -> None: ...
    def get(self, block: bool = ..., timeout: float | None = ...) -> _T: ...
    def get_nowait(self) -> _T: ...
    def empty(self) -> bool: ...
    def qsize(self) -> int: ...


_EMPTY_EXCEPTIONS: tuple[type[Exception], ...] = (
    queue.Empty,
    getattr(mp_queues, "Empty", queue.Empty),
)


class _Stop:
    """Sentinel payload used to shut down per-operator queues."""


StopToken = _Stop


def _discard_queued(q: _QueueLike[Any]) -> None:
    """Drop whatever ``q`` holds now, without waiting."""
    while True:
        try:
            q.get_nowait()
        except _EMPTY_EXCEPTIONS:
            return


class _InflightCounter:
    """Track how many tasks are currently executing for an operator."""

    def __init__(self) -> None:
        self._count = 0
        self._cv = threading.Condition()

    def increment(self) -> None:
        with self._cv:
            self._count += 1

    def decrement(self) -> None:
        with self._cv:
            self._count -= 1
            if self._count < 0:
                raise RuntimeError("Inflight counter underflowed")
            if self._count == 0:
                self._cv.notify_all()

    def is_zero(self) -> bool:
        with self._cv:
            return self._count == 0

    def peek(self) -> int:
        """Return the current count without acquiring the lock.

        Safe ONLY when the caller guarantees serial access — e.g. the Ray
        runner reads this from the pump thread, which is the sole thread
        that mutates the counter for that runner's operator state. For
        callers that share the counter across producer/consumer threads,
        use :meth:`is_zero` (or add a locked accessor if you need the
        integer value).
        """
        return self._count

    def try_decrement(self) -> bool:
        """Atomically decrement if count > 0. Returns True if decremented."""
        with self._cv:
            if self._count == 0:
                return False
            self._count -= 1
            if self._count == 0:
                self._cv.notify_all()
            return True

    def force_zero(self) -> int:
        """Atomically set count to zero. Returns previous count."""
        with self._cv:
            old = self._count
            self._count = 0
            if old > 0:
                self._cv.notify_all()
            return old


@dataclass(slots=True)
class WorkerErrorInfo:
    """Structured metadata describing a worker-side failure."""

    exc_type: str
    message: str
    formatted_traceback: str


class WorkerCrashed(RuntimeError):
    """Exception raised in the main process when a worker errors."""

    def __init__(self, info: WorkerErrorInfo):
        super().__init__(
            f"Worker raised {info.exc_type}: {info.message}\n{info.formatted_traceback}"
        )
        self.info = info


@dataclass(slots=True)
class RunnerResult:
    """Payload emitted by workers once a micro-batch completes."""

    seq: int
    payload: Microbatch
    wait_ns: int
    consumed_elements: int
    consumed_bytes: int
    queue_depth_snapshot: int
    proc_ns: int
    collect_metrics: bool = True
    ack: Any | None = None
    error: WorkerErrorInfo | None = None
    from_worker: bool = True
    #: For a result of U that its worker cut by branch: one route code per
    #: record (``split_branches``). ``None`` when the records carry tags.
    route_codes: bytes | None = None
    #: For a branch op's batch of data records: how many records each input
    #: gave (``output_counts``), or ``None`` if the worker did not count, or
    #: found a record that came from no input.
    output_counts: tuple[int, ...] | None = None


@dataclass
class ConcurrentOperatorState(BaseOperatorState):
    """Operator state shared by concurrent stage runners.

    Tracks the per-operator machinery common to every concurrent runner:
    the inbound queue the pump reads from, the deterministic-reordering
    buffer, the in-flight work counter, the monotonic seq counters, and
    the pump-thread timer used to attribute pump wall time to disjoint
    phase buckets.
    """

    queue_capacity: int = 1
    # A branch op reports every batch, even an empty one: the merge waits for
    # each piece of a slice.
    in_branch: bool = field(init=False, default=False)
    next_seq: int = field(init=False, default=0)
    emit_seq: int = field(init=False, default=0)
    pending_results: dict[int, RunnerResult] = field(init=False, default_factory=dict)
    # What a branch op's pump took off its queue while it combined slices but
    # could not combine; the pump handles it next.
    held_input: Any = field(init=False, default=None)
    inflight: _InflightCounter = field(init=False)
    input_queue: _QueueLike[Sequence[RunnerStreamIn] | StopToken] = field(init=False)
    pump_timer: PumpTimer = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.inflight = _InflightCounter()
        self.pump_timer = PumpTimer(
            enabled=self.collect_stats,
            stage_index=self.stage_index,
            op_index=self.op_index,
            stage_name=self.stage_name,
            op_name=self.node.name,
        )

    def start_run(self) -> None:
        """Forget the last run: seqs restart at 0 and no input is queued.

        A run that failed or closed early can end before it released every
        seq, with results parked behind a gap and input nobody read. The next
        run would wait for that gap forever and read the old input. Results
        that hold resources are released by the runner when a run ends; the
        runner calls this before the run's threads start.
        """
        self.next_seq = 0
        self.emit_seq = 0
        self.pending_results.clear()
        self.held_input = None
        _discard_queued(self.input_queue)

    @property
    def all_completions_observed(self) -> bool:
        """True iff every worker completion is visible to the pump thread.

        The pump's upstream-closed termination check uses this to decide
        whether in-flight work has fully settled. Subclasses that have an
        async worker→pump handoff gap (e.g. a bounded result_queue the
        worker pushes to) override this to close that observation window.

        The default is ``True`` because the base class makes no assumption
        about an async handoff — runners where the pump itself observes
        every completion synchronously (e.g. direct ``ray.wait()`` on the
        pump thread) have no such window.
        """
        return True


@dataclass(slots=True)
class ConcurrentRunContext:
    """Lifecycle bookkeeping for concurrent runners."""

    stop_token: StopToken
    stage_out_queue: _QueueLike[RunnerStageOut | StopToken]
    stop_event: threading.Event
    pumps: list[threading.Thread] = field(default_factory=list)
    feeder: threading.Thread | None = None
    error: BaseException | None = None
    stop_sent: bool = False


_Run = tuple[int, int, int, int]
"""Part of a branch op's batch: group k, piece index, piece count, input count."""


class _BranchBatch(NamedTuple):
    """A batch a branch op runs, and the pieces of groups it holds.

    ``runs`` cuts the batch's inputs, in order, into one run per group: piece
    ``index`` of ``count`` of group ``k``, of ``size`` inputs. ``inputs`` holds
    the batch's data records, so the pump can count what each gave when the
    worker did not; ``None`` for a sentinel's batch, which is one run.
    """

    runs: tuple[_Run, ...]
    inputs: list[SampleRecord] | None


class _BranchPoint(BranchStep[S], Generic[S]):
    """A branch point whose ops run on pump threads.

    The stage is built once; :meth:`reset` builds the routing edge, the
    aggregator and the table of parts at the start of each run, so group
    numbers restart at 0.

    U's side waits before it opens a group while :meth:`window` groups are
    open, so a slow branch holds U back instead of letting the rest of the
    stream pile up in the merge.
    """

    def __init__(self, merge: Merge, chains: dict[str, list[S]]) -> None:
        """Gather ``merge``'s branch ops; each branch has at most one.

        Raises:
            RuntimeError: If a branch has more than one op.
                ``Pipeline.branch()`` never builds one.
        """
        super().__init__(merge, chains)
        for branch, chain in chains.items():
            if len(chain) > 1:
                names = ", ".join(repr(state.node.name) for state in chain)
                raise RuntimeError(
                    f"branch {branch!r} of {merge.split.name} runs {names}; "
                    + "this runner runs at most one op per branch"
                )
        # Branch name to its op; a passthrough branch has none.
        self.ops: dict[str, S] = {
            branch: chain[0] for branch, chain in chains.items() if chain
        }
        # The op after the merge, or None when the merge ends the stage.
        self.target: S | None = None
        self.edge = RoutingEdge.for_merge(merge)
        # Branch name to what each batch its op runs is, by the batch's seq.
        # Only that op's pump reads and writes it.
        self.parts: dict[str, dict[int, _BranchBatch]] = {
            branch: {} for branch in self.ops
        }
        # Built by reset(): its forward and forward_stop belong to one run.
        self._aggregator: BranchAggregator | None = None

    @property
    def aggregator(self) -> BranchAggregator:
        """The merge's aggregator for the current run.

        Raises:
            RuntimeError: If no run has started.
        """
        if self._aggregator is None:
            raise RuntimeError(f"{self.merge.name}: no run has started")
        return self._aggregator

    def producer(self, branch: str) -> str:
        """Name branch ``branch``'s op as a producer of the aggregator."""
        return f"{self.split.name}.{branch}"

    def window(self) -> int:
        """How many groups may be open at once.

        As many as the branch ops can hold queued or in flight: each op's
        queue capacity plus its parallelism. With passthrough branches only,
        a group completes as it opens, so one is enough.
        """
        held = sum(
            state.queue_capacity + state.parallelism for state in self.ops.values()
        )
        return max(1, held)

    def reset(
        self,
        *,
        deterministic: bool,
        forward: Callable[[list[SampleRecord]], None],
        forward_stop: Callable[[], None],
    ) -> None:
        """Start a run: group numbers restart at 0 and nothing is pending."""
        self.edge = RoutingEdge.for_merge(self.merge)
        self.parts = {branch: {} for branch in self.ops}
        # U's side (its pump, or the feeder) and each branch op send a stop.
        producers = (self.split.name, *(self.producer(b) for b in self.ops))
        self._aggregator = BranchAggregator(
            self.merge.name,
            self.split.router.branches,
            producers,
            deterministic=deterministic,
            forward=forward,
            forward_stop=forward_stop,
            max_open_groups=self.window(),
        )


class ConcurrentStageRunner(StageRunnerBase[S], Generic[S]):
    """Skeleton for concurrent stage runners (threads, processes, ray, ...).

    This class implements the control flow shared by all concurrent runners
    without assuming how completed work travels from workers back to the pump
    thread. Subclasses implement two source-specific hooks —
    :meth:`_drain_results` (non-blocking) and :meth:`_await_one_result`
    (blocking with timeout) — and the loop drives them. The
    :class:`QueueDrainStageRunner` subclass provides bounded-queue
    implementations used by thread and process runners; a Ray-based runner
    plugs in ``ray.wait()``-based implementations.

    * The public API is a pull-driven iterator (:meth:`run`) that yields
      ``RunnerStageOut`` elements to the caller.
    * Internally, each operator in the fused stage owns a small bounded input
      queue and optional buffering rules (via :class:`BaseOperatorState`).
    * When an input micro-batch is ready, the runner schedules it on a worker
      backend (thread pool, process pool, remote worker, etc.) via
      :meth:`_schedule_batch`.
    * Completed work is observed by the pump thread via the subclass's
      :meth:`_drain_results` / :meth:`_await_one_result` hooks. Results flow
      through :meth:`_handle_result` for optional deterministic reordering
      and then downstream via :meth:`_forward_ready_result`.

    Deterministic vs non-deterministic execution
    -------------------------------------------

    The ``deterministic`` flag controls how results are ordered:

    * Non-deterministic mode (default):
      - Results are forwarded to downstream operators in *completion order*.
      - This maximizes throughput and minimizes latency at the cost of
        non-stable ordering when worker runtimes differ.
      - ``RunnerResult.seq`` is still populated but ignored for ordering.

    * Deterministic mode:
      - Each scheduled micro-batch must be assigned a monotonically increasing
        integer sequence number by :meth:`_schedule_batch`.
      - Every worker completion is reported as a :class:`RunnerResult`
        containing that ``seq``, even when the payload is empty because the
        operator buffered or filtered everything.
      - :meth:`_handle_result` stores results in ``pending_results`` and
        advances ``emit_seq`` only when the next integer is present. Out-of-
        order completions simply accumulate in the map until their predecessors
        arrive.

    Under the following constraints, the seq-based scheme reconstructs the
    exact stream a single-threaded run would produce:

    1. Operators are deterministic given a deterministic input micro-batch.
    2. Any cross-element state is confined to a single operator instance, or
       the planner constrains the operator to run with parallelism 1 when
       such state is needed.
    3. Fan-out operators derive child lineage deterministically from their
       inputs.
    4. Operators do not depend on wall-clock interleaving between invocations.

    Example (Batch operator)
    ------------------------

    Consider an operator like ``Batch`` that maintains a per-lane buffer
    inside each operator instance. By default the planner creates a
    single instance (parallelism = 1), so there is exactly one authoritative
    buffer per lane. Inputs traverse the stage in deterministic order, seq
    numbers enforce downstream ordering, and every flush produces the same
    micro-batch boundaries regardless of how worker tasks interleave.

    If for some reason we increase the operator's parallelism above 1,
    those buffers are split across instances and each instance owns an
    independent partial view of the lane. The effective flush boundaries then
    depend on which instance sees which elements first, and batching becomes
    non-deterministic. Operators with this kind of internal buffering are
    therefore currently are required to run single-threaded when deterministic behavior is required.
    Long term we might want to explore extending the buffering features offered by
    the stage runner.

    Accumulator-based buffering
    ---------------------------

    All cross-invocation state is managed by accumulators that run on the
    pump thread (serial). This ensures deterministic batch boundaries:

    * Runner buffering happens in :class:`BaseOperatorState.enqueue` before a
      batch is handed to the worker backend. The operator's accumulator
      determines batch boundaries on the pump thread, tagged with seq
      (in deterministic mode), and then scheduled.
      Time-based and count-based flushes are controlled by the accumulator.

    * When upstream is exhausted, the accumulator's ``flush()`` method is
      called to emit any remaining buffered data. Worker ``process_many``
      calls are stateless across invocations.

    Bounded input and result queues provide backpressure even when operators
    expand or filter the stream. When queues fill up, producers block until
    consumers drain enough space or until the stage is being shut down.

    Subclass responsibilities
    -------------------------

    Concrete runners (e.g. thread-based or process-based) provide the
    backend-specific wiring by implementing:

    * :meth:`_create_context` – allocate a :class:`ConcurrentRunContext`
      containing a stop token, the stage output queue, and shared stop/event
      state.
    * :meth:`_schedule_batch` – submit a micro-batch to the worker backend,
      assign a seq, measure processing time, and eventually surface a
      :class:`RunnerResult` to the pump thread.
    * :meth:`_drain_results` – non-blockingly observe any completed results
      and forward them via :meth:`_handle_result`.
    * :meth:`_await_one_result` – block up to ``timeout`` seconds for at
      least one completion and forward it.
    * :meth:`_ack_result` (optional) – perform backend-specific acknowledgements
      once a result has been forwarded downstream (e.g. freeing shared memory
      in a process-based runner).

    The rest of the coordination – feeding upstream elements into the first
    operator, driving operator pump threads, enforcing deterministic ordering,
    forwarding stop tokens, and exposing the final iterator – is shared between
    all concurrent runners implemented on top of this class.
    """

    _OperatorState: type[S]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._wire_steps()
        self._context_lock = threading.Lock()
        self._active_context: ConcurrentRunContext | None = None
        self._emit_backpressure_metrics: Any = self._ctx_services.get(
            "emit_backpressure_metrics"
        )
        self._emit_pump_metrics: Any = self._ctx_services.get("emit_pump_metrics")
        flush_interval_s = float(self._ctx_services.get("pump_flush_interval_s") or 5.0)
        self._pump_flush_interval_ns: int = int(flush_interval_s * 1_000_000_000)

    # Set by subclasses (thread/process/ray runners) before _create_context().
    _queue_capacity: int

    def _branch_step(self, merge: Merge, chains: dict[str, list[S]]) -> _BranchPoint[S]:
        return _BranchPoint(merge, chains)

    def _splits_in_workers(self, state: S) -> bool:
        """Whether ``state``'s workers cut its results by branch.

        They do when ``state`` is U and its branch point runs in this stage,
        so each result reaches U's pump with its route codes, and the split
        has few enough branches for one byte a record. U's workers tag their
        records otherwise.
        """
        point = self._routes_into.get(state.op_index)
        return (
            point is not None and len(point.split.router.branches) <= MAX_SPLIT_BRANCHES
        )

    def _wire_steps(self) -> None:
        """Connect each step of the stage to the next.

        A plain op feeds the next op's queue, or the stage output when it is
        last. U feeds its branch point's routing edge, a branch op feeds the
        aggregator, and the aggregator feeds J's queue or the stage output.
        The feeder feeds the first step.
        """
        self._points: list[_BranchPoint[S]] = []
        # U's op index to the branch point it routes into.
        self._routes_into: dict[int, _BranchPoint[S]] = {}
        # A branch op's index to its branch point and branch name.
        self._branch_of: dict[int, tuple[_BranchPoint[S], str]] = {}
        # A plain op's index to the op it feeds, or None for the stage output.
        self._feeds_op: dict[int, S | None] = {}
        steps = self._steps
        for index, step in enumerate(steps):
            after = steps[index + 1] if index + 1 < len(steps) else None
            if isinstance(step, BranchStep):
                point = cast(_BranchPoint[S], step)
                # The walk lets only the op that reads the merge follow a
                # branch point.
                point.target = cast(S | None, after)
                self._points.append(point)
                for branch, state in point.ops.items():
                    state.in_branch = True
                    self._branch_of[state.op_index] = (point, branch)
            elif isinstance(after, BranchStep):
                self._routes_into[step.op_index] = cast(_BranchPoint[S], after)
            else:
                self._feeds_op[step.op_index] = after

    def _start_branch_points(self, context: ConcurrentRunContext) -> None:
        """Give each branch point a fresh routing edge, aggregator and parts."""
        for point in self._points:
            target = None if point.target is None else point.target.input_queue

            def forward(
                records: list[SampleRecord],
                target: _QueueLike[Sequence[RunnerStreamIn] | StopToken]
                | None = target,
            ) -> None:
                self._emit_downstream(cast(Microbatch, records), target, context)

            def forward_stop(
                target: _QueueLike[Sequence[RunnerStreamIn] | StopToken]
                | None = target,
            ) -> None:
                self._signal_downstream_stop(target, context)

            point.reset(
                deterministic=self._deterministic,
                forward=forward,
                forward_stop=forward_stop,
            )

    # -- Abstract hooks -------------------------------------------------
    def _create_context(self) -> ConcurrentRunContext:
        """Allocate the per-run context.

        Subclasses may override if they need a custom stage-output queue
        shape; the default is sufficient for thread-, process-, and
        ray-backed runners.
        """
        out_capacity = max(1, self._prefetch_capacity or self._queue_capacity)
        stage_out_queue = queue.Queue[RunnerStageOut | StopToken](maxsize=out_capacity)
        return ConcurrentRunContext(
            stop_token=StopToken(),
            stage_out_queue=stage_out_queue,
            stop_event=threading.Event(),
        )

    def _schedule_batch(
        self,
        state: S,
        batch: list[RunnerStreamIn],
        *,
        wait_ns: int,
        context: ConcurrentRunContext,
    ) -> None:
        """Start ``batch`` on a worker, or stash its result if it is a sentinel.

        The batch's result must carry seq ``state.next_seq``, and the call
        must advance ``next_seq`` by exactly one, unless the run is stopping.
        A branch op's pump numbers the batches of a slice before it schedules
        them (:meth:`_take_slice`); a result whose seq it did not number makes
        :meth:`_deposit` raise.
        """
        raise NotImplementedError

    # -- Optional hooks -------------------------------------------------
    def _before_run(self, context: ConcurrentRunContext) -> None:
        """Hook invoked right after the context is created but before pumps start."""

    def _after_run(self, context: ConcurrentRunContext) -> None:
        """Hook invoked once the iterator exits and pumps are joined."""

    def _on_pump_started(self, state: S) -> None:
        """Hook invoked at the start of ``_operator_loop`` on the pump thread."""

    def _post_schedule_batch(
        self,
        state: S,
        next_queue: _QueueLike[Sequence[RunnerStreamIn] | StopToken] | None,
        context: ConcurrentRunContext,
    ) -> None:
        """Hook invoked after every ``_schedule_batch`` call.

        Subclasses can override this to handle results that were produced
        synchronously during scheduling (e.g. the thread runner's
        ``sync_result`` stash).
        """

    def _ack_result(
        self,
        state: S,
        result: RunnerResult,
        context: ConcurrentRunContext,
    ) -> None:
        """Called after a result payload has been forwarded downstream."""

    # -- Queue helpers --------------------------------------------------
    @staticmethod
    def _queue_put(q: _QueueLike[_T], item: _T, timeout: float) -> None:
        while True:
            try:
                q.put(item, timeout=timeout)
                return
            except _EMPTY_EXCEPTIONS:
                raise
            except queue.Full:
                raise

    @staticmethod
    def _queue_get_nowait(q: _QueueLike[_T]) -> _T:
        try:
            return q.get_nowait()
        except _EMPTY_EXCEPTIONS as exc:
            raise queue.Empty from exc

    @staticmethod
    def _queue_get(q: _QueueLike[_T], timeout: float) -> _T:
        try:
            return q.get(timeout=timeout)
        except _EMPTY_EXCEPTIONS as exc:
            raise queue.Empty from exc

    # -- Source-specific hooks (implemented by subclasses) --------------
    def _drain_results(
        self,
        state: S,
        next_queue: _QueueLike[Sequence[RunnerStreamIn] | StopToken] | None,
        context: ConcurrentRunContext,
    ) -> None:
        """Drain any ready results and forward each via :meth:`_handle_result`.

        Non-blocking and opportunistic; subclasses may rate-limit the sweep
        (the Ray runner does). Subclasses implement this per their result
        source — queue-pop for queue-drain runners, ``ray.wait()`` for
        ray-based runners, etc.
        """
        raise NotImplementedError

    def _await_one_result(
        self,
        state: S,
        next_queue: _QueueLike[Sequence[RunnerStreamIn] | StopToken] | None,
        context: ConcurrentRunContext,
        timeout: float,
    ) -> None:
        """Block up to ``timeout`` for at least one result and forward it.

        Called from the upstream-closed drain path when we're waiting for
        in-flight work to settle. Forwards via :meth:`_handle_result`. A
        single-attempt wait is acceptable; the outer loop retries if
        nothing arrives. Subclasses implement this per their result source.
        """
        raise NotImplementedError

    # -- Core loops -----------------------------------------------------

    def _handle_result(
        self,
        state: S,
        result: RunnerResult,
        next_queue: _QueueLike[Sequence[RunnerStreamIn] | StopToken] | None,
        context: ConcurrentRunContext,
    ) -> None:
        if result.error is not None:
            self._forward_ready_result(state, result, next_queue, context)
            return
        if state.deterministic:
            state.pending_results[result.seq] = result
            while state.emit_seq in state.pending_results:
                ready = state.pending_results.pop(state.emit_seq)
                state.emit_seq += 1
                self._forward_ready_result(state, ready, next_queue, context)
            return
        self._forward_ready_result(state, result, next_queue, context)

    def _forward_ready_result(
        self,
        state: S,
        result: RunnerResult,
        next_queue: _QueueLike[Sequence[RunnerStreamIn] | StopToken] | None,
        context: ConcurrentRunContext,
    ) -> None:
        if result.error is not None:
            exc = WorkerCrashed(result.error)
            self._record_error(context, exc)
            self._ack_result(state, result, context)
            return
        point = self._routes_into.get(state.op_index)
        if point is not None:
            if result.payload:
                self._route(point, result.payload, context, result.route_codes)
        elif state.in_branch:
            self._deposit(state, result, context)
        elif result.payload:
            self._emit_downstream(result.payload, next_queue, context)
        self._record_result_metrics(state, result)
        self._ack_result(state, result, context)

    def _route(
        self,
        point: _BranchPoint[S],
        items: Sequence[RunnerStreamIn],
        context: ConcurrentRunContext,
        codes: bytes | None = None,
    ) -> None:
        """Cut one result of U into groups and send each group on its way.

        ``codes`` are the route codes of a result U's worker cut by branch;
        without them the records carry tags. The aggregator gets each header
        before any part of its group, and the passthrough parts; each slice
        goes on its branch op's queue. Before each group opens, this waits
        while the branch point's window is full, and gives up the rest once
        the run stops.
        """
        aggregator = point.aggregator
        records = cast(list[SampleRecord], items)
        groups = (
            point.edge.route(records)
            if codes is None
            else point.edge.route_split(records, codes)
        )
        for group in groups:
            if not aggregator.wait_for_room(context.stop_event.is_set):
                # The edge already numbered the groups given up here, so a
                # later header would come out of order. The run is ending,
                # and no open group will complete: drop them all.
                aggregator.abort()
                return
            aggregator.register(group.header)
            for part in group.parts:
                aggregator.put(part)
            for branch, piece in group.slices.items():
                # A branch op's queue also carries slices; its pump takes
                # them apart.
                queue_ = cast(_QueueLike[Any], point.ops[branch].input_queue)
                self._put_into_queue(queue_, piece, context)

    def _take_slice(
        self, state: S, piece: Slice, context: ConcurrentRunContext
    ) -> list[tuple[list[RunnerStreamIn], int]]:
        """Cut a slice, and the slices queued behind it that fit, into batches.

        A data slice takes along the data slices already on the op's queue
        while their records fit in one batch (:meth:`_combine_slices`); it
        never waits for more. The slices are flushed, so a group never waits
        for a later one, and the batches get the next seqs; each notes which
        piece of which group each of its runs of inputs is. Inputs left in no
        batch, as when the accumulator drops a partial batch, make an empty
        piece of their group, and so does a source-exhaustion notice the op
        already heard.

        Raises:
            RuntimeError: If the op's accumulator put the records out of order
                across its batches.
        """
        point, branch = self._branch_of[state.op_index]
        parts = point.parts[branch]
        if piece.records[0].meta.is_sentinel:
            # A sentinel's slice holds the sentinel alone.
            ready = state.enqueue(piece.records, force=True)
            if not ready:
                point.aggregator.put(Part(piece.k, branch, 0, 1, []))
            for index in range(len(ready)):
                run = (piece.k, index, len(ready), 0)
                parts[state.next_seq + index] = _BranchBatch((run,), None)
            return ready
        slices = self._combine_slices(state, piece)
        if len(slices) == 1:
            records = piece.records
        else:
            records = [record for each in slices for record in each.records]
        ready = state.enqueue(records, force=True)
        # Cut the records, in order, into runs by group: (slice, piece, inputs).
        pieces = [0] * len(slices)
        group = 0
        left = len(slices[0].records)

        def cut(size: int) -> list[tuple[int, int, int]]:
            nonlocal group, left
            runs: list[tuple[int, int, int]] = []
            while size:
                while not left:
                    group += 1
                    left = len(slices[group].records)
                take = min(size, left)
                runs.append((group, pieces[group], take))
                pieces[group] += 1
                size -= take
                left -= take
            return runs

        cuts: list[list[tuple[int, int, int]]] = []
        start = 0
        for batch, _ in ready:
            end = start + len(batch)
            if (
                end > len(records)
                or batch[0] is not records[start]
                or batch[-1] is not records[end - 1]
            ):
                # Each batch keeps input order, so checking its ends checks
                # that the batches cut the records in order.
                raise RuntimeError(
                    f"{state.node.name!r} in branch {branch!r} of "
                    f"{point.split.name} batched group {slices[group].k} out of "
                    "input order; a branch op's batches must keep it"
                )
            cuts.append(cut(len(batch)))
            start = end
        # An accumulator that drops a partial batch (drop_last) leaves the last
        # records in no batch: each run of them is a piece that gave nothing.
        dropped = cut(len(records) - start)
        for offset, ((batch, _), runs) in enumerate(zip(ready, cuts)):
            parts[state.next_seq + offset] = _BranchBatch(
                tuple(
                    (slices[at].k, index, pieces[at], size) for at, index, size in runs
                ),
                cast(list[SampleRecord], batch),
            )
        for at, index, size in dropped:
            point.aggregator.put(
                Part(slices[at].k, branch, index, pieces[at], [], (0,) * size)
            )
        return ready

    def _combine_slices(self, state: S, piece: Slice) -> list[Slice]:
        """Take the data slices queued behind ``piece`` that fit in its batch.

        Only an op whose accumulator is a ``CountingAccumulator`` that keeps
        partial batches combines: its ``max_batch`` bounds the records taken,
        and the slices must share ``piece``'s lane, as its batches do. Branch
        ops are record-local and not batch-shape-sensitive, so combining
        changes no output. The first item that is not such a slice, or does
        not fit, is held for the pump's next turn.
        """
        accumulator = state.accumulator_impl
        if type(accumulator) is not CountingAccumulator or accumulator._drop_last:
            return [piece]
        limit = accumulator._max_batch
        total = len(piece.records)
        lane = piece.records[0].meta.lane_id
        slices = [piece]
        while total < limit:
            try:
                item = self._queue_get_nowait(state.input_queue)
            except queue.Empty:
                break
            if not isinstance(item, Slice) or (
                total + len(item.records) > limit
                or item.records[0].meta.is_sentinel
                or item.records[0].meta.lane_id != lane
            ):
                state.held_input = item
                break
            state.pump_timer.note("items_consumed")
            slices.append(item)
            total += len(item.records)
        return slices

    def _deposit(
        self, state: S, result: RunnerResult, context: ConcurrentRunContext
    ) -> None:
        """Give a branch op's result to the aggregator as one part of its group.

        The part carries how many records each input gave: the worker's
        count, or one made here.

        Raises:
            RuntimeError: If the result came from no slice, or holds a record
                that came from none of its inputs in input order.
        """
        point, branch = self._branch_of[state.op_index]
        found = point.parts[branch].pop(result.seq, None)
        if found is None:
            if context.stop_event.is_set():
                return  # Shutting down: the group will not complete anyway.
            raise RuntimeError(
                f"{state.node.name!r} in branch {branch!r} of {point.split.name} "
                + f"returned batch {result.seq}, which came from no slice"
            )
        records = cast(list[SampleRecord], result.payload)
        aggregator = point.aggregator
        runs = found.runs
        inputs = found.inputs
        if inputs is None:
            ((k, index, count, _),) = runs
            aggregator.put(Part(k, branch, index, count, records))
            return
        counts = result.output_counts
        if counts is None or len(counts) != len(inputs) or sum(counts) != len(records):
            counts = count_outputs_or_raise(
                point.merge.name,
                branch,
                [(k, size) for k, _, _, size in runs],
                inputs,
                records,
            )
        if len(runs) == 1:
            ((k, index, count, _),) = runs
            aggregator.put(Part(k, branch, index, count, records, counts))
            return
        first = 0
        taken = 0
        for k, index, count, size in runs:
            given = counts[first : first + size]
            end = taken + sum(given)
            aggregator.put(Part(k, branch, index, count, records[taken:end], given))
            first += size
            taken = end

    def _record_result_metrics(self, state: S, result: RunnerResult) -> None:
        if not result.collect_metrics or result.error is not None:
            return
        if not self._tracking_mode.collects_nodes:
            return
        metrics_meta = self._metrics_meta[state.op_index]
        stage_index, stage_name, op_index, op_name = metrics_meta
        produced_elements = len(result.payload)
        produced_bytes = metric_bytes(result.payload) if self._measure_bytes else 0
        delta = NodeMetricsDelta(
            stage_index=stage_index,
            op_index=op_index,
            stage_name=stage_name,
            name=op_name,
            processed_ns=result.proc_ns,
            produced_elements=produced_elements,
            consumed_elements=result.consumed_elements,
            produced_bytes=produced_bytes,
            consumed_bytes=result.consumed_bytes,
            wait_ns=result.wait_ns,
            max_queue_depth=result.queue_depth_snapshot,
            min_processing_ns=result.proc_ns,
            max_processing_ns=result.proc_ns,
        )
        self._record_node_metrics(delta)

    def _emit_downstream(
        self,
        elements: Microbatch,
        next_queue: _QueueLike[Sequence[RunnerStreamIn] | StopToken] | None,
        context: ConcurrentRunContext,
    ) -> None:
        if not elements:
            return
        if next_queue is not None:
            self._put_into_queue(next_queue, elements, context)
            return
        self._emit_stage_output(elements, context)

    def _emit_stage_output(
        self,
        elements: Microbatch,
        context: ConcurrentRunContext,
    ) -> None:
        """Emit elements to the stage output queue.

        Resolves any ``LazyPayload`` instances before emission — downstream
        thread stages and the engine iterator expect materialized payloads.
        """
        if not elements:
            return
        resolve_lazy_payloads(elements)
        if self._emit_microbatches:
            self._put_into_queue(context.stage_out_queue, elements, context)
            return
        for elem in elements:
            self._put_into_queue(context.stage_out_queue, elem, context)

    def _next_queue_for(
        self, state: S
    ) -> _QueueLike[Sequence[RunnerStreamIn] | StopToken] | None:
        """Return the input queue of the op ``state`` feeds, or None.

        None means the stage output, or that ``state`` is U or a branch op,
        which feed their branch point instead.
        """
        after = self._feeds_op.get(state.op_index)
        return None if after is None else after.input_queue

    def _operator_loop(self, idx: int, context: ConcurrentRunContext) -> None:
        state = self.ops[idx]
        next_queue = self._next_queue_for(state)

        state.reset_buffers()
        state.pump_timer.start_window()
        upstream_closed = False
        self._on_pump_started(state)

        try:
            while True:
                self._drain_results(state, next_queue, context)
                self._maybe_flush_pump_timer(state)

                if upstream_closed:
                    if (
                        state.inflight.is_zero()
                        and state.all_completions_observed
                        and (not state.pending_results or context.error is not None)
                        and not state.accumulator_impl.has_pending_data()
                    ):
                        # Final drain to catch results that arrived after the loop's drain.
                        # Closes the handoff-observation window: a worker may have completed
                        # put_result() and decremented its handoff counter between our drain
                        # and this check, in which case a fresh drain exposes the result.
                        self._drain_results(state, next_queue, context)

                        # In the error case, we don't wait for missing seq gaps.
                        if context.error is not None:
                            # Use list() to snapshot: other threads may still modify pending_results.
                            for pending in list(state.pending_results.values()):
                                self._ack_result(state, pending, context)
                            state.pending_results.clear()

                        self._signal_stop(state, next_queue, context)
                        return
                    self._await_one_result(state, next_queue, context, timeout=0.05)
                    continue

                if context.stop_event.is_set():
                    upstream_closed = True
                    with shutdown_flush():
                        ready = state.enqueue([], force=True)
                    for batch, wait_ns in ready:
                        self._drain_results(state, next_queue, context)
                        self._schedule_batch(
                            state,
                            batch,
                            wait_ns=wait_ns,
                            context=context,
                        )
                        self._post_schedule_batch(state, next_queue, context)
                    continue

                # Try non-blocking get first so we don't stall for 50 ms
                # when input is already available.
                try:
                    if state.held_input is not None:
                        item = state.held_input
                        state.held_input = None
                    else:
                        item = self._queue_get_nowait(state.input_queue)
                except queue.Empty:
                    self._drain_results(state, next_queue, context)
                    try:
                        with state.pump_timer.measure("input_wait"):
                            item = self._queue_get(state.input_queue, timeout=0.05)
                    except queue.Empty:
                        continue

                # Shutdown may have started during the queue read. Let the
                # existing stop_event branch above perform the shutdown flush.
                if context.stop_event.is_set():
                    continue

                if isinstance(item, _Stop):
                    upstream_closed = True
                    ready = state.enqueue([], force=True)
                elif isinstance(item, Slice):
                    state.pump_timer.note("items_consumed")
                    ready = self._take_slice(state, item, context)
                else:
                    state.pump_timer.note("items_consumed")
                    ready = state.enqueue(item, force=False)

                # Drain results after every dispatch to keep workers unblocked.
                for batch, wait_ns in ready:
                    self._schedule_batch(
                        state,
                        batch,
                        wait_ns=wait_ns,
                        context=context,
                    )
                    self._post_schedule_batch(state, next_queue, context)
                    self._drain_results(state, next_queue, context)
        except BaseException as exc:  # noqa: BLE001
            # Any unexpected failure in the pump should propagate as a stage error
            # so the iterator can stop cleanly rather than killing the thread.
            self._record_error(context, exc)
            return
        finally:
            self._flush_pump_timer(state)

    def _maybe_flush_pump_timer(self, state: S) -> None:
        """Emit a pump-timing delta if the cadence has elapsed."""
        if self._emit_pump_metrics is None or not state.pump_timer.enabled:
            return
        now_ns = time.perf_counter_ns()
        if not state.pump_timer.should_flush(now_ns, self._pump_flush_interval_ns):
            return
        delta = state.pump_timer.flush(now_ns)
        if delta is not None:
            self._emit_pump_metrics(delta)

    def _flush_pump_timer(self, state: S) -> None:
        """Emit the final pump-timing delta on pump exit."""
        if self._emit_pump_metrics is None or not state.pump_timer.enabled:
            return
        delta = state.pump_timer.flush()
        if delta is not None and delta.has_samples():
            self._emit_pump_metrics(delta)

    def _signal_stop(
        self,
        state: S,
        next_queue: _QueueLike[Sequence[RunnerStreamIn] | StopToken] | None,
        context: ConcurrentRunContext,
    ) -> None:
        """Tell what ``state`` feeds that ``state`` is done."""
        point = self._routes_into.get(state.op_index)
        if point is not None:
            self._stop_route(point, context)
        elif state.in_branch:
            point, branch = self._branch_of[state.op_index]
            self._stop_producer(point, point.producer(branch), context)
        else:
            self._signal_downstream_stop(next_queue, context)

    def _stop_route(
        self, point: _BranchPoint[S], context: ConcurrentRunContext
    ) -> None:
        """Stop each branch op after its last slice, then U's side of the merge."""
        for state in point.ops.values():
            self._put_into_queue(state.input_queue, context.stop_token, context)
        self._stop_producer(point, point.split.name, context)

    @staticmethod
    def _stop_producer(
        point: _BranchPoint[S], producer: str, context: ConcurrentRunContext
    ) -> None:
        """Record a producer's stop; the aggregator stops J after the last one.

        When the run is ending early, after an error or a close, groups still
        open will never complete, so they are dropped first.
        """
        aggregator = point.aggregator
        if context.stop_event.is_set():
            aggregator.abort()
        try:
            aggregator.stop(producer)
        except BaseException:
            aggregator.abort()
            raise

    def _signal_downstream_stop(
        self,
        next_queue: _QueueLike[Sequence[RunnerStreamIn] | StopToken] | None,
        context: ConcurrentRunContext,
    ) -> None:
        if next_queue is None:
            self._put_stage_stop(context)
        else:
            self._put_into_queue(next_queue, context.stop_token, context)

    def _put_into_queue(
        self,
        q: _QueueLike[_QItem],
        item: _QItem,
        context: ConcurrentRunContext,
    ) -> None:
        while True:
            try:
                q.put(item, timeout=0.1)
                return
            except queue.Full:
                # Backpressure: pump thread can't forward to downstream queue
                if self._emit_backpressure_metrics is not None:
                    self._emit_backpressure_metrics(
                        BackpressureDelta(
                            stage_index=self._stage_index,
                            put_into_queue_backpressure_events=1,
                        )
                    )
                if context.stop_event.is_set():
                    try:
                        q.put_nowait(item)
                    except queue.Full:
                        return
                continue

    def _put_stage_stop(self, context: ConcurrentRunContext) -> None:
        if context.stop_sent:
            return
        context.stop_sent = True
        self._put_into_queue(context.stage_out_queue, context.stop_token, context)

    def _record_error(
        self,
        context: ConcurrentRunContext,
        exc: BaseException,
    ) -> None:
        if context.error is None:
            context.error = exc
            context.stop_event.set()
            # A pump that raised sends no stop, so no producer may abort the
            # open groups on its way out; drop them here.
            for point in self._points:
                point.aggregator.abort()
            self._put_stage_stop(context)

    def _start_feeder(
        self,
        upstream: Iterable[RunnerStageIn],
        context: ConcurrentRunContext,
    ) -> None:
        # A branch point whose branches are all passthrough has no ops but
        # still routes.
        if not self._steps:

            def passthrough() -> None:
                try:
                    for elem in upstream:
                        if context.stop_event.is_set():
                            break
                        batch: Microbatch
                        if isinstance(elem, list):
                            batch = elem
                            for item in batch:
                                if not isinstance(item, (SampleRecord, SampleBatch)):
                                    raise TypeError(
                                        "Passthrough stage received unsupported element "
                                        + f"{type(item)!r} inside microbatch"
                                    )
                        elif isinstance(elem, (SampleRecord, SampleBatch)):
                            batch = [elem]
                        else:
                            raise TypeError(
                                "Passthrough stage received unsupported element "
                                + f"{type(elem)!r}"
                            )
                        self._emit_stage_output(batch, context)
                except BaseException as exc:  # noqa: BLE001
                    self._record_error(context, exc)
                finally:
                    self._put_stage_stop(context)

            feeder = threading.Thread(target=passthrough, daemon=True)
            feeder.start()
            context.feeder = feeder
            return

        entry = self._steps[0]
        if isinstance(entry, BranchStep):
            self._start_routing_feeder(cast(_BranchPoint[S], entry), upstream, context)
            return
        first_state = entry

        def feed() -> None:
            try:
                for elem in upstream:
                    if context.stop_event.is_set():
                        break
                    batch: Sequence[RunnerStreamIn]
                    if isinstance(elem, list):
                        batch = elem
                    else:
                        batch = [elem]
                    self._put_into_queue(first_state.input_queue, batch, context)
            except BaseException as exc:  # noqa: BLE001
                self._record_error(context, exc)
            finally:
                self._put_into_queue(
                    first_state.input_queue,
                    context.stop_token,
                    context,
                )

        feeder = threading.Thread(target=feed, daemon=True)
        feeder.start()
        context.feeder = feeder

    def _start_routing_feeder(
        self,
        point: _BranchPoint[S],
        upstream: Iterable[RunnerStageIn],
        context: ConcurrentRunContext,
    ) -> None:
        """Feed a stage whose U ran in an earlier stage and tagged its records.

        Each upstream microbatch is one result of U, so it becomes one group,
        as it would on U's pump.
        """

        def feed() -> None:
            try:
                for elem in upstream:
                    if context.stop_event.is_set():
                        break
                    batch = self._coerce_to_batch(elem)
                    if batch:
                        self._route(point, batch, context)
            except BaseException as exc:  # noqa: BLE001
                self._record_error(context, exc)
            finally:
                try:
                    self._stop_route(point, context)
                except BaseException as exc:  # noqa: BLE001
                    self._record_error(context, exc)

        feeder = threading.Thread(target=feed, daemon=True)
        feeder.start()
        context.feeder = feeder

    def _start_operator_threads(self, context: ConcurrentRunContext) -> None:
        if not self.ops:
            return
        for idx in range(len(self.ops)):
            thread = threading.Thread(
                target=self._operator_loop,
                args=(idx, context),
                daemon=True,
                name=f"StageRunner-op{idx}",
            )
            thread.start()
            context.pumps.append(thread)

    def _join_threads(
        self, context: ConcurrentRunContext, *, hard: bool = False
    ) -> None:
        timeout = _HARD_THREAD_JOIN if hard else _GRACEFUL_THREAD_JOIN
        for thread in context.pumps:
            thread.join(timeout=timeout)
        if context.feeder is not None:
            context.feeder.join(timeout=timeout)

    # -- Public API -----------------------------------------------------
    def run(self, upstream: Iterable[RunnerStageIn]) -> Iterator[RunnerStageOut]:
        context = self._create_context()
        with self._context_lock:
            self._check_open()
            if self._active_context is not None:
                raise RuntimeError("Stage runner already in use")
            self._active_context = context

        try:
            self._start_branch_points(context)
            self._before_run(context)
            # After _before_run, which may give an op new queues.
            for state in self.ops:
                state.start_run()
            self._start_operator_threads(context)
            self._start_feeder(upstream, context)

            def iterator() -> Iterator[RunnerStageOut]:
                try:
                    while True:
                        try:
                            item = self._queue_get(context.stage_out_queue, timeout=0.1)
                        except queue.Empty:
                            if context.stop_event.is_set():
                                break
                            continue
                        if isinstance(item, _Stop):
                            break
                        yield item
                    if context.error is not None:
                        raise context.error
                finally:
                    context.stop_event.set()
                    self._join_threads(context)

            stream = iterator()
            if self._prefetch_capacity > 0:

                def _on_stop() -> None:
                    context.stop_event.set()
                    self._put_stage_stop(context)

                stream = buffered_iterable(
                    stream,
                    self._prefetch_capacity,
                    on_stop=_on_stop,
                )
            yield from stream
        finally:
            self._after_run(context)
            with self._context_lock:
                self._active_context = None
