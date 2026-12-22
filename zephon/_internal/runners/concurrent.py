# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Building blocks shared by concurrent (thread/process) stage runners.

A stage with a branch point runs it on pump threads. U's pump cuts each of
U's results into groups with the routing edge, registers each group with the
``BranchAggregator`` and puts each slice on the queue of its branch's first
op; when U ran in an earlier stage, the feeder does this. Each branch op's
pump turns a slice into batches. An op that another op of its branch follows
puts the results of a slice's batches back together into one slice for that
op; the branch's last op deposits each batch's result as one part. Whichever
pump completes a group forwards it to the op after the merge (J), or out of
the stage.

One op of a branch may hold records across groups (holding mode, as a packer
does). Its pump pushes each slice one record at a time and numbers what each
push releases as a piece of the slice's group, tagged with its trigger; a
slice that releases nothing is one empty piece at once. An op after it takes
the group's pieces as one slice that carries each record's trigger, runs each
run of one trigger and lane as a slice of its own, and tags each batch with
its run's trigger. When U's side stops, it opens a close group, and each holding op
deposits there, through the ops after it, what it still holds; each op sends
its stop on only after the close group's pieces.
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
    BranchAggregator,
    Input,
    Part,
    RoutingEdge,
    Slice,
    batch_inputs,
    check_descent,
    entry_slots,
    trigger_runs,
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
    # A branch op reports every batch, even an empty one: the next op of its
    # branch, or the merge after the last one, waits for each piece of a slice.
    in_branch: bool = field(init=False, default=False)
    next_seq: int = field(init=False, default=0)
    emit_seq: int = field(init=False, default=0)
    pending_results: dict[int, RunnerResult] = field(init=False, default_factory=dict)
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


@dataclass(frozen=True, slots=True)
class _BranchLink(Generic[S]):
    """Where a branch op sends what it returns.

    Attributes:
        point: The branch point the op runs in.
        branch: The branch the op is in.
        next: The op after it in its branch, which takes its output for each
            group as one slice; None for the branch's last op, whose results
            go to the aggregator as parts.
        holds: Whether the op holds records across groups (holding mode).
        ordered: Whether a holding op comes after it in its branch, so it
            sends groups on in the order it took them.
        triggered: Whether it comes after its branch's holding op, so its
            slices carry each record's trigger.
    """

    point: "_BranchPoint[S]"
    branch: str
    next: S | None
    holds: bool = False
    ordered: bool = False
    triggered: bool = False

    def where(self, state: S) -> str:
        """Name ``state``'s op and its branch for errors."""
        return (
            f"{state.node.name!r} in branch {self.branch!r} of {self.point.split.name}"
        )


class _Piece(NamedTuple):
    """Which piece of which group a batch a branch op runs is.

    Attributes:
        k: The group.
        index: Which piece of the group's output the batch's result is.
        count: How many pieces the op returns for the group.
        trigger: The piece's trigger: the header entry whose push into the
            holding op released it or what it came from; ``None`` for an
            op before the holding op, in a record-local branch, and in a
            sentinel or close group.
        inputs: For an op after the holding op, the batch's data records,
            which its result is checked against (:func:`check_descent`).
    """

    k: int
    index: int
    count: int
    trigger: int | None = None
    inputs: tuple[Input, ...] | None = None


class _Gathering:
    """The pieces of one group's output a branch op has returned so far.

    Attributes:
        count: How many pieces the op cut the group's slice into.
        entries: The group header's entries, which go on with the slice.
        triggered: Whether the slice it makes carries each record's trigger:
            the op is its branch's holding op or comes after it.
        pieces: The pieces back so far, by index, each with its trigger.
    """

    __slots__ = ("count", "entries", "pieces", "triggered")

    def __init__(
        self,
        count: int,
        entries: tuple[Input | SampleRecord, ...],
        *,
        triggered: bool = False,
    ) -> None:
        self.count = count
        self.entries = entries
        self.triggered = triggered
        self.pieces: dict[int, tuple[list[SampleRecord], int | None]] = {}

    def complete(self) -> bool:
        return len(self.pieces) == self.count


class _BranchPoint(BranchStep[S], Generic[S]):
    """A branch point whose ops run on pump threads.

    The stage is built once; :meth:`reset` builds the routing edge, the
    aggregator and the tables of pieces at the start of each run, so group
    numbers restart at 0.

    A branch's ops run in order. The routing edge puts each slice on the
    queue of the branch's first op, which cuts it into batches, each one
    piece of the slice's group. An op that another op follows gathers its
    pieces of a group and, once all are back, sends them on in order as one
    slice of that group (:meth:`gather`). So every op of a branch takes each
    group whole, as the first op does, and the group's k travels with it.
    The branch's last op deposits its pieces into the aggregator.

    A branch with an op that holds records needs the ops up to that one to
    take groups in k order, so its flushes fall where they did. The routing
    edge sends slices in k order; an op before the holding op sends on each
    group's slice in the order it took them, even when a later group's
    pieces come back first. The holding op, and each op after it, sends on a
    slice that carries each record's trigger, from the piece it was in.

    U's side waits before it opens a group while :meth:`window` groups are
    open, so a slow branch holds U back instead of letting the rest of the
    stream pile up in the merge.
    """

    def __init__(
        self,
        merge: Merge,
        chains: dict[str, list[S]],
        holding: tuple[str, ...],
    ) -> None:
        """Gather ``merge``'s branch ops, in order along each branch."""
        super().__init__(merge, chains, holding)
        # Branch name to its first op, which takes the routing edge's slices;
        # a passthrough branch has none.
        self.heads: dict[str, S] = {
            branch: chain[0] for branch, chain in chains.items() if chain
        }
        # Each branch op's index to where its output goes.
        self.links: dict[int, _BranchLink[S]] = {}
        for branch, chain in chains.items():
            holder = self.holders.get(branch)
            for position, (state, after) in enumerate(zip(chain, [*chain[1:], None])):
                self.links[state.op_index] = _BranchLink(
                    self,
                    branch,
                    after,
                    holds=position == holder,
                    ordered=holder is not None and position < holder,
                    triggered=holder is not None and position > holder,
                )
        # The op after the merge, or None when the merge ends the stage.
        self.target: S | None = None
        self.edge = RoutingEdge.for_merge(merge)
        # A branch op's index to the group, piece, piece count, trigger and
        # guard inputs of each batch it runs, by the batch's seq. Only that
        # op's pump reads and writes its table.
        self.parts: dict[int, dict[int, _Piece]] = {}
        # An op that another op follows: its index to the pieces it has
        # returned of each group still missing some, by k, in the order it
        # took the groups. Only its pump reads and writes its table.
        self.gathering: dict[int, dict[int, _Gathering]] = {}
        # The current run's close group, once U's side opened it.
        self.close_k: int | None = None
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
        """Name branch ``branch``'s last op as a producer of the aggregator."""
        return f"{self.split.name}.{branch}"

    def window(self) -> int:
        """How many groups may be open at once.

        As many as the branch ops can hold queued or in flight: each op's
        queue capacity plus its parallelism, over every op of every branch.
        With passthrough branches only, a group completes as it opens, so one
        is enough.
        """
        held = sum(
            state.queue_capacity + state.parallelism
            for chain in self.chains.values()
            for state in chain
        )
        return max(1, held)

    def expect(
        self,
        op_index: int,
        k: int,
        count: int,
        entries: tuple[Input | SampleRecord, ...] = (),
    ) -> None:
        """Note that an op that another op follows cut group ``k`` into ``count``.

        Its pump calls this when it takes the group's slice, or, for a
        holding op, when it flushes into the close group, so :meth:`gather`
        knows the order the op took its groups in.
        """
        link = self.links[op_index]
        self.gathering[op_index][k] = _Gathering(
            count, entries, triggered=link.holds or link.triggered
        )

    def gather(
        self,
        op_index: int,
        k: int,
        index: int,
        records: list[SampleRecord],
        trigger: int | None = None,
    ) -> list[Slice]:
        """Keep piece ``index`` of an op's output for group ``k``.

        Args:
            op_index: The op that returned the piece; another op follows it.
            k: The group the piece belongs to; :meth:`expect` noted it.
            index: Which piece of the group's output it is.
            records: The piece's records, in input order.
            trigger: The piece's trigger, for the holding op or an op after
                it.

        Returns:
            The slices that may go to the next op now: each one a group whose
            pieces are all back, their records in piece order. Before a
            holding op, a group waits for every group the op took before it.
        """
        groups = self.gathering[op_index]
        gathering = groups[k]
        gathering.pieces[index] = (records, trigger)
        if not self.links[op_index].ordered:
            if not gathering.complete():
                return []
            del groups[k]
            return [self._slice(k, gathering)]
        ready: list[Slice] = []
        while groups:
            first = next(iter(groups))
            gathering = groups[first]
            if not gathering.complete():
                break
            del groups[first]
            ready.append(self._slice(first, gathering))
        return ready

    @staticmethod
    def _slice(k: int, gathering: _Gathering) -> Slice:
        """Join a gathered group's pieces, in piece order, into one slice.

        After the holding op, each record keeps its piece's trigger.
        """
        pieces = [gathering.pieces[index] for index in range(gathering.count)]
        records = [record for piece, _ in pieces for record in piece]
        if not gathering.triggered:
            return Slice(k, records, gathering.entries)
        triggers = tuple(trigger for piece, trigger in pieces for _ in piece)
        return Slice(k, records, gathering.entries, triggers)

    def tables(self, op_index: int) -> list[dict[int, Any]]:
        """The current run's tables that branch op ``op_index``'s pump keeps.

        Its parts and, when another op follows it, its gathering. The pump
        empties them when it exits: after an error or a close, groups still
        missing pieces never complete, and their records would stay live as
        long as the runner.
        """
        tables: list[dict[int, Any]] = [self.parts[op_index]]
        if self.links[op_index].next is not None:
            tables.append(self.gathering[op_index])
        return tables

    def reset(
        self,
        *,
        deterministic: bool,
        forward: Callable[[list[SampleRecord]], None],
        forward_stop: Callable[[], None],
    ) -> None:
        """Start a run: group numbers restart at 0 and nothing is pending."""
        self.edge = RoutingEdge.for_merge(self.merge)
        self.parts = {op_index: {} for op_index in self.links}
        self.gathering = {
            op_index: {}
            for op_index, link in self.links.items()
            if link.next is not None
        }
        self.close_k = None
        # U's side (its pump, or the feeder) and each branch's last op send
        # a stop.
        producers = (self.split.name, *(self.producer(b) for b in self.heads))
        self._aggregator = BranchAggregator(
            self.merge.name,
            self.split.router.branches,
            producers,
            deterministic=deterministic,
            forward=forward,
            forward_stop=forward_stop,
            max_open_groups=self.window(),
            holding=self.holding,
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

    def _branch_step(
        self,
        merge: Merge,
        chains: dict[str, list[S]],
        holding: tuple[str, ...],
    ) -> _BranchPoint[S]:
        return _BranchPoint(merge, chains, holding)

    def _wire_steps(self) -> None:
        """Connect each step of the stage to the next.

        A plain op feeds the next op's queue, or the stage output when it is
        last. U feeds its branch point's routing edge, a branch op feeds the
        next op of its branch or, when it is the last, the aggregator, and
        the aggregator feeds J's queue or the stage output. The feeder feeds
        the first step.
        """
        self._points: list[_BranchPoint[S]] = []
        # U's op index to the branch point it routes into.
        self._routes_into: dict[int, _BranchPoint[S]] = {}
        # A branch op's index to where its output goes.
        self._branch_of: dict[int, _BranchLink[S]] = {}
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
                for chain in point.chains.values():
                    for state in chain:
                        state.in_branch = True
                self._branch_of.update(point.links)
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
        """Hook invoked right after the context is created but before pumps start.

        It must not replace an op's ``input_queue``: a merge has already taken
        J's queue by the time this runs.
        """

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
                self._route(point, result.payload, context)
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
    ) -> None:
        """Cut one result of U into groups and send each group on its way.

        The aggregator gets each header before any part of its group, and the
        passthrough parts; each slice goes on the queue of its branch's first
        op. Before each group opens, this waits while the branch point's
        window is full, and gives up the rest once the run stops.
        """
        aggregator = point.aggregator
        for group in point.edge.route(cast(Sequence[SampleRecord], items)):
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
                queue_ = cast(_QueueLike[Any], point.heads[branch].input_queue)
                self._put_into_queue(queue_, piece, context)

    def _take_slice(
        self, state: S, piece: Slice, context: ConcurrentRunContext
    ) -> list[tuple[list[RunnerStreamIn], int]]:
        """Cut a slice into batches and note which piece of its group each is.

        The slice is flushed, so a group never waits for a later one, and the
        batches get the next seqs. A slice that gives no batch, such as a
        source-exhaustion notice the op already heard, is one empty piece. A
        holding op is not flushed (:meth:`_held_batches`), and an op after
        it runs each run of one trigger and lane on its own
        (:meth:`_triggered_batches`).
        """
        link = self._branch_of[state.op_index]
        inputs: list[tuple[Input, ...]] | None = None
        if link.holds:
            ready, triggers = self._held_batches(state, link, piece)
        elif link.triggered:
            ready, triggers, inputs = self._triggered_batches(state, link, piece)
        else:
            ready = state.enqueue_slice(piece.records)
            triggers = [None] * len(ready)
        if link.next is not None:
            # Only the ops up to the holding op read the header's entries.
            entries = () if link.holds or link.triggered else piece.entries
            link.point.expect(state.op_index, piece.k, max(1, len(ready)), entries)
        return self._number_pieces(
            link, state, piece.k, ready, triggers, context, inputs
        )

    @staticmethod
    def _held_batches(
        state: S, link: _BranchLink[S], piece: Slice
    ) -> tuple[list[tuple[list[RunnerStreamIn], int]], list[int | None]]:
        """Push a holding op's slice one record at a time, without a flush.

        Whatever a push releases is tagged with its trigger: the header entry
        the pushed record came from. A sentinel group's slice goes in whole,
        so the flush or the source-exhaustion hook releases what the op holds
        for the sentinel's lane, and that goes out before the sentinel.

        Returns:
            The batches the slice released, and each one's trigger.
        """
        records = piece.records
        if not piece.entries:
            ready = state.enqueue(records)
            return ready, [None] * len(ready)
        ready = []
        triggers: list[int | None] = []
        where = link.where(state)
        slots = entry_slots(records, piece.entries, link.branch, where)
        for record, slot in zip(records, slots, strict=True):
            released = state.enqueue([record])
            ready.extend(released)
            triggers.extend([slot] * len(released))
        return ready, triggers

    @staticmethod
    def _triggered_batches(
        state: S, link: _BranchLink[S], piece: Slice
    ) -> tuple[
        list[tuple[list[RunnerStreamIn], int]],
        list[int | None],
        list[tuple[Input, ...]],
    ]:
        """Cut a slice to an op after the holding op, one run at a time.

        Each run of records that share a trigger and a lane
        (:func:`trigger_runs`) is flushed as a slice of its own, so every
        batch holds records of one trigger, and its output goes out at that
        trigger, in input order whatever the op's batch size.

        Returns:
            The batches, each one's trigger, and each one's data records,
            which its output is checked against.
        """
        triggers = piece.triggers
        if triggers is None:
            raise RuntimeError(
                f"{link.where(state)} comes after its branch's holding op, but "
                f"group {piece.k}'s slice carries no triggers"
            )
        ready: list[tuple[list[RunnerStreamIn], int]] = []
        tags: list[int | None] = []
        inputs: list[tuple[Input, ...]] = []
        for trigger, run in trigger_runs(piece.records, triggers):
            batches = state.enqueue_slice(run)
            ready.extend(batches)
            tags.extend([trigger] * len(batches))
            inputs.extend(batch_inputs(batch, link.branch) for batch, _ in batches)
        return ready, tags, inputs

    def _take_close(
        self,
        state: S,
        link: _BranchLink[S],
        ready: list[tuple[list[RunnerStreamIn], int]],
        context: ConcurrentRunContext,
    ) -> list[tuple[list[RunnerStreamIn], int]]:
        """Number a holding op's last flush as pieces of the close group.

        When another op follows it, the pieces go on to that op as the close
        group's slice, which reaches its queue before this op's stop does.

        Raises:
            RuntimeError: If U's side opened no close group while the run
                goes on.
        """
        k = link.point.close_k
        if k is None:
            if context.stop_event.is_set():
                return ready  # Ending early: no group takes these.
            raise RuntimeError(
                f"{link.where(state)} stopped before its branch point opened "
                "its close group"
            )
        if link.next is not None:
            link.point.expect(state.op_index, k, max(1, len(ready)))
        return self._number_pieces(link, state, k, ready, [None] * len(ready), context)

    def _number_pieces(
        self,
        link: _BranchLink[S],
        state: S,
        k: int,
        ready: list[tuple[list[RunnerStreamIn], int]],
        triggers: list[int | None],
        context: ConcurrentRunContext,
        inputs: list[tuple[Input, ...]] | None = None,
    ) -> list[tuple[list[RunnerStreamIn], int]]:
        """Note group ``k``'s piece, trigger and guard inputs of each batch, by seq.

        No batch makes one empty piece, sent on at once.
        """
        if not ready:
            self._pass_on(link, state, k, 0, 1, [], context)
            return ready
        parts = link.point.parts[state.op_index]
        for index, trigger in enumerate(triggers):
            checked = None if inputs is None else inputs[index]
            parts[state.next_seq + index] = _Piece(
                k, index, len(ready), trigger, checked
            )
        return ready

    def _deposit(
        self, state: S, result: RunnerResult, context: ConcurrentRunContext
    ) -> None:
        """Send a branch op's result on as one piece of its group.

        An op after the holding op must have returned records that descend
        from the batch's inputs (:func:`check_descent`).

        Raises:
            RuntimeError: If the result came from no slice, or an op after
                the holding op merged inputs.
        """
        link = self._branch_of[state.op_index]
        found = link.point.parts[state.op_index].pop(result.seq, None)
        if found is None:
            if context.stop_event.is_set():
                return  # Shutting down: the group will not complete anyway.
            raise RuntimeError(
                f"{link.where(state)} returned batch {result.seq}, which came "
                "from no slice"
            )
        records = cast(list[SampleRecord], result.payload)
        if found.inputs is not None:
            check_descent(records, found.inputs, link.branch, link.where(state))
        self._pass_on(
            link,
            state,
            found.k,
            found.index,
            found.count,
            records,
            context,
            found.trigger,
        )

    def _pass_on(
        self,
        link: _BranchLink[S],
        state: S,
        k: int,
        index: int,
        count: int,
        records: list[SampleRecord],
        context: ConcurrentRunContext,
        trigger: int | None = None,
    ) -> None:
        """Send on piece ``index`` of ``count`` of an op's output for group ``k``.

        The branch's last op gives it to the aggregator as a part, with its
        trigger in a holding branch. Any other op keeps it until the group's
        other pieces are back, then puts them on the next op's queue as one
        slice of group ``k``, which carries each record's trigger after the
        holding op.
        """
        if link.next is None:
            part = Part(k, link.branch, index, count, records, trigger)
            link.point.aggregator.put(part)
            return
        queue_ = cast(_QueueLike[Any], link.next.input_queue)
        gathered = link.point.gather(state.op_index, k, index, records, trigger)
        for piece in gathered:
            self._put_into_queue(queue_, piece, context)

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
        # Taken now, so a pump that outlives its run empties its own run's
        # tables, never those a later run's reset built.
        link = self._branch_of.get(state.op_index)
        tables = [] if link is None else link.point.tables(state.op_index)

        state.reset_buffers()
        state.pump_timer.start_window()
        upstream_closed = False
        self._on_pump_started(state)

        try:
            # The accumulator this run uses is new: check it before any data.
            state.check_holding_mode()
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
                    if link is not None and link.holds:
                        ready = self._take_close(state, link, ready, context)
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
            # This pump deposits nothing more, so the pieces it holds of
            # groups that will never complete can go.
            for table in tables:
                table.clear()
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
            link = self._branch_of[state.op_index]
            if link.next is not None:
                self._put_into_queue(link.next.input_queue, context.stop_token, context)
            else:
                producer = link.point.producer(link.branch)
                self._stop_producer(link.point, producer, context)
        else:
            self._signal_downstream_stop(next_queue, context)

    def _stop_route(
        self, point: _BranchPoint[S], context: ConcurrentRunContext
    ) -> None:
        """Stop each branch after its last slice, then U's side of the merge.

        Each op of a branch passes the stop to the next once its work is
        done, and the last one stops its side of the merge. When a branch
        holds records, the close group opens first, so each holding op can
        deposit its last flush there. An op after the holding op takes that
        flush as the close group's slice before the stop, which the holding
        op sends only once every piece of its flush has gone on, and passes
        it on the same way.
        """
        if point.holding and not context.stop_event.is_set():
            aggregator = point.aggregator
            if aggregator.wait_for_room(context.stop_event.is_set):
                header = point.edge.close(point.holding)
                point.close_k = header.k
                aggregator.register(header)
            else:
                aggregator.abort()
        for state in point.heads.values():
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

        Each upstream microbatch is one result of U, so the edge cuts it into
        groups as it would on U's pump.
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
            # An op keeps one input queue for every run, and a merge set up
            # above already holds J's: start_run empties a queue, never
            # replaces it.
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
