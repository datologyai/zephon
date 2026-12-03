# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Queue-drain layer of the concurrent stage runner hierarchy.

``QueueDrainStageRunner`` and ``QueueDrainOperatorState`` sit between the
queue-agnostic :class:`ConcurrentStageRunner` base and the concrete thread,
process, and Ray runners. They add the bounded-queue worker→pump handoff
machinery — ``result_queue`` on the operator state, ``pending_puts`` to
close the handoff-observation window, and queue-pop implementations of the
two source-specific hooks declared abstract on the base.
"""

from __future__ import annotations

import queue
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Sequence, TypeVar

from zephon._internal.runners.concurrent import (
    ConcurrentOperatorState,
    ConcurrentRunContext,
    ConcurrentStageRunner,
    StopToken,
    _InflightCounter,
    _QueueLike,
)
from zephon._internal.stream import RunnerStreamIn

TResult = TypeVar("TResult")
SQueueDrain = TypeVar("SQueueDrain", bound="QueueDrainOperatorState[Any]")


@dataclass
class QueueDrainOperatorState(ConcurrentOperatorState, Generic[TResult]):
    """Operator state for runners with a worker→pump result queue handoff.

    Adds the ``result_queue`` that workers push results into and
    ``pending_puts`` to close the handoff-observation window used by
    :attr:`all_completions_observed`.
    """

    pending_puts: _InflightCounter = field(init=False)
    result_queue: _QueueLike[TResult] = field(init=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.pending_puts = _InflightCounter()

    @property
    def all_completions_observed(self) -> bool:
        return self.pending_puts.is_zero()


class QueueDrainStageRunner(
    ConcurrentStageRunner[SQueueDrain], Generic[SQueueDrain, TResult]
):
    """:class:`ConcurrentStageRunner` variant using a ``result_queue`` handoff.

    Thread and process runners follow this pattern: workers run outside the
    pump thread and return completions by pushing a :class:`RunnerResult`
    onto the operator's ``result_queue``. The pump reads from that queue.

    Implements the source-specific hooks declared abstract on
    :class:`ConcurrentStageRunner`:

    * :meth:`_drain_results` pops every ready result non-blockingly.
    * :meth:`_await_one_result` blocks up to ``timeout`` for a single result.

    ``FileNotFoundError`` (raised when a multiprocessing queue's writer dies
    mid-handoff, e.g. torch shared-memory fds during abrupt worker
    termination) is allowed to propagate out of these hooks; the outer
    ``_operator_loop`` ``BaseException`` handler records the error and
    exits the pump. ``_drain_results`` catches it explicitly only to stop
    draining before the termination check re-runs.
    """

    # Whether _drain_results takes its first result_queue read outside the
    # idle_drain timer. Only worth it where reads are in-memory and cheap
    # (threads); an IPC read receives and unpickles, which idle_drain must
    # keep counting.
    _UNTIMED_FIRST_POLL: ClassVar[bool] = False

    if TYPE_CHECKING:

        def _handle_result(
            self,
            state: SQueueDrain,
            result: TResult,
            next_queue: _QueueLike[Sequence[RunnerStreamIn] | StopToken] | None,
            context: ConcurrentRunContext,
        ) -> None: ...

    def _get_result(self, state: SQueueDrain, timeout: float | None = None) -> TResult:
        """Read a result; subclasses can account for queue replacement here."""
        if timeout is None:
            return self._queue_get_nowait(state.result_queue)
        return self._queue_get(state.result_queue, timeout=timeout)

    def _drain_results(
        self,
        state: SQueueDrain,
        next_queue: _QueueLike[Sequence[RunnerStreamIn] | StopToken] | None,
        context: ConcurrentRunContext,
    ) -> None:
        item: TResult | None = None
        if self._UNTIMED_FIRST_POLL:
            # The pump calls this about once per input item and the queue is
            # usually empty, so poll before starting the idle_drain timer:
            # timing an empty in-memory poll cost more than the poll itself.
            try:
                item = self._get_result(state)
            except queue.Empty:
                return
            except FileNotFoundError as exc:
                self._record_error(context, exc)
                return
        with state.pump_timer.measure_excluding("idle_drain", "result_handle"):
            while True:
                if item is None:
                    try:
                        item = self._get_result(state)
                    except queue.Empty:
                        break
                    except FileNotFoundError as exc:
                        self._record_error(context, exc)
                        return
                state.pump_timer.note("batches_completed")
                with state.pump_timer.measure("result_handle"):
                    self._handle_result(state, item, next_queue, context)
                item = None

    def _await_one_result(
        self,
        state: SQueueDrain,
        next_queue: _QueueLike[Sequence[RunnerStreamIn] | StopToken] | None,
        context: ConcurrentRunContext,
        timeout: float,
    ) -> None:
        try:
            with state.pump_timer.measure("result_wait"):
                item = self._get_result(state, timeout=timeout)
        except queue.Empty:
            return
        # FileNotFoundError propagates — outer _operator_loop BaseException
        # handler records the error and returns from the pump, matching the
        # pre-refactor direct-return behavior.
        state.pump_timer.note("batches_completed")
        with state.pump_timer.measure("result_handle"):
            self._handle_result(state, item, next_queue, context)
