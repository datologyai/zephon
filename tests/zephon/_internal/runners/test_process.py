import multiprocessing
import multiprocessing.context
import multiprocessing.spawn
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from multiprocessing.connection import wait
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from typing import Any, Literal

import cloudpickle
import pytest

from tests.helpers.holding import Hold
from tests.zephon._internal.runners._branch_helpers import (
    _AB_NAMES,
    _AFTER_OPS,
    _CHAINED_KINDS,
    _CHAINED_SHAPE,
    _CLOSE_LANES,
    _HOLDING_OPS,
    _MODE_MISMATCHES,
    _VIA,
    _WINDOW_NAMES,
    _ab_inputs,
    _ab_stage,
    _assert_window_names,
    _branch_rec,
    _branch_recs,
    _branched_stage,
    _chained_paths,
    _chained_stage,
    _close_lanes_inputs,
    _close_lanes_reference,
    _close_lanes_stage,
    _closed,
    _closers,
    _failing_midway_stage,
    _failing_stage,
    _held_chain_inputs,
    _held_chain_stage,
    _held_record_list,
    _held_reference_stage,
    _mark,
    _merged_stage,
    _mode_stage,
    _names,
    _Nothing,
    _paths,
    _records,
    _remember_contexts,
    _shape,
    _split_stages,
    _Stray,
    _Twice,
    _unreleased,
    _window_inputs,
    _window_stages,
)

# ``ZEPHON_WATCHDOG_POLL_S`` is tightened in
# ``tests/zephon/runners/conftest.py`` so it's applied before any
# test module triggers ``import zephon._internal.runners.process``.
from tests.zephon._internal.runners._helpers import (
    _ctx_services,
    _extract_values,
    _fails_once_stage,
    _make_stage,
    _mk_record,
    _mk_records,
    _probe_stage,
    _resource_stage,
    _ResourceOp,
)
from zephon._internal.engine import Engine
from zephon._internal.graph import Node, Stage
from zephon._internal.ops.delay import DelayById
from zephon._internal.ops.map_transform import MapTransform
from zephon._internal.runners import process as process_mod
from zephon._internal.runners.branching import BRANCH_TAG
from zephon._internal.runners.concurrent import (
    ConcurrentRunContext,
    RunnerResult,
    WorkerCrashed,
    _BranchPoint,
)
from zephon._internal.runners.process import ProcessStageRunner, _WorkerCommand
from zephon._internal.stream import LazyPayload
from zephon._internal.utils import cleanup, shm_coalesce
from zephon.observability.config import ExecutionTrackingMode
from zephon.observability.stats import NodeMetricsDelta
from zephon.ops.accumulators import (
    Accumulator,
    CountingAccumulator,
    PassthroughAccumulator,
    ReadyBatch,
)
from zephon.ops.base import BaseOp, OpContext
from zephon.ops.traits import OpTraits
from zephon.types import SampleRecord, StreamItem


def _collect(runner: ProcessStageRunner, data: list[int]) -> list[int]:
    records = _mk_records(data)
    out_records = list(runner.run(iter(records)))
    return _extract_values(out_records)


torch = pytest.importorskip("torch")


def test_worker_command_serializes_without_preparing_payloads(monkeypatch) -> None:
    def unexpected_preparation(*args, **kwargs):
        raise AssertionError("worker commands must not prepare payloads")

    monkeypatch.setattr(shm_coalesce, "prepare_microbatch", unexpected_preparation)
    records = _mk_records([1, 2])
    records[1].meta = records[0].meta
    command = _WorkerCommand("batch", 7, records, 11, 2, 13, 17, True)
    for protocol in (4, 5):
        restored = pickle.loads(ForkingPickler.dumps(command, protocol))
        assert restored == command
        assert restored.batch[0].meta is restored.batch[1].meta
        assert restored.batch is not records
    assert records[0].payload == {"value": 1}


def test_process_runner_emits_in_input_order_when_deterministic() -> None:
    op = DelayById(max_delay_ms=1.5)
    node = Node(name="delay", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")

    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=4,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    data = list(range(30))
    assert _collect(runner, data) == data


# One op runs on the direct-IPC feeder; a chain runs on pump threads.
_RERUN_OPS = pytest.mark.parametrize("num_ops", [1, 2], ids=["one_op", "chain"])


@pytest.mark.timeout(120)
@_RERUN_OPS
def test_process_runner_runs_again_after_a_run(num_ops: int) -> None:
    # The end of a run shuts its workers and their IPC queues down; the next
    # run on the same runner needs new ones.
    runner = ProcessStageRunner(
        _make_stage(num_ops=num_ops),
        ctx_services=_ctx_services(),
        max_workers=4,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    data = list(range(30))
    try:
        assert _collect(runner, data) == data
        assert _collect(runner, data) == data
    finally:
        runner.close()


@pytest.mark.timeout(120)
@_RERUN_OPS
def test_process_runner_runs_afresh_after_a_failed_run(
    tmp_path: Path, num_ops: int
) -> None:
    # The failed run leaves seqs it never released and input it never read;
    # the next run must not wait for those seqs or read that input.
    runner = ProcessStageRunner(
        _fails_once_stage(tmp_path / "failed", num_ops=num_ops),
        ctx_services=_ctx_services(),
        max_workers=4,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    data = list(range(40))
    try:
        with pytest.raises(WorkerCrashed, match="op failed once"):
            _collect(runner, data)

        assert _collect(runner, data) == data
    finally:
        runner.close()


def test_process_op_state_forgets_the_last_run_when_a_run_starts() -> None:
    # The rerun tests above run end to end; this checks the state a run starts from.
    runner = ProcessStageRunner(
        _probe_stage("probe"),
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    try:
        (state,) = runner.ops
        left = RunnerResult(
            seq=3,
            payload=_mk_records([3]),
            wait_ns=0,
            consumed_elements=1,
            consumed_bytes=0,
            queue_depth_snapshot=-1,
            proc_ns=0,
        )
        state.next_seq, state.emit_seq = 4, 2
        state.pending_results[3] = left
        state._local_results.append(left)
        state.input_queue.put(_mk_records([4]))

        state.start_run()

        assert (state.next_seq, state.emit_seq) == (0, 0)
        assert not state.pending_results
        assert not state._local_results
        assert state.input_queue.empty()
    finally:
        runner.close()


def test_process_run_one_returns_through_single_op_stage() -> None:
    op = DelayById(max_delay_ms=0.0)
    node = Node(name="delay", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")

    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=2,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    record = _mk_record(7)
    out = runner.run_one(record)
    assert isinstance(out, SampleRecord)
    assert out == record


def test_process_prefetch_iterator_close_is_clean() -> None:
    op = DelayById(max_delay_ms=0.0)
    node = Node(name="delay", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")
    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=2,
        deterministic=True,
        prefetch_capacity=4,
        stage_output_mode="stream_items",
    )

    iterator = runner.run(iter(_mk_records(range(20))))
    got: list[SampleRecord] = []
    for _ in range(3):
        got.append(next(iterator))
    assert _extract_values(got) == [0, 1, 2]
    if hasattr(iterator, "close"):
        iterator.close()  # type: ignore[call-arg]


def test_process_passthrough_stage_forwards_stream() -> None:
    stage = Stage(name="empty", nodes=[], placement="auto", break_reason="test")
    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=2,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    data = _mk_records(range(6))
    out = list(runner.run(iter(data)))
    assert out == data


@dataclass
class _IdentityOp(BaseOp):
    name: str = "identity"

    def __post_init__(self) -> None:
        super().__init__()

    def traits(self) -> OpTraits:
        return OpTraits(
            indexable=True,
            preserves_cursor_order=True,
            parallelism=1,
            batch_shape_sensitive=False,
        )

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[Any]:
        return PassthroughAccumulator[Any]()

    def process_one(self, elem: Any) -> list[Any]:
        return [elem]

    def process_many(self, elems: list[Any]) -> list[Any]:
        return list(elems)


@pytest.mark.parametrize("reads_payload", [False, True], ids=["metadata-only", "reads"])
def test_process_state_owns_retained_inputs_before_push(reads_payload: bool) -> None:
    received: list[Any] = []

    class RecordingAccumulator(PassthroughAccumulator[SampleRecord]):
        @property
        def reads_payload(self) -> bool:
            return reads_payload

        def push_many(
            self, elems: Sequence[SampleRecord]
        ) -> list[ReadyBatch[SampleRecord]]:
            received.extend(record.payload for record in elems)
            return super().push_many(elems)

    class RetainingOp(_IdentityOp):
        def traits(self) -> OpTraits:
            return OpTraits(preserves_cursor_order=True, retains_inputs=True)

        def accumulator(
            self, *, deterministic: bool, ctx: dict[str, Any]
        ) -> Accumulator[SampleRecord]:
            return RecordingAccumulator()

    state = process_mod._ProcessOperatorState(
        node=Node(name="retainer", op=RetainingOp()), deterministic=True, ctx_proto={}
    )
    source = torch.arange(8, dtype=torch.int32).share_memory_()
    record = _mk_record(0)
    slot = shm_coalesce._TensorSlot("torch.int32", offset=2, shape=(2, 2))
    record.payload = slot.bind({"torch.int32": source})

    state.enqueue([record])

    (payload,) = received
    if reads_payload:
        assert isinstance(payload, torch.Tensor)
        tensor = payload
    else:
        assert isinstance(payload, shm_coalesce._ShmLeafPayload)
        assert isinstance(payload._descriptor, shm_coalesce._InlineTensorData)
        assert payload._buffers == {}
        tensor = payload.resolve_payload()
    assert not tensor.is_shared()
    torch.testing.assert_close(tensor, source[2:6].reshape(2, 2))


class _ValueMappingOp(BaseOp):
    def traits(self) -> OpTraits:
        return OpTraits(
            indexable=True,
            preserves_cursor_order=True,
            parallelism=1,
            batch_shape_sensitive=False,
        )

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[Any]:
        return PassthroughAccumulator[Any]()

    def _rewrite(self, elem: SampleRecord) -> SampleRecord:
        payload = dict(elem.payload)
        payload["value"] = self._map(int(payload["value"]))
        return SampleRecord(meta=elem.meta, payload=payload)

    def _map(self, value: int) -> int:
        raise NotImplementedError

    def process_one(self, elem: SampleRecord) -> list[SampleRecord]:
        return [self._rewrite(elem)]

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        return [self._rewrite(elem) for elem in elems]


@dataclass
class _AddValueOp(_ValueMappingOp):
    delta: int = 0

    def __post_init__(self) -> None:
        super().__init__()

    def _map(self, value: int) -> int:
        return value + self.delta


@dataclass
class _MultiplyValueOp(_ValueMappingOp):
    factor: int = 1

    def __post_init__(self) -> None:
        super().__init__()

    def _map(self, value: int) -> int:
        return value * self.factor


@dataclass
class _ServiceOp(BaseOp):
    def __post_init__(self) -> None:
        super().__init__()
        self._hook: Any = None

    def traits(self) -> OpTraits:
        return OpTraits(
            indexable=True,
            preserves_cursor_order=True,
            parallelism=1,
            batch_shape_sensitive=False,
        )

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[Any]:
        return PassthroughAccumulator[Any]()

    def setup(self, ctx: OpContext) -> None:
        super().setup(ctx)
        self._hook = ctx.get("custom_service")

    def process_one(self, elem: Any) -> list[Any]:
        if callable(self._hook):
            self._hook(elem.payload["value"])
        return [elem]

    def process_many(self, elems: list[Any]) -> list[Any]:
        return [out for e in elems for out in self.process_one(e)]


def test_process_runner_proxies_context_services() -> None:
    calls: list[tuple[str, int]] = []

    def _hook(value: int) -> None:
        calls.append((multiprocessing.current_process().name, value))

    op = _ServiceOp()
    node = Node(name="svc", op=op)
    stage = Stage(name="svc_stage", nodes=[node], placement="auto", break_reason="test")

    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services({"custom_service": _hook}),
        max_workers=2,
        deterministic=True,
        stage_output_mode="stream_items",
    )

    data = list(range(5))
    out = _collect(runner, data)
    assert out == data
    assert calls
    assert all(name == "MainProcess" for name, _ in calls)
    assert sorted(val for _, val in calls) == data


def test_process_runner_emits_metrics_deltas_when_callback_provided() -> None:
    op = _IdentityOp()
    node = Node(name="identity", op=op)
    stage = Stage(name="stage0", nodes=[node], placement="auto", break_reason="test")

    captured: list[NodeMetricsDelta] = []

    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services({"record_node_metrics": captured.append}),
        max_workers=2,
        deterministic=True,
        stage_index=3,
        tracking_mode=ExecutionTrackingMode.NODES,
        stage_output_mode="stream_items",
    )

    data = _mk_records(range(6))
    out = list(runner.run(iter(data)))
    assert out == data

    assert captured
    produced = sum(delta.produced_elements for delta in captured)
    consumed = sum(delta.consumed_elements for delta in captured)
    assert produced == len(data)
    assert consumed == len(data)
    assert all(delta.stage_index == 3 for delta in captured)
    assert all(delta.stage_name == "stage0" for delta in captured)


def test_process_runner_emits_microbatches_and_accepts_batch_input() -> None:
    op = _IdentityOp()
    node = Node(name="identity", op=op)
    stage = Stage(name="stage1", nodes=[node], placement="auto", break_reason="test")

    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=2,
        deterministic=True,
        stage_output_mode="microbatches",
    )

    singles = _mk_records(range(2))
    batch = _mk_records(range(2, 5))
    upstream = iter([singles[0], singles[1], batch])
    out = list(runner.run(upstream))

    assert len(out) == 3
    assert all(isinstance(elem, list) for elem in out)
    assert _extract_values(out[0]) == [0]
    assert _extract_values(out[1]) == [1]
    assert _extract_values(out[2]) == [2, 3, 4]


def test_process_runner_stream_mode_flattens_microbatch_input() -> None:
    op = _IdentityOp()
    node = Node(name="identity", op=op)
    stage = Stage(name="stage2", nodes=[node], placement="auto", break_reason="test")

    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=2,
        deterministic=True,
        stage_output_mode="stream_items",
    )

    microbatch = _mk_records(range(5))
    out = list(runner.run(iter([microbatch])))
    assert out == microbatch


def test_process_runner_direct_ipc_fast_path_transforms_stream() -> None:
    op = _AddValueOp(delta=5)
    node = Node(name="add", op=op)
    stage = Stage(name="direct", nodes=[node], placement="auto", break_reason="test")

    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=2,
        deterministic=True,
        stage_output_mode="stream_items",
    )

    assert getattr(runner, "_single_op_direct_ipc") is True

    data = list(range(12))
    out = _collect(runner, data)
    assert out == [value + 5 for value in data]


def test_process_runner_non_fast_path_handles_multiple_ops() -> None:
    add = Node(name="add", op=_AddValueOp(delta=1))
    multiply = Node(name="mul", op=_MultiplyValueOp(factor=3), inputs=[add])
    stage = Stage(
        name="chain",
        nodes=[add, multiply],
        placement="auto",
        break_reason="test",
    )

    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=3,
        deterministic=True,
        stage_output_mode="stream_items",
    )

    assert getattr(runner, "_single_op_direct_ipc") is False

    data = list(range(10))
    out = _collect(runner, data)
    assert out == [(value + 1) * 3 for value in data]


def test_process_runner_multi_op_draining_forwards_to_next_op() -> None:
    """Regression test for multi-op stage correctness under backpressure.

    There was a bug where _send_command's draining path passed next_queue=None,
    which would route results directly to stage output instead of the next operator.
    The bug is very unlikely to trigger (requires a tight race condition), but this
    test exercises multi-op stages with backpressure to catch it if it ever happens.
    """
    add1 = Node(name="add1", op=_AddValueOp(delta=1))
    add10 = Node(name="add10", op=_AddValueOp(delta=10), inputs=[add1])

    stage = Stage(
        name="chain2",
        nodes=[add1, add10],
        placement="auto",
        break_reason="test",
    )

    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=4,
        deterministic=True,
        queue_capacity=1,
        stage_output_mode="stream_items",
    )

    assert getattr(runner, "_single_op_direct_ipc") is False

    data = list(range(100))
    out = _collect(runner, data)

    # Expected: v + 1 + 10 = v + 11
    expected = [v + 11 for v in data]
    assert out == expected


@dataclass
class _CrashOp(BaseOp):
    def __post_init__(self) -> None:
        super().__init__()

    def traits(self) -> OpTraits:
        return OpTraits(
            indexable=True,
            preserves_cursor_order=True,
            parallelism=1,
            batch_shape_sensitive=False,
        )

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[Any]:
        return PassthroughAccumulator[Any]()

    def process_many(self, elems: list[Any]) -> list[Any]:
        raise ValueError("boom inside worker")


def test_process_runner_bubbles_worker_exceptions() -> None:
    op = _CrashOp()
    node = Node(name="crash", op=op)
    stage = Stage(name="stage3", nodes=[node], placement="auto", break_reason="test")
    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )

    with pytest.raises(RuntimeError) as excinfo:
        list(runner.run(iter(_mk_records(range(3)))))
    text = str(excinfo.value)
    assert "ValueError" in text
    assert "boom inside worker" in text
    assert "process_many" in text


@dataclass
class _LambdaOp(BaseOp):
    """Operator that uses a lambda function internally.

    This mimics what PackSequences does with its length_fn field.
    """

    transform: Any = None  # Will be set to a lambda in __post_init__

    def __post_init__(self) -> None:
        super().__init__()
        # Use a lambda to transform the value, just like PackSequences uses lambda for length_fn
        self.transform = lambda x: x * 2

    def traits(self) -> OpTraits:
        return OpTraits(
            indexable=True,
            preserves_cursor_order=True,
            parallelism=1,
            batch_shape_sensitive=False,
        )

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[SampleRecord]:
        return PassthroughAccumulator[SampleRecord]()

    def process_one(self, elem: SampleRecord) -> list[SampleRecord]:
        payload = dict(elem.payload)
        payload["value"] = self.transform(int(payload["value"]))
        return [SampleRecord(meta=elem.meta, payload=payload)]

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        return [out for e in elems for out in self.process_one(e)]


def test_process_runner_serializes_operator_with_lambda() -> None:
    """Test that operators containing lambda functions serialize correctly.

    This verifies that cloudpickle is working - standard pickle would fail
    with 'Can't pickle <lambda>' error.
    """
    op = _LambdaOp()
    node = Node(name="lambda_op", op=op)
    stage = Stage(
        name="lambda_stage", nodes=[node], placement="auto", break_reason="test"
    )

    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=2,
        deterministic=True,
        stage_output_mode="stream_items",
    )

    # If cloudpickle is working, this should succeed
    # If standard pickle is used, it would fail with PicklingError
    data = list(range(5))
    out = _collect(runner, data)
    assert out == [x * 2 for x in data]


@dataclass
class _ClosureOp(BaseOp):
    """Operator that uses a closure (lambda capturing outer variable)."""

    multiplier: int = 3

    def __post_init__(self) -> None:
        super().__init__()
        # Create a closure that captures self.multiplier
        self.transform = lambda x: x * self.multiplier

    def traits(self) -> OpTraits:
        return OpTraits(
            indexable=True,
            preserves_cursor_order=True,
            parallelism=1,
            batch_shape_sensitive=False,
        )

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[SampleRecord]:
        return PassthroughAccumulator[SampleRecord]()

    def process_one(self, elem: SampleRecord) -> list[SampleRecord]:
        payload = dict(elem.payload)
        payload["value"] = self.transform(int(payload["value"]))
        return [SampleRecord(meta=elem.meta, payload=payload)]

    def process_many(self, elems: list[SampleRecord]) -> list[SampleRecord]:
        return [out for e in elems for out in self.process_one(e)]


def test_process_runner_serializes_operator_with_closure() -> None:
    """Test that operators with closures (lambdas capturing outer variables) work.

    Closures are even trickier than plain lambdas for standard pickle.
    """
    op = _ClosureOp(multiplier=5)
    node = Node(name="closure_op", op=op)
    stage = Stage(
        name="closure_stage", nodes=[node], placement="auto", break_reason="test"
    )

    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=2,
        deterministic=True,
        stage_output_mode="stream_items",
    )

    data = list(range(4))
    out = _collect(runner, data)
    assert out == [x * 5 for x in data]


def test_process_runner_partial_iteration_shutdown_no_underflow() -> None:
    """Partial iteration followed by shutdown should not cause underflow.

    This creates conditions where shutdown races with result handling:
    1. Multiple workers are processing batches
    2. Shutdown is triggered while results are still in-flight
    3. Both pump threads and shutdown logic try to decrement

    The fix uses atomic try_decrement() and force_zero() to prevent TOCTOU races.
    """
    op = DelayById(max_delay_ms=50)
    node = Node(name="slow", op=op)
    stage = Stage(
        name="shutdown_race", nodes=[node], placement="auto", break_reason="test"
    )

    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=4,
        deterministic=False,
        queue_capacity=8,
        prefetch_capacity=4,
        stage_output_mode="stream_items",
    )

    records = _mk_records(range(50))
    iterator = runner.run(iter(records))

    # Consume partial results, leaving many in-flight
    for _ in range(5):
        try:
            next(iterator)
        except StopIteration:
            break

    # Shutdown - should NOT raise "Inflight counter underflowed"
    runner.close()


@pytest.mark.timeout(10)
def test_close_waits_for_worker_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Close waits for worker cleanup already running on another thread."""
    stage = Stage(name="s", nodes=[], placement="auto", break_reason="test")
    runner = ProcessStageRunner(stage, _ctx_services(), max_workers=1)
    cleanup_started = threading.Event()
    resume_cleanup = threading.Event()
    original_close = runner._close_ipc_queue

    def close_queue(q: Any, *, hard: bool = False) -> None:
        if q is runner._service_queue:
            cleanup_started.set()
            assert resume_cleanup.wait(5)
        original_close(q, hard=hard)

    monkeypatch.setattr(runner, "_close_ipc_queue", close_queue)
    with ThreadPoolExecutor(max_workers=2) as executor:
        shutdown = executor.submit(runner._shutdown_workers)
        try:
            assert cleanup_started.wait(5)
            closing = executor.submit(runner.close)
            with pytest.raises(FutureTimeoutError):
                closing.result(timeout=0.1)
        finally:
            resume_cleanup.set()
        shutdown.result(timeout=5)
        closing.result(timeout=5)


def test_process_runner_close_hard() -> None:
    """close(hard=True) should tear down quickly without hanging."""
    op = DelayById(max_delay_ms=0.0)
    node = Node(name="delay", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")

    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=2,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    data = list(range(20))
    assert _collect(runner, data) == data
    runner.close(hard=True)


def test_process_runner_close_hard_with_inflight() -> None:
    """Hard close during iteration should not hang or raise."""
    op = DelayById(max_delay_ms=50)
    node = Node(name="slow", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")

    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=2,
        deterministic=False,
        stage_output_mode="stream_items",
    )
    records = _mk_records(range(30))
    iterator = runner.run(iter(records))
    for _ in range(3):
        try:
            next(iterator)
        except StopIteration:
            break
    runner.close(hard=True)


# ---------------------------------------------------------------------------
# Sentinel bypass in process runner
# ---------------------------------------------------------------------------


def test_process_sentinel_bypass_accumulator_and_process_many() -> None:
    """Sentinels bypass worker processes and pass through unchanged.

    Uses DelayById (known to work with ProcessStageRunner).  A tombstone
    injected among regular records must emerge as a bare SampleRecord —
    it must not be sent to worker processes or modified in any way.
    """
    from zephon.types import SampleMeta

    op = DelayById(max_delay_ms=0.0)
    node = Node(name="delay", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")

    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )

    tomb_meta = SampleMeta(sample_id=(0, 0, 99), lane_id=0, chunk_id=0).with_tombstone(
        True
    )
    tomb = SampleRecord(meta=tomb_meta, payload={})

    # Feed: 3 regular records, then a tombstone, then 3 more regular records.
    inputs: list[SampleRecord] = [_mk_record(i) for i in range(3)]
    inputs.append(tomb)
    inputs.extend(_mk_record(i) for i in range(3, 6))

    out = list(runner.run(iter(inputs)))

    # The tombstone must appear as a bare SampleRecord.
    tombstones_out = [
        item for item in out if isinstance(item, SampleRecord) and item.meta.tombstone
    ]
    assert len(tombstones_out) == 1
    assert tombstones_out[0].meta.tombstone

    # All 6 regular records should pass through.
    regular_out = [
        item
        for item in out
        if isinstance(item, SampleRecord) and not item.meta.tombstone
    ]
    assert len(regular_out) == 6


# ---------------------------------------------------------------------------
# NamedQueue feeder error detection
# ---------------------------------------------------------------------------

from zephon._internal.runners.queue import NamedQueue, QueueFeederError
from zephon._internal.utils.shm import is_shm_error, shm_has_free_space
from zephon.options import IpcTransport


@pytest.mark.parametrize("transport", ["socketpair", "pipe"])
class TestFeederErrorDetection:
    """Tests for NamedQueue's feeder-error-to-sentinel mechanism.

    Parametrized over both transports: the sentinel path must survive the
    default socketpair as well as the stock pipe."""

    def _make_queue(self, maxsize: int, transport: IpcTransport) -> NamedQueue:
        ctx = multiprocessing.get_context("spawn")
        return NamedQueue("test", maxsize=maxsize, ctx=ctx, transport=transport)

    def test_sentinel_round_trip(self, transport: IpcTransport) -> None:
        """_on_queue_feeder_error should enqueue a sentinel that get() raises on."""
        q = self._make_queue(maxsize=10, transport=transport)
        try:
            # Start the feeder thread — it only starts on the first put().
            # In production, _on_queue_feeder_error is called BY the running
            # feeder thread; here we simulate it from the test thread.
            q.put("_start")
            assert q.get(timeout=5) == "_start"

            # Exercise the fallback hook directly. The serializer normally
            # retries SHM pressure or encodes the error in the original slot.
            try:
                raise TypeError("cannot pickle 'generator' object")
            except TypeError as e:
                q._on_queue_feeder_error(e, "dummy_obj")

            with pytest.raises(QueueFeederError, match="cannot pickle"):
                q.get(timeout=5)
        finally:
            q.close()

    def test_sentinel_contains_full_traceback(self, transport: IpcTransport) -> None:
        """The raised QueueFeederError should contain the full traceback."""
        q = self._make_queue(maxsize=10, transport=transport)
        try:
            q.put("_start")
            q.get(timeout=5)

            try:
                raise RuntimeError("shm_full_test")
            except RuntimeError as e:
                q._on_queue_feeder_error(e, "obj")

            with pytest.raises(QueueFeederError) as exc_info:
                q.get(timeout=5)

            msg = str(exc_info.value)
            assert "RuntimeError" in msg
            assert "shm_full_test" in msg
            assert "Traceback" in msg
        finally:
            q.close()

    def test_normal_items_pass_through(self, transport: IpcTransport) -> None:
        """get() should return normal items unchanged."""
        q = self._make_queue(maxsize=10, transport=transport)
        try:
            q.put("hello")
            q.put(42)
            assert q.get(timeout=5) == "hello"
            assert q.get(timeout=5) == 42
        finally:
            q.close()

    def test_sentinel_interleaved_with_normal_items(
        self, transport: IpcTransport
    ) -> None:
        """Normal items before and after a sentinel should be returned normally."""
        q = self._make_queue(maxsize=10, transport=transport)
        try:
            q.put("before")
            # Wait for the feeder thread to finish writing "before" to the
            # transport before invoking _on_queue_feeder_error from the test
            # thread; otherwise _frame_writer.clear() races with the active
            # frame write on socketpair (especially under free-threaded 3.14t).
            assert q._reader.poll(5.0)

            try:
                raise RuntimeError("test_interleave")
            except RuntimeError as e:
                q._on_queue_feeder_error(e, "obj")

            q.put("after")

            assert q.get(timeout=5) == "before"
            with pytest.raises(QueueFeederError, match="test_interleave"):
                q.get(timeout=5)
            assert q.get(timeout=5) == "after"
        finally:
            q.close()

    def test_feeder_error_fallback_stderr(
        self, capsys: pytest.CaptureFixture, transport: IpcTransport
    ) -> None:
        """When semaphore cannot be acquired, error should be printed to stderr."""
        # Create a queue with maxsize=1, fill it, so no semaphore slot is available.
        q = self._make_queue(maxsize=1, transport=transport)
        try:
            q.put("fill")  # fills the single slot
            # Wait for the feeder thread to finish writing "fill" to the
            # transport before invoking _on_queue_feeder_error from the test
            # thread; otherwise _frame_writer.clear() races with the active
            # frame write on socketpair (especially under free-threaded 3.14t).
            assert q._reader.poll(5.0)

            # Monkey-patch _FEEDER_SHORT_TIMEOUT and _FEEDER_LONG_TIMEOUT
            # to avoid waiting 125s in a test.
            import zephon._internal.runners.queue as queue_mod

            orig_short = queue_mod._FEEDER_SHORT_TIMEOUT
            orig_long = queue_mod._FEEDER_LONG_TIMEOUT
            queue_mod._FEEDER_SHORT_TIMEOUT = 0.01
            queue_mod._FEEDER_LONG_TIMEOUT = 0.01
            try:
                try:
                    raise RuntimeError("timeout_test")
                except RuntimeError as e:
                    q._on_queue_feeder_error(e, "obj")
            finally:
                queue_mod._FEEDER_SHORT_TIMEOUT = orig_short
                queue_mod._FEEDER_LONG_TIMEOUT = orig_long

            captured = capsys.readouterr()
            assert "CRITICAL" in captured.err
            assert "timeout_test" in captured.err
        finally:
            q.close()


# ---------------------------------------------------------------------------
# SHM backpressure retry
# ---------------------------------------------------------------------------

import errno
import queue
from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace
from unittest.mock import Mock, patch

import zephon._internal.utils.shm as _shm_mod
from zephon._internal.runners.process import _RemoteServiceProxy, _ServiceRequest


@pytest.fixture()
def _fast_shm_retry():
    """Speed up SHM retry constants so tests don't sleep for seconds."""
    orig = (
        _shm_mod._SHM_RETRY_BASE_BACKOFF,
        _shm_mod._SHM_RETRY_MAX_BACKOFF,
        _shm_mod._SHM_RETRY_MAX_JITTER,
    )
    _shm_mod._SHM_RETRY_BASE_BACKOFF = 0.001
    _shm_mod._SHM_RETRY_MAX_BACKOFF = 0.01
    _shm_mod._SHM_RETRY_MAX_JITTER = 0
    yield
    (
        _shm_mod._SHM_RETRY_BASE_BACKOFF,
        _shm_mod._SHM_RETRY_MAX_BACKOFF,
        _shm_mod._SHM_RETRY_MAX_JITTER,
    ) = orig


class TestShmBackpressureRetry:
    """SHM error classification, space checks and feeder diagnostics."""

    def _make_queue(self, maxsize: int = 0) -> NamedQueue:
        ctx = multiprocessing.get_context("spawn")
        return NamedQueue("test", maxsize=maxsize, ctx=ctx)

    # -- is_shm_error classification --

    def test_is_shm_error_enospc_oserror(self) -> None:
        assert is_shm_error(OSError(errno.ENOSPC, "No space left on device"))

    def test_is_shm_error_torch_runtime_error(self) -> None:
        err = RuntimeError(
            "unable to write to file </torch_xxx>: No space left on device (28)"
        )
        assert is_shm_error(err)

    def test_is_shm_error_chained_cause(self) -> None:
        inner = OSError(errno.ENOSPC, "No space left on device")
        outer = RuntimeError("pickle failed")
        outer.__cause__ = inner
        assert is_shm_error(outer)

    def test_is_shm_error_chained_context(self) -> None:
        inner = OSError(errno.ENOSPC, "No space left on device")
        outer = RuntimeError("pickle failed")
        outer.__context__ = inner
        assert is_shm_error(outer)

    def test_is_shm_error_non_shm_errors(self) -> None:
        assert not is_shm_error(TypeError("cannot pickle"))
        assert not is_shm_error(ValueError("bad value"))
        assert not is_shm_error(OSError(errno.EPERM, "permission denied"))
        assert not is_shm_error(RuntimeError("some other error"))

    # -- shm_has_free_space --

    def test_shm_has_free_space_returns_true_on_oserror(self) -> None:
        """On non-Linux (e.g. macOS) statvfs raises OSError — should not block."""
        with patch("zephon._internal.utils.shm.os.statvfs", side_effect=OSError):
            assert shm_has_free_space() is True

    def test_shm_has_free_space_cgroup_limit(self) -> None:
        """When cgroup limit < tmpfs total, cgroup limit is the effective total."""
        import os as _os

        # Simulate 1000GB tmpfs with 50GB free, but cgroup limit of 200GB
        fake_st = _os.statvfs_result(
            (4096, 4096, 262144000, 13107200, 13107200, 0, 0, 0, 0, 255)
            # f_bsize=4096, f_frsize=4096, f_blocks=262144000 (=1000GB),
            # f_bfree=13107200 (=50GB), f_bavail=13107200
        )
        cgroup_limit = 200 * 1024**3  # 200GB

        with (
            patch("zephon._internal.utils.shm.os.statvfs", return_value=fake_st),
            patch(
                "zephon._internal.utils.shm.read_cgroup_memory_limit",
                return_value=cgroup_limit,
            ),
        ):
            # used = 1000GB - 50GB = 950GB, effective_total = 200GB
            # free = max(0, 200GB - 950GB) = 0  → 0% free → should return False
            assert shm_has_free_space(threshold=0.05) is False

    # Real feeder retries are exercised in TestShmBackpressureE2E below.

    def test_non_shm_error_creates_sentinel(self) -> None:
        """Non-SHM errors should still create a sentinel (regression test)."""
        q = self._make_queue(maxsize=10)
        try:
            q.put("_start")
            assert q.get(timeout=5) == "_start"

            try:
                raise TypeError("cannot pickle 'generator' object")
            except TypeError as e:
                q._on_queue_feeder_error(e, "obj")

            with pytest.raises(QueueFeederError, match="cannot pickle"):
                q.get(timeout=5)
        finally:
            q.close()

    def test_shm_usage_in_sentinel_message(self) -> None:
        """Sentinel error message should include SHM usage stats."""
        q = self._make_queue(maxsize=10)
        try:
            q.put("_start")
            assert q.get(timeout=5) == "_start"

            try:
                raise TypeError("bad object")
            except TypeError as e:
                q._on_queue_feeder_error(e, "obj")

            with pytest.raises(QueueFeederError) as exc_info:
                q.get(timeout=5)
            assert "shm=" in str(exc_info.value)
            assert "likely /dev/shm exhaustion" not in str(exc_info.value)
        finally:
            q.close()


# ---------------------------------------------------------------------------
# SHM backpressure E2E (real _feed thread, simulated ENOSPC)
# ---------------------------------------------------------------------------


class _ShmPressureItem:
    """Test payload whose serialization raises ENOSPC for the first N attempts.

    The feeder retries the same object in place, so the counter survives
    across retries until ``_attempts > fail_count``.
    """

    def __init__(self, value: int, fail_count: int = 0):
        self.value = value
        self.fail_count = fail_count
        self._attempts = 0


def _shm_pressure_reduce(item: _ShmPressureItem) -> tuple:
    """ForkingPickler reducer — raises ENOSPC for the first *fail_count* attempts."""
    item._attempts += 1
    if item._attempts <= item.fail_count:
        raise OSError(errno.ENOSPC, "No space left on device")
    # Success — return a normal reduction tuple.
    return (_ShmPressureItem, (item.value, 0))


class TestShmBackpressureE2E:
    """E2E tests using the real Queue._feed thread with simulated SHM pressure.

    A custom ``ForkingPickler`` reducer is registered for ``_ShmPressureItem``
    so that serialization inside the ``_feed`` thread raises ``OSError(ENOSPC)``
    a configurable number of times before succeeding. This exercises the
    serializer's retry loop and backoff without actual ``/dev/shm`` pressure.
    """

    @pytest.fixture(autouse=True)
    def _setup_reducer(self, _fast_shm_retry):
        """Register custom reducer for SHM pressure simulation."""
        ForkingPickler.register(_ShmPressureItem, _shm_pressure_reduce)
        yield
        ForkingPickler._extra_reducers.pop(_ShmPressureItem, None)

    def _make_queue(self, maxsize: int = 0) -> NamedQueue:
        ctx = multiprocessing.get_context("spawn")
        return NamedQueue("test-shm-e2e", maxsize=maxsize, ctx=ctx)

    def test_wrapped_shm_error_retries_in_place(self) -> None:
        """Torch can report shared-memory pressure as a RuntimeError."""

        class TorchLikeResult:
            attempts = 0

            def __reduce__(self) -> tuple:
                self.attempts += 1
                if self.attempts == 1:
                    raise RuntimeError(
                        "unable to write to file </torch_xxx>: No space left on device (28)"
                    )
                return str, ("retried",)

        q = self._make_queue(maxsize=1)
        try:
            with patch(
                "zephon._internal.utils.shm.shm_has_free_space", return_value=True
            ):
                q.put(TorchLikeResult())
                assert q.get(timeout=5) == "retried"
        finally:
            q.close()

    def test_occasional_pressure_delivers_all_items(self) -> None:
        """Mix of normal and pressure items — all delivered, none lost."""
        q = self._make_queue(maxsize=20)
        try:
            items = [
                _ShmPressureItem(0),  # ok
                _ShmPressureItem(1, fail_count=1),  # fails 1×
                _ShmPressureItem(2),  # ok
                _ShmPressureItem(3, fail_count=2),  # fails 2×
                _ShmPressureItem(4),  # ok
                _ShmPressureItem(5, fail_count=1),  # fails 1×
                _ShmPressureItem(6),  # ok
                _ShmPressureItem(7),  # ok
                _ShmPressureItem(8, fail_count=3),  # fails 3×
                _ShmPressureItem(9),  # ok
            ]

            with patch(
                "zephon._internal.utils.shm.shm_has_free_space", return_value=True
            ):
                for item in items:
                    q.put(item)

                received = []
                for _ in range(len(items)):
                    result = q.get(timeout=10)
                    received.append(result.value)

            assert sorted(received) == list(range(10))
        finally:
            q.close()

    def test_pressure_items_preserve_order(self) -> None:
        """A pending retry stays ahead of the next buffered item."""
        q = self._make_queue(maxsize=20)
        try:
            items = [
                _ShmPressureItem(0),
                _ShmPressureItem(1, fail_count=1),
                _ShmPressureItem(2),
            ]

            with patch(
                "zephon._internal.utils.shm.shm_has_free_space", return_value=True
            ):
                for item in items:
                    q.put(item)

                received = []
                for _ in range(len(items)):
                    result = q.get(timeout=10)
                    received.append(result.value)

            assert received == [0, 1, 2]
        finally:
            q.close()

    def test_retry_fast_path_no_warning(self, capsys: pytest.CaptureFixture) -> None:
        """Momentary pressure that clears immediately produces no warning."""
        q = self._make_queue(maxsize=10)
        try:
            with patch(
                "zephon._internal.utils.shm.shm_has_free_space", return_value=True
            ):
                q.put(_ShmPressureItem(42, fail_count=1))
                result = q.get(timeout=10)
                assert result.value == 42

            captured = capsys.readouterr()
            assert "WARNING" not in captured.err
        finally:
            q.close()

    def test_repeated_failures_back_off_despite_free_space(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """The free-space threshold can pass even when this tensor won't fit."""
        q = NamedQueue(
            "large-tensor",
            maxsize=1,
            ctx=multiprocessing.get_context("spawn"),
            transport="pipe",
        )
        sleeps: list[float] = []
        try:
            with (
                patch.object(_shm_mod, "shm_has_free_space", return_value=True),
                patch.object(_shm_mod, "time", SimpleNamespace(sleep=sleeps.append)),
            ):
                q.put(_ShmPressureItem(42, fail_count=3))
                assert q.get(timeout=5).value == 42
                # The next item gets its own immediate retry.
                q.put(_ShmPressureItem(43, fail_count=1))
                assert q.get(timeout=5).value == 43
        finally:
            q.close()
            q.join_thread()

        base = _shm_mod._SHM_RETRY_BASE_BACKOFF
        assert sleeps == [base, 2 * base]
        log = capsys.readouterr().err
        assert log.count("SHM pressure") == 1
        assert "allocation failed again" in log
        assert log.count("SHM retry succeeded") == 1
        assert "succeeded after 2 waits" in log

    def test_retry_logs_warnings(self, capsys: pytest.CaptureFixture) -> None:
        """Retried items produce SHM pressure warnings when space is tight."""
        q = self._make_queue(maxsize=10)
        try:
            # First check finds no space (triggers backoff + warning),
            # second check finds space and retries serialization.
            with patch(
                "zephon._internal.utils.shm.shm_has_free_space",
                side_effect=[False, True],
            ):
                q.put(_ShmPressureItem(42, fail_count=1))
                result = q.get(timeout=10)
                assert result.value == 42

            captured = capsys.readouterr()
            assert "WARNING" in captured.err
            assert "SHM pressure" in captured.err
            assert "wait 1" in captured.err
            assert "succeeded after 1 wait." in captured.err
        finally:
            q.close()

    def test_retry_success_logged_after_space_wait(
        self, capsys: pytest.CaptureFixture
    ) -> None:
        """When shm_has_free_space returns False first, success is logged with count."""
        q = self._make_queue(maxsize=10)
        try:
            # Two backoff waits before the serializer can retry.
            with patch(
                "zephon._internal.utils.shm.shm_has_free_space",
                side_effect=[False, False, True],
            ):
                q.put(_ShmPressureItem(42, fail_count=1))
                result = q.get(timeout=10)
                assert result.value == 42

            captured = capsys.readouterr()
            assert "SHM pressure" in captured.err
            assert "succeeded after 2 waits" in captured.err
        finally:
            q.close()

    def test_retry_waits_for_free_space(self) -> None:
        """Retry blocks until shm_has_free_space returns True."""
        q = self._make_queue(maxsize=10)
        try:
            with patch(
                "zephon._internal.utils.shm.shm_has_free_space",
                side_effect=[False, False, False, True],
            ):
                q.put(_ShmPressureItem(7, fail_count=1))
                result = q.get(timeout=10)
                assert result.value == 7
        finally:
            q.close()

    def test_no_sentinel_for_transient_pressure(self) -> None:
        """SHM errors must retry — never produce FeederError sentinels."""
        q = self._make_queue(maxsize=10)
        try:
            with patch(
                "zephon._internal.utils.shm.shm_has_free_space", return_value=True
            ):
                q.put(_ShmPressureItem(1, fail_count=2))
                q.put(_ShmPressureItem(2))

                r1 = q.get(timeout=10)
                r2 = q.get(timeout=10)

            # Both are real items, not FeederError sentinels.
            assert isinstance(r1, _ShmPressureItem)
            assert isinstance(r2, _ShmPressureItem)
            assert {r1.value, r2.value} == {1, 2}
        finally:
            q.close()


# ---------------------------------------------------------------------------
# Resilient workers (watchdog-driven respawn on SIGSEGV)
# ---------------------------------------------------------------------------


class _CrashOnValue(BaseOp):
    """Worker-side op that segfaults when it sees any of *crash_values*.

    Uses a filesystem marker to communicate "I have already crashed" between
    a dying worker and its replacement, so ``mode="first_only"`` really
    means "crash exactly once per marker directory".
    """

    def __init__(
        self,
        crash_values: list[int],
        *,
        marker_dir: str,
        mode: str = "first_only",
    ) -> None:
        super().__init__()
        self._crash_values = list(crash_values)
        self._marker_dir = marker_dir
        self._mode = mode

    def traits(self) -> OpTraits:
        return OpTraits(indexable=True, preserves_cursor_order=True, parallelism=1)

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[StreamItem]:
        return CountingAccumulator[StreamItem](max_batch=1, max_latency_ms=None)

    def process_one(self, elem: StreamItem) -> list[StreamItem]:
        return self.process_many([elem])

    def process_many(self, elems: list[StreamItem]) -> list[StreamItem]:
        out: list[StreamItem] = []
        for item in elems:
            val: int | None = None
            if isinstance(item, SampleRecord):
                v = (
                    item.payload.get("value")
                    if isinstance(item.payload, dict)
                    else None
                )
                val = int(v) if isinstance(v, int) else None
            if val is not None and val in self._crash_values:
                if self._mode == "always":
                    _segfault_self()
                marker = Path(self._marker_dir) / f"crashed_{val}"
                if not marker.exists():
                    marker.touch()
                    _segfault_self()
            out.append(item)
        return out


class _CrashNTimes(BaseOp):
    """Crash the first N times the op sees *crash_value*; succeed thereafter.

    Uses filesystem markers (one per attempt) to count crashes across
    respawned workers — the worker dies so an in-process counter cannot
    survive.  Each crash writes ``attempt_<k>`` and the next worker
    reads how many markers exist to decide whether to crash again.
    """

    def __init__(self, crash_value: int, *, fail_count: int, marker_dir: str) -> None:
        super().__init__()
        self._crash_value = crash_value
        self._fail_count = fail_count
        self._marker_dir = marker_dir

    def traits(self) -> OpTraits:
        return OpTraits(indexable=True, preserves_cursor_order=True, parallelism=1)

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[StreamItem]:
        return CountingAccumulator[StreamItem](max_batch=1, max_latency_ms=None)

    def process_one(self, elem: StreamItem) -> list[StreamItem]:
        return self.process_many([elem])

    def process_many(self, elems: list[StreamItem]) -> list[StreamItem]:
        out: list[StreamItem] = []
        for item in elems:
            val: int | None = None
            if isinstance(item, SampleRecord):
                v = (
                    item.payload.get("value")
                    if isinstance(item.payload, dict)
                    else None
                )
                val = int(v) if isinstance(v, int) else None
            if val is not None and val == self._crash_value:
                existing = len(list(Path(self._marker_dir).glob("crash_*")))
                if existing < self._fail_count:
                    (Path(self._marker_dir) / f"crash_{existing}").touch()
                    _segfault_self()
            out.append(item)
        return out


class _CrashFirstCommands(BaseOp):
    """Segfault on any item until *fail_count* crashes have happened.

    Each worker therefore dies on the first command it takes until the
    budget is spent, so a replacement worker can die before it frees more
    than one task-queue slot.  Marker files count crashes across workers.
    The first crash waits for the ``QUEUE_FULL`` marker, which the test's
    input iterator writes once the feeder has queued the next command.
    """

    QUEUE_FULL = "queue_full"

    def __init__(self, *, fail_count: int, marker_dir: str) -> None:
        super().__init__()
        self._fail_count = fail_count
        self._marker_dir = marker_dir

    def traits(self) -> OpTraits:
        return OpTraits(indexable=True, preserves_cursor_order=True, parallelism=1)

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[StreamItem]:
        return CountingAccumulator[StreamItem](max_batch=1, max_latency_ms=None)

    def process_one(self, elem: StreamItem) -> list[StreamItem]:
        return self.process_many([elem])

    def process_many(self, elems: list[StreamItem]) -> list[StreamItem]:
        marker_dir = Path(self._marker_dir)
        existing = len(list(marker_dir.glob("crash_*")))
        if existing < self._fail_count:
            if existing == 0:
                queue_full = marker_dir / self.QUEUE_FULL
                deadline = time.monotonic() + 30.0
                while not queue_full.exists():
                    if time.monotonic() > deadline:
                        raise RuntimeError("feeder never queued the next command")
                    time.sleep(0.01)
            (marker_dir / f"crash_{existing}").touch()
            _segfault_self()
        return list(elems)


def _segfault_self() -> None:  # pragma: no cover - terminates the worker
    # We're about to terminate this process via SIGSEGV.  Disable
    # corefile writing for *just this process* before signaling — the
    # kernel can spend hundreds of milliseconds writing a corefile,
    # which compounds across multiple intentional crashes per test.
    # Scope is the worker process about to die; the parent test
    # process and any other workers still get their default
    # ``RLIMIT_CORE``.  Real (unintentional) zephon crashes are
    # unaffected.
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except (ImportError, OSError, ValueError):
        pass  # Windows or restricted env — fall through to crash anyway.
    os.kill(os.getpid(), signal.SIGSEGV)


def _fast_spawn_ctx() -> "multiprocessing.context.BaseContext | None":
    """Prefer a ``forkserver`` context so respawn cycles skip cold-import cost.

    ``forkserver`` starts a helper process once that pre-imports everything;
    each subsequent spawn is a near-instant fork from that helper (~100ms)
    instead of a cold Python startup (~20-30s on slow CI).  The zephon
    watchdog accepts both ``spawn`` and ``forkserver``; only ``fork`` gets
    downgraded (fork + watchdog thread deadlocks on ``Process.start()``).

    Returns ``None`` on platforms where ``forkserver`` is unavailable
    (Windows), which lets the caller fall through to the ``spawn`` default.
    """
    if "forkserver" in multiprocessing.get_all_start_methods():
        return multiprocessing.get_context("forkserver")
    return None


def _mk_resilience_stage(op: Any, *, parallelism: int = 1) -> Stage:
    node = Node(name="crash", op=op, parallelism=parallelism)
    return Stage(name="s", nodes=[node], placement="auto", break_reason="test")


def _run_flat(runner: ProcessStageRunner, values: list[int]) -> list[int]:
    """Run values through runner and flatten any microbatch output."""
    return _run_records_flat(runner, _mk_records(values))


def _run_records_flat(
    runner: ProcessStageRunner, records: Iterable[SampleRecord]
) -> list[int]:
    """Run records through runner and flatten any microbatch output."""
    out = list(runner.run(iter(records)))
    flat: list[SampleRecord] = []
    for item in out:
        if isinstance(item, list):
            flat.extend(rec for rec in item if isinstance(rec, SampleRecord))
        elif isinstance(item, SampleRecord):
            flat.append(item)
    return _extract_values(flat)


class _ExitInSetupOp(_CrashOp):
    """Exits the worker with a positive code before any error can be reported."""

    def setup(self, ctx: OpContext) -> None:
        super().setup(ctx)
        # The parent also sets up local instances; only kill the worker.
        if multiprocessing.parent_process() is not None:
            os._exit(3)


def _two_op_stage(second: BaseOp) -> Stage:
    """Identity -> ``second``: exercises the pump path, not direct IPC."""
    nodes = [Node(name="identity", op=_IdentityOp()), Node(name="dies", op=second)]
    return Stage(name="s", nodes=nodes, placement="auto", break_reason="test")


@pytest.mark.timeout(60)
@pytest.mark.parametrize("parallelism", [1, 4])
@pytest.mark.parametrize("multi_op", [False, True], ids=["direct_ipc", "pump"])
def test_process_runner_fails_when_worker_exits_without_reporting(
    multi_op: bool, parallelism: int
) -> None:
    op = _ExitInSetupOp()
    stage = _two_op_stage(op) if multi_op else _mk_resilience_stage(op)
    stage.nodes[-1].parallelism = parallelism
    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=parallelism + 1,
        deterministic=True,
        stage_output_mode="stream_items",
        # Resilient mode (the Pipeline default) keeps the parent's
        # result-queue writer open for respawns, so no EOF ever arrives and
        # the watchdog is the only thing that can notice the death.
        max_worker_retries=3,
        mp_context=_fast_spawn_ctx(),
    )
    with pytest.raises(WorkerCrashed) as excinfo:
        list(runner.run(iter(_mk_records(range(3)))))
    assert excinfo.value.info.exc_type == "WorkerExited"
    assert "exited with code 3" in excinfo.value.info.message


@pytest.mark.timeout(60)
@pytest.mark.parametrize("multi_op", [False, True], ids=["direct_ipc", "pump"])
def test_process_runner_fails_when_worker_interpreter_cannot_start(
    multi_op: bool,
) -> None:
    """A spawn child that dies before running any Python fails fast."""
    original = multiprocessing.spawn.get_executable()
    multiprocessing.spawn.set_executable("/usr/bin/false")
    try:
        op = _IdentityOp()
        runner = ProcessStageRunner(
            _two_op_stage(op) if multi_op else _mk_resilience_stage(op),
            ctx_services=_ctx_services(),
            max_workers=2 if multi_op else 1,
            deterministic=True,
            stage_output_mode="stream_items",
            max_worker_retries=3,
            mp_context=multiprocessing.get_context("spawn"),
        )
        with pytest.raises(WorkerCrashed) as excinfo:
            list(runner.run(iter(_mk_records(range(3)))))
    finally:
        multiprocessing.spawn.set_executable(original)
    assert excinfo.value.info.exc_type == "WorkerExited"
    assert "exited with code 1" in excinfo.value.info.message


def _fail_unpickling() -> None:
    raise ImportError("intentional worker bootstrap failure")


class _BootstrapFailure:
    def __reduce__(self) -> Any:
        return _fail_unpickling, ()


@pytest.mark.timeout(15)
def test_process_runner_reports_spawn_config_unpickle_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(process_mod, "_WATCHDOG_POLL_S", 0.05)
    runner = ProcessStageRunner(
        Stage(
            name="startup",
            nodes=[Node(name="delay", op=DelayById(max_delay_ms=0), parallelism=1)],
            placement="auto",
            break_reason="test",
        ),
        ctx_services=_ctx_services({"bootstrap": _BootstrapFailure()}),
        max_workers=1,
        # Retry-capable pools retain queue endpoints for replacement workers;
        # a bootstrap failure must not wait for a result or an EOF indefinitely.
        max_worker_retries=1,
        mp_context=multiprocessing.get_context("spawn"),
        stage_output_mode="stream_items",
    )
    try:
        with pytest.raises(WorkerCrashed) as excinfo:
            list(runner.run(_mk_records([1])))
    finally:
        runner.close(hard=True)
    assert excinfo.value.info.exc_type == "WorkerExited"
    assert "exited with code 1" in excinfo.value.info.message


class TestResilientWorkers:
    """Watchdog-driven resubmit + respawn actor enabled by ``max_worker_retries > 0``.

    These tests intentionally trigger real SIGSEGV-style crashes inside
    worker processes — the whole point is that the main process does NOT
    die and the pipeline either recovers (transient) or fails with a
    structured error (exhaustion) or silently drops (non-det).  Tests
    self-skip when the platform can't exercise the crash path cleanly
    (e.g. missing ``torch``).
    """

    @pytest.mark.timeout(90)
    def test_transient_crash_recovers_under_max_worker_retries(
        self, tmp_path: Path
    ) -> None:
        op = _CrashOnValue([5], marker_dir=str(tmp_path), mode="first_only")
        runner = ProcessStageRunner(
            _mk_resilience_stage(op, parallelism=1),
            ctx_services=_ctx_services(),
            max_workers=1,
            deterministic=True,
            stage_output_mode="stream_items",
            max_worker_retries=3,
            mp_context=_fast_spawn_ctx(),
        )
        t0 = time.monotonic()
        out = _run_flat(runner, [5])
        elapsed = time.monotonic() - t0
        assert out == [5]
        # Loose bound — the real hang guard is pytest-timeout.  Local runs
        # finish in ~2s; CI under Python 3.14t free-threaded can take
        # ~10-15s per respawn due to slower imports + spawn.
        assert elapsed < 30.0, f"resilient run took too long: {elapsed:.1f}s"

    @pytest.mark.timeout(90)
    def test_persistent_crash_deterministic_escalates(self, tmp_path: Path) -> None:
        op = _CrashOnValue([7], marker_dir=str(tmp_path), mode="always")
        runner = ProcessStageRunner(
            _mk_resilience_stage(op, parallelism=1),
            ctx_services=_ctx_services(),
            max_workers=1,
            deterministic=True,
            stage_output_mode="stream_items",
            max_worker_retries=2,
            mp_context=_fast_spawn_ctx(),
        )
        t0 = time.monotonic()
        with pytest.raises(WorkerCrashed) as excinfo:
            _run_flat(runner, [7])
        elapsed = time.monotonic() - t0
        assert excinfo.value.info.exc_type == "MaxWorkerRetriesExceeded"
        assert "seq=" in excinfo.value.info.message
        # 2 retries → 3 sequential cold spawns + 3 watchdog poll waits
        # (5s each by default).  Local runs finish in ~5s; 3.12 cold CI
        # has been observed at ~55s.  Real hang guard is the outer
        # pytest-timeout(90); this elapsed bound just catches gross
        # regressions.
        assert elapsed < 80.0, f"exhaustion path took too long: {elapsed:.1f}s"

    @pytest.mark.timeout(90)
    def test_persistent_crash_nondet_drops_and_continues(self, tmp_path: Path) -> None:
        op = _CrashOnValue([42], marker_dir=str(tmp_path), mode="always")
        runner = ProcessStageRunner(
            _mk_resilience_stage(op, parallelism=1),
            ctx_services=_ctx_services(),
            max_workers=1,
            deterministic=False,
            stage_output_mode="stream_items",
            max_worker_retries=1,
            mp_context=_fast_spawn_ctx(),
        )
        t0 = time.monotonic()
        out = _run_flat(runner, [1, 42, 2, 3])
        elapsed = time.monotonic() - t0
        # Poisoned sample 42 dropped silently; good samples pass through.
        # With blind-resubmit, good seqs still in task_queue when the
        # worker died get re-dispatched too — the pump dedups via the
        # ``pending_commands.pop(seq) is None`` branch in _handle_result,
        # so extras are harmlessly ack-and-dropped.
        assert set(out) == {1, 2, 3}
        assert 42 not in out
        assert elapsed < 30.0, f"non-det drop path took too long: {elapsed:.1f}s"

    @pytest.mark.timeout(90)
    @pytest.mark.parametrize("deterministic", [False, True], ids=["nondet", "det"])
    def test_resubmit_survives_replacement_dying_on_full_task_queue(
        self, tmp_path: Path, deterministic: bool
    ) -> None:
        """A replacement that dies at once must not wedge the watchdog's resubmit.

        With ``queue_capacity=1`` the task queue holds one command.  The
        first worker holds seq 0 until the feeder has queued seq 1, then
        dies, so the watchdog resubmits at least seqs 0 and 1 into a full
        queue.  The replacement dies on the first command it takes, seq 1,
        which frees a single slot.  A blocking ``put`` for the next resubmit
        then waits forever with ``_shutdown_lock`` held: the watchdog never
        sees the second death, and the run and ``close()`` hang until
        pytest-timeout.  Instead the watchdog must give up on the dead
        replacement; its next poll handles that death and resubmits what is
        still pending to a third worker, which processes everything.

        One retry suffices because each seq crashes at most once; a
        different queue order would exhaust it and fail the run loudly.
        """
        op = _CrashFirstCommands(fail_count=2, marker_dir=str(tmp_path))
        runner = ProcessStageRunner(
            _mk_resilience_stage(op, parallelism=1),
            ctx_services=_ctx_services(),
            max_workers=1,
            queue_capacity=1,
            deterministic=deterministic,
            stage_output_mode="stream_items",
            max_worker_retries=1,
            mp_context=_fast_spawn_ctx(),
        )
        values = list(range(8))

        def records() -> Iterator[SampleRecord]:
            for i, record in enumerate(_mk_records(values)):
                if i == 2:
                    # The feeder asks for a third record only after its put
                    # of seq 1 returned; the first worker still holds seq 0,
                    # so seq 1 fills the task queue.
                    (tmp_path / _CrashFirstCommands.QUEUE_FULL).touch()
                yield record

        out = _run_records_flat(runner, records())
        assert len(list(tmp_path.glob("crash_*"))) == 2
        # Blind resubmits duplicate some seqs; the pump drops the extras.
        assert sorted(out) == values
        if deterministic:
            assert out == values

    def test_fork_mp_context_downgrades_when_retries_enabled(self) -> None:
        """Fork + retries warns and silently disables resilience.

        We don't raise because ``max_worker_retries`` defaults to 3 and we
        don't want a default-on feature to break existing fork-based
        pipelines.  The caller gets a RuntimeWarning so the downgrade is
        visible.
        """
        if "fork" not in multiprocessing.get_all_start_methods():
            pytest.skip("fork start method unavailable on this platform")
        op = _CrashOnValue([], marker_dir=tempfile.gettempdir())
        stage = _mk_resilience_stage(op, parallelism=1)
        with pytest.warns(RuntimeWarning, match="disabling worker-resilience watchdog"):
            runner = ProcessStageRunner(
                stage,
                ctx_services=_ctx_services(),
                max_workers=1,
                max_worker_retries=1,
                mp_context=multiprocessing.get_context("fork"),
            )
        # Resilience silently became a no-op.
        assert runner._max_worker_retries == 0
        runner.close()

    def test_fork_mp_context_accepted_when_retries_disabled(self) -> None:
        if "fork" not in multiprocessing.get_all_start_methods():
            pytest.skip("fork start method unavailable on this platform")
        op = _CrashOnValue([], marker_dir=tempfile.gettempdir())
        stage = _mk_resilience_stage(op, parallelism=1)
        runner = ProcessStageRunner(
            stage,
            ctx_services=_ctx_services(),
            max_workers=1,
            max_worker_retries=0,
            mp_context=multiprocessing.get_context("fork"),
        )
        runner.close()

    def test_is_unexpected_death_classifies_signal_termination(self) -> None:
        """Negative exitcodes trigger recovery; clean exits and pre-reap None do not.

        Clean exits (0 or positive) and transient ``None`` exitcodes must
        be ignored by the watchdog, or a routine clean shutdown or a
        caught Python exception can trigger a spurious
        ``_handle_dead_worker`` that deadlocks on ``task_queue.put()``
        while holding ``_shutdown_lock``.

        The predicate is currently signal-agnostic (just ``code < 0``),
        so the specific signal values below are documentation / regression
        guard against a future narrowing that would skip some of them,
        not branch coverage.
        """

        class _FakeProc:
            def __init__(self, exitcode: int | None):
                self.exitcode = exitcode

        canonical_crash_signals = (
            -signal.SIGSEGV,
            -signal.SIGKILL,
            -signal.SIGABRT,
            -signal.SIGBUS,
            -signal.SIGTERM,
            -signal.SIGINT,
        )
        for code in canonical_crash_signals:
            assert ProcessStageRunner._is_unexpected_death(_FakeProc(code))  # type: ignore[arg-type]

        # Non-negative exit codes and the pre-reap transient must NOT trigger.
        for code in (0, 1, None):
            assert not ProcessStageRunner._is_unexpected_death(_FakeProc(code))  # type: ignore[arg-type]

    @pytest.mark.timeout(90)
    def test_det_mode_multiworker_backpressure_deadlock_recovers(
        self, tmp_path: Path
    ) -> None:
        """Regression for a production deadlock: in det mode with
        ``parallelism>1``, when a worker crashes on an early seq, bystander
        workers keep producing results into ``pending_results`` (held by
        backpressure permits) until they exhaust their permit budget and
        block at ``backpressure.acquire()``.  ``task_queue`` fills with
        post-culprit seqs, pump's ``_send_command`` starts the drain-retry
        loop but sees an empty ``result_queue`` (blocked workers can't put),
        and the pipeline hangs.

        The ``_RelaxSignal`` path breaks this: the watchdog posts the
        signal onto ``result_queue``, the pump's drain-retry loop picks
        it up, post-hoc releases the permits held by ``pending_results``
        entries, switches to arrival-release until the resubmits come
        back, and the emit cascade unblocks everyone once the respawned
        worker processes the culprit.

        The value ``0`` crashes the first worker to see it
        (``first_only``); with ``max_worker_retries=3`` the respawn retries
        and succeeds.  Without the fix this test hangs until pytest-timeout
        fires.
        """
        op = _CrashOnValue([0], marker_dir=str(tmp_path), mode="first_only")
        runner = ProcessStageRunner(
            _mk_resilience_stage(op, parallelism=2),
            ctx_services=_ctx_services(),
            max_workers=2,
            deterministic=True,
            stage_output_mode="stream_items",
            max_worker_retries=3,
            mp_context=_fast_spawn_ctx(),
        )
        t0 = time.monotonic()
        # 24 items = 3x the total permit budget (queue_capacity=4 per
        # worker x 2 workers = 8 permits, task_queue cap = 8), well past
        # any threshold where the deadlock could be masked.
        out = _run_flat(runner, list(range(24)))
        elapsed = time.monotonic() - t0
        assert sorted(out) == list(range(24)), f"unexpected output: {out}"
        assert out == list(range(24))  # det mode preserves input order
        assert elapsed < 45.0, f"recovery took too long: {elapsed:.1f}s"

    # ------- gap 7: multi-worker crash exercises /proc-syscall path -------

    @pytest.mark.skipif(
        not sys.platform.startswith("linux"),
        reason=(
            "Validates the /proc/PID/syscall live-writer-discrimination "
            "code path in zephon._internal.runners.watchdog. /proc only exists on "
            "Linux; macOS multi-worker recovery is a known limitation "
            "that this test can't exercise."
        ),
    )
    @pytest.mark.timeout(90)
    @pytest.mark.parametrize("ipc_transport", ["socketpair", "pipe"])
    def test_multiworker_crash_with_proc_syscall_recovery(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ipc_transport: str
    ) -> None:
        """Smoke test: parallelism>1 + crash + ``/proc/syscall``-only
        recovery doesn't hang and produces correct output, over both
        IPC transports.

        Disables ``rotation`` (parallelism=1-only anyway) and
        ``timed_acquire`` so every worker death routes through the
        ``/proc/syscall`` step.  Note: this does *not* prove
        live-writer discrimination per se — for that, see the focused
        unit tests in
        ``tests/zephon/runners/test_watchdog.py``, which
        spawn real processes with known states and check the helpers
        directly.  This integration test confirms the chain is wired
        up correctly and that the parallelism>1 flow doesn't regress.

        ``ZEPHON_RECLAIM_DISABLE`` is read dynamically at every
        recovery call by ``_disabled_strategies()`` so this monkeypatch
        applies to every crash within the test, including those in
        respawned worker pools.
        """
        monkeypatch.setenv("ZEPHON_RECLAIM_DISABLE", "rotation,timed_acquire")
        for trial in range(3):
            trial_dir = tmp_path / f"trial_{trial}"
            trial_dir.mkdir()
            op = _CrashOnValue([0], marker_dir=str(trial_dir), mode="first_only")
            runner = ProcessStageRunner(
                _mk_resilience_stage(op, parallelism=2),
                ctx_services=_ctx_services(),
                max_workers=2,
                deterministic=True,
                stage_output_mode="stream_items",
                max_worker_retries=3,
                mp_context=_fast_spawn_ctx(),
                ipc_transport=ipc_transport,
            )
            # 24 items lets both workers do meaningful concurrent work
            # around the time of the crash.  Det mode means we'll catch
            # any duplicate / lost / corrupted output by the strict
            # equality check.
            out = _run_flat(runner, list(range(24)))
            assert out == list(range(24)), (
                f"trial {trial}: unexpected output (corruption?): {out}"
            )

    # ------- gap 3: empty pending_commands on idle worker death -------

    @pytest.mark.timeout(90)
    def test_idle_worker_death_respawns_without_pending_work(
        self, tmp_path: Path
    ) -> None:
        """Watchdog respawns a worker whose ``pending_commands`` is empty
        at the moment of death — regression guard for the empty-pending
        branch in ``_handle_dead_worker``.

        Construction: consume exactly as many ``next(iterator)`` calls as
        records (3/3), which drains ``pending_commands`` without letting
        the outer ``run()`` generator advance to ``StopIteration`` (and
        therefore without triggering ``_after_run`` → ``_shutdown_workers``).
        Workers stay alive, pending is empty, and the pre-kill
        ``is_alive()`` guard catches the narrow window where the worker
        has already begun a clean shutdown (the feeder pushes
        ``_Stop`` after the input iterator raises StopIteration; with 3
        records fully consumed, the worker is racing between that path
        and our SIGKILL).  When ``is_alive()`` is True, the SIGKILL wins
        and we genuinely exercise the empty-pending respawn path.
        """
        op = _CrashOnValue([], marker_dir=str(tmp_path))  # never crashes on its own
        runner = ProcessStageRunner(
            _mk_resilience_stage(op, parallelism=1),
            ctx_services=_ctx_services(),
            max_workers=1,
            deterministic=True,
            stage_output_mode="stream_items",
            max_worker_retries=3,
            mp_context=_fast_spawn_ctx(),
        )
        iterator = runner.run(iter(_mk_records([0, 1, 2])))
        try:
            for _ in range(3):
                next(iterator)

            state = runner.ops[0]
            # Pump pops pending_commands before emitting; allow a brief
            # settle window for any trailing bookkeeping after the yield.
            drain_deadline = time.monotonic() + 2.0
            while state.pending_commands and time.monotonic() < drain_deadline:
                time.sleep(0.05)
            assert not state.pending_commands, (
                f"pending_commands not empty post-drain: {list(state.pending_commands)}"
            )

            assert state.workers, "worker list should be populated mid-iteration"
            worker_proc = state.workers[0]
            old_pid = worker_proc.pid
            assert old_pid is not None
            assert worker_proc.is_alive(), "worker should be alive pre-kill"
            os.kill(old_pid, signal.SIGKILL)

            # Wait for the watchdog to respawn the worker.  Bound matches
            # the other resilience tests' elapsed-time tolerance — local
            # runs finish in ~1-2s; CI under Python 3.14t free-threaded
            # can take 10-15s per spawn due to slower imports.  The
            # watchdog thread mutates ``state.workers``; catch
            # ``IndexError`` defensively during the narrow swap window.
            respawn_deadline = time.monotonic() + 30.0
            respawned = False
            while time.monotonic() < respawn_deadline:
                try:
                    current = state.workers[0]
                except IndexError:
                    time.sleep(0.05)
                    continue
                if current.pid != old_pid and current.is_alive():
                    respawned = True
                    break
                time.sleep(0.1)
            assert respawned, "watchdog did not respawn the idle worker within 30s"
        finally:
            try:
                iterator.close()
            except Exception:
                pass
            runner.close()

    # ------- gap 4: retry counter boundary -------

    @pytest.mark.timeout(120)
    @pytest.mark.parametrize(
        "fail_count,max_retries,should_succeed",
        [
            (1, 1, True),  # 1 crash + 1 retry -> 2nd attempt passes (at budget)
            (2, 1, False),  # 2 crashes + 1 retry -> exhausts just over budget
            (2, 2, True),  # 2 crashes + 2 retries -> 3rd attempt passes (at budget)
            (3, 2, False),  # 3 crashes + 2 retries -> exhausts just over budget
        ],
    )
    def test_retry_counter_boundary(
        self,
        tmp_path: Path,
        fail_count: int,
        max_retries: int,
        should_succeed: bool,
    ) -> None:
        """At-budget crashes recover; just-over-budget crashes escalate.

        Contract: ``max_worker_retries=N`` allows up to N retries after
        the initial dispatch.  A seq that crashes K times succeeds iff
        K <= N, otherwise escalates to
        ``WorkerCrashed(MaxWorkerRetriesExceeded)``.
        """
        op = _CrashNTimes(
            crash_value=0, fail_count=fail_count, marker_dir=str(tmp_path)
        )
        runner = ProcessStageRunner(
            _mk_resilience_stage(op, parallelism=1),
            ctx_services=_ctx_services(),
            max_workers=1,
            deterministic=True,
            stage_output_mode="stream_items",
            max_worker_retries=max_retries,
            mp_context=_fast_spawn_ctx(),
        )
        if should_succeed:
            out = _run_flat(runner, [0])
            assert out == [0]
        else:
            with pytest.raises(WorkerCrashed) as excinfo:
                _run_flat(runner, [0])
            assert excinfo.value.info.exc_type == "MaxWorkerRetriesExceeded"

    # ------- gap 6: resilience with multi-op stage -------

    @pytest.mark.timeout(30)
    def test_multi_op_stage_recovers_from_worker_crash(self, tmp_path: Path) -> None:
        """Multi-op stages exercise a different dispatch path than single-op
        direct-IPC; verify transient crash recovery still works when
        ``_single_op_direct_ipc`` is False.

        Stage has two ops: a harmless ``_AddValueOp`` followed by a
        ``_CrashOnValue`` that segfaults once on ``value=15``.  The add-op
        maps inputs value -> value+10, the crash-op crashes on the first
        post-shift value of 15, and the respawned worker succeeds.
        """
        add = Node(name="add", op=_AddValueOp(delta=10))
        crash = Node(
            name="crash",
            op=_CrashOnValue([15], marker_dir=str(tmp_path), mode="first_only"),
            inputs=[add],
        )
        stage = Stage(
            name="multi_op_crash",
            nodes=[add, crash],
            placement="auto",
            break_reason="test",
        )

        runner = ProcessStageRunner(
            stage,
            ctx_services=_ctx_services(),
            max_workers=1,
            deterministic=True,
            stage_output_mode="stream_items",
            max_worker_retries=3,
            mp_context=_fast_spawn_ctx(),
        )
        # Chains of ops force the non-fast path.
        assert getattr(runner, "_single_op_direct_ipc") is False

        data = [1, 2, 3, 4, 5]
        out = _run_flat(runner, data)
        assert out == [v + 10 for v in data]


def test_process_worker_receives_stage_info() -> None:
    runner = ProcessStageRunner(
        _probe_stage("probe"),
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_index=2,
        stage_output_mode="stream_items",
    )
    (out,) = list(runner.run(iter(_mk_records([7]))))
    assert out.payload["probe"] == (2, "probe_stage", 0, False, True)


@pytest.mark.parametrize("failure", ["cancelled", "parent"])
def test_proxy_wait_exits_on_cancellation_or_parent_death(failure: str) -> None:
    request, response = queue.Queue(), queue.Queue()
    cancelled, pending = SimpleNamespace(value=0), SimpleNamespace(value=0)
    parent = Mock()
    parent.is_alive.return_value = True
    proxy = _RemoteServiceProxy(0, "metadata", request, response, cancelled, pending)

    def stop_wait(**_: Any) -> None:
        assert pending.value  # put() does not mean the feeder has finished.
        if failure == "parent":
            parent.is_alive.return_value = False
        else:
            cancelled.value = 1
        raise queue.Empty

    with patch("multiprocessing.parent_process", return_value=parent):
        with patch.object(response, "get", side_effect=stop_wait):
            with pytest.raises(RuntimeError, match="cancelled|parent process"):
                proxy("report")
        assert not pending.value
        response.put((True, "late reply"))
        with pytest.raises(RuntimeError, match="cancelled"):
            proxy("next report")
    assert request.qsize() == 1


def test_proxy_slow_response_has_no_wall_clock_deadline() -> None:
    request, response = queue.Queue(), queue.Queue()
    proxy = _RemoteServiceProxy(
        0,
        "metadata",
        request,
        response,
        SimpleNamespace(value=0),
        SimpleNamespace(value=0),
    )
    # An arbitrarily late reply remains valid. No startup/handler time budget.
    with patch.object(response, "get", side_effect=[queue.Empty, (True, "result")]):
        with patch("time.monotonic", side_effect=[0.0, 3600.0]):
            assert proxy("report") == "result"


@pytest.mark.parametrize("timeout", [None, 0.1])
@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize("shutdown", [False, True])
def test_result_transport_failure_handles_shutdown_and_rotation(
    timeout: float | None, rotated: bool, shutdown: bool
) -> None:
    from zephon._internal.runners.queue import QueueTransportError

    runner = object.__new__(ProcessStageRunner)
    runner._workers_shutdown = shutdown
    old, replacement = Mock(), Mock()
    replacement.get.return_value = replacement.get_nowait.return_value = "result"
    state = SimpleNamespace(result_queue=old)

    def interrupted(*args: Any, **kwargs: Any) -> None:
        if rotated:
            state.result_queue = replacement
        raise QueueTransportError("partial frame")

    old.get.side_effect = old.get_nowait.side_effect = interrupted
    if shutdown:
        with pytest.raises(queue.Empty):
            runner._get_result(state, timeout)
        assert not replacement.mock_calls
    elif rotated:
        assert runner._get_result(state, timeout) == "result"
    else:
        with pytest.raises(QueueTransportError, match="partial frame"):
            runner._get_result(state, timeout)
        assert not replacement.mock_calls


def test_dead_worker_queue_failure_cancels_service_and_result_waits(
    control_runner: Any,
) -> None:
    from zephon._internal.runners.queue import NamedQueue

    task, result, service, response = [Mock(spec=NamedQueue) for _ in range(4)]
    task.check_dead_process.return_value = False
    state = SimpleNamespace(task_queue=task, result_queue=result, worker_ids=[17])
    context = control_runner._create_context()
    with patch.object(control_runner, "_service_queue", service):
        with patch.object(control_runner, "_service_responses", {17: response}):
            with patch.object(control_runner, "_active_context", context):
                assert not control_runner._check_dead_worker_queues(state, 0, 1234)
    assert control_runner._service_cancelled.value
    assert context.stop_event.is_set()
    for q in [task, result, service, response]:
        assert q.abort.called


@pytest.fixture
def control_runner() -> Any:
    runner = ProcessStageRunner(
        _probe_stage("control"),
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
    )
    try:
        yield runner
    finally:
        runner.close(hard=True)


def test_service_transport_failure_is_reported(
    control_runner: ProcessStageRunner,
) -> None:
    context = control_runner._create_context()
    original = OSError("broken channel")

    def broken_transport() -> None:
        raise original

    with patch.object(control_runner, "_active_context", context):
        with patch.object(
            control_runner, "_serve_requests", side_effect=broken_transport
        ):
            control_runner._service_loop()
    assert control_runner._service_cancelled.value
    assert context.stop_event.is_set()
    assert context.stage_out_queue.get_nowait() is context.stop_token
    assert context.error is original
    with pytest.raises(OSError, match="broken channel") as caught:
        raise context.error
    assert caught.value is original
    assert (
        traceback.extract_tb(caught.value.__traceback__)[-1].name == "broken_transport"
    )


def test_failed_start_removes_pre_registered_endpoint(
    control_runner: ProcessStageRunner,
) -> None:
    response = object()
    control_runner._service_responses[17] = response
    control_runner._service_pending[17] = SimpleNamespace(value=0)
    proc = Mock()
    proc.start.side_effect = OSError("start failed")
    with patch.object(control_runner, "_close_ipc_queue") as close:
        with pytest.raises(OSError, match="start failed"):
            control_runner._start_worker(proc, 17)
    assert not control_runner._service_responses and not control_runner._service_pending
    close.assert_called_once_with(response, hard=True)


def test_unsafe_worker_start_never_launches_process(
    control_runner: ProcessStageRunner,
) -> None:
    proc = Mock()
    with patch(
        "zephon._internal.runners.process.protect_fork",
        side_effect=RuntimeError("unsafe fork"),
    ) as guard:
        with pytest.raises(RuntimeError, match="unsafe fork"):
            control_runner._start_worker(proc, 17)
    guard.assert_called_once_with(control_runner._mp_context)
    proc.start.assert_not_called()


def test_retired_worker_request_cannot_reply_to_replacement(
    control_runner: ProcessStageRunner,
) -> None:
    accepted = []
    requests, response = queue.Queue(), queue.Queue()
    requests.put(_ServiceRequest(4, "custom_service", ("old",), {}))
    requests.put(_ServiceRequest(5, "custom_service", ("new",), {}))
    requests.put(None)
    with patch.object(control_runner, "_service_queue", requests):
        with patch.object(control_runner, "_service_responses", {5: response}):
            with patch.dict(
                control_runner._ctx_services, custom_service=accepted.append
            ):
                control_runner._serve_requests()
    assert accepted == ["new"]
    assert response.get_nowait() == (True, None)
    assert response.empty()


def _start_inheriting_helper(pid_path: Path) -> None:
    """Start a helper that outlives the worker, like torch_shm_manager."""
    helper = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"], close_fds=False
    )
    pid_path.write_text(str(helper.pid))


def _kill_helper(pid_path: Path) -> None:
    if pid_path.exists() and (pid := pid_path.read_text()):
        try:
            os.kill(int(pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def _worker_with_inheriting_helper(pid_path: Path, close_on_exec: bool) -> None:
    """Optionally protect the spawned worker's fds before starting its helper."""
    from zephon._internal.runners.process import _set_worker_fds_close_on_exec

    if close_on_exec:
        _set_worker_fds_close_on_exec()
    _start_inheriting_helper(pid_path)


@pytest.mark.parametrize("close_on_exec", [True, False])
def test_worker_exit_is_visible_despite_helper_subprocess(
    tmp_path: Path, close_on_exec: bool
) -> None:
    """Only the unprotected control should leave the exit pipe open."""
    pid_path = tmp_path / "helper.pid"
    proc = multiprocessing.get_context("spawn").Process(
        target=_worker_with_inheriting_helper, args=(pid_path, close_on_exec)
    )
    proc.start()
    try:
        deadline = time.monotonic() + 30
        while not pid_path.exists() or not pid_path.read_text():
            assert time.monotonic() < deadline, "child never started its helper"
            time.sleep(0.05)
        proc.join(timeout=3.0)
        # Check the pipe itself: exitcode/is_alive can reap the worker even
        # when its helper keeps the pipe open and join has timed out.
        assert bool(wait([proc.sentinel], timeout=0)) is close_on_exec
        assert proc.exitcode == 0
    finally:
        _kill_helper(pid_path)
        proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)
        proc.close()


@pytest.mark.timeout(30)
def test_process_runner_worker_exit_is_visible_despite_helper_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise fd protection through real worker startup and operator setup."""
    pid_path = tmp_path / "helper.pid"

    class HelperOp(_IdentityOp):
        def setup(self, ctx: OpContext) -> None:
            super().setup(ctx)
            _start_inheriting_helper(pid_path)

    node = Node(name="helper", op=HelperOp())
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")
    runner = ProcessStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    # Keep a regression's timeout short; assertions below inspect the pipe,
    # rather than imposing a timing bound on worker imports and setup.
    monkeypatch.setattr("zephon._internal.runners.process._GRACEFUL_WORKER_JOIN", 3.0)
    try:
        with patch.object(runner, "_start_worker", wraps=runner._start_worker) as start:
            assert _collect(runner, [7]) == [7]
        start.assert_called_once()
        proc = start.call_args.args[0]
        os.kill(int(pid_path.read_text()), 0)  # The helper must still be alive.
        assert wait([proc.sentinel], timeout=0), (
            "helper retained the worker's exit pipe"
        )
        assert proc.exitcode == 0
    finally:
        _kill_helper(pid_path)
        runner.close()


@pytest.mark.parametrize("hard", [False, True])
def test_close_releases_operator_resources(tmp_path: Path, hard: bool) -> None:
    runner = ProcessStageRunner(
        _resource_stage(_ResourceOp(tmp_path)),
        _ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    instances = list(runner.ops[0].instances)
    try:
        assert list(runner.run(_mk_records([1, 2]))) == _mk_records([1, 2])
    finally:
        runner.close(hard=hard)
    runner.close(hard=hard)

    assert instances and all(op.resource is None for op in instances)
    assert not list(tmp_path.glob("*.live"))
    assert len(list(tmp_path.glob("*.closed"))) == 2

    with pytest.raises(RuntimeError, match="Stage runner is closed"):
        runner.run_one(_mk_record(1))
    with pytest.raises(RuntimeError, match="Stage runner is closed"):
        list(runner.run(_mk_records([1])))


@pytest.mark.parametrize(
    "hard,fail_setup", [(False, False), (True, False), (False, True)]
)
def test_worker_teardown_uses_shutdown_budget(
    monkeypatch: pytest.MonkeyPatch, hard: bool, fail_setup: bool
) -> None:
    class BudgetOp(_IdentityOp):
        def setup(self, ctx: OpContext) -> None:
            super().setup(ctx)
            self.budgets = ctx.get("budgets")
            if ctx.get("fail_setup"):
                raise RuntimeError("setup failed")

        def teardown(self) -> None:
            self.budgets.append(cleanup.remaining_cleanup_timeout())

    budgets: list[float] = []
    commands, results = queue.Queue(), queue.Queue()
    commands.put(
        _WorkerCommand("stop_hard" if hard else "stop", -1, [], 0, 0, 0, -1, False)
    )
    monkeypatch.setattr(cleanup, "time", SimpleNamespace(monotonic=lambda: 100.0))
    monkeypatch.setattr(process_mod, "_set_worker_fds_close_on_exec", lambda: None)
    config = process_mod._ProcessWorkerConfig(
        worker_index=0,
        worker_id=0,
        op_proto_bytes=cloudpickle.dumps(BudgetOp()),
        stage_index=0,
        stage_name="test",
        op_index=0,
        collect_stats=False,
        ctx_services={"budgets": budgets, "fail_setup": fail_setup},
        task_queue=commands,
        result_queue=results,
        backpressure=Mock(),
    )
    process_mod._process_worker_main(config)
    expected = (
        cleanup._HARD_TIMEOUT if hard or fail_setup else cleanup._GRACEFUL_TIMEOUT
    )
    assert budgets == [pytest.approx(expected)]
    if fail_setup:
        assert results.get_nowait().error.message == "setup failed"
    assert results.empty()


# ---------------------------------------------------------------------------
# Owner death: idle workers exit instead of waiting forever
# ---------------------------------------------------------------------------


def test_get_command_checks_parent_while_idle() -> None:
    command = object()
    task_queue = Mock()
    task_queue.get.side_effect = [queue.Empty, command]
    config = SimpleNamespace(task_queue=task_queue)
    with patch.object(process_mod, "_exit_if_parent_died") as check:
        assert process_mod._get_command(config) is command
    check.assert_called_once_with(config)
    task_queue.get.assert_called_with(timeout=process_mod._PARENT_POLL_S)


def test_acquire_result_permit_checks_parent_while_blocked() -> None:
    backpressure = Mock()
    backpressure.acquire.side_effect = [False, True]
    config = SimpleNamespace(backpressure=backpressure)
    with patch.object(process_mod, "_exit_if_parent_died") as check:
        process_mod._acquire_result_permit(config)
    check.assert_called_once_with(config)
    backpressure.acquire.assert_called_with(timeout=process_mod._PARENT_POLL_S)


def test_worker_exits_only_once_parent_is_gone(
    capsys: pytest.CaptureFixture[str],
) -> None:
    config = SimpleNamespace(worker_id=3, stage_name="tokenize")
    parent = Mock(pid=4321)
    with patch("multiprocessing.parent_process", return_value=parent):
        with patch.object(os, "_exit") as exit_:
            parent.is_alive.return_value = True
            process_mod._exit_if_parent_died(config)
            exit_.assert_not_called()

            parent.is_alive.return_value = False
            process_mod._exit_if_parent_died(config)
            exit_.assert_called_once_with(1)
    assert "parent process 4321 is gone" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Branch points
# ---------------------------------------------------------------------------

MakeProcesses = Callable[..., ProcessStageRunner]


@pytest.fixture
def processes() -> Iterator[MakeProcesses]:
    """Build process runners for branched stages, and close them afterwards."""
    built: list[ProcessStageRunner] = []

    def make(stage: Stage, **kwargs: Any) -> ProcessStageRunner:
        kwargs.setdefault("stage_output_mode", "stream_items")
        kwargs.setdefault("deterministic", True)
        kwargs.setdefault("queue_capacity", 2)
        kwargs.setdefault("mp_context", _fast_spawn_ctx())
        runner = ProcessStageRunner(stage, _ctx_services(), max_workers=4, **kwargs)
        built.append(runner)
        return runner

    yield make
    for runner in built:
        runner.close()


def _held_stage(release: Path) -> Stage:
    """U, then a "held" branch op that waits for ``release`` to exist, or passthrough.

    A file, because the op runs in another process.
    """

    def held(payload: dict[str, Any]) -> dict[str, Any]:
        deadline = time.monotonic() + 30
        while not release.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        return {**payload, "path": (*payload["path"], "held")}

    return _branched_stage(
        {"held": MapTransform(held), "other": None}, u=_mark("u", max_batch=1)
    )


def _run_error(context: ConcurrentRunContext) -> BaseException | None:
    """The run's error, unless the service thread read its queue after a close.

    Shutdown closes the service queue before it stops the service thread,
    which can then record that read as the run's error, with or without
    branches. The branch tests check for other errors.
    """
    error = context.error
    if isinstance(error, ValueError) and str(error).endswith("is closed"):
        return None
    return error


def _with_tensor(payload: dict[str, Any]) -> dict[str, Any]:
    """Mark the record "u" and give it a tensor, which travels in shared memory."""
    data = torch.full((256,), payload["id"], dtype=torch.int64)
    return {**payload, "path": (*payload["path"], "u"), "data": data}


def _crash_on_three(payload: dict[str, Any]) -> dict[str, Any]:
    """Kill the worker on record 3; mark every other record "text"."""
    if payload["id"] == 3:
        _segfault_self()
    return {**payload, "path": (*payload["path"], "text")}


def test_process_runner_runs_each_record_through_only_its_branch_in_input_order(
    processes: MakeProcesses,
) -> None:
    # U cuts three records per batch, so the last two leave only at the end.
    stage = _branched_stage(
        {"text": _mark("text"), "chat": _mark("chat", max_batch=1), "image": None},
        u=_mark("u", max_batch=3),
        j=_mark("j", max_batch=1),
    )
    kinds = ["text", "chat", "image", "text", "chat", "text", "image", "chat"]

    out = list(processes(stage).run(iter(_branch_recs(kinds))))

    assert _paths(out) == [(i, _VIA[kind]) for i, kind in enumerate(kinds)]
    assert all(BRANCH_TAG not in record.meta.tags for record in out)


@pytest.mark.parametrize("deterministic", [True, False])
def test_process_runner_rebuilds_slices_cut_into_batches_that_finish_out_of_order(
    processes: MakeProcesses, deterministic: bool
) -> None:
    # One batch of U is one group, and U waits for all eight records. Each
    # branch op cuts its slice into batches of one, and earlier records take
    # longer, so later batches finish first.
    stage = _branched_stage(
        {
            "text": _mark("text", max_batch=1, slow_first=True),
            "chat": _mark("chat", max_batch=1, slow_first=True),
            "image": None,
        },
        u=_mark("u", max_batch=8, whole_batches=True),
        j=_mark("j"),
        parallelism=3,
    )
    kinds = ["text", "chat", "text", "image", "text", "chat", "chat", "text"]

    out = list(
        processes(stage, deterministic=deterministic).run(iter(_branch_recs(kinds)))
    )

    assert _paths(out) == [(i, _VIA[kind]) for i, kind in enumerate(kinds)]


def test_process_runner_without_determinism_gives_every_record_once(
    processes: MakeProcesses,
) -> None:
    stage = _branched_stage(
        {
            "text": _mark("text", drop=3, max_batch=1, slow_first=True),
            "chat": _mark("chat", max_batch=2),
            "image": None,
        },
        u=_mark("u", max_batch=3),
        parallelism=3,
    )
    kinds = ["text", "chat", "image", "text", "chat", "text", "image", "chat"]

    out = list(processes(stage, deterministic=False).run(iter(_branch_recs(kinds))))

    expected = [(i, _VIA[kind][:-1]) for i, kind in enumerate(kinds) if i != 3]
    assert sorted(_paths(r for r in out if not r.meta.tombstone)) == expected
    assert [r.meta.chunk_offset for r in out if r.meta.tombstone] == [3]


def test_process_runner_without_determinism_closes_a_group_its_branch_op_emptied(
    processes: MakeProcesses,
) -> None:
    stage = _branched_stage({"text": _Nothing(), "chat": _mark("chat")})

    out = list(
        processes(stage, deterministic=False).run(
            iter(_branch_recs(["text", "chat"] * 2))
        )
    )

    assert sorted(_paths(out)) == [(1, ("u", "chat")), (3, ("u", "chat"))]


def test_process_runner_keeps_drops_and_children_of_a_branch_in_input_order(
    processes: MakeProcesses,
) -> None:
    stage = _branched_stage({"text": _mark("text", drop=2), "chat": _Twice()})

    out = list(processes(stage).run(iter(_branch_recs(["text", "chat"] * 2))))

    assert _shape(out) == [
        (0, ()),
        (1, (0,)),
        (1, (1,)),
        ("tombstone", 2),
        (3, (0,)),
        (3, (1,)),
    ]


def test_process_runner_sends_each_sentinel_once_after_every_branch_op_saw_it(
    processes: MakeProcesses, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _branched_stage(
        {"text": _mark("text"), "chat": _mark("chat"), "image": None},
        u=_mark("u", max_batch=1),
    )
    runner = processes(stage)
    # The runner clears its ops' notices when its workers stop, so note the
    # sentinels each branch op takes instead.
    heard: list[tuple[str, tuple[Any, ...]]] = []
    take_slice = runner._take_slice

    def spy(state: Any, piece: Any, context: Any) -> Any:
        for record in piece.records:
            if record.meta.is_sentinel and not record.meta.tombstone:
                heard.append((state.node.name, *_shape([record])))
        return take_slice(state, piece, context)

    monkeypatch.setattr(runner, "_take_slice", spy)
    dropped = SampleRecord(
        meta=_branch_rec(2, "text").meta.with_tombstone(), payload={}
    )
    inputs = [
        _branch_rec(0, "text"),
        Engine._make_flush_sentinel(0, boundary_cid=1),
        _branch_rec(1, "chat"),
        dropped,
        Engine._make_source_exhausted_sentinel(0, 0),
        _branch_rec(3, "image"),
    ]

    out = list(runner.run(iter(inputs)))

    assert _shape(out) == [
        (0, ()),
        ("flush",),
        (1, ()),
        ("tombstone", 2),
        ("eod",),
        (3, ()),
    ]
    assert sorted(heard) == [
        ("chat", ("eod",)),
        ("chat", ("flush",)),
        ("text", ("eod",)),
        ("text", ("flush",)),
    ]


def test_process_runner_routes_records_that_u_tagged_in_an_earlier_stage(
    processes: MakeProcesses,
) -> None:
    # U's workers tag its records in their own process; the tags come back
    # with the records and carry them into the next stage, which routes on
    # them.
    first, second = _split_stages()
    u_runner = processes(first, stage_output_mode="microbatches")

    tagged = list(u_runner.run(iter(_branch_recs(["chat", "text", "text"]))))
    tags = [record.meta.tags[BRANCH_TAG] for record in _records(tagged)]
    assert tags == [1, 0, 0]
    # U alone still takes the single-op fast path, which tags too.
    assert u_runner._single_op_direct_ipc

    out = list(processes(second).run(iter(tagged)))

    assert _paths(out) == [
        (0, ("u", "j")),
        (1, ("u", "text", "j")),
        (2, ("u", "text", "j")),
    ]


def test_process_runner_keeps_the_microbatches_of_records_tagged_earlier(
    processes: MakeProcesses,
) -> None:
    # The second stage holds the text op only and ends at the merge; each
    # microbatch from U's stage is one group, so it comes out whole.
    first, second = _split_stages(j=False)
    tagged = list(
        processes(first, stage_output_mode="microbatches").run(
            iter(_branch_recs(["chat", "text", "text", "chat", "text"]))
        )
    )
    runner = processes(second, stage_output_mode="microbatches")

    out = list(runner.run(iter(tagged)))

    assert [len(batch) for batch in tagged] == [2, 2, 1]
    assert [[r.meta.chunk_offset for r in batch] for batch in out] == [
        [0, 1],
        [2, 3],
        [4],
    ]
    assert _paths(_records(out)) == [
        (0, ("u",)),
        (1, ("u", "text")),
        (2, ("u", "text")),
        (3, ("u",)),
        (4, ("u", "text")),
    ]
    # One op, but it runs behind a branch point, so not on the fast path.
    assert not runner._single_op_direct_ipc


def test_process_runner_closes_a_group_whose_branch_op_already_heard_a_notice(
    processes: MakeProcesses,
) -> None:
    # U ran in an earlier stage and passes on the same notice twice. The
    # branch op skips the second, which gives no batch, and the group still
    # completes.
    _, second = _split_stages()
    notice = Engine._make_source_exhausted_sentinel(0, 0)
    tagged = [
        _branch_rec(0, "text"),
        notice,
        _branch_rec(1, "chat"),
        notice,
        _branch_rec(2, "text"),
    ]
    tagged[0].meta.tags[BRANCH_TAG] = 0
    tagged[2].meta.tags[BRANCH_TAG] = 1
    tagged[4].meta.tags[BRANCH_TAG] = 0

    out = list(processes(second).run(iter([[record] for record in tagged])))

    # J has heard the notice too, so it passes on only the first.
    assert _shape(out) == [(0, ()), ("eod",), (1, ()), (2, ())]


def test_process_runner_runs_a_branch_point_whose_branches_are_all_passthrough(
    processes: MakeProcesses,
) -> None:
    stage = _branched_stage({"text": None, "chat": None}, j=_mark("j", max_batch=1))

    out = list(processes(stage).run(iter(_branch_recs(["chat", "text"]))))

    assert _paths(out) == [(0, ("u", "j")), (1, ("u", "j"))]


def test_process_runner_routes_a_stage_whose_branches_are_all_passthrough(
    processes: MakeProcesses,
) -> None:
    # U ran in an earlier stage and the merge ends this one, so no op runs
    # here, but the records still go through the branch point.
    first, second = _split_stages(j=False, text=False)
    tagged = list(
        processes(first, stage_output_mode="microbatches").run(
            iter(_branch_recs(["chat", "text"]))
        )
    )

    out = list(processes(second).run(iter(tagged)))

    assert _paths(out) == [(0, ("u",)), (1, ("u",))]
    assert all(BRANCH_TAG not in record.meta.tags for record in out)


def test_process_runner_routes_records_whose_payloads_stay_in_shared_memory(
    processes: MakeProcesses, monkeypatch: pytest.MonkeyPatch
) -> None:
    # U's tensors come back in shared memory. The pump routes each record by
    # its tag without decoding its payload, and the payload reaches the
    # branch op and the stage output intact.
    stage = _branched_stage(
        {"text": _mark("text"), "chat": None}, u=MapTransform(_with_tensor)
    )
    policy = shm_coalesce.PayloadMemoryPolicy(
        min_item_bytes=0, min_new_allocation_bytes=0, min_forward_bytes=0
    )
    runner = processes(stage, memory_policy=policy)
    routed: list[tuple[bool, int]] = []
    route = runner._route

    def spy(point: Any, items: Sequence[SampleRecord], context: Any) -> None:
        for record in items:
            lazy = isinstance(record.payload, LazyPayload)
            routed.append((lazy, record.meta.tags[BRANCH_TAG]))
        route(point, items, context)

    monkeypatch.setattr(runner, "_route", spy)

    out = list(runner.run(iter(_branch_recs(["text", "chat", "text", "chat"]))))

    assert routed == [(True, 0), (True, 1), (True, 0), (True, 1)]
    assert _paths(out) == [
        (0, ("u", "text")),
        (1, ("u",)),
        (2, ("u", "text")),
        (3, ("u",)),
    ]
    for record in out:
        offset = record.meta.chunk_offset
        assert torch.equal(record.payload["data"], torch.full((256,), offset))


def test_process_runner_fails_when_the_router_fails_in_u_s_worker(
    processes: MakeProcesses,
) -> None:
    runner = processes(_branched_stage({"text": _mark("text"), "chat": None}))

    with pytest.raises(WorkerCrashed, match="the router of split0 failed on record"):
        list(runner.run(iter(_branch_recs(["text", "video"]))))


def test_process_runner_drops_open_groups_when_a_branch_op_fails(
    processes: MakeProcesses,
) -> None:
    runner = processes(_failing_stage())

    with pytest.raises(WorkerCrashed, match="branch op failed"):
        list(runner.run(iter(_branch_recs(["text", "chat"]))))

    (point,) = runner._points
    assert point.aggregator.open_groups == 0


def test_process_runner_drops_open_groups_when_a_pump_raises(
    processes: MakeProcesses,
) -> None:
    # U routes both records and stops before the branch op returns. The op's
    # first result is not record-local, so the merge raises on the op's pump,
    # which then sends no stop; the second group must still be dropped.
    runner = processes(
        _branched_stage({"text": _Stray(), "chat": None}, u=_mark("u", max_batch=1))
    )

    with pytest.raises(RuntimeError, match="branch ops must be record-local"):
        list(runner.run(iter(_branch_recs(["text", "text"]))))

    (point,) = runner._points
    assert point.aggregator.open_groups == 0


class _FullFor:
    """A task queue that reports itself full for ``seconds``, then takes puts."""

    def __init__(self, inner: Any, seconds: float) -> None:
        self._inner = inner
        self._until = time.monotonic() + seconds
        self.full = 0

    def put(self, item: Any, timeout: float | None = None) -> None:
        if time.monotonic() < self._until:
            self.full += 1
            time.sleep(timeout or 0)
            raise queue.Full
        self._inner.put(item, timeout=timeout)


@pytest.mark.timeout(60)
def test_process_runner_fails_on_a_merge_error_met_while_a_task_queue_is_full(
    processes: MakeProcesses, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The branch op's second batch finds its task queue full, so its pump
    # drains results while it retries the put, and meets the op's first
    # result there: a record that is none of its inputs. The merge error
    # must fail the run from there too, and the open groups must be dropped.
    runner = processes(
        _branched_stage({"text": _Stray(), "chat": None}, u=_mark("u", max_batch=1))
    )
    (point,) = runner._points
    text = point.heads["text"]
    send = runner._send_command
    full: list[_FullFor] = []

    def send_command(queue_: Any, command: Any, **kwargs: Any) -> None:
        if kwargs.get("state") is text and command.kind == "batch" and command.seq:
            full.append(_FullFor(queue_, seconds=10))
            queue_ = full[-1]
        send(queue_, command, **kwargs)

    monkeypatch.setattr(runner, "_send_command", send_command)

    with pytest.raises(RuntimeError, match="branch ops must be record-local") as caught:
        list(runner.run(iter(_branch_recs(["text", "text"]))))

    assert full and full[0].full
    assert "_send_command" in {entry.name for entry in caught.traceback}
    assert point.aggregator.open_groups == 0


@pytest.mark.timeout(60)
def test_process_runner_holds_u_back_while_a_branch_op_holds_a_group(
    processes: MakeProcesses, tmp_path: Path
) -> None:
    # The second record waits in its branch op and every other one takes the
    # passthrough branch. The merge holds at most a window of groups, so U
    # stops taking input until the held record is let go.
    release = tmp_path / "release"
    kinds = ["other", "held"] + ["other"] * 198
    taken: list[int] = []

    def upstream() -> Iterator[SampleRecord]:
        for record in _branch_recs(kinds):
            taken.append(record.meta.chunk_offset)
            yield record

    runner = processes(_held_stage(release), queue_capacity=1)
    out: list[Any] = []
    consumer = threading.Thread(target=lambda: out.extend(runner.run(upstream())))
    consumer.start()
    # The first record comes out once the workers are up; then U fills the
    # window behind the held one, and stays there however long it waits.
    (point,) = runner._points
    deadline = time.monotonic() + 30
    while not out and time.monotonic() < deadline:
        time.sleep(0.01)
    while point.aggregator.open_groups < point.window() and (
        time.monotonic() < deadline
    ):
        time.sleep(0.01)
    time.sleep(0.5)
    taken_while_held = len(taken)
    open_while_held = point.aggregator.open_groups
    release.touch()
    consumer.join(20)

    assert not consumer.is_alive()
    assert open_while_held == point.window()
    # The window, plus what U's queues, workers and pending results hold.
    assert taken_while_held < 30
    assert _paths(out) == [(0, ("u",)), (1, ("u", "held"))] + [
        (i, ("u",)) for i in range(2, 200)
    ]


@pytest.mark.timeout(60)
def test_process_runner_closes_cleanly_while_u_waits_for_room(
    processes: MakeProcesses, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    release = tmp_path / "release"
    runner = processes(_held_stage(release), queue_capacity=1)
    contexts = _remember_contexts(runner, monkeypatch)
    stream = runner.run(iter(_branch_recs(["other", "held"] + ["other"] * 198)))
    first = next(stream)
    # U fills the window behind the held record, then waits for room.
    (point,) = runner._points
    deadline = time.monotonic() + 30
    while point.aggregator.open_groups < point.window() and (
        time.monotonic() < deadline
    ):
        time.sleep(0.01)
    assert point.aggregator.open_groups == point.window()

    closer = threading.Thread(target=stream.close)
    closer.start()
    time.sleep(0.1)
    release.touch()
    closer.join(20)

    assert not closer.is_alive()
    assert _paths([first]) == [(0, ("u",))]
    (context,) = contexts
    assert _run_error(context) is None
    assert not any(pump.is_alive() for pump in context.pumps)


@pytest.mark.parametrize("deterministic", [True, False])
def test_process_runner_runs_each_branch_s_ops_in_order(
    processes: MakeProcesses, deterministic: bool
) -> None:
    out = list(
        processes(_chained_stage(), deterministic=deterministic).run(
            iter(_branch_recs(_CHAINED_KINDS))
        )
    )

    if deterministic:
        assert _shape(out) == _CHAINED_SHAPE
        assert _paths(r for r in out if not r.meta.tombstone) == _chained_paths()
    else:
        assert sorted(_shape(out), key=repr) == sorted(_CHAINED_SHAPE, key=repr)
        data = [r for r in out if not r.meta.tombstone]
        assert sorted(_paths(data)) == _chained_paths()


def test_process_runner_passes_each_sentinel_through_every_op_of_a_branch(
    processes: MakeProcesses, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _branched_stage(
        {"text": [_mark("text1"), _mark("text2")], "chat": None},
        u=_mark("u", max_batch=1),
    )
    runner = processes(stage)
    # The runner clears its ops' notices when its workers stop, so note the
    # sentinels each branch op takes instead.
    heard: list[tuple[str, tuple[Any, ...]]] = []
    take_slice = runner._take_slice

    def spy(state: Any, piece: Any, context: Any) -> Any:
        for record in piece.records:
            if record.meta.is_sentinel and not record.meta.tombstone:
                heard.append((state.node.name, *_shape([record])))
        return take_slice(state, piece, context)

    monkeypatch.setattr(runner, "_take_slice", spy)
    inputs = [
        _branch_rec(0, "text"),
        Engine._make_flush_sentinel(0, boundary_cid=1),
        _branch_rec(1, "chat"),
        Engine._make_source_exhausted_sentinel(0, 0),
        _branch_rec(2, "text"),
    ]

    out = list(runner.run(iter(inputs)))

    assert _shape(out) == [(0, ()), ("flush",), (1, ()), ("eod",), (2, ())]
    assert _paths(r for r in out if not r.meta.is_sentinel) == [
        (0, ("u", "text1", "text2")),
        (1, ("u",)),
        (2, ("u", "text1", "text2")),
    ]
    assert sorted(heard) == [
        ("text_0", ("eod",)),
        ("text_0", ("flush",)),
        ("text_1", ("eod",)),
        ("text_1", ("flush",)),
    ]


def test_process_runner_drops_open_groups_when_a_later_op_of_a_branch_fails(
    processes: MakeProcesses,
) -> None:
    runner = processes(_failing_stage(chained=True))

    with pytest.raises(WorkerCrashed, match="branch op failed"):
        list(runner.run(iter(_branch_recs(["text", "chat"]))))

    (point,) = runner._points
    assert point.aggregator.open_groups == 0


def test_process_runner_lets_go_of_a_group_an_op_failed_partway_through(
    processes: MakeProcesses,
) -> None:
    runner = processes(_failing_midway_stage())

    with pytest.raises(WorkerCrashed, match="branch op failed"):
        list(runner.run(iter(_branch_recs(["text"] * 4))))

    (point,) = runner._points
    assert point.aggregator.open_groups == 0
    assert _unreleased(point) == {}


@pytest.mark.timeout(60)
def test_process_runner_keeps_records_in_order_when_one_rare_branch_is_slow(
    processes: MakeProcesses,
) -> None:
    # Queues of one: U waits on the rare branch whenever it routes there,
    # while the common branch races ahead and its parts wait in the merge.
    def slow(payload: dict[str, Any]) -> dict[str, Any]:
        time.sleep(0.02)
        return {**payload, "path": (*payload["path"], "rare")}

    stage = _branched_stage(
        {"common": _mark("common", max_batch=1), "rare": MapTransform(slow)},
        u=_mark("u", max_batch=4),
        j=_mark("j", max_batch=1),
    )
    kinds = ["rare" if i % 50 == 7 else "common" for i in range(400)]

    out = list(processes(stage, queue_capacity=1).run(iter(_branch_recs(kinds))))

    assert _paths(out) == [(i, ("u", kind, "j")) for i, kind in enumerate(kinds)]


@pytest.mark.timeout(60)
def test_process_runner_ends_a_branched_run_closed_early_without_an_error(
    processes: MakeProcesses, monkeypatch: pytest.MonkeyPatch
) -> None:
    def endless() -> Iterator[SampleRecord]:
        offset = 0
        while True:
            yield _branch_rec(offset, "text" if offset % 3 else "chat")
            offset += 1

    runner = processes(
        _branched_stage(
            {"text": _mark("text", max_batch=1), "chat": None},
            u=_mark("u", max_batch=2),
        )
    )
    contexts = _remember_contexts(runner, monkeypatch)
    stream = runner.run(endless())
    first = [next(stream) for _ in range(3)]
    stream.close()

    assert _paths(first) == [(0, ("u",)), (1, ("u", "text")), (2, ("u", "text"))]
    (context,) = contexts
    # Groups still open when the run stopped are dropped, not reported as
    # missing parts.
    assert _run_error(context) is None
    assert not any(pump.is_alive() for pump in context.pumps)


@pytest.mark.timeout(90)
def test_process_runner_without_determinism_closes_a_group_whose_batch_ran_out_of_retries(
    processes: MakeProcesses,
) -> None:
    # Record 3 kills every worker of its branch op. Without determinism its
    # batch is dropped once its retries run out, as in a chain, and the
    # branch op still reports it, with a tombstone for the record, so its
    # group closes and the run goes on.
    stage = _branched_stage(
        {"text": MapTransform(_crash_on_three, max_batch=1), "chat": None},
        u=_mark("u", max_batch=1),
        parallelism=1,
    )
    kinds = ["text", "chat", "text", "text", "chat", "text"]
    runner = processes(stage, deterministic=False, max_worker_retries=1)

    out = list(runner.run(iter(_branch_recs(kinds))))

    assert sorted(_paths(r for r in out if not r.meta.tombstone)) == [
        (0, ("u", "text")),
        (1, ("u",)),
        (2, ("u", "text")),
        (4, ("u",)),
        (5, ("u", "text")),
    ]
    # The dropped record becomes a tombstone, so its chunk can be released.
    assert [r.meta.chunk_offset for r in out if r.meta.tombstone] == [3]


def _crash_on_three_then_once_more(crashes: Path) -> Callable[..., dict[str, Any]]:
    """Kill the worker on record 3, and once more after record 3 killed two."""

    def crash(payload: dict[str, Any]) -> dict[str, Any]:
        on_three = sorted(crashes.glob("three-*"))
        if payload["id"] == 3:
            (crashes / f"three-{len(on_three)}").touch()
            _segfault_self()
        if len(on_three) >= 2 and not (crashes / "once-more").exists():
            (crashes / "once-more").touch()
            _segfault_self()
        return {**payload, "path": (*payload["path"], "text")}

    return crash


@pytest.mark.timeout(120)
@pytest.mark.parametrize("lost", [False, True], ids=["kept", "lost"])
def test_process_runner_posts_a_dropped_branch_batch_again_when_a_worker_dies(
    processes: MakeProcesses,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    lost: bool,
) -> None:
    # Record 3's batch is dropped once its retries run out, then another
    # worker dies. With one worker, the watchdog replaces the result queue on
    # that death, and the dropped batch's result may still be in the old one
    # ("lost"). The watchdog posts it again instead of running the batch
    # again, and the pump takes it once.
    crashes = tmp_path / "crashes"
    crashes.mkdir()
    stage = _branched_stage(
        {
            "text": MapTransform(_crash_on_three_then_once_more(crashes), max_batch=1),
            "chat": None,
        },
        u=_mark("u", max_batch=1),
        parallelism=1,
    )
    runner = processes(stage, deterministic=False, max_worker_retries=1)
    posted: list[int] = []
    if lost:
        post = runner._post_dropped_branch_batch

        def lose_the_first(state: Any, seq: int) -> None:
            posted.append(seq)
            if len(posted) > 1:
                post(state, seq)

        monkeypatch.setattr(runner, "_post_dropped_branch_batch", lose_the_first)
    out: list[Any] = []
    consumer = threading.Thread(
        target=lambda: out.extend(runner.run(iter(_branch_recs(["text"] * 24)))),
        daemon=True,
    )
    consumer.start()
    consumer.join(60)

    assert not consumer.is_alive(), "the merge still waits for the dropped batch"
    assert (crashes / "once-more").exists()
    if lost:
        assert len(posted) > 1 and set(posted) == {posted[0]}
    assert sorted(_paths(r for r in out if not r.meta.tombstone)) == [
        (i, ("u", "text")) for i in range(24) if i != 3
    ]
    assert [r.meta.chunk_offset for r in out if r.meta.tombstone] == [3]


@pytest.mark.timeout(120)
@pytest.mark.parametrize("flush", [False, True], ids=["end", "flush"])
def test_process_runner_puts_a_held_record_where_the_input_that_released_it_was(
    processes: MakeProcesses, flush: bool
) -> None:
    out = list(processes(_ab_stage()).run(iter(_ab_inputs(flush=flush))))

    assert _names(out) == _AB_NAMES + (["F"] if flush else [])


@pytest.mark.timeout(120)
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("holding", list(_HOLDING_OPS))
def test_process_runner_runs_a_branch_that_holds_records_as_one_op_would(
    processes: MakeProcesses, holding: str, deterministic: bool
) -> None:
    make = _HOLDING_OPS[holding]
    reference = processes(_held_reference_stage(make()))
    expected = list(reference.run(iter(_held_chain_inputs())))
    runner = processes(
        _held_chain_stage(make(), parallelism=3), deterministic=deterministic
    )

    out = list(runner.run(iter(_held_chain_inputs())))

    if deterministic:
        assert _held_record_list(out) == _held_record_list(expected)
    else:
        assert _closed(out) == _closed(expected)
    (point,) = runner._points
    assert point.aggregator.open_groups == 0
    assert _unreleased(point) == {}


@pytest.mark.timeout(120)
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("after", list(_AFTER_OPS))
def test_process_runner_runs_the_ops_after_a_holding_op_as_one_chain_would(
    processes: MakeProcesses, after: str, deterministic: bool
) -> None:
    make, then = _HOLDING_OPS["pack"], _AFTER_OPS[after]
    reference = processes(_held_reference_stage(make(), after=then()))
    expected = list(reference.run(iter(_held_chain_inputs())))
    runner = processes(
        _held_chain_stage(make(), after=then(), parallelism=3),
        deterministic=deterministic,
    )

    out = list(runner.run(iter(_held_chain_inputs())))

    if deterministic:
        assert _held_record_list(out) == _held_record_list(expected)
    else:
        assert _closers(out) == _closers(expected)
    (point,) = runner._points
    assert point.aggregator.open_groups == 0
    assert _unreleased(point) == {}


@pytest.mark.timeout(120)
@pytest.mark.parametrize("max_batch", [1, 2])
def test_process_runner_runs_a_close_flush_from_several_lanes_in_input_order(
    processes: MakeProcesses, max_batch: int
) -> None:
    expected = list(
        processes(_close_lanes_reference(max_batch)).run(iter(_close_lanes_inputs()))
    )
    runner = processes(_close_lanes_stage(max_batch, parallelism=2))

    out = list(runner.run(iter(_close_lanes_inputs())))

    assert [record.meta.lane_id for record in out] == _CLOSE_LANES
    assert _held_record_list(out) == _held_record_list(expected)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("children", [False, True], ids=["last", "children-after"])
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("algorithm", list(_WINDOW_NAMES))
def test_process_runner_sends_out_what_a_branch_holds_before_a_flush_and_at_the_end(
    processes: MakeProcesses,
    monkeypatch: pytest.MonkeyPatch,
    algorithm: str,
    deterministic: bool,
    children: bool,
) -> None:
    # One group open at a time, and b0 and b5 are slow.
    monkeypatch.setattr(_BranchPoint, "window", lambda self: 1)
    first, second = _window_stages(algorithm, children=children)
    tagged = processes(first, stage_output_mode="microbatches").run(
        iter(_window_inputs())
    )

    out = list(processes(second, deterministic=deterministic).run(tagged))

    _assert_window_names(
        _names(out), algorithm, deterministic=deterministic, children=children
    )


@pytest.mark.timeout(120)
@pytest.mark.parametrize(("holds", "plan"), _MODE_MISMATCHES)
def test_process_runner_refuses_a_branch_op_whose_accumulator_disagrees_with_the_plan(
    processes: MakeProcesses, holds: Literal["at_plan", "at_run"], plan: str
) -> None:
    with pytest.raises(
        RuntimeError,
        match=rf"branch op 'a': the plan says it {plan}, but .*_holds_per_lane the "
        r"same at plan time",
    ):
        processes(_mode_stage(Hold(2, holds=holds)))


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "after_holding", [False, True], ids=["alone", "after-holding-op"]
)
def test_process_runner_refuses_a_branch_op_that_merges_inputs_it_claims_to_keep_apart(
    processes: MakeProcesses, after_holding: bool
) -> None:
    stage = _merged_stage(after_holding=after_holding)

    with pytest.raises(RuntimeError, match="branch ops must be record-local"):
        list(processes(stage).run(iter(_ab_inputs(flush=False))))
