import logging
import queue
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pytest

from tests.helpers.holding import Hold
from tests.zephon._internal.runners._branch_helpers import (
    _AB_NAMES,
    _AFTER_OPS,
    _CHAINED_KINDS,
    _CHAINED_SHAPE,
    _CHILDREN_NAMES,
    _CLOSE_LANES,
    _HOLDING_OPS,
    _MODE_MISMATCHES,
    _REBUILT_REFUSED,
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
    _children_stage,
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
    _HoldsOnce,
    _mark,
    _merged_stage,
    _mode_stage,
    _names,
    _Nothing,
    _packable,
    _paths,
    _records,
    _remember_contexts,
    _Same,
    _shape,
    _split_stages,
    _Stray,
    _texts_from,
    _Twice,
    _unreleased,
    _window_inputs,
    _window_stages,
)
from tests.zephon._internal.runners._helpers import (
    _assert_close_waits_for_operator_execution,
    _ctx_services,
    _extract_values,
    _fails_once_stage,
    _mk_record,
    _mk_records,
    _probe_stage,
    _resource_stage,
    _ResourceOp,
)
from zephon._internal.engine import Engine
from zephon._internal.graph import Node, Stage
from zephon._internal.ops.batch import Batch
from zephon._internal.ops.delay import DelayById
from zephon._internal.ops.map_transform import MapTransform
from zephon._internal.ops.pack_sequences import PackSequences
from zephon._internal.runners.base import StageRunnerBase
from zephon._internal.runners.branching import BRANCH_TAG
from zephon._internal.runners.concurrent import RunnerResult, _BranchPoint
from zephon._internal.runners.threads import ThreadStageRunner
from zephon.observability.config import ExecutionTrackingMode
from zephon.observability.stats import NodeMetricsDelta
from zephon.ops.accumulators import Accumulator, PassthroughAccumulator
from zephon.ops.base import BaseOp, StageInfo
from zephon.ops.traits import OpTraits
from zephon.types import SampleBatch, SampleMeta, SampleRecord


def _collect(runner: ThreadStageRunner, data: list[int]) -> list[int]:
    records = _mk_records(data)
    out_records = list(runner.run(iter(records)))
    return _extract_values(out_records)


def test_runner_emits_in_input_order_when_deterministic() -> None:
    # Build a single-stage plan with a delay op that will reorder completions
    op = DelayById(max_delay_ms=2.0)
    node = Node(name="delay", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")

    data = list(range(100))

    # Deterministic: outputs must match the input order exactly
    det_runner = ThreadStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=8,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    out_det = _collect(det_runner, data)
    assert out_det == data

    # Non-deterministic: should still be a permutation; may equal by chance
    nondet_runner = ThreadStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=8,
        deterministic=False,
        stage_output_mode="stream_items",
    )
    out_nondet = _collect(nondet_runner, data)
    assert sorted(out_nondet) == sorted(data)


@pytest.mark.timeout(60)
def test_thread_runner_runs_afresh_after_a_failed_run(tmp_path: Path) -> None:
    # The failed run leaves seqs it never released and input it never read;
    # the next run must not wait for those seqs or read that input.
    runner = ThreadStageRunner(
        _fails_once_stage(tmp_path / "failed"),
        _ctx_services(),
        max_workers=4,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    data = list(range(40))
    try:
        with pytest.raises(ValueError, match="op failed once"):
            _collect(runner, data)

        assert _collect(runner, data) == data
    finally:
        runner.close()


def test_thread_op_state_drops_results_no_pump_handled_when_a_run_starts() -> None:
    # A pump that raised stops reading its result queue.
    runner = ThreadStageRunner(
        _probe_stage("probe"),
        _ctx_services(),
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
        state.result_queue.put(left)
        state._local_results.append(left)
        state.input_queue.put(_mk_records([4]))

        state.start_run()

        assert (state.next_seq, state.emit_seq) == (0, 0)
        assert not state.pending_results
        assert state.result_queue.empty()
        assert not state._local_results
        assert state.input_queue.empty()
    finally:
        runner.close()


def test_run_one_returns_through_single_op_stage() -> None:
    # Single-op stage: DelayById is identity on payloads; run_one should pass through
    op = DelayById(max_delay_ms=0.0)
    node = Node(name="delay", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")

    runner = ThreadStageRunner(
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


def test_set_parallelism_errors_and_adjustments() -> None:
    op = DelayById(max_delay_ms=0.0)
    node = Node(name="delay", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")
    runner = ThreadStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=4,
        deterministic=True,
        stage_output_mode="stream_items",
    )

    # Invalid op index raises
    try:
        runner.set_parallelism(-1, 2)
        assert False, "expected IndexError"
    except IndexError:
        pass
    try:
        runner.set_parallelism(99, 2)
        assert False, "expected IndexError"
    except IndexError:
        pass

    # Grow then shrink while idle should succeed
    runner.set_parallelism(0, 3)
    runner.set_parallelism(0, 1)


def test_prefetching_stage_iterator_close_is_clean() -> None:
    # With prefetch_capacity > 0 we wrap with buffered_iterable; closing early must be clean
    op = DelayById(max_delay_ms=0.0)
    node = Node(name="delay", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")
    runner = ThreadStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=2,
        deterministic=True,
        prefetch_capacity=4,
        stage_output_mode="stream_items",
    )

    it = runner.run(iter(_mk_records(range(100))))
    # pull a few then close early
    got_records: list[SampleRecord] = []
    for _ in range(5):
        got_records.append(next(it))
    assert _extract_values(got_records) == list(range(5))
    # Explicitly close iterator; should not raise or hang
    if hasattr(it, "close"):
        it.close()  # type: ignore[call-arg]


def test_shutdown_during_input_wait_flushes_without_warning(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation during a queue read must still flush, but without a warning."""
    op = PackSequences(max_length=4, algorithm="wrap", tokens_field="input_ids")
    stage = Stage(
        name="packing",
        nodes=[Node(name="pack", op=op)],
        placement="auto",
        break_reason="test",
    )
    runner = ThreadStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
    )
    state = runner.ops[0]
    context = runner._create_context()
    state.input_queue.put(
        [SampleRecord(meta=_mk_record(0).meta, payload={"input_ids": [1, 2, 3]})]
    )

    def receive_after_cancellation(q: Any, timeout: float) -> Any:
        # Simulate shutdown and the feeder's stop token arriving during the read.
        assert q is state.input_queue
        assert state.accumulator_impl.has_pending_data()
        context.stop_event.set()
        return context.stop_token

    monkeypatch.setattr(runner, "_queue_get", receive_after_cancellation)
    try:
        with caplog.at_level(
            logging.DEBUG, logger="zephon._internal.ops.pack_sequences"
        ):
            runner._operator_loop(0, context)
        assert context.error is None
        assert not state.accumulator_impl.has_pending_data()
    finally:
        runner.close()

    tail_logs = [r for r in caplog.records if "trailing token" in r.getMessage()]
    assert len(tail_logs) == 1
    assert tail_logs[0].levelno == logging.DEBUG
    assert "emitted 1 tombstone(s)" in tail_logs[0].getMessage()


def test_passthrough_stage_forwards_stream() -> None:
    # Empty stage (no ops) must pass through stream elements
    stage = Stage(name="empty", nodes=[], placement="auto", break_reason="test")
    runner = ThreadStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=2,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    data = _mk_records(range(10))
    out = list(runner.run(iter(data)))
    assert out == data


@dataclass
class _IdentityOp(BaseOp):
    """Simple identity operator used for observability tests."""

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


def test_thread_runner_emits_metrics_deltas_when_callback_provided() -> None:
    op = _IdentityOp()
    node = Node(name="identity", op=op)
    stage = Stage(name="stage0", nodes=[node], placement="auto", break_reason="test")

    captured: list[NodeMetricsDelta] = []

    runner = ThreadStageRunner(
        stage,
        ctx_services=_ctx_services({"record_node_metrics": captured.append}),
        max_workers=2,
        deterministic=True,
        stage_index=7,
        tracking_mode=ExecutionTrackingMode.NODES,
        stage_output_mode="stream_items",
    )

    data = _mk_records(range(6))
    out = list(runner.run(iter(data)))
    assert out == data

    assert captured, "expected at least one metrics delta"
    produced = sum(delta.produced_elements for delta in captured)
    consumed = sum(delta.consumed_elements for delta in captured)
    assert produced == len(data)
    assert consumed == len(data)
    assert all(delta.stage_index == 7 for delta in captured)
    assert all(delta.stage_name == "stage0" for delta in captured)


def test_thread_runner_emits_microbatches_and_accepts_batch_input() -> None:
    op = _IdentityOp()
    node = Node(name="identity", op=op)
    stage = Stage(name="stage1", nodes=[node], placement="auto", break_reason="test")

    runner = ThreadStageRunner(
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


def test_thread_runner_close_hard() -> None:
    """close(hard=True) should tear down quickly without hanging."""
    op = DelayById(max_delay_ms=0.0)
    node = Node(name="delay", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")

    runner = ThreadStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=4,
        deterministic=True,
        stage_output_mode="stream_items",
    )
    data = list(range(20))
    assert _collect(runner, data) == data
    runner.close(hard=True)


def test_thread_runner_close_hard_with_inflight() -> None:
    """Hard close during iteration should not hang or raise."""
    op = DelayById(max_delay_ms=5.0)
    node = Node(name="slow", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")

    runner = ThreadStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=4,
        deterministic=False,
        stage_output_mode="stream_items",
    )
    iterator = runner.run(iter(_mk_records(range(50))))
    # Consume a few items to get workers busy
    for _ in range(3):
        try:
            next(iterator)
        except StopIteration:
            break
    runner.close(hard=True)


def test_thread_runner_stream_mode_flattens_microbatch_input() -> None:
    op = _IdentityOp()
    node = Node(name="identity", op=op)
    stage = Stage(name="stage2", nodes=[node], placement="auto", break_reason="test")

    runner = ThreadStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=2,
        deterministic=True,
        stage_output_mode="stream_items",
    )

    microbatch = _mk_records(range(5))
    out = list(runner.run(iter([microbatch])))
    assert out == microbatch


# ---------------------------------------------------------------------------
# Sentinel bypass in thread runner
# ---------------------------------------------------------------------------


def test_thread_sentinel_bypass_accumulator_and_process_many() -> None:
    """Sentinels bypass accumulator and process_many in the thread runner.

    The Batch operator with microbatch_size=3 buffers regular records in its
    accumulator and wraps them into SampleBatch via process_many.  Sentinels
    (tombstones) must not be buffered or wrapped — they should pass through
    unchanged, just like in the inline runner.
    """
    op = Batch(3)
    node = Node(name="batch", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")

    runner = ThreadStageRunner(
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

    # The tombstone must appear as a bare SampleRecord (not inside a SampleBatch).
    tombstones_out = [
        item for item in out if isinstance(item, SampleRecord) and item.meta.tombstone
    ]
    assert len(tombstones_out) == 1
    assert tombstones_out[0] is tomb

    # The 6 regular records should be batched into SampleBatches.
    batches_out = [item for item in out if isinstance(item, SampleBatch)]
    total_regular = sum(len(b.records) for b in batches_out)
    assert total_regular == 6


# ---------------------------------------------------------------------------
# Sentinel deadlock on full result_queue
# ---------------------------------------------------------------------------


def test_thread_sentinel_does_not_deadlock_on_full_result_queue() -> None:
    """Sentinel scheduling must not block when the result_queue is full.

    Bug: ThreadStageRunner._schedule_batch puts sentinel results directly
    into result_queue via _put_result.  The pump thread is the only thread
    that drains result_queue (via _drain_results).  If the queue is already
    full (e.g. a worker completed between drain and sentinel scheduling),
    _put_result blocks → pump can never drain → self-deadlock.

    The fix stashes sentinel results in _local_results (a plain list) that
    _post_schedule_batch drains inline on the pump thread.
    """
    op = _IdentityOp()
    node = Node(name="identity", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")

    runner = ThreadStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        queue_capacity=1,
        stage_output_mode="stream_items",
    )

    state = runner.ops[0]
    context = runner._create_context()

    # Pre-fill result_queue to capacity.  This simulates a worker whose
    # done_callback put a result into result_queue between the pump's
    # _drain_results and the sentinel's _schedule_batch.
    dummy = RunnerResult(
        seq=0,
        payload=[],
        wait_ns=0,
        consumed_elements=0,
        consumed_bytes=0,
        queue_depth_snapshot=-1,
        proc_ns=0,
        collect_metrics=False,
    )
    state.result_queue.put(dummy)
    state.next_seq = 1  # dummy consumed seq 0

    tomb_meta = SampleMeta(sample_id=(0, 0, 0), lane_id=0, chunk_id=0).with_tombstone(
        True
    )
    sentinel = SampleRecord(meta=tomb_meta, payload={})

    # Schedule sentinel in a helper thread so we can detect blocking.
    completed = threading.Event()

    def schedule() -> None:
        runner._schedule_batch(state, [sentinel], wait_ns=0, context=context)
        completed.set()

    t = threading.Thread(target=schedule, daemon=True)
    t.start()
    t.join(timeout=2.0)

    deadlocked = not completed.is_set()

    # Cleanup: unblock the stuck thread by draining result_queue.
    if deadlocked:
        try:
            state.result_queue.get_nowait()
        except queue.Empty:
            pass
        t.join(timeout=1.0)

    assert not deadlocked, (
        "Sentinel scheduling deadlocked: _schedule_batch called _put_result "
        "on the pump thread while result_queue was full.  The pump thread is "
        "the only consumer of result_queue, so it blocked on itself."
    )


# ---------------------------------------------------------------------------
# Epoch floor protocol
# ---------------------------------------------------------------------------


def _rec_with_chunk(value: int, *, chunk_id: int) -> SampleRecord:
    meta = SampleMeta(
        sample_id=(0, 0, value),
        lane_id=0,
        chunk_id=chunk_id,
        chunk_offset=value,
    )
    return SampleRecord(meta=meta, payload={"value": value, "length": 1})


def test_thread_runner_epoch_floor() -> None:
    """ThreadStageRunner exposes the same epoch_floor() protocol as the base."""
    op = PackSequences(
        max_length=10, num_bins=2, length_fn=lambda r: r.payload["length"]
    )
    node = Node(name="pack", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")

    runner = ThreadStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
    )

    assert runner.epoch_floor() is None

    runner.ops[0].enqueue(
        [_rec_with_chunk(0, chunk_id=4), _rec_with_chunk(1, chunk_id=2)]
    )
    assert runner.epoch_floor() == 2

    runner.close()


# ---------------------------------------------------------------------------
# Sentinel deadlock on full result_queue
# ---------------------------------------------------------------------------


def _flush_sentinel(*, lane_id: int = 0, boundary_cid: int = 0) -> SampleRecord:
    """Create a flush sentinel record."""
    meta = SampleMeta(
        sample_id=(0, 0, 0),
        lane_id=lane_id,
        chunk_id=0,
        chunk_offset=0,
        tags={"_flush_sentinel": True, "_boundary_cid": boundary_cid},
    )
    return SampleRecord(meta=meta, payload={})


def test_thread_sentinel_does_not_deadlock_on_full_result_queue() -> None:
    """Sentinel scheduling must not block when the result_queue is full.

    Bug: ThreadStageRunner._schedule_batch puts sentinel results directly
    into result_queue via _put_result.  The pump thread is the only thread
    that drains result_queue (via _drain_results).  If the queue is already
    full (e.g. a worker completed between drain and sentinel scheduling),
    _put_result blocks → pump can never drain → self-deadlock.

    The process runner avoids this by stashing sentinel results in a local
    list (_local_results) handled inline by _post_schedule_batch.  The
    thread runner should use its equivalent mechanism (sync_result stash).
    """
    op = _IdentityOp()
    node = Node(name="identity", op=op)
    stage = Stage(name="s", nodes=[node], placement="auto", break_reason="test")

    runner = ThreadStageRunner(
        stage,
        ctx_services=_ctx_services(),
        max_workers=1,
        deterministic=True,
        queue_capacity=1,
        stage_output_mode="stream_items",
    )

    state = runner.ops[0]
    context = runner._create_context()

    # Pre-fill result_queue to capacity.  This simulates a worker whose
    # done_callback put a result into result_queue between the pump's
    # _drain_results and the sentinel's _schedule_batch.
    dummy = RunnerResult(
        seq=0,
        payload=[],
        wait_ns=0,
        consumed_elements=0,
        consumed_bytes=0,
        queue_depth_snapshot=-1,
        proc_ns=0,
        collect_metrics=False,
    )
    state.result_queue.put(dummy)
    state.next_seq = 1  # dummy consumed seq 0

    sentinel = _flush_sentinel()

    # Schedule sentinel in a helper thread so we can detect blocking.
    completed = threading.Event()

    def schedule() -> None:
        runner._schedule_batch(state, [sentinel], wait_ns=0, context=context)
        completed.set()

    t = threading.Thread(target=schedule, daemon=True)
    t.start()
    t.join(timeout=2.0)

    deadlocked = not completed.is_set()

    # Cleanup: unblock the stuck thread by draining result_queue.
    if deadlocked:
        try:
            state.result_queue.get_nowait()
        except queue.Empty:
            pass
        t.join(timeout=1.0)

    assert not deadlocked, (
        "Sentinel scheduling deadlocked: _schedule_batch called _put_result "
        "on the pump thread while result_queue was full.  The pump thread is "
        "the only consumer of result_queue, so it blocked on itself."
    )


def test_thread_runner_initial_and_grown_instances_share_stage_info() -> None:
    runner = ThreadStageRunner(
        _probe_stage("probe"),
        ctx_services=_ctx_services(),
        max_workers=2,
        deterministic=True,
        stage_index=5,
        stage_output_mode="stream_items",
    )
    try:
        expected = StageInfo(
            stage_index=5,
            stage_name="probe_stage",
            op_index=0,
            collect_stats=False,
            copies_mapped_arrays=False,
        )
        state = runner.ops[0]
        assert [inst.stage_info for inst in state.instances] == [expected]

        # Pool growth uses a separate setup path and must preserve placement.
        state.adjust_parallelism(2)
        assert [inst.stage_info for inst in state.instances] == [expected, expected]
    finally:
        runner.close()


@pytest.mark.parametrize("hard", [False, True])
def test_close_releases_operator_resources(tmp_path: Path, hard: bool) -> None:
    runner = ThreadStageRunner(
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
    assert len(list(tmp_path.glob("*.closed"))) == 1

    with pytest.raises(RuntimeError, match="Stage runner is closed"):
        runner.run_one(_mk_record(1))
    with pytest.raises(RuntimeError, match="Stage runner is closed"):
        list(runner.run(_mk_records([1])))
    with pytest.raises(RuntimeError, match="Stage runner is closed"):
        runner.set_parallelism(0, 2)


@pytest.mark.parametrize("hard", [False, True])
def test_close_waits_for_operator_execution(hard: bool) -> None:
    _assert_close_waits_for_operator_execution(ThreadStageRunner, hard=hard)


@pytest.mark.parametrize("pause_at", ["increment", "submit"])
@pytest.mark.parametrize("hard", [False, True])
def test_shutdown_rejects_racing_submission_and_releases_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pause_at: str, hard: bool
) -> None:
    runner = ThreadStageRunner(
        _resource_stage(_ResourceOp(tmp_path)), _ctx_services(), max_workers=1
    )
    state = runner.ops[0]
    context = runner._create_context()
    entered, proceed = threading.Event(), threading.Event()
    target = state.inflight if pause_at == "increment" else runner._executor
    original = getattr(target, pause_at)

    def paused(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        assert proceed.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(target, pause_at, paused)
    errors: list[BaseException] = []

    def submit() -> None:
        try:
            runner._schedule_batch(state, _mk_records([1]), wait_ns=0, context=context)
        except BaseException as exc:
            errors.append(exc)

    submitter = threading.Thread(target=submit, daemon=True)
    submitter.start()
    try:
        assert entered.wait(5)
        runner.close(hard=hard)
        # Before registration, shutdown can clean up immediately. A registered
        # submission must return its instance and decrement the count first.
        assert bool(list(tmp_path.glob("*.live"))) is (pause_at == "submit")
    finally:
        proceed.set()
        submitter.join(5)
        runner.close(hard=hard)
    assert not submitter.is_alive()
    assert not errors
    assert state.inflight.is_zero()
    assert not list(tmp_path.glob("*.live"))
    assert len(list(tmp_path.glob("*.closed"))) == 1


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("closing", [False, True])
def test_submit_failure_after_enqueue_keeps_instance_reserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[BaseException],
    closing: bool,
) -> None:
    release, ran = threading.Event(), threading.Event()

    class QueuedOp(_ResourceOp):
        def process_many(self, elems: list[Any]) -> list[Any]:
            result = super().process_many(elems)
            ran.set()
            return result

    runner = ThreadStageRunner(
        _resource_stage(QueuedOp(tmp_path)), _ctx_services(), max_workers=2
    )
    state = runner.ops[0]
    first = runner._executor.submit(release.wait, 5)
    error = error_type("thread start failed")

    def fail_start(_thread: threading.Thread) -> None:
        if closing:
            # Shutdown may become visible before the submit exception is handled.
            runner._closed = True
            runner._executor._shutdown = True
        raise error

    try:
        # The executor enqueues the batch before attempting to start worker two.
        with monkeypatch.context() as patch:
            patch.setattr(threading.Thread, "start", fail_start)
            with pytest.raises(error_type) as caught:
                runner._schedule_batch(
                    state, _mk_records([1]), wait_ns=0, context=runner._create_context()
                )
        assert caught.value is error
        assert not state.inflight.is_zero()
        assert state.try_acquire_instance() is None
        release.set()
        first.result(timeout=5)
        runner._executor.shutdown(wait=True)
        assert ran.is_set(), "an existing worker must still execute the queued batch"
        runner.close(hard=True)
        # No future was returned, so there is no completion callback to release it.
        assert list(tmp_path.glob("*.live"))
    finally:
        release.set()
        runner._executor.shutdown(wait=True)
        runner.close(hard=True)
        state.teardown()  # All executor work has stopped; the test can now clean up.


@pytest.mark.parametrize("interpreter", [False, True])
def test_shutdown_submission_rejection_returns_worker_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interpreter: bool
) -> None:
    from concurrent.futures import thread as futures_thread

    runner = ThreadStageRunner(
        _resource_stage(_ResourceOp(tmp_path)), _ctx_services(), max_workers=1
    )
    state = runner.ops[0]
    try:
        with monkeypatch.context() as patch:
            target = futures_thread if interpreter else runner._executor
            patch.setattr(target, "_shutdown", True)
            with pytest.raises(RuntimeError, match="cannot schedule new futures"):
                runner._schedule_batch(
                    state, _mk_records([1]), wait_ns=0, context=runner._create_context()
                )
        assert state.inflight.is_zero()
        instance = state.try_acquire_instance()
        assert instance is not None
        state.release_instance(instance)
    finally:
        runner.close()
    assert not list(tmp_path.glob("*.live"))


def test_hard_shutdown_cleanup_does_not_wait_for_result_backpressure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, proceed, closed, delivering, deliver = (
        threading.Event() for _ in range(5)
    )

    class BlockingOp(_ResourceOp):
        def process_many(self, elems: list[Any]) -> list[Any]:
            started.set()
            assert proceed.wait(5)
            return super().process_many(elems)

        def teardown(self) -> None:
            super().teardown()
            closed.set()

    runner = ThreadStageRunner(
        _resource_stage(BlockingOp(tmp_path)), _ctx_services(), max_workers=1
    )

    def block_delivery(*args: Any) -> None:
        delivering.set()
        assert deliver.wait(5)

    monkeypatch.setattr(runner, "_put_result", block_delivery)
    try:
        runner._schedule_batch(
            runner.ops[0], _mk_records([1]), wait_ns=0, context=runner._create_context()
        )
        assert started.wait(5)
        runner.close(hard=True)
        assert not closed.is_set()
        proceed.set()
        assert delivering.wait(5)
        assert closed.is_set(), "cleanup must precede potentially blocked delivery"
    finally:
        proceed.set()
        deliver.set()
        runner._executor.shutdown(wait=True)
        runner.close()
    assert not list(tmp_path.glob("*.live"))
    assert len(list(tmp_path.glob("*.closed"))) == 1


@pytest.mark.parametrize(
    ("tracking", "measure_bytes", "runner_cls", "expected"),
    [
        (ExecutionTrackingMode.NODES, None, "threads", False),
        (ExecutionTrackingMode.NODES, None, "process", True),
        (ExecutionTrackingMode.NODES, True, "threads", True),
        (ExecutionTrackingMode.NODES, False, "process", False),
        (ExecutionTrackingMode.STAGES, True, "threads", False),
    ],
)
def test_measure_bytes_resolution(
    tracking: ExecutionTrackingMode,
    measure_bytes: bool | None,
    runner_cls: str,
    expected: bool,
) -> None:
    from zephon._internal.runners.process import ProcessStageRunner

    cls = {"threads": ThreadStageRunner, "process": ProcessStageRunner}[runner_cls]
    assert cls.SHIPS_PAYLOADS is (runner_cls == "process")
    runner = cls.__new__(cls)
    StageRunnerBase.__init__(
        runner,
        Stage(name="s", nodes=[], placement="auto", break_reason="test"),
        _ctx_services(),
        1,
        tracking_mode=tracking,
        measure_bytes=measure_bytes,
    )
    assert runner._measure_bytes is expected


# ---------------------------------------------------------------------------
# Branch points
# ---------------------------------------------------------------------------

MakeThreads = Callable[..., ThreadStageRunner]


@pytest.fixture
def threads() -> Iterator[MakeThreads]:
    """Build thread runners for branched stages, and close them afterwards."""
    built: list[ThreadStageRunner] = []

    def make(stage: Stage, **kwargs: Any) -> ThreadStageRunner:
        kwargs.setdefault("stage_output_mode", "stream_items")
        kwargs.setdefault("deterministic", True)
        kwargs.setdefault("queue_capacity", 2)
        runner = ThreadStageRunner(stage, _ctx_services(), max_workers=4, **kwargs)
        built.append(runner)
        return runner

    yield make
    for runner in built:
        runner.close()


def _held_stage(release: threading.Event) -> Stage:
    """U, then a "held" branch op that waits for ``release``, or passthrough."""

    def held(payload: dict[str, Any]) -> dict[str, Any]:
        release.wait(10)
        return {**payload, "path": (*payload["path"], "held")}

    return _branched_stage(
        {"held": MapTransform(held), "other": None}, u=_mark("u", max_batch=1)
    )


def test_thread_runner_runs_each_record_through_only_its_branch_in_input_order(
    threads: MakeThreads,
) -> None:
    # U cuts three records per batch, so the last two leave only at the end.
    stage = _branched_stage(
        {"text": _mark("text"), "chat": _mark("chat", max_batch=1), "image": None},
        u=_mark("u", max_batch=3),
        j=_mark("j", max_batch=1),
    )
    kinds = ["text", "chat", "image", "text", "chat", "text", "image", "chat"]

    out = list(threads(stage).run(iter(_branch_recs(kinds))))

    assert _paths(out) == [(i, _VIA[kind]) for i, kind in enumerate(kinds)]
    assert all(BRANCH_TAG not in record.meta.tags for record in out)


@pytest.mark.parametrize("deterministic", [True, False])
def test_thread_runner_rebuilds_slices_cut_into_batches_that_finish_out_of_order(
    threads: MakeThreads, deterministic: bool
) -> None:
    # One batch of U is one group, and U waits for all eight records. Each
    # branch op cuts its slice into batches of one, and earlier records take
    # longer, so later batches finish first.
    # Without determinism their parts also reach the merge out of order.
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
        threads(stage, deterministic=deterministic).run(iter(_branch_recs(kinds)))
    )

    assert _paths(out) == [(i, _VIA[kind]) for i, kind in enumerate(kinds)]


def test_thread_runner_cuts_a_group_where_the_lane_changes_in_a_result_of_u(
    threads: MakeThreads,
) -> None:
    # U keeps the default passthrough accumulator, so its one result is the
    # whole microbatch, lanes 0, 1, 0. As one group, the text op, which
    # batches by lane, would return record 2 before record 1.
    stage = _branched_stage({"text": _mark("text"), "chat": None}, u=_Same())

    out = list(threads(stage).run(iter([_texts_from([0, 1, 0])])))

    assert _paths(out) == [(i, ("text",)) for i in range(3)]


def test_thread_runner_without_determinism_gives_every_record_once(
    threads: MakeThreads,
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

    out = list(threads(stage, deterministic=False).run(iter(_branch_recs(kinds))))

    expected = [(i, _VIA[kind][:-1]) for i, kind in enumerate(kinds) if i != 3]
    assert sorted(_paths(r for r in out if not r.meta.tombstone)) == expected
    assert [r.meta.chunk_offset for r in out if r.meta.tombstone] == [3]


def test_thread_runner_without_determinism_closes_a_group_its_branch_op_emptied(
    threads: MakeThreads,
) -> None:
    stage = _branched_stage({"text": _Nothing(), "chat": _mark("chat")})

    out = list(
        threads(stage, deterministic=False).run(
            iter(_branch_recs(["text", "chat"] * 2))
        )
    )

    assert sorted(_paths(out)) == [(1, ("u", "chat")), (3, ("u", "chat"))]


def test_thread_runner_keeps_drops_and_children_of_a_branch_in_input_order(
    threads: MakeThreads,
) -> None:
    stage = _branched_stage({"text": _mark("text", drop=2), "chat": _Twice()})

    out = list(threads(stage).run(iter(_branch_recs(["text", "chat"] * 2))))

    assert _shape(out) == [
        (0, ()),
        (1, (0,)),
        (1, (1,)),
        ("tombstone", 2),
        (3, (0,)),
        (3, (1,)),
    ]


def test_thread_runner_sends_each_sentinel_once_after_every_branch_op_saw_it(
    threads: MakeThreads,
) -> None:
    stage = _branched_stage(
        {"text": _mark("text"), "chat": _mark("chat"), "image": None},
        u=_mark("u", max_batch=1),
    )
    runner = threads(stage)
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
    _, text, chat = runner.ops
    assert text._get_source_exhaustion(0).exhausted == {0}
    assert chat._get_source_exhaustion(0).exhausted == {0}


def test_thread_runner_routes_records_that_u_tagged_in_an_earlier_stage(
    threads: MakeThreads,
) -> None:
    first, second = _split_stages()

    tagged = list(
        threads(first, stage_output_mode="microbatches").run(
            iter(_branch_recs(["chat", "text", "text"]))
        )
    )
    tags = [record.meta.tags[BRANCH_TAG] for record in _records(tagged)]
    assert tags == [1, 0, 0]

    out = list(threads(second).run(iter(tagged)))

    assert _paths(out) == [
        (0, ("u", "j")),
        (1, ("u", "text", "j")),
        (2, ("u", "text", "j")),
    ]


def test_thread_runner_keeps_the_microbatches_of_records_tagged_earlier(
    threads: MakeThreads,
) -> None:
    # The second stage ends at the merge; each microbatch from U's stage is
    # one group, so it comes out whole.
    first, second = _split_stages(j=False)
    tagged = list(
        threads(first, stage_output_mode="microbatches").run(
            iter(_branch_recs(["chat", "text", "text", "chat", "text"]))
        )
    )

    out = list(threads(second, stage_output_mode="microbatches").run(iter(tagged)))

    assert [len(batch) for batch in tagged] == [2, 2, 1]
    assert [[r.meta.chunk_offset for r in batch] for batch in out] == [
        [0, 1],
        [2, 3],
        [4],
    ]


def test_thread_runner_closes_a_group_whose_branch_op_already_heard_a_notice(
    threads: MakeThreads,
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

    out = list(threads(second).run(iter([[record] for record in tagged])))

    # J has heard the notice too, so it passes on only the first.
    assert _shape(out) == [(0, ()), ("eod",), (1, ()), (2, ())]


def test_thread_runner_runs_a_branch_point_whose_branches_are_all_passthrough(
    threads: MakeThreads,
) -> None:
    stage = _branched_stage({"text": None, "chat": None}, j=_mark("j", max_batch=1))

    out = list(threads(stage).run(iter(_branch_recs(["chat", "text"]))))

    assert _paths(out) == [(0, ("u", "j")), (1, ("u", "j"))]


@pytest.mark.timeout(60)
def test_thread_runner_drops_a_failed_group_and_runs_the_next_run_afresh(
    threads: MakeThreads,
) -> None:
    runner = threads(_failing_stage())
    with pytest.raises(ValueError, match="branch op failed"):
        list(runner.run(iter(_branch_recs(["text", "chat"]))))
    (point,) = runner._points
    assert point.aggregator.open_groups == 0

    out = list(runner.run(iter(_branch_recs(["text", "chat"]))))

    assert _paths(out) == [(0, ("u", "text")), (1, ("u",))]


def test_thread_runner_builds_the_aggregator_when_a_run_starts(
    threads: MakeThreads,
) -> None:
    runner = threads(_branched_stage({"text": _mark("text"), "chat": None}))
    (point,) = runner._points

    with pytest.raises(RuntimeError, match="merge0: no run has started"):
        point.aggregator
    list(runner.run(iter(_branch_recs(["text", "chat"]))))

    assert point.aggregator.open_groups == 0


def test_thread_runner_drops_open_groups_when_a_pump_raises(
    threads: MakeThreads,
) -> None:
    # U routes both records and stops before the branch op returns. The op's
    # first result is not record-local, so the merge raises on the op's pump,
    # which then sends no stop; the second group must still be dropped.
    runner = threads(
        _branched_stage({"text": _Stray(), "chat": None}, u=_mark("u", max_batch=1))
    )

    with pytest.raises(RuntimeError, match="branch ops must be record-local"):
        list(runner.run(iter(_branch_recs(["text", "text"]))))

    (point,) = runner._points
    assert point.aggregator.open_groups == 0


@pytest.mark.timeout(60)
def test_thread_runner_holds_u_back_while_a_branch_op_holds_a_group(
    threads: MakeThreads,
) -> None:
    # The first record waits in its branch op and every later one takes the
    # passthrough branch. The merge holds at most a window of groups (the
    # held op's queue capacity plus its workers), so U stops taking input
    # until the first record is let go.
    release = threading.Event()
    kinds = ["held"] + ["other"] * 199
    taken: list[int] = []

    def upstream() -> Iterator[SampleRecord]:
        for record in _branch_recs(kinds):
            taken.append(record.meta.chunk_offset)
            yield record

    runner = threads(_held_stage(release), queue_capacity=1)
    out: list[Any] = []
    consumer = threading.Thread(target=lambda: out.extend(runner.run(upstream())))
    consumer.start()
    time.sleep(0.5)
    (point,) = runner._points
    taken_while_held = len(taken)
    open_while_held = point.aggregator.open_groups
    release.set()
    consumer.join(10)

    assert not consumer.is_alive()
    assert open_while_held <= point.window()
    # The window, plus what U's queue, worker and pending results hold.
    assert taken_while_held < 20
    assert _paths(out) == [(0, ("u", "held"))] + [(i, ("u",)) for i in range(1, 200)]


@pytest.mark.timeout(60)
def test_thread_runner_closes_cleanly_while_u_waits_for_room(
    threads: MakeThreads, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    runner = threads(_held_stage(release), queue_capacity=1)
    contexts = _remember_contexts(runner, monkeypatch)
    stream = runner.run(iter(_branch_recs(["other", "held"] + ["other"] * 198)))
    first = next(stream)
    time.sleep(0.2)  # U fills the window behind the held record.

    closer = threading.Thread(target=stream.close)
    closer.start()
    time.sleep(0.1)
    # A worker stuck in an op cannot be interrupted; the close waits for it.
    release.set()
    closer.join(10)

    assert not closer.is_alive()
    assert _paths([first]) == [(0, ("u",))]
    (context,) = contexts
    assert context.error is None
    assert not any(pump.is_alive() for pump in context.pumps)


def test_thread_runner_routes_a_stage_whose_branches_are_all_passthrough(
    threads: MakeThreads,
) -> None:
    # U ran in an earlier stage and the merge ends this one, so no op runs
    # here, but the records still go through the branch point.
    first, second = _split_stages(j=False, text=False)
    tagged = list(
        threads(first, stage_output_mode="microbatches").run(
            iter(_branch_recs(["chat", "text"]))
        )
    )

    out = list(threads(second).run(iter(tagged)))

    assert _paths(out) == [(0, ("u",)), (1, ("u",))]
    assert all(BRANCH_TAG not in record.meta.tags for record in out)


@pytest.mark.parametrize("deterministic", [True, False])
def test_thread_runner_runs_each_branch_s_ops_in_order(
    threads: MakeThreads, deterministic: bool
) -> None:
    out = list(
        threads(_chained_stage(), deterministic=deterministic).run(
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


def test_thread_runner_passes_each_sentinel_through_every_op_of_a_branch(
    threads: MakeThreads,
) -> None:
    stage = _branched_stage(
        {"text": [_mark("text1"), _mark("text2")], "chat": None},
        u=_mark("u", max_batch=1),
    )
    runner = threads(stage)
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
    _, first, second = runner.ops
    assert first._get_source_exhaustion(0).exhausted == {0}
    assert second._get_source_exhaustion(0).exhausted == {0}


@pytest.mark.timeout(60)
def test_thread_runner_drops_the_group_a_later_op_of_a_branch_failed(
    threads: MakeThreads,
) -> None:
    runner = threads(_failing_stage(chained=True))
    with pytest.raises(ValueError, match="branch op failed"):
        list(runner.run(iter(_branch_recs(["text", "chat"]))))
    (point,) = runner._points
    assert point.aggregator.open_groups == 0

    out = list(runner.run(iter(_branch_recs(["text", "chat"]))))

    assert _paths(out) == [(0, ("u", "first", "text")), (1, ("u",))]


@pytest.mark.parametrize("deterministic", [True, False])
def test_thread_runner_lets_go_of_a_group_an_op_failed_partway_through(
    threads: MakeThreads, deterministic: bool
) -> None:
    runner = threads(_failing_midway_stage(), deterministic=deterministic)
    with pytest.raises(ValueError, match="branch op failed"):
        list(runner.run(iter(_branch_recs(["text"] * 4))))
    (point,) = runner._points
    assert point.aggregator.open_groups == 0
    assert _unreleased(point) == {}

    out = list(runner.run(iter(_branch_recs(["text"] * 4))))

    assert sorted(_paths(out)) == [(i, ("u", "first", "second")) for i in range(4)]
    assert _unreleased(point) == {}


@pytest.mark.timeout(60)
def test_thread_runner_keeps_records_in_order_when_one_rare_branch_is_slow(
    threads: MakeThreads,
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

    out = list(threads(stage, queue_capacity=1).run(iter(_branch_recs(kinds))))

    assert _paths(out) == [(i, ("u", kind, "j")) for i, kind in enumerate(kinds)]


@pytest.mark.timeout(60)
def test_thread_runner_ends_a_branched_run_closed_early_without_an_error(
    threads: MakeThreads, monkeypatch: pytest.MonkeyPatch
) -> None:
    def endless() -> Iterator[SampleRecord]:
        offset = 0
        while True:
            yield _branch_rec(offset, "text" if offset % 3 else "chat")
            offset += 1

    runner = threads(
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
    assert context.error is None
    assert not any(pump.is_alive() for pump in context.pumps)


@pytest.mark.parametrize("flush", [False, True], ids=["end", "flush"])
def test_thread_runner_puts_a_held_record_where_the_input_that_released_it_was(
    threads: MakeThreads, flush: bool
) -> None:
    out = list(threads(_ab_stage()).run(iter(_ab_inputs(flush=flush))))

    assert _names(out) == _AB_NAMES + (["F"] if flush else [])


@pytest.mark.timeout(60)
@pytest.mark.parametrize("deterministic", [True, False])
def test_thread_runner_puts_what_a_child_released_where_its_parent_was(
    threads: MakeThreads, deterministic: bool
) -> None:
    a0, b1, a2 = _packable(0, "a"), _packable(1, "b"), _packable(2, "a")
    runner = threads(_children_stage(), deterministic=deterministic)

    out = list(runner.run(iter([[a0, b1, a2]])))

    assert _names(out) == _CHILDREN_NAMES


@pytest.mark.timeout(60)
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("holding", list(_HOLDING_OPS))
def test_thread_runner_runs_a_branch_that_holds_records_as_one_op_would(
    threads: MakeThreads, holding: str, deterministic: bool
) -> None:
    # Three workers per branch op, and b's earlier records are slower, so
    # batches finish out of order.
    make = _HOLDING_OPS[holding]
    reference = threads(_held_reference_stage(make()))
    expected = list(reference.run(iter(_held_chain_inputs())))
    runner = threads(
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


@pytest.mark.timeout(60)
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("after", list(_AFTER_OPS))
@pytest.mark.parametrize("holding", list(_HOLDING_OPS))
def test_thread_runner_runs_the_ops_after_a_holding_op_as_one_chain_would(
    threads: MakeThreads, holding: str, after: str, deterministic: bool
) -> None:
    # Three workers for each op after the holding op too, so their batches
    # also finish out of order.
    make, then = _HOLDING_OPS[holding], _AFTER_OPS[after]
    reference = threads(_held_reference_stage(make(), after=then()))
    expected = list(reference.run(iter(_held_chain_inputs())))
    runner = threads(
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


@pytest.mark.timeout(60)
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("max_batch", [1, 2, 64])
def test_thread_runner_runs_a_close_flush_from_several_lanes_in_input_order(
    threads: MakeThreads, max_batch: int, deterministic: bool
) -> None:
    # The close group's pieces go out in piece order, so the order holds
    # without determinism too.
    expected = list(
        threads(_close_lanes_reference(max_batch)).run(iter(_close_lanes_inputs()))
    )
    runner = threads(
        _close_lanes_stage(max_batch, parallelism=3), deterministic=deterministic
    )

    out = list(runner.run(iter(_close_lanes_inputs())))

    assert [record.meta.lane_id for record in out] == _CLOSE_LANES
    assert _held_record_list(out) == _held_record_list(expected)


@pytest.mark.timeout(60)
@pytest.mark.parametrize("children", [False, True], ids=["last", "children-after"])
@pytest.mark.parametrize("window", [1, None], ids=["one-group", "default-window"])
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("algorithm", list(_WINDOW_NAMES))
def test_thread_runner_sends_out_what_a_branch_holds_before_a_flush_and_at_the_end(
    threads: MakeThreads,
    monkeypatch: pytest.MonkeyPatch,
    algorithm: str,
    deterministic: bool,
    window: int | None,
    children: bool,
) -> None:
    # b0 is slow, so without determinism the packer's first bin may come out
    # before it, but the flush waits for both. b5 is slow too, and the end
    # of the stream waits for it. With children, what the flush and the end
    # release goes through the op after the packer first.
    if window is not None:
        monkeypatch.setattr(_BranchPoint, "window", lambda self: window)
    first, second = _window_stages(algorithm, children=children)
    tagged = threads(first, stage_output_mode="microbatches").run(
        iter(_window_inputs())
    )
    runner = threads(second, deterministic=deterministic)

    out = list(runner.run(tagged))

    _assert_window_names(
        _names(out), algorithm, deterministic=deterministic, children=children
    )
    (point,) = runner._points
    assert point.aggregator.open_groups == 0
    assert _unreleased(point) == {}


@pytest.mark.parametrize(("holds", "plan"), _MODE_MISMATCHES)
def test_thread_runner_refuses_a_branch_op_whose_accumulator_disagrees_with_the_plan(
    threads: MakeThreads, holds: Literal["at_plan", "at_run"], plan: str
) -> None:
    with pytest.raises(
        RuntimeError,
        match=rf"branch op 'a': the plan says it {plan}, but .*_holds_per_lane the "
        r"same at plan time",
    ):
        threads(_mode_stage(Hold(2, holds=holds)))


@pytest.mark.timeout(60)
@pytest.mark.parametrize("deterministic", [True, False])
def test_thread_runner_checks_the_accumulator_each_run_builds_before_any_data(
    threads: MakeThreads, deterministic: bool
) -> None:
    runner = threads(_mode_stage(_HoldsOnce()), deterministic=deterministic)
    outputs = runner.run(iter([[_packable(0, "a"), _packable(1, "b")]]))

    with pytest.raises(RuntimeError, match=_REBUILT_REFUSED):
        next(outputs)


@pytest.mark.parametrize(
    "after_holding", [False, True], ids=["alone", "after-holding-op"]
)
@pytest.mark.parametrize("deterministic", [True, False])
def test_thread_runner_refuses_a_branch_op_that_merges_inputs_it_claims_to_keep_apart(
    threads: MakeThreads, deterministic: bool, after_holding: bool
) -> None:
    runner = threads(
        _merged_stage(after_holding=after_holding), deterministic=deterministic
    )

    with pytest.raises(RuntimeError, match="branch ops must be record-local"):
        list(runner.run(iter(_ab_inputs(flush=False))))
