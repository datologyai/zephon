# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Tests for MTP pipeline mode."""

from __future__ import annotations

import multiprocessing
import os
import queue
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import cloudpickle
import pytest

from tests.helpers.work import FakeIndexableWorkSource, make_inmem_dataset
from zephon import Pipeline as PublicPipeline
from zephon._internal import mtp
from zephon._internal.mtp import (
    _ACK,
    _CHECKPOINT,
    _CHECKPOINT_ERROR,
    _LOCAL_CHECKPOINT,
    _STATE_DICT,
    MTPPipeline,
    _handle_ctrl_msg,
    _lower_thread_priority,
    _prefetch_capacity,
    _Prefetcher,
    _StopSentinel,
)
from zephon._internal.notify import _ContributorNotify, _MonotoneNotify
from zephon._internal.pipeline import _raw_item
from zephon._internal.runners.queue import NamedQueue, QueueFeederError
from zephon.types import (
    ContributorRef,
    SampleBatch,
    SampleCursor,
    SampleMeta,
    SampleRecord,
)


@pytest.mark.parametrize("exit_reason", ["shutdown", "parent-exit", "pipe-eof"])
def test_finished_worker_serves_checkpoints_after_idle(
    monkeypatch: pytest.MonkeyPatch, exit_reason: str
) -> None:
    conn, engine = mock.Mock(), mock.Mock()
    parent = mock.Mock(pid=os.getpid(), sentinel=15)
    monkeypatch.setattr(mtp.mp, "parent_process", lambda: parent)
    last_ready = [parent.sentinel, conn] if exit_reason == "parent-exit" else [conn]
    wait = mock.Mock(side_effect=[[], [conn], last_ready])
    monkeypatch.setattr(mtp, "wait", wait)
    conn.recv.side_effect = [
        (_LOCAL_CHECKPOINT, None),
        EOFError() if exit_reason == "pipe-eof" else (mtp._SHUTDOWN, None),
    ]
    mtp._wait_for_shutdown(conn, {}, engine)
    conn.send.assert_called_once_with(
        (
            _STATE_DICT,
            mtp._CheckpointReply(
                engine._state_dict_local.return_value, engine._last_round_id
            ),
        )
    )
    assert conn.recv.call_count == (1 if exit_reason == "parent-exit" else 2)


@pytest.mark.skipif(os.name != "posix", reason="forked sibling retains pipe ends")
def test_finished_worker_exits_if_dead_trainers_pipes_stay_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = mock.Mock()
    parent = mock.Mock(pid=123, sentinel=15)
    monkeypatch.setattr(mtp.mp, "parent_process", lambda: parent)
    monkeypatch.setattr(mtp, "wait", mock.Mock(return_value=[]))
    probe = mock.Mock(side_effect=ProcessLookupError)
    monkeypatch.setattr(mtp.os, "kill", probe)
    mtp._wait_for_shutdown(conn, {}, mock.Mock())
    probe.assert_called_once_with(parent.pid, 0)
    conn.recv.assert_not_called()


@pytest.mark.parametrize("finalize", [False, True])
def test_shutdown_aborts_before_joining_prefetch(
    monkeypatch: pytest.MonkeyPatch, finalize: bool
) -> None:
    pipeline = object.__new__(MTPPipeline)
    pipeline._closed = False
    pipeline._exhausted = False
    pipeline._watchdog_stop = threading.Event()
    pipeline._finalizer = mock.Mock()
    pipeline._process, pipeline._main_conn = mock.Mock(), mock.Mock()
    pipeline._data_q = mock.Mock(spec=NamedQueue)
    pipeline._prefetch = mock.Mock()
    pipeline._prefetch.stop.side_effect = pipeline._data_q.abort.assert_called_once_with
    shutdown = mock.Mock()
    monkeypatch.setattr(mtp, "_shutdown_process", shutdown)
    if finalize:
        MTPPipeline._static_close(
            pipeline._process,
            pipeline._main_conn,
            pipeline._data_q,
            pipeline._prefetch,
        )
    else:
        pipeline.close()
    pipeline._prefetch.stop.assert_called_once_with()
    shutdown.assert_called_once()


@pytest.mark.parametrize("tag", [_LOCAL_CHECKPOINT, _CHECKPOINT])
def test_checkpoint_control_aggregates_only_on_explicit_request(tag: int) -> None:
    engine, connection = mock.Mock(), mock.Mock()
    local = engine._state_dict_local.return_value = {"local": True}
    merged = engine.state_dict.return_value = {"merged": True}
    assert not _handle_ctrl_msg(tag, None, {}, engine, connection)
    if tag == _LOCAL_CHECKPOINT:
        engine._state_dict_local.assert_called_once_with()
        engine.state_dict.assert_not_called()
        expected = local
    else:
        engine.state_dict.assert_called_once_with()
        engine._state_dict_local.assert_not_called()
        expected = merged
    connection.send.assert_called_once_with(
        (_STATE_DICT, mtp._CheckpointReply(expected, engine._last_round_id))
    )


@pytest.mark.parametrize("use_monotone", [True, False])
def test_ack_dispatch_separates_controls_completion_and_delivery(
    use_monotone: bool,
) -> None:
    # Only data and tombstones enter pending; flush and EOD ACKs have no entry.
    engine, connection = mock.Mock(), mock.Mock()
    dropped = SampleCursor(3, 0, (0, 0, 3))
    record = SampleCursor(0, 0, (0, 0, 0))
    if use_monotone:
        pending = {
            1: _MonotoneNotify(0, 3, 1, dropped, delivered=False),
            3: _MonotoneNotify(0, 0, 1, record),
        }
    else:
        pending = {
            1: _ContributorNotify(0, [ContributorRef(dropped, True)], dropped, False),
            3: _ContributorNotify(0, [ContributorRef(record, True)], record),
        }
    assert not _handle_ctrl_msg(_ACK, 0, pending, engine, connection)
    assert engine.mock_calls == []
    assert not _handle_ctrl_msg(_ACK, 1, pending, engine, connection)
    assert not _handle_ctrl_msg(_ACK, 2, pending, engine, connection)
    assert set(pending) == {3}
    engine.record_delivery.assert_not_called()
    engine.notify.assert_not_called()
    engine.notify_monotone.assert_not_called()
    if use_monotone:
        engine.notify_completion.assert_not_called()
    else:
        engine.notify_completion.assert_called_once_with(
            0, [ContributorRef(dropped, True)]
        )

    assert not _handle_ctrl_msg(_ACK, 3, pending, engine, connection)
    assert not pending
    engine.record_delivery.assert_called_once_with(0)
    if use_monotone:
        engine.notify_monotone.assert_called_once_with(0, 0, 1, record)
    else:
        engine.notify.assert_called_once_with(
            0, [ContributorRef(record, True)], record_cursor=record
        )
    # Duplicate ACKs must not count a delivery twice.
    before = list(engine.mock_calls)
    assert not _handle_ctrl_msg(_ACK, 3, pending, engine, connection)
    assert engine.mock_calls == before


class _CheckpointFailingWorkSource(FakeIndexableWorkSource):
    """Work source whose first child-process checkpoint fails."""

    _checkpoint_has_failed = False

    def state_dict(self) -> dict[str, Any]:
        # Engine checkpoints both lane clones and the root source.  A class
        # flag makes exactly one call fail across those instances in the child.
        if not type(self)._checkpoint_has_failed:
            type(self)._checkpoint_has_failed = True
            raise RuntimeError("deliberate MTP checkpoint failure")
        return super().state_dict()


def _fake_ckpt(**overrides: Any) -> dict[str, Any]:
    """Minimal structurally-valid checkpoint for tests that need restore()."""
    base: dict[str, Any] = {
        "world": {"canonical_replicas": 1},
        "progress": {"0": {"chunk_id": 0, "offset": 0}},
        "lane_next_cid": {"0": 1},
        "lane_ws_state": {"0": {}},
        "last_round_id": "test",
        "checkpoint_reload_count": 0,
    }
    base.update(overrides)
    return base


def _mk_pipe(
    n_rows: int = 10,
    chunk_size: int = 8,
    *,
    mtp: bool = True,
    **opts: Any,
) -> PublicPipeline:
    """Build a simple pipeline (MTP or inline mode)."""
    rows = [{"text": f"row-{i}"} for i in range(n_rows)]
    ds = make_inmem_dataset("test", rows)
    ws = FakeIndexableWorkSource(ds, chunk_size=chunk_size)
    if mtp:
        opts.setdefault("mtp_buffer", 4)
    return (
        PublicPipeline(ws)
        .decode_text()
        .options(
            deterministic=True,
            max_workers=1,
            default_stage_prefetch=0,
            prefetch_batches=0,
            mtp_mode=mtp,
            **opts,
        )
    )


class TestMTPBasic:
    """MTP mode produces same output as inline mode."""

    def test_mtp_yields_all_records(self) -> None:
        pipe = _mk_pipe(n_rows=5, chunk_size=5)
        records = list(pipe)
        assert len(records) == 5
        assert all(isinstance(r, SampleRecord) for r in records)

    def test_mtp_matches_inline_output(self) -> None:
        inline_records = list(_mk_pipe(mtp=False, n_rows=6, chunk_size=6))
        sub_records = list(_mk_pipe(n_rows=6, chunk_size=6))

        assert len(inline_records) == len(sub_records)
        for inline_r, sub_r in zip(inline_records, sub_records):
            assert isinstance(inline_r, SampleRecord)
            assert isinstance(sub_r, SampleRecord)
            assert inline_r.payload == sub_r.payload

    def test_mtp_prefetch_disabled_matches_inline(self) -> None:
        inline_records = list(_mk_pipe(mtp=False, n_rows=6, chunk_size=6))
        sub_records = list(_mk_pipe(n_rows=6, chunk_size=6, mtp_prefetch=0))
        assert [r.payload for r in sub_records] == [r.payload for r in inline_records]

    def test_mtp_with_batch(self) -> None:
        pipe = _mk_pipe(n_rows=6, chunk_size=6).batch(microbatch_size=2, drop_last=True)
        batches = list(pipe)
        assert all(isinstance(b, SampleBatch) for b in batches)
        assert all(len(b) == 2 for b in batches)


@pytest.mark.parametrize("mtp_mode, prefetch", [(False, 1), (True, 0), (True, -1)])
@pytest.mark.parametrize("warmup", [False, True], ids=["iter", "start"])
def test_pin_memory_fails_before_source_setup(
    mtp_mode: bool, prefetch: int, warmup: bool
) -> None:
    pipe = _mk_pipe(
        mtp=mtp_mode, mtp_prefetch=prefetch, pin_memory=True, auto_validation="off"
    )
    with (
        mock.patch.object(pipe, "_run_auto_validation") as validate,
        mock.patch.object(pipe, "_prime_worksource") as prime,
        mock.patch.object(mtp, "MTPPipeline") as start,
        pytest.raises(ValueError, match="pin_memory=True requires mtp"),
    ):
        if warmup:
            pipe.start()
        else:
            iter(pipe)
    validate.assert_not_called()
    prime.assert_not_called()
    start.assert_not_called()


@pytest.mark.parametrize("change", [{"mtp_mode": False}, {"mtp_prefetch": 0}])
def test_pin_memory_rechecked_on_first_next(change: dict[str, Any]) -> None:
    pipe = _mk_pipe(mtp=False).options(pin_memory=True).options(mtp_mode=True)
    it = iter(pipe)
    pipe.options(**change)
    with pytest.raises(ValueError, match="pin_memory=True requires mtp"):
        next(it)


def test_pin_memory_rejects_daemon_fallback() -> None:
    pipe = _mk_pipe(pin_memory=True)
    with (
        mock.patch(
            "multiprocessing.current_process", return_value=mock.Mock(daemon=True)
        ),
        pytest.raises(ValueError, match="non-daemon"),
    ):
        iter(pipe)


def test_pin_memory_requires_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    before = set(multiprocessing.active_children())
    with pytest.raises(RuntimeError, match="pin_memory=True requires CUDA"):
        next(iter(_mk_pipe(pin_memory=True)))
    assert set(multiprocessing.active_children()) <= before


@pytest.mark.parametrize("shuffle", [False, True])
def test_prefetch_pin_error_preserves_checkpoint(
    monkeypatch: pytest.MonkeyPatch, shuffle: bool
) -> None:
    torch = pytest.importorskip("torch")
    trainer_thread = threading.current_thread()
    configured: list[threading.Thread] = []
    failed = threading.Event()

    def current_device() -> int:
        assert threading.current_thread() is trainer_thread
        return 3

    def set_device(index: int) -> None:
        assert index == 3
        assert threading.current_thread() is not trainer_thread
        configured.append(threading.current_thread())

    calls = 0

    def pin(item: Any) -> None:
        nonlocal calls
        assert configured == [threading.current_thread()]
        calls += 1
        if calls == 2:
            failed.set()
            raise RuntimeError("test pin failure")

    def pipeline(*, pin_memory: bool = False) -> PublicPipeline:
        pipe = _mk_pipe(n_rows=8, chunk_size=4, pin_memory=pin_memory, mtp_prefetch=2)
        return pipe.shuffle(buffer_size=3, seed=42) if shuffle else pipe

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", current_device)
    monkeypatch.setattr(torch.cuda, "set_device", set_device)
    monkeypatch.setattr("zephon._internal.pin_memory.pin_item", pin)
    baseline = [r.payload for r in pipeline()]
    pipe = pipeline(pin_memory=True)
    it = iter(pipe)
    try:
        assert next(it).payload == baseline[0]
        assert failed.wait(timeout=5)
        checkpoint = pipe.checkpoint()
        with pytest.raises(RuntimeError, match="test pin failure"):
            next(it)
    finally:
        it.close()

    resumed = pipeline()
    resumed.restore(checkpoint)
    assert [r.payload for r in resumed] == baseline[1:]


@pytest.mark.filterwarnings("error:.*failed to capture checkpoint")
@pytest.mark.parametrize("checkpoint_before_next", [False, True])
def test_pin_and_producer_fail_on_full_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, checkpoint_before_next: bool
) -> None:
    torch = pytest.importorskip("torch")
    marker = tmp_path / "producer-failed"
    failed_pin = threading.Event()
    pipe = _mk_pipe(mtp_buffer=1, mtp_prefetch=1, pin_memory=True)

    def build_raw(**kwargs: Any) -> Any:
        def records() -> Iterator[SampleRecord]:
            for i in range(3):
                yield SampleRecord(SampleMeta((0, 0, i), 0, 0), i)
            marker.touch()
            raise RuntimeError("producer failure")

        return mock.Mock(), records(), True

    def fail_pin(item: SampleRecord) -> None:
        if item.payload == 0:
            return
        assert item.payload == 1
        deadline = time.monotonic() + 10
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker.exists()
        failed_pin.set()
        raise RuntimeError("pin failed first in stream order")

    monkeypatch.setattr(pipe, "_build_raw_iter", build_raw)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda index: None)
    monkeypatch.setattr("zephon._internal.pin_memory.pin_item", fail_pin)
    capture = MTPPipeline.capture_final_state
    monkeypatch.setattr(
        MTPPipeline,
        "capture_final_state",
        lambda self, **kw: capture(self, timeout=3, **kw),
    )
    it = iter(pipe)
    try:
        assert next(it).payload == 0
        assert failed_pin.wait(timeout=12)
        if checkpoint_before_next:
            assert pipe._sp is not None
            with pytest.raises(RuntimeError, match="producer failure"):
                pipe._sp.checkpoint(timeout=3)
        else:
            with pytest.raises(RuntimeError, match="pin failed first in stream order"):
                next(it)
    finally:
        it.close()


@pytest.mark.filterwarnings("error:.*checkpoint failed while capturing final state")
@pytest.mark.parametrize("action", ["checkpoint", "local", "iterate"])
def test_producer_error_fits_in_queue(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    """An accepted error still needs a control reader, even after the feeder flushes."""
    failed = tmp_path / "producer-failed"
    pipe = _mk_pipe(mtp_buffer=12, mtp_prefetch=1, ipc_transport="pipe")
    # Large messages block the feeder. Small messages let the worker exit
    # before the first ACK if it stops reading control after the error put.
    size = 4 if action == "iterate" else 1024 * 1024

    def build_raw(**kwargs: Any) -> Any:
        def records() -> Iterator[SampleRecord]:
            for i in range(4):
                yield SampleRecord(SampleMeta((0, 0, i), 0, 0), bytes(size))
            failed.touch()
            raise RuntimeError("failed after four records")

        return mock.Mock(), records(), True

    monkeypatch.setattr(pipe, "_build_raw_iter", build_raw)
    pipe.start()
    try:
        sp = pipe._sp
        assert sp is not None
        deadline = time.monotonic() + 15
        while not failed.exists() or not sp._prefetch.buffered:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        if action == "iterate":
            sp._process.join(timeout=0.5)
            rows = iter(pipe)
            assert [next(rows).meta.sample_id[2] for _ in range(4)] == list(range(4))
            with pytest.raises(RuntimeError, match="failed after four records"):
                next(rows)
        else:
            with pytest.raises(RuntimeError, match="failed after four records"):
                sp.checkpoint(timeout=2, local=action == "local")
    finally:
        pipe.close()
    assert sp._process.exitcode == 0


def test_mtp_preserves_pin_failure_if_later_payload_fails_to_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipe = _mk_pipe()
    sp = object.__new__(MTPPipeline)
    sp.convert = _raw_item
    sp._closed = sp._exhausted = sp._last_state_is_local = False
    sp._last_state = None
    sp._main_conn = mock.Mock(**{"poll.return_value": False})
    sp._process = mock.Mock(**{"is_alive.return_value": True})
    sp._prefetch = mock.Mock()
    sp._prefetch.get.side_effect = [
        mtp._ErrorSentinel("first pin failure", source="prefetch"),
        ValueError("later unpickle failure"),
    ]
    close = mock.Mock()
    monkeypatch.setattr(sp, "close", close)
    monkeypatch.setattr(pipe, "_sp", sp)
    with pytest.raises(RuntimeError, match="first pin failure") as raised:
        next(iter(pipe))
    assert "later unpickle failure" in raised.value.__notes__[0]
    close.assert_called_once()
    sp._main_conn.send.assert_called_once_with((_LOCAL_CHECKPOINT, None))


def test_close_during_full_pipe_put_releases_feeder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Close a healthy producer with the feeder stalled on an unread frame."""
    ready = tmp_path / "third-record"
    pipe = _mk_pipe(mtp_buffer=1, mtp_prefetch=1, ipc_transport="pipe")

    def build_raw(**kwargs: Any) -> Any:
        def records() -> Iterator[SampleRecord]:
            for i in range(3):
                if i == 2:
                    ready.touch()
                yield SampleRecord(SampleMeta((0, 0, i), 0, 0), bytes(1024 * 1024))

        return mock.Mock(), records(), True

    monkeypatch.setattr(pipe, "_build_raw_iter", build_raw)
    pipe.start()
    try:
        sp = pipe._sp
        assert sp is not None
        deadline = time.monotonic() + 15
        while not ready.exists() or sp._data_q.staged_bytes() <= 0:
            assert time.monotonic() < deadline
            time.sleep(0.01)
    finally:
        pipe.close()
    assert sp._process.exitcode == 0


def test_close_with_buffered_pin_error_keeps_draining() -> None:
    sp = object.__new__(MTPPipeline)
    sp._closed = False
    sp._last_state = None
    sp._process = mock.Mock(**{"is_alive.return_value": True})
    sp._prefetch = mock.Mock()
    sp._prefetch.get.side_effect = [
        mtp._ErrorSentinel("pin error", source="prefetch"),
        (SampleRecord(SampleMeta((0, 0, 0), 0, 0), 1), 1),
        _StopSentinel(2),
    ]
    sp._main_conn = mock.Mock()
    sp._main_conn.poll.side_effect = lambda timeout: sp._prefetch.get.call_count == 3
    sp._main_conn.recv.return_value = (
        _STATE_DICT,
        mtp._CheckpointReply({"delivered": 0}, None),
    )
    sp.capture_final_state(timeout=2, local=True)
    assert sp._last_state == {"delivered": 0}
    sp._main_conn.send.assert_called_once_with((_LOCAL_CHECKPOINT, None))


@pytest.mark.parametrize("warmup", [False, True], ids=["iter", "start"])
def test_cuda_pins_received_shared_tensor(
    monkeypatch: pytest.MonkeyPatch, warmup: bool
) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA GPU")

    # Prefer a non-default device on multi-GPU hosts.
    device = torch.cuda.device_count() - 1
    matrix = torch.arange(12).reshape(3, 4)
    views = {
        "transpose": matrix.T,
        "expand": matrix[0].expand_as(matrix),
        "column": matrix[:, 1],
    }
    from zephon._internal.pin_memory import pin_item

    def check_received(item: SampleRecord) -> None:
        received = item.payload
        assert all(t.is_shared() and not t.is_pinned() for t in received.values())
        assert torch.cuda.current_device() == device
        pin_item(item)
        for key, original in received.items():
            assert original.data_ptr() != item.payload[key].data_ptr()
            assert not original.is_pinned()

    monkeypatch.setattr("zephon._internal.pin_memory.pin_item", check_received)
    pipe = _mk_pipe(n_rows=2, pin_memory=True).map_transform(
        lambda _: views, placement="local"
    )
    with torch.cuda.device(device):
        if warmup:
            pipe.start()
    with torch.cuda.device(0 if warmup else device):
        records = list(pipe)
        assert len(records) == 2
        for record in records:
            for key, source in views.items():
                pinned = record.payload[key]
                assert pinned.is_pinned()
                torch.testing.assert_close(
                    pinned.to(device, non_blocking=True).cpu(), source
                )
                assert (
                    pinned.untyped_storage().nbytes()
                    == source.numel() * source.element_size()
                )
            assert record.payload["transpose"].stride() == views["transpose"].stride()


class TestMTPEarlyBreak:
    """MTP mode handles early iteration break cleanly."""

    def test_early_break_no_hang(self) -> None:
        pipe = _mk_pipe(n_rows=20, chunk_size=20)
        count = 0
        for item in pipe:
            count += 1
            if count >= 3:
                break
        assert count == 3


class TestMTPQueueStats:
    def test_none_when_inline_or_not_running(self) -> None:
        pipe = _mk_pipe(mtp=False, n_rows=4, chunk_size=4)
        assert pipe.mtp_queue_stats() is None
        list(pipe)
        assert pipe.mtp_queue_stats() is None

    def test_live_stats_then_none_after_close(self) -> None:
        pipe = _mk_pipe(n_rows=30, chunk_size=10)
        assert pipe.mtp_queue_stats() is None

        it = iter(pipe)
        next(it)
        stats = pipe.mtp_queue_stats()
        assert stats is not None
        assert stats.capacity == 4
        # depth is -1 on macOS (sem_getvalue unsupported), bounded elsewhere.
        assert stats.depth == -1 or 0 <= stats.depth <= stats.capacity
        # mtp_buffer=4 → auto prefetch capacity max(4, 4 // 10) = 4.
        assert 0 <= stats.prefetch_depth <= 4

        # With the consumer stalled the producer runs ahead, so pickled
        # items accumulate in the transport buffer.
        deadline = time.monotonic() + 30
        while stats.staged_bytes == 0 and time.monotonic() < deadline:
            time.sleep(0.02)
            stats = pipe.mtp_queue_stats()
            assert stats is not None
        assert stats.staged_bytes > 0

        it.close()
        assert pipe.mtp_queue_stats() is None

    def test_prefetch_depth_zero_when_disabled(self) -> None:
        pipe = _mk_pipe(n_rows=8, chunk_size=4, mtp_prefetch=0)
        it = iter(pipe)
        next(it)
        stats = pipe.mtp_queue_stats()
        assert stats is not None
        assert stats.prefetch_depth == 0
        it.close()


@pytest.mark.parametrize("capacity", [0, 1])
@pytest.mark.parametrize("exitcode", [None, -9])
def test_transport_error_survives_final_state_capture(
    capacity: int, exitcode: int | None
) -> None:
    failure = mtp.QueueTransportError("partial frame")
    sp = object.__new__(MTPPipeline)
    sp._closed = sp._exhausted = False
    prior_state = sp._last_state = {"prior": True}
    sp._process = mock.Mock(pid=123, exitcode=exitcode)
    sp._process.is_alive.return_value = exitcode is None
    sp._main_conn = mock.Mock(**{"poll.return_value": False})
    sp._prefetch = _Prefetcher(mock.Mock(**{"get.side_effect": failure}), capacity)
    try:
        with pytest.raises(
            RuntimeError, match="MTP subprocess data transport failed"
        ) as exc:
            try:
                next(iter(sp))
            finally:
                sp.capture_final_state(timeout=0.01, local=True)
        assert exc.value.__cause__ is failure
        assert f"exit code {exitcode}" in str(exc.value)
        assert sp._exhausted
        assert sp._last_state is prior_state
    finally:
        sp._prefetch.stop()


class TestCaptureFinalStateErrors:
    """Final-state capture reports failures without raising during teardown."""

    def test_disconnected_shared_tensor_preserves_prior_state(self) -> None:
        sp = object.__new__(MTPPipeline)
        sp._closed = False
        prior = sp._last_state = {"prior": True}
        sp._process = mock.Mock(**{"is_alive.return_value": True})
        sp._main_conn = mock.Mock(**{"poll.return_value": False})
        sp._prefetch = mock.Mock(**{"get.side_effect": ConnectionResetError()})
        sp.capture_final_state(timeout=0.5, local=True)
        assert sp._last_state is prior

    @pytest.mark.parametrize("drain_sentinel", [False, True])
    @pytest.mark.parametrize("error", [EOFError, ConnectionResetError])
    def test_disconnected_control_pipe_preserves_source_error(
        self, drain_sentinel: bool, error: type[Exception]
    ) -> None:
        sp = object.__new__(MTPPipeline)
        sp._closed = False
        prior_state = sp._last_state = {"prior": True}
        sp._process = mock.Mock(**{"is_alive.return_value": True})
        sp._prefetch = mock.Mock(**{"get.return_value": _StopSentinel(0)})
        sp._main_conn = mock.Mock()
        sp._main_conn.poll.side_effect = [False, True] if drain_sentinel else [True]
        sp._main_conn.recv.side_effect = error("child exited")

        with pytest.raises(RuntimeError, match="intentional source failure"):
            try:
                raise RuntimeError("intentional source failure")
            finally:
                sp.capture_final_state(timeout=0.5, local=True)

        assert sp._last_state is prior_state

    def test_feeder_error_warns_and_preserves_state(self) -> None:
        ctx = multiprocessing.get_context("spawn")
        q = NamedQueue("mtp-data-test", maxsize=4, ctx=ctx)
        try:
            # Start the feeder thread, then inject a serialization
            # failure; the FeederError sentinel makes a later get() raise
            # QueueFeederError mid-drain.
            q.put("item")
            try:
                raise TypeError("cannot pickle 'generator' object")
            except TypeError as e:
                q._on_queue_feeder_error(e, "obj")

            sp = object.__new__(MTPPipeline)
            sp._closed = False
            sp._data_q = q
            sp._main_conn = mock.Mock(**{"poll.return_value": False})
            sp._process = mock.Mock(**{"is_alive.return_value": True})
            sp._prefetch = _Prefetcher(q, capacity=4)
            prior_state = {"prior": True}
            sp._last_state = prior_state

            # The feeder poison arrives in-band through the prefetch buffer
            # and is demoted to a warning mid-drain.
            with pytest.warns(UserWarning, match="feeder error"):
                sp.capture_final_state(timeout=0.5)

            assert sp._last_state is prior_state
        finally:
            q.close()

    def test_checkpoint_error_warns_and_preserves_state(self) -> None:
        sp = object.__new__(MTPPipeline)
        sp._closed = False
        prior_state = {"prior": True}
        sp._last_state = prior_state
        sp._process = mock.Mock(**{"is_alive.return_value": True}, exitcode=None)
        sp._prefetch = mock.Mock()
        sp._main_conn = mock.Mock()
        sp._main_conn.poll.return_value = True
        sp._main_conn.recv.return_value = (
            _CHECKPOINT_ERROR,
            "remote traceback\nRuntimeError: exploded",
        )

        with pytest.warns(UserWarning, match="checkpoint failed"):
            sp.capture_final_state(timeout=0.5)

        assert sp._last_state is prior_state


class TestPrefetcher:
    """Unit tests for the main-process prefetch thread."""

    @staticmethod
    def _named_queue() -> NamedQueue:
        ctx = multiprocessing.get_context("spawn")
        return NamedQueue("mtp-prefetch-test", maxsize=32, ctx=ctx)

    @staticmethod
    def _wait_buffered(p: _Prefetcher, n: int, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while len(p._buf) < n:
            assert time.monotonic() < deadline, f"buffer never reached {n} items"
            time.sleep(0.01)

    def test_capacity_rule(self) -> None:
        assert _prefetch_capacity(2) == 4
        assert _prefetch_capacity(16) == 4
        assert _prefetch_capacity(40) == 4
        assert _prefetch_capacity(50) == 5
        assert _prefetch_capacity(100) == 10

    def test_order_and_stop_sentinel(self) -> None:
        q = self._named_queue()
        try:
            for k in range(6):
                q.put((f"item-{k}", k))
            q.put(_StopSentinel(6))
            p = _Prefetcher(q, capacity=3)
            got = [p.get(timeout=5.0) for _ in range(6)]
            assert got == [(f"item-{k}", k) for k in range(6)]
            assert isinstance(p.get(timeout=5.0), _StopSentinel)
            # Terminal sentinel ends the drain loop.
            assert p._thread is not None
            p._thread.join(timeout=5.0)
            assert not p._thread.is_alive()
        finally:
            q.close()

    def test_buffer_stays_bounded(self) -> None:
        q = self._named_queue()
        try:
            for k in range(10):
                q.put(k)
            p = _Prefetcher(q, capacity=4)
            self._wait_buffered(p, 4)
            # Consumer idle — the thread must park, not keep draining.
            time.sleep(0.3)
            assert len(p._buf) == 4
            assert [p.get(timeout=5.0) for _ in range(10)] == list(range(10))
            p.stop()
        finally:
            q.close()

    def test_get_timeout_raises_empty(self) -> None:
        q = self._named_queue()
        try:
            p = _Prefetcher(q, capacity=4)
            with pytest.raises(queue.Empty):
                p.get(timeout=0.1)
            p.stop()
        finally:
            q.close()

    def test_feeder_error_raises_in_band_then_stream_continues(self) -> None:
        q = self._named_queue()
        try:
            q.put("before")
            try:
                raise TypeError("cannot pickle 'generator' object")
            except TypeError as e:
                q._on_queue_feeder_error(e, "obj")
            q.put("after")

            p = _Prefetcher(q, capacity=4)
            assert p.get(timeout=5.0) == "before"
            with pytest.raises(QueueFeederError):
                p.get(timeout=5.0)
            # One-shot poison — same as reading data_q directly, the stream
            # continues past it.
            assert p.get(timeout=5.0) == "after"
            p.stop()
        finally:
            q.close()

    def test_stop_joins_thread_and_discards_buffer(self) -> None:
        q = self._named_queue()
        try:
            for k in range(3):
                q.put(k)
            p = _Prefetcher(q, capacity=4)
            self._wait_buffered(p, 3)
            assert p.buffered == 3
            p.stop()
            assert p._thread is not None
            assert not p._thread.is_alive()
            assert p.buffered == 0
        finally:
            q.close()

    def test_zero_capacity_is_direct_read(self) -> None:
        q = self._named_queue()
        try:
            p = _Prefetcher(q, capacity=0)
            assert p._thread is None
            q.put(("item", 0))
            assert p.get(timeout=5.0) == ("item", 0)
            with pytest.raises(queue.Empty):
                p.get(timeout=0.05)
            p.stop()
        finally:
            q.close()

    def test_lower_thread_priority_does_not_raise(self) -> None:
        t = threading.Thread(target=_lower_thread_priority)
        t.start()
        t.join(timeout=5.0)
        assert not t.is_alive()


class TestMTPCheckpoint:
    """Checkpoint and restore through MTP mode."""

    def test_checkpoint_returns_dict(self) -> None:
        pipe = _mk_pipe(n_rows=5, chunk_size=5)
        it = iter(pipe)
        try:
            next(it)
            next(it)
            ckpt = pipe.checkpoint()
            assert isinstance(ckpt, dict)
        finally:
            it.close()

    def test_failure_propagates_traceback_and_terminates_worker(self) -> None:
        rows = [{"text": f"row-{i}"} for i in range(5)]
        ws = _CheckpointFailingWorkSource(
            make_inmem_dataset("test", rows), chunk_size=5
        )
        pipe = (
            PublicPipeline(ws)
            .decode_text()
            .options(
                deterministic=True,
                max_workers=1,
                default_stage_prefetch=0,
                prefetch_batches=0,
                mtp_mode=True,
                mtp_buffer=4,
            )
        )
        it = iter(pipe)
        try:
            next(it)
            sp = pipe._sp
            assert sp is not None
            with pytest.raises(
                RuntimeError,
                match="MTP checkpoint failed in subprocess",
            ) as exc_info:
                pipe.checkpoint()
            assert "deliberate MTP checkpoint failure" in str(exc_info.value)
            assert "Traceback (most recent call last)" in str(exc_info.value)
            assert sp._closed
            assert not sp._process.is_alive()
        finally:
            it.close()

    def test_checkpoint_timeout_closes_worker(self) -> None:
        sp = object.__new__(MTPPipeline)
        sp._closed = False
        sp._last_state = None
        sp._process = mock.Mock(exitcode=None)
        sp._main_conn = mock.Mock()
        sp._main_conn.poll.return_value = False
        sp.close = mock.Mock()

        with pytest.raises(RuntimeError, match="Checkpoint timed out"):
            sp.checkpoint(timeout=0.01)

        sp._main_conn.send.assert_called_once_with((_CHECKPOINT, None))
        sp.close.assert_called_once_with()

    def test_checkpoint_error_response_raises_remote_traceback(self) -> None:
        sp = object.__new__(MTPPipeline)
        sp._closed = False
        sp._last_state = None
        sp._process = mock.Mock(exitcode=None)
        sp._main_conn = mock.Mock()
        sp._main_conn.poll.return_value = True
        sp._main_conn.recv.return_value = (
            _CHECKPOINT_ERROR,
            "remote traceback\nRuntimeError: exploded",
        )
        sp.close = mock.Mock()

        with pytest.raises(RuntimeError, match="RuntimeError: exploded"):
            sp.checkpoint(timeout=0.5)
        sp.close.assert_called_once_with()

    def test_restore_stashes_checkpoint(self) -> None:
        """In MTP mode, restore() stashes the checkpoint for later."""
        pipe = _mk_pipe(n_rows=5, chunk_size=5)
        ckpt = _fake_ckpt()
        pipe.restore(ckpt)
        assert pipe._pending_restore == ckpt

    def test_checkpoint_resume_matches_inline(self) -> None:
        """End-to-end: iterate K items, checkpoint, restore, iterate rest.

        If the child process has un-processed ACKs at checkpoint time,
        state_dict() would be behind and resume would replay items —
        making first + remaining != all_inline.
        """
        n = 10
        all_inline = list(_mk_pipe(mtp=False, n_rows=n, chunk_size=n))
        assert len(all_inline) == n

        # Phase 1: iterate 4 items via MTP, then checkpoint
        pipe1 = _mk_pipe(n_rows=n, chunk_size=n)
        it1 = iter(pipe1)
        first = [next(it1) for _ in range(4)]
        ckpt = pipe1.checkpoint()
        it1.close()

        # Phase 2: restore into a new MTP pipe, iterate remaining
        pipe2 = _mk_pipe(n_rows=n, chunk_size=n)
        pipe2.restore(ckpt)
        remaining = list(pipe2)

        # Verify exact payload-level match with inline ground truth
        combined = first + remaining
        assert len(combined) == len(all_inline), (
            f"Expected {len(all_inline)} items, got {len(combined)} "
            f"(first={len(first)}, remaining={len(remaining)})"
        )
        for i, (a, b) in enumerate(zip(combined, all_inline)):
            assert a.payload == b.payload, f"Payload mismatch at index {i}"

    def test_checkpoint_resume_small_buffer(self) -> None:
        """Same checkpoint-resume test with buffer=2 to stress backpressure.

        A tiny buffer means the subprocess is frequently blocked on
        data_q.put() and must drain ctrl (including ACKs) during retries.
        This maximizes the window for an ACK–CHECKPOINT ordering bug.
        """
        n = 12
        all_inline = list(_mk_pipe(mtp=False, n_rows=n, chunk_size=n))
        assert len(all_inline) == n

        pipe1 = _mk_pipe(n_rows=n, chunk_size=n, mtp_buffer=2)
        it1 = iter(pipe1)
        first = [next(it1) for _ in range(6)]
        ckpt = pipe1.checkpoint()
        it1.close()

        pipe2 = _mk_pipe(n_rows=n, chunk_size=n, mtp_buffer=2)
        pipe2.restore(ckpt)
        remaining = list(pipe2)

        combined = first + remaining
        assert len(combined) == len(all_inline), (
            f"Expected {len(all_inline)} items, got {len(combined)} "
            f"(first={len(first)}, remaining={len(remaining)})"
        )
        for i, (a, b) in enumerate(zip(combined, all_inline)):
            assert a.payload == b.payload, f"Payload mismatch at index {i}"

    def test_checkpoint_resume_near_end(self) -> None:
        """Checkpoint after consuming all-but-one item, then resume.

        Exercises the case where the child process has nearly exhausted
        its iterator at checkpoint time.
        """
        n = 8
        all_inline = list(_mk_pipe(mtp=False, n_rows=n, chunk_size=n))

        pipe1 = _mk_pipe(n_rows=n, chunk_size=n)
        it1 = iter(pipe1)
        first = [next(it1) for _ in range(n - 1)]
        ckpt = pipe1.checkpoint()
        it1.close()

        pipe2 = _mk_pipe(n_rows=n, chunk_size=n)
        pipe2.restore(ckpt)
        remaining = list(pipe2)

        combined = first + remaining
        assert len(combined) == len(all_inline)
        for i, (a, b) in enumerate(zip(combined, all_inline)):
            assert a.payload == b.payload, f"Payload mismatch at index {i}"

    def test_checkpoint_after_full_iteration(self) -> None:
        """checkpoint() after exhausting MTP iteration returns final state."""
        pipe = _mk_pipe(n_rows=5, chunk_size=5)
        items = list(pipe)
        assert len(items) == 5
        # Iteration complete, child process exited — should still work
        ckpt = pipe.checkpoint()
        assert isinstance(ckpt, dict)
        assert "progress" in ckpt

    def test_checkpoint_after_full_iteration_matches_inline(self) -> None:
        """Post-iteration checkpoint matches inline engine state."""
        n = 8
        # Get inline final state
        pipe_inline = _mk_pipe(mtp=False, n_rows=n, chunk_size=n)
        list(pipe_inline)
        ckpt_inline = pipe_inline.checkpoint()

        # Get MTP final state
        pipe_sub = _mk_pipe(n_rows=n, chunk_size=n)
        list(pipe_sub)
        ckpt_sub = pipe_sub.checkpoint()

        # Progress should match — both consumed all items
        assert ckpt_inline["progress"] == ckpt_sub["progress"]

    def test_checkpoint_after_early_break_no_prior_ckpt(self) -> None:
        """checkpoint() after break WITHOUT prior checkpoint still works.

        Exercises the drain-without-ACK path: child process is unblocked
        by draining data_q, sees CHECKPOINT, responds with state_dict.
        """
        n = 10
        pipe = _mk_pipe(n_rows=n, chunk_size=n)
        it = iter(pipe)
        first = [next(it) for _ in range(4)]
        # NO explicit checkpoint — just close the iterator
        it.close()
        # checkpoint() should return state at break point
        ckpt = pipe.checkpoint()
        assert isinstance(ckpt, dict)
        assert "progress" in ckpt

        # Verify: restore and iterate remaining matches inline
        all_inline = list(_mk_pipe(mtp=False, n_rows=n, chunk_size=n))
        pipe2 = _mk_pipe(n_rows=n, chunk_size=n)
        pipe2.restore(ckpt)
        remaining = list(pipe2)
        combined = first + remaining
        assert len(combined) == len(all_inline), (
            f"Expected {len(all_inline)} items, got {len(combined)} "
            f"(first={len(first)}, remaining={len(remaining)})"
        )
        for i, (a, b) in enumerate(zip(combined, all_inline)):
            assert a.payload == b.payload, f"Payload mismatch at index {i}"

    def test_checkpoint_after_early_break_small_buffer(self) -> None:
        """Same but with buffer=2 to stress the drain path."""
        n = 10
        pipe = _mk_pipe(n_rows=n, chunk_size=n, mtp_buffer=2)
        it = iter(pipe)
        first = [next(it) for _ in range(4)]
        it.close()
        ckpt = pipe.checkpoint()
        assert isinstance(ckpt, dict)

        all_inline = list(_mk_pipe(mtp=False, n_rows=n, chunk_size=n))
        pipe2 = _mk_pipe(n_rows=n, chunk_size=n, mtp_buffer=2)
        pipe2.restore(ckpt)
        remaining = list(pipe2)
        combined = first + remaining
        assert len(combined) == len(all_inline), (
            f"Expected {len(all_inline)} items, got {len(combined)} "
            f"(first={len(first)}, remaining={len(remaining)})"
        )
        for i, (a, b) in enumerate(zip(combined, all_inline)):
            assert a.payload == b.payload, f"Payload mismatch at index {i}"

    def test_checkpoint_after_early_break_with_prior_ckpt(self) -> None:
        """checkpoint() after break with prior checkpoint returns fresh state."""
        pipe = _mk_pipe(n_rows=10, chunk_size=10)
        it = iter(pipe)
        for _ in range(3):
            next(it)
        ckpt_mid = pipe.checkpoint()
        # Consume 2 more items after checkpoint
        next(it)
        next(it)
        it.close()
        # Post-break checkpoint should reflect 5 items, not 3
        ckpt_post = pipe.checkpoint()
        assert ckpt_post != ckpt_mid, (
            "Post-break checkpoint should be fresher than mid-iteration one"
        )


class TestCheckpointReturnsPendingRestore:
    """checkpoint() returns stashed restore when no engine/MTP process is active."""

    def test_checkpoint_returns_pending_restore_as_copy(self) -> None:
        """restore() then checkpoint() without iterating returns the stashed ckpt."""
        pipe = _mk_pipe(n_rows=5, chunk_size=5)
        ckpt = _fake_ckpt()
        pipe.restore(ckpt)
        got = pipe.checkpoint()
        assert got == ckpt
        # Must be a copy, not the same object
        assert got is not ckpt

    def test_mtp_iter_clears_pending_restore(self) -> None:
        """Starting MTP iteration consumes _pending_restore."""
        # Get a real checkpoint from an MTP pipe
        pipe1 = _mk_pipe(n_rows=3, chunk_size=3)
        items1 = list(pipe1)
        assert len(items1) == 3

        pipe2 = _mk_pipe(n_rows=3, chunk_size=3)
        it2 = iter(pipe2)
        next(it2)
        ckpt = pipe2.checkpoint()
        it2.close()

        # Restore into a new pipe — _pending_restore should be set
        pipe3 = _mk_pipe(n_rows=3, chunk_size=3)
        pipe3.restore(ckpt)
        assert pipe3._pending_restore is not None
        it3 = iter(pipe3)
        try:
            next(it3)
            # _iter_mtp passes _pending_restore to MTPPipeline and clears it
            assert pipe3._pending_restore is None
            assert pipe3._sp is not None
        finally:
            it3.close()


class TestPicklePreservesPendingRestore:
    """__getstate__ preserves _pending_restore through pickle roundtrip."""

    def test_pending_restore_survives_pickle(self) -> None:
        pipe = _mk_pipe(n_rows=5, chunk_size=5)
        ckpt = _fake_ckpt()
        pipe.restore(ckpt)
        assert pipe._pending_restore == ckpt

        pipe2 = cloudpickle.loads(cloudpickle.dumps(pipe))
        assert pipe2._pending_restore == ckpt
        # Runtime state should be stripped
        assert pipe2._engine is None
        assert pipe2._plan is None

    def test_pickle_strips_runtime_state(self) -> None:
        """Engine, plan, runtime_spec, and MTP handle are stripped."""
        pipe = _mk_pipe(mtp=False, n_rows=5, chunk_size=5)
        # Build engine by iterating
        list(pipe)
        assert pipe._engine is not None

        pipe2 = cloudpickle.loads(cloudpickle.dumps(pipe))
        assert pipe2._engine is None
        assert pipe2._plan is None
        assert pipe2._runtime_spec is None


class TestDaemonFallback:
    """mtp_mode falls back to inline in daemon processes."""

    def test_daemon_falls_back_to_inline_with_warning(self) -> None:
        import warnings

        pipe = _mk_pipe(n_rows=5, chunk_size=5)
        mock_proc = mock.MagicMock()
        mock_proc.daemon = True
        with (
            mock.patch("multiprocessing.current_process", return_value=mock_proc),
            warnings.catch_warnings(record=True) as w,
        ):
            warnings.simplefilter("always")
            records = list(pipe)

        assert len(records) == 5
        # No MTP process was spawned — fell back to inline
        assert pipe._sp is None
        # Engine was built in this process (inline path)
        assert pipe._engine is not None
        # Warning was emitted
        runtime_warnings = [x for x in w if issubclass(x.category, RuntimeWarning)]
        assert len(runtime_warnings) == 1
        assert "daemon" in str(runtime_warnings[0].message).lower()

    def test_daemon_fallback_applies_pending_restore(self) -> None:
        """restore() checkpoint is applied when daemon causes inline fallback."""
        import warnings

        # Get a real checkpoint from an inline pipe
        pipe1 = _mk_pipe(mtp=False, n_rows=10, chunk_size=10)
        it1 = iter(pipe1)
        first_items = [next(it1) for _ in range(3)]
        ckpt = pipe1.checkpoint()
        it1.close()

        # Build an MTP pipe, restore, then iterate under daemon mock
        pipe2 = _mk_pipe(n_rows=10, chunk_size=10)
        pipe2.restore(ckpt)

        mock_proc = mock.MagicMock()
        mock_proc.daemon = True
        with (
            mock.patch("multiprocessing.current_process", return_value=mock_proc),
            warnings.catch_warnings(record=True),
        ):
            warnings.simplefilter("always")
            remaining = list(pipe2)

        # Should resume from checkpoint, not replay from start
        all_items = list(_mk_pipe(mtp=False, n_rows=10, chunk_size=10))
        assert first_items + remaining == all_items


class TestInsideWorkerCompile:
    """compile() passes inside_worker flag to resolve_runtime_spec."""

    def test_compile_passes_inside_worker(self) -> None:
        """When inside_torch_worker() is True, process runners are demoted."""
        pipe = _mk_pipe(mtp=False, n_rows=5, chunk_size=5)
        pipe._options.runner = "process"
        # Reset cached spec
        pipe._runtime_spec = None

        with mock.patch(
            "zephon._internal.engine.inside_torch_worker", return_value=True
        ):
            spec = pipe._compile()
        # process should be demoted to threads inside a worker
        assert spec.stages[0].runner_type == "threads"

    def test_compile_without_worker_keeps_process(self) -> None:
        """When not inside a worker, process runner stays."""
        pipe = _mk_pipe(mtp=False, n_rows=5, chunk_size=5)
        pipe._options.runner = "process"
        pipe._runtime_spec = None

        with mock.patch(
            "zephon._internal.engine.inside_torch_worker", return_value=False
        ):
            spec = pipe._compile()
        assert spec.stages[0].runner_type == "process"


class TestExplainWithoutEngine:
    """Pipeline.explain() works without building an Engine."""

    def test_explain_returns_string(self) -> None:
        pipe = _mk_pipe(mtp=False, n_rows=5, chunk_size=5)
        text = pipe.explain()
        assert isinstance(text, str)
        assert "Stage[0]" in text
        # Should NOT have built an Engine
        assert pipe._engine is None

    def test_compile_returns_runtime_spec(self) -> None:
        pipe = _mk_pipe(mtp=False, n_rows=5, chunk_size=5)
        spec = pipe._compile()
        from zephon._internal.runtime_spec import RuntimeSpec

        assert isinstance(spec, RuntimeSpec)
        assert pipe._engine is None


class TestRestoreValidation:
    """restore() validates checkpoint structure eagerly."""

    def test_restore_rejects_non_dict(self) -> None:
        pipe = _mk_pipe(n_rows=5, chunk_size=5)
        with pytest.raises(TypeError, match="Expected dict"):
            pipe.restore("not a dict")  # type: ignore[arg-type]

    def test_restore_rejects_missing_keys(self) -> None:
        pipe = _mk_pipe(n_rows=5, chunk_size=5)
        with pytest.raises(ValueError, match="missing"):
            pipe.restore({"world": {"canonical_replicas": 1}})

    def test_restore_rejects_bad_world(self) -> None:
        pipe = _mk_pipe(n_rows=5, chunk_size=5)
        ckpt = _fake_ckpt()
        ckpt["world"] = "bad"
        with pytest.raises(ValueError, match="world must be a dict"):
            pipe.restore(ckpt)

    def test_restore_rejects_missing_canonical_replicas(self) -> None:
        pipe = _mk_pipe(n_rows=5, chunk_size=5)
        ckpt = _fake_ckpt()
        ckpt["world"] = {}
        with pytest.raises(ValueError, match="canonical_replicas"):
            pipe.restore(ckpt)

    def test_restore_rejects_bad_progress_entry(self) -> None:
        pipe = _mk_pipe(n_rows=5, chunk_size=5)
        ckpt = _fake_ckpt()
        ckpt["progress"] = {"0": {"chunk_id": 0}}  # missing 'offset'
        with pytest.raises(ValueError, match="missing required field 'offset'"):
            pipe.restore(ckpt)

    def test_restore_accepts_valid_checkpoint(self) -> None:
        pipe = _mk_pipe(n_rows=5, chunk_size=5)
        ckpt = _fake_ckpt()
        pipe.restore(ckpt)
        assert pipe._pending_restore == ckpt

    def test_restore_invokes_engine_migration_chain(self, monkeypatch) -> None:
        from zephon._internal.checkpoint import EngineStateV1
        from zephon._internal.checkpoint._migrations import (
            _MIGRATIONS,
            CURRENT_VERSIONS,
            register_migration,
        )

        monkeypatch.setitem(CURRENT_VERSIONS, "engine", 2)
        monkeypatch.setitem(_MIGRATIONS, "engine", {})

        called: list[int] = []

        def _engine_v1_to_v2(v1: EngineStateV1) -> dict:
            called.append(v1.version)
            return v1.to_dict()

        register_migration("engine", from_version=1, fn=_engine_v1_to_v2)

        pipe = _mk_pipe(n_rows=5, chunk_size=5)
        pipe.restore(_fake_ckpt())

        assert called == [1]


@pytest.mark.parametrize(
    ("option", "worker_ctx", "mtp_ctx", "expected"),
    [
        (None, "fork", None, "fork"),
        (False, "fork", "spawn", "spawn"),
        (True, "forkserver", "spawn", "spawn"),
    ],
)
def test_mtp_resolves_context_and_passes_gc_policy(
    monkeypatch: pytest.MonkeyPatch,
    option: bool | None,
    worker_ctx: str,
    mtp_ctx: str | None,
    expected: str,
) -> None:
    ctx = mock.Mock()
    ctx.Pipe.return_value = (mock.Mock(), mock.Mock())
    resolve = mock.Mock(return_value=ctx)
    monkeypatch.setattr(mtp, "_resolve_mp_context", resolve)
    monkeypatch.setattr(mtp, "NamedQueue", mock.Mock())
    monkeypatch.setattr(mtp, "_Prefetcher", mock.Mock())
    monkeypatch.setattr(mtp, "Finalize", mock.Mock())
    monkeypatch.setattr(mtp.threading, "Thread", mock.Mock())
    monkeypatch.setattr(cloudpickle, "dumps", lambda _pipeline: b"pipeline")
    pipeline = _mk_pipe(gc_freeze=option, mp_context=worker_ctx, mtp_mp_context=mtp_ctx)
    MTPPipeline(pipeline, _raw_item)
    resolve.assert_called_once_with(expected)
    assert pipeline._options.mp_context == worker_ctx
    assert ctx.Process.call_args.kwargs["kwargs"] == {
        "gc_freeze": option is not False,
        "pin_ids": (),
    }


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "failure", [None, "deserialize", "build", "iterate", "close", "signal"]
)
def test_mtp_gc_freeze_boundary_and_cleanup(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, failure: str | None
) -> None:
    events: list[str] = []
    guard = mock.Mock(close=lambda: events.append("guard.close"))

    def freeze(value: bool) -> mock.Mock:
        assert value is enabled
        events.append("guard")
        return guard

    monkeypatch.setattr(mtp, "GCFreeze", freeze)
    monkeypatch.setattr(mtp.signal, "signal", mock.Mock())
    monkeypatch.setattr(mtp, "setup_faulthandler", mock.Mock())
    monkeypatch.setattr(mtp, "_wait_for_shutdown", mock.Mock())
    engine = mock.Mock()

    def close() -> None:
        events.append("engine.close")
        if failure == "close":
            raise RuntimeError("close")

    engine.close = close

    def iterate() -> Iterator[Any]:
        if failure == "iterate":
            raise RuntimeError("iterate")
        if failure == "signal":
            raise SystemExit(0)
        yield from ()

    def build(**_kwargs: Any) -> tuple[Any, Any, bool]:
        events.append("build")
        if failure == "build":
            raise RuntimeError("build")
        return engine, iterate(), True

    def deserialize(_data: bytes) -> tuple[mock.Mock, mock.Mock]:
        events.append("deserialize")
        if failure == "deserialize":
            raise RuntimeError("deserialize")
        return mock.Mock(_build_raw_iter=build), mock.Mock()

    monkeypatch.setattr(cloudpickle, "loads", deserialize)
    output = mock.Mock()
    if failure == "signal":
        with pytest.raises(SystemExit):
            mtp._mtp_worker(
                b"pipeline", None, output, mock.Mock(), 2, gc_freeze=enabled
            )
    else:
        mtp._mtp_worker(b"pipeline", None, output, mock.Mock(), 2, gc_freeze=enabled)
    assert events[:2] == ["guard", "deserialize"]
    assert events[-1] == "guard.close"
    if failure not in ("deserialize", "build"):
        assert events[-2] == "engine.close"
    if failure in ("deserialize", "build", "iterate"):
        assert isinstance(output.put.call_args.args[0], mtp._ErrorSentinel)


def test_mtp_rejected_start_closes_ipc(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = mock.Mock()
    parent, child = ctx.Pipe.return_value = (mock.Mock(), mock.Mock())
    monkeypatch.setattr(mtp, "_resolve_mp_context", lambda _: ctx)
    queue = mock.Mock()
    monkeypatch.setattr(mtp, "NamedQueue", lambda *args, **kwargs: queue)
    calls = mock.Mock()
    monkeypatch.setattr(cloudpickle, "dumps", calls.serialize)
    calls.guard.side_effect = RuntimeError("unsafe fork")
    monkeypatch.setattr(mtp, "protect_fork", calls.guard)
    pipeline = _mk_pipe()
    with pytest.raises(RuntimeError, match="unsafe fork"):
        MTPPipeline(pipeline, _raw_item)
    ctx.Process.return_value.start.assert_not_called()
    assert calls.mock_calls == [
        mock.call.serialize((pipeline, _raw_item)),
        mock.call.guard(ctx),
    ]
    for resource in (parent, child, queue):
        resource.close.assert_called_once_with()


@pytest.mark.parametrize("final", [False, True])
def test_checkpoint_before_first_record_returns_pending_catalog_pins(
    final: bool,
) -> None:
    engine = mock.Mock()
    engine._ctx = {
        "datasets_by_id": {3: mock.Mock(_catalog_handle=mock.sentinel.handle)}
    }
    state = engine._state_dict_local.return_value = {"progress": {}}
    worker = object.__new__(MTPPipeline)
    worker._closed = False
    worker._process = mock.Mock()
    worker._main_conn = mock.Mock()
    target = mock.Mock()
    worker._pin_targets = {3: target}

    def answer(request: tuple[int, tuple[int, ...]]) -> None:
        tag, ids = request
        assert (tag, ids) == (_LOCAL_CHECKPOINT, (3,))
        reply = mock.Mock()
        _handle_ctrl_msg(tag, ids, {}, engine, reply)
        worker._main_conn.recv.return_value = reply.send.call_args.args[0]

    worker._main_conn.send.side_effect = answer
    if final:
        worker.capture_final_state(local=True)
    else:
        assert worker.checkpoint(local=True) is state
    target._pin_catalog.assert_called_once_with(
        mock.sentinel.handle, engine._catalog_dir
    )
    worker._main_conn.send.assert_called_once_with((_LOCAL_CHECKPOINT, (3,)))
    assert worker._last_state is state
    assert not worker._pin_targets


@pytest.mark.parametrize(
    ("checkpoint", "needs_priming", "expect_prime"),
    [(None, True, True), (None, False, False), ({"version": 2}, True, False)],
    ids=["explicit-start", "primed-in-trainer", "restored-ratios"],
)
def test_worker_primes_only_pending_token_ratios(
    monkeypatch: pytest.MonkeyPatch,
    checkpoint: dict[str, int] | None,
    needs_priming: bool,
    expect_prime: bool,
) -> None:
    pipe = mock.Mock()
    pipe.ws.requires_token_priming = needs_priming
    pipe._build_raw_iter.return_value = (mock.Mock(), iter(()), True)
    monkeypatch.setattr(cloudpickle, "loads", lambda _: (pipe, _raw_item))
    monkeypatch.setattr(mtp.signal, "signal", mock.Mock())
    monkeypatch.setattr(mtp, "setup_faulthandler", mock.Mock())
    monkeypatch.setattr(mtp, "_wait_for_shutdown", mock.Mock())
    mtp._mtp_worker(
        b"pipeline", checkpoint, mock.Mock(), mock.Mock(), 2, gc_freeze=False
    )
    expected = [mock.call._build_raw_iter(restore_ckpt=checkpoint)]
    if expect_prime:
        expected.insert(0, mock.call._prime_worksource(in_mtp=True))
    assert [
        call
        for call in pipe.method_calls
        if call[0] in {"_prime_worksource", "_build_raw_iter"}
    ] == expected
