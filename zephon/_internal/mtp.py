# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""MTP mode: subprocess-based pipeline execution with seq-number ACK protocol.

The Engine runs in a non-daemon subprocess for GIL isolation.  Items flow
from the subprocess to the main process via a bounded ``NamedQueue``.
Acknowledgements flow back via a ``mp.Pipe`` as lightweight ``(tag, seq)``
tuples — the full ``NotifyPayload`` never crosses the process boundary.

Protocol overview::

    [Subprocess]                              [Main Process]
    extract NotifyArgs into pending[seq]
    collate visible data if configured
    data_q.put((value, seq)) or put(seq) ────> pop message
                                             ctrl_conn.send((_ACK, seq))
    apply pending.pop(seq) on ACK     <────── yield visible value

Prefetch thread
---------------
A low-priority ``_Prefetcher`` thread in the main process drains ``data_q``
into a small local buffer so ``next()`` pops an already-deserialized item
instead of paying the IPC recv + unpickle inline.  The protocol above is
unchanged: the thread never ACKs, so buffered items are still un-ACK'd —
absent from ``state_dict()``, replayed on restore — and ACKs happen at pop
time on the training thread.  ``RuntimeOptions.mtp_prefetch``: None = auto,
0 = disabled.

Shutdown
--------
The subprocess checks ``ctrl_conn`` between items and while the queue is full.
After a stop or error marker it keeps serving control messages until the
trainer closes or exits. When the main process calls ``close()`` during
partial iteration the subprocess is typically blocked inside
``next(iterator)`` producing the next item and cannot see the pipe message.

This is different from ``ProcessStageRunner``, where stop signals travel on
the *same* queues workers read data from, so they are always visible.  Here
the control channel is separate from the data path.

To handle this we use a SIGTERM escalation strategy:

1. Send ``_SHUTDOWN`` on ``ctrl_conn`` (works if subprocess is idle or in
   ``_wait_for_shutdown``).
2. Short 200 ms grace period for the pipe path.
3. ``terminate()`` → SIGTERM.  The subprocess installs a handler that raises
   ``SystemExit``, unwinding into the ``finally`` block which calls
   ``engine.close()`` for clean runner shutdown.
4. 5 s grace for ``engine.close()`` to finish.
5. ``kill()`` → SIGKILL as last resort.

``multiprocessing.util.Finalize`` (with ``exitpriority=10``) ensures this
sequence runs during interpreter exit *before* ``multiprocessing`` tries to
join non-daemon children — preventing the process from blocking exit.
"""

from __future__ import annotations

import ctypes
import multiprocessing as mp
import os
import queue as _queue_mod
import signal
import sys
import threading
import time
import traceback
import warnings
from collections import deque
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from multiprocessing.context import BaseContext
from multiprocessing.util import Finalize
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Generic,
    Iterator,
    Literal,
    TypeVar,
    cast,
)

from zephon._internal.notify import (
    NotifyArgs,
    _apply_notify_args,
    _extract_notify_args,
    should_notify,
)
from zephon._internal.runners.queue import NamedQueue, QueueFeederError
from zephon._internal.utils.fault_handling import setup_faulthandler
from zephon._internal.utils.fork_safety import protect_fork
from zephon._internal.utils.gc_freeze import GCFreeze, resolve_gc_freeze
from zephon._internal.utils.ipc import (
    DEFAULT_IPC_TRANSPORT,
    DEFAULT_MTP_BUFFER_BYTES,
    QueueTransportError,
)
from zephon._internal.utils.rank import rank_ctx
from zephon.observability.mtp_stats import MTPQueueStats
from zephon.options import IpcTransport
from zephon.types import StreamItem

if TYPE_CHECKING:
    from zephon._internal.io.catalog import ShardCatalogHandle
    from zephon._internal.pipeline import Pipeline
    from zephon.io.dataset import Dataset

_T = TypeVar("_T")


def _resolve_mp_context(spec: BaseContext | str | None) -> BaseContext:
    """Normalize a ``RuntimeOptions.mp_context`` spec to a context (default spawn).

    Mirrors ``Engine._resolve_mp_context``; keep the two in sync.
    """
    if spec is None:
        return mp.get_context("spawn")
    if isinstance(spec, str):
        return mp.get_context(spec)
    return spec


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Time allowed for an outstanding checkpoint request.
_CHECKPOINT_TIMEOUT_S: float = 300.0
_PARENT_POLL_S: float = 5.0

# ---------------------------------------------------------------------------
# IPC message tags
# ---------------------------------------------------------------------------

_ACK = 0
_CHECKPOINT = 1
_SHUTDOWN = 2
_STATE_DICT = 3
_CHECKPOINT_ERROR = 4
_LOCAL_CHECKPOINT = 5


# ---------------------------------------------------------------------------
# Sentinels placed on data_q by the subprocess
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _StopSentinel:
    """The next expected sequence at normal end of iteration."""

    seq: int


@dataclass(slots=True)
class _ErrorSentinel:
    """Terminal failure from the subprocess or prefetch thread."""

    tb: str
    source: Literal["engine", "collate", "prefetch"] = "engine"


@dataclass(slots=True)
class _CatalogPins:
    directory: Path
    handles: dict[int, ShardCatalogHandle]

    @classmethod
    def from_engine(cls, engine: Any, ids: tuple[int, ...]) -> _CatalogPins:
        datasets = engine._ctx["datasets_by_id"]
        return cls(engine._catalog_dir, {i: datasets[i]._catalog_handle for i in ids})


@dataclass(slots=True)
class _CheckpointReply:
    state: dict[str, Any]
    # The shards in state were snapshotted before the coordinator completed this round.
    last_round_id: str | None
    pins: _CatalogPins | None = None


class _CheckpointFailureReported(Exception):
    """Checkpoint failed after its traceback was sent on the control pipe."""


# ---------------------------------------------------------------------------
# Prefetch thread
# ---------------------------------------------------------------------------

# Auto capacity for mtp_prefetch=None: a small slice of the IPC queue depth.
_PREFETCH_CAPACITY_DIVISOR = 10
_PREFETCH_MIN_CAPACITY = 4

# +10 ≈ 1/10 CFS weight — training wins CPU; lower would risk GIL priority inversion.
_PREFETCH_NICE_DELTA = 10


def _prefetch_capacity(buffer_size: int) -> int:
    """Local prefetch buffer size for a given IPC queue depth."""
    return max(_PREFETCH_MIN_CAPACITY, buffer_size // _PREFETCH_CAPACITY_DIVISOR)


def _lower_thread_priority() -> None:
    """Best-effort renice of the calling thread (Linux threads are kernel tasks)."""
    if sys.platform != "linux":
        return
    try:
        tid = threading.get_native_id()
        nice = os.getpriority(os.PRIO_PROCESS, tid)
        os.setpriority(os.PRIO_PROCESS, tid, min(19, nice + _PREFETCH_NICE_DELTA))
    except OSError:
        pass


class _Prefetcher:
    """Single reader of ``data_q``: a bounded relay in front of the consumer.

    With ``capacity > 0`` a drain thread pre-pops messages into a local deque
    so ``get()`` returns already-deserialized items; with ``capacity <= 0``
    there is no thread and ``get()`` reads ``data_q`` directly.  Both modes
    are transparent: messages come out in order, and exceptions from
    ``data_q.get()`` (e.g. one-shot ``QueueFeederError`` poisons) re-raise at
    their stream position.

    Never sends ACKs, so buffered messages stay checkpoint-invisible:
    un-ACK'd, absent from ``state_dict()``, replayed on restore.

    The thread parks when the buffer is full and lowers its own scheduling
    priority so the training loop wins CPU contention (Linux only).
    """

    # data_q poll interval — bounds stop() latency, not throughput.
    _GET_POLL_S = 0.5

    def __init__(
        self,
        data_q: mp.Queue,  # type: ignore[type-arg]
        capacity: int,
        *,
        pin_device: int | None = None,
    ) -> None:
        self._data_q = data_q
        self._capacity = capacity
        self._buf: deque[Any] = deque()
        lock = threading.Lock()
        self._not_empty = threading.Condition(lock)
        self._not_full = threading.Condition(lock)
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        if capacity > 0:
            self._thread = threading.Thread(
                target=self._loop,
                args=(pin_device,),
                name="zephon-mtp-prefetch",
                daemon=True,
            )
            self._thread.start()

    def _loop(self, pin_device: int | None) -> None:
        _lower_thread_priority()
        try:
            pin = None
            if pin_device is not None:
                import torch

                from zephon._internal.pin_memory import pin_output

                torch.cuda.set_device(pin_device)
                pin = pin_output
            self._drain(pin)
            return
        except BaseException:
            # Device setup and pinning failures occupy their stream position,
            # just like a producer failure. Teardown can discard them without ACK.
            self._publish(
                _ErrorSentinel(
                    tb=f"Trainer prefetch thread:\n{traceback.format_exc()}",
                    source="prefetch",
                )
            )

        # Leave the exception handler to release tensors held by the traceback.
        # Final-state capture still needs a reader to unblock the producer,
        # including a producer trying to enqueue its own terminal error.
        self._drain(None)

    def _publish(self, msg: Any) -> None:
        with self._not_empty:
            if not self._stop_evt.is_set():
                self._buf.append(msg)
                self._not_empty.notify()

    def _drain(self, pin: Callable[[object], object] | None) -> None:
        while not self._stop_evt.is_set():
            with self._not_full:
                while len(self._buf) >= self._capacity and not self._stop_evt.is_set():
                    self._not_full.wait()
            if self._stop_evt.is_set():
                return
            try:
                msg = self._data_q.get(timeout=self._GET_POLL_S)
            except _queue_mod.Empty:
                continue
            except QueueFeederError as exc:
                # One-shot poison message — the queue stream continues past it.
                msg, terminal = exc, False
            except BaseException as exc:  # noqa: BLE001 — re-raised on get()
                msg, terminal = exc, True
            else:
                terminal = isinstance(msg, (_StopSentinel, _ErrorSentinel))
                if pin is not None and isinstance(msg, tuple):
                    # Only data carries a value. Controls are bare sequences.
                    msg = (pin(msg[0]), msg[1])
            self._publish(msg)
            if terminal:
                return

    @property
    def buffered(self) -> int:
        """Buffer depth, sampled without locking — may lag by an item."""
        return len(self._buf)

    def get(self, timeout: float) -> Any:
        """Pop the next message; raises ``queue.Empty`` on timeout."""
        if self._thread is None:
            return self._data_q.get(timeout=timeout)
        deadline = time.monotonic() + timeout
        with self._not_empty:
            while not self._buf:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise _queue_mod.Empty
                self._not_empty.wait(timeout=remaining)
            msg = self._buf.popleft()
            self._not_full.notify()
        # The drain thread stores exceptions it hit as buffer entries so they
        # surface here in arrival order. User values always travel inside tuples.
        if isinstance(msg, BaseException):
            raise msg
        return msg

    def stop(self) -> None:
        """Stop the drain thread, discarding buffered (never-ACK'd) messages."""
        if self._thread is None:
            return
        self._stop_evt.set()
        with self._not_full:
            self._not_full.notify()
        self._thread.join(timeout=self._GET_POLL_S + 5.0)
        with self._not_empty:
            self._buf.clear()


# ---------------------------------------------------------------------------
# MTP worker (runs in child process)
# ---------------------------------------------------------------------------


def _mtp_worker(
    pipeline_bytes: bytes,
    restore_ckpt: dict[str, Any] | None,
    data_q: mp.Queue,  # type: ignore[type-arg]
    ctrl_conn: Connection,
    buffer_size: int,
    inflight_shm: ctypes.Array[ctypes.c_int] | None = None,
    *,
    gc_freeze: bool = True,
    pin_ids: tuple[int, ...] = (),
) -> None:
    """Entry point for the MTP worker subprocess.

    Runs in a non-daemon child process.  Deserializes the pipeline,
    builds the Engine, iterates items, and communicates via IPC.
    """
    # Ignore SIGINT in the subprocess — let the main process handle Ctrl-C
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    setup_faulthandler()

    # Handle SIGTERM gracefully: raise SystemExit so the finally block
    # runs engine.close() (clean runner shutdown).  Without this the
    # default SIGTERM handler hard-kills the process and any child
    # workers become orphans.
    def _sigterm_handler(_signum: int, _frame: Any) -> None:
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _sigterm_handler)

    import cloudpickle

    engine = None
    freezer = None
    try:
        # Freeze before deserialization so the new engine and its buffers
        # remain outside the frozen generation.
        freezer = GCFreeze(gc_freeze)
        pipeline, convert = cloudpickle.loads(pipeline_bytes)
        # start() leaves token calibration to this child. Plain iter() primes in
        # the trainer and sends the ratios here. A restore loads its saved ratios.
        if restore_ckpt is None and pipeline.ws.requires_token_priming:
            pipeline._prime_worksource(in_mtp=True)
        # We cannot iterate the pipeline directly (``for item in pipeline``)
        # because (a) with mtp_mode=True the pipeline's __iter__ would
        # recursively spawn another MTP subprocess, and (b) the inline path
        # applies notifications immediately on yield, whereas MTP defers
        # them until the main process ACKs each item.  _build_raw_iter()
        # gives us the engine iterator without notification wrapping.
        engine, iterator, use_monotone = pipeline._build_raw_iter(
            restore_ckpt=restore_ckpt,
        )

        if inflight_shm is not None:
            engine.attach_inflight_counter(inflight_shm)

        # Pending notify args indexed by sequence number.  Only lightweight
        # NamedTuples of scalars/cursors — never retains the full item payload.
        pending: dict[int, NotifyArgs] = {}
        seq = 0

        failure: _ErrorSentinel | None = None
        for item in iterator:
            if pin_ids:
                # Iterating starts process runners. Start the queue feeder only after
                # their first launch, just as for an ordinary data message.
                data_q.put(_CatalogPins.from_engine(engine, pin_ids))
                pin_ids = ()
            # Extract lightweight notify args now (before the item leaves
            # scope), so pending never holds full payloads.  All items
            # including tombstones go through the ACK path to preserve
            # notification ordering.
            # Flush and EOD have dummy cursors. Omit them from pending so their
            # ACKs cannot report false progress to the engine.
            # Internal controls need an ordered ACK; their payload stays in the child.
            message = seq
            if should_notify(item):
                notify = _extract_notify_args(item, use_monotone)
                if notify.delivered:
                    try:
                        message = (convert(item), seq)
                    except Exception:
                        # Stop producing immediately. Earlier values can still be
                        # received and checkpointed before the consumer sees the error.
                        failure = _ErrorSentinel(
                            tb=f"collate() failed at sequence {seq}:\n{traceback.format_exc()}",
                            source="collate",
                        )
                        break
                pending[seq] = notify

            # Put item on queue, draining ctrl while waiting if queue is full
            while True:
                try:
                    data_q.put(message, timeout=0.05)
                    break
                except _queue_mod.Full:
                    if _drain_ctrl(ctrl_conn, pending, engine):
                        return

            seq += 1

            # Opportunistically drain control messages without blocking
            if _drain_ctrl(ctrl_conn, pending, engine):
                return

        if pin_ids:  # Empty stream: no first item carried the discovery result.
            data_q.put(_CatalogPins.from_engine(engine, pin_ids))
        # Use timeout+drain like the item put loop: the main process may
        # not have consumed all items yet, so the queue could be full.
        terminal = failure if failure is not None else _StopSentinel(seq)
        while True:
            try:
                data_q.put(terminal, timeout=0.05)
                break
            except _queue_mod.Full:
                if _drain_ctrl(ctrl_conn, pending, engine):
                    return
        _wait_for_shutdown(ctrl_conn, pending, engine)

    except _CheckpointFailureReported as exc:
        # The caller already has the traceback via the control pipe. Keep any
        # in-progress frame readable until the trainer stops its reader.
        _wait_for_shutdown(ctrl_conn, {}, None, failure=str(exc))
    except Exception:
        tb = traceback.format_exc()
        try:
            error = _ErrorSentinel(tb=tb)
            while True:
                try:
                    data_q.put(error, timeout=0.05)
                    break
                except _queue_mod.Full:
                    while ctrl_conn.poll():
                        tag, _ = ctrl_conn.recv()
                        if _handle_failed_ctrl(tag, tb, ctrl_conn):
                            return
            # put() admitted the error to the feeder's local buffer. Even if the
            # feeder has flushed, earlier records still need a live ACK endpoint.
            _wait_for_shutdown(ctrl_conn, {}, None, failure=tb)
        except (EOFError, OSError, QueueTransportError):
            pass
    finally:
        # Ignore further SIGTERM during cleanup so engine.close() isn't
        # interrupted by a second terminate() from the main process.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        # The trainer has stopped reading. A feeder writing an unread batch
        # must not block exit, including on shutdown from a full put loop.
        data_q.cancel_join_thread()
        try:
            if engine is not None:
                engine.close()
        except Exception:
            pass
        finally:
            if freezer is not None:
                freezer.close()


def _handle_ctrl_msg(
    tag: int,
    val: Any,
    pending: dict[int, NotifyArgs],
    engine: Any,
    ctrl_conn: Connection,
) -> bool:
    """Dispatch a single control message. Returns True if SHUTDOWN."""
    if tag == _ACK:
        notify = pending.pop(val, None)
        if notify is not None:
            _apply_notify_args(engine, notify)
    elif tag in (_CHECKPOINT, _LOCAL_CHECKPOINT):
        try:
            state = (
                engine._state_dict_local()
                if tag == _LOCAL_CHECKPOINT
                else engine.state_dict()
            )
            # A checkpoint can arrive before the trainer has read the first item.
            pins = _CatalogPins.from_engine(engine, val) if val else None
            ctrl_conn.send(
                (_STATE_DICT, _CheckpointReply(state, engine._last_round_id, pins))
            )
        except Exception:
            # The caller is blocked in checkpoint(), not consuming data_q, so
            # report the failure on the control pipe. A failed checkpoint may
            # have mutated aggregation state, so stop using this engine.
            tb = traceback.format_exc()
            try:
                ctrl_conn.send((_CHECKPOINT_ERROR, tb))
            finally:
                raise _CheckpointFailureReported(tb) from None
    elif tag == _SHUTDOWN:
        return True
    return False


def _drain_ctrl(
    ctrl_conn: Connection,
    pending: dict[int, NotifyArgs],
    engine: Any,
) -> bool:
    """Non-blocking drain of control messages. Returns True if SHUTDOWN seen."""
    while ctrl_conn.poll(0):
        tag, val = ctrl_conn.recv()
        if _handle_ctrl_msg(tag, val, pending, engine, ctrl_conn):
            return True
    return False


def _handle_failed_ctrl(tag: int, tb: str, ctrl_conn: Connection) -> bool:
    """Drain ACKs without touching a failed engine and reject both checkpoint kinds."""
    if tag in (_CHECKPOINT, _LOCAL_CHECKPOINT):
        ctrl_conn.send((_CHECKPOINT_ERROR, tb))
    return tag == _SHUTDOWN


def _wait_for_shutdown(
    ctrl_conn: Connection,
    pending: dict[int, NotifyArgs],
    engine: Any,
    *,
    failure: str | None = None,
) -> None:
    """Serve a finished or failed stream until its trainer closes or exits."""
    parent = mp.parent_process()
    assert parent is not None and parent.pid is not None  # MTP child entry point
    while True:
        try:
            ready = wait([ctrl_conn, parent.sentinel], timeout=_PARENT_POLL_S)
            if parent.sentinel in ready:
                return
            if not ready:
                # A forked sibling can keep both pipes open after trainer death.
                # Under forkserver the trainer PID differs from os.getppid().
                if os.name == "posix":
                    try:
                        os.kill(parent.pid, 0)
                    except ProcessLookupError:
                        return
                    except PermissionError:
                        pass  # The trainer exists under a different UID.
                continue
            tag, val = ctrl_conn.recv()
        except (EOFError, OSError):
            return
        if failure is not None:
            if _handle_failed_ctrl(tag, failure, ctrl_conn):
                return
        elif _handle_ctrl_msg(tag, val, pending, engine, ctrl_conn):
            return


# ---------------------------------------------------------------------------
# Shutdown helper — shared by MTPPipeline.close() and Finalize
# ---------------------------------------------------------------------------


def _shutdown_process(
    process: mp.Process,
    main_conn: Connection,
    data_q: mp.Queue,  # type: ignore[type-arg]
) -> None:
    """Send SHUTDOWN, escalate if needed and close IPC."""
    # The prefetcher has stopped. The worker polls control even on a full
    # queue and can now abandon its feeder. Reading again risks blocking on
    # a partial pipe frame, for which get() has no timeout.
    if isinstance(data_q, NamedQueue) and data_q.supports_abort:
        data_q.abort()
    try:
        main_conn.send((_SHUTDOWN, None))
    except (BrokenPipeError, OSError):
        pass

    # Short grace for pipe-based SHUTDOWN.
    process.join(timeout=0.2)

    # SIGTERM → SystemExit → finally → engine.close()
    if process.is_alive():
        process.terminate()
        process.join(timeout=5)

    # Last resort.
    if process.is_alive():
        process.kill()
        process.join(timeout=2)

    try:
        main_conn.close()
    except Exception:
        pass
    try:
        data_q.close()
        data_q.join_thread()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# MTPPipeline — main-process handle
# ---------------------------------------------------------------------------


class MTPPipeline(Generic[_T]):
    """Main-process handle managing the MTP worker subprocess and IPC.

    Usage::

        sp = MTPPipeline(pipeline, convert, restore_ckpt=None)
        for item in sp:
            train(item)
        sp.close()

    A ``_Prefetcher`` thread keeps a small local buffer ahead of the
    consumer so ``next()`` normally returns without touching IPC
    (``prefetch``: None = auto-size from ``buffer_size``, 0 = disabled).
    """

    # Shared-memory array size for per-lane inflight counts.
    # Lane IDs are small integers (typically 0..dp_degree*replicas).
    _INFLIGHT_SHM_LANES: int = 256
    _pin_targets: dict[int, Dataset] | None = None
    _worker_failed: bool = False

    def __init__(
        self,
        pipeline: Pipeline,
        convert: Callable[[StreamItem], _T],
        *,
        buffer_size: int = 16,
        buffer_bytes: int = DEFAULT_MTP_BUFFER_BYTES,
        transport: IpcTransport = DEFAULT_IPC_TRANSPORT,
        prefetch: int | None = None,
        restore_ckpt: dict[str, Any] | None = None,
    ) -> None:
        import cloudpickle

        self._pin_targets = {
            i: ds
            for i, ds in pipeline.ws.datasets_by_id.items()
            if ds._needs_catalog_pin()
        }
        self._buffer_size = buffer_size
        capacity = _prefetch_capacity(buffer_size) if prefetch is None else prefetch
        pin_memory = pipeline._options.pin_memory
        if pin_memory and capacity <= 0:
            raise ValueError(
                "pin_memory=True requires mtp_prefetch >= 1 (or None for auto)"
            )
        gc_freeze = resolve_gc_freeze(pipeline._options.gc_freeze, mtp=True)

        # The coordinator and its IPC primitives must use the same context.
        opts = pipeline._options
        ctx = _resolve_mp_context(
            opts.mp_context if opts.mtp_mp_context is None else opts.mtp_mp_context
        )
        self.convert = convert
        self.checkpoint_only = False
        # Serializing user objects can initialize native runtimes in the trainer.
        pipeline_bytes = cloudpickle.dumps((pipeline, convert))

        # NamedQueue over plain ctx.Queue: feeder serialization failures
        # raise QueueFeederError on get() instead of silently dropping
        # items, and the socketpair transport gives the feeder buffer_bytes
        # of run-ahead (a pipe caps at 64 KiB).
        self._data_q: NamedQueue = NamedQueue(
            "mtp-data",
            maxsize=buffer_size,
            ctx=ctx,
            transport=transport,
            buffer_bytes=buffer_bytes,
        )

        # Control pipe: main_conn (main process) ↔ sub_conn (subprocess)
        self._main_conn, sub_conn = ctx.Pipe()

        # Shared-memory inflight counter: subprocess writes, main reads.
        # RawArray (no lock) — single-int writes are atomic on x86/ARM and
        # we tolerate reading a slightly stale value.
        self._inflight_shm: ctypes.Array[ctypes.c_int] = ctx.RawArray(
            ctypes.c_int, self._INFLIGHT_SHM_LANES
        )

        self._process = cast(Any, ctx).Process(
            target=_mtp_worker,
            args=(
                pipeline_bytes,
                restore_ckpt,
                self._data_q,
                sub_conn,
                buffer_size,
                self._inflight_shm,
            ),
            kwargs={"gc_freeze": gc_freeze, "pin_ids": tuple(self._pin_targets)},
            daemon=False,
            name="zephon-mtp-worker",
        )
        try:
            with protect_fork(ctx):
                self._process.start()
        except BaseException:
            self._main_conn.close()
            self._data_q.close()
            raise
        finally:
            # Close the subprocess end of the pipe in the trainer.
            sub_conn.close()

        self._closed = False
        self._exhausted = False
        self._last_state: dict[str, Any] | None = None
        self._last_state_is_local = False
        self.last_round_id: str | None = None

        # All data_q reads go through the prefetcher (single reader).  With
        # capacity 0 it is a plain passthrough; otherwise a low-priority
        # thread pre-pops messages so __iter__ never blocks on IPC.
        try:
            pin_device = None
            if pin_memory:
                # Resolve on the trainer thread, after the child has started so
                # enabling pinning doesn't initialize CUDA ahead of a fork.
                import torch

                if not torch.cuda.is_available():
                    raise RuntimeError(
                        "pin_memory=True requires CUDA-enabled PyTorch and an available GPU"
                    )
                pin_device = torch.cuda.current_device()
            self._prefetch = _Prefetcher(self._data_q, capacity, pin_device=pin_device)
        except BaseException:
            _shutdown_process(self._process, self._main_conn, self._data_q)
            raise

        # multiprocessing.util.Finalize runs inside _exit_function's
        # _run_finalizers(0) — guaranteed BEFORE non-daemon children are
        # joined, regardless of atexit registration order.
        self._finalizer = Finalize(
            self,
            MTPPipeline._static_close,
            args=(self._process, self._main_conn, self._data_q, self._prefetch),
            exitpriority=10,
        )

        # Reports unexpected subprocess death even when the consumer
        # isn't iterating (e.g. training is busy on the GPU); the
        # ``is_alive()`` check in ``__iter__`` only runs while the
        # consumer is blocked on ``data_q``.
        self._watchdog_stop = threading.Event()
        self._watchdog = threading.Thread(
            target=self._watchdog_loop,
            name="zephon-mtp-watchdog",
            daemon=True,
        )
        self._watchdog.start()

    def _watchdog_loop(self) -> None:
        """Poll the subprocess and shout to stderr on unexpected death."""
        while not self._watchdog_stop.wait(timeout=5.0):
            if self._closed or self._exhausted or sys.is_finalizing():
                return
            if not self._process.is_alive():
                exitcode = self._process.exitcode
                if self._process.pid is not None:
                    self._data_q.check_dead_process(self._process.pid)
                print(
                    "\n"
                    + "!" * 78
                    + "\n"
                    + f"[zephon] MTP subprocess (sub_pid={self._process.pid}) "
                    + f"DIED UNEXPECTEDLY with exit code {exitcode}. "
                    + f"({rank_ctx()})\n"
                    + "         The main process is still running; subsequent "
                    + "iteration will raise RuntimeError.\n"
                    + "         Common causes: OOM (exit=-9/-6), segfault "
                    + "(exit=-11), unhandled exception inside the pipeline.\n"
                    + "!" * 78,
                    file=sys.stderr,
                    flush=True,
                )
                return

    @staticmethod
    def _static_close(
        process: mp.Process,
        main_conn: Connection,
        data_q: mp.Queue,  # type: ignore[type-arg]
        prefetch: _Prefetcher,
    ) -> None:
        """Ensure subprocess is shut down — used by Finalize."""
        if isinstance(data_q, NamedQueue):
            data_q.abort()
        prefetch.stop()
        _shutdown_process(process, main_conn, data_q)

    def _adopt_catalog_pins(self, pins: _CatalogPins) -> None:
        targets = self._pin_targets
        if targets:
            for i, handle in pins.handles.items():
                targets[i]._pin_catalog(handle, pins.directory)
            self._pin_targets = None

    def _request_checkpoint(self, local: bool) -> None:
        targets = self._pin_targets
        self._main_conn.send(
            (
                _LOCAL_CHECKPOINT if local else _CHECKPOINT,
                tuple(targets) if targets else None,
            )
        )

    def _remember_checkpoint(
        self, reply: _CheckpointReply, local: bool
    ) -> dict[str, Any]:
        if reply.pins is not None:
            self._adopt_catalog_pins(reply.pins)
        self._last_state = reply.state
        self._last_state_is_local = local
        self.last_round_id = reply.last_round_id
        return reply.state

    def __iter__(self) -> Iterator[_T]:
        """Yield items from the prefetch buffer, ACKing each on dequeue.

        ACKs are sent here — not in the prefetch thread — so an item is
        marked consumed only when the training loop actually receives it.
        """
        expected_seq = 0

        def acknowledge(seq: int) -> None:
            nonlocal expected_seq
            # An unpickler may raise queue.Empty after consuming the item.
            # Never advance the checkpoint past a skipped message.
            if seq != expected_seq:
                raise RuntimeError(
                    f"MTP pipeline missing sequence {expected_seq}, received {seq}"
                )
            self._main_conn.send((_ACK, seq))
            expected_seq += 1

        while True:
            # Poll with timeout so we can detect a dead subprocess
            # instead of blocking forever.
            while True:
                try:
                    msg: (
                        tuple[_T, int]
                        | int
                        | _CatalogPins
                        | _StopSentinel
                        | _ErrorSentinel
                    ) = self._prefetch.get(timeout=5.0)
                    break
                except _queue_mod.Empty:
                    if not self._process.is_alive():
                        self._exhausted = True
                        exitcode = self._process.exitcode
                        raise RuntimeError(
                            f"MTP subprocess exited unexpectedly (exit code {exitcode})"
                        )
                    # Subprocess alive but slow — retry.
                except QueueTransportError as exc:
                    self._exhausted = True
                    raise RuntimeError(
                        "MTP subprocess data transport failed "
                        f"(pid {self._process.pid}, exit code {self._process.exitcode})"
                    ) from exc

            if isinstance(msg, tuple):
                # Data arrives as (value, seq). Storing the value separately
                # would keep the batch alive across control records.
                acknowledge(msg[1])
                yield msg[0]
            elif isinstance(msg, _CatalogPins):
                self._adopt_catalog_pins(msg)
            elif isinstance(msg, _ErrorSentinel):
                self._exhausted = True
                self._worker_failed = msg.source == "engine"
                raise RuntimeError(f"MTP pipeline failed:\n{msg.tb}")
            elif isinstance(msg, _StopSentinel):
                # Only the final count can reveal a missing last batch.
                if msg.seq != expected_seq:
                    raise RuntimeError(
                        f"MTP pipeline missing sequence {expected_seq}, received {msg.seq}"
                    )
                self._exhausted = True
                return
            else:
                # A control record carries only its sequence number.
                acknowledge(msg)

    def queue_stats(self) -> MTPQueueStats:
        """Sample the hand-off queue occupancy."""
        try:
            depth = self._data_q.qsize()
        except NotImplementedError:  # macOS: sem_getvalue is unsupported
            depth = -1
        return MTPQueueStats(
            depth=depth,
            capacity=self._buffer_size,
            staged_bytes=self._data_q.staged_bytes(),
            prefetch_depth=self._prefetch.buffered,
        )

    def inflight_summary(self) -> dict[int, int]:
        """Read per-lane inflight chunk counts from shared memory.

        Non-blocking — reads whatever the subprocess last wrote.
        Returns ``{lane_id: count}`` for lanes with count > 0.
        """
        return {
            lane: count
            for lane in range(self._INFLIGHT_SHM_LANES)
            if (count := self._inflight_shm[lane]) > 0
        }

    def checkpoint(
        self, *, timeout: float = _CHECKPOINT_TIMEOUT_S, local: bool = False
    ) -> dict[str, Any]:
        """Request a checkpoint from the subprocess Engine.

        Returns ``engine.state_dict()`` by default. ``local=True`` returns this
        rank's acknowledged progress from ``engine._state_dict_local()``.

        Correctness note: ``_CHECKPOINT`` and all prior ``_ACK`` messages
        travel on the **same** ``mp.Pipe`` (FIFO).  The subprocess reads
        them sequentially in ``_drain_ctrl``, so every ACK sent before
        ``_CHECKPOINT`` is guaranteed to be applied to the engine before
        ``state_dict()`` is called — there is no ACK–CHECKPOINT ordering
        gap despite the asynchronous production loop. The same ordering applies
        to ``_LOCAL_CHECKPOINT`` requests.
        """
        if self._closed:
            # Subprocess shut down — return cached state if available.
            if self._last_state is not None:
                return self._last_state
            raise RuntimeError(
                "MTP subprocess shut down but no checkpoint was captured. "
                "In MTP mode, call pipe.checkpoint() explicitly "
                "*before* breaking out of the iteration loop to guarantee "
                "a checkpoint is available."
            )
        try:
            self._request_checkpoint(local)
        except (BrokenPipeError, EOFError, OSError) as exc:
            exitcode = self._process.exitcode
            self.close()
            raise RuntimeError(
                f"Failed to request MTP checkpoint because the subprocess control channel is closed (exit code {exitcode})"
            ) from exc
        if not self._main_conn.poll(timeout):
            self.close()
            raise RuntimeError(
                f"Checkpoint timed out after {timeout}s; subprocess may be stuck or dead"
            )
        try:
            tag, val = self._main_conn.recv()
        except EOFError:
            self.close()
            raise RuntimeError(
                "Subprocess exited before responding to checkpoint"
            ) from None
        if tag == _CHECKPOINT_ERROR:
            self.close()
            raise RuntimeError(f"MTP checkpoint failed in subprocess:\n{val}")
        if tag != _STATE_DICT:
            self.close()
            raise RuntimeError(f"Expected _STATE_DICT response, got tag={tag}")
        return self._remember_checkpoint(val, local)

    def capture_final_state(
        self, timeout: float = _CHECKPOINT_TIMEOUT_S, *, local: bool = False
    ) -> None:
        """Best-effort capture of engine state for post-break checkpoint.

        Sends CHECKPOINT (LOCAL_CHECKPOINT when ``local=True``), then drains
        ``data_q`` through the prefetcher, its sole reader, **without ACKs** to
        unblock the subprocess's put-retry loop (which calls ``_drain_ctrl``
        every 50 ms). The subprocess responds with STATE_DICT.

        The resulting state reflects only ACK'd items — items drained
        from the queue here are discarded without ACKs, so the engine
        doesn't count them as consumed.

        If the subprocess is stuck in ``next(iterator)`` and can't
        reach ``_drain_ctrl``, this times out and ``_last_state``
        keeps its previous value (from any earlier explicit
        ``checkpoint()`` call, or None).
        """
        # Only engine failures prevent checkpointing. Collation and pinning
        # failures leave the engine able to save acknowledged progress.
        if self._closed or self._worker_failed:
            return
        try:
            self._request_checkpoint(local)
        except (BrokenPipeError, OSError):
            return

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            # Check for STATE_DICT response on ctrl pipe.
            if self._main_conn.poll(0):
                try:
                    tag, val = self._main_conn.recv()
                except (EOFError, OSError):
                    return
                if tag == _STATE_DICT:
                    self._remember_checkpoint(val, local)
                elif tag == _CHECKPOINT_ERROR:
                    warnings.warn(
                        f"[zephon] MTP mode: checkpoint failed while capturing final state:\n{val}",
                        stacklevel=2,
                    )
                return

            if not self._process.is_alive():
                return

            # Drain one item (no ACK) to free queue space and unblock the
            # subprocess's put-retry → _drain_ctrl loop.
            try:
                msg = self._prefetch.get(timeout=0.05)
                if isinstance(msg, _StopSentinel) or (
                    isinstance(msg, _ErrorSentinel) and msg.source != "prefetch"
                ):
                    # Subprocess finished — wait for STATE_DICT response.
                    remaining = max(0.0, deadline - time.monotonic())
                    if self._main_conn.poll(remaining):
                        try:
                            tag, val = self._main_conn.recv()
                            if tag == _STATE_DICT:
                                self._remember_checkpoint(val, local)
                            elif tag == _CHECKPOINT_ERROR:
                                warnings.warn(
                                    f"[zephon] MTP mode: checkpoint failed while capturing final state:\n{val}",
                                    stacklevel=2,
                                )
                        except (EOFError, OSError):
                            pass
                    return
            except _queue_mod.Empty:
                pass
            except (QueueTransportError, EOFError, OSError):
                # A failed child can exit before a shared tensor's handles
                # are rebuilt. Preserve the original iteration error.
                return
            except QueueFeederError as exc:
                # Raising would escape generator teardown into user code —
                # demote to a warning; STATE_DICT may still arrive.
                warnings.warn(
                    f"[zephon] MTP mode: data-queue feeder error while "
                    f"draining for final-state capture: {exc}",
                    stacklevel=2,
                )

        if self._last_state is None:
            warnings.warn(
                "[zephon] MTP mode: failed to capture checkpoint — the "
                "child process was likely blocked inside a slow operation and "
                "could not respond within the timeout. If you need a checkpoint "
                "after early break, call pipe.checkpoint() explicitly *before* "
                "breaking out of the iteration loop.",
                stacklevel=2,
            )

    def close(self) -> None:
        """Shut down the subprocess cleanly."""
        if self._closed:
            return
        self._closed = True
        self._watchdog_stop.set()
        self._finalizer.cancel()
        # A partial frame ignores get() timeouts; wake it before joining prefetch.
        self._data_q.abort()
        self._prefetch.stop()
        _shutdown_process(self._process, self._main_conn, self._data_q)
