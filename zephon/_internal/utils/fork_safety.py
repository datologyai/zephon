"""Check native runtime state before Zephon forks a process."""

from __future__ import annotations

import ctypes
import multiprocessing as mp
import os
import sys
import threading
import warnings
import weakref
from _thread import LockType
from collections.abc import Generator
from contextlib import contextmanager
from functools import cache
from multiprocessing.context import BaseContext
from pathlib import Path

_obstore_pid: int | None = None
_first_obstore_call: str | None = None
_cuda_init_pid: int | None = None

_discovery_locks: weakref.WeakSet[LockType] = weakref.WeakSet()
_start_lock = threading.RLock()
_forking = False


def new_discovery_lock() -> LockType:
    """Return an independent lock that a raw-fork child can acquire."""
    lock = threading.Lock()
    _discovery_locks.add(lock)
    return lock


def _reset_child_locks() -> None:
    global _start_lock, _forking
    _start_lock = threading.RLock()
    _forking = False
    for lock in _discovery_locks:
        # CPython uses the same primitive to discard vanished waiters in Condition.
        lock._at_fork_reinit()  # ty: ignore[missing-attribute]


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_child_locks)


class UnsafeForkError(RuntimeError):
    """A fork would inherit an initialized obstore runtime."""


def uses_fork(ctx: BaseContext | str | None) -> bool:
    return (ctx.get_start_method() if isinstance(ctx, BaseContext) else ctx) == "fork"


def check_obstore_before_fork() -> None:
    """Fail before expensive discovery when a worker fork is already unsafe."""
    if _obstore_pid is not None:
        raise UnsafeForkError(
            f"Cannot fork after Zephon used obstore in PID {_obstore_pid} (first call at {_first_obstore_call}). "
            "Early cloud dataset metadata access (including len(dataset)) can initialize Tokio. "
            "Use spawn or forkserver, or defer cloud discovery until pipeline startup."
        )


@contextmanager
def protect_fork(ctx: BaseContext) -> Generator[None, None, None]:
    """Exclude first obstore use until the actual fork has finished."""
    global _forking
    if ctx.get_start_method() != "fork":
        yield
        return
    if _cuda_driver_initialized():
        # Use a shared warning location so the default filter warns once across worker starts.
        warnings.warn(
            "Zephon is forking after CUDA initialization. Keep CUDA calls out of the forked "
            "Zephon process, or use 'spawn' or 'forkserver' if it needs CUDA.",
            RuntimeWarning,
            stacklevel=1,
        )
    with _start_lock:
        check_obstore_before_fork()
        was_forking = _forking
        _forking = True
        try:
            yield
        finally:
            _forking = was_forking


def _can_fork_discovery() -> bool:
    # The helper runs native storage code. On Linux procfs includes threads
    # started by native libraries that threading.active_count() cannot see.
    if sys.platform != "linux" or "fork" not in mp.get_all_start_methods():
        return False
    try:
        with os.scandir("/proc/self/task") as tasks:
            return next(tasks, None) is not None and next(tasks, None) is None
    except OSError:
        return False


@contextmanager
def discovery_context(
    *, fork_required: bool
) -> Generator[BaseContext | None, None, None]:
    """Choose a helper at submission time; None means this process owns obstore."""
    with _start_lock:
        if fork_required:
            check_obstore_before_fork()
        if _obstore_pid is None and _can_fork_discovery():
            ctx = mp.get_context("fork")
            with protect_fork(ctx):
                yield ctx
            return
        # A raw-fork child cannot reuse an ancestor's runtime even for discovery.
        inline = _obstore_pid == os.getpid()
    yield None if inline else mp.get_context("spawn")


def record_obstore_use() -> None:
    global _obstore_pid, _first_obstore_call
    pid = os.getpid()
    if _obstore_pid == pid:
        return
    with _start_lock:
        if _forking:
            raise UnsafeForkError(
                "Cannot initialize obstore while this process is forking."
            )
        if _obstore_pid is not None and _obstore_pid != pid:
            raise RuntimeError(
                f"Cannot use obstore after inheriting its runtime from PID {_obstore_pid} via fork. Use spawn or forkserver."
            )
        if _obstore_pid is None:
            # Keep only the location, never frames or the caller's local variables.
            frame = sys._getframe(1)
            while frame.f_back is not None and frame.f_globals.get(
                "__name__", ""
            ).startswith("zephon."):
                frame = frame.f_back
            _first_obstore_call = f"{frame.f_code.co_filename}:{frame.f_lineno}"
            _obstore_pid = pid


@cache
def _resident_cuda_driver() -> ctypes.CDLL:
    # RTLD_NOLOAD only opens a resident driver. A failed lookup raises, so the
    # cache retries if a framework loads CUDA between successive forks.
    driver = ctypes.CDLL("libcuda.so.1", mode=os.RTLD_NOLOAD)
    driver.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
    driver.cuDeviceGetCount.restype = ctypes.c_int
    return driver


def _can_probe_cuda() -> bool:
    # Field 9 of /proc/pid/stat contains PF_FORKNOEXEC (linux/sched.h).
    # The command in field 2 can contain spaces and closing parentheses.
    fields = Path("/proc/self/stat").read_bytes().rsplit(b") ", 1)[1].split()
    flags = int(fields[6])
    # Some container runtimes report zero for both parent and child.
    return flags != 0 and not (flags & 0x40)


def _cuda_driver_initialized() -> bool:
    """Best-effort check of NVIDIA driver state in this process."""
    global _cuda_init_pid
    if _cuda_init_pid is not None:
        # Only the process that observed cuInit may use its driver. A forked
        # descendant inherits this PID and must never probe that driver again.
        return _cuda_init_pid == os.getpid()
    if sys.platform != "linux":
        return False
    try:
        # A launcher can fork before importing Zephon or before our first probe.
        if not _can_probe_cuda():
            return False
        get_count = _resident_cuda_driver().cuDeviceGetCount
        # cuDeviceGetCount requires prior cuInit. The runtime's cudaGetDeviceCount
        # would initialize CUDA itself. Success matters even if the count is zero.
        if get_count(ctypes.byref(ctypes.c_int())) != 0:
            return False
    except Exception:
        # The driver, symbol or RTLD_NOLOAD can be unavailable on this system.
        return False
    _cuda_init_pid = os.getpid()
    return True
