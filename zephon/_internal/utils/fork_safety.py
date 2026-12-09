"""Track native runtimes initialized by Zephon before starting a process."""

from __future__ import annotations

import os
import sys
import threading
import weakref
from _thread import LockType
from collections.abc import Generator
from contextlib import contextmanager
from multiprocessing.context import BaseContext

_obstore_pid: int | None = None
_first_obstore_call: str | None = None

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


def _check_obstore_before_fork() -> None:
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
    with _start_lock:
        _check_obstore_before_fork()
        was_forking = _forking
        _forking = True
        try:
            yield
        finally:
            _forking = was_forking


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


def check_before_start(ctx: BaseContext) -> None:
    if ctx.get_start_method() == "fork":
        _check_obstore_before_fork()
