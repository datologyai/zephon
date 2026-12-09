"""Check native runtime state before Zephon forks a process."""

from __future__ import annotations

import ctypes
import os
import sys
import warnings
from functools import cache
from multiprocessing.context import BaseContext
from pathlib import Path

_obstore_pid: int | None = None
_first_obstore_call: str | None = None
_cuda_init_pid: int | None = None


def record_obstore_use() -> None:
    global _obstore_pid, _first_obstore_call
    pid = os.getpid()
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
    return ctypes.CDLL("libcuda.so.1", mode=os.RTLD_NOLOAD)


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
        get_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
        get_count.restype = ctypes.c_int
        # cuDeviceGetCount requires prior cuInit. The runtime's cudaGetDeviceCount
        # would initialize CUDA itself. Success matters even if the count is zero.
        if get_count(ctypes.byref(ctypes.c_int())) != 0:
            return False
    except Exception:
        # The driver, symbol or RTLD_NOLOAD can be unavailable on this system.
        return False
    _cuda_init_pid = os.getpid()
    return True


def check_before_start(ctx: BaseContext) -> None:
    if ctx.get_start_method() != "fork":
        return
    if _obstore_pid is not None:
        raise RuntimeError(
            f"Cannot fork after Zephon used obstore in PID {_obstore_pid} (first call at {_first_obstore_call}). "
            "Early cloud dataset metadata access (including len(dataset)) can initialize Tokio. "
            "Use spawn or forkserver, or defer cloud discovery until pipeline startup."
        )
    if _cuda_driver_initialized():
        # Use a shared warning location so the default filter warns once across worker starts.
        warnings.warn(
            "Zephon is forking after CUDA initialization. Keep CUDA calls out of the forked "
            "Zephon process, or use 'spawn' or 'forkserver' if it needs CUDA.",
            RuntimeWarning,
            stacklevel=1,
        )
