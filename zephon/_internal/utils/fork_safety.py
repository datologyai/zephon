"""Track native runtimes initialized by Zephon before starting a process."""

from __future__ import annotations

import os
import sys
from multiprocessing.context import BaseContext

_obstore_pid: int | None = None
_first_obstore_call: str | None = None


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


def uses_fork(ctx: BaseContext | str | None) -> bool:
    return (ctx.get_start_method() if isinstance(ctx, BaseContext) else ctx) == "fork"


def check_before_start(ctx: BaseContext) -> None:
    if ctx.get_start_method() == "fork" and _obstore_pid is not None:
        raise RuntimeError(
            f"Cannot fork after Zephon used obstore in PID {_obstore_pid} (first call at {_first_obstore_call}). "
            "Early cloud dataset metadata access (including len(dataset)) can initialize Tokio. "
            "Use spawn or forkserver, or defer cloud discovery until pipeline startup."
        )
