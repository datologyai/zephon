"""Process pools used for blocking I/O during pipeline startup."""

import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import suppress
from threading import Thread
from types import TracebackType


class StartupProcessPool(ProcessPoolExecutor):
    """Reap running discovery or calibration workers when startup is interrupted."""

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool:
        if exc_type is None:
            self.shutdown(wait=True)
            return False

        # The executor exposes no worker handles for joining. Snapshot them before
        # shutdown clears the mapping (as CPython's kill_workers() does on 3.14+).
        manager = self._executor_manager_thread
        workers = dict(self._processes or {}).values()
        for worker in workers:
            with suppress(ProcessLookupError, ValueError):
                worker.kill()
        self.shutdown(wait=False, cancel_futures=True)
        deadline = time.monotonic() + 2.0
        # The manager reaps these children. Wait for it to exit before joining
        # worker handles directly so we do not race on Process.join().
        if isinstance(manager, Thread) and manager.ident is not None:
            manager.join(timeout=max(0.0, deadline - time.monotonic()))
            if manager.is_alive():
                return False
        # Ensure every killed worker is actually reaped before returning (on
        # Python 3.11 or interrupted first submission, shutdown(wait=False) can
        # leave workers unjoined even after the manager thread exits).
        for worker in workers:
            with suppress(ValueError):  # Already closed by executor cleanup.
                worker.join(timeout=max(0.0, deadline - time.monotonic()))
        return False
