"""Process pools used for blocking I/O during pipeline startup."""

import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import suppress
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
        workers = dict(self._processes or {}).values()
        for worker in workers:
            with suppress(ProcessLookupError, ValueError):
                worker.kill()
        self.shutdown(wait=False, cancel_futures=True)
        deadline = time.monotonic() + 2.0
        for worker in workers:
            with suppress(ValueError):  # Already closed by executor cleanup.
                worker.join(timeout=max(0.0, deadline - time.monotonic()))
        return False
