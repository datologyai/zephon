"""Process-local obstore tracking and pre-fork diagnostics."""

import multiprocessing as mp
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from zephon._internal.utils import fork_safety


def test_first_obstore_use_blocks_subsequent_fork(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fork_safety, "_obstore_pid", None)
    monkeypatch.setattr(fork_safety, "_first_obstore_call", None)
    if "fork" not in mp.get_all_start_methods():
        pytest.skip("requires fork")
    fork = mp.get_context("fork")
    fork_safety.record_obstore_use()
    first = fork_safety._first_obstore_call
    fork_safety.record_obstore_use()
    assert fork_safety._first_obstore_call == first
    with pytest.raises(RuntimeError, match="first call at .*test_fork_safety.py"):
        with fork_safety.protect_fork(fork):
            pytest.fail("fork after first obstore use")
    with fork_safety.protect_fork(mp.get_context("spawn")):
        pass


def test_inherited_runtime_is_rejected_before_obstore_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fork_safety, "_obstore_pid", os.getpid() + 1)
    with pytest.raises(RuntimeError, match="inheriting its runtime"):
        fork_safety.record_obstore_use()


@pytest.mark.skipif("fork" not in mp.get_all_start_methods(), reason="requires fork")
def test_first_obstore_use_waits_for_fork(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fork_safety, "_obstore_pid", None)
    monkeypatch.setattr(fork_safety, "_first_obstore_call", None)
    attempting = Event()

    def start_obstore() -> None:
        attempting.set()
        fork_safety.record_obstore_use()

    ctx = mp.get_context("fork")
    with ThreadPoolExecutor(max_workers=1) as threads:
        with fork_safety.protect_fork(ctx):
            task = threads.submit(start_obstore)
            assert attempting.wait(5)
            # A child forked inside this window can safely make its own first call.
            child = ctx.Process(target=fork_safety.record_obstore_use)
            child.start()
            child.join(5)
            try:
                assert child.exitcode == 0
                assert not task.done()
            finally:
                if child.is_alive():
                    child.kill()
                child.join()
                child.close()
        task.result(timeout=5)
    with pytest.raises(fork_safety.UnsafeForkError, match="Cannot fork"):
        with fork_safety.protect_fork(ctx):
            pytest.fail("fork after first obstore use")
