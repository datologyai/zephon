"""Process-local obstore tracking and pre-fork diagnostics."""

import multiprocessing as mp
import os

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
    fork_safety.check_before_start(fork)
    fork_safety.record_obstore_use()
    first = fork_safety._first_obstore_call
    fork_safety.record_obstore_use()
    assert fork_safety._first_obstore_call == first
    with pytest.raises(RuntimeError, match="first call at .*test_fork_safety.py"):
        fork_safety.check_before_start(fork)
    fork_safety.check_before_start(mp.get_context("spawn"))


def test_inherited_runtime_is_rejected_before_obstore_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(fork_safety, "_obstore_pid", os.getpid() + 1)
    with pytest.raises(RuntimeError, match="inheriting its runtime"):
        fork_safety.record_obstore_use()
