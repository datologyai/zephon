"""Process-local obstore and CUDA pre-fork diagnostics."""

import multiprocessing as mp
import os
from types import SimpleNamespace
from unittest import mock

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


@pytest.mark.skipif("fork" not in mp.get_all_start_methods(), reason="requires fork")
def test_cuda_probe_observes_driver_loaded_and_initialized_between_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fork = mp.get_context("fork")
    monkeypatch.setattr(fork_safety, "_obstore_pid", None)
    monkeypatch.setattr(fork_safety, "sys", SimpleNamespace(platform="linux"))
    driver = mock.Mock(spec=["cuDeviceGetCount"])
    driver.cuDeviceGetCount.side_effect = [3, 0]
    lookup = mock.Mock(side_effect=[OSError("driver not loaded"), driver])
    monkeypatch.setattr(fork_safety.ctypes, "CDLL", lookup)
    fork_safety._resident_cuda_driver.cache_clear()
    try:
        fork_safety.check_before_start(fork, mtp=True)  # no driver loaded
        fork_safety.check_before_start(fork, mtp=True)  # driver loaded, before cuInit
        with pytest.raises(RuntimeError, match="trainer initialized.*mtp_mp_context"):
            fork_safety.check_before_start(fork, mtp=True)
        assert lookup.call_args_list == [
            mock.call("libcuda.so.1", mode=os.RTLD_NOLOAD),
            mock.call("libcuda.so.1", mode=os.RTLD_NOLOAD),
        ]
    finally:
        fork_safety._resident_cuda_driver.cache_clear()


@pytest.mark.parametrize(
    "method, mtp", [("spawn", True), ("forkserver", True), ("fork", False)]
)
def test_cuda_probe_only_runs_for_mtp_fork(
    monkeypatch: pytest.MonkeyPatch, method: str, mtp: bool
) -> None:
    if method not in mp.get_all_start_methods():
        pytest.skip(f"{method} unavailable")
    probe = mock.Mock()
    monkeypatch.setattr(fork_safety, "_cuda_driver_initialized", probe)
    fork_safety.check_before_start(mp.get_context(method), mtp=mtp)
    probe.assert_not_called()


@pytest.mark.parametrize(
    "outcome", [34, 700, AttributeError("missing symbol"), OSError("driver error")]
)
def test_cuda_probe_ignores_unavailable_driver_state(
    monkeypatch: pytest.MonkeyPatch, outcome: int | Exception
) -> None:
    monkeypatch.setattr(fork_safety, "sys", SimpleNamespace(platform="linux"))
    driver = mock.Mock(spec=["cuDeviceGetCount"])
    driver.cuDeviceGetCount.side_effect = [outcome]
    monkeypatch.setattr(fork_safety, "_resident_cuda_driver", lambda: driver)
    assert not fork_safety._cuda_driver_initialized()
