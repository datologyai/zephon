"""Process-local obstore and CUDA pre-fork diagnostics."""

import multiprocessing as mp
import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from threading import Event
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
def test_cuda_probe_observes_driver_loaded_and_initialized_between_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fork = mp.get_context("fork")
    monkeypatch.setattr(fork_safety, "_obstore_pid", None)
    monkeypatch.setattr(fork_safety, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(fork_safety, "_cuda_init_pid", None)
    monkeypatch.setattr(fork_safety, "_can_probe_cuda", lambda: True)
    driver = mock.Mock(spec=["cuDeviceGetCount"])
    driver.cuDeviceGetCount.side_effect = [3, 0]
    lookup = mock.Mock(side_effect=[OSError("driver not loaded"), driver])
    monkeypatch.setattr(fork_safety.ctypes, "CDLL", lookup)
    fork_safety._resident_cuda_driver.cache_clear()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with fork_safety.protect_fork(fork):  # no driver loaded
                pass
            with fork_safety.protect_fork(fork):  # driver loaded, before cuInit
                pass
        with pytest.warns(RuntimeWarning, match="forking after CUDA initialization"):
            with fork_safety.protect_fork(fork):
                pass
        assert lookup.call_args_list == [
            mock.call("libcuda.so.1", mode=os.RTLD_NOLOAD),
            mock.call("libcuda.so.1", mode=os.RTLD_NOLOAD),
        ]
    finally:
        fork_safety._resident_cuda_driver.cache_clear()


@pytest.mark.parametrize(
    "in_child", [False, True], ids=["same-process", "forked-child"]
)
def test_known_cuda_initialization_never_reenters_driver(
    monkeypatch: pytest.MonkeyPatch, in_child: bool
) -> None:
    monkeypatch.setattr(fork_safety, "sys", SimpleNamespace(platform="linux"))
    observed_pid = os.getpid() + 1 if in_child else os.getpid()
    monkeypatch.setattr(fork_safety, "_cuda_init_pid", observed_pid)
    lookup = mock.Mock()
    monkeypatch.setattr(fork_safety, "_resident_cuda_driver", lookup)
    assert fork_safety._cuda_driver_initialized() is (not in_child)
    lookup.assert_not_called()


@pytest.mark.parametrize("method", ["spawn", "forkserver"])
def test_cuda_probe_only_runs_for_fork(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    if method not in mp.get_all_start_methods():
        pytest.skip(f"{method} unavailable")
    probe = mock.Mock()
    monkeypatch.setattr(fork_safety, "_cuda_driver_initialized", probe)
    with fork_safety.protect_fork(mp.get_context(method)):
        pass
    probe.assert_not_called()


@pytest.mark.parametrize(
    "outcome", [34, 700, AttributeError("missing symbol"), OSError("driver error")]
)
def test_cuda_probe_ignores_unavailable_driver_state(
    monkeypatch: pytest.MonkeyPatch, outcome: int | Exception
) -> None:
    monkeypatch.setattr(fork_safety, "_cuda_init_pid", None)
    monkeypatch.setattr(fork_safety, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(fork_safety, "_can_probe_cuda", lambda: True)
    driver = mock.Mock(spec=["cuDeviceGetCount"])
    driver.cuDeviceGetCount.side_effect = [outcome]
    monkeypatch.setattr(fork_safety, "_resident_cuda_driver", lambda: driver)
    assert not fork_safety._cuda_driver_initialized()


@pytest.mark.skipif(sys.platform != "linux", reason="requires Linux procfs and fork")
def test_launcher_fork_skips_driver_before_first_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lookup = mock.Mock()
    monkeypatch.setattr(fork_safety, "_resident_cuda_driver", lookup)
    monkeypatch.setattr(fork_safety, "_cuda_init_pid", None)
    pid = os.fork()
    if pid == 0:
        skipped = False
        try:
            skipped = not fork_safety._cuda_driver_initialized() and not lookup.called
        finally:
            os._exit(0 if skipped else 1)
    _, status = os.waitpid(pid, 0)
    assert os.waitstatus_to_exitcode(status) == 0


@pytest.mark.parametrize(
    ("flags", "can_probe"), [(0, False), (0x400040, False), (0x400000, True)]
)
def test_cuda_probe_requires_known_exec_state(
    monkeypatch: pytest.MonkeyPatch, flags: int, can_probe: bool
) -> None:
    stat = f"1 (train ) worker) R 1 1 1 0 0 {flags} 0"
    proc_stat = mock.Mock()
    proc_stat.read_bytes.return_value = stat.encode()
    monkeypatch.setattr(fork_safety, "Path", lambda path: proc_stat)
    assert fork_safety._can_probe_cuda() is can_probe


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


@pytest.mark.parametrize("unreadable", [False, True])
def test_unavailable_process_flags_skip_native_probe(
    monkeypatch: pytest.MonkeyPatch, unreadable: bool
) -> None:
    proc_stat = mock.Mock()
    proc_stat.read_bytes.return_value = b"malformed"
    if unreadable:
        proc_stat.read_bytes.side_effect = PermissionError
    monkeypatch.setattr(fork_safety, "Path", lambda path: proc_stat)
    monkeypatch.setattr(fork_safety, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(fork_safety, "_cuda_init_pid", None)
    lookup = mock.Mock()
    monkeypatch.setattr(fork_safety, "_resident_cuda_driver", lookup)
    assert not fork_safety._cuda_driver_initialized()
    lookup.assert_not_called()


@pytest.mark.parametrize(
    ("owner", "required", "method"),
    [
        ("clean", True, "fork"),
        ("clean", False, "fork"),
        ("self", False, None),
        ("ancestor", False, "spawn"),
    ],
)
def test_discovery_context_matches_obstore_owner(
    monkeypatch: pytest.MonkeyPatch, owner: str, required: bool, method: str | None
) -> None:
    if "fork" not in mp.get_all_start_methods():
        pytest.skip("requires fork")
    pid = {"clean": None, "self": os.getpid(), "ancestor": os.getpid() + 1}[owner]
    monkeypatch.setattr(fork_safety, "_obstore_pid", pid)
    monkeypatch.setattr(fork_safety, "_can_fork_discovery", lambda: True)
    with fork_safety.discovery_context(fork_required=required) as ctx:
        assert (ctx.get_start_method() if ctx else None) == method
        if method == "fork":
            with pytest.raises(fork_safety.UnsafeForkError):
                fork_safety.record_obstore_use()


@pytest.mark.parametrize(
    "platform, methods, tasks, expected",
    [
        ("linux", ["fork", "spawn"], ["main"], True),
        ("linux", ["fork", "spawn"], ["main", "native"], False),
        ("linux", ["fork", "spawn"], [], False),
        ("linux", ["spawn"], ["main"], False),
        ("darwin", ["fork", "spawn"], ["main"], False),
        ("win32", ["spawn"], ["main"], False),
    ],
)
def test_discovery_fork_availability(
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
    methods: list[str],
    tasks: list[str],
    expected: bool,
) -> None:
    from contextlib import nullcontext

    monkeypatch.setattr(fork_safety, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(mp, "get_all_start_methods", lambda: methods)
    monkeypatch.setattr(os, "scandir", lambda path: nullcontext(iter(tasks)))
    assert fork_safety._can_fork_discovery() is expected
