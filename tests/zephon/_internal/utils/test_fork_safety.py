from __future__ import annotations

import pytest

from tests.helpers.storage import _install_obstore_stubs
from zephon.io.dataset import Dataset


def test_early_cloud_count_blocks_fork_only(monkeypatch: pytest.MonkeyPatch) -> None:
    import multiprocessing as mp

    from zephon._internal.utils.fork_safety import check_before_start

    if "fork" not in mp.get_all_start_methods():
        pytest.skip("requires fork")
    state = _install_obstore_stubs(monkeypatch)
    state["objects"][("bucket", "data/0.jsonl")] = b'{"x":1}\n'
    dataset = Dataset.from_path("x", "s3://bucket/data")
    check_before_start(mp.get_context("fork"))
    assert len(dataset) == 1
    with pytest.raises(RuntimeError, match="len\\(dataset\\)"):
        check_before_start(mp.get_context("fork"))
    check_before_start(mp.get_context("spawn"))
