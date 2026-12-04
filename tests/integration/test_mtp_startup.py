"""MTP startup through the public pipeline API."""

import multiprocessing as mp
from typing import Any

import pytest

from zephon import Pipeline
from zephon.io import Dataset, InMemoryShard
from zephon.work import StaticMixtureWorkSource

pytestmark = pytest.mark.integration


def _pipeline(n_rows: int = 8, **options: Any) -> Pipeline:
    ds = Dataset.from_dict(
        "events", {0: InMemoryShard([{"id": i} for i in range(n_rows)])}
    )
    source = StaticMixtureWorkSource([ds], {"events": 1.0}, chunk_size=1)
    return Pipeline(source).options(mtp_mode=True, max_workers=1, **options)


@pytest.mark.parametrize("worker_ctx", ["fork", "forkserver"])
def test_spawn_mtp_starts_operator_in_requested_context(worker_ctx: str) -> None:
    if worker_ctx not in mp.get_all_start_methods():
        pytest.skip(f"{worker_ctx} unavailable")
    pipe = _pipeline(1, runner="process", mtp_mp_context="spawn", mp_context=worker_ctx)
    pipe.map_transform(lambda _: {"method": mp.get_start_method()})
    assert [row.payload["method"] for row in pipe] == [worker_ctx]
