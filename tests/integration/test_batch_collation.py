# Copyright 2026 DatologyAI
# SPDX-License-Identifier: Apache-2.0

import multiprocessing
import os

import pytest

from tests.helpers.work import make_inmem_dataset
from zephon import Pipeline, SampleBatch
from zephon.types import SampleRecord
from zephon.work.static_mixture import StaticMixtureWorkSource

pytestmark = pytest.mark.integration


def _batches(context: str | None) -> Pipeline:
    data = make_inmem_dataset("tokens", [{"ids": [i, i + 1]} for i in range(9)])
    work = StaticMixtureWorkSource(
        [data],
        {data.name: 1.0},
        chunk_size=3,
        shuffle_shards=False,
        shuffle_within_shard=False,
    )
    return (
        Pipeline(work)
        .batch(2, drop_last=False)
        .options(
            runner="inline",
            mtp_mode=context is not None,
            mp_context=context,
            canonical_replicas=1,
            prefetch_batches=2,
            mtp_buffer=2,
            mtp_prefetch=2,
        )
    )


@pytest.mark.parametrize("context", [None, "spawn"])
def test_training_collation_matches_manual_conversion(context: str | None) -> None:
    options = dict(tokens_field="ids", return_labels=True, dtype=None)
    expected = [batch.to_training(**options) for batch in _batches(None)]
    assert len(expected) > 1
    assert list(_batches(context).collate(**options)) == expected


@pytest.mark.parametrize("context", [None, *multiprocessing.get_all_start_methods()])
def test_collation_failure_preserves_delivered_prefix(context: str | None) -> None:
    def convert(batch: SampleBatch, *, fail_at: int | None) -> tuple[int, list[int]]:
        values = [record.payload["ids"][0] for record in batch.records]
        if fail_at in values:
            raise ValueError("bad training batch")
        return os.getpid(), values

    batches = [values for _, values in _batches(None).collate(convert, fail_at=None)]
    failing = _batches(context).collate(convert, fail_at=batches[1][0])
    iterator = iter(failing)
    try:
        pid, first = next(iterator)
        assert (pid == os.getpid()) == (context is None)
        assert first == batches[0]
        # A checkpoint must still work while failure on the next batch may
        # already be queued in the engine.
        failing.checkpoint()
        with pytest.raises((ValueError, RuntimeError), match="bad training batch"):
            next(iterator)
        checkpoint = failing.checkpoint()
    finally:
        failing.close()
    resumed = _batches(context).collate(convert, fail_at=None)
    resumed.restore(checkpoint)
    assert [values for _, values in resumed] == batches[1:]


@pytest.mark.parametrize("context", [None, "spawn"])
def test_collation_delivers_control_looking_values(context: str | None) -> None:
    def convert(batch: SampleBatch) -> SampleRecord | None:
        record = batch.records[0]
        if record.payload["ids"][0] == 0:
            return None
        return SampleRecord(meta=record.meta.with_tombstone(), payload=None)

    expected_count = sum(1 for _ in _batches(None))
    first, *rest = _batches(context).collate(convert)
    assert first is None
    assert len(rest) == expected_count - 1
    assert all(record.meta.tombstone for record in rest)


def test_default_collation_delivers_training_tensors_from_engine() -> None:
    torch = pytest.importorskip("torch")
    expected = [batch.to_training()["input_ids"] for batch in _batches(None)]
    actual = list(_batches("spawn").collate())
    assert len(actual) == len(expected)
    for mapping, inputs in zip(actual, expected):
        torch.testing.assert_close(mapping["input_ids"], inputs)
        assert "labels" not in mapping
