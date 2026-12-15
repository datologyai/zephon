# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Integration tests for pipeline mapping and terminal batch collation."""

import json
import multiprocessing
import os
from collections.abc import Callable
from pathlib import Path
from queue import Empty
from typing import TYPE_CHECKING, Never

import pytest

from tests.helpers.work import make_inmem_dataset
from zephon import Pipeline as PublicPipeline
from zephon.io import Dataset
from zephon.types import SampleBatch, SampleRecord
from zephon.work import MixtureSpec, StaticMixtureWorkSource

if TYPE_CHECKING:
    from torch import Tensor

pytestmark = pytest.mark.integration


def test_pipeline_map_transform_full_payload(tmp_path: Path) -> None:
    """Test MapTransform in pipeline with full payload transformation."""
    # Build a small JSONL dataset
    shard0 = tmp_path / "shard0.jsonl"
    shard0.write_text(
        "\n".join(json.dumps({"text": f"sample {i}"}) for i in range(3)),
        encoding="utf-8",
    )
    jsonl_dataset = Dataset.from_path("demo", str(tmp_path))

    def transform(payload: dict) -> dict:
        return {"text": payload.get("text", "").upper(), "transformed": True}

    work_source = StaticMixtureWorkSource(
        [jsonl_dataset],
        mixture=MixtureSpec({jsonl_dataset.name: 1.0}).weights,
        chunk_size=1,
        seed=11,
        shuffle_shards=False,
    )
    pipe = (
        PublicPipeline(work_source)
        .decode_text()
        .map_transform(transform)
        .batch(microbatch_size=2, drop_last=False)
    )

    iterator = iter(pipe)
    try:
        batch = next(iterator)
        assert len(batch.records) == 2
        # Check that transformation was applied
        for record in batch.records:
            payload = record.payload
            assert isinstance(payload, dict)
            assert payload.get("transformed") is True
            assert "SAMPLE" in payload.get("text", "")
    finally:
        iterator.close()


def test_pipeline_map_transform_filtering(tmp_path: Path) -> None:
    """Test MapTransform filtering in pipeline."""
    shard0 = tmp_path / "shard0.jsonl"
    shard0.write_text(
        "\n".join(
            json.dumps({"text": f"sample {i}", "keep": i % 2 == 0}) for i in range(5)
        ),
        encoding="utf-8",
    )
    jsonl_dataset = Dataset.from_path("demo", str(tmp_path))

    def transform(payload: dict) -> dict | None:
        if not payload.get("keep", False):
            return None  # Drop samples where keep=False
        return {"text": payload["text"], "kept": True}

    work_source = StaticMixtureWorkSource(
        [jsonl_dataset],
        mixture=MixtureSpec({jsonl_dataset.name: 1.0}).weights,
        chunk_size=1,
        seed=11,
        shuffle_shards=False,
    )
    pipe = (
        PublicPipeline(work_source)
        .decode_text()
        .map_transform(transform, drop_none=True)
        .batch(microbatch_size=2, drop_last=False)
    )

    iterator = iter(pipe)
    try:
        # Should only get batches with kept samples (even indices: 0, 2, 4)
        batches = list(iterator)
        # Verify filtering worked - should have fewer batches than without filtering
        total_samples = sum(len(batch.records) for batch in batches)
        # With 5 samples, 3 kept (0, 2, 4), so should have at least 1 batch
        assert total_samples >= 1
        # All batches should have kept=True
        for batch in batches:
            for record in batch.records:
                payload = record.payload
                assert isinstance(payload, dict)
                assert payload.get("kept") is True
    finally:
        iterator.close()


def test_pipeline_map_transform_chaining(tmp_path: Path) -> None:
    """Test chaining multiple MapTransform operations."""
    shard0 = tmp_path / "shard0.jsonl"
    shard0.write_text(
        "\n".join(json.dumps({"text": f"sample {i}"}) for i in range(3)),
        encoding="utf-8",
    )
    jsonl_dataset = Dataset.from_path("demo", str(tmp_path))

    def transform1(payload: dict) -> dict:
        return {"text": payload.get("text", "").upper(), "step": 1}

    def transform2(payload: dict) -> dict:
        return {**payload, "step": 2}

    work_source = StaticMixtureWorkSource(
        [jsonl_dataset],
        mixture=MixtureSpec({jsonl_dataset.name: 1.0}).weights,
        chunk_size=1,
        seed=11,
        shuffle_shards=False,
    )
    pipe = (
        PublicPipeline(work_source)
        .decode_text()
        .map_transform(transform1)
        .map_transform(transform2)
        .batch(microbatch_size=2, drop_last=False)
    )

    iterator = iter(pipe)
    try:
        batch = next(iterator)
        assert len(batch.records) == 2
        # Check that both transformations were applied
        for record in batch.records:
            payload = record.payload
            assert isinstance(payload, dict)
            assert "SAMPLE" in payload.get("text", "")
            assert payload.get("step") == 2  # Last transform wins
    finally:
        iterator.close()


# Process runner tests - these verify that map_transform works correctly
# when pickled and sent to worker processes


def test_pipeline_map_transform_with_process_runner_full_payload(
    tmp_path: Path,
) -> None:
    """Test MapTransform with process runner - full payload transformation."""
    shard0 = tmp_path / "shard0.jsonl"
    shard0.write_text(
        "\n".join(json.dumps({"text": f"sample {i}"}) for i in range(5)),
        encoding="utf-8",
    )
    jsonl_dataset = Dataset.from_path("demo", str(tmp_path))

    def transform(payload: dict) -> dict:
        return {"text": payload.get("text", "").upper(), "transformed": True}

    work_source = StaticMixtureWorkSource(
        [jsonl_dataset],
        mixture=MixtureSpec({jsonl_dataset.name: 1.0}).weights,
        chunk_size=1,
        seed=11,
        shuffle_shards=False,
    )
    pipe = (
        PublicPipeline(work_source)
        .decode_text()
        .map_transform(transform)
        .batch(microbatch_size=2, drop_last=False)
        .options(runner="process", max_workers=2)
    )

    iterator = iter(pipe)
    try:
        batches = list(iterator)
        # Verify transformation was applied across all batches
        total_samples = sum(len(batch.records) for batch in batches)
        assert total_samples >= 3  # Should have at least 3 samples
        for batch in batches:
            for record in batch.records:
                payload = record.payload
                assert isinstance(payload, dict)
                assert payload.get("transformed") is True
                assert "SAMPLE" in payload.get("text", "")
    finally:
        iterator.close()


def test_pipeline_map_transform_with_process_runner_filtering(tmp_path: Path) -> None:
    """Test MapTransform filtering with process runner."""
    shard0 = tmp_path / "shard0.jsonl"
    shard0.write_text(
        "\n".join(
            json.dumps({"text": f"sample {i}", "keep": i % 2 == 0}) for i in range(10)
        ),
        encoding="utf-8",
    )
    jsonl_dataset = Dataset.from_path("demo", str(tmp_path))

    def transform(payload: dict) -> dict | None:
        if not payload.get("keep", False):
            return None  # Drop samples where keep=False
        return {"text": payload["text"], "kept": True}

    work_source = StaticMixtureWorkSource(
        [jsonl_dataset],
        mixture=MixtureSpec({jsonl_dataset.name: 1.0}).weights,
        chunk_size=1,
        seed=11,
        shuffle_shards=False,
    )
    pipe = (
        PublicPipeline(work_source)
        .decode_text()
        .map_transform(transform, drop_none=True)
        .batch(microbatch_size=2, drop_last=False)
        .options(runner="process", max_workers=2)
    )

    iterator = iter(pipe)
    try:
        batches = list(iterator)
        # Verify filtering worked - should have fewer samples than input
        total_samples = sum(len(batch.records) for batch in batches)
        # With 10 samples, 5 kept (even indices), so should have at least 2 batches
        assert total_samples >= 2
        # All batches should have kept=True
        for batch in batches:
            for record in batch.records:
                payload = record.payload
                assert isinstance(payload, dict)
                assert payload.get("kept") is True
    finally:
        iterator.close()


def test_pipeline_map_transform_with_process_runner_chaining(tmp_path: Path) -> None:
    """Test chaining multiple MapTransform operations with process runner."""
    shard0 = tmp_path / "shard0.jsonl"
    shard0.write_text(
        "\n".join(json.dumps({"text": f"sample {i}"}) for i in range(5)),
        encoding="utf-8",
    )
    jsonl_dataset = Dataset.from_path("demo", str(tmp_path))

    def transform1(payload: dict) -> dict:
        return {"text": payload.get("text", "").upper(), "step": 1}

    def transform2(payload: dict) -> dict:
        return {**payload, "step": 2}

    work_source = StaticMixtureWorkSource(
        [jsonl_dataset],
        mixture=MixtureSpec({jsonl_dataset.name: 1.0}).weights,
        chunk_size=1,
        seed=11,
        shuffle_shards=False,
    )
    pipe = (
        PublicPipeline(work_source)
        .decode_text()
        .map_transform(transform1)
        .map_transform(transform2)
        .batch(microbatch_size=2, drop_last=False)
        .options(runner="process", max_workers=2)
    )

    iterator = iter(pipe)
    try:
        batches = list(iterator)
        total_samples = sum(len(batch.records) for batch in batches)
        assert total_samples >= 3
        # Check that both transformations were applied
        for batch in batches:
            for record in batch.records:
                payload = record.payload
                assert isinstance(payload, dict)
                assert "SAMPLE" in payload.get("text", "")
                assert payload.get("step") == 2  # Last transform wins
    finally:
        iterator.close()


def test_pipeline_map_transform_with_process_runner_complex_transform(
    tmp_path: Path,
) -> None:
    """Test MapTransform with process runner using a more complex transform function.

    This test uses a transform function that captures variables from outer scope,
    which can sometimes cause pickling issues. This helps verify that the process
    runner can properly pickle and unpickle the transform function.
    """
    shard0 = tmp_path / "shard0.jsonl"
    shard0.write_text(
        "\n".join(json.dumps({"text": f"sample {i}", "value": i}) for i in range(5)),
        encoding="utf-8",
    )
    jsonl_dataset = Dataset.from_path("demo", str(tmp_path))

    # Use a transform function that captures variables from outer scope
    prefix = "PROCESSED"
    multiplier = 2

    def transform(payload: dict) -> dict:
        text = payload.get("text", "")
        value = payload.get("value", 0)
        return {
            "text": f"{prefix}: {text.upper()}",
            "value": value * multiplier,
            "transformed": True,
        }

    work_source = StaticMixtureWorkSource(
        [jsonl_dataset],
        mixture=MixtureSpec({jsonl_dataset.name: 1.0}).weights,
        chunk_size=1,
        seed=11,
        shuffle_shards=False,
    )
    pipe = (
        PublicPipeline(work_source)
        .decode_text()
        .map_transform(transform)
        .batch(microbatch_size=2, drop_last=False)
        .options(runner="process", max_workers=2)
    )

    iterator = iter(pipe)
    try:
        batches = list(iterator)
        total_samples = sum(len(batch.records) for batch in batches)
        assert total_samples >= 3
        # Verify complex transformation was applied correctly
        for batch in batches:
            for record in batch.records:
                payload = record.payload
                assert isinstance(payload, dict)
                assert payload.get("transformed") is True
                assert "PROCESSED:" in payload.get("text", "")
                assert "SAMPLE" in payload.get("text", "")
                # Verify multiplier was applied
                assert payload.get("value") % 2 == 0
    finally:
        iterator.close()


def test_pipeline_map_transform_with_process_runner_lambda(tmp_path: Path) -> None:
    """Test MapTransform with lambda functions in process runner.

    This explicitly tests that lambda functions work with ProcessRunner.
    Without cloudpickle, this would fail with: Can't pickle <function <lambda>>.
    """
    shard0 = tmp_path / "shard0.jsonl"
    shard0.write_text(
        "\n".join(json.dumps({"text": f"sample {i}", "value": i}) for i in range(5)),
        encoding="utf-8",
    )
    jsonl_dataset = Dataset.from_path("demo", str(tmp_path))

    work_source = StaticMixtureWorkSource(
        [jsonl_dataset],
        mixture=MixtureSpec({jsonl_dataset.name: 1.0}).weights,
        chunk_size=1,
        seed=11,
        shuffle_shards=False,
    )

    # Use lambdas directly - this is the key test for cloudpickle support
    pipe = (
        PublicPipeline(work_source)
        .decode_text()
        .map_transform(lambda p: {**p, "value": p["value"] * 2})  # Lambda!
        .map_transform(lambda p: {**p, "doubled": True})  # Another lambda!
        .batch(microbatch_size=2, drop_last=False)
        .options(runner="process", max_workers=2)
    )

    iterator = iter(pipe)
    try:
        batches = list(iterator)
        total_samples = sum(len(batch.records) for batch in batches)
        assert total_samples >= 3
        # Verify lambdas were applied
        for batch in batches:
            for record in batch.records:
                payload = record.payload
                assert isinstance(payload, dict)
                assert payload.get("doubled") is True
                # Value should be doubled
                assert payload.get("value") % 2 == 0
    finally:
        iterator.close()


def test_pipeline_map_batch_after_batch(tmp_path: Path) -> None:
    """Test map_batch() applied after batch() transforms entire batches."""
    shard0 = tmp_path / "shard0.jsonl"
    shard0.write_text(
        "\n".join(json.dumps({"text": f"sample {i}"}) for i in range(4)),
        encoding="utf-8",
    )
    jsonl_dataset = Dataset.from_path("demo", str(tmp_path))

    def transform_batch(batch: SampleBatch) -> SampleBatch:
        new_records = []
        for record in batch.records:
            payload = record.payload
            assert isinstance(payload, dict)
            new_payload = {"text": payload["text"].upper(), "batch_transformed": True}
            new_records.append(SampleRecord(meta=record.meta, payload=new_payload))
        return SampleBatch(records=tuple(new_records))

    work_source = StaticMixtureWorkSource(
        [jsonl_dataset],
        mixture=MixtureSpec({jsonl_dataset.name: 1.0}).weights,
        chunk_size=1,
        seed=11,
        shuffle_shards=False,
    )
    pipe = (
        PublicPipeline(work_source)
        .decode_text()
        .batch(microbatch_size=2, drop_last=False)
        .map_batch(transform_batch)
    )

    iterator = iter(pipe)
    try:
        batches = list(iterator)
        total_samples = sum(len(batch.records) for batch in batches)
        assert total_samples >= 2
        for batch in batches:
            for record in batch.records:
                payload = record.payload
                assert isinstance(payload, dict)
                assert payload.get("batch_transformed") is True
                assert "SAMPLE" in payload.get("text", "")
    finally:
        iterator.close()


def _token_batches(context: str | None) -> PublicPipeline:
    data = make_inmem_dataset("tokens", [{"ids": [i, i + 1]} for i in range(9)])
    work = StaticMixtureWorkSource(
        [data],
        {data.name: 1.0},
        chunk_size=3,
        shuffle_shards=False,
        shuffle_within_shard=False,
    )
    return (
        PublicPipeline(work)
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
    expected = [batch.to_training(**options) for batch in _token_batches(None)]
    assert len(expected) > 1
    assert list(_token_batches(context).collate(**options)) == expected


def test_mtp_pins_collated_tensors(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    pinned: list["Tensor"] = []

    def pin(tensor: "Tensor") -> "Tensor":
        pinned.append(tensor.clone())
        return pinned[-1]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    ready = _token_batches("spawn").collate().options(pin_memory=True)
    ready.start()
    try:
        batches = list(ready)
    finally:
        ready.close()
    assert len(batches) == len(pinned) == 5
    for batch, tensor in zip(batches, pinned, strict=True):
        assert batch["input_ids"] is tensor


def test_mtp_warmup_keeps_the_selected_output_view() -> None:
    raw = _token_batches("spawn")
    sizes = raw.collate(lambda batch: len(batch.records))
    expected = [len(batch.records) for batch in _token_batches(None)]
    try:
        sizes.start()
        sizes.start()
        with pytest.raises(RuntimeError, match="different output"):
            raw.start()
        with pytest.raises(RuntimeError, match="different output"):
            next(iter(raw.collate()))
        assert list(sizes) == expected

        raw.start()
        with pytest.raises(RuntimeError, match="different output"):
            next(iter(sizes))
        assert [len(batch.records) for batch in raw] == expected
    finally:
        raw.close()


@pytest.mark.parametrize("context", [None, "spawn"])
def test_collation_keeps_raw_iterator_and_shares_runtime(context: str | None) -> None:
    raw = _token_batches(context)
    ready = raw.collate(lambda batch: len(batch.records)).options(mtp_prefetch=1)
    raw_iterator = iter(raw)
    collated_iterator = iter(ready)
    try:
        assert isinstance(next(raw_iterator), SampleBatch)
        checkpoint = ready.checkpoint(as_bytes=True)
        with pytest.raises(RuntimeError, match="already being iterated"):
            next(collated_iterator)
    finally:
        ready.close()

    ready.restore(checkpoint)
    assert list(ready) == [2, 2, 2, 1]


@pytest.mark.parametrize("context", [None, *multiprocessing.get_all_start_methods()])
@pytest.mark.parametrize("prior_checkpoint", [False, True])
def test_collation_failure_preserves_delivered_prefix(
    context: str | None, tmp_path: Path, prior_checkpoint: bool
) -> None:
    attempts = tmp_path / "collation-attempts.txt"

    def convert(batch: SampleBatch, *, fail_at: int | None) -> tuple[int, list[int]]:
        values = [record.payload["ids"][0] for record in batch.records]
        if fail_at is not None:
            with attempts.open("a") as f:
                print(values[0], file=f)
        if fail_at in values:
            raise ValueError("bad training batch")
        return os.getpid(), values

    batches = [
        values for _, values in _token_batches(None).collate(convert, fail_at=None)
    ]
    failing = _token_batches(context).collate(convert, fail_at=batches[1][0])
    iterator = iter(failing)
    try:
        pid, first = next(iterator)
        assert (pid == os.getpid()) == (context is None)
        assert first == batches[0]
        # A checkpoint must still work while failure on the next batch may
        # already be queued in the engine.
        if prior_checkpoint:
            failing.checkpoint()
        if context is None:
            with pytest.raises(ValueError, match="^bad training batch$"):
                next(iterator)
        else:
            with pytest.raises(
                RuntimeError, match=r"collate\(\) failed at sequence 1:"
            ) as exc:
                next(iterator)
            assert "ValueError: bad training batch" in str(exc.value)
        checkpoint = failing.checkpoint()
    finally:
        failing.close()
    assert attempts.read_text().splitlines() == [str(batch[0]) for batch in batches[:2]]
    resumed = _token_batches(context).collate(convert, fail_at=None)
    resumed.restore(checkpoint)
    assert [values for _, values in resumed] == batches[1:]


class _UnpicklableResult:
    def __reduce__(self) -> Never:
        raise TypeError("cannot serialize model inputs")


def _fail_rebuild() -> Never:
    raise Empty("failed to rebuild model inputs")


class _UndecodableResult:
    def __reduce__(self) -> tuple[Callable[[], Never], tuple[()]]:
        return _fail_rebuild, ()


@pytest.mark.parametrize("decode", [False, True], ids=["encode", "decode"])
@pytest.mark.parametrize("bad_index", [1, 4], ids=["middle", "last"])
@pytest.mark.parametrize("prefetch", [0, 8])
def test_mtp_serialization_failure_preserves_prefix(
    bad_index: int, prefetch: int, decode: bool
) -> None:
    expected = [batch.records[0].payload["ids"][0] for batch in _token_batches(None)]

    def convert(batch: SampleBatch) -> int | _UnpicklableResult | _UndecodableResult:
        value = batch.records[0].payload["ids"][0]
        if value != expected[bad_index]:
            return value
        return _UndecodableResult() if decode else _UnpicklableResult()

    failing = (
        _token_batches("spawn")
        .options(mtp_buffer=16, mtp_prefetch=prefetch)
        .collate(convert)
    )
    iterator = iter(failing)
    try:
        assert [next(iterator) for _ in range(bad_index)] == expected[:bad_index]
        message = (
            f"missing sequence {bad_index}"
            if decode
            else "cannot serialize model inputs"
        )
        with pytest.raises(RuntimeError, match=message):
            next(iterator)
        checkpoint = failing.checkpoint()
    finally:
        failing.close()

    resumed = _token_batches("spawn").collate(
        lambda batch: batch.records[0].payload["ids"][0]
    )
    resumed.restore(checkpoint)
    assert list(resumed) == expected[bad_index:]


@pytest.mark.parametrize("context", [None, "spawn"])
def test_collation_delivers_control_looking_values(context: str | None) -> None:
    def convert(batch: SampleBatch) -> SampleRecord | None:
        record = batch.records[0]
        if record.payload["ids"][0] == 0:
            return None
        return SampleRecord(meta=record.meta.with_tombstone(), payload=None)

    expected_count = sum(1 for _ in _token_batches(None))
    first, *rest = _token_batches(context).collate(convert)
    assert first is None
    assert len(rest) == expected_count - 1
    assert all(record.meta.tombstone for record in rest)


def test_default_collation_delivers_training_tensors_from_engine() -> None:
    torch = pytest.importorskip("torch")
    expected = [batch.to_training()["input_ids"] for batch in _token_batches(None)]
    actual = list(_token_batches("spawn").collate().to_torch_dataset(stateful=False))
    assert len(actual) == len(expected)
    for mapping, inputs in zip(actual, expected):
        torch.testing.assert_close(mapping["input_ids"], inputs)
        assert "labels" not in mapping


def _worker_inputs(batch: SampleBatch, *, tokens_field: str) -> tuple[int, "Tensor"]:
    return os.getpid(), batch.to_training(tokens_field=tokens_field)["input_ids"]


def test_collation_in_spawned_torch_dataloader_worker() -> None:
    torch = pytest.importorskip("torch")
    dataset = (
        _token_batches(None)
        .collate(_worker_inputs, tokens_field="ids")
        .to_torch_dataset(stateful=False)
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=None, num_workers=1, multiprocessing_context="spawn"
    )
    actual = list(loader)
    expected = [
        batch.to_training(tokens_field="ids")["input_ids"]
        for batch in _token_batches(None)
    ]
    assert len(actual) == len(expected)
    for (pid, tensor), reference in zip(actual, expected):
        assert pid != os.getpid()
        torch.testing.assert_close(tensor, reference)
