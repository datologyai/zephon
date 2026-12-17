from __future__ import annotations

from typing import Any

import pytest

from tests.helpers.work import FakeIndexableWorkSource, make_inmem_dataset
from zephon import Pipeline as PublicPipeline
from zephon.ops import CountingAccumulator
from zephon.types import SampleRecord
from zephon.work import WorkSource


def _payload_dict(record: SampleRecord) -> dict[str, Any]:
    payload = record.payload
    assert isinstance(payload, dict)
    return payload


def _collect_texts(pipe: PublicPipeline) -> list[str]:
    out: list[str] = []
    it = iter(pipe)
    try:
        for item in it:
            assert isinstance(item, SampleRecord)
            out.append(_payload_dict(item).get("text", ""))
    finally:
        it.close()
    return out


def test_pipeline_checkpoint_restore_resumes_from_saved_position() -> None:
    rows = [{"text": f"sample-{i}"} for i in range(8)]
    ds1 = make_inmem_dataset("tiny", rows)
    ws1 = FakeIndexableWorkSource(ds1, chunk_size=3)

    pipe1 = (
        PublicPipeline(ws1)
        .decode_text()
        .tokenize(tokenizer_id="__fallback__", field="text")
        .options(deterministic=True, max_workers=1, default_stage_prefetch=0)
    )

    it = iter(pipe1)
    seen: list[str] = []
    try:
        for _ in range(3):
            rec = next(it)
            assert isinstance(rec, SampleRecord)
            seen.append(_payload_dict(rec).get("text", ""))
        ckpt = pipe1.checkpoint()
        remainder: list[str] = []
        for rec in it:
            assert isinstance(rec, SampleRecord)
            remainder.append(_payload_dict(rec).get("text", ""))
    finally:
        it.close()

    ds2 = make_inmem_dataset("tiny", rows)
    ws2 = FakeIndexableWorkSource(ds2, chunk_size=3)
    pipe2 = (
        PublicPipeline(ws2)
        .decode_text()
        .tokenize(tokenizer_id="__fallback__", field="text")
        .options(deterministic=True, max_workers=1, default_stage_prefetch=0)
    )

    pipe2.restore(ckpt)

    restored = _collect_texts(pipe2)
    assert restored == remainder
    assert len(seen) == 3 and len(restored) + len(seen) == len(rows)


def _parity(payload: dict[str, Any]) -> str:
    return "even" if int(payload["text"].rsplit("-", 1)[1]) % 2 == 0 else "odd"


def _shout(payload: dict[str, Any]) -> dict[str, Any]:
    return {**payload, "text": payload["text"].upper()}


def _note_batch_size(elems: list[SampleRecord]) -> list[SampleRecord]:
    """Add to each text how many records the batch it came in held."""
    for elem in elems:
        payload = _payload_dict(elem)
        elem.payload = {**payload, "text": f"{payload['text']}/{len(elems)}"}
    return elems


def _branched_pipeline(rows: list[dict[str, Any]], runner: str) -> PublicPipeline:
    ws = FakeIndexableWorkSource(make_inmem_dataset("tiny", rows), chunk_size=3)
    return (
        PublicPipeline(ws)
        .decode_text()
        .branch(
            _parity, {"even": lambda b: b.map_transform(_shout), "odd": lambda b: b}
        )
        # Holds records until a flush sentinel reaches it, so its batches end
        # where the chunks do. It does not preserve cursor order, so the engine
        # keeps flush_every_k_chunks=1 instead of turning flushes off.
        .add_op(
            "note_batch_size",
            process_many=_note_batch_size,
            accumulator=lambda: CountingAccumulator(max_batch=64),
            preserves_cursor_order=False,
        )
        .options(
            deterministic=True,
            runner=runner,
            default_stage_prefetch=0,
            # A flush sentinel after every chunk goes through the branch ops.
            flush_every_k_chunks=1,
        )
    )


@pytest.mark.parametrize(
    "runner",
    [
        "inline",
        "threads",
        "process",
        pytest.param("remote", marks=pytest.mark.requires_ray),
    ],
)
def test_branched_pipeline_checkpoint_restore_resumes_from_saved_position(
    runner: str,
) -> None:
    rows = [{"text": f"sample-{i}"} for i in range(8)]
    pipe1 = _branched_pipeline(rows, runner)

    it = iter(pipe1)
    seen: list[str] = []
    try:
        for _ in range(4):
            rec = next(it)
            assert isinstance(rec, SampleRecord)
            seen.append(_payload_dict(rec)["text"])
        ckpt = pipe1.checkpoint()
        remainder = [_payload_dict(rec)["text"] for rec in it]
    finally:
        it.close()

    pipe2 = _branched_pipeline(rows, runner)
    pipe2.restore(ckpt)

    # Batches of three, then the last two: every chunk's flush sentinel went
    # through the branches. Without them the op would hold all eight records.
    assert seen == ["SAMPLE-0/3", "sample-1/3", "SAMPLE-2/3", "sample-3/3"]
    assert _collect_texts(pipe2) == remainder
    assert remainder == ["SAMPLE-4/3", "sample-5/3", "SAMPLE-6/2", "sample-7/2"]


def test_is_indexable_reflects_work_source() -> None:
    rows = [{"text": "x"}, {"text": "y"}]
    ds = make_inmem_dataset("tiny", rows)
    ws = FakeIndexableWorkSource(ds, chunk_size=2)
    pipe = PublicPipeline(ws).decode_text()
    assert pipe.is_indexable

    non_indexable_ws = FakeIndexableWorkSource(ds, chunk_size=2)
    non_indexable_pipe = PublicPipeline(non_indexable_ws).decode_text().batch(2)
    assert not non_indexable_pipe.is_indexable


class _StreamingOnlyWorkSource(FakeIndexableWorkSource):
    supports_indexing = WorkSource.supports_indexing


def test_is_indexable_is_false_for_source_without_indexing_override() -> None:
    ds = make_inmem_dataset("tiny", [{"text": "x"}, {"text": "y"}])
    pipe = PublicPipeline(_StreamingOnlyWorkSource(ds, chunk_size=2)).decode_text()
    assert not pipe.is_indexable
