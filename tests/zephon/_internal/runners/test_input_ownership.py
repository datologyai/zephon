# Copyright 2026 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Input ownership at real accumulator and worker boundaries."""

import pickle
from collections.abc import Sequence
from dataclasses import replace
from multiprocessing.reduction import ForkingPickler
from typing import Any

import pytest

from tests.zephon._internal.runners._helpers import _ctx_services, _mk_record
from tests.zephon._internal.test_mtp import _mk_pipe
from zephon._internal.graph import Node, Stage
from zephon._internal.ops.shuffle_buffer import ShuffleBuffer
from zephon._internal.runners.inline import InlineStageRunner
from zephon._internal.runners.process import ProcessStageRunner
from zephon._internal.runners.threads import ThreadStageRunner
from zephon._internal.utils.shm_coalesce import (
    PayloadMemoryPolicy,
    _shared_numpy_storage,
    prepare_microbatch,
)
from zephon.ops.accumulators import CountingAccumulator
from zephon.ops.base import BaseOp
from zephon.ops.traits import OpTraits
from zephon.types import SampleRecord

pytestmark = pytest.mark.integration
torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
_POLICY = PayloadMemoryPolicy(
    min_item_bytes=0, min_new_allocation_bytes=0, min_forward_bytes=0
)


def _assert_private(payload: dict[str, Any]) -> None:
    assert not payload["tensor"].is_shared()
    assert _shared_numpy_storage(payload["array"]) is None
    assert not payload["array"].flags.writeable


class _ReadOwnedInputs(CountingAccumulator[SampleRecord]):
    @property
    def reads_payload(self) -> bool:
        return True

    def push_many(self, elems: Sequence[SampleRecord]) -> list:
        for record in elems:
            _assert_private(record.payload)
        return super().push_many(elems)


class _RetainingOp(BaseOp):
    def __init__(self, *, reads_payload: bool, process: bool) -> None:
        super().__init__()
        self.reads_payload = reads_payload
        self.process = process

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=True, retains_inputs=True)

    def accumulator(self, *, deterministic: bool, ctx: dict[str, Any]) -> Any:
        cls = _ReadOwnedInputs if self.reads_payload else CountingAccumulator
        return cls(max_batch=3)

    def process_many(self, records: list[SampleRecord]) -> list[SampleRecord]:
        for record in records:
            # Payload-reading accumulators materialize before dispatch. The
            # existing process reducer can then share raw tensors again.
            if not (self.reads_payload and self.process):
                _assert_private(record.payload)
            assert record.payload["tensor"].tolist() == [record.meta.sample_id[-1]] * 4
            assert record.payload["array"].tolist() == list(range(4))
        return records


@pytest.mark.parametrize("kind", ["inline", "thread", "process"])
@pytest.mark.parametrize("reads_payload", [False, True])
def test_ownership_precedes_accumulator_and_survives_worker_dispatch(
    kind: str, reads_payload: bool
) -> None:
    records = []
    for i in range(7):
        record = _mk_record(i)
        array = np.arange(4)
        array.flags.writeable = False
        record.payload = {"tensor": torch.full((4,), i), "array": array}
        records.append(record)
    incoming = pickle.loads(ForkingPickler.dumps(prepare_microbatch(records, _POLICY)))
    node = Node(
        "retainer", _RetainingOp(reads_payload=reads_payload, process=kind == "process")
    )
    stage = Stage("owned_inputs", [node], "auto", "test")
    cls = {
        "inline": InlineStageRunner,
        "thread": ThreadStageRunner,
        "process": ProcessStageRunner,
    }[kind]
    kwargs = {"memory_policy": _POLICY} if kind == "process" else {}
    runner = cls(
        stage,
        _ctx_services(),
        max_workers=1,
        deterministic=True,
        stage_output_mode="stream_items",
        **kwargs,
    )
    try:
        out = list(runner.run(incoming))
    finally:
        runner.close()
    assert [r.meta.sample_id[-1] for r in out] == list(range(7))


class _BorrowedShuffle(ShuffleBuffer):
    def traits(self) -> OpTraits:
        return replace(super().traits(), retains_inputs=False)

    def validation_samples(self) -> list[SampleRecord]:
        return [_mk_record(i) for i in range(4)]


def test_shuffle_ownership_is_limited_to_streaming_retention() -> None:
    assert ShuffleBuffer(8, algorithm="streaming").traits().retains_inputs
    assert not ShuffleBuffer(1, algorithm="streaming").traits().retains_inputs
    assert not ShuffleBuffer(8, algorithm="block").traits().retains_inputs
    assert not ShuffleBuffer(8, algorithm="block_warmup").traits().retains_inputs


def _token_bytes(payload: dict[str, Any]) -> dict[str, Any]:
    return {"tokens": np.frombuffer(payload["text"].encode(), dtype=np.uint8).copy()}


@pytest.mark.parametrize("mtp", [False, True])
def test_owned_shuffle_preserves_order_values_and_checkpoint_replay(mtp: bool) -> None:
    def make(owned: bool = True) -> Any:
        op = ShuffleBuffer if owned else _BorrowedShuffle
        return (
            _mk_pipe(
                n_rows=48,
                chunk_size=4,
                mtp=mtp,
                runner="process",
                shm_min_item_bytes=0,
                shm_min_new_allocation_bytes=0,
                shm_min_forward_bytes=0,
            )
            .map_transform(_token_bytes)
            .add_op(op(8, seed=9176))
            .batch(4, drop_last=False)
        )

    def signature(batch: Any) -> list:
        return [
            (record.meta.sample_id, bytes(record.payload["tokens"]))
            for record in batch.records
        ]

    baseline = [value for batch in make(False) for value in signature(batch)]
    assert len(baseline) == 48
    pipeline = make()
    iterator = iter(pipeline)
    try:
        prefix = [value for _ in range(3) for value in signature(next(iterator))]
        checkpoint = pipeline.checkpoint()
    finally:
        iterator.close()
    restored = make()
    restored.restore(checkpoint)
    suffix = [value for batch in restored for value in signature(batch)]
    assert prefix + suffix == baseline
