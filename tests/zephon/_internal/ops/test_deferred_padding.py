# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

from typing import Any

import pytest

from zephon._internal.ops.deferred_padding import (
    DEFERRED_PADDING_TAG,
    DeferredPadding,
    pad_deferred,
    pad_sequence,
    retag_padding,
)
from zephon.types import SampleMeta, SampleRecord

_SPEC = DeferredPadding((("input_ids", 9), ("attention_mask", 0)))


def _rec(
    i: int, ids: Any, *, spec: DeferredPadding | None = _SPEC, **extra: Any
) -> SampleRecord:
    tags = {DEFERRED_PADDING_TAG: spec} if spec is not None else {}
    meta = SampleMeta(sample_id=(0, 0, i), lane_id=0, chunk_id=0, tags=tags)
    mask = [1] * len(ids)
    return SampleRecord(
        meta=meta, payload={"input_ids": ids, "attention_mask": mask, **extra}
    )


def test_pads_each_field_to_longest_row_and_drops_tag() -> None:
    records = [_rec(0, [1, 2]), _rec(1, [3, 4, 5, 6]), _rec(2, [7])]
    pad_deferred(records)

    assert [r.payload["input_ids"] for r in records] == [
        [1, 2, 9, 9],
        [3, 4, 5, 6],
        [7, 9, 9, 9],
    ]
    assert [r.payload["attention_mask"] for r in records] == [
        [1, 1, 0, 0],
        [1, 1, 1, 1],
        [1, 0, 0, 0],
    ]
    assert all(DEFERRED_PADDING_TAG not in r.meta.tags for r in records)


def test_left_padding_prepends() -> None:
    spec = DeferredPadding((("input_ids", 9), ("attention_mask", 0)), left=True)
    records = [_rec(0, [1], spec=spec), _rec(1, [2, 3, 4], spec=spec)]
    pad_deferred(records)

    assert records[0].payload["input_ids"] == [9, 9, 1]
    assert records[0].payload["attention_mask"] == [0, 0, 1]


def test_untagged_records_are_left_alone() -> None:
    plain = _rec(0, [1, 2, 3, 4, 5], spec=None)
    plain_meta = plain.meta
    tagged = [_rec(1, [1]), _rec(2, [1, 2])]
    pad_deferred([plain, *tagged])

    # The target is the longest tagged row; the untagged row neither sets it
    # nor changes.
    assert plain.payload["input_ids"] == [1, 2, 3, 4, 5]
    assert plain.meta is plain_meta
    assert [r.payload["input_ids"] for r in tagged] == [[1, 9], [1, 2]]


def test_no_tags_is_a_no_op() -> None:
    records = [_rec(0, [1], spec=None), _rec(1, [1, 2], spec=None)]
    before = [(r.meta, r.payload) for r in records]
    pad_deferred(records)
    assert [(r.meta, r.payload) for r in records] == before


def test_does_not_mutate_aliased_lists_or_shared_payloads() -> None:
    ids = [1, 2]
    short = _rec(0, ids, labels=ids)
    original_payload = short.payload
    pad_deferred([short, _rec(1, [1, 2, 3])])

    assert short.payload["input_ids"] == [1, 2, 9]
    # The labels list was the same object as input_ids; padding copies.
    assert short.payload["labels"] == [1, 2]
    assert original_payload["input_ids"] == [1, 2]


def test_keeps_other_tags() -> None:
    record = _rec(0, [1])
    record.meta = SampleMeta(
        sample_id=(0, 0, 0),
        lane_id=0,
        chunk_id=0,
        tags={DEFERRED_PADDING_TAG: _SPEC, "_other": 1},
    )
    pad_deferred([record])
    assert record.meta.tags == {"_other": 1}


@pytest.mark.parametrize("left", [False, True])
def test_pad_sequence_numpy_keeps_dtype(left: bool) -> None:
    np = pytest.importorskip("numpy")
    row = np.asarray([1, 2], dtype=np.uint32)
    out = pad_sequence(row, 2, 9, left=left)

    assert out.dtype == np.uint32
    assert out.tolist() == ([9, 9, 1, 2] if left else [1, 2, 9, 9])


@pytest.mark.parametrize("left", [False, True])
def test_pad_sequence_torch_keeps_dtype(left: bool) -> None:
    torch = pytest.importorskip("torch")
    row = torch.tensor([1, 2], dtype=torch.int32)
    out = pad_sequence(row, 1, 9, left=left)

    assert out.dtype == torch.int32
    assert out.tolist() == ([9, 1, 2] if left else [1, 2, 9])


def test_pad_sequence_extends_list_in_place_only_when_asked() -> None:
    row = [1]
    assert pad_sequence(row, 1, 9) == [1, 9]
    assert row == [1]
    assert pad_sequence(row, 1, 9, extend_list=True) is row
    assert row == [1, 9]


_WITH_LOSS_MASK = DeferredPadding(
    (("input_ids", 9), ("attention_mask", 0), ("loss_mask", 0))
)


@pytest.mark.parametrize("left", [False, True])
def test_aligned_loss_mask_is_zero_padded_on_the_token_side(left: bool) -> None:
    spec = DeferredPadding(_WITH_LOSS_MASK.pad_values, left=left)
    short = _rec(0, [1, 2], spec=spec, loss_mask=[0, 1])
    pad_deferred([short, _rec(1, [3, 4, 5, 6], spec=spec, loss_mask=[1, 1, 1, 1])])

    assert short.payload["loss_mask"] == ([0, 0, 0, 1] if left else [0, 1, 0, 0])
    assert short.payload["input_ids"] == ([9, 9, 1, 2] if left else [1, 2, 9, 9])


def test_misaligned_optional_field_is_left_unpadded() -> None:
    """A loss_mask that does not match the unpadded tokens is not guessed at."""
    short = _rec(0, [1, 2], spec=_WITH_LOSS_MASK, loss_mask=[1, 1, 1])
    pad_deferred([short, _rec(1, [3, 4, 5, 6], spec=_WITH_LOSS_MASK)])

    assert short.payload["input_ids"] == [1, 2, 9, 9]
    assert short.payload["loss_mask"] == [1, 1, 1]


def test_width_comes_from_the_token_field_only() -> None:
    """A long optional field on one record does not widen the batch."""
    a = _rec(0, [1, 2], spec=_WITH_LOSS_MASK, loss_mask=[1, 1, 1, 1, 1])
    b = _rec(1, [3, 4, 5], spec=_WITH_LOSS_MASK)
    pad_deferred([a, b])

    assert a.payload["input_ids"] == [1, 2, 9]
    assert b.payload["input_ids"] == [3, 4, 5]


def test_records_the_padded_field_count_and_side() -> None:
    short, longest = _rec(0, [1, 2]), _rec(1, [3, 4, 5])
    pad_deferred([short, longest])

    assert short.meta.tags["_batch_padding"] == {
        "field": "input_ids",
        "padding_length": 1,
        "left": False,
    }
    # padding_length stays pack_flat's; to_training reads the tag per field.
    assert short.meta.padding_length is None
    # The longest row gets no padding and no record of it.
    assert "_batch_padding" not in longest.meta.tags


def test_records_left_padding() -> None:
    spec = DeferredPadding((("input_ids", 9),), left=True)
    short = _rec(0, [1], spec=spec)
    pad_deferred([short, _rec(1, [2, 3], spec=spec)])

    assert short.meta.tags["_batch_padding"] == {
        "field": "input_ids",
        "padding_length": 1,
        "left": True,
    }


def _bare(i: int, row: Any) -> SampleRecord:
    meta = SampleMeta(
        sample_id=(0, 0, i), lane_id=0, chunk_id=0, tags={DEFERRED_PADDING_TAG: _SPEC}
    )
    return SampleRecord(meta=meta, payload=row)


def test_pads_a_payload_that_is_a_bare_token_list() -> None:
    records = [_bare(0, [1, 2, 3]), _bare(1, [4, 5, 6, 7, 8])]
    pad_deferred(records)

    assert [r.payload for r in records] == [[1, 2, 3, 9, 9], [4, 5, 6, 7, 8]]
    # A bare row has no field name.
    assert records[0].meta.tags["_batch_padding"] == {
        "field": None,
        "padding_length": 2,
        "left": False,
    }


def test_pads_a_payload_that_is_a_bare_numpy_row() -> None:
    np = pytest.importorskip("numpy")
    records = [_bare(0, np.asarray([1, 2, 3])), _bare(1, np.asarray([4, 5, 6, 7, 8]))]
    pad_deferred(records)

    assert [r.payload.tolist() for r in records] == [[1, 2, 3, 9, 9], [4, 5, 6, 7, 8]]


def test_ignores_payloads_that_are_not_token_rows() -> None:
    text = _bare(0, "not tokens")
    pad_deferred([text, _bare(1, [1, 2, 3])])

    assert text.payload == "not tokens"
    assert DEFERRED_PADDING_TAG not in text.meta.tags


def test_retag_padding_sets_replaces_or_drops_the_tag() -> None:
    record = _rec(0, [1])
    other = DeferredPadding((("input_ids", 1),))

    retag_padding([record], other)
    assert record.meta.tags[DEFERRED_PADDING_TAG] is other
    retag_padding([record], None)
    assert DEFERRED_PADDING_TAG not in record.meta.tags
