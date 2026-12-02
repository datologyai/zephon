# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Pad tokenizer output to the longest row of the final batch.

``tokenize(padding=True)`` means "pad to the longest row in the batch". The
tokenize op cannot do that by itself: its accumulator groups up to
``max_batch`` records, and those groups neither line up with ``batch()`` nor
start at the same record after a restore (replay re-tokenizes from the start
of the oldest in-flight chunk). Padding per group therefore gives rows of one
batch different widths, and gives different widths after a restore.

When the plan has a ``Batch``, the Engine sets :data:`PAD_AT_BATCH_SERVICE`
in the op context. The tokenize op then leaves rows unpadded and tags each
record with a :class:`DeferredPadding`, and ``Batch`` calls
:func:`pad_deferred` on every batch it forms. Batch boundaries follow the
delivered stream, so the widths are the same with or without a restore.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

from zephon._internal.utils.torch_compat import _tensor_lock_ctx
from zephon.types import SampleRecord

DEFERRED_PADDING_TAG = "_deferred_padding"
"""``SampleMeta.tags`` key holding the record's :class:`DeferredPadding`."""

PAD_AT_BATCH_SERVICE = "pad_longest_at_batch"
"""Op-context key; True when a ``Batch`` downstream pads tagged records."""


@dataclass(frozen=True, slots=True)
class DeferredPadding:
    """Values ``Batch`` pads a record's token fields with.

    Attributes:
        pad_values: ``(field, pad value)`` pairs, for example
            ``(("input_ids", pad_id), ("attention_mask", 0))``.
        left: Pad at the start of the row instead of the end.
    """

    pad_values: tuple[tuple[str, int], ...]
    left: bool = False


def seq_len(seq: Any) -> int:
    """Return the length of a 1-D list, NumPy array, or tensor row."""
    shape = getattr(seq, "shape", None)
    if shape is not None:
        try:
            return int(shape[0])
        except (TypeError, IndexError):
            pass
    return len(cast(Sequence[int], seq))


def pad_sequence(
    seq: Any,
    pad_len: int,
    pad_val: int,
    *,
    left: bool = False,
    extend_list: bool = False,
) -> Any:
    """Return ``seq`` with ``pad_len`` copies of ``pad_val`` added on one side.

    The result keeps the container type and dtype of ``seq``.

    Args:
        seq: A 1-D list, NumPy array, PyTorch tensor, or TensorFlow tensor.
        pad_len: Number of pad values to add.
        pad_val: The pad value.
        left: Add the padding before the row instead of after it.
        extend_list: Extend a ``list`` in place when padding on the right.
            Only safe when nothing else holds a reference to the list.
    """
    module = type(seq).__module__
    if "torch" in module:
        import torch

        t = cast("torch.Tensor", seq)
        with _tensor_lock_ctx():
            pad = torch.full((pad_len,), pad_val, dtype=t.dtype, device=t.device)
            return torch.cat((pad, t) if left else (t, pad), dim=-1)
    if "numpy" in module:
        import numpy as np

        arr = cast("np.ndarray", seq)
        pad_arr = np.full((pad_len,), pad_val, dtype=arr.dtype)
        return np.concatenate((pad_arr, arr) if left else (arr, pad_arr))
    if "tensorflow" in module:
        import tensorflow as tf

        t2 = cast("tf.Tensor", seq)
        pad_t = tf.fill((pad_len,), tf.cast(pad_val, t2.dtype))
        return tf.concat((pad_t, t2) if left else (t2, pad_t), axis=-1)
    if extend_list and not left and isinstance(seq, list):
        seq.extend([pad_val] * pad_len)
        return seq
    pad_list = [pad_val] * pad_len
    row = list(cast(Sequence[int], seq))
    return pad_list + row if left else row + pad_list


def pad_deferred(records: Sequence[SampleRecord]) -> None:
    """Pad tagged records to the longest row among them, then drop the tag.

    Each field is padded to the longest value of that field across the tagged
    records. Records without the tag are left as they are. The padded rows go
    into a new payload dict, so a dict shared with other records is not
    changed.
    """
    specs = [record.meta.tags.get(DEFERRED_PADDING_TAG) for record in records]
    if all(spec is None for spec in specs):
        return

    targets: dict[str, int] = {}
    for record, spec in zip(records, specs):
        payload = record.payload
        if spec is None or not isinstance(payload, dict):
            continue
        for field, _ in spec.pad_values:
            value = payload.get(field)
            if value is not None:
                targets[field] = max(targets.get(field, 0), seq_len(value))

    for record, spec in zip(records, specs):
        if spec is None:
            continue
        payload = record.payload
        if isinstance(payload, dict):
            padded: dict[str, Any] = {}
            for field, pad_val in spec.pad_values:
                value = payload.get(field)
                if value is None:
                    continue
                pad_len = targets[field] - seq_len(value)
                if pad_len > 0:
                    padded[field] = pad_sequence(
                        value, pad_len, pad_val, left=spec.left
                    )
            if padded:
                record.payload = {**payload, **padded}
        tags = {k: v for k, v in record.meta.tags.items() if k != DEFERRED_PADDING_TAG}
        record.meta = replace(record.meta, tags=tags)
