# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Pin received payloads in the trainer. Imported only by a pinning receiver."""

from __future__ import annotations

import copy
from collections import defaultdict
from typing import Any

import optree
import torch
from torch import Tensor

from zephon._internal.utils.struct_fields import struct_field_names
from zephon.types import SampleBatch, StreamItem

_SCALAR_TYPES = frozenset({int, bool, float, complex, str, bytes, type(None)})


def _pin_noncontiguous(value: Tensor) -> Tensor:
    if (
        value.layout is not torch.strided
        or type(value).pin_memory is not Tensor.pin_memory
    ):
        return value.pin_memory()
    if value.is_pinned():
        return value
    # empty_like preserves dense transposes but gives overlapping or gapped
    # views compact writable storage. Copy directly into the pinned allocation.
    return torch.empty_like(value, pin_memory=True).copy_(value)


class _PayloadPinner:
    __slots__ = ("_pinned",)

    def __init__(self) -> None:
        self._pinned: dict[int, tuple[Any, Any]] = {}

    def pin(self, value: Any) -> Any:
        kind = type(value)
        if kind is dict:
            children = value.items()
        elif kind is list or kind is tuple:
            # A tensor or custom leaf can sit between two scalar token IDs.
            if _SCALAR_TYPES.issuperset(map(type, value)):
                return value
            children = enumerate(value)
        else:
            identity = id(value)
            entry = self._pinned.get(identity)
            if entry is not None:
                return entry[1]
            if isinstance(value, Tensor):
                if not value.is_cpu:
                    return value
                try:
                    native_pin = value.is_contiguous()
                except RuntimeError:
                    # Compressed sparse layouts have no contiguity query.
                    if value.layout is torch.strided:
                        raise
                    native_pin = True
                pinned = value.pin_memory() if native_pin else _pin_noncontiguous(value)
            else:
                if kind in _SCALAR_TYPES or isinstance(value, type):
                    return value
                hook = getattr(value, "pin_memory", None)
                if callable(hook):
                    pinned = hook()
                else:
                    pinned = self._pin_node(value)
                    if pinned is value:
                        return value
            self._pinned[identity] = (value, pinned)
            return pinned

        # Metadata and opaque objects can share these containers with the payload.
        result = None
        for key, child in children:
            if type(child) in _SCALAR_TYPES:
                continue
            replacement = self.pin(child)
            if replacement is not child:
                if result is None:
                    result = value.copy() if kind is dict else list(value)
                result[key] = replacement
        if result is None:
            return value
        return tuple(result) if kind is tuple else result

    def _pin_node(self, value: Any) -> Any:
        if type(value) is defaultdict:
            # optree 0.12 rebuilds defaultdicts in sorted key order.
            result = value
            for key, child in value.items():
                if type(child) in _SCALAR_TYPES:
                    continue
                replacement = self.pin(child)
                if replacement is not child:
                    if result is value:
                        result = value.copy()
                    result[key] = replacement
            return result
        fields = struct_field_names(type(value), include_non_init=True)
        if fields is not None:
            return self._pin_fields(value, fields)
        if optree.tree_is_leaf(value):
            return value
        children, metadata, _, rebuild = optree.tree_flatten_one_level(value)
        changed = False
        for i, child in enumerate(children):
            replacement = self.pin(child)
            if replacement is not child:
                children[i] = replacement
                changed = True
        return rebuild(metadata, children) if changed else value

    def _pin_fields(self, value: Any, fields: tuple[str, ...]) -> Any:
        result = value
        for name in fields:
            # attrs and init=False dataclass slots can be unset.
            child = getattr(value, name, None)
            replacement = self.pin(child)
            if replacement is not child:
                if result is value:
                    result = copy.copy(value)
                    if result is value:
                        raise TypeError(
                            f"{type(value).__name__}.__copy__ returned self. "
                            "Implement pin_memory() to pin this payload."
                        )
                # Some dataclasses (e.g. Transformers ModelOutput) also expose
                # fields through a mapping. Keep both access paths consistent.
                if isinstance(result, dict) and result.get(name) is child:
                    result[name] = replacement
                    if getattr(result, name) is replacement:
                        continue
                object.__setattr__(result, name, replacement)
        return result


def pin_item(item: StreamItem) -> None:
    """Pin one delivered item, sharing tensor and hook results across its records."""
    pin = _PayloadPinner().pin
    for record in item.records if isinstance(item, SampleBatch) else (item,):
        record.payload = pin(record.payload)


def pin_output(value: object) -> object:
    """Pin record payloads in place or return the pinned result of a collator."""
    if isinstance(value, StreamItem):
        pin_item(value)
        return value
    return _PayloadPinner().pin(value)
