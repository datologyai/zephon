# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Trainer-side pinning of received payloads."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from importlib import import_module
from typing import Any, NamedTuple
from unittest import mock

import pytest

from zephon.types import SampleBatch, SampleMeta, SampleRecord

torch = pytest.importorskip("torch")
pinning = import_module("zephon._internal.pin_memory")


def test_pin_nested_batch_payloads(monkeypatch: pytest.MonkeyPatch) -> None:

    class Pair(NamedTuple):
        tensor: Any
        other: Any

    class Custom:
        def pin_memory(self) -> str:
            return "pinned"

    class Opaque(dict):
        pass

    src = torch.arange(6).reshape(2, 3)
    other = torch.empty(0, device="meta")
    copy = src.clone()
    pin = mock.Mock(return_value=copy)
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    meta = SampleMeta((0, 0, 0), 0, 0, tags={"skip": src})
    opaque = Opaque(tensor=src)
    ids = [1, 2, 3]
    first = SampleRecord(
        meta,
        {
            "pair": [1, Pair(src, other), 2],
            "custom": Custom(),
            "opaque": opaque,
            "missing": None,
            "ids": ids,
        },
    )
    second = SampleRecord(meta, src)
    batch = SampleBatch((first, second))
    pinning.pin_item(batch)
    assert batch.records == (first, second)
    assert first.meta.tags["skip"] is src
    assert type(first.payload["pair"][1]) is Pair
    assert first.payload["pair"][1].tensor is second.payload is copy
    assert first.payload["pair"][1].other is other
    assert first.payload["custom"] == "pinned"
    assert list(first.payload) == ["pair", "custom", "opaque", "missing", "ids"]
    assert first.payload["opaque"] is opaque and opaque["tensor"] is src
    assert first.payload["missing"] is None
    assert first.payload["ids"] is ids
    pin.assert_called_once()


def test_pin_copies_only_changed_plain_containers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from collections import OrderedDict

    tensor = torch.zeros(1)
    pinned = tensor.clone()
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: pinned)
    unchanged = {"ids": [1, 2], "label": "cat"}
    nested = [unchanged, (tensor,)]
    payload = OrderedDict(samples=nested)
    # The original container is also visible through the transport metadata.
    record = SampleRecord(
        SampleMeta((0, 0, 0), 0, 0, tags={"samples": nested}), payload
    )
    pinning.pin_item(record)
    assert type(record.payload) is OrderedDict
    assert record.payload["samples"] is not nested
    assert record.payload["samples"][0] is unchanged
    assert type(record.payload["samples"][1]) is tuple
    assert record.payload["samples"][1][0] is pinned
    assert record.meta.tags["samples"][1][0] is tensor


def test_unchanged_namedtuple_keeps_parent_identity() -> None:
    class Pair(NamedTuple):
        x: int
        y: int

    payload = {"point": Pair(3, 4)}
    record = SampleRecord(SampleMeta((0, 0, 0), 0, 0), payload)
    pinning.pin_item(record)
    assert record.payload is payload


def test_pin_defaultdict_preserves_value_order_and_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    b, a = torch.tensor(2), torch.tensor(1)
    pinned_b, pinned_a = b.clone(), a.clone()
    copies = {id(b): pinned_b, id(a): pinned_a}
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: copies[id(self)])
    source = defaultdict(list, [("b", b), ("a", a)])
    untouched = defaultdict(int, [("z", 0)])
    record = SampleRecord(SampleMeta((0, 0, 0), 0, 0), [source, source, untouched])

    pinning.pin_item(record)

    result, alias, same = record.payload
    assert list(result) == ["b", "a"]
    first, second = result.values()
    assert first is pinned_b and second is pinned_a
    assert type(result) is defaultdict and result.default_factory is list
    assert alias is result and same is untouched
    assert source["b"] is b and source["a"] is a


def test_repeated_tensor_checks_layout_once(monkeypatch: pytest.MonkeyPatch) -> None:
    source = torch.arange(3)
    pinned = source.clone()
    contiguous = mock.Mock(return_value=True)
    monkeypatch.setattr(torch.Tensor, "is_contiguous", contiguous)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: pinned)
    meta = SampleMeta((0, 0, 0), 0, 0)
    batch = SampleBatch((SampleRecord(meta, source), SampleRecord(meta, source)))
    pinning.pin_item(batch)
    contiguous.assert_called_once()
    assert all(record.payload is pinned for record in batch.records)


def test_sparse_layout_uses_native_pinning(monkeypatch: pytest.MonkeyPatch) -> None:
    sparse = torch.eye(2).to_sparse_csr()
    native = mock.Mock(return_value=sparse)
    monkeypatch.setattr(torch.Tensor, "pin_memory", native)
    pinning.pin_item(SampleRecord(SampleMeta((0, 0, 0), 0, 0), sparse))
    native.assert_called_once()


def test_shared_hook_overrides_struct_fields_once_per_item() -> None:
    hook = mock.Mock(side_effect=lambda: object())

    @dataclass
    class Custom:
        tensor: Any

        def pin_memory(self) -> object:
            return hook()

    source = Custom(torch.zeros(1))
    meta = SampleMeta((0, 0, 0), 0, 0)
    first, second = SampleRecord(meta, source), SampleRecord(meta, source)
    pinning.pin_item(SampleBatch((first, second)))
    hook.assert_called_once()
    assert first.payload is second.payload
    third = SampleRecord(meta, source)
    pinning.pin_item(third)
    assert hook.call_count == 2 and third.payload is not first.payload


@pytest.mark.parametrize("family", ["dataclass", "attrs", "pydantic"])
def test_pin_structured_fields(family: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if family == "dataclass":

        @dataclass(frozen=True)
        class Data:
            tensor: Any
            derived: Any = field(init=False)

            def __post_init__(self) -> None:
                object.__setattr__(self, "derived", self.tensor)

        cls = Data
    elif family == "attrs":
        attrs = pytest.importorskip("attrs")

        @attrs.frozen
        class Attrs:
            tensor: Any

        cls = Attrs
    else:
        pydantic = pytest.importorskip("pydantic", minversion="2")

        class Model(pydantic.BaseModel):
            tensor: Any

        cls = Model

    tensor = torch.arange(3)
    pinned = tensor.clone()
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: pinned)
    source = cls(tensor=tensor)
    scalar = cls(tensor=42)
    payload = [source, scalar, source]
    record = SampleRecord(SampleMeta((0, 0, 0), 0, 0), payload)
    pinning.pin_item(record)
    result, same, repeated = record.payload
    assert type(result) is cls and result.tensor is pinned
    assert repeated is result
    assert source.tensor is tensor and same is scalar
    if family == "dataclass":
        assert result.derived is pinned and source.derived is tensor


@pytest.mark.parametrize("view", ["transpose", "expand", "column"])
def test_strided_copy_layout(view: str, monkeypatch: pytest.MonkeyPatch) -> None:
    matrix = torch.arange(128 * 64).reshape(128, 64)
    source = {
        "transpose": matrix.T,
        "expand": matrix[0].expand_as(matrix),
        "column": matrix[:, 0],
    }[view]
    # Exercise the real strided copy and storage sizing on CPU-only CI.
    # The CUDA integration test checks the allocator and the transfer itself.
    empty_like = torch.empty_like

    def allocate(value: Any, *, pin_memory: bool) -> Any:
        assert pin_memory
        return empty_like(value)

    monkeypatch.setattr(torch, "empty_like", allocate)
    record = SampleRecord(SampleMeta((0, 0, 0), 0, 0), source)
    pinning.pin_item(record)
    result = record.payload
    torch.testing.assert_close(result, source)
    assert result.untyped_storage().nbytes() == source.numel() * source.element_size()
    if view == "transpose":
        assert result.stride() == source.stride()


def test_pin_dataclass_mapping_keeps_attribute_and_key_in_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outputs = pytest.importorskip("transformers.modeling_outputs")
    source = torch.ones(2)
    replacement = source.clone()
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: replacement)
    model = outputs.BaseModelOutput(last_hidden_state=source)
    record = SampleRecord(SampleMeta((0, 0, 0), 0, 0), model)
    pinning.pin_item(record)
    result = record.payload
    assert result.last_hidden_state is result["last_hidden_state"] is replacement
    assert result[0] is replacement
    assert model.last_hidden_state is model["last_hidden_state"] is source
