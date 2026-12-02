"""Ownership boundaries release shared input storage before retention."""

from __future__ import annotations

import gc
import pickle
import weakref
from dataclasses import dataclass
from multiprocessing.reduction import ForkingPickler
from typing import Any

import numpy as np
import pytest

from zephon._internal.stream import LazyPayload, resolve_lazy_payloads
from zephon._internal.utils import shm_coalesce as shm
from zephon.types import SampleBatch, SampleMeta, SampleRecord

torch = pytest.importorskip("torch")


def _record(payload: Any, index: int = 0) -> SampleRecord:
    return SampleRecord(
        SampleMeta(sample_id=(0, 0, index), lane_id=0, chunk_id=0, chunk_offset=index),
        payload,
    )


def _round_trip(value: Any, protocol: int = 4) -> Any:
    return pickle.loads(ForkingPickler.dumps(value, protocol))


def _transport(*payloads: Any) -> list[SampleRecord]:
    policy = shm.PayloadMemoryPolicy(
        min_item_bytes=0, min_new_allocation_bytes=0, min_forward_bytes=0
    )
    records = [_record(payload, i) for i, payload in enumerate(payloads)]
    return _round_trip(shm.prepare_microbatch(records, policy))


@pytest.mark.parametrize("kind", ["numpy", "torch", "list", "bytes"])
def test_fresh_shared_payload_releases_old_owner(kind: str) -> None:
    source: Any = {
        "numpy": np.arange(32),
        "torch": torch.arange(64)[8:40],
        "list": list(range(32)),
        "bytes": b"owned input bytes",
    }[kind]
    records = _transport(source)
    payload = records[0].payload
    assert isinstance(payload, shm._ShmLeafPayload)
    owner = weakref.ref(next(iter(payload._buffers.values())))
    del payload

    shm.own_shared_payloads(records)
    gc.collect()
    assert owner() is None
    if kind == "torch":
        assert isinstance(records[0].payload, LazyPayload)
        assert records[0].payload._buffers == {}
    else:
        assert not isinstance(records[0].payload, LazyPayload)
    resolve_lazy_payloads(records)
    result = records[0].payload
    if kind == "torch":
        torch.testing.assert_close(result, source)
        assert not result.is_shared()
    elif kind == "numpy":
        np.testing.assert_array_equal(result, source)
        assert shm._shared_numpy_storage(result) is None
    elif kind == "bytes":
        assert bytes(result) == source
    else:
        assert result == source


@pytest.mark.parametrize("protocol", [4, 5])
def test_private_tensor_stays_private_across_repeated_dispatch(protocol: int) -> None:
    source = torch.arange(20).share_memory_()
    records = [_record(source)]
    shm.own_shared_payloads(records)
    for _ in range(3):
        previous = records[0].payload
        shm.own_shared_payloads(records)
        assert records[0].payload is previous
        records = _round_trip(records, protocol)
        value = records[0].payload.resolve_payload()
        assert not value.is_shared()
        torch.testing.assert_close(value, source)


def test_coalesced_tensor_slots_copy_distinct_ranges_to_wire_bytes() -> None:
    first = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).requires_grad_()
    second = first.detach() + 20
    records = _transport(first, second)
    shm.own_shared_payloads(records)
    records = _round_trip(records)
    resolve_lazy_payloads(records)
    for record, expected in zip(records, (first, second), strict=True):
        actual = record.payload
        torch.testing.assert_close(actual, expected)
        assert actual.requires_grad == expected.requires_grad
        assert not actual.is_shared()


@pytest.mark.parametrize("kind", ["numpy", "torch"])
def test_reused_storage_is_detached_and_leaf_copies_are_independent(kind: str) -> None:
    storage = torch.arange(32).share_memory_()
    source = storage if kind == "torch" else shm._shared_numpy_view(storage)
    records = _transport({"left": source[2:12], "right": source[6:16]})
    assert any(key.startswith("reuse:") for key in records[0].payload._buffers)
    shm.own_shared_payloads(records, lazy=False)
    result = records[0].payload
    result["left"][4] = -999
    assert result["right"][0] == 6
    assert source[6] == 6


@pytest.mark.parametrize("kind", ["numpy", "torch"])
def test_materialized_strided_views_copy_only_logical_values(kind: str) -> None:
    storage = torch.arange(100).share_memory_()
    source = storage[3:24:3]
    if kind == "numpy":
        source = shm._shared_numpy_view(storage)[24:3:-3]
        source.flags.writeable = False
    records = [_record(source)]
    shm.own_shared_payloads(records, lazy=False)
    result = records[0].payload
    if kind == "torch":
        torch.testing.assert_close(result, source)
        assert not result.is_shared()
        assert (
            result.untyped_storage().nbytes() == result.numel() * result.element_size()
        )
    else:
        np.testing.assert_array_equal(result, source)
        assert not result.flags.writeable
        assert result.base is None
    assert result is not source


def test_grad_leaf_and_conjugate_values_survive_copy_and_dispatch() -> None:
    grad = torch.arange(12, dtype=torch.float32).share_memory_().requires_grad_()
    complex_source = torch.tensor([1 + 2j, 3 - 4j]).share_memory_()
    records = [_record({"grad": grad, "conjugate": complex_source.conj()})]
    shm.own_shared_payloads(records)
    records = _round_trip(records)
    resolve_lazy_payloads(records)
    result = records[0].payload
    assert result["grad"].requires_grad and result["grad"].is_leaf
    assert not result["grad"].is_shared()
    torch.testing.assert_close(result["grad"], grad)
    torch.testing.assert_close(result["conjugate"], complex_source.conj())
    result["grad"].sum().backward()
    assert grad.grad is None


def test_forwarded_structured_numpy_is_detached() -> None:
    shared = shm._shared_numpy_view(torch.arange(20, dtype=torch.int32).share_memory_())
    source = shared.view([("id", np.int32), ("count", np.int32)])
    source.flags.writeable = False
    records = _round_trip([_record(source)])
    assert shm._shared_numpy_storage(records[0].payload) is not None
    shm.own_shared_payloads(records)
    records = _round_trip(records)
    resolve_lazy_payloads(records)
    owned = records[0].payload
    np.testing.assert_array_equal(owned, source)
    assert not owned.flags.writeable
    assert shm._shared_numpy_storage(owned) is None


@dataclass
class _Packet:
    values: Any
    note: str


def test_nested_structs_batches_and_readonly_arrays() -> None:
    array = np.arange(10)
    array.flags.writeable = False
    records = _transport({"packet": _Packet((array, [1, 2, 3], b"abc"), "nested")})
    meta = records[0].meta
    batch = SampleBatch(tuple(records))
    shm.own_shared_payloads([batch])
    assert batch.records[0].meta is meta
    batch = _round_trip(batch)
    resolve_lazy_payloads([batch])
    packet = batch.records[0].payload["packet"]
    assert isinstance(packet, _Packet)
    np.testing.assert_array_equal(packet.values[0], array)
    assert not packet.values[0].flags.writeable
    assert packet.values[1] == [1, 2, 3]
    assert bytes(packet.values[2]) == b"abc"
    assert packet.note == "nested"
    assert batch.records[0].meta == meta


@pytest.mark.parametrize("changed_first", [False, True])
def test_private_payload_identity_is_preserved_in_mixed_records(
    changed_first: bool,
) -> None:
    private = {"array": np.arange(5), "tensor": torch.arange(5), "list": [1, 2]}
    private_record = _record(private)
    changed = _record(torch.arange(5).share_memory_(), 1)
    records = [changed, private_record] if changed_first else [private_record, changed]
    meta = private_record.meta
    shm.own_shared_payloads(records)
    assert private_record.payload is private
    assert private_record.meta is meta
    assert isinstance(changed.payload, LazyPayload)


class _UnknownLazy(LazyPayload):
    def resolve_payload(self) -> Any:
        raise AssertionError("Unknown payloads must stay lazy")

    def payload_nbytes(self) -> int:
        return 0


@pytest.mark.parametrize("lazy", [False, True])
def test_unsupported_and_unknown_lazy_payloads_are_unchanged(lazy: bool) -> None:
    unsupported = torch.empty(3, device="meta")
    unknown = _UnknownLazy()
    records = [_record(unsupported), _record(unknown, 1)]
    shm.own_shared_payloads(records, lazy=lazy)
    assert records[0].payload is unsupported
    assert records[1].payload is unknown


def test_torch_absent_is_a_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"array": np.arange(4)}
    records = [_record(payload)]
    monkeypatch.setattr(shm, "_get_torch", lambda: None)
    shm.own_shared_payloads(records, lazy=False)
    assert records[0].payload is payload


def test_copy_failure_leaves_all_records_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = _transport(np.arange(16), np.arange(16))
    original = [record.payload for record in records]
    inline = shm._inline_buffer
    calls = 0

    def fail_second_copy(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise MemoryError("injected ownership copy failure")
        return inline(*args, **kwargs)

    monkeypatch.setattr(shm, "_inline_buffer", fail_second_copy)
    with pytest.raises(MemoryError, match="injected ownership copy failure"):
        shm.own_shared_payloads(records)
    assert all(record.payload is before for record, before in zip(records, original))
