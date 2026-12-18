"""Tests for the tensor coalescing SHM optimization."""

from __future__ import annotations

import gc
import pickle
import sys
import weakref
from io import BytesIO
from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from zephon._internal.ops.decode_text import DecodeText
from zephon._internal.stream import LazyPayload, resolve_lazy_payloads
from zephon._internal.utils import shm, shm_coalesce
from zephon._internal.utils.shm_coalesce import (
    MicrobatchEnvelope,
    PayloadMemoryPolicy,
    ShmLazyPayload,
    _shared_numpy_storage,
    _ShmBytes,
    _ShmBytesLegacy,
    _ShmLeafPayload,
    prepare_microbatch,
)
from zephon.ops.accumulators import CountingAccumulator
from zephon.types import SampleBatch, SampleMeta, SampleRecord

torch = pytest.importorskip("torch")


def _policy(min_item_bytes: int = 4096, **overrides: Any) -> PayloadMemoryPolicy:
    """Use small, explicit transport thresholds for the fixture payloads."""
    sizes = dict(
        min_item_bytes=min_item_bytes,
        min_new_allocation_bytes=min_item_bytes,
        min_forward_bytes=min_item_bytes,
    )
    return PayloadMemoryPolicy(**(sizes | overrides))


def _forking_round_trip(obj: object) -> bytes:
    buf = BytesIO()
    ForkingPickler(buf).dump(obj)
    return buf.getvalue()


def _meta(i: int) -> SampleMeta:
    return SampleMeta(sample_id=(0, 0, i), lane_id=0, chunk_id=0, chunk_offset=i)


def _round_trip(coalesced: Any, *, protocol: int | None = None) -> list:
    """ForkingPickler round-trip — returns records with unresolved LazyPayloads."""
    restored = pickle.loads(ForkingPickler.dumps(coalesced, protocol))
    assert isinstance(restored, list)
    return restored


def _round_trip_resolved(
    coalesced: Any, *, protocol: int | None = None, hops: int = 1
) -> list:
    """Full round-trip simulating worker → pump → worker resolve."""
    restored = coalesced
    for _ in range(hops):
        restored = _round_trip(restored, protocol=protocol)
    resolve_lazy_payloads(restored)
    return restored


def _prepare(
    *payloads: Any, policy: PayloadMemoryPolicy | None = None
) -> MicrobatchEnvelope:
    """Prepare fixture records, using zero thresholds unless supplied explicitly."""
    return prepare_microbatch(
        [SampleRecord(_meta(i), payload) for i, payload in enumerate(payloads)],
        _policy(0) if policy is None else policy,
    )


def _transport(
    *payloads: Any,
    policy: PayloadMemoryPolicy | None = None,
    protocol: int | None = None,
) -> list[Any]:
    prepared = _prepare(*payloads, policy=policy)
    return [r.payload for r in _round_trip_resolved(prepared, protocol=protocol)]


def _shared_storage(value: Any) -> Any | None:
    if isinstance(value, torch.Tensor):
        return value.untyped_storage() if value.is_shared() else None
    return shm_coalesce._shared_numpy_storage(value)


# ---------------------------------------------------------------------------
# Basic round-trip
# ---------------------------------------------------------------------------


class TestCoalesceMicrobatchRoundTrip:
    """Coalesce → ForkingPickler → pickle.loads → resolve should recover original data."""

    def test_single_dtype(self) -> None:
        records: list[SampleRecord] = [
            SampleRecord(
                meta=_meta(i),
                payload={
                    "input_ids": torch.arange(5, dtype=torch.long) + i * 10,
                    "attention_mask": torch.ones(5, dtype=torch.long),
                    "text": f"sample-{i}",
                },
            )
            for i in range(4)
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        assert isinstance(coalesced, MicrobatchEnvelope)

        # Only 1 dtype → 1 SHM buffer
        assert len(coalesced.buffers) == 1
        assert "torch.int64" in coalesced.buffers
        buf = coalesced.buffers["torch.int64"]
        assert buf.is_shared()

        restored = _round_trip_resolved(coalesced)
        assert len(restored) == 4
        for i, rec in enumerate(restored):
            assert isinstance(rec, SampleRecord)
            assert rec.meta.chunk_offset == i
            assert rec.payload["text"] == f"sample-{i}"
            torch.testing.assert_close(
                rec.payload["input_ids"],
                torch.arange(5, dtype=torch.long) + i * 10,
            )
            torch.testing.assert_close(
                rec.payload["attention_mask"],
                torch.ones(5, dtype=torch.long),
            )

    def test_mixed_dtypes(self) -> None:
        records: list[SampleRecord] = [
            SampleRecord(
                meta=_meta(i),
                payload={
                    "tokens": torch.arange(3, dtype=torch.long),
                    "features": torch.randn(4, dtype=torch.float32),
                },
            )
            for i in range(2)
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        # 2 dtypes → 2 SHM buffers
        assert len(coalesced.buffers) == 2
        assert "torch.int64" in coalesced.buffers
        assert "torch.float32" in coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        assert len(restored) == 2
        for rec in restored:
            assert rec.payload["tokens"].shape == (3,)
            assert rec.payload["features"].shape == (4,)

    def test_multidimensional_tensors(self) -> None:
        t = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        records = [SampleRecord(meta=_meta(0), payload={"matrix": t})]
        coalesced = prepare_microbatch(records, _policy(0))

        restored = _round_trip_resolved(coalesced)
        torch.testing.assert_close(restored[0].payload["matrix"], t)
        assert restored[0].payload["matrix"].shape == (3, 4)
        assert restored[0].payload["matrix"].is_shared()


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------
class TestCoalesceEdgeCases:
    def test_collection_defers_inline_conversion(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Even small memoryviews are copied only during destination preparation."""
        view = memoryview(bytearray(b"abcdef"))[::2]
        payload = {"view": view, "tensor": torch.arange(3), "array": np.arange(3)}
        records = [SampleRecord(_meta(0), payload)]
        inline_buffer = shm_coalesce._inline_buffer
        converted: list[Any] = []

        def track_conversion(source: Any, slot: Any, shared: bool) -> Any:
            converted.append(source)
            return inline_buffer(source, slot, shared)

        monkeypatch.setattr(shm_coalesce, "_inline_buffer", track_conversion)
        preparation = shm_coalesce._PayloadPreparation(_policy())
        preparation.collect_items(records)
        assert not converted
        assert records[0].payload is payload

        buffers = preparation.prepare_destinations()
        assert any(source is view for source in converted)
        assert records[0].payload is payload
        assert not buffers

        preparation.replace_record_payloads()
        [restored] = _round_trip_resolved(MicrobatchEnvelope(records, buffers))
        assert restored.payload["view"] == b"ace"
        torch.testing.assert_close(restored.payload["tensor"], payload["tensor"])
        np.testing.assert_array_equal(restored.payload["array"], payload["array"])
        assert not restored.payload["tensor"].is_shared()

    def test_allocation_failure_preserves_original_record_payloads(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A later allocation failure leaves even already-prepared records intact."""
        first = {"array": np.arange(8, dtype=np.float32)}
        second = DCSample(torch.arange(9)[:8], "kept")
        records = [SampleRecord(_meta(0), first), SampleRecord(_meta(1), second)]
        items = [records[0], SampleBatch(records=(records[1],))]
        allocate = shm_coalesce._alloc_shm_buffer
        allocations = 0

        def fail_second(*args: Any, **kwargs: Any) -> Any:
            nonlocal allocations
            allocations += 1
            if allocations == 2:
                raise RuntimeError("unexpected allocation failure")
            return allocate(*args, **kwargs)

        monkeypatch.setattr(shm_coalesce, "_alloc_shm_buffer", fail_second)
        with pytest.raises(RuntimeError, match="unexpected allocation failure"):
            prepare_microbatch(items, _policy(0))
        assert allocations == 2
        assert records[0].payload is first
        assert records[1].payload is second
        np.testing.assert_array_equal(first["array"], np.arange(8, dtype=np.float32))
        torch.testing.assert_close(second.image, torch.arange(8))
        assert not second.image.is_shared()

    def test_no_tensors_stay_raw(self) -> None:
        records = [SampleRecord(meta=_meta(0), payload={"text": "hello", "count": 42})]
        assert not prepare_microbatch(records, _policy()).buffers
        assert pickle.loads(_forking_round_trip(records)) == records

    def test_no_tensors_payloads_unchanged(self) -> None:
        """Payloads needing no preparation must not be mutated."""
        payload = {"text": "hello", "count": 42}
        records = [SampleRecord(meta=_meta(0), payload=payload)]
        assert not prepare_microbatch(records, _policy()).buffers
        assert records[0].payload is payload
        assert records[0].payload["text"] == "hello"

    def test_payloads_stay_raw_when_torch_is_unavailable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={
                    "raw": b"x" * 8192,
                    "text": "hello",
                },
            )
        ]
        monkeypatch.setattr("zephon._internal.utils.shm_coalesce._torch", None)
        monkeypatch.setattr("zephon._internal.utils.shm_coalesce._torch_loaded", True)
        assert not prepare_microbatch(records, _policy()).buffers

    def test_empty_tensor(self) -> None:
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={
                    "empty": torch.empty(0, dtype=torch.float32),
                    "ok": torch.tensor([1.0]),
                },
            )
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        restored = _round_trip_resolved(coalesced)
        assert restored[0].payload["empty"].numel() == 0
        torch.testing.assert_close(restored[0].payload["ok"], torch.tensor([1.0]))
        assert restored[0].payload["ok"].is_shared()

    def test_nested_list_payload(self) -> None:
        """Tensors inside list-typed payloads are also coalesced."""
        records = [
            SampleRecord(
                meta=_meta(0),
                payload=[torch.tensor([1, 2, 3]), "text", torch.tensor([4.0, 5.0])],
            )
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        restored = _round_trip_resolved(coalesced)
        torch.testing.assert_close(restored[0].payload[0], torch.tensor([1, 2, 3]))
        assert restored[0].payload[1] == "text"
        torch.testing.assert_close(restored[0].payload[2], torch.tensor([4.0, 5.0]))
        assert restored[0].payload[0].is_shared() and restored[0].payload[2].is_shared()

    def test_noncontiguous_torch_tensor(self) -> None:
        """Non-contiguous tensors (slices, transposes) coalesce correctly."""
        t_slice = torch.arange(10, dtype=torch.float32)[::2]  # stride != 1
        t_transposed = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
        assert not t_slice.is_contiguous()
        assert not t_transposed.is_contiguous()
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={"sliced": t_slice, "transposed": t_transposed},
            )
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        assert coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        torch.testing.assert_close(restored[0].payload["sliced"], t_slice)
        torch.testing.assert_close(restored[0].payload["transposed"], t_transposed)
        assert restored[0].payload["sliced"].shape == t_slice.shape
        assert restored[0].payload["transposed"].shape == t_transposed.shape

    def test_sample_batch_records(self) -> None:
        """SampleBatch items are walked into and coalesced correctly."""
        records = [
            SampleRecord(meta=_meta(0), payload={"t": torch.tensor([1.0])}),
            SampleRecord(meta=_meta(1), payload={"t": torch.tensor([2.0])}),
        ]
        batch = SampleBatch(records=tuple(records))
        coalesced = prepare_microbatch([batch], _policy(0))
        assert coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        assert len(restored) == 1
        assert isinstance(restored[0], SampleBatch)
        assert len(restored[0].records) == 2
        torch.testing.assert_close(
            restored[0].records[0].payload["t"], torch.tensor([1.0])
        )
        torch.testing.assert_close(
            restored[0].records[1].payload["t"], torch.tensor([2.0])
        )


# ---------------------------------------------------------------------------
# SHM allocation
# ---------------------------------------------------------------------------
class TestAllocShmBuffer:
    def test_attaches_shared_storage_on_cpu(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        allocate = torch.UntypedStorage._new_shared
        allocations: list[object] = []

        def capture_storage(size: int, *, device: str) -> object:
            storage = allocate(size, device=device)
            allocations.append(storage)
            return storage

        monkeypatch.setattr(torch.UntypedStorage, "_new_shared", capture_storage)
        with torch.device("meta"):
            buf = shm_coalesce._alloc_shm_buffer(37, torch.int64, "test")
        assert len(allocations) == 1
        assert buf.untyped_storage() is allocations[0]
        assert buf.device.type == "cpu"
        assert buf.dtype == torch.int64
        assert buf.shape == (37,)
        assert buf.is_shared()
        assert buf.untyped_storage().nbytes() == 37 * 8
        buf.fill_(3)
        assert buf.tolist() == [3] * 37

    @pytest.mark.parametrize("message", ["No space left on device (28)", "Success (0)"])
    def test_retries_shm_exhaustion(
        self, monkeypatch: pytest.MonkeyPatch, message: str
    ) -> None:
        allocate = torch.UntypedStorage._new_shared
        attempts = 0
        sleeps: list[float] = []

        def transient_failure(size: int, *, device: str) -> object:
            nonlocal attempts
            attempts += 1
            if attempts <= 2:
                raise RuntimeError(
                    f"unable to allocate shared memory(shm) for file </torch_1_2_3>: {message}"
                )
            return allocate(size, device=device)

        monkeypatch.setattr(torch.UntypedStorage, "_new_shared", transient_failure)
        monkeypatch.setattr(shm, "shm_has_free_space", lambda threshold: True)
        monkeypatch.setattr(shm, "_SHM_RETRY_MAX_JITTER", 0)
        monkeypatch.setattr(shm, "time", SimpleNamespace(sleep=sleeps.append))
        buf = shm_coalesce._alloc_shm_buffer(8, torch.int64, "test")
        assert buf.is_shared()
        assert attempts == 3
        assert sleeps == [shm._SHM_RETRY_BASE_BACKOFF]

    def test_propagates_unrelated_errors(self, monkeypatch: pytest.MonkeyPatch) -> None:
        waits: list[str] = []

        def fail(*args: object, **kwargs: object) -> None:
            raise RuntimeError("unexpected allocation error")

        monkeypatch.setattr(torch.UntypedStorage, "_new_shared", fail)
        monkeypatch.setattr(shm_coalesce, "wait_for_shm_space", waits.append)
        with pytest.raises(RuntimeError, match="unexpected allocation error"):
            shm_coalesce._alloc_shm_buffer(8, torch.int64, "test")
        assert waits == []


# ---------------------------------------------------------------------------
# SHM properties
# ---------------------------------------------------------------------------
class TestCoalesceShmProperties:
    def test_buffers_are_in_shared_memory(self) -> None:
        records = [
            SampleRecord(
                meta=_meta(i),
                payload={"t": torch.randn(10)},
            )
            for i in range(5)
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        assert coalesced.buffers
        for buf in coalesced.buffers.values():
            assert buf.is_shared(), "Coalesced buffer should be in shared memory"

    def test_fewer_shm_segments_than_individual_tensors(self) -> None:
        """Coalescing N same-dtype tensors → 1 SHM buffer (not N)."""
        records = [
            SampleRecord(
                meta=_meta(i),
                payload={
                    "a": torch.randn(8),
                    "b": torch.randn(4),
                },
            )
            for i in range(10)
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        # 10 records × 2 tensors = 20 tensors, but only 1 SHM buffer (all float32)
        assert len(coalesced.buffers) == 1
        buf = coalesced.buffers["torch.float32"]
        assert buf.numel() == 10 * (8 + 4)

    def test_restored_tensors_are_views_not_copies(self) -> None:
        """Restored tensors should be views into the coalesced buffer (zero-copy)."""
        records = [
            SampleRecord(
                meta=_meta(i),
                payload={"t": torch.arange(3, dtype=torch.float32) + i},
            )
            for i in range(3)
        ]
        coalesced = prepare_microbatch(records, _policy(0))

        restored = _round_trip_resolved(coalesced)
        # All restored tensors should share the same storage
        storages = {rec.payload["t"].untyped_storage().data_ptr() for rec in restored}
        assert len(storages) == 1, "All views should share one underlying storage"

    def test_restored_tensors_are_contiguous(self) -> None:
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={"t": torch.arange(12, dtype=torch.float32).reshape(3, 4)},
            )
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        restored = _round_trip_resolved(coalesced)
        assert restored[0].payload["t"].is_contiguous()
        assert restored[0].payload["t"].is_shared()


# ---------------------------------------------------------------------------
# Bytes coalescing
# ---------------------------------------------------------------------------
class TestCoalesceBytes:
    def test_large_bytes_round_trip(self) -> None:
        """bytes payloads above threshold go through SHM and restore correctly."""
        data_a = b"A" * 8192
        data_b = b"B" * 16384
        records = [
            SampleRecord(meta=_meta(0), payload={"raw": data_a, "label": "hello"}),
            SampleRecord(meta=_meta(1), payload={"raw": data_b, "label": "world"}),
        ]
        coalesced = prepare_microbatch(records, _policy())
        assert "_bytes_uint8" in coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        assert bytes(restored[0].payload["raw"]) == data_a
        assert restored[0].payload["label"] == "hello"
        assert bytes(restored[1].payload["raw"]) == data_b

    def test_restored_bytes_are_shm_backed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Bytes and bytearrays restore as SHM wrappers, with zero-copy views on 3.12+."""
        data = b"M" * 8192
        records = [
            SampleRecord(meta=_meta(0), payload={"raw": data}),
            SampleRecord(meta=_meta(1), payload={"raw": bytearray(data)}),
        ]
        coalesced = prepare_microbatch(records, _policy())

        if sys.version_info >= (3, 12):

            def unexpected_narrow(*args, **kwargs):
                raise AssertionError("restoring shared bytes needs no Tensor view")

            monkeypatch.setattr(torch.Tensor, "narrow", unexpected_narrow)
        restored = _round_trip_resolved(coalesced)
        for i, record in enumerate(restored):
            raw = record.payload["raw"]
            assert isinstance(raw, _ShmBytes)
            assert not memoryview(raw).readonly
            assert bytes(raw) == data
            assert len(raw) == len(data)
            if sys.version_info >= (3, 12):
                assert not isinstance(raw, bytes)
                assert raw._buffer.is_shared()
                assert raw._np_view.__array_interface__["data"][
                    0
                ] == raw._buffer.data_ptr() + i * len(data)

    def test_small_bytes_stay_inline(self) -> None:
        """bytes below the threshold are left in the pickle stream."""
        small = b"tiny"
        records = [SampleRecord(meta=_meta(0), payload={"data": small})]
        coalesced = prepare_microbatch(records, _policy())
        # No tensors, no large bytes → nothing to coalesce
        assert not coalesced.buffers

    def test_fresh_bytes_are_writable_and_inline_preserves_source(self) -> None:
        source = {
            "bytes": b"abcdef",
            "readonly": memoryview(b"abcdef"),
            "mutable": bytearray(b"abcdef"),
            "view": memoryview(bytearray(b"a.b.c.d.e.f."))[::2],
        }
        for policy in (_policy(0), _policy(1 << 20)):
            [result] = _transport(source, policy=policy)
            readonly_names = ("bytes", "readonly") if policy.min_item_bytes else ()
            for name in readonly_names:
                raw = result[name]
                assert bytes(raw) == b"abcdef"
                assert memoryview(raw).readonly
                with pytest.raises(TypeError):
                    raw[0] = 42
                with pytest.raises(TypeError):
                    memoryview(raw)[0] = 42
            for name in source.keys() - set(readonly_names):
                raw = result[name]
                assert not memoryview(raw).readonly
                raw[0] = ord("A")
                raw[1:3] = b"BC"
                raw[5:2:-1] = b"FED"
                assert bytes(raw) == b"ABCDEF"
            if not readonly_names:
                assert all(bytes(value) == b"abcdef" for value in source.values())
            # Resolved values also pass directly through the process pickler.
            for protocol in (4, 5):
                forwarded = pickle.loads(ForkingPickler.dumps(result, protocol))
                [forwarded] = _transport(forwarded, policy=policy)
                for name in result:
                    assert bytes(forwarded[name]) == bytes(result[name])
                    assert (
                        memoryview(forwarded[name]).readonly
                        == memoryview(result[name]).readonly
                    )

    def test_byte_slices_accept_iterables_without_partial_writes(self) -> None:
        [shared] = _transport(b"abcdef")
        for raw in (shared, _ShmBytesLegacy(b"abcdef")):
            for replacement in ([1, 2], (1, 2), iter([1, 2])):
                raw[:2] = replacement
                assert bytes(raw) == b"\x01\x02cdef"
            raw[5:1:-2] = [3, 4]
            assert bytes(raw) == b"\x01\x02c\x04e\x03"
            before = bytes(raw)
            for replacement in ([1, 256], [1, 1.5], [1], 2, "ab"):
                with pytest.raises((TypeError, ValueError)):
                    raw[:2] = replacement
                assert bytes(raw) == before

    def test_writable_byte_wrappers_validate_writes_without_resizing(self) -> None:
        [shared] = _transport(bytearray(b"abcdef"))
        for raw in (shared, _ShmBytesLegacy(b"abcdef")):
            raw[-1] = ord("Z")
            raw[::2] = b"ABC"
            assert bytes(raw) == b"AbBdCZ"
            for value in (-1, 256):
                with pytest.raises(ValueError):
                    raw[0] = value
            with pytest.raises(IndexError):
                raw[6] = 1
            with pytest.raises(ValueError):
                raw[1:2] = b"longer"
            assert bytes(raw) == b"AbBdCZ"
            with pytest.raises((AttributeError, BufferError)):
                raw.append(1)
            with pytest.raises((AttributeError, TypeError, BufferError)):
                del raw[0]
        legacy = _ShmBytesLegacy(b"abcdef")
        for operation in (
            lambda: legacy.clear(),
            lambda: legacy.extend(b"x"),
            lambda: legacy.insert(0, 1),
            lambda: legacy.pop(),
            lambda: legacy.remove(97),
            lambda: legacy.__iadd__(b"x"),
            lambda: legacy.__imul__(2),
        ):
            with pytest.raises(BufferError):
                operation()
        assert bytes(legacy) == b"abcdef"

    def test_mixed_tensors_and_bytes(self) -> None:
        """Tensors and large bytes coalesce into separate SHM buffers."""
        records = [
            SampleRecord(
                meta=_meta(i),
                payload={
                    "image": b"\xff" * 10000,
                    "tokens": torch.arange(5, dtype=torch.long),
                },
            )
            for i in range(3)
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        # 1 buffer for int64 tensors + 1 buffer for bytes
        assert "torch.int64" in coalesced.buffers
        assert "_bytes_uint8" in coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        for rec in restored:
            assert bytes(rec.payload["image"]) == b"\xff" * 10000
            torch.testing.assert_close(
                rec.payload["tokens"], torch.arange(5, dtype=torch.long)
            )

    def test_memoryview_payload_coalesced(self) -> None:
        """Typed views retain every byte without staging through bytes()."""
        data = bytearray(range(256)) * 32
        view = memoryview(data).cast("I", shape=(32, 64))
        records = [SampleRecord(meta=_meta(0), payload={"mv": view})]
        coalesced = prepare_microbatch(records, _policy())
        restored = _round_trip_resolved(coalesced)
        assert bytes(restored[0].payload["mv"]) == data
        assert isinstance(restored[0].payload["mv"], _ShmBytes)

    def test_empty_multidim_memoryview_stays_inline(self) -> None:
        empty = memoryview(np.zeros((0, 4), dtype=np.int32))
        record = SampleRecord(meta=_meta(0), payload=empty)
        prepared = prepare_microbatch([record], _policy(0))
        assert not prepared.buffers
        assert _round_trip_resolved(prepared)[0].payload == b""

    def test_strided_memoryviews_preserve_bytes_and_offsets(self) -> None:
        array = np.arange(12, dtype=np.int32)
        view = memoryview(array)[::-2]
        # Field assignment would discard these deliberately nonzero padding bytes.
        padded = np.zeros(
            4, dtype=np.dtype({"names": ["x"], "formats": ["i1"], "itemsize": 8})
        )
        padded.view(np.uint8)[:] = np.arange(padded.nbytes, dtype=np.uint8)
        structured = memoryview(padded)[::2]
        payload = {"a": b"abc", "b": view, "c": structured, "d": b"tail"}
        coalesced = prepare_microbatch(
            [SampleRecord(meta=_meta(0), payload=payload)], _policy(0)
        )
        assert coalesced.buffers
        [record] = _round_trip_resolved(coalesced)
        assert bytes(record.payload["a"]) == b"abc"
        assert bytes(record.payload["b"]) == view.tobytes()
        assert len(record.payload["b"]) == view.nbytes
        assert bytes(record.payload["c"]) == structured.tobytes()
        assert bytes(record.payload["d"]) == b"tail"

    def test_shm_bytes_survives_repickling_zero_copy(self) -> None:
        """Full round-trip: worker→pump→worker2, bytes stay in SHM throughout.

        Simulates the real pipeline path:
          1. Worker coalesces bytes into SHM, puts MicrobatchEnvelope on queue
          2. Pump thread unpickles (hop 1) → gets list[StreamItem] with ShmLazyPayload
          3. Pump thread re-pickles records to next worker (hop 2) — ShmLazyPayload
             forwards SHM refs without resolving
          4. Worker 2 unpickles → gets ShmLazyPayload → resolves → _ShmBytes backed by SHM
        """
        data = b"Z" * 8192
        records = [SampleRecord(meta=_meta(0), payload={"raw": data})]
        coalesced = prepare_microbatch(records, _policy())

        # Hop 1: worker → pump thread (MicrobatchEnvelope → ShmLazyPayload)
        restored = _round_trip(coalesced)
        assert isinstance(restored[0].payload, ShmLazyPayload)

        # Hop 2: pump thread → worker 2 (ShmLazyPayload re-pickled via FD passing)
        blob2 = _forking_round_trip(restored)
        restored2 = pickle.loads(blob2)
        # Still lazy after hop 2
        assert isinstance(restored2[0].payload, ShmLazyPayload)

        # Worker 2 resolves
        resolve_lazy_payloads(restored2)
        raw2 = restored2[0].payload["raw"]
        assert isinstance(raw2, _ShmBytes)
        assert bytes(raw2) == data

    def test_shm_bytes_decode(self) -> None:
        """_ShmBytes.decode() works for text ops."""
        text = "hello world"
        data = text.encode("utf-8")
        # Pad to exceed threshold
        padded = data + b"\x00" * (DEFAULT_SHM_MIN_ITEM_BYTES - len(data) + 1)
        records = [SampleRecord(meta=_meta(0), payload={"text": padded})]
        coalesced = prepare_microbatch(records, _policy())
        assert coalesced.buffers
        restored = _round_trip_resolved(coalesced)
        result = restored[0].payload["text"].decode("utf-8")
        assert result.startswith("hello world")

    def test_legacy_shm_bytes_supports_torch_frombuffer(self) -> None:
        """Python < 3.12 fallback should still satisfy torch.frombuffer()."""
        tensor_view = torch.arange(16, dtype=torch.uint8)
        raw = _ShmBytesLegacy(tensor_view)

        assert isinstance(raw, bytearray)
        t = torch.frombuffer(raw, dtype=torch.uint8)
        assert t.shape == (16,)
        assert bytes(t.numpy()) == bytes(tensor_view.numpy())

    def test_restored_bytes_work_with_decode_text_op(self) -> None:
        """DecodeText accepts coalesced bytes payloads without special casing."""
        op = DecodeText(fields=("text",), max_batch=3)
        payload = {"text": ("hello world|".encode("utf-8")) * 512}
        records = [SampleRecord(meta=_meta(0), payload=payload)]
        coalesced = prepare_microbatch(records, _policy(0))
        assert coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        decoded = op.process_many(restored)
        assert decoded[0].payload["text"].startswith("hello world|")

    def test_restored_bytes_flow_through_counting_accumulator(self) -> None:
        """Round-tripped coalesced items keep count-based batching semantics.

        Accumulator routes by meta only (lazy payloads stay unresolved),
        then we resolve after accumulator output to verify data.
        """
        acc = CountingAccumulator[SampleRecord](max_batch=3, max_latency_ms=None)
        records = [
            SampleRecord(
                meta=_meta(i),
                payload={"text": (f"value-{i}|".encode("utf-8")) * 1024, "value": i},
            )
            for i in range(7)
        ]
        coalesced = prepare_microbatch(records, _policy())

        restored = _round_trip(coalesced)
        # Accumulator routes without resolving — only reads .meta
        ready = acc.push_many(restored)
        ready.extend(acc.flush())

        assert [len(batch) for batch, _ in ready] == [3, 3, 1]
        # Now resolve for data verification
        flattened = [rec for batch, _ in ready for rec in batch]
        resolve_lazy_payloads(flattened)
        assert [int(rec.payload["value"]) for rec in flattened] == list(range(7))
        assert all(isinstance(rec.payload["text"], _ShmBytes) for rec in flattened)

    @pytest.mark.skipif(
        sys.version_info < (3, 12), reason="__buffer__ requires Python 3.12+"
    )
    def test_shm_bytes_buffer_protocol(self) -> None:
        """On 3.12+, torch.frombuffer works zero-copy on _ShmBytes."""
        data = b"\x01\x02\x03\x04" * 2048  # 8 KiB
        records = [SampleRecord(meta=_meta(0), payload={"raw": data})]
        coalesced = prepare_microbatch(records, _policy())
        restored = _round_trip_resolved(coalesced)
        raw = restored[0].payload["raw"]
        readonly = memoryview(raw).toreadonly()
        array = np.frombuffer(raw, dtype=np.uint8)
        array.flags.writeable = False
        [forwarded] = _transport(raw)
        assert not memoryview(forwarded).readonly
        t = torch.frombuffer(forwarded, dtype=torch.uint8)
        assert t.shape == (len(data),)
        assert bytes(t.numpy()) == data
        # Verify zero-copy: the tensor from frombuffer should share the same
        # underlying storage as the SHM-backed _ShmBytes (no data copy).
        assert t.data_ptr() == raw._np_view.__array_interface__["data"][0]
        raw[0] = 42
        raw[1:3] = b"xy"
        assert t[:3].tolist() == [42, ord("x"), ord("y")]
        assert readonly.readonly
        assert not array.flags.writeable
        [copied] = _transport(readonly)
        copied[0] = 99
        assert raw[0] == 42
        assert torch.frombuffer(copied, dtype=torch.uint8)[0] == 99


# Import threshold for the decode test
from zephon._internal.utils.shm_coalesce import DEFAULT_SHM_MIN_ITEM_BYTES

np = pytest.importorskip("numpy")


# ---------------------------------------------------------------------------
# Numpy ndarray coalescing
# ---------------------------------------------------------------------------
class TestCoalesceNdarray:
    def test_shared_numpy_reduction_preserves_views_and_reuses_storage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        coalesced = prepare_microbatch(
            [SampleRecord(_meta(0), np.arange(24))], _policy(0)
        )
        base = _round_trip_resolved(coalesced)[0].payload
        source = shm_coalesce._array_owner(base)
        array = base.reshape(4, 6)[::-1, ::2]
        array.flags.writeable = False
        tiny = base.view(np.uint8)[3:6]
        structured = base.view(np.dtype([("first", "<i4"), ("second", "<i4")]))
        payload = {
            "array": array,
            "tiny": tiny,
            "structured": structured,
            "slice": base[3:9],
        }
        records = [SampleRecord(meta=_meta(0), payload=payload)]
        prepared = prepare_microbatch(records, _policy(0))
        assert all(
            buf.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
            for buf in prepared.buffers.values()
        )
        records = [SampleRecord(meta=_meta(0), payload=payload)]

        storage_reductions = 0
        reduce_storage = ForkingPickler._extra_reducers[torch.UntypedStorage]

        def count_storage(storage: object) -> object:
            nonlocal storage_reductions
            storage_reductions += 1
            return reduce_storage(storage)

        monkeypatch.setitem(
            ForkingPickler._extra_reducers, torch.UntypedStorage, count_storage
        )
        [restored] = pickle.loads(_forking_round_trip(records))
        assert storage_reductions == 1
        result = restored.payload
        for name, expected in payload.items():
            actual = result[name]
            assert type(actual) is np.ndarray
            assert actual.dtype == expected.dtype
            assert actual.strides == expected.strides
            assert actual.flags.writeable == expected.flags.writeable
            np.testing.assert_array_equal(actual, expected)
            owner = shm_coalesce._array_owner(actual)
            assert (
                owner.untyped_storage().data_ptr()
                == source.untyped_storage().data_ptr()
            )
        # A small view retains the same storage, as a shared Torch slice does.
        assert (
            shm_coalesce._array_owner(result["tiny"]).untyped_storage().nbytes()
            == source.numel() * source.element_size()
        )
        # Restored views retain ownership through another serialization hop.
        result = pickle.loads(_forking_round_trip(result))
        assert shm_coalesce._shared_numpy_storage(result["array"]) is not None
        expected = array.copy()
        del source, base, array, tiny, structured, records, payload, restored, owner
        del coalesced
        gc.collect()
        np.testing.assert_array_equal(result["array"], expected)

    def test_numpy_reducer_private_fallback(self) -> None:
        private = torch.arange(8).numpy()[::2]
        values = {
            "private": private,
            "same": private,
            "empty": np.empty((0, 3)),
            "object": np.array([{}]),
        }
        wire = _forking_round_trip(values)
        assert b"zephon" not in wire
        restored = pickle.loads(wire)
        assert restored["private"] is restored["same"]
        private[:] = 99
        np.testing.assert_array_equal(restored["private"], [0, 2, 4, 6])
        assert restored["empty"].shape == (0, 3)
        assert restored["object"].tolist() == [{}]
        cycle = np.empty(1, dtype=object)
        cycle[0] = cycle
        restored_cycle = pickle.loads(_forking_round_trip(cycle))
        assert restored_cycle[0] is restored_cycle

    def test_numpy_reducer_preserves_protocol5_buffers(self) -> None:
        buffers: list[pickle.PickleBuffer] = []
        stream = BytesIO()
        pickler = pickle.Pickler(stream, protocol=5, buffer_callback=buffers.append)
        pickler.dispatch_table = ForkingPickler._extra_reducers.copy()
        pickler.dump(np.arange(8))
        assert len(buffers) == 1
        assert b"zephon" not in stream.getvalue()
        np.testing.assert_array_equal(
            pickle.loads(stream.getvalue(), buffers=buffers), np.arange(8)
        )

    def test_numpy_pickle_preserves_unrelated_shared_array_copy_semantics(self) -> None:
        shared = torch.arange(8).share_memory_().numpy()
        assert shm_coalesce._shared_numpy_storage(shared) is None
        for wire in (pickle.dumps(shared), _forking_round_trip(shared)):
            assert b"zephon" not in wire
            restored = pickle.loads(wire)
            np.testing.assert_array_equal(restored, shared)
            assert not np.shares_memory(restored, shared)

    def test_numpy_reducer_rejects_out_of_bounds_views(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        coalesced = prepare_microbatch(
            [SampleRecord(_meta(0), np.arange(8))], _policy(0)
        )
        shared = _round_trip_resolved(coalesced)[0].payload
        assert shm_coalesce._shared_numpy_storage(shared) is not None
        # Simulate a claimed span outside the owner without accessing invalid memory.
        start = shared.__array_interface__["data"][0]
        monkeypatch.setattr(
            shm_coalesce, "_byte_bounds", lambda _: (start - 1, start + 64)
        )
        assert shm_coalesce._shared_numpy_storage(shared) is None
        copied = pickle.loads(_forking_round_trip(shared))
        np.testing.assert_array_equal(copied, shared)
        assert not np.shares_memory(copied, shared)

    def test_unsupported_numpy_dtypes_stay_inline(self) -> None:
        values = {
            "text": np.array(["ab", "cd"]),
            "structured": np.array([(1, 2.5)], dtype=[("id", "i4"), ("score", "f8")]),
            "non_native": np.array(
                [1, 2], dtype=">i4" if sys.byteorder == "little" else "<i4"
            ),
        }
        payload = dict(values, tensor=torch.ones(1))
        coalesced = prepare_microbatch(
            [SampleRecord(meta=_meta(0), payload=payload)], _policy(0)
        )
        [restored] = _round_trip_resolved(coalesced)
        for name, expected in values.items():
            actual = restored.payload[name]
            inline = pickle.loads(_forking_round_trip(expected))
            assert actual.dtype == inline.dtype
            assert shm_coalesce._shared_numpy_storage(actual) is None
            np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize(
        "array",
        [
            np.arange(2048, dtype=np.uint32),
            np.arange(12, dtype=np.float64).reshape(3, 4)[:, ::-1],
            np.asfortranarray(np.arange(12, dtype=np.int16).reshape(3, 4)),
            np.array(7, dtype=np.int64),
            np.empty((0, 3), dtype=np.float32),
        ],
    )
    def test_root_array_stays_lazy_across_forwarding(self, array: np.ndarray) -> None:
        original = array.copy()
        meta = _meta(0).child(3)
        meta.tags["source"] = "text"
        records = [
            SampleRecord(meta=meta, payload=array),
            # Ensure an empty array can share a message with a nonempty buffer.
            SampleRecord(meta=_meta(1), payload=np.arange(4, dtype=np.float32)),
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        assert coalesced.buffers
        first_hop = _round_trip(coalesced)
        assert isinstance(first_hop[0].payload, _ShmLeafPayload) == bool(array.size)
        second_hop = pickle.loads(_forking_round_trip(first_hop))
        assert isinstance(second_hop[0], SampleRecord)
        assert isinstance(second_hop[0].payload, _ShmLeafPayload) == bool(array.size)
        assert second_hop[0].meta == meta
        resolve_lazy_payloads(second_hop)
        result = second_hop[0].payload
        assert isinstance(result, np.ndarray)
        assert result.dtype == original.dtype
        assert result.shape == original.shape
        np.testing.assert_array_equal(result, original)
        del records, coalesced, first_hop, second_hop
        gc.collect()
        np.testing.assert_array_equal(result, original)

    def test_batched_root_arrays_preserve_records_and_metadata(self) -> None:
        arrays = [np.arange(8, dtype=np.uint32) + i for i in range(2)]
        metas = [_meta(i).child(i + 1) for i in range(2)]
        records = tuple(
            SampleRecord(meta=meta, payload=array) for meta, array in zip(metas, arrays)
        )
        coalesced = prepare_microbatch([SampleBatch(records=records)], _policy(0))
        assert coalesced.buffers
        forwarded = pickle.loads(_forking_round_trip(_round_trip(coalesced)))
        assert isinstance(forwarded[0], SampleBatch)
        assert all(isinstance(r.payload, LazyPayload) for r in forwarded[0].records)
        resolve_lazy_payloads(forwarded)
        for record, meta, array in zip(forwarded[0].records, metas, arrays):
            assert isinstance(record, SampleRecord)
            assert record.meta == meta
            np.testing.assert_array_equal(record.payload, array)

    def test_root_arrays_and_nested_payloads_share_one_message(self) -> None:
        root = np.arange(2048, dtype=np.uint32)
        nested = np.arange(6, dtype=np.float64).reshape(2, 3)
        records = [
            SampleRecord(meta=_meta(0), payload=root),
            SampleRecord(meta=_meta(1), payload={"array": nested, "label": "nested"}),
        ]
        coalesced = prepare_microbatch(records, _policy())
        assert coalesced.buffers
        restored = _round_trip_resolved(coalesced)
        np.testing.assert_array_equal(restored[0].payload, root)
        np.testing.assert_array_equal(restored[1].payload["array"], nested)
        assert restored[1].payload["label"] == "nested"

    def test_root_arrays_are_views_into_the_coalesced_buffer(self) -> None:
        records = [
            SampleRecord(meta=_meta(i), payload=np.arange(8, dtype=np.float32) + i)
            for i in range(2)
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        restored = _round_trip_resolved(coalesced)
        buffer = next(iter(coalesced.buffers.values()))
        buffer[0] = 123
        assert restored[0].payload[0] == 123
        assert restored[1].payload.ctypes.data - restored[0].payload.ctypes.data == 32

    def test_single_dtype_round_trip(self) -> None:
        """numpy arrays coalesce and restore with correct values and dtype."""
        records = [
            SampleRecord(
                meta=_meta(i),
                payload={"features": np.arange(5, dtype=np.float64) + i},
            )
            for i in range(3)
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        assert len(coalesced.buffers) == 1

        restored = _round_trip_resolved(coalesced)
        assert len(restored) == 3
        for i, rec in enumerate(restored):
            expected = np.arange(5, dtype=np.float64) + i
            np.testing.assert_array_equal(rec.payload["features"], expected)
            assert rec.payload["features"].dtype == np.float64

    def test_mixed_dtypes(self) -> None:
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={
                    "ints": np.array([1, 2, 3], dtype=np.int32),
                    "floats": np.array([1.0, 2.0], dtype=np.float32),
                },
            )
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        assert len(coalesced.buffers) == 2

        restored = _round_trip_resolved(coalesced)
        np.testing.assert_array_equal(
            restored[0].payload["ints"], np.array([1, 2, 3], dtype=np.int32)
        )
        np.testing.assert_array_equal(
            restored[0].payload["floats"], np.array([1.0, 2.0], dtype=np.float32)
        )

    def test_multidimensional(self) -> None:
        arr = np.arange(12, dtype=np.float32).reshape(3, 4)
        records = [SampleRecord(meta=_meta(0), payload={"matrix": arr})]
        coalesced = prepare_microbatch(records, _policy(0))
        assert coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        np.testing.assert_array_equal(restored[0].payload["matrix"], arr)
        assert restored[0].payload["matrix"].shape == (3, 4)

    def test_restored_arrays_are_views_not_copies(self) -> None:
        """Restored numpy arrays should be views into the same SHM storage."""
        records = [
            SampleRecord(
                meta=_meta(i),
                payload={"arr": np.arange(4, dtype=np.float32) + i},
            )
            for i in range(3)
        ]
        coalesced = prepare_microbatch(records, _policy(0))

        restored = _round_trip_resolved(coalesced)
        # All restored arrays share one underlying torch storage
        ptrs = {rec.payload["arr"].ctypes.data for rec in restored}
        # They should be at different offsets but in the same allocation;
        # at minimum, verify they're contiguous (ptr differences = 4 floats)
        sorted_ptrs = sorted(ptrs)
        for a, b in zip(sorted_ptrs, sorted_ptrs[1:]):
            assert b - a == 4 * 4  # 4 float32s = 16 bytes

    def test_mixed_torch_and_numpy(self) -> None:
        """Torch tensors and numpy arrays coalesce into separate buffers."""
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={
                    "torch_t": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32)[:2],
                    "np_arr": np.array([3.0, 4.0], dtype=np.float32),
                    "text": "hello",
                },
            )
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        # Separate buffers: torch.float32 vs np:float32
        assert len(coalesced.buffers) == 2

        restored = _round_trip_resolved(coalesced)
        torch.testing.assert_close(
            restored[0].payload["torch_t"],
            torch.tensor([1.0, 2.0], dtype=torch.float32),
        )
        np.testing.assert_array_equal(
            restored[0].payload["np_arr"],
            np.array([3.0, 4.0], dtype=np.float32),
        )
        assert isinstance(restored[0].payload["torch_t"], torch.Tensor)
        assert isinstance(restored[0].payload["np_arr"], np.ndarray)
        assert restored[0].payload["text"] == "hello"

    def test_object_dtype_passthrough(self) -> None:
        """Object-dtype arrays cannot be memcpy'd and must pass through unchanged."""
        obj_arr = np.array(["hello", {"nested": True}], dtype=object)
        normal_arr = np.array([1.0, 2.0], dtype=np.float32)
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={"objects": obj_arr, "normal": normal_arr},
            )
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        # Only the float32 array should be coalesced, not the object array.
        assert len(coalesced.buffers) == 1

        restored = _round_trip_resolved(coalesced)
        np.testing.assert_array_equal(restored[0].payload["objects"], obj_arr)
        assert restored[0].payload["objects"].dtype == object
        np.testing.assert_array_equal(
            restored[0].payload["normal"], np.array([1.0, 2.0], dtype=np.float32)
        )

    def test_noncontiguous_numpy(self) -> None:
        """Strided arrays write directly to SHM without a contiguous temporary."""
        arr_slice = np.arange(10, dtype=np.float32)[::-2]
        arr_slice.flags.writeable = False
        arr_fortran = np.asfortranarray(np.arange(12, dtype=np.float64).reshape(3, 4))
        assert not arr_slice.flags["C_CONTIGUOUS"]
        assert not arr_fortran.flags["C_CONTIGUOUS"]
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={"sliced": arr_slice, "fortran": arr_fortran},
            )
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        assert coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        for name, expected in (("sliced", arr_slice), ("fortran", arr_fortran)):
            actual = restored[0].payload[name]
            np.testing.assert_array_equal(actual, expected)
            assert actual.dtype == expected.dtype
            assert actual.flags.c_contiguous
        assert restored[0].payload["fortran"].shape == (3, 4)

    def test_empty_array(self) -> None:
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={
                    "empty": np.empty(0, dtype=np.float32),
                    "ok": np.array([1.0]),
                },
            )
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        assert coalesced.buffers
        restored = _round_trip_resolved(coalesced)
        assert restored[0].payload["empty"].size == 0
        np.testing.assert_array_equal(restored[0].payload["ok"], np.array([1.0]))


# ---------------------------------------------------------------------------
# Lazy payload behavior
# ---------------------------------------------------------------------------
class TestRootLeafPayload:
    @pytest.mark.parametrize(
        "tensor",
        [
            torch.arange(8, dtype=torch.int64),
            torch.arange(12, dtype=torch.float64).reshape(3, 4).t(),
            torch.tensor(7, dtype=torch.int16),
            torch.empty((0, 3), dtype=torch.int64),
        ],
    )
    def test_tensor_forwarding_preserves_metadata_and_storage(
        self, tensor: torch.Tensor
    ) -> None:
        meta = _meta(0).child(2)
        meta.tags["source"] = "tensor"
        records = [
            SampleRecord(meta=meta, payload=tensor),
            # A second value exercises coalescing, including an empty root.
            SampleRecord(meta=_meta(1), payload=torch.ones(1, dtype=tensor.dtype)),
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        first_hop = _round_trip(coalesced)
        assert isinstance(first_hop[0].payload, _ShmLeafPayload)
        forwarded = pickle.loads(_forking_round_trip(first_hop))
        assert isinstance(forwarded[0].payload, _ShmLeafPayload)
        assert forwarded[0].meta == meta
        resolve_lazy_payloads(forwarded)
        result = forwarded[0].payload
        torch.testing.assert_close(result, tensor)
        if tensor.numel():
            buffer = coalesced.buffers[str(tensor.dtype)]
            assert result.is_shared()
            assert result.untyped_storage().data_ptr() == buffer.data_ptr()
            buffer[0] = 123
            assert result.reshape(-1)[0] == 123
        expected = result.clone()
        del records, coalesced, first_hop, forwarded
        gc.collect()
        torch.testing.assert_close(result, expected)

    @pytest.mark.parametrize("kind", ["numpy", "torch"])
    @pytest.mark.parametrize("container", ["dict", "list"])
    def test_one_leaf_container_retains_its_structure(
        self, kind: str, container: str
    ) -> None:
        leaf = np.arange(4) if kind == "numpy" else torch.arange(4)
        payload = {"tokens": leaf} if container == "dict" else [leaf]
        coalesced = prepare_microbatch(
            [SampleRecord(meta=_meta(0), payload=payload)],
            _policy(0),
        )
        forwarded = _round_trip(coalesced)
        resolve_lazy_payloads(forwarded)
        result = forwarded[0].payload
        assert type(result) is type(payload)
        restored_leaf = result["tokens"] if container == "dict" else result[0]
        if kind == "numpy":
            np.testing.assert_array_equal(restored_leaf, leaf)
            assert shm_coalesce._shared_numpy_storage(restored_leaf) is not None
        else:
            torch.testing.assert_close(restored_leaf, leaf)
            assert restored_leaf.is_shared()

    @pytest.mark.parametrize("payload", [b"x" * 8192, [1, 2, 3], [1.5, 2.5]])
    def test_other_extracted_roots_forward_lazily(self, payload: object) -> None:
        coalesced = prepare_microbatch(
            [SampleRecord(meta=_meta(0), payload=payload)], _policy(0)
        )
        assert coalesced.buffers
        forwarded = pickle.loads(_forking_round_trip(_round_trip(coalesced)))
        assert isinstance(forwarded[0].payload, _ShmLeafPayload)
        resolve_lazy_payloads(forwarded)
        assert forwarded[0].payload == payload

    def test_inline_roots_can_share_a_message_with_extracted_leaves(self) -> None:
        shared = torch.arange(4).share_memory_()
        objects = np.array(["hello", {"nested": True}], dtype=object)
        payloads = [None, "text", b"tiny", [], (1, "two"), shared, objects]
        records = [
            SampleRecord(meta=_meta(i), payload=p) for i, p in enumerate(payloads)
        ]
        records.append(SampleRecord(meta=_meta(7), payload=np.arange(4)))
        coalesced = prepare_microbatch(records, _policy(0))
        forwarded = pickle.loads(_forking_round_trip(_round_trip(coalesced)))
        resolve_lazy_payloads(forwarded)
        assert [r.payload for r in forwarded[:5]] == payloads[:5]
        torch.testing.assert_close(forwarded[5].payload, shared)
        assert forwarded[5].payload.untyped_storage().data_ptr() == shared.data_ptr()
        np.testing.assert_array_equal(forwarded[6].payload, objects)


class TestShmLazyPayload:
    @pytest.mark.parametrize("policy", [_policy(0), _policy(1 << 30)])
    def test_payload_nbytes_matches_resolved_content_bytes(
        self, policy: PayloadMemoryPolicy
    ) -> None:
        """Lazy sizing agrees with sizing the materialized payload."""
        from zephon._internal.observability.size_estimator import content_bytes

        payloads: list[Any] = [
            {
                "t": torch.arange(64, dtype=torch.float32),
                "a": np.arange(10, dtype=np.int16).reshape(2, 5),
                "ids": list(range(300)),
                "blob": b"x" * 5000,
                "text": "héllo",
                "n": 3,
                "none": None,
            },
            torch.ones(3, 3),
            b"y" * 7000,
            np.zeros(0, dtype=np.float64),
        ]
        restored = _round_trip(_prepare(*payloads, policy=policy))
        assert isinstance(restored[0].payload, LazyPayload)
        sizes = [content_bytes(r) for r in restored]
        resolve_lazy_payloads(restored)
        assert sizes == [content_bytes(r.payload) for r in restored]
        assert sizes[0] == 64 * 4 + 10 * 2 + 300 * 8 + 5000 + 6 + 8

    def test_payload_nbytes_skips_init_false_dataclass_fields(self) -> None:
        """init=False fields are not transported, so neither path counts them."""
        from zephon._internal.observability.size_estimator import content_bytes

        payloads = [
            {"item": DCWithPostInit(torch.ones(4, dtype=torch.float32) + i, "ab")}
            for i in range(2)
        ]
        expected = 4 * 4 + 2  # values + tag; description is init=False
        assert content_bytes(payloads[0]) == expected
        restored = _round_trip(_prepare(*payloads))
        assert all(isinstance(r.payload, LazyPayload) for r in restored)
        assert [r.payload.payload_nbytes() for r in restored] == [expected] * 2

    def test_unpickle_produces_lazy_payload(self) -> None:
        """Unpickled records have ShmLazyPayload on .payload, meta is accessible."""
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={"t": torch.tensor([1.0, 2.0])},
            )
        ]
        coalesced = prepare_microbatch(records, _policy())
        assert not coalesced.buffers

        restored = _round_trip(coalesced)
        assert len(restored) == 1
        assert isinstance(restored[0].payload, ShmLazyPayload)
        # Meta is accessible without resolution
        assert restored[0].meta.chunk_offset == 0
        assert restored[0].meta.sample_id == (0, 0, 0)

    def test_resolve_produces_correct_data(self) -> None:
        """ShmLazyPayload.resolve_payload() returns the original payload structure."""
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={"t": torch.tensor([1.0, 2.0]), "label": "hello"},
            )
        ]
        coalesced = prepare_microbatch(records, _policy())
        assert not coalesced.buffers

        restored = _round_trip(coalesced)
        payload = restored[0].payload
        assert isinstance(payload, ShmLazyPayload)
        resolved = payload.resolve_payload()
        assert isinstance(resolved, dict)
        torch.testing.assert_close(resolved["t"], torch.tensor([1.0, 2.0]))
        assert resolved["label"] == "hello"

    def test_lazy_payload_survives_repickling(self) -> None:
        """ShmLazyPayload pickles without resolving and round-trips correctly."""
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={"t": torch.arange(5, dtype=torch.float32)},
            )
        ]
        coalesced = prepare_microbatch(records, _policy())
        assert not coalesced.buffers

        # Hop 1: MicrobatchEnvelope → list with ShmLazyPayload
        restored1 = _round_trip(coalesced)
        assert isinstance(restored1[0].payload, ShmLazyPayload)

        # Hop 2: re-pickle the lazy records (simulating pump → worker)
        blob2 = _forking_round_trip(restored1)
        restored2 = pickle.loads(blob2)
        assert isinstance(restored2[0].payload, ShmLazyPayload)

        # Worker resolves
        resolve_lazy_payloads(restored2)
        torch.testing.assert_close(
            restored2[0].payload["t"], torch.arange(5, dtype=torch.float32)
        )

    def test_counting_accumulator_routes_lazy_records(self) -> None:
        """CountingAccumulator routes lazy records by meta without resolving."""
        acc = CountingAccumulator[SampleRecord](max_batch=2, max_latency_ms=None)
        records = [
            SampleRecord(
                meta=_meta(i),
                payload={"t": torch.tensor([float(i)])},
            )
            for i in range(3)
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        assert coalesced.buffers

        restored = _round_trip(coalesced)
        # All records have lazy payloads
        assert all(isinstance(r.payload, ShmLazyPayload) for r in restored)

        # Accumulator routes without resolving
        ready = acc.push_many(restored)
        ready.extend(acc.flush())
        assert [len(batch) for batch, _ in ready] == [2, 1]

        # Verify payloads still lazy in batches
        for batch, _ in ready:
            assert all(isinstance(r.payload, ShmLazyPayload) for r in batch)

        # Resolve and verify data
        all_recs = [r for batch, _ in ready for r in batch]
        resolve_lazy_payloads(all_recs)
        for i, rec in enumerate(all_recs):
            torch.testing.assert_close(rec.payload["t"], torch.tensor([float(i)]))

    def test_resolve_is_noop_on_non_lazy(self) -> None:
        """resolve_lazy_payloads is a no-op for regular records."""
        records = [
            SampleRecord(meta=_meta(0), payload={"x": 42}),
            SampleRecord(meta=_meta(1), payload={"x": 99}),
        ]
        resolve_lazy_payloads(records)
        assert records[0].payload["x"] == 42
        assert records[1].payload["x"] == 99

    def test_lazy_payload_sample_batch(self) -> None:
        """ShmLazyPayload works for SampleBatch records."""
        records = [
            SampleRecord(meta=_meta(0), payload={"t": torch.tensor([1.0])}),
            SampleRecord(meta=_meta(1), payload={"t": torch.tensor([2.0])}),
        ]
        batch = SampleBatch(records=tuple(records))
        coalesced = prepare_microbatch([batch], _policy(0))
        assert coalesced.buffers

        restored = _round_trip(coalesced)
        assert isinstance(restored[0], SampleBatch)
        for rec in restored[0].records:
            assert isinstance(rec.payload, ShmLazyPayload)

        resolve_lazy_payloads(restored)
        torch.testing.assert_close(
            restored[0].records[0].payload["t"], torch.tensor([1.0])
        )
        torch.testing.assert_close(
            restored[0].records[1].payload["t"], torch.tensor([2.0])
        )


# ---------------------------------------------------------------------------
# Structured type support (dataclasses, pydantic, attrs)
# ---------------------------------------------------------------------------
import dataclasses


@dataclasses.dataclass
class DCSample:
    image: object  # torch.Tensor at runtime
    label: str


@dataclasses.dataclass
class DCNested:
    inner: DCSample
    score: float


@dataclasses.dataclass
class DCWithPostInit:
    values: object  # torch.Tensor at runtime
    tag: str
    description: str = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        self.description = f"tag={self.tag}"


# Pydantic models — defined only when pydantic is installed.
try:
    from pydantic import BaseModel, computed_field

    _has_pydantic = True
except ImportError:
    _has_pydantic = False

# Attrs — defined only when attrs is installed.
try:
    import attr

    _has_attrs = True
except ImportError:
    _has_attrs = False

if _has_pydantic:

    class PydMessage(BaseModel):  # type: ignore[misc]
        role: str
        token_ids: list[int]

    class PydConversation(BaseModel):  # type: ignore[misc]
        messages: list[PydMessage]
        images: list[object]
        model_config = {"arbitrary_types_allowed": True}

    class PydSample(BaseModel):  # type: ignore[misc]
        image: object  # torch.Tensor at runtime
        label: str

        model_config = {"arbitrary_types_allowed": True}

    class PydNested(BaseModel):  # type: ignore[misc]
        inner: PydSample
        score: float

        model_config = {"arbitrary_types_allowed": True}

    class PydWithComputed(BaseModel):  # type: ignore[misc]
        values: object  # torch.Tensor at runtime
        tag: str

        model_config = {"arbitrary_types_allowed": True}

        @computed_field  # type: ignore[prop-decorator]
        @property
        def description(self) -> str:
            return f"tag={self.tag}"


if _has_attrs:

    @attr.s(auto_attribs=True)
    class AttrsSample:
        image: object  # torch.Tensor at runtime
        label: str


@pytest.mark.parametrize(
    "struct_type",
    [
        DCSample,
        pytest.param(
            PydSample if _has_pydantic else None,
            marks=pytest.mark.skipif(
                not _has_pydantic, reason="pydantic not installed"
            ),
        ),
        pytest.param(
            AttrsSample if _has_attrs else None,
            marks=pytest.mark.skipif(not _has_attrs, reason="attrs not installed"),
        ),
    ],
    ids=["dataclass", "pydantic", "attrs"],
)
class TestStructRoundTrip:
    def test_root_and_dict_payloads(self, struct_type: type[Any]) -> None:
        tensor = torch.arange(6, dtype=torch.float32)
        root, nested = _transport(
            struct_type(image=tensor, label="root"),
            {"sample": struct_type(image=tensor + 1, label="nested"), "extra": 42},
        )
        assert nested["extra"] == 42
        for actual, expected, label in (
            (root, tensor, "root"),
            (nested["sample"], tensor + 1, "nested"),
        ):
            assert isinstance(actual, struct_type)
            torch.testing.assert_close(actual.image, expected)
            assert actual.label == label
            assert actual.image.is_shared()

    def test_no_tensors_stays_inline(self, struct_type: type[Any]) -> None:
        prepared = _prepare(struct_type(image="not_a_tensor", label="text"))
        assert not prepared.buffers

    def test_multiple_records_survive_lazy_forwarding(
        self, struct_type: type[Any]
    ) -> None:
        prepared = _prepare(
            *(
                struct_type(
                    image=(torch.arange(5, dtype=torch.float32) + i)[:4], label=f"s{i}"
                )
                for i in range(5)
            )
        )
        assert len(prepared.buffers) == 1
        restored = prepared
        for _ in range(2):
            restored = _round_trip(restored)
            assert all(isinstance(r.payload, LazyPayload) for r in restored)
        resolve_lazy_payloads(restored)
        assert len(restored) == 5
        for i, record in enumerate(restored):
            assert isinstance(record.payload, struct_type)
            torch.testing.assert_close(record.payload.image, torch.arange(4.0) + i)
            assert record.payload.label == f"s{i}"
            assert record.payload.image.is_shared()


class TestStructDataclass:
    def test_nested_dataclasses(self) -> None:
        tensor = torch.tensor([1.0, 2.0, 3.0])
        [actual] = _transport(
            DCNested(inner=DCSample(image=tensor, label="nested"), score=0.95)
        )
        assert isinstance(actual, DCNested)
        assert isinstance(actual.inner, DCSample)
        torch.testing.assert_close(actual.inner.image, tensor)
        assert actual.inner.label == "nested"
        assert actual.score == 0.95
        assert actual.inner.image.is_shared()

    def test_dataclass_with_post_init(self) -> None:
        tensor = torch.tensor([10.0, 20.0])
        [actual] = _transport(DCWithPostInit(values=tensor, tag="test"))
        assert isinstance(actual, DCWithPostInit)
        torch.testing.assert_close(actual.values, tensor)
        assert actual.tag == "test"
        assert actual.description == "tag=test"
        assert actual.values.is_shared()


@pytest.mark.skipif(not _has_pydantic, reason="pydantic not installed")
class TestStructPydantic:
    def test_nested_pydantic(self) -> None:
        tensor = torch.tensor([1.0, 2.0, 3.0])
        [actual] = _transport(
            PydNested(inner=PydSample(image=tensor, label="nested"), score=0.95)
        )
        assert isinstance(actual, PydNested)
        assert isinstance(actual.inner, PydSample)
        torch.testing.assert_close(actual.inner.image, tensor)
        assert actual.inner.label == "nested"
        assert actual.score == 0.95
        assert actual.inner.image.is_shared()

    def test_pydantic_with_computed_field(self) -> None:
        tensor = torch.tensor([10.0, 20.0])
        [actual] = _transport(PydWithComputed(values=tensor, tag="test"))
        assert isinstance(actual, PydWithComputed)
        torch.testing.assert_close(actual.values, tensor)
        assert actual.tag == "test"
        assert actual.description == "tag=test"
        assert actual.values.is_shared()


@pytest.mark.skipif(
    not (_has_pydantic and _has_attrs), reason="pydantic and/or attrs not installed"
)
class TestStructMixed:
    """Mixed struct types and cross-framework nesting."""

    @pytest.mark.parametrize("depth", [1, 8])
    def test_deeply_nested_mixed_payloads_keep_structure_and_shared_storage(
        self, depth: int
    ) -> None:
        tensor = torch.arange(7, dtype=torch.float32)[:6].reshape(2, 3)
        array = np.arange(6, dtype=np.uint32).reshape(2, 3)
        # Descriptor-shaped user fields must remain ordinary user data.
        lookalike = {
            "slots": ["user"],
            "spec": None,
            "dtype_key": "np:uint32",
            "offset": 0,
            "shape": (2, 3),
            "bind": "user",
            "restore": "user",
        }
        payload = {"tensor": tensor, "array": array, "raw": b"x" * 8192, **lookalike}
        for level in range(depth):
            payload = DCSample(
                image=[
                    {
                        "child": PydSample(
                            image=AttrsSample(image=payload, label=f"attrs-{level}"),
                            label=f"pyd-{level}",
                        )
                    }
                ],
                label=f"dc-{level}",
            )
        meta = _meta(0).child(3)
        meta.tags["source"] = "nested"
        coalesced = prepare_microbatch(
            [SampleBatch(records=(SampleRecord(meta=meta, payload=payload),))],
            _policy(0),
        )
        assert set(coalesced.buffers) == {"torch.float32", "np:uint32", "_bytes_uint8"}
        first_hop = _round_trip(coalesced)
        forwarded = pickle.loads(_forking_round_trip(first_hop))
        record = forwarded[0].records[0]
        assert isinstance(record.payload, LazyPayload)
        assert record.meta == meta
        resolve_lazy_payloads(forwarded)
        result = record.payload
        for level in reversed(range(depth)):
            assert isinstance(result, DCSample)
            assert result.label == f"dc-{level}"
            assert isinstance(result.image, list) and len(result.image) == 1
            assert isinstance(result.image[0], dict)
            pyd = result.image[0]["child"]
            assert isinstance(pyd, PydSample) and pyd.label == f"pyd-{level}"
            assert isinstance(pyd.image, AttrsSample)
            assert pyd.image.label == f"attrs-{level}"
            result = pyd.image.image
        assert isinstance(result, dict)
        assert {key: result[key] for key in lookalike} == lookalike
        torch.testing.assert_close(result["tensor"], tensor)
        np.testing.assert_array_equal(result["array"], array)
        assert bytes(result["raw"]) == b"x" * 8192
        # Check actual shared storage, not merely equal values after pickling.
        coalesced.buffers["torch.float32"][0] = 123
        coalesced.buffers["np:uint32"][0] = 456
        assert result["tensor"][0, 0] == 123
        assert result["array"][0, 0] == 456
        if sys.version_info >= (3, 12):
            coalesced.buffers["_bytes_uint8"][0] = ord("z")
            assert bytes(result["raw"]).startswith(b"z")

    def test_pydantic_inside_dataclass(self) -> None:
        t = torch.tensor([1.0, 2.0])
        inner = PydSample(image=t, label="inner")
        records = [
            SampleRecord(meta=_meta(0), payload=DCNested(inner=inner, score=0.5)),
        ]
        coalesced = prepare_microbatch(records, _policy(0))

        restored = _round_trip_resolved(coalesced)
        p = restored[0].payload
        assert isinstance(p, DCNested)
        # inner was PydSample but DCNested.inner is typed as DCSample —
        # reconstruction uses DCNested(**kwargs) so it just stores whatever
        # the resolved value is.
        assert isinstance(p.inner, PydSample)
        torch.testing.assert_close(p.inner.image, t)
        assert p.score == 0.5
        assert p.inner.image.is_shared()

    def test_dict_of_mixed_structs(self) -> None:
        t1 = torch.tensor([1.0])
        t2 = torch.tensor([2.0])
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={
                    "dc": DCSample(image=t1, label="dc"),
                    "pyd": PydSample(image=t2, label="pyd"),
                    "plain": "hello",
                },
            ),
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        assert coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        p = restored[0].payload
        assert isinstance(p["dc"], DCSample)
        assert isinstance(p["pyd"], PydSample)
        torch.testing.assert_close(p["dc"].image, t1)
        torch.testing.assert_close(p["pyd"].image, t2)
        assert p["plain"] == "hello"

    def test_list_of_structs(self) -> None:
        records = [
            SampleRecord(
                meta=_meta(0),
                payload=[
                    DCSample(image=torch.tensor([float(i)]), label=f"s{i}")
                    for i in range(3)
                ],
            ),
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        assert coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        p = restored[0].payload
        assert len(p) == 3
        for i, item in enumerate(p):
            assert isinstance(item, DCSample)
            torch.testing.assert_close(item.image, torch.tensor([float(i)]))
            assert item.label == f"s{i}"

    def test_struct_with_numpy_field(self) -> None:
        arr = np.arange(6, dtype=np.float32)
        records = [
            SampleRecord(meta=_meta(0), payload=DCSample(image=arr, label="numpy")),
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        assert coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        p = restored[0].payload
        assert isinstance(p, DCSample)
        np.testing.assert_array_equal(p.image, arr)
        assert isinstance(p.image, np.ndarray)
        assert p.label == "numpy"

    def test_struct_with_large_bytes_field(self) -> None:
        data = b"X" * 8192
        records = [
            SampleRecord(meta=_meta(0), payload=DCSample(image=data, label="bytes")),
        ]
        coalesced = prepare_microbatch(records, _policy())
        assert coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        p = restored[0].payload
        assert isinstance(p, DCSample)
        assert bytes(p.image) == data
        assert p.label == "bytes"

    def test_struct_with_mixed_tensor_types(self) -> None:
        records = [
            SampleRecord(
                meta=_meta(0),
                payload=DCSample(
                    image=torch.randn(4, 4, dtype=torch.float32)[:3], label="multi"
                ),
            ),
            SampleRecord(
                meta=_meta(1),
                payload=DCSample(
                    image=torch.arange(6, dtype=torch.int64)[:5], label="int"
                ),
            ),
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        assert len(coalesced.buffers) == 2

        restored = _round_trip_resolved(coalesced)
        assert restored[0].payload.image.shape == (3, 4)
        assert restored[0].payload.image.dtype == torch.float32
        assert restored[1].payload.image.shape == (5,)
        assert restored[1].payload.image.dtype == torch.int64


# ---------------------------------------------------------------------------
# Primitive-list-as-leaf optimisation
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class DCWithTokenIds:
    """Mimics a VLM Message: tensor + large List[int] field."""

    image: object  # torch.Tensor at runtime
    token_ids: list[int]
    label: str


class _NumberList(list[int]):
    pass


class TestPrimitiveListAsLeaf:
    """List[int] inside structs must be treated as atomic leaves, not flattened."""

    def test_list_of_ints_round_trips_through_struct(self) -> None:
        token_ids = list(range(500))
        t = torch.randn(3, 224, 224)
        records = [
            SampleRecord(
                meta=_meta(0),
                payload=DCWithTokenIds(image=t, token_ids=token_ids, label="msg"),
            ),
        ]
        coalesced = prepare_microbatch(records, _policy())

        restored = _round_trip_resolved(coalesced)
        p = restored[0].payload
        assert isinstance(p, DCWithTokenIds)
        torch.testing.assert_close(p.image, t)
        assert p.token_ids == token_ids
        assert p.label == "msg"
        assert p.image.is_shared()

    def test_list_of_ints_becomes_numeric_list_slot(self) -> None:
        """A numeric list becomes a single _NumericListSlot, coalesced into SHM."""
        from zephon._internal.utils.shm_coalesce import (
            _NumericListSlot,
        )

        token_ids = list(range(500))
        payload = {"ids": token_ids, "tensor": torch.randn(4)}
        preparation = shm_coalesce._PayloadPreparation(_policy(0))
        skel = preparation._collect_tree(payload)
        preparation.prepare_destinations()
        # dict with 2 keys → 2 leaves (the list as 1 + the tensor slot as 1)
        assert len(skel.slots) == 2
        int_slots = [
            s
            for s in skel.slots
            if isinstance(getattr(s, "transport_value", s), _NumericListSlot)
        ]
        assert len(int_slots) == 1
        assert int_slots[0].transport_value.length == 500
        # The list lands in the int64 buffer alongside other int64 tensors.
        assert str(torch.int64) in preparation.buffers

    def test_list_of_tensors_still_recurses(self) -> None:
        """Lists starting with a tensor must NOT be treated as leaf."""
        tensors = [torch.randn(4) for _ in range(3)]
        records = [
            SampleRecord(meta=_meta(0), payload={"items": tensors}),
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        assert coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        for i, t in enumerate(restored[0].payload["items"]):
            torch.testing.assert_close(t, tensors[i])

    def test_list_of_floats_round_trips(self) -> None:
        scores = [0.1, 0.2, 0.3, 0.99, -1.5]
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={"scores": scores, "t": torch.tensor([1.0])},
            ),
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        assert coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        assert restored[0].payload["scores"] == pytest.approx(scores)

    def test_list_of_strings_is_leaf_not_coalesced(self) -> None:
        """String lists are treated as leaves but NOT promoted to SHM."""
        from zephon._internal.utils.shm_coalesce import (
            _NumericListSlot,
        )

        payload = {"roles": ["system", "user", "assistant"], "t": torch.ones(2)}
        preparation = shm_coalesce._PayloadPreparation(_policy(0))
        skel = preparation._collect_tree(payload)
        preparation.prepare_destinations()
        # String list should be inline, not a _NumericListSlot
        assert not any(
            isinstance(getattr(s, "transport_value", s), _NumericListSlot)
            for s in skel.slots
        )

        records = [SampleRecord(meta=_meta(0), payload=payload)]
        coalesced = prepare_microbatch(records, _policy(0))
        restored = _round_trip_resolved(coalesced)
        assert restored[0].payload["roles"] == ["system", "user", "assistant"]
        assert restored[0].payload["t"].is_shared()

    def test_empty_list_still_recurses(self) -> None:
        """Empty lists should not match the primitive heuristic."""
        records = [
            SampleRecord(meta=_meta(0), payload={"empty": [], "t": torch.ones(2)}),
        ]
        coalesced = prepare_microbatch(records, _policy(0))

        restored = _round_trip_resolved(coalesced)
        assert restored[0].payload["empty"] == []
        assert restored[0].payload["t"].is_shared()

    def test_multiple_int_lists_coalesce_into_one_buffer(self) -> None:
        """Several List[int] fields should all land in the same int64 SHM buffer."""
        ids_a = list(range(100))
        ids_b = list(range(200, 500))
        ids_c = list(range(1000, 1050))
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={
                    "a": ids_a,
                    "b": ids_b,
                    "c": ids_c,
                    "img": torch.randn(2, 2),
                },
            ),
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        # int64 buffer should contain all three lists (+ possibly the float tensor in its own)
        assert str(torch.int64) in coalesced.buffers
        assert coalesced.buffers[str(torch.int64)].numel() == 100 + 300 + 50

        restored = _round_trip_resolved(coalesced)
        p = restored[0].payload
        assert p["a"] == ids_a
        assert p["b"] == ids_b
        assert p["c"] == ids_c

    def test_multiple_records_with_int_lists(self) -> None:
        """Int lists across multiple records coalesce into the same buffer."""
        records = [
            SampleRecord(
                meta=_meta(i),
                payload={
                    "token_ids": list(range(i * 100, (i + 1) * 100)),
                    "t": torch.tensor([float(i)]),
                },
            )
            for i in range(4)
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        # All 4 × 100 ints in one buffer
        assert coalesced.buffers[str(torch.int64)].numel() == 400

        restored = _round_trip_resolved(coalesced)
        for i, rec in enumerate(restored):
            assert rec.payload["token_ids"] == list(range(i * 100, (i + 1) * 100))

    def test_homogeneous_lists_round_trip_exactly(self) -> None:
        """Homogeneous lists preserve values and their Python list types."""
        int_ids = [0, 2**63 - 1, -(2**63)]
        float_scores = [0.1 * i for i in range(30)]
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={
                    "ids": int_ids,
                    "scores": float_scores,
                    "t": torch.ones(1),
                },
            ),
        ]

        coalesced = prepare_microbatch(records, _policy(0))
        assert str(torch.int64) in coalesced.buffers
        assert str(torch.float64) in coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        assert type(restored[0].payload["ids"]) is list
        assert type(restored[0].payload["scores"]) is list
        assert restored[0].payload["ids"] == int_ids
        assert restored[0].payload["scores"] == float_scores

    def test_unsupported_numeric_lists_round_trip_unchanged(self) -> None:
        values = {
            "scores": [1, 0.5, 0.25, 1],
            "large_mixed": [0.5, 2**60 + 1],
            "uint64": [0, 2**63, 2**64 - 1],
            "bool": [True, False],
            "subclass": _NumberList([1, 2, 3]),
        }
        payload = dict(values, tensor=torch.ones(1))
        coalesced = prepare_microbatch(
            [SampleRecord(meta=_meta(0), payload=payload)], _policy(0)
        )
        [restored] = _round_trip_resolved(coalesced)
        for name, expected in values.items():
            actual = restored.payload[name]
            assert actual == expected
            assert type(actual) is type(expected)
            assert [type(value) for value in actual] == [
                type(value) for value in expected
            ]

    def test_single_element_list(self) -> None:
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={"one": [42], "t": torch.ones(1)},
            ),
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        assert coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        assert restored[0].payload["one"] == [42]

    def test_numeric_list_only_payload_still_coalesces(self) -> None:
        """Numeric lists coalesce even when no Torch tensor is in the payload."""
        records = [
            SampleRecord(
                meta=_meta(0),
                payload={"ids": list(range(100)), "more": [1.0, 2.0]},
            ),
        ]
        coalesced = prepare_microbatch(records, _policy(0))
        assert coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        assert restored[0].payload["ids"] == list(range(100))
        assert restored[0].payload["more"] == pytest.approx([1.0, 2.0])

    @pytest.mark.skipif(not _has_pydantic, reason="pydantic not installed")
    def test_pydantic_with_list_int_field(self) -> None:
        """End-to-end: Pydantic model with List[int] (the VLM Message pattern)."""
        msgs = [
            PydMessage(role="system", token_ids=list(range(200))),
            PydMessage(role="user", token_ids=list(range(300))),
        ]
        images = [torch.randn(3, 224, 224), torch.randn(3, 224, 224)]
        conv = PydConversation(messages=msgs, images=images)

        records = [
            SampleRecord(
                meta=_meta(0),
                payload={"conversation": conv, "length": 500},
            ),
        ]
        coalesced = prepare_microbatch(records, _policy())
        assert coalesced.buffers

        restored = _round_trip_resolved(coalesced)
        p = restored[0].payload
        assert isinstance(p["conversation"], PydConversation)
        assert len(p["conversation"].messages) == 2
        assert p["conversation"].messages[0].role == "system"
        assert p["conversation"].messages[0].token_ids == list(range(200))
        assert p["conversation"].messages[1].token_ids == list(range(300))
        for i in range(2):
            torch.testing.assert_close(p["conversation"].images[i], images[i])
        assert p["length"] == 500


def test_memory_policy_applies_the_same_threshold_to_supported_payloads() -> None:
    policy = PayloadMemoryPolicy(min_item_bytes=64, min_new_allocation_bytes=0)
    small = {
        "torch": torch.arange(4),
        "numpy": np.arange(4),
        "bytes": b"abc",
        "view": memoryview(b"abc"),
        "mutable": bytearray(b"abc"),
        "list": [1, 2, 3],
        "tuple": (torch.arange(4), np.arange(4)),
    }
    large = {"torch": torch.arange(16), "numpy": np.arange(16), "bytes": b"x" * 64}
    [actual] = _transport({"small": small, "large": large}, policy=policy)
    assert not actual["small"]["torch"].is_shared()
    assert _shared_numpy_storage(actual["small"]["numpy"]) is None
    assert actual["large"]["torch"].is_shared()
    assert _shared_numpy_storage(actual["large"]["numpy"]) is not None
    torch.testing.assert_close(actual["small"]["torch"], small["torch"])
    np.testing.assert_array_equal(actual["small"]["numpy"], small["numpy"])
    assert actual["small"]["bytes"] == actual["small"]["view"] == b"abc"
    assert type(actual["small"]["mutable"]) is bytearray
    assert actual["small"]["list"] == [1, 2, 3]
    assert isinstance(actual["small"]["tuple"], tuple)
    assert not actual["small"]["tuple"][0].is_shared()
    assert _shared_numpy_storage(actual["small"]["tuple"][1]) is None
    # Taking the inline route does not globally replace Torch's reducer.
    tensor = pickle.loads(_forking_round_trip(torch.arange(4)))
    assert tensor.is_shared()


def test_memory_policy_accounts_for_other_values_using_the_same_buffer() -> None:
    policy = PayloadMemoryPolicy(
        min_item_bytes=64,
        min_new_allocation_bytes=256,
        min_forward_bytes=256,
        compact_min_savings_bytes=512,
        compact_above_ratio=2,
    )
    for numpy in (False, True):
        values = [torch.arange(16) for _ in range(4)]
        if numpy:
            values = [value.numpy() for value in values]

        assert _shared_storage(_transport(values[0], policy=policy)[0]) is None
        shared = _transport(*values, policy=policy)
        assert {_shared_storage(value).data_ptr() for value in shared} == {
            _shared_storage(shared[0]).data_ptr()
        }
        assert _shared_storage(shared[0]).nbytes() == 512
        # The allocation cap can split a batch into groups below the buffer floor.
        capped = PayloadMemoryPolicy(
            min_item_bytes=64, min_new_allocation_bytes=256, max_coalesced_bytes=128
        )
        assert all(
            _shared_storage(value) is None
            for value in _transport(*values, policy=capped)
        )

        slab = torch.arange(128).share_memory_()
        owner = shm_coalesce._shared_numpy_view(slab) if numpy else slab
        # Each view alone qualifies for compaction, but together they use the slab.
        siblings = _transport(
            *(owner[i : i + 32] for i in range(0, 128, 32)), policy=policy
        )
        assert all(
            _shared_storage(value).data_ptr() == slab.data_ptr() for value in siblings
        )
        [crop] = _transport(owner[:32], policy=policy)
        assert _shared_storage(crop).nbytes() == 256
        # Compacted siblings use the same coalescing path as private values.
        compacted = _transport(owner[:16], owner[32:48], policy=policy)
        assert _shared_storage(compacted[0]).nbytes() == 256
        assert (
            _shared_storage(compacted[0]).data_ptr()
            == _shared_storage(compacted[1]).data_ptr()
        )
        assert compacted[0].tolist() == list(range(16))
        assert compacted[1].tolist() == list(range(32, 48))
        # Existing siblings below the fresh-item floor still share their handle.
        tiny_siblings = _transport(
            *(owner[i : i + 4] for i in range(0, 128, 4)), policy=policy
        )
        assert all(
            _shared_storage(value).data_ptr() == slab.data_ptr()
            for value in tiny_siblings
        )


def test_small_shared_backings_join_private_values_on_the_fresh_path() -> None:
    policy = PayloadMemoryPolicy(
        min_item_bytes=64,
        min_new_allocation_bytes=256,
        min_forward_bytes=256,
        compact_above_ratio=None,
    )
    payloads = []
    for shared in (True, True, False):
        tensor, array, raw = (
            torch.arange(16),
            torch.arange(16),
            torch.arange(128, dtype=torch.uint8),
        )
        if shared:
            tensor.share_memory_()
            array = shm_coalesce._shared_numpy_view(array.share_memory_())
            raw = _ShmBytes(raw.share_memory_())
        else:
            array, raw = array.numpy(), bytes(raw.numpy())
        payloads.append({"t": tensor, "n": array, "b": raw})
    payloads.append(
        {"t": payloads[0]["t"][:4], "n": payloads[0]["n"][:4], "b": b"tiny"}
    )
    prepared = _prepare(*payloads, policy=policy)
    assert len(prepared.buffers) == 3
    # Shared views and private values use one fresh allocation per type. Tiny
    # views stay below the item floor even when the rest of their group qualifies.
    assert all(
        buffer.untyped_storage().nbytes() == 384 for buffer in prepared.buffers.values()
    )
    restored = _round_trip_resolved(prepared)
    for record, expected in zip(restored, payloads, strict=True):
        torch.testing.assert_close(record.payload["t"], expected["t"])
        np.testing.assert_array_equal(record.payload["n"], expected["n"])
        assert bytes(record.payload["b"]) == bytes(expected["b"])
    assert not restored[-1].payload["t"].is_shared()
    assert _shared_numpy_storage(restored[-1].payload["n"]) is None
    assert restored[0].payload["t"].data_ptr() != payloads[0]["t"].data_ptr()

    # A small group remains inline; disabling coalescing applies the allocation
    # floor to each value, including values already backed by SHM.
    for selected_payloads, coalesce in ((payloads[:1], True), (payloads, False)):
        inline = _prepare(
            *selected_payloads, policy=dataclasses.replace(policy, coalesce=coalesce)
        )
        assert not inline.buffers
        for record in _round_trip_resolved(inline):
            assert not record.payload["t"].is_shared()
            assert _shared_numpy_storage(record.payload["n"]) is None
            assert isinstance(record.payload["b"], (bytes, bytearray))


def test_view_compaction_is_shared_by_numpy_and_torch_and_does_not_repeat() -> None:
    [values] = _transport(
        {"t": torch.arange(8192), "n": np.arange(8192)}, policy=_policy()
    )
    payload = {"t": values["t"][::512], "n": values["n"][::-512]}
    payload["n"].flags.writeable = False
    policy = _policy(0, compact_above_ratio=4, compact_min_savings_bytes=1024)
    assert policy.shared_action(512, 2048) == "keep"  # Absolute condition alone.
    assert policy.shared_action(32, 256) == "keep"  # Relative condition alone.
    assert policy.shared_action(32, 4096) == "fresh"  # Both conditions.
    prepared = _prepare(payload, policy=policy)
    [record] = _round_trip_resolved(prepared)
    torch.testing.assert_close(record.payload["t"], payload["t"])
    np.testing.assert_array_equal(record.payload["n"], payload["n"])
    assert not record.payload["n"].flags.writeable
    assert record.payload["t"].untyped_storage().nbytes() == 128
    assert _shared_numpy_storage(record.payload["n"]).nbytes() == 128
    assert not prepare_microbatch([record], policy).buffers
    # Compaction does not change an independently retained source view.
    assert values["t"].untyped_storage().nbytes() == 65536
    assert _shared_numpy_storage(values["n"]).nbytes() == 65536


def test_coalescing_limit_and_disable_apply_to_all_buffer_types() -> None:
    policy = _policy(0, max_coalesced_bytes=128)
    for enabled, expected_buffers in ((True, 5), (False, 6)):
        payloads = [
            {"t": torch.arange(8), "n": np.arange(8), "b": bytes(64)} for _ in range(3)
        ]
        prepared = _prepare(
            *payloads, policy=dataclasses.replace(policy, coalesce=enabled)
        )
        assert len(prepared.buffers) == expected_buffers
        assert all(
            buf.untyped_storage().nbytes() <= 128 for buf in prepared.buffers.values()
        )
        restored = _round_trip_resolved(prepared)
        assert len(restored) == 3
        for rec in restored:
            assert (
                rec.payload["t"].tolist() == rec.payload["n"].tolist() == list(range(8))
            )
            assert bytes(rec.payload["b"]) == bytes(64)

    # The cap bounds coalescing, not the size of an individual shared value.
    large = _prepare(
        {"t": torch.arange(32), "n": np.arange(32), "b": bytes(256)}, policy=policy
    )
    assert len(large.buffers) == 2
    [restored] = _round_trip_resolved(large)
    assert restored.payload["t"].is_shared()
    assert restored.payload["t"].untyped_storage().nbytes() == 256
    assert all(buf.untyped_storage().nbytes() == 256 for buf in large.buffers.values())


def test_lazy_payload_retains_only_its_own_allocation() -> None:
    prepared = _prepare(
        torch.arange(1025)[:1024], np.arange(1024), b"small", policy=_policy()
    )
    restored = _round_trip(prepared)
    first, second = (r.payload._buffers for r in restored[:2])
    assert len(first) == len(second) == 1
    assert first.keys().isdisjoint(second)
    assert type(restored[2].payload) is bytes
    assert _round_trip(_prepare({"data": b"small"}, policy=_policy()))[0].payload == {
        "data": b"small"
    }


def test_inline_outputs_preserve_values_and_metadata_across_lazy_hops() -> None:
    policy = PayloadMemoryPolicy(min_item_bytes=8192)
    tensor = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3).t()
    array = shm_coalesce._shared_numpy_view(torch.arange(512).share_memory_())
    readonly = np.arange(6)
    readonly.flags.writeable = False
    meta = SampleMeta((1, 2, 3), 4, 5, 6, {7: 8}, {7: 9}, (2,), {"note": "kept"})
    for protocol in (4, 5):
        records = [
            SampleRecord(
                meta, {"tensor": tensor, "array": array, "readonly": readonly}
            ),
            SampleRecord(meta, "plain"),
        ]
        transport = prepare_microbatch(records, policy)
        result = _round_trip_resolved(transport, protocol=protocol, hops=2)
        assert result[0].meta == meta
        assert result[0].meta is result[1].meta
        actual = result[0].payload["tensor"]
        assert not actual.is_shared()
        torch.testing.assert_close(actual, tensor)
        actual[0, 0] = -1
        assert tensor[0, 0].item() == 0
        assert not tensor.is_shared()
        actual_array = result[0].payload["array"]
        np.testing.assert_array_equal(actual_array, array)
        assert actual_array.flags.writeable
        assert shm_coalesce._shared_numpy_storage(actual_array) is None
        np.testing.assert_array_equal(result[0].payload["readonly"], readonly)
        assert not result[0].payload["readonly"].flags.writeable


def test_prepared_shared_views_reuse_descriptors_without_reducing_numpy_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tensor = torch.arange(16).share_memory_()
    array = shm_coalesce._shared_numpy_view(tensor)
    payload = {"t": tensor[2:6], "n": array[4:8], "reverse": array[::-1]}
    payload["n"].flags.writeable = False
    calls = 0
    reducer = ForkingPickler._extra_reducers[np.ndarray]

    def reduce_numpy(value):
        nonlocal calls
        calls += 1
        return reducer(value)

    def unexpected_allocation(*args, **kwargs):
        raise AssertionError("forwarding views must not allocate SHM")

    monkeypatch.setitem(ForkingPickler._extra_reducers, np.ndarray, reduce_numpy)
    monkeypatch.setattr(shm_coalesce, "_alloc_shm_buffer", unexpected_allocation)
    prepared = _prepare(payload)
    [record] = _round_trip_resolved(prepared)
    # The strided view keeps its normal reducer; contiguous views use descriptors.
    assert calls == 1
    torch.testing.assert_close(record.payload["t"], tensor[2:6])
    np.testing.assert_array_equal(record.payload["n"], array[4:8])
    np.testing.assert_array_equal(record.payload["reverse"], array[::-1])
    assert not record.payload["n"].flags.writeable
    assert record.payload["reverse"].strides == array[::-1].strides
    assert (
        record.payload["t"].untyped_storage().data_ptr()
        == tensor.untyped_storage().data_ptr()
    )


@pytest.mark.parametrize("compact", [True, False], ids=["compaction", "regrouping"])
def test_optional_replacement_preserves_sources_without_waiting(
    monkeypatch: pytest.MonkeyPatch, compact: bool
) -> None:
    source = torch.arange(8192).share_memory_()
    private = torch.arange(16)
    policy = _policy(
        0,
        min_forward_bytes=0 if compact else 512,
        compact_min_savings_bytes=1024,
        compact_above_ratio=8 if compact else None,
    )

    def full(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("No space left on device")

    def unexpected_wait(*args: Any) -> None:
        raise AssertionError("optional replacement must not wait for SHM")

    monkeypatch.setattr(torch.UntypedStorage, "_new_shared", full)
    monkeypatch.setattr(shm_coalesce, "wait_for_shm_space", unexpected_wait)
    prepared = _prepare(
        source[:16], DCSample(source[32:48], "kept"), private, policy=policy
    )
    assert not prepared.buffers
    restored = _round_trip(prepared)
    assert not isinstance(restored[0].payload, LazyPayload)
    assert not restored[1].payload._buffers
    resolve_lazy_payloads(restored)
    root, struct, inline = (r.payload for r in restored)
    assert (
        root.untyped_storage().data_ptr()
        == struct.image.untyped_storage().data_ptr()
        == source.data_ptr()
    )
    for actual, expected in (
        (root, source[:16]),
        (struct.image, source[32:48]),
        (inline, private),
    ):
        torch.testing.assert_close(actual, expected)
    assert struct.label == "kept"
    assert not inline.is_shared()


def test_bulk_writes_target_final_shared_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    concatenate, cat = np.concatenate, torch.cat
    destinations: set[int] = set()

    def numpy_write(*args, **kwargs):
        out = kwargs["out"]
        assert out.base.is_shared()
        destinations.add(out.base.data_ptr())
        return concatenate(*args, **kwargs)

    def torch_write(*args, **kwargs):
        out = kwargs["out"]
        assert out.is_shared()
        destinations.add(out.data_ptr())
        return cat(*args, **kwargs)

    monkeypatch.setattr(np, "concatenate", numpy_write)
    monkeypatch.setattr(torch, "cat", torch_write)
    values = [
        {"t": torch.arange(6).reshape(2, 3), "n": np.arange(12)[::-2], "b": b"abc"},
        {"t": torch.arange(4), "n": np.arange(8).reshape(2, 4).T, "b": b"de"},
    ]
    prepared = _prepare(*values)
    assert destinations == {b.data_ptr() for b in prepared.buffers.values()}
    for actual, expected in zip(_round_trip_resolved(prepared), values):
        torch.testing.assert_close(actual.payload["t"], expected["t"])
        np.testing.assert_array_equal(actual.payload["n"], expected["n"])
        assert bytes(actual.payload["b"]) == expected["b"]


def test_single_output_tensor_uses_its_whole_storage_or_copies_a_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    allocations = []
    allocate = shm_coalesce._alloc_shm_buffer

    def tracked(numel: int, dtype: Any, label: str, **kwargs: Any) -> Any:
        allocations.append(numel)
        return allocate(numel, dtype, label, **kwargs)

    monkeypatch.setattr(shm_coalesce, "_alloc_shm_buffer", tracked)
    for needs_copy, tensor in (
        (False, torch.arange(32)),
        (True, torch.arange(64)[:32]),
        (True, (torch.arange(32) + 1j).conj()),
    ):
        [actual] = _transport(tensor)
        torch.testing.assert_close(actual, tensor)
        assert actual.is_shared()
        assert actual.untyped_storage().nbytes() == 256
        assert tensor.is_shared() != needs_copy
    assert allocations == [32, 32]


def test_primitive_tuples_stay_whole_beside_shared_tensors() -> None:
    tokens = tuple(range(2048))
    payload = {"tokens": tokens, "tensors": (torch.arange(8), torch.arange(8))}
    prepared = _prepare(payload)
    assert len(prepared.items[0].payload.slots) == 3
    actual = _round_trip_resolved(prepared)[0].payload
    assert actual["tokens"] == tokens
    assert type(actual["tokens"]) is tuple
    assert all(tensor.is_shared() for tensor in actual["tensors"])


@pytest.mark.parametrize("memmap", [False, True], ids=["subclass", "memmap"])
def test_numpy_subclasses_use_shared_transport(tmp_path, memmap: bool) -> None:
    class Array(np.ndarray):
        pass

    if memmap:
        path = tmp_path / "tokens.npy"
        np.save(path, np.arange(8192))
        source = np.load(path, mmap_mode="r")[::2]
    else:
        source = np.arange(8192).view(Array)[::2]
    policy = PayloadMemoryPolicy(min_item_bytes=0, min_new_allocation_bytes=0)
    encoded = _forking_round_trip(_prepare(source, policy=policy))
    assert len(encoded) < source.nbytes // 2
    [record] = pickle.loads(encoded)
    resolve_lazy_payloads([record])
    assert type(record.payload) is np.ndarray
    assert record.payload.flags.writeable == source.flags.writeable
    assert _shared_numpy_storage(record.payload) is not None
    np.testing.assert_array_equal(record.payload, source)


@pytest.mark.parametrize("shared", [False, True], ids=["inline", "shm"])
def test_parameter_transport_preserves_values_and_grad(shared: bool) -> None:
    source = torch.nn.Parameter(torch.arange(16, dtype=torch.float32))
    address = source.data_ptr()
    policy = _policy(0, min_new_allocation_bytes=0 if shared else 1024)
    [actual] = _transport(source, policy=policy)
    torch.testing.assert_close(actual, source)
    assert actual.requires_grad and actual.is_leaf
    assert actual.is_shared() == source.is_shared() == shared
    if not shared:
        assert source.data_ptr() == address


def test_numpy_view_does_not_duplicate_storage_in_plain_tensor_pickle() -> None:
    buffer = torch.arange(65536, dtype=torch.uint8).share_memory_()
    array = shm_coalesce._shared_numpy_view(buffer)
    encoded = pickle.dumps(buffer)
    assert len(encoded) < buffer.numel() + 4096
    assert _shared_numpy_storage(array) is not None
    torch.testing.assert_close(pickle.loads(encoded), buffer)


def test_shared_logical_tensor_views_keep_values_on_allocation_fallback(
    monkeypatch,
) -> None:
    shared_complex = torch.tensor([1 + 2j, 3 - 4j]).share_memory_()
    shared_real = torch.arange(4, dtype=torch.float32).share_memory_()
    policy = _policy(0)

    def no_space(*args, **kwargs):
        raise RuntimeError("No space left on device")

    for fail_allocation in (False, True):
        if fail_allocation:
            monkeypatch.setattr(shm_coalesce, "_alloc_shm_buffer", no_space)
        for protocol in (4, 5):
            # Exercise both a singleton backing and several views of one backing.
            values = [
                shared_complex.conj(),
                torch._neg_view(shared_real[:2]),
                torch._neg_view(shared_real[2:]),
            ]
            expected = [value.clone() for value in values]
            restored = _transport(
                *({"x": value} for value in values), policy=policy, protocol=protocol
            )
            for actual, value in zip(restored, expected):
                torch.testing.assert_close(actual["x"], value)


def test_policy_rejects_non_integral_sizes_and_invalid_flags() -> None:
    for name in (
        "min_item_bytes",
        "min_new_allocation_bytes",
        "min_forward_bytes",
        "compact_min_savings_bytes",
        "max_coalesced_bytes",
    ):
        for value in (True, 1.5, -1):
            with pytest.raises(ValueError, match="shm_" + name):
                PayloadMemoryPolicy(**{name: value})
    for kwargs in (
        {"coalesce": 1},
        {"compact_above_ratio": True},
        {"compact_above_ratio": float("nan")},
    ):
        with pytest.raises(ValueError):
            PayloadMemoryPolicy(**kwargs)


def test_descriptor_reducers_keep_nondefault_fields() -> None:
    sc = shm_coalesce
    spec = sc.optree.tree_structure({"image": 0, "label": "x"})
    flat = sc._FlatSkeleton([7, "label"], spec)
    descriptors = [
        sc._TensorSlot("torch.float64", 3, (2, 3), "group-a", True),
        sc._NdarraySlot("np:float64", 7, (2, 4), np.dtype("float64"), "group-b", False),
        sc._NumericListSlot("torch.int64", 2, 3, "group-c"),
        sc._BytesSlot(3, 5, "group-d"),
        sc._StructSlot(DCSample, flat),
        flat,
        sc._InlineTensorData(bytearray(8), torch.float64, (1,), True),
        sc.PayloadMemoryPolicy(
            min_item_bytes=17,
            min_new_allocation_bytes=1024,
            min_forward_bytes=512,
            coalesce=False,
            max_coalesced_bytes=4096,
            compact_above_ratio=2.5,
            compact_min_savings_bytes=31,
        ),
    ]
    for descriptor in descriptors:
        assert pickle.loads(pickle.dumps(descriptor)) == descriptor, type(descriptor)
    unfinished = sc._describe_buffer(torch.arange(3))
    tree = sc._FlatSkeleton([unfinished, "label"], spec)
    for value in (unfinished, tree, sc._StructSlot(DCSample, tree)):
        with pytest.raises(RuntimeError, match="before preparation finished"):
            pickle.dumps(value)


def test_mixed_numeric_list_does_not_count_towards_fresh_allocation() -> None:
    policy = PayloadMemoryPolicy(min_item_bytes=0, min_new_allocation_bytes=128)
    prepared = _prepare(
        {"mixed": [1, 2.5] * 8, "tokens": torch.arange(8)}, policy=policy
    )
    assert not prepared.buffers
    actual = _round_trip_resolved(prepared)[0].payload
    assert actual["mixed"] == [1, 2.5] * 8
    assert not actual["tokens"].is_shared()


def test_nonleaf_grad_tensor_keeps_torch_serialization_error() -> None:
    tensor = torch.arange(8, dtype=torch.float32, requires_grad=True) * 2
    prepared = _prepare(tensor)
    with pytest.raises(RuntimeError, match="non-leaf tensor"):
        _forking_round_trip(prepared)


def test_inline_empty_and_singleton_tensors_with_nonunit_strides() -> None:
    policy = PayloadMemoryPolicy()
    for size in (0, 1):
        source = torch.arange(2, dtype=torch.bfloat16)[::2][:size]
        for protocol in (4, 5):
            [actual] = _transport(source, policy=policy, protocol=protocol)
            torch.testing.assert_close(actual, source)
            assert not actual.is_shared()


def test_training_policies_after_coalesced_transport() -> None:
    """EOS loss masking works after SHM transport and lazy payload resolution."""
    tokens = torch.tensor([1, 10, 2, 1, 20, 2, 0])[:6]
    batch = SampleBatch(
        records=(SampleRecord(meta=_meta(0), payload={"input_ids": tokens}),),
    )
    coalesced = prepare_microbatch(
        [batch],
        PayloadMemoryPolicy(min_item_bytes=0, min_new_allocation_bytes=0),
    )
    [restored_batch] = pickle.loads(ForkingPickler.dumps(coalesced))
    assert isinstance(restored_batch.records[0].payload, LazyPayload)
    resolve_lazy_payloads([restored_batch])
    assert restored_batch.to_training(
        return_labels=True,
        eos_mask_loss=True,
        eos_token_id=2,
    )["labels"].tolist() == [[10, 2, -100, 20, 2]]


# ---------------------------------------------------------------------------
# Retained input ownership
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["numpy", "torch", "list", "bytes"])
def test_fresh_shared_payload_releases_old_owner(kind: str) -> None:
    source: Any = {
        "numpy": np.arange(32),
        "torch": torch.arange(64)[8:40],
        "list": list(range(32)),
        "bytes": b"owned input bytes",
    }[kind]
    records = _round_trip(_prepare(source))
    payload = records[0].payload
    assert isinstance(payload, shm_coalesce._ShmLeafPayload)
    owner = weakref.ref(next(iter(payload._buffers.values())))
    del payload

    shm_coalesce.own_shared_payloads(records)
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
        assert shm_coalesce._shared_numpy_storage(result) is None
    elif kind == "bytes":
        assert bytes(result) == source
    else:
        assert result == source


@pytest.mark.parametrize("protocol", [4, 5])
def test_private_tensor_stays_private_across_repeated_dispatch(protocol: int) -> None:
    source = torch.arange(20).share_memory_()
    records = [SampleRecord(_meta(0), source)]
    shm_coalesce.own_shared_payloads(records)
    for _ in range(3):
        previous = records[0].payload
        shm_coalesce.own_shared_payloads(records)
        assert records[0].payload is previous
        records = _round_trip(records, protocol=protocol)
        value = records[0].payload.resolve_payload()
        assert not value.is_shared()
        torch.testing.assert_close(value, source)


def test_coalesced_tensor_slots_copy_distinct_ranges_to_wire_bytes() -> None:
    first = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).requires_grad_()
    second = first.detach() + 20
    records = _round_trip(_prepare(first, second))
    shm_coalesce.own_shared_payloads(records)
    records = _round_trip(records)
    resolve_lazy_payloads(records)
    for record, expected in zip(records, (first, second), strict=True):
        actual = record.payload
        torch.testing.assert_close(actual, expected)
        assert actual.requires_grad == expected.requires_grad
        assert not actual.is_shared()


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("payload_form", ["root", "nested", "lazy"])
@pytest.mark.parametrize("for_process_queue", [False, True], ids=["local", "process"])
def test_input_ownership_copies_shared_values_in_opaque_sequences(
    container: type[list] | type[tuple], payload_form: str, for_process_queue: bool
) -> None:
    storage = torch.arange(128, dtype=torch.int32).share_memory_()
    array = shm_coalesce._shared_numpy_view(storage)[7:9]
    array.flags.writeable = False
    mixed = container((0, storage[2:4], {"nested": [None, array, True]}, 0))
    if payload_form == "lazy":
        records = _round_trip(
            _prepare({"other": torch.arange(4), "mixed": mixed}, torch.arange(4))
        )
        assert isinstance(records[0].payload, ShmLazyPayload)
        assert any(type(slot) is container for slot in records[0].payload._slots)
    else:
        payload = mixed if payload_form == "root" else {"mixed": mixed}
        records = [SampleRecord(_meta(0), payload)]

    shm_coalesce.own_shared_payloads(records, for_process_queue=for_process_queue)
    if for_process_queue:
        records = _round_trip(records)
        resolve_lazy_payloads(records)

    payload = records[0].payload
    result = payload if payload_form == "root" else payload["mixed"]
    assert type(result) is container
    assert result[0] == result[-1] == 0
    tensor = result[1]
    assert not tensor.is_shared()
    torch.testing.assert_close(tensor, torch.tensor([2, 3], dtype=torch.int32))
    nested = result[2]["nested"]
    assert nested[0] is None and nested[2] is True
    actual_array = nested[1]
    assert shm_coalesce._shared_numpy_storage(actual_array) is None
    assert not actual_array.flags.writeable
    np.testing.assert_array_equal(actual_array, [7, 8])


def test_input_ownership_preserves_opaque_cyclic_sequence() -> None:
    shared = torch.arange(8).share_memory_()
    payload: list[Any] = [0, None, shared[:1], 0]
    payload[1] = payload
    record = SampleRecord(_meta(0), payload)

    shm_coalesce.own_shared_payloads([record])

    assert record.payload is payload
    assert record.payload[1] is payload


@pytest.mark.parametrize("kind", ["numpy", "torch"])
def test_reused_storage_is_detached_and_leaf_copies_are_independent(kind: str) -> None:
    storage = torch.arange(32).share_memory_()
    source = storage if kind == "torch" else shm_coalesce._shared_numpy_view(storage)
    records = _round_trip(_prepare({"left": source[2:12], "right": source[6:16]}))
    assert any(key.startswith("reuse:") for key in records[0].payload._buffers)
    shm_coalesce.own_shared_payloads(records, for_process_queue=False)
    result = records[0].payload
    result["left"][4] = -999
    assert result["right"][0] == 6
    assert source[6] == 6


@pytest.mark.parametrize("kind", ["numpy", "torch"])
def test_materialized_strided_views_copy_only_logical_values(kind: str) -> None:
    storage = torch.arange(100).share_memory_()
    source = storage[3:24:3]
    if kind == "numpy":
        source = shm_coalesce._shared_numpy_view(storage)[24:3:-3]
        source.flags.writeable = False
    records = [SampleRecord(_meta(0), source)]
    shm_coalesce.own_shared_payloads(records, for_process_queue=False)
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
    records = [
        SampleRecord(_meta(0), {"grad": grad, "conjugate": complex_source.conj()})
    ]
    shm_coalesce.own_shared_payloads(records)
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
    shared = shm_coalesce._shared_numpy_view(
        torch.arange(20, dtype=torch.int32).share_memory_()
    )
    source = shared.view([("id", np.int32), ("count", np.int32)])
    source.flags.writeable = False
    records = _round_trip([SampleRecord(_meta(0), source)])
    assert shm_coalesce._shared_numpy_storage(records[0].payload) is not None
    shm_coalesce.own_shared_payloads(records)
    records = _round_trip(records)
    resolve_lazy_payloads(records)
    owned = records[0].payload
    np.testing.assert_array_equal(owned, source)
    assert not owned.flags.writeable
    assert shm_coalesce._shared_numpy_storage(owned) is None


@dataclasses.dataclass
class _Packet:
    values: Any
    note: str


def test_nested_structs_batches_and_readonly_arrays() -> None:
    array = np.arange(10)
    array.flags.writeable = False
    records = _round_trip(
        _prepare({"packet": _Packet((array, [1, 2, 3], b"abc"), "nested")})
    )
    meta = records[0].meta
    batch = SampleBatch(tuple(records))
    shm_coalesce.own_shared_payloads([batch])
    assert batch.records[0].meta is meta
    batch = _round_trip([batch])[0]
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
    private_record = SampleRecord(_meta(0), private)
    changed = SampleRecord(_meta(1), torch.arange(5).share_memory_())
    records = [changed, private_record] if changed_first else [private_record, changed]
    meta = private_record.meta
    shm_coalesce.own_shared_payloads(records)
    assert private_record.payload is private
    assert private_record.meta is meta
    assert isinstance(changed.payload, LazyPayload)


class _UnknownLazy(LazyPayload):
    def resolve_payload(self) -> Any:
        raise AssertionError("Unknown payloads must stay lazy")

    def payload_nbytes(self) -> int:
        return 0


@pytest.mark.parametrize("for_process_queue", [False, True])
def test_unsupported_and_unknown_lazy_payloads_are_unchanged(
    for_process_queue: bool,
) -> None:
    unsupported = torch.empty(3, device="meta")
    unknown = _UnknownLazy()
    records = [SampleRecord(_meta(0), unsupported), SampleRecord(_meta(1), unknown)]
    shm_coalesce.own_shared_payloads(records, for_process_queue=for_process_queue)
    assert records[0].payload is unsupported
    assert records[1].payload is unknown


def test_torch_absent_is_a_noop(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"array": np.arange(4)}
    records = [SampleRecord(_meta(0), payload)]
    monkeypatch.setattr(shm_coalesce, "_get_torch", lambda: None)
    shm_coalesce.own_shared_payloads(records, for_process_queue=False)
    assert records[0].payload is payload


def test_copy_failure_leaves_all_records_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = _round_trip(_prepare(np.arange(16), np.arange(16)))
    original = [record.payload for record in records]
    inline = shm_coalesce._inline_buffer
    calls = 0

    def fail_second_copy(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise MemoryError("injected ownership copy failure")
        return inline(*args, **kwargs)

    monkeypatch.setattr(shm_coalesce, "_inline_buffer", fail_second_copy)
    with pytest.raises(MemoryError, match="injected ownership copy failure"):
        shm_coalesce.own_shared_payloads(records)
    assert all(record.payload is before for record, before in zip(records, original))
