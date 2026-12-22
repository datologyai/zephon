# Copyright 2026 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Router and stateless rule for branches."""

from __future__ import annotations

from typing import Any, Callable

import pytest

from zephon._internal.branching import (
    Router,
    holding_violation,
    holds_records,
    record_local_violation,
)
from zephon._internal.graph import Graph
from zephon._internal.ops.batch import Batch
from zephon._internal.ops.ensure_mixture import EnsureMixture
from zephon._internal.ops.map_transform import MapBatchTransform, MapTransform
from zephon._internal.ops.pack_sequences import PackSequences
from zephon._internal.ops.shuffle_buffer import ShuffleBuffer
from zephon.ops.accumulators import (
    Accumulator,
    CountingAccumulator,
    PassthroughAccumulator,
)
from zephon.ops.base import BaseOp
from zephon.ops.traits import OpTraits


def _by_field(payload: Any) -> str:
    return payload["kind"]


def test_router_routes_by_payload_and_falls_back_to_default() -> None:
    router = Router(by=_by_field, branches=("text", "chat"), default="text")

    assert router.route({"kind": "chat"}) == "chat"
    assert router.route({"kind": "text"}) == "text"
    assert router.route({"kind": "image"}) == "text"


def test_router_index_points_into_its_branches() -> None:
    router = Router(by=_by_field, branches=("text", "chat"), default="text")

    assert router.index({"kind": "chat"}) == 1
    assert router.index({"kind": "image"}) == 0


def test_router_without_default_rejects_unknown_keys() -> None:
    router = Router(by=_by_field, branches=("text", "chat"))

    with pytest.raises(ValueError, match="returned 'image', which names no branch"):
        router.route({"kind": "image"})


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"branches": ()}, "at least one branch"),
        ({"branches": ("a", "a")}, "must be unique"),
        ({"branches": ("a",), "default": "b"}, "names no branch"),
    ],
)
def test_router_validates_its_branches(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Router(by=_by_field, **kwargs)


def test_router_identity_is_stable_and_hashable() -> None:
    first = Router(by=_by_field, branches=("a", "b"), default="b")
    second = Router(by=_by_field, branches=("a", "b"), default="b")
    reordered = Router(by=_by_field, branches=("b", "a"), default="b")

    assert first.identity() == second.identity()
    assert hash(first.identity()) == hash(second.identity())
    assert first.identity() != reordered.identity()
    assert first.identity()[:2] == (__name__, "_by_field")


def test_record_local_rule_accepts_record_local_ops_and_rejects_stateful_ones() -> None:
    graph = Graph()
    mapped = graph.add("map", MapTransform(lambda p: p))
    shuffled = graph.add("shuffle", ShuffleBuffer(buffer_size=4))

    assert record_local_violation(mapped) is None
    assert record_local_violation(shuffled) is not None


class _HoldingAccumulator(CountingAccumulator[Any]):
    """A subclass may hold records across batches, so branches reject it."""


def _broken_accumulator() -> Accumulator[Any]:
    raise RuntimeError("needs a runtime service")


class _Op(BaseOp):
    """An identity op with the given traits and accumulator."""

    def __init__(
        self,
        accumulator: Callable[[], Accumulator[Any]] = PassthroughAccumulator,
        **traits: Any,
    ) -> None:
        super().__init__()
        self._make_accumulator = accumulator
        self._traits = OpTraits(**{"preserves_cursor_order": True, **traits})

    def traits(self) -> OpTraits:
        return self._traits

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[Any]:
        return self._make_accumulator()

    def process_many(self, elems: list[Any]) -> list[Any]:
        return elems


@pytest.mark.parametrize(
    ("op", "reason"),
    [
        (_Op(), None),
        (_Op(accumulator=lambda: CountingAccumulator(max_batch=4)), None),
        (
            _Op(preserves_cursor_order=False),
            "it does not preserve cursor order (preserves_cursor_order=False)",
        ),
        (
            _Op(batch_shape_sensitive=True),
            "its output depends on batch shape (batch_shape_sensitive=True)",
        ),
        (
            _Op(requires_serial_state=True),
            "it keeps serial state across calls (requires_serial_state=True)",
        ),
        (
            _Op(accumulator=lambda: _HoldingAccumulator(max_batch=4)),
            "its accumulator _HoldingAccumulator may hold records across batches; "
            "branch ops need a CountingAccumulator or PassthroughAccumulator",
        ),
        (
            _Op(accumulator=_broken_accumulator),
            "its accumulator could not be built at plan time "
            "(RuntimeError('needs a runtime service'))",
        ),
        (
            MapBatchTransform(lambda batch: batch),
            "it outputs SampleBatch, and a branch merges single records",
        ),
        (
            _Op(accumulator=lambda: CountingAccumulator(max_batch=4, drop_last=True)),
            "its accumulator drops a partial batch at a flush (drop_last=True), "
            "and the runner flushes branch ops after every slice",
        ),
    ],
    ids=[
        "passthrough-accumulator",
        "counting-accumulator",
        "reorders",
        "batch-shape",
        "serial-state",
        "holding-accumulator",
        "accumulator-fails",
        "map-batch",
        "drop-last",
    ],
)
def test_record_local_rule_names_why_an_op_cannot_run_in_a_branch(
    op: BaseOp, reason: str | None
) -> None:
    node = Graph().add("op", op)

    assert record_local_violation(node) == reason


class _HoldsPerLane(CountingAccumulator[Any]):
    """Opts in to holding records at the end of a branch."""

    @property
    def _holds_per_lane(self) -> bool:
        return True


def _packer(**kwargs: Any) -> PackSequences:
    return PackSequences(10, num_bins=1, **kwargs)


def test_holds_records_for_pack_sequences_and_ops_that_opt_in() -> None:
    assert holds_records(_packer())
    assert holds_records(_packer(shuffle_strategy="random"))
    assert holds_records(_Op(accumulator=lambda: _HoldsPerLane(max_batch=4)))
    assert holds_records(_Op(), _HoldsPerLane(max_batch=4))
    assert not holds_records(_Op())
    assert not holds_records(_Op(accumulator=lambda: _HoldingAccumulator(max_batch=4)))
    assert not holds_records(_Op(accumulator=_broken_accumulator))
    assert not holds_records(ShuffleBuffer(buffer_size=4))


def test_only_pack_sequences_without_a_shuffle_opts_in_through_its_accumulator() -> (
    None
):
    def accumulator(op: BaseOp) -> Accumulator[Any]:
        return op.accumulator(deterministic=True, ctx={})

    assert accumulator(_packer())._holds_per_lane
    assert not accumulator(_packer(shuffle_strategy="length"))._holds_per_lane
    assert not PassthroughAccumulator()._holds_per_lane


_SHUFFLES = (
    "each batch pushed into it, and a branch pushes one record at a time; use "
    "shuffle_strategy=None"
)


@pytest.mark.parametrize(
    ("op", "reason"),
    [
        (_packer(), None),
        # What a holding op claims about cursor order does not matter: the
        # merge places its output, and the plan is not monotone.
        (
            _Op(
                accumulator=lambda: _HoldsPerLane(max_batch=4),
                preserves_cursor_order=False,
            ),
            None,
        ),
        (
            _packer(shuffle_strategy="random"),
            f"PackSequences with shuffle_strategy='random' reorders {_SHUFFLES}",
        ),
        (
            _packer(shuffle_strategy="length"),
            f"PackSequences with shuffle_strategy='length' reorders {_SHUFFLES}",
        ),
        (ShuffleBuffer(buffer_size=4), "ShuffleBuffer reorders records across groups"),
        (
            EnsureMixture(weight_by="samples"),
            "EnsureMixture reorders records across groups",
        ),
        (
            Batch(microbatch_size=4),
            "it outputs SampleBatch, and a branch merges single records",
        ),
        (
            MapBatchTransform(lambda batch: batch),
            "it outputs SampleBatch, and a branch merges single records",
        ),
        (
            _Op(
                accumulator=lambda: _HoldsPerLane(max_batch=4),
                requires_serial_state=True,
            ),
            "it keeps serial state across calls (requires_serial_state=True)",
        ),
        (
            _Op(accumulator=lambda: _HoldingAccumulator(max_batch=4)),
            "its accumulator _HoldingAccumulator does not set _holds_per_lane",
        ),
        (
            _Op(accumulator=_broken_accumulator),
            "its accumulator could not be built at plan time "
            "(RuntimeError('needs a runtime service'))",
        ),
    ],
    ids=[
        "pack-sequences",
        "opted-in",
        "random-shuffle",
        "length-shuffle",
        "shuffle-buffer",
        "ensure-mixture",
        "batch",
        "map-batch",
        "serial-state",
        "not-opted-in",
        "accumulator-fails",
    ],
)
def test_holding_rule_names_why_an_op_cannot_hold_records_in_a_branch(
    op: BaseOp, reason: str | None
) -> None:
    node = Graph().add("op", op)

    assert holding_violation(node) == reason
