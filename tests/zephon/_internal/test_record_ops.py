# Copyright 2026 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""The `Branch` builder, the `_RecordOps` base and the `_mutates_graph` decorator.

The record-level methods themselves are tested through `Pipeline` in
``tests/zephon/test_pipeline*.py`` and per op under ``tests/zephon/_internal/ops``.
"""

from __future__ import annotations

from typing import Any

import pytest

from zephon._internal.ops.decode_text import DecodeText
from zephon._internal.ops.map_transform import MapTransform
from zephon._internal.record_ops import Branch, _mutates_graph, _RecordOps


def _identity(payload: Any) -> Any:
    return payload


def test_branch_holds_the_op_its_method_builds() -> None:
    branch = Branch("text")

    assert branch.map_transform(_identity, placement="remote", parallelism=3) is branch
    (held,) = branch._held
    assert (held.name, held.placement, held.parallelism) == (
        "map_transform",
        "remote",
        3,
    )
    assert isinstance(held.op, MapTransform)


def test_branch_keeps_the_placement_a_method_forces() -> None:
    (held,) = Branch("text").decode_text()._held

    assert isinstance(held.op, DecodeText)
    assert held.placement == "local"


def test_branch_holds_its_ops_in_the_order_they_were_added() -> None:
    branch = Branch("chat").map_transform(_identity).expand_chat()

    assert branch.map_transform(_identity, parallelism=2) is branch
    assert [(op.name, op.parallelism) for op in branch._held] == [
        ("map_transform", None),
        ("expand_chat", None),
        ("map_transform", 2),
    ]


def test_branch_repr_names_its_ops_or_passthrough() -> None:
    branch = Branch("text")
    assert repr(branch) == "Branch('text', passthrough)"

    branch.decode_text()
    assert repr(branch) == "Branch('text', decode_text)"

    branch.map_transform(_identity)
    assert repr(branch) == "Branch('text', decode_text -> map_transform)"


def test_branch_offers_only_record_level_methods() -> None:
    for name in (
        "decode_text",
        "map_transform",
        "add_op",
        "tokenize",
        "expand_chat",
        "tokenize_chat",
    ):
        assert callable(getattr(Branch, name))
    for name in ("branch", "batch", "shuffle", "pack_flat", "ensure_mixture"):
        assert not hasattr(Branch, name)


def test_record_ops_leaves_plan_and_attach_to_subclasses() -> None:
    with pytest.raises(NotImplementedError):
        _RecordOps().decode_text()


def test_mutates_graph_invalidates_the_plan_before_the_method_runs() -> None:
    calls: list[str] = []

    class _Builder:
        def _invalidate_plan(self) -> None:
            calls.append("invalidate")

        @_mutates_graph
        def step(self, value: int) -> int:
            """Add a step."""
            calls.append(f"step {value}")
            return value

    assert _Builder().step(3) == 3
    assert calls == ["invalidate", "step 3"]
    # The structural plan-invalidation test looks for this mark.
    assert _Builder.step.__dict__["_mutates_graph"] is True
    assert (_Builder.step.__name__, _Builder.step.__doc__) == ("step", "Add a step.")
