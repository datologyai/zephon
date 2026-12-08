# Copyright 2026 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Tests for record-level pipeline builders and plan invalidation."""

import pytest

from zephon._internal.record_ops import _mutates_graph, _RecordOps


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
