"""Tests for deferred cursor initialization in scheduled work sources."""

import math
from pathlib import Path

import pytest

from zephon.io import Dataset
from zephon.work import ConstantSchedule, MixtureSchedule, ScheduledMixtureWorkSource


def test_total_samples_initializes_repeat_schedule_on_demand(tmp_path: Path) -> None:
    root = tmp_path / "events"
    ds = Dataset.from_path("events", str(root))
    source = ScheduledMixtureWorkSource(
        [ds],
        MixtureSchedule({"events": ConstantSchedule(1.0)}),
        chunk_size=1,
        exhausted_policy="repeat",
        max_repeats=None,
        stop_after_passes=None,
    )
    with pytest.raises(FileNotFoundError):
        _ = source.total_samples
    root.mkdir()
    (root / "records.jsonl").write_text('{"v":1}\n')
    assert source.total_samples == math.inf
