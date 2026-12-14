"""Tests for cursor initialization and step-plan binding in scheduled work sources."""

import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any, Literal

import pytest

from zephon.io import Dataset, InMemoryShard
from zephon.types import SampleId
from zephon.work import (
    ConstantSchedule,
    MixtureSchedule,
    ScheduledMixtureWorkSource,
    StepMixturePlan,
    TokenEstimation,
    WorkChunk,
    WorkSource,
)
from zephon.work.curriculum import CompiledStepPlan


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


def test_independent_step_plans_bind_concurrently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = StepMixturePlan({"events": 1.0}, total_steps=1)
    dataset = Dataset.from_dict("events", {0: InMemoryShard([{"v": 1}])})
    sources = [
        ScheduledMixtureWorkSource([dataset], plan, chunk_size=1) for _ in range(2)
    ]
    compiling = Barrier(2, timeout=5)
    compile_plan = StepMixturePlan._compile

    def concurrent_compile(plan: StepMixturePlan, **layout: int) -> CompiledStepPlan:
        compiling.wait()
        return compile_plan(plan, **layout)

    monkeypatch.setattr(StepMixturePlan, "_compile", concurrent_compile)
    with ThreadPoolExecutor(max_workers=2) as threads:
        bindings = [
            threads.submit(
                source._bind_execution_layout,
                canonical_replicas=1,
                canonical_replicas_set=True,
                global_batch_size=1,
            )
            for source in sources
        ]
        for binding in bindings:
            binding.result()


def _make_dataset(name: str, n: int) -> Dataset:
    return Dataset.from_dict(
        name, {0: InMemoryShard([{"text": f"{name}-{i}"} for i in range(n)])}
    )


def _drain(lane: WorkSource) -> list[WorkChunk]:
    chunks: list[WorkChunk] = []
    while (chunk := lane.next_chunk()) is not None:
        chunks.append(chunk)
    return chunks


def _drawn(chunks: list[WorkChunk]) -> list[str]:
    return [
        name for chunk in chunks for name, ids in chunk.components.items() for _ in ids
    ]


def _counts(chunk: WorkChunk) -> dict[str, int]:
    return {name: len(ids) for name, ids in chunk.components.items() if ids}


def test_drop_leftovers_stops_with_zero_weight_records_unread(
    caplog: pytest.LogCaptureFixture,
) -> None:
    work = ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 100), _make_dataset("beta", 100)],
        MixtureSchedule(
            phases=[(0, {"alpha": 1, "beta": 1}), (2, {"alpha": 1, "beta": 0})]
        ),
        chunk_size=10,
        exhausted_policy="redistribute",
        leftover_policy="drop",
    ).clone_for_lane(0, 1)
    drawn = Counter(_drawn(_drain(work)))
    # Two shared rounds read 10 of beta; alpha then reads alone until dry.
    assert drawn == {"alpha": 100, "beta": 10}
    assert "beta: 90" in caplog.text


def test_drop_leftovers_still_raises_when_data_runs_out_mid_schedule() -> None:
    # alpha runs dry in round 2 while beta waits for round 100: dropping beta
    # would skip the rest of the schedule, not a few leftovers.
    work = ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 20), _make_dataset("beta", 100)],
        MixtureSchedule(
            phases=[(0, {"alpha": 1, "beta": 0}), (100, {"alpha": 1, "beta": 1})]
        ),
        chunk_size=10,
        exhausted_policy="redistribute",
        leftover_policy="drop",
    ).clone_for_lane(0, 1)
    with pytest.raises(
        ValueError, match="only drops records left once the schedule reached its final"
    ):
        work.next_chunk()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {"leftover_policy": "drain", "exhausted_policy": "redistribute"},
            "'error' or 'drop'",
        ),
        ({"leftover_policy": "drop", "exhausted_policy": "repeat"}, "only applies"),
    ],
)
def test_leftover_policy_is_validated(kwargs: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        ScheduledMixtureWorkSource(
            [_make_dataset("alpha", 100), _make_dataset("beta", 100)],
            MixtureSchedule({"alpha": 1, "beta": 1}),
            chunk_size=10,
            **kwargs,
        )


def test_estimated_tokens_size_phases_that_end_where_each_dataset_runs_dry() -> None:
    # Records cost their byte length under primer=1.0, so the estimate is exact.
    lengths = {"short": 20, "long": 100}
    datasets = [
        Dataset.from_dict(
            name,
            {
                shard: InMemoryShard(
                    [{"text": f"{i:06d}".ljust(n, "x")} for i in range(100)]
                )
                for shard in range(2)
            },
        )
        for name, n in lengths.items()
    ]

    def build(schedule: MixtureSchedule) -> ScheduledMixtureWorkSource:
        work = ScheduledMixtureWorkSource(
            datasets,
            schedule,
            chunk_size=10,
            exhausted_policy="redistribute",
            token_estimation=TokenEstimation(primer=1.0),
        )
        work.prime()
        return work

    tokens = build(MixtureSchedule({"short": 1, "long": 1})).estimated_tokens()
    assert tokens == {ds.name: float(ds.raw_bytes().sum()) for ds in datasets}
    schedule = MixtureSchedule(
        phases=[
            (0, {"short": 1, "long": 0}),
            (round(tokens["short"]), {"short": 0, "long": 1}),
        ],
        unit="token",
    )
    drawn = _drawn(_drain(build(schedule).clone_for_lane(0, 1)))
    # Sized right, each phase reads its own dataset in full: nothing is left
    # for the default leftover_policy="error" to raise on.
    assert drawn == ["short"] * 200 + ["long"] * 200


def test_estimated_tokens_needs_token_estimation() -> None:
    work = ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 10)], MixtureSchedule({"alpha": 1}), chunk_size=5
    )
    with pytest.raises(ValueError, match="needs a work source with token_estimation"):
        work.estimated_tokens()


def _uneven(name: str, lengths: list[int], rows: int) -> Dataset:
    return Dataset.from_dict(
        name,
        {
            shard: InMemoryShard(
                [{"text": f"{i:06d}".ljust(n, "x")} for i in range(rows)]
            )
            for shard, n in enumerate(lengths)
        },
    )


@pytest.mark.parametrize("lanes", [1, 4])
def test_estimate_sized_phases_hand_over_early_when_their_data_runs_out(
    lanes: int,
) -> None:
    # Shards differ in record length, so a phase planned from the mean record
    # cost ends a little before or after its dataset does.
    datasets = [
        _uneven("a", [10, 40, 25, 33, 18, 60, 22, 45], 300),
        _uneven("b", [60, 15, 35, 80, 28, 50], 400),
        _uneven("c", [30, 90, 12, 50, 70], 350),
    ]
    names = [ds.name for ds in datasets]

    def build(schedule: MixtureSchedule) -> ScheduledMixtureWorkSource:
        work = ScheduledMixtureWorkSource(
            datasets,
            schedule,
            chunk_size=64,
            exhausted_policy="redistribute",
            token_estimation=TokenEstimation(primer=1.0),
            leftover_policy="drop",
        )
        work.prime()
        return work

    tokens = build(MixtureSchedule(dict.fromkeys(names, 1))).estimated_tokens()
    starts = [0, round(tokens["a"]), round(tokens["a"] + tokens["b"])]
    schedule = MixtureSchedule(
        phases=[
            (start, {other: float(other == name) for other in names})
            for start, name in zip(starts, names)
        ],
        unit="token",
    )
    drawn: Counter[str] = Counter()
    for lane in range(lanes):
        drawn.update(_drawn(_drain(build(schedule).clone_for_lane(lane, lanes))))
    held = {ds.name: int(ds.counts().sum()) for ds in datasets}
    # Every phase runs; only a phase that ended late leaves a few records.
    assert drawn["c"] == held["c"]
    assert all(held[name] - drawn[name] <= 0.02 * held[name] for name in names)


def test_token_phase_starts_early_when_its_datasets_run_dry() -> None:
    datasets = [_uneven("short", [20, 20], 100), _uneven("long", [100, 100], 100)]
    work = ScheduledMixtureWorkSource(
        datasets,
        MixtureSchedule(
            # 1% past where short runs dry: nothing has a positive weight there.
            phases=[(0, {"short": 1, "long": 0}), (4_040, {"short": 0, "long": 1})],
            unit="token",
        ),
        chunk_size=10,
        exhausted_policy="redistribute",
        token_estimation=TokenEstimation(primer=1.0),
    )
    work.prime()
    drawn = _drawn(_drain(work.clone_for_lane(0, 1)))
    assert drawn == ["short"] * 200 + ["long"] * 200


def test_resume_reproduces_a_phase_that_starts_early_mid_round() -> None:
    def build() -> ScheduledMixtureWorkSource:
        work = ScheduledMixtureWorkSource(
            [_uneven("short", [20, 35], 50), _uneven("long", [100, 60], 50)],
            MixtureSchedule(
                phases=[(0, {"short": 1, "long": 0}), (3_000, {"short": 0, "long": 1})],
                unit="token",
            ),
            chunk_size=8,
            exhausted_policy="redistribute",
            token_estimation=TokenEstimation(primer=1.0),
        )
        work.prime()
        return work

    def ids(chunk: WorkChunk | None) -> list[str]:
        assert chunk is not None
        return [
            f"{n}{i}" for n, sample_ids in chunk.components.items() for i in sample_ids
        ]

    full = [ids(chunk) for chunk in _drain(build().clone_for_lane(1, 4))]
    for cut in range(1, len(full)):
        lane = build().clone_for_lane(1, 4)
        head = [ids(lane.next_chunk()) for _ in range(cut)]
        resumed = build().clone_for_lane(1, 4)
        resumed.load_state_dict(lane.state_dict())
        assert head + [ids(chunk) for chunk in _drain(resumed)] == full


def _strand_beta(**kwargs: Any) -> ScheduledMixtureWorkSource:
    # beta keeps 90 records at weight 0 once the schedule reaches round 2.
    return ScheduledMixtureWorkSource(
        [_make_dataset("alpha", 100), _make_dataset("beta", 100)],
        MixtureSchedule(
            phases=[(0, {"alpha": 1, "beta": 1}), (2, {"alpha": 1, "beta": 0})]
        ),
        chunk_size=10,
        exhausted_policy="redistribute",
        **kwargs,
    )


def _mid_run_state(**kwargs: Any) -> dict[str, Any]:
    lane = _strand_beta(**kwargs).clone_for_lane(0, 1)
    for _ in range(3):
        lane.next_chunk()
    return lane.state_dict()


@pytest.mark.parametrize(
    ("restored", "drop_key", "drained"),
    [
        # Two shared rounds and one alpha round ran before the checkpoint.
        ({}, False, {"alpha": 80}),
        ({"leftover_policy": "error"}, False, "contradict the checkpoint"),
        # Checkpoints from before the field resume as "error".
        ({}, True, "at weight 0 with records left"),
    ],
)
def test_resume_takes_leftover_policy_from_the_checkpoint(
    restored: dict[str, Any], drop_key: bool, drained: Any
) -> None:
    state = _mid_run_state(leftover_policy="drop")
    if drop_key:
        del state["leftover_policy"]
    resumed = _strand_beta(**restored).clone_for_lane(0, 1)
    if isinstance(drained, dict):
        resumed.load_state_dict(state)
        assert Counter(_drawn(_drain(resumed))) == drained
        return
    with pytest.raises((RuntimeError, ValueError), match=drained):
        resumed.load_state_dict(state)
        _drain(resumed)


# Record length of each shard: token phases sized from the mean record cost
# end a little before or after their dataset does.
_GRADE_SHARDS = {
    "a": ([10, 40, 25, 33, 18, 60, 22, 45], 30),
    "b": ([60, 15, 35, 80, 28, 50], 40),
    "c": ([30, 90, 12, 50, 70], 35),
}


def _grades() -> list[Dataset]:
    return [_uneven(name, *shards) for name, shards in _GRADE_SHARDS.items()]


def _one_hot(lead: str, trickle: float = 0.0) -> dict[str, float]:
    return {name: 1.0 if name == lead else trickle for name in ("a", "b", "c")}


_TOKEN_OPTIONS: dict[str, Any] = {
    "leftover_policy": "drop",
    "token_estimation": TokenEstimation(primer=1.0),
}


def _curriculum(name: str, lanes: int) -> tuple[MixtureSchedule, dict[str, Any]]:
    """A three-phase curriculum; all but "rounds_trickle" leave records unread."""
    # Round positions count rounds of chunk_size * lanes records.
    a_ends, b_ends = (records // (8 * lanes) for records in (200, 440))
    if name == "rounds":
        phases = [(0, _one_hot("a")), (a_ends, _one_hot("b")), (b_ends, _one_hot("c"))]
        return MixtureSchedule(phases=phases), {"leftover_policy": "drop"}
    if name == "rounds_trickle":
        phases = [
            (0, _one_hot("a", 0.02)),
            (a_ends, _one_hot("b", 0.02)),
            (b_ends, _one_hot("c", 0.02)),
        ]
        return MixtureSchedule(phases=phases), {}
    if name == "tokens":
        breakpoints = [0, 5_000, 12_000]
    else:
        # The first phase runs dry before its boundary and hands over early.
        assert name == "tokens_early_handover"
        breakpoints = [0, 9_500, 16_000]
    phases = [(at, _one_hot(lead)) for at, lead in zip(breakpoints, "abc")]
    return MixtureSchedule(phases=phases, unit="token"), _TOKEN_OPTIONS


_CURRICULA = ["rounds", "rounds_trickle", "tokens", "tokens_early_handover"]


def _build(
    curriculum: str,
    order: Literal["schedule", "shuffled"],
    lanes: int = 1,
    **kwargs: Any,
) -> ScheduledMixtureWorkSource:
    schedule, options = _curriculum(curriculum, lanes)
    work = ScheduledMixtureWorkSource(
        _grades(),
        schedule,
        chunk_size=8,
        exhausted_policy="redistribute",
        order=order,
        **options,
        **kwargs,
    )
    work.prime()
    return work


def _reads(
    work: ScheduledMixtureWorkSource, lanes: int
) -> Counter[tuple[str, SampleId]]:
    reads: Counter[tuple[str, SampleId]] = Counter()
    for lane in range(lanes):
        for chunk in _drain(work.clone_for_lane(lane, lanes)):
            for name, ids in chunk.components.items():
                reads.update((name, tuple(i)) for i in ids)
    return reads


@pytest.mark.parametrize("curriculum", _CURRICULA)
@pytest.mark.parametrize("lanes", [1, 3, 8])
@pytest.mark.parametrize(
    "knobs",
    [
        {},
        {"seed": 11, "shuffle_within_shard": True},
        {"seed": 3, "shuffle_block_size": 7},
        {"seed": 5, "shuffle_block_size": "global"},
        {"lane_assignment": "modulo"},
    ],
)
def test_shuffled_order_reads_exactly_what_the_schedule_reads(
    curriculum: str, lanes: int, knobs: dict[str, Any]
) -> None:
    scheduled = _reads(_build(curriculum, "schedule", lanes, **knobs), lanes)
    shuffled = _reads(_build(curriculum, "shuffled", lanes, **knobs), lanes)
    assert shuffled == scheduled
    assert max(shuffled.values()) == 1
    held = sum(int(ds.counts().sum()) for ds in _grades())
    if curriculum == "rounds_trickle":
        assert shuffled.total() == held
    else:
        # The comparison is only meaningful if records are left unread.
        assert shuffled.total() < held


@pytest.mark.parametrize("curriculum", ["rounds", "tokens"])
# A block shuffle spreads what is read over shards of different costs.
@pytest.mark.parametrize("block", [None, 7, "global"])
def test_shuffled_order_mixes_evenly_over_the_whole_run(
    curriculum: str, block: int | str | None
) -> None:
    # Weights are records in a sample schedule and tokens in a token one;
    # primer=1.0 makes a record cost its length.
    def size(name: str, sample_id: SampleId) -> int:
        return 1 if curriculum == "rounds" else _GRADE_SHARDS[name][0][sample_id[1]]

    def shares(chunks: list[WorkChunk]) -> dict[str, float]:
        drawn = Counter[str]()
        for chunk in chunks:
            for name, ids in chunk.components.items():
                drawn[name] += sum(size(name, i) for i in ids)
        return {name: n / drawn.total() for name, n in drawn.items()}

    work = _build(curriculum, "shuffled", seed=5, shuffle_block_size=block)
    chunks = _drain(work.clone_for_lane(0, 1))
    tenth = len(chunks) // 10
    overall = shares(chunks)
    for start in range(0, 10 * tenth, tenth):
        assert shares(chunks[start : start + tenth]) == pytest.approx(overall, abs=0.06)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"order": "random"}, "order must be 'schedule' or 'shuffled'"),
        (
            {
                "order": "shuffled",
                "exhausted_policy": {
                    "a": "redistribute",
                    "b": "stop",
                    "c": "redistribute",
                },
            },
            r"every dataset needs exhausted_policy='redistribute'; \['b'\]",
        ),
    ],
)
def test_shuffled_order_is_validated(kwargs: dict[str, Any], match: str) -> None:
    options = {"exhausted_policy": "redistribute", **kwargs}
    with pytest.raises(ValueError, match=match):
        ScheduledMixtureWorkSource(
            _grades(), _curriculum("rounds", 1)[0], chunk_size=8, **options
        )


@pytest.mark.parametrize("curriculum", ["rounds", "tokens"])
def test_shuffled_resume_reproduces_the_rest_of_the_run(curriculum: str) -> None:
    def ids(chunk: WorkChunk | None) -> list[str]:
        assert chunk is not None
        return [
            f"{n}{i}" for n, sample_ids in chunk.components.items() for i in sample_ids
        ]

    def lane() -> WorkSource:
        return _build(curriculum, "shuffled", 3).clone_for_lane(1, 3)

    full = [ids(chunk) for chunk in _drain(lane())]
    for cut in range(1, len(full), 3):
        written = lane()
        head = [ids(written.next_chunk()) for _ in range(cut)]
        resumed = lane()
        resumed.load_state_dict(written.state_dict())
        assert head + [ids(chunk) for chunk in _drain(resumed)] == full


@pytest.mark.parametrize(
    ("written", "restored"), [("schedule", "shuffled"), ("shuffled", "schedule")]
)
def test_resume_rejects_the_other_order(
    written: Literal["schedule", "shuffled"], restored: Literal["schedule", "shuffled"]
) -> None:
    lane = _build("rounds", written).clone_for_lane(0, 1)
    lane.next_chunk()
    resumed = _build("rounds", restored).clone_for_lane(0, 1)
    with pytest.raises(RuntimeError, match=f"written with order='{written}'"):
        resumed.load_state_dict(lane.state_dict())


@pytest.mark.parametrize("curriculum", ["rounds", "tokens"])
def test_shuffled_checkpoint_before_the_first_chunk_carries_the_plan(
    curriculum: str,
) -> None:
    work = _build(curriculum, "shuffled")
    state = work.clone_for_lane(0, 1).state_dict()
    assert state["schedule_state"]["reads"] == work.planned_reads(1)
    # A restore primes nothing and plans nothing: the checkpoint carries both.
    schedule, options = _curriculum(curriculum, 1)
    unprimed = ScheduledMixtureWorkSource(
        _grades(),
        schedule,
        chunk_size=8,
        exhausted_policy="redistribute",
        order="shuffled",
        **options,
    )
    resumed = unprimed.clone_for_lane(0, 1)
    resumed.load_state_dict(state)
    assert Counter(_drawn(_drain(resumed))) == Counter(
        _drawn(_drain(_build(curriculum, "schedule").clone_for_lane(0, 1)))
    )


@pytest.mark.parametrize(
    ("shuffled_state", "match"),
    [
        ({"reads": None, "tokens": None}, "invalid checkpoint shuffled reads"),
        (
            {"reads": {"a": -1, "b": 0, "c": 0}, "tokens": None},
            "invalid checkpoint shuffled reads",
        ),
        (
            {"reads": {"a": 1, "b": 0, "c": 0}, "tokens": {"a": 1.0}},
            "invalid checkpoint shuffled tokens",
        ),
    ],
)
def test_shuffled_resume_rejects_invalid_plans(
    shuffled_state: dict[str, Any], match: str
) -> None:
    lane = _build("rounds", "shuffled").clone_for_lane(0, 1)
    lane.next_chunk()
    state = lane.state_dict()
    state["schedule_state"] = shuffled_state
    with pytest.raises(RuntimeError, match=match):
        _build("rounds", "shuffled").clone_for_lane(0, 1).load_state_dict(state)


@pytest.mark.parametrize("curriculum", _CURRICULA)
@pytest.mark.parametrize("lanes", [1, 4, 8])
def test_planned_reads_counts_what_the_curriculum_reads(
    curriculum: str, lanes: int
) -> None:
    work = _build(curriculum, "schedule", lanes)
    assert work.planned_reads(lanes) == Counter(
        name for name, _ in _reads(work, lanes).elements()
    )


def test_both_orders_log_the_same_plan(caplog: pytest.LogCaptureFixture) -> None:
    def logged(order: Literal["schedule", "shuffled"]) -> list[str]:
        caplog.clear()
        with caplog.at_level("INFO", logger="zephon.work.scheduled_mixture"):
            _build("tokens", order, 2).clone_for_lane(1, 2).next_chunk()
        return [
            r.getMessage() for r in caplog.records if "schedule reads" in r.getMessage()
        ]

    plan = logged("schedule")
    assert len(plan) == 1 and "canonical_replicas=2" in plan[0]
    assert logged("shuffled") == plan


def test_planned_reads_needs_a_source_that_runs_out() -> None:
    work = ScheduledMixtureWorkSource(
        _grades(), _curriculum("rounds", 1)[0], chunk_size=8, exhausted_policy="stop"
    )
    with pytest.raises(ValueError, match="exhausted_policy='redistribute'"):
        work.planned_reads(1)


def test_both_orders_fail_before_reading_when_the_schedule_would() -> None:
    # Under the default leftover_policy="error", a stranded dataset fails the
    # curriculum, so it fails its control too, both before their first chunk.
    def failure(order: Literal["schedule", "shuffled"]) -> str:
        work = ScheduledMixtureWorkSource(
            _grades(),
            _curriculum("rounds", 1)[0],
            chunk_size=8,
            exhausted_policy="redistribute",
            order=order,
        )
        with pytest.raises(ValueError) as raised:
            work.clone_for_lane(0, 1).next_chunk()
        return str(raised.value)

    message = failure("schedule")
    assert "fails before reading any data" in message
    assert "at weight 0 with records left" in message
    assert failure("shuffled") == message
