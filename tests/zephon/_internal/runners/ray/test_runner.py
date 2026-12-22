"""Tests for the Ray runner: resource ownership and branch points."""

import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

from tests.zephon._internal.runners._branch_helpers import (
    _AB_NAMES,
    _AFTER_OPS,
    _CHAINED_KINDS,
    _CHAINED_SHAPE,
    _CLOSE_LANES,
    _HOLDING_OPS,
    _VIA,
    _WINDOW_NAMES,
    _ab_inputs,
    _ab_stage,
    _assert_window_names,
    _branch_rec,
    _branch_recs,
    _branched_stage,
    _chained_paths,
    _chained_stage,
    _close_lanes_inputs,
    _close_lanes_reference,
    _close_lanes_stage,
    _closed,
    _closers,
    _failing_midway_stage,
    _failing_stage,
    _held_chain_inputs,
    _held_chain_stage,
    _held_record_list,
    _held_reference_stage,
    _mark,
    _names,
    _Nothing,
    _paths,
    _records,
    _remember_contexts,
    _shape,
    _split_stages,
    _Stray,
    _Twice,
    _unreleased,
    _window_inputs,
    _window_stages,
)
from tests.zephon._internal.runners._helpers import (
    _ctx_services,
    _mk_record,
    _mk_records,
    _resource_stage,
    _ResourceOp,
)
from zephon._internal.engine import Engine
from zephon._internal.graph import Stage
from zephon._internal.ops.map_transform import MapTransform
from zephon._internal.runners.branching import BRANCH_TAG
from zephon._internal.runners.concurrent import (
    RunnerResult,
    WorkerCrashed,
    _BranchPoint,
)
from zephon.types import SampleRecord

pytest.importorskip("ray")

from zephon._internal.runners.ray.runner import RemoteStageRunner

pytestmark = pytest.mark.requires_ray


@pytest.mark.parametrize("hard", [False, True])
def test_close_releases_driver_resources_and_rejects_reuse(
    tmp_path: Path, hard: bool
) -> None:
    runner = RemoteStageRunner(
        _resource_stage(_ResourceOp(tmp_path)),
        _ctx_services(),
        max_workers=1,
        stage_output_mode="stream_items",
    )
    assert list(tmp_path.glob("*.live"))
    runner.close(hard=hard)
    runner.close(hard=hard)
    assert not list(tmp_path.glob("*.live"))
    assert len(list(tmp_path.glob("*.closed"))) == 1
    with pytest.raises(RuntimeError, match="Stage runner is closed"):
        runner.run_one(_mk_record(1))
    with pytest.raises(RuntimeError, match="Stage runner is closed"):
        list(runner.run(_mk_records([1])))


# ---------------------------------------------------------------------------
# Branch points
# ---------------------------------------------------------------------------

MakeRemote = Callable[..., RemoteStageRunner]


@pytest.fixture
def remote() -> Iterator[MakeRemote]:
    """Build Ray runners for branched stages, and close them afterwards."""
    built: list[RemoteStageRunner] = []

    def make(stage: Stage, **kwargs: Any) -> RemoteStageRunner:
        kwargs.setdefault("stage_output_mode", "stream_items")
        kwargs.setdefault("deterministic", True)
        kwargs.setdefault("queue_capacity", 2)
        runner = RemoteStageRunner(stage, _ctx_services(), max_workers=4, **kwargs)
        built.append(runner)
        return runner

    yield make
    for runner in built:
        runner.close()


def test_ray_runner_runs_each_record_through_only_its_branch_in_input_order(
    remote: MakeRemote, monkeypatch: pytest.MonkeyPatch
) -> None:
    # U's actors tag each record with its branch; the tags come back from Ray
    # with the records, and U's pump routes on them.
    stage = _branched_stage(
        {"text": _mark("text"), "chat": _mark("chat", max_batch=1), "image": None},
        u=_mark("u", max_batch=3),
        j=_mark("j", max_batch=1),
    )
    runner = remote(stage)
    tags: list[int] = []
    route = runner._route

    def spy(point: Any, items: Sequence[SampleRecord], context: Any) -> None:
        tags.extend(record.meta.tags[BRANCH_TAG] for record in items)
        route(point, items, context)

    monkeypatch.setattr(runner, "_route", spy)
    kinds = ["text", "chat", "image", "text", "chat", "text", "image", "chat"]

    out = list(runner.run(iter(_branch_recs(kinds))))

    assert _paths(out) == [(i, _VIA[kind]) for i, kind in enumerate(kinds)]
    index = {"text": 0, "chat": 1, "image": 2}
    assert tags == [index[kind] for kind in kinds]
    assert all(BRANCH_TAG not in record.meta.tags for record in out)


@pytest.mark.parametrize("deterministic", [True, False])
def test_ray_runner_rebuilds_slices_cut_into_batches_that_finish_out_of_order(
    remote: MakeRemote, deterministic: bool
) -> None:
    # One batch of U is one group, and U waits for all eight records. Each
    # branch op cuts its slice into batches of one over three actors, and
    # earlier records take longer, so later batches finish first.
    stage = _branched_stage(
        {
            "text": _mark("text", max_batch=1, slow_first=True),
            "chat": _mark("chat", max_batch=1, slow_first=True),
            "image": None,
        },
        u=_mark("u", max_batch=8, whole_batches=True),
        j=_mark("j"),
        parallelism=3,
    )
    kinds = ["text", "chat", "text", "image", "text", "chat", "chat", "text"]

    out = list(
        remote(stage, deterministic=deterministic).run(iter(_branch_recs(kinds)))
    )

    assert _paths(out) == [(i, _VIA[kind]) for i, kind in enumerate(kinds)]


def test_ray_runner_without_determinism_closes_a_group_its_branch_op_emptied(
    remote: MakeRemote,
) -> None:
    stage = _branched_stage({"text": _Nothing(), "chat": _mark("chat")})

    out = list(
        remote(stage, deterministic=False).run(iter(_branch_recs(["text", "chat"] * 2)))
    )

    assert sorted(_paths(out)) == [(1, ("u", "chat")), (3, ("u", "chat"))]


def test_ray_runner_keeps_drops_and_children_of_a_branch_in_input_order(
    remote: MakeRemote,
) -> None:
    stage = _branched_stage({"text": _mark("text", drop=2), "chat": _Twice()})

    out = list(remote(stage).run(iter(_branch_recs(["text", "chat"] * 2))))

    assert _shape(out) == [
        (0, ()),
        (1, (0,)),
        (1, (1,)),
        ("tombstone", 2),
        (3, (0,)),
        (3, (1,)),
    ]


def test_ray_runner_sends_each_sentinel_once_after_every_branch_op_saw_it(
    remote: MakeRemote, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _branched_stage(
        {"text": _mark("text"), "chat": _mark("chat"), "image": None},
        u=_mark("u", max_batch=1),
    )
    runner = remote(stage)
    heard: list[tuple[str, tuple[Any, ...]]] = []
    take_slice = runner._take_slice

    def spy(state: Any, piece: Any, context: Any) -> Any:
        for record in piece.records:
            if record.meta.is_sentinel and not record.meta.tombstone:
                heard.append((state.node.name, *_shape([record])))
        return take_slice(state, piece, context)

    monkeypatch.setattr(runner, "_take_slice", spy)
    dropped = SampleRecord(
        meta=_branch_rec(2, "text").meta.with_tombstone(), payload={}
    )
    inputs = [
        _branch_rec(0, "text"),
        Engine._make_flush_sentinel(0, boundary_cid=1),
        _branch_rec(1, "chat"),
        dropped,
        Engine._make_source_exhausted_sentinel(0, 0),
        _branch_rec(3, "image"),
    ]

    out = list(runner.run(iter(inputs)))

    assert _shape(out) == [
        (0, ()),
        ("flush",),
        (1, ()),
        ("tombstone", 2),
        ("eod",),
        (3, ()),
    ]
    assert sorted(heard) == [
        ("chat", ("eod",)),
        ("chat", ("flush",)),
        ("text", ("eod",)),
        ("text", ("flush",)),
    ]


def test_ray_runner_routes_records_that_u_tagged_in_an_earlier_stage(
    remote: MakeRemote,
) -> None:
    # U's actors tag its records; the tags come back from Ray with the
    # records and carry them into the next stage, which routes on them.
    first, second = _split_stages()

    tagged = list(
        remote(first, stage_output_mode="microbatches").run(
            iter(_branch_recs(["chat", "text", "text"]))
        )
    )
    tags = [record.meta.tags[BRANCH_TAG] for record in _records(tagged)]
    assert tags == [1, 0, 0]

    out = list(remote(second).run(iter(tagged)))

    assert _paths(out) == [
        (0, ("u", "j")),
        (1, ("u", "text", "j")),
        (2, ("u", "text", "j")),
    ]
    assert all(BRANCH_TAG not in record.meta.tags for record in out)


def test_ray_runner_runs_a_branch_point_whose_branches_are_all_passthrough(
    remote: MakeRemote,
) -> None:
    stage = _branched_stage({"text": None, "chat": None}, j=_mark("j", max_batch=1))

    out = list(remote(stage).run(iter(_branch_recs(["chat", "text"]))))

    assert _paths(out) == [(0, ("u", "j")), (1, ("u", "j"))]


def test_ray_runner_routes_a_stage_whose_branches_are_all_passthrough(
    remote: MakeRemote,
) -> None:
    # U ran in an earlier stage and the merge ends this one, so no op runs
    # here, but the records still go through the branch point.
    first, second = _split_stages(j=False, text=False)
    tagged = list(
        remote(first, stage_output_mode="microbatches").run(
            iter(_branch_recs(["chat", "text"]))
        )
    )

    out = list(remote(second).run(iter(tagged)))

    assert _paths(out) == [(0, ("u",)), (1, ("u",))]
    assert all(BRANCH_TAG not in record.meta.tags for record in out)


def test_ray_runner_drops_open_groups_when_a_branch_op_fails(
    remote: MakeRemote,
) -> None:
    runner = remote(_failing_stage())

    with pytest.raises(WorkerCrashed, match="branch op failed"):
        list(runner.run(iter(_branch_recs(["text", "chat"]))))

    (point,) = runner._points
    assert point.aggregator.open_groups == 0


@pytest.mark.parametrize("deterministic", [True, False])
def test_ray_runner_runs_each_branch_s_ops_in_order(
    remote: MakeRemote, deterministic: bool
) -> None:
    # Two actors per branch op keep actor startup short.
    out = list(
        remote(_chained_stage(parallelism=2), deterministic=deterministic).run(
            iter(_branch_recs(_CHAINED_KINDS))
        )
    )

    if deterministic:
        assert _shape(out) == _CHAINED_SHAPE
        assert _paths(r for r in out if not r.meta.tombstone) == _chained_paths()
    else:
        assert sorted(_shape(out), key=repr) == sorted(_CHAINED_SHAPE, key=repr)
        data = [r for r in out if not r.meta.tombstone]
        assert sorted(_paths(data)) == _chained_paths()


def test_ray_runner_passes_each_sentinel_through_every_op_of_a_branch(
    remote: MakeRemote, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage = _branched_stage(
        {"text": [_mark("text1"), _mark("text2")], "chat": None},
        u=_mark("u", max_batch=1),
    )
    runner = remote(stage)
    heard: list[tuple[str, tuple[Any, ...]]] = []
    take_slice = runner._take_slice

    def spy(state: Any, piece: Any, context: Any) -> Any:
        for record in piece.records:
            if record.meta.is_sentinel and not record.meta.tombstone:
                heard.append((state.node.name, *_shape([record])))
        return take_slice(state, piece, context)

    monkeypatch.setattr(runner, "_take_slice", spy)
    inputs = [
        _branch_rec(0, "text"),
        Engine._make_flush_sentinel(0, boundary_cid=1),
        _branch_rec(1, "chat"),
        Engine._make_source_exhausted_sentinel(0, 0),
        _branch_rec(2, "text"),
    ]

    out = list(runner.run(iter(inputs)))

    assert _shape(out) == [(0, ()), ("flush",), (1, ()), ("eod",), (2, ())]
    assert _paths(r for r in out if not r.meta.is_sentinel) == [
        (0, ("u", "text1", "text2")),
        (1, ("u",)),
        (2, ("u", "text1", "text2")),
    ]
    assert sorted(heard) == [
        ("text_0", ("eod",)),
        ("text_0", ("flush",)),
        ("text_1", ("eod",)),
        ("text_1", ("flush",)),
    ]


def test_ray_runner_drops_open_groups_when_a_later_op_of_a_branch_fails(
    remote: MakeRemote,
) -> None:
    runner = remote(_failing_stage(chained=True))

    with pytest.raises(WorkerCrashed, match="branch op failed"):
        list(runner.run(iter(_branch_recs(["text", "chat"]))))

    (point,) = runner._points
    assert point.aggregator.open_groups == 0


def test_ray_runner_lets_go_of_a_group_an_op_failed_partway_through(
    remote: MakeRemote,
) -> None:
    runner = remote(_failing_midway_stage())

    with pytest.raises(WorkerCrashed, match="branch op failed"):
        list(runner.run(iter(_branch_recs(["text"] * 4))))

    (point,) = runner._points
    assert point.aggregator.open_groups == 0
    assert _unreleased(point) == {}


class _TouchWhenParked(dict[int, RunnerResult]):
    """An op's pending results, which touch ``path`` when an actor's is parked."""

    def __init__(self, path: Path) -> None:
        super().__init__()
        self._path = path

    def __setitem__(self, seq: int, result: RunnerResult) -> None:
        super().__setitem__(seq, result)
        if result.from_worker:
            self._path.touch()


def test_ray_runner_stops_its_pumps_when_a_batch_fails_ahead_of_finished_ones(
    remote: MakeRemote, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The branch op's later batches finish while its first one waits, then
    # fails. They wait in pending_results for a seq that never comes, and
    # this runner counts them in flight until they are forwarded, so the
    # op's pump must let them go once the run has failed, or it never stops.
    parked = tmp_path / "parked"

    def fail_on_zero_last(payload: dict[str, Any]) -> dict[str, Any]:
        # The actors run on this machine and see the file the pump touches.
        if payload["id"] == 0:
            deadline = time.monotonic() + 30
            while not parked.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            raise ValueError("branch op failed on record 0")
        return {**payload, "path": (*payload["path"], "text")}

    stage = _branched_stage(
        {"text": MapTransform(fail_on_zero_last, max_batch=1), "chat": None},
        u=_mark("u", max_batch=1),
        parallelism=2,
    )
    runner = remote(stage)
    contexts = _remember_contexts(runner, monkeypatch)
    (branch_op,) = [state for state in runner.ops if state.in_branch]
    branch_op.pending_results = _TouchWhenParked(parked)

    with pytest.raises(WorkerCrashed, match="branch op failed on record 0"):
        list(runner.run(iter(_branch_recs(["text"] * 6))))

    assert parked.exists(), "no later result was parked behind record 0"
    (context,) = contexts
    assert not any(pump.is_alive() for pump in context.pumps)


def test_ray_runner_runs_a_branched_stage_again_after_the_router_failed(
    remote: MakeRemote,
) -> None:
    # The router fails in U's actor. The next run gets new actors, a new
    # aggregator, and the same queue for J, which the merge feeds.
    stage = _branched_stage(
        {"text": _mark("text"), "chat": None}, j=_mark("j", max_batch=1)
    )
    runner = remote(stage)

    with pytest.raises(WorkerCrashed, match="the router of split0 failed on record"):
        list(runner.run(iter(_branch_recs(["text", "video"]))))
    (point,) = runner._points
    assert point.aggregator.open_groups == 0

    out = list(runner.run(iter(_branch_recs(["text", "chat"]))))

    assert _paths(out) == [(0, ("u", "text", "j")), (1, ("u", "j"))]


@pytest.mark.timeout(60)
def test_ray_runner_drops_open_groups_when_a_pump_raises(
    remote: MakeRemote,
) -> None:
    # The branch op's result is not record-local, so the merge raises on the
    # op's pump, which then sends no stop and never acks that result.
    runner = remote(
        _branched_stage({"text": _Stray(), "chat": None}, u=_mark("u", max_batch=1))
    )

    with pytest.raises(RuntimeError, match="branch ops must be record-local"):
        list(runner.run(iter(_branch_recs(["text", "text"]))))

    (point,) = runner._points
    assert point.aggregator.open_groups == 0

    # The branch op still gets the next run's stop, and waits for nothing
    # left over from the failed run before it passes the stop on.
    out = list(runner.run(iter(_branch_recs(["chat", "chat"]))))

    assert _paths(out) == [(0, ("u",)), (1, ("u",))]


@pytest.mark.timeout(120)
def test_ray_runner_keeps_records_in_order_when_one_rare_branch_is_slow(
    remote: MakeRemote,
) -> None:
    # Queues of one: U waits on the rare branch whenever it routes there,
    # while the common branch races ahead and its parts wait in the merge.
    def slow(payload: dict[str, Any]) -> dict[str, Any]:
        time.sleep(0.02)
        return {**payload, "path": (*payload["path"], "rare")}

    stage = _branched_stage(
        {"common": _mark("common", max_batch=1), "rare": MapTransform(slow)},
        u=_mark("u", max_batch=4),
        j=_mark("j", max_batch=1),
    )
    kinds = ["rare" if i % 50 == 7 else "common" for i in range(200)]

    out = list(remote(stage, queue_capacity=1).run(iter(_branch_recs(kinds))))

    assert _paths(out) == [(i, ("u", kind, "j")) for i, kind in enumerate(kinds)]


@pytest.mark.timeout(120)
@pytest.mark.parametrize("flush", [False, True], ids=["end", "flush"])
def test_ray_runner_puts_a_held_record_where_the_input_that_released_it_was(
    remote: MakeRemote, flush: bool
) -> None:
    out = list(remote(_ab_stage()).run(iter(_ab_inputs(flush=flush))))

    assert _names(out) == _AB_NAMES + (["F"] if flush else [])


@pytest.mark.timeout(120)
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("holding", list(_HOLDING_OPS))
def test_ray_runner_runs_a_branch_that_holds_records_as_one_op_would(
    remote: MakeRemote, holding: str, deterministic: bool
) -> None:
    make = _HOLDING_OPS[holding]
    reference = remote(_held_reference_stage(make()))
    expected = list(reference.run(iter(_held_chain_inputs())))
    runner = remote(
        _held_chain_stage(make(), parallelism=3), deterministic=deterministic
    )

    out = list(runner.run(iter(_held_chain_inputs())))

    if deterministic:
        assert _held_record_list(out) == _held_record_list(expected)
    else:
        assert _closed(out) == _closed(expected)
    (point,) = runner._points
    assert point.aggregator.open_groups == 0
    assert _unreleased(point) == {}


@pytest.mark.timeout(120)
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("after", list(_AFTER_OPS))
def test_ray_runner_runs_the_ops_after_a_holding_op_as_one_chain_would(
    remote: MakeRemote, after: str, deterministic: bool
) -> None:
    make, then = _HOLDING_OPS["pack"], _AFTER_OPS[after]
    reference = remote(_held_reference_stage(make(), after=then()))
    expected = list(reference.run(iter(_held_chain_inputs())))
    runner = remote(
        _held_chain_stage(make(), after=then(), parallelism=3),
        deterministic=deterministic,
    )

    out = list(runner.run(iter(_held_chain_inputs())))

    if deterministic:
        assert _held_record_list(out) == _held_record_list(expected)
    else:
        assert _closers(out) == _closers(expected)
    (point,) = runner._points
    assert point.aggregator.open_groups == 0
    assert _unreleased(point) == {}


@pytest.mark.timeout(120)
def test_ray_runner_runs_a_close_flush_from_several_lanes_in_input_order(
    remote: MakeRemote,
) -> None:
    # With batches of two, lane 1's two packs would fill one before lane 0's
    # pack, which waits for the flush, unless each lane's run is flushed apart.
    expected = list(remote(_close_lanes_reference(2)).run(iter(_close_lanes_inputs())))
    runner = remote(_close_lanes_stage(2, parallelism=2))

    out = list(runner.run(iter(_close_lanes_inputs())))

    assert [record.meta.lane_id for record in out] == _CLOSE_LANES
    assert _held_record_list(out) == _held_record_list(expected)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("children", [False, True], ids=["last", "children-after"])
@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize("algorithm", list(_WINDOW_NAMES))
def test_ray_runner_sends_out_what_a_branch_holds_before_a_flush_and_at_the_end(
    remote: MakeRemote,
    monkeypatch: pytest.MonkeyPatch,
    algorithm: str,
    deterministic: bool,
    children: bool,
) -> None:
    # One group open at a time, and b0 and b5 are slow.
    monkeypatch.setattr(_BranchPoint, "window", lambda self: 1)
    first, second = _window_stages(algorithm, children=children)
    tagged = remote(first, stage_output_mode="microbatches").run(iter(_window_inputs()))

    out = list(remote(second, deterministic=deterministic).run(tagged))

    _assert_window_names(
        _names(out), algorithm, deterministic=deterministic, children=children
    )
