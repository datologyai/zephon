# Copyright 2026 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""End-to-end runs of ``Pipeline.branch()`` on each runner.

Ray (``runner="remote"``) starts actors for every run, which takes seconds, so
it runs a few cases of each test, marked ``requires_ray``: CI runs them in its
Ray job, not in the integration shards.

The rows mix texts, chats and images. Texts go through a map that drops some
of them. Chats go through a map that counts answers, or through
``expand_chat()``, which gives a chat one child per answer and drops a chat
with none. Images name no branch, so ``default=`` sends them to a passthrough
branch, which has no op. Some tests give each branch a chain of ops instead,
such as a map, ``expand_chat()`` and another map for chats.
"""

import json
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import cloudpickle
import pytest

import tests.helpers.holding
from tests.helpers.holding import ApplyTo, Children, Combine, PassOthers, branch_op
from tests.helpers.tokenizers import write_wordlevel_tokenizer
from zephon import Pipeline
from zephon.io import Dataset, InMemoryShard
from zephon.pipeline import Branch
from zephon.types import SampleBatch, SampleRecord
from zephon.work.static_mixture import StaticMixtureWorkSource

pytestmark = pytest.mark.integration

# Ray's workers cannot import this module, which pytest loads from its own
# directory, so the ops defined here travel to them by value.
cloudpickle.register_pickle_by_value(sys.modules[__name__])
cloudpickle.register_pickle_by_value(tests.helpers.holding)

RUNNERS = ["inline", "threads", "process"]
WITH_RAY = [*RUNNERS, pytest.param("remote", marks=pytest.mark.requires_ray)]

_ROWS = 96
_SHARDS = 4
# Each chat's roles, and the children expand_chat() gives it: how many
# messages each child holds, and its lineage under the chat's cursor. A chat
# with one answer keeps its own cursor; a chat with none is dropped.
_CHATS: tuple[tuple[tuple[str, ...], tuple[tuple[int, tuple[int, ...]], ...]], ...] = (
    (("user", "assistant"), ((2, ()),)),
    (("user", "assistant") * 2, ((2, (0,)), (4, (1,)))),
    (("assistant", "user"), ()),
)
_CHILDREN = dict(_CHATS)
_PREFETCHES = {"no-prefetch": (0, 0), "prefetch": (4, 16)}
_PREFETCH = pytest.mark.parametrize(
    "prefetch", list(_PREFETCHES.values()), ids=list(_PREFETCHES)
)
# A record as its id, message count and lineage.
Summary = list[tuple[int, int, tuple[int, ...]]]


def _runner_and_prefetch(*lanes: int) -> pytest.MarkDecorator:
    """Parametrize ``runner`` and ``prefetch``, and ``lanes`` if any are given.

    The process runner starts worker processes for each run, which takes
    seconds on CI. In the largest matrices it runs with prefetch and the most
    lanes only; the other runners run every combination.
    """
    most_lanes = max(lanes, default=None)
    cases = []
    for runner in RUNNERS:
        for lane_count in lanes or (None,):
            for name, prefetch in _PREFETCHES.items():
                if runner == "process" and (
                    name != "prefetch" or lane_count != most_lanes
                ):
                    continue
                if lane_count is None:
                    cases.append(pytest.param(runner, prefetch, id=f"{runner}-{name}"))
                else:
                    cases.append(
                        pytest.param(
                            runner,
                            lane_count,
                            prefetch,
                            id=f"{runner}-{lane_count}-{name}",
                        )
                    )
    names = ("runner", "lanes", "prefetch") if lanes else ("runner", "prefetch")
    return pytest.mark.parametrize(names, cases)


def _chat(i: int, roles: tuple[str, ...]) -> dict[str, Any]:
    messages = [{"role": r, "content": f"{i}.{j}"} for j, r in enumerate(roles)]
    return {"id": i, "messages": messages}


def _rows(start: int = 0, count: int = _ROWS) -> list[dict[str, Any]]:
    """A chat, a text, then a text or an image, over and over."""
    rows: list[dict[str, Any]] = []
    for i in range(start, start + count):
        if i % 3 == 0:
            rows.append(_chat(i, _CHATS[i // 3 % len(_CHATS)][0]))
        elif i % 6 == 5:
            rows.append({"id": i, "image": f"image {i}"})
        else:
            rows.append({"id": i, "text": f"text {i}"})
    return rows


def _route(payload: Any) -> str:
    """Name the row's kind; ``image`` names no branch."""
    if "messages" in payload:
        return "chat"
    return "text" if "text" in payload else "image"


def _prepare(payload: Any) -> Any:
    """Drop some rows and change the kind of others, before the branches.

    Every sixteenth row is dropped, so tombstones reach the branch point. Two
    more rows in sixteen change kind: a text becomes a chat and an image
    becomes a text, so a record must take the branch of what this map gave.
    """
    i = payload["id"]
    if i % 16 == 5:
        return None
    if i % 16 == 7 and "text" in payload:
        return _chat(i, _CHATS[0][0])
    if i % 16 == 7 and "image" in payload:
        return {"id": i, "text": f"image {i} as text"}
    return payload


def _shout(payload: Any) -> Any:
    """Upper-case a text, and drop every tenth one."""
    if payload["id"] % 10 == 4:
        return None
    return {**payload, "text": payload["text"].upper()}


def _count_answers(payload: Any) -> Any:
    """Count a chat's answers, and drop a chat that ends unanswered."""
    roles = [message["role"] for message in payload["messages"]]
    if roles[-1] != "assistant":
        return None
    return {**payload, "answers": roles.count("assistant")}


def _either(payload: Any) -> Any:
    """One map that does what the branches do."""
    kind = _route(payload)
    if kind == "text":
        return _shout(payload)
    return _count_answers(payload) if kind == "chat" else payload


def _seen_by_j(payload: Any) -> Any:
    return {**payload, "j": True}


def _unchanged(payload: Any) -> Any:
    return payload


def _fail_on_40(payload: Any) -> Any:
    if payload["id"] == 40:
        raise ValueError("branch op failed on record 40")
    return payload


def _rare(payload: Any) -> str:
    """Send one row in 32 to the rare branch."""
    return "rare" if payload["id"] % 32 == 7 else "common"


def _slow(payload: Any) -> Any:
    time.sleep(0.005)
    return {**payload, "rare": True}


def _common_or_slow(payload: Any) -> Any:
    """One map that does what the rare and common branches do."""
    return _slow(payload) if _rare(payload) == "rare" else _seen_by_j(payload)


def _exclaim(payload: Any) -> Any:
    return {**payload, "text": payload["text"] + "!"}


def _pair_answers(payload: Any) -> Any:
    return {**payload, "pairs": payload["answers"] // 2}


def _either_then(payload: Any) -> Any:
    """One map that does what the second op of each branch does."""
    kind = _route(payload)
    if kind == "text":
        return _exclaim(payload)
    return _pair_answers(payload) if kind == "chat" else payload


def _seen(payload: Any) -> Any:
    return {**payload, "seen": True}


def _count_messages(payload: Any) -> Any:
    return {**payload, "count": len(payload["messages"])}


def _prepared_rows() -> list[dict[str, Any]]:
    """The rows as ``_prepare`` leaves them."""
    return [row for row in map(_prepare, _rows()) if row is not None]


def _expected(rows: Iterable[dict[str, Any]]) -> Summary:
    """What ``_expanded`` gives for ``rows``, as ``_summary`` puts it."""
    records: Summary = []
    for row in rows:
        kind = _route(row)
        if kind == "chat":
            roles = tuple(message["role"] for message in row["messages"])
            records.extend((row["id"], n, lineage) for n, lineage in _CHILDREN[roles])
        elif kind == "image" or _shout(row) is not None:
            records.append((row["id"], 0, ()))
    return sorted(records)


def _dataset(jsonl: bool, tmp_path: Path) -> Dataset:
    shards = [_rows()[s::_SHARDS] for s in range(_SHARDS)]
    if not jsonl:
        return Dataset.from_dict(
            "mixed", {s: InMemoryShard(rows) for s, rows in enumerate(shards)}
        )
    root = tmp_path / "mixed"
    root.mkdir(exist_ok=True)
    for s, rows in enumerate(shards):
        lines = "".join(json.dumps(row) + "\n" for row in rows)
        (root / f"shard-{s}.jsonl").write_text(lines, encoding="utf-8")
    return Dataset.from_path("mixed", str(root), fmt="jsonl")


def _options(
    pipe: Pipeline, runner: str, lanes: int, prefetch: tuple[int, int]
) -> Pipeline:
    stage_prefetch, final_prefetch = prefetch
    return pipe.options(
        runner=runner,
        deterministic=True,
        canonical_replicas=lanes,
        max_workers=4,
        default_stage_prefetch=stage_prefetch,
        prefetch_batches=final_prefetch,
    )


def _pipeline(
    runner: str,
    tmp_path: Path,
    *,
    u: str = "map",
    lanes: int = 2,
    prefetch: tuple[int, int] = (0, 0),
    endless: bool = False,
) -> Pipeline:
    """Return a pipeline up to the op before the branches (U).

    U is the fetch from memory or, for "fetch-jsonl", from JSONL files,
    ``decode_text()`` on JSONL files, or ``_prepare``. A fetch takes four rows
    at a time, so later work is still pending while the first records come
    out. An endless source starts over each time it runs out.
    """
    work = StaticMixtureWorkSource(
        [_dataset(u in ("decode", "fetch-jsonl"), tmp_path)],
        {"mixed": 1.0},
        chunk_size=4,
        seed=3,
        shuffle_shards=False,
        shuffle_within_shard=False,
        exhausted_policy="repeat" if endless else None,
    )
    pipe = Pipeline(work).fetch(max_batch=4)
    if u == "decode":
        pipe.decode_text()
    elif u.startswith("map"):
        # The fetch runs "local"; a "local" U stays in its stage.
        placement = "local" if u == "map-then-new-stage" else "auto"
        pipe.map_transform(_prepare, placement=placement)
    return _options(pipe, runner, lanes, prefetch)


def _branch(
    pipe: Pipeline, chat: Callable[[Branch], Branch], *, placement: str = "auto"
) -> Pipeline:
    """Add the branches; a placement other than U's starts a stage at them.

    The planner gives every branch op the placement that one of them asks for.
    """
    return pipe.branch(
        _route,
        {
            "text": lambda b: b.map_transform(_shout, placement=placement),
            "chat": chat,
            "other": lambda b: b,
        },
        default="other",
    )


def _expanded(pipe: Pipeline) -> Pipeline:
    """Branches whose chat side gives children."""
    return _branch(pipe, lambda b: b.expand_chat())


def _chained(pipe: Pipeline) -> Pipeline:
    """Branches of several ops whose chat side gives children.

    Texts are shouted, which drops some, then exclaimed, so the second op
    takes a tombstone for each one the first dropped. Chats are marked, give
    a child per answer, and each child counts its messages. ``_expected``
    describes what comes out, as it does for ``_expanded``.
    """
    return pipe.branch(
        _route,
        {
            "text": lambda b: b.map_transform(_shout).map_transform(_exclaim),
            "chat": lambda b: (
                b.map_transform(_seen).expand_chat().map_transform(_count_messages)
            ),
            "other": lambda b: b,
        },
        default="other",
    )


_BRANCHES = {"one-op": _expanded, "chained": _chained}


def _finish(pipe: Pipeline, after: str) -> Pipeline:
    """Add the ops after the branches: a map, a shuffle, or a map and batch()."""
    if after == "shuffle":
        # Shuffle does not keep cursor order, so the engine sends a flush
        # sentinel through the branches every two chunks.
        return pipe.shuffle(seed=7).options(flush_every_k_chunks=2)
    pipe.map_transform(_seen_by_j)
    if after == "batch":
        # batch() starts a stage after the merge.
        pipe.batch(4, drop_last=False)
    return pipe


def _records(item: Any) -> tuple[SampleRecord, ...]:
    if isinstance(item, SampleBatch):
        return item.records
    assert isinstance(item, SampleRecord)
    return (item,)


def _identity(item: Any) -> tuple[Any, ...]:
    """Each record's cursor and payload; a batch gives one pair per record."""
    return tuple((r.meta.as_cursor_key(), r.payload) for r in _records(item))


def _identities(pipe: Pipeline) -> list[tuple[Any, ...]]:
    return [_identity(item) for item in pipe]


def _summary(identities: list[tuple[Any, ...]]) -> Summary:
    """Each record as its id, message count and lineage, sorted.

    A cursor key is (chunk, offset, lineage, sample id).
    """
    return sorted(
        (payload["id"], len(payload.get("messages", ())), key[2])
        for identity in identities
        for key, payload in identity
    )


@contextmanager
def _iterating(pipe: Pipeline) -> Iterator[Iterator[Any]]:
    """Iterate ``pipe``, and close the iterator on the way out."""
    iterator = iter(pipe)
    close = getattr(iterator, "close", None)
    # Without close(), stopping a run early would silently do nothing.
    assert callable(close), f"{type(iterator).__name__} has no close()"
    try:
        yield iterator
    finally:
        close()


def _run(
    pipe: Pipeline, checkpoint_at: int | None = None
) -> tuple[list[tuple[Any, ...]], Any]:
    """Run ``pipe`` to the end, taking a checkpoint after ``checkpoint_at`` items."""
    items: list[tuple[Any, ...]] = []
    checkpoint: Any = None
    with _iterating(pipe) as iterator:
        for item in iterator:
            items.append(_identity(item))
            if len(items) == checkpoint_at:
                checkpoint = pipe.checkpoint()
    if checkpoint_at is not None:
        assert checkpoint is not None, f"the run gave fewer than {checkpoint_at} items"
    return items, checkpoint


def _cut(records: int, after: str, fraction: float, lanes: int) -> int:
    """Return an item count about ``fraction`` through, where lanes are even.

    ``batch(4)`` gives at least a quarter as many items as there are records.
    """
    items = records // 4 if after == "batch" else records
    return int(items * fraction) // lanes * lanes


def _oldest_in_flight(checkpoint: Any) -> dict[int, int | None]:
    """Each lane's oldest chunk still in flight; older ones were released.

    A chunk is released once each of its records was delivered or dropped.
    Runners admit chunks ahead by different amounts, so only the oldest
    one is the same on every runner.
    """
    return {
        int(lane): min(chunks, default=None)
        for lane, chunks in checkpoint["inflight"].items()
    }


@_runner_and_prefetch(1, 4)
@pytest.mark.parametrize(
    "u",
    [
        "fetch",
        "decode",
        "map",
        # The branch ops run in the next stage, so the branch each record
        # takes is the one U's stage gave it.
        "map-then-new-stage",
        # U is "auto", so it leaves the fetch's stage for the branch ops'.
        "map-joins-branches",
    ],
)
@pytest.mark.parametrize("after", ["map", "shuffle", "batch"])
def test_branches_match_one_if_else_map(
    runner: str,
    u: str,
    lanes: int,
    prefetch: tuple[int, int],
    after: str,
    tmp_path: Path,
) -> None:
    _check_like_one_if_else_map(runner, u, lanes, prefetch, after, tmp_path)


@pytest.mark.requires_ray
@pytest.mark.parametrize(
    ("u", "after"),
    [
        # U runs in the branch ops' stage.
        ("map-joins-branches", "shuffle"),
        # U ends an earlier stage, whose tags the next one routes on, and the
        # stage after the merge is Ray's too.
        ("map-then-new-stage", "batch"),
    ],
)
def test_branches_on_ray_match_one_if_else_map(
    u: str, after: str, tmp_path: Path
) -> None:
    _check_like_one_if_else_map(
        "remote", u, 4, _PREFETCHES["prefetch"], after, tmp_path
    )


def _check_like_one_if_else_map(
    runner: str,
    u: str,
    lanes: int,
    prefetch: tuple[int, int],
    after: str,
    tmp_path: Path,
) -> None:
    """Check that the branches give what one map doing their work gives."""

    def build(with_branches: bool, *, use_runner: str = runner) -> Pipeline:
        pipe = _pipeline(use_runner, tmp_path, u=u, lanes=lanes, prefetch=prefetch)
        if with_branches:
            placement = "branches" if u.startswith("map-") else "auto"
            _branch(
                pipe, lambda b: b.map_transform(_count_answers), placement=placement
            )
        else:
            pipe.map_transform(_either)
        return _finish(pipe, after)

    rows = _prepared_rows() if u.startswith("map") else _rows()
    kept = [row["id"] for row in rows if _either(row) is not None]
    # Only a shuffle waits for flush sentinels, and for tombstones before it
    # releases a chunk; before a map, chunks go in cursor order.
    cut = _cut(len(kept), after, 0.5, lanes) if after == "shuffle" else None

    branched, with_branches = _run(build(with_branches=True), cut)
    # Deterministic reference output and oldest-in-flight watermark are
    # runner-independent; computing the unbranched reference inline avoids
    # spawning a second set of process workers per case.
    chained, without = _run(build(with_branches=False, use_runner="inline"), cut)

    assert branched == chained
    assert [record_id for record_id, _, _ in _summary(branched)] == kept
    if after == "shuffle":
        # Halfway through, the branches have released the same chunks as the
        # map: every tombstone and every flush came through them.
        assert _oldest_in_flight(with_branches) == _oldest_in_flight(without)


@pytest.mark.parametrize(
    ("runner", "after"),
    [
        *(
            pytest.param(runner, after, id=f"{after}-{runner}")
            for after in ("map", "shuffle", "batch")
            for runner in RUNNERS
        ),
        pytest.param(
            "remote", "shuffle", id="shuffle-remote", marks=pytest.mark.requires_ray
        ),
    ],
)
def test_branch_chains_match_one_if_else_chain(
    runner: str, after: str, tmp_path: Path
) -> None:
    def build(with_branches: bool, *, use_runner: str = runner) -> Pipeline:
        pipe = _pipeline(use_runner, tmp_path, prefetch=_PREFETCHES["prefetch"])
        if with_branches:
            pipe.branch(
                _route,
                {
                    "text": lambda b: b.map_transform(_shout).map_transform(_exclaim),
                    "chat": lambda b: b.map_transform(_count_answers).map_transform(
                        _pair_answers
                    ),
                    "other": lambda b: b,
                },
                default="other",
            )
        else:
            pipe.map_transform(_either).map_transform(_either_then)
        return _finish(pipe, after)

    rows = _prepared_rows()
    kept = [row["id"] for row in rows if _either(row) is not None]
    cut = _cut(len(kept), after, 0.5, 2) if after == "shuffle" else None

    branched, with_branches = _run(build(with_branches=True), cut)
    chained, without = _run(build(with_branches=False, use_runner="inline"), cut)

    assert branched == chained
    assert [record_id for record_id, _, _ in _summary(branched)] == kept
    if after == "shuffle":
        assert _oldest_in_flight(with_branches) == _oldest_in_flight(without)


@_runner_and_prefetch()
@pytest.mark.parametrize("after", ["map", "shuffle", "batch"])
@pytest.mark.parametrize(
    ("fraction", "ahead"),
    [
        pytest.param(0.25, 0, id="quarter"),
        pytest.param(
            0.5,
            1,
            id="half-one-lane-ahead",
            # Expected: the lanes have given different numbers of items.
            marks=pytest.mark.filterwarnings(
                "ignore:.*Checkpoint taken mid-window:RuntimeWarning"
            ),
        ),
        pytest.param(0.75, 0, id="three-quarters"),
    ],
)
def test_branches_resume_from_a_checkpoint(
    runner: str,
    after: str,
    fraction: float,
    ahead: int,
    prefetch: tuple[int, int],
    tmp_path: Path,
) -> None:
    _check_resume(runner, after, fraction, ahead, prefetch, tmp_path)


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize("after", ["map", "shuffle", "batch"])
def test_branch_chains_resume_from_a_checkpoint(
    runner: str, after: str, tmp_path: Path
) -> None:
    _check_resume(
        runner, after, 0.5, 0, _PREFETCHES["prefetch"], tmp_path, add=_chained
    )


@pytest.mark.requires_ray
@pytest.mark.parametrize("branches", list(_BRANCHES))
def test_branches_on_ray_resume_from_a_checkpoint(
    branches: str, tmp_path: Path
) -> None:
    _check_resume(
        "remote",
        "shuffle",
        0.25,
        0,
        _PREFETCHES["prefetch"],
        tmp_path,
        add=_BRANCHES[branches],
    )


def _check_resume(
    runner: str,
    after: str,
    fraction: float,
    ahead: int,
    prefetch: tuple[int, int],
    tmp_path: Path,
    *,
    add: Callable[[Pipeline], Pipeline] = _expanded,
) -> None:
    """Check that a run restored from a checkpoint gives the rest of the run.

    ``add`` adds the branches.
    """

    def build() -> Pipeline:
        pipe = _pipeline(runner, tmp_path, prefetch=prefetch)
        return _finish(add(pipe), after)

    expected = _expected(_prepared_rows())
    cut = _cut(len(expected), after, fraction, 2) + ahead
    baseline, checkpoint = _run(build(), cut)
    # Each chat's children, with the lineage expand_chat() gave them.
    assert _summary(baseline) == expected

    resumed = build()
    resumed.restore(checkpoint)

    assert _identities(resumed) == baseline[cut:]


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize(
    ("ranks", "branches"), [(2, "one-op"), (4, "one-op"), (2, "chained")]
)
def test_branches_continue_on_more_ranks(
    runner: str, ranks: int, branches: str, tmp_path: Path
) -> None:
    add = _BRANCHES[branches]

    def build(*, use_runner: str = runner, **options: Any) -> Pipeline:
        pipe = _finish(add(_pipeline(use_runner, tmp_path, lanes=4)), "map")
        return pipe.options(**options)

    def by_lane(*runs: Iterable[Any]) -> dict[int, list[tuple[Any, ...]]]:
        lanes: dict[int, list[tuple[Any, ...]]] = defaultdict(list)
        for run in runs:
            for item in run:
                (record,) = _records(item)
                lanes[int(record.meta.lane_id)].append(_identity(record))
        return dict(lanes)

    baseline = by_lane(build(use_runner="inline"))
    # Six records from each of the four lanes, then a checkpoint.
    pipe = build()
    with _iterating(pipe) as iterator:
        prefix = [next(iterator) for _ in range(24)]
        checkpoint = pipe.checkpoint()

    resumed: list[list[Any]] = []
    per_rank = 4 // ranks
    for rank in range(ranks):
        pipe = build(
            world_size=ranks,
            global_rank=rank,
            dp_degree=ranks,
            dp_group_id=rank,
            aggregate_dir=str(tmp_path / "aggregate"),
        )
        pipe.restore(checkpoint)
        items = list(pipe)
        # The default mapping gives each rank a contiguous block of lanes.
        lanes = {int(r.meta.lane_id) for item in items for r in _records(item)}
        assert lanes == set(range(rank * per_rank, (rank + 1) * per_rank))
        resumed.append(items)

    # Each lane runs on one rank, so its records keep their order.
    assert by_lane(prefix, *resumed) == baseline


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize("lanes", [1, 2])
@_PREFETCH
def test_branches_pass_on_that_a_source_ran_out(
    runner: str, lanes: int, prefetch: tuple[int, int]
) -> None:
    short, long = _rows(0, 16), _rows(1000, 64)
    work = StaticMixtureWorkSource(
        [
            Dataset.from_dict("short", {0: InMemoryShard(short)}),
            Dataset.from_dict("long", {0: InMemoryShard(long)}),
        ],
        {"short": 0.5, "long": 0.5},
        chunk_size=4,
        # When "short" runs out, its share goes to "long", and the source
        # sends a notice that it ran out.
        exhausted_policy="redistribute",
        shuffle_shards=False,
        seed=0,
    )
    pipe = _expanded(Pipeline(work).fetch(max_batch=4))
    # Holding the mix at half and half, this keeps "long" back until the
    # notice that "short" ran out reaches it through the branches.
    pipe.ensure_mixture(
        weight_by="samples",
        mixture={"short": 0.5, "long": 0.5},
        max_buffer_size=None,
    )
    # A flush every four chunks gives strict mixing room to keep every record.
    _options(pipe, runner, lanes, prefetch).options(flush_every_k_chunks=4)

    assert _summary(_identities(pipe)) == _expected(short + long)


@pytest.mark.parametrize("runner", WITH_RAY)
@_PREFETCH
@pytest.mark.timeout(60)
def test_a_failing_branch_op_ends_the_run(
    runner: str, prefetch: tuple[int, int], tmp_path: Path
) -> None:
    def build(text_op: Callable[[Any], Any], *, use_runner: str = runner) -> Pipeline:
        pipe = _pipeline(use_runner, tmp_path, u="fetch", prefetch=prefetch)
        return pipe.branch(
            _route,
            {"text": lambda b: b.map_transform(text_op), "chat": lambda b: b},
            default="chat",
        )

    expected = _identities(build(_unchanged, use_runner="inline"))
    delivered: list[tuple[Any, ...]] = []

    # Runners report the op's error in their own way; the message survives.
    with pytest.raises(Exception, match="branch op failed on record 40"):
        with _iterating(build(_fail_on_40)) as iterator:
            for item in iterator:
                delivered.append(_identity(item))
    # Whatever came out before the error is what a run without it gives.
    assert delivered == expected[: len(delivered)]


@pytest.mark.parametrize("runner", WITH_RAY)
@_PREFETCH
# Ray starts thirteen actors for each of the two runs, two at a time on the
# test cluster: half a minute.
@pytest.mark.timeout(120)
def test_closing_a_branched_run_early_stops_it(
    runner: str, prefetch: tuple[int, int], tmp_path: Path
) -> None:
    def build() -> Pipeline:
        pipe = _pipeline(runner, tmp_path, u="fetch", prefetch=prefetch, endless=True)
        return _expanded(pipe)

    with _iterating(build()) as iterator:
        first = [_identity(next(iterator)) for _ in range(3)]

    # The source never runs out, so only close() can have ended the run.
    with pytest.raises(StopIteration):
        next(iterator)
    with _iterating(build()) as again:
        assert [_identity(next(again)) for _ in range(3)] == first


@pytest.mark.parametrize("runner", WITH_RAY)
def test_branches_without_determinism_give_every_record_once(
    runner: str, tmp_path: Path
) -> None:
    pipe = _expanded(_pipeline(runner, tmp_path, lanes=4, prefetch=(4, 16)))
    pipe.options(deterministic=False)

    assert _summary(_identities(pipe)) == _expected(_prepared_rows())


@pytest.mark.parametrize("runner", WITH_RAY)
@pytest.mark.timeout(60)
def test_a_slow_rare_branch_holds_up_nothing_with_queues_of_one(
    runner: str, tmp_path: Path
) -> None:
    def build(with_branches: bool, *, use_runner: str = runner) -> Pipeline:
        pipe = _pipeline(use_runner, tmp_path, u="fetch").options(
            op_queue_capacity=1, max_workers=2
        )
        if with_branches:
            return pipe.branch(
                _rare,
                {
                    "common": lambda b: b.map_transform(_seen_by_j),
                    "rare": lambda b: b.map_transform(_slow),
                },
            )
        return pipe.map_transform(_common_or_slow)

    branched = _identities(build(with_branches=True))

    assert branched == _identities(build(with_branches=False, use_runner="inline"))
    assert len(branched) == _ROWS


@pytest.mark.parametrize("runner", WITH_RAY)
def test_a_branch_decodes_then_tokenizes_texts(runner: str, tmp_path: Path) -> None:
    pytest.importorskip("tokenizers")
    # A saved tokenizer that knows each word of the texts. The built-in stub
    # hashes words with hash(), which differs between processes.
    folder = tmp_path / "tokenizer"
    folder.mkdir()
    words = ["text", *map(str, range(_ROWS))]
    tokenizer_id = str(write_wordlevel_tokenizer(folder, extra_words=words))

    def decode_and_tokenize(pipe: Any) -> Any:
        return pipe.decode_text().tokenize(
            tokenizer_id=tokenizer_id, field="text", preserve_upstream_payload=True
        )

    pipe = _pipeline(runner, tmp_path, u="fetch-jsonl", prefetch=(4, 16))
    pipe.branch(
        _route,
        {
            "text": decode_and_tokenize,
            "chat": lambda b: b.map_transform(_count_answers),
            "other": lambda b: b,
        },
        default="other",
    )
    # The same texts, alone, through decode_text() and tokenize().
    texts = [row for row in _rows() if _route(row) == "text"]
    alone = Pipeline(
        StaticMixtureWorkSource(
            [Dataset.from_dict("texts", {0: InMemoryShard(texts)})],
            {"texts": 1.0},
            chunk_size=4,
            seed=3,
        )
    ).fetch(max_batch=4)
    alone = _options(decode_and_tokenize(alone), "inline", 1, (0, 0))

    out = [record.payload for item in pipe for record in _records(item)]

    tokens = {
        record.payload["id"]: list(record.payload["input_ids"])
        for item in alone
        for record in _records(item)
    }
    assert sorted(tokens) == [row["id"] for row in texts]
    # Each text gets its own ids: no word is unknown.
    assert len({tuple(ids) for ids in tokens.values()}) == len(texts)
    for payload in out:
        if "text" in payload:
            assert list(payload["input_ids"]) == tokens[payload["id"]]
        else:
            assert "input_ids" not in payload
    # Only the chats that end unanswered are dropped.
    assert sorted(payload["id"] for payload in out) == [
        row["id"] for row in _rows() if _either(row) is not None or "text" in row
    ]


# -- a text branch that holds records -----------------------------------------


def _tokens(payload: Any) -> Any:
    """Give a text one to five tokens, by its id."""
    return {"id": payload["id"], "input_ids": [payload["id"]] * (payload["id"] % 5 + 1)}


def _has_tokens(payload: Any) -> bool:
    return isinstance(payload, dict) and "input_ids" in payload


def _either_tokens(payload: Any) -> Any:
    """One map that does what the record-local ops of the branches do."""
    kind = _route(payload)
    if kind == "text":
        return _tokens(payload)
    return _count_answers(payload) if kind == "chat" else payload


def _pack(branch: Branch) -> Branch:
    return branch.pack_sequences(8, num_bins=2, tokens_field="input_ids")


def _combine(branch: Branch) -> Branch:
    return branch.add_op(Combine(3, flush_on_exhausted=True))


# What adds the op that holds the text branch's records, by test id. Combine
# opts in through its accumulator, merges every three texts, and lets a lane's
# held texts go when one of its sources runs out.
_HOLDING: dict[str, Callable[[Branch], Branch]] = {
    "pack": _pack,
    "combine": _combine,
}


def _is_held(payload: Any) -> bool:
    """Whether a payload is a pack or a merged record: a holding op made it."""
    return isinstance(payload, dict) and (
        "packed_samples" in payload or "combined" in payload
    )


def _mask(payload: Any) -> Any:
    """Give a pack a loss mask: one flag per row it holds, as a 1:1 map."""
    return {**payload, "loss_mask": [row["id"] % 2 for row in _inner_rows(payload)]}


def _drop_some(payload: Any) -> Any:
    """Drop a pack whose first row's id is a multiple of four."""
    return None if _inner_rows(payload)[0]["id"] % 4 == 0 else payload


def _mask_if_held(payload: Any) -> Any:
    return _mask(payload) if _is_held(payload) else payload


def _drop_if_held(payload: Any) -> Any:
    return _drop_some(payload) if _is_held(payload) else payload


def _children_then_drop(branch: Branch) -> Branch:
    return branch.add_op(Children(2)).map_transform(_drop_some)


def _children_then_drop_held(pipe: Pipeline) -> Pipeline:
    return pipe.add_op(ApplyTo(Children(2), _is_held)).map_transform(_drop_if_held)


# The ops after the text branch's holding op, by test id: what the branch
# adds after it, and what the one-op chain adds after PassOthers, which runs
# them on what the holding op made alone. A loss mask is a 1:1 map; the drop
# leaves tombstones; Children gives two children per pack.
_THEN: dict[str, tuple[Callable[[Branch], Branch], Callable[[Pipeline], Pipeline]]] = {
    "none": (lambda b: b, lambda pipe: pipe),
    "mask": (
        lambda b: b.map_transform(_mask),
        lambda pipe: pipe.map_transform(_mask_if_held),
    ),
    "drop": (
        lambda b: b.map_transform(_drop_some),
        lambda pipe: pipe.map_transform(_drop_if_held),
    ),
    "children": (
        lambda b: b.add_op(Children(2)),
        lambda pipe: pipe.add_op(ApplyTo(Children(2), _is_held)),
    ),
    "children-drop": (_children_then_drop, _children_then_drop_held),
}


def _holding_branches(
    hold: Callable[[Branch], Branch], then: str = "none"
) -> Callable[[Pipeline], Pipeline]:
    """Add branches whose text side tokenizes, holds as ``hold`` adds, then ``then``."""
    after_holding = _THEN[then][0]

    def add(pipe: Pipeline) -> Pipeline:
        return pipe.branch(
            _route,
            {
                "text": lambda b: after_holding(hold(b.map_transform(_tokens))),
                "chat": lambda b: b.map_transform(_count_answers),
                "other": lambda b: b,
            },
            default="other",
        )

    return add


def _holding_chain(
    hold: Callable[[Branch], Branch], then: str = "none"
) -> Callable[[Pipeline], Pipeline]:
    """Add what _holding_branches() must match: one map, then one op that holds.

    PassOthers holds the texts in the accumulator of the op ``hold`` adds to a
    branch and passes every other record through; the ops ``then`` names run
    on what it made alone.
    """
    after_holding = _THEN[then][1]

    def add(pipe: Pipeline) -> Pipeline:
        holding = PassOthers(branch_op(hold), _has_tokens)
        return after_holding(pipe.map_transform(_either_tokens).add_op(holding))

    return add


def _row_ids(identities: Iterable[tuple[Any, ...]]) -> list[int]:
    """The id of each row the records hold, a packed or merged one's included."""
    ids: list[int] = []
    for identity in identities:
        for _, payload in identity:
            inner = payload.get("packed_samples") or payload.get("combined")
            ids.extend(row["id"] for row in inner or [payload])
    return sorted(ids)


def _kept_ids(rows: Iterable[dict[str, Any]]) -> list[int]:
    return sorted(row["id"] for row in rows if _either_tokens(row) is not None)


def _held(identities: Iterable[tuple[Any, ...]]) -> int:
    """How many records merge several rows."""
    return sum(
        len(payload.get("packed_samples") or payload.get("combined") or []) > 1
        for identity in identities
        for _, payload in identity
    )


@pytest.mark.parametrize(
    ("runner", "holding", "after"),
    [
        *(
            pytest.param(runner, holding, after, id=f"{holding}-{after}-{runner}")
            for holding in _HOLDING
            for after in ("map", "shuffle")
            for runner in RUNNERS
        ),
        *(
            pytest.param(
                "remote",
                holding,
                "shuffle",
                id=f"{holding}-shuffle-remote",
                marks=pytest.mark.requires_ray,
            )
            for holding in _HOLDING
        ),
    ],
)
def test_a_branch_that_holds_records_matches_one_op_that_holds_them(
    runner: str, holding: str, after: str, tmp_path: Path
) -> None:
    # Holding makes the plan lose cursor order, so the engine sends a flush
    # through the branches every two chunks, and the held texts go out before
    # it: packs stop at each flush, as they do in the one-op chain.
    def build(add: Callable[[Any], Callable[[Pipeline], Pipeline]], use: str) -> Any:
        pipe = _pipeline(use, tmp_path, prefetch=_PREFETCHES["prefetch"])
        pipe = add(_HOLDING[holding])(pipe)
        return _finish(pipe, after).options(flush_every_k_chunks=2)

    branched, _ = _run(build(_holding_branches, runner))
    chained, _ = _run(build(_holding_chain, "inline"))

    assert branched == chained
    assert _row_ids(branched) == _kept_ids(_prepared_rows())
    assert _held(branched) > 10


_THEN_OPS = ("mask", "drop", "children")


@pytest.mark.parametrize(
    ("runner", "then"),
    [
        *(
            pytest.param(runner, then, id=f"{then}-{runner}")
            for then in _THEN_OPS
            for runner in RUNNERS
        ),
        *(
            pytest.param(
                "remote", then, id=f"{then}-remote", marks=pytest.mark.requires_ray
            )
            for then in _THEN_OPS
        ),
    ],
)
def test_ops_after_a_branch_s_packer_match_one_chain_that_runs_them_on_packs(
    runner: str, then: str, tmp_path: Path
) -> None:
    # The engine sends a flush through the branches every two chunks, so
    # packs stop there, and what the ops after the packer make of a pack the
    # flush releases goes out before it.
    def build(
        add: Callable[[Any, str], Callable[[Pipeline], Pipeline]], use: str
    ) -> Any:
        pipe = _pipeline(use, tmp_path, prefetch=_PREFETCHES["prefetch"])
        pipe = add(_pack, then)(pipe)
        return _finish(pipe, "map").options(flush_every_k_chunks=2)

    branched, _ = _run(build(_holding_branches, runner))
    chained, _ = _run(build(_holding_chain, "inline"))
    plain, _ = _run(build(lambda holding, _: _holding_chain(holding), "inline"))

    assert branched == chained
    # The ops after the packer changed what it made.
    assert branched != plain
    assert _held(branched) > 5


# Checkpoints come wherever the lanes have given different numbers of items;
# the tests compare each lane's records.
_ANY_WINDOW = pytest.mark.filterwarnings(
    "ignore:.*Checkpoint taken mid-window:RuntimeWarning"
)


def _inner_rows(payload: Any) -> list[dict[str, Any]]:
    """The rows a packed or merged record holds; none for any other."""
    return list(payload.get("packed_samples") or payload.get("combined") or [])


def _run_with_lanes(
    pipe: Pipeline, *, every: int | None = 2
) -> tuple[list[tuple[Any, ...]], list[int], dict[int, Any]]:
    """Run ``pipe``; give each item, which is one record, its lane, and checkpoints.

    A checkpoint is taken after every ``every`` items, keyed by the count;
    with ``None``, none is.
    """
    items: list[tuple[Any, ...]] = []
    lanes: list[int] = []
    checkpoints: dict[int, Any] = {}
    with _iterating(pipe) as iterator:
        for item in iterator:
            (record,) = _records(item)
            items.append(_identity(record))
            lanes.append(int(record.meta.lane_id))
            if every is not None and len(items) % every == 0:
                checkpoints[len(items)] = pipe.checkpoint()
    return items, lanes, checkpoints


def _held_across(items: list[tuple[Any, ...]], lanes: list[int], cut: int) -> bool:
    """Whether a record after ``cut`` merges a row its lane had before ``cut``.

    That is, the lane delivered a later record before the cut while the op
    still held this one's first row. A merged record's cursor is its first
    row's.
    """
    newest: dict[int, Any] = {}
    for item, lane in zip(items[:cut], lanes[:cut], strict=True):
        for key, _ in item:
            newest[lane] = max(newest.get(lane, key), key)
    return any(
        _inner_rows(payload) and lane in newest and key < newest[lane]
        for item, lane in zip(items[cut:], lanes[cut:], strict=True)
        for key, payload in item
    )


@pytest.mark.parametrize(
    ("runner", "holding", "then"),
    [
        *(
            pytest.param(runner, holding, "none", id=f"{holding}-{runner}")
            for holding in _HOLDING
            for runner in RUNNERS
        ),
        pytest.param(
            "remote", "pack", "none", id="pack-remote", marks=pytest.mark.requires_ray
        ),
        # Children of each pack, then a drop of some, after the packer.
        *(
            pytest.param(runner, "pack", "children-drop", id=f"pack-then-{runner}")
            for runner in RUNNERS
        ),
        pytest.param(
            "remote",
            "pack",
            "children-drop",
            id="pack-then-remote",
            marks=pytest.mark.requires_ray,
        ),
    ],
)
@pytest.mark.parametrize("fraction", [0.3, 0.6])
@_ANY_WINDOW
def test_a_branch_that_holds_records_resumes_mid_pack(
    runner: str, holding: str, then: str, fraction: float, tmp_path: Path
) -> None:
    def build() -> Pipeline:
        pipe = _pipeline(runner, tmp_path, prefetch=_PREFETCHES["prefetch"])
        pipe = _holding_branches(_HOLDING[holding], then)(pipe)
        return _finish(pipe, "map").options(flush_every_k_chunks=2)

    baseline, lanes, checkpoints = _run_with_lanes(build())
    # The first checkpoint past ``fraction`` of the run at which the op holds
    # rows that come out after it: the cut falls in the middle of a pack.
    cut = next(
        cut
        for cut in sorted(checkpoints)
        if cut >= len(baseline) * fraction and _held_across(baseline, lanes, cut)
    )

    resumed = build()
    resumed.restore(checkpoints[cut])

    assert _identities(resumed) == baseline[cut:]


@pytest.mark.parametrize("then", ["none", "children-drop"])
@pytest.mark.parametrize("runner", RUNNERS)
@_ANY_WINDOW
def test_a_branch_that_holds_records_continues_on_more_ranks(
    runner: str, then: str, tmp_path: Path
) -> None:
    # Combine claims to keep cursor order, yet it gives a chat out after a
    # text it still holds from an earlier chunk. The checkpoint falls there,
    # and the run continues on two ranks instead of one. With "children-drop",
    # each merged record splits in two after Combine, and some are dropped.
    def build(*, use_runner: str = runner, **options: Any) -> Pipeline:
        pipe = _pipeline(use_runner, tmp_path, lanes=4)
        pipe = _holding_branches(
            lambda b: b.add_op(Combine(3, keeps_order=True)), then
        )(pipe)
        return _finish(pipe, "map").options(flush_every_k_chunks=2, **options)

    def by_lane(items: Iterable[tuple[Any, ...]], lanes: Iterable[int]) -> Any:
        grouped: dict[int, list[tuple[Any, ...]]] = defaultdict(list)
        for item, lane in zip(items, lanes, strict=True):
            grouped[lane].append(item)
        return dict(grouped)

    expected, expected_lanes, _ = _run_with_lanes(build(use_runner="inline"))
    items, lanes, checkpoints = _run_with_lanes(build(), every=4)
    assert items == expected
    cut = next(
        cut
        for cut in sorted(checkpoints)
        if cut >= 16 and _held_across(items, lanes, cut)
    )
    got, got_lanes = items[:cut], lanes[:cut]

    for rank in range(2):
        pipe = build(
            world_size=2,
            global_rank=rank,
            dp_degree=2,
            dp_group_id=rank,
            aggregate_dir=str(tmp_path / "aggregate"),
        )
        pipe.restore(checkpoints[cut])
        rank_items, rank_lanes, _ = _run_with_lanes(pipe, every=None)
        # The default mapping gives each rank a contiguous block of lanes.
        assert set(rank_lanes) == {2 * rank, 2 * rank + 1}
        got += rank_items
        got_lanes += rank_lanes

    # Each lane runs on one rank, so its records keep their order.
    assert by_lane(got, got_lanes) == by_lane(expected, expected_lanes)


@pytest.mark.parametrize("then", ["none", "children-drop"])
@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize("lanes", [1, 2])
def test_a_branch_that_holds_records_lets_them_go_when_a_source_runs_out(
    runner: str, lanes: int, then: str
) -> None:
    short, long = _rows(0, 16), _rows(1000, 64)

    def build(add: Callable[[Any], Callable[[Pipeline], Pipeline]], use: str) -> Any:
        work = StaticMixtureWorkSource(
            [
                Dataset.from_dict("short", {0: InMemoryShard(short)}),
                Dataset.from_dict("long", {0: InMemoryShard(long)}),
            ],
            {"short": 0.5, "long": 0.5},
            chunk_size=4,
            # When "short" runs out, the source sends a notice through the
            # branches, and Combine lets the lane's held texts go before it.
            exhausted_policy="redistribute",
            shuffle_shards=False,
            seed=0,
        )
        # What Combine lets go goes through the ops after it first.
        pipe = add(_combine, then)(Pipeline(work).fetch(max_batch=4))
        return _options(pipe, use, lanes, (4, 16)).options(flush_every_k_chunks=4)

    branched = _identities(build(_holding_branches, runner))

    assert branched == _identities(build(_holding_chain, "inline"))
    if then == "none":
        assert _row_ids(branched) == _kept_ids(short + long)


def _last_children(identities: Iterable[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """The items, leaving out each Children op's first child of a pack."""
    kept = (
        tuple((key, payload) for key, payload in identity if payload.get("part") != 0)
        for identity in identities
    )
    return [identity for identity in kept if identity]


@pytest.mark.parametrize("then", ["none", "mask", "children"])
@pytest.mark.parametrize("runner", WITH_RAY)
@pytest.mark.parametrize("holding", list(_HOLDING))
def test_a_branch_that_holds_records_without_determinism_keeps_every_row_once(
    runner: str, holding: str, then: str, tmp_path: Path
) -> None:
    pipe = _pipeline(runner, tmp_path, lanes=4, prefetch=(4, 16))
    pipe = _holding_branches(_HOLDING[holding], then)(pipe)
    pipe.options(deterministic=False, flush_every_k_chunks=2)
    identities = _identities(pipe)

    assert _row_ids(_last_children(identities)) == _kept_ids(_prepared_rows())
    if then == "children":
        assert len(_last_children(identities)) < len(identities)
