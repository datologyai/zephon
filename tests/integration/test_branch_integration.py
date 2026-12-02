# Copyright 2026 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""End-to-end runs of ``Pipeline.branch()`` on each runner that supports it.

A runner joins ``RUNNERS`` in the change that gives it branch support, when it
joins ``SUPPORTED_RUNNERS``. Ray runs branches in ``test_ray_integration.py``.

The rows mix texts, chats and images. Texts go through a map that drops some
of them. Chats go through a map that counts answers, or through
``expand_chat()``, which gives a chat one child per answer and drops a chat
with none. Images name no branch, so ``default=`` sends them to a passthrough
branch, which has no op.
"""

import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from zephon import Pipeline
from zephon.io import Dataset, InMemoryShard
from zephon.pipeline import Branch
from zephon.types import SampleBatch, SampleRecord
from zephon.work.static_mixture import StaticMixtureWorkSource

pytestmark = pytest.mark.integration

RUNNERS = ["inline"]

_ROWS = 96
_SHARDS = 4
# Roles of each chat in turn: one answer, two answers, and none.
_CHATS = (
    ["user", "assistant"],
    ["user", "assistant"] * 2,
    ["assistant", "user"],
)
_PREFETCH = pytest.mark.parametrize(
    "prefetch", [(0, 0), (4, 16)], ids=["no-prefetch", "prefetch"]
)


def _rows() -> list[dict[str, Any]]:
    """A chat, a text, then a text or an image, over and over."""
    rows: list[dict[str, Any]] = []
    for i in range(_ROWS):
        if i % 3 == 0:
            roles = _CHATS[i // 3 % len(_CHATS)]
            messages = [{"role": r, "content": f"{i}.{j}"} for j, r in enumerate(roles)]
            rows.append({"id": i, "messages": messages})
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


def _drop_first(payload: Any) -> Any:
    """Drop every sixteenth row, whatever its kind, before the branches."""
    return None if payload["id"] % 16 == 5 else payload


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


def _fail_on_40(payload: Any) -> Any:
    if payload["id"] == 40:
        raise ValueError("branch op failed on record 40")
    return payload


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


def _pipeline(
    runner: str,
    tmp_path: Path,
    *,
    u: str = "map",
    lanes: int = 2,
    prefetch: tuple[int, int] = (0, 0),
) -> Pipeline:
    """Return a pipeline up to the op before the branches (U).

    U is the fetch from memory, ``decode_text()`` on JSONL files, or
    ``_drop_first``, whose tombstones then reach the branch point.
    """
    work = StaticMixtureWorkSource(
        [_dataset(u == "decode", tmp_path)],
        {"mixed": 1.0},
        chunk_size=4,
        seed=3,
        shuffle_shards=False,
        shuffle_within_shard=False,
    )
    pipe = Pipeline(work)
    if u == "decode":
        pipe.decode_text()
    elif u == "map":
        pipe.map_transform(_drop_first)
    stage_prefetch, final_prefetch = prefetch
    return pipe.options(
        runner=runner,
        deterministic=True,
        canonical_replicas=lanes,
        max_workers=4,
        default_stage_prefetch=stage_prefetch,
        prefetch_batches=final_prefetch,
    )


def _branch(pipe: Pipeline, chat: Callable[[Branch], Branch]) -> Pipeline:
    return pipe.branch(
        _route,
        {
            "text": lambda b: b.map_transform(_shout),
            "chat": chat,
            "other": lambda b: b,
        },
        default="other",
    )


def _expanded(pipe: Pipeline) -> Pipeline:
    """Branches whose chat side gives children."""
    return _branch(pipe, lambda b: b.expand_chat())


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


def _summary(identities: list[tuple[Any, ...]]) -> list[tuple[int, int]]:
    """Each record as its id and message count, sorted."""
    return sorted(
        (payload["id"], len(payload.get("messages", ())))
        for identity in identities
        for _, payload in identity
    )


def _expanded_summary() -> list[tuple[int, int]]:
    """What ``_expanded`` after ``_drop_first`` gives, as ``_summary`` puts it."""
    records: list[tuple[int, int]] = []
    for row in _rows():
        if _drop_first(row) is None:
            continue
        kind = _route(row)
        if kind == "image" or (kind == "text" and _shout(row) is not None):
            records.append((row["id"], 0))
        if kind != "chat":
            continue
        # A child per answer to a user turn, holding the chat up to it.
        roles = [message["role"] for message in row["messages"]]
        records.extend(
            (row["id"], j + 1)
            for j, role in enumerate(roles)
            if role == "assistant" and "user" in roles[:j]
        )
    return sorted(records)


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


def _run(pipe: Pipeline, checkpoint_at: int) -> tuple[list[tuple[Any, ...]], Any]:
    """Run ``pipe`` to the end, taking a checkpoint after ``checkpoint_at`` items."""
    items: list[tuple[Any, ...]] = []
    checkpoint: Any = None
    with _iterating(pipe) as iterator:
        for item in iterator:
            items.append(_identity(item))
            if len(items) == checkpoint_at:
                checkpoint = pipe.checkpoint()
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


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize("u", ["fetch", "decode", "map"])
@pytest.mark.parametrize("lanes", [1, 4])
@_PREFETCH
@pytest.mark.parametrize("after", ["map", "shuffle", "batch"])
def test_branches_match_one_if_else_map(
    runner: str,
    u: str,
    lanes: int,
    prefetch: tuple[int, int],
    after: str,
    tmp_path: Path,
) -> None:
    def build(with_branches: bool) -> Pipeline:
        pipe = _pipeline(runner, tmp_path, u=u, lanes=lanes, prefetch=prefetch)
        if with_branches:
            _branch(pipe, lambda b: b.map_transform(_count_answers))
        else:
            pipe.map_transform(_either)
        return _finish(pipe, after)

    kept = [
        row["id"]
        for row in _rows()
        if (u != "map" or _drop_first(row) is not None) and _either(row) is not None
    ]
    cut = _cut(len(kept), after, 0.5, lanes)

    branched, with_branches = _run(build(with_branches=True), cut)
    chained, without = _run(build(with_branches=False), cut)

    assert branched == chained
    assert [record_id for record_id, _ in _summary(branched)] == kept
    # Halfway through, the branches have released the same chunks as the map:
    # every dropped record's tombstone and every flush came through them.
    assert _oldest_in_flight(with_branches) == _oldest_in_flight(without)


@pytest.mark.parametrize("runner", RUNNERS)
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
@_PREFETCH
def test_branches_resume_from_a_checkpoint(
    runner: str,
    after: str,
    fraction: float,
    ahead: int,
    prefetch: tuple[int, int],
    tmp_path: Path,
) -> None:
    def build() -> Pipeline:
        pipe = _pipeline(runner, tmp_path, prefetch=prefetch)
        return _finish(_expanded(pipe), after)

    cut = _cut(len(_expanded_summary()), after, fraction, 2) + ahead
    baseline, checkpoint = _run(build(), cut)
    assert _summary(baseline) == _expanded_summary()

    resumed = build()
    resumed.restore(checkpoint)

    assert _identities(resumed) == baseline[cut:]


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize("ranks", [2, 4])
def test_branches_continue_on_more_ranks(
    runner: str, ranks: int, tmp_path: Path
) -> None:
    def build(**options: Any) -> Pipeline:
        pipe = _finish(_expanded(_pipeline(runner, tmp_path, lanes=4)), "map")
        return pipe.options(**options)

    def by_lane(*runs: Iterable[Any]) -> dict[int, list[tuple[Any, ...]]]:
        lanes: dict[int, list[tuple[Any, ...]]] = defaultdict(list)
        for run in runs:
            for item in run:
                (record,) = _records(item)
                lanes[int(record.meta.lane_id)].append(_identity(record))
        return dict(lanes)

    baseline = by_lane(build())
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
@_PREFETCH
@pytest.mark.timeout(60)
def test_a_failing_branch_op_ends_the_run(
    runner: str, prefetch: tuple[int, int], tmp_path: Path
) -> None:
    pipe = _pipeline(runner, tmp_path, prefetch=prefetch)
    pipe.branch(
        _route,
        {"text": lambda b: b.map_transform(_fail_on_40), "chat": lambda b: b},
        default="chat",
    )

    # Runners report the op's error in their own way; the message survives.
    with pytest.raises(Exception, match="branch op failed on record 40"):
        for _ in pipe:
            pass


@pytest.mark.parametrize("runner", RUNNERS)
@_PREFETCH
@pytest.mark.timeout(60)
def test_closing_a_branched_run_early_stops_it(
    runner: str, prefetch: tuple[int, int], tmp_path: Path
) -> None:
    pipe = _expanded(_pipeline(runner, tmp_path, prefetch=prefetch))
    with _iterating(pipe) as iterator:
        first = [_identity(next(iterator)) for _ in range(3)]

    with pytest.raises(StopIteration):
        next(iterator)
    again = _expanded(_pipeline(runner, tmp_path, prefetch=prefetch))
    assert _identities(again)[:3] == first


@pytest.mark.parametrize("runner", RUNNERS)
def test_branches_without_determinism_give_every_record_once(
    runner: str, tmp_path: Path
) -> None:
    pipe = _expanded(_pipeline(runner, tmp_path, lanes=4, prefetch=(4, 16)))
    pipe.options(deterministic=False)

    assert _summary(_identities(pipe)) == _expanded_summary()
