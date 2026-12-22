"""Unit tests for pipeline options and output notification."""

import gc
import inspect
import multiprocessing
import pickle
import threading
from collections.abc import Generator, Iterator
from functools import wraps
from typing import Any
from unittest.mock import Mock, patch
from weakref import ref

import pytest

from tests.helpers.work import FakeIndexableWorkSource, make_inmem_dataset
from zephon import Dataset, InMemoryShard
from zephon._internal import pipeline as pipeline_module
from zephon._internal.graph import Merge, Plan, Split
from zephon._internal.pipeline import Pipeline
from zephon._internal.record_ops import Branch
from zephon.types import SampleBatch, SampleMeta, SampleRecord, StreamItem
from zephon.work import StaticMixtureWorkSource


def test_checkpoint_encoding_wraps_the_collected_state() -> None:
    pipe = object.__new__(Pipeline)
    state = {"inflight": {0: {1: {"seed": 1 << 128}}}}
    pipe._checkpoint_state = Mock(return_value=state)
    with patch(
        "zephon._internal.checkpoint.encode_checkpoint", return_value=b"blob"
    ) as encode:
        assert pipe.checkpoint() is state
        encode.assert_not_called()
        assert pipe.checkpoint(as_bytes=True) == b"blob"
        encode.assert_called_once_with(state)
    assert pipe._checkpoint_state.call_count == 2


@pytest.mark.parametrize("world_size", [1, 2])
@pytest.mark.parametrize("iterating", [False, True], ids=["warmup", "consuming"])
def test_mtp_checkpoint_with_a_pending_restore(
    iterating: bool, world_size: int
) -> None:
    pipe = Pipeline(Mock()).options(mtp_mode=True, world_size=world_size)
    pending = {"position": 1}
    child = Mock()
    child.checkpoint.return_value = {"position": 2}
    pipe._sp = child
    pipe._pending_restore = pending
    pipe._iterating = iterating

    checkpoint = pipe.checkpoint()

    if iterating or world_size > 1:
        child.checkpoint.assert_called_once_with()
        assert checkpoint == {"position": 2}
    else:
        child.checkpoint.assert_not_called()
        assert checkpoint == pending and checkpoint is not pending


def test_invalid_checkpoint_bytes_do_not_start_a_runtime() -> None:
    pipe = object.__new__(Pipeline)
    pipe._engine = None
    pipe._pending_restore = None
    with patch(
        "zephon._internal.checkpoint.decode_checkpoint",
        side_effect=ValueError("invalid"),
    ) as decode:
        with pytest.raises(ValueError, match="invalid"):
            pipe.restore(b"invalid")
        decode.assert_called_once_with(b"invalid")
    assert pipe._engine is None
    assert pipe._pending_restore is None


@pytest.mark.parametrize("completed_round", [None, "round-2"])
def test_close_warmed_mtp_preserves_restore_and_completed_round(
    completed_round: str | None,
) -> None:
    pipe = Pipeline(Mock())
    saved = {"last_round_id": "round-1", "position": 1}
    pipe._pending_restore = saved
    child = pipe._sp = Mock(last_round_id=completed_round)

    pipe.close()

    child.close.assert_called_once_with()
    if completed_round is None:
        assert pipe._pending_restore is saved
    else:
        assert pipe._pending_restore == {"last_round_id": "round-2", "position": 1}
        assert saved == {"last_round_id": "round-1", "position": 1}


def test_close_unstarted_iterator_preserves_pending_restore() -> None:
    pipe = Pipeline(FakeIndexableWorkSource(make_inmem_dataset("tiny", [{"x": 1}])))
    checkpoint = {"pending": "restore"}
    pipe._pending_restore = checkpoint

    iterators = [iter(pipe), iter(pipe)]
    pipe.close()
    pipe.close()
    assert pipe._engine is None
    assert pipe._pending_restore is checkpoint
    for iterator in iterators:
        with pytest.raises(StopIteration):
            next(iterator)
    restored = pickle.loads(pickle.dumps(pipe))
    assert not restored._iterators
    assert restored._pending_restore == checkpoint


def test_iterator_tracking_does_not_keep_an_unstarted_iterator_alive() -> None:
    pipe = Pipeline(FakeIndexableWorkSource(make_inmem_dataset("tiny", [{"x": 1}])))
    iterator = iter(pipe)
    reference = ref(iterator)
    assert len(pipe._iterators) == 1
    del iterator
    gc.collect()
    assert reference() is None
    assert not pipe._iterators


@pytest.mark.parametrize("error_type", [RuntimeError, KeyboardInterrupt])
@pytest.mark.parametrize("failing_resource", ["mtp", "iterator"])
def test_close_attempts_all_cleanup_before_reraising(
    error_type: type[BaseException], failing_resource: str
) -> None:
    pipe = Pipeline(FakeIndexableWorkSource(make_inmem_dataset("tiny", [{"x": 1}])))
    engine = Mock()
    pipe._engine = engine
    subprocess_runtime = Mock()
    pipe._sp = subprocess_runtime
    if failing_resource == "mtp":
        subprocess_runtime.close.side_effect = error_type("mtp cleanup failed")
    closed: list[int] = []

    def paused(index: int) -> Generator[None, None, None]:
        try:
            yield
        finally:
            closed.append(index)
            if failing_resource == "iterator":
                raise error_type("iterator cleanup failed")

    iterators = [paused(index) for index in range(2)]
    for iterator in iterators:
        next(iterator)
        pipe._iterators.add(iterator)
    with pytest.raises(error_type, match=f"{failing_resource} cleanup failed"):
        pipe.close()
    assert sorted(closed) == [0, 1]
    subprocess_runtime.close.assert_called_once_with()
    engine.close.assert_called_once_with()


def test_removed_payload_memory_options_fail_before_updating_pipeline() -> None:
    pipe = Pipeline(FakeIndexableWorkSource(make_inmem_dataset("tiny", [{"x": 1}])))
    pipe.options(shm_min_item_bytes=456, shm_coalesce=True)
    for old, new, value in (
        ("shm_min_size", "shm_min_item_bytes", 123),
        ("coalesce_tensors", "shm_coalesce", False),
    ):
        with pytest.raises(TypeError, match=f"{old}.*Use '{new}'"):
            pipe.options(max_workers=99, **{old: value, new: value})
    assert pipe._options.max_workers is None
    assert pipe._options.shm_min_item_bytes == 456
    assert pipe._options.shm_coalesce


@pytest.mark.parametrize("rename_messages", [False, True])
def test_pipeline_replays_chat_prefixes(rename_messages: bool) -> None:
    from zephon.work.token_estimation import _PreTokenizeReplay

    payload = {
        "messages": [
            {"role": role, "content": str(index)}
            for index, role in enumerate(("user", "assistant") * 2)
        ]
    }
    work = FakeIndexableWorkSource(make_inmem_dataset("chat", [payload]), chunk_size=1)
    pipe = Pipeline(work).expand_chat()
    field = "messages"
    if rename_messages:
        pipe = pipe.map_transform(lambda p: {"chat": p["messages"]})
        field = "chat"
    pipe = pipe.tokenize_chat(tokenizer_id="unused", field=field)
    replay = pipe._build_pre_tokenize_replay(len(pipe._graph.nodes) - 1)
    assert isinstance(replay, _PreTokenizeReplay)
    replayed = replay.apply(payload, (0, 0, 0))
    assert replayed == [
        {field: payload["messages"][:2]},
        {field: payload["messages"]},
    ]
    assert replayed[0][field][0] is not replayed[1][field][0]
    assert not pipe.is_indexable


@pytest.fixture
def chat_scope_tokenizer():
    from tests.helpers.chat import make_fast_tokenizer

    return make_fast_tokenizer()


def test_preflight_reports_failure_without_disabling_runtime_checks(
    chat_scope_tokenizer,
) -> None:
    from tests.helpers.chat import CONVERSATION, TAGGED_TEMPLATE
    from tests.helpers.work import FakeIndexableWorkSource, make_inmem_dataset
    from zephon import Pipeline

    work = FakeIndexableWorkSource(
        make_inmem_dataset("chat", [{"messages": CONVERSATION}]), chunk_size=1
    )
    pipe = Pipeline(work).tokenize_chat(
        chat_scope_tokenizer,
        chat_template=TAGGED_TEMPLATE + "{% generation %}eos{% endgeneration %}",
        loss_scope="after_last_user",
    )
    assert not pipe.preflight_tokenizers(strict=False).ok
    assert not pipe._tail.op._tokenizer_instantiated
    with pytest.raises(ValueError, match="no enclosing loop"):
        pipe._tail.op._ids_and_mask({"messages": CONVERSATION}, "fixture")


def test_deprecation_warning_points_to_public_caller(chat_scope_tokenizer) -> None:
    from tests.helpers.chat import CONVERSATION
    from tests.helpers.work import FakeIndexableWorkSource, make_inmem_dataset
    from zephon import Pipeline

    work = FakeIndexableWorkSource(
        make_inmem_dataset("chat", [{"messages": CONVERSATION}]), chunk_size=1
    )
    with pytest.warns(FutureWarning) as caught:
        Pipeline(work).tokenize_chat(chat_scope_tokenizer, loss_on_last_turn_only=True)
    assert caught[0].filename == __file__


@pytest.mark.parametrize("use_monotone", [True, False])
def test_controls_do_not_notify_delivery_or_escape_the_tail(use_monotone: bool) -> None:
    # Exercise only the tail wrapper: no source, graph compilation or engine.
    pipe = object.__new__(Pipeline)
    engine = Mock()
    pipe._engine = engine
    pipe._plan = Plan(
        stages=[], explain="", indexable=False, preserves_cursor_order=use_monotone
    )
    controls = [
        SampleRecord(
            meta=SampleMeta(sample_id=(0, 0, 0), lane_id=0, chunk_id=0, tags=tags),
            payload=None,
        )
        for tags in ({"_source_exhausted": 0}, {"_flush_sentinel": True})
    ]
    dropped = SampleRecord(
        meta=SampleMeta(sample_id=(0, 0, 3), lane_id=0, chunk_id=3).with_tombstone(),
        payload=None,
    )
    record = SampleRecord(
        meta=SampleMeta(sample_id=(0, 0, 0), lane_id=0, chunk_id=0),
        payload={"value": "still buffered when the controls passed"},
    )

    def source() -> Iterator[SampleRecord]:
        yield from controls
        assert engine.mock_calls == []  # Dummy cursors cannot complete offsets.
        yield dropped
        engine.record_delivery.assert_not_called()
        engine.notify.assert_not_called()
        engine.notify_monotone.assert_not_called()
        if use_monotone:
            engine.notify_completion.assert_not_called()
        else:
            engine.notify_completion.assert_called_once_with(
                0, dropped.meta.contribution_refs()
            )
        yield record

    iterator = pipe._yield_while_notifying(source(), pipeline_module._raw_item)
    try:
        assert next(iterator) is record
        engine.record_delivery.assert_called_once_with(0)
        if use_monotone:
            engine.notify_monotone.assert_called_once_with(0, 0, 1, record.meta.cursor)
            engine.notify.assert_not_called()
        else:
            engine.notify.assert_called_once_with(
                0, record.meta.contribution_refs(), record_cursor=record.meta.cursor
            )
            engine.notify_monotone.assert_not_called()
    finally:
        # Leave end-of-stream cleanup to integration tests.
        iterator.close()


@pytest.mark.parametrize("upstream_error", [False, True])
def test_inline_collation_failure_closes_prefetch_with_live_traceback(
    monkeypatch: pytest.MonkeyPatch, upstream_error: bool
) -> None:
    data = make_inmem_dataset("tiny", [{"x": i} for i in range(5)])
    pipe = (
        Pipeline(FakeIndexableWorkSource(data))
        .batch(1)
        .options(
            runner="inline", mtp_mode=False, prefetch_batches=1, canonical_replicas=1
        )
    )
    build = pipeline_module.Engine.build_iter
    full = threading.Event()
    producer: threading.Thread | None = None

    def batches(engine: pipeline_module.Engine) -> Iterator[StreamItem]:
        nonlocal producer
        producer = threading.current_thread()
        for index, batch in enumerate(build(engine)):
            if index == 2:
                # The consumer has batch one and the only queue slot holds batch two.
                full.set()
                if upstream_error:
                    raise RuntimeError("later producer failure")
            yield batch

    def fail(batch: SampleBatch) -> None:
        assert full.wait(timeout=5)
        raise ValueError("bad training batch")

    monkeypatch.setattr(pipeline_module.Engine, "build_iter", batches)
    try:
        with pytest.raises(ValueError, match="bad training batch") as error:
            next(iter(pipe.collate(fail)))
    finally:
        pipe.close()
    assert producer is not None
    producer.join(timeout=2)
    assert not producer.is_alive()
    assert error.value.__traceback__ is not None
    if upstream_error:
        assert "later producer failure" in error.value.__notes__[0]


@pytest.fixture
def gc_freeze_guard(monkeypatch: pytest.MonkeyPatch) -> Mock:
    factory = Mock()
    monkeypatch.setattr(pipeline_module, "GCFreeze", factory)
    return factory


@pytest.mark.parametrize("option", [None, False, True])
@pytest.mark.parametrize("daemon_fallback", [False, True])
def test_inline_gc_freeze_policy_and_close(
    monkeypatch: pytest.MonkeyPatch,
    gc_freeze_guard: Mock,
    option: bool | None,
    daemon_fallback: bool,
) -> None:
    pipe = Pipeline(FakeIndexableWorkSource(make_inmem_dataset("tiny", [{"x": 1}])))
    pipe.options(gc_freeze=option, mtp_mode=daemon_fallback)
    engine = Mock()

    def build(**_kwargs: Any) -> tuple[Any, Any, bool]:
        gc_freeze_guard.assert_called_once_with(option is True)
        gc_freeze_guard.return_value.close.assert_not_called()
        return engine, iter([1, 2]), True

    engine.close.side_effect = gc_freeze_guard.return_value.close.assert_not_called
    monkeypatch.setattr(pipe, "_build_raw_iter", build)
    monkeypatch.setattr(
        pipe, "_yield_while_notifying", lambda iterator, convert: iterator
    )
    if daemon_fallback:
        monkeypatch.setattr(
            multiprocessing, "current_process", lambda: Mock(daemon=True)
        )
        with pytest.warns(RuntimeWarning, match="Falling back"):
            assert list(pipe._iter_body(pipeline_module._raw_item)) == [1, 2]
    else:
        assert list(pipe._iter_inline(pipeline_module._raw_item)) == [1, 2]
    engine.close.assert_called_once_with()
    gc_freeze_guard.return_value.close.assert_called_once_with()


def test_inline_releases_gc_freeze_when_engine_construction_fails(
    monkeypatch: pytest.MonkeyPatch, gc_freeze_guard: Mock
) -> None:
    pipe = Pipeline(FakeIndexableWorkSource(make_inmem_dataset("tiny", [{"x": 1}])))
    pipe.options(gc_freeze=True)
    monkeypatch.setattr(
        pipe, "_build_raw_iter", Mock(side_effect=RuntimeError("build"))
    )
    with pytest.raises(RuntimeError, match="build"):
        next(pipe._iter_inline(pipeline_module._raw_item))
    gc_freeze_guard.assert_called_once_with(True)
    gc_freeze_guard.return_value.close.assert_called_once_with()


@pytest.mark.parametrize("termination", ["exhausted", "closed", "failed"])
def test_mtp_cleanup_captures_local_progress(
    termination: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipe = Pipeline(FakeIndexableWorkSource(make_inmem_dataset("tiny", [{"x": 1}])))
    destination_engine = pipe._engine = Mock()
    terminal_state = {"terminal": True}

    def source() -> Iterator[int]:
        yield 1
        if termination == "failed":
            raise RuntimeError("source failed")

    child = Mock(_closed=False, _last_state=terminal_state, _last_state_is_local=True)
    child.__iter__ = Mock(side_effect=source)
    child.checkpoint.return_value = terminal_state
    monkeypatch.setattr("zephon._internal.mtp.MTPPipeline", Mock(return_value=child))

    iterator = pipe._iter_mtp(pipeline_module._raw_item)
    assert next(iterator) == 1
    if termination == "failed":
        with pytest.raises(RuntimeError, match="source failed"):
            next(iterator)
    elif termination == "closed":
        iterator.close()
    else:
        assert list(iterator) == []
    destination_engine.close.assert_called_once_with()
    if termination == "exhausted":
        child.checkpoint.assert_called_once_with(local=True)
        child.capture_final_state.assert_not_called()
    else:
        child.capture_final_state.assert_called_once_with(local=True)
        child.checkpoint.assert_not_called()
    child.close.assert_called_once_with()
    assert pipe._engine is None and pipe._sp is None
    assert pipe._last_local_state is terminal_state


@pytest.mark.parametrize("aggregation_fails", [False, True])
def test_final_mtp_checkpoint_tolerates_cleanup_failure(
    aggregation_fails: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipe = Pipeline(FakeIndexableWorkSource(make_inmem_dataset("tiny", [{"x": 1}])))
    pipe._last_local_state = {
        "world": {"global_rank": 0, "world_size": 2, "canonical_replicas": 2},
        "progress": {0: {}},
        "last_round_id": "before",
        "checkpoint_reload_count": 2,
    }
    pipe._plan = Mock(plan_id="plan")
    monkeypatch.setattr(pipe, "_ensure_plan", Mock())
    coordinator = Mock()
    coordinator.cleanup.side_effect = OSError("cannot delete merged result")
    make_coordinator = Mock(return_value=coordinator)
    monkeypatch.setattr("zephon._internal.pipeline.make_coordinator", make_coordinator)
    merged = {"merged": True}

    def aggregate(*args: object, **kwargs: object) -> dict[str, bool]:
        assert coordinator.reload_count == 2
        if aggregation_fails:
            raise RuntimeError("aggregation failed")
        coordinator.last_round_id += "-next"
        return merged

    coordinator.aggregate.side_effect = aggregate
    with pytest.warns(UserWarning, match="cannot delete merged result"):
        if aggregation_fails:
            with pytest.raises(RuntimeError, match="aggregation failed"):
                pipe._aggregate_final_mtp_state()
            assert pipe._last_local_state["last_round_id"] == "before"
        else:
            for _ in range(2):
                assert pipe._aggregate_final_mtp_state() is merged
            assert pipe._last_local_state["last_round_id"] == "before-next-next"
    make_coordinator.assert_called_once()
    assert coordinator.cleanup.call_count == (1 if aggregation_fails else 2)


def test_pickling_discards_final_mtp_coordinator() -> None:
    pipe = Pipeline(FakeIndexableWorkSource(make_inmem_dataset("tiny", [{"x": 1}])))
    pipe._final_mtp_coordinator = Mock()
    restored = pickle.loads(pickle.dumps(pipe))
    assert restored._final_mtp_coordinator is None


def test_mtp_without_final_snapshot_requires_checkpoint_before_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipe = Pipeline(FakeIndexableWorkSource(make_inmem_dataset("tiny", [{"x": 1}])))
    pipe.options(mtp_auto_checkpoint=False)
    child = Mock(_closed=False)
    child.__iter__ = Mock(return_value=iter([1]))
    child.checkpoint.return_value = {"live": True}
    monkeypatch.setattr("zephon._internal.mtp.MTPPipeline", Mock(return_value=child))
    monkeypatch.setattr(
        pipe, "_ensure", Mock(side_effect=AssertionError("fresh engine"))
    )

    iterator = pipe._iter_mtp(pipeline_module._raw_item)
    assert next(iterator) == 1
    assert pipe.checkpoint() == {"live": True}
    assert list(iterator) == []
    child.checkpoint.assert_called_once_with()
    with pytest.raises(RuntimeError, match="checkpoint.*before closing or exhausting"):
        pipe.checkpoint()
    assert pipe._engine is None


def test_checkpoint_after_failed_mtp_capture_does_not_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipe = Pipeline(FakeIndexableWorkSource(make_inmem_dataset("tiny", [{"x": 1}])))
    pipe.options(mtp_mode=True)
    child = Mock(_closed=False, _last_state=None, _last_state_is_local=False)
    child.__iter__ = Mock(return_value=iter([1, 2]))
    monkeypatch.setattr("zephon._internal.mtp.MTPPipeline", Mock(return_value=child))
    monkeypatch.setattr(
        pipe, "_ensure", Mock(side_effect=AssertionError("fresh engine"))
    )

    iterator = iter(pipe)
    assert next(iterator) == 1
    pipe.close()
    child.capture_final_state.assert_called_once_with(local=True)
    with pytest.raises(RuntimeError, match="without a saved checkpoint"):
        pipe.checkpoint()
    assert pipe._engine is None


def test_inline_checkpoint_after_exhaustion_ignores_mtp_auto_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipe = Pipeline(FakeIndexableWorkSource(make_inmem_dataset("tiny", [{"x": 1}])))
    pipe.options(mtp_auto_checkpoint=False)
    pipe._mtp_started = True
    engine = pipe._engine = Mock()
    engine.state_dict.return_value = {"final": True}
    monkeypatch.setattr(
        pipe, "_build_raw_iter", Mock(return_value=(engine, iter(()), True))
    )
    monkeypatch.setattr(pipe, "_yield_while_notifying", Mock(return_value=iter([1])))

    assert list(pipe._iter_inline(pipeline_module._raw_item)) == [1]
    assert pipe.checkpoint() == {"final": True}
    engine.close.assert_called_once_with()


def _route(payload: Any) -> str:
    return "chat" if "messages" in payload else "text"


def _identity(payload: Any) -> Any:
    return payload


def _branch_pipeline() -> Pipeline:
    ds = make_inmem_dataset("tiny", [{"text": "a"}, {"messages": []}])
    return Pipeline(FakeIndexableWorkSource(ds, chunk_size=2))


def _names(vertices: list[Any]) -> list[str]:
    return [vertex.name for vertex in vertices]


def test_branch_adds_split_branch_ops_and_merge() -> None:
    pipe = _branch_pipeline().map_transform(_identity)
    pipe.branch(
        _route, {"text": lambda b: b.decode_text(), "chat": lambda b: b.expand_chat()}
    )
    (split,) = pipe._graph.splits
    (merge,) = pipe._graph.merges
    assert pipe._tail is merge

    pipe.materialize()

    fetch, upstream, text, chat, after = pipe._graph.nodes
    assert _names([fetch, upstream, text, chat, after]) == [
        "fetch",
        "map_transform",
        "decode_text",
        "expand_chat",
        "materialize",
    ]
    assert split.name == "split0"
    assert split.input is upstream
    assert split.router.branches == ("text", "chat")
    assert split.router.default is None
    assert text.inputs == [split] and chat.inputs == [split]
    assert merge.name == "merge0"
    assert merge.split is split
    assert merge.branches == {"text": text, "chat": chat}
    assert after.inputs == [merge]
    assert pipe._tail is after


def test_branch_adds_each_held_op_with_its_arguments() -> None:
    pipe = _branch_pipeline().branch(
        _route,
        {
            "text": lambda b: b.map_transform(_identity, parallelism=3),
            "chat": lambda b: b.add_op(
                "custom",
                process_many=lambda items: items,
                preserves_cursor_order=True,
                placement="local",
                parallelism=2,
            ),
        },
    )

    _, text, chat = pipe._graph.nodes
    assert (text.name, text.placement, text.parallelism) == ("map_transform", "auto", 3)
    assert (chat.name, chat.placement, chat.parallelism) == ("custom", "local", 2)


def test_branch_chains_each_branch_s_ops_in_the_order_they_were_added() -> None:
    pipe = _branch_pipeline().branch(
        _route,
        {
            "text": lambda b: b.decode_text().map_transform(_identity, parallelism=3),
            "chat": lambda b: b.map_transform(_identity).expand_chat(),
        },
    )
    (split,) = pipe._graph.splits
    (merge,) = pipe._graph.merges

    _, decode, text_map, chat_map, expand = pipe._graph.nodes
    assert _names([decode, text_map, chat_map, expand]) == [
        "decode_text",
        "map_transform",
        "map_transform",
        "expand_chat",
    ]
    # Each branch's first op reads the split and each later op the one
    # before; the merge reads each branch's last op.
    assert decode.inputs == [split] and text_map.inputs == [decode]
    assert chat_map.inputs == [split] and expand.inputs == [chat_map]
    assert text_map.parallelism == 3
    assert merge.branches == {"text": text_map, "chat": expand}
    assert pipe._tail is merge


def test_branch_hands_each_function_its_own_branch() -> None:
    seen: dict[str, Branch] = {}

    def capture(name: str, add: bool) -> Any:
        def build(builder: Branch) -> Branch:
            seen[name] = builder
            return builder.decode_text() if add else builder

        return build

    _branch_pipeline().branch(
        _route, {"text": capture("text", True), "chat": capture("chat", False)}
    )

    assert repr(seen["text"]) == "Branch('text', decode_text)"
    assert repr(seen["chat"]) == "Branch('chat', passthrough)"


def test_passthrough_branch_has_no_op_and_merges_from_the_split() -> None:
    pipe = _branch_pipeline().branch(
        _route,
        {"text": lambda b: b, "chat": lambda b: b.expand_chat()},
        default="text",
    )

    _, chat = pipe._graph.nodes
    (split,) = pipe._graph.splits
    (merge,) = pipe._graph.merges
    assert split.router.default == "text"
    assert split.router.branches == ("text", "chat")
    assert chat.name == "expand_chat" and chat.inputs == [split]
    # The merge reads "text" records straight from the split.
    assert merge.branches == {"text": split, "chat": chat}


def test_every_branch_may_be_a_passthrough() -> None:
    pipe = _branch_pipeline().branch(_route, {"text": lambda b: b, "chat": lambda b: b})

    assert _names(pipe._graph.nodes) == ["fetch"]
    (split,) = pipe._graph.splits
    (merge,) = pipe._graph.merges
    assert split.input is pipe._fetch_node
    assert merge.branches == {"text": split, "chat": split}
    assert pipe._tail is merge


@pytest.mark.parametrize(
    ("kwargs", "error", "match"),
    [
        ({"by": _route, "branches": {}}, ValueError, "at least one branch"),
        (
            {"by": _route, "branches": {"": lambda b: b.expand_chat()}},
            ValueError,
            "non-empty strings",
        ),
        (
            {
                "by": _route,
                "branches": {"chat": lambda b: b.expand_chat()},
                "default": "text",
            },
            ValueError,
            "default='text' names no branch",
        ),
        (
            {"by": "chat", "branches": {"chat": lambda b: b.expand_chat()}},
            TypeError,
            "callable `by`",
        ),
        (
            {"by": _route, "branches": {"chat": lambda b: None}},
            TypeError,
            "must return the Branch it received",
        ),
    ],
)
def test_branch_rejects_invalid_arguments_and_leaves_the_graph_as_it_was(
    kwargs: dict[str, Any], error: type[Exception], match: str
) -> None:
    pipe = _branch_pipeline().map_transform(_identity)
    nodes_before = list(pipe._graph.nodes)
    tail_before = pipe._tail

    with pytest.raises(error, match=match):
        pipe.branch(**kwargs)

    assert pipe._graph.nodes == nodes_before
    assert pipe._graph.splits == [] and pipe._graph.merges == []
    assert pipe._tail is tail_before


def test_branch_cannot_directly_follow_another_branch() -> None:
    pipe = _branch_pipeline().branch(
        _route, {"text": lambda b: b.decode_text(), "chat": lambda b: b.expand_chat()}
    )

    with pytest.raises(ValueError, match="cannot follow another branch"):
        pipe.branch(_route, {"text": lambda b: b.decode_text()})

    # An op in between reads the first merge, so a second split works, and
    # each branch() call gets its own split and merge names.
    pipe.map_transform(_identity).branch(_route, {"text": lambda b: b.decode_text()})
    first, second = pipe._graph.splits
    assert (first.name, second.name) == ("split0", "split1")
    assert _names(pipe._graph.merges) == ["merge0", "merge1"]
    assert isinstance(second.input.inputs[0], Merge)
    assert isinstance(pipe._tail, Merge) and isinstance(pipe._tail.split, Split)


def _two_component_pipeline() -> Pipeline:
    """A source mixing components "a" and "b"."""
    datasets = [
        Dataset.from_dict(name, {0: InMemoryShard([{"text": name}] * 4)})
        for name in ("a", "b")
    ]
    work = StaticMixtureWorkSource(datasets, {"a": 1.0, "b": 1.0}, chunk_size=2)
    return Pipeline(work)


def _grouped_packer(groups: dict[str, list[str]]) -> Any:
    def add(branch: Branch) -> Branch:
        return branch.pack_sequences(10, num_bins=2, homogeneity="group", groups=groups)

    return add


def test_branch_checks_a_packer_s_groups_against_the_source() -> None:
    pipe = _two_component_pipeline().map_transform(_identity)
    nodes_before = list(pipe._graph.nodes)

    with pytest.raises(ValueError, match="nope"):
        pipe.branch(
            _route,
            {"text": lambda b: b, "chat": _grouped_packer({"g": ["a", "nope"]})},
        )

    assert pipe._graph.nodes == nodes_before
    assert pipe._graph.splits == [] and pipe._graph.merges == []


def test_branch_ignores_the_groups_of_a_packer_that_failed_to_build() -> None:
    pipe = _two_component_pipeline().map_transform(_identity)

    def fall_back(branch: Branch) -> Branch:
        # first_fit pack_flat needs a pad_token_id, so this packer never builds.
        with pytest.raises(ValueError, match="pad_token_id"):
            branch.pack_flat(
                10, num_bins=1, homogeneity="group", groups={"g": ["nope"]}
            )
        return branch.pack_sequences(10, num_bins=1)

    pipe.branch(_route, {"text": fall_back})

    assert pipe._graph.nodes[-1].name == "pack_sequences"


def test_branch_warns_at_its_call_of_components_in_no_group() -> None:
    pipe = _two_component_pipeline()

    with pytest.warns(UserWarning, match=r"components \['b'\] are in no group") as seen:
        pipe.branch(_route, {"text": _grouped_packer({"g": ["a"]})})

    assert [record.filename for record in seen] == [__file__]
    (held,) = pipe._graph.nodes[1:]
    assert held.name == "pack_sequences"


def test_branch_invalidates_the_cached_plan() -> None:
    pipe = _branch_pipeline().map_transform(_identity)
    pipe.explain()
    assert pipe._plan is not None

    pipe.branch(_route, {"text": lambda b: b})

    assert pipe._plan is None


def test_collate_defaults_to_sample_batch_to_training() -> None:
    assert (
        inspect.signature(Pipeline.collate).parameters["fn"].default
        is SampleBatch.to_training
    )


def test_collate_checks_batch_and_keywords_without_mutating_the_builder() -> None:
    pipe = Pipeline(FakeIndexableWorkSource(make_inmem_dataset("tiny", [{"x": 1}])))
    with pytest.raises(ValueError, match="preceding batch"):
        pipe.collate()
    pipe.batch(2).map_batch(lambda batch: batch)
    with pytest.raises(TypeError, match="return_lables"):
        pipe.collate(return_lables=True)
    training = pipe.collate()
    lengths = pipe.collate(lambda batch: len(batch.records))
    assert training.pipeline is lengths.pipeline is pipe
    assert lengths.options(mtp_prefetch=1) is lengths
    assert pipe.map_batch(lambda batch: batch) is pipe


def test_collate_validates_decorated_callable_before_iteration() -> None:
    pipe = Pipeline(
        FakeIndexableWorkSource(make_inmem_dataset("tiny", [{"x": 1}]))
    ).batch(1)

    def prepare(batch: SampleBatch, *, limit: int) -> int:
        return min(len(batch.records), limit)

    @wraps(prepare)
    def decorated(*args: Any, **kwargs: Any) -> int:
        return prepare(*args, **kwargs)

    with pytest.raises(TypeError, match="limti"):
        pipe.collate(decorated, limit=2, limti=2)
    with pytest.raises(TypeError, match="limit"):
        pipe.collate(decorated)
    pipe.collate(decorated, limit=2)


@pytest.mark.parametrize(
    ("worker_ctx", "mtp_ctx", "expect_discovery"),
    [
        ("fork", "spawn", True),
        ("spawn", "fork", True),
        ("spawn", "forkserver", False),
    ],
)
def test_cloud_preparation_precedes_token_calibration(
    monkeypatch: pytest.MonkeyPatch,
    worker_ctx: str,
    mtp_ctx: str,
    expect_discovery: bool,
) -> None:
    work = Mock(requires_token_priming=True, datasets_by_id={})
    pipe = Pipeline(work).options(
        mtp_mode=True, mp_context=worker_ctx, mtp_mp_context=mtp_ctx
    )
    calls: list[str] = []
    work.prime.side_effect = lambda **kwargs: calls.append("prime")
    monkeypatch.setattr(
        "zephon._internal.pipeline.prepare_cloud_catalogs_for_fork",
        lambda datasets, options, *, fork_required: calls.append("discover"),
    )
    pipe._prime_worksource()
    assert calls == (["discover", "prime"] if expect_discovery else ["prime"])


@pytest.mark.parametrize(
    ("runner", "launch_mtp", "mtp_ctx", "entry", "fork_required"),
    [
        ("inline", False, None, "iteration", None),
        ("process", False, None, "iteration", True),
        ("process", True, "spawn", "iteration", None),
        ("inline", True, None, "iteration", True),
        ("process", True, "spawn", "checkpoint", False),
    ],
)
def test_cloud_preparation_for_pinned_mixture(
    runner: str,
    launch_mtp: bool,
    mtp_ctx: str | None,
    entry: pipeline_module._StartupEntry,
    fork_required: bool | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipe = Pipeline(Mock(_priming_may_start_workers=False)).options(
        runner=runner, mp_context="fork", mtp_mp_context=mtp_ctx
    )
    prepare = Mock()
    monkeypatch.setattr(
        "zephon._internal.pipeline.prepare_cloud_catalogs_for_fork", prepare
    )
    pipe._prepare_cloud_for_startup(launch_mtp=launch_mtp, entry=entry)
    if fork_required is not None:
        prepare.assert_called_once_with(
            pipe.ws.datasets_by_id,
            pipe._options.io_options,
            fork_required=fork_required,
        )
    else:
        prepare.assert_not_called()


def test_iteration_checks_for_fork_before_reusing_checkpoint_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipe = _branch_pipeline().options(runner="process", mp_context="fork")
    engine = Mock(_closed=False)
    pipe._engine = engine
    guard = Mock(side_effect=RuntimeError("unsafe fork"))
    monkeypatch.setattr(pipeline_module, "check_obstore_before_fork", guard)
    with pytest.raises(RuntimeError, match="unsafe fork"):
        pipe._build_raw_iter()
    engine.build_iter.assert_not_called()


@pytest.mark.parametrize(
    ("worker_ctx", "mtp_ctx"), [("fork", "spawn"), ("spawn", "fork")]
)
def test_torch_wrapper_does_not_commit_the_trainer_to_a_fork(
    monkeypatch: pytest.MonkeyPatch,
    worker_ctx: str,
    mtp_ctx: str,
) -> None:
    pytest.importorskip("torch")
    work = Mock(
        requires_token_priming=True, _priming_may_start_workers=True, datasets_by_id={}
    )
    pipe = Pipeline(work).options(
        runner="process", mtp_mode=True, mp_context=worker_ctx, mtp_mp_context=mtp_ctx
    )
    prepare = Mock()
    monkeypatch.setattr(
        "zephon._internal.pipeline.prepare_cloud_catalogs_for_fork", prepare
    )
    pipe.to_torch_dataset()
    prepare.assert_called_once_with({}, pipe._options.io_options, fork_required=False)
    work.prime.assert_called_once()


def test_start_requires_mtp() -> None:
    with pytest.raises(RuntimeError, match="mtp_mode=True"):
        Pipeline(Mock()).options(mtp_mode=False).start()


def test_start_reuses_runtime_and_blocks_live_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = Mock()
    monkeypatch.setattr("zephon._internal.mtp.MTPPipeline", factory)
    work = Mock(requires_token_priming=False)
    pipe = Pipeline(work).options(mtp_mode=True, auto_validation="off")
    factory.return_value.convert = pipeline_module._raw_item
    pipe.start()
    pipe.start()
    assert factory.call_count == 1
    with pytest.raises(RuntimeError, match="Close"):
        pipe.options(max_workers=2)
    with pytest.raises(RuntimeError, match="Close"):
        pipe.enable_observability()
    pipe.close()
    pipe.close()
    factory.return_value.close.assert_called_once_with()
    assert pipe.mtp_queue_stats() is None


def test_failed_mtp_launch_preserves_saved_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipe = Pipeline(Mock(requires_token_priming=False)).options(
        mtp_mode=True, auto_validation="off"
    )
    checkpoint = {"completed": True}
    pipe._last_state = checkpoint
    pipe._mtp_started = True
    monkeypatch.setattr(
        "zephon._internal.mtp.MTPPipeline", Mock(side_effect=OSError("launch failed"))
    )
    with pytest.raises(OSError, match="launch failed"):
        pipe.start()
    assert pipe.checkpoint() is checkpoint


def test_checkpoint_timeout_allows_warmup_to_restart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pipe = Pipeline(Mock(requires_token_priming=False)).options(
        mtp_mode=True, auto_validation="off"
    )
    first, second = Mock(_closed=False), Mock()

    def timeout():
        first._closed = True
        raise RuntimeError("Checkpoint timed out")

    first.checkpoint.side_effect = timeout
    monkeypatch.setattr(
        "zephon._internal.mtp.MTPPipeline", Mock(side_effect=[first, second])
    )
    pipe.start()
    with pytest.raises(RuntimeError, match="timed out"):
        pipe.checkpoint()
    pipe.start()
    assert pipe._sp is second
    pipe.close()
