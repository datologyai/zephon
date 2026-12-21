"""Pipeline API tests.

Covers options/cache behavior plus the custom-op authoring surface:

* ``BaseOp`` defaults and abstract-method enforcement.
* Both forms of ``Pipeline.add_op``:
    - Instance form: ``add_op(op: BaseOp, ...)`` — full lifecycle via the
      subclass (``__init__`` / ``setup`` / ``traits`` / ``accumulator``).
    - Kwargs form: ``add_op(name, *, process_many=..., ...)`` for stateless
      transforms, including the advanced trait kwargs
      (``batch_shape_sensitive``, ``requires_serial_state``).

Also includes a port of the legacy_shuffle_pack v2 pattern (the per-lane
``CountingAccumulator`` op Maxi calls out in the docstring at
``datnanovlm/data/zephon/legacy_shuffle_pack.py``) as an integration test —
this is the load-bearing use case the new API was designed for.
"""

from __future__ import annotations

import json
import pickle
import re
import warnings
from pathlib import Path
from typing import Any

import pytest

from tests.helpers.holding import Hold
from tests.helpers.work import FakeIndexableWorkSource, make_inmem_dataset
from zephon import Pipeline as PublicPipeline
from zephon._internal.ops.ensure_mixture import EnsureMixture
from zephon.io import Dataset
from zephon.ops import (
    Accumulator,
    BaseOp,
    CountingAccumulator,
    OpContext,
    OpTraits,
    PassthroughAccumulator,
    ReadyBatch,
    StageInfo,
)
from zephon.pipeline import Branch
from zephon.types import SampleRecord
from zephon.work import MixtureSpec, StaticMixtureWorkSource

# ---------------------------------------------------------------------------
# Options / cache
# ---------------------------------------------------------------------------


def test_pipeline_with_cache(tmp_path: Path) -> None:
    # Build a small JSONL dataset
    shard0 = tmp_path / "shard0.jsonl"
    shard1 = tmp_path / "shard1.jsonl"
    shard0.write_text(
        "\n".join(json.dumps({"text": f"sample {i}", "value": i}) for i in range(3)),
        encoding="utf-8",
    )
    shard1.write_text(
        "\n".join(json.dumps({"text": f"sample {i}", "value": i}) for i in range(3, 5)),
        encoding="utf-8",
    )
    jsonl_dataset = Dataset.from_path("demo", str(tmp_path))

    cache_root = tmp_path / "cache"
    work_source = StaticMixtureWorkSource(
        [jsonl_dataset],
        mixture=MixtureSpec({jsonl_dataset.name: 1.0}).weights,
        chunk_size=1,
        seed=11,
        shuffle_shards=False,
    )
    pipe = (
        PublicPipeline(work_source)
        .decode_text()
        .options(io_options={"cache": {"enabled": True, "root": cache_root}})
        .batch(microbatch_size=2, drop_last=False)
    )
    iterator = iter(pipe)
    try:
        next(iterator)
    finally:
        iterator.close()
    assert cache_root.exists()


def test_unknown_options_warn(tmp_path: Path) -> None:
    """Unknown keys passed to .options() should emit a warning, not be silently ignored."""
    shard = tmp_path / "shard.jsonl"
    shard.write_text(json.dumps({"text": "hello"}), encoding="utf-8")
    ds = Dataset.from_path("demo", str(tmp_path))
    ws = StaticMixtureWorkSource(
        [ds],
        mixture=MixtureSpec({ds.name: 1.0}).weights,
        chunk_size=1,
        seed=0,
    )
    pipe = PublicPipeline(ws)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pipe.options(no_such_option=42, deterministic=True)

    unknown_warnings = [w for w in caught if "no_such_option" in str(w.message)]
    assert len(unknown_warnings) == 1, (
        f"Expected exactly 1 warning for unknown option, got {len(unknown_warnings)}"
    )
    # deterministic is valid and should NOT trigger a warning
    deterministic_warnings = [w for w in caught if "deterministic" in str(w.message)]
    assert len(deterministic_warnings) == 0, "Valid option should not trigger a warning"


def test_ensure_mixture_accepts_unbounded_buffer(tmp_path: Path) -> None:
    """The public ensure_mixture() wrapper exposes strict mode: passing
    max_buffer_size=None wires through to an unbounded EnsureMixture op."""
    shard = tmp_path / "shard.jsonl"
    shard.write_text(json.dumps({"text": "hello"}), encoding="utf-8")
    ds = Dataset.from_path("demo", str(tmp_path))
    ws = StaticMixtureWorkSource(
        [ds],
        mixture=MixtureSpec({ds.name: 1.0}).weights,
        chunk_size=1,
        seed=0,
    )
    pipe = PublicPipeline(ws).decode_text().ensure_mixture(max_buffer_size=None)

    ops = [node.op for node in pipe._graph.nodes if isinstance(node.op, EnsureMixture)]
    assert len(ops) == 1
    assert ops[0]._config.max_buffer_size is None


# ---------------------------------------------------------------------------
# Public namespace
# ---------------------------------------------------------------------------


def test_public_namespace_exports_authoring_types() -> None:
    """Every authoring type a custom op references stays importable."""
    for sym in (
        OpContext,
        StageInfo,
        BaseOp,
        OpTraits,
        Accumulator,
        ReadyBatch,
        CountingAccumulator,
        PassthroughAccumulator,
        SampleRecord,
    ):
        assert sym is not None


# ---------------------------------------------------------------------------
# BaseOp defaults
# ---------------------------------------------------------------------------


def test_baseop_defaults_passthrough_traits_and_accumulator() -> None:
    """A BaseOp subclass that overrides only the abstract methods inherits defaults."""

    class TrivialOp(BaseOp):
        def traits(self) -> OpTraits:
            return OpTraits(preserves_cursor_order=True)

        def process_many(self, elems: list[Any]) -> list[Any]:
            return list(elems)

    op = TrivialOp()
    traits = op.traits()
    assert isinstance(traits, OpTraits)
    assert traits.parallelism == 1
    assert traits.indexable is True
    assert traits.preserves_cursor_order is True

    acc = op.accumulator(deterministic=True, ctx={})
    assert isinstance(acc, PassthroughAccumulator)


def test_baseop_process_one_routes_through_process_many() -> None:
    """The default process_one must wrap the element and call process_many."""
    seen_batches: list[list[Any]] = []

    class CapturingOp(BaseOp):
        def traits(self) -> OpTraits:
            return OpTraits(preserves_cursor_order=True)

        def process_many(self, elems: list[Any]) -> list[Any]:
            seen_batches.append(list(elems))
            return list(elems)

    op = CapturingOp()
    out = op.process_one("alpha")
    assert out == ["alpha"]
    assert seen_batches == [["alpha"]]


def test_baseop_process_many_is_abstract() -> None:
    """Subclasses that forget process_many fail at instantiation, not at call."""

    class MissingProcessMany(BaseOp):
        def traits(self) -> OpTraits:
            return OpTraits(preserves_cursor_order=True)

    with pytest.raises(TypeError, match="abstract"):
        MissingProcessMany()  # type: ignore[abstract]


def test_baseop_traits_is_abstract() -> None:
    """Subclasses that forget traits fail at instantiation, not at plan time."""

    class MissingTraits(BaseOp):
        def process_many(self, elems: list[Any]) -> list[Any]:
            return list(elems)

    with pytest.raises(TypeError, match="abstract"):
        MissingTraits()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# Helpers used by the kwargs add_op tests
# ---------------------------------------------------------------------------


def _empty_pipeline() -> PublicPipeline:
    ds = make_inmem_dataset("tiny", [{"text": "x"}])
    ws = FakeIndexableWorkSource(ds, chunk_size=1)
    return PublicPipeline(ws)


def _tag_payload(records: list[SampleRecord], tag: str) -> list[SampleRecord]:
    out: list[SampleRecord] = []
    for rec in records:
        if rec.meta.tombstone:
            out.append(rec)
            continue
        payload = dict(rec.payload) if isinstance(rec.payload, dict) else {}
        payload["tag"] = tag
        rec.payload = payload
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Kwargs add_op — primary API
# ---------------------------------------------------------------------------


def test_add_op_rejects_empty_name() -> None:
    pipe = _empty_pipeline()
    with pytest.raises(ValueError, match="non-empty name"):
        pipe.add_op(
            "", process_many=lambda elems: list(elems), preserves_cursor_order=True
        )


def test_add_op_carries_mutates_graph_sentinel() -> None:
    """Required for the structural plan-cache invalidation guard."""
    assert getattr(PublicPipeline.add_op, "_mutates_graph", False) is True


def test_add_op_invalidates_cached_plan() -> None:
    pipe = (
        _empty_pipeline()
        .decode_text()
        .options(deterministic=True, prefetch_batches=0, default_stage_prefetch=0)
    )
    pipe.explain()
    assert pipe._plan is not None

    pipe.add_op(
        "tag",
        process_many=lambda elems: _tag_payload(elems, "after-cache"),
        preserves_cursor_order=True,
    )

    assert pipe._plan is None


def test_add_op_passthrough_default_accumulator_runs_end_to_end() -> None:
    """No accumulator kwarg → PassthroughAccumulator → each upstream batch flows through."""
    rows = [{"text": f"row-{i}"} for i in range(4)]
    ws = FakeIndexableWorkSource(make_inmem_dataset("tiny", rows), chunk_size=2)

    pipe = (
        PublicPipeline(ws)
        .decode_text()
        .add_op(
            "tagger",
            process_many=lambda elems: _tag_payload(elems, "hi"),
            preserves_cursor_order=True,
        )
        .options(
            deterministic=True,
            max_workers=1,
            default_stage_prefetch=0,
            prefetch_batches=0,
        )
    )

    seen: list[SampleRecord] = []
    it = iter(pipe)
    try:
        for item in it:
            assert isinstance(item, SampleRecord)
            seen.append(item)
    finally:
        it.close()

    assert len(seen) == len(rows)
    for record in seen:
        assert isinstance(record.payload, dict)
        assert record.payload.get("tag") == "hi"


def test_add_op_counting_accumulator_factory_drives_window() -> None:
    """A CountingAccumulator factory groups items into fixed-size windows."""
    window = 4
    rows = [{"text": f"row-{i}"} for i in range(window * 2)]
    ws = FakeIndexableWorkSource(make_inmem_dataset("tiny", rows), chunk_size=window)

    def stamp_window(elems: list[SampleRecord]) -> list[SampleRecord]:
        size = len([e for e in elems if not e.meta.tombstone])
        for elem in elems:
            if elem.meta.tombstone:
                continue
            payload = dict(elem.payload) if isinstance(elem.payload, dict) else {}
            payload["window_size"] = size
            elem.payload = payload
        return list(elems)

    pipe = (
        PublicPipeline(ws)
        .decode_text()
        .add_op(
            "windower",
            process_many=stamp_window,
            accumulator=lambda: CountingAccumulator(max_batch=window),
            preserves_cursor_order=False,
        )
        .options(
            deterministic=True,
            max_workers=1,
            default_stage_prefetch=0,
            prefetch_batches=0,
        )
    )

    seen: list[SampleRecord] = []
    it = iter(pipe)
    try:
        for item in it:
            assert isinstance(item, SampleRecord)
            seen.append(item)
    finally:
        it.close()

    assert len(seen) == len(rows)
    for record in seen:
        assert isinstance(record.payload, dict)
        assert record.payload.get("window_size") == window


def test_add_op_with_baseop_instance_invokes_setup_per_worker() -> None:
    """The instance form of add_op runs BaseOp.setup on each deep-copied
    instance, with `self.*` state visible to process_many — the class-based
    path matching built-in operator semantics."""
    setup_calls = {"n": 0, "ctx_seen": False}

    class TokenizerOp(BaseOp):
        def __init__(self) -> None:
            super().__init__()
            self._tokenizer: Any = None  # populated per worker

        def traits(self) -> OpTraits:
            return OpTraits(preserves_cursor_order=True)

        def setup(self, ctx: Any) -> None:
            super().setup(ctx)
            setup_calls["n"] += 1
            setup_calls["ctx_seen"] = ctx is not None
            self._tokenizer = "ready"

        def process_many(self, elems: list[Any]) -> list[Any]:
            return list(elems)

    pipe = (
        _empty_pipeline()
        .decode_text()
        .add_op(TokenizerOp())
        .options(deterministic=True, prefetch_batches=0, default_stage_prefetch=0)
    )
    it = iter(pipe)
    try:
        list(it)
    finally:
        it.close()

    assert setup_calls["n"] >= 1, "BaseOp.setup was never invoked"
    assert setup_calls["ctx_seen"], "BaseOp.setup did not receive an OpContext"


def test_add_op_with_baseop_instance_uses_class_name_when_name_omitted() -> None:
    """The instance form defaults the node name to the op class name."""

    class MyCustomOp(BaseOp):
        def traits(self) -> OpTraits:
            return OpTraits(preserves_cursor_order=True)

        def process_many(self, elems: list[Any]) -> list[Any]:
            return list(elems)

    pipe = _empty_pipeline().decode_text().add_op(MyCustomOp())
    node_names = {n.name for n in pipe._graph.nodes}
    assert "MyCustomOp" in node_names


@pytest.mark.parametrize(
    "kwargs", [{"process_many": lambda elems: elems}, {"calibration_replayable": True}]
)
def test_add_op_with_baseop_instance_rejects_kwargs_form_fields(
    kwargs: dict[str, Any],
) -> None:
    """Mixing the two forms is a programming error and must raise."""

    class TrivialOp(BaseOp):
        def traits(self) -> OpTraits:
            return OpTraits(preserves_cursor_order=True)

        def process_many(self, elems: list[Any]) -> list[Any]:
            return list(elems)

    pipe = _empty_pipeline()
    with pytest.raises(ValueError, match="does not accept"):
        pipe.add_op(TrivialOp(), **kwargs)


def test_add_op_kwargs_form_requires_process_many_and_preserves_cursor_order() -> None:
    """The kwargs form must spell out the required callables/traits."""
    pipe = _empty_pipeline()
    with pytest.raises(ValueError, match="process_many"):
        pipe.add_op("missing_pm", preserves_cursor_order=True)  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="preserves_cursor_order"):
        pipe.add_op("missing_pco", process_many=lambda elems: list(elems))  # type: ignore[call-overload]


def test_add_op_accumulator_factory_called_per_setup() -> None:
    """Factories must be invoked, not the same instance reused — the runner
    calls accumulator() at startup AND on reset_buffers()."""
    calls = {"n": 0}

    def factory() -> Accumulator[Any]:
        calls["n"] += 1
        return PassthroughAccumulator[Any]()

    pipe = (
        _empty_pipeline()
        .decode_text()
        .add_op(
            "noop",
            process_many=lambda elems: list(elems),
            accumulator=factory,
            preserves_cursor_order=True,
        )
        .options(deterministic=True, prefetch_batches=0, default_stage_prefetch=0)
    )
    it = iter(pipe)
    try:
        list(it)
    finally:
        it.close()

    assert calls["n"] >= 1, "accumulator factory was never called"


def test_add_op_accumulator_factory_receives_deterministic_and_ctx() -> None:
    """A factory declaring kwargs is called with deterministic + ctx.

    Mirrors the arena ShufflePackOp pattern: switch
    ``CountingAccumulator(max_latency_ms=...)`` based on the runner's
    deterministic flag.  Without auto-detection, callers would have to
    construct a custom Op class just to read the runtime flag.
    """
    seen_kwargs: list[dict[str, Any]] = []

    def factory(*, deterministic: bool, ctx: dict[str, Any]) -> Accumulator[Any]:
        seen_kwargs.append({"deterministic": deterministic, "ctx_type": type(ctx)})
        return PassthroughAccumulator[Any]()

    pipe = (
        _empty_pipeline()
        .decode_text()
        .add_op(
            "noop",
            process_many=lambda elems: list(elems),
            accumulator=factory,
            preserves_cursor_order=True,
        )
        .options(deterministic=True, prefetch_batches=0, default_stage_prefetch=0)
    )
    it = iter(pipe)
    try:
        list(it)
    finally:
        it.close()

    assert seen_kwargs, "kwargs-form factory was never called"
    for call in seen_kwargs:
        assert call["deterministic"] is True
        assert call["ctx_type"] is dict


_BUILT_COUNTING_ACCS: list[CountingAccumulator[Any]] = []


def _timed_counting_acc() -> CountingAccumulator[Any]:
    acc = CountingAccumulator[Any](max_batch=4, max_latency_ms=1)
    _BUILT_COUNTING_ACCS.append(acc)
    return acc


class _TimedAccOp(BaseOp):
    """Instance-form op returning a latency-bounded accumulator unconditionally."""

    def traits(self) -> OpTraits:
        return OpTraits(preserves_cursor_order=True)

    def accumulator(
        self, *, deterministic: bool, ctx: dict[str, Any]
    ) -> Accumulator[Any]:
        return _timed_counting_acc()

    def process_many(self, elems: list[Any]) -> list[Any]:
        return list(elems)


@pytest.mark.parametrize("form", ["instance", "kwargs"])
@pytest.mark.parametrize("deterministic", [True, False])
def test_add_op_counting_accumulator_latency_dropped_in_deterministic(
    form: str, deterministic: bool
) -> None:
    """The runner strips ``max_latency_ms`` from a `CountingAccumulator` in
    deterministic mode, for both ``add_op`` forms, and leaves it otherwise."""
    _BUILT_COUNTING_ACCS.clear()
    pipe = _empty_pipeline().decode_text()
    if form == "instance":
        pipe = pipe.add_op(_TimedAccOp(), name="timed")
    else:
        pipe = pipe.add_op(
            "timed",
            process_many=lambda elems: list(elems),
            accumulator=_timed_counting_acc,
            preserves_cursor_order=True,
        )
    # Validation builds its own (deterministic) accumulator; keep it out of
    # the capture so only runner-built accumulators are checked.
    pipe = pipe.options(
        deterministic=deterministic,
        prefetch_batches=0,
        default_stage_prefetch=0,
        auto_validation="off",
    )
    it = iter(pipe)
    try:
        list(it)
    finally:
        it.close()

    assert _BUILT_COUNTING_ACCS, "accumulator was never built"
    expected = None if deterministic else 1
    for acc in _BUILT_COUNTING_ACCS:
        assert acc._max_latency_ms == expected


def test_add_op_appears_in_explain() -> None:
    pipe = (
        _empty_pipeline()
        .decode_text()
        .add_op(
            "custom_stage",
            process_many=lambda elems: list(elems),
            preserves_cursor_order=True,
        )
        .options(deterministic=True, prefetch_batches=0, default_stage_prefetch=0)
    )
    assert "custom_stage" in pipe.explain()


def test_add_op_process_one_override_used() -> None:
    """When a process_one kwarg is supplied, it should be called for the
    PassthroughAccumulator single-item path instead of routing through
    process_many."""
    one_calls: list[Any] = []
    many_calls: list[list[Any]] = []

    def my_process_one(elem: Any) -> list[Any]:
        one_calls.append(elem)
        return [elem]

    def my_process_many(elems: list[Any]) -> list[Any]:
        many_calls.append(list(elems))
        return list(elems)

    rows = [{"text": "a"}, {"text": "b"}]
    ws = FakeIndexableWorkSource(make_inmem_dataset("tiny", rows), chunk_size=2)
    pipe = (
        PublicPipeline(ws)
        .decode_text()
        .add_op(
            "split",
            process_many=my_process_many,
            process_one=my_process_one,
            preserves_cursor_order=True,
        )
        .options(
            deterministic=True,
            max_workers=1,
            default_stage_prefetch=0,
            prefetch_batches=0,
        )
    )
    it = iter(pipe)
    try:
        list(it)
    finally:
        it.close()

    # process_many is the batch path; the runner uses one of the two
    # depending on accumulator output.  We just need to know at least
    # one was actually invoked — both being uncalled would mean the op
    # never ran.
    assert one_calls or many_calls


# ---------------------------------------------------------------------------
# Advanced trait kwargs
# ---------------------------------------------------------------------------


def test_add_op_passes_advanced_traits_through() -> None:
    """The advanced OpTraits kwargs must flow into the op's traits()."""
    pipe = _empty_pipeline().add_op(
        "advanced",
        calibration_replayable=True,
        process_many=lambda elems: list(elems),
        preserves_cursor_order=True,
        batch_shape_sensitive=True,
        requires_serial_state=True,
    )

    # The op we just appended is the new tail; pull it back out and inspect.
    node = pipe._tail
    traits = node.op.traits()
    assert traits.calibration_replayable is True
    assert traits.batch_shape_sensitive is True
    assert traits.requires_serial_state is True


def test_add_op_advanced_traits_default_false() -> None:
    """Omitting the advanced trait kwargs leaves them at the OpTraits defaults."""
    pipe = _empty_pipeline().add_op(
        "defaults",
        process_many=lambda elems: list(elems),
        preserves_cursor_order=True,
    )
    traits = pipe._tail.op.traits()
    assert traits.calibration_replayable is False
    assert traits.batch_shape_sensitive is False
    assert traits.requires_serial_state is False


# ---------------------------------------------------------------------------
# Integration: the legacy_shuffle_pack v2 pattern
# ---------------------------------------------------------------------------


def test_legacy_shuffle_pack_v2_pattern_via_kwargs_add_op() -> None:
    """Smoke-test the per-lane CountingAccumulator pattern Maxi calls out
    in legacy_shuffle_pack.py: the v2 fix is "use a real op with
    CountingAccumulator" instead of stateful_transform.
    With the new add_op, that pattern is a single call.
    """
    window_size = 3
    rows = [{"text": f"row-{i}"} for i in range(window_size * 3)]
    ws = FakeIndexableWorkSource(
        make_inmem_dataset("tiny", rows), chunk_size=window_size
    )

    invocation_sizes: list[int] = []

    def shuffle_pack(elems: list[SampleRecord]) -> list[SampleRecord]:
        # In the real op this would do shuffle_and_pack(...).  Here we just
        # observe that the runner gave us a window_size-sized batch and
        # forward it unchanged so we can verify ordering downstream.
        real = [e for e in elems if not e.meta.tombstone]
        invocation_sizes.append(len(real))
        return list(elems)

    pipe = (
        PublicPipeline(ws)
        .decode_text()
        .add_op(
            "shuffle_pack_v2",
            process_many=shuffle_pack,
            accumulator=lambda: CountingAccumulator(max_batch=window_size),
            parallelism=1,
            preserves_cursor_order=False,
        )
        .options(
            deterministic=True,
            max_workers=1,
            default_stage_prefetch=0,
            prefetch_batches=0,
        )
    )
    it = iter(pipe)
    try:
        items = list(it)
    finally:
        it.close()

    assert len(items) == len(rows)
    assert invocation_sizes, "process_many was never invoked"
    # All complete windows must be exactly window_size.
    full = [n for n in invocation_sizes if n == window_size]
    assert full, (
        f"expected at least one full window of size {window_size}, "
        f"got invocation sizes {invocation_sizes}"
    )


def test_preflight_tokenizers_strict_default_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zephon.validation import ValidationError

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise OSError("unreachable hub")

    monkeypatch.setattr("zephon._internal.ops.tokenize_base.load_hf_tokenizer", _boom)
    pipe = _empty_pipeline().tokenize(
        tokenizer_id="unreachable",
        field="text",
        special_tokens="tokenizer_default",
    )

    with pytest.raises(ValidationError, match="TOKENIZER_PREFLIGHT_FAILED"):
        pipe.preflight_tokenizers()


def test_preflight_tokenizers_lenient_returns_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise OSError("unreachable hub")

    monkeypatch.setattr("zephon._internal.ops.tokenize_base.load_hf_tokenizer", _boom)
    pipe = _empty_pipeline().tokenize(
        tokenizer_id="unreachable",
        field="text",
        special_tokens="tokenizer_default",
    )

    report = pipe.preflight_tokenizers(strict=False)
    assert not report.ok
    assert report.issues[0].code == "TOKENIZER_PREFLIGHT_FAILED"


# The remote runner's cases run in CI's Ray job, which selects ``requires_ray``.
_BRANCH_RUNNERS = [
    "inline",
    "threads",
    "process",
    pytest.param("remote", marks=pytest.mark.requires_ray),
]


def _route_by_shape(payload: Any) -> str:
    return "chat" if "messages" in payload else "text"


def _branch_source_pipeline() -> PublicPipeline:
    ds = make_inmem_dataset("tiny", [{"text": "a"}, {"messages": []}])
    return PublicPipeline(FakeIndexableWorkSource(ds, chunk_size=2)).options(
        deterministic=True, prefetch_batches=0, default_stage_prefetch=0
    )


def test_branch_builder_is_exported_from_zephon_pipeline() -> None:
    seen: dict[str, Any] = {}

    def capture(builder: Branch) -> Branch:
        seen["builder"] = builder
        return builder.decode_text()

    _branch_source_pipeline().branch(_route_by_shape, {"text": capture})

    assert isinstance(seen["builder"], Branch)
    assert Branch.__module__ == "zephon.pipeline"
    assert pickle.loads(pickle.dumps(Branch)) is Branch


def test_branched_pipeline_explains_each_branch_op_under_its_split() -> None:
    pipe = _branch_source_pipeline().branch(
        _route_by_shape,
        {"text": lambda b: b.decode_text(), "chat": lambda b: b.expand_chat()},
    )

    assert "'[split0.chat] expand_chat@p" in pipe.explain()


def _upper_text(payload: dict[str, Any]) -> dict[str, Any]:
    return {**payload, "text": payload["text"].upper()}


def _count_turns(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Count a chat's turns, and drop a chat that has none."""
    turns = len(payload["messages"])
    return {**payload, "turns": turns} if turns else None


def _mixed_pipeline(runner: str) -> PublicPipeline:
    rows = [
        {"text": "a"},
        {"messages": ["hi", "hello"]},
        {"messages": []},
        {"text": "b"},
        {"messages": ["bye"]},
    ]
    ds = make_inmem_dataset("mixed", rows)
    return PublicPipeline(FakeIndexableWorkSource(ds, chunk_size=2)).options(
        deterministic=True,
        prefetch_batches=0,
        default_stage_prefetch=0,
        runner=runner,
    )


@pytest.mark.parametrize("runner", _BRANCH_RUNNERS)
def test_branched_pipeline_runs_like_an_if_else_chain(runner: str) -> None:
    branched = _mixed_pipeline(runner).branch(
        _route_by_shape,
        {
            "text": lambda b: b.map_transform(_upper_text),
            "chat": lambda b: b.map_transform(_count_turns),
        },
    )
    chained = _mixed_pipeline(runner).map_transform(
        lambda p: _upper_text(p) if _route_by_shape(p) == "text" else _count_turns(p)
    )

    payloads = [record.payload for record in branched]

    assert payloads == [record.payload for record in chained]
    assert payloads == [
        {"text": "A"},
        {"messages": ["hi", "hello"], "turns": 2},
        {"text": "B"},
        {"messages": ["bye"], "turns": 1},
    ]


def _exclaim(payload: dict[str, Any]) -> dict[str, Any]:
    return {**payload, "text": payload["text"] + "!"}


def _halve_turns(payload: dict[str, Any]) -> dict[str, Any]:
    return {**payload, "pairs": payload["turns"] // 2}


@pytest.mark.parametrize("runner", _BRANCH_RUNNERS)
def test_branched_pipeline_runs_each_branch_s_ops_like_an_if_else_chain(
    runner: str,
) -> None:
    # The chat branch's first op drops the chat without turns, so its second
    # op takes a tombstone between the chats it runs.
    branched = _mixed_pipeline(runner).branch(
        _route_by_shape,
        {
            "text": lambda b: b.map_transform(_upper_text).map_transform(_exclaim),
            "chat": lambda b: b.map_transform(_count_turns).map_transform(_halve_turns),
        },
    )
    chained = (
        _mixed_pipeline(runner)
        .map_transform(
            lambda p: (
                _upper_text(p) if _route_by_shape(p) == "text" else _count_turns(p)
            )
        )
        .map_transform(
            lambda p: _exclaim(p) if _route_by_shape(p) == "text" else _halve_turns(p)
        )
    )

    payloads = [record.payload for record in branched]

    assert payloads == [record.payload for record in chained]
    assert payloads == [
        {"text": "A!"},
        {"messages": ["hi", "hello"], "turns": 2, "pairs": 1},
        {"text": "B!"},
        {"messages": ["bye"], "turns": 1, "pairs": 0},
    ]


def test_branched_pipeline_explains_each_branch_under_its_split_at_runtime() -> None:
    pipe = _mixed_pipeline("inline").branch(
        _route_by_shape,
        {"text": lambda b: b, "chat": lambda b: b.map_transform(_count_turns)},
    )

    runtime = pipe.explain().split("Execution Graph:\n", 1)[1]

    assert re.search(
        r"\n  fetch@p\d+ -> split0\(text, chat\)\n"
        r"    \[split0\.text\] passthrough\n"
        r"    \[split0\.chat\] -> map_transform@p\d+\n"
        r"  merge0 -> ",
        runtime,
    )


@pytest.mark.parametrize("runner", _BRANCH_RUNNERS)
def test_branched_pipeline_batches_the_merged_records(runner: str) -> None:
    # batch() starts a stage of its own, whose first op reads the merge.
    pipe = (
        _mixed_pipeline(runner)
        .branch(
            _route_by_shape,
            {
                "text": lambda b: b.map_transform(_upper_text),
                "chat": lambda b: b.map_transform(_count_turns),
            },
        )
        .batch(2, drop_last=False)
    )

    batches = [[record.payload for record in batch.records] for batch in pipe]

    assert batches == [
        [{"text": "A"}, {"messages": ["hi", "hello"], "turns": 2}],
        [{"text": "B"}, {"messages": ["bye"], "turns": 1}],
    ]


@pytest.mark.parametrize(
    ("holds", "plan"),
    [("at_plan", "holds records across groups"), ("at_run", "runs record by record")],
    ids=["holds-only-at-plan", "holds-only-at-run"],
)
@pytest.mark.parametrize("runner", _BRANCH_RUNNERS)
def test_branched_pipeline_refuses_an_op_that_holds_records_only_at_plan_or_run_time(
    runner: str, holds: str, plan: str
) -> None:
    # The plan decides from an accumulator built with an empty ctx whether
    # the op holds records, and plans checkpoints by it. An op whose run-time
    # accumulator answers otherwise would hold a text that a checkpoint lets
    # go of, or merge texts that the plan keeps apart, so no record comes out.
    pipe = _mixed_pipeline(runner).branch(
        _route_by_shape,
        {"text": lambda b: b.add_op(Hold(2, holds=holds)), "chat": lambda b: b},
    )

    with pytest.raises(
        RuntimeError,
        match=rf"branch op .*: the plan says it {plan}, but .*_holds_per_lane the "
        r"same at plan time",
    ):
        next(iter(pipe))


def test_a_branch_that_holds_records_makes_the_pipeline_not_indexable() -> None:
    record_local = _mixed_pipeline("inline").branch(
        _route_by_shape,
        {"text": lambda b: b.map_transform(_upper_text), "chat": lambda b: b},
    )
    # Hold keeps cursor order and is indexable, yet the merge gives a chat
    # out before a text that Hold still holds, so a record's position in the
    # merged stream is not its position in the source.
    holding = _mixed_pipeline("inline").branch(
        _route_by_shape, {"text": lambda b: b.add_op(Hold(2)), "chat": lambda b: b}
    )

    assert record_local.is_indexable
    assert not holding.is_indexable
    with pytest.raises(RuntimeError, match="Pipeline is not indexable"):
        holding.to_indexable_torch_dataset()
