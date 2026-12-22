# Copyright 2026 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""The `Branch` builder, the `_RecordOps` base and the `_mutates_graph` decorator.

The record-level methods themselves are tested through `Pipeline` in
``tests/zephon/test_pipeline*.py`` and per op under ``tests/zephon/_internal/ops``.
The packers are tested here as a `Branch` builds them, and once end to end in a
branch that tokenizes, packs, then masks.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.helpers.holding import ApplyTo, PassOthers, branch_op
from zephon import Dataset, InMemoryShard, Pipeline
from zephon._internal.ops.decode_text import DecodeText
from zephon._internal.ops.map_transform import MapTransform
from zephon._internal.ops.pack_sequences import PackSequences
from zephon._internal.record_ops import Branch, _mutates_graph, _RecordOps
from zephon.ops import DomainGroups
from zephon.work import StaticMixtureWorkSource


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
        "pack_sequences",
        "pack_flat",
    ):
        assert callable(getattr(Branch, name))
    for name in (
        "branch",
        "batch",
        "map_batch",
        "shuffle",
        "stateful_transform",
        "ensure_mixture",
    ):
        assert not hasattr(Branch, name)


# -- packers ------------------------------------------------------------------


def _settings(op: Any) -> dict[str, Any]:
    """A packer's settings: its attributes, with its serializer's type.

    The op builds some callables, such as a default ``length_fn``, as lambdas
    of its own, so those compare by name.
    """
    settings = {
        key: value.__qualname__ if callable(value) else value
        for key, value in vars(op).items()
    }
    settings["_serializer"] = type(op._serializer)
    return settings


_PACK_ARGS: dict[str, dict[str, Any]] = {
    "pack_sequences": {
        "num_bins": 3,
        "max_sequences_per_bin": 4,
        "algorithm": "best_fit",
        "tokens_field": "input_ids",
        "length_fn": len,
        "drop_oversized": False,
        "min_sequence_length": 2,
        "flush_strategy": "fullest",
        "pack_payloads": "numpy_array",
        "homogeneity": "full",
    },
    "pack_flat": {
        "algorithm": "best_fit_wrap",
        "tokens_field": "input_ids",
        "pad_token_id": 7,
        "emit_positions": False,
        "max_sequences_per_bin": 3,
        "min_sequence_length": 2,
        "flush_strategy": "fullest",
        "candidate_pool_size": 16,
        "max_candidate_age": 40,
        "homogeneity": "full",
    },
}


@pytest.mark.parametrize("method", list(_PACK_ARGS))
def test_branch_packer_passes_its_arguments_on_as_the_pipeline_s_does(
    method: str,
) -> None:
    branch = Branch("text")
    assert (
        getattr(branch, method)(
            10, **_PACK_ARGS[method], placement="remote", parallelism=2
        )
        is branch
    )
    (held,) = branch._held
    pipe = getattr(_pipeline(), method)(10, **_PACK_ARGS[method])

    assert (held.name, held.placement, held.parallelism) == (method, "remote", 2)
    assert isinstance(held.op, PackSequences)
    assert held.op.output == ("envelope" if method == "pack_sequences" else "flat")
    assert held.op.max_length == 10
    assert held.op.shuffle_strategy is None
    assert _settings(held.op) == _settings(pipe._tail.op)


def _least_args(method: str) -> dict[str, Any]:
    """The arguments besides ``max_length`` that a first_fit packer needs."""
    return (
        {"num_bins": 2, "pad_token_id": 0} if method == "pack_flat" else {"num_bins": 2}
    )


@pytest.mark.parametrize("method", list(_PACK_ARGS))
@pytest.mark.parametrize(
    ("shuffle", "shown"),
    [
        (
            {"shuffle_strategy": "random"},
            "shuffle_strategy='random', shuffle_seed=None",
        ),
        (
            {"shuffle_strategy": "length"},
            "shuffle_strategy='length', shuffle_seed=None",
        ),
        ({"shuffle_seed": 3}, "shuffle_strategy=None, shuffle_seed=3"),
    ],
)
def test_branch_packer_refuses_a_shuffle(
    method: str, shuffle: dict[str, Any], shown: str
) -> None:
    branch = Branch("text")
    args = _least_args(method)

    with pytest.raises(ValueError) as caught:
        getattr(branch, method)(10, **args, **shuffle)

    assert str(caught.value) == (
        f"branch 'text': a packer in a branch takes no shuffle (got {shown}). "
        "The branch pushes its records into the packer one at a time, so a "
        "shuffle would see one record at a time; leave both None, or call "
        "shuffle() after branch()."
    )
    assert branch._held == []


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"homogeneity": "full", "groups": {"g": ["a"]}}, "only valid with"),
        ({"homogeneity": "group"}, "requires groups"),
        ({"homogeneity": "group", "groups": {"g1": ["a"], "g2": ["a"]}}, "multiple"),
    ],
)
def test_branch_packer_checks_the_shape_of_its_groups(
    kwargs: dict[str, Any], match: str
) -> None:
    branch = Branch("text")

    with pytest.raises(ValueError, match=match):
        branch.pack_sequences(10, num_bins=2, **kwargs)

    assert branch._held == [] and branch._groups == []


def test_branch_packer_leaves_its_groups_for_the_pipeline_to_check() -> None:
    # A branch does not know the source's components; Pipeline.branch() does.
    branch = Branch("text").pack_flat(
        10, num_bins=2, pad_token_id=0, homogeneity="group", groups={"g": ["nope"]}
    )

    (groups,) = branch._groups
    assert isinstance(groups, DomainGroups)
    assert groups.to_member_map() == {"nope": "g"}
    (held,) = branch._held
    assert held.op._groups is groups


@pytest.mark.parametrize("method", list(_PACK_ARGS))
def test_pipeline_packer_warns_at_its_call_of_components_in_no_group(
    method: str,
) -> None:
    datasets = [
        Dataset.from_dict(name, {0: InMemoryShard([{"text": name}] * 4)})
        for name in ("a", "b")
    ]
    work = StaticMixtureWorkSource(datasets, {"a": 1.0, "b": 1.0}, chunk_size=2)
    pipe = Pipeline(work)
    args = _least_args(method)

    with pytest.warns(UserWarning, match=r"components \['b'\] are in no group") as seen:
        getattr(pipe, method)(10, **args, homogeneity="group", groups={"g": ["a"]})

    assert [record.filename for record in seen] == [__file__]


def test_branch_repr_names_its_packer() -> None:
    branch = Branch("chat").tokenize_chat(tokenizer_id="__fallback__")
    branch.pack_sequences(10, num_bins=2).map_transform(_identity)

    assert (
        repr(branch)
        == "Branch('chat', tokenize_chat -> pack_sequences -> map_transform)"
    )


# -- a branch that tokenizes, packs, then masks -------------------------------


def _pipeline(rows: list[dict[str, Any]] | None = None) -> Pipeline:
    rows = rows or [{"text": "a"}] * 4
    dataset = Dataset.from_dict("mixed", {0: InMemoryShard(rows)})
    work = StaticMixtureWorkSource(
        [dataset],
        {dataset.name: 1.0},
        chunk_size=4,
        seed=0,
        shuffle_shards=False,
        shuffle_within_shard=False,
    )
    return Pipeline(work)


_WORDS = "hello world data loader".split()


def _rows() -> list[dict[str, Any]]:
    """Texts of one to six words, with a record of numbers after every second."""
    rows: list[dict[str, Any]] = []
    for i in range(48):
        if i % 3 == 2:
            rows.append({"id": i, "value": i})
        else:
            rows.append({"text": " ".join(_WORDS[j % 4] for j in range(i % 6 + 1))})
    return rows


def _kind(payload: Any) -> str:
    return "text" if "text" in payload else "other"


def _is_text(payload: Any) -> bool:
    return isinstance(payload, dict) and "text" in payload


def _has_tokens(payload: Any) -> bool:
    return isinstance(payload, dict) and "input_ids" in payload


def _tokenize(branch: Branch) -> Branch:
    return branch.tokenize(tokenizer_id="__fallback__", field="text")


def _pack(branch: Branch) -> Branch:
    return branch.pack_sequences(12, num_bins=2, tokens_field="input_ids")


def _mask(payload: Any) -> Any:
    """Give a pack a loss mask: one flag per text it holds, by its length."""
    lengths = [len(text["input_ids"]) for text in payload["packed_samples"]]
    return {**payload, "loss_mask": [length % 2 for length in lengths]}


def _mask_if_packed(payload: Any) -> Any:
    return _mask(payload) if "packed_samples" in payload else payload


def _plain(value: Any) -> Any:
    """``value`` with arrays as lists, so two runs' payloads compare."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value.tolist() if hasattr(value, "tolist") else value


def _run(pipe: Pipeline, runner: str) -> list[tuple[Any, Any]]:
    pipe.options(
        runner=runner,
        deterministic=True,
        flush_every_k_chunks=2,
        max_workers=2,
        mtp_mode=False,
    )
    return [(record.meta.cursor.as_key(), _plain(record.payload)) for record in pipe]


@pytest.mark.parametrize("runner", ["inline", "threads"])
def test_a_branch_that_tokenizes_packs_and_masks_matches_one_chain(
    runner: str,
) -> None:
    branched = _pipeline(_rows()).branch(
        _kind,
        {
            "text": lambda b: _pack(_tokenize(b)).map_transform(_mask),
            "other": lambda b: b,
        },
    )
    # One chain: each op picks the records its branch would get. The packer
    # holds the texts' tokens and passes every other record through; the mask
    # runs on the packs alone.
    chained = (
        _pipeline(_rows())
        .add_op(ApplyTo(branch_op(_tokenize), _is_text))
        .add_op(PassOthers(branch_op(_pack), _has_tokens))
        .map_transform(_mask_if_packed)
    )

    got = _run(branched, runner)

    assert got == _run(chained, "inline")
    packs = [payload for _, payload in got if "packed_samples" in payload]
    assert sum(len(pack["packed_samples"]) > 1 for pack in packs) > 3
    assert all("loss_mask" in pack for pack in packs)
    # A pack holds texts alone; the numbers pass through the merge as they were.
    assert [payload for _, payload in got if "value" in payload] == [
        row for row in _rows() if "value" in row
    ]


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


def _three_component_pipeline() -> Pipeline:
    """Components "a", "b" and "c" of token records that name their component."""
    datasets = [
        Dataset.from_dict(
            name,
            {
                0: InMemoryShard(
                    [{"input_ids": [i] * (i % 3 + 1), "src": name} for i in range(24)]
                )
            },
        )
        for name in ("a", "b", "c")
    ]
    work = StaticMixtureWorkSource(
        datasets,
        {"a": 1.0, "b": 1.0, "c": 1.0},
        chunk_size=3,
        seed=0,
        shuffle_shards=False,
        shuffle_within_shard=False,
    )
    return Pipeline(work)


@pytest.mark.parametrize("runner", ["inline", "threads"])
@pytest.mark.parametrize(
    "homogeneity",
    [
        {"homogeneity": "full"},
        {"homogeneity": "group", "groups": {"first": ["a"], "second": ["b", "c"]}},
        {},
    ],
    ids=["full", "group", "none"],
)
def test_a_branch_packer_keeps_packs_to_a_component_as_asked(
    runner: str, homogeneity: dict[str, Any]
) -> None:
    # Branch "packed" takes components a and b; c passes through.
    pipe = _three_component_pipeline().branch(
        lambda payload: "other" if payload["src"] == "c" else "packed",
        {
            "packed": lambda b: b.pack_sequences(
                6, num_bins=2, tokens_field="input_ids", **homogeneity
            ),
            "other": lambda b: b,
        },
    )
    pipe.options(runner=runner, flush_every_k_chunks=2)
    packs = [r.payload for r in pipe if "packed_samples" in r.payload]

    sources = [{row["src"] for row in pack["packed_samples"]} for pack in packs]
    assert set().union(*sources) == {"a", "b"}
    assert sum(len(pack["packed_samples"]) > 1 for pack in packs) > 10
    mixed = sum(len(found) > 1 for found in sources)
    assert (mixed == 0) == bool(homogeneity)
