# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Tests that verify examples in the examples/ directory run successfully.

These tests import and run the main() functions from each example to ensure
the documentation examples stay in sync with the codebase. The guide's
``Pipeline.branch()`` examples, which are snippets, run with the names they
read from earlier pages filled in.
"""

import copy
import runpy
from pathlib import Path

import pytest


def test_run_basic(capsys):
    """Test that run_basic.py example runs without error."""
    from examples.run_basic import main

    main()
    captured = capsys.readouterr().out
    assert "PLAN:" in captured
    assert "SUMMARY:" in captured


def test_run_jsonl(capsys):
    """Test that run_jsonl.py example runs without error."""
    from examples.run_jsonl import main

    main()
    captured = capsys.readouterr().out
    assert "PLAN:" in captured
    assert "SUMMARY:" in captured


def test_run_mixture(capsys):
    """Test that run_mixture.py example runs without error."""
    from examples.run_mixture import main

    main()
    captured = capsys.readouterr().out
    assert "PLAN:" in captured
    assert "SUMMARY:" in captured


def test_run_with_prefetch(capsys):
    """Test that run_with_prefetch.py example runs without error."""
    from examples.run_with_prefetch import main

    main()
    captured = capsys.readouterr().out
    assert "Zephon Prefetch Example" in captured
    assert "COMPARISON" in captured


def test_run_your_first_pipeline(capsys):
    """Test the real-tokenizer example without requiring network access."""
    from examples.your_first_pipeline import main

    main(tokenizer_id="__fallback__")
    captured = capsys.readouterr().out
    assert "Your First Zephon Pipeline" in captured
    assert "tokenize@p1" in captured
    assert "batch@p1" in captured
    assert "Batch 0: 2 samples, shape=(2," in captured
    assert "texts=" in captured


def test_first_pipeline_warns_and_uses_fallback_without_transformers(
    monkeypatch, recwarn
):
    """Keep the base-install path runnable without Transformers."""
    from examples import your_first_pipeline

    monkeypatch.setattr(your_first_pipeline, "find_spec", lambda _name: None)

    assert your_first_pipeline.default_tokenizer_id() == "__fallback__"
    assert "Transformers is not installed" in str(recwarn.pop(RuntimeWarning).message)


# -- guide examples for Pipeline.branch() --------------------------------------
#
# The guide's examples are snippets: they read a `work_source` from earlier
# pages and name Hugging Face tokenizers. These tests run the branch examples
# with a small in-memory source and one offline chat tokenizer for every id, on
# the default runner, threads, which shares this process's tokenizer loader.

_GUIDE = Path(__file__).resolve().parents[1] / "examples" / "guide" / "pipelines"


@pytest.fixture
def offline_tokenizer(monkeypatch):
    """Load every ``tokenizer_id`` as one offline tokenizer with a chat template."""
    transformers = pytest.importorskip("transformers")
    from tests.helpers.chat import TAGGED_TEMPLATE, make_fast_tokenizer

    tokenizer = make_fast_tokenizer()
    tokenizer.chat_template = TAGGED_TEMPLATE

    def load(cls, *args, **kwargs):
        return copy.deepcopy(tokenizer)

    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", classmethod(load)
    )
    return tokenizer


def _source(rows):
    from zephon import Dataset, InMemoryShard
    from zephon.work import StaticMixtureWorkSource

    dataset = Dataset.from_dict("mixed", {0: InMemoryShard(rows)})
    return StaticMixtureWorkSource(
        [dataset],
        {"mixed": 1.0},
        chunk_size=4,
        seed=0,
        shuffle_shards=False,
        shuffle_within_shard=False,
    )


def _conversation(answer):
    return [
        {"role": "user", "content": "hi there"},
        {"role": "assistant", "content": "good morning"},
        {"role": "user", "content": "what is 2 + 2 ?"},
        {"role": "assistant", "content": answer},
    ]


def _run_guide(name, **names):
    return runpy.run_path(str(_GUIDE / name), init_globals=names)


def test_guide_branch_by_kind(offline_tokenizer):
    kinds = ["text", "chat", "code"] * 4
    rows = [
        {"kind": "text", "text": "hello there"}
        if kind == "text"
        else {"kind": "chat", "messages": _conversation("the answer is 4")}
        if kind == "chat"
        else {"kind": "code", "code": f"x = {i}"}
        for i, kind in enumerate(kinds)
    ]

    pipeline = _run_guide("branch_by_kind.py", work_source=_source(rows))["pipeline"]
    payloads = [record.payload for record in pipeline]

    # Each text gives one record, each chat a prefix per answered question, and
    # each code record passes through as it was, all in input order.
    shapes = [
        "code" if "code" in p else "chat" if "loss_mask" in p else "text"
        for p in payloads
    ]
    assert shapes == ["text", "chat", "chat", "code"] * 4
    assert [p for p in payloads if "code" in p] == [r for r in rows if "code" in r]


def test_guide_branch_if_else():
    rows = [
        {"messages": [{"role": "user", "content": "hi"}] * (i % 3 + 1)}
        if i % 2
        else {"text": f"text {i}"}
        for i in range(16)
    ]

    names = _run_guide("branch_if_else.py", work_source=_source(rows))
    from zephon import Pipeline

    chained = Pipeline(_source(rows)).map_transform(names["either"])
    branched = [record.payload for record in names["pipeline"]]

    assert branched == [record.payload for record in chained]
    assert branched[:2] == [{"text": "TEXT 0"}, {**rows[1], "turns": 2}]


def test_guide_branch_pack_by_kind(offline_tokenizer):
    # Texts of about 500 tokens, so a pack of 4097 fills between two flushes.
    words = "hello hi there how are you good morning the answer is what thanks"
    rows = [
        {"messages": _conversation(f"the answer is {i % 3}")}
        if i % 4 == 3
        else {"text": " ".join([words] * 40)}
        for i in range(128)
    ]
    batches = []

    _run_guide(
        "branch_pack_by_kind.py",
        work_source=_source(rows),
        model=None,
        train_step=lambda model, batch: batches.append(batch),
    )

    # The training loop saw rows of 4096 inputs and labels, one kind per row.
    rows_seen = [
        (ids, labels)
        for batch in batches
        for ids, labels in zip(
            batch["input_ids"].tolist(), batch["labels"].tolist(), strict=True
        )
    ]
    assert {len(ids) for ids, _ in rows_seen} == {4096}
    user = offline_tokenizer.convert_tokens_to_ids("<|user|>")
    text = [labels for ids, labels in rows_seen if user not in ids]
    chat = [(ids, labels) for ids, labels in rows_seen if user in ids]
    # A text pack is full and trains on every token.
    assert text and all(-100 not in labels for labels in text)
    # A chat pack holds whole conversations: it starts with a user turn, holds
    # more than one, and its loss mask leaves out the users' tokens.
    assert chat
    for ids, labels in chat:
        assert ids[0] == user and ids.count(user) > 2
        assert -100 in labels and any(label != -100 for label in labels)
