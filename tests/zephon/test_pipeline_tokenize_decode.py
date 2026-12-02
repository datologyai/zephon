from __future__ import annotations

from typing import Any

import pytest

from tests.helpers.work import FakeIndexableWorkSource, make_inmem_dataset
from zephon import Pipeline as PublicPipeline
from zephon.types import SampleBatch, SampleRecord


def _payload_dict(record: SampleRecord) -> dict[str, Any]:
    payload = record.payload
    assert isinstance(payload, dict)
    return payload


def test_decode_and_tokenize_single_records() -> None:
    ds = make_inmem_dataset(
        "tiny",
        [
            {"text": "Hello world"},
            {"text": "Another sample"},
        ],
    )
    ws = FakeIndexableWorkSource(ds, chunk_size=8)
    pipe = (
        PublicPipeline(ws)
        .decode_text()
        .tokenize(tokenizer_id="__fallback__", field="text")
        .options(deterministic=True, max_workers=1, default_stage_prefetch=0)
    )

    it = iter(pipe)
    try:
        items = [next(it), next(it)]
    finally:
        it.close()

    for rec in items:
        assert isinstance(rec, SampleRecord)
        payload = _payload_dict(rec)
        assert isinstance(payload.get("input_ids"), list)
        assert payload.get("input_ids")
        assert isinstance(payload.get("attention_mask"), list)


def test_tokenize_with_batch_outputs_masks() -> None:
    rows = [{"text": f"t {i}"} for i in range(5)]
    ds = make_inmem_dataset("tiny", rows)
    ws = FakeIndexableWorkSource(ds, chunk_size=5)

    pipe = (
        PublicPipeline(ws)
        .decode_text()
        .tokenize(tokenizer_id="__fallback__", field="text")
        .batch(microbatch_size=2, drop_last=False)
        .options(deterministic=True, max_workers=1, default_stage_prefetch=0)
    )

    it = iter(pipe)
    try:
        batches: list[SampleBatch] = []
        for item in it:
            assert isinstance(item, SampleBatch)
            batches.append(item)
    finally:
        it.close()

    # Verify lane purity and presence of token fields on every record
    for b in batches:
        lids = set(b.lane_ids)
        assert len(lids) == 1
        for rec in b.records:
            payload = _payload_dict(rec)
            assert isinstance(payload.get("input_ids"), list)
            mask = payload.get("attention_mask")
            if mask is not None:
                assert isinstance(mask, list)


# ---------------------------------------------------------------------------
# Pipeline.tokenize forwards the special_tokens API to TokenizeText, and
# carries the ``SpecialTokensMode`` Literal so SDK users get type narrowing
# and autocomplete instead of a plain ``str``.
# ---------------------------------------------------------------------------


def test_pipeline_tokenize_forwards_special_tokens_params() -> None:
    """``Pipeline.tokenize`` must accept and forward
    ``special_tokens`` / ``bos_token_id`` / ``eos_token_id`` so the API is
    reachable from the high-level wrapper, not just by constructing
    ``TokenizeText`` directly."""
    import inspect

    from zephon._internal.ops.tokenize_text import TokenizeText
    from zephon.pipeline import Pipeline

    sig = inspect.signature(Pipeline.tokenize)
    assert "special_tokens" in sig.parameters
    assert "bos_token_id" in sig.parameters
    assert "eos_token_id" in sig.parameters

    # And the kwargs round-trip into the op constructor.
    op = TokenizeText(
        tokenizer_id="__fallback__",
        field="text",
        special_tokens="bos",
        bos_token_id=42,
    )
    assert op.special_tokens == "bos"
    assert op._bos_id_override == 42


def test_pipeline_tokenize_forwards_missing_field_policy() -> None:
    from zephon._internal.ops.tokenize_text import TokenizeText

    ds = make_inmem_dataset("tiny", [{"text": "hello"}])
    pipe = PublicPipeline(FakeIndexableWorkSource(ds)).tokenize(
        tokenizer_id="__fallback__", field="text", missing_field="empty"
    )
    op = pipe._tail.op
    assert isinstance(op, TokenizeText)
    assert op.missing_field == "empty"


def test_pipeline_tokenize_signature_uses_missing_field_mode_literal() -> None:
    import inspect

    from zephon.ops.config import MissingFieldMode
    from zephon.pipeline import Pipeline

    parameter = inspect.signature(Pipeline.tokenize).parameters["missing_field"]
    assert parameter.annotation is MissingFieldMode
    assert parameter.default == "error"


def test_pipeline_tokenize_signature_uses_special_tokens_mode_literal() -> None:
    """The Literal alias on ``Pipeline.tokenize`` lets SDK users see the
    five valid mode strings in autocomplete and have static checkers narrow
    the parameter type. A plain ``str`` annotation would lose both."""
    import inspect

    from zephon.ops.config import SpecialTokensMode
    from zephon.pipeline import Pipeline

    sig = inspect.signature(Pipeline.tokenize)
    annotation = sig.parameters["special_tokens"].annotation
    assert annotation is SpecialTokensMode


def _longest_padding_pipeline(
    rows: list[dict[str, Any]], *, batch: int, chunk_size: int
) -> PublicPipeline:
    ws = FakeIndexableWorkSource(make_inmem_dataset("pad", rows), chunk_size=chunk_size)
    return (
        PublicPipeline(ws)
        .decode_text()
        .tokenize(tokenizer_id="__fallback__", field="text", padding=True)
        .batch(microbatch_size=batch, drop_last=False)
        .options(deterministic=True, max_workers=1, default_stage_prefetch=0)
    )


def _batch_widths(batches: list[SampleBatch]) -> list[set[int]]:
    return [
        {len(_payload_dict(rec)["input_ids"]) for rec in b.records} for b in batches
    ]


def test_longest_padding_pads_batches_that_span_tokenize_groups() -> None:
    """padding=True pads to the longest row of each final batch.

    tokenize groups up to 64 records. With 64 one-word rows then 6 eight-word
    rows, the groups' longest rows differ (3 vs 10 ids), and Batch(3) puts
    rows 63-65 in one batch.
    """
    rows = [{"text": "a"} for _ in range(64)]
    rows += [{"text": "a b c d e f g h"} for _ in range(6)]
    batches = list(_longest_padding_pipeline(rows, batch=3, chunk_size=10))

    widths = _batch_widths(batches)
    assert all(len(w) == 1 for w in widths)
    assert widths[20] == {3}  # rows 60-62
    assert widths[21] == {10}  # rows 63-65
    for b in batches:
        b.to_training()  # stacks without padding; raises on ragged rows


def test_longest_padding_widths_match_after_restore() -> None:
    """A restore replays from the start of a chunk, not of a tokenize group.

    With chunk_size=10 the replay after batch 0 re-tokenizes from row 30, so
    per-group padding would put the long row 90 into a different group and
    change batch widths. Per-batch padding gives the same widths.
    """
    rows = [{"text": "a b c d e f g h" if i == 90 else "a"} for i in range(200)]
    full = list(_longest_padding_pipeline(rows, batch=32, chunk_size=10))

    first = _longest_padding_pipeline(rows, batch=32, chunk_size=10)
    it = iter(first)
    try:
        next(it)
        ckpt = first.checkpoint()
    finally:
        it.close()
    resumed_pipe = _longest_padding_pipeline(rows, batch=32, chunk_size=10)
    resumed_pipe.restore(ckpt)
    resumed = list(resumed_pipe)

    assert _batch_widths(resumed) == _batch_widths(full[1:])
    assert _batch_widths(full)[2] == {10}  # rows 64-95 hold row 90
    for b in resumed:
        b.to_training()


def test_longest_padding_zero_pads_a_loss_mask_added_before_batch() -> None:
    """A per-token loss_mask built between tokenize and batch stays aligned.

    Padded positions must be excluded from the loss by to_training.
    """
    rows = [{"text": "a b"}, {"text": "a b c d"}]
    ws = FakeIndexableWorkSource(make_inmem_dataset("pad", rows), chunk_size=2)
    pipe = (
        PublicPipeline(ws)
        .tokenize(tokenizer_id="__fallback__", field="text", padding=True)
        .map_transform(
            lambda p: {**p, "loss_mask": list(p["attention_mask"])}  # type: ignore[index]
        )
        .batch(microbatch_size=2, drop_last=False)
        .options(deterministic=True, max_workers=1, default_stage_prefetch=0)
    )
    (batch,) = list(pipe)

    short, long = (_payload_dict(r) for r in batch.records)
    assert short["loss_mask"] == [1, 1, 1, 1, 0, 0]
    assert len(short["input_ids"]) == len(long["input_ids"]) == 6

    out = batch.to_training(return_labels=True, dtype=None)
    # Labels are tokens[1:]; the short row's last two labels are padding.
    assert out["labels"][0][-2:] == [-100, -100]
    assert -100 not in out["labels"][0][:-2]
    assert -100 not in out["labels"][1]


def test_retokenizing_without_padding_keeps_row_widths() -> None:
    """A second tokenize with padding=False drops the first one's padding tag."""
    rows = [{"a": "x", "b": "p q"}, {"a": "x y z", "b": "p q r s"}]
    ws = FakeIndexableWorkSource(make_inmem_dataset("two", rows), chunk_size=2)
    pipe = (
        PublicPipeline(ws)
        .tokenize(
            tokenizer_id="__fallback__",
            field="a",
            padding=True,
            preserve_upstream_payload=True,
        )
        .tokenize(tokenizer_id="__fallback__", field="b", padding=False)
        .batch(microbatch_size=2, drop_last=False)
        .options(deterministic=True, max_workers=1, default_stage_prefetch=0)
    )
    (batch,) = list(pipe)

    # "p q" and "p q r s" plus BOS/EOS: 4 and 6 ids, left unpadded.
    assert [len(_payload_dict(r)["input_ids"]) for r in batch.records] == [4, 6]


def test_longest_padding_is_masked_in_labels_and_padding_mask() -> None:
    """Batch records the right padding it adds; to_training masks it.

    No caller-supplied loss_mask is needed.
    """
    rows = [{"text": "a"}, {"text": "a b c"}]
    ws = FakeIndexableWorkSource(make_inmem_dataset("pad", rows), chunk_size=2)
    pipe = (
        PublicPipeline(ws)
        .tokenize(tokenizer_id="__fallback__", field="text", padding=True)
        .batch(microbatch_size=2, drop_last=False)
        .options(deterministic=True, max_workers=1, default_stage_prefetch=0)
    )
    (batch,) = list(pipe)

    # [BOS, a, EOS, PAD, PAD] next to [BOS, a, b, c, EOS].
    out = batch.to_training(return_labels=True, return_padding_mask=True, dtype=None)
    assert out["labels"][0][-2:] == [-100, -100]
    assert -100 not in out["labels"][0][:-2]
    assert -100 not in out["labels"][1]
    assert out["padding_mask"][0] == [False, False, False, True]
    assert out["padding_mask"][1] == [False] * 4


class _LeftPaddingTokenizer:
    """Word-per-token stub whose saved padding side is left (pad=0, eos=1)."""

    ids = {"hi": 10, "good": 11, "a": 12, "b": 13, "c": 14, "d": 15}
    name_or_path = "left-padding-stub"
    padding_side = "left"
    pad_token = pad_token_id = 0
    eos_token = eos_token_id = 1
    bos_token = bos_token_id = None

    def __call__(self, texts: list[str] | str, **kwargs: Any) -> dict[str, Any]:
        assert not kwargs.get("padding"), "batch() pads, not the tokenizer"
        single = isinstance(texts, str)
        rows = [
            [self.ids[w] for w in t.split()] for t in ([texts] if single else texts)
        ]
        masks = [[1] * len(row) for row in rows]
        if single:
            return {"input_ids": rows[0], "attention_mask": masks[0]}
        return {"input_ids": rows, "attention_mask": masks}


def test_left_longest_padding_is_masked_in_labels_and_padding_mask() -> None:
    """Left padding keeps only the predictions the unpadded row has.

    No caller-supplied loss_mask is needed.
    """
    rows = [{"text": "hi good"}, {"text": "a b c d"}]
    tok = _LeftPaddingTokenizer()
    ws = FakeIndexableWorkSource(make_inmem_dataset("pad", rows), chunk_size=2)
    pipe = (
        PublicPipeline(ws)
        .tokenize(tok, field="text", padding=True, special_tokens="tokenizer_default")
        .batch(microbatch_size=2, drop_last=False)
        .options(deterministic=True, max_workers=1, default_stage_prefetch=0)
    )
    (batch,) = list(pipe)

    short, long = (_payload_dict(r) for r in batch.records)
    hi, good = _LeftPaddingTokenizer.ids["hi"], _LeftPaddingTokenizer.ids["good"]
    assert short["input_ids"] == [0, 0, hi, good]  # pad=0
    assert short["attention_mask"] == [0, 0, 1, 1]

    out = batch.to_training(return_labels=True, return_padding_mask=True, dtype=None)
    # The unpadded [hi, good] has one next-token prediction: hi -> good.
    assert out["labels"][0] == [-100, -100, good]
    assert out["padding_mask"][0] == [True, True, False]
    assert out["labels"][1] == long["input_ids"][1:]
    assert out["padding_mask"][1] == [False] * 3


def test_longest_padding_is_not_applied_to_another_token_field() -> None:
    """Padding recorded for input_ids does not mask a separate tokens field."""
    rows = [{"text": "a"}, {"text": "a b c"}]
    ws = FakeIndexableWorkSource(make_inmem_dataset("pad", rows), chunk_size=2)
    pipe = (
        PublicPipeline(ws)
        .tokenize(tokenizer_id="__fallback__", field="text", padding=True)
        .map_transform(lambda p: {**p, "tokens": [10, 11, 12, 13, 14]})  # type: ignore[dict-item]
        .batch(microbatch_size=2, drop_last=False)
        .options(deterministic=True, max_workers=1, default_stage_prefetch=0)
    )
    (batch,) = list(pipe)

    # [BOS, a, EOS] needed two pads to match [BOS, a, b, c, EOS].
    assert _payload_dict(batch.records[0])["input_ids"][-2:] == [0, 0]
    out = batch.to_training(
        tokens_field="tokens", return_labels=True, return_padding_mask=True, dtype=None
    )
    assert out["labels"] == [[11, 12, 13, 14]] * 2
    assert out["padding_mask"] == [[False] * 4] * 2
    # Reading input_ids still masks its padding.
    assert batch.to_training(return_labels=True, dtype=None)["labels"][0][-2:] == [
        -100,
        -100,
    ]


def test_longest_padding_pads_payloads_reduced_to_the_token_row() -> None:
    """A map op may return the token array itself; Batch still pads it."""
    np = pytest.importorskip("numpy")
    rows = [{"text": "a"}, {"text": "a b c"}]
    ws = FakeIndexableWorkSource(make_inmem_dataset("pad", rows), chunk_size=2)
    pipe = (
        PublicPipeline(ws)
        .tokenize(
            tokenizer_id="__fallback__", field="text", padding=True, return_tensors="np"
        )
        .map_transform(lambda row: row["input_ids"])  # type: ignore[index]
        .batch(microbatch_size=2, drop_last=False)
        .options(deterministic=True, max_workers=1, default_stage_prefetch=0)
    )
    (batch,) = list(pipe)

    assert all(isinstance(r.payload, np.ndarray) for r in batch.records)
    assert batch.to_training(dtype=None)["input_ids"][0][-2:] == [0, 0]
