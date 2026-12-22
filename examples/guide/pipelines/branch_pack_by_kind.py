"""Pack text and chat apart, so that each pack holds one kind of record."""

from typing import Any

import numpy as np

from zephon import Pipeline

TOKENIZER = "Qwen/Qwen3-0.6B"
MAX_LENGTH = 4097


def kind(payload: Any) -> str:
    """Send conversations to "chat" and documents to "text"."""
    return "chat" if "messages" in payload else "text"


def join_conversations(pack: dict[str, Any]) -> dict[str, Any]:
    """Join a pack's conversations into one row, masked to train on the answers."""
    conversations = pack["packed_samples"]
    return {
        "input_ids": np.concatenate([c["input_ids"] for c in conversations]),
        # tokenize_chat marked each conversation's assistant tokens.
        "loss_mask": np.concatenate([c["loss_mask"] for c in conversations]),
        # Positions start over at each conversation, as pack_flat's do.
        "positions": np.concatenate(
            [np.arange(len(c["input_ids"])) for c in conversations]
        ),
    }


pipeline = (
    Pipeline(work_source)
    .branch(
        by=kind,
        branches={
            # Documents are cut to fill every pack.
            "text": lambda b: b.tokenize(
                tokenizer_id=TOKENIZER, field="text", special_tokens="eos"
            ).pack_flat(max_length=MAX_LENGTH, algorithm="wrap"),
            # Conversations stay whole; the map runs on each pack.
            "chat": lambda b: (
                b.tokenize_chat(tokenizer_id=TOKENIZER)
                .pack_sequences(max_length=MAX_LENGTH, num_bins=8)
                .map_transform(join_conversations)
            ),
        },
    )
    .batch(microbatch_size=16)
)

for sample_batch in pipeline:
    # Text rows train on every token, chat rows on the tokens loss_mask marks.
    # Chat rows are as long as their conversations, so pad them all to one length.
    train_step(
        model,
        sample_batch.to_training(
            return_labels=True, pad_to_length=MAX_LENGTH, pad_token_id=0
        ),
    )
