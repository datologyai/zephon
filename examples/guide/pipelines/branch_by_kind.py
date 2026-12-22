"""Send each record through the ops for its kind, then merge them back in order."""

from typing import Any

from zephon import Pipeline


def kind(payload: Any) -> str:
    """Name a record's branch. It reads the payload alone, and always agrees."""
    return payload["kind"]


pipeline = Pipeline(work_source).branch(
    by=kind,
    branches={
        # Qwen's tokenizer has no BOS token, so each text ends in EOS alone.
        "text": lambda b: b.tokenize(
            tokenizer_id="Qwen/Qwen3-0.6B", field="text", special_tokens="eos"
        ),
        # A chain: each conversation is expanded, then each prefix tokenized.
        "chat": lambda b: b.expand_chat().tokenize_chat(tokenizer_id="Qwen/Qwen3-0.6B"),
        # A passthrough: these records reach the merge as they were.
        "other": lambda b: b,
    },
    # A kind with no branch of its own, such as "code", goes to "other".
    # Without a default, it would raise while the pipeline runs.
    default="other",
)
