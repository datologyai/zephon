"""Branches give the records, in the order, that one if/else map would."""

from typing import Any

from zephon import Pipeline


def kind(payload: Any) -> str:
    """Send conversations to "chat" and everything else to "text"."""
    return "chat" if "messages" in payload else "text"


def shout(payload: Any) -> Any:
    """Upper-case a document."""
    return {**payload, "text": payload["text"].upper()}


def count_turns(payload: Any) -> Any:
    """Note how many messages a conversation has."""
    return {**payload, "turns": len(payload["messages"])}


pipeline = Pipeline(work_source).branch(
    by=kind,
    branches={
        "text": lambda b: b.map_transform(shout),
        "chat": lambda b: b.map_transform(count_turns),
    },
)


def either(payload: Any) -> Any:
    """Do what the record's branch would do."""
    return shout(payload) if kind(payload) == "text" else count_turns(payload)


# On the same data, Pipeline(work_source).map_transform(either) gives the same
# records in the same order: the merge puts each record back where its input
# was, whichever branch it took and however long that took.
