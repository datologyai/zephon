# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Chunk rounds of a compiled step plan: where they start and what they mix.

A step plan requests a mixture per optimizer step; the work source changes its
mixture once per chunk round. Compiling first lays out the rounds over source
records (:class:`RoundLayout`), then averages the requested mixture over each
round's actual records (:func:`average_rounds`).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np


def round_records(chunk_size: int, canonical_replicas: int) -> int:
    """Records in one full chunk round: one ``chunk_size`` chunk per canonical lane.

    This must agree with how the work source assigns chunks to rounds
    (``_MixtureWorkSource._chunk_round``): every lane draws exactly one chunk
    per round, so a round of a lane-agnostic record stream spans
    ``chunk_size * canonical_replicas`` records.
    """
    return chunk_size * canonical_replicas


class RoundLayout:
    """Chunk rounds over the source record stream.

    Rounds are ``round_size`` records long. At each anchor the round in
    progress ends early and full rounds start again from the anchor, so an
    anchor always starts a round. Every round still gives each of the
    ``lanes`` lanes one chunk, of ``size / lanes`` records.
    """

    def __init__(self, round_size: int, lanes: int, anchors: Iterable[int]) -> None:
        self.round_size = round_size
        self.lanes = lanes
        records = [0]
        rounds = [0]
        for anchor in anchors:
            if anchor <= records[-1]:
                raise ValueError("round layout anchors must be increasing and positive")
            span = anchor - records[-1]
            if span % round_size == 0:
                # Already on the grid: no round ends early.
                continue
            if anchor % lanes:
                raise ValueError(
                    f"a round ending at record {anchor} cannot be split evenly over "
                    f"{lanes} lanes"
                )
            rounds.append(rounds[-1] + -(-span // round_size))
            records.append(anchor)
        self._anchor_records = np.asarray(records, dtype=np.int64)
        self._anchor_rounds = np.asarray(rounds, dtype=np.int64)

    @property
    def has_short_rounds(self) -> bool:
        return len(self._anchor_records) > 1

    def round_of(self, records: np.ndarray) -> np.ndarray:
        """Round containing each record position."""
        index = np.searchsorted(self._anchor_records, records, side="right") - 1
        return (
            self._anchor_rounds[index]
            + (records - self._anchor_records[index]) // self.round_size
        )

    def bounds(self, rounds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``[start, end)`` record ranges of ``rounds``."""
        index = np.searchsorted(self._anchor_rounds, rounds, side="right") - 1
        starts = (
            self._anchor_records[index]
            + (rounds - self._anchor_rounds[index]) * self.round_size
        )
        last = len(self._anchor_records) - 1
        next_anchor = self._anchor_records[np.minimum(index + 1, last)]
        ends = np.where(
            index < last,
            np.minimum(starts + self.round_size, next_anchor),
            starts + self.round_size,
        )
        return starts, ends

    def chunk_size_at(self, chunk_round: int) -> int:
        """Records each lane's chunk holds in ``chunk_round``."""
        start, end = self.bounds(np.asarray([chunk_round], dtype=np.int64))
        return int(end[0] - start[0]) // self.lanes

    def short_rounds(self) -> list[tuple[int, int]]:
        """``(round, records per lane)`` of every round that ends early."""
        shortened = self._anchor_rounds[1:] - 1
        starts, ends = self.bounds(shortened)
        return [
            (int(r), int(e - s) // self.lanes)
            for r, s, e in zip(shortened, starts, ends)
        ]


class MixturePerRound:
    """The compiled mixture of every chunk round, read as ``mixtures[round]``.

    Only rounds whose mixture differs from the round before are stored; the
    last stored mixture holds for every later round.
    """

    def __init__(self, names: tuple[str, ...], starts: np.ndarray, rows: np.ndarray):
        self.names = names
        self._starts = starts
        self._rows = rows

    def __getitem__(self, chunk_round: int) -> dict[str, float]:
        if chunk_round < 0:
            raise IndexError(f"chunk round must be non-negative, got {chunk_round}")
        row = self._rows[np.searchsorted(self._starts, chunk_round, side="right") - 1]
        return dict(zip(self.names, row.tolist()))

    def __len__(self) -> int:
        """Stored rows: the rounds where the mixture changes."""
        return len(self._starts)

    def max_weight(self, name: str) -> float:
        return float(self._rows[:, self.names.index(name)].max())

    @property
    def final_round(self) -> int:
        """First round of the mixture that holds for the rest of training."""
        return int(self._starts[-1])

    def change_rounds(self) -> list[int]:
        return self._starts.tolist()


@dataclass(frozen=True)
class Pieces:
    """Consecutive record ranges, each with one requested mixture."""

    starts: np.ndarray  # int64 record positions
    lengths: np.ndarray  # int64 record counts
    rows: np.ndarray  # (pieces, components) normalized mixtures


def average_rounds(
    names: tuple[str, ...], layout: RoundLayout, blocks: Iterator[Pieces]
) -> MixturePerRound:
    """Average the requested mixture over every round's records.

    ``blocks`` covers the record stream from 0 without gaps; its last piece
    must hold the final mixture long enough to fill one round after the last
    one it touches. A round inside a single piece takes that piece's mixture
    unchanged; any other round takes the record-weighted mean of the pieces it
    overlaps. Memory stays proportional to one block: rounds that lie inside
    one piece are never enumerated.
    """
    width = len(names)
    out_rounds: list[np.ndarray] = []
    out_rows: list[np.ndarray] = []
    # The round that ended past the previous block, and its sum so far.
    pending_round = -1
    pending_sum = np.zeros(width)
    for block in blocks:
        starts, lengths, rows = block.starts, block.lengths, block.rows
        x0 = int(starts[0])
        x1 = int(starts[-1] + lengths[-1])
        cumulative = np.vstack(
            [np.zeros(width), np.cumsum(lengths[:, None] * rows, axis=0)]
        )

        def filled(x: np.ndarray) -> np.ndarray:
            # Weighted records from x0 to each x in [x0, x1].
            index = np.clip(np.searchsorted(starts, x, side="right") - 1, 0, None)
            return cumulative[index] + (x - starts[index])[:, None] * rows[index]

        # The only rounds that can differ from the round before them: rounds
        # containing a piece start, the round after each, and the round that
        # continues into the next block. Every other round lies inside one
        # piece and repeats the stored row before it.
        containing = layout.round_of(starts)
        rounds = np.unique(
            np.concatenate(
                [
                    containing,
                    containing + 1,
                    layout.round_of(np.asarray([x1 - 1], dtype=np.int64)),
                ]
            )
        )
        round_starts, round_ends = layout.bounds(rounds)
        keep = round_starts < x1
        rounds, round_starts, round_ends = (
            rounds[keep],
            round_starts[keep],
            round_ends[keep],
        )
        lo = np.maximum(round_starts, x0)
        hi = np.minimum(round_ends, x1)
        sums = filled(hi) - filled(lo)
        if round_starts[0] < x0:
            if rounds[0] != pending_round:
                raise AssertionError("round layout skipped a pending round")
            sums[0] += pending_sum
        first_piece = np.searchsorted(starts, round_starts, side="right") - 1
        last_piece = np.searchsorted(starts, round_ends - 1, side="right") - 1
        inside = (round_starts >= x0) & (round_ends <= x1) & (first_piece == last_piece)
        averaged = sums / (round_ends - round_starts)[:, None]
        mixtures = np.where(
            inside[:, None], rows[np.clip(first_piece, 0, None)], averaged
        )
        done = round_ends <= x1
        if not done[-1]:
            pending_round = int(rounds[-1])
            pending_sum = sums[-1]
        else:
            pending_round = -1
            pending_sum = np.zeros(width)
        out_rounds.append(rounds[done])
        out_rows.append(mixtures[done])
    if pending_round >= 0:
        raise AssertionError("the last piece must close every round it touches")
    all_rounds = np.concatenate(out_rounds)
    all_rows = np.vstack(out_rows)
    changed = np.ones(len(all_rounds), dtype=bool)
    changed[1:] = np.any(all_rows[1:] != all_rows[:-1], axis=1)
    return MixturePerRound(names, all_rounds[changed], all_rows[changed])


@dataclass(frozen=True)
class CompiledStepPlan:
    """A step plan compiled for one layout: round sizes and round mixtures."""

    layout: RoundLayout
    mixtures: MixturePerRound

    @property
    def component_names(self) -> tuple[str, ...]:
        return self.mixtures.names

    def weights_at(self, chunk_round: int) -> dict[str, float]:
        return self.mixtures[chunk_round]

    def max_weight(self, name: str) -> float:
        return self.mixtures.max_weight(name)

    @property
    def _varies(self) -> bool:
        # A short round changes the quota size even when the mixture holds.
        return len(self.mixtures) > 1 or self.layout.has_short_rounds

    def _final_round(self) -> int:
        return self.mixtures.final_round

    def _chunk_size_at(self, chunk_round: int) -> int:
        return self.layout.chunk_size_at(chunk_round)
