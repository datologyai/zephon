# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Mixture-aware work source with shard-respecting traversal."""

import math
import random
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, ClassVar, Literal, cast

import numpy as np

from zephon._internal.checkpoint import (
    CursorStateV1 as _CursorStateV1,
)
from zephon._internal.checkpoint import (
    StaticMixtureStateV7 as _StaticMixtureStateV7,
)
from zephon._internal.token_counting import TokenCountingSpec as _TokenCountingSpec
from zephon._internal.utils.fork_safety import new_discovery_lock
from zephon._internal.utils.swrr import DeficitRoundRobin as _DeficitRoundRobin
from zephon.io.dataset import Dataset
from zephon.types import SampleId
from zephon.work.base import WorkChunk, WorkSource
from zephon.work.curriculum import MixtureSchedule, StepMixturePlan
from zephon.work.mixture import MixtureSpec
from zephon.work.token_estimation import (
    PerShardTokenCost,
    TokenEstimation,
    TokenRatio,
    _PreTokenizeReplay,
    _UnreplayableOp,
    prime_token_ratios,
)

_GOLDEN_RATIO_64 = 0x9E3779B97F4A7C15  # Used to decorrelate derived seeds.

#: Multiplier applied to the largest shard when ``shuffle_block_size="auto"``.
_AUTO_BLOCK_SIZE_FACTOR = 8

#: Accepted shapes for ``shuffle_block_size``. See :func:`_resolve_block_size`.
ShuffleBlockSpec = int | Literal["auto", "global"] | None


class _Sentinel(Enum):
    UNSET = auto()


_STOP_AFTER_PASSES_UNSET = _Sentinel.UNSET


def _validate_block_size(spec: ShuffleBlockSpec) -> None:
    if type(spec) is int:  # exact int — bool is an int subclass
        if spec <= 0:
            raise ValueError(
                f"shuffle_block_size must be positive when given as int, got {spec}"
            )
    elif spec not in (None, "auto", "global"):
        raise ValueError(
            f"shuffle_block_size must be None, a positive int, 'auto', or 'global'; got {spec!r}"
        )


def _resolve_block_size(
    spec: ShuffleBlockSpec, total_samples: int, max_shard: int
) -> int | None:
    """Resolve ``shuffle_block_size`` to a concrete value, clamped to total.

    * ``None`` → ``None`` (cross-shard shuffle disabled)
    * ``"auto"`` → ``_AUTO_BLOCK_SIZE_FACTOR * max_shard``
    * ``"global"`` → ``total_samples``
    * positive ``int`` → the value itself; ``bool`` is rejected

    The clamp to ``total_samples`` lets callers rely on
    ``block_size <= total_samples``.
    """
    _validate_block_size(spec)
    if spec is None:
        return None
    if spec == "auto":
        resolved = _AUTO_BLOCK_SIZE_FACTOR * max_shard
    elif spec == "global":
        resolved = total_samples
    else:
        resolved = spec
    return min(resolved, total_samples)


def _normalize_per_dataset(
    value: Any,
    dataset_names: Sequence[str],
    *,
    default: Any,
    name: str,
) -> dict[str, Any]:
    """Normalize a scalar-or-mapping policy knob into a per-dataset dict.

    A scalar value is broadcast to every dataset.  A mapping is validated to
    contain only known dataset names; missing keys are filled with ``default``.
    """
    if isinstance(value, Mapping):
        unknown = set(value) - set(dataset_names)
        if unknown:
            raise ValueError(
                f"{name} contains unknown dataset names: {sorted(unknown)}. "
                f"Known datasets: {list(dataset_names)}"
            )
        return {ds: value.get(ds, default) for ds in dataset_names}
    return dict.fromkeys(dataset_names, value)


@dataclass(frozen=True)
class _DatasetKnobs:
    seed: int
    shuffle_shards: bool
    shuffle_within_shard: bool
    shuffle_block_size: int | None


@dataclass(frozen=True, slots=True)
class _CursorSnapshot:
    """Internal rollback state for a dataset cursor."""

    position: int
    epoch: int
    block_rng_snapshot: Mapping[str, Any] | None


@dataclass(frozen=True, slots=True)
class _AllocationConfig:
    """Immutable parameters shared by all allocation strategies.

    ``exhausted_policy``, ``reshuffle_on_repeat``, and ``max_repeats`` are
    keyed by dataset name so that different datasets in the same mixture can
    use different policies (e.g. one dataset repeats forever as padding while
    another drives termination when exhausted).

    ``stop_after_passes`` (when set) is a global termination floor: every dataset
    repeats and the stream ends once the slowest has completed that many
    passes. Mutually exclusive with per-dataset ``"stop"`` and ``max_repeats``.

    ``_legacy_repeat_skip_tail`` exists only to resume v5 checkpoints, whose
    streams skipped the rest of a pass when a repeating dataset wrapped. Only
    the v5 -> v6 migration turns it on and v6 checkpoints carry it forward;
    fresh sources always drain the tail.
    """

    component_order: tuple[str, ...]
    weights: dict[str, float]
    chunk_size: int
    exhausted_policy: Mapping[str, str]
    reshuffle_on_repeat: Mapping[str, bool]
    max_repeats: Mapping[str, int | None]
    stop_after_passes: int | None = None
    _legacy_repeat_skip_tail: bool = field(default=False, kw_only=True)
    _legacy_retirement_rounding: bool = field(default=False, kw_only=True)
    supports_redistribution: bool = field(default=True, kw_only=True)
    redistributing: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "redistributing",
            frozenset(
                name
                for name in self.component_order
                if self.exhausted_policy[name] == "redistribute"
            ),
        )


def _is_unbounded(cfg: _AllocationConfig, drawing: Iterable[str] | None = None) -> bool:
    """True when nothing can ever force termination.

    Redistributing datasets eventually leave the mix. Any remaining uncapped
    repeats run forever unless a stop policy, repeat cap, or pass floor ends the run.
    ``drawing`` limits this to the datasets that still draw (default: all).
    """
    if cfg.stop_after_passes is not None:
        return False
    names = cfg.component_order if drawing is None else drawing
    survivors = [name for name in names if name not in cfg.redistributing]
    return bool(survivors) and all(
        cfg.exhausted_policy[name] == "repeat" and cfg.max_repeats[name] is None
        for name in survivors
    )


def _effective_remaining_samples(
    cfg: _AllocationConfig, name: str, cursor: "_DatasetCursor"
) -> float | None:
    """Samples ``name`` can still yield before termination, or None if endless.

    A capped repeat dataset yields its current epoch's remainder plus one full
    pass for every epoch left under the cap (``reset`` fires while
    ``_epoch < max_repeats``, so epochs ``_epoch+1 .. max_repeats`` still run).
    """
    policy = cfg.exhausted_policy[name]
    ds_max = cfg.max_repeats[name]
    if policy == "repeat":
        if ds_max is None:
            return None
        return cursor.remaining + max(0, ds_max - cursor._epoch) * cursor._total_samples
    return cursor.remaining


def _stop_after_passes_reached(
    cfg: _AllocationConfig,
    cursors: Mapping[str, "_DatasetCursor"],
    exhausting: Collection[str] = (),
) -> bool:
    """True when every dataset has completed at least ``stop_after_passes`` passes.

    A dataset has finished its current pass when its cursor sits at
    ``remaining == 0`` (consumed cleanly) or it is in ``exhausting`` (about to
    be reset because it can't fill this chunk's quota); either counts as
    ``_epoch + 1``, others are mid-pass at ``_epoch``. Checking ``remaining == 0``
    — not only ``exhausting`` — is what catches a sparse dataset that finishes on
    a chunk boundary without tripping ``remaining < quota``.
    """
    assert cfg.stop_after_passes is not None
    for name in cfg.component_order:
        cursor = cursors[name]
        done_current = name in exhausting or cursor.remaining == 0
        completed = cursor._epoch + (1 if done_current else 0)
        if completed < cfg.stop_after_passes:
            return False
    return True


def _stop_after_passes_remaining_samples(
    cfg: _AllocationConfig,
    cursors: Mapping[str, "_DatasetCursor"],
    per_chunk_draws: Mapping[str, float],
) -> int:
    """Samples left until the slowest dataset completes ``stop_after_passes`` passes.

    Cursors advance together, so the bound is the ``max`` over datasets of each
    one's remaining-to-floor (one already past the floor contributes 0) — the
    opposite of the ``min`` that governs first-exhaustion. ``per_chunk_draws`` is
    each component's average samples-per-chunk (``weight * chunk_size`` in sample
    mode, ``effective_share * chunk_size`` in token mode). Approximate like the
    sibling estimators; ``compute_quotas`` is the exact stop.
    """
    assert cfg.stop_after_passes is not None
    chunks_needed = 0.0
    for name in cfg.component_order:
        rate = per_chunk_draws[name]
        if rate <= 0:
            continue
        cursor = cursors[name]
        if cursor._epoch >= cfg.stop_after_passes:
            continue
        remaining_to_floor = (
            cursor.remaining
            + (cfg.stop_after_passes - cursor._epoch - 1) * cursor._total_samples
        )
        chunks_needed = max(chunks_needed, remaining_to_floor / rate)
    return int(chunks_needed) * cfg.chunk_size


def _redistribute_remaining_samples(
    cfg: _AllocationConfig,
    cursors: Mapping[str, "_DatasetCursor"],
    per_chunk_draws: Mapping[str, float],
) -> int:
    """Estimate mixed-policy length, or count all-redistribute tails exactly."""
    if len(cfg.redistributing) == len(cfg.component_order):
        return sum(cursor.remaining for cursor in cursors.values())
    # Redistribution preserves relative rates among survivors. In units of the
    # original allocation rate, only stop/capped-repeat components set a deadline;
    # each redistributing component contributes up to its tail.
    deadline = math.inf
    for name in cfg.component_order:
        if name in cfg.redistributing:
            continue
        remaining = _effective_remaining_samples(cfg, name, cursors[name])
        rate = per_chunk_draws[name]
        if remaining is not None and rate > 0:
            deadline = min(deadline, remaining / rate)
    if math.isinf(deadline):
        return 0  # No finite estimate; __len__ rejects unbounded sources.
    return int(
        sum(
            min(cursors[name].remaining, per_chunk_draws[name] * deadline)
            if name in cfg.redistributing
            else per_chunk_draws[name] * deadline
            for name in cfg.component_order
        )
    )


def _average_quota_remaining_samples(
    cfg: _AllocationConfig,
    cursors: Mapping[str, "_DatasetCursor"],
    per_chunk_draws: Mapping[str, float],
) -> int:
    """Estimate samples until a stop/cap, or all redistributing tails, run out.

    ``per_chunk_draws`` is each component's average draws per chunk (see
    :func:`_stop_after_passes_remaining_samples`, which handles the
    ``stop_after_passes`` case). Uncapped repeats contribute no finite limit.
    All-redistribute lengths are exact; mixed-policy estimates can be high or
    low because of quota rounding, variable token costs and terminal rollback.
    """
    if cfg.stop_after_passes is not None:
        return _stop_after_passes_remaining_samples(cfg, cursors, per_chunk_draws)
    if cfg.redistributing:
        return _redistribute_remaining_samples(cfg, cursors, per_chunk_draws)
    chunks_possible: float = math.inf
    for name in cfg.component_order:
        avg_quota = per_chunk_draws[name]
        if avg_quota <= 0:
            continue
        effective_remaining = _effective_remaining_samples(cfg, name, cursors[name])
        if effective_remaining is None:
            continue
        available = effective_remaining / avg_quota
        chunks_possible = min(chunks_possible, available)
        if chunks_possible <= 0:
            return 0
    if chunks_possible is math.inf:
        return 0
    return int(chunks_possible) * cfg.chunk_size


def _repeat_liveness_error(
    cfg: _AllocationConfig,
    name: str,
    available: int,
    required: int,
    schedule_peak: float | None = None,
) -> str:
    """Explain an undersized repeat dataset and suggest valid configuration fixes."""
    weight = (
        f"mixture weight={cfg.weights[name] * 100:.4g}%"
        if schedule_peak is None
        else f"schedule peak weight={schedule_peak * 100:.4g}%"
    )
    parts = [
        f"Dataset '{name}' has {available} samples but repeat policy requires "
        f"at least {required} for its per-chunk allocation "
        f"(chunk_size={cfg.chunk_size}, {weight}).",
        "Each allocation must fit within a single dataset pass.",
    ]
    if cfg.stop_after_passes is not None:
        default = " (the default)" if cfg.stop_after_passes == 1 else ""
        parts.append(
            f"stop_after_passes={cfg.stop_after_passes}{default} uses "
            "exhausted_policy='repeat'."
        )
    if available == 0:
        parts.append("Provide a non-empty dataset.")
        return "\n".join(parts)

    single_dataset = len(cfg.component_order) == 1
    parts.append(
        f"Reduce chunk_size to {available} or smaller."
        if single_dataset
        else "Reduce chunk_size."
    )
    if not cfg.supports_redistribution:
        return "\n".join(parts)
    redistribution = (
        "To read each dataset once and allow short chunks, "
        "set exhausted_policy='redistribute'"
    )
    if cfg.stop_after_passes is not None:
        redistribution += " and leave stop_after_passes unset"
    parts.append(redistribution + ".")
    if not single_dataset:
        parts.append(
            "With redistribution, mixture proportions change as datasets finish."
        )
    return "\n".join(parts)


def _token_repeat_overdraw(name: str, available: int, required: int) -> ValueError:
    return ValueError(
        f"Dataset {name!r} has {available} samples but this token chunk requires "
        f"at least {required}. Each allocation must fit within a single dataset pass."
    )


def _accumulator_quota_bound(
    weight: float, chunk_size: int, *, varying: bool = False
) -> int:
    """Largest quota one accumulator chunk can draw for a component at ``weight``.

    A fractional share can draw ``ceil(weight * chunk_size) + 1``: a ``deficit < 0``
    credit can leave its accumulator above 1. An integral share draws exactly its
    share while weights are fixed; when they ``vary``, the remainder carried from
    earlier rounds can add one. No quota exceeds ``chunk_size``.
    """
    share = weight * chunk_size
    if float(share).is_integer():
        bound = int(share) + (1 if varying else 0)
    else:
        bound = math.ceil(share) + 1
    return min(bound, chunk_size)


#: Per dataset, chunk size -> the largest share of a chunk's draws it takes.
_PeakShares = Mapping[str, Mapping[int, float]]


def _validate_repeat_liveness(
    cfg: _AllocationConfig,
    cursors: Mapping[str, "_DatasetCursor"],
    min_required: Callable[[str], int],
    schedule_peaks: _PeakShares | None = None,
) -> None:
    """Reject repeat datasets smaller than their per-chunk demand bound.

    ``min_required`` is the mode's bound. ``schedule_peaks`` reports a
    scheduled source's peak share instead of its current weight.
    """
    for name in cfg.component_order:
        if cfg.exhausted_policy[name] != "repeat":
            continue
        required = min_required(name)
        cursor = cursors[name]
        if cursor._total_samples < required:
            peak = (
                None if schedule_peaks is None else max(schedule_peaks[name].values())
            )
            raise ValueError(
                _repeat_liveness_error(cfg, name, cursor._total_samples, required, peak)
            )


class _DatasetCursor:
    """Iterator over a single dataset with shard/offset/block shuffles.

    What gets shuffled (and in which order):
    - Shards: if ``shuffle_shards`` is True, the list of shard IDs is
      permuted using ``seed``.
    - Within-shard offsets: if ``shuffle_within_shard`` is True, sample
      offsets inside each shard are permuted with a per-shard seed derived
      from ``seed``, the shard's position, and ``shard_id``.
    - Block mosaic: if ``shuffle_block_size`` is provided (> 0), the final
      per-dataset sequence is split into contiguous blocks of that size and
      each block is shuffled independently. This creates cross-shard
      permutations while remaining cache-friendly.

    Important: This cursor only handles shuffling within a single dataset.
    Cross-dataset mixing/merging happens later when a ``WorkChunk`` is read
    by the engine (see ``WorkChunk.iter_samples``). In other words, each
    dataset contributes its own internally shuffled sequence; the reader then
    interleaves sequences from multiple datasets according to the chosen
    mixture read mode and weights.

    Determinism and seeding:
    - Shard order uses ``seed`` directly.
    - Within-shard order uses ``shard_seed = (seed << 32) ^ ((position << 16)
      + shard_id)`` so different shards and positions decorrelate.
    - Block shuffles use ``seed ^ _GOLDEN_RATIO_64`` to decorrelate from the
      previous steps while remaining deterministic for a given seed.

    Memory model:
    Instead of materializing a single ``(total_samples, 3)`` NumPy array,
    this cursor streams samples shard-by-shard, lazily generating per-shard
    offset permutations.  Memory usage is O(max_shard_size) rather than
    O(total_samples).  When block shuffle is active, a block-sized buffer
    adds O(block_size) on top.

    Sketch (one dataset):
      Without any shuffles (default order):
        [ S0: 0 1 2 | S1: 0 1 2 | S2: 0 1 2 ]

      shuffle_shards=True (shuffled shard order; offsets stay in-order):
        [ S2: 0 1 2 | S0: 0 1 2 | S1: 0 1 2 ]

      shuffle_within_shard=True (offsets permuted per shard; shard order as above):
        [ S2: 2 0 1 | S0: 1 2 0 | S1: 0 2 1 ]

      shuffle_block_size=4 (block-wise mosaic on the final flattened sequence):
        Flatten the above per-shard view to sample ids (Sx,offset):
        seq : [ (S2,2) (S2,0) (S2,1) (S0,1) | (S0,2) (S0,0) (S1,0) (S1,2) | (S1,1) ]
        perm: [ (S2,0) (S0,1) (S2,2) (S2,1) | (S1,2) (S0,2) (S1,0) (S0,0) | (S1,1) ]
              (each block is shuffled independently)

    Cross-dataset view (handled when reading a chunk, not here):
      Given per-dataset sequences, the engine merges them when iterating a
      ``WorkChunk`` using either weighted round-robin or weighted random.
      This is where samples from different datasets interleave.
    """

    # ------------------------------------------------------------------
    # Static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _order_permutation(n: int, knobs: _DatasetKnobs) -> list[int] | None:
        """Shard-traversal permutation of ``range(n)``, or ``None`` when unshuffled.

        The shuffle is content-independent, so permuting indices then gathering
        matches permuting the shard ids directly — preserving checkpoint order
        (given ascending shard ids, as every ``discover()`` emits).
        """
        if not (knobs.shuffle_shards and n > 1):
            return None
        order_idx = list(range(n))
        random.Random(knobs.seed).shuffle(order_idx)
        return order_idx

    @staticmethod
    def _build_order_reference(
        dataset_id: int,
        shard_ids: np.ndarray,
        shard_sizes: np.ndarray,
        knobs: _DatasetKnobs,
    ) -> np.ndarray:
        """Build the full order array for validation/testing.

        This is the original materializing implementation kept as a reference
        oracle.  The runtime path uses lazy shard-at-a-time iteration instead.
        """
        shard_ids = np.asarray(shard_ids, dtype=np.int64)
        shard_sizes = np.asarray(shard_sizes, dtype=np.int64)
        perm = _DatasetCursor._order_permutation(shard_ids.size, knobs)
        order_idx = range(shard_ids.size) if perm is None else perm

        total_samples = int(shard_sizes.sum())
        order = np.empty((total_samples, 3), dtype=np.int32)

        pos = 0
        for position, sidx in enumerate(order_idx):
            shard_id = int(shard_ids[sidx])  # plain int: feeds the seed math below
            count = shard_sizes[sidx]
            order[pos : pos + count, 0] = dataset_id
            order[pos : pos + count, 1] = shard_id
            offsets = np.arange(count, dtype=np.int32)
            if knobs.shuffle_within_shard and count > 1:
                shard_seed = (knobs.seed << 32) ^ ((position << 16) + shard_id)
                np.random.default_rng(shard_seed).shuffle(offsets)
            order[pos : pos + count, 2] = offsets
            pos += count

        block_size = knobs.shuffle_block_size
        if block_size is not None and block_size > 0 and len(order) > 1:
            block_size = max(1, int(block_size))
            rng = np.random.default_rng(knobs.seed ^ _GOLDEN_RATIO_64)
            for start in range(0, len(order), block_size):
                end = min(start + block_size, len(order))
                rng.shuffle(order[start:end])

        return order

    @staticmethod
    def _make_block_rng(knobs: _DatasetKnobs) -> np.random.Generator:
        """Create the block-shuffle RNG for the given knobs."""
        return np.random.default_rng(knobs.seed ^ _GOLDEN_RATIO_64)

    # ------------------------------------------------------------------
    # Construction / epoch management
    # ------------------------------------------------------------------

    def __init__(
        self,
        dataset_id: int,
        shard_ids: np.ndarray,
        shard_sizes: np.ndarray,
        knobs: _DatasetKnobs,
    ) -> None:
        self._dataset_id = dataset_id
        # numpy int64 (not Python ints) keeps the WorkSource pickle into the
        # MTP/DataLoader child small; must stay immutable (shared by lane clones).
        self._ids: np.ndarray = np.asarray(shard_ids, dtype=np.int64)
        self._sizes: np.ndarray = np.asarray(shard_sizes, dtype=np.int64)
        self._epoch = 0
        # ``_base_knobs`` is the immutable epoch-0 config; ``_knobs`` is the
        # per-epoch view (seed shifts when reshuffle_on_repeat is true).
        self._base_knobs: _DatasetKnobs = knobs
        # Declare all instance variables for Pyright; _init_cursor_state sets values.
        self._knobs: _DatasetKnobs = knobs
        self._shard_order: np.ndarray = np.array([], dtype=np.int64)
        self._shard_sizes: np.ndarray = np.array([], dtype=np.int64)
        self._total_samples: int = 0
        self._shard_cumsum: np.ndarray = np.array([], dtype=np.int64)
        self._current_shard_idx: int = 0
        self._current_shard_pos: int = 0
        self._current_offsets: np.ndarray | None = None
        self._has_block_shuffle: bool = False
        self._block_buffer: np.ndarray | None = None
        self._block_buffer_pos: int = 0
        self._blocks_consumed: int = 0
        self._block_rng: np.random.Generator | None = None
        self._block_rng_state: Mapping[str, Any] | None = None
        self._pre_fill_rng_state: Mapping[str, Any] | None = None
        self._pre_fill_block_count: int = 0
        self._position: int = 0
        self.remaining: int = 0
        # Records this cursor may hand out: a prefix of its order, the same
        # prefix whatever the limit, since the order never depends on it.
        self._limit: int | None = None
        self._init_cursor_state(knobs)

    def _init_cursor_state(self, knobs: _DatasetKnobs) -> None:
        """(Re-)initialise all mutable cursor state for the given knobs."""
        self._knobs = knobs

        # ``None`` => natural order; ``slice(None)`` gathers the whole array.
        perm = self._order_permutation(self._ids.size, knobs)
        idx: slice | np.ndarray = (
            slice(None) if perm is None else np.asarray(perm, dtype=np.intp)
        )
        self._shard_order = self._ids[idx]
        self._shard_sizes = self._sizes[idx]
        self._total_samples = int(self._shard_sizes.sum())
        self._shard_cumsum = np.cumsum(self._shard_sizes, dtype=np.int64)

        # Shard-level cursor.
        self._current_shard_idx = 0
        self._current_shard_pos = 0
        self._current_offsets = None

        # Block shuffle state.
        block_size = knobs.shuffle_block_size
        self._has_block_shuffle = block_size is not None and block_size > 0
        self._block_buffer = None
        self._block_buffer_pos = 0
        self._blocks_consumed = 0
        if self._has_block_shuffle:
            self._block_rng = self._make_block_rng(knobs)
            self._block_rng_state = self._block_rng.bit_generator.state
            self._pre_fill_rng_state = self._block_rng_state
            self._pre_fill_block_count = 0
        else:
            self._block_rng = None
            self._block_rng_state = None
            self._pre_fill_rng_state = None
            self._pre_fill_block_count = 0

        # Public cursor state.
        self._position = 0
        self.remaining = self._end

    def _seek_epoch(self, epoch: int, *, reshuffle: bool) -> None:
        """Jump directly to the given epoch, rebuilding cursor state."""
        self._epoch = epoch
        base = self._base_knobs
        if epoch > 0 and reshuffle:
            knobs = _DatasetKnobs(
                seed=base.seed + epoch * _GOLDEN_RATIO_64,
                shuffle_shards=base.shuffle_shards,
                shuffle_within_shard=base.shuffle_within_shard,
                shuffle_block_size=base.shuffle_block_size,
            )
        else:
            knobs = base
        self._init_cursor_state(knobs)

    @property
    def _end(self) -> int:
        """Position after the last record this cursor hands out."""
        if self._limit is None:
            return self._total_samples
        return min(self._limit, self._total_samples)

    def limit_to(self, records: int) -> None:
        """Hand out only the first ``records`` records of this cursor's order."""
        if records < self._position:
            raise ValueError(
                f"cannot limit a cursor at position {self._position} to {records} records"
            )
        self._limit = records
        self.remaining = self._end - self._position

    def _prefix_shard_rows(self, records: int) -> Iterator[tuple[int, int]]:
        """Rows each shard contributes to the first ``records`` of this epoch.

        Block shuffles are ignored, so the last block's shards are approximate.
        """
        left = records
        for shard_id, size in zip(
            self._shard_order.tolist(), self._shard_sizes.tolist()
        ):
            if left <= 0:
                return
            yield shard_id, min(left, size)
            left -= size

    def reset(self, *, reshuffle: bool) -> None:
        """Reset the cursor to position 0, starting a new epoch.

        If *reshuffle* is True, rebuilds the traversal order with an
        epoch-derived seed so each epoch sees a different ordering.
        """
        self._seek_epoch(self._epoch + 1, reshuffle=reshuffle)

    # ------------------------------------------------------------------
    # Lazy shard-level iteration helpers
    # ------------------------------------------------------------------

    def _ensure_shuffled_shard_offsets(self) -> None:
        """Lazily generate shuffled offsets for the current shard.

        Only call when ``shuffle_within_shard`` is True — the offsets are
        always permuted.
        """
        if self._current_offsets is not None:
            return
        if self._current_shard_idx >= len(self._shard_order):
            return
        # Plain int: a numpy int64 here overflows the (seed << 32) ^ ... seed math.
        shard_id = int(self._shard_order[self._current_shard_idx])
        count = self._shard_sizes[self._current_shard_idx]
        offsets = np.arange(count, dtype=np.int32)
        if count > 1:
            position = self._current_shard_idx
            shard_seed = (self._knobs.seed << 32) ^ ((position << 16) + shard_id)
            np.random.default_rng(shard_seed).shuffle(offsets)
        self._current_offsets = offsets

    def _pull_from_shards_array(self, n: int) -> np.ndarray:
        """Advance the shard cursor by up to *n* samples, returning an (M, 3) array."""
        segments: list[np.ndarray] = []
        left = n
        ds_id = self._dataset_id
        while left > 0 and self._current_shard_idx < len(self._shard_order):
            shard_id = self._shard_order[self._current_shard_idx]
            shard_size = self._shard_sizes[self._current_shard_idx]
            available = shard_size - self._current_shard_pos
            take = min(left, available)

            seg = np.empty((take, 3), dtype=np.int32)
            seg[:, 0] = ds_id
            seg[:, 1] = shard_id
            if self._knobs.shuffle_within_shard:
                self._ensure_shuffled_shard_offsets()
                assert self._current_offsets is not None
                seg[:, 2] = self._current_offsets[
                    self._current_shard_pos : self._current_shard_pos + take
                ]
            else:
                seg[:, 2] = np.arange(
                    self._current_shard_pos,
                    self._current_shard_pos + take,
                    dtype=np.int32,
                )

            segments.append(seg)
            self._current_shard_pos += take
            left -= take

            if self._current_shard_pos >= shard_size:
                self._current_shard_idx += 1
                self._current_shard_pos = 0
                self._current_offsets = None

        if not segments:
            return np.empty((0, 3), dtype=np.int32)
        if len(segments) == 1:
            return segments[0]
        return np.concatenate(segments)

    @property
    def _remaining_in_shards(self) -> int:
        """Samples not yet pulled from the shard cursor."""
        if self._current_shard_idx >= len(self._shard_order):
            return 0
        pulled = (
            int(self._shard_cumsum[self._current_shard_idx - 1])
            if self._current_shard_idx > 0
            else 0
        ) + self._current_shard_pos
        return self._total_samples - pulled

    # ------------------------------------------------------------------
    # Block shuffle helpers
    # ------------------------------------------------------------------

    # How many samples to batch into a single block buffer.  Larger values
    # amortize the per-fill overhead; the memory cost is modest (~12 bytes
    # per sample).  The value is rounded up to the next multiple of
    # block_size during filling.
    _BLOCK_BUFFER_TARGET = 1 << 16  # 65 536 samples ≈ 768 KiB

    def _fill_block_buffer(self) -> None:
        """Pull many blocks from shards, shuffle each in-place, and buffer."""
        assert self._knobs.shuffle_block_size is not None
        block_size = max(1, int(self._knobs.shuffle_block_size))
        remaining_in_shards = self._remaining_in_shards
        # Round target up to a whole number of blocks.
        target = min(self._BLOCK_BUFFER_TARGET, remaining_in_shards)
        target = max(target, block_size)  # at least one block
        n_blocks = (target + block_size - 1) // block_size
        target = n_blocks * block_size

        arr = self._pull_from_shards_array(target)
        if len(arr) == 0:
            self._block_buffer = None
            return

        # Apply per-block shuffles.  We shuffle a 1D permutation index and
        # apply via fancy indexing rather than shuffling 2D row-views, because
        # NumPy's multi-dimensional shuffle path has significant per-call
        # overhead.  The 1D path advances the RNG identically.
        if self._block_rng is not None:
            # Snapshot RNG state before this fill — used for fast checkpoint
            # restore (partial replay bounded by buffer size).
            self._pre_fill_rng_state = self._block_rng.bit_generator.state
            self._pre_fill_block_count = self._blocks_consumed
            for start in range(0, len(arr), block_size):
                end = min(start + block_size, len(arr))
                n = end - start
                perm = np.arange(n, dtype=np.intp)
                self._block_rng.shuffle(perm)
                arr[start:end] = arr[start:end][perm]
            self._block_rng_state = self._block_rng.bit_generator.state

        actual_blocks = (len(arr) + block_size - 1) // block_size
        self._block_buffer = arr
        self._block_buffer_pos = 0
        self._blocks_consumed += actual_blocks

    # ------------------------------------------------------------------
    # Public iteration
    # ------------------------------------------------------------------

    def next_many(self, limit: int) -> list[SampleId]:
        if limit <= 0 or self._position >= self._end:
            return []
        if self._has_block_shuffle:
            return self._next_many_block_shuffle(limit)
        return self._next_many_sequential(limit)

    def next_one(self) -> SampleId | None:
        """Consume one sample without the ``next_many(1)`` numpy/list overhead."""
        if self._position >= self._end:
            return None
        if self._has_block_shuffle:
            if self._block_buffer is not None and self._block_buffer_pos < len(
                self._block_buffer
            ):
                row = self._block_buffer[self._block_buffer_pos]
                self._block_buffer_pos += 1
                self._position += 1
                self.remaining -= 1
                return tuple(row.tolist())
            got = self.next_many(1)
            return got[0] if got else None

        # Mirror _pull_from_shards_array(take=1) without building the array wrapper.
        # Skip empty shards; the _position guard guarantees a real one remains.
        while (
            self._current_shard_idx < len(self._shard_order)
            and int(self._shard_sizes[self._current_shard_idx]) == 0
        ):
            self._current_shard_idx += 1
            self._current_offsets = None
        assert self._current_shard_idx < len(self._shard_order)
        shard_id = int(self._shard_order[self._current_shard_idx])
        if self._knobs.shuffle_within_shard:
            self._ensure_shuffled_shard_offsets()
            assert self._current_offsets is not None
            offset = int(self._current_offsets[self._current_shard_pos])
        else:
            offset = self._current_shard_pos
        self._current_shard_pos += 1
        if self._current_shard_pos >= int(self._shard_sizes[self._current_shard_idx]):
            self._current_shard_idx += 1
            self._current_shard_pos = 0
            self._current_offsets = None
        self._position += 1
        self.remaining -= 1
        return (self._dataset_id, shard_id, offset)

    def _next_many_sequential(self, limit: int) -> list[SampleId]:
        actual = min(limit, self._end - self._position)
        arr = self._pull_from_shards_array(actual)
        self._position += len(arr)
        self.remaining -= len(arr)
        return [tuple(row) for row in arr.tolist()]

    def _next_many_block_shuffle(self, limit: int) -> list[SampleId]:
        actual = min(limit, self._end - self._position)
        segments: list[np.ndarray] = []
        collected = 0
        left = actual
        while left > 0:
            if self._block_buffer is None or self._block_buffer_pos >= len(
                self._block_buffer
            ):
                self._fill_block_buffer()
                if self._block_buffer is None:
                    break

            available = len(self._block_buffer) - self._block_buffer_pos
            take = min(left, available)
            segments.append(
                self._block_buffer[
                    self._block_buffer_pos : self._block_buffer_pos + take
                ]
            )
            self._block_buffer_pos += take
            collected += take
            left -= take

        self._position += collected
        self.remaining -= collected
        if not segments:
            return []
        if len(segments) == 1:
            return [tuple(row) for row in segments[0].tolist()]
        combined = np.concatenate(segments)
        return [tuple(row) for row in combined.tolist()]

    # ------------------------------------------------------------------
    # Seeking (for checkpoint restore and cloning)
    # ------------------------------------------------------------------

    def _seek_shard_cursor(self, p: int) -> None:
        """Position the shard-level cursor at global offset *p*."""
        if p <= 0 or self._total_samples == 0:
            self._current_shard_idx = 0
            self._current_shard_pos = 0
            self._current_offsets = None
            return
        if p >= self._total_samples:
            self._current_shard_idx = len(self._shard_order)
            self._current_shard_pos = 0
            self._current_offsets = None
            return
        idx = int(np.searchsorted(self._shard_cumsum, p, side="right"))
        prev_cum = int(self._shard_cumsum[idx - 1]) if idx > 0 else 0
        self._current_shard_idx = idx
        self._current_shard_pos = p - prev_cum
        self._current_offsets = None

    def _seek_to_position(
        self,
        p: int,
        block_rng_snapshot: Mapping[str, Any] | None = None,
    ) -> None:
        """Seek the cursor to global position *p* (used by checkpoint restore).

        If *block_rng_snapshot* is provided (from a checkpoint), it contains
        the RNG state captured before the last buffer fill and the block count
        at that point.  The seek replays only the blocks between that snapshot
        and *block_idx* — bounded by the buffer size rather than O(block_idx).
        """
        p = max(0, min(p, self._total_samples))
        self._position = p
        self.remaining = max(0, self._end - p)

        if not self._has_block_shuffle:
            self._seek_shard_cursor(p)
            return

        assert self._knobs.shuffle_block_size is not None
        block_size = max(1, int(self._knobs.shuffle_block_size))

        if p == 0:
            self._seek_shard_cursor(0)
            self._block_rng = self._make_block_rng(self._knobs)
            self._block_rng_state = self._block_rng.bit_generator.state
            self._pre_fill_rng_state = self._block_rng_state
            self._pre_fill_block_count = 0
            self._block_buffer = None
            self._block_buffer_pos = 0
            self._blocks_consumed = 0
            return

        if p >= self._total_samples:
            self._seek_shard_cursor(self._total_samples)
            self._block_buffer = None
            self._block_buffer_pos = 0
            self._block_rng = None
            self._block_rng_state = None
            self._pre_fill_rng_state = None
            return

        block_idx = p // block_size
        pos_in_block = p % block_size
        block_start = block_idx * block_size

        # Position the shard cursor at the start of the target block.
        self._seek_shard_cursor(block_start)

        # Restore the block RNG to the state just before block_idx.
        replay_from = 0
        if (
            block_rng_snapshot is not None
            and int(block_rng_snapshot["block_count"]) <= block_idx
        ):
            # Partial replay from the saved snapshot — at most one buffer's
            # worth of blocks.
            replay_from = int(block_rng_snapshot["block_count"])
            self._block_rng = np.random.default_rng(0)
            self._block_rng.bit_generator.state = block_rng_snapshot["rng_state"]
        else:
            # Full replay from scratch — fallback for old checkpoints.
            self._block_rng = self._make_block_rng(self._knobs)

        for i in range(replay_from, block_idx):
            b_start = i * block_size
            b_end = min(b_start + block_size, self._total_samples)
            dummy = np.arange(b_end - b_start, dtype=np.intp)
            self._block_rng.shuffle(dummy)

        self._blocks_consumed = block_idx

        # Fill the block buffer starting from the target block.
        self._fill_block_buffer()
        self._block_buffer_pos = pos_in_block

    # ------------------------------------------------------------------
    # Cloning
    # ------------------------------------------------------------------

    def _clone(self) -> "_DatasetCursor":
        """Create an independent copy that shares immutable epoch-level data.

        Mutable state (position, shard cursor, block buffer, RNG) is copied
        so the clone can advance independently.
        """
        c = _DatasetCursor.__new__(_DatasetCursor)
        # Immutable / epoch-level (shared references).
        c._dataset_id = self._dataset_id
        c._ids = self._ids
        c._sizes = self._sizes
        c._base_knobs = self._base_knobs
        c._knobs = self._knobs
        c._shard_order = self._shard_order
        c._shard_sizes = self._shard_sizes
        c._shard_cumsum = self._shard_cumsum
        c._total_samples = self._total_samples
        c._has_block_shuffle = self._has_block_shuffle
        c._limit = self._limit
        # Mutable scalar state (copy by value).
        c._epoch = self._epoch
        c._position = self._position
        c.remaining = self.remaining
        c._current_shard_idx = self._current_shard_idx
        c._current_shard_pos = self._current_shard_pos
        c._blocks_consumed = self._blocks_consumed
        c._pre_fill_rng_state = self._pre_fill_rng_state
        c._pre_fill_block_count = self._pre_fill_block_count
        # Lazy per-shard offsets (immutable once generated, safe to share).
        c._current_offsets = self._current_offsets
        # Block buffer (copy if active so the clone can advance independently).
        c._block_buffer = (
            self._block_buffer.copy() if self._block_buffer is not None else None
        )
        c._block_buffer_pos = self._block_buffer_pos
        # Restore block RNG from cached state.
        if self._block_rng_state is not None:
            c._block_rng = np.random.default_rng(0)
            c._block_rng.bit_generator.state = self._block_rng_state
            c._block_rng_state = self._block_rng_state
        else:
            c._block_rng = None
            c._block_rng_state = None
        return c

    # ------------------------------------------------------------------
    # Checkpoint / restore
    # ------------------------------------------------------------------

    def checkpoint_state(self) -> dict[str, Any]:
        """Return cursor state needed for deterministic continuation."""
        snapshot = self._snapshot_state()
        state = _CursorStateV1(
            position=snapshot.position,
            epoch=snapshot.epoch,
            block_rng_snapshot=(
                dict(snapshot.block_rng_snapshot)
                if snapshot.block_rng_snapshot is not None
                else None
            ),
        )
        return state.to_dict(strip_none=True)

    def _snapshot_state(self) -> _CursorSnapshot:
        """Return lightweight cursor state for same-process rollback."""
        snapshot = None
        if self._pre_fill_rng_state is not None:
            snapshot = {
                "rng_state": self._pre_fill_rng_state,
                "block_count": self._pre_fill_block_count,
            }
        return _CursorSnapshot(
            position=int(self._position),
            epoch=int(self._epoch),
            block_rng_snapshot=snapshot,
        )

    def _restore_snapshot_state(
        self,
        state: _CursorSnapshot,
        *,
        reshuffle: bool,
    ) -> None:
        """Restore lightweight same-process rollback state."""
        self._seek_epoch(state.epoch, reshuffle=reshuffle)
        self._seek_to_position(
            state.position,
            block_rng_snapshot=state.block_rng_snapshot,
        )

    def restore_checkpoint_state(
        self,
        state: Mapping[str, Any],
        *,
        reshuffle: bool,
    ) -> None:
        """Restore cursor state from a serialized checkpoint payload."""
        cur = _CursorStateV1.load(state)
        self._seek_epoch(cur.epoch, reshuffle=reshuffle)
        self._seek_to_position(cur.position, block_rng_snapshot=cur.block_rng_snapshot)


# ---------------------------------------------------------------------------
# Allocation strategies
# ---------------------------------------------------------------------------


class AllocationStrategy(ABC):
    """Encapsulates per-chunk sample production, length estimation, and checkpoint state.

    Concrete subclasses own mode-specific mutable state (e.g. fractional
    accumulators or token deficits) and the exhaustion-handling loop. They also
    answer the mode-specific questions the work source would otherwise branch on
    (:attr:`mixture_unit`, :attr:`requires_priming`, :meth:`target_mixture`, …),
    so the source stays mode-agnostic: it holds one strategy and forwards.
    """

    #: Unit the user's mixture weights are denominated in ("samples"/"tokens").
    #: Drives the checkpoint mode-parity check; the mode itself is selected by
    #: the presence of ``token_estimation``.
    mixture_unit: ClassVar[str]

    #: Persisted checkpoint tag; also this strategy's ``_STRATEGY_BY_MODE`` key.
    allocation_mode: ClassVar[str]

    def __init__(self, config: _AllocationConfig) -> None:
        self._config = config
        # Diagnostic only, read if the first global chunk fails; not checkpointed.
        self._last_failed_component: str | None = None
        self._redistributing = config.redistributing
        self._weights: Mapping[str, float] = config.weights
        self._has_zero_weight = any(w <= 0.0 for w in config.weights.values())

    @property
    def weights(self) -> Mapping[str, float]:
        """The weights the next chunk draws with; read-only."""
        return self._weights

    def _active_weights(
        self, cursors: Mapping[str, _DatasetCursor]
    ) -> Mapping[str, float]:
        """Normalized weights of components that can still draw.

        A component drops out while a schedule holds its weight at 0, or once
        redistribution retires it per the checkpointed cursors. Treat the result
        as read-only: it may share the config's weight mapping.
        """
        weights = self._weights
        if not self._redistributing and not self._has_zero_weight:
            return weights
        if self._config._legacy_retirement_rounding:
            return self._active_weights_v6(cursors)
        active = {
            name: weight
            for name, weight in weights.items()
            if weight > 0.0
            and (name not in self._redistributing or cursors[name].remaining > 0)
        }
        if len(active) == len(weights):
            return weights
        if all(weights[name] == 0.0 for name in weights.keys() - active.keys()):
            # Dropping zero weights leaves the rest normalized. Dividing by their
            # sum again would round differently before and after Python 3.12.
            return active
        total = math.fsum(active.values())
        return {name: weight / total for name, weight in active.items()}

    def _active_weights_v6(
        self, cursors: Mapping[str, _DatasetCursor]
    ) -> Mapping[str, float]:
        """Replay main's static survivor weights, including the rounding of sum()."""
        weights = self._weights
        active = {
            name: weight
            for name, weight in weights.items()
            if name not in self._redistributing or cursors[name].remaining > 0
        }
        if len(active) == len(weights):
            return weights
        total = sum(active.values())
        return {name: weight / total for name, weight in active.items()}

    def _active_order(self, weights: Mapping[str, float]) -> tuple[str, ...]:
        """Keep dataset order for tie-breaking, regardless of mixture dict order."""
        order = self._config.component_order
        if len(weights) == len(order):
            return order
        return tuple(name for name in order if name in weights)

    def _max_repeat_shares(self, shares: Mapping[str, float]) -> dict[str, float]:
        """Worst survivor shares; only repeat entries are used for liveness.

        All-redistribute sources return an empty mapping: there are no repeats.
        """
        if not self._redistributing:
            return dict(shares)
        survivors = {n: w for n, w in shares.items() if n not in self._redistributing}
        total = sum(survivors.values())
        return {name: weight / total for name, weight in survivors.items()}

    @abstractmethod
    def produce(
        self, cursors: dict[str, _DatasetCursor]
    ) -> dict[str, list[SampleId]] | None:
        """Materialize one chunk's samples, or None if exhausted.

        Implementations own exhaustion rollback. Zero-sample components are omitted.
        """

    @abstractmethod
    def estimate_remaining_samples(self, cursors: dict[str, _DatasetCursor]) -> int:
        """Estimate the number of samples still available (for ``__len__``).

        Mixed-policy estimates can be high or low; ``produce`` is the exact stop.
        """

    @abstractmethod
    def clone(self) -> "AllocationStrategy":
        """Return an independent copy with deep-copied mutable state."""

    @abstractmethod
    def checkpoint_state(self) -> dict[str, Any]:
        """Return only this strategy's own persisted fields.

        :meth:`StaticMixtureWorkSource.state_dict` reads mode fields with
        ``.get``, so fields belonging to other modes are simply absent here
        and serialize as ``None``.
        """

    @classmethod
    @abstractmethod
    def from_checkpoint(
        cls,
        config: _AllocationConfig,
        ckpt: _StaticMixtureStateV7,
        *,
        datasets_by_name: Mapping[str, Dataset],
        dataset_ids: Mapping[str, int],
        estimation: TokenEstimation | None,
    ) -> "AllocationStrategy":
        """Rebuild this strategy from its checkpoint fields (the load-time factory).

        The token-only context (datasets/ids/estimation) is accepted by every
        subclass so the registry can dispatch uniformly; sample strategies
        ignore it.
        """

    @classmethod
    def from_scratch(
        cls,
        config: _AllocationConfig,
        *,
        datasets_by_name: Mapping[str, Dataset],
        dataset_ids: Mapping[str, int],
        estimation: TokenEstimation | None,
    ) -> "AllocationStrategy":
        """Construct with empty carry state (the build-time factory).

        Mirrors :meth:`from_checkpoint`'s uniform signature so the work source
        dispatches fresh and restored builds through one registry. The default
        ignores the token-only context; the token strategy overrides.
        """
        return cls(config)

    # -- mode-specific hooks (concrete defaults; the token strategy overrides) --

    @property
    def requires_priming(self) -> bool:
        """Whether the source must run :meth:`prime` before it can produce chunks."""
        return False

    def set_chunk_size(self, chunk_size: int) -> None:
        """Size the following chunks; a split chunk round is shorter."""
        if chunk_size != self._config.chunk_size:
            raise NotImplementedError(
                f"{self.allocation_mode} allocation has a fixed chunk size"
            )

    @property
    def length_ready(self) -> bool:
        """Whether :meth:`estimate_remaining_samples` can be computed yet.

        Token mode cannot estimate length until primed (it needs the cost
        table), so the source leaves ``total_samples`` unset (reads raise)
        until this is True.
        """
        return True

    def target_mixture(
        self, cursors: dict[str, _DatasetCursor]
    ) -> dict[str, float] | None:
        """Per-chunk target the engine must enforce, or None to count the chunk.

        Token mode emits a deliberately sample-skewed chunk and hands the engine
        the declared token target instead of the counted composition; sample
        modes stamp a target when redistribution is enabled, so sparse or partial
        chunks do not replace the intended target with their counted composition.
        """
        return dict(self._active_weights(cursors)) if self._redistributing else None

    def _fixed_peak_shares(self, shares: Mapping[str, float]) -> _PeakShares:
        return {
            name: {self._config.chunk_size: share} for name, share in shares.items()
        }

    def validate_liveness(
        self,
        cursors: dict[str, _DatasetCursor],
        peak_shares: _PeakShares | None = None,
        *,
        varying: bool = False,
    ) -> None:
        """Reject repeat datasets too small to fill their largest per-chunk quota.

        ``peak_shares`` gives, per dataset and chunk size, the largest share
        of a chunk's draws the dataset can take; by default the strategy's own
        fixed weights. ``varying`` says the shares change between chunks.

        A no-op by default. Strategies with a closed-form per-chunk demand
        override. Safe to call eagerly: a strategy that cannot check yet (token
        mode before priming) returns without raising.
        """

    def prime(
        self,
        *,
        counting_spec: _TokenCountingSpec | None,
        io_options: Any,
        seed: int,
        pre_tokenize_replay: _PreTokenizeReplay | _UnreplayableOp | None = None,
        mp_context: Any = None,
    ) -> None:
        """Calibrate per-run state (no-op outside token mode; idempotent)."""


class _ReweightableStrategy(AllocationStrategy):
    """A strategy whose weights a schedule may change between chunks."""

    def set_weights(self, weights: Mapping[str, float]) -> None:
        """Draw the following chunks with ``weights``, one per component."""
        self._weights = {name: weights[name] for name in self._config.component_order}
        self._has_zero_weight = any(w <= 0.0 for w in self._weights.values())

    def _with_weights_of(
        self, source: "_ReweightableStrategy"
    ) -> "_ReweightableStrategy":
        # set_weights replaces the mapping, so the clone can share it.
        self._weights = source._weights
        self._has_zero_weight = source._has_zero_weight
        return self


class QuotaAllocationStrategy(AllocationStrategy):
    """Shared ``produce`` for strategies that first compute integer quotas.

    Subclasses own quota policy; this class centralizes cursor pulls, zero
    quotas, and underfill handling.
    """

    @abstractmethod
    def compute_quotas(
        self, cursors: dict[str, _DatasetCursor]
    ) -> dict[str, int] | None:
        """Return per-component quotas, or None if exhausted.

        Retired components may be omitted; missing entries mean zero draws.
        """

    def produce(
        self, cursors: dict[str, _DatasetCursor]
    ) -> dict[str, list[SampleId]] | None:
        quotas = self.compute_quotas(cursors)
        if quotas is None:
            return None

        components: dict[str, list[SampleId]] = {}
        for name in self._config.component_order:
            quota = quotas.get(name, 0)
            if quota <= 0:
                continue
            cursor = cursors[name]
            # Drain the pass tail before wrapping so no record is skipped.
            samples = cursor.next_many(quota)
            if len(samples) < quota and self._config.exhausted_policy[name] == "repeat":
                cursor.reset(reshuffle=self._config.reshuffle_on_repeat[name])
                samples.extend(cursor.next_many(quota - len(samples)))
            if len(samples) != quota:
                raise RuntimeError(
                    f"Cursor for component '{name}' returned {len(samples)}"
                    f" samples, expected {quota}"
                )
            components[name] = samples
        return components


class AccumulatorStrategy(QuotaAllocationStrategy, _ReweightableStrategy):
    """Bresenham-style fractional-accumulator allocation (default).

    Over many chunks the running average converges to exact requested
    mixture weights with no ``1/chunk_size`` granularity limitation.
    Individual chunks may be sparse (a dataset may contribute 0 samples).
    """

    mixture_unit: ClassVar[str] = "samples"
    allocation_mode: ClassVar[str] = "accumulator"

    def __init__(
        self,
        config: _AllocationConfig,
        accumulators: dict[str, float] | None = None,
    ) -> None:
        super().__init__(config)
        # Shorter for a split round's chunks; set per round, not checkpointed.
        self._chunk_size = config.chunk_size
        self._accumulators: dict[str, float] = (
            dict(accumulators)
            if accumulators is not None
            else dict.fromkeys(config.component_order, 0.0)
        )

    def validate_liveness(
        self,
        cursors: dict[str, _DatasetCursor],
        peak_shares: _PeakShares | None = None,
        *,
        varying: bool = False,
    ) -> None:
        """Reject a repeat dataset smaller than its worst-case chunk quota.

        See :func:`_accumulator_quota_bound`; the runtime check in
        :meth:`compute_quotas` backstops it. With redistribution, use each
        repeat component's largest survivor share.
        """
        cfg = self._config
        peaks = (
            self._fixed_peak_shares(self._max_repeat_shares(cfg.weights))
            if peak_shares is None
            else peak_shares
        )

        def required(n: str) -> int:
            return max(
                _accumulator_quota_bound(share, size, varying=varying)
                for size, share in peaks[n].items()
            )

        _validate_repeat_liveness(cfg, cursors, required, peak_shares)

    def set_chunk_size(self, chunk_size: int) -> None:
        self._chunk_size = chunk_size

    # -- quota computation ------------------------------------------------

    def _advance_accumulators(self, weights: Mapping[str, float]) -> dict[str, int]:
        """Advance accumulators and return per-component quotas for this chunk.

        Uses Bresenham-style fractional accumulation:

        1. Add ``weight * chunk_size`` to each accumulator.
        2. Take ``int(accum)`` (truncation toward zero) as the base quota;
           subtract it so the accumulator holds only the remainder.
        3. Apply a largest-remainder correction so ``sum(quotas) == chunk_size``
           exactly, and **debit/credit each correction back into the
           accumulator** so that future chunks account for the actual
           (corrected) allocation.

        Accumulators may temporarily go negative after a +1 correction; they
        recover naturally as ``weight * chunk_size`` is added each chunk.
        Negative accumulators sort last in the deficit correction, preventing
        back-to-back over-allocation.
        """
        chunk_size = self._chunk_size
        component_order = self._active_order(weights)
        quotas: dict[str, int] = {}
        total = 0

        for name in component_order:
            self._accumulators[name] += weights[name] * chunk_size
            # Never negative: produce() skips a negative quota, so the chunk
            # would overshoot its size. An accumulator a weight change left
            # below -1 repays the debt by drawing nothing until it recovers.
            q = max(int(self._accumulators[name]), 0)
            self._accumulators[name] -= q
            quotas[name] = q
            total += q

        deficit = chunk_size - total

        if deficit > 0:
            # Give extra slots to components with largest fractional remainder.
            order = sorted(
                enumerate(component_order),
                key=lambda pair: (-self._accumulators[pair[1]], pair[0]),
            )
            for _, name in order:
                if deficit <= 0:
                    break
                quotas[name] += 1
                deficit -= 1

                # debit each correction back into the accumulator
                self._accumulators[name] -= 1.0

        elif deficit < 0:
            # Remove slots from components with smallest fractional remainder.
            order = sorted(
                enumerate(component_order),
                key=lambda pair: (self._accumulators[pair[1]], pair[0]),
            )
            for _, name in order:
                if deficit >= 0:
                    break
                if quotas[name] > 0:
                    quotas[name] -= 1
                    deficit += 1

                    # credit each correction back into the accumulator
                    self._accumulators[name] += 1.0

        if sum(quotas.values()) != chunk_size:
            raise RuntimeError(
                "Accumulator quota correction failed to hit chunk_size "
                f"(got {sum(quotas.values())}, expected {chunk_size})"
            )

        return quotas

    def _settle_dropped_debt(self, weights: Mapping[str, float]) -> None:
        """Settle the fractional debt of components missing from ``weights``."""
        dropped = [
            name
            for name in self._config.component_order
            if name not in weights and self._accumulators[name] != 0.0
        ]
        if any(self._weights[name] > 0.0 for name in dropped):
            # A positive weight left the mix because its redistributing dataset
            # ran dry. Retiring nonzero fractional debt unbalances the
            # survivors' rounding ledger, so restart all rounding. Zeroed
            # retired entries prevent another reset on checkpoint restore.
            self._accumulators = dict.fromkeys(self._config.component_order, 0.0)
        elif dropped:
            self._hand_debt_to_survivors(dropped, weights)

    def _hand_debt_to_survivors(
        self, dropped: Sequence[str], weights: Mapping[str, float]
    ) -> None:
        """Move the debt of components a schedule holds at weight 0 to the others.

        Split by weight and settle any overflow against opposite balances. A
        component that becomes active again rejoins with no debt.
        """
        accumulators = self._accumulators
        debt = 0.0
        for name in dropped:
            debt += accumulators[name]
            accumulators[name] = 0.0
        if debt == 0.0:
            return

        # Cap the transferred balance below one whole draw. Several datasets
        # dropping out together can otherwise give one survivor a negative
        # quota or more draws than the repeat-size check allows.
        direction = math.copysign(1.0, debt)
        limit = math.nextafter(1.0, 0.0)
        overflow = 0.0
        for name, weight in weights.items():
            balance = accumulators[name] + debt * weight
            if direction * balance > limit:
                overflow += direction * balance - limit
                balance = direction * limit
            accumulators[name] = balance
        if overflow:
            # The ledger sums to zero, so balances of the opposite sign can
            # absorb all the overflow without crossing zero.
            opposite = {
                n: -direction * accumulators[n]
                for n in weights
                if direction * accumulators[n] < 0
            }
            fraction = overflow / sum(opposite.values())
            for name, magnitude in opposite.items():
                accumulators[name] += direction * magnitude * fraction

    def compute_quotas(
        self, cursors: dict[str, _DatasetCursor]
    ) -> dict[str, int] | None:
        """Accumulator-based chunk production (default)."""
        if self._config._legacy_repeat_skip_tail:
            return self._compute_quotas_v5_skip_repeat_tail(cursors)
        weights = self._active_weights(cursors)
        if not weights:
            return None
        # Keep the pre-chunk balances for rollback if a quota cannot be filled.
        saved = dict(self._accumulators)
        if self._config._legacy_retirement_rounding:
            return self._compute_quotas_v6_reset_on_retired_debt(
                cursors, weights, saved
            )
        return self._compute_quotas_v7_reset_on_retirement(cursors, weights, saved)

    def _compute_quotas_v6_reset_on_retired_debt(
        self,
        cursors: dict[str, _DatasetCursor],
        weights: Mapping[str, float],
        saved: dict[str, float],
    ) -> dict[str, int] | None:
        """Replay v6: reset only when a retired dataset left fractional debt."""
        if any(
            name not in weights and self._accumulators[name] != 0.0
            for name in self._redistributing
        ):
            self._accumulators = dict.fromkeys(self._config.component_order, 0.0)
        return self._compute_quotas_draining(cursors, weights, saved)

    def _compute_quotas_v7_reset_on_retirement(
        self,
        cursors: dict[str, _DatasetCursor],
        weights: Mapping[str, float],
        saved: dict[str, float],
    ) -> dict[str, int] | None:
        """Settle scheduled weight changes, then reset rounding as datasets retire."""
        self._settle_dropped_debt(weights)
        quotas = self._compute_quotas_draining(cursors, weights, saved)
        # The survivors start a new mixture even if the retiring component's
        # own balance is exactly zero. Carrying their old balances can round an
        # integral survivor quota up by one, beyond its repeat liveness bound.
        if (
            quotas
            and self._redistributing
            and any(
                0 < quotas.get(n, 0) == cursors[n].remaining
                for n in self._redistributing
            )
        ):
            self._accumulators = dict.fromkeys(self._config.component_order, 0.0)
        return quotas

    def _compute_quotas_draining(
        self,
        cursors: dict[str, _DatasetCursor],
        weights: Mapping[str, float],
        saved: dict[str, float],
    ) -> dict[str, int] | None:
        """Allocate quotas that ``produce`` fills by draining pass tails first."""
        cfg = self._config
        quotas = self._advance_accumulators(weights)
        wrapping: list[str] = []
        for name in cfg.component_order:
            quota = quotas.get(name, 0)
            cursor = cursors[name]
            if cursor.remaining >= quota:
                continue
            self._last_failed_component = name
            if cfg.exhausted_policy[name] == "redistribute":
                # Clamp only this quota; the short chunk keeps the old target and
                # the next one renormalizes without this component.
                quotas[name] = cursor.remaining
                continue
            # ``produce`` drains the tail before resetting: stop only when the
            # tail plus any remaining passes cannot fill the quota.
            available = _effective_remaining_samples(cfg, name, cursor)
            if available is not None and available < quota:
                self._accumulators = saved
                return None
            wrapping.append(name)
        # Judge the floor with every wrap in this chunk at once: each wrapping
        # dataset alone still sees the others mid-pass. With no wraps this also
        # catches a sparse component that finished its pass with quota 0.
        if cfg.stop_after_passes is not None and _stop_after_passes_reached(
            cfg, cursors, wrapping
        ):
            self._accumulators = saved
            return None
        for name in wrapping:
            if quotas[name] > cursors[name]._total_samples:
                # ``produce`` resets at most once per chunk.
                self._accumulators = saved
                raise RuntimeError(
                    f"Dataset '{name}' ({cursors[name]._total_samples} samples) "
                    f"drew a quota of {quotas[name]} for one chunk "
                    f"(chunk_size={cfg.chunk_size}): more than a full pass "
                    "(repeat liveness bound violated; zephon bug)."
                )
        return quotas

    def _compute_quotas_v5_skip_repeat_tail(
        self, cursors: dict[str, _DatasetCursor]
    ) -> dict[str, int] | None:
        """Allocate as v5 did: a repeat dataset short of its quota skips its tail."""
        cfg = self._config
        weights = self._active_weights(cursors)
        if not weights:
            return None
        reset_carry = any(
            name not in weights and self._accumulators[name] != 0.0
            for name in self._redistributing
        )

        # Compute quotas, then verify cursors can fulfill them.
        # On exhaustion with repeat policy: rollback accumulators, reset
        # the exhausted cursor, and retry.
        while True:
            saved = dict(self._accumulators)
            if reset_carry:
                # Retiring nonzero fractional debt unbalances the survivors'
                # rounding ledger. Restart all rounding, survivors included.
                # Zero retired entries prevent another reset on checkpoint restore.
                # Each retry saves before clearing so terminal attempts roll back
                # to the original carry.
                self._accumulators = dict.fromkeys(cfg.component_order, 0.0)
            quotas = self._advance_accumulators(weights)

            needs_retry = False
            for name in cfg.component_order:
                quota = quotas.get(name, 0)
                cursor = cursors[name]
                if cursor.remaining < quota:
                    self._last_failed_component = name
                    if cfg.exhausted_policy[name] == "redistribute":
                        # Clamp only this quota; keep the other allocations intact.
                        # The short chunk keeps the old target; renormalize the next.
                        # Unfulfilled integer draws need no credit: this component
                        # never draws again; fractional carry is handled above.
                        quotas[name] = cursor.remaining
                    elif cfg.exhausted_policy[name] == "repeat":
                        ds_max = cfg.max_repeats[name]
                        # Roll back this chunk's accumulator advance before any
                        # terminal None: otherwise a checkpoint taken after the
                        # engine prefetched it stores debited-but-unfulfilled
                        # accumulators, and the restored source emits phantom
                        # chunks before re-exhausting. The terminal None must be
                        # side-effect-free.
                        if ds_max is not None and cursor._epoch >= ds_max:
                            self._accumulators = saved
                            return None
                        if (
                            cfg.stop_after_passes is not None
                            and _stop_after_passes_reached(cfg, cursors, (name,))
                        ):
                            self._accumulators = saved
                            return None
                        if quota > cursor._total_samples:
                            # A reset can never satisfy this quota; retrying
                            # would spin forever.
                            self._accumulators = saved
                            raise RuntimeError(
                                f"Dataset '{name}' "
                                f"({cursor._total_samples} samples) drew a "
                                f"quota of {quota} for one chunk "
                                f"(chunk_size={cfg.chunk_size}): more than a "
                                f"full pass, so retrying cannot converge. The "
                                f"repeat liveness bound was violated; this is "
                                f"a zephon bug."
                            )
                        cursor.reset(reshuffle=cfg.reshuffle_on_repeat[name])
                        self._accumulators = saved
                        needs_retry = True
                        break
                    else:
                        self._accumulators = saved  # see terminal note above
                        return None  # "stop" policy

            if needs_retry:
                continue
            # Even when every cursor can fill this chunk, stop if the floor is
            # already met: a sparse component can finish its pass cleanly (then
            # draw quota 0) without ever tripping ``remaining < quota`` above,
            # which would otherwise overshoot the floor. Roll back so the
            # terminal None stays side-effect-free (see the rollback note above).
            if cfg.stop_after_passes is not None and _stop_after_passes_reached(
                cfg, cursors
            ):
                self._accumulators = saved
                return None
            return quotas

    # -- length estimation ------------------------------------------------

    def estimate_remaining_samples(self, cursors: dict[str, _DatasetCursor]) -> int:
        """Estimate of remaining samples using average per-chunk quota.

        Uses ``weight * chunk_size`` (the long-run average quota) as the
        divisor for each component. Quota rounding decides on which chunk a
        bounded component's draw first fails, so the estimate can be high or
        low. Actual termination is governed by ``compute_quotas``.

        Repeating datasets with no ``max_repeats`` cap contribute infinitely
        and are skipped from the ``min``.  Repeating datasets with a finite
        cap are projected forward by the remaining epochs.  Under ``stop_after_passes``
        termination is governed by the slowest dataset (a ``max``), so that
        case is delegated to :func:`_stop_after_passes_remaining_samples`.
        """
        cfg = self._config
        return _average_quota_remaining_samples(
            cfg,
            cursors,
            {n: cfg.weights[n] * cfg.chunk_size for n in cfg.component_order},
        )

    # -- clone / checkpoint -----------------------------------------------

    def clone(self) -> "AccumulatorStrategy":
        clone = AccumulatorStrategy(
            config=self._config, accumulators=self._accumulators
        )
        clone._with_weights_of(self)
        return clone

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "accumulators": {name: float(v) for name, v in self._accumulators.items()}
        }

    @classmethod
    def from_checkpoint(
        cls,
        config: _AllocationConfig,
        ckpt: _StaticMixtureStateV7,
        *,
        datasets_by_name: Mapping[str, Dataset],
        dataset_ids: Mapping[str, int],
        estimation: TokenEstimation | None,
    ) -> "AccumulatorStrategy":
        if ckpt.accumulators is None:
            raise RuntimeError("Accumulator-mode checkpoint missing accumulators field")
        return cls(
            config=config,
            accumulators={str(k): float(v) for k, v in ckpt.accumulators.items()},
        )


class LegacyFixedStrategy(QuotaAllocationStrategy):
    """Fixed per-chunk quota allocation (pre-accumulator checkpoints only).

    Each component gets at least 1 sample per chunk; the remainder is
    distributed via largest-remainder allocation.  Quotas are computed
    once at construction and reused for every chunk.
    """

    mixture_unit: ClassVar[str] = "samples"
    allocation_mode: ClassVar[str] = "legacy_fixed"

    def __init__(self, config: _AllocationConfig) -> None:
        super().__init__(config)
        if config.redistributing:
            raise RuntimeError(
                "Legacy fixed-quota checkpoints do not support redistribution"
            )
        self._chunk_quota = self._compute_chunk_quota()

    # -- fixed-quota computation ------------------------------------------

    def _compute_chunk_quota(self) -> dict[str, int]:
        """Largest-remainder allocation for legacy fixed-quota mode."""
        cfg = self._config
        component_count = len(cfg.component_order)
        base_slots = component_count
        remaining_slots = cfg.chunk_size - base_slots
        quota: dict[str, int] = dict.fromkeys(cfg.component_order, 1)
        warn_components: list[str] = []
        entries: list[tuple[float, int, str]] = []

        for position, name in enumerate(cfg.component_order):
            weight = cfg.weights[name]
            ideal = cfg.chunk_size * weight
            if ideal < 1.0:
                warn_components.append(name)
            extras = max(0.0, ideal - 1.0)
            entries.append((extras, position, name))

        # Allocate integer extras greedily in descending extras order.
        remaining = remaining_slots
        integer_order = sorted(entries, key=lambda item: (-item[0], item[1]))
        remainders: list[tuple[float, int, str]] = []
        for extras, position, name in integer_order:
            if remaining <= 0:
                fractional = extras - math.floor(extras)
                remainders.append((fractional, position, name))
                continue
            desired = int(math.floor(extras))
            assign = min(desired, remaining)
            quota[name] += assign
            remaining -= assign
            fractional = extras - math.floor(extras)
            remainders.append((fractional, position, name))

        # Distribute leftover slots using largest remainder.
        if remaining > 0:
            remainders.sort(key=lambda item: (-item[0], item[1]))
            for _, _, name in remainders:
                if remaining <= 0:
                    break
                quota[name] += 1
                remaining -= 1

        if remaining != 0:
            raise RuntimeError("Per-chunk quota assignment failed to exhaust slots")

        if warn_components:
            joined = ", ".join(warn_components)
            min_weight = min(cfg.weights[n] for n in warn_components)
            min_chunk_size = math.ceil(1.0 / min_weight)
            min_proportion = 1.0 / cfg.chunk_size
            raise ValueError(
                f"Mixture components have ideal < 1 sample per chunk: {joined}. "
                f"Either increase chunk_size to at least {min_chunk_size} to "
                f"support the current MixtureSpec, or ensure every component "
                f"has a minimum proportion of at least {min_proportion:.4g} "
                f"(= 1/chunk_size) in the MixtureSpec."
            )

        assigned = sum(quota.values())
        if assigned != cfg.chunk_size:
            raise RuntimeError("Per-chunk quota does not match chunk_size")

        return quota

    # -- quota computation ------------------------------------------------

    def compute_quotas(
        self, cursors: dict[str, _DatasetCursor]
    ) -> dict[str, int] | None:
        """Legacy fixed-quota chunk production (pre-accumulator checkpoints)."""
        cfg = self._config

        # Check exhaustion per component and either stop or reset.
        for name in cfg.component_order:
            quota = self._chunk_quota[name]
            cursor = cursors[name]
            if cursor.remaining < quota:
                self._last_failed_component = name
                if cfg.exhausted_policy[name] == "repeat":
                    ds_max = cfg.max_repeats[name]
                    if ds_max is not None and cursor._epoch >= ds_max:
                        return None  # hit repeat cap
                    cursor.reset(reshuffle=cfg.reshuffle_on_repeat[name])
                else:
                    return None  # "stop" policy

        return dict(self._chunk_quota)

    # -- length estimation ------------------------------------------------

    def estimate_remaining_samples(self, cursors: dict[str, _DatasetCursor]) -> int:
        # Legacy mode is reached only from pre-strategy checkpoints, which always
        # migrate to stop_after_passes=None, so the floor never applies here.
        if not self._chunk_quota:
            return 0
        cfg = self._config
        chunk_capacity = cfg.chunk_size
        chunks_possible: float = math.inf
        for name in cfg.component_order:
            quota = self._chunk_quota[name]
            if quota <= 0:
                continue
            effective_remaining = _effective_remaining_samples(cfg, name, cursors[name])
            if effective_remaining is None:
                continue
            available_chunks = effective_remaining // quota
            chunks_possible = min(chunks_possible, available_chunks)
            if chunks_possible == 0:
                return 0
        if chunks_possible is math.inf:
            return 0
        return int(chunks_possible) * chunk_capacity

    # -- clone / checkpoint -----------------------------------------------

    def clone(self) -> "LegacyFixedStrategy":
        s = LegacyFixedStrategy.__new__(LegacyFixedStrategy)
        AllocationStrategy.__init__(s, self._config)
        s._chunk_quota = dict(self._chunk_quota)
        return s

    def checkpoint_state(self) -> dict[str, Any]:
        return {}

    @classmethod
    def from_checkpoint(
        cls,
        config: _AllocationConfig,
        ckpt: _StaticMixtureStateV7,
        *,
        datasets_by_name: Mapping[str, Dataset],
        dataset_ids: Mapping[str, int],
        estimation: TokenEstimation | None,
    ) -> "LegacyFixedStrategy":
        return cls(config=config)


class TokenAwareStrategy(_ReweightableStrategy):
    """Per-draw deficit allocation for token-denominated mixtures.

    Each draw serves the component most owed tokens and charges that sample's
    estimated token cost. Deficits and primed ratios are checkpointed; the
    shard-derived cost table is rebuilt lazily per process.
    """

    mixture_unit: ClassVar[str] = "tokens"
    allocation_mode: ClassVar[str] = "token_aware"

    #: Heuristic cushion over the average per-chunk draws (share * chunk_size):
    #: carried deficits let a single chunk draw well above its average.
    _TOKEN_LIVENESS_SAFETY: ClassVar[float] = 2.0

    #: Legacy-stream retries allowed per dataset within one chunk. Draining
    #: streams need no bound: every draw consumes a record.
    _MAX_CHUNK_RESETS: ClassVar[int] = 3

    def __init__(
        self,
        config: _AllocationConfig,
        datasets_by_name: Mapping[str, Dataset],
        dataset_ids: Mapping[str, int],
        estimation: TokenEstimation,
        deficits: dict[str, float] | None = None,
        ratios: dict[str, TokenRatio] | None = None,
    ) -> None:
        super().__init__(config)
        self._datasets_by_name = dict(datasets_by_name)
        self._dataset_ids = dict(dataset_ids)
        self._estimation = estimation
        self._deficits: dict[str, float] = (
            dict(deficits)
            if deficits is not None
            else dict.fromkeys(config.component_order, 0.0)
        )
        self._ratios: dict[str, TokenRatio] | None = (
            dict(ratios) if ratios is not None else None
        )
        # O(shards) lookup table; rebuilt per process from the local catalog
        # rather than pickled (see __getstate__) or cloned.
        self._cost_table: PerShardTokenCost | None = None
        self._chunk_size = config.chunk_size

    # -- priming ------------------------------------------------------------

    @property
    def is_primed(self) -> bool:
        return self._ratios is not None

    @property
    def requires_priming(self) -> bool:
        """Token mode must measure ratios before it can charge token costs."""
        return not self.is_primed

    @property
    def length_ready(self) -> bool:
        """Length needs the cost table, which needs the primed ratios."""
        return self.is_primed

    def prime(
        self,
        *,
        counting_spec: _TokenCountingSpec | None,
        io_options: Any,
        seed: int,
        pre_tokenize_replay: _PreTokenizeReplay | _UnreplayableOp | None = None,
        mp_context: Any = None,
    ) -> None:
        """Measure per-dataset tokens/byte ratios once."""
        if self.is_primed:
            return
        self._ratios = prime_token_ratios(
            datasets=list(self._datasets_by_name.values()),
            dataset_ids=self._dataset_ids,
            estimation=self._estimation,
            counting_spec=counting_spec,
            io_options=io_options,
            seed=seed,
            mp_context=mp_context,
            pre_tokenize_replay=pre_tokenize_replay,
        )

    def _ensure_cost_table(self) -> PerShardTokenCost:
        if self._cost_table is None:
            if self._ratios is None:
                raise RuntimeError(
                    "Token-aware work source has no token ratios. prime() must "
                    "run (or a checkpoint must be restored) before chunks can "
                    "be produced."
                )
            self._cost_table = PerShardTokenCost(self._datasets_by_name, self._ratios)
        return self._cost_table

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        # O(shards) table; rebuilt per process from the local catalog, not shipped.
        state["_cost_table"] = None
        return state

    # -- chunk production ---------------------------------------------------

    def _snapshot(
        self, cursors: dict[str, _DatasetCursor]
    ) -> tuple[dict[str, float], dict[str, _CursorSnapshot]]:
        """Copy retry-start state (deficits + cursor positions) for rollback."""
        return (
            dict(self._deficits),
            {name: cur._snapshot_state() for name, cur in cursors.items()},
        )

    def _restore(
        self,
        cursors: dict[str, _DatasetCursor],
        snapshot: tuple[dict[str, float], dict[str, _CursorSnapshot]],
    ) -> None:
        """Wind deficits and every cursor back to a retry-start snapshot."""
        deficits, cursor_states = snapshot
        self._deficits = dict(deficits)
        for name, state in cursor_states.items():
            cursors[name]._restore_snapshot_state(
                state, reshuffle=self._config.reshuffle_on_repeat[name]
            )

    def produce(
        self, cursors: dict[str, _DatasetCursor]
    ) -> dict[str, list[SampleId]] | None:
        if self._config._legacy_repeat_skip_tail:
            return self._produce_v5_skip_repeat_tail(cursors)
        return self._produce_draining(cursors)

    def produce_with_token_cost(
        self, cursors: dict[str, _DatasetCursor]
    ) -> tuple[dict[str, list[SampleId]] | None, float]:
        """Allocate a token-positioned chunk and report its committed cost."""
        if self._config._legacy_repeat_skip_tail:
            raise RuntimeError("legacy skip-tail checkpoints predate token schedules")
        costs: list[float] = []
        components = self._produce_draining(cursors, costs=costs)
        return components, math.fsum(costs) if components else 0.0

    def _produce_draining(
        self, cursors: dict[str, _DatasetCursor], *, costs: list[float] | None = None
    ) -> dict[str, list[SampleId]] | None:
        """Draw a chunk; a dry repeat cursor wraps and keeps its drained tail."""
        cfg = self._config
        active_weights = self._active_weights(cursors)
        if not active_weights:
            return None
        if cfg.stop_after_passes is not None and _stop_after_passes_reached(
            cfg, cursors
        ):
            return None
        cost = self._ensure_cost_table().cost  # bound once; called per draw

        order = self._active_order(active_weights)
        cursor_list = [cursors[name] for name in order]
        snapshot = self._snapshot(cursors)
        rr = _DeficitRoundRobin(
            [active_weights[name] for name in order],
            [self._deficits[name] for name in order],
        )
        drawn: list[list[SampleId]] = [[] for _ in order]

        # Every draw consumes a record, so wrapping as often as the carried
        # deficit demands still ends within the chunk's draws.
        best = rr.select()
        for _ in range(self._chunk_size):
            sample_id = cursor_list[best].next_one()
            if sample_id is None:
                name = order[best]
                self._last_failed_component = name
                if cfg.exhausted_policy[name] == "redistribute":
                    # Commit this tail; the next chunk's target drops the
                    # component.
                    break
                ds_max = cfg.max_repeats[name]
                if (
                    cfg.exhausted_policy[name] != "repeat"
                    or (ds_max is not None and cursors[name]._epoch >= ds_max)
                    or (
                        cfg.stop_after_passes is not None
                        and _stop_after_passes_reached(cfg, cursors, (name,))
                    )
                ):
                    # Terminal: the chunk cannot be completed. Roll back so the
                    # None is side-effect-free.
                    self._restore(cursors, snapshot)
                    return None
                available = cursor_list[best]._total_samples
                if (
                    costs is not None
                    and 0 < available <= len(drawn[best])
                    and _is_unbounded(cfg, order)
                ):
                    # No stop or pass limit can discard this attempt. The next
                    # draw alone would exceed a full pass, even if another
                    # dataset subsequently shortens the chunk.
                    required = (
                        self._chunk_size if len(order) == 1 else len(drawn[best]) + 1
                    )
                    self._restore(cursors, snapshot)
                    raise _token_repeat_overdraw(name, available, required)
                cursors[name].reset(reshuffle=cfg.reshuffle_on_repeat[name])
                sample_id = cursor_list[best].next_one()
                if sample_id is None:
                    self._restore(cursors, snapshot)
                    raise ValueError(_repeat_liveness_error(cfg, name, 0, 1))

            drawn[best].append(sample_id)
            draw_cost = cost(order[best], sample_id)
            if costs is not None:
                costs.append(draw_cost)
            best = rr.charge_and_select(best, draw_cost)

        if costs is not None:
            # Only repeat cursors can wrap. An actual allocation larger than a
            # pass violates the repeat contract; a partial terminal attempt was
            # already rolled back above.
            for name, samples, cursor in zip(order, drawn, cursor_list):
                if len(samples) > cursor._total_samples:
                    self._restore(cursors, snapshot)
                    raise _token_repeat_overdraw(
                        name, cursor._total_samples, len(samples)
                    )

        # Checkpoint validation requires deficit keys for retired components too.
        self._deficits.update(zip(order, rr.deficits))
        return {name: samples for name, samples in zip(order, drawn) if samples}

    def _produce_v5_skip_repeat_tail(
        self, cursors: dict[str, _DatasetCursor]
    ) -> dict[str, list[SampleId]] | None:
        """Draw as v5 did: a dry repeat cursor restarts the chunk from its next pass."""
        cfg = self._config
        active_weights = self._active_weights(cursors)
        if not active_weights:
            return None
        cost = self._ensure_cost_table().cost  # bound once; called per draw

        order = self._active_order(active_weights)
        weights = [active_weights[name] for name in order]
        cursor_list = [cursors[name] for name in order]
        snapshot = self._snapshot(cursors)
        resets: dict[str, int] = {}

        while True:
            # A dataset may satisfy the pass floor on an earlier chunk boundary.
            if cfg.stop_after_passes is not None and _stop_after_passes_reached(
                cfg, cursors
            ):
                return None
            rr = _DeficitRoundRobin(weights, [self._deficits[name] for name in order])
            drawn: list[list[SampleId]] = [[] for _ in order]
            retry = False

            best = rr.select()
            for _ in range(self._chunk_size):
                sample_id = cursor_list[best].next_one()
                if sample_id is None:
                    name = order[best]
                    self._last_failed_component = name
                    if cfg.exhausted_policy[name] == "redistribute":
                        # Commit this tail before removing the component from the
                        # next target. Stop/repeat still roll back whole attempts.
                        break
                    # Roll back the partial attempt before deciding whether this
                    # is a repeat retry or a fixed-point terminal state.
                    self._restore(cursors, snapshot)
                    if cfg.exhausted_policy[name] == "repeat":
                        ds_max = cfg.max_repeats[name]
                        if ds_max is not None and cursors[name]._epoch >= ds_max:
                            return None
                        # Count the just-exhausted pass without consuming this chunk.
                        if cfg.stop_after_passes is not None and (
                            _stop_after_passes_reached(cfg, cursors, (name,))
                        ):
                            return None
                        resets[name] = resets.get(name, 0) + 1
                        # Each retry restarts the chunk, so a deficit above a
                        # full pass would retry forever.
                        if resets[name] > self._MAX_CHUNK_RESETS:
                            raise RuntimeError(
                                f"Dataset '{name}' "
                                f"({cursors[name]._total_samples} samples) was "
                                f"exhausted {resets[name]} times while filling "
                                f"one chunk: its token deficit reached "
                                f"{rr.deficits[best]:.0f} within the attempt, "
                                f"more than a full pass, so retrying cannot "
                                f"converge. Increase the dataset, lower "
                                f"chunk_size, or bound the run via "
                                f"max_repeats/stop_after_passes."
                            )
                        cursors[name].reset(reshuffle=cfg.reshuffle_on_repeat[name])
                        # Preserve the reset so another dry cursor on retry
                        # restores to the deterministic top of that retry.
                        snapshot[1][name] = cursors[name]._snapshot_state()
                        retry = True
                        break
                    return None  # "stop" policy; snapshot already restored

                drawn[best].append(sample_id)
                best = rr.charge_and_select(best, cost(order[best], sample_id))

            if retry:
                continue

            # Argmax only depends on relative deficits, so unlike sample quota
            # rounding it needs no zero-sum reset. Checkpoint validation requires
            # deficit keys to match component_order, including retired components.
            self._deficits.update(zip(order, rr.deficits))
            return {name: samples for name, samples in zip(order, drawn) if samples}

    def target_mixture(
        self, cursors: dict[str, _DatasetCursor]
    ) -> dict[str, float] | None:
        """Declared token mixture for downstream enforcement."""
        return dict(self._active_weights(cursors))

    # -- length estimation --------------------------------------------------

    def effective_shares(self) -> dict[str, float]:
        """Long-run sample shares ``normalize(m_c / mean_tokens_c)``."""
        cost_table = self._ensure_cost_table()
        cfg = self._config
        raw = {
            name: cfg.weights[name] / cost_table.mean_cost(name)
            for name in cfg.component_order
        }
        total = sum(raw.values())
        return {name: value / total for name, value in raw.items()}

    def validate_liveness(
        self,
        cursors: dict[str, _DatasetCursor],
        peak_shares: _PeakShares | None = None,
        *,
        varying: bool = False,
    ) -> None:
        """Reject repeat datasets that are clearly too small for token draws.

        ``peak_shares`` are shares of a chunk's records, not of its tokens.
        """
        del varying  # the safety factor already covers carried deficits
        if not self.is_primed:
            return
        cfg = self._config
        if not any(policy == "repeat" for policy in cfg.exhausted_policy.values()):
            return
        peaks = (
            self._fixed_peak_shares(self._max_repeat_shares(self.effective_shares()))
            if peak_shares is None
            else peak_shares
        )

        def required(name: str) -> int:
            # No component can supply more than the entire chunk.
            return max(
                min(size, math.ceil(share * size * self._TOKEN_LIVENESS_SAFETY))
                for size, share in peaks[name].items()
            )

        _validate_repeat_liveness(cfg, cursors, required, peak_shares)

    def estimate_remaining_samples(self, cursors: dict[str, _DatasetCursor]) -> int:
        """Estimate remaining samples from token-mode effective draw shares."""
        cfg = self._config
        shares = self.effective_shares()
        return _average_quota_remaining_samples(
            cfg,
            cursors,
            {name: shares[name] * cfg.chunk_size for name in cfg.component_order},
        )

    def set_chunk_size(self, chunk_size: int) -> None:
        self._chunk_size = chunk_size

    # -- clone / checkpoint -------------------------------------------------

    def clone(self) -> "TokenAwareStrategy":
        clone = TokenAwareStrategy(
            config=self._config,
            datasets_by_name=self._datasets_by_name,
            dataset_ids=self._dataset_ids,
            estimation=self._estimation,
            deficits=self._deficits,
            ratios=self._ratios,
        )
        clone._with_weights_of(self)
        return clone

    def checkpoint_state(self) -> dict[str, Any]:
        # Preserve unprimed templates with token_ratios=None; producing lanes
        # are primed.
        return {
            "token_deficits": dict(self._deficits),
            "token_ratios": (
                None
                if self._ratios is None
                else {name: ratio.to_state() for name, ratio in self._ratios.items()}
            ),
        }

    @classmethod
    def from_scratch(
        cls,
        config: _AllocationConfig,
        *,
        datasets_by_name: Mapping[str, Dataset],
        dataset_ids: Mapping[str, int],
        estimation: TokenEstimation | None,
    ) -> "TokenAwareStrategy":
        assert estimation is not None  # token mode is selected only with estimation
        return cls(
            config=config,
            datasets_by_name=datasets_by_name,
            dataset_ids=dataset_ids,
            estimation=estimation,
        )

    @classmethod
    def from_checkpoint(
        cls,
        config: _AllocationConfig,
        ckpt: _StaticMixtureStateV7,
        *,
        datasets_by_name: Mapping[str, Dataset],
        dataset_ids: Mapping[str, int],
        estimation: TokenEstimation | None,
    ) -> "TokenAwareStrategy":
        # token_deficits is always present; token_ratios=None means unprimed.
        assert ckpt.token_deficits is not None
        assert estimation is not None  # the parity guard ensures token construction
        ratios = (
            None
            if ckpt.token_ratios is None
            else {k: TokenRatio.from_state(v) for k, v in ckpt.token_ratios.items()}
        )
        return cls(
            config=config,
            datasets_by_name=datasets_by_name,
            dataset_ids=dataset_ids,
            estimation=estimation,
            deficits=ckpt.token_deficits,
            ratios=ratios,
        )


#: Maps the persisted ``allocation_mode`` tag to its strategy class. A new
#: strategy declares its tag and registers here; the load path needs no other
#: change.
_STRATEGY_BY_MODE: dict[str, type[AllocationStrategy]] = {
    cls.allocation_mode: cls
    for cls in (AccumulatorStrategy, LegacyFixedStrategy, TokenAwareStrategy)
}


# ---------------------------------------------------------------------------
# Main work source
# ---------------------------------------------------------------------------


def _config_differences(expected: Any, found: Any, path: str) -> list[str]:
    if isinstance(expected, dict) and isinstance(found, dict):
        return [
            difference
            for key in sorted(set(expected) | set(found), key=str)
            for difference in _config_differences(
                expected.get(key, "<missing>"),
                found.get(key, "<missing>"),
                f"{path}[{key!r}]",
            )
        ]
    if expected == found:
        return []
    return [f"{path}: constructor={expected!r} != checkpoint={found!r}"]


_LISTED_DIFFERENCES = 5


def _schedule_mismatch(
    expected: dict[str, Any] | None, found: dict[str, Any] | None
) -> str | None:
    """Explain why a checkpoint's schedule differs from the work source's."""
    if expected == found:
        return None
    if found is None:
        return (
            "Checkpoint was written by a StaticMixtureWorkSource, which has no "
            "schedule. Restore it into a StaticMixtureWorkSource."
        )
    if expected is None:
        return (
            "Checkpoint was written by a ScheduledMixtureWorkSource. Restore it "
            "into one built with the same schedule."
        )
    differences = _config_differences(expected, found, "schedule")
    if len(differences) > _LISTED_DIFFERENCES:
        hidden = len(differences) - _LISTED_DIFFERENCES
        differences = [*differences[:_LISTED_DIFFERENCES], f"... and {hidden} more"]
    return (
        "Checkpoint schedule differs from this work source's: "
        + "; ".join(differences)
        + ". Build the work source with the schedule the run started with."
    )


class _MixtureWorkSource(WorkSource):
    """Allocation, cursors, lanes and checkpoints shared by mixture work sources.

    Subclasses decide how the weights evolve: :class:`StaticMixtureWorkSource`
    keeps them fixed, ``ScheduledMixtureWorkSource`` installs each chunk round's
    weights from a schedule. The allocator and cursors carry across changes.
    """

    # Only a scheduled source can leave redistributing records at weight 0,
    # or read its schedule's records shuffled.
    _leftover_policy: Literal["error", "drop"] = "error"
    _order: Literal["schedule", "shuffled"] = "schedule"

    def __init__(
        self,
        datasets: list[Dataset],
        weights: Mapping[str, float],
        chunk_size: int = 16384,
        seed: int = 0,
        shuffle_shards: bool = True,
        shuffle_within_shard: bool = False,
        shuffle_block_size: ShuffleBlockSpec = None,
        exhausted_policy: str | Mapping[str, str] | None = None,
        reshuffle_on_repeat: bool | Mapping[str, bool] | _Sentinel = _Sentinel.UNSET,
        max_repeats: int | None | Mapping[str, int | None] = None,
        stop_after_passes: int | None | _Sentinel = _STOP_AFTER_PASSES_UNSET,
        lane_assignment: Literal["modulo", "permute"] = "permute",
        token_estimation: TokenEstimation | None = None,
        *,
        supports_redistribution: bool = True,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not datasets:
            raise ValueError("At least one dataset must be provided")
        if lane_assignment not in ("modulo", "permute"):
            raise ValueError(
                "lane_assignment must be 'modulo' or 'permute', "
                f"got {lane_assignment!r}"
            )
        super().__init__()

        # Remember which exhaustion-policy args the caller set explicitly: a
        # resume rejects a caller that contradicts the checkpoint, while args
        # left at their defaults still inherit the frozen policy even if the
        # default has since moved (see load_state_dict).
        self._explicit_policy_fields: frozenset[str] = frozenset(
            name
            for name, provided in (
                ("exhausted_policy", exhausted_policy is not None),
                ("reshuffle_on_repeat", reshuffle_on_repeat is not _Sentinel.UNSET),
                ("max_repeats", max_repeats is not None),
                (
                    "stop_after_passes",
                    stop_after_passes is not _STOP_AFTER_PASSES_UNSET,
                ),
            )
            if provided
        )

        # Presence of token_estimation selects the token-aware allocator;
        # absence is the default sample-based mode. The chosen strategy is the
        # single source of truth for the mixture unit
        # (see AllocationStrategy.mixture_unit).
        self._token_estimation: TokenEstimation | None = token_estimation
        self._datasets: list[Dataset] = list(datasets)
        component_order = tuple(ds.name for ds in self._datasets)

        self._init_lock = new_discovery_lock()
        self._cursors: dict[str, _DatasetCursor] = {}
        # The normalized starting weights; a scheduled source may hold some at 0.
        self._weights = {name: weights[name] for name in component_order}
        self._global_chunk_index = 0
        self._lane_assignment: str = lane_assignment
        # _perm_* memoize the current block's permutation (reshuffled once per block).
        self._perm_block: int = -1
        self._perm_order: list[int] = []

        _validate_block_size(shuffle_block_size)
        self._shuffle_block_size_spec: ShuffleBlockSpec = shuffle_block_size

        self._dataset_ids = {ds.name: i for i, ds in enumerate(self._datasets)}
        self._datasets_by_id = dict(enumerate(self._datasets))
        self._shuffle_shards = shuffle_shards
        self._shuffle_within_shard = shuffle_within_shard
        self._seed = seed

        # Resolve the stop_after_passes default: unset (caller passed nothing) becomes
        # stop_after_passes=1 — epoch the slowest dataset once, repeat the rest —
        # unless the caller opted into the explicit stop/cap API, which is
        # mutually exclusive with stop_after_passes.
        if stop_after_passes is _STOP_AFTER_PASSES_UNSET:
            stop_after_passes = (
                1 if exhausted_policy is None and max_repeats is None else None
            )

        # Validate stop_after_passes and its interactions up-front so a contradictory
        # config fails loudly instead of silently overriding the caller.
        if stop_after_passes is not None:
            if isinstance(stop_after_passes, bool) or not isinstance(
                stop_after_passes, int
            ):
                raise ValueError(
                    f"stop_after_passes must be a positive int or None, got {stop_after_passes!r}"
                )
            if stop_after_passes < 1:
                raise ValueError(
                    f"stop_after_passes must be >= 1, got {stop_after_passes}"
                )

        # An unspecified policy resolves to "stop" normally, but to "repeat"
        # under stop_after_passes, which requires every dataset to repeat.
        policy_default = "repeat" if stop_after_passes is not None else "stop"
        if exhausted_policy is None:
            exhausted_policy = policy_default
        exhausted_policy_map = _normalize_per_dataset(
            exhausted_policy,
            component_order,
            default=policy_default,
            name="exhausted_policy",
        )
        valid_policies = {"stop", "redistribute", "repeat"}
        for ds_name, policy in exhausted_policy_map.items():
            if policy not in valid_policies:
                raise ValueError(
                    f"exhausted_policy['{ds_name}']={policy!r} must be one of "
                    f"{sorted(valid_policies)}"
                )

        if stop_after_passes is not None:
            conflicting = sorted(
                ds for ds, pol in exhausted_policy_map.items() if pol != "repeat"
            )
            if conflicting:
                raise ValueError(
                    f"stop_after_passes={stop_after_passes} requires every dataset to repeat "
                    f"toward the global floor, but exhausted_policy sets "
                    f"{conflicting} to a non-'repeat' policy. stop_after_passes governs "
                    f"termination globally (stop once every dataset has completed "
                    f"{stop_after_passes} pass(es)); drop the explicit exhausted_policy "
                    f"override or drop stop_after_passes."
                )
            if max_repeats is not None:
                raise ValueError(
                    f"stop_after_passes={stop_after_passes} cannot be combined with "
                    f"max_repeats={max_repeats!r}: stop_after_passes is a global lower "
                    f"bound on passes while max_repeats is a per-dataset upper "
                    f"cap that could force the stream to end before the floor is "
                    f"reached. Use one or the other."
                )

        if reshuffle_on_repeat is _Sentinel.UNSET:
            reshuffle_on_repeat = True
        reshuffle_on_repeat_map = _normalize_per_dataset(
            reshuffle_on_repeat,
            component_order,
            default=True,
            name="reshuffle_on_repeat",
        )

        max_repeats_map = _normalize_per_dataset(
            max_repeats,
            component_order,
            default=None,
            name="max_repeats",
        )

        # Defaults are harmless. Scalar settings can serve the repeating part of
        # a mixed source; otherwise report non-default settings that have no effect.
        has_repeat = "repeat" in exhausted_policy_map.values()
        for setting, spec, default in (
            ("max_repeats", max_repeats, None),
            ("reshuffle_on_repeat", reshuffle_on_repeat, True),
        ):
            if isinstance(spec, Mapping):
                for ds_name, value in spec.items():
                    if value != default and exhausted_policy_map[ds_name] != "repeat":
                        warnings.warn(
                            f"{setting}['{ds_name}']={value} has no effect with "
                            f"exhausted_policy['{ds_name}']="
                            f"'{exhausted_policy_map[ds_name]}'",
                            RuntimeWarning,
                            stacklevel=2,
                        )
            elif spec != default and not has_repeat:
                warnings.warn(
                    f"{setting}={spec} has no effect without a repeat component",
                    RuntimeWarning,
                    stacklevel=2,
                )

        self._alloc_config = _AllocationConfig(
            component_order=component_order,
            weights=self._weights,
            supports_redistribution=supports_redistribution,
            chunk_size=chunk_size,
            exhausted_policy=exhausted_policy_map,
            reshuffle_on_repeat=reshuffle_on_repeat_map,
            max_repeats=max_repeats_map,
            stop_after_passes=stop_after_passes,
        )

        self._strategy: AllocationStrategy = self._build_fresh_strategy()
        self._knobs_by_name: dict[str, _DatasetKnobs] = {}
        if all(ds._metadata is not None for ds in datasets):
            self._ensure_cursors()

    def __getstate__(self) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
        """Capture the source before or after cursor setup and step-plan binding."""
        with self._init_lock:
            state = super().__getstate__()
            attrs, slots = state if isinstance(state, tuple) else (state, None)
            # The default pickle state can reference the live instance dict.
            attrs = cast(dict[str, Any], attrs).copy()
            del attrs["_init_lock"]
            return (attrs, slots) if slots is not None else attrs

    def __setstate__(
        self, state: dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]
    ) -> None:
        if isinstance(state, tuple):
            state, slots = state
            for name, value in slots.items():
                object.__setattr__(self, name, value)
        vars(self).update(state)
        self._init_lock = new_discovery_lock()

    def _ensure_cursors(self) -> None:
        """Initialize once when planning first needs physical shard counts."""
        if self._knobs_by_name:
            return
        with self._init_lock:
            if not self._knobs_by_name:
                self._initialize_cursors()

    def _initialize_cursors(self) -> None:
        shuffle_block_size = self._shuffle_block_size_spec
        seed = self._seed
        shuffle_shards = self._shuffle_shards
        shuffle_within_shard = self._shuffle_within_shard
        # max_shard is only consumed by the "auto" path; default to 0 so the
        # value is well-defined but unused for the other specs.
        max_shard = 0
        if shuffle_block_size == "auto":
            per_dataset_max = [ds.max_count() for ds in self._datasets]
            max_shard = max(per_dataset_max, default=0)
            if max_shard <= 0:
                raise ValueError(
                    "shuffle_block_size='auto' requires at least one non-empty "
                    "shard across the provided datasets"
                )

        knobs_by_name: dict[str, _DatasetKnobs] = {}
        cursors: dict[str, _DatasetCursor] = {}
        for dataset_id, ds in enumerate(self._datasets):
            total = ds.total()
            knobs = _DatasetKnobs(
                seed=seed,
                shuffle_shards=shuffle_shards,
                shuffle_within_shard=shuffle_within_shard,
                shuffle_block_size=_resolve_block_size(
                    shuffle_block_size, total, max_shard
                ),
            )
            knobs_by_name[ds.name] = knobs
            cursor = _DatasetCursor(dataset_id, ds.ids(), ds.counts(), knobs)

            # Keep empty cursors: their own policy governs exhaustion, and repeat
            # liveness validation below rejects datasets that cannot supply a chunk.
            cursors[ds.name] = cursor

        for ds_name, policy in self._alloc_config.exhausted_policy.items():
            if policy == "stop" and cursors[ds_name]._total_samples == 0:
                raise ValueError(
                    f"Dataset '{ds_name}' has 0 samples and exhausted_policy='stop'; "
                    "provide a non-empty dataset or change its exhaustion policy."
                )

        self._cursors = cursors
        try:
            self._validate_mixture()
            if not any(cur._total_samples for cur in cursors.values()):
                raise ValueError("At least one dataset must contain samples")
            self._recompute_total_samples()
        except BaseException:
            self._cursors = {}
            raise
        self._knobs_by_name = knobs_by_name

    def _recompute_total_samples(self) -> None:
        """Derive ``total_samples`` from boundedness and strategy readiness.

        length_ready is False for an unprimed token strategy (its estimate
        needs the cost table), so total_samples stays None until prime() and
        reading it raises instead of exposing a plausible-looking placeholder.
        """
        if _is_unbounded(self._alloc_config):
            self._total_samples: int | float | None = float("inf")
        elif not self._strategy.length_ready:
            self._total_samples = None
        else:
            self._total_samples = self._strategy.estimate_remaining_samples(
                self._cursors
            )

    @property
    def total_samples(self) -> int | float:
        """Samples this source will produce (``float("inf")`` when unbounded)."""
        self._ensure_cursors()
        if self._total_samples is None:
            raise RuntimeError(
                "total_samples is unavailable before priming: the token-aware "
                "length estimate needs the primed cost table. prime() must run "
                "(or a checkpoint must be restored) first."
            )
        return self._total_samples

    def _build_fresh_strategy(self) -> AllocationStrategy:
        """Construct the mode-appropriate strategy with empty carry state.

        Presence of ``token_estimation`` selects the token-aware allocator;
        absence is the default accumulator. Dispatch mirrors the load path: one
        registry lookup, one uniform factory call.
        """
        mode = "token_aware" if self._token_estimation is not None else "accumulator"
        return _STRATEGY_BY_MODE[mode].from_scratch(
            self._alloc_config,
            datasets_by_name={ds.name: ds for ds in self._datasets},
            dataset_ids=dict(self._dataset_ids),
            estimation=self._token_estimation,
        )

    # -- weight policy hooks -----------------------------------------------

    def _validate_mixture(self) -> None:
        """Reject a configuration whose repeat datasets cannot fill their quotas.

        The guard lives on the strategy: sample mode checks immediately, and an
        unprimed token strategy waits until prime() supplies the ratios.
        """
        self._strategy.validate_liveness(self._cursors)

    def _apply_round_weights(self, chunk_round: int) -> None:
        """Install the weights for ``chunk_round``; fixed weights need nothing."""
        del chunk_round

    def _chunk_target_mixture(self) -> dict[str, float] | None:
        """Target to stamp on the next chunk, or None to count the chunk."""
        return self._strategy.target_mixture(self._cursors)

    @property
    def _schedule_config(self) -> dict[str, Any] | None:
        """Schedule configuration a checkpoint must match, if any."""
        return None

    @property
    def _schedule_state(self) -> dict[str, Any] | None:
        """Schedule progress a checkpoint must carry, if any."""
        return None

    def _load_schedule_state(self, state: dict[str, Any] | None) -> None:
        """Restore what :attr:`_schedule_state` wrote."""
        del state

    def _produce_chunk(self) -> dict[str, list[SampleId]] | None:
        """Advance the allocator and update the remaining sample estimate."""
        components = self._strategy.produce(self._cursors)
        if components:
            self._recompute_total_samples()
        return components

    def clone_for_lane(self, lane_id: int, canonical_replicas: int) -> WorkSource:
        """Lightweight clone that avoids deepcopying large cursor buffers.

        The default ``WorkSource`` implementation performs a full ``deepcopy``,
        which replicates every per-dataset order list. Those lists can be very
        large and immutable, so we instead share the order buffers and copy only
        the mutable cursor state.
        """
        self._ensure_cursors()
        if self._cloned:
            raise RuntimeError(
                "State Error: clone_for_lane should only be called on user-defined WorkSource instances."
            )

        clone = object.__new__(type(self))
        WorkSource.__init__(clone)
        clone._init_lock = new_discovery_lock()

        clone._datasets = list(self._datasets)
        clone._dataset_ids = dict(self._dataset_ids)
        clone._datasets_by_id = dict(self._datasets_by_id)
        clone._alloc_config = self._alloc_config  # frozen, safe to share
        clone._explicit_policy_fields = self._explicit_policy_fields
        clone._seed = self._seed
        clone._global_chunk_index = self._global_chunk_index
        clone._lane_assignment = self._lane_assignment
        clone._perm_block = -1
        clone._perm_order = []
        clone._shuffle_block_size_spec = self._shuffle_block_size_spec
        clone._knobs_by_name = dict(self._knobs_by_name)
        clone._token_estimation = self._token_estimation

        clone._strategy = self._strategy.clone()

        clone._cursors = {name: cur._clone() for name, cur in self._cursors.items()}

        clone._total_samples = self._total_samples

        clone._cloned = True
        clone._bind_lane(lane_id, canonical_replicas)
        return clone

    def chunk_size_hint(self) -> int | None:
        return self._alloc_config.chunk_size

    @property
    def datasets_by_id(self) -> Mapping[int, Dataset]:
        """Mapping of dataset_id to its Dataset descriptor.

        The engine forwards this mapping to FetchOp so it can construct a
        dataset-aware shard store internally. Reading this mapping does not
        trigger dataset discovery.
        """
        # We expose a copy to avoid external objects interfering with our internal state.
        return dict(self._datasets_by_id)

    @property
    def dataset_ids(self) -> Mapping[str, int]:
        """Mapping of dataset name to the stable dataset_id used in SampleIds."""
        # We expose a copy to avoid external objects interfering with our internal state.
        return dict(self._dataset_ids)

    def component_ids(self) -> Mapping[str, int]:
        """Component ids are the dataset ids: fixed at construction.

        Chunk component names are dataset names, so samples end up labelled
        with the same id that already identifies their dataset in SampleIds.
        """
        return dict(self._dataset_ids)

    def continues_after_exhaustion(self) -> frozenset[str]:
        """Components configured with ``exhausted_policy="redistribute"``."""
        return self._alloc_config.redistributing

    # ------------------------------------------------------------------
    # Token-aware priming
    # ------------------------------------------------------------------

    @property
    def requires_token_priming(self) -> bool:
        """True when this source still needs :meth:`prime` before producing chunks.

        The pipeline driver checks this hook before engine construction (and
        before pickling for DataLoader/MTP workers, so the primed ratios are
        inherited instead of re-measured). Primed checkpoints restore their
        ratios and report False; an unprimed template checkpoint restores to
        True and must be primed before producing.
        """
        return self._strategy.requires_priming

    @property
    def _priming_may_start_workers(self) -> bool:
        if self._token_estimation is None or not self.requires_token_priming:
            return False
        _, to_measure = self._token_estimation._resolve_primer(self._dataset_ids.keys())
        return bool(to_measure)

    def prime(
        self,
        *,
        io_options: Any = None,
        counting_spec: _TokenCountingSpec | None = None,
        pre_tokenize_replay: _PreTokenizeReplay | _UnreplayableOp | None = None,
        mp_context: Any = None,
    ) -> None:
        """Calibrate per-dataset tokens/byte ratios before execution.

        This is idempotent, does nothing in sample mode, and preserves ratios
        restored from a checkpoint.
        """
        self._ensure_cursors()
        self._strategy.prime(
            counting_spec=counting_spec,
            io_options=io_options,
            seed=self._seed,
            pre_tokenize_replay=pre_tokenize_replay,
            mp_context=mp_context,
        )
        self._validate_mixture()
        self._recompute_total_samples()

    def estimated_tokens(self) -> dict[str, float]:
        """Estimated tokens each dataset holds, keyed by dataset name.

        These are the per-record estimates that token-aware allocation and a
        ``MixtureSchedule(unit="token")`` count, summed over every record, so
        phases placed at their running totals end close to where each dataset
        runs dry. A boundary is planned from the mean record cost, so a phase
        can end a little before or after its dataset does. Needs ``token_estimation`` and primed ratios:
        ``Pipeline.estimated_tokens()`` primes through the pipeline's tokenize
        op first.
        """
        strategy = self._strategy
        if not isinstance(strategy, TokenAwareStrategy):
            raise ValueError(
                "estimated_tokens() needs a work source with token_estimation"
            )
        costs = strategy._ensure_cost_table()
        return {
            name: costs.total_cost(name) for name in self._alloc_config.component_order
        }

    # ------------------------------------------------------------------
    # Chunk production
    # ------------------------------------------------------------------

    def next_chunk(self) -> WorkChunk | None:
        """Return the next chunk for a given canonical lane and worker.

        This implementation follows a compute-everywhere-then-discard strategy:

        - Enumerate the global chunk stream deterministically using the existing
          chunking logic.
        - Assign each global chunk index ``g`` to a lane via :meth:`_lane_for_chunk`.
        - Discard non-matching chunks locally.
        """
        self._ensure_cursors()
        assert self._lane is not None, (
            "Please assign lane for WorkSource before requesting chunk."
        )
        assert self._canon is not None, (
            "Please assign lane for WorkSource before requesting chunk."
        )
        while True:
            self._apply_round_weights(self._chunk_round(self._global_chunk_index))
            g = self._global_chunk_index
            owned = self._lane_for_chunk(g) == (self._lane % self._canon)
            # A boundary chunk keeps the target it was allocated against. EOD
            # announces its exhausted components; subsequent targets omit them.
            # Capture it before produce() advances the cursors.
            target_mixture = self._chunk_target_mixture() if owned else None
            components = self._produce_chunk()
            if not components and self._restart_dry_round():
                continue
            if not components:
                # Count global chunks, not this lane's output: a valid source
                # can finish before assigning any chunks to this lane.
                if self._global_chunk_index == 0:
                    name = self._strategy._last_failed_component
                    dataset = f"dataset {name!r}" if name is not None else "a dataset"
                    raise ValueError(
                        "Cannot produce the first chunk "
                        f"(chunk_size={self._alloc_config.chunk_size}): "
                        f"{dataset} cannot supply its requested allocation. "
                        "Reduce chunk_size or adjust the mixture or exhaustion policies."
                    )
                return None
            self._global_chunk_index += 1
            if not owned:
                continue
            return WorkChunk(
                components=components,
                seed=self._seed,
                target_mixture=target_mixture,
                source_exhausted=self._source_exhausted_components(),
            )

    def _restart_dry_round(self) -> bool:
        """Re-plan a round whose mixture ran dry; True if chunks can follow."""
        return False

    def _lane_for_chunk(self, g: int) -> int:
        """Map global chunk index ``g`` to a canonical lane.

        Plain ``g % canon`` (``lane_assignment="modulo"``) is vulnerable to
        cadence-sharding resonance: the SWRR allocator emits a rare component
        roughly every ``1 / weight`` chunks, and when that period shares a
        factor with ``canon`` the component lands on only ``gcd(period, canon)``
        of the lanes. The starved lanes can stall a downstream gate (e.g. a
        strict ``ensure_mixture``) that waits for that component.

        ``"permute"`` (the default) routes each block of ``canon`` consecutive
        chunks through a seeded permutation of the lanes: every block still
        hands each lane exactly one chunk (load balance and exactly-once
        preserved), the map is a pure function of ``(seed, g)`` so replay is
        unaffected, and a periodic emitter now sprays lanes ~uniformly. The seed
        composes integers rather than hashing a tuple because ``hash()`` is not
        stable across processes (PYTHONHASHSEED).
        """
        assert self._canon is not None
        if self._lane_assignment != "permute":
            return g % self._canon
        block, slot = divmod(g, self._canon)
        if block != self._perm_block:
            order = list(range(self._canon))
            random.Random(self._seed + block * _GOLDEN_RATIO_64).shuffle(order)
            self._perm_block = block
            self._perm_order = order
        return self._perm_order[slot]

    def _chunk_round(self, g: int) -> int:
        """Position of global chunk ``g`` within its lane's chunk sequence.

        Lanes are consumed at the same pace, so a schedule indexes by this. It
        equals ``g // canon`` only because :meth:`_lane_for_chunk` gives every
        lane exactly one chunk per block of ``canon`` consecutive chunks; a new
        lane assignment must keep that property.
        """
        assert self._canon is not None
        return g // self._canon

    def _source_exhausted_components(self) -> tuple[str, ...]:
        """List permanently exhausted components after a successful chunk.

        Uses checkpointed cursors so replay recovers the same exhaustion state.
        Repeat boundaries (including stop_after_passes) do not count.
        """
        cfg = self._alloc_config
        return tuple(
            name
            for name in cfg.component_order
            if _effective_remaining_samples(cfg, name, self._cursors[name]) == 0
        )

    # ------------------------------------------------------------------
    # Length
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Estimated number of samples left to yield across all chunks.

        Exact only when every dataset redistributes; otherwise quota rounding
        and token costs can make it high or low.
        """
        self._ensure_cursors()
        if hasattr(self, "_alloc_config"):
            cfg = self._alloc_config
            if _is_unbounded(cfg):
                raise TypeError(
                    "len() is not defined for an infinite work source "
                    "(at least one dataset has exhausted_policy='repeat' "
                    "with max_repeats=None)"
                )

        return self._strategy.estimate_remaining_samples(self._cursors)

    # ------------------------------------------------------------------
    # Indexing (not supported)
    # ------------------------------------------------------------------

    def sample_id_at(self, index: int) -> SampleId:
        raise NotImplementedError(f"{type(self).__name__} is not yet indexable")

    def supports_indexing(self) -> bool:
        return False

    # ------------------------------------------------------------------
    # Checkpoint / restore
    # ------------------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        self._ensure_cursors()
        base = super().state_dict()
        cursor_states = {
            name: cur.checkpoint_state() for name, cur in self._cursors.items()
        }
        cfg = self._alloc_config
        strategy_state = self._strategy.checkpoint_state()
        # seed / shuffle_shards / shuffle_within_shard are identical across
        # the per-dataset knobs by construction; pick any one as a representative.
        sample_knobs = next(iter(self._knobs_by_name.values()))
        cursor_block_sizes = {
            name: self._knobs_by_name[name].shuffle_block_size for name in self._cursors
        }
        state = _StaticMixtureStateV7(
            lane_id=base["lane_id"],
            canonical_replicas=base["canonical_replicas"],
            chunk_size_hint=base["chunk_size_hint"],
            seed=int(self._seed),
            chunk_size=int(cfg.chunk_size),
            knobs={
                "shuffle_shards": sample_knobs.shuffle_shards,
                "shuffle_within_shard": sample_knobs.shuffle_within_shard,
            },
            shuffle_block_size_spec=self._shuffle_block_size_spec,
            cursor_block_sizes=cursor_block_sizes,
            global_chunk_index=int(self._global_chunk_index),
            weights=dict(self._strategy.weights),
            component_order=list(cfg.component_order),
            dataset_ids=dict(self._dataset_ids),
            cursor_states=cursor_states,
            cursor_positions={
                name: int(cur_state["position"])
                for name, cur_state in cursor_states.items()
            },
            cursor_epochs={
                name: int(cur_state["epoch"])
                for name, cur_state in cursor_states.items()
            },
            exhausted_policy=dict(cfg.exhausted_policy),
            reshuffle_on_repeat=dict(cfg.reshuffle_on_repeat),
            max_repeats=dict(cfg.max_repeats),
            stop_after_passes=cfg.stop_after_passes,
            lane_assignment=self._lane_assignment,
            allocation_mode=self._strategy.allocation_mode,
            # Strategies report only their own fields; other modes' fields
            # serialize as None. The unit is implied by allocation_mode.
            accumulators=strategy_state.get("accumulators"),
            token_deficits=strategy_state.get("token_deficits"),
            token_ratios=strategy_state.get("token_ratios"),
            _legacy_repeat_skip_tail=cfg._legacy_repeat_skip_tail,
            schedule=self._schedule_config,
            schedule_state=self._schedule_state,
            _legacy_retirement_rounding=cfg._legacy_retirement_rounding,
            leftover_policy=self._leftover_policy,
            order=self._order,
        )
        return state.to_dict()

    def _reject_policy_override(self, ckpt: _StaticMixtureStateV7) -> None:
        """Fail a resume whose explicit policy args contradict the checkpoint.

        A resume restores the policy frozen in the checkpoint, so an explicit
        constructor arg that disagrees would be silently dropped. Only args the
        caller set explicitly are compared, so a default that has since moved
        still resumes cleanly.
        """
        seeded = self._alloc_config
        candidates = (
            ("exhausted_policy", seeded.exhausted_policy, ckpt.exhausted_policy),
            (
                "reshuffle_on_repeat",
                seeded.reshuffle_on_repeat,
                ckpt.reshuffle_on_repeat,
            ),
            ("max_repeats", seeded.max_repeats, ckpt.max_repeats),
            ("stop_after_passes", seeded.stop_after_passes, ckpt.stop_after_passes),
            ("leftover_policy", self._leftover_policy, ckpt.leftover_policy),
        )
        conflicts = [
            f"{name}: constructor={got!r} != checkpoint={want!r}"
            for name, got, want in candidates
            if name in self._explicit_policy_fields and got != want
        ]
        if conflicts:
            raise RuntimeError(
                "Constructor exhaustion-policy args contradict the checkpoint, "
                "which a resume cannot honor (the frozen policy is restored "
                "instead). Drop the conflicting args or resume from a matching "
                "config: " + "; ".join(conflicts)
            )

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._ensure_cursors()
        ckpt = _StaticMixtureStateV7.load(state)

        self._verify_base_state(int(ckpt.lane_id), int(ckpt.canonical_replicas))

        # Mode parity: silently flipping the allocation unit mid-run would
        # change every subsequent chunk's composition. The fresh strategy (built
        # in __init__ from how this instance was constructed) must agree with
        # the checkpoint on the token/samples axis.
        strategy_cls = _STRATEGY_BY_MODE.get(ckpt.allocation_mode)
        if strategy_cls is None:
            raise RuntimeError(
                f"Unknown allocation_mode {ckpt.allocation_mode!r} in checkpoint"
            )
        # The schedule is configuration, so a resume must bring the same one.
        mismatch = _schedule_mismatch(self._schedule_config, ckpt.schedule)
        if mismatch is not None:
            raise RuntimeError(mismatch)
        if ckpt.order != self._order:
            raise RuntimeError(
                f"Checkpoint was written with order={ckpt.order!r}, but this work "
                f"source reads with order={self._order!r}. Resume each run with "
                "the order it started with."
            )
        if strategy_cls.mixture_unit != self._strategy.mixture_unit:
            raise RuntimeError(
                f"Checkpoint allocation_mode={ckpt.allocation_mode!r} "
                f"({strategy_cls.mixture_unit} unit) but the current instance "
                f"was constructed for "
                f"mixture_unit={self._strategy.mixture_unit!r}. "
                f"These must match for deterministic continuation."
            )

        self._seed = ckpt.seed
        # Replay the routing the checkpoint was produced with; pre-fix states
        # have no field and the v3 -> v4 migration fills "modulo".
        self._lane_assignment = ckpt.lane_assignment
        self._perm_block = -1
        self._perm_order = []
        # StaticMixtureState.__post_init__ already validates shuffle_block_size_spec.
        self._shuffle_block_size_spec = cast(
            "int | Literal['auto', 'global'] | None", ckpt.shuffle_block_size_spec
        )

        # A different dataset set/order can't be reconciled — fail loudly.
        if not ckpt.dataset_ids:
            raise RuntimeError("Checkpoint missing or invalid dataset_ids mapping.")
        ckpt_dataset_ids = {
            str(name): int(dataset_id) for name, dataset_id in ckpt.dataset_ids.items()
        }
        current_dataset_ids = {
            ds.name: dataset_id for dataset_id, ds in enumerate(self._datasets)
        }
        if ckpt_dataset_ids != current_dataset_ids:
            raise RuntimeError(
                "Checkpoint dataset_ids do not match current dataset ordering. "
                f"checkpoint={ckpt_dataset_ids}, current={current_dataset_ids}"
            )

        # The exhaustion-policy block (exhausted_policy / reshuffle_on_repeat /
        # max_repeats / stop_after_passes) is taken from the checkpoint below,
        # just like seed / chunk_size / weights: a resumed run keeps the policy
        # it was frozen with, so a default that has since moved (e.g. the
        # stop_after_passes default) resumes cleanly and old checkpoints keep
        # old behavior. The constructor's policy args only seed fresh runs, so
        # an explicit arg that contradicts the checkpoint is rejected rather
        # than silently dropped.
        self._reject_policy_override(ckpt)
        if ckpt.leftover_policy not in ("error", "drop"):
            raise RuntimeError(
                f"invalid checkpoint leftover_policy {ckpt.leftover_policy!r}"
            )
        self._leftover_policy = ckpt.leftover_policy

        # Rebuild cursors deterministically and set positions
        self._cursors.clear()
        self._dataset_ids.clear()
        self._datasets_by_id.clear()
        self._knobs_by_name = {}

        # Only migrated pre-v2 legacy_fixed checkpoints legitimately lack
        # cursor_states; every current writer populates them.
        if not ckpt.cursor_states and ckpt.allocation_mode != "legacy_fixed":
            raise RuntimeError(
                f"{ckpt.allocation_mode}-mode checkpoints require cursor_states"
            )

        shared_seed = self._seed
        shared_shuffle_shards = ckpt.knobs["shuffle_shards"]
        shared_shuffle_within_shard = ckpt.knobs["shuffle_within_shard"]

        for dataset_id, ds in enumerate(self._datasets):
            self._dataset_ids[ds.name] = dataset_id
            self._datasets_by_id[dataset_id] = ds

            ds_knobs = _DatasetKnobs(
                seed=shared_seed,
                shuffle_shards=shared_shuffle_shards,
                shuffle_within_shard=shared_shuffle_within_shard,
                shuffle_block_size=ckpt.cursor_block_sizes[ds.name],
            )
            self._knobs_by_name[ds.name] = ds_knobs
            cur = _DatasetCursor(dataset_id, ds.ids(), ds.counts(), ds_knobs)
            reshuffle_for_ds = ckpt.reshuffle_on_repeat[ds.name]
            if ds.name in ckpt.cursor_states:
                cur.restore_checkpoint_state(
                    ckpt.cursor_states[ds.name],
                    reshuffle=reshuffle_for_ds,
                )
            else:
                # Pre-strategy v1 checkpoint had only cursor_positions/_epochs.
                cur.restore_checkpoint_state(
                    {
                        "epoch": int(ckpt.cursor_epochs.get(ds.name, 0)),
                        "position": int(ckpt.cursor_positions.get(ds.name, 0)),
                    },
                    reshuffle=reshuffle_for_ds,
                )
            self._cursors[ds.name] = cur

        self._global_chunk_index = int(ckpt.global_chunk_index)

        self._alloc_config = _AllocationConfig(
            component_order=tuple(ckpt.component_order),
            weights=dict(ckpt.weights),
            chunk_size=int(ckpt.chunk_size),
            exhausted_policy=ckpt.exhausted_policy,
            reshuffle_on_repeat=ckpt.reshuffle_on_repeat,
            max_repeats=ckpt.max_repeats,
            stop_after_passes=ckpt.stop_after_passes,
            _legacy_repeat_skip_tail=ckpt._legacy_repeat_skip_tail,
            _legacy_retirement_rounding=ckpt._legacy_retirement_rounding,
            supports_redistribution=self._alloc_config.supports_redistribution,
        )
        self._weights = dict(ckpt.weights)

        # Rebuild the strategy from its persisted tag (strategy_cls resolved by
        # the parity check above). from_checkpoint owns the per-mode field
        # parsing; sample strategies ignore the token-only context.
        self._strategy = strategy_cls.from_checkpoint(
            self._alloc_config,
            ckpt,
            datasets_by_name={ds.name: ds for ds in self._datasets},
            dataset_ids=dict(self._dataset_ids),
            estimation=self._token_estimation,
        )
        self._load_schedule_state(ckpt.schedule_state)
        # Re-run the liveness guard now the strategy is rebuilt.
        self._validate_mixture()

        self._recompute_total_samples()


class StaticMixtureWorkSource(_MixtureWorkSource):
    """Emit SampleId triples from one or more datasets according to a mixture.

    By default this source uses Bresenham-style fractional accumulators to
    distribute samples across datasets. Over many chunks the running average
    converges to the exact requested mixture weights with no
    ``1/chunk_size`` granularity limitation. Individual chunks may have
    sparse allocations (a dataset may contribute 0 samples in a given chunk).

    When loading a checkpoint that was created by the legacy fixed-quota
    allocator (pre-accumulator), the source automatically falls back to the
    original allocation strategy for deterministic continuation.

    This source orchestrates ordering only. It builds per-dataset cursors from
    the provided ``Dataset`` descriptors and applies shuffling at three levels:
    - shard order within a dataset (``shuffle_shards``)
    - sample order within each shard (``shuffle_within_shard``)
    - optional block-based cross-shard shuffle (``shuffle_block_size``)

    ``shuffle_block_size`` accepts:

    - ``None`` (default) — cross-shard block shuffle disabled
    - a positive ``int`` — explicit block size
    - ``"auto"`` — ``8 * max_shard`` across all datasets in the mix
    - ``"global"`` — that dataset's total sample count; the block buffer is
      O(total_samples)

    Resolved per-cursor values are clamped to the dataset's total.

    No IO is performed here; fetching is handled by FetchOp which constructs an
    internal shard store using the dataset descriptors exposed via
    ``datasets_by_id``.

    The emitted identifiers have the shape ``(dataset_id, shard_id, sample_idx)``
    where ``dataset_id`` is the position of the dataset in the constructor list.

    ``exhausted_policy``, ``reshuffle_on_repeat``, and ``max_repeats`` each
    accept either a scalar (broadcast to every dataset) or a per-dataset
    mapping, so different datasets in the mixture can use different policies
    (e.g. one repeats forever as padding while another drives termination when
    exhausted).

    ``exhausted_policy="redistribute"`` consumes a dataset once, then removes it
    from the mixture and renormalizes the remaining weights. Its last samples may
    form a short chunk that keeps the pre-exhaustion target even when its contents
    differ; later chunks use the updated target. The source stops when all datasets
    have run out, or earlier if another dataset's stop policy or repeat cap is reached.
    Sample mode clamps only exhausted quotas, leaving other allocations unchanged.
    Token mode ends the chunk when a draw reaches an exhausted component.
    ``len(source)`` is exact when all components redistribute, and an estimate when
    mixed with stop or capped-repeat policies.

    ``stop_after_passes`` is the minimum number of full passes per dataset: every
    dataset repeats and the run stops once all have been traversed that many
    times. The slowest dataset is seen exactly this many times and triggers the
    stop; faster datasets loop more in the meantime to hold the mixing ratio. It
    is the **default** (``stop_after_passes=1`` — see each dataset once, then
    stop) when no exhaustion config is passed; giving ``exhausted_policy`` or
    ``max_repeats`` opts into the explicit per-dataset API and turns it off. An
    explicit ``stop_after_passes`` requires every dataset to repeat, so it rejects
    (``ValueError``) a non-``"repeat"`` ``exhausted_policy`` or any ``max_repeats``.

    ``lane_assignment`` selects chunk->lane routing. ``"permute"`` (default)
    uses a seeded per-block permutation that breaks cadence-sharding resonance
    (see :meth:`_lane_for_chunk`); ``"modulo"`` is plain
    ``g % canonical_replicas`` and reproduces pre-fix routing.
    """

    def __init__(
        self,
        datasets: list[Dataset],
        mixture: MixtureSpec | Mapping[str, float],
        chunk_size: int = 16384,
        seed: int = 0,
        shuffle_shards: bool = True,
        shuffle_within_shard: bool = False,
        shuffle_block_size: ShuffleBlockSpec = None,
        exhausted_policy: str | Mapping[str, str] | None = None,
        reshuffle_on_repeat: bool | Mapping[str, bool] | _Sentinel = _Sentinel.UNSET,
        max_repeats: int | None | Mapping[str, int | None] = None,
        stop_after_passes: int | None | _Sentinel = _STOP_AFTER_PASSES_UNSET,
        lane_assignment: Literal["modulo", "permute"] = "permute",
        token_estimation: TokenEstimation | None = None,
    ) -> None:
        if isinstance(mixture, (MixtureSchedule, StepMixturePlan)):
            raise TypeError(
                "StaticMixtureWorkSource takes fixed weights; use "
                f"ScheduledMixtureWorkSource for a {type(mixture).__name__}"
            )
        spec = MixtureSpec(mixture) if isinstance(mixture, Mapping) else mixture
        spec.validate_for(tuple(ds.name for ds in datasets))
        super().__init__(
            datasets,
            spec.normalized,
            chunk_size=chunk_size,
            seed=seed,
            shuffle_shards=shuffle_shards,
            shuffle_within_shard=shuffle_within_shard,
            shuffle_block_size=shuffle_block_size,
            exhausted_policy=exhausted_policy,
            reshuffle_on_repeat=reshuffle_on_repeat,
            max_repeats=max_repeats,
            stop_after_passes=stop_after_passes,
            lane_assignment=lane_assignment,
            token_estimation=token_estimation,
        )


__all__ = ["ShuffleBlockSpec", "StaticMixtureWorkSource"]
