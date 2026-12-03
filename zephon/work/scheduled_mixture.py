# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Mixture work source whose weights follow a curriculum schedule."""

import logging
import math
import threading
from collections.abc import Mapping
from typing import Any, Literal, Protocol

from zephon.io.dataset import Dataset
from zephon.work.base import WorkChunk, WorkSource
from zephon.work.curriculum import MixtureSchedule, StepMixturePlan, _list_blended
from zephon.work.static_mixture import (
    _STOP_AFTER_PASSES_UNSET,
    ShuffleBlockSpec,
    TokenAwareStrategy,
    _accumulator_quota_bound,
    _is_unbounded,
    _MixtureWorkSource,
    _ReweightableStrategy,
    _Sentinel,
    _validate_repeat_liveness,
)
from zephon.work.token_estimation import TokenEstimation

_logger = logging.getLogger(__name__)

# Module-level, so sources stay picklable: binding is rare and cheap to serialize.
_BIND_LOCK = threading.Lock()


class _Rounds(Protocol):
    """Per-round mixture and chunk size: a schedule, or a compiled step plan."""

    def weights_at(self, chunk_round: int, /) -> dict[str, float]: ...

    def max_weight(self, name: str, /) -> float: ...

    @property
    def _varies(self) -> bool: ...

    def _final_round(self) -> int: ...

    def _chunk_size_at(self, chunk_round: int, /) -> int | None: ...

    def _peak_by_chunk_size(self, name: str, /) -> dict[int | None, float]: ...


class ScheduledMixtureWorkSource(_MixtureWorkSource):
    """Mix datasets with weights that change over training along a schedule.

    The weights come from a :class:`~zephon.work.MixtureSchedule`, evaluated once
    per chunk round. Global chunk ``g`` belongs to round ``g // canonical_replicas``,
    so every canonical lane draws its ``r``-th chunk from the same mixture however
    lanes are spread over workers and ranks. The allocator and dataset cursors
    carry across weight changes, and a dataset whose weight is 0 takes no draws
    until its weight rises again.

    A :class:`~zephon.work.StepMixturePlan` states the curriculum in optimizer
    steps instead. The engine compiles it into chunk rounds at start, once
    ``canonical_replicas`` is resolved, using
    ``Pipeline.options(global_batch_size=...)`` as records per step. A round
    that the plan splits at a breakpoint gives every lane a shorter chunk.
    Every pipeline using the source must keep records in order, end in
    ``batch()`` and set ``global_batch_size``.

    Datasets, shuffling, exhaustion policies, token-denominated mixtures
    (``token_estimation``) and lane assignment work as in
    :class:`~zephon.work.StaticMixtureWorkSource`. With ``chunk_tokens``,
    chunk rounds carry about the same estimated token count, so a
    chunk-round schedule's positions measure tokens. A step plan supports
    none of ``token_estimation``, ``chunk_tokens`` or
    ``exhausted_policy="redistribute"``: each changes how many records a
    chunk holds, which would move later optimizer steps.

    With ``"redistribute"``, a dataset that runs dry leaves the mix and its
    scheduled share goes to the datasets that still have records, so every
    record is read once. A redistributing dataset the schedule holds at
    weight 0 is never read while it is there; the source raises rather than
    stop with records left in it. ``len()`` and ``total_samples`` are
    undefined, because the length depends on the schedule.

    Checkpoints store the schedule's configuration (for a step plan, also the
    layout it was compiled for); restoring one requires a work source built
    with the same schedule.
    """

    def __init__(
        self,
        datasets: list[Dataset],
        schedule: MixtureSchedule | StepMixturePlan,
        chunk_size: int | None = None,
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
        chunk_tokens: int | None = None,
    ) -> None:
        names = tuple(ds.name for ds in datasets)
        # Exact types: a subclass could train on weights other than the ones the
        # repeat guard checked and the checkpoint stored.
        if type(schedule) is StepMixturePlan:
            if token_estimation is not None or chunk_tokens is not None:
                raise ValueError(
                    "A StepMixturePlan does not support token_estimation or chunk_tokens: "
                    "token allocation changes how many records a step holds. Use a "
                    "chunk-round MixtureSchedule."
                )
            schedule.validate_for(names)
            peaks = schedule.peak_proportions
            # Step 0's mixture until the first chunk installs compiled round 0;
            # the compiled plan is checked for liveness when it is compiled.
            initial = dict(
                zip(schedule.component_names, schedule._curriculum.mixture_at(0))
            )
        elif type(schedule) is MixtureSchedule:
            if set(schedule.component_names) != set(names):
                raise ValueError(
                    "MixtureSchedule components must match work source dataset "
                    f"names. work_source={names}, "
                    f"schedule={schedule.component_names}"
                )
            peaks = {name: schedule.max_weight(name) for name in names}
            initial = schedule.weights_at(0)
        else:
            raise TypeError(
                "schedule must be a MixtureSchedule or StepMixturePlan, got "
                f"{type(schedule).__name__}"
            )
        never_active = [name for name in names if peaks[name] <= 0.0]
        if never_active:
            raise ValueError(
                f"{type(schedule).__name__} components {never_active} are never active"
            )
        self._curriculum = schedule
        # Set before the base constructor, which validates through the hooks.
        # A step plan has no rounds until the engine compiles it.
        self._rounds: _Rounds | None = (
            schedule if isinstance(schedule, MixtureSchedule) else None
        )
        self._compiled_for: dict[str, int] | None = None
        self._last_scheduled_round = -1
        self._final_mixture_checked = False
        super().__init__(
            datasets,
            initial,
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
            chunk_tokens=chunk_tokens,
        )

    @property
    def _has_schedule(self) -> bool:
        return True

    def _validate_mixture(self) -> None:
        cfg = self._alloc_config
        rounds = self._rounds
        curriculum = self._curriculum
        if cfg.redistributing and isinstance(curriculum, StepMixturePlan):
            raise ValueError(
                "A StepMixturePlan does not support exhausted_policy='redistribute': "
                "a dataset that runs dry ends its chunk early, which would move "
                "every later optimizer step. Use a chunk-round MixtureSchedule."
            )
        if rounds is None:
            # A step plan is checked once the engine compiles it.
            return
        strategy = self._strategy
        tokens = isinstance(strategy, TokenAwareStrategy)
        if tokens:
            if not strategy.is_primed:
                # prime() validates again once the token costs are known.
                return
            costs = strategy._ensure_cost_table()
            if cfg.chunk_tokens is not None:
                peak = self._peak_shares(None)
            else:
                peak = self._peak_shares(
                    {name: 1.0 / costs.mean_cost(name) for name in cfg.component_order}
                )
        elif cfg.redistributing:
            # A repeat dataset also takes the share of datasets that ran dry.
            peak = self._peak_shares(None)
        else:
            peak = {name: rounds.max_weight(name) for name in cfg.component_order}
        # Rounds that never change allocate like fixed weights.
        varying = rounds._varies or bool(cfg.redistributing)

        def required(name: str) -> int:
            if tokens:
                safety = TokenAwareStrategy._TOKEN_LIVENESS_SAFETY
                if cfg.chunk_tokens is not None:
                    return math.ceil(
                        (peak[name] * cfg.chunk_tokens / costs.mean_cost(name)) * safety
                    )
                bound = peak[name] * cfg.chunk_size
                return min(cfg.chunk_size, math.ceil(bound * safety))
            if cfg.redistributing:
                return _accumulator_quota_bound(
                    peak[name], cfg.chunk_size, varying=varying
                )
            # Bound each chunk size by the weight the dataset reaches in rounds
            # of that size: a dataset active only in a short round need not
            # fill a full chunk.
            return max(
                _accumulator_quota_bound(
                    weight, cfg.chunk_size if size is None else size, varying=varying
                )
                for size, weight in rounds._peak_by_chunk_size(name).items()
            )

        _validate_repeat_liveness(
            cfg, self._cursors, required, schedule_peak=peak.__getitem__
        )

    def _peak_shares(self, scale: Mapping[str, float] | None) -> dict[str, float]:
        """Each dataset's largest share once redistributing datasets ran dry.

        ``scale`` converts weights to draw rates (records per token in token
        mode). A survivor share is a ratio of affine weights between
        breakpoints, so it peaks at one of the schedule's extreme positions.
        """
        curriculum = self._curriculum
        assert isinstance(curriculum, MixtureSchedule)
        cfg = self._alloc_config
        survivors = [n for n in cfg.component_order if n not in cfg.redistributing]
        peak = dict.fromkeys(cfg.component_order, 0.0)
        for position in curriculum._curriculum.extreme_positions():
            weights = curriculum.weights_at(position)
            rates = {
                name: weights[name] * (1.0 if scale is None else scale[name])
                for name in survivors
            }
            total = sum(rates.values())
            if total <= 0.0:
                continue
            for name, rate in rates.items():
                peak[name] = max(peak[name], rate / total)
        return peak

    def next_chunk(self) -> WorkChunk | None:
        chunk = super().next_chunk()
        if chunk is None:
            self._check_no_stranded_records()
        return chunk

    def _check_no_stranded_records(self) -> None:
        """Raise if the source ran out while the schedule hid redistributing data."""
        cfg = self._alloc_config
        if self._strategy._active_weights(self._cursors):
            # A stop policy or pass limit ended the source, not the schedule.
            return
        weights = self._strategy.weights
        stranded = [
            name
            for name in cfg.redistributing
            if weights[name] <= 0.0 and self._cursors[name].remaining > 0
        ]
        if stranded:
            raise ValueError(
                f"At chunk round {self._chunk_round(self._global_chunk_index)}, every "
                f"dataset with a positive weight has run dry, but the schedule "
                f"holds {sorted(stranded)} at weight 0 with records left. Give them "
                "a positive weight here so redistribution can read them."
            )

    def _validate_execution(
        self,
        *,
        output_batch_size: int | None,
        preserves_cursor_order: bool,
        global_batch_size: int | None,
        records_changed_by: tuple[str, ...] = (),
        records_undeclared_by: tuple[str, ...] = (),
    ) -> None:
        if not isinstance(self._curriculum, StepMixturePlan):
            return
        if global_batch_size is None:
            raise ValueError(
                "A StepMixturePlan needs the trainer's global batch size: set "
                "Pipeline.options(global_batch_size=...)"
            )
        if not preserves_cursor_order:
            raise ValueError(
                "StepMixturePlan requires a cursor-order-preserving pipeline; "
                "remove shuffle, ensure_mixture, pack_sequences, or other "
                "reordering operators"
            )
        # Steps are mapped to source records by count, so one dropped or
        # added record shifts every later transition.
        if records_changed_by:
            raise ValueError(
                "StepMixturePlan requires one source record per training example, "
                "but these operators can drop, duplicate, split, or merge records: "
                f"{list(records_changed_by)}. Filter the dataset before loading, "
                "pass drop_none=False to map_transform, or use a chunk-round "
                "MixtureSchedule."
            )
        if records_undeclared_by:
            raise ValueError(
                "StepMixturePlan requires one source record per training example, "
                "but these operators do not declare whether they keep every "
                f"record: {list(records_undeclared_by)}. Declare "
                "preserves_records=True (OpTraits, add_op, or map_batch) on "
                "operators that do."
            )
        if output_batch_size is None:
            raise ValueError("StepMixturePlan requires a pipeline that ends in batch()")

    def _bind_execution_layout(
        self, *, canonical_replicas: int, global_batch_size: int | None
    ) -> None:
        plan = self._curriculum
        if not isinstance(plan, StepMixturePlan):
            return
        # _validate_execution rejects a step plan without a global batch size.
        assert global_batch_size is not None
        layout = {
            "samples_per_step": global_batch_size,
            "chunk_size": self._alloc_config.chunk_size,
            "canonical_replicas": canonical_replicas,
        }
        # Engines may bind one source concurrently: the first binding compiles,
        # validates and then publishes rounds and layout together; any other
        # layout is rejected.
        with _BIND_LOCK:
            if self._compiled_for is not None:
                if self._compiled_for != layout:
                    raise RuntimeError(
                        "StepMixturePlan was already compiled for "
                        f"{self._compiled_for}; cannot reuse this work source "
                        f"with {layout}"
                    )
                return
            self._rounds = plan._compile(**layout)
            try:
                self._validate_mixture()
            except BaseException:
                self._rounds = None
                raise
            self._last_scheduled_round = -1
            self._final_mixture_checked = False
            self._compiled_for = layout
        if plan.on_misaligned_breakpoint == "warn":
            blended = plan._blended_boundaries(**layout)
            if blended:
                _logger.warning(
                    "StepMixturePlan breakpoints fall inside a chunk round and are "
                    "averaged over it (StepMixturePlan.describe() lists every "
                    "breakpoint):%s",
                    _list_blended(blended, rejected=False),
                )

    def _apply_round_weights(self, chunk_round: int) -> None:
        if chunk_round == self._last_scheduled_round:
            return
        rounds = self._rounds
        assert rounds is not None, "lanes are cloned after compiling"
        strategy = self._strategy
        # A fresh or restored scheduled source never uses the legacy allocator.
        assert isinstance(strategy, _ReweightableStrategy)
        strategy.set_weights(rounds.weights_at(chunk_round))
        chunk_size = rounds._chunk_size_at(chunk_round)
        strategy.set_chunk_size(
            self._alloc_config.chunk_size if chunk_size is None else chunk_size
        )
        if not self._final_mixture_checked and chunk_round >= rounds._final_round():
            # Datasets at weight 0 never draw again, so one passing check holds
            # for the rest of the run; a failing one repeats on every retry.
            self._check_final_mixture_can_stop(chunk_round)
            self._final_mixture_checked = True
        self._last_scheduled_round = chunk_round

    def _check_final_mixture_can_stop(self, chunk_round: int) -> None:
        """Raise if the final mixture leaves this source unable to stop.

        A dataset at weight 0 never draws again, so it never finishes a pass or
        runs dry. Whether it finished before its weight dropped depends on the
        draws, so this runs once the weights stop changing, not at construction.
        """
        cfg = self._alloc_config
        weights = self._strategy.weights
        idle = {name for name in cfg.component_order if weights[name] <= 0.0}
        stranded = [
            name
            for name in cfg.component_order
            if name in idle
            and name in cfg.redistributing
            and self._cursors[name].remaining > 0
        ]
        if stranded:
            raise ValueError(
                f"From chunk round {chunk_round} on, the schedule holds {stranded} "
                "at weight 0 with records left, so redistribution would never "
                "read them. Keep a positive final weight until they run dry."
            )
        if cfg.stop_after_passes is not None:
            unfinished = [
                name
                for name in cfg.component_order
                if name in idle
                and self._cursors[name]._epoch
                + (1 if self._cursors[name].remaining == 0 else 0)
                < cfg.stop_after_passes
            ]
            if unfinished:
                raise ValueError(
                    f"From chunk round {chunk_round} on, the schedule holds "
                    f"{unfinished} at weight 0 before they complete "
                    f"stop_after_passes={cfg.stop_after_passes} pass(es), so this "
                    "work source would never stop. Keep a positive final weight, "
                    "or use exhausted_policy='repeat' and end training by step count."
                )
            return
        stops_on = [
            name
            for name in cfg.component_order
            if cfg.exhausted_policy[name] == "stop" or cfg.max_repeats[name] is not None
        ]
        if stops_on and idle.issuperset(stops_on):
            raise ValueError(
                f"From chunk round {chunk_round} on, the schedule holds every "
                f"dataset that can stop this work source ({stops_on}) at weight 0, "
                "so it would never stop. Keep a positive final weight, or end "
                "training by step count."
            )

    def _chunk_target_mixture(self) -> dict[str, float]:
        # The round's scheduled mixture, so a chunk's rounding does not move
        # the target that downstream EnsureMixture enforces.
        return dict(self._strategy._active_weights(self._cursors))

    @property
    def _schedule_config(self) -> dict[str, Any]:
        curriculum = self._curriculum
        if isinstance(curriculum, MixtureSchedule):
            return curriculum.to_dict()
        if self._compiled_for is None:
            return {"plan": curriculum.to_dict()}
        return curriculum._checkpoint_config(**self._compiled_for)

    def _recompute_total_samples(self) -> None:
        self._total_samples = (
            float("inf") if _is_unbounded(self._alloc_config) else None
        )

    @property
    def total_samples(self) -> int | float:
        """``float("inf")`` when unbounded; otherwise undefined for a schedule."""
        if self._total_samples is None:
            raise RuntimeError(
                "total_samples is unavailable for a scheduled work source: its "
                "length depends on the schedule"
            )
        return self._total_samples

    def __len__(self) -> int:
        raise TypeError(
            "len() is not defined for a scheduled work source: its length "
            "depends on the schedule"
        )

    def clone_for_lane(self, lane_id: int, canonical_replicas: int) -> WorkSource:
        """Lane clone that shares the schedule and installs its round on first use."""
        if self._rounds is None:
            raise RuntimeError(
                "StepMixturePlan must be prepared by the engine before cloning lanes"
            )
        clone = super().clone_for_lane(lane_id, canonical_replicas)
        assert isinstance(clone, ScheduledMixtureWorkSource)
        clone._curriculum = self._curriculum
        clone._rounds = self._rounds
        clone._compiled_for = self._compiled_for
        # The clone's strategy starts at the full chunk size.
        clone._last_scheduled_round = -1
        clone._final_mixture_checked = self._final_mixture_checked
        return clone

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a checkpoint written with the same schedule."""
        super().load_state_dict(state)
        # Re-evaluate the schedule, and the final-mixture check, for the
        # restored round.
        self._last_scheduled_round = -1
        self._final_mixture_checked = False


__all__ = ["ScheduledMixtureWorkSource"]
