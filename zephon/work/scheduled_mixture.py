# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Mixture work source whose weights follow a curriculum schedule."""

from collections.abc import Mapping
from typing import Any, Literal

from zephon.io.dataset import Dataset
from zephon.work.base import WorkSource
from zephon.work.curriculum import MixtureSchedule
from zephon.work.mixture import MixtureSpec
from zephon.work.static_mixture import (
    _STOP_AFTER_PASSES_UNSET,
    ShuffleBlockSpec,
    _accumulator_quota_bound,
    _is_unbounded,
    _MixtureWorkSource,
    _ReweightableStrategy,
    _Sentinel,
    _validate_repeat_liveness,
)


class ScheduledMixtureWorkSource(_MixtureWorkSource):
    """Mix datasets with weights that change over training along a schedule.

    The weights come from a :class:`~zephon.work.MixtureSchedule`, evaluated once
    per chunk round. Global chunk ``g`` belongs to round ``g // canonical_replicas``,
    so every canonical lane draws its ``r``-th chunk from the same mixture however
    lanes are spread over workers and ranks. The allocator and dataset cursors
    carry across weight changes, and a dataset whose weight is 0 takes no draws
    until its weight rises again.

    Datasets, shuffling, exhaustion policies and lane assignment work as in
    :class:`~zephon.work.StaticMixtureWorkSource`, with two exceptions:
    ``exhausted_policy="redistribute"`` and token-denominated mixtures are not
    supported. ``len()`` and ``total_samples`` are undefined, because the
    length depends on the schedule.

    Checkpoints store the schedule's configuration; restoring one requires a
    work source built with the same schedule.
    """

    def __init__(
        self,
        datasets: list[Dataset],
        schedule: MixtureSchedule,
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
    ) -> None:
        # Exact type: a subclass could train on weights other than the ones the
        # repeat guard checked and the checkpoint stored.
        if type(schedule) is not MixtureSchedule:
            raise TypeError(
                f"schedule must be a MixtureSchedule, got {type(schedule).__name__}"
            )
        names = tuple(ds.name for ds in datasets)
        if set(schedule.component_names) != set(names):
            raise ValueError(
                "MixtureSchedule components must match work source dataset "
                f"names. work_source={names}, schedule={schedule.component_names}"
            )
        never_active = [
            name
            for name in schedule.component_names
            if schedule.max_weight(name) <= 0.0
        ]
        if never_active:
            raise ValueError(
                f"MixtureSchedule components {never_active} are never active"
            )
        # Set before the base constructor, which validates through the hooks.
        self._schedule = schedule
        self._last_scheduled_round = -1
        self._final_mixture_checked = False
        # Peak shares only seed the config; the first chunk installs round 0.
        super().__init__(
            datasets,
            MixtureSpec({name: schedule.max_weight(name) for name in names}),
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
        )

    def _has_schedule(self) -> bool:
        return True

    def _validate_mixture(self) -> None:
        cfg = self._alloc_config
        schedule = self._schedule
        if cfg.redistributing:
            # The repeat guard and the final-mixture stop check assume the
            # scheduled components stay in the mix for the whole run.
            raise ValueError(
                "ScheduledMixtureWorkSource does not support "
                "exhausted_policy='redistribute'"
            )

        def required(name: str) -> int:
            # A schedule whose mixture never changes allocates like fixed weights.
            return _accumulator_quota_bound(
                schedule.max_weight(name), cfg.chunk_size, varying=schedule._varies
            )

        _validate_repeat_liveness(
            cfg, self._cursors, required, schedule_peak=schedule.max_weight
        )

    def _apply_round_weights(self, chunk_round: int) -> None:
        if chunk_round == self._last_scheduled_round:
            return
        strategy = self._strategy
        # A fresh or restored scheduled source never uses the legacy allocator.
        assert isinstance(strategy, _ReweightableStrategy)
        strategy.set_weights(self._schedule.weights_at(chunk_round))
        if not self._final_mixture_checked and (
            chunk_round >= self._schedule._final_round()
        ):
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

    def _schedule_config(self) -> dict[str, Any]:
        return self._schedule.to_dict()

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
        """Lane clone that keeps the schedule and its last installed round."""
        clone = super().clone_for_lane(lane_id, canonical_replicas)
        assert isinstance(clone, ScheduledMixtureWorkSource)
        clone._schedule = self._schedule
        clone._last_scheduled_round = self._last_scheduled_round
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
