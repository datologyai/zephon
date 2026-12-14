# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Mixture work source whose weights follow a curriculum schedule."""

import logging
import math
from bisect import bisect_right
from collections.abc import Mapping
from typing import Any, Literal, NamedTuple, Protocol

from zephon.io.dataset import Dataset
from zephon.types import SampleId
from zephon.work.base import WorkChunk, WorkSource
from zephon.work.curriculum import MixtureSchedule, StepMixturePlan, _list_blended
from zephon.work.static_mixture import (
    _STOP_AFTER_PASSES_UNSET,
    ShuffleBlockSpec,
    TokenAwareStrategy,
    _is_unbounded,
    _MixtureWorkSource,
    _PeakShares,
    _ReweightableStrategy,
    _Sentinel,
)
from zephon.work.token_estimation import TokenEstimation

_logger = logging.getLogger(__name__)


class _TokenRound(NamedTuple):
    chunk_round: int
    position: int
    chunk_size: int
    split_boundary: int | None


class _Plan(NamedTuple):
    """What the schedule reads from each dataset, from the start to the end."""

    records: dict[str, int]
    # Estimated tokens of those records; None without token_estimation.
    tokens: dict[str, float] | None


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
    Every pipeline using a step plan must keep ``deterministic=True``, preserve
    record order, end in ``batch()`` and set ``global_batch_size``.

    Datasets, shuffling, exhaustion policies, token-denominated mixtures
    (``token_estimation``) and lane assignment work as in
    :class:`~zephon.work.StaticMixtureWorkSource`. A full chunk always holds
    ``chunk_size`` records; with ``token_estimation`` the weights are token
    shares. A ``MixtureSchedule(unit="token")`` places its breakpoints in
    estimated source tokens: every lane tracks the estimated tokens of all
    records drawn so far, each round takes the mixture at that count, and the
    round expected to cross the next breakpoint gives every lane a shorter
    chunk, sized from the current mixture's mean record cost. If redistribution
    cuts that chunk short on any lane, the next round replans from the tokens
    drawn so far. A step plan
    supports neither ``token_estimation`` nor
    ``exhausted_policy="redistribute"``.

    With ``"redistribute"``, a dataset that runs dry leaves the mix and its
    scheduled share goes to the datasets that still have records, so every
    record is read once. A redistributing dataset the schedule holds at
    weight 0 is never read while it is there. ``leftover_policy`` decides what
    happens if the schedule finishes while such a dataset still holds records:
    ``"error"`` (default) raises rather than stop with records unread,
    ``"drop"`` logs how many records each dataset leaves unread and stops.
    Running dry before the final mixture raises under either policy, except
    that a token-positioned phase hands over to the next phase. Checkpoints
    store the policy.

    When every dataset redistributes, each process runs the schedule's
    allocator over the whole run before its first chunk, without reading data
    (see :meth:`planned_reads`): about a second per ten million records, seven
    with ``token_estimation``. A schedule that would fail then fails before
    training starts.

    ``order="shuffled"`` builds the control for a curriculum experiment: it
    reads exactly the records the schedule reads, but mixed evenly over the
    whole run, in proportion to what the schedule reads from each dataset.
    Build it with the same arguments as the curriculum, changing only
    ``order``. Where the schedule's rounds fall depends on
    ``canonical_replicas``, so the control requires it to be set explicitly,
    to the same value as the curriculum's. It needs
    ``exhausted_policy="redistribute"`` for every dataset, so each record is
    read at most once. Its checkpoints store what it reads. The schedule
    determines the length, so ``len()`` is undefined. ``total_samples`` returns infinity for an
    unbounded source and is otherwise unavailable.

    Checkpoints store the schedule's configuration (for a step plan, also the
    layout it was compiled for); restoring one requires a work source built
    with the same schedule.
    """

    def __init__(
        self,
        datasets: list[Dataset],
        schedule: MixtureSchedule | StepMixturePlan,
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
        leftover_policy: Literal["error", "drop"] | None = None,
        order: Literal["schedule", "shuffled"] = "schedule",
    ) -> None:
        if order not in ("schedule", "shuffled"):
            raise ValueError(f"order must be 'schedule' or 'shuffled', got {order!r}")
        self._order = order
        # What a shuffled lane reads; checkpoints always carry it.
        self._plan: _Plan | None = None
        # Set on a fresh lane that plans at its first chunk; the source it was
        # cloned from plans once for all of its lanes.
        self._template: ScheduledMixtureWorkSource | None = None
        # Plans per canonical_replicas, on the source lanes are cloned from.
        self._planned: dict[int, _Plan] = {}
        # Per-chunk estimated tokens of each dataset, kept while planning.
        self._plan_tokens: dict[str, list[float]] | None = None
        if leftover_policy not in (None, "error", "drop"):
            raise ValueError(
                f"leftover_policy must be 'error' or 'drop', got {leftover_policy!r}"
            )
        self._leftover_policy = leftover_policy or "error"
        names = tuple(ds.name for ds in datasets)
        # Exact types: a subclass could train on weights other than the ones the
        # repeat guard checked and the checkpoint stored.
        if type(schedule) is StepMixturePlan:
            if token_estimation is not None:
                raise ValueError(
                    "Token-aware allocation (token_estimation) is currently "
                    "unsupported for a StepMixturePlan. Use a MixtureSchedule."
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
            if schedule.unit == "token" and token_estimation is None:
                raise ValueError(
                    'MixtureSchedule(unit="token") needs token_estimation to '
                    "estimate the tokens it is positioned in"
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
        self._token_positions = (
            isinstance(schedule, MixtureSchedule) and schedule.unit == "token"
        )
        # Estimated tokens of every record drawn, over all lanes.
        self._tokens_drawn = 0.0
        self._token_round: _TokenRound | None = None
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
            supports_redistribution=isinstance(schedule, MixtureSchedule),
        )
        if self._leftover_policy != "error" and not self._alloc_config.redistributing:
            raise ValueError(
                "leftover_policy only applies to datasets with "
                "exhausted_policy='redistribute'"
            )
        if leftover_policy is not None:
            # A resume restores the checkpoint's policy and rejects an explicit
            # constructor value that contradicts it.
            self._explicit_policy_fields |= {"leftover_policy"}
        if order == "shuffled":
            cfg = self._alloc_config
            others = [n for n in cfg.component_order if n not in cfg.redistributing]
            if others:
                raise ValueError(
                    "order='shuffled' reads each record at most once, so every "
                    "dataset needs exhausted_policy='redistribute'; "
                    f"{others} use another policy"
                )

    @property
    def _has_schedule(self) -> bool:
        return True

    def _validate_mixture(self) -> None:
        cfg = self._alloc_config
        rounds = self._rounds
        if cfg.redistributing and not cfg.supports_redistribution:
            raise ValueError(
                "A StepMixturePlan does not support exhausted_policy='redistribute': "
                "a dataset that runs dry ends its chunk early, which would move "
                "every later optimizer step. Use a chunk-round MixtureSchedule."
            )
        if rounds is None:
            # A step plan is checked once the engine compiles it.
            return
        if "repeat" not in cfg.exhausted_policy.values():
            return
        strategy = self._strategy
        peaks: _PeakShares
        if isinstance(strategy, TokenAwareStrategy):
            if self._token_positions or not strategy.is_primed:
                # Token-positioned rounds validate the actual split size at draw time.
                # Other token mixtures validate once prime() supplies costs.
                return
            costs = strategy._ensure_cost_table()
            # A token share draws records in proportion to share / cost.
            peaks = self._full_chunk_peaks(
                {name: 1.0 / costs.mean_cost(name) for name in cfg.component_order}
            )
        elif cfg.redistributing:
            # A repeat dataset also takes the share of datasets that ran dry.
            peaks = self._full_chunk_peaks(None)
        else:
            # A dataset active only in a short round need not fill a full chunk.
            peaks = {
                name: {
                    cfg.chunk_size if size is None else size: weight
                    for size, weight in rounds._peak_by_chunk_size(name).items()
                }
                for name in cfg.component_order
            }
        # Rounds that never change allocate like fixed weights.
        strategy.validate_liveness(self._cursors, peaks, varying=rounds._varies)

    def _full_chunk_peaks(self, scale: Mapping[str, float] | None) -> _PeakShares:
        size = self._alloc_config.chunk_size
        return {name: {size: share} for name, share in self._peak_shares(scale).items()}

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

    def _produce_chunk(self) -> dict[str, list[SampleId]] | None:
        components = self._produce_scheduled_chunk()
        if components and self._plan_tokens is not None:
            strategy = self._strategy
            assert isinstance(strategy, TokenAwareStrategy)
            cost = strategy._ensure_cost_table().cost
            for name, ids in components.items():
                self._plan_tokens[name].append(math.fsum(cost(name, i) for i in ids))
        return components

    def _produce_scheduled_chunk(self) -> dict[str, list[SampleId]] | None:
        if not self._token_positions or self._order == "shuffled":
            return self._strategy.produce(self._cursors)
        strategy = self._strategy
        assert isinstance(strategy, TokenAwareStrategy)
        components, token_cost = strategy.produce_with_token_cost(self._cursors)
        if components:
            self._tokens_drawn += token_cost
            decision = self._token_round
            assert decision is not None
            if decision.split_boundary is not None:
                size = sum(map(len, components.values()))
                if size < decision.chunk_size:
                    # One short lane invalidates the prediction for the whole round.
                    self._token_round = decision._replace(split_boundary=None)
        return components

    def _token_round_at(self, chunk_round: int) -> tuple[int, int]:
        """Schedule position and per-lane chunk size of a token-positioned round.

        Decided once, from the tokens drawn before the round, and checkpointed:
        a restore inside the round must not redo it from later cursors. A
        completed split round ends at its breakpoint even if its records cost
        more or less than estimated, so no second short round chases the estimate.
        """
        decided = self._token_round
        if decided is not None and decided.chunk_round == chunk_round:
            return decided.position, decided.chunk_size
        schedule = self._curriculum
        assert isinstance(schedule, MixtureSchedule)
        assert self._canon is not None
        clock = self._tokens_drawn
        position = math.floor(clock)
        if decided is not None:
            position = max(position, decided.split_boundary or decided.position)
        chunk_size = self._alloc_config.chunk_size
        split_boundary = None
        breakpoints = schedule._curriculum.token_boundaries
        position = self._skip_dry_phases(position)
        for i in range(bisect_right(breakpoints, position), len(breakpoints)):
            boundary = breakpoints[i]
            per_record = self._tokens_per_record(schedule.weights_at(position))
            if per_record is None:
                break
            # Records each lane would draw before the boundary. The clock keeps
            # counting what was actually drawn, so an estimate that misses
            # does not carry into later boundaries.
            records = (boundary - clock) / (self._canon * per_record)
            if records > chunk_size:
                break
            if records >= 0.5:
                chunk_size = math.floor(records + 0.5)
                split_boundary = boundary
                break
            # Less than half a record per lane away: the boundary has arrived.
            position = boundary
        self._token_round = _TokenRound(
            chunk_round, position, chunk_size, split_boundary
        )
        return position, chunk_size

    def _skip_dry_phases(self, position: int) -> int:
        """First breakpoint from ``position`` on whose mixture still has records.

        A phase whose datasets all ran dry before its boundary leaves its share
        nowhere to go, so the next phase starts early. The clock keeps the
        tokens actually drawn, so later phases still end at their own
        boundaries.
        """
        schedule = self._curriculum
        assert isinstance(schedule, MixtureSchedule)
        breakpoints = schedule._curriculum.token_boundaries
        while self._tokens_per_record(schedule.weights_at(position)) is None:
            later = bisect_right(breakpoints, position)
            if later == len(breakpoints):
                break
            position = breakpoints[later]
        return position

    def _restart_dry_round(self) -> bool:
        # The phase's datasets ran dry inside a round. Every lane walks the same
        # global stream and reaches this point at the same chunk, so the rest
        # of the round moving to the next phase stays deterministic; the
        # checkpointed round records the move.
        decided = self._token_round
        if not self._token_positions or self._order == "shuffled" or decided is None:
            return False
        position = self._skip_dry_phases(decided.position)
        if position == decided.position:
            return False
        self._token_round = _TokenRound(
            decided.chunk_round, position, self._alloc_config.chunk_size, None
        )
        self._last_scheduled_round = -1
        return True

    def _tokens_per_record(self, weights: Mapping[str, float]) -> float | None:
        """Mean estimated record cost under ``weights``, over datasets that draw."""
        strategy = self._strategy
        assert isinstance(strategy, TokenAwareStrategy)
        costs = strategy._ensure_cost_table()
        redistributing = self._alloc_config.redistributing
        drawing = {
            name: weight
            for name, weight in weights.items()
            if weight > 0.0
            and (name not in redistributing or self._cursors[name].remaining > 0)
        }
        if not drawing:
            return None
        # Token shares draw records in proportion to share / cost.
        records = math.fsum(
            weight / costs.mean_cost(name) for name, weight in drawing.items()
        )
        return math.fsum(drawing.values()) / records

    def next_chunk(self) -> WorkChunk | None:
        chunk = super().next_chunk()
        if chunk is None and self._order == "schedule":
            self._check_no_stranded_records()
        return chunk

    def _check_no_stranded_records(self) -> None:
        """Handle redistributing data the schedule held at weight 0 when the source ran out.

        Raises under ``leftover_policy="error"``. ``"drop"`` only covers the
        final mixture: running out earlier would skip the rest of the schedule.
        """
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
        if not stranded:
            return
        if self._leftover_policy == "drop" and self._final_mixture_checked:
            self._log_dropped(stranded)
            return
        remedy = (
            "leftover_policy='drop' only drops records left once the schedule "
            "reached its final mixture"
            if self._leftover_policy == "drop"
            else "or pass leftover_policy='drop' to stop without them"
        )
        raise ValueError(
            f"At chunk round {self._chunk_round(self._global_chunk_index)}, every "
            f"dataset with a positive weight has run dry, but the schedule "
            f"holds {sorted(stranded)} at weight 0 with records left. Give them "
            f"a positive weight here so redistribution can read them; {remedy}."
        )

    def _log_dropped(self, names: list[str]) -> None:
        # Every lane walks the whole global stream, so the counts are global
        # and one lane reports them.
        if self._lane is not None and self._lane % (self._canon or 1) != 0:
            return
        unread = ", ".join(
            f"{name}: {self._cursors[name].remaining}" for name in sorted(names)
        )
        _logger.warning("leftover_policy='drop' leaves records unread (%s).", unread)

    def _validate_execution(
        self,
        *,
        deterministic: bool,
        output_batch_size: int | None,
        preserves_cursor_order: bool,
        global_batch_size: int | None,
        records_changed_by: tuple[str, ...],
        records_undeclared_by: tuple[str, ...],
    ) -> None:
        if not isinstance(self._curriculum, StepMixturePlan):
            return
        if not deterministic:
            raise ValueError(
                "StepMixturePlan requires deterministic=True so later phases "
                "cannot overtake earlier ones during parallel execution."
            )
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
                "preserves_records=True in OpTraits or add_op for operators that "
                "keep every record. For map_batch, set preserves_records=True "
                "and drop_none=False."
            )
        if output_batch_size is None:
            raise ValueError("StepMixturePlan requires a pipeline that ends in batch()")

    def _bind_execution_layout(
        self,
        *,
        canonical_replicas: int,
        canonical_replicas_set: bool,
        global_batch_size: int | None,
    ) -> None:
        if self._order == "shuffled" and not canonical_replicas_set:
            raise ValueError(
                "order='shuffled' reads what the schedule reads with this run's "
                "canonical_replicas, which defaults to the data-parallel degree. "
                "Set Pipeline.options(canonical_replicas=...) explicitly, to the "
                "same value in the curriculum and the control"
            )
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
        self._ensure_cursors()
        # Engines may bind one source concurrently: the first binding compiles,
        # validates and then publishes rounds and layout together; any other
        # layout is rejected.
        with self._init_lock:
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
        if self._template is not None:
            self._take_plan()
        if self._order == "shuffled":
            # The weights never change; -1 marks a fresh or restored lane.
            if self._last_scheduled_round == -1:
                self._apply_shuffled_weights()
            self._last_scheduled_round = chunk_round
            return
        rounds = self._rounds
        assert rounds is not None, "lanes are cloned after compiling"
        strategy = self._strategy
        # A fresh or restored scheduled source never uses the legacy allocator.
        assert isinstance(strategy, _ReweightableStrategy)
        chunk_size: int | None
        if self._token_positions:
            position, chunk_size = self._token_round_at(chunk_round)
        else:
            position, chunk_size = chunk_round, rounds._chunk_size_at(chunk_round)
        strategy.set_weights(rounds.weights_at(position))
        strategy.set_chunk_size(
            self._alloc_config.chunk_size if chunk_size is None else chunk_size
        )
        if not self._final_mixture_checked and position >= rounds._final_round():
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
        # Under "drop" the source still stops once the datasets that draw run
        # dry; the end-of-source check logs what was left.
        if stranded and self._leftover_policy == "error":
            raise ValueError(
                f"From chunk round {chunk_round} on, the schedule holds {stranded} "
                "at weight 0 with records left, so redistribution would never "
                "read them. Keep a positive final weight until they run dry, or "
                "pass leftover_policy='drop' to stop without them."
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
        drawing = [name for name in cfg.component_order if name not in idle]
        # Redistributing datasets run dry and leave, so only a stop policy or
        # repeat cap among the datasets still drawing can end the source.
        if _is_unbounded(cfg, drawing) and not _is_unbounded(cfg):
            stops_on = [
                name
                for name in cfg.component_order
                if cfg.exhausted_policy[name] == "stop"
                or cfg.max_repeats[name] is not None
            ]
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
        # A stop, cap, or pass limit can end the run before its final phase.
        self._total_samples = math.inf if _is_unbounded(self._alloc_config) else None

    def _repeat_covers_remaining_schedule(self) -> bool:
        """Can a surviving repeat draw at every remaining position?"""
        cfg = self._alloc_config
        if not cfg.redistributing:
            return True
        curriculum = self._curriculum._curriculum
        position = 0
        if self._global_chunk_index:
            last = self._chunk_round(self._global_chunk_index - 1)
            if not self._token_positions:
                position = last
            elif (
                self._token_round is not None and self._token_round.chunk_round == last
            ):
                position = self._token_round.position

        repeat_indices = [
            i
            for i, name in enumerate(curriculum.names)
            if name not in cfg.redistributing
        ]

        def has_repeat(weights: tuple[float, ...]) -> bool:
            return any(weights[i] > 0.0 for i in repeat_indices)

        # Nonnegative affine weights with a positive sum at both ends also
        # have a positive sum between them. Skip phases already completed.
        return has_repeat(curriculum.mixture_at(position)) and all(
            has_repeat(weights)
            for at, weights in curriculum.endpoints.items()
            if at > position
        )

    @property
    def _schedule_state(self) -> dict[str, Any] | None:
        if self._order == "shuffled":
            if self._template is not None:
                # Checkpointed before the first chunk: the source this lane was
                # cloned from is primed and configured for this run, while a
                # restore's may be neither.
                self._take_plan()
            plan = self._plan
            if plan is None:
                # The source lanes are cloned from has no lane count to plan
                # for. The engine restores lanes, and a restore rejects this.
                return {"reads": None, "tokens": None}
            return {
                "reads": dict(plan.records),
                "tokens": None if plan.tokens is None else dict(plan.tokens),
            }
        if not self._token_positions:
            return None
        return {
            "tokens_drawn": self._tokens_drawn,
            "round": None if self._token_round is None else self._token_round._asdict(),
        }

    def _load_schedule_state(self, state: dict[str, Any] | None) -> None:
        if self._order == "shuffled":
            self._load_plan(state)
            return
        if not self._token_positions:
            if state is not None:
                raise RuntimeError(
                    "checkpoint has token-schedule state, but no token schedule"
                )
            return
        if state is None:
            raise RuntimeError(
                "checkpoint of a token-positioned schedule has no token count"
            )
        if not isinstance(state, dict) or "round" not in state:
            raise RuntimeError("invalid checkpoint token round state")
        index = self._global_chunk_index
        tokens = state.get("tokens_drawn")
        if (
            isinstance(tokens, bool)
            or not isinstance(tokens, (int, float))
            or not math.isfinite(tokens)
            or not 0 <= index <= tokens
            or (index == 0 and tokens != 0)
        ):
            raise RuntimeError(f"invalid checkpoint tokens_drawn {tokens!r}")

        decided = state["round"]
        if decided is None:
            if index != 0:
                raise RuntimeError(
                    "invalid checkpoint token round: missing after first chunk"
                )
            token_round = None
        else:
            if not isinstance(decided, dict) or decided.keys() != set(
                _TokenRound._fields
            ):
                raise RuntimeError(f"invalid checkpoint token round {decided!r}")
            token_round = _TokenRound(**decided)
            chunk_round, position, size, boundary = token_round
            if any(type(n) is not int for n in (chunk_round, position, size)):
                raise RuntimeError(f"invalid checkpoint token round {decided!r}")
            schedule = self._curriculum
            assert isinstance(schedule, MixtureSchedule)
            boundaries = schedule._curriculum.token_boundaries
            after = bisect_right(boundaries, position)
            # A terminal attempt can have decided the round following the last
            # committed chunk. A split may anticipate its boundary by rounding.
            if not (
                self._chunk_round(max(0, index - 1))
                <= chunk_round
                <= self._chunk_round(index)
                and position >= 0
                and (position <= tokens or position in boundaries)
                and 1 <= size <= self._alloc_config.chunk_size
                and (
                    boundary is None
                    or (
                        type(boundary) is int
                        and after < len(boundaries)
                        and boundary == boundaries[after]
                    )
                )
            ):
                raise RuntimeError(f"invalid checkpoint token round {decided!r}")
        self._token_round = token_round
        self._tokens_drawn = float(tokens)

    @property
    def total_samples(self) -> int | float:
        """``float("inf")`` when unbounded; otherwise undefined for a schedule."""
        self._ensure_cursors()
        if self._total_samples is None or not self._repeat_covers_remaining_schedule():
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
        """Lane clone that shares the schedule and installs its round on first use.

        When every dataset redistributes, a fresh lane plans what the schedule
        reads at its first chunk, once the source is primed. A restored lane
        does not plan: a shuffled one takes the plan from the checkpoint.
        """
        clone = self._clone_lane(lane_id, canonical_replicas)
        if self._can_plan:
            clone._template = self
        return clone

    @property
    def _can_plan(self) -> bool:
        # Only a source that reads every record at most once ends by itself.
        cfg = self._alloc_config
        return isinstance(self._curriculum, MixtureSchedule) and set(
            cfg.redistributing
        ) == set(cfg.component_order)

    def _clone_lane(
        self, lane_id: int, canonical_replicas: int
    ) -> "ScheduledMixtureWorkSource":
        if self._rounds is None:
            raise RuntimeError(
                "StepMixturePlan must be prepared by the engine before cloning lanes"
            )
        clone = super().clone_for_lane(lane_id, canonical_replicas)
        assert isinstance(clone, ScheduledMixtureWorkSource)
        clone._curriculum = self._curriculum
        clone._rounds = self._rounds
        clone._compiled_for = self._compiled_for
        clone._token_positions = self._token_positions
        clone._tokens_drawn = self._tokens_drawn
        clone._token_round = self._token_round
        clone._leftover_policy = self._leftover_policy
        clone._order = self._order
        clone._plan = None
        clone._template = None
        clone._planned = {}
        clone._plan_tokens = None
        # The clone's strategy starts at the full chunk size.
        clone._last_scheduled_round = -1
        clone._final_mixture_checked = self._final_mixture_checked
        return clone

    def planned_reads(self, canonical_replicas: int) -> dict[str, int]:
        """Records the schedule reads from each dataset over the whole run.

        Each dataset's order is fixed by the seed and shuffle settings, whatever
        the mixture, so the schedule reads a prefix of each dataset; this runs
        the allocator over the whole run, without reading data, to find each
        prefix's length. Where the schedule's rounds fall depends on
        ``canonical_replicas``, so the result does too. A curriculum and its
        ``order="shuffled"`` control return the same counts, and every fresh
        run logs them at startup.

        Needs a ``MixtureSchedule`` with ``exhausted_policy="redistribute"``
        for every dataset, and primed ratios with ``token_estimation``
        (``Pipeline.planned_reads()`` primes first). Raises ``ValueError`` if
        the schedule would fail partway through the run.
        """
        if (
            isinstance(canonical_replicas, bool)
            or not isinstance(canonical_replicas, int)
            or canonical_replicas < 1
        ):
            raise ValueError(
                "canonical_replicas must be a positive integer, got "
                f"{canonical_replicas!r}"
            )
        if not self._can_plan:
            raise ValueError(
                "planned_reads() needs a MixtureSchedule and "
                "exhausted_policy='redistribute' for every dataset; otherwise "
                "the schedule does not end by running out of records"
            )
        return dict(self._plan_for(canonical_replicas).records)

    def _plan_for(self, canonical_replicas: int) -> _Plan:
        self._ensure_cursors()
        with self._init_lock:
            plan = self._planned.get(canonical_replicas)
            if plan is not None:
                return plan
            if self._global_chunk_index:
                raise RuntimeError(
                    "The schedule plans from its start; clone lanes from a work "
                    "source that has not produced chunks"
                )
            planner = self._clone_lane(0, canonical_replicas)
            planner._order = "schedule"
            if isinstance(planner._strategy, TokenAwareStrategy):
                # Charge each record as drawn: with a block shuffle, a prefix
                # spans shards of different costs.
                planner._plan_tokens = {
                    name: [] for name in self._alloc_config.component_order
                }
            try:
                while planner.next_chunk() is not None:
                    pass
            except ValueError as exc:
                raise ValueError(
                    "The schedule fails before reading any data, planning with "
                    f"canonical_replicas={canonical_replicas}: {exc}"
                ) from exc
            tokens = planner._plan_tokens
            plan = _Plan(
                records={
                    name: cursor._position for name, cursor in planner._cursors.items()
                },
                tokens=None
                if tokens is None
                else {name: math.fsum(costs) for name, costs in tokens.items()},
            )
            self._planned[canonical_replicas] = plan
        # The same line in both arms of an experiment, so their logs can be
        # compared.
        _logger.info(
            "The schedule reads, with canonical_replicas=%d: %s.",
            canonical_replicas,
            ", ".join(
                f"{name} {plan.records[name]} of {self._cursors[name].remaining}"
                for name in self._alloc_config.component_order
            ),
        )
        return plan

    def _take_plan(self) -> None:
        """Plan once, on a fresh lane, from the source it was cloned from."""
        template, self._template = self._template, None
        assert template is not None and self._canon is not None
        if self._order == "shuffled":
            self._set_plan(template._plan_for(self._canon))
        elif not template._global_chunk_index:
            # Fails before the first chunk if the schedule would fail later.
            template._plan_for(self._canon)

    def _set_plan(self, plan: _Plan) -> None:
        for name, records in plan.records.items():
            self._cursors[name].limit_to(records)
        self._plan = plan

    def _apply_shuffled_weights(self) -> None:
        """Mix every dataset in proportion to what the schedule reads from it.

        Every dataset then runs dry close to the end, and redistribution reads
        the rest whatever the proportions, so they only shape the order.
        """
        plan = self._plan
        assert plan is not None, "a shuffled lane plans before its first chunk"
        strategy = self._strategy
        assert isinstance(strategy, _ReweightableStrategy)
        if isinstance(strategy, TokenAwareStrategy):
            # Token shares, so weight by the estimated tokens of what is read.
            assert plan.tokens is not None, "token-aware plans carry tokens"
            weights = dict(plan.tokens)
        else:
            weights = {name: float(n) for name, n in plan.records.items()}
        total = math.fsum(weights.values())
        strategy.set_weights({name: w / total for name, w in weights.items()})
        strategy.set_chunk_size(self._alloc_config.chunk_size)

    def _load_plan(self, state: dict[str, Any] | None) -> None:
        if not isinstance(state, dict) or set(state) != {"reads", "tokens"}:
            raise RuntimeError(f"invalid checkpoint shuffled state {state!r}")
        names = set(self._alloc_config.component_order)
        records, tokens = state["reads"], state["tokens"]
        if (
            not isinstance(records, dict)
            or set(records) != names
            or any(type(n) is not int or n < 0 for n in records.values())
        ):
            raise RuntimeError(f"invalid checkpoint shuffled reads {records!r}")
        token_aware = isinstance(self._strategy, TokenAwareStrategy)
        if (tokens is None) == token_aware or (
            tokens is not None
            and (
                not isinstance(tokens, dict)
                or set(tokens) != names
                or any(
                    type(t) not in (int, float) or not math.isfinite(t) or t < 0
                    for t in tokens.values()
                )
            )
        ):
            raise RuntimeError(f"invalid checkpoint shuffled tokens {tokens!r}")
        # The run's records were fixed when it started, like its policies.
        self._set_plan(
            _Plan(
                records=dict(records),
                tokens=None
                if tokens is None
                else {name: float(t) for name, t in tokens.items()},
            )
        )

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a checkpoint written with the same schedule."""
        super().load_state_dict(state)
        # A restored run does not plan: a shuffled lane took its plan from the
        # checkpoint, and the source it was cloned from may be unprimed.
        self._template = None
        # Re-evaluate the schedule, and the final-mixture check, for the
        # restored round.
        self._last_scheduled_round = -1
        self._final_mixture_checked = False


__all__ = ["ScheduledMixtureWorkSource"]
