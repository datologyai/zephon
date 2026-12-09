# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Pure compile-time execution descriptor for pipeline runner configuration.

``RuntimeSpec`` captures every scheduling decision the Engine will make
(runner types, worker counts, queue depths) **without** allocating any live
resources.  It is computed from a ``Plan`` and ``RuntimeOptions`` via the
pure function :func:`resolve_runtime_spec`.

This separation enables:
- ``Pipeline.explain()`` without building an Engine.
- Programmatic introspection of the execution plan before iteration starts.
- Passing pre-computed decisions to the Engine, avoiding redundant computation.
"""

from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from zephon._internal.utils.ipc import DEFAULT_IPC_BUFFER_BYTES, DEFAULT_IPC_TRANSPORT
from zephon._internal.utils.shm_coalesce import (
    DEFAULT_PAYLOAD_MEMORY_POLICY,
    PayloadMemoryPolicy,
)
from zephon.options import IpcTransport

if TYPE_CHECKING:
    from zephon._internal.graph import Merge, Node, Plan, Stage
    from zephon.options import RuntimeOptions


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StageRuntimeSpec:
    """Fully resolved execution configuration for a single pipeline stage."""

    stage_index: int
    runner_type: str  # "threads" | "process" | "inline"
    worker_cap: int
    queue_capacity: int
    prefetch_capacity: int
    output_mode: str  # "microbatches" | "stream_items"
    memory_policy: PayloadMemoryPolicy | None = DEFAULT_PAYLOAD_MEMORY_POLICY
    # See RuntimeOptions.max_worker_retries; ignored by non-process runners.
    max_worker_retries: int = 0
    # See RuntimeOptions.ipc_transport / ipc_buffer_bytes; process runners only.
    ipc_transport: IpcTransport = DEFAULT_IPC_TRANSPORT
    ipc_buffer_bytes: int = DEFAULT_IPC_BUFFER_BYTES


@dataclass(frozen=True, slots=True)
class RuntimeSpec:
    """Complete compile-time execution specification.

    Produced by :func:`resolve_runtime_spec`.  Frozen and picklable.
    """

    stages: tuple[StageRuntimeSpec, ...]
    # Allocation description
    worker_allocation: str
    max_workers: int
    # Pipeline-level flags
    preserves_cursor_order: bool
    final_prefetch: int
    deterministic: bool

    @property
    def uses_process_runner(self) -> bool:
        """Whether any resolved stage runs operators in worker processes."""
        return any(stage.runner_type == "process" for stage in self.stages)

    def explain(self, plan: Plan) -> str:
        """ASCII execution graph matching ``Engine.explain()`` format.

        Reads from :class:`StageRuntimeSpec` fields instead of live runner
        attributes, so no Engine is required. A stage that runs a
        ``Pipeline.branch()`` shows each split with its branches under it and
        its merge after them; other stages show their ops as one chain.
        """
        lines: list[str] = []

        # Allocation header
        mode = self.worker_allocation
        if mode == "global":
            lines.append(f"Allocation=global total={self.max_workers}")
        elif mode == "per_stage_fixed":
            lines.append(f"Allocation=per_stage_fixed per_stage={self.max_workers}")
        else:
            lines.append("Allocation=fit_to_ops (cap=sum(node.parallelism), min 1/op)")

        # Bookkeeping header
        bookkeeping = (
            "simple chunk-watermark (preserves_cursor_order=True)"
            if self.preserves_cursor_order
            else "contributor-aware (packing/shuffle-safe)"
        )
        lines.append(f"Bookkeeping={bookkeeping}")

        # Per-stage detail
        for spec in self.stages:
            stage = plan.stages[spec.stage_index]

            header = (
                f"Stage[{spec.stage_index}] place={stage.placement} "
                f"runner={spec.runner_type} cap={spec.worker_cap} "
                f"mode={spec.output_mode}"
            )
            lines.append(header)

            # Ops with in-queue connectors
            if spec.runner_type != "inline":
                connector = f" -[in_q={spec.queue_capacity}]-> "
            else:
                connector = " -> "
            nodes = [_op_label(nd) for nd in stage.nodes]
            if stage.merges:
                lines.extend(_explain_branched_ops(stage, connector))
            elif not nodes:
                lines.append("  [empty stage]")
            elif len(nodes) == 1:
                lines.append(f"  {nodes[0]}")
            else:
                lines.append("  " + connector.join(nodes))

            # Stage output queue
            if spec.runner_type != "inline":
                sp = spec.prefetch_capacity or 0
                out_q = max(1, sp or spec.queue_capacity)
                lines.append(f"  --[stage_out={out_q}]-->")
            elif spec.prefetch_capacity and spec.prefetch_capacity > 0:
                lines.append(f"  --[stage_out={max(1, spec.prefetch_capacity)}]-->")
            else:
                lines.append("  --[stage_out=?]-->")

            # Boundary arrow
            is_last = spec.stage_index == len(self.stages) - 1
            if not is_last:
                if spec.prefetch_capacity and spec.prefetch_capacity > 0:
                    lines.append(
                        f"  ==[prefetch={spec.prefetch_capacity}]==> "
                        f"Stage[{spec.stage_index + 1}]"
                    )
                else:
                    lines.append(f"  ==> Stage[{spec.stage_index + 1}]")
            else:
                if self.final_prefetch > 0:
                    lines.append(
                        f"  ==[final_prefetch={self.final_prefetch}]==> pipeline_end"
                    )
                else:
                    lines.append("  ==> pipeline_end")

        return "\n".join(lines)


def _op_label(node: Node[Any]) -> str:
    """Return an op as ``explain()`` shows it, as in ``tokenize@p4``."""
    return f"{node.name}@p{node.parallelism}"


def _explain_branched_ops(stage: Stage, connector: str) -> list[str]:
    """Describe the ops of a stage that runs branch points, one line per path.

    The ops are walked along the graph's edges, as the inline runner orders
    them: a branch point runs right after the op before its branches (U), or
    first when U runs in an earlier stage. U's line ends at the split, since
    U's workers route each record. Each branch follows on its own line, under
    the split, with its ops or as a passthrough. The merge starts the line of
    the ops after it, so ``connector`` before the op after the merge is that
    op's input queue.

    Args:
        stage: A stage with at least one merge.
        connector: What joins two ops, as in the stage's plain chain.

    Returns:
        The lines, indented as the plain chain's line is.
    """
    branch_ops: set[int] = set()
    chains: dict[int, dict[str, list[Node[Any]]]] = {}
    for merge in stage.merges:
        chains[id(merge)] = {}
        for branch, tail in merge.branches.items():
            chain: list[Node[Any]] = []
            vertex = tail
            while vertex is not merge.split:
                # The planner checked that each branch op reads the one before.
                node = cast("Node[Any]", vertex)
                chain.append(node)
                branch_ops.add(id(node))
                vertex = node.inputs[0]
            chains[id(merge)][branch] = chain[::-1]

    first: list[Merge] = []
    after_u: dict[int, list[Merge]] = {}
    for merge in stage.merges:
        if merge.split in stage.routes:
            after_u.setdefault(id(merge.split.input), []).append(merge)
        else:
            first.append(merge)

    lines: list[str] = []
    path: list[str] = []

    def add_branch_point(merge: Merge) -> None:
        split = merge.split
        opened = f"{split.name}({', '.join(split.router.branches)})"
        # No queue before the split: U's workers route, so ``->`` either way.
        lines.append(f"  {connector.join(path)} -> {opened}" if path else f"  {opened}")
        for branch, chain in chains[id(merge)].items():
            label = f"[{split.name}.{branch}]"
            if chain:
                ops = connector.join(_op_label(node) for node in chain)
                lines.append(f"    {label}{connector}{ops}")
            else:
                lines.append(f"    {label} passthrough")
        path[:] = [merge.name]

    for merge in first:
        add_branch_point(merge)
    for node in stage.nodes:
        if id(node) in branch_ops:
            continue
        path.append(_op_label(node))
        for merge in after_u.get(id(node), []):
            add_branch_point(merge)
    lines.append("  " + connector.join(path))
    return lines


# ---------------------------------------------------------------------------
# Auto-derivation of numeric tuning knobs
# ---------------------------------------------------------------------------
#
# Each `resolve_*` helper materializes a `RuntimeOptions` field that may be
# left as ``None`` (signalling "pick a sensible default"). Keeping the
# derivation logic in one place lets the rest of the engine and the consumer
# Pipeline API read uniform integer values without re-implementing fallbacks.


_MAX_WORKERS_FLOOR = 4
_MAX_WORKERS_CEIL = 16


def _resolve_max_workers(opts: RuntimeOptions) -> int:
    """Materialize ``opts.max_workers`` to a concrete int.

    When unset, derives from ``os.cpu_count()`` clamped to ``[4, 16]``.

    The resolved value is used in two distinct ways depending on
    ``worker_allocation``:

    * ``per_stage_fixed`` / ``global``: directly caps per-stage / total worker
      counts.
    * ``fit_to_ops`` (default): NOT used for worker counts — those come from
      each op's declared parallelism. The resolved number only feeds the
      buffer-sizing cascade (``prefetch_batches``, ``op_queue_capacity``,
      ``mtp_buffer``, ``default_stage_prefetch``), so the clamp keeps those
      buffers reasonable.

    """
    if opts.max_workers is not None:
        return opts.max_workers
    cpus = os.cpu_count() or _MAX_WORKERS_FLOOR
    return min(_MAX_WORKERS_CEIL, max(_MAX_WORKERS_FLOOR, cpus))


def resolve_prefetch_batches(opts: RuntimeOptions) -> int:
    """Materialize ``opts.prefetch_batches`` to a concrete int.

    When unset, derives from the resolved ``max_workers`` so the consumer-side
    tail buffer scales with the number of producers in flight.
    """
    if opts.prefetch_batches is not None:
        return opts.prefetch_batches
    return max(8, 2 * _resolve_max_workers(opts))


def _resolve_default_stage_prefetch(opts: RuntimeOptions, *, runner_type: str) -> int:
    """Materialize ``opts.default_stage_prefetch`` to a concrete int.

    When unset, scales with the resolved ``prefetch_batches``.
    Floors of 4 (process) and 8 (threads/inline) guarantee meaningful
    pipelining even on small machines.
    """
    if opts.default_stage_prefetch is not None:
        return opts.default_stage_prefetch
    prefetch = resolve_prefetch_batches(opts)
    if runner_type == "process":
        return max(4, prefetch // 4)
    return max(8, prefetch // 2)


def _resolve_op_queue_capacity(opts: RuntimeOptions) -> int:
    """Materialize ``opts.op_queue_capacity`` to a concrete int.

    Scales with the resolved prefetch depth so backpressure stays consistent.
    """
    if opts.op_queue_capacity is not None:
        return opts.op_queue_capacity
    return max(8, resolve_prefetch_batches(opts))


def resolve_mtp_buffer(opts: RuntimeOptions) -> int:
    """Materialize ``opts.mtp_buffer`` to a concrete int.

    MTP only matters when ``opts.mtp_mode`` is True. Default keeps the IPC
    queue at roughly half the tail prefetch depth.
    """
    if opts.mtp_buffer is not None:
        return opts.mtp_buffer
    return max(4, resolve_prefetch_batches(opts) // 2)


# ---------------------------------------------------------------------------
# Pure helper functions (extracted from Engine)
# ---------------------------------------------------------------------------


def stage_parallelism(stage: Stage) -> int:
    """Compute effective parallelism for a stage.

    Sums declared parallelism of all non-ReplayFilter nodes.  ReplayFilter
    parallelism is tracked separately and used as a floor.
    """
    from zephon._internal.ops.replay_filter import ReplayFilter

    total = 0
    filter_parallelism = 0
    for nd in stage.nodes:
        dop = max(1, (nd.parallelism or 1))
        if isinstance(nd.op, ReplayFilter):
            filter_parallelism = max(filter_parallelism, dop)
            continue
        total += dop
    if total == 0:
        total = filter_parallelism
    else:
        total = max(total, filter_parallelism)
    return max(1, total)


def apportion(total: int, weights: list[int]) -> list[int]:
    """Split *total* into integer parts proportional to *weights*.

    Uses largest-remainder (Hamilton) method; guarantees ``sum(parts) == total``.
    If all weights are non-positive, falls back to an equal split.
    """
    if total <= 0 or not weights:
        return [0] * len(weights)
    wpos = [max(0, int(w)) for w in weights]
    wsum = sum(wpos)
    n = len(wpos)
    if wsum == 0:
        base = total // n
        parts = [base] * n
        for i in range(total - base * n):
            parts[i] += 1
        return parts
    quotas = [total * (w / wsum) for w in wpos]
    floors = [int(math.floor(q)) for q in quotas]
    remaining = total - sum(floors)
    order = sorted(range(n), key=lambda i: quotas[i] - floors[i], reverse=True)
    for i in range(remaining):
        floors[order[i]] += 1
    return floors


# ---------------------------------------------------------------------------
# Main resolver
# ---------------------------------------------------------------------------


def resolve_runtime_spec(
    plan: Plan,
    opts: RuntimeOptions,
    *,
    inside_worker: bool = False,
) -> RuntimeSpec:
    """Compute full execution specification from Plan + RuntimeOptions.

    This is a **pure function** — no side effects, no resource allocation.
    The returned :class:`RuntimeSpec` describes everything the Engine needs
    to instantiate runners.

    Parameters
    ----------
    plan:
        The execution plan (stages, nodes, metadata).
    opts:
        ``RuntimeOptions`` instance.
    inside_worker:
        Whether the Engine will run inside a PyTorch DataLoader worker.
        Affects runner type selection (``process`` → ``threads`` demotion).
    """
    if type(opts.shm_enabled) is not bool:
        raise ValueError("shm_enabled must be a bool")
    memory_policy = (
        None
        if not opts.shm_enabled
        else PayloadMemoryPolicy(
            min_item_bytes=opts.shm_min_item_bytes,
            min_new_allocation_bytes=opts.shm_min_new_allocation_bytes,
            min_forward_bytes=opts.shm_min_forward_bytes,
            coalesce=opts.shm_coalesce,
            compact_above_ratio=opts.shm_compact_above_ratio,
            compact_min_savings_bytes=opts.shm_compact_min_savings_bytes,
            max_coalesced_bytes=opts.shm_max_coalesced_bytes,
        )
    )
    num_stages = len(plan.stages)
    mode = opts.worker_allocation

    if mode == "autotune":
        raise NotImplementedError(
            "worker_allocation='autotune' is reserved for future auto-tuning. "
            "Use 'per_stage_fixed' or 'global' for now."
        )

    # Materialize all numeric tuning knobs up front so the rest of the
    # resolver and downstream RuntimeSpec carry concrete ints, never None.
    max_workers = _resolve_max_workers(opts)
    op_queue_capacity = _resolve_op_queue_capacity(opts)
    final_prefetch = resolve_prefetch_batches(opts)

    # --- Worker count computation ---
    if mode == "global":
        total = max_workers
        if total < num_stages:
            warnings.warn(
                f"[zephon] max_workers_total={total} < number of stages={num_stages}; "
                f"bumping to {num_stages} (1 thread per stage).",
                RuntimeWarning,
                stacklevel=2,
            )
            # Bumped path: give every stage exactly 1 worker. Weight-proportional
            # apportion would still produce zero-worker stages for small-parallelism
            # ops (e.g. [2,5,1] under total=3 ⇒ [1,2,0]), which deadlocks the
            # pipeline. The warning above promises "1 thread per stage", so honor it.
            per_stage_caps = [1] * num_stages
        else:
            weights = [stage_parallelism(s) for s in plan.stages]
            per_stage_caps = apportion(total, weights)
    elif mode == "per_stage_fixed":
        per_stage_caps = [max_workers for _ in range(num_stages)]
    else:  # fit_to_ops (default)
        per_stage_caps = [stage_parallelism(s) for s in plan.stages]

    # --- Per-stage runner selection ---
    default_runner = opts.runner or "auto"
    stage_specs: list[StageRuntimeSpec] = []

    for idx, stg in enumerate(plan.stages):
        is_last = idx == num_stages - 1
        cap = per_stage_caps[idx]

        # Runner type selection. Inside a PyTorch DataLoader worker, process
        # runners are demoted to threads (subprocesses cannot fork further).
        chosen = opts.per_stage_runner.get(idx, default_runner)
        if chosen == "auto":
            if inside_worker:
                chosen = "threads"
            elif stg.placement == "remote":
                chosen = "remote"
            else:
                chosen = "threads"
        if inside_worker and chosen == "process":
            chosen = "threads"

        # Runner hint overrides from Planner
        hint = getattr(stg, "runner_hint", None)
        if hint == "inline":
            chosen = "inline"
        elif hint == "threads":
            chosen = "threads"

        # Default stage prefetch depends on the resolved runner type, so
        # compute it after the runner is selected.
        prefetch = opts.per_stage_prefetch.get(
            idx,
            _resolve_default_stage_prefetch(opts, runner_type=chosen),
        )

        output_mode = "stream_items" if is_last else "microbatches"

        stage_specs.append(
            StageRuntimeSpec(
                stage_index=idx,
                runner_type=chosen,
                worker_cap=cap,
                queue_capacity=op_queue_capacity,
                prefetch_capacity=prefetch,
                output_mode=output_mode,
                memory_policy=memory_policy,
                max_worker_retries=opts.max_worker_retries,
                ipc_transport=opts.ipc_transport,
                ipc_buffer_bytes=opts.ipc_buffer_bytes,
            )
        )

    return RuntimeSpec(
        stages=tuple(stage_specs),
        worker_allocation=mode,
        max_workers=max_workers,
        preserves_cursor_order=plan.preserves_cursor_order,
        final_prefetch=final_prefetch,
        deterministic=opts.deterministic,
    )
