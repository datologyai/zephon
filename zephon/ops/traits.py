# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Operator traits that guide planning and scheduling."""

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class OpTraits:
    """Static capabilities an operator advertises to the planner.

    ``indexable`` — whether the operator preserves indexability through the
    plan.

    ``preserves_cursor_order`` — whether the operator preserves per-lane
    cursor order (no reordering across chunk/offset/lineage). Required —
    every operator author must make an explicit ``True`` (1:1 maps, payload
    transforms, non-reordering filters) or ``False`` (reorders, shuffles,
    packs) call.

    ``preserves_records`` — whether every input record's identity leaves the
    operator exactly once, in batches or not. Order is
    ``preserves_cursor_order``'s concern, so a shuffle preserves records, and
    so does a batcher that drops only the partial batch at the end of the
    stream.
    ``False`` means the operator can drop, duplicate, split, or merge records;
    ``None`` (the default) means the author has not said. A
    ``StepMixturePlan`` refuses to start unless every operator says ``True``.

    ``calibration_replayable`` — set True if processing each fetched record
    independently produces the same output payloads and record counts as normal
    execution, including which records are dropped. Otherwise leave False
    (default). Output order may differ. The op must also run without accumulators
    or runner services. Sample IDs are real; lane/chunk positions, component counts,
    and stage metadata are placeholders and must not affect payloads or drops.
    Text cleanup, content-based filters, and per-record splits qualify; packing
    and padding to the longest item in a batch do not. Buffers that only delay or
    reorder records are safe.

    ``parallelism`` — suggested parallelism for the operator when not
    overridden.

    ``batch_shape_sensitive`` — if True, the operator's outputs can depend
    on how inputs are grouped into micro-batches (e.g., per-batch RNG or
    statistics). This is descriptive metadata; the runtime does not act on
    it. Micro-batch boundaries are set by the operator's accumulator. In
    deterministic mode the runtime drops the latency bound from any
    `CountingAccumulator` the operator returns; a custom `Accumulator` that
    flushes on time must disable that itself when ``accumulator()``
    receives ``deterministic=True``.

    ``requires_serial_state`` — if True, the operator maintains
    cross-invocation state (e.g., buffers) that must be confined to a single
    operator instance for determinism. In deterministic mode, operators with
    this trait will automatically run with parallelism=1. This prevents
    nondeterministic behavior when multiple worker instances would each
    maintain separate buffers.

    ``retains_inputs`` — request value copies of supported local shared-memory
    payloads before they enter the accumulator. Use for long-lived retention
    that could pin producer allocations. Private and unsupported values are
    unchanged. Shared leaves are copied independently, as in fresh transport
    preparation; storage aliasing is not preserved. Worker outputs still use
    the normal transport memory policy.
    """

    indexable: bool = True
    preserves_cursor_order: bool
    preserves_records: bool | None = None
    calibration_replayable: bool = False
    parallelism: int = 1
    batch_shape_sensitive: bool = False
    requires_serial_state: bool = False
    retains_inputs: bool = False


__all__ = ["OpTraits"]
