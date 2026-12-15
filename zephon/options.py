# Copyright 2025 DatologyAI
# SPDX-License-Identifier: Apache-2.0

"""Runtime options for ``Pipeline.options()`` (``RuntimeOptions``, ``IpcTransport``)."""

import multiprocessing as mp
from dataclasses import dataclass, field
from multiprocessing.context import BaseContext
from typing import Literal

from zephon._internal.utils.ipc import (
    DEFAULT_IPC_BUFFER_BYTES,
    DEFAULT_IPC_TRANSPORT,
    DEFAULT_MTP_BUFFER_BYTES,
)
from zephon._internal.utils.shm_coalesce import (
    DEFAULT_SHM_COMPACT_ABOVE_RATIO,
    DEFAULT_SHM_COMPACT_MIN_SAVINGS_BYTES,
    DEFAULT_SHM_MAX_COALESCED_BYTES,
    DEFAULT_SHM_MIN_FORWARD_BYTES,
    DEFAULT_SHM_MIN_ITEM_BYTES,
    DEFAULT_SHM_MIN_NEW_ALLOCATION_BYTES,
)
from zephon.io.options import StoreOptions
from zephon.observability import ExecutionTrackingMode, MetricsSinkConfig
from zephon.work.base import MixtureReadConfig

IpcTransport = Literal["socketpair", "pipe"]


DEFAULT_RUN_ID = "default_run_id"


@dataclass
class RuntimeOptions:
    """User-tunable knobs that influence how the engine constructs runners.

    Numeric tuning knobs default to ``None``, resulting in sensible
    defaults via  ``resolve_*`` helpers that form a dependency cascade.
    Each resolver calls the ones above it when its own field is unset::

        max_workers              ← os.cpu_count(), clamped [4, 16]
            └── prefetch_batches             = max(8, 2 × max_workers)
                    ├── op_queue_capacity        = max(8, prefetch_batches)
                    ├── mtp_buffer               = max(4, prefetch_batches // 2)
                    │       └── mtp_prefetch         = max(4, mtp_buffer // 10)
                    └── default_stage_prefetch   = max(4, prefetch_batches // 4)  [process]
                                                   max(8, prefetch_batches // 2)  [threads/inline]

    For example, ``max_workers=24`` naturally bumps the
    prefetch / queue / MTP buffers without the user having to set them too,
    while ``prefetch_batches=64`` overrides the tail buffer alone and lets
    the rest auto-derive from it.

    By default, ``max_workers`` is derived from the host's CPU count,
    but is clamped to a range of ``[4, 16]``. For any large deployment
    this will hit the upper limit, but the clamp allows Zephon to run
    reasonably on small machines as well.
    """

    runner: str | None = None  # Default runner. Typically auto-inferred.
    run_id: str = DEFAULT_RUN_ID
    per_stage_runner: dict[int, str] = field(
        default_factory=dict
    )  # Manual override for runner per-stage. Mostly useful for debugging and advanced usage.
    mp_context: BaseContext | str | None = mp.get_context("spawn")
    # None inherits the worker context, including explicit non-default settings.
    mtp_mp_context: BaseContext | str | None = field(default=None, kw_only=True)
    # "autotune" is reserved for a future probe-based tuner; passing it today
    # raises NotImplementedError in resolve_runtime_spec.
    worker_allocation: Literal[
        "fit_to_ops", "per_stage_fixed", "global", "autotune"
    ] = "fit_to_ops"
    # max_workers per stage OR global, depending on worker_allocation.
    # None = auto-derived from os.cpu_count(), clamped to [4, 16].
    max_workers: int | None = None
    deterministic: bool = True
    # Consumer-side prefetch depth at the pipeline tail.
    # None = auto-derived from resolved max_workers (max(8, 2 * max_workers)).
    prefetch_batches: int | None = None
    # Inter-stage prefetch buffer depth.
    # None = auto-derived (4 for thread/inline runners, 2 for process runners).
    default_stage_prefetch: int | None = None
    per_stage_prefetch: dict[int, int] = field(default_factory=dict)
    # Maximum in-flight items in the queue between ops within a stage.
    # None = auto-derived from resolved prefetch_batches (max(8, prefetch_batches)).
    op_queue_capacity: int | None = None
    # Transport under process-runner and MTP IPC queues. "socketpair"
    # (default) is exempt from the shared per-UID pipe budget and honors
    # the *_buffer_bytes requests below; "pipe" is stock mp.Queue.
    ipc_transport: IpcTransport = DEFAULT_IPC_TRANSPORT
    # Kernel buffer request per process-runner IPC queue (socketpair only).
    # Best-effort: Linux clamps to 2 * net.core.wmem_max (416 KiB stock),
    # macOS to kern.ipc.maxsockbuf.
    ipc_buffer_bytes: int = DEFAULT_IPC_BUFFER_BYTES
    mixture_config: MixtureReadConfig | None = None
    io_options: StoreOptions = field(default_factory=StoreOptions)

    # === Epoch flush ===
    # Flush sentinel cadence: inject a flush sentinel every K chunks per lane.
    # Forces history-dependent accumulators (preserves_cursor_order=False) to flush,
    # creating clean epoch boundaries for deterministic replay after eviction.
    # None = auto (8 for non-monotonic pipelines, 0 for monotone).
    # Explicitly setting 0 for non-monotonic pipelines is an error.
    flush_every_k_chunks: int | None = None

    # === Shutdown ===
    # "graceful" (default) waits generously for threads/processes to finish.
    # "hard" uses short waits and cleans up stopped operators. Active local calls
    # defer cleanup until they return; terminated workers may skip teardown.
    # GC cache cleanup is asynchronous. Both modes allow up to 1 s more at orderly
    # interpreter exit to drain queued cache releases; completion is not guaranteed.
    shutdown_mode: Literal["graceful", "hard"] = "graceful"

    # === Auto-validation ===
    # Controls how Pipeline.__iter__ handles the auto-validation harness.
    # "strict" (default) raises ValidationError on any error-severity issue.
    # "warn" runs validation and surfaces the full report via warnings.warn
    # but does not raise — escape hatch for cases where the validator's
    # generic checks produce a false positive against a user op.
    # "off" skips the validator entirely; reserved for last-resort overrides.
    auto_validation: Literal["strict", "warn", "off"] = "strict"

    # Freeze GC-tracked objects for the duration of iteration.
    # None = enabled in MTP, disabled inline (including daemon fallback).
    # True/False override the default; inline freezing affects the whole interpreter.
    # Existing application freezes are preserved.
    gc_freeze: bool | None = None

    # === MTP Mode (GIL isolation) ===
    # When True, the Engine runs in a non-daemon subprocess for GIL isolation.
    # The main process only dequeues finished batches via IPC.
    mtp_mode: bool = False
    # Bounded IPC queue depth for MTP mode.
    # None = auto-derived from resolved prefetch_batches (max(4, prefetch_batches // 2)).
    mtp_buffer: int | None = None
    # Same as ipc_buffer_bytes but for the MTP data queue; larger so the
    # subprocess feeder can serialize ahead of consumer demand instead of
    # stalling on the subprocess GIL at every next().  Stock Linux clamps
    # this to 2 * net.core.wmem_max (~416 KiB); raise that sysctl for the
    # full run-ahead.
    mtp_buffer_bytes: int = DEFAULT_MTP_BUFFER_BYTES
    # Size (items) of the main-process buffer that a low-priority thread
    # prefetches from the MTP data queue, hiding IPC recv + unpickle from
    # next().  None = auto (max(4, mtp_buffer // 10)); 0 disables the thread.
    mtp_prefetch: int | None = None
    # Cache acknowledged progress after normal MTP exhaustion. With False,
    # checkpoint() must run before exhaustion. Ignored outside MTP mode.
    mtp_auto_checkpoint: bool = True

    # === Global Coordination ===
    # Total number of ranks (GPUs) in the distributed job.
    world_size: int = 1
    # Unique identifier for this rank (0 to world_size-1).
    global_rank: int = 0

    # === Data Partitioning ===
    # Number of data parallel groups (data partitions).
    # Defaults to world_size (1D parallelism) if not specified.
    dp_degree: int | None = None
    # Which data partition this rank reads (0 to dp_degree-1).
    # Defaults to global_rank (1D parallelism) if not specified.
    dp_group_id: int | None = None

    # === Logical Parallelism ===
    # Number of canonical lanes (for elasticity). Defaults to dp_degree.
    canonical_replicas: int | None = None
    # How to map canonical replicas to dp groups:
    # - 'contiguous': dp groups own contiguous blocks of replicas (locality-friendly)
    # - 'interleaved': replicas are round-robin across dp groups (balanced progress)
    mapping_strategy: Literal["contiguous", "interleaved"] | None = None
    # Records the trainer consumes per optimizer step across all data-parallel
    # ranks (its global batch size). When set, Zephon checks that every step
    # takes whole batches from every lane and raises otherwise. Step-based
    # curricula (StepMixturePlan) also need it. Leave it unset if the run does
    # not need steps to stay identical across elastic resumes.
    global_batch_size: int | None = None

    # === IPC serialization ===
    # Disable Zephon SHM preparation for process-worker outputs. Ordinary
    # multiprocessing reducers still apply; Torch may still use shared storage.
    shm_enabled: bool = True
    # Coalesce eligible output payloads in a microbatch by dtype into SHM buffers
    # before serialization. Reduces POSIX SHM segments from N to K; coalesced
    # groups are split at shm_max_coalesced_bytes. Only consumed by process runners.
    # Disabling coalescing still applies transport thresholds and view compaction.
    shm_coalesce: bool = True
    # Minimum item size eligible for new SHM; forwarding existing SHM bypasses it.
    shm_min_item_bytes: int = DEFAULT_SHM_MIN_ITEM_BYTES
    # Minimum useful bytes per new allocation in a message (default: 1 MiB).
    shm_min_new_allocation_bytes: int = DEFAULT_SHM_MIN_NEW_ALLOCATION_BYTES
    # Minimum summed view bytes per existing allocation in this message to keep
    # that allocation. Smaller totals enter the same allocation path as private data.
    shm_min_forward_bytes: int = DEFAULT_SHM_MIN_FORWARD_BYTES
    # Compact shared views when the backing/useful ratio exceeds the ratio limit
    # and savings reach the byte minimum. A None ratio disables compaction.
    shm_compact_above_ratio: float | None = DEFAULT_SHM_COMPACT_ABOVE_RATIO
    shm_compact_min_savings_bytes: int = DEFAULT_SHM_COMPACT_MIN_SAVINGS_BYTES
    # Bound coalesced allocations; larger individual values remain unsplit.
    # None permits unlimited coalescing. Compacted views follow the same rule.
    shm_max_coalesced_bytes: int | None = DEFAULT_SHM_MAX_COALESCED_BYTES

    # ProcessStageRunner only.  Re-dispatches per crashed seq before
    # giving up; 0 disables.  In non-deterministic mode an exhausted
    # seq is dropped instead of failing the pipeline.
    # Corrupted shared Linux socketpair queues fail the run regardless of
    # this limit.
    max_worker_retries: int = 3

    # Where all workers/ranks dump their local state. For multi-node, must be a shared filesystem
    # (e.g., NFS) or cloud storage (s3://bucket/path or gs://bucket/path).
    aggregate_dir: str | None = None
    # Key-value store URI for checkpoint aggregation, used instead of
    # aggregate_dir (set at most one). "torch://" uses torchrun's TCPStore at
    # MASTER_ADDR/MASTER_PORT; "torch://host:port" names one explicitly.
    aggregate_store: str | None = None
    # Timeout budget for one checkpoint, shared by all of its coordination waits
    # (joining the round, collecting shards, the merged result, and reader
    # acknowledgements). Raised to at least 90s for a cloud aggregate_dir.
    # Blocking storage operations and merge/codec work are not interrupted, so
    # a checkpoint can take longer than this in wall-clock time.
    aggregate_timeout_s: float = 180.0
    # Serialization format for intermediate aggregation files ("json" or "msgpack").
    aggregate_serializer: str = "msgpack"
    # Compression for intermediate aggregation files ("none" or "zstd").
    aggregate_compressor: str = "zstd"
    # Observability controls.
    execution_tracking: ExecutionTrackingMode = ExecutionTrackingMode.OFF
    metrics_sink_config: MetricsSinkConfig | None = None
    # Per-node produced/consumed payload bytes under NODES tracking. None lets
    # each runner decide: on for runners that ship payloads across process or
    # host boundaries (process, remote), off for in-process runners.
    measure_bytes: bool | None = None
    #: Pin CPU tensors in record payloads or in the result of ``collate()`` on
    #: the trainer's MTP prefetch thread. Requires CUDA, MTP in a non-daemon
    #: process, and a positive or automatic MTP prefetch depth.
    #: Select the rank's CUDA device before
    #: calling ``start()`` or beginning iteration, whichever comes first.
    #:
    #: Zephon traverses dicts, lists, tuples, named tuples, other built-in
    #: optree nodes, and fields on dataclasses, attrs classes and Pydantic v2
    #: models. A custom batch can override traversal with ``pin_memory()`` and
    #: return its pinned form. Use this hook for optree nodes registered in a
    #: custom namespace, cyclic references or private model state.
    #: Repeated references to a tensor or hook share its result
    #: within one delivered item. NumPy arrays and bytes pass through unchanged.
    #:
    #: A pageable tensor received through shared memory gets a separate pinned
    #: copy. The original storage stays shared while references to it exist.
    #: Expanded or widely strided views get compact storage. Stacking or
    #: casting pinned tensors later can allocate pageable memory.
    pin_memory: bool = False


__all__ = [
    "IpcTransport",
    "RuntimeOptions",
]
