# Coming from Mosaic Streaming

If you've trained at scale with
[Mosaic Streaming](https://docs.mosaicml.com/projects/streaming/en/stable/), a lot of
Zephon will look familiar right away. Zephon builds directly on the ideas Streaming proved
out — shard-based streaming from object storage through a local cache, elastic
determinism, and reproducible shuffling without materializing a global permutation — and
reads MDS shards natively, so you don't need to convert your existing datasets.

Where the two loaders diverge is in how they model the pipeline between disk and GPU.
Understanding that shift makes translating a job straightforward, and helps you avoid a
couple of subtle surprises around shuffling and distributed topology.

**One-to-one datasets versus stream processing.** Streaming was built for a world where
each record on disk is already a training sample — a pre-tokenized sequence, an image, or
a pre-processed example. You shard your data, upload it, and Streaming delivers it to the
training loop; the dataset effectively *is* the curriculum.

Modern pretraining and multimodal workloads rarely stay one-to-one. Tokenization splits
long documents into multiple sequences, packing merges short documents into one bin,
filters drop records mid-flight, and image or video decoding has very different CPU/I/O
bottlenecks than text tokenization. Zephon models this as a stream-processing graph and
splits the job in two: a `WorkSource` decides *what* to read and in what order, and a
`Pipeline` decides *how* to transform, filter, split, pack, and batch it.

**Workers versus operator stages.** The biggest architectural difference is how the two
loaders parallelize work. Streaming plugs into PyTorch's `DataLoader` as an
`IterableDataset`: when you set `num_workers=N`, PyTorch spawns `N` worker processes per
rank, and each worker independently runs the entire pipeline (fetch, decode, `__getitem__`)
on its slice of samples:

```
┌─── Worker 1 ─────────────────────┐
│ Fetch ──> Decode ──> Transform   │──┐
└──────────────────────────────────┘  │
┌─── Worker 2 ─────────────────────┐  │    ┌──────────┐
│ Fetch ──> Decode ──> Transform   │──┼──> │  Output  │──> Training
└──────────────────────────────────┘  │    │  queue   │    loop
              ...                     │    └──────────┘
┌─── Worker N ─────────────────────┐  │
│ Fetch ──> Decode ──> Transform   │──┘
└──────────────────────────────────┘
```

That design is simple, but it forces every step onto the same `num_workers` knob and
forces every worker to be a separate OS process (even for I/O-bound steps where threads
are much cheaper). Keeping `num_workers` from changing the sample order also requires
Streaming's partition algorithm to work around PyTorch's round-robin worker collection —
and that guarantee only covers the records Streaming reads, not any filtering, splitting,
or packing you layer on top.

Zephon instead compiles your `Pipeline` into *stages* connected by bounded queues. Each
stage picks a *runner* (threads, processes, or inline), and each operator gets its own
`parallelism` setting:

```
WorkSource
    │
    v  pointers
┌─── Stage 0 (thread runner) ───────────┐
│                                       │
│   fetch@p4  ──>  tokenize@p4          │
│                                       │
└──────────────────┬────────────────────┘
                   │  samples
                   v
┌─── Stage 1 (inline runner) ───────────┐
│                                       │
│   ensure_mixture@p1  ──>  batch@p1    │
│                                       │
└──────────────────┬────────────────────┘
                   │  batches
                   v
             Training loop
```

You can give fetching 2 threads and tokenization 8, run lightweight batching inline, and
let bounded queues handle backpressure automatically. Every operator restores its input
order before handing results downstream, so `parallelism` is always a pure performance
knob — never a variable in your training run. Zephon doesn't use the term "worker" in its
public API at all; [How pipelines run](../pipelines/how_pipelines_run.md) covers the
execution model in detail.

**Translating a StreamingDataset.** Start by installing the `mds` extra (which requires
Python 3.11+ and uses the reader from `mosaicml-streaming` under the hood), plus `cloud`
if your shards live in object storage:

```bash
pip install "zephon[mds,cloud]"
```

Because Zephon splits storage, curriculum, and transforms across `Dataset`, `WorkSource`,
and `Pipeline`, the arguments that used to live together on `StreamingDataset` and
`StreamingDataLoader` move to whichever object owns them:

| Mosaic Streaming | Zephon | Notes |
| --- | --- | --- |
| `Stream(remote=...)` | `Dataset.from_path(name, path, fmt="mds")` | Reads existing MDS shards and `index.json` in place. |
| `local`, `cache_limit`, `download_retry` | `StoreOptions(cache=CacheOptions(...))` | Passed via `Pipeline.options(io_options=...)`. |
| `Stream(proportion=...)` | `MixtureSpec({name: weight, ...})` | Relative weights on `StaticMixtureWorkSource`. |
| `epoch_size`, `repeat`, `choose` | `stop_after_passes`, `exhausted_policy`, `max_repeats` | Configured on `StaticMixtureWorkSource` (global or per dataset). |
| `shuffle_algo` (`py1s`, `py1br`, ...) | `shuffle_shards`, `shuffle_within_shard`, `shuffle_block_size` | Independent knobs on `StaticMixtureWorkSource`; see {ref}`below <streaming-shuffling>`. |
| `__getitem__` | `Pipeline` operators | Explicit steps like `.tokenize()`, `.map_transform()`, `.pack_flat()`. |
| `num_workers` | Per-operator `parallelism=...` | Independent per step; does not change sample order. |
| `num_canonical_nodes` | `canonical_replicas` | Logical lanes that keep resumption elastic across GPU counts. |
| `RANK`, `WORLD_SIZE` (env vars) | `global_rank`, `world_size` (or `dp_group_id`, `dp_degree`) | Must be passed explicitly to `Pipeline.options()`. |
| `batch_size` (on `StreamingDataset`) | `Pipeline.batch(microbatch_size=...)` | Elastic divisibility is in terms of `canonical_replicas`, not per-device batch size. |

Putting those pieces together, a typical multi-stream distributed Streaming job translates
to something like this:

```{literalinclude} ../../../examples/guide/migrating/streaming_migration.py
:language: python
:caption: examples/guide/migrating/streaming_migration.py
```

Two topology details are worth calling out explicitly:

:::{warning}
Unlike Streaming, Zephon does **not** read `RANK` and `WORLD_SIZE` from the environment.
If you omit `world_size` and `global_rank` (or `dp_degree` and `dp_group_id`), every rank
assumes it is the only one and **trains on identical data**. Nothing raises an error —
your loss curve just behaves as if you trained on `1 / world_size` of your dataset.
:::

For pure data parallelism, passing `world_size` and `global_rank` is enough because
`dp_degree` and `dp_group_id` default to them; if you also use tensor, pipeline, or
context parallelism, pass your data-parallel sub-mesh explicitly as described in
[Distributed training](../pipelines/distributed_training.md).

And while `canonical_replicas` plays the same role as `num_canonical_nodes` (so your
existing value is a good starting point), there is no dataset-level `batch_size` argument
to keep in sync with the partition. Instead, every optimizer step needs to consume a
multiple of `canonical_replicas` microbatches across all data-parallel groups so every
lane contributes equally to every step. See
{ref}`Planning for elasticity <planning-for-elasticity>` for how to pick a lane count that
divides cleanly across the cluster sizes you expect to train on.

(streaming-shuffling)=

**Shuffling, and the `py1s` surprise.** Streaming bundles shuffle behavior and node
download locality into named strategies (`py1s`, `py1b`, `py1br`, `py1e`, `py2s`). Zephon
separates them into three independent knobs on `StaticMixtureWorkSource`, applied in order:

1. `shuffle_shards=True` (default): permutes shard order with no I/O penalty.
2. `shuffle_within_shard=False` (default): permutes records inside each shard.
3. `shuffle_block_size=None` (default): shuffles across shard boundaries in fixed windows
   — pass an integer sample count, `"auto"` (8× the largest shard in the mixture), or
   `"global"` (a full dataset permutation, which holds all sample IDs in memory).

As a rough translation, `shuffle_within_shard=True` corresponds to `py1s`, and adding
`shuffle_block_size="auto"` plays the role of `py1b`/`py1br`/`py1e`. If your pipeline
splits long documents into multiple sequences, you can also drop a deterministic
`Pipeline.shuffle()` buffer downstream so consecutive training sequences don't all come
from the same document. See
[Shuffling and repeating samples](../worksources/shuffling_and_repeating_samples.md) for
the full tradeoffs.

There is one subtle gotcha when comparing a migrated run against a Streaming baseline that
used `py1s`. On paper, `py1s` only shuffles *within* shards and never across them. In
practice, Streaming's partition algorithm maps canonical nodes onto physical nodes and
deals batch-sized chunks across ranks and workers in round-robin order — so whenever
`num_canonical_nodes > physical_nodes` (or shards are small relative to a worker stripe),
the stream reaching each rank is *structurally* interleaved across distant shards anyway.
Zephon's lanes do not introduce any hidden interleaving: if you leave cross-shard
shuffling off, samples really do arrive shard by shard. That means matching the effective
mixing of a Streaming `py1s` run often takes *more* explicit shuffling in Zephon (such as
`shuffle_block_size="auto"`), not less.

**Mixing and epochs.** In Streaming, you control stream lengths and proportions with
`proportion`, `repeat`, `choose`, and an explicit `epoch_size`. In Zephon,
`StaticMixtureWorkSource` takes relative weights in `MixtureSpec` and by default repeats
shorter datasets as needed until every dataset has finished one pass
(`stop_after_passes=1`). You can change that globally or per dataset with
`exhausted_policy` (`"repeat"`, `"stop"`, or `"redistribute"`) and `max_repeats`.

One upgrade worth taking advantage of if you have variable-length documents: Streaming
only mixes by **sample count**, which is why many Streaming setups pre-pack sequences
offline just to keep domain proportions accurate. Zephon's `TokenEstimation` calibrates
mixture weights by **token count** on the fly, and `Pipeline.ensure_mixture()` keeps the
target proportions intact even after downstream filtering. See
[Mixing datasets](../worksources/mixing_datasets.md).

**Checkpointing and resuming.** `StreamingDataLoader` checkpoints how many samples have
been yielded and resumes by skipping ahead by that count — which works cleanly only when
one disk record equals one training example. Zephon's `Pipeline.checkpoint()` instead
records which curriculum work chunks have been fully delivered and replays a bounded tail
on restore to rebuild stateful operators like shuffle buffers and packing bins. That's
what lets a pipeline that filters, splits, and packs across document boundaries resume
deterministically on a different number of GPUs.

The one new rule to wire into your training loop is that **every rank must call
`checkpoint()` at the same step**, since ranks coordinate to assemble one shared
checkpoint. In PyTorch jobs launched with `torchrun`, `aggregate_store="torch://"` (as in
the example above) reuses the existing `torch.distributed` TCPStore with no extra setup;
otherwise point `aggregate_dir` at a shared filesystem or object-store prefix. See
[Checkpointing and resuming](../pipelines/checkpointing_and_resuming.md) for details.
Streaming checkpoints cannot be converted to Zephon checkpoints, so plan to switch at the
start of a run or at a curriculum boundary.

**Migration checklist.**

1. Install `zephon[mds,cloud]`, point a `Dataset.from_path(..., fmt="mds")` at each
   stream's directory, and verify `dataset.total()` matches your expected sample counts.
2. Move stream proportions, seed, and shuffle settings to `StaticMixtureWorkSource`,
   enabling `shuffle_block_size="auto"` if you want cross-shard mixing comparable to
   Streaming's partitioned streams.
3. Rewrite `__getitem__` as `Pipeline` operators and move cache settings to
   `StoreOptions(cache=CacheOptions(...))`.
4. Pass `world_size`/`global_rank` (or `dp_degree`/`dp_group_id`), `canonical_replicas`,
   `aggregate_store="torch://"` (or `aggregate_dir`), and `run_id` to `Pipeline.options()`.
5. Verify that every optimizer step consumes a multiple of `canonical_replicas`
   microbatches across all data-parallel groups.
6. Call `checkpoint()` on every rank at the same step and save it alongside your model
   checkpoint.
