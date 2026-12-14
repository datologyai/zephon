# Changing the mixture over training

`ScheduledMixtureWorkSource` changes its dataset proportions at fixed points in
training, for example shifting from web data toward code. The datasets stay the same, and
the whole schedule is fixed before training starts. It takes the same datasets and options
as `StaticMixtureWorkSource`. A step plan does not support `exhausted_policy="redistribute"`
or `token_estimation`; a chunk-round schedule supports both.

## Two ways to write a curriculum

A `StepMixturePlan` describes the mixture at every optimizer step, in one of two forms:

- **`phases`: hard switches.** A list of `(step, mixture)` pairs. Each mixture holds from
  its step until the next phase, then the mixture changes all at once.
- **`schedules`: interpolation.** One schedule per dataset, giving its weight at chosen
  breakpoints. A `PiecewiseLinearSchedule` interpolates linearly between them, so the mixture
  changes gradually.

The two forms request different mixtures between breakpoints. With 80/20 at step 0 and
20/80 at step 1000, phases still request 80/20 at step 500, while linear schedules through
the same points request 50/50 there.

Both forms take relative weights, and both are checked and serialized the same way. Pass
the plan as the work source's `schedule`, and set `Pipeline.options(global_batch_size=...)`
to the trainer's global batch size.

## Hard switches with phases

```{literalinclude} ../../../examples/guide/worksources/step_curriculum.py
:language: python
:caption: examples/guide/worksources/step_curriculum.py
```

Phase steps increase strictly and stay below `total_steps`, and every phase names every
dataset. Weights are relative, as in a fixed mixture: `{"code": 2, "web": 8}` is 20% code.
A weight may be 0, but every dataset must be active in some phase. The first phase's
mixture also holds before its step. `total_steps` only bounds the plan: training can run
longer, and the last mixture keeps holding.

## Interpolation with schedules

Pass `schedules`, one per dataset, to change the mixture gradually. `PiecewiseLinearSchedule`
interpolates between `(step, weight)` breakpoints; `PiecewiseConstantSchedule` holds each
weight until the next breakpoint; a `ConstantSchedule` or a plain number keeps one weight.
Weights are relative and normalized at every step. Datasets can mix schedule types. Before
its first breakpoint a schedule holds its first weight, and after its last breakpoint its
last weight. A linear schedule's last breakpoint may equal `total_steps` to mark the end
of an interpolation. Every other breakpoint must be below it.

```{literalinclude} ../../../examples/guide/worksources/linear_step_curriculum.py
:language: python
:caption: examples/guide/worksources/linear_step_curriculum.py
```

## How optimizer steps map to the data stream

`global_batch_size` is the number of records one optimizer step consumes across all
data-parallel ranks:

```text
global_batch_size = micro_batch_size × dp_degree × gradient_accumulation_steps
```

Pass that, not the per-rank batch, the microbatch, or a token count. Zephon assumes one
record is one training example, as in a pretokenized, fixed-window pipeline.

Zephon hands out data in chunks of `chunk_size` records to `canonical_replicas` lanes. It
changes the mixture only between chunk rounds (one chunk per lane), so every lane uses the
same mixture for a round, however many workers, ranks, or resumes are involved:

```text
records_per_round = chunk_size × canonical_replicas
steps_per_round   = records_per_round / global_batch_size
```

Each round trains on the average of the mixtures its steps request, each step weighted by
the records it contributes to the round. With six records per round and four per step,
round 0 takes four records from step 0 and two from step 1, so their weights are ⅔ and ⅓.
A breakpoint is
aligned when it starts a round, that is, when `step × global_batch_size` is a multiple of
`records_per_round`. For any other breakpoint, `on_misaligned_breakpoint` decides:

- `"split"` (the default) ends the round in progress at the breakpoint. Every lane gets a
  shorter chunk that stops exactly at that step, and full rounds start again from there.
  Because rounds restart at a cut, a later breakpoint that would have been aligned may be
  cut as well.
- `"warn"` keeps every chunk full. The round containing the breakpoint trains on a blend
  of both mixtures, weighted by how many of its records fall on each side, and Zephon logs a
  warning.
- `"error"` refuses to start, and the error names the nearest aligned steps.

A switch from 100% `a` to 100% `b` at step 1000 lands like this, assuming
`exhausted_policy="repeat"` and a trainer that stops by step count (with the default,
Zephon raises if `a` still has unread records when its weight drops to 0):

| Global batch (micro × DP × GA) | chunk_size | canonical_replicas | Steps per round | `"split"` | `"warn"` |
|---|---|---|---|---|---|
| 512 (8 × 8 × 8) | 16384 | 8 | 256 | round 3 ends after step 999, with 14848 records per lane | steps 768–1023 train on 91% a / 9% b |
| 512 (8 × 8 × 8) | 16384 | 64 | 2048 | round 0 ends after step 999, with 8000 records per lane | steps 0–2047 train on 49% a / 51% b: the first phase is blended away entirely |
| 512 (8 × 8 × 8) | 1024 | 8 | 16 | round 62 ends after step 999, with 512 records per lane | steps 992–1007: 50% / 50% |
| 256 (8 × 8 × 4) | 16384 | 8 | 512 | round 1 ends after step 999, with 15616 records per lane | steps 512–1023: 95% a / 5% b |

Splitting makes a round start at every breakpoint, but each round still trains on the
average of its steps. Say `code` interpolates from 0% at step 0 to 100% at step 4 and back
to 0% at step 8, with `web` taking the rest and four steps per round. A round starts
exactly at step 4, where the plan asks for 100% code, but its four steps request 100%,
75%, 50% and 25%, so the round trains on 62.5% code. An interpolation becomes a staircase
`steps_per_round` steps wide, even when all its breakpoints are aligned. Changing
`chunk_size` changes the record order, and under `"warn"` also where blends fall.

`describe()` shows where every breakpoint lands, so you can check a plan before launching:

```python
print(plan.describe(global_batch_size=512, chunk_size=16384, canonical_replicas=8))
```

## Choosing settings

- `"split"` handles a breakpoint at any step. If every chunk must be full size, use
  `"warn"` or `"error"` and put breakpoints on aligned steps (with 256 steps per round,
  768 or 1024 rather than 1000).
- To follow interpolation more closely, lower `chunk_size` or `canonical_replicas`.
  Lowering `chunk_size` is usually fine; scheduling overhead mainly matters when chunks get
  extremely small. Lowering `canonical_replicas` caps how far you can scale out on resume;
  see [Distributed training](../pipelines/distributed_training.md).
- Set `canonical_replicas` explicitly. If unset, it equals the first run's `dp_degree`, so
  the curriculum's resolution would depend on cluster size.

## What step plans require

Zephon checks these when the pipeline starts:

- **Whole microbatches per lane.** The pipeline must end in `.batch(micro_batch_size)`.
  `global_batch_size / micro_batch_size` must be a multiple of `canonical_replicas`, and
  `canonical_replicas` a multiple of `dp_degree`, so every lane and every rank contributes
  equally to each step, and a split round ends at the same step on every lane. The error
  suggests values that work. This check applies to any pipeline that sets
  `global_batch_size`, with or without a curriculum.
- **Keep `deterministic=True` (the default).** Parallel workers can otherwise deliver
  records from a later phase before the current optimizer step is complete.
- **Records stay in order.** `shuffle`, `ensure_mixture`, `pack_sequences`, and
  `pack_flat` are rejected. To shuffle, set `shuffle_within_shard=True` on the work source.
- **One record per training example.** Every operator must declare
  `preserves_records=True`, so these are rejected: `map_transform` unless
  `drop_none=False`, `map_batch` unless `preserves_records=True` and `drop_none=False`,
  `tokenize_chat`, `tokenize(split_long_samples=True)`, `expand_chat`,
  `stateful_transform`, and custom operators that do not declare it. The error names each operator and says whether it
  can change records or does not declare.

A dropped record would shift every later breakpoint, so filter before loading the
dataset, or use a chunk-round `MixtureSchedule`.

## Schedules in chunk rounds

To work in Zephon's own units, pass a `MixtureSchedule` as the `schedule`. Breakpoints are
then chunk rounds, and nothing is averaged. It takes the same `schedules` or `phases` as a
step plan, with positions in rounds. Filtering and packing work here. A round's size
depends on `chunk_size` and `canonical_replicas`, so prefer `StepMixturePlan` unless you
control both.

This is the step example above in rounds. With `chunk_size=128` and eight lanes, a round
is 1,024 records, or 32 steps of 32, so the switch at step 8,192 is round 256:

```{literalinclude} ../../../examples/guide/worksources/chunk_round_schedule.py
:language: python
:caption: examples/guide/worksources/chunk_round_schedule.py
```

The schedule is fixed for the life of the work source. Lanes evaluate it when they produce
a chunk, rounds ahead of the trainer and in their own processes, so a schedule that reacts
to training could not produce a deterministic stream.

`ensure_mixture()` follows the scheduled mixture round by round and rejects `mixture=`;
see [Shuffling and maintaining mixtures](../pipelines/shuffling_and_maintaining_mixtures.md).

### Reading every record once

A chunk-round schedule can read a fixed set of records exactly once, changing only the
order in which they arrive. Use `exhausted_policy="redistribute"`: when a dataset runs dry,
it leaves the mix and its scheduled share goes to the datasets that still have records, in
proportion to their scheduled weights. The source ends when every dataset has run dry.
Near the end, the mixture therefore follows whatever is left rather than the schedule.

With `token_estimation`, the scheduled weights are token shares: a dataset of documents
five times longer gets a fifth as many records for the same weight. Fix each dataset's
token budget when you select its records; Zephon then reads each record once.

A dataset that the schedule holds at weight 0 is not read while it is there. If the source
would end, or the schedule would finish, with such a dataset still holding records, Zephon
raises instead of skipping them by default: keep a small positive weight until it runs dry.
Pass `leftover_policy="drop"` to stop without those records once the schedule has reached
its final mixture; the source then logs how many records each dataset leaves unread.
Running dry earlier still raises, since it would skip the rest of the schedule. When every
dataset redistributes, the source checks all of this before its first chunk (see
[A shuffled control](#a-shuffled-control)), so it raises before training starts, not hours in.
Redistribution works with both chunk-round and token-positioned schedules. A dataset that
runs dry can end its chunk early, which would move every later optimizer step of a step plan.

### Phases in tokens

A full chunk holds `chunk_size` records, so a round of long documents carries more tokens
than a round of short ones, and phases of equal length in rounds hold unequal token
volumes. To place phase boundaries in tokens, pass `unit="token"` to the `MixtureSchedule`
along with `token_estimation`. Positions then count the estimated tokens of every record
drawn so far, across all lanes:

```python
def lead(name):
    return {other: 95 if other == name else 1 for other in names}

work_source = ScheduledMixtureWorkSource(
    datasets,  # one Dataset per difficulty bucket, names in `names`
    MixtureSchedule(
        phases=[(0, lead("easy")), (100_000_000, lead("medium")), (200_000_000, lead("hard"))],
        unit="token",
    ),
    exhausted_policy="redistribute",
    token_estimation=TokenEstimation(),
)
```

To size each phase to the dataset it leads, ask the pipeline for its estimates first.
`Pipeline.estimated_tokens()` primes the work source through the pipeline's tokenize op,
as iteration would, and returns the estimated tokens each dataset holds. These are the
counts the schedule's positions use, so phases placed at their running totals end close
to where each dataset runs dry:

```python
def build(work_source):
    return Pipeline(work_source).tokenize(tokenizer_id=..., field="text")  # ...

estimate = build(
    StaticMixtureWorkSource(datasets, dict.fromkeys(names, 1), token_estimation=TokenEstimation())
).estimated_tokens()
starts = itertools.accumulate((estimate[name] for name in names[:-1]), initial=0)
pipeline = build(
    ScheduledMixtureWorkSource(
        datasets,
        MixtureSchedule(phases=[(round(s), lead(n)) for s, n in zip(starts, names)], unit="token"),
        exhausted_policy="redistribute",
        token_estimation=TokenEstimation(),
    )
)
```

Priming is cached, so the second pipeline reuses the first one's measurement as long as
the datasets, seed and tokenizer match.

The boundaries are approximate: a switch is planned from the mean estimated record cost, so
a phase can end a little before or after its dataset runs dry. If every dataset with a
positive weight runs dry before the next boundary, the next phase starts early. If a phase
ends with records left, they are read later only if the dataset keeps a positive weight,
like the trickle of 1 in `lead()`. With weight 0 instead, those records are leftovers:
pass `leftover_policy="drop"` to stop without them at the end of the schedule.

Near a boundary, the current mixture's mean estimated record cost determines how many
records each lane should draw. A boundary exactly one round away uses a full chunk.
If every lane draws its planned number of records, the next round switches
even when their estimated costs differ from the mean. If redistribution cuts any lane
short, the next round uses the tokens actually drawn to decide when to switch. Repeated
breakpoints within a constant normalized mixture keep the usual chunk size.

### A shuffled control

To measure what a curriculum's order is worth, compare it with a run that reads the same
records in no particular order. Build the control with the curriculum's arguments and
`order="shuffled"`:

```python
def pipeline(order):
    work_source = ScheduledMixtureWorkSource(
        datasets,
        schedule,
        exhausted_policy="redistribute",
        token_estimation=TokenEstimation(),
        order=order,
    )
    return build(work_source).options(canonical_replicas=64)

curriculum = pipeline("schedule")
control = pipeline("shuffled")
assert curriculum.planned_reads() == control.planned_reads()
```

The control reads exactly the records the curriculum reads, each once, whether the
curriculum reads every record or leaves some unread under `leftover_policy="drop"`. It
mixes them evenly over the whole run, in proportion to what the curriculum reads from each
dataset: estimated tokens with `token_estimation`, records without. Only the order differs.

Each dataset's order is fixed by the seed and the shuffle settings, whatever the mixture,
so the curriculum reads a prefix of every dataset. The control runs the schedule's
allocator over the whole run without reading any data, takes each prefix's length, and
reads those prefixes. The curriculum plans the same way, so both fail before their first
chunk if the schedule would fail, with the same error, and both log the same line:

```text
The schedule reads, with canonical_replicas=64: grade_1 9120 of 9120, grade_2 8840 of 9310, ...
```

`Pipeline.planned_reads()` returns those counts without training, so you can compare the
two arms before you launch. Each process plans once, before its first chunk. Planning takes
about a second per ten million records, or seven seconds with `token_estimation`, which
allocates record by record.

Keep everything except `order` the same: datasets, seed, shuffle settings, schedule,
`chunk_size`, tokenizer, and `canonical_replicas`. Where the schedule's rounds fall
depends on `canonical_replicas`, and so do the records it reads. It defaults to the
data-parallel degree, so the control requires it to be set explicitly: set it to the same
value in both runs. Ranks, workers, and runners can then differ. Every dataset needs
`exhausted_policy="redistribute"`.

Train both runs until the source ends. The two runs see the same documents but not the
same batches: packing groups them differently, so step counts can differ slightly. A run
that stops at a fixed step count cuts a different tail in each arm: the curriculum loses
the end of its last phase, the control an even slice of everything. If a step budget is
unavoidable, compare the runs by documents or tokens consumed rather than steps, and report
how much each one left unread.

A control's checkpoint always stores the records it reads, so a resume never plans again
and keeps them even if the estimates, the `chunk_size` or the `leftover_policy` would
change. Resuming a curriculum's checkpoint as a control, or the reverse, is rejected.

## Resuming, repetition, and stopping

- **Resuming.** Checkpoints store the schedule, and for a step plan the
  `global_batch_size`, `chunk_size`, and `canonical_replicas` it was compiled for. Before
  calling `restore`, rebuild the work source with the same schedule and settings; a missing
  or different schedule is rejected, and the error names what differs. `to_dict()` and
  `from_dict()` save and rebuild a schedule.
- **Repeating datasets.** With `exhausted_policy="repeat"`, each dataset must be large
  enough for the largest per-chunk share the schedule ever gives it, including shares it
  takes over from redistributing datasets that ran dry, and in token mode the share of
  records its token weight implies. For token-positioned schedules, each repeat dataset must be able to
  supply the records actually allocated to it in a chunk in one pass.
- **Stopping.** A dataset at weight 0 never finishes a pass or runs out. Under
  `stop_after_passes` (the default is 1), every dataset must finish, so a dataset may end
  at 0 only once it has completed its passes. With `stop` policies or `max_repeats`, at
  least one dataset that can stop the source must keep a positive final weight. The source
  checks this when it reaches its final mixture and raises if it would never stop. To end
  at weight 0 regardless, use `exhausted_policy="repeat"` and stop training by step count.
  `len()` is undefined for a scheduled source. For an uncapped repeat source, use the
  trainer's step count to decide when to stop.
