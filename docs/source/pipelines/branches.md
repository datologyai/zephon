# Branches

Many training mixtures hold more than one kind of record: plain documents next to chat
conversations, say, or text next to records that should pass through untouched. Each kind
needs its own preparation. A document is tokenized as a single string, a conversation
goes through a chat template and gets a loss mask, and the two may even want different
packing settings. `Pipeline.branch()` handles this inside a single `Pipeline`: it routes
each record to one of several branches by looking at its payload, runs that branch's
operators on the record, and then merges the branches back into one stream in input order.

**Routing records.** You give `branch()` a `by` function that names a branch for each
payload, and a `branches` mapping from each branch name to a function that adds the
branch's operators:

```{literalinclude} ../../../examples/guide/pipelines/branch_by_kind.py
:language: python
:caption: examples/guide/pipelines/branch_by_kind.py
```

Each branch function receives an empty `Branch` and returns it, with operators added
through the same builder methods that you would use on a `Pipeline`: `map_transform`,
`add_op`, `decode_text`, `tokenize`, `tokenize_chat`, and `expand_chat`, plus the packers
described below. A branch can hold a chain of these operators, which its records go
through in the order that they were added; the `chat` branch above expands each
conversation, then tokenizes each prefix. A function that returns the `Branch` without
adding anything, like `lambda b: b`, makes a passthrough branch, whose records go straight
to the merge as they were.

When `by` returns a name that is not one of the branches, the record goes to the `default`
branch. Without a `default`, an unknown name raises an error while the pipeline runs.
The `by` function runs in the workers of the operator before the branches, right after
that operator, so it must be deterministic and read only the payload. The process and Ray
runners send it to their workers with `cloudpickle`, as they do with operators, so a
lambda works.

**The merge keeps input order.** Records take different paths through the branches, and
some branches are slower than others, but the merge puts each record back where its input
was. The output of a branched pipeline is therefore the same as one chain of operators
that pick what to do for each record with an if/else:

```{literalinclude} ../../../examples/guide/pipelines/branch_if_else.py
:language: python
:caption: examples/guide/pipelines/branch_if_else.py
```

This holds for operators that change the number of records, too. A record that a branch
drops leaves nothing behind, and a record that a branch splits into several, like a
conversation that `expand_chat` turns into one record per prefix, gives all of them in its
place.

This order, like every order on this page, assumes the default `deterministic=True`. With
`Pipeline.options(deterministic=False)`, the merge still keeps input order within each
batch that the operator before the branches produced, but sends each batch out as soon as
every branch is done with it, so a later batch can come out ahead of an earlier one.

**Placement and `explain()`.** The operators of all branches run in one stage, so they
share one placement: if any branch operator asks for a placement, all of them take it, and
two different placements raise an error. The operator before the branches joins that stage
when its own placement is `"auto"`. One that asks for a different placement keeps a stage
of its own: it still runs `by` on its records and sends them on to the branches' stage,
where `explain()` lists `split{i}` first.
`explain()` numbers the `branch()` calls in a pipeline from 0. Call `i` routes records at
`split{i}` and merges them at `merge{i}`, and its operators show up as
`[split{i}.<branch>] <operator>`. For the pipeline in the packing example below,
`explain()` begins like this:

```text
Stage[0] place=local break='start' ops=['fetch@p4', 'split0(text, chat)', '[split0.text] tokenize@p4', '[split0.text] pack_flat@p1', '[split0.chat] tokenize_chat@p4', '[split0.chat] pack_sequences@p1', '[split0.chat] map_transform@p4', 'merge0']
Stage[1] place=local break='batch-inline' ops=['batch_replay_filter@p1', 'batch@p1']
```

Error messages about branch operators use the same names, such as
`op 'pack_sequences' in branch 'chat' of split0`.

**What a branch can hold.** Because the merge places every record by its input, a branch
operator must give the same output however the runner divides the branch's records into
batches. That leaves these rules:

- Branches hold record-local operators: each output comes from one input, in input order.
  All of the builder methods above qualify. An operator added with `add_op` qualifies when
  it preserves cursor order, does not depend on batch shape or keep serial state, and uses
  a `CountingAccumulator` or `PassthroughAccumulator`.
- A branch may also hold one packer, `pack_sequences` or `pack_flat`, with record-local
  operators before and after it.
- Nothing in a branch shuffles. A `Branch` has no `shuffle()` or `ensure_mixture()`, and a
  packer in a branch takes no `shuffle_strategy`, since the branch pushes records into it
  one at a time. Shuffle after the merge instead.
- `batch()` comes after the merge: the merge places single records, so a `Branch` has no
  `batch()`.
- One `branch()` cannot follow another directly. Add an operator after the first one, and
  that operator's output can be split again.

The planner checks these rules when the pipeline is compiled, and an error names the
operator, its branch, and the reason.

**Packing per branch.** A packer in a branch packs that branch's records alone, so every
pack holds one kind of record. That is the usual way to prepare mixed text and chat data:
pack documents with an algorithm that fills every sequence, pack conversations so that
they stay whole, and give the chat packs a loss mask. The operators after the packer run
on that branch's packs alone:

```{literalinclude} ../../../examples/guide/pipelines/branch_pack_by_kind.py
:language: python
:caption: examples/guide/pipelines/branch_pack_by_kind.py
```

Here, the `text` branch emits `pack_flat`'s fixed-length rows, and the `chat` branch uses
`pack_sequences` so that `join_conversations` can reach each conversation in a pack and
join their tokens, loss masks, and positions into one row. Every argument of the
[Packing](packing.md) page works in a branch, including `homogeneity`, except the shuffle.

Uncapped `wrap`, as in the `text` branch, emits only full rows. At each flush and at the
end of the stream it drops the tokens that do not fill one, and logs a warning that counts
them. Each branch packs on its own, so a branch whose records are rare can lose every
token that it received between two flushes. To keep that tail, cap the rows with
`max_sequences_per_bin` and pass a `pad_token_id`: capped `wrap` pads the tail to
`max_length` and emits it at the flush instead.

**Where packs go.** A packer holds records until it releases a pack, so a pack cannot go
out where its first record was. Instead, each pack goes out where the record whose arrival
released it was, and whatever the operators after the packer make of the pack goes out
there too. That record is often the one that filled the pack, but with `first_fit` or
`best_fit` it can be the next one: when all `num_bins` bins are open and a record fits in
none of them, one of them goes out to make room, and that pack, which does not hold the
new record, takes the new record's place. Say a lane's records arrive as `t1 c1 t2 c2 t3`,
where the `t` records are documents that the text branch packs two at a time and the `c`
records are conversations from another branch. The merged stream is `c1 [t1 t2] c2`: the
pack of `t1` and `t2` takes the place of `t2`, and `c1` does not wait for it. `t3` stays
in the packer until a later document releases its pack, or until a flush or the end of the
stream releases what the packer holds, unless the algorithm drops it there, as uncapped
`wrap` does. The packs that a flush releases go out before the flush, ahead of every
record after it. Where a pack goes depends on the records and the flushes alone, so the
output is the same whatever the batch sizes, the number of workers, or the runner.

**Packing per branch versus packing after the merge.** You could instead pack once, after
the merge, with `.branch(...).pack_flat(...)`. That packer sees every branch's records, so
a single pack can hold documents and conversations side by side, and the operators after
it see such mixed packs. Packing in each branch keeps every pack to one kind, lets each
kind use its own packing settings, and lets the operators after a packer, like the loss
mask above, apply to one kind only. The cost is the same as for `homogeneity`: each branch
keeps its own open packs, and each flush can produce a partial pack per branch. If each
kind of record lives in its own mixture component, `homogeneity="full"` on a packer after
the merge also keeps packs to one kind, though with one set of settings for all of them;
branches route on anything in the payload.

**Checkpoint and resume.** `checkpoint()` and `restore()` work for a branched pipeline as
for any other. With `deterministic=True`, and with `by`, the branches, and their settings
unchanged, the resumed run gives the same records, and the same packs, in the same
places. A packer in a branch regroups records like any packer, so a restore re-processes
the chunks since the most recent flush to rebuild what the packer held, and
`flush_every_k_chunks` bounds that work as described in
[Checkpointing and resuming](checkpointing_and_resuming.md).
