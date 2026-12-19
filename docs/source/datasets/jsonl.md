# JSONL

**What is it?** [JSONL](https://jsonlines.org/) is a simple text-based format where each
line in a shard contains a [JSON](https://www.json.org/) payload. Its virtues are its
simplicity and interoperability; it's easy for both humans and computers to read, edit,
and write using widely available tools.

By convention, each line of a JSONL file uses the same schema for the JSON records, but
nothing in the JSONL format explicitly enforces this convention. It is possible to read
and process JSONL files where different lines in the same file have different schemas, but
any downstream processing code must be prepared to handle the different record structures
correctly.

**What is it good for?** In the context of model training, JSONL datasets are most often
used for small-to-medium sized text datasets, including richer structures like
conversations or reasoning traces. In these settings, the option to examine a sample
quickly and easily is more important than the raw performance of reading samples from
disk.

**What is it bad for?** Because each line is a variable-length JSON record, random access
to individual samples is not straightforward in JSONL. This is why, for large-scale
training, we generally prefer binary shard formats. They tend to require less overhead to
find and parse individual records.

**How does Zephon collect dataset metadata?** In Zephon terms, a JSONL Dataset is a
directory or object-storage prefix containing a collection of `*.jsonl` files. JSONL does
not have a standard index structure that can be used for doing fast shard counts. This is
usually acceptable for JSONL datasets that are used during training given their modest
size, but it does mean that doing metadata discovery for larger JSONL datasets is
comparatively expensive, if no `index.json` is supplied. In this case, when the Dataset is
constructed, Zephon scans the location, lists the `.jsonl` files, and reads each file to
count its non-blank lines (without parsing the JSON payloads). Providing an `index.json`
built with `python -m zephon.build_index jsonl <path>` avoids this discovery scan.

**Reading JSONL in Zephon**

```{literalinclude} ../../../examples/guide/datasets/jsonl_dataset.py
:language: python
:caption: examples/guide/datasets/jsonl_dataset.py
```

**Caching reads.** When reading a shard, Zephon lazily builds an in-memory byte-offset
index up to the highest requested row so repeated and random reads seek directly to the
requested records instead of rescanning from the start of the file.

Zephon retains up to 256 JSONL line-offset indices in memory per fetch replica, separate
from the on-disk shard cache. You can adjust this limit through the pipeline's
`io_options` (zero disables retention):

```python
pipeline.options(io_options={"metadata_cache_entries": 256})
```

Each cached index stores one end offset per indexed record: 4 bytes per record (`uint32`)
for uncompressed shards under 4 GiB and 8 bytes per record (`uint64`) for shards 4 GiB or
larger, plus Python `array` growth headroom. With the default 256 entries and 1M records
per shard, retained offsets use roughly 1 GiB per fetch replica (or ~2 GiB for 4 GiB+
shards). Lower `metadata_cache_entries` when training with many fetch replicas or JSONL
shards containing millions of records.
