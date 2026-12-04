"""Translate a multi-stream distributed Mosaic Streaming job to Zephon."""

import torch

from zephon import Pipeline
from zephon.io import CacheOptions, Dataset, StoreOptions
from zephon.work import MixtureSpec, StaticMixtureWorkSource

# Each Stream(remote=...) becomes a Dataset pointing at the same MDS directory.
code = Dataset.from_path("code", "s3://my-bucket/mds/code", fmt="mds")
web = Dataset.from_path("web", "s3://my-bucket/mds/web", fmt="mds")

# Stream proportions, seed, and shuffling move onto the WorkSource.
work_source = StaticMixtureWorkSource(
    datasets=[code, web],
    mixture=MixtureSpec({"code": 0.25, "web": 0.75}),
    seed=42,
    shuffle_within_shard=True,
    shuffle_block_size="auto",
)

# __getitem__ becomes explicit operators; cache and topology move to options().
pipeline = (
    Pipeline(work_source)
    .tokenize(tokenizer_id="gpt2", field="text", parallelism=8)
    .pack_flat(max_length=2049, algorithm="wrap")
    .batch(microbatch_size=32)
    .options(
        io_options=StoreOptions(
            cache=CacheOptions(
                enabled=True,
                root="/mnt/nvme/zephon-cache",
                limit_bytes=512 << 30,
            ),
        ),
        # num_canonical_nodes=8 becomes 8 lanes. Omitting dp_degree/dp_group_id
        # defaults them to world_size/global_rank (pure data parallelism).
        canonical_replicas=8,
        world_size=torch.distributed.get_world_size(),
        global_rank=torch.distributed.get_rank(),
        aggregate_store="torch://",
        run_id="pretrain-1b-2026-11-09",
        mtp_mode=True,
    )
)
