"""Change the mixture at predetermined optimizer steps."""

from zephon import Pipeline
from zephon.io import Dataset
from zephon.work import ScheduledMixtureWorkSource, StepMixturePlan

code = Dataset.from_path("code", "s3://my-bucket/corpora/code")
web = Dataset.from_path("web", "s3://my-bucket/corpora/web")

# Mostly web for the first 8,192 steps, then mostly code. Weights are relative.
plan = StepMixturePlan(
    phases=[
        (0, {"code": 2, "web": 8}),
        (8_192, {"code": 8, "web": 2}),
    ],
    total_steps=80_000,
)

work_source = ScheduledMixtureWorkSource(
    datasets=[code, web], schedule=plan, chunk_size=128, seed=42
)
# Records per optimizer step across all data-parallel ranks.
pipeline = (
    Pipeline(work_source).batch(4).options(canonical_replicas=8, global_batch_size=32)
)
