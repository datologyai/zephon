"""Drive the mixture from a schedule measured in chunk rounds."""

from zephon import Pipeline
from zephon.io import Dataset
from zephon.work import MixtureSchedule, ScheduledMixtureWorkSource

code = Dataset.from_path("code", "s3://my-bucket/corpora/code")
web = Dataset.from_path("web", "s3://my-bucket/corpora/web")

# The step plan's switch at step 8,192, in chunk rounds: 128 records x 8 lanes
# is 32 steps of 32 records per round, so it lands on round 256.
schedule = MixtureSchedule(
    phases=[
        (0, {"code": 2, "web": 8}),
        (256, {"code": 8, "web": 2}),
    ]
)

work_source = ScheduledMixtureWorkSource(
    datasets=[code, web], schedule=schedule, chunk_size=128, seed=42
)
pipeline = Pipeline(work_source).batch(4).options(canonical_replicas=8)
