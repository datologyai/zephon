"""Interpolate the mixture linearly over optimizer steps."""

from zephon.work import PiecewiseLinearSchedule, StepMixturePlan

# Code goes linearly from 20% to 60% over the first 8,192 steps, then holds.
plan = StepMixturePlan(
    schedules={
        "code": PiecewiseLinearSchedule([(0, 0.2), (8_192, 0.6)]),
        "web": PiecewiseLinearSchedule([(0, 0.8), (8_192, 0.4)]),
    },
    total_steps=80_000,
)
