"""GPU time to judge one task for 28 models, for RCP-nDCG and for the arena, on the same queries and documents (each
task's original queries, the union of the models' top 10) and on H100 GPUs.

RCP-nDCG: the authors' recipe with gpt-oss-120b on two GPUs, its active judging time over the tournament and rubric steps
(data/rcp/cost.csv). The arena: JEV-27B on one GPU with 32 concurrent requests (data/rcp/arena_cost.csv, made by
experiments/rcp/time_judge.py)."""

import numpy as np
import pandas as pd

from common import DATA

rcp = pd.read_csv(DATA / "rcp" / "cost.csv").set_index("task")
arena = pd.read_csv(DATA / "rcp" / "arena_cost.csv").set_index("task")
tasks = [t for t in rcp.index if t in arena.index]
hours = {
    "RCP-nDCG": (rcp.judge_seconds * rcp.replicas * rcp.gpus_per_replica / 3600).loc[tasks],
    "Arena": (arena.seconds / 3600).loc[tasks],
}
for name, h in hours.items():
    q1, q3 = np.percentile(h, [25, 75])
    print(f"{name:9s} median {60 * h.median():.0f} GPU-minutes per task (quartiles {60 * q1:.0f}, {60 * q3:.0f}), "
          f"{h.sum():.1f} GPU-hours for {len(h)} tasks")
print(f"ratio of the medians {hours['RCP-nDCG'].median() / hours['Arena'].median():.0f}")
