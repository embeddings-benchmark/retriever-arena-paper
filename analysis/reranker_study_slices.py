"""The reranker study of Schmidt et al. by kind of contest, by size of the gap and by reranker (the paper's appendix).

  - contests that the study sampled as disagreements between RCP-nDCG and the labels, against the others
  - contests where a method scores the two lists at least .10 of nDCG@5 apart
  - contests without the three zerank models, which were trained on LLM preferences

As in reranker_study.py: contests with a majority verdict where the method picks a list."""

import json

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from common import DATA
from reranker_study import REPO, REVISION, clustered_rate, side

contests = pd.read_parquet(hf_hub_download(REPO, "human_study/contests.parquet", repo_type="dataset", revision=REVISION))
judge = pd.DataFrame([json.loads(line) for name in ("jev27b_contests.jsonl", "jev27b_arguana6.jsonl", "jev27bvl_vidore.jsonl")
                      for line in open(DATA / "reranker_study" / name)])
d = contests.merge(judge, on="contest_id")
cluster = (d.suite + "|" + d.dataset + "|" + d.query_id.astype(str)).to_numpy()
verdict = d.human_verdict.to_numpy()
decided = np.isin(verdict, ["A", "B"])
gap = {"Arena": (d.pointwise_a - d.pointwise_b).to_numpy(), "Labels": d.d_ndcg_shown.to_numpy()}
pick = {"Arena": side(gap["Arena"]), "Labels": d.ndcg_winner_shown.to_numpy()}
disagree = d.is_signflip.to_numpy(bool)
preference = (d.system_a.str.contains("zerank") | d.system_b.str.contains("zerank")).to_numpy()


def rate(name, inside):
    m = decided & inside & np.isin(pick[name], ["A", "B"])
    p, low, high = clustered_rate(pick[name][m] == verdict[m], cluster[m])
    return f"{name} {p:.0%} [{low:.0%}, {high:.0%}] of {m.sum()}"


for title, inside in (("sampled as disagreements", disagree), ("other contests", ~disagree),
                      ("without the zerank models", ~preference)):
    print(f"{title}: {rate('Arena', inside)}, {rate('Labels', inside)}")
print("gap of at least .10:", ", ".join(rate(name, np.abs(gap[name]) >= .10) for name in gap))
right = {name: decided & (pick[name] == verdict) for name in pick}
for title, inside in (("all contests", np.ones(len(d), bool)), ("without the zerank models", ~preference)):
    one = inside & (right["Arena"] != right["Labels"])
    print(f"{title}, only one of the two matches the annotators: {one.sum()}, the arena in {right['Arena'][one].mean():.0%}")
