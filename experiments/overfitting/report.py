"""The numbers of Section 6 and its appendix table, from analyze.py's output."""

import pickle

import numpy as np
import pandas as pd
from common import V

D = pd.read_csv(V / "out/scores.csv")
pq = pickle.load(open(V / "out/perquery.pkl", "rb"))
pd.set_option("display.width", 200)
z = D[D.step == 0]
print(
    "base vs the published run, largest gap",
    (z.ndcg - z.cached).abs().groupby([z.base, z.score]).max().round(2).to_dict(),
)
b = z.drop_duplicates(["base", "task", "score"]).set_index(["base", "task", "score"])[["ndcg", "rank"]]
D = D.join(b.rename(columns={"ndcg": "n0", "rank": "r0"}), on=["base", "task", "score"])
D["gain"] = D.ndcg - D.n0
D["climb"] = D.r0 - D["rank"]
base = {(k[1], k[3], k[5]): v for k, v in pq.items() if k[4] == 0}


def ci(cfg, arm, s, step=800):
    P = [(m, t) for m in ("minilm", "bge", "qwen") for t in ("FiQA2018", "NFCorpus", "SciFact")]
    rg = np.random.default_rng(0)
    df = [pq[(cfg, m, arm, t, step, s)] - base[(m, t, s)] for m, t in P]
    o = []
    for _ in range(2000):
        o.append(np.mean([(lambda x: x[rg.integers(0, len(x), len(x))].mean())(df[i]) for i in rg.integers(0, 9, 9)]))
    return "%.1f [%.1f, %.1f]" % (100 * np.mean([x.mean() for x in df]), *np.percentile(np.array(o) * 100, [2.5, 97.5]))


for cfg, arm in (("main", "leaked"), ("main", "honest"), ("main", "general"), ("mined", "leaked"), ("mined", "honest")):
    x = D[(D.cfg == cfg) & (D.arm == arm)]
    print("\n==", cfg, arm, "step 800 gain:", {s: ci(cfg, arm, s) for s in ("leaked", "unseen", "arena")})
    print(x.pivot_table(index="step", columns="score", values=["gain", "rank"]).round(1))
    e = x[x.step == 800]
    print(
        e.assign(v=[f"{a:.0f}→{c:.0f} ({g:+.1f})" for a, c, g in zip(e.r0, e["rank"], e.gain)])
        .pivot(index=["base", "task"], columns="score", values="v")
        .to_string()
    )
W = (
    D[D.step > 0]
    .pivot_table(index=["cfg", "arm", "base", "task", "step"], columns="score", values="gain")
    .reset_index()
)
for cfg in ("main", "mined"):
    w = W[W.cfg == cfg] if cfg == "mined" else W[W.cfg == "main"]
    print(
        cfg,
        "all checkpoints: r(unseen,leaderboard)",
        round(w.unseen.corr(w.leaked), 2),
        "r(unseen,arena)",
        round(w.unseen.corr(w.arena), 2),
        len(w),
    )
