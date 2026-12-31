"""Split-half reliability per task: how well a reference agrees with itself, against how well the arena agrees with it.

For each task (JEV-27B, pointwise, the task's 100 original queries) we split the queries at random into two halves,
rank the 28 models on each half, and take the Spearman correlation between
  labels vs. labels  the labels' nDCG@10 on one half against the labels on the other half,
  arena vs. arena        the arena's nDCG@10 on one half against the arena on the other half,
  arena vs. labels     the arena on one half against the labels on the other half (both directions, averaged).
Median over 1,000 splits. All three compare rankings from 50 queries each, so they are on the same footing: if
arena vs. labels is about as high as labels vs. labels, the labels cannot tell the arena apart from themselves, and the
gap to 1 is the labels' own noise. We also report the disattenuated correlation, arena-labels / sqrt(arena-arena x
labels-labels), the agreement expected if both had no sampling noise (capped at 1).

Writes tables/split_half.csv."""

import numpy as np
from scipy.stats import spearmanr

from common import JUDGE, TASKS, judged, ndcg, records, save_csv

R = records()
rng = np.random.default_rng(0)
rows = []
for task in TASKS:
    models, queries, top, grades, qrels = judged(R[(JUDGE, "pointwise", "original")][task])
    lab = np.array([[ndcg(top[m][q], qrels.get(q, {}), qrels.get(q, {}).values(), 10) for q in queries] for m in models])
    ours = np.array([[ndcg(top[m][q], grades[q], grades[q].values(), 10) for q in queries] for m in models])
    n = len(queries)
    ll, gg, gl = [], [], []
    for _ in range(1000):
        p = rng.permutation(n)
        a, b = p[: n // 2], p[n // 2:]
        la, lb, ga, gb = lab[:, a].mean(1), lab[:, b].mean(1), ours[:, a].mean(1), ours[:, b].mean(1)
        ll.append(spearmanr(la, lb)[0]), gg.append(spearmanr(ga, gb)[0])
        gl.append((spearmanr(ga, lb)[0] + spearmanr(gb, la)[0]) / 2)
    ll, gg, gl = (float(np.nanmedian(x)) for x in (ll, gg, gl))
    full = float(spearmanr(lab.mean(1), ours.mean(1))[0])
    dis = min(1.0, gl / np.sqrt(ll * gg)) if ll > 0 and gg > 0 else float("nan")
    rows.append({"task": task, "labels_vs_labels": ll, "arena_vs_arena": gg, "arena_vs_labels": gl,
                 "disattenuated": dis, "full_agreement": full})
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
save_csv("split_half", rows)
for k in ("labels_vs_labels", "arena_vs_arena", "arena_vs_labels", "disattenuated", "full_agreement"):
    v = np.array([r[k] for r in rows])
    print(f"{k:18s} mean {np.nanmean(v):.3f} median {np.nanmedian(v):.3f}")
print("tasks where arena is more stable than labels:", sum(r["arena_vs_arena"] > r["labels_vs_labels"] for r in rows))
print("tasks where arena-vs-labels >= labels-vs-labels:", sum(r["arena_vs_labels"] >= r["labels_vs_labels"] for r in rows))
