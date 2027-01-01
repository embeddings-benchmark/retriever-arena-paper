"""TREC DL: the pairs of models that NIST's grades separate, and how often the arena picks NIST's winner, for each year
and for both together, without a correction for testing many pairs and with Holm's (paired t-test, p < .05). Also the
pairs that only the arena separates, the largest gaps among the pairs on which the arena's own queries disagree with
NIST, and the models that the two rank most differently. Run after significant_pairs.py."""

import itertools
import json

import numpy as np
from scipy.stats import rankdata, ttest_rel
from scores import H, models, nist, point, real_q

arena = point["own"]
pairs = list(itertools.combinations(range(len(models)), 2))


def p_values(x):
    return np.array([ttest_rel(x[:, i], x[:, j]).pvalue for i, j in pairs])


def gaps(x):
    mean = x.mean(0)
    return np.array([mean[i] - mean[j] for i, j in pairs])


def holm(p):
    passed = np.zeros(len(p), bool)
    for r, k in enumerate(np.argsort(p)):
        if p[k] > 0.05 / (len(p) - r):
            break
        passed[k] = True
    return passed


for year, name in (("dl19", "2019"), ("dl20", "2020"), ("dl", "both")):
    q = np.array([x.startswith(year) for x in real_q])
    same = gaps(nist[q]) * gaps(arena[q]) > 0
    for test, passed in (("uncorrected", lambda p: p < 0.05), ("Holm", holm)):
        n, a = passed(p_values(nist[q])), passed(p_values(arena[q]))
        print(
            f"{name:5s} {q.sum():3d} queries  {test:12s} NIST separates {n.sum():3d}, arena picks NIST's winner on "
            f"{(n & same).sum():3d} | only the arena separates {(a & ~n).sum():3d}, NIST favours its winner on "
            f"{(a & ~n & same).sum():3d}"
        )

rows = [r for r in json.loads((H / "pair_gaps.json").read_text()) if r["holm"] and r["arena_generated_pointwise"] < 0]
print(
    f"synthetic queries: the other model on {len(rows)} NIST-decisive pairs, NIST's gap at most "
    f"{100 * max(r['nist_gap'] for r in rows):.1f} points, the arena's at most "
    f"{100 * max(-r['arena_generated_pointwise'] for r in rows):.1f}"
)
rank = {k: rankdata(-v.mean(0)) for k, v in (("NIST", nist), ("arena", arena), ("synthetic", point["gen"]))}
for i in np.argsort(-np.abs(rank["NIST"] - rank["arena"]))[:3]:
    print(f"{models[i]}: NIST {rank['NIST'][i]:.0f}, arena {rank['arena'][i]:.0f}")
print("first with synthetic queries:", models[int(np.argmin(rank["synthetic"]))], "| first for NIST:", models[int(np.argmin(rank["NIST"]))])
