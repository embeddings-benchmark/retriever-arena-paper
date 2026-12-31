"""TREC DL: on the model pairs whose NIST nDCG@10 differs significantly (paired t-test over the 97 queries,
p < .05; also with Holm correction), how often does the arena order the pair as NIST does? Schmidt et al. report
this test for RCP-nDCG."""

import itertools
import json

import numpy as np
from scipy.stats import ttest_rel
from scores import H, gen_q, models, nist, pairwise_board, point, real_q

boards = {
    "real pointwise": point["own"].mean(0),
    "real pairwise": pairwise_board("own", real_q),
    "generated pointwise": point["gen"].mean(0),
    "generated pairwise": pairwise_board("gen", gen_q),
}
pairs = list(itertools.combinations(range(len(models)), 2))
m = len(pairs)


def separated(scores):
    """p-value of every pair of models (paired t-test over the queries), and which pairs pass Holm's correction"""
    p = np.array([ttest_rel(scores[:, i], scores[:, j]).pvalue for i, j in pairs])
    holm = np.zeros(m, bool)
    for r, k in enumerate(np.argsort(p)):
        if p[k] > 0.05 / (m - r):
            break
        holm[k] = True
    return p, holm


p, holm = separated(nist)
arena_p, arena_holm = separated(point["own"])
sig = {"p<.05": p < 0.05, "Holm": holm}
out = {}
for name, b in boards.items():
    for s, mask in sig.items():
        idx = [k for k in range(m) if mask[k]]
        agree = [
            np.sign(nist.mean(0)[pairs[k][0]] - nist.mean(0)[pairs[k][1]]) == np.sign(b[pairs[k][0]] - b[pairs[k][1]])
            for k in idx
        ]
        wrong = [f"{models[pairs[k][0]]} vs {models[pairs[k][1]]}" for k, a in zip(idx, agree) if not a]
        out[f"{name} {s}"] = dict(pairs=len(idx), same_order=int(sum(agree)), reversed=wrong)
        print(f"{name:20} {s:6} {sum(agree)}/{len(idx)}", wrong[:4])
(H / "significant_pairs.json").write_text(json.dumps(out, indent=1))

# every pair, oriented so NIST's winner comes first: both score gaps, and which of the two separates it
nb = nist.mean(0)
rows = []
for k, (i, j) in enumerate(pairs):
    a, b = (i, j) if nb[i] >= nb[j] else (j, i)
    rows.append(
        dict(
            first=models[a],
            second=models[b],
            nist_gap=float(nb[a] - nb[b]),
            p=float(p[k]),
            holm=bool(holm[k]),
            **{f"arena_{n.replace(' ', '_')}": float(bd[a] - bd[b]) for n, bd in boards.items()},
            arena_p=float(arena_p[k]),
            arena_holm=bool(arena_holm[k]),
        )
    )
(H / "pair_gaps.json").write_text(json.dumps(rows, indent=1))
print("wrote pair_gaps.json", len(rows))
