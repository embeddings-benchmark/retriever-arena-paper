"""TREC DL: how closely the arena's leaderboard of the 28 models matches the NIST experts' leaderboard, with 95% intervals.

Per query: each model's NIST nDCG@10 (graded labels, linear gain as trec_eval) on the 97 real queries; the arena's
pointwise nDCG@10 over JEV-27B grades (as retriever_arena.rank.rate_pointwise), and the arena's pairwise verdicts (Bradley-Terry
as retriever_arena.rank.rate). Kendall tau and Spearman between the two leaderboards; intervals resample queries (1,000 draws).
On the real queries one resample is shared by NIST and Arena, as both score the same queries; on the generated queries
the two query sets are resampled independently. Reference: NIST's own ranking on the DL19 queries against the DL20
queries. Writes final_results.json."""

import json

import numpy as np
from scipy.stats import kendalltau, spearmanr
from scores import H, gen_q, models, nist, pairwise_board, point, real_q

B, RNG = 1000, np.random.default_rng(0)


def stats(a, b):
    return kendalltau(a, b).statistic, spearmanr(a, b).statistic


def interval(xs):
    return [round(float(np.percentile(xs, 2.5)), 3), round(float(np.percentile(xs, 97.5)), 3)]


out = {}
nist_board = nist.mean(0)
for arm, qids in (("own", real_q), ("gen", gen_q)):
    for judging in ("pointwise", "pairwise"):
        board = point[arm].mean(0) if judging == "pointwise" else pairwise_board(arm, qids)
        tau, rho = stats(nist_board, board)
        taus, rhos = [], []
        for _ in range(B):
            ri = RNG.integers(0, len(real_q), len(real_q))
            gi = ri if arm == "own" else RNG.integers(0, len(qids), len(qids))
            nb = nist[ri].mean(0)
            gb = point[arm][gi].mean(0) if judging == "pointwise" else pairwise_board(arm, [qids[i] for i in gi])
            t, r = stats(nb, gb)
            taus.append(t), rhos.append(r)
        pairs = (1 + tau) / 2
        key = f"{'real' if arm == 'own' else 'generated'} {judging}"
        out[key] = dict(
            kendall=round(tau, 3),
            kendall_ci=interval(taus),
            spearman=round(rho, 3),
            spearman_ci=interval(rhos),
            pairs_in_same_order=round(pairs, 3),
        )
        print(f"{key:20} tau {tau:.2f} {interval(taus)}  rho {rho:.2f} {interval(rhos)}  same order {pairs:.0%}")

d19 = [i for i, q in enumerate(real_q) if q.startswith("dl19")]
d20 = [i for i, q in enumerate(real_q) if q.startswith("dl20")]
tau = kendalltau(nist[d19].mean(0), nist[d20].mean(0)).statistic
taus = [
    kendalltau(nist[RNG.choice(d19, len(d19))].mean(0), nist[RNG.choice(d20, len(d20))].mean(0)).statistic
    for _ in range(B)
]
out["NIST DL19 vs NIST DL20"] = dict(
    kendall=round(tau, 3), kendall_ci=interval(taus), pairs_in_same_order=round((1 + tau) / 2, 3)
)
print(f"{'NIST 19 vs 20':20} tau {tau:.2f} {interval(taus)}  same order {(1 + tau) / 2:.0%}")
out["n_models"], out["n_real_queries"], out["n_generated_queries"] = len(models), len(real_q), len(gen_q)
(H / "final_results.json").write_text(json.dumps(out, indent=1))
