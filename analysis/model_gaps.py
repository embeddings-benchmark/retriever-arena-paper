"""The two models that move most between MTEB's overall ranking and the arena's, Harrier and Yuan, and why.

Prints their ranks under the labels and under every judge, how often both move the same way when the queries or the
tasks are resampled, how much of Harrier's lead comes from results without a label (on the original queries), and the
ranking when every result without a label gets grade 0. JEV-27B, pointwise, unless another judge is named."""

import numpy as np
from scipy.stats import rankdata, spearmanr

from common import GENERATOR, JUDGE, TASKS, judged, labels, ndcg, ratings, records

HARRIER, YUAN = "microsoft/harrier-oss-v1-0.6b", "IEITYuan/Yuan-embedding-2.0-en"
R = records()
MODELS = sorted(labels(TASKS[0]))
H, Y = MODELS.index(HARRIER), MODELS.index(YUAN)


def ranks(scores):
    return rankdata(-np.asarray(scores))


truth = np.array([[labels(t)[m] for m in MODELS] for t in TASKS])
by_labels = ranks(truth.mean(0))
print(f"labels: Harrier {by_labels[H]:.0f}, Yuan {by_labels[Y]:.0f}")
for judge, judging, queries in sorted(R):
    if judging == "pointwise" and queries == GENERATOR:
        r = ranks(np.mean([[ratings(R[(judge, judging, queries)][t])[m] for m in MODELS] for t in TASKS], axis=0))
        print(f"{judge}: Harrier {r[H]:.0f}, Yuan {r[Y]:.0f}")

per_query = []  # one array per task: queries x models, synthetic queries
for t in TASKS:
    _, queries, top, grades, _ = judged(R[(JUDGE, "pointwise", GENERATOR)][t])
    per_query.append(np.array([[ndcg(top[m][q], grades[q], grades[q].values(), 10) for m in MODELS] for q in queries]))
means = np.array([x.mean(0) for x in per_query])
rng = np.random.default_rng(0)
moves = {"queries": [], "tasks": []}
for _ in range(2000):
    r = ranks(np.mean([x[rng.integers(0, len(x), len(x))].mean(0) for x in per_query], axis=0))
    moves["queries"].append(r[H] < by_labels[H] and r[Y] > by_labels[Y])
    pick = rng.integers(0, len(TASKS), len(TASKS))
    r, reference = ranks(means[pick].mean(0)), ranks(truth[pick].mean(0))
    moves["tasks"].append(r[H] < reference[H] and r[Y] > reference[Y])
for name, moved in moves.items():
    print(f"{name} resampled: Harrier ranks higher and Yuan lower than under the labels in {np.mean(moved):.1%} of 2,000 draws")

# a model's score is a sum over its results, so the gap between two models splits into labelled and unlabelled results
lead, from_unlabelled, higher, zeroed = [], [], 0, []
for t in TASKS:
    _, queries, top, grades, qrels = judged(R[(JUDGE, "pointwise", "original")][t])
    parts = {m: [] for m in (HARRIER, YUAN)}
    unlabelled = {m: [] for m in parts}
    for q in queries:
        ideal = sum(g / np.log2(i + 2) for i, g in enumerate(sorted(grades[q].values(), reverse=True)[:10]))
        for m in parts:
            gains = [(grades[q].get(d, 0) / np.log2(i + 2), qrels[q].get(d, 0) > 0) for i, d in enumerate(top[m][q])]
            parts[m].append([sum(g for g, known in gains if known is flag) / ideal if ideal else 0 for flag in (True, False)])
            unlabelled[m] += [grades[q].get(d, 0) for d in top[m][q] if not qrels[q].get(d, 0) > 0]
    gap = 100 * (np.mean(parts[HARRIER], axis=0) - np.mean(parts[YUAN], axis=0))
    lead.append(gap.sum()), from_unlabelled.append(gap[1])
    higher += np.mean(unlabelled[HARRIER]) > np.mean(unlabelled[YUAN])
    known = {q: {d: g if qrels[q].get(d, 0) > 0 else 0 for d, g in grades[q].items()} for q in queries}
    zeroed.append([np.mean([ndcg(top[m][q], known[q], known[q].values(), 10) for q in queries]) for m in MODELS])
print(f"original queries: Harrier leads Yuan by {np.mean(lead):.1f} points, {np.mean(from_unlabelled):.1f} of them from "
      f"results without a label, which the judge grades higher for Harrier on {higher} of {len(TASKS)} tasks")
r = ranks(np.mean(zeroed, axis=0))
print(f"grade 0 for every result without a label: Harrier {r[H]:.0f}, Yuan {r[Y]:.0f}, correlation with the labels' "
      f"overall ranking {spearmanr(r, by_labels)[0]:.3f}")
