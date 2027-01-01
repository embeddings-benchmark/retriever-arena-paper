"""Where the arena places BM25, over the 28 tasks, on original and on synthetic queries (JEV-27B, pointwise).

Prints how many places lower than in the labels' ranking the arena puts BM25, and BM25's distance from a line through
the other 27 models, in points of the labels' nDCG@10 (negative: the arena places BM25 too low). The line is fitted
both ways, as they can differ where the two rankings disagree. Means over tasks with 95% bootstrap intervals."""

import numpy as np
from scipy.stats import rankdata

from common import GENERATOR, JUDGE, TASKS, labels, mean_ci, ratings, records

R = records()
for queries in ("original", GENERATOR):
    found = {"places lower": [], "line for the arena's score": [], "line for the labels' score": []}
    for t in TASKS:
        score, truth = ratings(R[(JUDGE, "pointwise", queries)][t]), labels(t)
        models = sorted(truth)
        bm25 = models.index("mteb/baseline-bm25s")
        arena, label = np.array([score[m] for m in models]), 100 * np.array([truth[m] for m in models])
        others = np.arange(len(models)) != bm25
        found["places lower"].append(rankdata(-arena)[bm25] - rankdata(-label)[bm25])
        slope, start = np.polyfit(label[others], arena[others], 1)
        found["line for the arena's score"].append((arena[bm25] - start) / slope - label[bm25])
        slope, start = np.polyfit(arena[others], label[others], 1)
        found["line for the labels' score"].append(slope * arena[bm25] + start - label[bm25])
    for name, values in found.items():
        mean, low, high = mean_ci(values)
        print(f"{queries} queries, {name}: {mean:+.1f} [{low:+.1f}, {high:+.1f}]")
