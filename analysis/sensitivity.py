"""Sensitivity, as Figure 6a of Schmidt et al.: the share of the 378 pairs of our 28 models that a metric separates on
a task (paired t-test over the task's queries, p < .05; also with Holm's correction over the task's 378 pairs), with the labels' nDCG@10 and with the arena's (JEV-27B,
pointwise grades), both on the task's 100 original queries. Mean over the tasks of each suite.

Separating more pairs is not by itself being right: Section 5 tests whether the arena's choices match people's.
Writes tables/sensitivity.csv (set RECOMPUTE=1 to rebuild it) and figures/sensitivity.pdf."""

import csv
import itertools
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_rel

from common import JUDGE, TABLES, TASKS, judged, ndcg, records, save_csv
from plots import OURS, GRAY, INK, paper_style, save

SUITES = {"MTEB": ["ArguAna", "ClimateFEVERHardNegatives", "CQADupstackGamingRetrieval", "CQADupstackUnixRetrieval",
                   "FEVERHardNegatives", "FiQA2018", "HotpotQAHardNegatives", "SCIDOCS", "TRECCOVID",
                   "Touche2020Retrieval.v3"]}
SUITES["BRIGHT"] = [t for t in TASKS if t.startswith("Bright")]
SUITES["Other"] = [t for t in TASKS if t not in SUITES["MTEB"] + SUITES["BRIGHT"]]
assert sorted(sum(SUITES.values(), [])) == sorted(TASKS)


def label_ndcg(docs, rel, k=10):
    """nDCG@k with the task's labels as gains (as MTEB, graded labels as linear gains)."""
    return ndcg(docs, rel, rel.values(), k)


def holm(p, alpha=.05):
    """Share of the tests that stay significant after Holm's correction over all of a task's pairs."""
    n, rejected = len(p), 0
    for k, v in enumerate(np.sort(p)):
        if v > alpha / (n - k):
            break
        rejected += 1
    return rejected / n


R = None if os.path.exists(TABLES / "sensitivity.csv") and not os.environ.get("RECOMPUTE") else records()
rows = [] if R else [{k: (v if k == "task" else float(v)) for k, v in r.items()}
                     for r in csv.DictReader(open(TABLES / "sensitivity.csv"))]
for task in TASKS if R else []:
    models, queries, top, grades, qrels = judged(R[(JUDGE, "pointwise", "original")][task])
    lab = np.array([[label_ndcg(top[m][q], qrels.get(q, {})) for q in queries] for m in models])
    ours = np.array([[ndcg(top[m][q], grades[q], grades[q].values(), 10) for q in queries] for m in models])
    row = {"task": task, "queries": len(queries)}
    for name, s in (("labels", lab), ("ours", ours)):
        p = np.array([ttest_rel(s[i], s[j]).pvalue if np.any(s[i] != s[j]) else 1.0
                      for i, j in itertools.combinations(range(len(models)), 2)])
        row[name] = 100 * float(np.mean(p < .05))
        row[name + "_holm"] = 100 * holm(p)
    rows.append(row)
    print(row, flush=True)
if R:
    save_csv("sensitivity", rows)
for suffix in ("", "_holm"):
    print(f"p < .05{' (Holm)' if suffix else ''}: labels {np.mean([r['labels' + suffix] for r in rows]):.1f}%, "
          f"arena {np.mean([r['ours' + suffix] for r in rows]):.1f}%, the arena separates more on",
          sum(r["ours" + suffix] > r["labels" + suffix] for r in rows), "of", len(rows), "tasks;",
          "BRIGHT", " ".join(f"{np.mean([r[n + suffix] for r in rows if r['task'].startswith('Bright')]):.1f}"
                             for n in ("labels", "ours")))

paper_style()
by = {r["task"]: r for r in rows}
groups = [("MTEB (10 tasks)", SUITES["MTEB"]), ("BRIGHT (12 tasks)", SUITES["BRIGHT"]),
          ("Other domains (6 tasks)", SUITES["Other"]), ("All 28 tasks", TASKS)]
fig, ax = plt.subplots(figsize=(3.05, 2.1), layout="constrained")
y = np.array([0, 1, 2, 3.25])   # the average stands apart from the groups
for k, (name, color) in enumerate((("labels", GRAY), ("ours", OURS))):
    vals = [np.mean([by[t][name] for t in tasks]) for _, tasks in groups]
    ax.barh(y + (k - .5) * .4, vals, height=.38, color=color, label="Labels" if name == "labels" else "Arena")
    for yi, v in zip(y, vals):
        ax.text(v + 1.5, yi + (k - .5) * .4, f"{v:.0f}%", va="center", fontsize=9, fontweight="bold", color=OURS if k else INK)
ax.set_yticks(y, [g for g, _ in groups], fontsize=8.5)
ax.get_yticklabels()[-1].set_fontweight("bold")
ax.tick_params(axis="y", length=0)
ax.invert_yaxis()
ax.set_xlim(0, 100), ax.set_xticks([0, 25, 50, 75, 100])
ax.tick_params(axis="x", labelsize=8.5)
ax.set_xlabel("Model pairs separated (%)", fontsize=9)
fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", fontsize=9, ncol=2, handlelength=1)
save(fig, "sensitivity")
