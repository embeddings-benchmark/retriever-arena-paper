"""How the arena and the labels compare on each task, and how missing labels explain where they differ.

On the original queries (JEV-27B, pointwise, the published grades), for every task:
  relevant_per_query  median number of documents labelled relevant per query
  relevant_in_top10   share of the models' top 10 documents that are labelled relevant
  first_result        agreement with the labels when the arena grades only each model's first document (every other
                      result gets grade 0, and the ideal list stays the one from all grades)
and, joined from per_task.csv and split_half.csv, the other columns of the paper's table. Writes
tables/label_diagnostics.csv. Then the four tasks that the paper looks at, FEVER, Touche-2020, Climate-FEVER and
ArguAna, and Pony's most common label.

Needs tables/per_task.csv and tables/split_half.csv (per_task_data.py, split_half.py)."""

import csv
from collections import Counter

import numpy as np

from common import JUDGE, TABLES, TASKS, agreement, judged, ndcg, records, save_csv

R = records()[(JUDGE, "pointwise", "original")]


def table(name):
    return list(csv.DictReader(open(TABLES / f"{name}.csv")))


def scores(models, queries, top, grades):
    """Each model's mean nDCG@10 under these grades; the ideal list comes from all the grades of a query."""
    return {m: np.mean([ndcg(top[m][q], grades[q], grades[q].values(), 10) for q in queries]) for m in models}


def ideal(grades):
    """The DCG of the ten best grades."""
    return sum(g / np.log2(i + 2) for i, g in enumerate(sorted(grades.values(), reverse=True)[:10]))


per_task = {r["task"]: r for r in table("per_task")}
halves = {r["task"]: r for r in table("split_half")}
first, rows = {}, []
for t in TASKS:
    models, queries, top, grades, qrels = judged(R[t])
    relevant = {q: {d for d, v in qrels[q].items() if v > 0} for q in queries}
    first[t] = agreement({m: np.mean([grades[q].get(top[m][q][0], 0) / ideal(grades[q]) for q in queries]) for m in models}, t)
    rows.append({
        "task": t,
        "original": float(per_task[t]["original"]),
        "synthetic": float(per_task[t]["generated"]),
        "relevant_per_query": float(np.median([len(relevant[q]) for q in queries])),
        "relevant_in_top10": float(np.mean([d in relevant[q] for m in models for q in queries for d in top[m][q]])),
        "stability_labels": float(halves[t]["labels_vs_labels"]),
        "stability_arena": float(halves[t]["arena_vs_arena"]),
        "first_result": first[t],
        "labelled_results": float(per_task[t]["unlabelled_flat"]),
    })
rows.sort(key=lambda r: r["synthetic"])
save_csv("label_diagnostics", rows)
for r in rows:
    print(f"{r['task']:36s}", *(f"{v:7.3f}" for k, v in r.items() if k != "task"))
print(f"{'median':36s}", *(f"{np.median([r[k] for r in rows]):7.3f}" for k in rows[0] if k != "task"))

print("\nFEVER")
t = "FEVERHardNegatives"
_, queries, _, _, qrels = judged(R[t])
print("queries with one labelled page:", sum(sum(v > 0 for v in qrels[q].values()) == 1 for q in queries), "of", len(queries))
print(f"agreement {float(per_task[t]['original']):.2f}, grading only the first result {first[t]:.2f}")

print("\nTouche-2020")
t = "Touche2020Retrieval.v3"
models, queries, top, grades, qrels = judged(R[t])
missing = [np.mean([d not in qrels[q] for q in queries for d in top[m][q]]) for m in models]
print(f"top 10 never assessed, median model: {np.median(missing):.0%}")
print(f"agreement {float(per_task[t]['original']):.2f}, and {float(per_task[t]['unlabelled_flat']):.2f} when documents never assessed get grade 0")

print("\nClimate-FEVER")
t = "ClimateFEVERHardNegatives"
models, queries, top, grades, qrels = judged(R[t])
print(f"grade 0 for every result without a label: {float(per_task[t]['unlabelled_flat']):.3f}")
same = round(np.mean([v for q in queries for d, v in grades[q].items() if qrels[q].get(d, 0) > 0]), 1)
g = {q: {d: same if qrels[q].get(d, 0) > 0 else v for d, v in grades[q].items()} for q in queries}
print(f"their mean grade, {same}, for every labelled page: {agreement(scores(models, queries, top, g), t):.2f}")

print("\nArguAna")
t = "ArguAna"
models, queries, top, grades, qrels = judged(R[t])


def debate(d):
    """test-health-hdond-pro02a is a point of the debate test-health-hdond."""
    return d.rsplit("-", 1)[0]


def other_points(q, d):
    """A point of the query's own debate, from either side, that is not the labelled reply."""
    return debate(d) == debate(q) and not qrels[q].get(d, 0) > 0


elsewhere = np.mean([g for q in queries for d, g in grades[q].items() if debate(d) != debate(q)])
g = {q: {d: elsewhere if other_points(q, d) else v for d, v in grades[q].items()} for q in queries}
print(f"mean grade of arguments from other debates {elsewhere:.2f}")
print(f"other points of the same debate graded like these: {float(per_task[t]['original']):.2f} to "
      f"{agreement(scores(models, queries, top, g), t):.2f}")

print("\nPony")
_, queries, _, _, qrels = judged(R["BrightPonyRetrieval"])
page, n = Counter(d for q in queries for d, v in qrels[q].items() if v > 0).most_common(1)[0]
print(f"{page} is labelled relevant for {n} of {len(queries)} queries")
