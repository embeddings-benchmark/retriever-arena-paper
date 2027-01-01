"""Numbers in the paper's text that no table or figure script prints: the length of the queries, how much each way of
judging reads, and how the tasks of the human study were chosen. Needs data/query_overlap.csv (query_overlap.py)."""
import csv

import numpy as np

from common import DATA, GENERATOR, JUDGE, TASKS, agreement, judged, ratings, records

R = records()
pointwise, pairwise = R[(JUDGE, "pointwise", GENERATOR)], R[(JUDGE, "pairwise", GENERATOR)]

rows = list(csv.DictReader(open(DATA / "query_overlap.csv")))
ours = [float(r["generated_words"]) for r in rows]
original = [float(r["original_words"]) for r in rows]
longer = [r["task"] for r, a, b in zip(rows, original, ours) if a >= 3 * b]
print(f"mean length of a task's synthetic queries: {min(ours):.0f} to {max(ours):.0f} words, median {np.median(ours):.0f}; "
      f"original: {min(original):.0f} to {max(original):.0f}")
print(f"original queries at least 3 times as long: {len(longer)} tasks, {sum(t.startswith('Bright') for t in longer)} from BRIGHT")

pool = np.mean([len(g) for t in TASKS for g in judged(pointwise[t])[3].values()])
queries = sum(r["config"]["n_queries"] for r in pairwise.values())
pairs = {r["config"]["pairs_per_query"] for r in pairwise.values()}
assert len(pairs) == 1, pairs
(pairs,) = pairs
print(f"pointwise reads {pool:.0f} documents per query; pairwise compares {pairs} pairs in both orders, "
      f"{pairs * 2 * 20:,} documents, {pairs * 2 * 20 / pool:.1f} times as many")
print(f"pairwise comparisons: {queries * pairs:,}")

# the tasks that a non-expert cannot judge, and those whose labels mark something other than an answer
SET_ASIDE = """BrightAopsRetrieval BrightLeetcodeRetrieval BrightPonyRetrieval BrightTheoremQATheoremsRetrieval
BrightTheoremQAQuestionsRetrieval AppsRetrieval BrightStackoverflowRetrieval BrightRoboticsRetrieval
CQADupstackUnixRetrieval AILACasedocs CUREv1 TRECCOVID NFCorpus SciFact FinQARetrieval SCIDOCS ArguAna
Touche2020Retrieval.v3""".split()
assert not set(SET_ASIDE) - set(TASKS), set(SET_ASIDE) - set(TASKS)
mean = {t: np.mean([agreement(ratings(R[(JUDGE, "pointwise", q)][t]), t) for q in (GENERATOR, "original")])
        for t in TASKS if t not in SET_ASIDE}
print("agreement with the labels on the tasks left for the human study (it covers the first and last three):")
for t in sorted(mean, key=mean.get, reverse=True):
    print(f"  {mean[t]:.2f}  {t}")
