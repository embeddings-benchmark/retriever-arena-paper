"""Score the models with LARMOR from the files of flan.py or jev.py.

    python score.py out TASK ...         # FLAN-T5-XXL
    python score.py jev-short TASK ...   # JEV-27B

QFJ: nDCG@10 with a query's source documents and the documents judged highly relevant as relevant. QFR: average overlap
with the setwise reference list. LARMOR fuses the two rankings of the models by reciprocal rank (k = 60). `--models`
limits the comparison to these models."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("LARMOR_DATA", "work"))


def average_overlap(a, b):
    """Rank-biased overlap with p = 1, to the depth of the shorter list (the default of the rbo package)."""
    seen_a, seen_b, overlap, total = set(), set(), 0, 0.0
    depth = min(len(a), len(b))
    for i, (x, y) in enumerate(zip(a, b), 1):
        overlap += 1 if x == y else (x in seen_b) + (y in seen_a)
        seen_a.add(x)
        seen_b.add(y)
        total += overlap / i
    return total / depth


def ndcg(docs, relevant, k=10):
    gain = sum(1 / np.log2(i + 2) for i, d in enumerate(docs[:k]) if d in relevant)
    return gain / sum(1 / np.log2(i + 2) for i in range(min(k, len(relevant))))


def scores(task, suffix, models=None):
    data = json.loads((DATA / f"{task}.in.json").read_text())
    judged = json.loads((DATA / f"{task}.{suffix}.json").read_text())
    runs = {m.replace("_", "/", 1): run for m, run in data["runs"].items()}
    models = sorted(models or runs)
    qfj, qfr = {m: [] for m in models}, {m: [] for m in models}
    for item, labels, top in zip(data["items"], judged["labels"], judged["top"]):
        fused = item["fused"]
        relevant = set(item["seed"]) | {d for d, x in zip(fused, labels) if x.lower() == "highly relevant"}
        reference = [fused[i] for i in top]
        reference += [d for d in fused[:100] if d not in set(reference)]
        for m in models:
            qfj[m].append(ndcg(runs[m][item["qid"]], relevant))
            qfr[m].append(average_overlap(reference, runs[m][item["qid"]]))
    qfj = {m: float(np.mean(v)) for m, v in qfj.items()}
    qfr = {m: float(np.mean(v)) for m, v in qfr.items()}

    def ranks(s):
        return {m: i for i, m in enumerate(sorted(models, key=lambda m: -s[m]), 1)}

    a, b = ranks(qfj), ranks(qfr)
    # ties between fused ranks go to the higher QFJ score
    return {m: 1 / (60 + a[m]) + 1 / (60 + b[m]) + 1e-9 * qfj[m] for m in models}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("suffix", choices=["out", "jev-short", "jev-long"])
    p.add_argument("tasks", nargs="+")
    p.add_argument("--models", nargs="+")
    args = p.parse_args()
    for t in args.tasks:
        s = scores(t, args.suffix, args.models)
        print(t, "best:", ", ".join(sorted(s, key=lambda m: -s[m])[:3]))
