"""The 28 models' scores on TREC DL: NIST's labels, and the arena's grades and pairwise verdicts, per query."""

import glob
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from retriever_arena.rank import _ratings, ndcg_per_query  # noqa: E402

H = Path(__file__).resolve().parent
C = H / "cache"

qrels = defaultdict(dict)
for line in open(H / "data" / "qrels.jsonl"):
    r = json.loads(line)
    qrels[r["query_id"]][r["doc_id"]] = r["score"]

folders = sorted(glob.glob(str(C / "predictions" / "corpus" / "*@*")))
models = [Path(f).name.split("@")[0] for f in folders]


def top10(folder, kind):
    (f,) = glob.glob(f"{folder}/local_corpus_*-{kind}-*/corpus_predictions.json")
    run = json.load(open(f))["default"]["test"]
    return {q: [d for d, _ in sorted(s.items(), key=lambda x: -x[1])[:10]] for q, s in run.items()}


own = {m: top10(f, "own") for m, f in zip(models, folders)}
gen = {m: top10(f, "deepseek") for m, f in zip(models, folders)}
real_q = sorted(qrels)
gen_q = sorted(next(iter(gen.values())))


def nist_ndcg(docs, rel):
    ideal = sorted(rel.values(), reverse=True)[:10]
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    return sum(rel.get(d, 0) / np.log2(i + 2) for i, d in enumerate(docs)) / idcg if idcg else 0.0


nist = np.array([[nist_ndcg(own[m][q], qrels[q]) for m in models] for q in real_q])  # queries x models

grades, verdicts = defaultdict(dict), defaultdict(list)
for f in glob.glob(str(C / "grades" / "*" / "*.jsonl")):
    for line in open(f):
        g = json.loads(line)
        grades["own" if "-own-" in g["query_set"] else "gen"][(g["qid"], g["doc_id"])] = g["grade"]
for f in glob.glob(str(C / "verdicts" / "*" / "*.jsonl")):
    for line in open(f):
        v = json.loads(line)
        if v.get("judge") == "autotrust/JEV-27B":
            verdicts["own" if "-own-" in v["query_set"] else "gen"].append(
                SimpleNamespace(
                    qid=v["qid"],
                    model_a=v["model_a"].replace("/", "_"),
                    model_b=v["model_b"].replace("/", "_"),
                    score_a=v["score_a"],
                )
            )


def pointwise_table(arm, lists, qids):
    by_q = defaultdict(dict)
    for (q, d), g in grades[arm].items():
        by_q[q][d] = g
    return np.array([[ndcg_per_query(lists[m][q], by_q[q], list(by_q[q].values()), 10) for m in models] for q in qids])


point = {"own": pointwise_table("own", own, real_q), "gen": pointwise_table("gen", gen, gen_q)}
vq = {arm: defaultdict(list) for arm in verdicts}
for arm, vs in verdicts.items():
    for v in vs:
        vq[arm][v.qid].append(v)


def pairwise_board(arm, qids):
    return _ratings([v for q in qids for v in vq[arm].get(q, [])], models, warn=False)
