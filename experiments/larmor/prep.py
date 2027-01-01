"""LARMOR's input: the arena's synthetic queries, the 28 models' results and the fused top 100 per query."""

import collections
import glob
import json
import os

from retriever_arena import corpus as cm

G = os.environ["ARENA_RUNS_LOCAL"] + "/"
W = os.environ.get("LARMOR_DATA", "work")
os.makedirs(W, exist_ok=True)
T = [
    "FiQA2018",
    "BrightEarthScienceRetrieval",
    "BrightBiologyRetrieval",
    "HotpotQAHardNegatives",
    "FEVERHardNegatives",
    "ClimateFEVERHardNegatives",
]
Q = {}
for l in open(G + "tables/queries/queries.jsonl"):
    r = json.loads(l)
    if "DeepSeek-V4-Flash" in r["generator"]:
        Q.setdefault((r["task"], r["query_set"]), {})[r["qid"]] = (r["text"], r["seed_doc_ids"])
for t in T:
    sets = [k[1] for k in Q if k[0] == t]
    used = {
        json.loads(l)["query_set"] for l in open(G + f"tables/predictions/{t}.jsonl") if "DeepSeek-V4-Flash" in l[:400]
    }
    assert len(used) == 1, used
    qs = used.pop()
    q = Q[(t, qs)]
    corp = cm.load(t)
    runs = {}
    for d in sorted(glob.glob(G + f"predictions/{t}/*/{qs}-*/*_predictions.json")):
        m = d.split("/")[-3].split("@")[0]
        assert m not in runs
        j = json.load(open(d))
        while not all(k in j for k in q):
            j = next(v for kk, v in j.items() if kk != "mteb_model_meta" and isinstance(v, dict) and v)
        runs[m] = {k: [x for x, _ in sorted(j[k].items(), key=lambda z: -z[1])[:1000]] for k in q}
    print(t, qs[-30:], len(q), "queries", len(runs), "models", flush=True)
    assert len(runs) == 28 and len(q) == 100
    out = []
    for k, (text, seed) in q.items():
        f = collections.Counter()
        for r in runs.values():
            for i, x in enumerate(r[k]):
                f[x] += 1 / (61 + i)
        fused = [x for x, _ in f.most_common()]
        out.append(dict(qid=k, query=text, seed=seed, fused=fused[:1000], docs=[corp.docs[x] for x in fused[:100]]))
    json.dump(dict(items=out, runs=runs), open(f"{W}/{t}.in.json", "w"))
