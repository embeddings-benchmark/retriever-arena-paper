"""The benchmarks' own training queries (none equals a test query) and Natural Questions as general training data."""

import json
import re

from common import H, J, V
from datasets import load_dataset

n = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
for t, r in (("FiQA2018", "mteb/fiqa"), ("NFCorpus", "mteb/nfcorpus"), ("SciFact", "mteb/scifact")):
    q = {str(x["_id"]): x["text"] for x in load_dataset(r, "queries", split="queries")}
    docs = J(H / "data" / t / "docs.json")
    Q = J(H / "data" / t / "queries.json")
    test = set(Q["original"]) | set(Q["heldout"])
    tt = {n(q_) for s in ("original", "heldout", "deepseek") for q_ in Q[s].values()}
    g = {}
    for x in load_dataset(r, "default", split="train"):
        a, b = str(x["query-id"]), str(x["corpus-id"])
        if x["score"] > 0 and b in docs and not (a == b):
            g.setdefault(a, {})[b] = float(x["score"])
    k = {a: v for a, v in g.items() if a in q and a not in test and n(q[a]) not in tt}
    td = {
        d
        for s in ("original", "heldout")
        for a in Q[s]
        for d, v in J(H / "data" / t / "qrels.json")[a].items()
        if v > 0
    }
    print(
        t,
        "train queries",
        len(g),
        "kept",
        len(k),
        "positives/query",
        sum(map(len, k.values())) / len(k),
        "train positives that are also test positives",
        round(len({d for v in k.values() for d in v} & td) / len(td), 2),
    )
    (V / "data" / f"{t}.json").write_text(json.dumps({"queries": {a: q[a] for a in k}, "qrels": k}))
d = load_dataset("sentence-transformers/natural-questions", "pair", split="train")
print(d.column_names, len(d))
c = d.column_names
(V / "data" / "general.json").write_text(json.dumps([[a, b[:3000]] for a, b in zip(d[c[0]], d[c[1]])]))
