"""Collect each task's documents, labels, queries and published grades in OVERFITTING_DATA/data."""

import glob
import json

from common import TASKS, WRITERS, H, J, R, pdir
from retriever_arena import corpus
from retriever_arena.run import sample_queries

for t in TASKS:
    c = corpus.load(t)
    d = H / "data" / t
    d.mkdir(exist_ok=True)
    pos = {q: x for q, x in c.queries.items() if any(v > 0 for v in c.qrels.get(q, {}).values())}
    s = sample_queries(pos, 100, 0)
    q = {"original": s, "heldout": {k: v for k, v in pos.items() if k not in s}}
    for w, n in WRITERS.items():
        f = [f for f in (R / "queries" / t).iterdir() if n in f.name]
        assert len(f) == 1
        q[w] = {x["qid"]: x["text"] for x in J(f[0])["queries"]}
    g = {}
    for f in glob.glob(str(R / "grades" / t / "autotrust_JEV-27B-*.jsonl")):
        rows = [json.loads(l) for l in open(f)]
        qs = rows[0]["query_set"]
        k = "original" if "-original-" in qs else next(k for k, n in WRITERS.items() if n in qs)
        assert k not in g
        g[k] = {}
        for r in rows:
            if r["parsed_ok"]:
                g[k].setdefault(r["qid"], {})[r["doc_id"]] = r["grade"]
    m = next((R / "predictions" / t).glob("sentence-transformers_all-MiniLM*"))
    pr = J(next(pdir(m, "original").glob("*.json")))["default"]["test"]
    assert set(pr) == set(s), "the original query sample differs"
    print(
        t,
        len(c.docs),
        {k: len(v) for k, v in q.items()},
        {k: sum(map(len, v.values())) for k, v in g.items()},
        "depth",
        len(next(iter(pr.values()))),
        "ignore_ids",
        c.ignore_identical_ids,
    )
    for n, o in dict(
        docs=c.docs,
        queries=q,
        qrels={k: v for k, v in c.qrels.items()},
        grades=g,
        meta=dict(ignore=c.ignore_identical_ids),
    ).items():
        (d / f"{n}.json").write_text(json.dumps(o))
    (d / "heldout.jsonl").write_text("".join(json.dumps({"id": k, "text": v}) + "\n" for k, v in q["heldout"].items()))
