"""Gains of the models trained on training queries, split by whether a test query's relevant documents are also relevant
to a training query."""

import pickle

import numpy as np
from common import TASKS, H, J, V

pq = pickle.load(open(V / "out/perquery.pkl", "rb"))
for t in TASKS:
    Q = sorted(J(H / "data" / t / "queries.json")["heldout"])
    qr = J(H / "data" / t / "qrels.json")
    tr = {d for v in J(V / "data" / f"{t}.json")["qrels"].values() for d in v}
    f = np.array([np.mean([d in tr for d, v in qr[q].items() if v > 0]) for q in Q])
    docs = J(H / "data" / t / "docs.json")
    print(
        f"\n{t}: {len(tr)} of {len(docs)} documents are positives in training; unseen queries with none/all of their relevant documents among them: {(f == 0).sum()}/{(f == 1).sum()}"
    )
    for cfg in ("main", "mined"):
        for b in ("minilm", "bge", "qwen"):
            d = 100 * (pq[(cfg, b, "honest", t, 800, "unseen")] - pq[("main", b, "honest", t, 0, "unseen")])
            print(
                cfg,
                b,
                "gain, no shared document %.1f | all shared %.1f"
                % (
                    d[f == 0].mean() if (f == 0).any() else float("nan"),
                    d[f == 1].mean() if (f == 1).any() else float("nan"),
                ),
                "| arena %.1f"
                % (100 * (pq[(cfg, b, "honest", t, 800, "arena")] - pq[("main", b, "honest", t, 0, "arena")]).mean()),
            )
