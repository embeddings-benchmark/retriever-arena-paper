"""Score and rank of every checkpoint among the 28 models, in place of its original version. Writes OVERFITTING_DATA/v2/out/scores.csv."""

import numpy as np
import pandas as pd
from common import TASKS, H, J, R, V, pdir, roster
from mteb._evaluators.retrieval_metrics import calculate_retrieval_scores as crs
from retriever_arena.rank import ndcg_per_query

SL = {
    "minilm": "sentence-transformers_all-MiniLM-L6-v2",
    "bge": "BAAI_bge-base-en-v1.5",
    "qwen": "Qwen_Qwen3-Embedding-0.6B",
}
top = lambda v: sorted(v, key=v.get, reverse=True)[:10]
rows = []
pq = {}
files = [(p, *p.stem.split("@")) for p in (V / "preds").glob("*.json")]
for t in TASKS:
    d = H / "data" / t
    qr = J(d / "qrels.json")
    ig = J(d / "meta.json")["ignore"]
    old = J(H / "grades" / f"fresh-{t}.json")
    new = J(V / "grades" / f"{t}.json")
    ro = {"fresh": roster(t, "fresh"), "heldout": roster(t, "heldout"), "original": {}}
    for m in (R / "predictions" / t).iterdir():
        ro["original"][m.name.split("@")[0]] = {
            q: {x: y for x, y in v.items() if not (ig and x == q)}
            for q, v in J(next(pdir(m, "original").glob("*.json")))["default"]["test"].items()
        }
    qs = {s: sorted(ro[s][SL["bge"]]) for s in ro}
    lab = lambda l, s: (lambda r: np.array([r[q]["ndcg_cut_10"] for q in qs[s]]))(
        crs({q: l[q] for q in qs[s]}, {q: qr[q] for q in qs[s]}, [10]).all_scores
    )
    pool = {q: {z: old[q][z] for v in ro["fresh"].values() for z in top(v[q])} for q in qs["fresh"]}
    L = {s: {k: lab(v, s).mean() for k, v in ro[s].items()} for s in ("original", "heldout")}
    for p, n, step in files:
        o = J(p)
        if t not in o:
            continue
        o = o[t]
        b = n.replace("mined-", "").split("-")[0]
        arm = n.replace("mined-", "").split("-")[1]
        cfg = "mined" if n.startswith("mined") else "main"
        G = {
            q: {**pool[q], **{z: (old[q][z] if z in old[q] else new[q][z]) for z in top(o["fresh"][q])}}
            for q in qs["fresh"]
        }
        f = lambda l: np.array([ndcg_per_query(top(l[q]), G[q], list(G[q].values()), 10) for q in qs["fresh"]])
        S = {"leaked": lab(o["original"], "original"), "unseen": lab(o["heldout"], "heldout"), "arena": f(o["fresh"])}
        O = {"leaked": L["original"], "unseen": L["heldout"], "arena": {k: f(v).mean() for k, v in ro["fresh"].items()}}
        for s, x in S.items():
            pq[(cfg, b, arm, t, int(step), s)] = x
            rows.append(
                dict(
                    cfg=cfg,
                    base=b,
                    arm=arm,
                    task=t,
                    step=int(step),
                    score=s,
                    ndcg=100 * x.mean(),
                    rank=1 + sum(v > x.mean() for k, v in O[s].items() if k != SL[b]),
                    cached=100 * O[s][SL[b]],
                )
            )
D = pd.DataFrame(rows)
D.to_csv(V / "out" / "scores.csv", index=False)
import pickle

pickle.dump(pq, open(V / "out" / "perquery.pkl", "wb"))
