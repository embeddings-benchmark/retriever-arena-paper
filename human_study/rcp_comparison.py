"""RCP-nDCG on the study's original queries, next to the arena and the labels (pre-registration entry of 2026-12-25)."""

import collections, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import analyze as A

H = Path(__file__).resolve().parent
G = A.GYM
g = {}
for t in A.TASKS:
    for r in pd.read_parquet(Path(os.environ["ARENA_RUNS_LOCAL"]) / f"paper/rcp/{t}/thetas.parquet").itertuples():
        g[(t, str(r.query_id), str(r.doc_id))] = r.gain
items, mg, rating, clarity = A.load(H / "ratings")
qs = [
    q
    for q in A.question_scores(items, mg, rating, dict(drop=set(), binary=False, exp=False, models=None))
    if q["item"]["arm"] == "original"
]
for q in qs:
    i = q["item"]
    q["rcp"] = {d: g[(i["task"], i["qid"], d)] for d in q["human"]}
    q["sc"]["rcp"] = A.ndcg(q["lists"], q["rcp"])
rng = lambda: np.random.default_rng(20261225)
c = lambda f, th=0.05, Q=qs: A.count(Q, f, th)
S = lambda f, **k: A.fmt(A.boot_ratio(*c(f, **k), rng()))
ag = lambda m: lambda s, a, b: None if not (s("human") and s(m)) else s(m) == s("human")


def diff(m1, m2, th=0.05, f1=None, f2=None):
    x = [np.array(v, float) for v in (*c(f1 or ag(m1), th), *c(f2 or ag(m2), th))]
    ix = rng().integers(0, len(qs), (10000, len(qs)))
    d = 100 * (x[0][ix].sum(1) / x[1][ix].sum(1) - x[2][ix].sum(1) / x[3][ix].sum(1))
    return f"{100 * (x[0].sum() / x[1].sum() - x[2].sum() / x[3].sum()):+.1f} [{np.percentile(d, 2.5):+.1f}, {np.percentile(d, 97.5):+.1f}]"


print(len(qs), "queries")
for th in (0.05, 0.02, 0.10):
    print(
        "threshold",
        th,
        *(f"| {m}: {S(ag(m), th=th)}" for m in (G, "rcp", "labels")),
        "| arena-rcp",
        diff(G, "rcp", th),
        "| rcp-labels",
        diff("rcp", "labels", th),
    )
al = lambda m: lambda s, a, b: None if not (s("human") and s(G) and s("rcp")) else s(m) == s("human")
print("(1) all decide: arena", S(al(G)), "| rcp", S(al("rcp")), "| diff", diff(0, 0, f1=al(G), f2=al("rcp")))
dis = lambda m1, m2: (
    lambda s, a, b: None if not (s("human") and s(m1) and s(m2)) or s(m1) == s(m2) else s(m1) == s("human")
)
one = lambda s, a, b: None if not s("human") or (s(G) == s("human")) == (s("rcp") == s("human")) else s(G) == s("human")
print("(2) arena vs rcp, sided with arena:", S(dis(G, "rcp")), "| exactly one, arena:", S(one))
print("(3) rcp vs labels, sided with rcp:", S(dis("rcp", "labels")), "| arena vs labels:", S(dis(G, "labels")))
for t in A.TASKS:
    Q = [q for q in qs if q["item"]["task"] == t]
    print("(4)", t, *(f"{m} {S(ag(m), Q=Q)} |" for m in (G, "rcp", "labels")))
r = np.random.default_rng(20261207)  # the seed of analyze.py
sep = 0
ok = dict.fromkeys((G, "rcp", "labels"), 0)
loss = collections.defaultdict(list)
for t in A.TASKS:
    ho = A.gaps(qs, t, "original", "human", r, n=10_000)
    ps = [p for p in ho if ho[p][1]]
    sep += len(ps)
    rows = [q for q in qs if q["item"]["task"] == t]
    mean = lambda k: {m: np.mean([q["sc"][k][m] for q in rows]) for m in rows[0]["lists"]}
    hm = mean("human")
    for m in ok:
        gm = A.gaps(qs, t, "original", m, np.random.default_rng(0))  # only the sign of the gap is used
        ok[m] += sum(np.sign(gm[p][0]) == np.sign(ho[p][0]) for p in ps)
        s = mean(m)
        loss[m].append(round(100 * (max(hm.values()) - hm[max(s, key=s.get)]), 1))
print("(5) separated pairs", sep, ok)
D = [
    (q["human"][d] >= 2, mg[q["item"]["item_id"]][d][G], q["rcp"][d], mg[q["item"]["item_id"]][d]["labels"])
    for q in qs
    for d in q["human"]
]
print(
    "(6) AUC",
    *(
        f"{n} {A.auc([x[k] for x in D if x[0]], [x[k] for x in D if not x[0]]):.3f}"
        for n, k in (("arena", 1), ("rcp", 2), ("labels", 3))
    ),
)
print("(7) loss", {m: (round(float(np.mean(v)), 2), v) for m, v in loss.items()})

# what ../analysis/plot_rcp.py draws
found = {n: A.boot_ratio(*c(ag(m)), rng()) for n, m in (("Labels", "labels"), ("RCP-nDCG", "rcp"), ("Arena", G))}
found = {n: {k: float(v[k]) for k in ("est", "lo", "hi")} for n, v in found.items()}
(H.parent / "tables" / "rcp_human_study.json").write_text(json.dumps(found, indent=1) + "\n")
