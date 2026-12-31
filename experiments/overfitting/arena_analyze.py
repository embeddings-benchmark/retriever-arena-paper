"""Gains and ranks of arena_train.py's models on every query set. Writes out/all.csv."""

import numpy as np
import pandas as pd
from common import BASES, SETS, TASKS, H, J, R, pdir, qset, roster
from mteb._evaluators.retrieval_metrics import calculate_retrieval_scores as crs
from retriever_arena.rank import ndcg_per_query

top = lambda v: sorted(v, key=v.get, reverse=True)[:10]
C = J(H / "out" / "fresh_copies.json")
PR = {p.stem: J(p) for p in (H / "preds").glob("*.json")}
rows = []
perq = {}
for t in TASKS:
    d = H / "data" / t
    qr = J(d / "qrels.json")
    g = J(d / "grades.json")
    new = J(H / "grades" / f"{t}.json")
    ig = J(d / "meta.json")["ignore"]
    fg = J(H / "grades" / f"fresh-{t}.json")
    s0 = {x for q in J(next((R / "queries" / t).glob("*DeepSeek*")))["queries"] for x in q["seed_doc_ids"]}
    Q = qset(t)
    print(
        t,
        "fresh queries",
        len(Q),
        "sharing a source document with the first set:",
        sum(bool(s0 & set(q["seed_doc_ids"])) for q in Q),
    )
    ro = {s: {} for s in SETS}
    for m in (R / "predictions" / t).iterdir():
        for s in SETS:
            ro[s][m.name.split("@")[0]] = {
                q: {x: y for x, y in v.items() if not (ig and x == q)}
                for q, v in J(next(pdir(m, s).glob("*.json")))["default"]["test"].items()
            }
    ro["fresh"], ro["heldout"] = roster(t, "fresh"), roster(t, "heldout")
    assert len(ro["fresh"]) == len(ro["heldout"]) == 28

    def label(l, s):
        r = crs({q: l[q] for q in PR["bge"][t][s]}, {q: qr[q] for q in PR["bge"][t][s]}, [10]).all_scores
        return np.array([r[q]["ndcg_cut_10"] for q in sorted(PR["bge"][t][s])])

    lab = {s: {k: label(v, s) for k, v in ro[s].items()} for s in ("original", "heldout")}
    for n in PR:
        if n in BASES:
            continue
        b, kind, tt = n.split("-", 2)
        slug = BASES[b][0].replace("/", "_")
        for how, s in [("labels", "original"), ("labels", "heldout"), *[("arena", s) for s in [*SETS, "fresh"]]]:
            x, y = (C[n][t], C[b][t]) if s == "fresh" else (PR[n][t][s], PR[b][t][s])
            if how == "labels":
                A, B, O = label(x, s), label(y, s), lab[s]
            else:
                qs = sorted(ro[s]["mteb_baseline-bm25s"])
                G = {}
                for q in qs:
                    if s == "fresh":
                        G[q] = {z: fg[q][z] for l in [*(v[q] for v in ro[s].values()), x[q], y[q]] for z in top(l)}
                    else:
                        G[q] = {**g[s][q], **{z: new[s][q][z] for l in (x, y) for z in top(l[q]) if z not in g[s][q]}}
                f = lambda l: np.array([ndcg_per_query(top(l[q]), G[q], list(G[q].values()), 10) for q in qs])
                A, B, O = f(x), f(y), {k: f(v) for k, v in ro[s].items()}
            others = [v.mean() for k, v in O.items() if k != slug]
            rk = lambda z: 1 + sum(o > z.mean() for o in others)
            df = A - B
            perq[(n, t, how, s)] = df
            rg = np.random.default_rng(0)
            bt = [df[rg.integers(0, len(df), len(df))].mean() * 100 for _ in range(2000)]
            rows.append(
                dict(
                    base=b,
                    trained_on=kind,
                    trained=tt,
                    task=t,
                    how=how,
                    queries=s,
                    before=100 * B.mean(),
                    after=100 * A.mean(),
                    gain=100 * df.mean(),
                    lo=np.percentile(bt, 2.5),
                    hi=np.percentile(bt, 97.5),
                    r0=rk(B),
                    r1=rk(A),
                    cached=100 * O[slug].mean(),
                )
            )
D = pd.DataFrame(rows)
D.to_csv(H / "out" / "all.csv", index=False)
pd.set_option("display.width", 220, "display.max_rows", 500)
print("largest gap between our base and the published one:", (D.before - D.cached).abs().max().round(2))
S = D[D.task == D.trained]
print(
    S.assign(q=S.how + ":" + S.queries, v=[f"{a:.0f}→{b:.0f} ({g:+.1f})" for a, b, g in zip(S.r0, S.r1, S.gain)])
    .pivot(index=["trained_on", "base", "trained"], columns="q", values="v")
    .to_string()
)
print(
    S[S.queries.isin(["fresh", "heldout", "original", "deepseek"])]
    .round(1)
    .drop(columns=["task", "cached"])
    .to_string(index=False)
)
X = D[D.task != D.trained]
print("other corpora")
print(
    X.groupby(["trained_on", "how", "queries"])
    .agg(
        gain=("gain", "mean"),
        climb=("r0", lambda z: (z - X.loc[z.index, "r1"]).mean()),
        best=("r0", lambda z: (z - X.loc[z.index, "r1"]).max()),
    )
    .round(2)
)
print("mean on the corpus trained on")
print(
    S.groupby(["trained_on", "how", "queries"])
    .agg(gain=("gain", "mean"), lo=("gain", "min"), hi=("gain", "max"), r0=("r0", "mean"), r1=("r1", "mean"))
    .round(1)
)
