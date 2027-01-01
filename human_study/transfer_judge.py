"""Selection with synthetic queries, judged by annotators on original queries (exploratory, entry of 2026-12-30: method x judge)."""

import os, sys, json, collections, numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, __file__.rsplit("/", 1)[0])
sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/../analysis")
import analyze as A, common as C

T = A.TASKS
ROOT = os.environ["ARENA_RUNS_LOCAL"] + "/tables/"
items, mg, rating, _ = A.load(sys.argv[1])
qs = A.question_scores(items, mg, rating, dict(drop=set(), binary=False, exp=False, models=None))
M = sorted(qs[0]["lists"])
rec = C.records()
keys = [k for k in rec if k[0] == "JEV-27B" and k[2] == "DeepSeek-V4-Flash"]
print(keys)
R = rec[next(k for k in keys if k[1] == "pointwise")]


def match(d, m):
    if m in d:
        return d[m]
    c = [k for k in d if k.split("/")[-1].split("@")[0] == m.split("/")[-1]]
    assert len(c) == 1, (m, list(d)[:3])
    return d[c[0]]


src = collections.defaultdict(dict)
qrows = [json.loads(l) for l in open(ROOT + "queries/queries.jsonl")]
print("query fields", list(qrows[0]))
sf = next(k for k in qrows[0] if "doc" in k and "chars" not in k)
for r in qrows:
    src[(r["task"], r["query_set"])][r["qid"]] = r[sf]
W = os.environ["LARMOR_DATA"] + "/"


def ao(a, b):  # rbo 0.1.3 with its default p = 1: average overlap to the depth of the shorter list
    k = min(len(a), len(b))
    sa, sb = set(), set()
    o = 0
    s = 0
    for d in range(k):
        x, y = a[d], b[d]
        o += 1 if x == y else (x in sb) + (y in sa)
        sa.add(x)
        sb.add(y)
        s += o / (d + 1)
    return s / k


def nd(ds, rel):
    return sum(1 / np.log2(i + 2) for i, x in enumerate(ds[:10]) if x in rel) / sum(
        1 / np.log2(i + 2) for i in range(min(10, len(rel)))
    )


def larmor(t, suffix="out"):
    D = json.load(open(W + t + ".in.json"))
    O = json.load(open(W + t + f".{suffix}.json"))
    R = {k.replace("_", "/", 1): v for k, v in D["runs"].items()}
    out = {k: {m: [] for m in M} for k in ("Q", "QF", "QFJ", "QFR")}
    hr = []
    for q, (it, lab, top) in enumerate(zip(D["items"], O["labels"], O["top"])):
        seed = set(it["seed"])
        h = [l.lower() == "highly relevant" for l in lab]
        hr.append(np.mean(h))
        rel = seed | {d for d, x in zip(it["fused"], h) if x}
        ref = [it["fused"][i] for i in top]
        ref += [d for d in it["fused"][:100] if d not in set(ref)]
        for m in M:
            r = match(R, m)[it["qid"]]
            out["Q"][m].append(nd(r, seed))
            out["QF"][m].append(ao(it["fused"], r))
            out["QFJ"][m].append(nd(r, rel))
            out["QFR"][m].append(ao(ref, r))
    out = {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in out.items()}
    rk = lambda s: {m: i + 1 for i, m in enumerate(sorted(M, key=lambda m: -s[m]))}
    a, b = rk(out["QFJ"]), rk(out["QFR"])
    out["LARMOR"] = {m: 1 / (60 + a[m]) + 1 / (60 + b[m]) + 1e-9 * out["QFJ"][m] for m in M}
    print(
        t, "judged highly relevant %.2f" % np.mean(hr), "judge s", round(O["judge_s"]), "rerank s", round(O["rerank_s"])
    )
    return out


def flan_arena(t):
    D = json.load(open(W + t + ".in.json"))
    O = json.load(open(W + t + ".out.json"))
    P = json.load(open(W + t + ".pool.json"))
    R = {k.replace("_", "/", 1): v for k, v in D["runs"].items()}
    out = {m: [] for m in M}
    G = lambda l: {"highly relevant": 2, "somewhat relevant": 1}.get(l.strip().lower(), 0)
    w = 1 / np.log2(np.arange(10) + 2)
    for it, lab in zip(D["items"], O["labels"]):
        q = it["qid"]
        pool = {d for r in R.values() for d in r[q][:10]}
        g = {d: G(l) for d, l in zip(it["fused"], lab) if d in pool}
        g.update({d: G(l) for d, l in P.get(q, {}).items()})
        assert set(g) == pool
        idl = sorted(g.values(), reverse=True)[:10]
        idc = (np.array(idl) * w[: len(idl)]).sum()
        for m in M:
            x = [g[d] for d in match(R, m)[q][:10]]
            out[m].append((np.array(x) * w[: len(x)]).sum() / idc if idc else 0.0)
    return {m: float(np.mean(v)) for m, v in out.items()}


S = {}
for t in T:
    L_ = larmor(t)
    J1 = larmor(t, "jev-short")
    J2 = larmor(t, "jev-long")
    S[t] = {
        "arena": {m: match(C.ratings(R[t]), m) for m in M},
        "labels": {m: match(C.labels(t), m) for m in M},
        "overall": {m: float(m == A.QWEN) for m in M},
        **{"LARMOR" + ("" if k == "LARMOR" else "-" + k): v for k, v in L_.items()},
        **{
            f"{k} JEV {n}": v
            for n, o in (("short", J1), ("long", J2))
            for k, v in o.items()
            if k in ("QFJ", "QFR", "LARMOR")
        },
        "arena FLAN": flan_arena(t),
    }
H = {
    t: np.array(
        [[q["sc"]["human"][m] for m in M] for q in qs if q["item"]["task"] == t and q["item"]["arm"] == "original"]
    )
    for t in T
}
K = (
    ["arena", "arena FLAN", "LARMOR", "LARMOR-QFJ", "LARMOR-QFR"]
    + [f"{k} JEV {n}" for n in ("short", "long") for k in ("LARMOR", "QFJ", "QFR")]
    + ["labels", "overall"]
)
pick = {k: [max(range(8), key=lambda i: S[t][k][M[i]]) for t in T] for k in K}


def loss(H):
    mu = [H[t].mean(0) for t in T]
    o = {k: [100 * (mu[i].max() - mu[i][pick[k][i]]) for i in range(6)] for k in K}
    o["random"] = [100 * (x.max() - x.mean()) for x in mu]
    return o


L = loss(H)
rng = np.random.default_rng(20261222)
B = [
    {k: np.mean(v) for k, v in loss({t: H[t][rng.integers(0, len(H[t]), len(H[t]))] for t in T}).items()}
    for _ in range(10000)
]
for k, v in L.items():
    d = [b[k] - b["arena"] for b in B]
    rho = [spearmanr(H[t].mean(0), [S[t][k][m] for m in M])[0] for t in T] if k not in ("overall", "random") else []
    print(
        f"{k:16s} best on {sum(x < 1e-9 for x in v)}/6 mean {np.mean(v):.1f} max {max(v):.1f} per task {[round(x, 1) for x in v]} | minus arena [{np.percentile(d, 2.5):.1f},{np.percentile(d, 97.5):.1f}] | rho {[round(x, 2) for x in rho]} mean {np.mean(rho) if rho else float('nan'):.2f}"
    )
for k in K:
    print(k, [M[i].split("/")[-1] for i in pick[k]])
print("annotators", [M[H[t].mean(0).argmax()].split("/")[-1] for t in T])

d = [b["LARMOR"] - b["LARMOR JEV short"] for b in B]
print(
    "LARMOR FLAN minus LARMOR JEV short",
    round(np.mean(L["LARMOR"]) - np.mean(L["LARMOR JEV short"]), 2),
    np.percentile(d, [2.5, 97.5]).round(1),
)
d = [b["arena FLAN"] - b["LARMOR"] for b in B]
print(
    "arena FLAN minus LARMOR FLAN",
    round(np.mean(L["arena FLAN"]) - np.mean(L["LARMOR"]), 2),
    np.percentile(d, [2.5, 97.5]).round(1),
)
