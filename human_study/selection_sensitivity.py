"""Selection with synthetic queries, judged by annotators on original queries (exploratory, entry of 2026-12-29: dependence on tasks and models).

    selection_sensitivity.py RATINGS [PAPER_DIR]

With PAPER_DIR, it also writes the numbers into the paper's tables/study_selection.tex and tables/selection_tasks.tex."""

import os, sys, json, numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/../analysis")
import analyze as A, common as C
from templates import start_from_templates

T = A.TASKS
items, mg, rating, _ = A.load(sys.argv[1])
qs = A.question_scores(items, mg, rating, dict(drop=set(), binary=False, exp=False, models=None))
M = sorted(qs[0]["lists"])
rec = C.records()
keys = [k for k in rec if k[0] == "JEV-27B" and k[2] == "DeepSeek-V4-Flash"]
R = rec[next(k for k in keys if k[1] == "pointwise")]


def match(d, m):
    if m in d:
        return d[m]
    c = [k for k in d if k.split("/")[-1].split("@")[0] == m.split("/")[-1]]
    assert len(c) == 1, (m, list(d)[:3])
    return d[c[0]]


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


def larmor(t):
    D = json.load(open(W + t + ".in.json"))
    O = json.load(open(W + t + ".out.json"))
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


S = {}
for t in T:
    L_ = larmor(t)
    S[t] = {
        "arena": {m: match(C.ratings(R[t]), m) for m in M},
        "labels": {m: match(C.labels(t), m) for m in M},
        "overall": {m: float(m == A.QWEN) for m in M},
        **{"LARMOR" + ("" if k == "LARMOR" else "-" + k): v for k, v in L_.items()},
    }
H = {
    t: np.array(
        [[q["sc"]["human"][m] for m in M] for q in qs if q["item"]["task"] == t and q["item"]["arm"] == "original"]
    )
    for t in T
}
K = ["arena", "labels", "overall", "LARMOR"]
NM = lambda i: M[i].split("/")[-1]


def score(t, k, I):
    if k != "LARMOR":
        return {i: S[t][k][M[i]] for i in I}
    r = [
        {i: n + 1 for n, i in enumerate(sorted(I, key=lambda i: -S[t][x][M[i]]))} for x in ("LARMOR-QFJ", "LARMOR-QFR")
    ]
    return {i: 1 / (60 + r[0][i]) + 1 / (60 + r[1][i]) + 1e-9 * S[t]["LARMOR-QFJ"][M[i]] for i in I}


def run(name, I, TT, tasks=False, n=10000):
    pick = {(t, k): max(I, key=score(t, k, I).get) for t in TT for k in K}

    def L(mu, t):
        return np.array([100 * (mu[I].max() - mu[pick[t, k]]) for k in K])

    obs = np.array([L(H[t].mean(0), t) for t in TT])
    rng = np.random.default_rng(20261222)
    B = []
    for _ in range(n):
        tt = [TT[j] for j in rng.integers(0, len(TT), len(TT))] if tasks else TT
        B.append(np.mean([L(H[t][rng.integers(0, len(H[t]), len(H[t]))].mean(0), t) for t in tt], 0))
    B = np.array(B)
    m = obs.mean(0)
    print(f"\n## {name}")
    for j, k in enumerate(K):
        d = B[:, j] - B[:, 0]
        print(
            f"{k:8s} best {int((obs[:, j] < 1e-9).sum())}/{len(TT)} mean {m[j]:.1f} max {obs[:, j].max():.1f} minus arena {m[j] - m[0]:.1f} [{np.percentile(d, 2.5):.1f}, {np.percentile(d, 97.5):.1f}]"
        )
    return pick, obs


ALL = list(range(8))
SIX = [i for i in ALL if "harrier" not in M[i].lower() and "yuan" not in M[i].lower()]
assert len(SIX) == 6
found = {}
for nm, I in (("eight models", ALL), ("six models", SIX)):
    p, o = found[nm] = run(nm, I, T)
    for a, t in enumerate(T):
        print(
            t,
            "annotators:",
            NM(max(I, key=lambda i: H[t].mean(0)[i])),
            "|",
            *[f"{k}: {NM(p[t, k])} {o[a, j]:.1f} |" for j, k in enumerate(K)],
        )
for t in T:
    run("without " + t, ALL, [x for x in T if x != t])
run("tasks and queries resampled", ALL, T, True)
run("six models, tasks and queries resampled", SIX, T, True)


def fill(path, rows):
    """Replace the cells of a table's rows, which are found by their first cell."""
    lines = open(path).read().split("\n")
    for name, cells in rows.items():
        (i,) = [i for i, l in enumerate(lines) if l.removeprefix("\\ours ").startswith(name + " &")]
        lines[i] = lines[i][: lines[i].index("&")] + " ".join("& " + c if c else "&" for c in cells) + " \\\\"
    open(path, "w").write("\n".join(lines))


if len(sys.argv) > 2:
    start_from_templates(sys.argv[2])
    NAMES = ["FiQA-2018", "Earth Science", "Biology", "HotpotQA", "FEVER", "Climate-FEVER"]  # in the order of T
    SHORT = {"Qwen3-Embedding-8B": "Qwen3", "Linq-Embed-Mistral": "Linq", "embeddinggemma-300m": "gemma",
             "bge-large-en-v1.5": "bge-large", "harrier-oss-v1-0.6b": "harrier", "Yuan-embedding-2.0-en": "Yuan"}
    SHOWN = {"arena": "Arena", "LARMOR": "LARMOR", "labels": "The task's own labels", "overall": "Top model on MTEB"}
    (pick8, loss8), (_, loss6) = found["eight models"], found["six models"]
    at = {k: loss8[:, K.index(k)] for k in SHOWN}
    fill(sys.argv[2] + "/tables/study_selection.tex", {
        name: [f"{(at[k] < 1e-9).sum()} of 6", f"{at[k].mean():.1f}", f"{at[k].max():.1f}"] for k, name in SHOWN.items()})
    rows = {name: [c for k in SHOWN for c in (SHORT[NM(pick8[t, k])], f"{at[k][a]:.1f}")]
            for a, (t, name) in enumerate(zip(T, NAMES))}
    for name, loss in (("Mean, eight models", loss8), ("Mean, six models", loss6)):
        rows[name] = [c for k in SHOWN for c in (None, f"{loss[:, K.index(k)].mean():.1f}")]
    fill(sys.argv[2] + "/tables/selection_tasks.tex", rows)
