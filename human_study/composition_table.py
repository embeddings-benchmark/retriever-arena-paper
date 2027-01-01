"""Composition of the study and agreement between annotators, per task (descriptive; pre-registration entry of
2026-12-20). Compares annotators with each other only. Usage: composition_table.py RESULTS_DIR OUT_TEX [ANNOTATORS]"""

import sys, itertools, numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import analyze as A

NAMES = {
    "FiQA2018": "FiQA",
    "BrightEarthScienceRetrieval": "Earth Sci.",
    "BrightBiologyRetrieval": "Biology",
    "FEVERHardNegatives": "FEVER",
    "ClimateFEVERHardNegatives": "Clim.-FEVER",
    "HotpotQAHardNegatives": "HotpotQA",
}
items, mg, rating, clarity = A.load(sys.argv[1])
keep = sys.argv[3] if len(sys.argv) > 3 else "ABCDEF"
final = len(sys.argv) > 4 and sys.argv[4] == "final"
I = (lambda s: s) if final else (lambda s: r"\interim{%s}" % s)


def per_query(its, who=None):
    who = who or keep
    return [
        [
            [r for a, r in rating.get((i["item_id"], d["doc_id"]), {}).items() if a in who and r is not None]
            for d in i["docs"]
            if not d.get("attention")
        ]
        for i in its
    ]


def alpha(pq):
    return A.alpha_interval([u for q in pq for u in q if len(u) >= 2])


def column(its):
    pq = per_query(its)
    flat = [u for q in pq for u in q]
    pairs = np.array([(x, y) for u in flat for x, y in itertools.combinations(u, 2)], float)
    rng = np.random.default_rng(20261207)
    n = len(pq)
    bs = [alpha([pq[j] for j in rng.integers(0, n, n)]) for _ in range(10_000)]
    return dict(
        orig=sum(i["arm"] == "original" for i in its),
        syn=sum(i["arm"] == "generated" for i in its),
        results=sum(len(u) >= 1 for u in flat),
        ratings=sum(len(u) for u in flat),
        within=100 * np.mean(abs(pairs[:, 0] - pairs[:, 1]) <= 1),
        same=100 * np.mean(pairs[:, 0] == pairs[:, 1]),
        alpha=alpha(pq),
        lo=np.percentile(bs, 2.5),
        hi=np.percentile(bs, 97.5),
    )


cols = [column([i for i in items if i["task"] == t]) for t in NAMES] + [column(items)]
f2 = lambda x: f"{x:.2f}".lstrip("0")
rows = [
    ("Queries, original", [str(c["orig"]) for c in cols], False),
    ("Queries, synthetic", [str(c["syn"]) for c in cols], False),
    ("Results graded", [f"{c['results']:,}" for c in cols], True),
    ("Ratings", [f"{c['ratings']:,}" for c in cols], True),
    (r"\midrule" "\n" "Two ratings equal or 1 apart", [f"{c['within']:.0f}\\%" for c in cols], True),
    (r"Krippendorff's $\alpha$", [f2(c["alpha"]) for c in cols], True),
]
body = "\n".join(f"{name} & " + " & ".join(I(v) if red else v for v in vals) + r" \\" for name, vals, red in rows)
loo = [alpha(per_query(items, keep.replace(k, ""))) for k in keep]
a = cols[-1]
tex = rf"""\begin{{table*}}[t]
\centering\small
\setlength{{\tabcolsep}}{{6pt}}
\begin{{tabular}}{{lrrrrrrr}}
\toprule
& {" & ".join(rf"\textbf{{{n}}}" for n in NAMES.values())} & \textbf{{All}} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{\textbf{{What the annotators graded in our study, and how well they agree.}} On every task, six annotators graded the top five results of eight models, merged and shuffled (about 18 results per query), on the scale from 0 to 3. A rating is one annotator's grade of one result, and the agreement rows compare the ratings that different annotators gave to the same result. Krippendorff's $\alpha$ with interval distances is 0 at chance and 1 at perfect agreement.{"" if final else r" \todo{interim: five of six annotators, two or three ratings per result}"}}}
\label{{tab:study_composition}}
\end{{table*}}
"""
open(sys.argv[2], "w").write(tex)
print(tex)
print(f"alpha {a['alpha']:.3f} [{a['lo']:.3f}, {a['hi']:.3f}]  within one {a['within']:.1f}  identical {a['same']:.1f}")
print("per task alpha", [f2(c["alpha"]) for c in cols[:-1]], "leave one out", [f2(x) for x in loo])
print(
    "mean of three (Spearman-Brown) %.3f, of two %.3f"
    % (3 * a["alpha"] / (1 + 2 * a["alpha"]), 2 * a["alpha"] / (1 + a["alpha"]))
)
for arm in ("original", "generated"):
    print(arm, f2(alpha(per_query([i for i in items if i["arm"] == arm]))))
