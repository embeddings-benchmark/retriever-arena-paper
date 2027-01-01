"""Everything the paper takes from the study, from one set of annotators: study_numbers.tex, tables/study_tasks.tex and
the two appendix figures (study_models, study_documents). The confirmatory numbers come from analyze.py's functions,
unchanged. The model-level comparison is exploratory (pre-registration entry of 2026-12-20).

    paper_outputs.py RESULTS_DIR PAPER_DIR ANNOTATORS [final]      e.g. ... ABDEF

Without "final", every number is wrapped in \\interim{} and prints in red."""

import sys, itertools, numpy as np
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, __file__.rsplit("/", 1)[0])
sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/../analysis")
import analyze as A

results, paper, keep = sys.argv[1], sys.argv[2], sys.argv[3]
final = len(sys.argv) > 4 and sys.argv[4] == "final"
NAMES = {
    "FiQA2018": "FiQA-2018",
    "BrightEarthScienceRetrieval": "BRIGHT Earth Science",
    "BrightBiologyRetrieval": "BRIGHT Biology",
    "FEVERHardNegatives": "FEVER",
    "ClimateFEVERHardNegatives": "Climate-FEVER",
    "HotpotQAHardNegatives": "HotpotQA",
}
HOTPOT = "HotpotQAHardNegatives"
FIVE = [t for t in NAMES if t != HOTPOT]
items, mg, rating, clarity = A.load(results)
cfg = dict(drop=set("ABCDEF") - set(keep), binary=False, exp=False, models=None)
qs = A.question_scores(items, mg, rating, cfg)
rng = np.random.default_rng(20261207)
P = A.primary(qs, 0.05, rng)
H3 = A.gap_correlation(qs, rng)
T = {t: A.primary([q for q in qs if q["item"]["task"] == t], 0.05, rng) for t in NAMES}
pct = lambda v: f"{v:.0f}\\%"
f2 = lambda v: f"{v:.2f}".replace("0.", ".", 1) if abs(v) >= 0.005 else ".00"
sg = lambda v: ("$-" + f2(-v) + "$") if v < -0.005 else f2(v)


def documents(sel, arm):
    return [(q["human"][d], mg[q["item"]["item_id"]][d]) for q in sel if q["item"]["arm"] == arm for d in q["human"]]


def unlabelled_useful(sel):
    u = [h >= 2 for h, g in documents(sel, "original") if g["labels"] <= 0]
    return 100 * np.mean(u)


docs = documents(qs, "original")
pos = [g for h, g in docs if h >= 2]
neg = [g for h, g in docs if h < 2]
auc_gym = A.auc([g[A.GYM] for g in pos], [g[A.GYM] for g in neg])
auc_lab = A.auc([g["labels"] for g in pos], [g["labels"] for g in neg])
low = [T["FEVERHardNegatives"]["h1"], T["ClimateFEVERHardNegatives"]["h1"]]
five_h1 = [T[t]["h1"]["est"] for t in FIVE]
five_gap = [H3["per_task"][t] for t in FIVE]
five_unl = [unlabelled_useful([q for q in qs if q["item"]["task"] == t]) for t in FIVE]
d = P["h2_diff"]
h = T[HOTPOT]
N = {  # macro: value
    "studyDiffer": f"{P['h1']['n']:,}",
    "studyDifferK": f"{P['h1']['k']:,}",
    "studyDifferGym": pct(P["h1"]["est"]),
    "studyDifferLabels": pct(100 - round(P["h1"]["est"])),
    "studyDifferCI": f"{P['h1']['lo']:.0f}--{P['h1']['hi']:.0f}\\%",
    "studyOnlyOne": pct(P["exactly_one"]["est"]),
    "studyOnlyOneN": f"{P['exactly_one']['n']:,}",
    "studyOnlyOneChance": pct(P["exactly_one_chance"]),
    "studyGymOrig": pct(P["gym_original"]["est"]),
    "studyLabelsOrig": pct(P["labels_original"]["est"]),
    "studyLowTasks": f"{sum(x['k'] for x in low)} of {sum(x['n'] for x in low)}",
    "studyUnlabelledUseful": pct(unlabelled_useful(qs)),
    "studyAucGym": f2(auc_gym),
    "studyAucLabels": f2(auc_lab),
    "studyGymGen": pct(P["gym_generated"]["est"]),
    "studyGenDiff": f"${d['est']:+.1f}$".replace("-", "-"),
    "studyGenDiffCI": f"${d['lo90']:+.1f}$ to ${d['hi90']:+.1f}$",
    "studyGaps": f2(H3["est"]),
    "studyGapsCI": f"{f2(H3['lo'])}--{f2(H3['hi'])}",
    "studyGapsHalf": f2(H3["half_generated"]),
    "studyGapsCeiling": f2(H3["half_original"]),
    "studyFiveLow": f"{min(five_h1):.0f}",
    "studyFiveHigh": pct(max(five_h1)),
    "studyFiveGaps": f"{f2(min(five_gap))} to {f2(max(five_gap))}",
    "studyHotpot": pct(h["h1"]["est"]),
    "studyHotpotN": str(h["h1"]["n"]),
    "studyHotpotGaps": sg(H3["per_task"][HOTPOT]),
    "studyHotpotGym": pct(h["gym_original"]["est"]),
    "studyHotpotLabels": pct(h["labels_original"]["est"]),
    "studyHotpotGen": pct(h["gym_generated"]["est"]),
    "studyHotpotUnlabelled": pct(unlabelled_useful([q for q in qs if q["item"]["task"] == HOTPOT])),
    "studyFiveUnlabelled": f"{min(five_unl):.0f} to {max(five_unl):.0f}\\%",
}

# ---- exploratory: do the methods rank the eight models as the annotators do? (original queries)
MOD = {}
for t in NAMES:
    for arm in ("original", "generated"):
        rows = [q for q in qs if q["item"]["task"] == t and q["item"]["arm"] == arm]
        models = sorted(rows[0]["lists"])
        MOD[(t, arm)] = {
            k: np.array([np.mean([q["sc"][k][m] for q in rows]) for m in models])
            for k in (("human", A.GYM, "labels") if arm == "original" else ("human", A.GYM))
        }
rho = lambda t, arm, k: float(spearmanr(MOD[(t, arm)]["human"], MOD[(t, arm)][k])[0])
cen = lambda k: np.concatenate([MOD[(t, "original")][k] - MOD[(t, "original")][k].mean() for t in NAMES])
r_gym, r_lab = float(pearsonr(cen("human"), cen(A.GYM))[0]), float(pearsonr(cen("human"), cen("labels"))[0])
rg, rl, rs = (
    [rho(t, "original", A.GYM) for t in NAMES],
    [rho(t, "original", "labels") for t in NAMES],
    [rho(t, "generated", A.GYM) for t in NAMES],
)
N.update(
    studyModelsGym=f2(r_gym),
    studyModelsLabels=f2(r_lab),
    studyModelsRhoGym=f"{f2(min(rg))} to {f2(max(rg))}",
    studyModelsRhoLabels=f"{sg(min(rl))} to {f2(max(rl))}",
    studyModelsRhoSyn=f"{f2(min(x for t, x in zip(NAMES, rs) if t != HOTPOT))} to {f2(max(rs))}",
    studyModelsRhoSynHotpot=f2(rs[list(NAMES).index(HOTPOT)]),
)

# ---- exploratory: which model would each method select, and what does the choice cost under the annotators' grades?
ROWS = {
    (t, arm): [q for q in qs if q["item"]["task"] == t and q["item"]["arm"] == arm]
    for t in NAMES
    for arm in ("original", "generated")
}
MODELS = sorted(ROWS[("FiQA2018", "original")][0]["lists"])
OVERALL = next(m for m in MODELS if "Qwen3-Embedding-8B" in m)  # first in MTEB's and in the arena's overall ranking


def selection(pick=lambda rows: rows):
    """Per method: on how many tasks it selects the annotators' best model, and the loss (points of nDCG@5 under the
    annotators' grades) of its choice against that model, per task."""
    out = {k: [] for k in ("gym", "labels", "overall", "gym_syn", "overall_syn")}
    for t in NAMES:
        for arm in ("original", "generated"):
            rows = pick(ROWS[(t, arm)])
            mean = lambda k: {m: float(np.mean([q["sc"][k][m] for q in rows])) for m in MODELS}
            hm, g = mean("human"), mean(A.GYM)
            loss = lambda m: 100 * (max(hm.values()) - hm[m])
            sfx = "" if arm == "original" else "_syn"
            out["gym" + sfx].append(loss(max(g, key=g.get)))
            out["overall" + sfx].append(loss(OVERALL))
            if arm == "original":
                l = mean("labels")
                out["labels"].append(loss(max(l, key=l.get)))
    return out


SEL = selection()
brng = np.random.default_rng(20261220)
boot = [selection(lambda rows: [rows[i] for i in brng.integers(0, len(rows), len(rows))]) for _ in range(2000)]
diff = lambda a, b: np.percentile([np.mean(x[a]) - np.mean(x[b]) for x in boot], [2.5, 97.5])
f1 = lambda v: f"{v:.1f}"
for k, name in (
    ("gym", "Gym"),
    ("labels", "Labels"),
    ("overall", "Overall"),
    ("gym_syn", "SynGym"),
    ("overall_syn", "SynOverall"),
):
    N[f"studySel{name}Hit"] = f"{sum(v < 1e-9 for v in SEL[k])} of 6"
    N[f"studySel{name}Loss"] = f1(np.mean(SEL[k]))
    N[f"studySel{name}Max"] = f1(max(SEL[k]))
for name, (a, b) in (
    ("OverallDiffCI", ("overall", "gym")),
    ("LabelsDiffCI", ("labels", "gym")),
    ("SynOverallDiffCI", ("overall_syn", "gym_syn")),
):
    lo, hi = diff(a, b)
    N["studySel" + name] = f"{lo:.1f} to {hi:.1f}"
print("selection:", {k: [round(v, 1) for v in vals] for k, vals in SEL.items()})

head = open(f"{paper}/study_numbers.tex").read()
keep_lines = [
    l for l in head.split("\n") if l.startswith("\\newcommand{\\study") and l.split("{")[1].strip("\\}") not in N
]  # macros written elsewhere (agreement)
I = (lambda s: s) if final else (lambda s: f"\\interim{{{s}}}")
out = (
    [
        "% Numbers of our own study. Written by paper_outputs.py from annotators "
        + keep
        + (" (final)." if final else ". INTERIM: these print in red."),
        "% When the numbers are final, the next line becomes \\newcommand{\\interim}[1]{#1}.",
        "\\newcommand{\\interim}[1]{#1}" if final else "\\newcommand{\\interim}[1]{\\textcolor{red}{#1}}",
    ]
    + keep_lines
    + [f"\\newcommand{{\\{k}}}{{{I(v)}}}" for k, v in N.items()]
)
open(f"{paper}/study_numbers.tex", "w").write("\n".join(out) + "\n")

# ---- the table by task
s = lambda v: pct(v["est"])
rows = [
    (
        NAMES[t],
        s(T[t]["h1"]),
        str(T[t]["h1"]["n"]),
        s(T[t]["gym_original"]),
        s(T[t]["labels_original"]),
        s(T[t]["gym_generated"]),
        sg(H3["per_task"][t]),
    )
    for t in NAMES
]
rows.append(
    (
        "All six",
        s(P["h1"]),
        str(P["h1"]["n"]),
        s(P["gym_original"]),
        s(P["labels_original"]),
        s(P["gym_generated"]),
        f2(H3["est"]),
    )
)
tex = open(f"{paper}/tables/study_tasks.tex").read()
a = tex.index("\\midrule\n") + 9
b = tex.index("\\bottomrule")
body = (
    "\n".join(" & ".join(I(c) for c in r) + " \\\\" for r in rows[:-1])
    + "\n\\midrule\n"
    + " & ".join(I(c) for c in rows[-1])
    + " \\\\\n"
)
open(f"{paper}/tables/study_tasks.tex", "w").write(tex[:a] + body + tex[b:])

sel_row = lambda label, k: f"{label} & " + " & ".join(I(N[f"studySel{k}{c}"]) for c in ("Hit", "Loss", "Max")) + " \\\\"
open(f"{paper}/tables/study_selection.tex", "w").write(
    r"""\begin{table}[t]
\centering\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lccc}
\toprule
& \textbf{Selects the} & \multicolumn{2}{c}{\textbf{Loss (points)}} \\
\cmidrule(lr){3-4}
\textbf{Model selected by} & \textbf{annotators' best} & Mean & Largest \\
\midrule
\multicolumn{4}{l}{\textit{Original queries}} \\
"""
    + "\\ours "
    + sel_row("Gym", "Gym")
    + "\n"
    + sel_row("Labels", "Labels")
    + "\n"
    + sel_row("Overall ranking", "Overall")
    + r"""
\addlinespace
\multicolumn{4}{l}{\textit{Synthetic queries}} \\
"""
    + "\\ours "
    + sel_row("Gym", "SynGym")
    + "\n"
    + sel_row("Overall ranking", "SynOverall")
    + r"""
\bottomrule
\end{tabular}
\caption{\textbf{The arena selects the model that annotators rate best more often than the labels or the overall ranking do.} For each of the six tasks of our study, the model among the eight that each method scores highest, and how many points of nDCG@5 under the annotators' grades it is below the annotators' best model. Overall ranking: the same model on every task, Qwen3-Embedding-8B, which is first overall by the labels and by the arena."""
    + ("" if final else r" \todo{interim numbers}")
    + r"""}
\label{tab:study_selection}
\end{table}
"""
)

# ---- figures
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plots import paper_style, OURS, GRAY, INK, LIGHT, ORIG

paper_style()
SHORT = {
    "FiQA2018": "FiQA",
    "BrightEarthScienceRetrieval": "Earth Science",
    "BrightBiologyRetrieval": "Biology",
    "FEVERHardNegatives": "FEVER",
    "ClimateFEVERHardNegatives": "Climate-FEVER",
    HOTPOT: "HotpotQA",
}

# Three figures at column width (3.03in), one message each.
CW = 3.03


def out(fig, name):
    fig.savefig(f"{paper}/figures/{name}.pdf")
    fig.savefig(f"/tmp/{name}.png", dpi=300)
    plt.close(fig)


num = lambda k: float(N[k].replace("\\%", "").replace(",", ""))
fmt = lambda v: "0" if v == 0 else f"{v:+.1f}".replace("0.", ".").replace("-", "−")

# (1) how often each method agrees with the annotators: grouped bars, the labels in grey, the arena in dark red
FH = 1.95
fig = plt.figure(figsize=(CW, FH))
a_ = fig.add_axes([0.62 / CW, 0.50 / FH, 2.38 / CW, 1.18 / FH])
GROUPS = [
    ("Original\nqueries", num("studyLabelsOrig"), num("studyGymOrig")),
    ("Where the\ntwo differ", 100 - num("studyDifferGym"), num("studyDifferGym")),
    ("Synthetic\nqueries", None, num("studyGymGen")),
]
for g, (name, lab, gym) in enumerate(GROUPS):
    for dx, v, color in ((-0.2, lab, GRAY), (0.2, gym, OURS)):
        if v is None:
            a_.text(
                g + dx - 0.04, 3, "no\nlabels", ha="center", va="bottom", fontsize=8.5, color=GRAY, linespacing=1.05
            )
            continue
        a_.bar(
            g + dx,
            v,
            width=0.36,
            color=color,
            zorder=3,
            label={GRAY: "Labels", OURS: "Arena"}[color] if g == 0 else None,
        )
        a_.text(
            g + dx,
            v + 2,
            f"{v:.0f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color=INK if color == GRAY else OURS,
        )
a_.set_xticks(range(3), [g[0] for g in GROUPS], fontsize=9)
a_.tick_params(axis="x", length=0)
a_.set_xlim(-0.55, 2.55)
a_.set_ylim(0, 100)
a_.set_yticks([0, 50, 100])
a_.set_ylabel("Agrees with\nannotators (%)", labelpad=2, linespacing=1.1)
fig.legend(
    loc="upper center",
    bbox_to_anchor=(0.6, 1.0),
    ncol=2,
    frameon=False,
    handlelength=0.9,
    handletextpad=0.4,
    columnspacing=1.4,
    fontsize=9,
    borderaxespad=0.1,
)
out(fig, "study_sides")

# (2) the eight models on each task: their scores under the arena and under the labels against their scores under the annotators
FH = 1.82
S_ = 1.14
fig = plt.figure(figsize=(CW, FH))
ax = [fig.add_axes([x / CW, 0.47 / FH, S_ / CW, S_ / FH]) for x in (0.52, 1.86)]
lim = 1.08 * max(abs(cen("human")).max(), abs(cen(A.GYM)).max(), abs(cen("labels")).max())
tk = [-0.2, 0, 0.2] if lim > 0.2 else [-0.1, 0, 0.1]
for a_, k, color, name, r in ((ax[0], A.GYM, OURS, "(a) Arena", r_gym), (ax[1], "labels", GRAY, "(b) Labels", r_lab)):
    a_.plot([-lim, lim], [-lim, lim], color=LIGHT, lw=1, zorder=1)
    a_.scatter(cen("human"), cen(k), s=12, color=color, lw=0, zorder=3, clip_on=False)
    a_.set_xlim(-lim, lim)
    a_.set_ylim(-lim, lim)
    a_.set_title(name, loc="left")
    a_.set_xticks(tk, [fmt(v) for v in tk])
    a_.set_yticks(tk, [fmt(v) for v in tk] if k == A.GYM else [])
    a_.text(
        0.05,
        0.97,
        f"r = {f2(r)}",
        transform=a_.transAxes,
        va="top",
        fontsize=12,
        fontweight="bold",
        color=color if k == A.GYM else INK,
    )
ax[0].set_ylabel("Score under the method")
fig.text((0.52 + 1.86 + S_) / 2 / CW, 0.02, "Score under the annotators", ha="center", va="bottom", fontsize=9)
out(fig, "study_models")

# (3) synthetic against original queries: (a) what a grade means, (b) the score gaps of model pairs under the annotators
FH = 1.82
S_ = 1.02
fig = plt.figure(figsize=(CW, FH))
box = lambda x, w=S_: fig.add_axes([x / CW, 0.47 / FH, w / CW, 1.1 / FH])
a_ = box(0.47)
edges = [0, 1, 2, 3, 4, 5.001]
for arm, color, name in (("original", ORIG, "Original"), ("generated", OURS, "Synthetic")):
    dd = documents(qs, arm)
    ys = []
    for lo, hi in zip(edges, edges[1:]):
        u = [hh >= 2 for hh, g in dd if lo <= g[A.GYM] < hi]
        ys.append(100 * np.mean(u) if u else np.nan)
    a_.plot(
        np.arange(5) + 0.5,
        ys,
        marker="o",
        ms=3.5,
        lw=1.5,
        color=color,
        label=name,
        zorder=3 if arm == "generated" else 2,
        clip_on=False,
    )
    print(
        "useful by grade bin",
        arm,
        [round(v) for v in ys],
        [sum(lo <= g[A.GYM] < hi for _, g in dd) for lo, hi in zip(edges, edges[1:])],
    )
a_.set_xticks(range(6))
a_.set_xlim(0, 5)
a_.set_ylim(0, 100)
a_.set_yticks([0, 50, 100])
a_.set_xlabel("Arena's grade")
a_.set_ylabel("Found useful (%)", labelpad=1)
a_.set_title("(a) Single results", loc="left", x=-0.42)
a_.legend(
    loc="upper left",
    frameon=False,
    handlelength=0,
    borderaxespad=0.2,
    borderpad=0.3,
    handletextpad=0.7,
    fontsize=8.5,
    labelspacing=0.25,
)
b_ = box(2.07, 0.94)
M = {}
for t in NAMES:
    for arm in ("original", "generated"):
        rows_ = ROWS[(t, arm)]
        M[(t, arm)] = np.array([[q["sc"]["human"][m] for m in MODELS] for q in rows_])
i_, j_ = np.triu_indices(8, 1)
gap = lambda X: X.mean(0)[i_] - X.mean(0)[j_]
gx = np.concatenate([gap(M[(t, "original")]) for t in NAMES])
gy = np.concatenate([gap(M[(t, "generated")]) for t in NAMES])
assert abs(np.corrcoef(gx, gy)[0, 1] - H3["est"]) < 1e-9
lim = 1.06 * max(abs(gx).max(), abs(gy).max())
b_.plot([-lim, lim], [-lim, lim], color=LIGHT, lw=1, zorder=1)
b_.scatter(gx, gy, s=6, color=OURS, lw=0, alpha=0.75, zorder=3)
b_.set_xlim(-lim, lim)
b_.set_ylim(-lim, lim)
tk = [-0.4, 0, 0.4] if lim > 0.4 else [-0.2, 0, 0.2]
b_.set_xticks(tk, [fmt(v) for v in tk])
b_.set_yticks(tk, [fmt(v) for v in tk])
b_.set_xlabel("Score gap, original")
b_.set_ylabel("Score gap, synthetic", labelpad=3)
b_.set_title("(b) Model pairs", loc="left", x=-0.5)
b_.text(
    0.05, 0.99, f"r = {f2(H3['est'])}", transform=b_.transAxes, va="top", fontsize=12, fontweight="bold", color=OURS
)
out(fig, "study_synthetic")

# ---- what the appendix on HotpotQA quotes
print("\n".join(f"{k} = {v}" for k, v in N.items()))
print("per task rho: gym", [f2(x) for x in rg], "labels", [sg(x) for x in rl], "gym on synthetic", [f2(x) for x in rs])
best = {
    t: [max(q["human"].values()) for q in qs if q["item"]["task"] == t and q["item"]["arm"] == "generated"]
    for t in NAMES
}
print(
    "HotpotQA synthetic queries: best result's mean grade <= 2 on",
    sum(b <= 2 for b in best[HOTPOT]),
    "of",
    len(best[HOTPOT]),
    "| exactly 2:",
    sum(b == 2 for b in best[HOTPOT]),
)
print("mean grade of the best result:", {SHORT[t]: round(float(np.mean(v)), 2) for t, v in best.items()})
clear = {}
for t in NAMES:
    ans = [
        a
        for q in qs
        if q["item"]["task"] == t and q["item"]["arm"] == "generated"
        for k, a in clarity.get(q["item"]["item_id"], {}).items()
        if k in keep
    ]
    clear[SHORT[t]] = round(100 * np.mean([a == "Yes" for a in ans]))
print("synthetic queries called clear (%):", clear)
for q in qs:
    it = q["item"]
    if it["task"] == HOTPOT and "Chiang Chungcheng" in it["query"]:
        w = {"gym": 0, "labels": 0}
        sc = q["sc"]
        for a, b in itertools.combinations(sorted(q["lists"]), 2):
            hh, l, g = (A.side(sc[m], a, b, 0.05) for m in ("human", "labels", A.GYM))
            if hh and l and g and l != g:
                w["gym" if g == hh else "labels"] += 1
        print(
            "Chiang query:",
            w,
            sorted(
                (
                    (
                        round(q["human"][d_], 1),
                        round(mg[it["item_id"]][d_][A.GYM] * 3 / 5, 1),
                        mg[it["item_id"]][d_]["labels"],
                    )
                    for d_ in q["human"]
                ),
                reverse=True,
            )[:8],
        )
