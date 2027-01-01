"""Figure: agreement with people, in the style of Schmidt et al.'s Figure 7.

(a) The blind study of Schmidt et al.: the share of contests (two rerankers' top-5 lists, three annotators) whose
majority verdict sides with a method's choice, by that method's margin between the two lists (its nDCG@5
difference), with 95% intervals clustered by query and the number of contests per band. A method that tracks people
should agree more often as its margin grows. Labels: the tasks' own relevance labels; RCP-nDCG: Schmidt et al.'s
method (Qwen3.5-397B); Arena: JEV-27B pointwise grades.
(b) TREC DL, every pair of our 28 models, oriented so that NIST's labels favour the first; blue: pairs NIST
separates significantly (paired t-test, Holm).

Drawn at its printed size (full text width), so 8pt here is 8pt in the paper."""

import glob
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from reranker_study import REPO, REVISION, clustered_rate
from common import DATA
from plots import OURS, GRAY, INK, RCP, paper_style, save

paper_style()
contests = pd.read_parquet(hf_hub_download(REPO, "human_study/contests.parquet", repo_type="dataset", revision=REVISION))
judge = pd.DataFrame([json.loads(line) for f in sorted(glob.glob(str(DATA / "reranker_study" / "*.jsonl")))
                      for line in open(f)])
d = contests.merge(judge, on="contest_id")
d = d[d.human_verdict.isin(["A", "B"])]
cluster = (d.suite + "|" + d.dataset + "|" + d.query_id.astype(str)).to_numpy()
verdict = d.human_verdict.to_numpy()
METHODS = {  # name: signed margin, A minus B (0 where the method calls a tie), color
    "Arena": ((d.pointwise_a - d.pointwise_b).to_numpy(), OURS),
    "RCP-nDCG": (d.d_rcp_shown.where(d.rcp_winner_shown != "tie", 0).to_numpy(), RCP),
    "Labels": (d.d_ndcg_shown.where(d.ndcg_winner_shown != "tie", 0).to_numpy(), GRAY),
}
BANDS = [0, .02, .05, .10, .20, np.inf]
LABELS = ["<.02", ".02–.05", ".05–.1", ".1–.2", "≥.2"]

fig, a = plt.subplots(figsize=(3.03, 2.05), layout="constrained")
x = np.arange(len(LABELS))
ends = []  # (last rate, name, color), labelled after all lines are drawn
for k, (name, (margin, color)) in enumerate(METHODS.items()):
    pick = np.where(margin > 0, "A", "B")
    rates, lows, highs, ns = [], [], [], []
    for lo, hi in zip(BANDS, BANDS[1:]):
        m = (np.abs(margin) >= lo) & (np.abs(margin) < hi) & (margin != 0)
        p, low, high = clustered_rate(pick[m] == verdict[m], cluster[m]) if m.sum() > 1 else (np.nan,) * 3
        rates.append(100 * p), lows.append(100 * low), highs.append(100 * high), ns.append(int(m.sum()))
    a.fill_between(x, lows, highs, color=color, alpha=.12, lw=0)
    a.plot(x, rates, color=color, marker="o", ms=3.5, lw=1.3, label=name)
    ends.append((rates[-1], name, color))
    for i, n in enumerate(ns):
        a.text(i, 23 - 8.5 * k, f"{n}", ha="center", va="center", fontsize=9, color=color)
    print(name, [f"{r:.0f}" for r in rates], ns)
a.text(-.38, 23 - 8.5, "n", fontsize=9, color=INK, ha="right", va="center")
placed = []  # end labels, pushed apart so they never overlap
for rate, name, color in sorted(ends, reverse=True):
    y = min([rate] + [p - 10 for p in placed])
    placed.append(y)
    a.text(x[-1] + .16, y, f"{rate:.0f}%", color=color, va="center", fontsize=10, fontweight="bold", zorder=5,
           bbox=dict(fc="white", ec="none", pad=.8) if abs(y - 50) < 6 else None)
a.axhline(50, color=INK, lw=.6, ls=(0, (2, 2)))
a.set_xticks(x, LABELS, fontsize=9)
a.set_xlim(-.65, len(LABELS) - .2), a.set_ylim(0, 102)
a.set_yticks([50, 75, 100])
a.set_xlabel("Gap between the two lists (nDCG@5)")
a.set_ylabel("Agrees with\nannotators (%)")
fig.legend(loc="outside upper center", ncol=3, handlelength=1.3, columnspacing=1.2, handletextpad=.4, fontsize=9)
save(fig, "blind_margin")

fig, b = plt.subplots(figsize=(3.03, 2.45), layout="constrained")

pairs = json.loads((DATA / "trec_dl" / "pair_gaps.json").read_text())
gap = lambda p: (100 * p["nist_gap"], 100 * p["arena_real_pointwise"])
groups = [  # name, pairs, style (three groups, as in Schmidt et al.'s Figure 7b)
    ("NIST-decisive", [p for p in pairs if p["holm"]], dict(s=13, fc=OURS, ec="white", lw=.3, zorder=4)),
    ("only Arena decisive", [p for p in pairs if p["arena_holm"] and not p["holm"]], dict(s=11, fc="none", ec="#b9788c", lw=.8, zorder=3)),
    ("neither", [p for p in pairs if not p["arena_holm"] and not p["holm"]], dict(s=9, fc="none", ec="#c4bfbd", lw=.6, zorder=2)),
]
for name, pts, style in groups:
    b.scatter(*zip(*map(gap, pts)), label=f"{name} ({len(pts)})", **style)
b.plot([0, 31], [0, 31], color=GRAY, lw=.7, ls=(0, (3, 3)), zorder=1)
b.axhline(0, color=INK, lw=.6)
decisive = groups[0][1]
right = sum(p["arena_real_pointwise"] > 0 for p in decisive)
assert right == len(decisive)
b.text(31, -4.2, f"Arena picks NIST's winner\non all {right} NIST-decisive pairs", ha="right", va="center", fontsize=9,
       fontweight="bold", color=OURS, linespacing=1.15)
b.legend(loc="upper left", fontsize=9, handletextpad=.1, borderaxespad=.1, markerscale=1.3, labelspacing=.25)
b.set_xlabel("NIST's gap (nDCG@10 × 100)")
b.set_ylabel("Arena's gap (× 100)")
b.set_xlim(-.7, 31.5), b.set_ylim(-7.5, 41)
b.set_yticks([0, 10, 20, 30])
save(fig, "trec_pairs")
