"""Figure: the labels, RCP-nDCG and the arena against annotators in two studies, and the GPU time to judge a task.

Our study: tables/rcp_human_study.json (human_study/rcp_comparison.py). The reranker study:
tables/reranker_study_humans.csv (reranker_study.py). GPU time: the medians of rcp_cost.py."""

import csv
import json

import matplotlib.pyplot as plt

from common import TABLES
from plots import GRAY, GRID, INK, OURS, RCP, paper_style, save
from rcp_cost import median_hours

COLORS = {"Labels": GRAY, "RCP-nDCG": RCP, "Arena": OURS}
ours = json.loads((TABLES / "rcp_human_study.json").read_text())
rerankers = {r["Method"]: r for r in csv.DictReader(open(TABLES / "reranker_study_humans.csv"))}


def agreement(name):
    """(estimate, low, high) in percent, in our study and in the reranker study."""
    r = rerankers["Arena pointwise" if name == "Arena" else name]
    low, high = (100 * float(v) for v in r["95% CI"].strip("[]").split(","))
    return tuple(ours[name][k] for k in ("est", "lo", "hi")), (100 * float(r["Agreement"]), low, high)


def ink(name):
    return OURS if name == "Arena" else INK


paper_style()
fig, (left, right) = plt.subplots(1, 2, figsize=(3.05, 1.9), layout="constrained", width_ratios=[2.3, 1])

for k, (name, color) in enumerate(COLORS.items()):
    for study, (share, low, high) in enumerate(agreement(name)):
        x = 1.15 * study + .33 * (k - 1)
        left.bar(x, share, width=.31, color=color, label=name if study == 0 else None, zorder=2)
        left.plot([x, x], [low, high], color=INK, lw=.8, zorder=3)
        left.text(x, high + 2, f"{share:.0f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=ink(name))
left.set_xticks([0, 1.15], ["Our study", "Reranker study"], fontsize=8.5)
left.set_ylim(0, 112)
left.set_yticks([0, 25, 50, 75, 100])
left.spines["left"].set_bounds(0, 100)
left.set_title("(a) Agree with annotators (%)", loc="left", fontsize=8.5)

hours = median_hours()
for k, (name, value) in enumerate(hours.items()):
    right.bar(k, value, width=.62, color=COLORS[name], zorder=2)
    right.text(k, value + .12, f"{value:.1f} h" if value > 1.5 else f"{60 * value:.0f} min", ha="center", va="bottom",
               fontsize=8.5, fontweight="bold", color=ink(name))
right.text(1.02, 2.6, f"{hours['RCP-nDCG'] / hours['Arena']:.0f}×\nless", ha="center", va="center", fontsize=11,
           fontweight="bold", color=OURS, linespacing=1.05, bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=4)
right.set_xticks([])
right.set_xlim(-.6, 1.6)
right.set_ylim(0, 5.6)
right.set_yticks([0, 1, 2, 3, 4, 5])
right.spines["left"].set_bounds(0, 5)
right.set_ylabel("Hours per task", fontsize=8.5)
right.set_title("(b) GPU time", loc="left", fontsize=8.5)

for ax in (left, right):
    ax.yaxis.grid(True, **GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.tick_params(axis="y", labelsize=8)
fig.legend(*left.get_legend_handles_labels(), loc="outside upper center", ncol=3, fontsize=9, handlelength=1, columnspacing=1.2)
save(fig, "rcp_comparison")
