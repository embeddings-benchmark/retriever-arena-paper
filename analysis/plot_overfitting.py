"""Figure: models trained on a benchmark's test queries reach first place on those queries, but not in the arena.

Average rank among the 28 models of the nine models trained on 100 test queries, by training step, from
data/overfitting/test_queries.csv (experiments/overfitting). Drawn at its printed size (one column)."""

import matplotlib.pyplot as plt
import pandas as pd

from common import DATA
from plots import GRAY, GRID, INK, OURS, paper_style, save

paper_style()
d = pd.read_csv(DATA / "overfitting" / "test_queries.csv")
d = d[(d.cfg == "main") & (d.arm == "leaked")]
assert (d.groupby(["step", "score"]).size() == 9).all()
rank = d.pivot_table(index="step", columns="score", values="rank")
print(rank.round(1))

SERIES = (("leaked", INK, "-", .6, "Labels, queries\ntrained on"), ("unseen", GRAY, "--", -.9, "Labels, other\ntest queries"),
          ("arena", OURS, "-", 1.2, "Arena, new\nqueries"))
fig, ax = plt.subplots(figsize=(3.05, 1.95), layout="constrained")
x = range(len(rank))
for name, color, line, shift, text in SERIES:
    ax.plot(x, rank[name], color=color, ls=line, marker="o", ms=4, lw=1.8, zorder=3)
    ax.text(len(rank) - .75, rank[name].iloc[-1] + shift, text, color=color, fontsize=8.5, va="center",
            fontweight="bold" if name == "arena" else "normal", linespacing=1)
ax.set_xticks(list(x), rank.index)
ax.set_xlim(-.2, len(rank) - .8)
ax.set_ylim(28.5, -.2)
ax.set_yticks([1, 7, 14, 21, 28])
ax.set_xlabel("Training steps on the test queries", fontsize=8.5)
ax.set_ylabel("Average rank of 28", fontsize=8.5)
ax.yaxis.grid(True, **GRID)
ax.set_axisbelow(True)
ax.tick_params(labelsize=8)
save(fig, "overfitting")
