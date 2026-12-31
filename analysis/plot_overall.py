"""Figure 1: the arena's overall ranking of the 28 models against the ranking from MTEB's labels on the same 28 tasks.

A model's overall score is its mean over the tasks: the arena's score with generated queries (JEV-27B grading each
document), and nDCG@10 on the task's own labels. Each point is one model; rho is the Spearman correlation."""


import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

from common import GENERATOR, JUDGE, TASKS, labels, overall_agreement, ratings, records
from plots import GRAY, INK, MAIN, icon, paper_style, save

R = records()
per_task = {t: ratings(R[(JUDGE, "pointwise", GENERATOR)][t]) for t in TASKS}
models = sorted(per_task[TASKS[0]])
ours = {m: np.mean([per_task[t][m] for t in TASKS]) for m in models}
truth = {m: np.mean([labels(t)[m] for t in TASKS]) for m in models}
by_ours = dict(zip(models, rankdata([-ours[m] for m in models])))
by_label = dict(zip(models, rankdata([-truth[m] for m in models])))
rho = overall_agreement(per_task)


def draw(ax, color):
    ax.plot([0, 29], [0, 29], color=GRAY, lw=.7, ls=(0, (3, 2)), zorder=1)
    ax.scatter([by_label[m] for m in models], [by_ours[m] for m in models], s=20, color=color, edgecolor="white",
               lw=.4, zorder=3)
    top = ["Qwen/Qwen3-Embedding-8B", "Qwen/Qwen3-Embedding-4B", "Linq-AI-Research/Linq-Embed-Mistral"]
    for i, m in enumerate(top):  # the top three are the same by both: numbered here, named below right
        ax.annotate(f"{i + 1}", (by_label[m], by_ours[m]), xytext=(-5, 2), textcoords="offset points", fontsize=9,
                    color=INK, ha="right", va="bottom")
    ax.text(.505, .345, "Top 3 by both", transform=ax.transAxes, ha="left", va="center", fontsize=9, color=INK)
    for i, (m, dog) in enumerate(zip(top, ("golden", "cream", "black"))):  # the same dogs as in Figure 1
        y = .252 - .093 * i
        icon(ax, dog, .45, y + .006, 12.5, transform=ax.transAxes)
        ax.text(.505, y, f"{i + 1}  {m.split('/')[-1].replace('-Embedding', '-Emb').replace('-Embed', '')}", transform=ax.transAxes,
                ha="left", va="center_baseline", fontsize=9, color=INK)
    ax.text(.04, .96, f"Spearman ρ = {rho:.2f}".replace("0.", "."), transform=ax.transAxes, fontsize=11, fontweight="bold",
            color=color, va="top")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks([1, 7, 14, 21, 28])
    ax.set_xlim(29.2, -0.2)
    ax.set_ylim(29.2, -0.2)
    ax.set_xlabel("Rank by MTEB's labels")
    ax.set_ylabel("Rank by Retriever Arena")


paper_style()
fig, ax = plt.subplots(figsize=(2.6, 2.25), layout="constrained")
draw(ax, MAIN)
save(fig, "overall")
