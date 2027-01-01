"""Figure: the ranking people give in MTEB Arena against the arena's and against MTEB's labels, on the 8 models in both.

The human ranking: Bradley-Terry strengths fitted to all of the Arena's retrieval votes (15 models; a tie or "both bad"
counts as half a win for each side), as Chatbot Arena ranks models. The arena: mean score over the 28 tasks with
generated queries (JEV-27B). MTEB's labels: mean nDCG@10 over the same 28 tasks. rho: Spearman correlation."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, spearmanr

from common import GENERATOR, JUDGE, TASKS, mteb_arena_battles, labels, ratings, records
from plots import paper_style, OURS, GRAY, INK, icon, save

IN_BOTH = {"intfloat/e5-mistral-7b-instruct": "e5-mistral-7b", "Alibaba-NLP/gte-Qwen2-7B-instruct": "gte-Qwen2-7B",
           "intfloat/multilingual-e5-large-instruct": "mE5-large",
           "nomic-ai/nomic-embed-text-v1.5": "nomic-v1.5", "BAAI/bge-large-en-v1.5": "bge-large",
           "mixedbread-ai/mxbai-embed-large-v1": "mxbai-large", "BM25": "BM25",
           "sentence-transformers/all-MiniLM-L6-v2": "MiniLM-L6"}
MODEL_NAMES = {"BM25": "mteb/baseline-bm25s"}  # the name in MTEB Arena -> the name in mteb, where they differ


def strengths(battles):
    """Bradley-Terry strengths of the models, by minorization-maximization."""
    models = sorted({b["ma"] for b in battles} | {b["mb"] for b in battles})
    ix = {m: i for i, m in enumerate(models)}
    wins = np.zeros((len(models), len(models)))
    for b in battles:
        first, second = ix[b["ma"]], ix[b["mb"]]
        share = {"A": 1, "B": 0}.get(b["vote"], 0.5)
        wins[first, second] += share
        wins[second, first] += 1 - share
    games, p = wins + wins.T, np.ones(len(models))
    for _ in range(2000):
        old = p
        p = wins.sum(1) / (games / (p[:, None] + p[None, :])).sum(1)
        p /= p.sum()
        if np.abs(p - old).max() < 1e-9:
            break
    return {m: np.log(p[ix[m]]) for m in models}


battles = list({b["id"]: b for b in mteb_arena_battles()}.values())
human = strengths(battles)
R = records()
arena_models = list(IN_BOTH)
names = [MODEL_NAMES.get(m, m) for m in arena_models]
ours = [np.mean([ratings(R[(JUDGE, "pointwise", GENERATOR)][t])[m] for t in TASKS]) for m in names]
lab = [np.mean([labels(t)[m] for t in TASKS]) for m in names]
by_human = rankdata([-human[m] for m in arena_models])

rng, closer = np.random.default_rng(0), []
for _ in range(2000):  # is the arena still closer to the users when the votes are resampled?
    draw = strengths([battles[i] for i in rng.integers(0, len(battles), len(battles))])
    users = [draw[m] for m in arena_models]
    closer.append(spearmanr(ours, users)[0] > spearmanr(lab, users)[0])
print(f"{len(battles)} votes; the arena is closer to the users' ranking than the labels in {np.mean(closer):.1%} of 2,000 resamples")

# a slope chart as in Schmidt et al.'s Figure 5: the people's ranking in the middle, the arena's on the left and the
# labels' on the right, with each model named at both outer ends; a line joins a model's places
paper_style()
fig, ax = plt.subplots(figsize=(3.03, 2.5), layout="constrained")
ours_rank = rankdata([-s for s in ours])
lab_rank = rankdata([-s for s in lab])
for m, h, g, l in zip(arena_models, by_human, ours_rank, lab_rank):
    ax.plot([0, 1], [g, h], color=OURS, lw=1.4, marker="o", ms=3.2, solid_capstyle="round")
    ax.plot([1, 2], [h, l], color=GRAY, lw=1.4, marker="o", ms=3.2, solid_capstyle="round")
    ax.plot([1], [h], "o", color=INK, ms=3.4, zorder=3)
    ax.text(-.09, g, f"{IN_BOTH[m]}  {int(g)}", ha="right", va="center", fontsize=9, color=INK)
    ax.text(2.09, l, f"{int(l)}  {IN_BOTH[m]}", ha="left", va="center", fontsize=9, color=INK)
for x, name, scores, color in ((0, "Arena", ours, OURS), (1, "Users", None, INK), (2, "Labels", lab, GRAY)):
    ax.text(x, -.05, name, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=color)
    if scores is not None:  # each ranking's agreement with the people, written under the gap it spans
        rho = spearmanr(scores, [human[m] for m in arena_models])[0]
        ax.text(.22 if x == 0 else 1.78, 9.0, f"ρ = {rho:.2f}".replace("0.", "."), ha="center", va="top", fontsize=12,
                fontweight="bold", color=color)
icon(ax, "mascot", 0, -.85, 20, align=(.5, 0)), icon(ax, "people", 1, -.85, 31, align=(.5, 0))
ax.set_ylim(9.9, -2.3), ax.set_xlim(-1.3, 3.3)
ax.axis("off")
save(fig, "humans")
