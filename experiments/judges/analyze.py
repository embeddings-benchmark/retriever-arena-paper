"""Compare the judges with the two sets of human judgments, and what each costs. Reads the folders that judge.py wrote
and writes results.json (the paper's table of judges).

  contests   how often the judge prefers the list that the majority of annotators prefers, with a 95% interval clustered
             by query (as ../../analysis/reranker_study.py)
  documents  how well the judge's grade separates the documents that annotators rate useful (mean grade of at least 2)
             from the others: AUC, with a 95% interval from 2,000 resamples of the queries
  TREC DL    how many of the 378 pairs of models the judge puts in the same order as NIST, and of the pairs that NIST
             separates significantly (paired t-test, Holm)
"""

import glob
import itertools
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, rankdata, ttest_rel

from retriever_arena.rank import ndcg_per_query

J = Path(__file__).resolve().parent
TREC = J.parent / "trec_dl"
STUDY = Path(glob.glob(os.environ["RCP_NDCG"] + "/experiments/data/rcp-ndcg-external-validation/*/human_study")[0])
ORDER = ["decider-4b", "JEV-9B", "JEV-27B", "JEV-35B", "GEV-26B-Decide", "Qwen3.8-27B"]


def read(path):
    return [json.loads(line) for line in open(path)]


# ---------------------------------------------------------------- blind study
def clustered_rate(hits, clusters):
    hits = np.asarray(hits, float)
    p, n = hits.mean(), len(hits)
    resid = pd.Series(hits - p).groupby(np.asarray(clusters)).sum().to_numpy()
    g = len(resid)
    half = 1.96 * math.sqrt(g / (g - 1) * float((resid**2).sum()) / n**2)
    return p, max(0.0, p - half), min(1.0, p + half)


def side(x, eps=1e-9):
    return np.where(x > eps, "A", np.where(x < -eps, "B", "tie"))


def auc(score, label):
    n1, n0 = label.sum(), (~label).sum()
    return float((rankdata(score)[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


all_contests = pd.read_parquet(STUDY / "contests.parquet")
text = all_contests[all_contests.in_analysis & all_contests.suite.isin(["nanomteb", "bright"])].copy()
text["cluster"] = text.suite + "|" + text.dataset + "|" + text.query_id.astype(str)
assert len(text) == 211
query_of = dict(zip(text.contest_id, text.cluster))
shown = pd.read_parquet(STUDY / "contest_documents.parquet")
shown = shown[shown.contest_id.isin(text.contest_id) & ~shown.is_trap].assign(q=lambda d: d.contest_id.map(query_of))
human = pd.read_parquet(STUDY / "grades.parquet")
human = human[human.counted & human.contest_id.isin(text.contest_id)].assign(q=lambda d: d.contest_id.map(query_of))
human = human.groupby(["q", "doc_id", "annotator"]).grade.mean().groupby(["q", "doc_id"]).mean().rename("human")
docs = shown.groupby(["q", "doc_id"]).agg(qrel=("qrel", "max"), rcp=("pass_prob", "mean")).join(human, how="inner")
useful = (docs.human >= 2).to_numpy()
doc_q = docs.index.get_level_values("q").to_numpy()
rows_of = {q: np.flatnonzero(doc_q == q) for q in np.unique(doc_q)}


def contest_agreement(picks, d):
    verdict = d.human_verdict.to_numpy()
    m = np.isin(verdict, ["A", "B"]) & np.isin(picks, ["A", "B"])
    p, low, high = clustered_rate(picks[m] == verdict[m], d.cluster.to_numpy()[m])
    by_suite = {
        s: float((picks[m & (d.suite == s).to_numpy()] == verdict[m & (d.suite == s).to_numpy()]).mean())
        for s in ("nanomteb", "bright")
    }
    return dict(
        contests=int(m.sum()),
        agreement=round(float(p), 4),
        ci=[round(low, 4), round(high, 4)],
        judge_ties=int((np.isin(verdict, ["A", "B"]) & (picks == "tie")).sum()),
        nanobeir=round(by_suite["nanomteb"], 4),
        bright=round(by_suite["bright"], 4),
    )


def document_auc(score):
    rng = np.random.default_rng(0)
    queries = list(rows_of)
    boot = []
    for _ in range(2000):
        ix = np.concatenate([rows_of[q] for q in rng.choice(queries, len(queries))])
        boot.append(auc(score[ix], useful[ix]))
    return dict(
        documents=len(score),
        useful=int(useful.sum()),
        auc=round(auc(score, useful), 4),
        ci=[round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
    )


def blind_study(records):
    """`records`: the judge's rows for the 211 text contests (contest_id, grades, pointwise_a, pointwise_b)."""
    judged = pd.DataFrame([{k: r[k] for k in ("contest_id", "pointwise_a", "pointwise_b")} for r in records])
    d = text.merge(judged, on="contest_id")
    assert len(d) == 211, len(d)
    out = contest_agreement(side(d.pointwise_a - d.pointwise_b), d)
    grades = defaultdict(list)
    for r in records:
        for doc, g in r["grades"].items():
            grades[(query_of[r["contest_id"]], doc)].append(g)
    out["documents"] = document_auc(np.array([np.mean(grades[k]) for k in docs.index]))
    out["grades_failed_contests"] = sum(not r["grades_ok"] for r in records)
    RAW.setdefault(CURRENT[0], {}).update(
        picks=side(d.pointwise_a - d.pointwise_b),
        contests=d,
        doc_score=np.array([np.mean(grades[k]) for k in docs.index]),
    )
    return out


# ---------------------------------------------------------------- TREC DL
qrels = defaultdict(dict)
for r in read(TREC / "data" / "qrels.jsonl"):
    qrels[r["query_id"]][r["doc_id"]] = r["score"]
folders = sorted(glob.glob(str(TREC / "cache" / "predictions" / "corpus" / "*@*")))
models = [Path(f).name.split("@")[0] for f in folders]
own = {}
for m, folder in zip(models, folders):
    (f,) = glob.glob(f"{folder}/local_corpus_*-own-*/corpus_predictions.json")
    own[m] = {
        q: [d for d, _ in sorted(s.items(), key=lambda x: -x[1])[:10]]
        for q, s in json.load(open(f))["default"]["test"].items()
    }
real_q = sorted(qrels)


def nist_ndcg(ids, rel):
    ideal = sorted(rel.values(), reverse=True)[:10]
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    return sum(rel.get(d, 0) / np.log2(i + 2) for i, d in enumerate(ids)) / idcg if idcg else 0.0


nist = np.array([[nist_ndcg(own[m][q], qrels[q]) for m in models] for q in real_q])  # queries x models
pairs = list(itertools.combinations(range(len(models)), 2))
pvalue = np.array([ttest_rel(nist[:, i], nist[:, j]).pvalue for i, j in pairs])
holm = np.zeros(len(pairs), bool)
for rank, k in enumerate(np.argsort(pvalue)):  # Holm step-down
    if pvalue[k] <= 0.05 / (len(pairs) - rank):
        holm[k] = True
    else:
        break
assert len(pairs) == 378 and int(holm.sum()) == 134, (len(pairs), int(holm.sum()))


def trecdl(records):
    """`records`: the judge's grades for the pool (qid, doc_id, grade, parsed_ok)."""
    by_q, failed = defaultdict(dict), set()
    for g in records:
        by_q[g["qid"]][g["doc_id"]] = g["grade"]
        if not g["parsed_ok"]:
            failed.add(g["qid"])  # the arena leaves out a query with an ungraded document
    keep = [i for i, q in enumerate(real_q) if q not in failed]
    table = np.array(
        [
            [ndcg_per_query(own[m][real_q[i]], by_q[real_q[i]], list(by_q[real_q[i]].values()), 10) for m in models]
            for i in keep
        ]
    )
    RAW.setdefault(CURRENT[0], {}).update(table=table, keep=keep)
    nb, gb = nist.mean(0), table.mean(0)
    tau = kendalltau(nb, gb).statistic
    same = [np.sign(nb[i] - nb[j]) == np.sign(gb[i] - gb[j]) for i, j in pairs]
    rng, taus = np.random.default_rng(0), []
    for _ in range(1000):  # one resample of queries shared by NIST and the judge, as final_results.py
        ri = rng.integers(0, len(keep), len(keep))
        taus.append(kendalltau(nist[keep][ri].mean(0), table[ri].mean(0)).statistic)
    return dict(
        grades=len(records),
        queries_rated=len(keep),
        queries_left_out=len(failed),
        kendall=round(float(tau), 4),
        kendall_ci=[round(float(np.percentile(taus, 2.5)), 3), round(float(np.percentile(taus, 97.5)), 3)],
        pairs=len(pairs),
        pairs_same_order=int(sum(same)),
        pairs_same_order_share=round(float(np.mean(same)), 4),
        significant_pairs=int(holm.sum()),
        significant_same_order=int(sum(s for s, h in zip(same, holm) if h)),
        significant_p05_pairs=int((pvalue < 0.05).sum()),
        significant_p05_same_order=int(sum(s for s, p in zip(same, pvalue) if p < 0.05)),
        top_model=models[int(np.argmax(gb))],
        nist_top_model=models[int(np.argmax(nb))],
    )


def paired(name, base="JEV-27B"):
    """The judge minus JEV-27B on the same items, with 95% intervals: contests both count (clustered by query), document
    AUC and Kendall tau (queries resampled, the same resample for both judges)."""
    a, b = RAW[name], RAW[base]
    out = {}
    if "picks" in a and "picks" in b:
        d = a["contests"]
        verdict = d.human_verdict.to_numpy()
        m = np.isin(verdict, ["A", "B"]) & np.isin(a["picks"], ["A", "B"]) & np.isin(b["picks"], ["A", "B"])
        diff = (a["picks"][m] == verdict[m]).astype(float) - (b["picks"][m] == verdict[m]).astype(float)
        resid = pd.Series(diff - diff.mean()).groupby(d.cluster.to_numpy()[m]).sum().to_numpy()
        g = len(resid)
        half = 1.96 * math.sqrt(g / (g - 1) * float((resid**2).sum()) / len(diff) ** 2)
        out["contests"] = dict(
            contests=int(m.sum()),
            judge_right_only=int((diff > 0).sum()),
            base_right_only=int((diff < 0).sum()),
            difference=round(float(diff.mean()), 4),
            ci=[round(diff.mean() - half, 4), round(diff.mean() + half, 4)],
        )
        rng, queries, boot = np.random.default_rng(0), list(rows_of), []
        for _ in range(2000):
            ix = np.concatenate([rows_of[q] for q in rng.choice(queries, len(queries))])
            boot.append(auc(a["doc_score"][ix], useful[ix]) - auc(b["doc_score"][ix], useful[ix]))
        out["document_auc"] = dict(
            difference=round(auc(a["doc_score"], useful) - auc(b["doc_score"], useful), 4),
            ci=[round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
        )
    if "table" in a and "table" in b and a["keep"] == b["keep"]:
        keep, rng, boot = a["keep"], np.random.default_rng(0), []
        tau = lambda t, n: kendalltau(n.mean(0), t.mean(0)).statistic  # noqa: E731
        for _ in range(1000):
            ri = rng.integers(0, len(keep), len(keep))
            boot.append(tau(a["table"][ri], nist[keep][ri]) - tau(b["table"][ri], nist[keep][ri]))
        out["kendall"] = dict(
            difference=round(float(tau(a["table"], nist[keep]) - tau(b["table"], nist[keep])), 4),
            ci=[round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
        )
    return out


# ---------------------------------------------------------------- every judge
RAW, CURRENT = {}, [None]
results = {"judges": {}, "reference": {}}
for name in ORDER:
    folder = J / name
    if not (folder / "cost.json").exists():
        continue
    CURRENT[0] = name
    row = {"cost": json.loads((folder / "cost.json").read_text())}
    repeat = J / f"{name}-run2"
    if (repeat / "cost.json").exists():  # a second job with the same settings: how much the speed and the grades move
        row["repeat_cost"] = json.loads((repeat / "cost.json").read_text())
        CURRENT[0] = name + "-run2"
        row["repeat_blind_study"] = blind_study(read(repeat / "contests.jsonl"))
        row["repeat_trecdl"] = trecdl(read(repeat / "trecdl_grades.jsonl"))
        CURRENT[0] = name
    if (folder / "contests.jsonl").exists():
        row["blind_study"] = blind_study(read(folder / "contests.jsonl"))
    if (folder / "trecdl_grades.jsonl").exists():
        row["trecdl"] = trecdl(read(folder / "trecdl_grades.jsonl"))
    results["judges"][name] = row

for name, row in results["judges"].items():
    if name != "JEV-27B" and "JEV-27B" in RAW:
        row["minus_JEV-27B"] = paired(name)

CURRENT[0] = "reference"
d = text.copy()
results["reference"]["Labels"] = {
    "blind_study": {
        **contest_agreement(d.ndcg_winner_shown.to_numpy(), d),
        "documents": document_auc((docs.qrel.to_numpy() > 0).astype(float)),
    }
}
results["reference"]["RCP-nDCG (Qwen3.5-397B, from the release)"] = {
    "blind_study": {
        **contest_agreement(d.rcp_winner_shown.to_numpy(), d),
        "documents": document_auc(docs.rcp.to_numpy()),
    }
}

# one flat row per judge
results["rows"] = []
for name, r in results["judges"].items():
    b, t, c = r["blind_study"], r["trecdl"], r["cost"]
    results["rows"].append(
        {
            "judge": c["judge"],
            "runs_as": c["client"],
            "gpu": c["gpu"],
            "contests_counted": b["contests"],
            "majority_sides_with_judge": b["agreement"],
            "majority_ci95": b["ci"],
            "document_auc": b["documents"]["auc"],
            "document_auc_ci95": b["documents"]["ci"],
            "documents": b["documents"]["documents"],
            "trecdl_pairs_same_order": t["pairs_same_order"],
            "trecdl_pairs": t["pairs"],
            "trecdl_kendall_tau": t["kendall"],
            "trecdl_kendall_ci95": t["kendall_ci"],
            "trecdl_significant_same_order": t["significant_same_order"],
            "trecdl_significant_pairs": t["significant_pairs"],
            "judge_calls": c["total"]["calls"],
            "judging_seconds": c["total"]["seconds"],
            "calls_per_second": c["total"]["calls_per_second"],
            "gpu_seconds_per_1000_calls": c["total"]["gpu_seconds_per_1000_calls"],
            "mean_prompt_tokens": c["total"]["mean_prompt_tokens"],
            "mean_completion_tokens": c["total"]["mean_completion_tokens"],
            "cold_first_pass_seconds": (c["contests_passes"][0]["seconds"] + c["trecdl_passes"][0]["seconds"])
            if c.get("passes", 1) > 1
            else None,
            "repeat_run_calls_per_second": r.get("repeat_cost", {}).get("total", {}).get("calls_per_second"),
        }
    )
(J / "results.json").write_text(json.dumps(results, indent=1))


def fmt(x, pct=False):
    return "–" if x is None else (f"{100 * x:.1f}%" if pct else f"{x}")


print(
    "| Judge | Contests | Majority sides with judge (95% CI) | Doc AUC (95% CI) | TREC pairs same order | Kendall tau | NIST-significant | Calls | Seconds | Calls/s | GPU-s per 1,000 | Prompt tokens |"
)
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for name, r in {**results["judges"], **results["reference"]}.items():
    b, t, c = r.get("blind_study"), r.get("trecdl"), r.get("cost", {}).get("total")
    cells = [name]
    cells += (
        [
            b["contests"],
            f"{100 * b['agreement']:.1f}% ({100 * b['ci'][0]:.1f}–{100 * b['ci'][1]:.1f})",
            f"{b['documents']['auc']:.3f} ({b['documents']['ci'][0]:.3f}–{b['documents']['ci'][1]:.3f})",
        ]
        if b
        else ["–"] * 3
    )
    cells += (
        [
            f"{t['pairs_same_order']}/378 ({100 * t['pairs_same_order_share']:.1f}%)",
            f"{t['kendall']:.3f}",
            f"{t['significant_same_order']}/{t['significant_pairs']}",
        ]
        if t
        else ["–"] * 3
    )
    cells += (
        [c["calls"], c["seconds"], c["calls_per_second"], c["gpu_seconds_per_1000_calls"], fmt(c["mean_prompt_tokens"])]
        if c
        else ["–"] * 5
    )
    print("| " + " | ".join(str(x) for x in cells) + " |")
