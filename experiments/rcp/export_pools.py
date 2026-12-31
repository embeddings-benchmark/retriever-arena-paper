"""Export the arena's original-query runs into RCP-nDCG's input format.

For each task, from mteb/retriever-arena-runs, tables/predictions/<task>.jsonl (generator == "original"):
  pools/<task>.jsonl    one row per query: query_id, query, doc_ids, docs
                        (the union of the 28 models' top-10 lists, documents as the arena's judges saw them: "title text")
  systems/<task>.jsonl  one row per (query, model): query_id, system, scores  -- each model's top 10, for rcp eval score

    ARENA_RUNS_LOCAL=path/to/retriever-arena-runs python export_pools.py ArguAna   # or --all
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

RUNS = Path(os.environ["ARENA_RUNS_LOCAL"]) / "tables" / "predictions"
OUT = Path(__file__).parent
TOP_K = 10


def export(task: str) -> None:
    from retriever_arena.corpus import load

    rows = [json.loads(line) for line in open(RUNS / f"{task}.jsonl")]
    rows = [r for r in rows if r["generator"] == "original"]
    if not rows:
        sys.exit(f"{task}: no original-query predictions")

    corpus = load(task)
    docs, queries = corpus.docs, corpus.queries or {}

    votes: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    systems = []
    for r in rows:
        qid = r["qid"]
        # as the arena's retrieval.top_k: drop the query's own document where mteb's flag says so, best score first, top 10
        scored = {d: s for d, s in zip(r["doc_ids"], r["scores"]) if not (corpus.ignore_identical_ids and d == qid)}
        ids = sorted(scored, key=scored.__getitem__, reverse=True)[:TOP_K]
        votes[qid].update(ids)  # pool order: most-retrieved first (RCP shuffles windows anyway)
        systems.append({"query_id": qid, "system": r["model"], "scores": {d: scored[d] for d in ids}})
    query = {qid: queries[qid] for qid in votes}
    missing = {d for c in votes.values() for d in c if d not in docs}
    if missing:
        sys.exit(f"{task}: {len(missing)} retrieved ids are not in the corpus, e.g. {sorted(missing)[:3]}")

    (OUT / "pools").mkdir(exist_ok=True)
    (OUT / "systems").mkdir(exist_ok=True)
    with open(OUT / "pools" / f"{task}.jsonl", "w") as f:
        for qid in sorted(votes):
            ids = [d for d, _ in votes[qid].most_common()]
            f.write(
                json.dumps({"query_id": qid, "query": query[qid], "doc_ids": ids, "docs": [docs[d] for d in ids]})
                + "\n"
            )
    with open(OUT / "systems" / f"{task}.jsonl", "w") as f:
        for s in systems:
            f.write(json.dumps(s) + "\n")

    sizes = [len(c) for c in votes.values()]
    chars = [len(docs[d]) for c in votes.values() for d in c]
    n_models = len({s["system"] for s in systems})
    print(
        f"{task}: {len(votes)} queries, {n_models} models, pool {sum(sizes) / len(sizes):.1f} docs/query "
        f"(max {max(sizes)}), doc chars median {sorted(chars)[len(chars) // 2]} max {max(chars)}"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("tasks", nargs="*")
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    tasks = sorted(f.stem for f in RUNS.glob("*.jsonl")) if a.all else a.tasks
    for t in tasks:
        export(t)


if __name__ == "__main__":
    main()
