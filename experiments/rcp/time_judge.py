"""Time the arena's judge on the pools that RCP-nDCG judged (export_pools.py), so that both are timed on the same queries
and documents. Settings as in the paper: the task's instruction, 16,000 characters per document, 32 concurrent requests and
one more try for a failed grade. The wall clock of a task's loop is one GPU's time.

    python time_judge.py --judge autotrust/JEV-27B --url http://127.0.0.1:8001/v1 --out times
"""

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--judge", required=True)
ap.add_argument("--url", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=32)
ap.add_argument("--tasks", default="")
args = ap.parse_args()

import retriever_arena as arena
import retriever_arena.models.jev_wrapper as jev_wrapper
from retriever_arena.judge import PointwiseJudge
from retriever_arena.models import MODEL_REGISTRY
from retriever_arena.queries import DOC_CHARS

POOLS = Path(__file__).parent / "pools"
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
lock = threading.Lock()
count = {"calls": 0, "prompt_tokens": 0, "with_usage": 0}
post = jev_wrapper.post_json


def post_and_count(*a, **k):
    resp = post(*a, **k)
    u = resp.get("usage")
    with lock:
        count["calls"] += 1
        if u:
            count["with_usage"] += 1
            count["prompt_tokens"] += int(u.get("prompt_tokens", 0) or 0)
    return resp


jev_wrapper.post_json = post_and_count
client = MODEL_REGISTRY[args.judge].load_model(args.url, None)

tasks = [t for t in args.tasks.split(",") if t] or sorted(p.stem for p in POOLS.glob("*.jsonl"))
order = sorted(tasks, key=lambda t: (POOLS / f"{t}.jsonl").stat().st_size)  # small pools first
first = json.loads(open(POOLS / f"{order[0]}.jsonl").readline())
w = PointwiseJudge(client, arena.TASK_INSTRUCTIONS.get(order[0])).grade(
    first["query_id"], first["query"], first["doc_ids"][0], first["docs"][0]
)
print("warm-up grade", w.grade, w.parsed_ok, flush=True)
assert w.parsed_ok
for task in order:
    f = out / f"{task}.json"
    if f.exists():
        continue
    rows = [json.loads(l) for l in open(POOLS / f"{task}.jsonl")]
    judge = PointwiseJudge(client, arena.TASK_INSTRUCTIONS.get(task), doc_chars=DOC_CHARS)
    jobs = [(r["query_id"], r["query"], d, t) for r in rows for d, t in zip(r["doc_ids"], r["docs"])]
    before = dict(count)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:
        grades = list(pool.map(lambda j: judge.grade(*j), jobs))
        failed = [j for j, g in zip(jobs, grades) if not g.parsed_ok]
        again = list(pool.map(lambda j: judge.grade(*j), failed))
    seconds = time.perf_counter() - t0
    d = {k: count[k] - before[k] for k in count}
    res = {
        "task": task,
        "judge": args.judge,
        "instruction": arena.TASK_INSTRUCTIONS.get(task),
        "queries": len(rows),
        "documents": len(jobs),
        "calls": d["calls"],
        "seconds": round(seconds, 2),
        "gpu_seconds_per_1000_calls": round(1000 * seconds / max(d["calls"], 1), 2),
        "prompt_tokens": d["prompt_tokens"],
        "mean_prompt_tokens": round(d["prompt_tokens"] / max(d["with_usage"], 1), 1),
        "failed_first_try": len(failed),
        "failed_final": sum(not g.parsed_ok for g in again),
        "mean_grade": round(sum(g.grade for g in grades if g.parsed_ok) / max(sum(g.parsed_ok for g in grades), 1), 3),
        "workers": args.workers,
        "doc_chars": DOC_CHARS,
        "gpu": os.environ.get("GPU_NAME"),
    }
    f.write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)
