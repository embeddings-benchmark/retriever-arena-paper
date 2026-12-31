"""One judge's grades (0-5) on two sets of human judgments, and the time it takes.

  contests  the 211 text contests of the blind study of Schmidt et al. (NanoBEIR and BRIGHT): every shown document is
            graded, and each list is scored by nDCG@5 with the ideal from both lists' grades.
  trecdl    TREC Deep Learning's 97 queries: the union of the 28 models' top 10, from the predictions of ../trec_dl/run.py.

A decision model runs through its wrapper in the arena, and --llm runs a chat model with the arena's pointwise prompt.
The time is the wall clock of grading, after one warm-up call, so loading the model is left out.

    python judge.py --judge autotrust/JEV-9B --url http://127.0.0.1:8001/v1 --out JEV-9B
"""

import argparse
import glob
import json
import math
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--judge", required=True)
ap.add_argument("--url")
ap.add_argument("--out", required=True)
ap.add_argument("--llm", action="store_true", help="a chat model with the arena's general pointwise prompt")
ap.add_argument("--workers", type=int, default=32)
ap.add_argument("--parts", default="contests,trecdl")
ap.add_argument(
    "--passes",
    type=int,
    default=1,
    help="grade everything this many times; the last pass is reported. For a "
    "model in this process that compiles per input shape on first use (decider-4b); not for a server, whose "
    "prefix cache would make a repeat too fast",
)
args = ap.parse_args()

import retriever_arena as arena
import retriever_arena.models.jev_wrapper as jev_wrapper
from retriever_arena.judge import PointwiseJudge
from retriever_arena.models import MODEL_REGISTRY
from retriever_arena.queries import DOC_CHARS

HUMAN = Path(__file__).resolve().parent.parent / "reranker_study"
TREC = Path(__file__).resolve().parent.parent / "trec_dl"
TREC_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
# the paper's settings for a chat model as judge: thinking on, sampled
LLM_EXTRA = {"chat_template_kwargs": {"enable_thinking": True}, "temperature": 1.0, "top_p": 0.95, "top_k": 20}
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

lock = threading.Lock()
count = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "with_usage": 0, "latency": 0.0}


def add_usage(usage):
    """The server's own token counts: a dict from vLLM's /v1/completions, an object from the OpenAI client."""
    if usage:
        get = usage.get if isinstance(usage, dict) else lambda k, d=0: getattr(usage, k, d)
        with lock:
            count["with_usage"] += 1
            count["prompt_tokens"] += int(get("prompt_tokens", 0) or 0)
            count["completion_tokens"] += int(get("completion_tokens", 0) or 0)


def counted(fn):
    def wrapper(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            with lock:
                count["calls"] += 1
                count["latency"] += time.perf_counter() - t

    return wrapper


if args.llm:
    client = arena.LLM(args.judge, base_url=args.url, api_key="EMPTY", extra_body=LLM_EXTRA, timeout=1800)
    create = client.client.chat.completions.create

    def create_and_count(*a, **k):
        resp = create(*a, **k)
        add_usage(getattr(resp, "usage", None))
        return resp

    client.client.chat.completions.create = create_and_count
    client.chat = counted(client.chat)
else:
    post = jev_wrapper.post_json

    def post_and_count(*a, **k):
        resp = post(*a, **k)
        add_usage(resp.get("usage"))
        return resp

    jev_wrapper.post_json = post_and_count
    client = MODEL_REGISTRY[args.judge].load_model(args.url, None)
    client.decide = counted(client.decide)
print("judge", args.judge, type(client).__name__, "how:", client.how, flush=True)


def ndcg5(ids, grades, pool):
    ideal = sorted((grades[d] for d in pool), reverse=True)[:5]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return sum(grades[d] / math.log2(i + 2) for i, d in enumerate(ids[:5])) / idcg if idcg > 0 else 0.0


def timed(jobs, name):
    """Grade the (judge, item) jobs on one pool of threads, with one more try for a failed grade (as
    retriever_arena.cache.judge_pool_cached); time the loop."""
    from concurrent.futures import ThreadPoolExecutor

    before = dict(count)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as pool:
        grades = {(g.qid, g.doc_id): g for g in pool.map(lambda job: job[0].grade(*job[1]), jobs)}
        failed = [job for job in jobs if not grades[(job[1][0], job[1][2])].parsed_ok]
        if failed:
            print(f"{name}: asking again for {len(failed)} failed grades", flush=True)
            grades.update({(g.qid, g.doc_id): g for g in pool.map(lambda job: job[0].grade(*job[1]), failed)})
    seconds = time.perf_counter() - t0
    d = {k: count[k] - before[k] for k in count}
    cost = {
        "items": len(jobs),
        "calls": d["calls"],
        "seconds": round(seconds, 2),
        "calls_per_second": round(d["calls"] / seconds, 3),
        "gpu_seconds_per_1000_calls": round(1000 * seconds / d["calls"], 2),
        "mean_latency_seconds": round(d["latency"] / d["calls"], 4),
        "mean_prompt_tokens": round(d["prompt_tokens"] / d["with_usage"], 1) if d["with_usage"] else None,
        "mean_completion_tokens": round(d["completion_tokens"] / d["with_usage"], 1) if d["with_usage"] else None,
        "failed_first_try": len(failed),
        "failed_final": sum(not g.parsed_ok for g in grades.values()),
        "cut_shorter": sum(g.doc_chars is not None for g in grades.values()),
    }
    print(name, json.dumps(cost), flush=True)
    return grades, cost


cost = {
    "judge": args.judge,
    "client": type(client).__name__,
    "how": client.how,
    "workers": args.workers,
    "gpu": os.environ.get("GPU_NAME"),
    "doc_chars": DOC_CHARS,
    "passes": args.passes,
    "llm_extra_body": LLM_EXTRA if args.llm else None,
}

contests = [json.loads(l) for l in open(HUMAN / "items_all.jsonl")]
contests = [it for it in contests if it["suite"] in ("nanomteb", "bright")]
assert len(contests) == 211

# one warm-up call, not counted: it loads an in-process model, reads a served model's head and compiles what is lazy
it = contests[0]
t0 = time.perf_counter()
if hasattr(client, "load"):
    client.load()
w = PointwiseJudge(client, it["instruction"]).grade(it["query_id"], it["query"], *it["a"][0])
cost["warmup_seconds"] = round(time.perf_counter() - t0, 2)
print("warm-up", cost["warmup_seconds"], "s, grade", w.grade, w.parsed_ok, flush=True)
if not w.parsed_ok:
    raise SystemExit("the warm-up grade failed: the judge is not answering")

if "contests" in args.parts:
    # a document is graded once per contest that shows it and the qid carries the contest
    judges = {i: PointwiseJudge(client, i) for i in {it["instruction"] for it in contests}}  # one per task instruction
    jobs = [
        (judges[it["instruction"]], (it["contest_id"], it["query"], d, t))
        for it in contests
        for d, t in dict(it["a"] + it["b"]).items()
    ]
    cost["contests_passes"] = []
    for n in range(args.passes):
        grades, cost["contests"] = timed(jobs, f"contests pass {n + 1}")
        cost["contests_passes"].append(cost["contests"])
    cost["contests"]["instructions"] = len(judges)
    with open(out / "contests.jsonl", "w") as f:
        for it in contests:
            docs = dict(it["a"] + it["b"])
            gs = {d: grades[(it["contest_id"], d)] for d in docs}
            g = {d: x.grade for d, x in gs.items()}
            f.write(
                json.dumps(
                    {
                        "contest_id": it["contest_id"],
                        "grades": g,
                        "grades_ok": all(x.parsed_ok for x in gs.values()),
                        "pointwise_a": ndcg5([d for d, _ in it["a"]], g, docs),
                        "pointwise_b": ndcg5([d for d, _ in it["b"]], g, docs),
                        "probabilities": {d: x.probabilities for d, x in gs.items()}
                        if gs and next(iter(gs.values())).probabilities
                        else None,
                    }
                )
                + "\n"
            )

if "trecdl" in args.parts:
    queries = {r["id"]: r["text"] for r in map(json.loads, open(TREC / "data" / "queries.jsonl"))}
    corpus = {r["id"]: r["text"] for r in map(json.loads, open(TREC / "data" / "corpus.jsonl"))}
    pool = set()
    folders = sorted(glob.glob(str(TREC / "cache" / "predictions" / "corpus" / "*@*")))
    assert len(folders) == 28
    for folder in folders:
        (f,) = glob.glob(f"{folder}/local_corpus_*-own-*/corpus_predictions.json")
        for q, s in json.load(open(f))["default"]["test"].items():
            pool.update((q, d) for d in sorted(s, key=s.__getitem__, reverse=True)[:10])
    judge = PointwiseJudge(client, TREC_INSTRUCTION, doc_chars=DOC_CHARS)
    cost["trecdl_passes"] = []
    for n in range(args.passes):
        grades, cost["trecdl"] = timed(
            [(judge, (q, queries[q], d, corpus[d])) for q, d in sorted(pool)], f"trecdl pass {n + 1}"
        )
        cost["trecdl_passes"].append(cost["trecdl"])
    with open(out / "trecdl_grades.jsonl", "w") as f:
        for key in sorted(pool):
            f.write(
                json.dumps({**asdict(grades[key]), "task": "corpus", "judge": args.judge, "query_set": "own"}) + "\n"
            )

parts = [cost[p] for p in ("contests", "trecdl") if p in cost]
calls, seconds = sum(p["calls"] for p in parts), sum(p["seconds"] for p in parts)
cost["total"] = {
    "calls": calls,
    "seconds": round(seconds, 2),
    "calls_per_second": round(calls / seconds, 3),
    "gpu_seconds_per_1000_calls": round(1000 * seconds / calls, 2),
    "mean_prompt_tokens": round(count["prompt_tokens"] / count["with_usage"], 1) if count["with_usage"] else None,
    "mean_completion_tokens": round(count["completion_tokens"] / count["with_usage"], 1)
    if count["with_usage"]
    else None,
}
(out / "cost.json").write_text(json.dumps(cost, indent=1))
print("done", json.dumps(cost["total"]), flush=True)
