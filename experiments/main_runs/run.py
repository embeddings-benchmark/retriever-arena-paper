"""The paper's main runs: 28 tasks, 28 models, every judge, query writer and way of judging.

    python run.py generate WRITER URL            # a query writer behind URL writes 100 queries per task
    python run.py encode QUERIES MODEL           # one model's results, one model per process
    python run.py judge JUDGE QUERIES URL        # a judge behind URL grades them and writes the records
    python run.py judge JEV-27B QUERIES URL --pairwise

WRITER is a name in WRITERS, and QUERIES is "original" or a WRITER. JUDGE is a name in JUDGES. decider-4b runs on the GPU of this
machine and takes no URL. Add --tasks NAME ...
for some of the tasks. `python run.py check` compares these settings with the published records.

An LLM writes other queries every time. To work on the paper's queries, copy `queries/`, `predictions/`, `grades/` and
`verdicts/` of mteb/retriever-arena-runs into the cache folder (RETRIEVER_ARENA_CACHE). The arena then reuses what is
there, and only runs what is missing."""

import argparse
import gc
import json
import os
import sys
from pathlib import Path

import retriever_arena as arena
from retriever_arena.cache import model_id
from retriever_arena.task_instructions import TASK_INSTRUCTIONS

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))
from common import TASKS, records, short  # noqa: E402

MODELS = json.loads((Path(__file__).parent / "models.json").read_text())
OUT = Path(os.environ.get("MAIN_RUNS_OUT", "results"))
WRITERS = {  # all at temperature 1.0
    "DeepSeek-V4-Flash": ("deepseek-ai/DeepSeek-V4-Flash", {"top_p": 1.0, "reasoning_effort": "high"}),  # the paper's
    "MiniMax-M2.7": ("MiniMaxAI/MiniMax-M2.7", {"top_p": 1.0}),
    "Qwen3.8-27B": ("Qwen/Qwen3.8-27B", {"top_p": 1.0}),
    "Qwen3.5-4B": ("Qwen/Qwen3.5-4B", {"top_p": 1.0, "chat_template_kwargs": {"enable_thinking": False}}),
}
JUDGES = {  # decision models, and two general LLMs that reason before they grade
    "JEV-27B": "autotrust/JEV-27B",  # the paper's
    "AutoTrust-JEV-27B-v1.1": "autotrust/AutoTrust-JEV-27B-v1.1",
    "JEV-35B": "autotrust/JEV-35B",
    "GEV-26B-Decide": "autotrust/GEV-26B-Decide",
    "JEV-9B": "autotrust/JEV-9B",
    "decider-4b": "Mapika/decider-4b",
    "Qwen3.8-27B": "Qwen/Qwen3.8-27B",
    "DeepSeek-V4-Flash": "deepseek-ai/DeepSeek-V4-Flash",
}
GENERAL_LLMS = ("Qwen3.8-27B", "DeepSeek-V4-Flash")
NO_SERVER = "http://127.0.0.1:9/v1"  # for steps that only look up queries that are already written


def writer(name, url=NO_SERVER):
    model, extra = WRITERS[name]
    return arena.LLM(model, base_url=url, api_key="EMPTY", timeout=1800, temperature=1.0, extra_body=extra)


def judge_model(name, url):
    if name in GENERAL_LLMS:
        return {"judge": arena.LLM(JUDGES[name], base_url=url, api_key="EMPTY", timeout=1800, temperature=0.0)}
    return {"judge": JUDGES[name], "judge_url": None if name == "decider-4b" else url}  # decider-4b runs in this process


def queries(name, url=NO_SERVER):
    return dict(queries="original") if name == "original" else dict(queries="synthetic", generator=writer(name, url))


def shared(task):
    return dict(corpus=task, task_instruction=TASK_INSTRUCTIONS[task], n_queries=100, seed=0, max_seq_length=8192)


def encode(task, model, **kw):
    """The batch size does not change what a model retrieves, so a model that runs out of memory gets a smaller one."""
    for size in (32, 8, 4, 2, 1):
        try:
            return arena.predict(model=model, batch_size=size, **shared(task), **kw)
        except Exception as e:
            if "out of memory" not in str(e).lower():
                raise
            import torch

            gc.collect()
            torch.cuda.empty_cache()
    raise RuntimeError("out of memory at batch size 1")


def check():
    """The settings above against those of the published records, for every setup in the results repository."""
    for (judge, judging, source), runs in sorted(records().items()):
        assert sorted(runs) == sorted(TASKS), (judge, judging, source)
        for task, r in runs.items():
            c = r["config"]
            want = dict(top_k=10, seed=0, max_seq_length=8192, task_instruction=TASK_INSTRUCTIONS[task],
                        pairs_per_query=26 if judging == "pairwise" else None,
                        doc_chars=4000 if judging == "pairwise" else 16000)
            assert sorted(c["models"]) == sorted(MODELS) and {k: c[k] for k in want} == want, (judge, source, task)
            client = judge_model(judge, NO_SERVER)["judge"]
            assert c["judge_model"] == (client if isinstance(client, str) else model_id(client)), (judge, c["judge_model"])
            if source != "original":  # the id covers the model and its sampling settings
                assert c["generator_model"] == model_id(writer(source)), (source, c["generator_model"])
        print(f"{judge:24s} {judging:10s} {short(source):20s} {len(runs)} tasks, same settings")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("generate", "encode", "judge", "check"))
    p.add_argument("args", nargs="*")
    p.add_argument("--pairwise", action="store_true")
    p.add_argument("--tasks", nargs="+", default=TASKS)
    a = p.parse_args()
    if a.step == "check":
        return check()
    for task in a.tasks:
        if a.step == "generate":  # the first model's run writes the queries, and the others reuse them
            name, url = a.args
            print(encode(task, "mteb/baseline-bm25s", workers=32, **queries(name, url)), flush=True)
        elif a.step == "encode":
            name, model = a.args
            print(encode(task, model, **queries(name)), flush=True)
        else:
            judge, name, url = [*a.args, None][:3]
            if url is None and judge != "decider-4b":
                p.error("this judge needs the URL of its server")
            how = dict(judging="pairwise", pairs_per_query=26) if a.pairwise else dict(judging="pointwise")
            result = arena.run(models=MODELS, top_k=10, workers=32, output_folder=OUT, **judge_model(judge, url), **how,
                               **shared(task), **queries(name))
            print(task, result.leaderboard, sep="\n", flush=True)


if __name__ == "__main__":
    main()
