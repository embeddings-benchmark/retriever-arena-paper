"""New synthetic queries (seed 1), and the 28 models on them and on the test queries that no model is trained on.

python new_queries.py generate URL   # DeepSeek-V4-Flash behind URL writes 100 queries per task
python new_queries.py encode MODEL   # one model's results
"""

import gc
import sys

import retriever_arena as arena
from common import TASKS, H
from retriever_arena.task_instructions import TASK_INSTRUCTIONS

GEN = {"temperature": 1.0, "top_p": 1.0, "reasoning_effort": "high"}


def gen(url=None):
    return arena.LLM(
        "deepseek-ai/DeepSeek-V4-Flash",
        base_url=url or "http://127.0.0.1:9/v1",
        api_key="EMPTY",
        timeout=1800,
        extra_body=GEN,
    )


def predict(t, model, arm, url=None):
    kw = (
        dict(queries="synthetic", generator=gen(url), n_queries=100, seed=1)
        if arm == "fresh"
        else dict(queries=str(H / "data" / t / "heldout.jsonl"))
    )
    for b in (32, 8, 2, 1):
        try:
            return arena.predict(
                corpus=t,
                model=model,
                task_instruction=TASK_INSTRUCTIONS[t],
                cache_folder=H / "cache",
                embedding_cache=str(H / "cache" / "embeddings" / t),
                max_seq_length=8192,
                batch_size=b,
                workers=32,
                **kw,
            )
        except Exception as e:
            if "out of memory" not in str(e).lower():
                raise
            import torch

            gc.collect()
            torch.cuda.empty_cache()
    raise RuntimeError("out of memory at batch size 1")


if __name__ == "__main__":
    for t in TASKS:
        if sys.argv[1] == "generate":
            print(predict(t, "mteb/baseline-bm25s", "fresh", sys.argv[2]), flush=True)
        else:
            for arm in ("fresh", "heldout"):
                print(predict(t, sys.argv[2], arm), flush=True)
