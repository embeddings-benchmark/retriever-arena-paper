"""LARMOR's relevance judgments (QFJ) and setwise reference lists (QFR) with the arena's judge, JEV-27B.

    python jev.py URL short TASK ...   # texts cut as for FLAN-T5-XXL: 512 tokens to judge, 128 to compare
    python jev.py URL long TASK ...    # 16,000 characters to judge, 4,000 to compare

Writes <task>.jev-short.json or <task>.jev-long.json. Finished tasks are skipped."""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from retriever_arena.models.jev_wrapper import JevServer
from setwise import setwise

DATA = Path(os.environ.get("LARMOR_DATA", "work"))
GRADES = ["Highly Relevant", "Somewhat Relevant", "Not Relevant"]

url, mode, *tasks = sys.argv[1:]
client = JevServer("autotrust/JEV-27B", url=url)
if mode == "short":
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-xxl")

    def cut(text, n):
        return tokenizer.convert_tokens_to_string(tokenizer.tokenize(text)[:n])

    JUDGED, COMPARED, QUERY = 512, 128, 32
else:

    def cut(text, n):
        return text[:n]

    JUDGED, COMPARED, QUERY = 16_000, 4_000, None


def judge(pair):
    query, doc = pair
    p = client.decide(
        "choice",
        f"Query: {query}\nDocument: {doc}",
        "Judge whether the document is highly relevant, somewhat relevant or not relevant to the query.",
        GRADES,
    )
    return max(GRADES, key=p.get), p[GRADES[0]]


def rank(item):
    """The ten best documents of one query, and the number of comparisons."""
    query = cut(item["query"], QUERY)
    sort, compares = setwise([cut(d, COMPARED) for d in item["docs"]]), 0
    try:
        docs = next(sort)
        while True:
            labels = [f"Passage {'ABC'[i]}" for i in range(len(docs))]
            passages = "\n\n".join(f'{label}: "{d}"' for label, d in zip(labels, docs))
            p = client.decide(
                "choice",
                f"Query: {query}\n\n{passages}",
                "Which of the passages is the most relevant one to the query?",
                labels,
            )
            compares += 1
            docs = sort.send(labels.index(max(labels, key=p.get)))
    except StopIteration as done:
        return done.value, compares


for task in tasks:
    path = DATA / f"{task}.jev-{mode}.json"
    if path.exists():
        continue
    items = json.loads((DATA / f"{task}.in.json").read_text())["items"]
    with ThreadPoolExecutor(64) as pool:
        t0 = time.time()
        answers = list(pool.map(judge, [(x["query"], cut(d, JUDGED)) for x in items for d in x["docs"]]))
        t1 = time.time()
        ranked = list(pool.map(rank, items))
    rest = iter(answers)
    rows = [[next(rest) for _ in x["docs"]] for x in items]
    out = {
        "labels": [[label for label, _ in r] for r in rows],
        "p_high": [[p for _, p in r] for r in rows],
        "top": [top for top, _ in ranked],
        "compares": sum(n for _, n in ranked),
        "judge_s": t1 - t0,
        "rerank_s": time.time() - t1,
    }
    path.write_text(json.dumps(out))
    print(task, mode, "compares", out["compares"], f"judge {t1 - t0:.0f}s rerank {out['rerank_s']:.0f}s", flush=True)
