"""LARMOR's two uses of an LLM with FLAN-T5-XXL: relevance judgments (QFJ) and setwise reference lists (QFR).

    python flan.py judge TASK ...   # both, for the fused top 100 of each query: <task>.out.json
    python flan.py pool TASK ...    # judgments for the rest of the models' top 10 (arena with FLAN): <task>.pool.json

Finished tasks are skipped."""

import collections
import json
import os
import sys
import time
from pathlib import Path

import torch
from setwise import setwise
from transformers import AutoTokenizer, T5ForConditionalGeneration

DATA = Path(os.environ.get("LARMOR_DATA", "work"))
MODEL = "google/flan-t5-xxl"
JUDGE = (
    "For the following query and document, judge whether they are 'Highly Relevant', 'Somewhat Relevant', or 'Not Relevant'.\n"
    "Query: {q}\nDocument: {d}"
)
LABELS = "ABCDEFG"

tokenizer = AutoTokenizer.from_pretrained(MODEL)
llm = T5ForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16).eval().to("cuda")


def generate(prompts, start, new_tokens, batch_size, max_length=None):
    """The model's answer to each prompt, after `start`. Prompts of similar length share a batch."""
    decoder = tokenizer.encode("<pad> " + start, return_tensors="pt", add_special_tokens=False).to("cuda")
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    for s in range(0, len(order), batch_size):
        batch = order[s : s + batch_size]
        inputs = tokenizer(
            [prompts[i] for i in batch],
            return_tensors="pt",
            padding=True,
            truncation=max_length is not None,
            max_length=max_length,
        ).to("cuda")
        with torch.no_grad():
            ids = llm.generate(
                **inputs, decoder_input_ids=decoder.repeat(len(batch), 1), max_new_tokens=new_tokens, do_sample=False
            )
        for i, text in zip(batch, tokenizer.batch_decode(ids[:, decoder.shape[1] :], skip_special_tokens=True)):
            out[i] = text.strip()
    return out


def judge(pairs):
    return generate([JUDGE.format(q=q, d=d) for q, d in pairs], "Judgement:", 4, 64, 512)


def cut(text, n):
    return tokenizer.convert_tokens_to_string(tokenizer.tokenize(text)[:n])


def compare_prompt(query, docs):
    passages = "\n\n".join(f'Passage {label}: "{d}"' for label, d in zip(LABELS, docs))
    return (
        f'Given a query "{query}", which of the following passages is the most relevant one to the query?\n\n{passages}'
        "\n\nOutput only the passage label of the most relevant passage:"
    )


def judge_and_rank(task):
    items = json.loads((DATA / f"{task}.in.json").read_text())["items"]
    t0 = time.time()
    answers = judge([(x["query"], d) for x in items for d in x["docs"]])
    t1 = time.time()
    rest = iter(answers)
    labels = [[next(rest) for _ in x["docs"]] for x in items]

    # all queries advance together, one comparison each per round
    queries = [cut(x["query"], 32) for x in items]
    sorts = [setwise([cut(d, 128) for d in x["docs"]]) for x in items]
    waiting = {i: next(s) for i, s in enumerate(sorts)}
    top, compares = [None] * len(items), 0
    while waiting:
        ids = list(waiting)
        replies = generate([compare_prompt(queries[i], waiting[i]) for i in ids], "Passage", 2, 128)
        compares += len(ids)
        waiting = {}
        for i, reply in zip(ids, replies):
            try:
                waiting[i] = sorts[i].send(LABELS.find(reply[-1:]) if reply else 0)
            except StopIteration as done:
                top[i] = done.value
    out = {"labels": labels, "top": top, "compares": compares, "judge_s": t1 - t0, "rerank_s": time.time() - t1}
    (DATA / f"{task}.out.json").write_text(json.dumps(out))
    print(task, collections.Counter(answers).most_common(6), "compares", compares, flush=True)


def judge_pool(task):
    data = json.loads((DATA / f"{task}.in.json").read_text())
    texts = json.loads((DATA / f"{task}.texts.json").read_text())
    todo = []
    for x in data["items"]:
        pool = {d for run in data["runs"].values() for d in run[x["qid"]][:10]}
        todo += [(x["qid"], x["query"], d) for d in sorted(pool - set(x["fused"][:100]))]
    out = {}
    for (qid, _, d), label in zip(todo, judge([(q, texts[d]) for _, q, d in todo])):
        out.setdefault(qid, {})[d] = label
    (DATA / f"{task}.pool.json").write_text(json.dumps(out))
    print(task, len(todo), "documents", flush=True)


if __name__ == "__main__":
    run, suffix = {"judge": (judge_and_rank, "out"), "pool": (judge_pool, "pool")}[sys.argv[1]]
    for name in sys.argv[2:]:
        if not (DATA / f"{name}.{suffix}.json").exists():
            run(name)
