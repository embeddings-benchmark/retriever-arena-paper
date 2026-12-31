"""JEV-27B behind URL grades the documents of the trained models that no published model returned.

python judge.py URL
"""

import json
import sys

from common import TASKS, H, J, qset
from retriever_arena.judge import PointwiseJudge
from retriever_arena.models.jev_wrapper import JevServer
from retriever_arena.task_instructions import TASK_INSTRUCTIONS

cl = JevServer("autotrust/JEV-27B", url=sys.argv[1])
P = [J(p) for p in (H / "v2" / "preds").glob("*.json")]
for t in TASKS:
    docs = J(H / "data" / t / "docs.json")
    Q = {q["qid"]: q["text"] for q in qset(t)}
    old = J(H / "grades" / f"fresh-{t}.json")
    f = H / "v2" / "grades" / f"{t}.json"
    g = J(f) if f.exists() else {}
    todo = sorted(
        {
            (q, x)
            for o in P
            if t in o
            for q, v in o[t]["fresh"].items()
            for x in sorted(v, key=v.get, reverse=True)[:10]
            if x not in old[q] and x not in g.get(q, {})
        }
    )
    print(t, "to grade", len(todo), flush=True)
    bad = 0
    for c in PointwiseJudge(cl, instruction=TASK_INSTRUCTIONS[t], workers=64, doc_chars=16000).grade_all(
        [(q, Q[q], x, docs[x]) for q, x in todo]
    ):
        if c.parsed_ok:
            g.setdefault(c.qid, {})[c.doc_id] = c.grade
        else:
            bad += 1
    f.write_text(json.dumps(g))
    print(t, "failed", bad, flush=True)
