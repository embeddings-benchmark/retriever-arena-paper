"""JEV-27B behind URL grades the documents of arena_train.py's models that no published model returned.

python arena_judge.py URL
"""

import json
import random
import sys

from common import SETS, TASKS, H, J
from retriever_arena.judge import PointwiseJudge
from retriever_arena.models.jev_wrapper import JevServer
from retriever_arena.task_instructions import TASK_INSTRUCTIONS

cl = JevServer("autotrust/JEV-27B", url=sys.argv[1])
for t in TASKS:
    d = H / "data" / t
    docs = J(d / "docs.json")
    Q = J(d / "queries.json")
    g = J(d / "grades.json")
    f = H / "grades" / f"{t}.json"
    new = J(f) if f.exists() else {}
    pj = PointwiseJudge(cl, instruction=TASK_INSTRUCTIONS[t], workers=64, doc_chars=16000)
    old = random.Random(0).sample([(q, x) for q, v in g["original"].items() for x in v], 40)
    chk = pj.grade_all([(q, Q["original"][q], x, docs[x]) for q, x in old])
    print(
        t,
        "max difference from the old grades",
        max(abs(c.grade - g["original"][c.qid][c.doc_id]) for c in chk),
        flush=True,
    )
    todo = set()
    for p in (H / "preds").glob("*.json"):
        P = J(p)[t]
        for s in SETS:
            for q, v in P[s].items():
                todo |= {
                    (s, q, x) for x in list(v)[:10] if x not in g[s].get(q, {}) and x not in new.get(s, {}).get(q, {})
                }
    todo = sorted(todo)
    print(t, "to grade", len(todo), flush=True)
    r = pj.grade_all([(f"{s}|{q}", Q[s][q], x, docs[x]) for s, q, x in todo])
    bad = 0
    for c in r:
        s, q = c.qid.split("|", 1)
        if c.parsed_ok:
            new.setdefault(s, {}).setdefault(q, {})[c.doc_id] = c.grade
        else:
            bad += 1
    f.write_text(json.dumps(new))
    print(t, "graded", len(r) - bad, "failed", bad, flush=True)
