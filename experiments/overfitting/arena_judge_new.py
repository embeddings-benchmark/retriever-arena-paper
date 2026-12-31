"""JEV-27B behind URL grades the 28 models' and arena_train.py's models' documents on the new synthetic queries.

python arena_judge_new.py URL
"""

import json
import sys

from common import TASKS, H, J, qset, roster
from retriever_arena.judge import PointwiseJudge
from retriever_arena.models.jev_wrapper import JevServer
from retriever_arena.task_instructions import TASK_INSTRUCTIONS

cl = JevServer("autotrust/JEV-27B", url=sys.argv[1])
C = J(H / "out" / "fresh_copies.json")
for t in TASKS:
    docs = J(H / "data" / t / "docs.json")
    Q = {q["qid"]: q["text"] for q in qset(t)}
    R28 = roster(t, "fresh")
    assert len(R28) == 28, len(R28)
    f = H / "grades" / f"fresh-{t}.json"
    g = J(f) if f.exists() else {}
    todo = sorted(
        {
            (q, x)
            for L in [*R28.values(), *[C[n][t] for n in C]]
            for q in Q
            for x in sorted(L[q], key=L[q].get, reverse=True)[:10]
            if x not in g.get(q, {})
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
