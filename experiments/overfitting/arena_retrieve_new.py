"""Results of arena_train.py's models on the new synthetic queries."""

import json

import torch
import torch.nn.functional as F
from common import BASES, TASKS, H, J, qset
from sentence_transformers import SentenceTransformer

o = {}
for n in [p.stem for p in (H / "preds").glob("*.json")]:
    b = n.split("-")[0]
    mid, prefix, ml = BASES[b]
    m = SentenceTransformer(mid if n == b else str(H / "models" / n), device="cuda")
    m.max_seq_length = ml
    o[n] = {}

    def enc(x):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return F.normalize(
                m.encode(x, batch_size=256, convert_to_tensor=True, show_progress_bar=False).float(), dim=-1
            )

    for t in TASKS:
        docs = J(H / "data" / t / "docs.json")
        ids = list(docs)
        Q = {q["qid"]: q["text"] for q in qset(t)}
        v, x = (enc([prefix + a for a in Q.values()]) @ enc([docs[i] for i in ids]).T).topk(100, 1)
        o[n][t] = {q: {ids[j]: s for s, j in zip(v[a].tolist(), x[a].tolist())} for a, q in enumerate(Q)}
    print(n, flush=True)
(H / "out" / "fresh_copies.json").write_text(json.dumps(o))
