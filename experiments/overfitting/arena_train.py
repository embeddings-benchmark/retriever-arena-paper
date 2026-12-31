"""Train a model on the arena's 100 synthetic queries and grades for one task (or on labelled test queries), then
retrieve for every query set.

    python arena_train.py BASE TASK arena|benchmark|base
"""

import json
import random
import sys

import torch
import torch.nn.functional as F
from common import BASES, TASKS, H, J
from sentence_transformers import SentenceTransformer

base, task, kind = sys.argv[1:4]
EPOCHS, LR, BS, CAND, TEMP = int(sys.argv[4]) if len(sys.argv) > 4 else 40, 3e-5, 8, 32, 0.05
name = base if kind == "base" else f"{base}-{kind}-{task}"
mid, prefix, maxlen = BASES[base]
random.seed(0)
torch.manual_seed(0)
m = SentenceTransformer(mid, device="cuda")
m.max_seq_length = maxlen


def enc(texts, bs=256):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        return F.normalize(
            m.encode(texts, batch_size=bs, convert_to_tensor=True, show_progress_bar=False).float(), dim=-1
        )


def search(docs, queries, ignore, k=100):
    ids = list(docs)
    D = enc([docs[i] for i in ids])
    out = {}
    qi = list(queries)
    S = enc([prefix + queries[q] for q in qi]) @ D.T
    v, x = S.topk(min(k + 1, len(ids)), 1)
    for a, q in enumerate(qi):
        out[q] = dict([(ids[j], s) for s, j in zip(v[a].tolist(), x[a].tolist()) if not (ignore and ids[j] == q)][:k])
    return out


if kind != "base":
    d = H / "data" / task
    docs = J(d / "docs.json")
    Q = J(d / "queries.json")
    allids = list(docs)
    if kind == "benchmark":
        queries = Q["original"]
        qr = J(d / "qrels.json")
        hard = search(docs, queries, J(d / "meta.json")["ignore"])
        gold = {q: {x: float(v) for x, v in qr[q].items() if v > 0 and x in docs} for q in queries}
        pool = {q: [x for x in hard[q] if x not in gold[q]] for q in queries}
    else:
        queries = Q["deepseek"]
        g = J(d / "grades.json")["deepseek"]
        # graded documents: the ten best are targets, every other graded one can be a negative with its own grade
        order = {q: sorted(g[q], key=g[q].get, reverse=True) for q in queries}
        gold = {q: {x: g[q][x] for x in order[q][:10]} for q in queries}
        pool = {q: order[q][10:] for q in queries}
    grade = (lambda q, x: gold[q].get(x, 0.0)) if kind == "benchmark" else (lambda q, x: g[q].get(x, 0.0))
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    qs = list(queries)
    steps = EPOCHS * ((len(qs) + BS - 1) // BS)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 30) * max(0, 1 - s / steps))

    def fwd(t):
        f = {k: v.to("cuda") for k, v in m.tokenize(t).items() if hasattr(v, "to")}
        return F.normalize(m(f)["sentence_embedding"], dim=-1)

    m.train()
    for e in range(EPOCHS):
        random.shuffle(qs)
        tot = 0
        for i in range(0, len(qs), BS):
            b = qs[i : i + BS]
            C = []
            for q in b:
                p = random.sample(list(gold[q]), min(len(gold[q]), 16))
                n = random.sample(pool[q], min(len(pool[q]), (CAND - len(p)) * 3 // 4))
                C.append(p + n + random.sample(allids, CAND - len(p) - len(n)))
            u = list(dict.fromkeys(x for c in C for x in c))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                S = (fwd([prefix + queries[q] for q in b]).float() @ fwd([docs[x] for x in u]).float().T) / TEMP
            G = torch.tensor([[grade(q, x) for x in u] for q in b], device="cuda")
            T = torch.where(G > 0, G, 0.0) if kind == "benchmark" else torch.softmax(G / 0.5, 1)
            T = T / T.sum(1, keepdim=True)
            loss = -(T * F.log_softmax(S, 1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sch.step()
            tot += loss.item()
        if e % 5 == 4:
            print(name, "epoch", e + 1, "loss", round(tot / ((len(qs) + BS - 1) // BS), 4), flush=True)
    m.eval()
    m.save(str(H / "models" / name))
o = {}
for t in TASKS:
    d = H / "data" / t
    o[t] = {}
    Q = J(d / "queries.json")
    flat = {f"{s}|{q}": x for s, v in Q.items() for q, x in v.items()}
    docs = J(d / "docs.json")
    ig = J(d / "meta.json")["ignore"]
    ids = list(docs)
    r = search(docs, flat, False, 101)
    for k, v in r.items():
        s, q = k.split("|", 1)
        o[t].setdefault(s, {})[q] = dict([(x, y) for x, y in v.items() if not (ig and x == q)][:100])
(H / "preds" / f"{name}.json").write_text(json.dumps(o))
print("done", name, flush=True)
