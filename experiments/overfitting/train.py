"""Train one model and score its checkpoints on the test queries it saw, the other test queries and new synthetic queries.

    python train.py BASE TASK ARM NEGATIVES LR TAG

BASE is minilm, bge or qwen. ARM is leaked (100 test queries), honest (the benchmark's training queries) or general
(Natural Questions only). NEGATIVES is random or mined. The paper's main setup is `random 1e-5 main`, and the one with
harder negatives is `mined 1e-5 mined`.
"""

import json
import random
import sys

import torch
import torch.nn.functional as F
from common import BASES, TASKS, H, J, V, qset
from sentence_transformers import SentenceTransformer

BASES["qwen"] = ("Qwen/Qwen3-Embedding-0.6B", None, 1024)
PROMPT = {
    "FiQA2018": "Given a financial question, retrieve user replies that best answer the question",
    "NFCorpus": "Given a question, retrieve relevant documents that best answer the question",
    "SciFact": "Given a scientific claim, retrieve documents that support or refute the claim",
    "general": "Given a web search query, retrieve relevant passages that answer the query",
}
base, task, arm, neg, lr, tag = sys.argv[1:7]
tasks = TASKS if arm in ("general", "base") else [task]
name = f"{base}-{arm}" if arm in ("general", "base") else f"{base}-{arm}-{task}"
name = f"{tag}-{name}" if tag != "main" else name
mid, prefix, maxlen = BASES[base]
random.seed(0)
torch.manual_seed(0)
m = SentenceTransformer(mid, device="cuda", model_kwargs={"torch_dtype": torch.float32})
m.max_seq_length = maxlen
if base == "qwen":
    m[0].auto_model.config.use_cache = False
pre = lambda t: f"Instruct: {PROMPT[t]}\nQuery:" if prefix is None else prefix
data = {t: J(H / "data" / t / "docs.json") for t in tasks}
Q = {t: J(H / "data" / t / "queries.json") for t in tasks}


def enc(x):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        return F.normalize(
            m.encode(
                x, batch_size=64 if base == "qwen" else 256, convert_to_tensor=True, show_progress_bar=False
            ).float(),
            dim=-1,
        )


def score(step):
    was = m.training
    m.eval()
    o = {}
    for t in tasks:
        ids = list(data[t])
        ig = J(H / "data" / t / "meta.json")["ignore"]
        D = enc([data[t][i] for i in ids])
        o[t] = {}
        for s, q in {
            "original": Q[t]["original"],
            "heldout": Q[t]["heldout"],
            "fresh": {a["qid"]: a["text"] for a in qset(t)},
        }.items():
            v, x = (enc([pre(t) + a for a in q.values()]) @ D.T).topk(101, 1)
            o[t][s] = {
                k: dict([(ids[j], y) for y, j in zip(v[a].tolist(), x[a].tolist()) if not (ig and ids[j] == k)][:100])
                for a, k in enumerate(q)
            }
    (V / "preds" / f"{name}@{step}.json").write_text(json.dumps(o))
    print("scored", name, step, flush=True)
    m.train(was)
    return o


b0 = score(0)
if arm == "base":
    sys.exit()
gen = J(V / "data" / "general.json")
random.shuffle(gen)
if arm == "leaked":
    q = Q[task]["original"]
    qr = J(H / "data" / task / "qrels.json")
    gold = {a: {d: float(v) for d, v in qr[a].items() if v > 0 and d in data[task]} for a in q}
elif arm == "honest":
    z = J(V / "data" / f"{task}.json")
    q, gold = z["queries"], z["qrels"]
if arm != "general":
    docs = data[task]
    allids = list(docs)
    if neg == "mined":
        m.eval()
        D = enc([docs[i] for i in allids])
        ks = list(q)
        x = (enc([pre(task) + q[k] for k in ks]) @ D.T).topk(100, 1)[1].tolist()
        hard = {k: [allids[j] for j in r if allids[j] not in gold[k] and allids[j] != k] for k, r in zip(ks, x)}
params = [p for p in m.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=0.01)
N = 800
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 40))


def fwd(t, ml):
    old = m.max_seq_length
    m.max_seq_length = min(ml, old)
    try:
        f = {k: v.to("cuda") for k, v in m.tokenize(t).items() if hasattr(v, "to")}
    finally:
        m.max_seq_length = old
    return F.normalize(m(f)["sentence_embedding"], dim=-1).float()


def ce(S, T):
    return -(T / T.sum(1, keepdim=True) * F.log_softmax(S / 0.05, 1)).sum(1).mean()


m.train()
order = []
tot = 0
if base == "qwen":
    m[0].auto_model.gradient_checkpointing_enable()
for step in range(1, N + 1):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        B = 32 if arm == "general" else 16
        g = [gen[(step * 32 + i) % len(gen)] for i in range(B)]
        loss = ce(
            fwd([pre("general") + a for a, _ in g], 256) @ fwd([b for _, b in g], 256).T, torch.eye(B, device="cuda")
        )
        if arm != "general":
            if len(order) < 16:
                e = list(q)
                random.shuffle(e)
                order += e
            b, order = order[:16], order[16:]
            u = []
            for k in b:
                p = random.sample(list(gold[k]), min(2, len(gold[k])))
                u += (
                    p
                    + (random.sample(hard[k], min(4, len(hard[k]))) if neg == "mined" else [])
                    + random.sample(allids, 2 if neg == "mined" else 6)
                )
            u = list(dict.fromkeys(u))
            T = torch.tensor([[gold[k].get(d, 0.0) for d in u] for k in b], device="cuda")
            loss = (loss + ce(fwd([pre(task) + q[k] for k in b], 256) @ fwd([docs[d] for d in u], 256).T, T)) / 2
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sch.step()
    tot += loss.item()
    if step in (25, 50, 100, 200, 400, 800):
        print("step", step, "loss", round(tot / step, 3), flush=True)
        score(step)
print("DONE", name, flush=True)
