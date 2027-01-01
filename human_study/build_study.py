"""Build the human study (version 2, 2026-12-07; version 1 is kept in v1/ and was never rated).

6 tasks x (40 original + 20 generated) questions, the top-5 results of 8 models merged per question. Every question is
rated by three of six annotators. There are 20 such groups of three; each rates 18 questions, three per task, and every
pair of annotators shares 72 questions. The work comes in three rounds, each a complete and balanced third of the study.
Original questions outnumber generated ones because the main test (who is right where the gym and the labels disagree)
can only use questions that have labels.

Tasks: of the 10 tasks a non-expert can judge, the three with the highest and the three with the lowest agreement
between the gym and the labels (mean of the Spearman correlations with generated and with original queries).
Questions: a seeded random sample of each arm's 100. The five tasks kept from version 1 keep its sample (seed 20261121,
in its order); BrightEarthScienceRetrieval is sampled here.

Writes items.jsonl (one row per question, with documents in display order), assignment.csv, attention.jsonl, summary.txt.
"""
import collections, csv, itertools, json, logging, random, warnings
from pathlib import Path
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
from mteb_gym import corpus as corpus_mod

SEED = 20261207
H = Path(__file__).resolve().parent
PRED = Path("/data/home/niklas/adnan/gym-runs-hf/tables/predictions")
TASKS = ["FiQA2018", "BrightEarthScienceRetrieval", "BrightBiologyRetrieval",
         "HotpotQAHardNegatives", "FEVERHardNegatives", "ClimateFEVERHardNegatives"]
GROUP = dict(zip(TASKS, ["agree"] * 3 + ["disagree"] * 3))
# six models spread over the gym's ranking (1st to 27th of 28), plus the two whose overall rank differs most between the
# gym and the labels (harrier-oss-v1-0.6b: 8th by the labels, 4th by the gym; Yuan-embedding-2.0-en: 4th and 12th)
MODELS = ["Qwen/Qwen3-Embedding-8B", "Linq-AI-Research/Linq-Embed-Mistral", "google/embeddinggemma-300m",
          "intfloat/e5-mistral-7b-instruct", "BAAI/bge-large-en-v1.5", "mteb/baseline-bm25s",
          "microsoft/harrier-oss-v1-0.6b", "IEITYuan/Yuan-embedding-2.0-en"]
ARMS = {"original": "-original-", "generated": "DeepSeek-V4-Flash"}
import os
RATERS = int(os.environ.get("STUDY_RATERS", 3))       # annotators per question
K = 5                                # each model's top 5
ANNOTATORS = ["A", "B", "C", "D", "E", "F"]
PAIRS = list(itertools.combinations(ANNOTATORS, RATERS))   # the groups of annotators; a round gives each group one question per task
N = {"original": 40, "generated": 20}   # per task; 60 questions = 3 rounds of one question per group of annotators
ROUNDS = sum(N.values()) // len(PAIRS)
# attention checks: one result from a clearly different collection, 30 to 300 words long
ATTENTION_FROM = {"FiQA2018": "HotpotQAHardNegatives", "BrightEarthScienceRetrieval": "FiQA2018",
                  "BrightBiologyRetrieval": "FiQA2018", "HotpotQAHardNegatives": "FiQA2018",
                  "FEVERHardNegatives": "FiQA2018", "ClimateFEVERHardNegatives": "FiQA2018"}

rng = random.Random(SEED)
kept = collections.defaultdict(list)          # version 1's sample, in its order
for line in open(H / "v1" / "items.jsonl"):
    r = json.loads(line)
    kept[(r["task"], r["arm"])].append(r["qid"])

items, docs_by_task = [], {}
for t in TASKS:
    corp = corpus_mod.load(t)
    docs_by_task[t] = corp.docs
    top, text = collections.defaultdict(dict), {}
    for line in open(PRED / f"{t}.jsonl"):
        r = json.loads(line)
        arm = next((a for a, s in ARMS.items() if s in r["query_set"]), None)
        if arm and r["model"] in MODELS:
            top[(arm, r["qid"])][r["model"]] = r["doc_ids"][:K]
            text[(arm, r["qid"])] = r["query"] or (corp.queries or {}).get(r["qid"], "")
    for arm in ARMS:
        pool = sorted(q for (a, q), ms in top.items() if a == arm and len(ms) == len(MODELS) and text[(a, q)].strip())
        chosen = (kept[(t, arm)] or random.Random(f"{SEED}|{t}|{arm}").sample(pool, 40))[:N[arm]]
        assert len(chosen) == N[arm] and set(chosen) <= set(pool), (t, arm)
        for rank, q in enumerate(chosen):
            lists = top[(arm, q)]
            union = sorted({d for m in MODELS for d in lists[m]})
            assert all(d in corp.docs for d in union), (t, q)
            order = union[:]; rng.shuffle(order)
            items.append(dict(item_id=f"{t}|{arm}|{q}", task=t, group=GROUP[t], arm=arm, qid=q, query=text[(arm, q)],
                              rank=rank,
                              docs=[dict(doc_id=d, text=corp.docs[d]) for d in order],
                              lists={m: lists[m] for m in MODELS}))
    print(t, "done", flush=True)

# rounds: each holds len(PAIRS) questions per task, original and generated alternating, in the order sampled
for t in TASKS:
    o = [it for it in items if it["task"] == t and it["arm"] == "original"]; g = [it for it in items if it["task"] == t and it["arm"] == "generated"]
    mixed = [x for k in range(len(g)) for x in (o[2 * k], o[2 * k + 1], g[k])]   # two original, one generated, repeated
    for n, it in enumerate(mixed): it["round"] = n // len(PAIRS) + 1

# assignment: in each round and task, the 10 questions (5 original, 5 generated) go to the 10 pairs of annotators, one
# each. Among 300 random draws we keep the one that best evens out original and generated questions per annotator.
pair_of, n_orig = {}, collections.Counter()
for rd in range(1, ROUNDS + 1):
    for t in TASKS:
        qs = [it for it in items if it["task"] == t and it["round"] == rd]
        best = None
        for _ in range(300):
            perm = PAIRS[:]; rng.shuffle(perm)
            c = collections.Counter(n_orig)
            for it, p in zip(qs, perm):
                if it["arm"] == "original":
                    for a in p: c[a] += 1
            spread = max(c[a] for a in ANNOTATORS) - min(c[a] for a in ANNOTATORS)
            if best is None or spread < best[0]: best = (spread, perm, c)
        _, perm, n_orig = best
        for it, p in zip(qs, perm): pair_of[it["item_id"]] = p

# attention checks: in each round, every pair gets one (so every annotator meets four per round), on rotating tasks
pools = {}
for t, src in ATTENTION_FROM.items():
    ok = sorted(d for d, x in docs_by_task[src].items() if 30 <= len(x.split()) <= 300)
    pools[t] = (src, rng.sample(ok, 200))
att = []
for rd in range(1, ROUNDS + 1):
    for pi, p in enumerate(PAIRS):
        t = TASKS[(pi + rd) % len(TASKS)]
        it = next(i for i in items if i["task"] == t and i["round"] == rd and pair_of[i["item_id"]] == p)
        src, pool = pools[t]; d = pool.pop()
        it["docs"].insert(rng.randrange(len(it["docs"]) + 1),
                          dict(doc_id=f"ATTN::{src}::{d}", text=docs_by_task[src][d], attention=True))
        att.append(dict(item_id=it["item_id"], doc_id=f"ATTN::{src}::{d}"))

# each annotator's order: round by round; within a round one task after another (4 questions each), tasks shuffled
rows = []
for a in ANNOTATORS:
    seq = 0
    for rd in range(1, ROUNDS + 1):
        order = TASKS[:]; rng.shuffle(order)
        for t in order:
            qs = [it for it in items if it["task"] == t and it["round"] == rd and a in pair_of[it["item_id"]]]
            rng.shuffle(qs); seq += 1
            for pos, it in enumerate(qs):
                rows.append(dict(annotator=a, batch=seq, position=pos + 1, round=rd, task=t, item_id=it["item_id"],
                                 arm=it["arm"], others="".join(x for x in pair_of[it["item_id"]] if x != a),
                                 n_docs=len(it["docs"])))

with open(H / "items.jsonl", "w") as f:
    for it in items: f.write(json.dumps({**it, "annotators": list(pair_of[it["item_id"]])}) + "\n")
with open(H / "assignment.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
with open(H / "attention.jsonl", "w") as f:
    for x in att: f.write(json.dumps(x) + "\n")

words = lambda it: sum(len(d["text"][:4000].split()) for d in it["docs"])
by_id = {it["item_id"]: it for it in items}
lines = [f"seed {SEED}", f"questions {len(items)}  rounds {ROUNDS}  attention checks {len(att)}"]
for t in TASKS:
    its = [i for i in items if i["task"] == t]
    lines.append(f"{t:28s} questions {len(its)}  results/question {sum(len(i['docs']) for i in its)/len(its):.1f}"
                 f"  words/question {sum(words(i) for i in its)/len(its):.0f}")
for a in ANNOTATORS:
    r = [x for x in rows if x["annotator"] == a]
    per_round = [sum(words(by_id[x["item_id"]]) for x in r if x["round"] == rd) for rd in range(1, ROUNDS + 1)]
    lines.append(f"annotator {a}: questions {len(r)} ({sum(x['arm']=='original' for x in r)} original)  ratings {sum(x['n_docs'] for x in r)}"
                 f"  attention {sum(1 for x in r if any(d.get('attention') for d in by_id[x['item_id']]['docs']))}"
                 f"  words per round (thousands) {' '.join(f'{w/1000:.0f}' for w in per_round)}"
                 f"  all {sum(per_round)/1000:.0f}k")
shared = collections.Counter(p for i in items for p in itertools.combinations(sorted(pair_of[i["item_id"]]), 2))
lines.append(f"ratings per question {RATERS}; questions shared by each pair of annotators: " + " ".join(f"{a}{b}={n}" for (a, b), n in sorted(shared.items())))
(H / "summary.txt").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
