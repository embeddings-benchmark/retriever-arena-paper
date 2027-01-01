"""Each method's grade for every result shown in the study. Methods: the dataset's labels (original questions only) and
the gym's pointwise judges whose grades are in mteb/gym-runs (0 to 5). Writes method_grades.jsonl, one row per
(question, result). analyze.py turns these into nDCG@5 on exactly the lists the annotators rated."""
import glob, json, logging, warnings
from pathlib import Path
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
from mteb_gym import corpus as corpus_mod
H = Path(__file__).resolve().parent
G = Path("/data/home/niklas/adnan/gym-runs-hf/grades")
JUDGES = {"JEV-27B": "autotrust_JEV-27B-", "JEV-35B": "autotrust_JEV-35B-", "decider-4B": "Mapika_decider-4b-",
          "DeepSeek-V4-Flash": "deepseek-ai_DeepSeek-V4-Flash", "Qwen3.8-27B": "Qwen_Qwen3.8-27B"}
ARM = {"original": "-original-", "generated": "DeepSeek-V4-Flash"}
items = [json.loads(l) for l in open(H / "items.jsonl")]
out, missing = open(H / "method_grades.jsonl", "w"), {}
for t in sorted({i["task"] for i in items}):
    corp = corpus_mod.load(t)
    grades = {}
    for j, pre in JUDGES.items():
        for f in glob.glob(str(G / t / f"{pre}*.jsonl")):
            qs = json.loads(open(f).readline())["query_set"]
            arm = next((a for a, s in ARM.items() if s in qs), None)
            if arm is None: continue
            for l in open(f):
                r = json.loads(l); grades[(j, arm, r["qid"], r["doc_id"])] = r["grade"]
    for it in (i for i in items if i["task"] == t):
        rel = (corp.qrels or {}).get(it["qid"], {}) if it["arm"] == "original" else None
        for d in it["docs"]:
            if d.get("attention"): continue
            row = {"item_id": it["item_id"], "doc_id": d["doc_id"]}
            if rel is not None: row["labels"] = max(float(rel.get(d["doc_id"], 0)), 0.0)
            for j in JUDGES:
                g = grades.get((j, it["arm"], it["qid"], d["doc_id"]))
                if g is None: missing[j] = missing.get(j, 0) + 1
                else: row[j] = g
            out.write(json.dumps(row) + "\n")
    print(t, "done", flush=True)
print("results without a grade, per judge:", missing or "none")
