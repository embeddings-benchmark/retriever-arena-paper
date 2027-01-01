"""Export what the rating app needs, with nothing that reveals models or whether a question is original or generated.
app/data/items.json: opaque question ids, task line, query, documents (opaque ids, text). app/data/queue.json: each
annotator code's questions in order with batch numbers. keys.json (kept OUT of the app): codes and ids -> real ids."""
import csv, hashlib, json, secrets
from pathlib import Path
H = Path(__file__).resolve().parent
TASKLINE = {  # plain words: what the annotator is looking at, not how the dataset defines relevance
 "FiQA2018": ("Money", "question", "questions people asked about personal finance."),
 "BrightEarthScienceRetrieval": ("Earth science", "question", "questions people asked about the Earth, weather and geology."),
 "BrightBiologyRetrieval": ("Biology", "question", "questions people asked about biology."),
 "HotpotQAHardNegatives": ("Wikipedia facts", "question", "questions about facts. Many need two facts put together, so one result may give only one of them."),
 "FEVERHardNegatives": ("Fact checking", "claim", "statements (and some questions) to check against Wikipedia."),
 "ClimateFEVERHardNegatives": ("Climate", "claim", "statements and questions about climate change."),
}
CAP = 4000  # characters shown per result
def uid(s): return hashlib.sha256(("gym-study-2026-v2|" + s).encode()).hexdigest()[:10]
items = [json.loads(l) for l in open(H / "items.jsonl")]
old = json.loads((H / "keys.json").read_text())["codes"] if (H / "keys.json").exists() else {}
codes = {a: old.get(a) or secrets.token_hex(4) for a in "ABCDEF"}   # keep codes once sent; the app only sees their hashes
app_items, keys = {}, {"codes": codes, "questions": {}, "documents": {}}
for it in items:
    q = uid(it["item_id"]); keys["questions"][q] = it["item_id"]
    name, kind, line = TASKLINE[it["task"]]
    docs = []
    for d in it["docs"]:
        du = uid(it["item_id"] + "|" + d["doc_id"]); keys["documents"][du] = d["doc_id"]
        text = d["text"]
        if len(text) > CAP:  # about 1% of results; the pairwise judge also reads 4,000 characters per result
            text = text[:CAP].rsplit(" ", 1)[0] + " […]\n\n(The rest of this text is cut. Rate it on what is shown.)"
        docs.append({"id": du, "text": text})
    if kind == "claim" and it["query"].strip().endswith("?"):  # some generated queries in the claim tasks are questions
        kind = "question"
    app_items[q] = {"topic": name, "kind": kind, "task_line": line, "query": it["query"], "docs": docs}
queue = {}
for r in csv.DictReader(open(H / "assignment.csv")):
    queue.setdefault(hashlib.sha256(codes[r["annotator"]].encode()).hexdigest(), []).append({"q": uid(r["item_id"]), "batch": int(r["batch"]), "round": int(r["round"])})
# a practice list: two questions that are not in the study, under the code "practice". Its ratings are never analysed.
practice = [it for it in map(json.loads, open(H / "v1" / "items.jsonl"))
            if it["task"] == "FiQA2018" and it["arm"] == "generated" and it["phase"] == 2][:2]
for it in practice:
    q = uid("practice|" + it["item_id"])
    app_items[q] = {"topic": "Money", "kind": "question", "task_line": TASKLINE["FiQA2018"][2], "query": it["query"],
                    "docs": [{"id": uid("practice|" + it["item_id"] + "|" + d["doc_id"]), "text": d["text"][:CAP]}
                             for d in it["docs"] if not d.get("attention")][:6]}
    queue.setdefault(hashlib.sha256(b"practice").hexdigest(), []).append({"q": q, "batch": 0, "round": 1})
(H / "app" / "data").mkdir(parents=True, exist_ok=True)
(H / "app" / "data" / "items.json").write_text(json.dumps(app_items))
(H / "app" / "data" / "queue.json").write_text(json.dumps(queue))
(H / "keys.json").write_text(json.dumps(keys, indent=1))
print("codes for", sorted(codes), "are in keys.json;", len(app_items), "questions;", {a: sum(1 for _ in q) for a, q in zip(sorted(codes), queue.values())})
