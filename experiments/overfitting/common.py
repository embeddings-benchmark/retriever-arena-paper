"""Paths, tasks and loaders shared by the scripts of this folder."""

import json
import os
from pathlib import Path

H = Path(os.environ.get("OVERFITTING_DATA", "work"))  # data, predictions and grades of this experiment
R = Path(os.environ["ARENA_RUNS_LOCAL"])  # a local copy of mteb/retriever-arena-runs
V = H / "v2"  # the models trained on test queries or on training queries
for folder in (H, V):
    for name in ("data", "preds", "grades", "out"):
        (folder / name).mkdir(parents=True, exist_ok=True)
TASKS = ["FiQA2018", "NFCorpus", "SciFact"]
BASES = {
    "minilm": ("sentence-transformers/all-MiniLM-L6-v2", "", 256),
    "bge": ("BAAI/bge-base-en-v1.5", "Represent this sentence for searching relevant passages: ", 512),
}
WRITERS = {"deepseek": "DeepSeek-V4-Flash", "minimax": "MiniMax-M2.7", "qwen27b": "Qwen3.8-27B", "qwen4b": "Qwen3.5-4B"}
SETS = ["original", *WRITERS]


def J(p):
    return json.loads(Path(p).read_text())


def pdir(folder, s):
    """the folder of one query set in the published run data"""
    c = [
        d
        for d in Path(folder).iterdir()
        if ("-original-n100-s0" in d.name if s == "original" else WRITERS[s] in d.name)
    ]
    assert len(c) == 1, (folder, s, c)
    return c[0]


def qset(t):
    """the new synthetic queries of a task (seed 1)"""
    f = [f for f in (H / "cache" / "queries" / t).glob("*.json")]
    assert len(f) == 1
    return J(f[0])["queries"]


def roster(t, arm):
    """the 28 models' results on the new synthetic queries ("fresh") or on the test queries that no model saw ("heldout")"""
    ig = J(H / "data" / t / "meta.json")["ignore"]
    out = {}
    for m in (H / "cache" / "predictions" / t).iterdir():
        c = [d for d in m.iterdir() if ("-own-" in d.name) == (arm == "heldout") and list(d.glob("*_predictions.json"))]
        if not c:
            continue
        assert len(c) == 1
        out[m.name.split("@")[0]] = {
            q: {x: y for x, y in v.items() if not (ig and x == q)}
            for q, v in J(next(c[0].glob("*_predictions.json")))["default"]["test"].items()
        }
    return out
