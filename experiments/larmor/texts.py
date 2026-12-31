"""The text of every document in a model's top 10, for `flan.py pool`."""

import json
import os

from retriever_arena import corpus as cm

W = os.environ.get("LARMOR_DATA", "work") + "/"
for t in [
    "FiQA2018",
    "BrightEarthScienceRetrieval",
    "BrightBiologyRetrieval",
    "HotpotQAHardNegatives",
    "FEVERHardNegatives",
    "ClimateFEVERHardNegatives",
]:
    D = json.load(open(W + t + ".in.json"))
    c = cm.load(t)
    x0 = D["items"][0]
    assert c.docs[x0["fused"][0]] == x0["docs"][0]
    s = {d for x in D["items"] for r in D["runs"].values() for d in r[x["qid"]][:10]}
    json.dump({d: c.docs[d] for d in s}, open(W + t + ".texts.json", "w"))
    print(t, len(s), flush=True)
