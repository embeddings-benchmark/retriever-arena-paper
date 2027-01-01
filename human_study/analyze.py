"""Analysis of the MTEB Gym human study, as fixed in PREREGISTRATION.md. Written before the first rating.

    python analyze.py --ratings <folder with one <hash>.jsonl per annotator> [--rounds N] [--out results]

Reads items.jsonl, method_grades.jsonl and keys.json from this folder. Prints the report and writes results.json.
A human grade is the mean of the two annotators' ratings of a result. A model's score on a question is nDCG@5 over the
results that have a human grade, with the grade as gain. A contest is one question and one pair of models; a method decides it when its two
scores differ by at least 0.05. Every interval resamples questions (10,000 draws).
"""
import argparse, collections, hashlib, itertools, json
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
GYM, JUDGES = "JEV-27B", ["JEV-27B", "JEV-35B", "decider-4B", "DeepSeek-V4-Flash", "Qwen3.8-27B"]
TASKS = ["FiQA2018", "BrightEarthScienceRetrieval", "BrightBiologyRetrieval",
         "HotpotQAHardNegatives", "FEVERHardNegatives", "ClimateFEVERHardNegatives"]
HARRIER, YUAN, QWEN, BM25 = ("microsoft/harrier-oss-v1-0.6b", "IEITYuan/Yuan-embedding-2.0-en",
                             "Qwen/Qwen3-Embedding-8B", "mteb/baseline-bm25s")
SPREAD = [QWEN, "Linq-AI-Research/Linq-Embed-Mistral", "google/embeddinggemma-300m", "intfloat/e5-mistral-7b-instruct",
          "BAAI/bge-large-en-v1.5", BM25]
DISC = 1 / np.log2(np.arange(2, 7))
B = 10_000


# ---------------------------------------------------------------- data
def load(ratings_dir):
    items = [json.loads(l) for l in open(H / "items.jsonl")]
    keys = json.loads((H / "keys.json").read_text())
    who = {hashlib.sha256(c.encode()).hexdigest(): a for a, c in keys["codes"].items()}
    mg = collections.defaultdict(dict)
    for l in open(H / "method_grades.jsonl"):
        r = json.loads(l); mg[r["item_id"]][r["doc_id"]] = r
    rating, clarity = collections.defaultdict(dict), collections.defaultdict(dict)   # latest answer wins
    for f in sorted(Path(ratings_dir).glob("*.jsonl")):
        a = who.get(f.stem)
        if a is None: continue
        for l in f.read_text().splitlines():
            r = json.loads(l); item = keys["questions"].get(r["q"])
            if item is None: continue                       # a question of an earlier version of the study
            if r.get("doc") in keys["documents"]:
                x = r["rating"]; rating[(item, keys["documents"][r["doc"]])][a] = int(x[0]) if x[0].isdigit() else None
            if r.get("clarity"): clarity[item][a] = r["clarity"]
    return items, mg, rating, clarity


def complete_rounds(items, rating):
    """The number of rounds that all annotators have finished (every result answered, 'Not sure' included)."""
    done = 0
    for rd in sorted({i["round"] for i in items}):
        if all(a in rating.get((i["item_id"], d["doc_id"]), {}) for i in items if i["round"] == rd
               for d in i["docs"] for a in i["annotators"]):
            done = rd
        else:
            break
    return done


# ---------------------------------------------------------------- scores
def ndcg(lists, gain):
    """nDCG@5 of every model; gain: result -> gain, over exactly the results that count for this question."""
    ideal = sorted(gain.values(), reverse=True)[:5]; idcg = float(np.dot(ideal, DISC[:len(ideal)]))
    out = {}
    for m, l in lists.items():
        g = [gain[d] for d in l if d in gain]           # results without a human grade are removed for every method
        out[m] = float(np.dot(g, DISC[:len(g)])) / idcg if idcg > 0 else 0.0
    return out


def question_scores(items, mg, rating, cfg):
    """Per usable question: every method's score for every model, plus what the later analyses need."""
    gain = (lambda g: 2 ** g - 1) if cfg["exp"] else (lambda g: g)     # the gym's own nDCG uses the grade as gain
    out = []
    for it in items:
        shown = [d["doc_id"] for d in it["docs"] if not d.get("attention")]
        per = {a: {} for a in it["annotators"] if a not in cfg["drop"]}
        for d in shown:
            for a, r in rating.get((it["item_id"], d), {}).items():
                if a in per and r is not None: per[a][d] = (float(r >= 2) if cfg["binary"] else float(r))
        human = {d: float(np.mean([per[a][d] for a in per if d in per[a]])) for d in shown if any(d in per[a] for a in per)}
        if not per or len(human) < 2 / 3 * len(shown): continue
        g = mg[it["item_id"]]
        lists = {m: l for m, l in it["lists"].items() if cfg["models"] is None or m in cfg["models"]}
        sc = {"human": ndcg(lists, {d: gain(v) for d, v in human.items()})}
        for j in JUDGES:    # the judge's 0-5 grade on the annotators' 0-3 scale
            sc[j] = ndcg(lists, {d: gain((float(g[d][j] * 3 / 5 >= 1.5) if cfg["binary"] else g[d][j] * 3 / 5)) for d in human})
        if it["arm"] == "original":
            sc["labels"] = ndcg(lists, {d: gain(float(g[d]["labels"] > 0) if cfg["binary"] else g[d]["labels"]) for d in human})
        both = [d for d in human if all(d in per[a] for a in per)] if len(per) >= 2 else []
        if len(both) >= 2 / 3 * len(shown):              # for the comparison with a second annotator
            sub = {m: [d for d in l if d in both] for m, l in lists.items()}
            for k, a in enumerate(per):
                sc[f"ann{k}"] = ndcg(sub, {d: gain(per[a][d]) for d in both})
            sc["gym_both"] = ndcg(sub, {d: gain(g[d][GYM] * 3 / 5) for d in both})
            if it["arm"] == "original": sc["labels_both"] = ndcg(sub, {d: gain(g[d]["labels"]) for d in both})
        out.append(dict(item=it, sc=sc, human=human, per=per, lists=lists))
    return out


def side(s, a, b, th):
    return 0 if abs(s[a] - s[b]) < th else (1 if s[a] > s[b] else -1)


# ---------------------------------------------------------------- statistics
def boot_ratio(num, den, rng, q=(2.5, 97.5)):
    """Share sum(num)/sum(den) over questions, with a bootstrap interval that resamples questions."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if den.sum() == 0: return dict(est=None, n=0, questions=0)
    idx = rng.integers(0, len(num), (B, len(num)))
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = num[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.nanpercentile(draws, q)
    return dict(est=100 * num.sum() / den.sum(), lo=100 * lo, hi=100 * hi, k=int(num.sum()), n=int(den.sum()),
                questions=int((den > 0).sum()), p_le_half=float(np.nanmean(draws <= .5)), draws=draws)


def fmt(r, p=False):
    if r.get("est") is None: return "no contests"
    s = f"{r['est']:.1f}% [{r['lo']:.1f}, {r['hi']:.1f}] ({r['k']}/{r['n']} on {r['questions']} questions)"
    return s + (f", p = {max(r['p_le_half'], 1 / B):.4f}" if p else "")


def count(qs, f, th):
    """Per question: (hits, contests) of f(sides) over the model pairs; f returns None, True or False."""
    num, den = [], []
    for q in qs:
        models = sorted(q["lists"]); k = n = 0
        for a, b in itertools.combinations(models, 2):
            def s(m):
                if m == "majority":   # the list more annotators prefer, each by their own ratings
                    return int(np.sign(sum(side(v, a, b, th) for k, v in q["sc"].items() if k.startswith("ann"))))
                return side(q["sc"][m], a, b, th) if m in q["sc"] else 0
            r = f(s, a, b)
            if r is not None: n += 1; k += bool(r)
        num.append(k); den.append(n)
    return num, den


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg): return None
    allv = np.concatenate([pos, neg]); order = allv.argsort(kind="mergesort"); ranks = np.empty(len(allv))
    sv = allv[order]; i = 0
    while i < len(sv):                                    # mean ranks for ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]: j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def alpha_interval(units):
    """Krippendorff's alpha with interval distances; units: lists of the ratings given to one result."""
    units = [u for u in units if len(u) >= 2]; vals = np.array([v for u in units for v in u], float); n = len(vals)
    do = sum(sum((x - y) ** 2 for x in u for y in u) / (len(u) - 1) for u in units) / n
    de = 2 * n * vals.var() * n / (n * (n - 1))           # mean squared difference over all pairs of values
    return 1 - do / de


# ---------------------------------------------------------------- the report
def primary(qs, th, rng, gym=GYM, ref="human"):
    orig = [q for q in qs if q["item"]["arm"] == "original"]; gen = [q for q in qs if q["item"]["arm"] == "generated"]
    h1 = lambda s, a, b: None if not (s(ref) and s("labels") and s(gym) and s("labels") != s(gym)) else s(gym) == s(ref)
    agree = lambda m: (lambda s, a, b: None if not (s(ref) and s(m)) else s(m) == s(ref))
    one = lambda s, a, b: None if not s(ref) or (s(gym) == s(ref)) == (s("labels") == s(ref)) else s(gym) == s(ref)
    r = dict(h1=boot_ratio(*count(orig, h1, th), rng), exactly_one=boot_ratio(*count(orig, one, th), rng),
             gym_original=boot_ratio(*count(orig, agree(gym), th), rng), labels_original=boot_ratio(*count(orig, agree("labels"), th), rng),
             gym_generated=boot_ratio(*count(gen, agree(gym), th), rng))
    # chance for "exactly one": a tie of one method can count only for the other (Schmidt et al., Appendix H.3)
    dis = sum(count(orig, lambda s, a, b: True if s(ref) and s("labels") and s(gym) and s("labels") != s(gym) else None, th)[0])
    og = sum(count(orig, lambda s, a, b: True if s(ref) and s(gym) and not s("labels") else None, th)[0])
    ol = sum(count(orig, lambda s, a, b: True if s(ref) and s("labels") and not s(gym) else None, th)[0])
    r["exactly_one_chance"] = 100 * (dis + og) / max(2 * dis + og + ol, 1)
    if r["gym_generated"].get("est") is not None and r["gym_original"].get("est") is not None:
        d = 100 * (r["gym_generated"]["draws"] - r["gym_original"]["draws"])      # independent resamples of the two arms
        r["h2_diff"] = dict(est=r["gym_generated"]["est"] - r["gym_original"]["est"], lo90=float(np.nanpercentile(d, 5)), hi90=float(np.nanpercentile(d, 95)))
    num_g, den_g = count(orig, agree(gym), th); num_l, den_l = count(orig, agree("labels"), th)
    idx = rng.integers(0, len(orig), (2000, len(orig))) if orig else np.zeros((1, 0), int)
    ng, dg, nl, dl_ = (np.asarray(x, float) for x in (num_g, den_g, num_l, den_l))
    with np.errstate(invalid="ignore", divide="ignore"):
        dd = 100 * (ng[idx].sum(1) / dg[idx].sum(1) - nl[idx].sum(1) / dl_[idx].sum(1))   # paired: same questions
    r["gym_minus_labels"] = dict(lo=float(np.nanpercentile(dd, 2.5)), hi=float(np.nanpercentile(dd, 97.5))) if orig else {}
    return r


def gaps(qs, task, arm, method, rng, n=2000):
    """Mean score difference of every model pair on one task and arm, and whether its 95% interval excludes zero."""
    rows = [q for q in qs if q["item"]["task"] == task and q["item"]["arm"] == arm and method in q["sc"]]
    if not rows: return {}
    models = sorted(rows[0]["lists"]); M = np.array([[q["sc"][method][m] for m in models] for q in rows])
    idx = rng.integers(0, len(M), (n, len(M))); out = {}
    for i, j in itertools.combinations(range(len(models)), 2):
        d = M[:, i] - M[:, j]; bs = d[idx].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
        out[(models[i], models[j])] = (float(d.mean()), bool(lo > 0 or hi < 0))
    return out


def gap_correlation(qs, rng, n=2000, splits=500):
    """H3. Correlation, over all model pairs and tasks, between the annotators' mean score gaps on generated and on
    original questions. Interval: questions resampled within task and arm. Ceiling: the same correlation between two
    halves of the original questions, next to generated half against original half (same number of questions)."""
    M = {}
    for t in TASKS:
        for arm in ("original", "generated"):
            rows = [q for q in qs if q["item"]["task"] == t and q["item"]["arm"] == arm]
            if len(rows) < 4: return None
            models = sorted(rows[0]["lists"]); M[(t, arm)] = np.array([[q["sc"]["human"][m] for m in models] for q in rows])
    i, j = np.triu_indices(M[(TASKS[0], "original")].shape[1], 1)
    g = lambda X: X.mean(0)[i] - X.mean(0)[j]
    r = lambda a, b: float(np.corrcoef(np.concatenate(a), np.concatenate(b))[0, 1])
    pick = lambda X: X[rng.integers(0, len(X), len(X))]
    def halves(X): p = rng.permutation(len(X)); return X[p[:len(X) // 2]], X[p[len(X) // 2:]]
    est = r([g(M[(t, "generated")]) for t in TASKS], [g(M[(t, "original")]) for t in TASKS])
    draws = [r([g(pick(M[(t, "generated")])) for t in TASKS], [g(pick(M[(t, "original")])) for t in TASKS]) for _ in range(n)]
    oo, go = [], []
    for _ in range(splits):
        h = {t: halves(M[(t, "original")]) for t in TASKS}
        oo.append(r([g(h[t][0]) for t in TASKS], [g(h[t][1]) for t in TASKS]))
        go.append(r([g(halves(M[(t, "generated")])[0]) for t in TASKS], [g(h[t][1]) for t in TASKS]))
    per = {t: float(np.corrcoef(g(M[(t, "generated")]), g(M[(t, "original")]))[0, 1]) for t in TASKS}
    return dict(est=est, lo=float(np.percentile(draws, 2.5)), hi=float(np.percentile(draws, 97.5)), pairs=len(i) * len(TASKS),
                half_original=float(np.mean(oo)), half_generated=float(np.mean(go)), per_task=per)


def report(items, mg, rating, clarity, rounds, out_dir):
    rng = np.random.default_rng(20261207)
    items = [i for i in items if i["round"] <= rounds]
    base = dict(drop=set(), binary=False, exp=False, models=None)
    qs = question_scores(items, mg, rating, base)
    P, res = print, {}
    P(f"# MTEB Gym human study: rounds 1-{rounds}, {len(items)} questions, {len(qs)} usable\n")

    P("## Attention checks (share rated above 0; an annotator above 20% is excluded)")
    att, drop = collections.defaultdict(list), set()
    for it in items:
        for d in it["docs"]:
            if d.get("attention"):
                for a, r in rating.get((it["item_id"], d["doc_id"]), {}).items(): att[a].append(r is not None and r > 0)
    for a in sorted(att):
        P(f"- {a}: {sum(att[a])}/{len(att[a])} failed"); drop |= {a} if np.mean(att[a]) > .2 else set()
    if drop:
        P(f"- excluded: {sorted(drop)}"); base["drop"] = drop; qs = question_scores(items, mg, rating, base)

    P("\n## Confirmatory tests")
    r = primary(qs, .05, rng); res["primary"] = {k: {x: y for x, y in v.items() if x != "draws"} if isinstance(v, dict) else v for k, v in r.items()}
    P(f"- **H1.** Original questions, contests where the gym and the labels name different models: annotators side with the gym in {fmt(r['h1'], p=True)} (one-sided against 50%).")
    if "h2_diff" in r:
        d = r["h2_diff"]; ok = d["lo90"] > -10 and d["hi90"] < 10
        P(f"- **H2.** The gym agrees with annotators in {fmt(r['gym_generated'])} on generated questions and {fmt(r['gym_original'])} on original ones. "
          f"Difference {d['est']:+.1f} points, 90% CI [{d['lo90']:+.1f}, {d['hi90']:+.1f}]: {'equivalent' if ok else 'NOT shown equivalent'} within 10 points.")
    h3 = gap_correlation(qs, rng)
    if h3:
        res["h3"] = h3
        P(f"- **H3.** Annotators' score gaps between models on generated and on original questions, {h3['pairs']} model pairs over six tasks: "
          f"r = {h3['est']:+.2f} [{h3['lo']:+.2f}, {h3['hi']:+.2f}] (supported if the interval lies above 0). With half the questions: generated against original {h3['half_generated']:+.2f}, "
          f"original against original {h3['half_original']:+.2f} (the ceiling). Per task: " + ", ".join(f"{t} {v:+.2f}" for t, v in h3["per_task"].items()) + ".")
    if r["h1"].get("est") is not None and r["h1"]["est"] < 60: P("- Note: an H1 share below 60% is weak support, whatever its p-value.")
    P("\n## Descriptive results\n### Contests")
    P(f"- Labels agree with annotators in {fmt(r['labels_original'])} (original questions). Gym minus labels, same questions: 95% CI [{r['gym_minus_labels'].get('lo', float('nan')):+.1f}, {r['gym_minus_labels'].get('hi', float('nan')):+.1f}] points.")
    P(f"- Exactly one of the two matches the annotators: it is the gym in {fmt(r['exactly_one'])}; chance {r['exactly_one_chance']:.1f}%.")
    P("- Per task (H1 | gym on original | gym on generated | labels on original):")
    for t in TASKS:
        x = primary([q for q in qs if q["item"]["task"] == t], .05, rng)
        short = lambda v: "none" if v.get("est") is None else f"{v['est']:.0f}% [{v['lo']:.0f}, {v['hi']:.0f}] ({v['k']}/{v['n']})"
        P(f"  - {t}: {short(x['h1'])} | {short(x['gym_original'])} | {short(x['gym_generated'])} | {short(x['labels_original'])}")
        res.setdefault("per_task", {})[t] = {k: {a: b for a, b in v.items() if a != "draws"} for k, v in x.items() if isinstance(v, dict)}

    P("\n### Model pairs (per task; a pair is separated when the 95% interval of the annotators' score gap excludes 0)")
    tot, X, Y, pt = collections.Counter(), [], [], {}
    for t in TASKS:
        ho, hg = gaps(qs, t, "original", "human", rng), gaps(qs, t, "generated", "human", rng)
        lo_, go, gg = gaps(qs, t, "original", "labels", rng), gaps(qs, t, "original", GYM, rng), gaps(qs, t, "generated", GYM, rng)
        if not ho or not hg: continue
        sep = [p for p in ho if ho[p][1]]; same = lambda g, ps: sum(np.sign(g[p][0]) == np.sign(ho[p][0]) for p in ps)
        x, y = [ho[p][0] for p in ho], [hg[p][0] for p in ho]; X += x; Y += y; rr = float(np.corrcoef(x, y)[0, 1])
        sg = [p for p in hg if hg[p][1]]
        c = dict(sep=len(sep), labels=same(lo_, sep), gym=same(go, sep), gym_gen=same(gg, sep), human_gen=same(hg, sep),
                 sep_gen=len(sg), gym_on_gen=sum(np.sign(gg[p][0]) == np.sign(hg[p][0]) for p in sg))
        tot.update(c); pt[t] = dict(c, r=rr)
        P(f"  - {t}: {len(sep)}/{len(ho)} pairs separated on original questions. Same winner: labels {c['labels']}, gym {c['gym']}, "
          f"gym with generated questions {c['gym_gen']}, annotators on generated questions {c['human_gen']}. Gaps on generated vs original: r = {rr:+.2f}.")
    if X:
        P(f"- Pooled: {tot['sep']} separated pairs. Same winner: labels {tot['labels']}, gym {tot['gym']}, gym with generated questions {tot['gym_gen']}, "
          f"annotators on generated questions {tot['human_gen']}. On generated questions annotators separate {tot['sep_gen']} pairs and the gym names their winner on {tot['gym_on_gen']}. "
          f"Gaps on generated vs original, all pairs: r = {np.corrcoef(X, Y)[0, 1]:+.2f}.")
        res["pairs"] = dict(pooled=dict(tot, r=float(np.corrcoef(X, Y)[0, 1])), per_task=pt)

    P("\n### Documents (useful: mean rating of at least 2)")
    for arm in ("original", "generated"):
        rows = [(q["human"][d] >= 2, mg[q["item"]["item_id"]][d]) for q in qs if q["item"]["arm"] == arm for d in q["human"]]
        if not rows: continue
        pos = [g for u, g in rows if u]; neg = [g for u, g in rows if not u]
        line = f"- {arm}: {len(rows)} results, {100 * len(pos) / len(rows):.0f}% useful. AUC gym {auc([g[GYM] for g in pos], [g[GYM] for g in neg]):.3f}"
        res.setdefault("documents", {})[arm] = dict(n=len(rows), auc_gym=auc([g[GYM] for g in pos], [g[GYM] for g in neg]))
        if arm == "original":
            a = auc([g["labels"] for g in pos], [g["labels"] for g in neg]); line += f", labels {a:.3f}"
            unl = [(u, g[GYM]) for u, g in rows if g["labels"] <= 0]; lab = [u for u, g in rows if g["labels"] > 0]
            line += (f". Without a label: {len(unl)} results, {100 * np.mean([u for u, _ in unl]):.0f}% useful. With a label: {len(lab)}, "
                     f"{100 * np.mean(lab):.0f}% useful." if lab and unl else "")
            bins = [(lo, [u for u, g in unl if lo <= g < lo + 1 or (lo == 4 and g == 5)]) for lo in range(5)]
            line += " Results without a label, by the gym's grade: " + ", ".join(f"{lo}-{lo + 1}: {100 * np.mean(u):.0f}% of {len(u)}" for lo, u in bins if u)
            res["documents"][arm].update(auc_labels=a, unlabelled=len(unl), unlabelled_useful=float(np.mean([u for u, _ in unl])) if unl else None)
        P(line + ".")

    P("\n### Annotator agreement and the second-annotator comparison")
    units = [[r for r in rating.get((i["item_id"], d["doc_id"]), {}).values() if r is not None] for i in items for d in i["docs"] if not d.get("attention")]
    units = [u for u in units if len(u) >= 2]
    if units:
        k = max(len(u) for u in units); arr = np.array([u for u in units if len(u) == k], float); m = arr.mean(1)
        msb = k * ((m - arr.mean()) ** 2).sum() / (len(arr) - 1); msw = ((arr - m[:, None]) ** 2).sum() / (len(arr) * (k - 1))
        pairs2 = np.array([(x, y) for u in units for x, y in itertools.combinations(u, 2)], float)
        a, bb = pairs2[:, 0] >= 2, pairs2[:, 1] >= 2; po = np.mean(a == bb); pu = np.mean(np.concatenate([a, bb])); pe = pu ** 2 + (1 - pu) ** 2
        res["agreement"] = dict(results=len(units), raters=k, alpha=alpha_interval(units), within_one=float(np.mean(np.abs(pairs2[:, 0] - pairs2[:, 1]) <= 1)),
                                exact=float(np.mean(pairs2[:, 0] == pairs2[:, 1])), icc1=float((msb - msw) / (msb + (k - 1) * msw)), icc_mean=float((msb - msw) / msb),
                                kappa_useful=float((po - pe) / (1 - pe)))
        g = res["agreement"]
        P(f"- {g['results']} results with at least two ratings: Krippendorff's alpha (interval) {g['alpha']:.3f}; two annotators within one step {100 * g['within_one']:.1f}%, "
          f"identical {100 * g['exact']:.1f}%; reliability of one rating {g['icc1']:.3f}, of the mean of {k} {g['icc_mean']:.3f}; kappa on useful or not {g['kappa_useful']:.3f}.")
    def ceiling(rows, method):
        """Per question, over model pairs and pairs of annotators who both decide (and the method decides): how often the
        second annotator agrees with the first, and how often the method agrees with one of them."""
        sec, met, den = [], [], []
        for q in rows:
            anns = [v for kk, v in q["sc"].items() if kk.startswith("ann")]; models = sorted(q["lists"]); a_ = b_ = n = 0
            for x, y in itertools.combinations(models, 2):
                gm = side(q["sc"][method], x, y, .05) if method in q["sc"] else 0
                if not gm: continue
                for s1, s2 in itertools.combinations([side(v, x, y, .05) for v in anns], 2):
                    if s1 and s2: n += 1; a_ += s1 == s2; b_ += ((gm == s1) + (gm == s2)) / 2
            sec.append(a_); met.append(b_); den.append(n)
        sec, met, den = (np.asarray(v, float) for v in (sec, met, den))
        if den.sum() == 0: return None
        idx = rng.integers(0, len(den), (2000, len(den)))
        with np.errstate(invalid="ignore", divide="ignore"):
            d = 100 * (met[idx].sum(1) - sec[idx].sum(1)) / den[idx].sum(1)
        return dict(second=100 * sec.sum() / den.sum(), method=100 * met.sum() / den.sum(), n=int(den.sum()),
                    lo=float(np.nanpercentile(d, 2.5)), hi=float(np.nanpercentile(d, 97.5)))
    cq = [q for q in qs if "ann0" in q["sc"]]
    c = ceiling(cq, "gym_both")
    if c:
        res["ceiling"] = c
        P(f"- Contests that two annotators and the gym decide ({c['n']}): the second annotator agrees with the first in {c['second']:.1f}%, "
          f"the gym agrees with one annotator in {c['method']:.1f}%. Gym minus second annotator: 95% CI [{c['lo']:+.1f}, {c['hi']:+.1f}] points.")
        cl = ceiling([q for q in cq if "labels_both" in q["sc"]], "labels_both")
        if cl: P(f"- Original questions, contests that the labels decide ({cl['n']}): second annotator {cl['second']:.1f}%, labels {cl['method']:.1f}%. Labels minus second annotator: [{cl['lo']:+.1f}, {cl['hi']:+.1f}].")

    P("\n### Questions")
    for arm in ("original", "generated"):
        line = []
        for t in TASKS:
            c = [x for i in items if i["task"] == t and i["arm"] == arm for x in clarity.get(i["item_id"], {}).values()]
            if c: line.append(f"{t} {100 * np.mean([x == 'Yes' for x in c]):.0f}%")
        P(f"- Clear ('Yes') on {arm} questions: " + ", ".join(line))

    P("\n### Models")
    for arm in ("original", "generated"):
        rows = [q for q in qs if q["item"]["arm"] == arm]
        if not rows: continue
        models = sorted(rows[0]["item"]["lists"]); mean = lambda m_: {m: float(np.mean([q["sc"][m_][m] for q in rows if m_ in q["sc"]])) for m in models}
        hm, gm = mean("human"), mean(GYM); lm = mean("labels") if arm == "original" else None
        P(f"- {arm} (mean nDCG@5 by annotators / gym" + (" / labels" if lm else "") + "): " + ", ".join(
            f"{m.split('/')[-1]} {hm[m]:.3f}/{gm[m]:.3f}" + (f"/{lm[m]:.3f}" if lm else "") for m in sorted(models, key=hm.get, reverse=True)))
    hy = lambda who: (lambda s, a, b: None if {a, b} != {HARRIER, YUAN} or not s("human") or (who and not s(who)) else
                      (s("human") == (1 if a == HARRIER else -1) if not who else s(who) == s("human")))
    oq = [q for q in qs if q["item"]["arm"] == "original"]
    P(f"- Harrier against Yuan, all questions: annotators prefer Harrier in {fmt(boot_ratio(*count(qs, hy(None), .05), rng))}. "
      f"Original questions: the gym names the annotators' choice in {fmt(boot_ratio(*count(oq, hy(GYM), .05), rng))}, the labels in {fmt(boot_ratio(*count(oq, hy('labels'), .05), rng))}.")
    for name, model, sub in (("Qwen3-Embedding-8B (the judge is built on Qwen)", QWEN, qs), ("BM25 on generated questions", BM25, [q for q in qs if q["item"]["arm"] == "generated"])):
        inv = lambda s, a, b: None if model not in (a, b) or not (s("human") and s(GYM)) else s(GYM) == s("human")
        oth = lambda s, a, b: None if model in (a, b) or not (s("human") and s(GYM)) else s(GYM) == s("human")
        sign = lambda s, a, b: None if model not in (a, b) or not (s("human") and s(GYM)) or s(GYM) == s("human") else s(GYM) == (1 if a == model else -1)
        P(f"- {name}: the gym agrees with annotators in {fmt(boot_ratio(*count(sub, inv, .05), rng))} of its contests and {fmt(boot_ratio(*count(sub, oth, .05), rng))} of the others. "
          f"Where they disagree, the gym favours it in {fmt(boot_ratio(*count(sub, sign, .05), rng))}.")

    P("\n### Robustness of H1 and H2 (H1 share | gym on generated minus original)")
    def line(name, q2, th=.05, gym=GYM, ref="human"):
        x = primary(q2, th, rng, gym, ref); d = x.get("h2_diff", {})
        P(f"- {name}: {fmt(x['h1'])} | {d.get('est', float('nan')):+.1f} [{d.get('lo90', float('nan')):+.1f}, {d.get('hi90', float('nan')):+.1f}]")
        res.setdefault("robustness", {})[name] = dict(h1=x["h1"].get("est"), h1_n=x["h1"].get("n"), h2=d.get("est"))
    for th in (.02, .10): line(f"a contest is decided at {th:.2f}", qs, th)
    line("majority vote of the annotators instead of their mean rating", [q for q in qs if "ann0" in q["sc"]], ref="majority")
    line("ratings as useful or not", question_scores(items, mg, rating, dict(base, binary=True)))
    line("gain 2^grade - 1", question_scores(items, mg, rating, dict(base, exp=True)))
    line("only the six models spread over the ranking", question_scores(items, mg, rating, dict(base, models=SPREAD)))
    cut = {i["item_id"] for i in items if any(len(d["text"]) > 4000 for d in i["docs"])}
    line("without questions that show a cut result", [q for q in qs if q["item"]["item_id"] not in cut])
    clear = {i for i, c in clarity.items() if c and all(x == "Yes" for x in c.values())}
    line("questions both annotators call clear", [q for q in qs if q["item"]["item_id"] in clear])
    for a in sorted({a for i in items for a in i["annotators"]} - base["drop"]):
        line(f"without annotator {a}", question_scores(items, mg, rating, dict(base, drop=base["drop"] | {a})))
    for j in JUDGES[1:]: line(f"judge {j}", qs, gym=j)

    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "results.json").write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else None))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings", default=str(H / "app" / "results"))
    ap.add_argument("--rounds", type=int, default=0, help="rounds to analyse (default: all rounds that every annotator finished)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    items, mg, rating, clarity = load(a.ratings)
    rounds = a.rounds or complete_rounds(items, rating)
    if not rounds: raise SystemExit("no round has been finished by all annotators yet")
    report(items, mg, rating, clarity, rounds, a.out)
