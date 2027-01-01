"""Rating app for the search results study.

Annotators sign in with a code and rate every result of every question from 0 to 3. Each answer is appended to
results/<hash of the code>.jsonl. With HF_TOKEN and RESULTS_REPO set, that folder is synced to a private dataset.
data/ holds opaque ids only: no model names, and nothing that marks a question as generated.
"""

import hashlib
import html
import json
import os
import threading
import time
from pathlib import Path

import gradio as gr

try:  # the Space's free GPU tier only starts when a GPU function is declared
    import spaces

    @spaces.GPU
    def _unused() -> None:
        pass
except ImportError:
    pass

HERE = Path(__file__).resolve().parent
ITEMS = json.loads((HERE / "data" / "items.json").read_text())
QUEUE = json.loads((HERE / "data" / "queue.json").read_text())
RESULTS = Path(os.environ.get("RESULTS_DIR", HERE / "results"))
RESULTS.mkdir(parents=True, exist_ok=True)
LOCK = threading.Lock()

if os.environ.get("HF_TOKEN") and os.environ.get("RESULTS_REPO"):
    from huggingface_hub import CommitScheduler, snapshot_download

    # the Space's disk is wiped on restart: fetch the ratings already pushed, then push every minute
    snapshot_download(os.environ["RESULTS_REPO"], repo_type="dataset", local_dir=RESULTS, allow_patterns=["*.jsonl"],
                      token=os.environ["HF_TOKEN"])
    CommitScheduler(repo_id=os.environ["RESULTS_REPO"], repo_type="dataset", folder_path=RESULTS, every=1,
                    private=True, token=os.environ["HF_TOKEN"], allow_patterns=["*.jsonl"])
else:
    print("HF_TOKEN or RESULTS_REPO not set: ratings stay on this machine", flush=True)

LEVELS = ["0 · Not about it", "1 · About it, but nothing useful", "2 · Something useful, but not enough on its own",
          "3 · Enough on its own", "Not sure"]
ASK = {"question": "How useful is this result for answering the question?",
       "claim": "How useful is this result for checking the statement?"}
CLEAR = {"question": "Is the question clear?", "claim": "Is the statement clear?"}
CLARITY = ["Yes", "Partly", "No"]
PRACTICE = hashlib.sha256(b"practice").hexdigest()

CSS = """
.gradio-container {max-width: 1180px !important; margin: 0 auto !important}
footer {display: none !important}
.card {border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 16px 20px;
       background: var(--background-fill-primary)}
.kicker {font-size: 12px; letter-spacing: .04em; text-transform: uppercase; color: var(--body-text-color-subdued);
         margin-bottom: 6px}
.kicker b {color: var(--color-accent)}
.query {font-size: 19px; font-weight: 600; line-height: 1.4}
.note {font-size: 13px; color: var(--body-text-color-subdued); margin-top: 8px}
.result {font-size: 16px; line-height: 1.65; white-space: pre-wrap; max-height: 62vh; overflow-y: auto}
.bar {display: flex; justify-content: space-between; font-size: 14px; color: var(--body-text-color-subdued)}
.track {height: 4px; border-radius: 2px; background: var(--border-color-primary); margin-top: 6px}
.fill {height: 4px; border-radius: 2px; background: var(--color-accent)}
#rating .wrap, #clarity .wrap {flex-direction: column; align-items: stretch; gap: 6px}
#rating label, #clarity label {width: 100%}
#login {max-width: 420px; margin: 8vh auto 0 auto}
#keys p {font-size: 12px; color: var(--body-text-color-subdued)}
.notice {color: var(--color-accent); font-size: 14px; font-weight: 600}
"""

# keys 0 to 3 pick a rating, Enter goes on, the left arrow goes back
KEYS = """
() => document.addEventListener('keydown', (e) => {
  const t = e.target;
  if (t.tagName === 'TEXTAREA' || t.tagName === 'BUTTON' || (t.tagName === 'INPUT' && t.type !== 'radio')) return;
  const click = (sel, n = 0) => { const el = document.querySelectorAll(sel)[n]; if (el) { el.click(); e.preventDefault(); } };
  if ('0123'.includes(e.key)) click('#rating input[type=radio]', Number(e.key));
  else if (e.key === 'Enter') click('#next');
  else if (e.key === 'ArrowLeft') click('#back');
})
"""


def notice(text: str) -> str:
    return f'<div class="notice">{html.escape(text)}</div>' if text else ""


def load(code: str) -> tuple[dict, dict, list]:
    """The latest rating per (question, result), the clarity answer per question, and the seconds per rating."""
    ratings, clarity, secs = {}, {}, []
    path = RESULTS / f"{code}.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("doc"):
                ratings[(r["q"], r["doc"])] = r["rating"]
            if r.get("clarity"):
                clarity[r["q"]] = r["clarity"]
            if r.get("seconds"):
                secs.append(r["seconds"])
    return ratings, clarity, secs


def save(row: dict) -> None:
    with LOCK, open(RESULTS / f"{row['code']}.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def unrated(q: str, ratings: dict) -> int | None:
    """The first unrated result of a question, or None when all are rated."""
    return next((di for di, d in enumerate(ITEMS[q]["docs"]) if (q, d["id"]) not in ratings), None)


def first_open(qs: list, ratings: dict) -> tuple[int, int]:
    """Where to resume: the first question with an unrated result."""
    for qi, q in enumerate(qs):
        di = unrated(q, ratings)
        if di is not None:
            return qi, di
    return len(qs), 0


def totals(state: dict) -> tuple[dict, int, int, int, int]:
    """Per round [questions done, questions, results rated, results], and the same four numbers overall."""
    rounds: dict[int, list[int]] = {}
    for q, rd in zip(state["order"], state["rounds"]):
        docs = ITEMS[q]["docs"]
        rated = sum((q, d["id"]) in state["ratings"] for d in docs)
        row = rounds.setdefault(rd, [0, 0, 0, 0])
        row[0] += rated == len(docs)
        row[1] += 1
        row[2] += rated
        row[3] += len(docs)
    return rounds, *(sum(r[k] for r in rounds.values()) for k in range(4))


def overview(state: dict) -> str:
    rounds, done_q, questions, done_r, results = totals(state)
    lines = [f"Done: **{done_q} of {questions}** questions · **{done_r:,} of {results:,}** results"]
    pace = sorted(x for x in state["secs"] if x <= 600)  # longer gaps are breaks
    if len(pace) >= 20 and done_r < results:
        hours = (results - done_r) * pace[len(pace) // 2] / 3600
        lines += ["", f"About {hours:.0f} hours left at your pace" if hours >= 1 else "Less than an hour left"]
    lines += ["", "| Round | Questions | Results |", "|---|---|---|"]
    lines += [f"| {rd} | {r[0]} of {r[1]} | {r[2]:,} of {r[3]:,} |" for rd, r in sorted(rounds.items())]
    return "\n".join(lines)


def view(state: dict):
    """Everything on screen for the current position."""
    qs, qi, di = state["order"], state["qi"], state["di"]
    _, _, _, done_r, results = totals(state)
    share = 100 * done_r // max(results, 1)
    track = f'<div class="track"><div class="fill" style="width:{share}%"></div></div>'
    hide = gr.update(visible=False)
    if qi >= len(qs):
        done = '<div class="card"><div class="query">All done. Thank you.</div></div>'
        return (f'<div class="bar"><span>Finished</span><span>100%</span></div>{track}', done, "", hide, hide, hide,
                overview(state))
    q = qs[qi]
    item = ITEMS[q]
    doc = item["docs"][di]
    kind = "Statement" if item["kind"] == "claim" else "Question"
    bar = (f'<div class="bar"><span>Question {qi + 1} of {len(qs)} · Result {di + 1} of {len(item["docs"])}</span>'
           f'<span>{share}%</span></div>{track}')
    question = (f'<div class="card"><div class="kicker"><b>{html.escape(item["topic"])}</b> · {kind}</div>'
                f'<div class="query">{html.escape(item["query"])}</div>'
                f'<div class="note">{html.escape(item["task_line"][:1].upper() + item["task_line"][1:])}</div></div>')
    result = (f'<div class="card"><div class="kicker">Result {di + 1} of {len(item["docs"])}</div>'
              f'<div class="result">{html.escape(doc["text"])}</div></div>')
    rated = state["ratings"].get((q, doc["id"]))
    return (bar, question, result,
            gr.update(value=state["clarity"].get(q), label=CLEAR[item["kind"]], visible=True),
            gr.update(value=rated if rated in LEVELS else None, label=ASK[item["kind"]], visible=True),
            gr.update(visible=True), overview(state))


def sign_in(code: str, state: dict):
    code = hashlib.sha256((code or "").strip().lower().encode()).hexdigest()
    if code not in QUEUE:
        return state, gr.update(visible=True), gr.update(visible=False), "Unknown code."
    ratings, clarity, secs = ({}, {}, []) if code == PRACTICE else load(code)  # practice starts fresh every time
    qs = [e["q"] for e in QUEUE[code]]
    qi, di = first_open(qs, ratings)
    state = {"code": code, "order": qs, "rounds": [e.get("round", 1) for e in QUEUE[code]], "qi": qi, "di": di,
             "ratings": ratings, "clarity": clarity, "saved_clarity": dict(clarity), "secs": secs,
             "shown": time.time()}
    return state, gr.update(visible=False), gr.update(visible=True), ""


def move(state: dict, qi: int, di: int, msg: str = ""):
    """Go to a position. Past the last question: to the first unrated result, or to the end when all are rated."""
    qs = state["order"]
    if qi >= len(qs):
        qi, di = first_open(qs, state["ratings"])
        if qi < len(qs):
            msg = notice("These results still need a rating.")
    state.update(qi=qi, di=di, shown=time.time())
    return (state, msg, *view(state))


def step(state: dict, clarity: str | None, rating: str | None, direction: int):
    """Save the answer if there is one, and move one result forward or back. Moving on without a rating is allowed."""
    code, qs, qi, di = state["code"], state["order"], state["qi"], state["di"]
    if qi >= len(qs):
        return (state, "", *view(state))
    q = qs[qi]
    item = ITEMS[q]
    if clarity:
        state["clarity"][q] = clarity
    if rating and not clarity:
        hint = notice(f"{CLEAR[item['kind']]} Answer once per {item['kind'].replace('claim', 'statement')}.")
        return (state, hint, *(gr.update() for _ in range(7)))  # leave the screen as it is, so the rating stays chosen
    doc = item["docs"][di]["id"]
    if rating and (state["ratings"].get((q, doc)) != rating or state["saved_clarity"].get(q) != clarity):
        seconds = round(time.time() - state["shown"], 1)
        save({"code": code, "q": q, "doc": doc, "rating": rating, "clarity": clarity, "seconds": seconds,
              "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
        state["ratings"][(q, doc)] = rating
        state["saved_clarity"][q] = clarity
        state["secs"].append(seconds)
    di += direction
    if di >= len(item["docs"]):
        qi, di = qi + 1, 0
    elif di < 0:
        qi, di = (qi - 1, len(ITEMS[qs[qi - 1]]["docs"]) - 1) if qi > 0 else (0, 0)
    return move(state, qi, di)


def jump(state: dict, direction: int):
    """Go to the start of the previous or the next question."""
    qs, qi, di = state["order"], state["qi"], state["di"]
    if qi >= len(qs):
        return (state, "", *view(state))
    if direction < 0:
        return move(state, *((qi, 0) if di > 0 or qi == 0 else (qi - 1, 0)))
    return move(state, qi + 1, 0)


THEME = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])

with gr.Blocks(title="Search results study", theme=THEME, css=CSS, js=KEYS) as demo:
    state = gr.State({})
    guide = (HERE / "GUIDELINES.md").read_text()
    with gr.Column(visible=True, elem_id="login") as login:
        gr.Markdown("## Search results study")
        code = gr.Textbox(label="Your code", max_lines=1)
        go = gr.Button("Start", variant="primary")
        login_msg = gr.Markdown()
        with gr.Accordion("How to rate", open=False):
            gr.Markdown(guide)
    with gr.Column(visible=False) as work:
        bar = gr.HTML()
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                question = gr.HTML()
                result = gr.HTML()
            with gr.Column(scale=2, min_width=320):
                clarity = gr.Radio(CLARITY, label=CLEAR["question"], elem_id="clarity")
                rating = gr.Radio(LEVELS, label=ASK["question"], elem_id="rating")
                msg = gr.HTML()
                with gr.Column() as nav:
                    with gr.Row():
                        back = gr.Button("Back", elem_id="back")
                        nxt = gr.Button("Next", variant="primary", elem_id="next")
                    with gr.Row():
                        prev_q = gr.Button("Previous question", size="sm", variant="secondary")
                        next_q = gr.Button("Next question", size="sm", variant="secondary")
                    gr.Markdown("Keys: 0 to 3 to rate, Enter for next, ← for back", elem_id="keys")
                with gr.Accordion("How to rate", open=False):
                    gr.Markdown(guide)
                with gr.Accordion("Progress", open=False):
                    progress = gr.Markdown()
    outs = [bar, question, result, clarity, rating, nav, progress]
    go.click(sign_in, [code, state], [state, login, work, login_msg]).then(view, state, outs)
    code.submit(sign_in, [code, state], [state, login, work, login_msg]).then(view, state, outs)
    nxt.click(lambda s, c, r: step(s, c, r, +1), [state, clarity, rating], [state, msg, *outs])
    back.click(lambda s, c, r: step(s, c, r, -1), [state, clarity, rating], [state, msg, *outs])
    prev_q.click(lambda s: jump(s, -1), [state], [state, msg, *outs])
    next_q.click(lambda s: jump(s, +1), [state], [state, msg, *outs])

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("HOST", "0.0.0.0"), server_port=int(os.environ.get("PORT", 7860)),
                ssr_mode=False)
