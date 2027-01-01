# Human study

Six annotators graded the top five results of eight models for 360 queries, on six tasks. The annotators are authors of the paper and appear here as A to F.

| File | What it holds |
| --- | --- |
| `PREREGISTRATION.md` | The plan, written before the first rating, and a dated log of every later change |
| `COMMITMENT.md` | The hashes of the plan and the study files, recorded as the study went on |
| `items.jsonl` | The queries, and the documents that each model returned |
| `assignment.csv`, `attention.jsonl` | Which annotator rates which query, and the attention checks |
| `ratings/` | The ratings as entered, one file per annotator. A result can have several lines, and the last one counts |
| `keys.json` | The query and document behind each id in the ratings |
| `method_grades.jsonl` | The labels' and the judges' grades for every result |
| `app/` | The app for rating, with the annotators' guidelines |

## Run the analyses

```bash
cd human_study
python analyze.py --ratings ratings            # the analyses in the plan
python composition_table.py ratings out.tex ABCDEF final    # agreement between annotators
```

These also need `ARENA_RUNS_LOCAL`, a local copy of [mteb/retriever-arena-runs](https://huggingface.co/datasets/mteb/retriever-arena-runs):

```bash
python rcp_comparison.py                       # RCP-nDCG on the study's queries
python transfer_larmor.py ratings              # picking a model with synthetic queries: the arena and LARMOR
python transfer_judge.py ratings               # the same, with each method on each judge
python selection_sensitivity.py ratings        # the same, leaving out tasks and models
```

The last three also need `LARMOR_DATA`. Copy `paper/larmor/` of the dataset to a folder, then run `experiments/larmor/prep.py` with the same folder to add the inputs.

`paper_outputs.py` writes the study's numbers, tables and figures into the paper's LaTeX folder. `build_study.py`, `export_app_data.py` and `method_grades.py` made the study files.

## Changes for the release

The annotators' sign-in codes are replaced by A to F in `keys.json`, `app/data/queue.json` and `ratings/`. A rating file is named by the SHA-256 of its letter. For this reason `queue.json` no longer matches its hash in `COMMITMENT.md`. The other files with a hash are unchanged. In them, the arena has its old name, MTEB Gym, synthetic queries are called "generated", and some paths are those of our machine.
