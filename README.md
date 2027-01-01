# Retriever Arena: paper

The analyses, figures and experiments behind the paper on [Retriever Arena](https://github.com/embeddings-benchmark/retriever-arena), which ranks embedding models on any corpus without relevance labels.

[`PAPER.md`](PAPER.md) lists the paper's figures, tables and numbers with their scripts.

| Folder | What it holds |
| --- | --- |
| `analysis/` | One script per table or figure |
| `tables/`, `figures/` | What those scripts write |
| `data/` | Their inputs that are not in the repositories below |
| `experiments/` | The arena's main runs and the experiments that made `data/`, described in [`experiments/README.md`](experiments/README.md) |
| `human_study/` | The human study: its plan, the ratings and the analyses, described in [`human_study/README.md`](human_study/README.md) |

The arena's records are in [retriever-arena-results](https://github.com/embeddings-benchmark/retriever-arena-results). Its queries, search results, grades and verdicts are in [mteb/retriever-arena-runs](https://huggingface.co/datasets/mteb/retriever-arena-runs).

## Reproduce a table or figure

```bash
uv venv -p 3.12 && uv pip install -r pyproject.toml
cd analysis
../.venv/bin/python main_table.py      # writes tables/main_table.csv and .tex
../.venv/bin/python plot_overall.py    # writes figures/overall.pdf and .png
```

Each script starts with a description of what it computes. The records, grades and corpora download by themselves. To use local copies instead, set:

- `ARENA_RESULTS`: the `results/` folder of retriever-arena-results
- `ARENA_RUNS_LOCAL`: a copy of mteb/retriever-arena-runs

The figures drawn by hand are SVG files in `figures/`, and `figures/svg_to_pdf.py` turns them into PDF.

`plot_cost.py`, `plot_per_task.py`, `plot_rcp.py` and `sensitivity.py` read tables that are already in `tables/`. Set `RECOMPUTE=1` to make `sensitivity.py` compute its table again.
