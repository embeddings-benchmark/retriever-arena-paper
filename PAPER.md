# From the paper to the code

The paper's figures, tables and numbers, with the script that makes each. The experiment on other ways of writing queries (C.2) is not included. Scripts are in `analysis/` unless a folder is given, and each starts with a description. The scripts' tables hold the paper's values, while the layout and captions of the paper's tables were edited by hand.

The last column names the experiment in [`experiments/`](experiments/README.md) that made the data. "Main runs" are the arena's runs on 28 tasks, published in [retriever-arena-results](https://github.com/embeddings-benchmark/retriever-arena-results) and [mteb/retriever-arena-runs](https://huggingface.co/datasets/mteb/retriever-arena-runs).

## Main text

| In the paper | Script | Data |
| --- | --- | --- |
| Figure 1, the icon in the title | `figures/svg_to_pdf.py` from `figure1.svg` and `icon.svg` | drawn by hand |
| Figure 2, annotators against the labels | `human_study/paper_outputs.py` → `study_sides.pdf` | `human_study/` |
| Figure 3, synthetic queries in our study | `human_study/paper_outputs.py` → `study_synthetic.pdf` | `human_study/` |
| Table 1, selecting a model | `human_study/selection_sensitivity.py` | `human_study/`, `larmor/` |
| Figure 4, NIST's winner | `plot_human_agreement.py` → `trec_pairs.pdf` | `trec_dl/` |
| Figure 5, users' ranking in MTEB Arena | `plot_humans.py` for the rankings and the resampled votes, `mteb_arena.py` for single votes | `mteb_arena_judge.py` |
| Figure 6, models trained on test queries | `plot_overfitting.py` → `overfitting.pdf` | `overfitting/` |
| Section 7, agreement with MTEB's labels | `main_table.py`, `judges.py`, `ranking_stability.py` | main runs |
| Figure 7, RCP-nDCG | `plot_rcp.py`, from `human_study/rcp_comparison.py`, `reranker_study.py` and `rcp_cost.py` | `rcp/`, `reranker_study/`, `human_study/` |

## Appendix

| In the paper | Script | Data |
| --- | --- | --- |
| A, Figure 8 | `figures/svg_to_pdf.py` from `judging.svg` | drawn by hand |
| A, Figure 9 | `plot_win_rates.py` | main runs |
| A, number of documents and comparisons | `text_numbers.py` | main runs |
| B, prompts | in the [retriever-arena](https://github.com/embeddings-benchmark/retriever-arena) package | |
| C.1, Table 2, length of the queries | `query_overlap.py`, `text_numbers.py` | main runs |
| C.2, other query writers | `judges.py` | main runs |
| C.2, BM25 over the 28 tasks | `bm25.py` | main runs |
| D, Tables 3, 4 and 5 | `appendix_lists.py` | MTEB |
| E.1, choice of the tasks | `text_numbers.py` | main runs |
| E.1, Table 6, agreement between annotators | `human_study/composition_table.py` | `human_study/` |
| E.2, Table 7, Figure 10 and the numbers in E | `human_study/paper_outputs.py`, `human_study/analyze.py` | `human_study/` |
| E.2, without one or two annotators | `human_study/robustness.py` | `human_study/` |
| E.3, Table 8, other tasks and models | `human_study/selection_sensitivity.py` | `human_study/`, `larmor/` |
| E.3, Table 9, LARMOR, random choice | `human_study/transfer_judge.py`, `human_study/transfer_larmor.py` | `human_study/`, `larmor/` |
| F, Table 10 | `reranker_study.py` → `reranker_study_humans.tex` | `reranker_study/` |
| F, Figure 11 | `plot_human_agreement.py` → `blind_margin.pdf` | `reranker_study/` |
| F, Figure 12 | `reranker_study_documents.py` → `document_grades.pdf` | `reranker_study/` |
| F, kinds of contests, gaps, rerankers | `reranker_study_slices.py` | `reranker_study/` |
| G, Table 11 | `trec_dl.py` | `trec_dl/` |
| G, single years, other pairs, ColBERTv2 | `experiments/trec_dl/by_year.py` | `trec_dl/` |
| H.1, Table 12 and the other runs | `experiments/overfitting/report.py`, `shared_documents.py`, and `arena_analyze.py` for queries that share a source document | `overfitting/` |
| H.2, Table 13, new queries | `experiments/overfitting/arena_analyze.py` | `overfitting/` |
| I, Table 14 | `main_table.py` | main runs |
| I, Figure 13 | `plot_top10.py` | main runs |
| I.1, Figure 14 | `per_task_data.py`, then `plot_per_task.py` | main runs |
| I.1, Table 15, missing labels | `per_task_data.py` and `split_half.py`, then `label_diagnostics.py` | main runs |
| I.1, Figure 15 | `sensitivity.py` | main runs |
| I.2, Figure 16 | `plot_overall.py` | main runs |
| I.2, Harrier and Yuan | `model_gaps.py` | main runs |
| I.3, Figure 17 | `plot_grades_vs_labels.py` | main runs |
| J.1, Table 16 | `judges.py` → `ablations.tex` | main runs |
| J.2, Table 17, and the judges' speed in K | `experiments/judges/analyze.py` | `judges/` |
| J.3, Table 18 | `qwen_bias.py` | main runs, `trec_dl/` |
| K, Figure 18 | `num_queries.py`, `num_documents.py` and `per_task_data.py`, then `plot_cost.py` | main runs |
| K, Figure 19 | `plot_cheap.py` | main runs |
| Section 8 and K, gaps between two models | `gap_width.py` | main runs |
| L, agreement with annotators | `human_study/rcp_comparison.py`, `reranker_study.py`, `reranker_study_documents.py` | `rcp/`, `reranker_study/`, `human_study/` |
| L, agreement with the labels | `main_table.py` | `rcp/` |
| K and L, judging time, calls and tokens | `rcp_cost.py` | `rcp/` |
| M, Table 19 | `appendix_tables.py` → `all_main.tex`, `all_writers.tex` | main runs |
| M, Table 20 | `appendix_tables.py` → `all_judges.tex` | main runs |

`num_models.py` is a further analysis of the same runs.
