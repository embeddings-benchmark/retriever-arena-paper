# Experiments

The scripts in `main_runs/` make the arena's results on 28 tasks. The others made the files in `../data/`, which the scripts in `../analysis/` turn into tables and figures. They need GPUs. The files they wrote are in the `paper/` folder of [mteb/retriever-arena-runs](https://huggingface.co/datasets/mteb/retriever-arena-runs).

The judge is `autotrust/JEV-27B` and the query writer is DeepSeek-V4-Flash, both served with vLLM as in the ["Serving with vLLM"](https://github.com/embeddings-benchmark/retriever-arena#choosing-the-judge-and-generator) section of the arena's README. `URL` below is the server's address, such as `http://localhost:8001/v1`. `ARENA_RUNS_LOCAL` must point to a local copy of mteb/retriever-arena-runs.

Each script starts with a description and its usage.

Besides the packages in `pyproject.toml`, ColBERTv2 and the judge decider-4b need extras of the arena: `uv pip install "retriever-arena[colbert,decider] @ git+https://github.com/embeddings-benchmark/retriever-arena"`.

`../analysis/` reads copies of some results. After a new run, copy them:

| From | To `../data/` |
| --- | --- |
| `trec_dl/final_results.json` | `trec_dl/agreement.json` |
| `trec_dl/pair_gaps.json`, `trec_dl/significant_pairs.json` | `trec_dl/` |
| `v2/out/scores.csv` of `OVERFITTING_DATA` | `overfitting/test_queries.csv` |
| `out/all.csv` of `OVERFITTING_DATA` | `overfitting/arena_queries.csv` |

To repeat an analysis without a GPU, start from the published files:

| Experiment | Where its files in `paper/` go | Then run |
| --- | --- | --- |
| `trec_dl/` | `queries/`, `predictions/`, `grades/` and `verdicts/` to `trec_dl/cache/`, and `results/` to `trec_dl/results/` | steps 1, 3 and 4 |
| `overfitting/` | all of it to `OVERFITTING_DATA` | `prep.py`, `prep_training_queries.py`, `arena_analyze.py`, and step 7 |
| `larmor/` | all of it to `LARMOR_DATA` | `prep.py`, then the scripts in `../human_study/` |
| `judges/` | all of it to `judges/` | `trec_dl/` as above, then `analyze.py` |

## `main_runs/`: 28 tasks, 28 models, every judge and query writer

`run.py` holds the settings of every run in the paper. `W` is a query writer, `J` a judge, and `Q` is a query writer or `original`. The names are at the top of the script. decider-4b runs on the GPU of the same machine, so leave `URL` out for it.

1. `run.py generate W URL` writes 100 queries per task.
2. `run.py encode Q MODEL` retrieves with one model of `models.json`. Run it once per model.
3. `run.py judge J Q URL` grades the results and writes one record per task. With `--pairwise`, the judge compares pairs of models instead.

`run.py check` compares the settings with the published records and needs no GPU.

An LLM writes other queries every time, so a new run gives slightly different numbers. To continue from the paper's queries, results and grades, copy the folders of mteb/retriever-arena-runs into the arena's cache, as the script describes.

## `trec_dl/`: TREC Deep Learning 2019 and 2020

1. `build_subcorpus.py` takes from MS MARCO the 97 judged queries, every passage NIST judged and BM25's top 1,000 passages per query.
2. `run.py generate URL` writes 100 synthetic queries, `run.py encode MODEL` retrieves with one model of `models.json`, and `run.py judge URL` grades and compares the results.
3. `nist_scores.py` scores each model with NIST's labels.
4. `final_results.py` compares the two leaderboards, and `significant_pairs.py` counts how often the arena picks NIST's winner. After that, `by_year.py` does the same for each year and without a correction for many pairs.

`freeze.txt` and `freeze-tf4.txt` record the packages of the two environments we ran, from before the rename. The second is for models that need transformers 4. The packages come from PyPI and, for torch, from `--extra-index-url https://download.pytorch.org/whl/cu128`. To install one, replace its `mteb-gym` line by `retriever-arena @ git+https://github.com/embeddings-benchmark/retriever-arena`.

## `overfitting/`: models trained on test queries

Set `OVERFITTING_DATA` to a folder for the data, results and grades.

1. `prep.py` collects the documents, labels, queries and published grades of the three tasks. `prep_training_queries.py` adds the benchmarks' training queries and Natural Questions.
2. `new_queries.py generate URL` writes new synthetic queries, and `new_queries.py encode MODEL` retrieves for them with one of the 28 models.
3. `arena_train.py BASE TASK arena|benchmark|base` trains a model on the arena's synthetic queries and grades, or on labelled test queries. `arena_retrieve_new.py` retrieves with these models for the new queries.
4. `arena_judge.py URL` and `arena_judge_new.py URL` grade the documents that have no grade yet, and `arena_analyze.py` scores these models.
5. `train.py BASE TASK ARM NEGATIVES LR TAG` trains the models of the paper's main experiment: on 100 test queries (`leaked`), on the benchmark's training queries (`honest`) or on Natural Questions (`general`). It retrieves with every checkpoint. `train_all.sh` lists the commands for all models.
6. `judge.py URL` grades the documents that these models add. It needs the grades of step 4.
7. `analyze.py` scores and ranks every checkpoint, `report.py` prints the numbers in the paper, and `shared_documents.py` splits the gains by whether training and test queries share relevant documents.

## `larmor/`: LARMOR on the arena's synthetic queries

Set `LARMOR_DATA` to a folder for its files.

1. `prep.py` writes the queries, the models' results and the fused top 100. `texts.py` writes the documents' text.
2. `flan.py judge TASK ...` runs LARMOR's judgments and setwise lists with FLAN-T5-XXL, and `flan.py pool TASK ...` grades the rest of the models' results. `jev.py URL short|long TASK ...` does the first with JEV-27B, on shorter or longer texts.
3. `score.py out|jev-short|jev-long TASK ...` ranks the models with them.

## `rcp/`: RCP-nDCG on the arena's pools

1. `export_pools.py --all` writes the queries, documents and results of each task in the format of [rcp-ndcg](https://github.com/cohere-ai/rcp-ndcg).
2. `task.yaml` and `judge_gpt_oss.yaml` are the configuration for running it, with the authors' own recipe and gpt-oss-120b.
3. `time_judge.py --judge autotrust/JEV-27B --url URL --out FOLDER` measures the time JEV-27B takes on the same pools.

## `reranker_study/`: the blind study of Schmidt et al.

Set `RCP_NDCG` to a clone of [rcp-ndcg](https://github.com/cohere-ai/rcp-ndcg) with its data downloaded, including `fabianschmidt-cohere/rcp-ndcg-external-validation`.

1. `rebuild_lists.py` rebuilds the two top-5 lists of each text contest and checks them against the documents that the annotators graded.
2. `build_items.py` and `build_all_items.py` write one item per contest to `items.jsonl` and `items_all.jsonl`, with the documents as the arena's judges see them. ViDoRe pages are images.
3. `judge_contests.py ITEMS OUT URL` judges the text contests with JEV-27B, and `judge_contests_vl.py ITEMS OUT URL` the page images with JEV-27B-VL. The second takes the address without `/v1`.
4. `analyze.py` computes the agreement on the rebuilt text contests. The paper's table comes from `../analysis/reranker_study.py`.

## `judges/`: the judges against human judgments

This needs the results of `trec_dl/`, the file `items_all.jsonl` of `reranker_study/`, and `RCP_NDCG` as above.

1. `judge.py --judge NAME --url URL --out FOLDER` grades the text contests of the reranker study and the TREC Deep Learning results with one judge, and measures its speed. Leave `--url` out for decider-4b, and add `--llm` for Qwen3.8-27B.
2. `analyze.py` compares the judges.
