# Experiments

These scripts made the files in `../data/`, which the scripts in `../analysis/` turn into tables and figures. They need GPUs. The files they wrote are in the `paper/` folder of [mteb/retriever-arena-runs](https://huggingface.co/datasets/mteb/retriever-arena-runs).

The judge is `autotrust/JEV-27B` and the query writer is DeepSeek-V4-Flash, both served with vLLM as in the ["Serving with vLLM"](https://github.com/embeddings-benchmark/retriever-arena#choosing-the-judge-and-generator) section of the arena's README. `URL` below is the server's address, such as `http://localhost:8001/v1`. `ARENA_RUNS_LOCAL` must point to a local copy of mteb/retriever-arena-runs.

## `trec_dl/`: TREC Deep Learning 2019 and 2020

1. `build_subcorpus.py` takes from MS MARCO the 97 judged queries, every passage NIST judged and BM25's top 1,000 passages per query.
2. `run.py generate URL` writes 100 synthetic queries, `run.py encode MODEL` retrieves with one model of `models.json`, and `run.py judge URL` grades and compares the results.
3. `nist_scores.py` scores each model with NIST's labels.
4. `final_results.py` compares the two leaderboards, and `significant_pairs.py` counts how often the arena picks NIST's winner.

`freeze.txt` and `freeze-tf4.txt` list the packages of the two environments. The second is for models that need transformers 4.

## `overfitting/`: models trained on test queries

Set `OVERFITTING_DATA` to a folder for the data, results and grades.

1. `prep.py` collects the documents, labels, queries and published grades of the three tasks. `prep_training_queries.py` adds the benchmarks' training queries and Natural Questions.
2. `new_queries.py generate URL` writes new synthetic queries, and `new_queries.py encode MODEL` retrieves for them.
3. `train.py` trains a model on 100 test queries (`leaked`), on the benchmark's training queries (`honest`) or on Natural Questions (`general`), and retrieves with its checkpoints.
4. `judge.py URL` grades the documents that no published model returned.
5. `analyze.py` scores and ranks every checkpoint, `report.py` prints the numbers in the paper, and `shared_documents.py` splits the gains by whether training and test queries share relevant documents.

`arena_train.py`, `arena_retrieve_new.py`, `arena_judge.py`, `arena_judge_new.py` and `arena_analyze.py` do the same for models trained on the arena's own queries and grades.

## `larmor/`: LARMOR on the arena's synthetic queries

Set `LARMOR_DATA` to a folder for its files.

1. `prep.py` writes the queries, the models' results and the fused top 100. `texts.py` writes the documents' text.
2. `flan.py` runs LARMOR's judgments and setwise lists with FLAN-T5-XXL, and `jev.py URL` runs them with JEV-27B.
3. `score.py` ranks the models with them.

## `judges/`: the judges against human judgments

1. `judge.py --judge NAME --url URL --out FOLDER` grades the text contests of the reranker study and the TREC Deep Learning results with one judge, and measures its speed. It needs the files of `trec_dl/` and `reranker_study/`.
2. `analyze.py` compares the judges.

## `rcp/`: RCP-nDCG on the arena's pools

1. `export_pools.py` writes the queries, documents and results of each task in the format of [rcp-ndcg](https://github.com/cohere-ai/rcp-ndcg).
2. `task.yaml` and `judge_gpt_oss.yaml` are the configuration for running it, with the authors' own recipe and gpt-oss-120b.
3. `time_judge.py` measures the time JEV-27B takes on the same pools.

## `reranker_study/`: the blind study of Schmidt et al.

Set `RCP_NDCG` to a clone of [rcp-ndcg](https://github.com/cohere-ai/rcp-ndcg) with its data downloaded, including `fabianschmidt-cohere/rcp-ndcg-external-validation`.

1. `rebuild_lists.py` rebuilds the two top-5 lists of each text contest and checks them against the documents that the annotators graded.
2. `build_items.py` and `build_all_items.py` write one item per contest, with the documents as the arena's judges see them. ViDoRe pages are images.
3. `judge_contests.py` judges the text contests with JEV-27B, and `judge_contests_vl.py` the page images with JEV-27B-VL.
4. `analyze.py` computes the agreement on the rebuilt text contests. The paper's table comes from `../analysis/reranker_study.py`.
