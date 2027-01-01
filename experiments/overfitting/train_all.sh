#!/bin/bash
# Every model of the paper's main overfitting experiment (Section 6), one after the other. Each line is one GPU job.
set -e
cd "$(dirname "$0")"
for base in minilm bge qwen; do
  python train.py $base x general random 1e-5 main                # Natural Questions only
  for task in FiQA2018 NFCorpus SciFact; do
    python train.py $base $task leaked random 1e-5 main           # on 100 labelled test queries: the nine models
    python train.py $base $task honest random 1e-5 main           # on the benchmark's training queries
    python train.py $base $task leaked mined 1e-5 mined           # the same two with harder negatives
    python train.py $base $task honest mined 1e-5 mined
  done
done
