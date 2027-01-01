# MTEB Gym human study: pre-registration (version 2, 2026-12-07)

Fixed before any human rating is collected, together with `analyze.py`, which implements every analysis below. Version 1
(2026-11-21, kept in `v1/`) was never rated. Changes after the first rating are listed at the end with dates.

## What the study tests
The paper compares the gym with human judgments made for other systems (rerankers), another corpus (MS MARCO) or few
models (8 in MTEB Arena). This study tests the gym in its own setting: embedding models, MTEB tasks, and both the tasks'
own questions and the questions the gym writes. It has three confirmatory tests.

- **H1 (who is right).** On original questions, in the contests where the labels and the gym both decide and name
  different models, annotators side with the gym more than half the time. One-sided test against 50%.
  We will describe a share below 60% as weak support, whatever its p-value.
- **H2 (the judge on generated questions).** The gym agrees with annotators as often on generated questions as on
  original ones: the difference in agreement lies within 10 points (two one-sided tests at 5%, that is, the 90% interval
  of the difference lies inside ±10). Ten points is less than half of the gap between the gym and the labels in the
  blind study of Schmidt et al. (25 points).
- **H3 (the query writer).** Generated questions rank the models as original ones do when annotators grade both. For
  every task and model pair we take the annotators' mean score gap on generated and on original questions. Over all 168
  pairs (6 tasks, 28 pairs) the correlation of the two gaps is positive: its 95% interval lies above 0. We report it
  next to its ceiling, the same correlation between two halves of the original questions.

Everything else is descriptive and is reported whatever it shows.

## Design
- **Tasks (6).** From our 28 tasks we first set aside those a non-expert cannot judge: code and mathematics (AoPS,
  LeetCode, Pony, both TheoremQA tasks, APPS, Stack Overflow, Robotics, CQADupStack Unix); expert domains (AILA Casedocs,
  CURE, TREC-COVID, NFCorpus, SciFact, FinQA); and tasks whose labels are not topical judgments or whose query is itself a
  document (SCIDOCS, ArguAna, Touché-2020). Ten remain. We rank them by their agreement between the gym and the labels
  (mean of the Spearman correlations with generated and with original queries, as in the paper's per-task table) and
  take the three highest and the three lowest.
  - Agree: FiQA-2018 (.92), BRIGHT Earth Science (.88), BRIGHT Biology (.85).
  - Disagree: FEVER (.25), Climate-FEVER (.30), HotpotQA (.61).
  - Not chosen: Psychology (.81), Sustainable Living (.71), CQADupStack Gaming (.68), Economics (.65).
- **Questions.** Per task, 40 original and 20 generated questions (DeepSeek-V4-Flash, the paper's query writer): a
  seeded random sample of the 100 per arm in mteb/gym-runs. No question is removed by hand. Original questions
  outnumber generated ones because H1 can only use questions that have labels. With 240 original questions, H1 has a
  power of about 93% if the true share is 65% and above 99% if it is 70% (simulation with questions as clusters).
- **Models (8).** Six spread over the gym's ranking, from first to second-last of 28 (Qwen3-Embedding-8B,
  Linq-Embed-Mistral, embeddinggemma-300m, e5-mistral-7b-instruct, bge-large-en-v1.5, BM25), and the two models that the
  gym and the labels rank most differently overall (harrier-oss-v1-0.6b and Yuan-embedding-2.0-en). Each model's top 5,
  merged and shuffled: about 18 results per question. Because the last two were chosen for their
  disagreement, we also report H1 and H2 with the first six models only.
- **Rating.** Each result on one scale, the four NIST TREC DL levels written as tests: 0 not about it (or only the same
  broad subject); 1 about it, but nothing useful; 2 something useful, but not enough on its own; 3 enough on its own.
  "Enough" means the answer for a question, and whether it is true or false for a statement. Or "not sure". One clarity
  rating per question (yes / partly / no). Results longer than 4,000 characters are shown cut at 4,000. Annotators may
  look ahead, but every result must be rated before a round counts, whatever the clarity rating.
- **Annotators.** 6, not authors, blind to models, methods, labels, grades and whether a question is original or
  generated. **Every question is rated by three annotators.** There are 20 groups of three; each group rates 18
  questions, three per task, so every pair of annotators shares 72 questions.
- **Size.** 360 questions, 180 per annotator, in three rounds of 60 that are each a balanced third of the study. The
  size is fixed. No comparison with the labels or the gym is run before all three rounds are finished. If an annotator
  cannot finish, the analysis uses the rounds that all six finished, and the paper reports this as a deviation.
- **Attention checks.** In one of six questions, one result from an unrelated collection is added (ten per annotator
  and round). A rating above 0 on it is a failed check.

## Scores
- A result's human grade is the mean of its three ratings. "Not sure" counts as missing, and the mean is taken over
  the ratings that remain. A result with no rating is removed from every model's list for that question, for every method. A question
  with fewer than two thirds of its results graded is dropped.
- A model's score on a question is nDCG@5 over its remaining results, with the grade as gain (as in the gym's own
  nDCG and in trec_eval) and the ideal ranking taken from all graded results of the question. The labels and the gym
  (JEV-27B, pointwise, grades scaled from 0–5 to 0–3) are scored on the same lists in the same way. Annotators grade the
  top 5 and not the top 10, because the merged top 10 of eight models is too long to rate with care.
- A contest is one question and one of its 28 model pairs. A method decides a contest when its two scores differ by at
  least 0.05, and annotators decide it under the same rule.
- All intervals come from a bootstrap that resamples questions (10,000 draws; 95% unless stated).

## Descriptive analyses
1. **Contests.** Agreement with annotators of the gym and of the labels on decided contests (original questions), with
   the paired difference; the measure of Schmidt et al. (contests where exactly one of the two matches the annotators,
   with its chance level); all of these per task.
2. **Model pairs.** Per task, the pairs that annotators separate on original questions (95% interval of the mean score
   gap excludes 0). For how many does each of these name the same winner: the labels, the gym, the gym with generated
   questions, and annotators on generated questions. Correlation of the annotators' gaps on generated and on original
   questions over all pairs.
3. **Documents.** How well the gym's grade and the labels separate results annotators find useful (mean rating at least
   2) from the others (AUC). Share of results without a label that annotators find useful, overall and by the gym's
   grade.
4. **Annotator agreement.** Krippendorff's alpha (interval), agreement within one step, reliability of one rating and of
   the mean of three (ICC), kappa on useful or not. On contests that two annotators and the gym decide: how often the
   second annotator agrees with the first, and how often the gym agrees with one annotator.
5. **Questions.** Clarity of original and generated questions per task.
6. **Models.** Mean score of each model by annotators, the gym and the labels. Harrier against Yuan. Whether the gym
   favours Qwen3-Embedding-8B (the judge is built on Qwen) or disfavours BM25 on generated questions, compared with
   annotators.
7. **Robustness of H1 and H2.** Contests decided at 0.02 and at 0.10; the majority vote of the three
   annotators, each scored by their own ratings, in place of their mean rating; ratings made binary; gain 2^grade − 1; only
   questions both annotators call clear; only the six models spread over the ranking; without questions that show a cut
   result; each annotator left out; the other judges (JEV-35B, decider-4B, DeepSeek-V4-Flash, Qwen3.8-27B).

## Predictions written down in advance
- On HotpotQA, generated questions will not rank the models as the original ones do, because the query writer joins
  unrelated facts. We expect the lowest correlation of gaps of the six tasks there, and low clarity ratings.
- On HotpotQA original questions, annotators may side with the labels in H1 contests, because the judge grades each
  result alone and does not know that a question needs two pages.

## Exclusions
An annotator who fails more than 20% of their attention checks is excluded, and their questions keep the other two
annotators' ratings. No other exclusions.

## Changes after the first rating
- **2026-12-13, interim look.** The first rating was collected on 2026-12-09. On 2026-12-13 one annotator's file was
  complete, with a median of 1 second per result (all 30 attention checks passed). At the study lead's request, we
  compared this one file with the gym and the labels on that day, before the other annotators had finished. This departs
  from "no comparison is run before all three rounds are finished". The design, the tests and `analyze.py` were not
  changed. The paper reports the look and this annotator's timing, and gives H1 to H3 with and without this annotator
  (the leave-one-annotator-out analysis already listed under robustness).
- **2026-12-14, annotators are authors.** The design says the annotators are not authors. All six are co-authors of
  the paper. In the app they are blind to models, methods, labels, grades and whether a question is original or
  generated, as planned. The paper states that the annotators are authors.
- **2026-12-14, ratings entered outside the app's pace.** Two annotators' ratings were saved at under 3 seconds per
  result (3,379 and, so far, 3,184 results). One of them asked on 2026-12-13 to rate in a spreadsheet and enter the
  ratings with a browser tool, which the study lead allowed. How the other file was made is still to be confirmed.
  These files have no usable time per result. The paper reports this, and H1 to H3 with each annotator left out.
- **2026-12-14, second interim look.** At the study lead's request, we compared all ratings collected so far with the
  gym and the labels, and the two finished files with each other. The design, the tests and `analyze.py` were not changed.
- **2026-12-16, third interim look.** Two annotators' files were complete (3,367 and 3,379 results); the other four held
  76 ratings together. At the study lead's request, we compared the two complete files with the gym and the labels,
  together and each alone. The design, the tests and `analyze.py` were not changed.
- **2026-12-17, further analyses of the same two files.** While drafting the paper's text, we ran descriptive analyses
  on the two complete files of the third look: the clarity ratings per task, the best result's grade per question, and
  the HotpotQA contests one by one. No new ratings had arrived. The design, the tests and `analyze.py` were not changed.
- **2026-12-17, a third annotator's ratings entered outside the app.** One annotator rated 9 questions in the app (173
  results) and the other 171 questions in a local interface that they built from the app's downloadable questions and
  results. They sent a file of 3,216 ratings in the app's format, with one time per question and no time per result
  (171 questions in 105 minutes). We checked the file against their assignment (every rating belongs to it, no
  duplicates, valid answers, all 28 attention checks in it passed) and compared it with the two complete files only
  (identical grade on 61% and 63% of shared results, within one step on 97%). It was not compared with the gym or the
  labels. On 2026-12-17 we appended the file to this annotator's ratings as received; nothing was removed. One question
  of theirs is still incomplete (6 of 20 results). The questions and results they could download carry no model names,
  labels, grades or marks of which questions are generated. The paper reports that three annotators entered ratings
  outside the app, and H1 to H3 with each annotator left out.
- **2026-12-17, fourth interim look.** Three annotators' files were complete or nearly so (3,389 of 3,403, 3,367 and
  3,379 results); the other three held 31 ratings together. At the study lead's request, we compared the three files
  with the gym and the labels, together, in pairs and one alone. The design, the tests and `analyze.py` were not changed.
- **2026-12-17, one further descriptive analysis of the same three files.** After the fourth look we computed, per task,
  the share of results without a label that annotators rate useful. This analysis was not planned and is reported as
  exploratory. No new ratings had arrived. The design, the tests and `analyze.py` were not changed.
- **2026-12-18, a fourth annotator's ratings entered outside the app.** One annotator rated all 180 questions in a
  spreadsheet that lists their questions and results in the app's order, and sent it as a file (3,327 results, no time
  per result). We checked it against their assignment (every result of the assignment once, the texts match the
  study's, valid answers, one clarity answer per question, all 30 attention checks passed) and compared it with the
  three complete files only (identical grade on 64% to 69% of shared results, within one step on 97% to 98%). It was not
  compared with the gym or the labels. We wrote each row as a line in the app's format, marked `"source":
  "spreadsheet"`, and appended the lines to this annotator's ratings; nothing was removed. The annotator had rated six
  results in the app on 2026-12-12; the spreadsheet's answers for these results are the later ones and count, as the
  design says (the latest answer wins). The paper reports that four annotators entered ratings outside the app, and H1
  to H3 with each annotator left out.
- **2026-12-18, fifth interim look.** Four annotators' files were complete (3,403, 3,367, 3,327 and 3,379 results); the
  other two held 68 ratings together. At the study lead's request, we compared the four files with the gym and the
  labels, together, with each left out and one alone, and repeated the exploratory per-task share of useful results
  without a label. The design, the tests and `analyze.py` were not changed.
- **2026-12-20, sixth interim look.** Five annotators' files were complete or nearly so (3,403, 3,367, 3,327, 3,379 and
  3,377 of 3,379 results; the fifth of these was entered in the app); the sixth held 26 ratings. At the study lead's
  request, we compared the five files with the gym and the labels, together and with each left out, and repeated the
  exploratory per-task share of useful results without a label. The design, the tests and `analyze.py` were not changed.
- **2026-12-20, agreement between annotators by task.** At the study lead's request, we tabulated the composition of
  the study (queries, results and ratings per task) and the agreement between annotators per task (Krippendorff's
  alpha, the share of pairs of ratings within one step, alpha with each annotator left out). This is descriptive and
  not in the plan. It compares annotators with each other only, not with the gym or the labels.
- **2026-12-20, figures of the study and one exploratory comparison.** At the study lead's request, we drew figures of
  the planned analyses on the five complete files (the share of results that annotators find useful by the gym's
  grade, and the score gaps of test 3 as a scatter), and added one comparison that is not in the plan: for each task,
  the correlation over the eight models between their mean scores under the annotators' grades and under the gym, and
  the same for the labels. It is exploratory and reported as such whatever it shows. The paper's interim numbers were
  updated from four to five annotators.
- **2026-12-20, model selection (exploratory).** At the study lead's request, a further comparison that is not in the
  plan, on the five complete files: per task, which of the eight models each method (the gym, the labels, and always
  choosing the overall best model) would select, and how much lower that model scores under the annotators' grades than
  the annotators' best model. It is exploratory and reported as such whatever it shows.
- **2026-12-22, the sixth annotator's ratings, and late changes by the fifth.** The sixth annotator's file is complete
  (3,326 results, 30 of 30 attention checks passed). 3,313 of these ratings were saved within 37 minutes on 2026-12-22,
  at a median of 0.3 seconds per result, so they were not made at the app's pace. How they were made is still to be
  confirmed. Of the 26 results this annotator had first rated on 2026-12-13, 13 have another grade now; the later
  answer counts, as the design says. The fifth annotator changed 242 grades on 71 queries on 2026-12-20, after the
  download used for the sixth interim look; the later answers count. On these results, identical grades with the other
  annotators fell from 52% to 39%. Two annotators (B and F) gave identical grades on 85% of their shared results; the
  other 14 pairs did so on 55% to 73%. These checks compared annotators with each other only. No rating was removed.
- **2026-12-22, final analysis.** All 360 queries have three ratings. We now run `analyze.py`, unchanged, on all six
  files, and the exploratory analyses already listed above. Not in the plan, and written down before running: H1 to H3
  (a) with each pair of annotators left out, in particular B and F together, and (b) with the fifth annotator's answers
  as they were before the changes of 2026-12-20. Hash of the list of sha256 sums of the rating files:
  49c28efadb9e22785b7351dc55bade5f7bcf9273d83968a35554857c35633461
- **2026-12-22, selection with synthetic queries, judged on original queries (exploratory).** After the final analysis, a
  reader of the draft asked whether a model selected with synthetic queries is the best one on original queries. Not in
  the plan; defined before running. Per task, each method picks one of the eight models: (1) the gym, by its default
  score (JEV-27B, pointwise, nDCG@10) on the 100 synthetic queries; (2) the task's labels, by nDCG@10 on up to 100
  original queries; (3) the overall leaderboard, that is Qwen3-Embedding-8B on every task; (4) and (5) the two parts of
  LARMOR (Khramtsova et al., 2024) that need no LLM judge, on the same 100 synthetic queries: Q (the documents a query
  was written from are its only relevant ones, nDCG@10) and QF (reciprocal rank fusion, k = 60, of the 28 models' top
  100, scored by rank-biased overlap, p = 0.9); (6) a random pick (the mean over the eight models). The loss is the
  annotators' mean nDCG@5 of their best model on the 40 original queries minus that of the pick, in points. We also give
  the Spearman correlation of each method's ranking of the eight models with the annotators'. Intervals resample the
  original queries (10,000 draws). It is reported as exploratory whatever it shows.
- **2026-12-22, full LARMOR in the same comparison (exploratory).** Defined before running, reported whatever it shows.
  LARMOR (Khramtsova et al., 2024) with FLAN-T5-XXL, its best size, and the settings of its released code, on the same
  100 synthetic queries per task, so only the way of judging differs from the gym. The 28 models' top 1,000 are fused
  (reciprocal rank, k = 60). QFJ: the LLM judges the top 100 of the fused list with LARMOR's query and document prompt
  ("Highly Relevant" counts), the documents a query was written from are added, and models are scored by nDCG@10. QFR:
  the LLM re-ranks the same 100 documents (setwise, heapsort, two children, top 10, 32 query and 128 passage tokens),
  and models are scored by rank-biased overlap with this list. Full LARMOR fuses the two rankings of the eight models by
  reciprocal rank; a tie goes to the model with the higher QFJ score. QF is recomputed as in the released code (overlap
  with p = 1 over 1,000 documents); the earlier entry used p = 0.9 over 100. Loss, Spearman correlation and intervals as
  in the previous entry.
- **2026-12-25, RCP-nDCG on the study's original queries (exploratory).** At the study lead's request; not in the plan,
  defined before running, reported whatever it shows. The ratings are final and the gym's and the labels' results on them
  are known. RCP-nDCG (Schmidt et al., 2026) was run in November 2026 with its own recipe and gpt-oss-120b on 100
  original queries of each task. These scores cover all 4,475 results rated on the 240 original queries (checked, with no
  look at agreement). It has no scores for the synthetic queries. A model's score is nDCG@5 over the rated results with
  RCP's released `gain` as gain, as `analyze.py` does for the gym and the labels, and the same .05 decides a contest.
  Main comparison: how often RCP agrees with the annotators over the contests that both decide, next to the gym's and
  the labels' share, and the difference gym minus RCP with a paired 95% interval (queries resampled, 10,000 draws).
  Also: (1) the same on contests that the annotators, the gym and RCP all decide; (2) contests where the gym and RCP name
  different models, and those where exactly one of them matches the annotators; (3) contests where RCP and the labels name
  different models; (4) RCP's share per task; (5) the model pairs that the annotators separate, and how many of their
  winners RCP names; (6) AUC for useful results; (7) the loss of the model that RCP selects per task, and (8) the main
  comparison at thresholds .02 and .10. An interval of the main difference that includes 0 is described as no clear
  difference, not as equality.
- **2026-12-29, how far model selection depends on the tasks and models (exploratory).** A reader of the draft noted that
  the intervals of the selection comparison (entries of 2026-12-22) resample queries only, while the six tasks and two of
  the eight models were chosen on purpose. Not in the plan; defined before running, reported whatever it shows. The
  losses per task and the overall result are already known. Same data, choices and loss as `transfer_larmor.py`, for the
  gym, the task's labels, the top model on MTEB and full LARMOR. (1) A table with each method's choice and loss per task.
  (2) The mean loss and the difference to the gym with each task left out in turn, with intervals that resample queries
  as before (10,000 draws). (3) The same comparison with only the six models spread over the gym's ranking, without
  harrier-oss-v1-0.6b and Yuan-embedding-2.0-en; every method chooses among the six, and the loss is to the annotators'
  best of the six. (4) Intervals that resample the six tasks and, within each drawn task, the queries. With six tasks,
  these are rough.
- **2026-12-30, is it the method or the judge? (exploratory).** Two independent readers of the draft noted that the
  selection comparison changes the method and the judge at once: LARMOR runs with FLAN-T5-XXL and the gym with JEV-27B.
  Not in the plan; defined before running, reported whatever it shows. The results of the gym with JEV-27B and of LARMOR
  with FLAN-T5-XXL are already known. Same tasks, synthetic queries, retrieved lists, loss and intervals as in the
  entries of 2026-12-22 (`transfer_larmor.py`). We fill in the other two cells of method x judge.
  (A) LARMOR with JEV-27B. Everything as in the entry on full LARMOR, but JEV-27B answers instead of FLAN-T5-XXL. QFJ:
  a `choice` between "Highly Relevant", "Somewhat Relevant" and "Not Relevant"; a document counts if the first has the
  highest probability. QFR: a `choice` between the three passages. (A1, main) texts cut as LARMOR cuts them, for QFJ to
  512 FLAN-T5 tokens per document and for QFR to 128 per passage and 32 per query. (A2) longer texts, as the gym's judge
  gets them: 16,000 characters per document in QFJ and 4,000 per passage in QFR, with the whole query. Neither gets the
  task instruction, as LARMOR has none. QFJ and QFR are also given alone.
  (B) The gym with FLAN-T5-XXL. The pool of all 28 models' top 10 is judged with LARMOR's QFJ prompt and settings. Highly
  Relevant gives 2, Somewhat Relevant 1, any other answer 0, and a model's score is nDCG@10 with these gains and the
  pool's ten best as the ideal ranking. Judgments that LARMOR's run already has are reused.
  For each: the choice and loss per task, the mean and largest loss, the difference to the gym with JEV-27B with 95%
  intervals (queries resampled, 10,000 draws), and the mean Spearman correlation with the annotators' ranking. For (A1)
  also the difference to LARMOR with FLAN-T5-XXL. An interval that includes 0 is described as no clear difference. If
  LARMOR with JEV-27B does about as well as the gym, the paper says that the judge explains most of the gain.
