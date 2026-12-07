# Shared inputs and scoring

Everything a comparison holds equal across systems.

## Questions

The test sample `configs/samples/<dataset>_benchmark500.txt`: 500 answerable dev questions per dataset, in the question-type
proportions of the whole dev set, drawn with a fixed seed before the system's final version was designed (`engine.eval.samples`,
`write_benchmark500`; rule and exclusions in its `.meta.json`). MuSiQue and 2WikiMultihopQA test answers are not public, so dev
questions are used, as IRCoT does.

- `../ircot/adapter/make_benchmark500.py` writes IRCoT's input files (`processed_data/<dataset>/benchmark500.jsonl`) with IRCoT's
  own processing scripts.
- `make_benchmark500_questions.py` writes the same questions as `benchmark500/<dataset>.jsonl` (`id`, `question`, `answers`) for
  the other baselines.
- `tasr_calib/<dataset>.jsonl`: TASR's 100 calibration questions per dataset, from the tuning sample (train split).

## Corpus

One open corpus per dataset, built with IRCoT's rule (`engine.ingest.open_corpus`): 139,416 MuSiQue and 430,225
2WikiMultihopQA paragraphs, every gold paragraph of the test questions present. The same documents feed IRCoT's BM25 index
(Elasticsearch) and Logbook's E5 index (Qdrant).

## Answer extraction

`extract_answers.py` (evaluation plan, amendment 4), run on a baseline's saved output: when its answer marker ("answer is") is
missing, or its answer is empty or longer than ten words, one short call to the baseline's own LLM (fixed prompt, temperature 0,
at most 40 tokens) extracts the final answer, kept only if it is a non-empty phrase of at most ten words; otherwise the system's
own answer stays. Gold answers are never read. The main table reports Iter-RetGen and FLARE after extraction; raw scores are in
`results/postlock_scores.json`. IRCoT's answers are cut to their first sentence (`../ircot/adapter/first_sentence.py`), as fixed before the test.

## Scoring

`scoring/compare_ircot.py` and `scoring/official_score.py`: official EM and F1 of MuSiQue (`official_evaluation/musique`) and
2WikiMultihopQA (`official_evaluation/2wikimultihopqa`), with the gold aliases (MuSiQue `answer_aliases`; 2Wiki `id_aliases.json`
and nationality names). The analysis scripts (`analysis/`) call these functions for every system; paired bootstrap intervals
use 10,000 resamples with seed 42.
