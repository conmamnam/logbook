# Judging answers by meaning

Data and code for the paper's appendix "Judging Answers by Meaning" (Table 11). EM remains the main metric; this is a
descriptive check added after the test results were known.

## Procedure

1. `collect.py` reads the final answers of every system in the main table from `outputs/` and checks that the official EM
   reproduces the table. It then writes three files:
   - `answers.jsonl`: all 15,000 answers;
   - `items.jsonl`: the blinded judging items, one per dataset, question and distinct non-empty answer that is not correct under
     EM. There are 6,757 items, shuffled with seed 20261218, and they contain no system, LLM or run names;
   - `key.jsonl`: which answers each item covers.
2. The items were judged by Claude Opus 5.5 under `judge_rubric.md`, which was fixed before judging. The items were split into
   batches of 150, each judged in a new session that saw only the rubric and its batch.
3. The verdicts (`verdicts.jsonl`, one per item, with a short reason) were frozen before system names were restored. Their sha256
   is checked by the scoring script.
4. Validation:
   - one author labelled 200 random items (seed 7, stratified by dataset) without seeing the verdicts
     (`human_labels_200.jsonl`);
   - a new session re-judged 100 random items (seed 11) in a new order (`stability_100.jsonl`).

## Reproduce

```bash
PYTHONPATH=src uv run python -W ignore analysis/semantic_judge/collect.py   # needs outputs/; rewrites the three files identically
uv run python analysis/semantic_judge/score_semantic_judge.py                # writes results/semantic_judge_scores.json
```

## Scoring

An answer counts as correct when it is correct under EM, or when the judge marked it correct and did not flag the gold answer as
questionable. Empty answers count as incorrect.

## Results

| Check | Result |
|---|---|
| Author vs judge, correct/incorrect | 99.0% agreement, Cohen's κ = 0.95 |
| Author vs judge, scored outcome | κ = 0.90 |
| Author vs judge, questionable-gold flag | κ = 0.07 (not reported in the paper) |
| Re-judgement of 100 items | 100% agreement |
| Groups with the same gold and the same normalized answer | 5 of 508 groups received mixed verdicts |
