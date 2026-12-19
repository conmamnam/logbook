#!/usr/bin/env bash
# Recompute every score file in results/ from the run outputs in outputs/ (download the outputs archive first, README.md).
# No GPU and no model call; takes a few minutes. Each script writes results/<name>.json and prints a short table.
# The IRCoT first-sentence cut (analysis/ircot_cut_benchmark500.py, score_ircot_qwen14.py --cut) needs spaCy from IRCoT's
# environment; its outputs are already in the archive, so it is not rerun here.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:analysis
PY=${PY:-uv run python}
run() { echo "== $*"; $PY -W ignore "$@"; }

run analysis/replay_engine.py                                             # code check: every engine run rebuilt from its trace
run analysis/score_benchmark500.py                                        # preregistered hypotheses: main table, paired stats
run analysis/complementarity.py --root outputs/main --sample benchmark500  # complementarity (hard-question share)
run analysis/score_postlock.py                                            # baselines and ablations added after the test
run analysis/score_bm25_retriever.py                                      # Logbook with IRCoT's BM25 retriever
run analysis/score_ircot_qwen14.py                                        # IRCoT with Qwen2.5-14B
run analysis/score_scale14.py                                             # 14B column of the ablations, scale table
run analysis/replay_amendment6.py                                         # no-traceability ablation, replayed from traces
run analysis/score_noverifier.py                                          # no-verifier ablation, undetermined questions
run analysis/score_selective.py                                           # selective view of recording vs blocking
run analysis/score_signal.py                                              # EM by recorded status and agreement
run analysis/report_numbers_v9.py                                         # routes, tau curve, Self-Ask behaviour
run analysis/score_oracle_routing.py                                      # oracle routing over the baselines (thesis)
run analysis/score_strict.py                                              # strict scoring without aliases (thesis)
run analysis/semantic_judge/collect.py                                    # answers of the main-table systems, blinded items
run analysis/semantic_judge/score_semantic_judge.py                       # accuracy judged by meaning (appendix)
echo "done: results/*.json"
