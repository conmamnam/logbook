# Where each cited result file is

The written reports of the project (outside this repository) cite result files by their working path (`runs/...`). This table
gives the place of each file in this repository. The numbers are identical: every numeric value of the eleven paper files was
compared with the working copies the reports were built from, and none differs (the paper files of `postlock_scores.json` hold a
few extra entries).

## Results of the paper (recomputed by `analysis/reproduce.sh`)

| Path cited in the reports | Path here |
|---|---|
| `runs/benchmark500_scores.json` | `results/benchmark500_scores.json` |
| `runs/bm25_retriever_scores.json` | `results/bm25_retriever_scores.json` |
| `runs/complementarity_benchmark500.json` | `results/complementarity_benchmark500.json` |
| `runs/noverifier_scores.json` | `results/noverifier_scores.json` |
| `runs/oracle_routing_scores.json` | `results/oracle_routing_scores.json` |
| `runs/postlock_scores.json` | `results/postlock_scores.json` |
| `runs/replay_amendment6.json` | `results/replay_amendment6.json` |
| `runs/report_numbers_v9.json` | `results/report_numbers_v9.json` |
| `runs/scale14_scores.json` | `results/scale14_scores.json` |
| `runs/signal_scores.json` | `results/signal_scores.json` |
| `runs/strict_scores.json` | `results/strict_scores.json` |

## Results of earlier engine versions (kept as recorded, not rebuilt by this code)

These come from engines before Logbook (v4 to v8) and from the development of v9. They are kept so that the development
history described in the reports can be checked against the recorded numbers; the code in this repository is v9 and does not
rebuild them. Only the folder names of two archived runs inside the score files were renamed (an old working name replaced by
`engine`); no value was changed.

| Path cited in the reports | Path here | Content |
|---|---|---|
| `runs/score_v4_dev1000c/result.json` | `results/history/research/runs/score_v4_dev1000c/result.json` | engine v4 on a 1,000-question dev sample |
| `runs/score_fixedk/result.json` | `results/history/research/runs/score_fixedk/result.json` | fixed-k Self-Ask baselines, same sample |
| `runs/score_final_llama/result.json` | `results/history/research/runs/score_final_llama/result.json` | engine v8 vs IRCoT, final500, Llama |
| `runs/score_final_qwen/result.json` | `results/history/research/runs/score_final_qwen/result.json` | engine v8 vs IRCoT, final500, Qwen |
| `runs/report_numbers.json` | `results/history/research/runs/report_numbers.json` | routes and costs, engine v6 |
| `runs/report_numbers_v8.json` | `results/history/research/runs/report_numbers_v8.json` | routes and costs, engine v8 |
| `runs/report_numbers_v9dev.json` | `results/history/research/runs/report_numbers_v9dev.json` | routes and costs, v9 during development |
| `runs/pilot500_gate.json` | `results/history/research/runs/pilot500_gate.json` | blocking gate on the tuning sample |
| `runs/v8_dev/phase1_results.json` | `results/history/research/runs/v8_dev/phase1_results.json` | v8 design, phase 1 |
| `runs/v8_dev/decomp_results.json` | `results/history/research/runs/v8_dev/decomp_results.json` | v8 design, decomposition analysis |
| `runs/vm_final/engine_v8_open_hybrid_final500/musique/trace.jsonl` | release asset `history-final500.tar.gz`: `outputs/history/engine_v8_open_hybrid_final500/musique/trace.jsonl` | per-question trace of the final500 runs (engine v8 and IRCoT predictions, both LLMs) |

## Evaluation of the HR assistant (the product built on the engine)

| Path cited in the reports | Path here |
|---|---|
| `runs/ctu_2026-10-30/ctu_questions.jsonl` | `results/history/product/runs/ctu_2026-10-30/ctu_questions.jsonl` |
| `runs/eval_ctu_2026-11-01_recall/recall.json` | `results/history/product/runs/eval_ctu_2026-11-01_recall/recall.json` |
| `runs/ctu_2026-11-02_rerank_recall/recall.json` | `results/history/product/runs/ctu_2026-11-02_rerank_recall/recall.json` |

## Release assets

| File | sha256 | Content |
|---|---|---|
| `logbook-outputs.tar.gz` | `9cdb40282dfd428b7ca6d8204daecb7c6e111fed32d122fddfcc603c77b398ad` | outputs of every run of the paper (`outputs/main`, `outputs/postlock`), input of `analysis/reproduce.sh` |
| `history-final500.tar.gz` | `a14c2fce4d01634274dc8c4f739315563a8a03089a57659aff49d4d6114c3fcd` | final500 runs of engine v8 and IRCoT (`outputs/history`) |
