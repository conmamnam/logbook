# Logbook: Record, Don't Block

Code, configurations, evaluation plan and score files for **"Record, Don't Block: Verifier State for Training-Free Multi-Hop
RAG"**.

Logbook is a training-free multi-hop question-answering system. A one-pass reader and a stateful Self-Ask chain share one
retriever; an NLI verifier labels every fact of the chain (supported / unknown / conflicting), the label is *recorded* in the
chain's state instead of blocking the chain, and a fixed selection step returns one answer. It is compared with IRCoT and other
training-free baselines on MuSiQue and 2WikiMultihopQA, in the open-corpus setting of IRCoT, with Llama-3.1-8B-Instruct and
Qwen2.5-7B-Instruct.

## Repository layout

| Path | Content |
|---|---|
| `src/engine/` | the system (Python package `engine`): retrieval (`retrieval/`), readers, verifier and selection (`hosts/`), data and corpora (`ingest/`), runner (`eval/run.py`) |
| `configs/experiments/` | one file per reported run (table below); `configs/shared.toml` holds the settings common to all runs |
| `configs/prompts/` | the few-shot prompts (byte-identical to the runs; their sha256 is checked at run time) |
| `configs/samples/` | question ids of the test sample (`*_benchmark500`, 500 dev questions per dataset) and of the tuning sample (`*_pilot500`) |
| `docs/protocol/` | the evaluation plan fixed before the test (`preregistration.md`), the lock record (`lock_record.md`) and the dated amendments for every run added afterwards (`post_lock_plan.md`) |
| `baselines/` | adapters of IRCoT, FLARE, Iter-RetGen, TASR and Search-R1, the shared questions and scorer (`baselines/README.md`) |
| `analysis/` | the scripts that compute every reported number from the run outputs; `analysis/reproduce.sh` runs them all |
| `results/` | the score files those scripts write (the numbers in the paper) |
| `tests/` | switch tests of the system with a scripted LLM (no model, no dataset question) |
| `scripts/` | data download, index building, one engine run (`baselines/run_baselines.sh` for the baselines) |
| `results/history/` | recorded results of earlier engine versions and of the HR assistant built on the engine, cited by the project's reports; not rebuilt by this code (`docs/report_sources.md`) |

## 1. Check the reported numbers (no GPU, a few minutes)

The outputs of every reported run (per-question traces with every LLM call, retrieval result and decision; baseline predictions
and call logs) are in a separate archive, **logbook-outputs.tar.gz**, attached to the repository's release with its sha256 (`docs/report_sources.md`).

```bash
uv sync                                   # Python 3.12
bash scripts/download_data.sh             # datasets and IRCoT's processed files (needed for gold answers)
tar -xzf logbook-outputs.tar.gz           # -> outputs/main (the decisive test) and outputs/postlock (runs added after it)
bash analysis/reproduce.sh                # replays the engine runs, then rewrites results/*.json
git diff --stat results/                  # empty: the recomputed numbers equal the committed ones
```

The first step, `analysis/replay_engine.py`, checks the code itself against the outputs: it rebuilds every engine run from this
repository's configuration files, with the LLM completions, retrieval results and NLI scores served from the run's trace (looked up
by the sha256 of the prompt, the query and the hypothesis the code builds now), and compares the new trace with the recorded one
key by key. All 43 engine runs (21,500 questions) are identical, and every run's manifest matches the configuration files
(`results/replay_engine.json`).

| Paper | Score file (`results/`) | Script (`analysis/`) |
|---|---|---|
| Main results table, cost figure | `benchmark500_scores.json` (Logbook, IRCoT, hypotheses), `postlock_scores.json` (other baselines) | `score_benchmark500.py`, `score_postlock.py` |
| Ablation table and the appendix table of its intervals | `postlock_scores.json` (gate, status hidden, plain Self-Ask), `noverifier_scores.json`, `replay_amendment6.json` (no traceability refusal), `scale14_scores.json` (14B) | `score_postlock.py`, `score_noverifier.py`, `replay_amendment6.py`, `score_scale14.py` |
| Paired statistics of the hypotheses (appendix) | `benchmark500_scores.json`, `complementarity_benchmark500.json` | `score_benchmark500.py`, `complementarity.py` |
| Selective view of recording and blocking | `selective_scores.json` | `score_selective.py` |
| Logbook with IRCoT's BM25 retriever | `bm25_retriever_scores.json` | `score_bm25_retriever.py` |
| Undetermined questions of the replay | `noverifier_scores.json`, `replay_amendment6.json` | `score_noverifier.py`, `replay_amendment6.py` |
| EM by recorded status and agreement | `signal_scores.json` | `score_signal.py` |
| Qwen2.5-7B vs 14B | `ircot_qwen14_scores.json`, `scale14_scores.json` | `score_ircot_qwen14.py`, `score_scale14.py` |
| Routes, early-exit curve, chain behaviour | `report_numbers_v9.json` | `report_numbers_v9.py` |
| Accuracy judged by meaning, its validation and stability (appendix) | `semantic_judge_scores.json` | `semantic_judge/collect.py`, `semantic_judge/score_semantic_judge.py` (data and rubric in `analysis/semantic_judge/`) |
| Code check: every engine run rebuilt from its trace | `replay_engine.json` | `replay_engine.py` |
| Oracle routing over the baselines, strict scoring without aliases (extra analyses, not in the paper) | `oracle_routing_scores.json`, `strict_scores.json` | `score_oracle_routing.py`, `score_strict.py` |

Scoring: official EM / F1 with gold aliases (and nationality names for 2WikiMultihopQA), one scorer for every system
(`baselines/shared/scoring/`). Paired bootstrap 95% intervals use 10,000 resamples with seed 42; McNemar tests are exact.

## 2. Rerun the systems (GPU)

Requirements: Python 3.12 with [uv](https://docs.astral.sh/uv/), Docker, Ollama 0.35.1, about 60 GB of disk. The paper's runs used
one NVIDIA L4 (24 GB) on Ubuntu 24.04.

```bash
bash scripts/download_data.sh
docker compose up -d                      # Qdrant 1.19.0 (port 6353) and Elasticsearch 7.10.2 (port 9200)
bash scripts/build_indexes.sh             # open corpora, E5 vectors, IRCoT's BM25 index (see the script)
ollama pull llama3.1:8b-instruct-q8_0     # digest b158ded76fa0...; qwen2.5:7b-instruct-q8_0 digest 2d9500c94841...
bash scripts/run_engine.sh engine_v9_open_hybrid musique
```

A run writes `runs/<experiment>_benchmark500/<dataset>/trace.jsonl` and a manifest with the code commit, every setting, model
digests and file hashes. To score new runs with the analysis scripts, place them in the layout of `outputs/` (same folder names).
Ollama is run with temperature 0 and a fixed seed, one request at a time; on other hardware or Ollama versions the LLM output can
still differ slightly, so small deviations from the reported numbers are possible. The baselines are run as described in
`baselines/README.md` and each method's README.

### Systems

| Experiment (`configs/experiments/`) | System in the paper |
|---|---|
| `engine_v9_open_hybrid`, `_qwen`, `_qwen14` | Logbook with Llama-3.1-8B, Qwen2.5-7B, Qwen2.5-14B |
| `engine_v9_gate_open_hybrid[_qwen, _qwen14]` | ablation: gate (blocks finishing until the used facts are supported) |
| `engine_v9_nostatus_open_hybrid[_qwen, _qwen14]` | ablation: status hidden from the prompt |
| `engine_v9_noverifier_open_hybrid[_qwen]` | ablation: no fact verifier |
| `engine_v9_notrace_open_hybrid[_qwen]` | ablation: no traceability refusal (replayed from the saved traces) |
| `engine_v9_open_bm25[_qwen]` | Logbook with IRCoT's BM25 retriever |
| `engine_v6_open_hybrid[_qwen]` | plain Self-Ask (same retriever; its Self-Ask answer is scored) |
| `fixed_k2_open_hybrid[_qwen]`, `fixed_k4_open_hybrid[_qwen]` | Self-Ask with a fixed number of hops (2 or 4) |
| `noret[_qwen]` | no retrieval |
| `engine_v8_open_hybrid[_qwen]` | the previous version of the system, compared with Logbook as the plan's secondary test |

The `v6` / `v8` / `v9` in file names are development version numbers, kept so that the names match the run manifests in the
outputs archive. Configuration switches not used by these files remain in the code from development; the code paths the
reported runs take are the ones their configuration files select. Comments in `src/` name the development version and design
note under which a switch was introduced (for example `configs/v8_design.md`); those notes are not part of this release.

## Evaluation plan

Before the first test question, the code, prompts, configurations, models, indexes and scoring scripts were fixed and recorded
by their hashes (`docs/protocol/lock_record.md`), together with the hypotheses and decision rules (`docs/protocol/preregistration.md`).
Every run or analysis added after the test results were known has a dated amendment written before it was run
(`docs/protocol/post_lock_plan.md`) and is reported as descriptive. The documents are kept as written during the study.

Against the lock record: the prompts and samples here are byte-identical to the locked files (same sha256); the configuration
files hold the same values without their development comments (the record's hashes are of the commented files); the code is the
locked code plus the post-lock switches of the amendments, off by default (`eval/run.py`, `hosts/self_ask.py`), with the package
renamed to `engine`. `analysis/replay_engine.py` shows that this code and these configuration files reproduce every recorded
decision of the locked runs and of the post-lock runs.

## License

MIT for this repository's code (`LICENSE`). The official evaluators in `baselines/shared/official_evaluation/` keep their own
licenses; upstream baseline code is fetched at pinned commits and not redistributed. MuSiQue (CC BY 4.0) and 2WikiMultihopQA
(Apache-2.0) are downloaded from their official sources by `scripts/download_data.sh`.
