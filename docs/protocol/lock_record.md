> Historical record, kept as written during the study (dates DD/MM/YYYY). Paths such as runs/... and configs/...md refer
> to the development repository; in this release the run outputs are in outputs/ (see README.md) and the plan
> documents in docs/protocol/. "Owner" is the study's author.

# Lock record: benchmark500, decisive test of engine v9 (written 28/11/2026, before the first benchmark500 question)

Owner froze v9 on 28/11/2026 ("Chốt v9") after the pilot500 gate held in all four cells (docs/protocol/preregistration.md section 14).
Hypotheses and decision rules: docs/protocol/preregistration.md sections 5 (H1, H2 against IRCoT, Holm), 9 (v9 against v8, secondary),
12 (H3 complementarity, H3b) and 13 (R2 not adopted). Everything below is fixed before the first question; no change of any kind
after it, whatever the result; no v10 to fix errors seen on benchmark500.

## What is run (sequentially, one request at a time, as final500)

| order | system | LLM | datasets |
|---|---|---|---|
| 1 | v9 `engine_v9_open_hybrid` | Llama | MuSiQue, 2Wiki |
| 2 | v8 `engine_v8_open_hybrid` | Llama | MuSiQue, 2Wiki |
| 3 | IRCoT `ircot_qa` | Llama | MuSiQue, 2Wiki |
| 4 | v9 `engine_v9_open_hybrid_qwen` | Qwen | MuSiQue, 2Wiki |
| 5 | v8 `engine_v8_open_hybrid_qwen` | Qwen | MuSiQue, 2Wiki |
| 6 | IRCoT `ircot_qa` | Qwen | MuSiQue, 2Wiki |

Runner `~/run_benchmark500.sh` on the L4 (calls `~/run_vm.sh`, as final500 and pilot500); engine runs in one process with one
worker; the dev split; log `~/runs_vm/progress.log` (markers BENCHMARK500_*), which records this file's sha256 and the
logbook commit at the start.

## Locked items

| item | value |
|---|---|
| logbook code | branch engine-v9, commit recorded in the progress log at start; src tree hash e4bb990ddb10bd11 (66 files, sha256 of the per-file sha256 list of src/engine), identical on the L4 (checked file by file 28/11/2026 19:5x) |
| v9 configs | engine_v9_open_hybrid.toml 2b5ad5dbd349fd27, engine_v9_open_hybrid_qwen.toml 54046f0a4ed8f6b7 |
| v8 configs | engine_v8_open_hybrid.toml dba13b39f4de1c9d, engine_v8_open_hybrid_qwen.toml bcf3f598280db5d1 |
| prompts | self_ask_v8a_musique 81cdf3ee3419364c, self_ask_v8a_2wiki c28f8ff415450ee9 (v8 and v9); direct_fewshot_v9_musique 95587529a0718425, direct_fewshot_v9_2wiki 3eacbf59a4613a5b (v9); direct_fewshot_v5_musique 2b7df84a02d6f9a9, direct_fewshot_v5_2wiki 590d3067691ae6c4 (v8) |
| shared settings | configs/shared.toml 339c85e568ef1487; datasets/musique.toml 2845bbda4cc5c13f, datasets/2wiki.toml 435f2ebe6b017cff |
| samples | musique_benchmark500 4a156d834aa41755..., 2wiki_benchmark500 dd4beab51bcaedcc... (as registered in section 5) |
| IRCoT inputs | processed_data/musique/benchmark500.jsonl ef16aa04fa9a223e..., processed_data/2wikimultihopqa/benchmark500.jsonl 3f51f59eec1cd1a1... (baselines/ircot/adapter/make_benchmark500.py c05f03c7695d2e14, upstream transform checked on 500 IRCoT records per dataset) |
| IRCoT | official code at 3c1820f with the llm_server adapter; instantiated configs (prompt set 1): Llama MuSiQue 957d11b913307bb7, Llama 2Wiki b7a60ca12e886244, Qwen MuSiQue 60208e35767f06cb, Qwen 2Wiki 7395623a7078a13d |
| LLMs | Ollama 0.35.1 (flash attention, f16 KV cache, num_ctx 16384, one request at a time, temperature 0, fixed seed); llama3.1:8b-instruct-q8_0 b158ded76fa05be6..., qwen2.5:7b-instruct-q8_0 2d9500c948416525... |
| engine models | e5-base-v2 (shared.toml), bge-reranker-v2-m3 953dc6f6, DeBERTa-v3-large NLI b3546ea6 |
| indexes | Qdrant open corpus musique_open_paragraphs 139,416 points, 2wiki_open_paragraphs 430,225; IRCoT Elasticsearch musique 139,416 docs, 2wikimultihopqa 430,225 (the files copied for final500, not rebuilt) |
| machine | Google Cloud g2-standard-16, one NVIDIA L4 (driver 580.178.04), Ubuntu 24.04.5 |
| scoring | runs/v9_dev/score_benchmark500.py 12e079d265c2269a (H1, H2, v9 - v8, H3, Holm; checked by reproducing final500's registered H1 / H2 from the final500 traces), runs/v9_dev/ircot_cut_benchmark500.py 2d1da22228229841 (first-sentence cut as final500), runs/v9_dev/complementarity.py 4629fd0487b9bb68 (section 12 secondary measures; dev split and official gold for benchmark500), runs/v9_dev/report_numbers_v9dev.py 437d98e186223ade (imported), baselines/shared/scoring/compare_ircot.py 44f68edb88740f46, baselines/ircot/adapter/first_sentence.py 38b0cb8022653a6f |

## Rules during the runs (as final500)

- No change to code, prompts, configurations, models or indexes after the first benchmark500 question.
- A crash is resumed from the trace with the same configuration. A bug found during the runs is fixed only if it is a crash or a
  wrong run setting; the fix is recorded, the affected run is redone from the start, and both versions are reported.
- benchmark500 question texts and answers are not read before scoring; scoring is done on the laptop with the scripts above.
- All four cells of every hypothesis are reported, none dropped.
