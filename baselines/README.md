# Baselines

Each published method runs from its own official code (fetched at a pinned commit, never edited) or, where no code exists, from
a reimplementation that follows the paper. A thin adapter connects it to the shared questions, the shared corpus and the same
local LLM. Every change from the original is listed in the method's README under its changes section.

| Method | Folder | Source | Pinned commit / checkpoint | License of the source |
|---|---|---|---|---|
| IRCoT (ACL 2023) | `ircot/` | github.com/StonyBrookNLP/ircot | `3c1820f698eea5eeddb4fba3c56b64c961e063e4` | Apache-2.0 |
| FLARE (EMNLP 2023) | `flare/` | github.com/jzbjyb/FLARE | `ec4b06b502b5ab54f3f9236b0112a5d28482e7bb` | MIT |
| Iter-RetGen (Findings of EMNLP 2023) | `iterretgen/` | reimplemented from the paper (no official code) | demonstrations copied from the paper's tables | – |
| TASR | `tasr/` | github.com/JSBAICenter/TASR | `007d3c3555f14e3c7e8c45bee7225cccceeb6dc0` | none stated: fetched, not redistributed |
| Search-R1 (COLM 2025) | `searchr1/` | github.com/PeterGriffinJin/Search-R1, checkpoint `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo` | – | Apache-2.0 |

Shared by every method (`shared/`):

- **Questions:** the test sample `configs/samples/<dataset>_benchmark500.txt` (500 dev questions per dataset).
  `ircot/adapter/make_benchmark500.py` writes IRCoT's input files from it with IRCoT's own processing scripts, and
  `shared/make_benchmark500_questions.py` writes the same questions as `shared/benchmark500/<dataset>.jsonl` for the other methods.
- **Corpus and retriever:** IRCoT's BM25 over the open corpus of each dataset (Elasticsearch 7.10.2, upstream
  `retriever_server/build_index.py`), served by IRCoT's retriever server on port 8000.
- **LLM:** Llama-3.1-8B-Instruct q8_0 or Qwen2.5-7B-Instruct q8_0 in Ollama 0.35.1, temperature 0, seed 42 (the variable
  `BASELINE_LLM` selects the model); Search-R1 runs its own Qwen2.5-7B checkpoint.
- **Answer extraction:** `shared/extract_answers.py` (the evaluation plan's amendment 4), on a finished run: when a baseline's
  answer marker is missing, or its answer is empty or longer than ten words, one short call to the baseline's own LLM extracts the
  final answer. Iter-RetGen and FLARE are reported after extraction; raw and extracted scores are in `results/postlock_scores.json`.
- **Scoring:** `shared/scoring/` (official EM / F1 with gold aliases, plus nationality names for 2WikiMultihopQA), the same for
  every system. Methods' own evaluation code is not used for reported numbers.

Hyperparameters were chosen on tuning questions from the train split (`ircot/configs/tuning/`, scores of the sweep in
`ircot/configs/sweep/`), never on test questions; IRCoT's chosen configurations are in `ircot/configs/chosen/`. The commands
of every baseline run are in `run_baselines.sh`; each method's environment is pinned in its `requirements.lock.txt`. Upstream
code, environments and run outputs are not in this repository; the outputs of the reported runs are in the outputs archive
(README.md at the repository root).
