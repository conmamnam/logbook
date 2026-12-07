# IRCoT

Interleaving Retrieval with Chain-of-Thought (Trivedi et al., ACL 2023). Each new sentence of the chain of thought becomes a BM25
query, its paragraphs are added to the context, and the loop continues until the LLM writes the answer or reaches the step
limit; the reader step (`ircot_qa`) then answers from the collected paragraphs.

## Upstream

- https://github.com/StonyBrookNLP/ircot (Apache-2.0), commit `3c1820f698eea5eeddb4fba3c56b64c961e063e4`, fetched into
  `upstream/` by `fetch_upstream.sh` and never edited.
- Environment `env/` as upstream: Python 3.8, `pip install -r requirements.txt`, `python -m spacy download en_core_web_sm`;
  the versions used are pinned in `requirements.lock.txt`.
- Elasticsearch 7.10.2 (`docker-compose.yml` at the repository root) and upstream's retriever server on port 8000.

## What is run

| Item | Setting |
|---|---|
| System | `ircot_qa`, prompt set 1 (upstream's Codex chain-of-thought prompts and base configuration) |
| Questions | `processed_data/<dataset>/benchmark500.jsonl`, written by `adapter/make_benchmark500.py` with upstream's own processing scripts from the dev split, for the ids of `configs/samples/<dataset>_benchmark500.txt` |
| Retriever | upstream BM25 over the open corpus of each dataset, indexed with upstream's `retriever_server/build_index.py` (139,416 MuSiQue and 430,225 2WikiMultihopQA paragraphs, the counts of IRCoT's paper) |
| LLM | Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, and Qwen2.5-14B-Instruct (MuSiQue only, post-lock amendment 3), q8_0 in Ollama 0.35.1, raw completion, temperature 0, `num_ctx` 16,384; `model_tokens_limit` 8,000 and `max_length` 300 as upstream's Codex configuration |
| Hyperparameters | upstream's grid for `ircot_qa`: `bm25_retrieval_count` in {2, 4, 6, 8} x `distractor_count` in {1, 2, 3}, run on 100 tuning questions per dataset from the train split (`configs/tuning/`, in upstream's `dev_subsampled.jsonl` format, IRCoT's demonstrations left out); best answer F1 after the answer cut, ties to the first configuration in upstream's order. Chosen: MuSiQue (4, 2), 2WikiMultihopQA (8, 2) (`configs/sweep/`, `adapter/score_sweep.py`). The sweep was run with Llama; the Qwen configurations use the same values (they differ from Llama's only in the tokenizer name, `configs/chosen/`) |
| Answer | the reader's answer after "answer is:", cut to its first sentence by `adapter/first_sentence.py` (rule below), fixed before the test |
| Scoring | the shared scorer (`../shared/scoring/`), not upstream's `summarize` |

## Changes from upstream (in `adapter/` and `configs/`; algorithm, prompts and grid unchanged)

1. `adapter/llm_server.py`: a small HTTP server with upstream's `/generate` interface (the `llm_api` generator that upstream's
   Flan-T5 configurations use) that forwards each request to Ollama (raw completion, temperature 0, `num_predict` = `max_length`)
   and logs every call with Ollama's token counts. Upstream's GPT-3 generator refuses non-Codex engines and cannot be pointed at
   a local model without editing upstream.
2. `configs/ircot_qa_<llm>_<dataset>.jsonnet` (`adapter/make_configs.py`): copies of upstream's Codex base configurations with the
   `llm_api` generator, the local model's tokenizer name, `model_tokens_limit` 8,000 and `max_length` 300; nothing else changed.
3. The tuning questions replace upstream's `dev_subsampled.jsonl` for the sweep (`adapter/make_tuning.py`), so that no dev
   question is used to choose hyperparameters.
4. `adapter/patches/*.patch`, applied to `work/` by `adapter/prepare_workdir.sh` (never to `upstream/`): add
   `Meta-Llama-3.1-8B-Instruct` and `Qwen2.5-7B-Instruct` to the hard-coded list of model names `LLMClientGenerator` accepts.
5. Tokenizers for prompt fitting only (upstream counts tokens with `AutoTokenizer.from_pretrained(model_name)` to drop
   demonstrations from a prompt longer than 8,000 tokens; the LLM itself tokenizes in Ollama). IRCoT's pinned tokenizers 0.13
   cannot read Llama 3.1's `tokenizer.json`: `adapter/make_tokenizer.py` writes the merges as strings and drops `ignore_merges`
   (source `unsloth/Meta-Llama-3.1-8B-Instruct`, revision `a2856192dd7c25b842431f39c179a6c2c2f627d1`). Check
   (`adapter/check_tokenizer.py`): the 66 upstream prompt files tokenize identically; on 5,000 MuSiQue paragraphs the copy counts
   8 more tokens in total (+0.0014%), so a demonstration can be dropped at most marginally earlier. Qwen2.5
   (`Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c702b33eeacc393d103063234e8bc28`): `tokenizer.json` unchanged,
   `tokenizer_class` set to `PreTrainedTokenizerFast` in `tokenizer_config.json` and the chat template removed. Both records are
   in `tokenizer/*/conversion.json`; the tokenizer files themselves are not redistributed.
6. A run calls the command upstream's `predict.py` builds (`python -m commaqa.inference.configurable_inference --config ...
   --input ... --output ...`), because `predict.py` ends with `git rev-parse HEAD`, which fails in `work/` (a copy without `.git`).
7. Qwen2.5-14B uses the Qwen2.5-7B configuration file unchanged (the tokenizer is shared across sizes), with the 14B model
   served by `llm_server.py`.

Answer cut (`adapter/first_sentence.py`): upstream keeps everything after "answer is:" to the end of the line, and the 8B models
often continue on that line ("Wayne County. However ..."). The cut keeps the first sentence (spaCy, the model IRCoT uses for its
reasoning sentences) and removes a final full stop; it makes no cut when the dropped part starts with a digit ("Vol. 2") or when
the first sentence does not end with ".", "!" or "?", and decodes literal `\uXXXX` escapes first. It runs on the predictions
after the run, never during generation; the cut answers are the ones scored.

## Run

```bash
cd baselines/ircot && bash fetch_upstream.sh
# env/: upstream's environment (above); tokenizer/: adapter/make_tokenizer.py (Llama) and the Qwen change of item 5
bash adapter/prepare_workdir.sh                                  # builds work/ (copy of upstream + configs + patches + tokenizers)
(cd work && ../env/.venv/bin/python retriever_server/build_index.py musique)            # Elasticsearch running
(cd work && ../env/.venv/bin/python retriever_server/build_index.py 2wikimultihopqa)
cd ../.. && bash baselines/run_baselines.sh inputs                # benchmark500 questions in IRCoT's format
bash baselines/run_baselines.sh ircot llama musique               # and qwen / qwen14, 2wiki
```

Each run writes upstream's prediction files and the LLM call log (`llm_calls_ircot_<llm>_<dataset>.jsonl`), as in
`outputs/main/ircot_benchmark500_<llm>/` and `outputs/main/runs_vm/` of the outputs archive. The sweep: `adapter/make_tuning.py`
writes `configs/tuning/`, upstream's `run.py write ircot_qa_llama_<dataset> --instantiation_scheme ircot_qa --prompt_set 1`
instantiates the 12 configurations, each is run on `dev_subsampled.jsonl` as above, and `adapter/score_sweep.py` scores them.
