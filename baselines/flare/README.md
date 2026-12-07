# FLARE (Jiang et al., EMNLP 2023), official code

- Upstream: https://github.com/jzbjyb/FLARE (MIT), commit `ec4b06b502b5ab54f3f9236b0112a5d28482e7bb`, never edited.
- Environment `env/` (Python 3.10): openai 0.28, transformers 4.24.0, spaCy 3.5.0 with en_core_web_sm 3.5.0, numpy<2,
  setuptools<70, torch, datasets, tenacity, tiktoken, nltk, elasticsearch 7.9.1, pytrec-eval-terrier, beir 1.0.1 (installed with
  --no-deps and stubbed at run time); versions in `requirements.lock.txt` (on the L4 machine with the CPU wheel of torch).

Kept: `src.openai_api` with upstream's `configs/2wikihop_flare_config.json` (look-ahead 64 tokens, theta 0.8, beta 0.4, top-2
documents), 8-shot chain of thought, `max_generation_len` 256, temperature 0, GPT-2 query truncation, final stop "\n\n".

Changes (all in `adapter/`, at run time):
1. `completions_server.py`: OpenAI legacy completions (tokens, token_logprobs, text_offset) served from Ollama's raw
   `/api/generate` with logprobs, seed 42, the LLM of `BASELINE_LLM`; echo, logit_bias and frequency_penalty are refused (unused by
   this configuration).
2. Retriever: FLARE's BM25 class replaced by IRCoT's BM25 (`title_paragraph_text`, the dataset's open corpus); FLARE's left
   truncation of the query to `max_query_length` GPT-2 tokens kept; the paragraph text is returned, as FLARE's index returns its
   `txt` field.
3. MuSiQue (not in FLARE): a dataset class with the first 8 chain-of-thought demonstrations of IRCoT's
   `prompts/musique/no_context_cot_qa_codex.txt`.
4. Questions written to a beir-style `queries.jsonl`; `max_num_examples` 0 (no shuffling), batch size 1.

Run: `bash baselines/run_baselines.sh flare <llama|qwen> <musique|2wiki>`, then `... extract flare <llm> <dataset>` (the answer
extraction of the evaluation plan, `../shared/README.md`).
