# Iter-RetGen (Shao et al., Findings of EMNLP 2023), reimplemented from the paper

No official code exists. `run_iterretgen.py` (environment `env/`: Python 3.11, requests; `requirements.lock.txt`) follows the paper: T = 2 iterations,
top-5 paragraphs per iteration, query = question plus the whole previous generation, 3-shot chain of thought, answer after
"So the answer is". Demonstrations in `prompts/`, copied verbatim from the paper's Table 16 (2WikiMultihopQA) and Table 20
(MuSiQue), curly apostrophes made straight.

Choices of this study: the LLM of `BASELINE_LLM` by raw completion (Ollama, temperature 0, seed 42, at most 256 new tokens, stop
at a blank line); IRCoT's BM25 over the dataset's open corpus instead of Contriever; paragraphs written
"Wikipedia Title: <title>\n<text>"; each demonstration's knowledge slot filled with the top-5 paragraphs for its question.

Run: `bash baselines/run_baselines.sh iterretgen <llama|qwen> <musique|2wiki>`, then `... extract iterretgen <llm> <dataset>`.
