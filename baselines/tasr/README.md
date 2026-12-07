# TASR

TASR: Training-Free Adaptive Stopping for Iterative Retrieval (Kieback, Amadasun, Chadha; arXiv 2606.13814). Official code
(github.com/JSBAICenter/TASR, commit `007d3c3555f14e3c7e8c45bee7225cccceeb6dc0`), fetched into `upstream/` and never edited; the
repository has no license file, so it is used to reproduce the method and is not redistributed.

Environment `env/`: Python 3.11 with openai, pandas, pyarrow, scikit-learn, numpy, rank-bm25, tqdm, python-dotenv, requests
(versions in `requirements.lock.txt`).

- `run_tasr.py`: five-round traces with upstream's agent, prompt, logprob call and margin extraction; IRCoT's BM25 (port 8000,
  `title_paragraph_text`, top-50) as the retriever; the LLM (variable `BASELINE_LLM`) through Ollama's OpenAI-compatible
  endpoint; every call logged with Ollama's token counts. Writes `signal_log_lp.parquet` (upstream's row schema plus the raw
  output and the evidence titles) and `llm_calls.jsonl`.
- `replay_tasr.py`: upstream's calibrator (per-round isotonic regression on the answer-token margin, fitted on the calibration
  traces) and its headline stopping rule AS_m25, replayed with upstream's `per_q_stop`; writes `predictions.jsonl` and
  `costs.jsonl` (prompt tokens and calls up to the stopping round).
- Calibration questions: `../shared/tasr_calib/<dataset>.jsonl`, 100 tuning questions per dataset (train split), drawn with the
  seed "42|<dataset>|tasr_calib100" (upstream fits on 100 tuning questions per cell).

Change from upstream: IRCoT's BM25 over the dataset's open corpus instead of Pyserini, so that every baseline shares one
retriever. Run: `bash baselines/run_baselines.sh tasr <llama|qwen> <musique|2wiki>` (IRCoT's Elasticsearch and retriever server,
and Ollama, running).
