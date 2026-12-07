# IRCoT adapter

Connects upstream IRCoT to the shared questions, the open corpus and the local LLMs without changing its algorithm; every piece is
listed in `../README.md` under "Changes from upstream".

| File | Role |
|---|---|
| `llm_server.py` | upstream's `/generate` interface served by Ollama; logs every call |
| `make_configs.py` | the base configurations in `../configs/` from upstream's Codex configurations |
| `make_tuning.py` | the 100 tuning questions per dataset (train split) in `../configs/tuning/` |
| `make_tokenizer.py`, `check_tokenizer.py` | the Llama 3.1 tokenizer readable by IRCoT's pinned libraries, and its check |
| `prepare_workdir.sh`, `patches/` | builds `../work/` (copy of upstream plus configurations, patches and tokenizers) |
| `make_benchmark500.py` (uses `make_final500.py`) | the test questions in IRCoT's format, with upstream's processing scripts |
| `score_sweep.py` | scores the hyperparameter sweep on the tuning questions (`../configs/sweep/`) |
| `first_sentence.py` | the answer cut applied to the predictions |
