# Search-R1 (Jin et al., COLM 2025), published checkpoint

- Code: github.com/PeterGriffinJin/Search-R1 (Apache-2.0); `run_searchr1.py` follows the official `infer.py`.
- Checkpoint: `PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-em-ppo` (Qwen2.5-7B base, PPO, trained on NQ and HotpotQA).
  Only Qwen2.5 (3B, 7B) and Llama-3.2-3B checkpoints exist, so there is no Llama-3.1-8B cell.
- Kept: the prompt template verbatim, the chat template, the `<search>` / `<information>` / `<answer>` protocol, the
  "Doc i(Title: t) text" format, top-3 documents, stop at "</search>" or EOS, 1,024 new tokens per step, bfloat16.
- Changes: greedy decoding (`infer.py` samples at temperature 0.7); IRCoT's BM25 over the dataset's open corpus as the search tool
  (`infer.py`: E5 over Wikipedia 2018); at most 8 searches, after which "<answer>" is appended (`infer.py` has no cap); each step
  logged.

Run (GPU free of Ollama models): `bash baselines/run_baselines.sh searchr1 <musique|2wiki> <checkpoint folder>`.
