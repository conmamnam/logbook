#!/usr/bin/env bash
# Build ../work, the folder IRCoT runs in, without touching ../upstream:
#   - a copy of upstream at the pinned commit (no .git),
#   - the Llama base configs (../configs/*_llama_*.jsonnet) added to base_configs/,
#   - raw_data/ with the dataset files IRCoT's build_index.py reads (links to ../../shared/downloads),
#   - processed_data/<dataset>/dev_subsampled.jsonl = the tuning questions from the train split (make_tuning.py), so that
#     IRCoT's hyperparameter sweep, which reads dev_subsampled, chooses on tuning questions only.
# Run from baselines/ircot/adapter. Re-running rebuilds ../work from scratch.
set -euo pipefail
cd "$(dirname "$0")"
UP=../upstream; WORK=../work; SHARED=../../shared; DL=$SHARED/downloads
test "$(git -C $UP rev-parse HEAD)" = "3c1820f698eea5eeddb4fba3c56b64c961e063e4" || { echo "upstream not at the pinned commit"; exit 1; }
test -z "$(git -C $UP status --porcelain)" || { echo "upstream has local changes"; exit 1; }
rm -rf "$WORK"; mkdir -p "$WORK"
rsync -a --exclude .git "$UP"/ "$WORK"/
cp ../configs/*_llama_*.jsonnet ../configs/*_qwen_*.jsonnet "$WORK/base_configs/"
# Patches to the copy only (each listed in ../README.md, "Changes from upstream"):
#   llm_client_valid_model_name.patch: adds the Llama model name to LLMClientGenerator's hard-coded list of allowed names.
#   llm_client_valid_model_name_qwen.patch: adds the Qwen2.5 model name to the same list (24/11/2026).
for p in patches/*.patch; do patch -s -p1 -d "$WORK" < "$p"; done
# Llama 3.1 tokenizer readable by IRCoT's pinned tokenizers 0.13 (make_tokenizer.py), used only to fit prompts into 8000 tokens;
# the configs name it by this relative path (tokenizer/Meta-Llama-3.1-8B-Instruct).
test -f ../tokenizer/Meta-Llama-3.1-8B-Instruct/tokenizer.json || { echo "run make_tokenizer.py first"; exit 1; }
mkdir -p "$WORK/tokenizer"; cp -R ../tokenizer/Meta-Llama-3.1-8B-Instruct "$WORK/tokenizer/"
# Qwen2.5 tokenizer (24/11/2026): tokenizer_class set to PreTrainedTokenizerFast, see ../tokenizer/Qwen2.5-7B-Instruct/conversion.json
cp -R ../tokenizer/Qwen2.5-7B-Instruct "$WORK/tokenizer/"

mkdir -p "$WORK/raw_data/musique" "$WORK/raw_data/2wikimultihopqa"
for f in "$DL"/musique/x/data/musique_*.jsonl; do ln -s "$(cd "$(dirname "$f")" && pwd)/$(basename "$f")" "$WORK/raw_data/musique/"; done
for f in train dev test; do ln -s "$(cd "$DL/2wiki/x/data_ids" && pwd)/$f.json" "$WORK/raw_data/2wikimultihopqa/$f.json"; done

# The test questions (processed_data/<dataset>/benchmark500.jsonl) are written afterwards by make_benchmark500.py.
for d in 2wikimultihopqa musique; do
  mkdir -p "$WORK/processed_data/$d"
  if [ -f "../configs/tuning/$d/dev_subsampled.jsonl" ]; then
    cp "../configs/tuning/$d/dev_subsampled.jsonl" "$WORK/processed_data/$d/"
  else
    echo "warning: no tuning file for $d (run make_tuning.py)"
  fi
done
echo "work folder ready: $WORK"
