#!/usr/bin/env bash
# Run one engine configuration on the test sample, e.g.
#   bash scripts/run_engine.sh engine_v9_open_hybrid musique
# Writes runs/<experiment>_benchmark500/<dataset>/{trace.jsonl,manifest.json}; an interrupted run resumes from the trace.
# Needs Ollama 0.35.1 with the model of configs/shared.toml (or the experiment's [llm] block) at the pinned digest,
# `docker compose up -d` and the indexes of scripts/build_indexes.sh. The paper's runs used one NVIDIA L4 (24 GB), num_ctx 16384,
# flash attention, f16 KV cache, one request at a time.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPEN_QDRANT_URL=${OPEN_QDRANT_URL:-http://127.0.0.1:6353}
uv run python -m engine.eval.run --experiment "$1" --split dev --sample benchmark500 --dataset "$2"
