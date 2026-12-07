#!/usr/bin/env bash
# Open corpora (IRCoT's rule: 139,416 MuSiQue and 430,225 2Wiki paragraphs), their E5 vectors in Qdrant, and IRCoT's BM25 index
# in Elasticsearch. Run after scripts/download_data.sh and `docker compose up -d`. E5 encoding of 2Wiki takes about an hour on
# one GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPEN_QDRANT_URL=${OPEN_QDRANT_URL:-http://127.0.0.1:6353}
uv run python -m engine.ingest.open_corpus --dataset musique --source baselines/shared/downloads/musique/x/data --out data/open_corpus/musique
uv run python -m engine.ingest.open_corpus --dataset 2wiki --source baselines/shared/downloads/2wiki/x/data_ids --out data/open_corpus/2wiki
for d in musique 2wiki; do
  uv run python -m engine.ingest.open_corpus_embed --dataset $d --corpus data/open_corpus/$d
  uv run python -m engine.ingest.open_corpus_load --dataset $d --corpus data/open_corpus/$d
done
# IRCoT's BM25 index: built with upstream's retriever_server/build_index.py inside its environment (baselines/ircot/README.md):
#   cd baselines/ircot && bash fetch_upstream.sh && bash adapter/prepare_workdir.sh
#   (in work/, IRCoT env) python retriever_server/build_index.py musique ; python retriever_server/build_index.py 2wikimultihopqa
echo "Qdrant collections loaded; build the Elasticsearch index as above"
