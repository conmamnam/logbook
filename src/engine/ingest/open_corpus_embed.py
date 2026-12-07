"""E5 vectors of an open corpus (engine.ingest.open_corpus), one per document, in the engine's passage format.

    uv run python -m engine.ingest.open_corpus_embed --dataset musique --corpus data/open_corpus/musique

Writes <corpus>/e5.npy (float32, normalised, row i = line i of corpus.jsonl) and <corpus>/e5.meta.json (model, prefix,
device, documents, seconds, documents per second, how many inputs exceed the model's 512-token limit and were truncated).
The vectors are loaded into the vector store in a separate step.
"""

import argparse
import json
import time
from datetime import datetime

import numpy as np

from engine import config
from engine.ingest.embedding import Embedder, with_title


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, help="dataset whose configuration gives the embedding model")
    parser.add_argument("--corpus", required=True, help="folder with corpus.jsonl (relative to the project root)")
    args = parser.parse_args()

    cfg = config.load(args.dataset)
    folder = config.ROOT / args.corpus
    texts = []
    with open(folder / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            texts.append(with_title(cfg, doc["title"], doc["text"]))
    embedder = Embedder(cfg)
    tokenizer = embedder.dense.tokenizer
    prefix = cfg["embedding"]["passage_prefix"]
    limit = embedder.dense.max_seq_length
    truncated = 0
    for start in range(0, len(texts), 4096):
        batch = [prefix + t for t in texts[start:start + 4096]]
        for ids in tokenizer(batch, add_special_tokens=True)["input_ids"]:
            truncated += len(ids) > limit
    started = time.time()
    vectors = embedder.dense_passages(texts).astype(np.float32)
    seconds = time.time() - started
    np.save(folder / "e5.npy", vectors)
    meta = {"model": cfg["embedding"]["model"], "passage_prefix": prefix, "device": embedder.device,
            "batch_size": cfg["embedding"]["batch_size"], "documents": len(texts), "dimension": int(vectors.shape[1]),
            "seconds": seconds, "documents_per_second": len(texts) / seconds, "max_seq_length": limit,
            "truncated_inputs": truncated, "bytes": int(vectors.nbytes), "created_at": datetime.now().astimezone().isoformat()}
    (folder / "e5.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
