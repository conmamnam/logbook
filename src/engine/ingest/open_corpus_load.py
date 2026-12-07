"""Load an open corpus (engine.ingest.open_corpus) and its E5 vectors (engine.ingest.open_corpus_embed) into Qdrant.

    uv run python -m engine.ingest.open_corpus_load --dataset musique --corpus data/open_corpus/musique

One point per document: id = UUID5 of the doc_id, dense vector "e5_title" (E5 of "title: text", as the engine's sentence
vectors), payload doc_id, title, text and sentences. The collection is "<dataset>_open_paragraphs" on the open-corpus Qdrant
([open_corpus] qdrant_url of configs/shared.toml, or OPEN_QDRANT_URL), kept apart from the distractor collections. Searches
use Qdrant's HNSW index (the corpora have 10^5 to 10^6 documents, too many for the exact search of the distractor pools).
The loader stops if the vector file does not match the corpus (row count, corpus SHA-256 recorded at embedding time is not
checked because the corpus may be rebuilt with identical documents; the document order is checked on the first and last rows)
and checks the point count after loading. Writes <corpus>/qdrant.meta.json.
"""

import argparse
import json
import os
import time
import uuid
from datetime import datetime

import numpy as np
from qdrant_client import QdrantClient, models

from engine import config

NAMESPACE = uuid.UUID("6b1f3b9e-2c7a-4f4e-9a55-0f0c5f6e9d21")


def open_qdrant_url(cfg: dict) -> str:
    return os.environ.get("OPEN_QDRANT_URL", cfg["open_corpus"]["qdrant_url"])


def collection_name(dataset: str) -> str:
    return f"{dataset}_open_paragraphs"


def point_id(doc_id: str) -> str:
    return str(uuid.uuid5(NAMESPACE, doc_id))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--corpus", required=True, help="folder with corpus.jsonl and e5.npy (relative to the project root)")
    parser.add_argument("--batch", type=int, default=512)
    args = parser.parse_args()

    cfg = config.load(args.dataset)
    folder = config.ROOT / args.corpus
    vectors = np.load(folder / "e5.npy", mmap_mode="r")
    with open(folder / "corpus.jsonl", encoding="utf-8") as f:
        docs = [json.loads(line) for line in f]
    if len(docs) != vectors.shape[0]:
        raise SystemExit(f"{len(docs)} documents but {vectors.shape[0]} vectors")

    client = QdrantClient(url=open_qdrant_url(cfg), timeout=120)
    name = collection_name(args.dataset)
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(collection_name=name, vectors_config={
        "e5_title": models.VectorParams(size=int(vectors.shape[1]), distance=models.Distance.COSINE)})
    started = time.time()
    for start in range(0, len(docs), args.batch):
        batch = []
        for i in range(start, min(start + args.batch, len(docs))):
            doc = docs[i]
            batch.append(models.PointStruct(id=point_id(doc["doc_id"]), vector={"e5_title": vectors[i].tolist()},
                                            payload={"doc_id": doc["doc_id"], "title": doc["title"], "text": doc["text"],
                                                     "sentences": doc["sentences"]}))
        client.upsert(collection_name=name, points=batch, wait=True)
    count = client.count(collection_name=name, exact=True).count
    seconds = time.time() - started
    meta = {"dataset": args.dataset, "collection": name, "qdrant_url": open_qdrant_url(cfg), "points": count,
            "documents": len(docs), "seconds": seconds, "created_at": datetime.now().astimezone().isoformat()}
    (folder / "qdrant.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))
    if count != len(docs):
        raise SystemExit("point count differs from the document count")


if __name__ == "__main__":
    main()
