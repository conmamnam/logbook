"""Retrieve evidence sentences from the pool of a question (distractor setting).

- "e5_title": dense retrieval with the E5 embedding model on sentences joined with their titles (the engine's retriever).
- "bm25": sparse retrieval with the BM25 scoring function on sentences joined with their titles (used to build the few-shot
  examples of the Self-Ask prompt, engine.hosts.fewshot).

Every query is filtered by question_id, so only sentences of the pool of the question at hand are returned. A pool has only
tens to a few hundred sentences, so the search is exact (no approximate index).
"""

import time

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from engine.ingest.qdrant_store import pool_filter

METHODS = ("bm25", "e5_title")


class Retriever:
    def __init__(self, cfg: dict, method: str):
        if method not in METHODS:
            raise ValueError(f"invalid retrieval method: {method}")
        self.cfg = cfg
        self.method = method
        self.collection = cfg["dataset"]["collection"]
        self.client = QdrantClient(url=cfg["qdrant"]["url"])
        self.paragraph_cache = {}
        if method == "bm25":
            self.sparse = SparseTextEmbedding(cfg["sparse"]["model"])
        else:
            self.dense = SentenceTransformer(cfg["embedding"]["model"])

    def vector(self, query: str):
        if self.method == "bm25":
            vector = next(iter(self.sparse.query_embed(query)))
            return models.SparseVector(indices=vector.indices.tolist(), values=vector.values.tolist())
        text = self.cfg["embedding"]["query_prefix"] + query
        return self.dense.encode(text, normalize_embeddings=True).tolist()

    def paragraph_sentences(self, result: dict, question_id: str) -> list:
        """The sentences of the pool paragraph an evidence sentence comes from, in order (engine v8 verifier context window;
        reading it changes no result)."""
        key = (question_id, result["paragraph_index"])
        if key not in self.paragraph_cache:
            if len(self.paragraph_cache) > 5000:
                self.paragraph_cache.clear()
            condition = models.FieldCondition(key="paragraph_index", match=models.MatchValue(value=result["paragraph_index"]))
            flt = pool_filter(question_id); flt.must.append(condition)
            points, _ = self.client.scroll(self.collection, scroll_filter=flt, limit=200, with_payload=True, with_vectors=False)
            ordered = sorted(points, key=lambda x: x.payload["sentence_index"])
            self.paragraph_cache[key] = [x.payload["text"] for x in ordered]
        return self.paragraph_cache[key]

    def search(self, question_id: str, query: str, top_k: int) -> dict:
        """The best top_k sentences of the question's pool."""
        started = time.perf_counter()
        response = self.client.query_points(
            collection_name=self.collection,
            query=self.vector(query),
            using=self.method,
            query_filter=pool_filter(question_id),
            limit=top_k,
            with_payload=True,
            search_params=models.SearchParams(exact=True),
        )
        elapsed_ms = (time.perf_counter() - started) * 1000

        results = []
        rank = 0
        for found in response.points:
            rank += 1
            payload = found.payload
            results.append({
                "rank": rank,
                "sentence_id": str(found.id),
                "title": payload["title"],
                "paragraph_index": payload["paragraph_index"],
                "sentence_index": payload["sentence_index"],
                "text": payload["text"],
                "score": found.score,
            })
        return {"query": query, "method": self.method, "ms": elapsed_ms, "results": results}
