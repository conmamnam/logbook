"""Retrieve evidence sentences from an open corpus (one corpus per dataset, built as IRCoT builds it).

In the distractor setting the engine searches the sentences of the question's own pool (engine.retrieval.retriever). In the
open corpus there is no pool: the corpus has 10^5 to 10^6 paragraphs. Retrieval is therefore done in two stages, so that the
rest of the engine sees the same kind of evidence (ranked sentences joined with their titles):
1. find the `paragraphs` best paragraphs of the whole corpus, with one of three methods:
   - "e5_open": E5 over the paragraph vectors "e5_title" in Qdrant (HNSW) (engine.ingest.open_corpus_load);
   - "bm25_open": BM25 alone, IRCoT's own (as described below), its first `paragraphs` paragraphs in its order; the
     sentences of each paragraph are read from the Qdrant payload;
   - "hybrid_open": E5 as above and BM25, fused with Reciprocal Rank Fusion (Cormack, Clarke and Buettcher, SIGIR 2009;
     k = 60, the value of the paper). BM25 is IRCoT's own: its Elasticsearch index (upstream retriever_server/build_index.py,
     "english" analyzer on title and paragraph_text) queried exactly as its retriever does for document_type
     "title_paragraph_text" (bool should of a match on paragraph_text and a match on title, 100 hits, duplicate paragraph
     texts dropped). Each list contributes its first `fusion_depth` paragraphs.
2. the sentences of those paragraphs are scored with E5 exactly as the sentence vectors of the distractor collections are
   (passage prefix, "title: sentence"), and returned by score.
RerankedRetriever then reranks the best `rerank_candidates` of them with the cross-encoder, as in engine v4. The question_id
argument of search() is ignored (kept so that hosts call every retriever the same way). Each result carries the paragraph's
rank among the retrieved paragraphs as paragraph_index and its doc_id; the record also lists the retrieved paragraphs.
"""

import hashlib
import os
import time
import uuid

import httpx
import numpy as np
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from engine.ingest.embedding import with_title
from engine.ingest.open_corpus_load import collection_name, open_qdrant_url, point_id

SENTENCE_NAMESPACE = uuid.UUID("4d3c7a51-9e1b-4b2f-8f6a-6a1c2e0b7d33")
RRF_K = 60
# Elasticsearch index names of IRCoT's build_index.py.
ES_INDEX = {"musique": "musique", "2wiki": "2wikimultihopqa", "hotpotqa": "hotpotqa"}


def doc_id_of(title: str, text: str) -> str:
    """The corpus doc_id (engine.ingest.open_corpus): first 16 hex characters of SHA-256 of "title + ' ' + text"."""
    return hashlib.sha256(" ".join([title, text]).encode("utf-8")).hexdigest()[:16]


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank of d), rank starting at 1. Ties keep the order
    in which documents were first met (first ranking first), so the result is deterministic."""
    scores = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


class OpenCorpusRetriever:
    def __init__(self, cfg: dict, dataset: str, paragraphs: int, fusion: str = "none", fusion_depth: int = 100):
        if paragraphs <= 0:
            raise ValueError(f"paragraphs must be positive: {paragraphs}")
        if fusion not in ("none", "rrf", "bm25"):
            raise ValueError(f"unknown fusion: {fusion}")
        self.cfg = cfg
        self.paragraphs = paragraphs
        self.fusion = fusion
        self.fusion_depth = fusion_depth
        self.method = {"none": "e5_open", "rrf": "hybrid_open", "bm25": "bm25_open"}[fusion]
        self.collection = collection_name(dataset)
        self.client = QdrantClient(url=open_qdrant_url(cfg), timeout=120)
        if not self.client.collection_exists(self.collection):
            raise SystemExit(f"open-corpus collection {self.collection} not found at {open_qdrant_url(cfg)}")
        self.dense = SentenceTransformer(cfg["embedding"]["model"])
        # Sentences of the paragraphs seen in recent searches (engine v8 verifier context window; reading it changes no result).
        self.sentence_cache = {}
        if fusion in ("rrf", "bm25"):
            self.es_url = os.environ.get("OPEN_ES_URL", cfg["open_corpus"]["es_url"])
            self.es_index = ES_INDEX[dataset]
            self.http = httpx.Client(timeout=60)
            count = self.http.get(f"{self.es_url}/{self.es_index}/_count").json().get("count")
            if not count:
                raise SystemExit(f"BM25 index {self.es_index} not found or empty at {self.es_url}")

    def bm25(self, query: str) -> list[dict]:
        """IRCoT's retrieve_paragraphs for document_type "title_paragraph_text" (no title or type filter)."""
        body = {"size": 100, "_source": ["title", "paragraph_text"],
                "query": {"bool": {"should": [{"match": {"paragraph_text": query}}, {"match": {"title": query}}]}}}
        hits = self.http.post(f"{self.es_url}/{self.es_index}/_search", json=body).json()["hits"]["hits"]
        by_text = {}
        for hit in hits:  # later duplicates replace earlier ones, as in IRCoT's OrderedDict
            by_text[hit["_source"]["paragraph_text"].strip().lower()] = hit
        kept = sorted(by_text.values(), key=lambda hit: -hit["_score"])
        return [{"doc_id": doc_id_of(h["_source"]["title"], h["_source"]["paragraph_text"]), "score": h["_score"]}
                for h in kept]

    def payloads(self, doc_ids: list[str], known: dict) -> dict:
        """doc_id -> Qdrant payload for every doc_id (those not in `known` are fetched by point id)."""
        payload_of = dict(known)
        missing = [doc for doc in doc_ids if doc not in payload_of]
        if missing:
            for found in self.client.retrieve(self.collection, ids=[point_id(doc) for doc in missing], with_payload=True):
                payload_of[found.payload["doc_id"]] = found.payload
        lost = [doc for doc in doc_ids if doc not in payload_of]
        if lost:
            raise RuntimeError(f"BM25 returned paragraphs missing from the Qdrant collection: {lost[:3]}")
        return payload_of

    def paragraph_sentences(self, result: dict, question_id: str) -> list:
        """The sentences of the corpus paragraph an evidence sentence comes from (recent searches, else read from Qdrant)."""
        doc_id = result["doc_id"]
        if doc_id not in self.sentence_cache:
            self.sentence_cache[doc_id] = self.payloads([doc_id], {})[doc_id]["sentences"]
        return self.sentence_cache[doc_id]

    def find_paragraphs(self, query: str, query_vector) -> tuple[list[dict], dict]:
        if self.fusion == "bm25":
            started = time.perf_counter()
            lexical = self.bm25(query)[:self.paragraphs]
            bm25_ms = (time.perf_counter() - started) * 1000
            payload_of = self.payloads([one["doc_id"] for one in lexical], {})
            found = [(payload_of[one["doc_id"]], one["score"]) for one in lexical]
            return found, {"bm25_ms": bm25_ms, "bm25_rank": list(range(1, len(found) + 1)), "dense_rank": [None] * len(found)}
        depth = self.paragraphs if self.fusion == "none" else max(self.paragraphs, self.fusion_depth)
        response = self.client.query_points(collection_name=self.collection, query=query_vector.tolist(), using="e5_title",
                                            limit=depth, with_payload=True)
        if self.fusion == "none":
            return [(p.payload, p.score) for p in response.points], {}
        payload_of = {p.payload["doc_id"]: p.payload for p in response.points}
        dense_ranking = [p.payload["doc_id"] for p in response.points]
        started = time.perf_counter()
        lexical = self.bm25(query)[:self.fusion_depth]
        bm25_ms = (time.perf_counter() - started) * 1000
        fused = rrf([dense_ranking, [one["doc_id"] for one in lexical]])[:self.paragraphs]
        payload_of = self.payloads([doc for doc, _ in fused], payload_of)
        dense_rank = {doc: rank for rank, doc in enumerate(dense_ranking, start=1)}
        bm25_rank = {one["doc_id"]: rank for rank, one in enumerate(lexical, start=1)}
        found = [(payload_of[doc], score) for doc, score in fused]
        info = {"bm25_ms": bm25_ms, "dense_rank": [dense_rank.get(doc) for doc, _ in fused],
                "bm25_rank": [bm25_rank.get(doc) for doc, _ in fused]}
        return found, info

    def search(self, question_id: str, query: str, top_k: int) -> dict:
        started = time.perf_counter()
        query_vector = self.dense.encode(self.cfg["embedding"]["query_prefix"] + query, normalize_embeddings=True)
        found, info = self.find_paragraphs(query, query_vector)
        paragraph_ms = (time.perf_counter() - started) * 1000

        candidates = []
        listed = []
        if len(self.sentence_cache) > 20000:
            self.sentence_cache.clear()
        for paragraph_rank, (payload, score) in enumerate(found):
            self.sentence_cache[payload["doc_id"]] = payload["sentences"]
            one = {"doc_id": payload["doc_id"], "title": payload["title"], "score": score}
            if info:
                one["dense_rank"] = info["dense_rank"][paragraph_rank]
                one["bm25_rank"] = info["bm25_rank"][paragraph_rank]
            listed.append(one)
            for sentence_index, sentence in enumerate(payload["sentences"]):
                candidates.append({"doc_id": payload["doc_id"], "title": payload["title"], "paragraph_index": paragraph_rank,
                                   "sentence_index": sentence_index, "text": sentence})
        if candidates:
            prefix = self.cfg["embedding"]["passage_prefix"]
            vectors = self.dense.encode([prefix + with_title(self.cfg, c["title"], c["text"]) for c in candidates],
                                        normalize_embeddings=True, batch_size=self.cfg["embedding"]["batch_size"])
            scores = np.asarray(vectors) @ query_vector
            order = sorted(range(len(candidates)), key=lambda i: -float(scores[i]))
        else:
            order = []
        results = []
        for rank, i in enumerate(order[:top_k], start=1):
            one = candidates[i]
            results.append({"rank": rank,
                            "sentence_id": str(uuid.uuid5(SENTENCE_NAMESPACE, f"{one['doc_id']}:{one['sentence_index']}")),
                            "title": one["title"], "paragraph_index": one["paragraph_index"],
                            "sentence_index": one["sentence_index"], "text": one["text"], "score": float(scores[i]),
                            "doc_id": one["doc_id"]})
        elapsed_ms = (time.perf_counter() - started) * 1000
        record = {"query": query, "method": self.method, "ms": elapsed_ms, "paragraph_ms": paragraph_ms,
                  "paragraphs": listed, "results": results}
        if info:
            record["bm25_ms"] = info["bm25_ms"]
        return record
