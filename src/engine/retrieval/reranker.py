"""Rerank the retrieved sentences with a cross-encoder (engine v3.1).

The dense retriever (E5) scores the query and each sentence separately; a cross-encoder reads the (query, sentence) pair
together, so it ranks better but costs more. The engine therefore asks the retriever for a wider list of candidates
(rerank_candidates, e.g. 20), scores each candidate with the cross-encoder, and keeps the best top_k in the new order.

RerankedRetriever has the same search() as Retriever, so a host does not know whether its evidence was reranked. Each result
keeps its dense rank and score (dense_rank, dense_score) next to the new rank and score; the retrieval record also lists every
candidate with both scores, so the effect of the reranker can be measured offline from the trace.
"""

import time

from sentence_transformers import CrossEncoder

from engine.device import pick_device


class Reranker:
    def __init__(self, cfg: dict):
        rerank = cfg["rerank"]
        self.title_template = cfg["embedding"]["title_template"]
        self.batch_size = rerank["batch_size"]
        self.device = pick_device()
        self.model = CrossEncoder(
            rerank["model"], revision=rerank["revision"], max_length=rerank["max_length"], device=self.device
        )

    def passage(self, result: dict) -> str:
        """The sentence joined with its title, as for the e5_title vector, so that entity names are visible."""
        return self.title_template.format(title=result["title"], text=result["text"])

    def score(self, query: str, results: list[dict]) -> list[float]:
        if len(results) == 0:
            return []
        pairs = []
        for result in results:
            pairs.append((query, self.passage(result)))
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True)
        return [float(value) for value in scores]


class RerankedRetriever:
    """A retriever whose top_k comes from reranking a wider list of dense candidates."""

    def __init__(self, retriever, reranker: Reranker, candidates: int):
        if candidates <= 0:
            raise ValueError(f"rerank_candidates must be positive: {candidates}")
        self.retriever = retriever
        self.reranker = reranker
        self.candidates = candidates
        self.method = retriever.method

    def search(self, question_id: str, query: str, top_k: int) -> dict:
        wide = max(top_k, self.candidates)
        dense = self.retriever.search(question_id, query, wide)

        started = time.perf_counter()
        scores = self.reranker.score(query, dense["results"])
        rerank_ms = (time.perf_counter() - started) * 1000

        candidates = []
        for result, score in zip(dense["results"], scores):
            one = dict(result)
            one["dense_rank"] = result["rank"]
            one["dense_score"] = result["score"]
            one["score"] = score
            candidates.append(one)
        # Stable sort: equal cross-encoder scores keep the dense order.
        candidates.sort(key=lambda one: -one["score"])

        results = []
        for rank, one in enumerate(candidates[:top_k], start=1):
            one["rank"] = rank
            results.append(one)

        listed = []
        for one in candidates:
            listed.append({"sentence_id": one["sentence_id"], "dense_rank": one["dense_rank"],
                           "dense_score": one["dense_score"], "rerank_score": one["score"]})
        record = {
            "query": query,
            "method": f"{self.method}+rerank",
            "ms": dense["ms"] + rerank_ms,
            "dense_ms": dense["ms"],
            "rerank_ms": rerank_ms,
            "candidates": listed,
            "results": results,
        }
        # Open-corpus retrieval (engine.retrieval.open_retriever) also lists the paragraphs it retrieved; kept so that
        # retrieval recall can be measured from the trace. Distractor-setting records have no such keys and are unchanged.
        for key in ("paragraph_ms", "paragraphs"):
            if key in dense:
                record[key] = dense[key]
        return record
