"""Vectors for context sentences: two dense E5 vectors (bare sentence, with title) and one sparse BM25 vector."""

import numpy as np
from fastembed import SparseTextEmbedding
from sentence_transformers import SentenceTransformer

from engine.device import pick_device


def with_title(cfg: dict, title: str, text: str) -> str:
    """E.g. "Erik Lund: He was born in Bergen." so that a sentence cut from its paragraph still carries the entity name."""
    template = cfg["embedding"]["title_template"]
    return template.format(title=title, text=text.strip())


def unique_in_order(texts: list[str]) -> tuple[list[str], list[int]]:
    """The distinct texts (in order of first appearance) and the position of each input text in that list.

    Identical sentences (the same paragraph appearing in several questions) are embedded only once.
    """
    unique = []
    position_of = {}
    positions = []
    for text in texts:
        if text not in position_of:
            position_of[text] = len(unique)
            unique.append(text)
        positions.append(position_of[text])
    return unique, positions


class Embedder:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.device = pick_device()

        self.dense = SentenceTransformer(cfg["embedding"]["model"], device=self.device)
        dimension = self.dense.get_embedding_dimension()
        if dimension != cfg["embedding"]["dimension"]:
            raise ValueError(f"model dimension {dimension} differs from the configuration {cfg['embedding']['dimension']}")

        self.sparse = SparseTextEmbedding(cfg["sparse"]["model"])

    def dense_passages(self, texts: list[str]) -> np.ndarray:
        """Matrix of normalised vectors, one row per input text (same order)."""
        unique, positions = unique_in_order(texts)
        prefix = self.cfg["embedding"]["passage_prefix"]
        inputs = []
        for text in unique:
            inputs.append(prefix + text)
        vectors = self.dense.encode(
            inputs,
            batch_size=self.cfg["embedding"]["batch_size"],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
        return vectors[positions]

    def sparse_passages(self, texts: list[str]) -> list:
        """BM25 vectors, one element per input text (same order)."""
        unique, positions = unique_in_order(texts)
        unique_vectors = list(self.sparse.embed(unique, batch_size=256))
        vectors = []
        for position in positions:
            vectors.append(unique_vectors[position])
        return vectors
