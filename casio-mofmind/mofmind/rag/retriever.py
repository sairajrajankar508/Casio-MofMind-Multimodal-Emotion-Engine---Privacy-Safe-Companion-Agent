"""Hybrid retriever with category and limit metadata filters."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from mofmind.core.protocols import Hit
from mofmind.rag.chunker import load_chunks
from mofmind.rag.index import Embedder, HybridIndex, default_embedder


class HybridRetriever:
    def __init__(self, index: HybridIndex, alpha: float = 0.6) -> None:
        self.index = index
        self.alpha = alpha

    def search(self, query: str, categories: Sequence[str] | None = None, k: int = 3) -> list[Hit]:
        scores = self.alpha * self.index.dense_scores(query)
        scores = scores + (1 - self.alpha) * self.index.sparse_scores(query)
        hits: list[Hit] = []
        seen: set[str] = set()
        for i in np.argsort(-scores, kind="stable"):
            chunk = self.index.chunks[int(i)]
            if categories and chunk.category not in categories:
                continue
            family = chunk.doc_id.removesuffix("-K").removesuffix("-E").rsplit("-", 1)[0]
            if family in seen:
                continue  # audience variants of one ritual count once
            seen.add(family)
            hits.append(Hit(chunk.doc_id, round(float(scores[i]), 4), chunk.body, chunk.limits))
            if len(hits) == k:
                break
        return hits


def build_retriever(embedder: Embedder | None = None) -> HybridRetriever:
    return HybridRetriever(HybridIndex(load_chunks(), embedder or default_embedder()))
