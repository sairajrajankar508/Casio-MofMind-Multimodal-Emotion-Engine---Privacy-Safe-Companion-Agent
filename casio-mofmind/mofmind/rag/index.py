"""Embedders and the FAISS + BM25 hybrid index."""

from __future__ import annotations

import re
import zlib
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

import faiss
import numpy as np
import numpy.typing as npt
from rank_bm25 import BM25Okapi

from mofmind.rag.chunker import Chunk

Vectors = npt.NDArray[np.float32]


class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> Vectors: ...


def tokenize(text: str) -> list[str]:
    return [t.rstrip("s") for t in re.findall(r"[a-z0-9]+", text.lower())]


def l2_normalise(x: Vectors, eps: float = 1e-8) -> Vectors:
    return np.asarray(x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps), dtype=np.float32)


class HashingEmbedder:
    """Offline fallback and test double: hashed bag of words."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def encode(self, texts: Sequence[str]) -> Vectors:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                out[row, zlib.crc32(token.encode()) % self.dim] += 1.0
        return l2_normalise(out)


class MiniLMEmbedder:
    """``all-MiniLM-L6-v2`` sentence embeddings."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts: Sequence[str]) -> Vectors:
        return l2_normalise(np.asarray(self.model.encode(list(texts)), dtype=np.float32))


def default_embedder() -> Embedder:
    try:
        return MiniLMEmbedder()
    except (OSError, ImportError):
        return HashingEmbedder()


class HybridIndex:
    """Inner-product FAISS (cosine, since L2-normalised) plus BM25 over the same chunks."""

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder) -> None:
        if not chunks:
            raise ValueError("cannot index an empty corpus")
        self.chunks = list(chunks)
        self.embedder = embedder
        # The planner issues a small set of queries: embed each one once.
        self._embed_query = lru_cache(maxsize=512)(lambda q: embedder.encode([q]))
        vectors = embedder.encode([c.indexed_text for c in self.chunks])
        self.faiss = faiss.IndexFlatIP(vectors.shape[1])
        self.faiss.add(vectors)
        self.bm25 = BM25Okapi([tokenize(c.indexed_text) for c in self.chunks])

    def dense_scores(self, query: str) -> Vectors:
        sims, ids = self.faiss.search(self._embed_query(query), len(self.chunks))
        out = np.zeros(len(self.chunks), dtype=np.float32)
        out[ids[0]] = sims[0]
        return out

    def sparse_scores(self, query: str) -> Vectors:
        scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)
        top = float(scores.max(initial=0.0))
        return np.asarray(scores / top if top > 0 else scores, dtype=np.float32)
