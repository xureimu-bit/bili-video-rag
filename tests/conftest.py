"""Shared deterministic fixtures for offline unit tests (no network or model downloads)."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
import pytest

from bili_rag.embedder import l2_normalize
from bili_rag.models import SearchResult
from bili_rag.tokenizer import tokenize


class DeterministicHashEmbedder:
    """Offline feature-hashing embedder for deterministic unit tests only."""

    model_name = "test-hash-embedder"

    def __init__(self, dimension: int = 128) -> None:
        self.dimension = dimension
        self.doc_calls: list[list[str]] = []
        self.query_calls: list[str] = []

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dimension, dtype=np.float32)
        toks = tokenize(text)
        if not toks:
            toks = list(text.strip()) or ["empty"]
        for tok in toks:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign
        return l2_normalize(vec)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        self.doc_calls.append(list(texts))
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        self.query_calls.append(query)
        return self._encode_one(query)


class DeterministicTokenOverlapReranker:
    """Offline token-overlap reranker for unit-testing gating and sorting."""

    model_name = "test-overlap-reranker"

    def __init__(self, fixed_score: float | None = None) -> None:
        self.fixed_score = fixed_score
        self.calls: int = 0

    def rerank(self, query: str, candidates: list[SearchResult], top_k: int) -> list[SearchResult]:
        self.calls += 1
        q_set = set(tokenize(query))
        out: list[SearchResult] = []
        for cand in candidates:
            if self.fixed_score is not None:
                score = self.fixed_score
            else:
                d_set = set(tokenize(cand.chunk.content))
                score = len(q_set & d_set) / max(1, len(q_set))
            out.append(
                replace(
                    cand,
                    score=float(score),
                    rerank_score=float(score),
                    rerank_raw_score=float(score),
                )
            )
        out.sort(key=lambda r: r.rerank_score or 0.0, reverse=True)
        return out[:top_k]


@pytest.fixture
def fake_embedder() -> DeterministicHashEmbedder:
    return DeterministicHashEmbedder()


@pytest.fixture
def fake_reranker() -> DeterministicTokenOverlapReranker:
    return DeterministicTokenOverlapReranker()
