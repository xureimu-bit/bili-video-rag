"""Hybrid dual-path retriever combining jieba BM25, dense cosine search, RRF, and Cross-Encoder reranking."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

from rank_bm25 import BM25Okapi


class LuceneBM25Okapi(BM25Okapi):
    """BM25Okapi using Lucene's strictly non-negative IDF so small corpora (N<=2) still score matches."""

    def _calc_idf(self, nd: dict[str, int]) -> None:
        for word, freq in nd.items():
            self.idf[word] = math.log(1.0 + (self.corpus_size - freq + 0.5) / (freq + 0.5))

from .embedder import Embedder
from .models import ChunkRecord, RetrievalMode, SearchResult
from .reranker import Reranker
from .store import SQLiteVectorStore
from .tokenizer import tokenize


@dataclass(slots=True)
class RetrievalOutcome:
    """Result bundle from a retrieval invocation including stage timings."""

    results: list[SearchResult] = field(default_factory=list)
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0


def reciprocal_rank_fusion(
    bm25_hits: list[tuple[ChunkRecord, float]],
    dense_hits: list[tuple[ChunkRecord, float]],
    *,
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    dense_weight: float = 1.0,
) -> list[SearchResult]:
    """Fuse BM25 and dense ranked lists using Reciprocal Rank Fusion (RRF)."""
    merged: dict[str, SearchResult] = {}

    for rank, (chunk, score) in enumerate(bm25_hits, start=1):
        contrib = bm25_weight / (rrf_k + rank)
        merged[chunk.chunk_id] = SearchResult(
            chunk=chunk,
            score=contrib,
            bm25_score=float(score),
            bm25_rank=rank,
            rrf_score=contrib,
        )

    for rank, (chunk, score) in enumerate(dense_hits, start=1):
        contrib = dense_weight / (rrf_k + rank)
        existing = merged.get(chunk.chunk_id)
        if existing is None:
            merged[chunk.chunk_id] = SearchResult(
                chunk=chunk,
                score=contrib,
                dense_score=float(score),
                dense_rank=rank,
                rrf_score=contrib,
            )
        else:
            new_rrf = (existing.rrf_score or 0.0) + contrib
            merged[chunk.chunk_id] = replace(
                existing,
                score=new_rrf,
                dense_score=float(score),
                dense_rank=rank,
                rrf_score=new_rrf,
            )

    fused = list(merged.values())
    fused.sort(
        key=lambda item: (
            item.rrf_score or 0.0,
            item.dense_score if item.dense_score is not None else -1.0,
            item.bm25_score if item.bm25_score is not None else -1.0,
        ),
        reverse=True,
    )
    return fused


class HybridRetriever:
    """Dual-path sparse (BM25) + dense retriever with RRF and optional Cross-Encoder reranking."""

    def __init__(
        self,
        store: SQLiteVectorStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
        *,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        recall_candidates_k: int = 20,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.recall_candidates_k = recall_candidates_k

        self._bm25_version: int = -1
        self._bm25: BM25Okapi | None = None
        self._bm25_chunks: list[ChunkRecord] = []

    def _sync_bm25(self) -> None:
        current_version = self.store.version
        if current_version == self._bm25_version:
            return
        chunks = self.store.get_chunks()
        corpus_tokens = [
            tokenize(f"{chunk.title} {chunk.bvid} {chunk.content}") for chunk in chunks
        ]
        # LuceneBM25Okapi requires at least one non-empty document in the corpus.
        if any(corpus_tokens):
            self._bm25 = LuceneBM25Okapi(corpus_tokens)
            self._bm25_chunks = chunks
        else:
            self._bm25 = None
            self._bm25_chunks = []
        self._bm25_version = current_version

    def bm25_search(self, query: str, top_k: int) -> list[tuple[ChunkRecord, float]]:
        """Run sparse BM25 retrieval; zero-overlap chunks (score <= 0) are excluded."""
        if top_k <= 0:
            return []
        self._sync_bm25()
        if self._bm25 is None or not self._bm25_chunks:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        scores = self._bm25.get_scores(q_tokens)
        scored_indices = [
            (idx, float(scores[idx]))
            for idx in range(len(self._bm25_chunks))
            if float(scores[idx]) > 0.0
        ]
        scored_indices.sort(key=lambda pair: pair[1], reverse=True)
        return [(self._bm25_chunks[idx], score) for idx, score in scored_indices[:top_k]]

    def dense_search(self, query: str, top_k: int) -> list[tuple[ChunkRecord, float]]:
        """Run dense cosine similarity search over persisted normalized vectors."""
        if top_k <= 0:
            return []
        q_vec = self.embedder.embed_query(query)
        return self.store.dense_search(q_vec, top_k)

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        rerank_top_n: int = 15,
    ) -> RetrievalOutcome:
        """Execute retrieval according to the requested mode and measure stage timings."""
        if not query or not query.strip():
            return RetrievalOutcome()

        t0 = time.perf_counter()

        if mode == "bm25":
            hits = self.bm25_search(query, top_k)
            elapsed = (time.perf_counter() - t0) * 1000.0
            results = [
                SearchResult(chunk=chunk, score=score, bm25_score=score, bm25_rank=rank)
                for rank, (chunk, score) in enumerate(hits, start=1)
            ]
            return RetrievalOutcome(results=results, retrieval_ms=round(elapsed, 2))

        if mode == "dense":
            hits = self.dense_search(query, top_k)
            elapsed = (time.perf_counter() - t0) * 1000.0
            results = [
                SearchResult(chunk=chunk, score=score, dense_score=score, dense_rank=rank)
                for rank, (chunk, score) in enumerate(hits, start=1)
            ]
            return RetrievalOutcome(results=results, retrieval_ms=round(elapsed, 2))

        if mode not in {"hybrid", "hybrid_rerank"}:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        cand_k = max(top_k, self.recall_candidates_k, rerank_top_n if mode == "hybrid_rerank" else 0)
        bm25_hits = self.bm25_search(query, cand_k)
        dense_hits = self.dense_search(query, cand_k)
        fused = reciprocal_rank_fusion(
            bm25_hits,
            dense_hits,
            rrf_k=self.rrf_k,
            bm25_weight=self.bm25_weight,
            dense_weight=self.dense_weight,
        )
        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        if mode == "hybrid":
            return RetrievalOutcome(
                results=fused[:top_k],
                retrieval_ms=round(retrieval_ms, 2),
                rerank_ms=0.0,
            )

        if self.reranker is None:
            raise RuntimeError("hybrid_rerank mode requested, but no reranker is configured")

        t_rerank = time.perf_counter()
        rerank_pool = fused[: max(1, rerank_top_n)]
        reranked = self.reranker.rerank(query, rerank_pool, top_k)
        rerank_ms = (time.perf_counter() - t_rerank) * 1000.0
        return RetrievalOutcome(
            results=reranked,
            retrieval_ms=round(retrieval_ms, 2),
            rerank_ms=round(rerank_ms, 2),
        )
