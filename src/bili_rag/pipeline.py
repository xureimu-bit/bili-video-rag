"""End-to-end RAG orchestration pipeline connecting chunker, store, retriever, reranker, and generator."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from .chunker import SmartChunker
from .config import RAGConfig
from .embedder import Embedder, SentenceTransformerEmbedder
from .generator import GroundedGenerator, search_results_to_citations
from .models import (
    DeleteResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RetrievalMode,
    SearchResult,
    StageTimings,
    StatsResponse,
    TokenUsage,
)
from .reranker import CrossEncoderReranker, Reranker
from .retriever import HybridRetriever, RetrievalOutcome
from .store import SQLiteVectorStore


class RAGPipeline:
    """Unified service orchestrating ingestion, hybrid retrieval, rerank gating, and grounded QA."""

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        store: SQLiteVectorStore | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        generator: GroundedGenerator | None = None,
        chunker: SmartChunker | None = None,
    ) -> None:
        self.config = config or RAGConfig()
        self.store = store or SQLiteVectorStore(self.config.db_path)
        self.embedder: Embedder = embedder or SentenceTransformerEmbedder(
            model_name=self.config.embedding_model,
            query_instruction=self.config.embedding_query_instruction,
            device=self.config.device,
            hf_endpoint=self.config.hf_endpoint,
        )
        self.reranker: Reranker = reranker or CrossEncoderReranker(
            model_name=self.config.reranker_model,
            device=self.config.device,
            hf_endpoint=self.config.hf_endpoint,
        )
        self.chunker = chunker or SmartChunker(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            subtitle_max_window_sec=self.config.subtitle_max_window_sec,
            subtitle_gap_split_sec=self.config.subtitle_gap_split_sec,
        )
        self.retriever = HybridRetriever(
            self.store,
            self.embedder,
            self.reranker,
            rrf_k=self.config.rrf_k,
            bm25_weight=self.config.bm25_weight,
            dense_weight=self.config.dense_weight,
            recall_candidates_k=self.config.recall_candidates_k,
        )
        self.generator = generator or GroundedGenerator(
            api_base=self.config.llm_api_base,
            model=self.config.llm_model,
            timeout_seconds=self.config.llm_timeout_seconds,
            max_context_chars=self.config.llm_max_context_chars,
        )

    def close(self) -> None:
        self.store.close()

    def ingest(self, request: IngestRequest) -> IngestResponse:
        """Chunk, incrementally embed (reusing cached chunk vectors), and persist a document."""
        chunked = self.chunker.chunk_document(
            content=request.content,
            title=request.title,
            doc_id=request.doc_id,
            bvid=request.bvid,
            url=request.url,
            source_type=request.source_type,
        )

        # 1. Exact idempotent check by explicit doc_id or identical document content hash.
        existing_by_id = self.store.get_document(chunked.doc_id)
        if existing_by_id is not None and existing_by_id.content_hash == chunked.doc_content_hash:
            return IngestResponse(
                doc_id=existing_by_id.doc_id,
                status="skipped_duplicate",
                chunks_created=0,
                chunks_reused=existing_by_id.chunk_count,
                content_hash=existing_by_id.content_hash,
            )

        if request.doc_id is None:
            existing_by_hash = self.store.find_document_by_hash(chunked.doc_content_hash)
            if existing_by_hash is not None:
                return IngestResponse(
                    doc_id=existing_by_hash.doc_id,
                    status="skipped_duplicate",
                    chunks_created=0,
                    chunks_reused=existing_by_hash.chunk_count,
                    content_hash=existing_by_hash.content_hash,
                )

        # 2. Chunk-level incremental embedding reuse by content_hash.
        chunk_hashes = [chunk.content_hash for chunk in chunked.chunks]
        cached_map = self.store.get_cached_embeddings(chunk_hashes)
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        for idx, chunk in enumerate(chunked.chunks):
            if chunk.content_hash not in cached_map:
                missing_indices.append(idx)
                missing_texts.append(chunk.content)

        reused_count = len(chunked.chunks) - len(missing_indices)
        computed = (
            self.embedder.embed_documents(missing_texts)
            if missing_texts
            else np.zeros((0, 0), dtype=np.float32)
        )
        computed_by_pos = {pos: computed[i] for i, pos in enumerate(missing_indices)}

        vectors: list[np.ndarray] = []
        for idx, chunk in enumerate(chunked.chunks):
            vec = cached_map.get(chunk.content_hash)
            if vec is None:
                vec = computed_by_pos[idx]
            vectors.append(vec)
        matrix = np.vstack(vectors).astype(np.float32, copy=False)

        status = self.store.upsert_document(
            doc_id=chunked.doc_id,
            title=chunked.title,
            bvid=chunked.bvid,
            url=chunked.url,
            source_type=chunked.source_type,
            doc_content_hash=chunked.doc_content_hash,
            chunks=chunked.chunks,
            embeddings=matrix,
            metadata=request.metadata,
        )
        return IngestResponse(
            doc_id=chunked.doc_id,
            status=status,
            chunks_created=len(missing_indices),
            chunks_reused=reused_count,
            content_hash=chunked.doc_content_hash,
        )

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 5,
        rerank_top_n: int = 15,
    ) -> RetrievalOutcome:
        return self.retriever.retrieve(query, mode=mode, top_k=top_k, rerank_top_n=rerank_top_n)

    def _check_confidence_gate(
        self,
        mode: RetrievalMode,
        results: list[SearchResult],
        min_rerank_score: float,
    ) -> str | None:
        if not results:
            return "未检索到匹配的知识片段"
        if mode == "hybrid_rerank":
            best = max((item.rerank_score or 0.0) for item in results)
            if best < min_rerank_score:
                return f"最高精排置信度 {best:.3f} 低于拒答阈值 {min_rerank_score:.3f}"
        return None

    def prepare_query(
        self, request: QueryRequest
    ) -> tuple[float, RetrievalOutcome, QueryResponse | None]:
        """Run retrieval + reranking + confidence gating; returns early response if gated."""
        t_start = time.perf_counter()
        outcome = self.retrieve(
            request.query,
            mode=request.mode,
            top_k=request.top_k,
            rerank_top_n=request.rerank_top_n,
        )
        threshold = (
            request.min_rerank_score
            if request.min_rerank_score is not None
            else self.config.min_rerank_score
        )
        gate_reason = self._check_confidence_gate(request.mode, outcome.results, threshold)

        if gate_reason is not None:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return t_start, outcome, self._gated_response(request, outcome, gate_reason, total_ms)

        if not request.generate:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            candidates = search_results_to_citations(outcome.results)
            resp = QueryResponse(
                query=request.query,
                mode=request.mode,
                answer="",
                citations=candidates,
                candidates=candidates,
                refused=False,
                refusal_reason="",
                timings=StageTimings(
                    retrieval_ms=outcome.retrieval_ms,
                    rerank_ms=outcome.rerank_ms,
                    generation_ms=0.0,
                    total_ms=round(total_ms, 2),
                ),
                token_usage=TokenUsage(),
            )
            return t_start, outcome, resp

        return t_start, outcome, None

    @staticmethod
    def assemble_generated_response(
        request: QueryRequest,
        outcome: RetrievalOutcome,
        gen: Any,
        t_start: float,
    ) -> QueryResponse:
        """Assemble final QueryResponse from retrieval and generation outcomes."""
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return QueryResponse(
            query=request.query,
            mode=request.mode,
            answer=gen.answer,
            citations=gen.citations,
            candidates=gen.candidates,
            refused=gen.refused,
            refusal_reason=gen.refusal_reason,
            timings=StageTimings(
                retrieval_ms=outcome.retrieval_ms,
                rerank_ms=outcome.rerank_ms,
                generation_ms=gen.generation_ms,
                total_ms=round(total_ms, 2),
            ),
            token_usage=gen.token_usage,
        )

    async def aquery(self, request: QueryRequest) -> QueryResponse:
        """Async RAG query execution with confidence gating and grounded generation."""
        t_start, outcome, early = self.prepare_query(request)
        if early is not None:
            return early
        gen = await self.generator.generate_async(request.query, outcome.results)
        return self.assemble_generated_response(request, outcome, gen, t_start)

    def query(self, request: QueryRequest) -> QueryResponse:
        """Synchronous RAG query execution for scripts and offline tests."""
        t_start, outcome, early = self.prepare_query(request)
        if early is not None:
            return early
        gen = self.generator.generate_sync(request.query, outcome.results)
        return self.assemble_generated_response(request, outcome, gen, t_start)

    @staticmethod
    def _gated_response(
        request: QueryRequest,
        outcome: RetrievalOutcome,
        reason: str,
        total_ms: float,
    ) -> QueryResponse:
        candidates = search_results_to_citations(outcome.results, cited_indices=set())
        return QueryResponse(
            query=request.query,
            mode=request.mode,
            answer=f"根据当前知识库检索结果，无法回答该问题（{reason}）。",
            citations=[],
            candidates=candidates,
            refused=True,
            refusal_reason=reason,
            timings=StageTimings(
                retrieval_ms=outcome.retrieval_ms,
                rerank_ms=outcome.rerank_ms,
                generation_ms=0.0,
                total_ms=round(total_ms, 2),
            ),
            token_usage=TokenUsage(),
        )

    def delete_document(self, doc_id: str) -> DeleteResponse:
        removed = self.store.delete_document(doc_id)
        return DeleteResponse(doc_id=doc_id, deleted=removed > 0, removed_chunks=removed)

    def stats(self) -> StatsResponse:
        raw = self.store.stats()
        return StatsResponse(
            document_count=raw["document_count"],
            chunk_count=raw["chunk_count"],
            embedding_dim=raw["embedding_dim"],
            embedding_model=self.embedder.model_name,
            reranker_model=self.reranker.model_name if self.reranker else "",
            documents=raw["documents"],
        )

    def health_info(self) -> dict[str, Any]:
        stats = self.store.stats()
        return {
            "status": "ok",
            "document_count": stats["document_count"],
            "chunk_count": stats["chunk_count"],
            "embedding_model": self.embedder.model_name,
            "reranker_model": self.reranker.model_name if self.reranker else "",
            "llm_configured": self.generator.is_configured,
            "llm_model": self.generator.model,
        }
