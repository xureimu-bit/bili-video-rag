"""Unit tests for tokenizer, BM25, dense cosine, and RRF hybrid retrieval."""

from __future__ import annotations

from pathlib import Path

from bili_rag.config import RAGConfig
from bili_rag.models import ChunkRecord, IngestRequest
from bili_rag.pipeline import RAGPipeline
from bili_rag.retriever import reciprocal_rank_fusion
from bili_rag.tokenizer import tokenize


def test_tokenizer_preserves_tech_terms_bvids_and_error_codes() -> None:
    tokens = tokenize("处理 BV1TidkYyEMe 的 CUDA_ERROR_OUT_OF_MEMORY 与 HTTP -101 错误，使用 bge-small-zh-v1.5")
    assert "bv1tidkyyeme" in tokens
    assert "cuda_error_out_of_memory" in tokens
    assert "-101" in tokens
    assert "101" in tokens
    assert "bge-small-zh-v1.5" in tokens
    assert "bge" in tokens


def test_reciprocal_rank_fusion_math_and_consensus_boost() -> None:
    c_a = ChunkRecord("a#c0", "a", "", "A", "", None, None, 0, "alpha", "ha")
    c_b = ChunkRecord("b#c0", "b", "", "B", "", None, None, 0, "beta", "hb")
    c_c = ChunkRecord("c#c0", "c", "", "C", "", None, None, 0, "gamma", "hc")

    # c_b ranks #2 in both paths; c_a only #1 in bm25; c_c only #1 in dense.
    # With k=60: c_b = 2/(60+2) = 0.03226 > c_a = 1/(60+1) = 0.01639.
    fused = reciprocal_rank_fusion(
        bm25_hits=[(c_a, 10.0), (c_b, 8.0)],
        dense_hits=[(c_c, 0.95), (c_b, 0.90)],
        rrf_k=60,
    )
    assert fused[0].chunk.chunk_id == "b#c0"
    assert abs((fused[0].rrf_score or 0.0) - (2.0 / 62.0)) < 1e-9
    assert fused[0].bm25_rank == 2
    assert fused[0].dense_rank == 2


def test_bm25_excludes_zero_overlap_and_hybrid_retrieves_exact_codes(tmp_path: Path, fake_embedder, fake_reranker) -> None:
    cfg = RAGConfig(db_path=tmp_path / "ret.db")
    pipeline = RAGPipeline(cfg, embedder=fake_embedder, reranker=fake_reranker)

    pipeline.ingest(
        IngestRequest(
            doc_id="cuda-doc",
            title="CUDA 显存排查",
            content="训练报 CUDA_ERROR_OUT_OF_MEMORY 时应减小 batch_size 并启用 gradient checkpointing。",
        )
    )
    pipeline.ingest(
        IngestRequest(
            doc_id="coffee-doc",
            title="手冲咖啡指南",
            content="手冲咖啡建议水温 92 度，粉水比 1:15，总萃取时间控制在两分钟左右。",
        )
    )

    bm25_hits = pipeline.retrieve("CUDA_ERROR_OUT_OF_MEMORY", mode="bm25", top_k=5)
    assert len(bm25_hits.results) == 1
    assert bm25_hits.results[0].chunk.doc_id == "cuda-doc"

    # Zero-overlap query should return empty BM25 list instead of arbitrary 0-score documents.
    empty_bm25 = pipeline.retrieve("量子力学超导材料", mode="bm25", top_k=5)
    assert empty_bm25.results == []

    hybrid_hits = pipeline.retrieve("CUDA_ERROR_OUT_OF_MEMORY 显存", mode="hybrid", top_k=2)
    assert hybrid_hits.results[0].chunk.doc_id == "cuda-doc"
    pipeline.close()
