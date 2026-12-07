"""Unit tests for Stage-2 Cross-Encoder reranking and low-confidence refusal gating."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from bili_rag.config import RAGConfig
from bili_rag.models import ChunkRecord, IngestRequest, QueryRequest, SearchResult
from bili_rag.reranker import CrossEncoderReranker, sigmoid
from bili_rag.pipeline import RAGPipeline
from tests.conftest import DeterministicTokenOverlapReranker


def test_cross_encoder_reranker_sigmoid_calibration_and_order() -> None:
    assert abs(sigmoid(0.0) - 0.5) < 1e-9
    assert sigmoid(6.0) > 0.99
    assert sigmoid(-6.0) < 0.01

    reranker = CrossEncoderReranker(model_name="dummy")

    class _FakeCrossEncoder:
        def predict(self, pairs, batch_size=16, show_progress_bar=False):
            # Second candidate gets higher logit than first.
            return [-3.0, 2.5]

    reranker._model = _FakeCrossEncoder()
    c1 = SearchResult(ChunkRecord("d1#c0", "d1", "", "Doc1", "", None, None, 0, "irrelevant", "h1"), score=0.5)
    c2 = SearchResult(ChunkRecord("d2#c0", "d2", "", "Doc2", "", None, None, 0, "relevant", "h2"), score=0.4)

    ranked = reranker.rerank("query", [c1, c2], top_k=2)
    assert ranked[0].chunk.chunk_id == "d2#c0"
    assert ranked[0].rerank_raw_score == 2.5
    assert ranked[0].rerank_score == sigmoid(2.5)
    assert ranked[1].rerank_score == sigmoid(-3.0)


def test_low_confidence_rerank_score_triggers_refusal_without_llm_call(tmp_path: Path, fake_embedder) -> None:
    low_reranker = DeterministicTokenOverlapReranker(fixed_score=0.12)
    cfg = RAGConfig(db_path=tmp_path / "gate.db", min_rerank_score=0.25)
    pipeline = RAGPipeline(cfg, embedder=fake_embedder, reranker=low_reranker)
    pipeline.generator.set_credentials(api_key="test-key")

    pipeline.ingest(
        IngestRequest(
            doc_id="d1",
            title="FastAPI 异步路由",
            content="FastAPI 对 sync def 路由会自动分发到线程池执行，避免阻塞事件循环。",
        )
    )

    with patch.object(pipeline.generator, "generate_sync", side_effect=AssertionError("LLM must not be called")):
        resp = pipeline.query(
            QueryRequest(
                query="火星殖民地 2099 年的人口统计数据是多少？",
                mode="hybrid_rerank",
                top_k=3,
                generate=True,
            )
        )

    assert resp.refused is True
    assert resp.citations == []
    assert resp.token_usage.total_tokens == 0
    assert "低于拒答阈值" in resp.refusal_reason
    pipeline.close()
