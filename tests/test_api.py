"""End-to-end offline tests for FastAPI REST endpoints and Pydantic v2 validation."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from bili_rag.api import create_app
from bili_rag.config import RAGConfig
from bili_rag.generator import GenerationOutcome
from bili_rag.models import TokenUsage
from bili_rag.pipeline import RAGPipeline


def test_fastapi_endpoints_and_pydantic_validation(tmp_path: Path, fake_embedder, fake_reranker) -> None:
    cfg = RAGConfig(db_path=tmp_path / "api.db", min_rerank_score=0.1)
    pipeline = RAGPipeline(cfg, embedder=fake_embedder, reranker=fake_reranker)
    pipeline.generator.set_credentials(api_key="test-key")
    app = create_app(pipeline)

    with TestClient(app) as client:
        # Web console HTML served at /
        home = client.get("/")
        assert home.status_code == 200
        assert "Bili-Video-RAG" in home.text

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # 1. Ingest Bilibili timed subtitle payload
        ingest_resp = client.post(
            "/ingest",
            json={
                "doc_id": "sub-1",
                "bvid": "BV1xy411c7mD",
                "title": "B 站 WBI 签名与字幕获取",
                "content": [
                    [15.0, 28.0, "调用 B 站 player/wbi/v2 接口前需要先从 nav 接口提取 img_url 和 sub_url 进行 WBI 重排签名。"]
                ],
            },
        )
        assert ingest_resp.status_code == 200
        assert ingest_resp.json()["status"] == "ingested"

        # 2. Strict Pydantic validation errors (422)
        assert client.post("/ingest", json={"title": "x", "content": "ok", "extra_field": 1}).status_code == 422
        assert client.post("/ingest", json={"title": "x", "bvid": "INVALID", "content": "ok"}).status_code == 422
        assert client.post("/ingest", json={"title": "x", "content": "   "}).status_code == 422
        assert client.post("/query", json={"query": "test", "mode": "bad_mode"}).status_code == 422
        assert client.post("/query", json={"query": "test", "top_k": 0}).status_code == 422

        # 3. Stats check
        stats = client.get("/stats")
        assert stats.status_code == 200
        assert stats.json()["document_count"] == 1
        assert stats.json()["chunk_count"] == 1

        # 4. Query in retrieval-only mode (generate=False)
        q_ret = client.post(
            "/query",
            json={"query": "WBI 签名怎么获取？", "mode": "hybrid_rerank", "top_k": 3, "generate": False},
        )
        assert q_ret.status_code == 200
        data_ret = q_ret.json()
        assert data_ret["refused"] is False
        assert data_ret["citations"][0]["bvid"] == "BV1xy411c7mD"
        assert data_ret["citations"][0]["timestamp_url"].endswith("?t=15")

        # 5. Query with mocked async generator
        async def fake_generate_async(query, results, *, client=None):
            return pipeline.generator._finalize(
                json.dumps(
                    {
                        "refused": False,
                        "answer": "获取字幕前需先从 nav 接口取 img_url 和 sub_url 计算 WBI 签名 [1]。",
                        "cited_refs": [1],
                    },
                    ensure_ascii=False,
                ),
                results,
                {"prompt_tokens": 80, "completion_tokens": 25, "total_tokens": 105},
                12.5,
            )

        pipeline.generator.generate_async = AsyncMock(side_effect=fake_generate_async)
        q_gen = client.post(
            "/query",
            json={"query": "WBI 签名怎么获取？", "mode": "hybrid_rerank", "top_k": 3, "generate": True},
        )
        assert q_gen.status_code == 200
        body = q_gen.json()
        assert body["refused"] is False
        assert "[1]" in body["answer"]
        assert body["citations"][0]["time_range"] == "00:15-00:28"
        assert body["token_usage"]["total_tokens"] == 105

        # 6. Delete document + 404 on missing
        del_ok = client.delete("/documents/sub-1")
        assert del_ok.status_code == 200
        assert del_ok.json()["deleted"] is True
        assert client.delete("/documents/sub-1").status_code == 404
    pipeline.close()


def test_query_returns_503_when_llm_key_missing_and_not_gated(tmp_path: Path, fake_embedder, fake_reranker) -> None:
    cfg = RAGConfig(db_path=tmp_path / "nokey.db", min_rerank_score=0.0)
    pipeline = RAGPipeline(cfg, embedder=fake_embedder, reranker=fake_reranker)
    app = create_app(pipeline)

    with TestClient(app) as client:
        client.post(
            "/ingest",
            json={"doc_id": "d1", "title": "测试文档", "content": "FastAPI 校验测试内容。"},
        )
        res = client.post(
            "/query",
            json={"query": "FastAPI 校验测试", "mode": "hybrid_rerank", "generate": True},
        )
        assert res.status_code == 503
        assert "DEEPSEEK_API_KEY" in res.json()["detail"]
    pipeline.close()
