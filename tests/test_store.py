"""Unit tests for SQLite persistence, reload across restarts, and incremental deduplication."""

from __future__ import annotations

from pathlib import Path

from bili_rag.config import RAGConfig
from bili_rag.models import IngestRequest
from bili_rag.pipeline import RAGPipeline
from bili_rag.store import SQLiteVectorStore


def test_idempotent_ingest_and_incremental_chunk_reuse(tmp_path: Path, fake_embedder, fake_reranker) -> None:
    db_path = tmp_path / "rag.db"
    cfg = RAGConfig(db_path=db_path, chunk_size=80, chunk_overlap=15)
    pipeline = RAGPipeline(cfg, embedder=fake_embedder, reranker=fake_reranker)

    content_v1 = (
        "# 第一章\n\nSQLite 使用 float32 blob 持久化归一化向量，重启后直接加载无需重建。\n\n"
        "# 第二章\n\n旧版本第二章内容，待会儿会被修改。"
    )
    res1 = pipeline.ingest(IngestRequest(doc_id="doc-1", title="持久化设计", content=content_v1))
    assert res1.status == "ingested"
    assert res1.chunks_created >= 2
    assert len(fake_embedder.doc_calls) == 1

    # Re-ingest identical document -> skipped_duplicate, zero embedder calls.
    res_dup = pipeline.ingest(IngestRequest(doc_id="doc-1", title="持久化设计", content=content_v1))
    assert res_dup.status == "skipped_duplicate"
    assert res_dup.chunks_created == 0
    assert res_dup.chunks_reused == res1.chunks_created
    assert len(fake_embedder.doc_calls) == 1

    # Update only chapter 2 -> chapter 1 chunk vector is reused by content_hash.
    content_v2 = (
        "# 第一章\n\nSQLite 使用 float32 blob 持久化归一化向量，重启后直接加载无需重建。\n\n"
        "# 第二章\n\n新版本第二章内容，介绍 RRF 融合参数 k=60。"
    )
    res_upd = pipeline.ingest(IngestRequest(doc_id="doc-1", title="持久化设计", content=content_v2))
    assert res_upd.status == "updated"
    assert res_upd.chunks_reused >= 1
    assert res_upd.chunks_created >= 1
    assert len(fake_embedder.doc_calls) == 2
    assert len(fake_embedder.doc_calls[-1]) == res_upd.chunks_created
    pipeline.close()


def test_sqlite_persistence_survives_restart_without_rebuild(tmp_path: Path, fake_embedder, fake_reranker) -> None:
    db_path = tmp_path / "persist.db"
    cfg = RAGConfig(db_path=db_path)

    p1 = RAGPipeline(cfg, embedder=fake_embedder, reranker=fake_reranker)
    p1.ingest(
        IngestRequest(
            doc_id="vid-1",
            bvid="BV1xx411c7mD",
            title="Python asyncio 协程调度",
            content=[[0.0, 10.0, "asyncio 事件循环通过 epoll 多路复用调度协程任务。"]],
        )
    )
    p1.close()

    # Re-open fresh store + pipeline against the same SQLite file.
    store2 = SQLiteVectorStore(db_path)
    p2 = RAGPipeline(cfg, store=store2, embedder=fake_embedder, reranker=fake_reranker)
    stats = p2.stats()
    assert stats.document_count == 1
    assert stats.chunk_count == 1

    # Dense search works immediately with zero document re-embedding.
    calls_before = len(fake_embedder.doc_calls)
    hits = p2.retrieve("asyncio 事件循环", mode="dense", top_k=3)
    assert len(fake_embedder.doc_calls) == calls_before
    assert len(hits.results) == 1
    assert hits.results[0].chunk.bvid == "BV1xx411c7mD"

    del_res = p2.delete_document("vid-1")
    assert del_res.deleted is True
    assert del_res.removed_chunks == 1
    assert p2.stats().chunk_count == 0
    p2.close()
