"""Unit tests for SmartChunker across Markdown, Bilibili subtitles, and AstrBot caches."""

from __future__ import annotations

import json

import pytest

from bili_rag.chunker import SmartChunker


def test_subtitle_tuple_list_preserves_timestamps_and_overlap() -> None:
    chunker = SmartChunker(chunk_size=75, chunk_overlap=25, subtitle_max_window_sec=100.0)
    subtitles = [
        [0.0, 5.0, "第一段讲解 PyTorch CUDA 显存分配原理。"],
        [5.0, 12.0, "这里说明 caching allocator 的缓存机制。"],
        [12.0, 20.0, "第三段介绍梯度累积与混合精度训练技巧。"],
        [20.0, 28.0, "第四段总结出现 OOM 时的排查命令。"],
    ]
    doc = chunker.chunk_document(
        content=subtitles,
        title="PyTorch 显存优化实战",
        bvid="BV1ab411c7mD",
        source_type="auto",
    )

    assert doc.source_type == "subtitle_json"
    assert doc.bvid == "BV1ab411c7mD"
    assert doc.url == "https://www.bilibili.com/video/BV1ab411c7mD"
    assert len(doc.chunks) >= 2

    # Check chunk metadata completeness and timestamp continuity.
    for idx, chunk in enumerate(doc.chunks):
        assert chunk.doc_id == doc.doc_id
        assert chunk.chunk_index == idx
        assert chunk.start_sec is not None
        assert chunk.end_sec is not None
        assert chunk.start_sec <= chunk.end_sec
        assert len(chunk.content_hash) == 64

    # Overlapping segment should appear in adjacent chunks.
    assert doc.chunks[1].start_sec < doc.chunks[0].end_sec


def test_subtitle_gap_splits_without_forced_overlap() -> None:
    chunker = SmartChunker(chunk_size=300, chunk_overlap=50, subtitle_gap_split_sec=10.0)
    payload = {
        "body": [
            {"from": 0.0, "to": 4.0, "content": "开场介绍 FastAPI 生命周期。"},
            {"from": 30.0, "to": 36.0, "content": "跳过片头后讲解 Pydantic v2 校验。"},
        ]
    }
    doc = chunker.chunk_document(content=payload, title="FastAPI 精讲", bvid="BV1cd411c7mD")
    assert doc.source_type == "subtitle_json"
    assert len(doc.chunks) == 2
    assert doc.chunks[0].start_sec == 0.0
    assert doc.chunks[0].end_sec == 4.0
    assert doc.chunks[1].start_sec == 30.0
    assert doc.chunks[1].end_sec == 36.0


def test_astrbot_cache_import_with_chunk_seconds_and_segments_dict() -> None:
    chunker = SmartChunker(chunk_size=120, chunk_overlap=20)
    cache_payload = {
        "bvid": "BV1ef411c7mD",
        "chunk_seconds": 120,
        "segments": {
            "a" * 64: "第一段语音转写说明 WBI 接口签名的实现方式。",
            "b" * 64: "第二段语音转写讨论 FFmpeg 单声道 16kHz 音频分片逻辑。",
        },
    }
    doc = chunker.chunk_document(
        content=json.dumps(cache_payload, ensure_ascii=False),
        title="AstrBot 转写缓存导入测试",
        source_type="astrbot_cache",
    )
    assert doc.source_type == "astrbot_cache"
    assert doc.bvid == "BV1ef411c7mD"
    assert doc.chunks[0].start_sec == 0.0
    assert doc.chunks[-1].end_sec == 240.0


def test_markdown_heading_breadcrumb_and_overlap() -> None:
    chunker = SmartChunker(chunk_size=90, chunk_overlap=25)
    md = (
        "# 混合检索架构\n\n"
        "稀疏检索使用 jieba 分词配合 BM25，保留报错码与英文标识符。\n\n"
        "稠密检索采用 bge-small-zh-v1.5 编码归一化向量，并使用 RRF 融合双路排名。\n\n"
        "## 二阶段精排\n\n"
        "Cross-Encoder 对 Top-15 候选重新打分并做置信度阈值门控。"
    )
    doc = chunker.chunk_document(content=md, title="RAG 架构笔记", doc_id="rag-arch")
    assert doc.source_type == "markdown"
    assert len(doc.chunks) >= 3
    assert doc.chunks[0].content.startswith("[混合检索架构]")
    assert any("[混合检索架构 > 二阶段精排]" in c.content for c in doc.chunks)


def test_empty_content_raises() -> None:
    chunker = SmartChunker()
    with pytest.raises(ValueError):
        chunker.chunk_document(content="   ", title="empty")


def test_inline_timestamp_text_and_oversized_block_split() -> None:
    chunker = SmartChunker(chunk_size=70, chunk_overlap=20)
    raw = (
        "[00:05] 这是第一句包含时间戳的字幕内容，说明基础架构。\n"
        "[00:25] 这是第二句非常长的技术说明，用来验证超长单段在严格字数限制下能够按句子边界自动切分并且维持时间递增。"
    )
    doc = chunker.chunk_document(content=raw, title="内联时间戳测试", bvid="BV1gh411c7mD")
    assert doc.source_type == "subtitle_json"
    assert len(doc.chunks) >= 2
    assert doc.chunks[0].start_sec == 5.0
    assert doc.chunks[-1].end_sec >= 25.0
    assert all(len(c.content) <= 75 for c in doc.chunks)


def test_astrbot_plain_text_cache_without_chunk_seconds() -> None:
    chunker = SmartChunker(chunk_size=50, chunk_overlap=10)
    payload = {
        "text": "第一段说明 AstrBot 插件配置中心采用乐观锁机制，防止并发写入覆盖。\n\n第二段说明检查任务通过 asyncio.Lock 串行调度，保证一致性。"
    }
    doc = chunker.chunk_document(content=payload, title="AstrBot 纯文本缓存")
    assert doc.source_type == "astrbot_cache"
    assert len(doc.chunks) >= 2
    assert doc.chunks[0].start_sec is None

