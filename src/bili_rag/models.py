"""Shared data models and Pydantic v2 API schemas for Bili-Video-RAG."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from pydantic import BaseModel, ConfigDict, Field, model_validator


RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]
SourceFormat = Literal["auto", "markdown", "text", "subtitle_json", "astrbot_cache"]
BVID_RE = re.compile(r"BV[0-9A-Za-z]{10}")


def format_timestamp(seconds: float | None) -> str:
    """Format seconds as MM:SS or HH:MM:SS for UI display and prompts."""
    if seconds is None or seconds < 0:
        return ""
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_time_range(start_sec: float | None, end_sec: float | None) -> str:
    """Format a [start_sec, end_sec] interval cleanly."""
    if start_sec is None and end_sec is None:
        return ""
    start_s = format_timestamp(start_sec if start_sec is not None else end_sec)
    end_s = format_timestamp(end_sec if end_sec is not None else start_sec)
    if start_s == end_s:
        return start_s
    return f"{start_s}-{end_s}"


def build_timestamp_url(url: str, bvid: str, start_sec: float | None) -> str:
    """Attach a playback timestamp query parameter (?t=sec) for Bilibili video URLs."""
    base_url = url.strip()
    if not base_url and bvid and BVID_RE.fullmatch(bvid.strip()):
        base_url = f"https://www.bilibili.com/video/{bvid.strip()}"
    if not base_url:
        return ""
    if start_sec is None or start_sec <= 0:
        return base_url
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if not (host == "bilibili.com" or host.endswith(".bilibili.com")):
        return base_url
    params = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k != "t"]
    params.append(("t", str(int(start_sec))))
    return urlunparse(parsed._replace(query=urlencode(params)))


@dataclass(slots=True)
class ChunkRecord:
    """Normalized chunk with provenance metadata and content hash."""

    chunk_id: str
    doc_id: str
    bvid: str
    title: str
    url: str
    start_sec: float | None
    end_sec: float | None
    chunk_index: int
    content: str
    content_hash: str


@dataclass(slots=True)
class SearchResult:
    """Single retrieval candidate carrying multi-path scores and rank provenance."""

    chunk: ChunkRecord
    score: float
    bm25_score: float | None = None
    bm25_rank: int | None = None
    dense_score: float | None = None
    dense_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    rerank_raw_score: float | None = None


@dataclass(slots=True)
class DocumentInfo:
    """Document-level summary stored in SQLite."""

    doc_id: str
    title: str
    bvid: str
    url: str
    source_type: str
    content_hash: str
    chunk_count: int
    created_at: str
    updated_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


class IngestRequest(BaseModel):
    """Strict Pydantic v2 payload for POST /ingest."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    doc_id: str | None = Field(default=None, max_length=128)
    bvid: str = Field(default="", max_length=32)
    title: str = Field(..., min_length=1, max_length=300)
    url: str = Field(default="", max_length=500)
    source_type: SourceFormat = Field(default="auto")
    content: str | list[Any] | dict[str, Any]
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_non_empty_content(self) -> "IngestRequest":
        if isinstance(self.content, str) and not self.content.strip():
            raise ValueError("content must not be empty")
        if isinstance(self.content, (list, dict)) and not self.content:
            raise ValueError("content must not be empty")
        if self.bvid and not BVID_RE.fullmatch(self.bvid):
            raise ValueError("bvid must match BV followed by 10 alphanumeric characters")
        return self


class IngestResponse(BaseModel):
    """Response returned by POST /ingest."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    status: Literal["ingested", "updated", "skipped_duplicate"]
    chunks_created: int
    chunks_reused: int = 0
    content_hash: str


class QueryRequest(BaseModel):
    """Strict Pydantic v2 payload for POST /query."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(..., min_length=1, max_length=1000)
    mode: RetrievalMode = Field(default="hybrid_rerank")
    top_k: int = Field(default=5, ge=1, le=20)
    rerank_top_n: int = Field(default=15, ge=1, le=50)
    min_rerank_score: float | None = Field(default=None, ge=0.0, le=1.0)
    generate: bool = Field(default=True)


class Citation(BaseModel):
    """Grounded citation or candidate chunk returned to API and UI callers."""

    model_config = ConfigDict(extra="forbid")

    ref_index: int = Field(..., ge=1)
    chunk_id: str
    doc_id: str
    bvid: str = ""
    title: str
    url: str = ""
    timestamp_url: str = ""
    start_sec: float | None = None
    end_sec: float | None = None
    time_range: str = ""
    content: str
    score: float
    bm25_score: float | None = None
    dense_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    cited_in_answer: bool = True


class TokenUsage(BaseModel):
    """LLM token consumption for a single query."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class StageTimings(BaseModel):
    """Per-stage execution latency in milliseconds."""

    model_config = ConfigDict(extra="forbid")

    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0


class QueryResponse(BaseModel):
    """Structured RAG response returned by POST /query."""

    model_config = ConfigDict(extra="forbid")

    query: str
    mode: RetrievalMode
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    candidates: list[Citation] = Field(default_factory=list)
    refused: bool = False
    refusal_reason: str = ""
    timings: StageTimings = Field(default_factory=StageTimings)
    token_usage: TokenUsage = Field(default_factory=TokenUsage)


class StatsResponse(BaseModel):
    """Knowledge base inventory and runtime configuration stats."""

    model_config = ConfigDict(extra="forbid")

    document_count: int
    chunk_count: int
    embedding_dim: int
    embedding_model: str
    reranker_model: str
    documents: list[dict[str, Any]] = Field(default_factory=list)


class DeleteResponse(BaseModel):
    """Response for DELETE /documents/{doc_id}."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    deleted: bool
    removed_chunks: int
