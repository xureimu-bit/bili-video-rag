"""Configuration defaults and credential resolution for Bili-Video-RAG."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_DB_PATH = Path("data/bili_rag.db")


@dataclass(slots=True)
class RAGConfig:
    """Centralized configuration for chunking, retrieval, reranking, and generation."""

    db_path: Path = field(default_factory=lambda: Path(os.environ.get("BILI_RAG_DB_PATH", str(DEFAULT_DB_PATH))))
    hf_endpoint: str = field(default_factory=lambda: os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))

    # Chunking parameters
    chunk_size: int = 380
    chunk_overlap: int = 70
    subtitle_max_window_sec: float = 90.0
    subtitle_gap_split_sec: float = 12.0

    # Embedding & Reranking models
    embedding_model: str = field(
        default_factory=lambda: os.environ.get("BILI_RAG_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    )
    embedding_query_instruction: str = "为这个句子生成表示以用于检索相关文章："
    reranker_model: str = field(
        default_factory=lambda: os.environ.get(
            "BILI_RAG_RERANKER_MODEL", "kurolace/kurolace-reranker-tiny-zh-v1"
        )
    )
    device: str = "auto"

    # Retrieval & RRF parameters
    rrf_k: int = 60
    bm25_weight: float = 1.0
    dense_weight: float = 1.0
    recall_candidates_k: int = 20
    rerank_top_n: int = 15
    default_top_k: int = 5
    min_rerank_score: float = 0.25
    min_dense_score: float = 0.35

    # LLM settings (OpenAI-compatible endpoint, no hardcoded keys)
    llm_api_base: str = field(
        default_factory=lambda: os.environ.get("OPENAI_API_BASE", "https://api.deepseek.com/v1")
    )
    llm_model: str = field(default_factory=lambda: os.environ.get("BILI_RAG_LLM_MODEL", "deepseek-chat"))
    llm_timeout_seconds: float = 60.0
    llm_max_context_chars: int = 9000


def resolve_llm_credentials(
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    astrbot_config: str | Path | None = None,
    provider_source: str = "deepseek",
) -> tuple[str, str]:
    """Resolve OpenAI-compatible API base and key without logging or persisting secrets."""
    resolved_base = (
        api_base
        or os.environ.get("OPENAI_API_BASE")
        or "https://api.deepseek.com/v1"
    ).rstrip("/")
    resolved_key = (
        api_key
        or os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()

    if not resolved_key and astrbot_config:
        cfg_path = Path(astrbot_config)
        if cfg_path.is_file():
            data = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
            for src in data.get("provider_sources", []):
                if isinstance(src, dict) and src.get("id") == provider_source:
                    keys = src.get("key") or []
                    candidate = keys[0] if isinstance(keys, list) and keys else (keys if isinstance(keys, str) else "")
                    resolved_key = str(candidate).strip()
                    if src.get("api_base") and not api_base:
                        resolved_base = str(src["api_base"]).rstrip("/")
                    break

    return resolved_base, resolved_key
