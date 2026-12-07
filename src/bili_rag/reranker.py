"""Stage-2 Cross-Encoder reranking with calibrated confidence scores."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Protocol

from .embedder import resolve_model_source, resolve_torch_device
from .models import SearchResult


def sigmoid(logit: float) -> float:
    """Numerically stable sigmoid mapping raw Cross-Encoder logits to (0, 1)."""
    if logit >= 0:
        z = math.exp(-min(logit, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(logit, -60.0))
    return z / (1.0 + z)


class Reranker(Protocol):
    """Protocol for Stage-2 semantic rerankers."""

    model_name: str

    def rerank(self, query: str, candidates: list[SearchResult], top_k: int) -> list[SearchResult]:
        """Score (query, candidate) pairs and return top_k ordered by rerank_score desc."""


class CrossEncoderReranker:
    """Real Cross-Encoder reranker backed by sentence-transformers."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        *,
        device: str = "auto",
        hf_endpoint: str | None = "https://hf-mirror.com",
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.preferred_device = device
        self.hf_endpoint = hf_endpoint
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = None

    def _ensure_loaded(self):
        if self._model is not None:
            return self._model
        model_source = resolve_model_source(self.model_name, self.hf_endpoint)
        from sentence_transformers import CrossEncoder

        device = resolve_torch_device(self.preferred_device)
        self._model = CrossEncoder(model_source, device=device, max_length=self.max_length)
        return self._model

    def warmup(self) -> None:
        """Eagerly load the Cross-Encoder model weights."""
        self._ensure_loaded()

    def rerank(self, query: str, candidates: list[SearchResult], top_k: int) -> list[SearchResult]:
        if not candidates or top_k <= 0:
            return []
        model = self._ensure_loaded()
        pairs = [(query, item.chunk.content) for item in candidates]
        try:
            import torch

            raw_scores = model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
                activation_fn=torch.nn.Identity(),
            )
        except TypeError:
            raw_scores = model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)

        reranked: list[SearchResult] = []
        for item, raw in zip(candidates, raw_scores):
            raw_val = float(raw)
            prob = sigmoid(raw_val)
            reranked.append(
                replace(
                    item,
                    score=prob,
                    rerank_score=prob,
                    rerank_raw_score=raw_val,
                )
            )
        reranked.sort(key=lambda r: r.rerank_score or 0.0, reverse=True)
        return reranked[:top_k]
