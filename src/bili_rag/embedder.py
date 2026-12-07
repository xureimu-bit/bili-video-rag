"""Dense text embedding interfaces and SentenceTransformer implementation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np


MODEL_CACHE_DIR = Path.home() / ".cache" / "bili_rag" / "models"
MODELSCOPE_CORE_FILES = {
    "config.json",
    "model.safetensors",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
    "modules.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
}


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize 1D or 2D float32 arrays safely (zero vectors remain zero)."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0).astype(np.float32)
    return arr / safe_norms


def configure_hf_mirror(hf_endpoint: str | None) -> None:
    """Configure HuggingFace domestic mirror and disable XET protocol when using a mirror."""
    if hf_endpoint and not os.environ.get("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = hf_endpoint
    active_endpoint = os.environ.get("HF_ENDPOINT", "")
    if "hf-mirror" in active_endpoint and not os.environ.get("HF_HUB_DISABLE_XET"):
        os.environ["HF_HUB_DISABLE_XET"] = "1"


def _has_complete_weights(directory: Path) -> bool:
    return (directory / "config.json").is_file() and (
        (directory / "model.safetensors").is_file() or (directory / "pytorch_model.bin").is_file()
    )


def download_modelscope_snapshot(model_name: str, target_dir: Path | None = None) -> Path:
    """Download core Transformer/SentenceTransformer files from ModelScope when HF is unreachable."""
    dest = target_dir or (MODEL_CACHE_DIR / model_name.replace("/", "--"))
    if _has_complete_weights(dest):
        return dest

    dest.mkdir(parents=True, exist_ok=True)
    api_url = f"https://www.modelscope.cn/api/v1/models/{model_name}/repo/files?Revision=master&Recursive=True"
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        resp = client.get(api_url)
        resp.raise_for_status()
        files = resp.json().get("Data", {}).get("Files") or []
        available = {f["Path"]: f for f in files if isinstance(f, dict) and f.get("Type") == "blob"}

        to_fetch: list[str] = [p for p in available if p in MODELSCOPE_CORE_FILES]
        if "model.safetensors" not in to_fetch and "pytorch_model.bin" in available:
            to_fetch.append("pytorch_model.bin")

        for rel_path in to_fetch:
            out_path = dest / rel_path
            expected_size = int(available[rel_path].get("Size") or 0)
            if out_path.is_file() and (expected_size <= 0 or out_path.stat().st_size == expected_size):
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
            file_url = f"https://modelscope.cn/models/{model_name}/resolve/master/{rel_path}"
            try:
                with client.stream("GET", file_url, timeout=300.0) as stream:
                    stream.raise_for_status()
                    with tmp_path.open("wb") as fh:
                        for chunk in stream.iter_bytes(chunk_size=1024 * 256):
                            fh.write(chunk)
                tmp_path.replace(out_path)
            finally:
                tmp_path.unlink(missing_ok=True)

    if not _has_complete_weights(dest):
        raise RuntimeError(f"Incomplete ModelScope download for {model_name}")
    return dest


def resolve_model_source(model_name: str, hf_endpoint: str | None = None) -> str:
    """Resolve local path, cached HF snapshot, or download via HF/ModelScope fallback."""
    configure_hf_mirror(hf_endpoint)
    local_candidate = Path(model_name)
    if local_candidate.exists():
        return str(local_candidate)

    ms_cache = MODEL_CACHE_DIR / model_name.replace("/", "--")
    if _has_complete_weights(ms_cache):
        return str(ms_cache)

    # Check if already cached in local HuggingFace hub cache.
    try:
        from huggingface_hub import snapshot_download

        cached = snapshot_download(model_name, local_files_only=True)
        if _has_complete_weights(Path(cached)):
            return cached
    except Exception:
        pass

    # Prefer ModelScope directly if mirror 308-redirects LFS files back to blocked huggingface.co.
    if os.environ.get("BILI_RAG_MODEL_SOURCE", "").lower() == "modelscope":
        return str(download_modelscope_snapshot(model_name, ms_cache))

    # Probe whether HuggingFace / mirror serves weights directly without redirecting to a blocked host.
    probe_url = (
        f"{os.environ.get('HF_ENDPOINT', 'https://huggingface.co').rstrip('/')}/"
        f"{model_name}/resolve/main/model.safetensors"
    )
    try:
        r = httpx.head(probe_url, follow_redirects=False, timeout=5.0)
        loc = r.headers.get("location", "")
        if r.status_code in {301, 302, 307, 308} and "huggingface.co" in loc:
            return str(download_modelscope_snapshot(model_name, ms_cache))
    except Exception:
        return str(download_modelscope_snapshot(model_name, ms_cache))

    return model_name


def resolve_torch_device(preferred: str = "auto") -> str:
    """Resolve runtime device ('cuda' or 'cpu') cleanly."""
    if preferred and preferred != "auto":
        return preferred
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class Embedder(Protocol):
    """Protocol for dense semantic embedding providers."""

    model_name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Encode a batch of document chunks into float32 L2-normalized vectors [N, D]."""

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single search query into a float32 L2-normalized vector [D]."""


class SentenceTransformerEmbedder:
    """Real Chinese/multilingual dense embedder backed by sentence-transformers."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-zh-v1.5",
        *,
        query_instruction: str = "为这个句子生成表示以用于检索相关文章：",
        device: str = "auto",
        hf_endpoint: str | None = "https://hf-mirror.com",
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.query_instruction = query_instruction
        self.preferred_device = device
        self.hf_endpoint = hf_endpoint
        self.batch_size = batch_size
        self._model = None
        self._dimension: int | None = None

    def _ensure_loaded(self):
        if self._model is not None:
            return self._model
        model_source = resolve_model_source(self.model_name, self.hf_endpoint)
        from sentence_transformers import SentenceTransformer

        device = resolve_torch_device(self.preferred_device)
        self._model = SentenceTransformer(model_source, device=device)
        dim_fn = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self._dimension = int(dim_fn())
        return self._model

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            self._ensure_loaded()
        return int(self._dimension or 0)

    def warmup(self) -> None:
        """Eagerly load the embedding model weights."""
        self._ensure_loaded()

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            dim = self._dimension or 0
            return np.zeros((0, dim), dtype=np.float32)
        model = self._ensure_loaded()
        vectors = model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return l2_normalize(vectors)

    def embed_query(self, query: str) -> np.ndarray:
        model = self._ensure_loaded()
        prompt_text = (
            f"{self.query_instruction}{query}"
            if self.query_instruction and "bge" in self.model_name.lower()
            else query
        )
        vector = model.encode(
            [prompt_text],
            batch_size=1,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return l2_normalize(vector)
