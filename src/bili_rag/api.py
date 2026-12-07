"""FastAPI REST service and built-in web QA console for Bili-Video-RAG."""

from __future__ import annotations

import argparse
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse

from .config import RAGConfig, resolve_llm_credentials
from .models import (
    DeleteResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    StatsResponse,
)
from .pipeline import RAGPipeline

STATIC_INDEX = Path(__file__).resolve().parents[2] / "static" / "index.html"


def _build_default_pipeline(
    *,
    db_path: str | Path | None = None,
    astrbot_config: str | Path | None = None,
    provider_source: str = "deepseek",
) -> RAGPipeline:
    cfg = RAGConfig()
    if db_path:
        cfg.db_path = Path(db_path)
    pipeline = RAGPipeline(cfg)
    cfg_path = astrbot_config or os.environ.get("BILI_RAG_ASTRBOT_CONFIG")
    api_base, api_key = resolve_llm_credentials(
        astrbot_config=cfg_path,
        provider_source=provider_source,
    )
    if api_key:
        pipeline.generator.set_credentials(api_base=api_base, api_key=api_key)
    return pipeline


def create_app(pipeline: RAGPipeline | None = None) -> FastAPI:
    """Create a FastAPI application bound to an optional injected RAGPipeline."""
    owns_pipeline = pipeline is None
    service_holder: dict[str, RAGPipeline | None] = {"service": pipeline}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if service_holder["service"] is None:
            service_holder["service"] = _build_default_pipeline()
        try:
            yield
        finally:
            if owns_pipeline and service_holder["service"] is not None:
                service_holder["service"].close()
                service_holder["service"] = None

    app = FastAPI(
        title="Bili-Video-RAG",
        description="Hybrid RAG QA service for Bilibili long-video transcripts & technical docs",
        version="0.1.0",
        lifespan=lifespan,
    )

    def get_service() -> RAGPipeline:
        if service_holder["service"] is None:
            service_holder["service"] = _build_default_pipeline()
        return service_holder["service"]

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index_page() -> HTMLResponse:
        if not STATIC_INDEX.is_file():
            raise HTTPException(status_code=404, detail="Web console index.html not found")
        return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict[str, Any]:
        return get_service().health_info()

    @app.get("/stats", response_model=StatsResponse)
    def stats() -> StatsResponse:
        return get_service().stats()

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(request: IngestRequest) -> IngestResponse:
        try:
            return get_service().ingest(request)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/query", response_model=QueryResponse)
    async def query(request: QueryRequest) -> QueryResponse:
        service = get_service()
        t_start, outcome, early = await run_in_threadpool(service.prepare_query, request)
        if early is not None:
            return early
        if not service.generator.is_configured:
            raise HTTPException(
                status_code=503,
                detail="LLM API key is not configured; set DEEPSEEK_API_KEY or pass generate=false.",
            )
        try:
            gen = await service.generator.generate_async(request.query, outcome.results)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"Upstream LLM request failed: {type(exc).__name__}") from exc
        return service.assemble_generated_response(request, outcome, gen, t_start)

    @app.delete("/documents/{doc_id}", response_model=DeleteResponse)
    def delete_document(doc_id: str) -> DeleteResponse:
        res = get_service().delete_document(doc_id)
        if not res.deleted:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
        return res

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Bili-Video-RAG FastAPI server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db-path", default=None)
    parser.add_argument("--astrbot-config", default=None)
    parser.add_argument("--provider-source", default="deepseek")
    args = parser.parse_args()

    pipeline = _build_default_pipeline(
        db_path=args.db_path,
        astrbot_config=args.astrbot_config,
        provider_source=args.provider_source,
    )
    uvicorn.run(create_app(pipeline), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
