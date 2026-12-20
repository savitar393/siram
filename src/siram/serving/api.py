"""FastAPI REST API SIRAM (/v1/query, /v1/health, /v1/traces/{trace_id})."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from siram.serving.engine import ServingEngine
from siram.serving.schemas import (
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SampleQueryItem,
    TraceSummaryItem,
)
from siram.serving.trace_store import TraceStore


def create_app(
    *,
    engine: Optional[ServingEngine] = None,
    trace_store: Optional[TraceStore] = None,
    mount_frontend: bool = True,
) -> FastAPI:
    """Bangun instance FastAPI SIRAM yang mudah diuji tanpa global state."""
    active_engine = engine or ServingEngine(trace_store=trace_store)

    api = FastAPI(
        title="SIRAM API — Asisten RPS Universitas Sebelas Maret",
        description=(
            "API serving untuk sistem RAG adaptif (B4), adapter LoRA (B5), dan Guarded Agent (B6) "
            "berbasis korpus 6.291 RPS UNS v1.1 dengan sitasi verbatim, verifikasi NLI, dan 3 jalur fallback."
        ),
        version="0.1.0",
    )
    api.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
    api.state.engine = active_engine

    @api.get("/v1/health", response_model=HealthResponse, tags=["Observability"])
    def get_health() -> HealthResponse:
        return active_engine.health()

    @api.get("/v1/examples", response_model=List[SampleQueryItem], tags=["Query"])
    def get_examples() -> List[SampleQueryItem]:
        return active_engine.sample_queries()

    @api.post("/v1/query", response_model=QueryResponse, tags=["Query"])
    def post_query(payload: QueryRequest) -> QueryResponse:
        if not payload.query.strip():
            raise HTTPException(status_code=422, detail="Pertanyaan tidak boleh kosong.")
        return active_engine.handle_query(payload)

    @api.get("/v1/traces", response_model=List[TraceSummaryItem], tags=["Observability"])
    def list_traces(limit: int = Query(default=20, ge=1, le=100)) -> List[TraceSummaryItem]:
        return active_engine.trace_store.list_recent(limit=limit)

    @api.get("/v1/traces/{trace_id}", response_model=QueryResponse, tags=["Observability"])
    def get_trace(trace_id: str) -> QueryResponse:
        record = active_engine.trace_store.get(trace_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Trace '{trace_id}' tidak ditemukan.")
        return record

    if mount_frontend:
        dist_dir = Path(__file__).resolve().parents[3] / "frontend" / "dist"
        if dist_dir.is_dir():
            api.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="frontend")

    return api


app = create_app()
