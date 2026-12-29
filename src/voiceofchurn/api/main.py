"""FastAPI REST API for VoiceOfChurn analytics, Hybrid RAG, and evaluations."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from voiceofchurn.schemas import (
    ModelBenchmarkMetrics,
    OverviewStats,
    RagAnswer,
    RagEvalReport,
    RagFilters,
    RetrievalHit,
    RetrievalMode,
    SpikeAlert,
    TopicSummary,
    TrendPoint,
)
from voiceofchurn.service import default_service


class SearchRequest(BaseModel):
    query: str = Field(min_length=2)
    top_k: int = Field(default=8, ge=1, le=25)
    mode: RetrievalMode = "hybrid"
    filters: RagFilters | None = None


class AskRequest(BaseModel):
    question: str = Field(min_length=3)
    top_k: int = Field(default=8, ge=1, le=20)
    mode: RetrievalMode = "hybrid"
    filters: RagFilters | None = None
    auto_route_filters: bool = True


@asynccontextmanager
async def lifespan(_: FastAPI):
    try:
        default_service.load()
    except FileNotFoundError:
        pass
    yield


app = FastAPI(
    title="VoiceOfChurn API",
    description="VoC Topic/Sentiment Analytics and Evidence-Grounded Hybrid RAG Copilot",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    loaded = default_service.is_loaded()
    backend = default_service.store.backend_name if default_service.store else None
    n_docs = len(default_service.bundle.df) if default_service.bundle else 0
    return {
        "status": "ok",
        "dataset_loaded": loaded,
        "documents": n_docs,
        "embedding_backend": backend,
    }


@app.get("/overview", response_model=OverviewStats)
def get_overview() -> OverviewStats:
    try:
        bundle, _ = default_service.ensure_loaded()
        return bundle.overview
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/topics", response_model=list[TopicSummary])
def get_topics() -> list[TopicSummary]:
    try:
        bundle, _ = default_service.ensure_loaded()
        return bundle.topics
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/trends", response_model=list[TrendPoint])
def get_trends() -> list[TrendPoint]:
    try:
        bundle, _ = default_service.ensure_loaded()
        return bundle.trends
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/spikes", response_model=list[SpikeAlert])
def get_spikes() -> list[SpikeAlert]:
    try:
        bundle, _ = default_service.ensure_loaded()
        return bundle.spikes
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/benchmark", response_model=ModelBenchmarkMetrics | None)
def get_benchmark() -> ModelBenchmarkMetrics | None:
    try:
        bundle, _ = default_service.ensure_loaded()
        return bundle.model_benchmark
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/search", response_model=dict[str, Any])
def search_complaints(req: SearchRequest) -> dict[str, Any]:
    try:
        hits, ms = default_service.search(
            query=req.query, top_k=req.top_k, mode=req.mode, filters=req.filters
        )
        return {
            "mode": req.mode,
            "latency_ms": ms,
            "count": len(hits),
            "hits": [h.model_dump() for h in hits],
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/ask", response_model=RagAnswer)
def ask_copilot(req: AskRequest) -> RagAnswer:
    try:
        return default_service.ask(
            question=req.question,
            top_k=req.top_k,
            mode=req.mode,
            filters=req.filters,
            auto_route_filters=req.auto_route_filters,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/eval", response_model=RagEvalReport)
def get_eval(refresh: bool = Query(default=False)) -> RagEvalReport:
    try:
        if refresh or default_service.eval_report is None:
            return default_service.run_eval()
        return default_service.eval_report
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/upload", response_model=OverviewStats)
async def upload_csv(file: UploadFile = File(...)) -> OverviewStats:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        name = file.filename or "Uploaded Reviews"
        return default_service.ingest_csv_upload(raw, dataset_name=name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
