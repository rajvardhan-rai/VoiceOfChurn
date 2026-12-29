"""Unified service layer loading processed artifacts and serving analytics + Hybrid RAG."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from voiceofchurn.config import settings
from voiceofchurn.data.normalize import normalize_uploaded_csv
from voiceofchurn.nlp.pipeline import PipelineBundle, run_nlp_pipeline, save_pipeline_bundle
from voiceofchurn.rag.copilot import answer_question
from voiceofchurn.rag.eval import run_rag_evaluation
from voiceofchurn.rag.store import HybridComplaintStore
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


class VoiceOfChurnService:
    """Thread-friendly in-memory service backing both FastAPI and Streamlit."""

    def __init__(self, data_dir: Path | None = None, embedding_backend: str | None = None) -> None:
        self.data_dir = data_dir or settings.processed_dir
        self.sample_dir = settings.sample_dir
        self.embedding_backend = embedding_backend or settings.voiceofchurn_embedding_backend
        self.bundle: PipelineBundle | None = None
        self.store: HybridComplaintStore | None = None
        self.eval_report: RagEvalReport | None = None

    def _resolve_active_dir(self) -> Path | None:
        for d in (self.data_dir, self.sample_dir):
            if (d / "complaints_enriched.parquet").exists():
                return d
        return None

    def is_loaded(self) -> bool:
        return self.bundle is not None and self.store is not None

    def load(self, force_reload: bool = False) -> None:
        if self.is_loaded() and not force_reload:
            return
        active_dir = self._resolve_active_dir()
        if active_dir is None:
            raise FileNotFoundError(
                "No processed dataset found in data/processed/ or data/sample/. "
                "Run `python scripts/build_dataset.py` first."
            )

        df = pd.read_parquet(active_dir / "complaints_enriched.parquet")
        overview = OverviewStats.model_validate_json((active_dir / "overview.json").read_text(encoding="utf-8"))
        topics = [TopicSummary.model_validate(x) for x in json.loads((active_dir / "topics.json").read_text(encoding="utf-8"))]
        trends = [TrendPoint.model_validate(x) for x in json.loads((active_dir / "trends.json").read_text(encoding="utf-8"))]
        spikes = [SpikeAlert.model_validate(x) for x in json.loads((active_dir / "spikes.json").read_text(encoding="utf-8"))]

        bench_path = active_dir / "model_benchmark.json"
        benchmark = (
            ModelBenchmarkMetrics.model_validate_json(bench_path.read_text(encoding="utf-8"))
            if bench_path.exists()
            else None
        )

        eval_path = active_dir / "rag_eval.json"
        self.eval_report = (
            RagEvalReport.model_validate_json(eval_path.read_text(encoding="utf-8"))
            if eval_path.exists()
            else None
        )

        self.bundle = PipelineBundle(
            df=df,
            overview=overview,
            topics=topics,
            trends=trends,
            spikes=spikes,
            model_benchmark=benchmark,
        )
        self.store = HybridComplaintStore(
            df=df,
            embedding_backend=self.embedding_backend,
            cache_dir=active_dir,
        )

    def ingest_csv_upload(self, raw_bytes: bytes, dataset_name: str = "Uploaded Reviews") -> OverviewStats:
        """Analyze an uploaded reviews/tickets CSV and hot-swap the active session index."""
        df = normalize_uploaded_csv(raw_bytes)
        bundle = run_nlp_pipeline(df, dataset_name=dataset_name, train_model=len(df) >= 200)
        self.bundle = bundle
        self.store = HybridComplaintStore(df=bundle.df, embedding_backend="lsa")
        self.eval_report = None
        return bundle.overview

    def save_active(self, out_dir: Path | None = None) -> None:
        if self.bundle is None:
            raise RuntimeError("No active bundle to save.")
        target = out_dir or self.data_dir
        save_pipeline_bundle(self.bundle, target)
        if self.eval_report is not None:
            (target / "rag_eval.json").write_text(self.eval_report.model_dump_json(indent=2), encoding="utf-8")

    def ensure_loaded(self) -> tuple[PipelineBundle, HybridComplaintStore]:
        if not self.is_loaded():
            self.load()
        assert self.bundle is not None and self.store is not None
        return self.bundle, self.store

    def search(
        self,
        query: str,
        top_k: int = 8,
        mode: RetrievalMode = "hybrid",
        filters: RagFilters | None = None,
    ) -> tuple[list[RetrievalHit], float]:
        _, store = self.ensure_loaded()
        return store.search(query=query, top_k=top_k, mode=mode, filters=filters)

    def ask(
        self,
        question: str,
        top_k: int = 8,
        mode: RetrievalMode = "hybrid",
        filters: RagFilters | None = None,
        auto_route_filters: bool = True,
    ) -> RagAnswer:
        _, store = self.ensure_loaded()
        return answer_question(
            store=store,
            question=question,
            top_k=top_k,
            mode=mode,
            filters=filters,
            auto_route_filters=auto_route_filters,
        )

    def run_eval(self, max_queries: int | None = None) -> RagEvalReport:
        bundle, store = self.ensure_loaded()
        report = run_rag_evaluation(
            store=store,
            dataset_name=bundle.overview.dataset_name,
            max_queries=max_queries,
        )
        self.eval_report = report
        return report


default_service = VoiceOfChurnService()
