"""End-to-end NLP analytics pipeline runner and artifact saver."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from voiceofchurn.nlp.sentiment import enrich_sentiment_and_risk
from voiceofchurn.nlp.topics import discover_topics
from voiceofchurn.nlp.trends import compute_monthly_trends, detect_topic_spikes
from voiceofchurn.schemas import (
    ModelBenchmarkMetrics,
    OverviewStats,
    SpikeAlert,
    TopicSummary,
    TrendPoint,
)


@dataclass
class PipelineBundle:
    """In-memory analytics output for a dataset."""

    df: pd.DataFrame
    overview: OverviewStats
    topics: list[TopicSummary]
    trends: list[TrendPoint]
    spikes: list[SpikeAlert]
    model_benchmark: ModelBenchmarkMetrics | None


def build_overview(
    df: pd.DataFrame,
    dataset_name: str,
    n_topics: int,
    silhouette: float,
    n_spikes: int,
) -> OverviewStats:
    top_products = (
        df.groupby("product")
        .agg(
            count=("complaint_id", "count"),
            avg_escalation_risk=("escalation_risk", "mean"),
            churn_intent_rate_pct=("churn_intent", lambda s: float(s.mean() * 100)),
        )
        .sort_values("count", ascending=False)
        .head(10)
        .reset_index()
        .to_dict(orient="records")
    )
    for row in top_products:
        row["avg_escalation_risk"] = round(float(row["avg_escalation_risk"]), 4)
        row["churn_intent_rate_pct"] = round(float(row["churn_intent_rate_pct"]), 2)

    top_companies = (
        df.groupby("company")
        .agg(
            count=("complaint_id", "count"),
            avg_escalation_risk=("escalation_risk", "mean"),
            churn_intent_rate_pct=("churn_intent", lambda s: float(s.mean() * 100)),
        )
        .sort_values("count", ascending=False)
        .head(10)
        .reset_index()
        .to_dict(orient="records")
    )
    for row in top_companies:
        row["avg_escalation_risk"] = round(float(row["avg_escalation_risk"]), 4)
        row["churn_intent_rate_pct"] = round(float(row["churn_intent_rate_pct"]), 2)

    return OverviewStats(
        dataset_name=dataset_name,
        total_complaints=int(len(df)),
        date_min=str(df["date_received"].min()),
        date_max=str(df["date_received"].max()),
        unique_products=int(df["product"].nunique()),
        unique_companies=int(df["company"].nunique()),
        avg_sentiment=round(float(df["sentiment_score"].mean()), 4),
        avg_escalation_risk=round(float(df["escalation_risk"].mean()), 4),
        churn_intent_rate_pct=round(float(df["churn_intent"].mean() * 100.0), 2),
        unfavorable_outcome_rate_pct=round(float(df["unfavorable_outcome"].mean() * 100.0), 2),
        n_topics=int(n_topics),
        silhouette_score=float(silhouette),
        active_spikes=int(n_spikes),
        top_products=top_products,
        top_companies=top_companies,
    )


def run_nlp_pipeline(
    df: pd.DataFrame,
    dataset_name: str = "CFPB Consumer Complaints",
    n_clusters: int | None = None,
    train_model: bool = True,
) -> PipelineBundle:
    """Execute full sentiment, risk, topic discovery, and trend-spike pipeline."""
    enriched, benchmark = enrich_sentiment_and_risk(df, train_model=train_model)
    enriched, topics, sil = discover_topics(enriched, n_clusters=n_clusters)
    trends = compute_monthly_trends(enriched)
    spikes = detect_topic_spikes(enriched)
    overview = build_overview(
        enriched,
        dataset_name=dataset_name,
        n_topics=len(topics),
        silhouette=sil,
        n_spikes=len(spikes),
    )
    return PipelineBundle(
        df=enriched,
        overview=overview,
        topics=topics,
        trends=trends,
        spikes=spikes,
        model_benchmark=benchmark,
    )


def save_pipeline_bundle(bundle: PipelineBundle, out_dir: Path) -> None:
    """Persist processed parquet and JSON summaries for instant API/UI startup."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Convert aspect_tags list to JSON string or parquet list (pyarrow handles list[str] cleanly)
    bundle.df.to_parquet(out_dir / "complaints_enriched.parquet", index=False, compression="zstd")
    (out_dir / "overview.json").write_text(bundle.overview.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "topics.json").write_text(
        json.dumps([t.model_dump() for t in bundle.topics], indent=2), encoding="utf-8"
    )
    (out_dir / "trends.json").write_text(
        json.dumps([t.model_dump() for t in bundle.trends], indent=2), encoding="utf-8"
    )
    (out_dir / "spikes.json").write_text(
        json.dumps([s.model_dump() for s in bundle.spikes], indent=2), encoding="utf-8"
    )
    if bundle.model_benchmark is not None:
        (out_dir / "model_benchmark.json").write_text(
            bundle.model_benchmark.model_dump_json(indent=2), encoding="utf-8"
        )
