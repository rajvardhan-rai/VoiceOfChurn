"""Pydantic schemas shared across pipeline, RAG, eval, API, and UI."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


RetrievalMode = Literal["hybrid", "bm25", "dense"]


class ComplaintRecord(BaseModel):
    """Normalized customer complaint / review record."""

    complaint_id: str
    date_received: str
    product: str
    sub_product: str = "Unknown"
    issue: str = "Unknown"
    sub_issue: str = "Unknown"
    company: str = "Unknown"
    state: str = "NA"
    company_response: str = "Unknown"
    timely_response: bool = True
    consumer_disputed: bool | None = None
    narrative: str
    narrative_clean: str
    sentiment_score: float = 0.0
    sentiment_label: Literal["negative", "neutral", "positive"] = "negative"
    churn_intent: bool = False
    escalation_risk: float = 0.0
    topic_id: int = -1
    topic_label: str = "Unassigned"
    aspect_tags: list[str] = Field(default_factory=list)


class TopicSummary(BaseModel):
    """Aggregated summary for a discovered issue cluster."""

    topic_id: int
    topic_label: str
    top_terms: list[str]
    count: int
    share_pct: float
    avg_sentiment: float
    avg_escalation_risk: float
    churn_intent_rate_pct: float
    unfavorable_outcome_rate_pct: float
    recent_delta_pct: float
    top_product: str
    representative_ids: list[str]


class TrendPoint(BaseModel):
    """Monthly aggregated volume and risk point."""

    period: str
    count: int
    avg_sentiment: float
    avg_escalation_risk: float
    churn_intent_rate_pct: float
    unfavorable_rate_pct: float


class SpikeAlert(BaseModel):
    """Detected surge in a product + topic slice."""

    period: str
    product: str
    topic_label: str
    current_count: int
    baseline_mean: float
    baseline_std: float
    z_score: float
    pct_change: float
    severity: Literal["HIGH", "MEDIUM"]


class ModelBenchmarkMetrics(BaseModel):
    """Calibration and classification metrics for escalation-risk model."""

    model_name: str
    target_definition: str
    n_train: int
    n_test: int
    positive_rate: float
    roc_auc: float
    pr_auc: float
    brier_score: float
    calibration_slope_hint: str
    top_positive_features: list[tuple[str, float]]
    top_negative_features: list[tuple[str, float]]
    calibration_curve: list[dict[str, float]]


class OverviewStats(BaseModel):
    """Dataset-level overview KPIs."""

    dataset_name: str
    total_complaints: int
    date_min: str
    date_max: str
    unique_products: int
    unique_companies: int
    avg_sentiment: float
    avg_escalation_risk: float
    churn_intent_rate_pct: float
    unfavorable_outcome_rate_pct: float
    n_topics: int
    silhouette_score: float
    active_spikes: int
    top_products: list[dict[str, object]]
    top_companies: list[dict[str, object]]


class RetrievalHit(BaseModel):
    """A single retrieved evidence complaint."""

    rank: int
    complaint_id: str
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    product: str
    issue: str
    company: str
    state: str
    date_received: str
    topic_label: str
    sentiment_score: float
    escalation_risk: float
    churn_intent: bool
    company_response: str
    snippet: str
    full_narrative: str


class RagFilters(BaseModel):
    """Structured SQL metadata filters applied before retrieval."""

    product: str | None = None
    company: str | None = None
    state: str | None = None
    topic_label: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    min_escalation_risk: float = 0.0
    churn_intent_only: bool = False


class SqlAggregateStats(BaseModel):
    """Exact DuckDB SQL stats computed on the filtered corpus."""

    matched_complaints: int
    corpus_share_pct: float
    avg_sentiment: float
    avg_escalation_risk: float
    churn_intent_count: int
    churn_intent_rate_pct: float
    unfavorable_outcome_rate_pct: float
    top_topics: list[dict[str, object]]
    top_companies: list[dict[str, object]]
    top_products: list[dict[str, object]]


class GroundingAudit(BaseModel):
    """Automated citation and numeric-consistency audit."""

    passed: bool
    total_citations: int
    valid_citations: int
    hallucinated_citations: list[str]
    total_numeric_claims: int
    verified_numeric_claims: int
    unverified_claims: list[str]
    citation_precision: float
    faithfulness_proxy: float
    repair_attempted: bool = False


class RagAnswer(BaseModel):
    """Evidence-grounded RAG copilot response."""

    question: str
    retrieval_mode: RetrievalMode
    embedding_backend: str
    llm_provider: str
    filters_applied: RagFilters
    sql_stats: SqlAggregateStats
    headline: str
    executive_summary: str
    key_drivers: list[str]
    recommended_actions: list[str]
    limitations: str
    cited_complaint_ids: list[str]
    evidence: list[RetrievalHit]
    grounding_audit: GroundingAudit
    latency_ms: float


class RetrievalModeEval(BaseModel):
    """Benchmark metrics for one retrieval mode across the gold query set."""

    mode: RetrievalMode
    n_queries: int
    hit_at_3: float
    hit_at_5: float
    hit_at_10: float
    recall_at_5: float
    recall_at_10: float
    mrr: float
    ndcg_at_5: float
    ndcg_at_10: float
    avg_latency_ms: float
    p95_latency_ms: float


class PairedSignificanceTest(BaseModel):
    """Paired bootstrap / sign-flip comparison between two retrieval modes."""

    metric: str
    candidate_mode: str
    baseline_mode: str
    mean_delta: float
    ci_lower: float
    ci_upper: float
    p_value: float
    is_significant: bool


class RagEvalReport(BaseModel):
    """Full reproducible RAG and retrieval ablation evaluation report."""

    dataset_name: str
    embedding_backend: str
    n_corpus_docs: int
    n_eval_queries: int
    modes: list[RetrievalModeEval]
    significance_tests: list[PairedSignificanceTest]
    citation_audit_pass_rate: float
    avg_citation_precision: float
    avg_numeric_grounding_rate: float
    avg_faithfulness_proxy: float
    per_query_results: list[dict[str, object]]
