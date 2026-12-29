"""Temporal trend aggregation and emerging-issue spike detection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from voiceofchurn.schemas import SpikeAlert, TrendPoint


def compute_monthly_trends(df: pd.DataFrame) -> list[TrendPoint]:
    """Aggregate volume, sentiment, escalation risk, and churn intent by month."""
    work = df.copy()
    dt = pd.to_datetime(work["date_received"], errors="coerce")
    work = work[dt.notna()].copy()
    work["period"] = dt[dt.notna()].dt.to_period("M").astype(str)

    if work.empty:
        return []

    grouped = (
        work.groupby("period", as_index=False)
        .agg(
            count=("complaint_id", "count"),
            avg_sentiment=("sentiment_score", "mean"),
            avg_escalation_risk=("escalation_risk", "mean"),
            churn_rate=("churn_intent", "mean"),
            unfav_rate=("unfavorable_outcome", "mean"),
        )
        .sort_values("period")
    )

    return [
        TrendPoint(
            period=str(row["period"]),
            count=int(row["count"]),
            avg_sentiment=round(float(row["avg_sentiment"]), 4),
            avg_escalation_risk=round(float(row["avg_escalation_risk"]), 4),
            churn_intent_rate_pct=round(float(row["churn_rate"] * 100.0), 2),
            unfavorable_rate_pct=round(float(row["unfav_rate"] * 100.0), 2),
        )
        for _, row in grouped.iterrows()
    ]


def detect_topic_spikes(
    df: pd.DataFrame,
    z_threshold: float = 1.8,
    min_current_count: int = 8,
    top_n: int = 12,
) -> list[SpikeAlert]:
    """Detect emerging surges in `(product, topic_label)` monthly complaint counts.

    Compares the latest active month (and prior month if latest is sparse) against
    the historical mean/std of all preceding months using a regularized z-score.
    """
    work = df.copy()
    dt = pd.to_datetime(work["date_received"], errors="coerce")
    work = work[dt.notna()].copy()
    work["period"] = dt[dt.notna()].dt.to_period("M").astype(str)

    periods = sorted(work["period"].unique())
    if len(periods) < 4:
        return []

    # Pivot counts per (product, topic_label) x period
    counts = (
        work.groupby(["product", "topic_label", "period"])
        .size()
        .unstack(fill_value=0)
    )
    for p in periods:
        if p not in counts.columns:
            counts[p] = 0
    counts = counts[periods]

    # Inspect the last 2 full-ish months for alerts (avoid missing sparse trailing week)
    eval_periods = periods[-2:]
    alerts: list[SpikeAlert] = []

    for period in eval_periods:
        idx = periods.index(period)
        if idx < 3:
            continue
        hist_cols = periods[:idx]
        for (product, topic_label), row in counts.iterrows():
            cur = int(row[period])
            if cur < min_current_count:
                continue
            hist = row[hist_cols].to_numpy(dtype=np.float64)
            mean = float(hist.mean())
            std = float(hist.std(ddof=1)) if len(hist) > 1 else 0.0
            eff_std = max(std, np.sqrt(max(mean, 1.0)), 1.0)
            z = (cur - mean) / eff_std
            if z < z_threshold:
                continue
            pct_change = ((cur - mean) / max(mean, 1.0)) * 100.0
            severity = "HIGH" if z >= 2.8 else "MEDIUM"
            alerts.append(
                SpikeAlert(
                    period=str(period),
                    product=str(product),
                    topic_label=str(topic_label),
                    current_count=cur,
                    baseline_mean=round(mean, 2),
                    baseline_std=round(std, 2),
                    z_score=round(float(z), 2),
                    pct_change=round(float(pct_change), 1),
                    severity=severity,
                )
            )

    alerts.sort(key=lambda a: (a.severity == "HIGH", a.z_score), reverse=True)
    return alerts[:top_n]
