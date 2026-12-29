"""Reproducible retrieval ablation & RAG grounding evaluation suite."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from voiceofchurn.rag.copilot import answer_question
from voiceofchurn.rag.store import HybridComplaintStore
from voiceofchurn.schemas import (
    PairedSignificanceTest,
    RagEvalReport,
    RagFilters,
    RetrievalMode,
    RetrievalModeEval,
)


@dataclass(frozen=True)
class EvalQuery:
    """Metadata-grounded retrieval evaluation query with objective relevance predicate."""

    query_id: str
    category: str
    question: str
    product_filter: str | None
    target_issue_keywords: tuple[str, ...]
    target_text_keywords: tuple[str, ...] = ()
    target_product: str | None = None


def build_cfpb_eval_queries(df: pd.DataFrame) -> list[EvalQuery]:
    """Construct a balanced gold query set covering exact, semantic, and churn scenarios.

    Relevance is judged objectively from real CFPB `product`, `issue`, `sub_issue`,
    and narrative keyword presence — independent of any retrieval model's ranking.
    """
    candidates = [
        EvalQuery("Q01", "exact_product", "unauthorized charges and fraud disputes on credit cards", "Credit Card", ("fraud", "scam", "unauthorized", "purchase"), ("fraud", "unauthorized")),
        EvalQuery("Q02", "paraphrase", "cardholder billed for fees they never agreed to", "Credit Card", ("fees", "interest", "problem with a purchase"), ("fee", "charge")),
        EvalQuery("Q03", "exact_product", "credit card account suddenly closed or restricted without warning", "Credit Card", ("closing", "other features", "account"), ("closed", "locked", "cancel")),
        EvalQuery("Q04", "paraphrase", "bank froze checking account and blocked access to my paycheck", "Checking / Savings", ("managing an account", "closing an account"), ("froze", "frozen", "locked", "hold")),
        EvalQuery("Q05", "exact_product", "overdraft fees charged repeatedly on checking account", "Checking / Savings", ("managing an account", "funds"), ("overdraft", "fee")),
        EvalQuery("Q06", "paraphrase", "missing direct deposit or delayed mobile check availability", "Checking / Savings", ("managing an account", "deposits", "withdrawals"), ("deposit", "pending", "hold")),
        EvalQuery("Q07", "exact_product", "zelle scam or unauthorized peer to peer money transfer", "Money Transfer / Payments", ("fraud", "scam", "unauthorized"), ("zelle", "scam", "unauthorized")),
        EvalQuery("Q08", "paraphrase", "sent funds digitally and recipient never received the payment", "Money Transfer / Payments", ("transaction", "money was not available", "other service"), ("transfer", "sent", "received")),
        EvalQuery("Q09", "exact_product", "account locked on paypal venmo or cash app with funds held", "Money Transfer / Payments", ("account", "managing", "money was not available", "other service"), ("locked", "hold", "restricted", "frozen")),
        EvalQuery("Q10", "exact_product", "debt collector calling repeatedly and harassing me at work", "Debt Collection", ("communication tactics", "attempts to collect"), ("harass", "call", "calling", "phone")),
        EvalQuery("Q11", "paraphrase", "being pursued for an old debt that is not mine or already paid", "Debt Collection", ("not owed", "written notification"), ("not my debt", "owe", "paid", "validation")),
        EvalQuery("Q12", "exact_product", "threatened with lawsuit or garnishment by collection agency", "Debt Collection", ("threatened", "legal", "false statements"), ("lawsuit", "sue", "garnish", "court")),
        EvalQuery("Q13", "exact_product", "mortgage escrow shortage payment jumped unexpectedly", "Mortgage", ("trouble during payment", "applying", "closing"), ("escrow", "tax", "insurance")),
        EvalQuery("Q14", "paraphrase", "struggling to get loan modification or avoid foreclosure", "Mortgage", ("trouble during payment", "modification", "foreclosure"), ("foreclosure", "modification", "forbearance")),
        EvalQuery("Q15", "exact_product", "incorrect information and errors on credit report", "Credit Reporting", ("incorrect information",), ("inaccurate", "error", "wrong")),
        EvalQuery("Q16", "paraphrase", "credit bureau failed to investigate my dispute after 30 days", "Credit Reporting", ("investigation",), ("investigat", "dispute", "30 days")),
        EvalQuery("Q17", "exact_product", "unauthorized hard inquiry or identity theft on credit file", "Credit Reporting", ("incorrect information", "improper use"), ("inquiry", "identity theft", "never authorized")),
        EvalQuery("Q18", "cross_product", "switching banks or closing account due to terrible customer service", None, (), ("switch", "closing my account", "close my account", "cancel")),
        EvalQuery("Q19", "cross_product", "filing complaint with attorney general or regulator over unresolved dispute", None, (), ("attorney general", "ftc", "lawsuit", "regulator", "bbb")),
        EvalQuery("Q20", "cross_product", "provisional credit denied during fraud claim investigation", None, ("fraud", "purchase", "dispute", "transaction"), ("provisional", "claim denied", "denies", "denied")),
        EvalQuery("Q21", "paraphrase", "stolen identity used to open fraudulent accounts in my name", None, ("incorrect information", "identity theft", "fraud"), ("identity theft", "opened", "without my")),
        EvalQuery("Q22", "exact_product", "credit card rewards points or cash back promised but not honored", "Credit Card", ("advertising", "rewards", "other features", "purchase"), ("reward", "points", "cash back", "bonus")),
        EvalQuery("Q23", "paraphrase", "wire transfer delayed or funds lost between financial institutions", "Money Transfer / Payments", ("transaction", "money was not available", "service"), ("wire", "delay", "missing")),
        EvalQuery("Q24", "exact_product", "mortgage servicer misapplied monthly payment or charged late fees", "Mortgage", ("trouble during payment", "applying"), ("payment", "late fee", "misapplied", "applied")),
    ]

    valid_queries: list[EvalQuery] = []
    for q in candidates:
        rel = _compute_relevant_ids(df, q)
        if len(rel) >= 3:
            valid_queries.append(q)
    return valid_queries


def _compute_relevant_ids(df: pd.DataFrame, q: EvalQuery) -> set[str]:
    mask = pd.Series(True, index=df.index)
    if q.product_filter:
        mask &= df["product"] == q.product_filter
    elif q.target_product:
        mask &= df["product"] == q.target_product

    issue_combo = (df["issue"].fillna("") + " " + df["sub_issue"].fillna("")).str.lower()
    text_low = df["narrative_clean"].fillna("").str.lower()

    if q.target_issue_keywords:
        issue_hit = pd.Series(False, index=df.index)
        for kw in q.target_issue_keywords:
            issue_hit |= issue_combo.str.contains(kw, regex=False)
        mask &= issue_hit

    if q.target_text_keywords:
        text_hit = pd.Series(False, index=df.index)
        for kw in q.target_text_keywords:
            text_hit |= text_low.str.contains(kw, regex=False)
        mask &= text_hit

    return set(df.loc[mask, "complaint_id"].astype(str).tolist())


def _ndcg_at_k(ranked_ids: list[str], relevant: set[str], k: int) -> float:
    dcg = 0.0
    for i, cid in enumerate(ranked_ids[:k], start=1):
        if cid in relevant:
            dcg += 1.0 / math.log2(i + 1)
    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg


def _paired_bootstrap_test(
    cand: np.ndarray,
    base: np.ndarray,
    metric: str,
    cand_name: str,
    base_name: str,
    n_boot: int = 2000,
    seed: int = 42,
) -> PairedSignificanceTest:
    rng = np.random.default_rng(seed)
    diff = cand - base
    mean_d = float(diff.mean())
    n = len(diff)
    if n < 3:
        return PairedSignificanceTest(
            metric=metric,
            candidate_mode=cand_name,
            baseline_mode=base_name,
            mean_delta=round(mean_d, 4),
            ci_lower=round(mean_d, 4),
            ci_upper=round(mean_d, 4),
            p_value=1.0,
            is_significant=False,
        )
    boot_means = rng.choice(diff, size=(n_boot, n), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    # Two-sided paired bootstrap p-value centered at 0
    centered = diff - mean_d
    null_means = rng.choice(centered, size=(n_boot, n), replace=True).mean(axis=1)
    p_val = float((np.abs(null_means) >= abs(mean_d)).mean())
    return PairedSignificanceTest(
        metric=metric,
        candidate_mode=cand_name,
        baseline_mode=base_name,
        mean_delta=round(mean_d, 4),
        ci_lower=round(float(lo), 4),
        ci_upper=round(float(hi), 4),
        p_value=round(p_val, 4),
        is_significant=bool(p_val < 0.05),
    )


def run_rag_evaluation(
    store: HybridComplaintStore,
    dataset_name: str = "CFPB Consumer Complaints",
    max_queries: int | None = None,
) -> RagEvalReport:
    """Benchmark BM25 vs Dense vs Hybrid RRF+Rerank and audit RAG grounding."""
    queries = build_cfpb_eval_queries(store.df)
    if max_queries:
        queries = queries[:max_queries]

    modes: list[RetrievalMode] = ["bm25", "dense", "hybrid"]
    mode_results: list[RetrievalModeEval] = []
    metric_vectors: dict[tuple[str, str], np.ndarray] = {}
    per_query_rows: list[dict[str, object]] = []

    rel_map = {q.query_id: _compute_relevant_ids(store.df, q) for q in queries}

    for mode in modes:
        h3s, h5s, h10s, r5s, r10s, mrrs, n5s, n10s, lats = [], [], [], [], [], [], [], [], []
        for q in queries:
            rel = rel_map[q.query_id]
            flt = RagFilters(product=q.product_filter) if q.product_filter else None
            hits, ms = store.search(q.question, top_k=10, mode=mode, filters=flt)
            ids = [h.complaint_id for h in hits]
            lats.append(ms)

            h3 = 1.0 if any(c in rel for c in ids[:3]) else 0.0
            h5 = 1.0 if any(c in rel for c in ids[:5]) else 0.0
            h10 = 1.0 if any(c in rel for c in ids[:10]) else 0.0
            r5 = sum(1 for c in ids[:5] if c in rel) / min(len(rel), 5)
            r10 = sum(1 for c in ids[:10] if c in rel) / min(len(rel), 10)
            rr = 0.0
            for rank, cid in enumerate(ids[:10], start=1):
                if cid in rel:
                    rr = 1.0 / rank
                    break
            n5 = _ndcg_at_k(ids, rel, 5)
            n10 = _ndcg_at_k(ids, rel, 10)

            h3s.append(h3); h5s.append(h5); h10s.append(h10)
            r5s.append(r5); r10s.append(r10)
            mrrs.append(rr); n5s.append(n5); n10s.append(n10)

            if mode == "hybrid":
                per_query_rows.append(
                    {
                        "query_id": q.query_id,
                        "category": q.category,
                        "question": q.question,
                        "n_relevant": len(rel),
                        "hybrid_mrr": round(rr, 3),
                        "hybrid_ndcg_5": round(n5, 3),
                        "hybrid_recall_5": round(r5, 3),
                        "latency_ms": ms,
                    }
                )

        metric_vectors[(mode, "mrr")] = np.asarray(mrrs)
        metric_vectors[(mode, "ndcg_at_5")] = np.asarray(n5s)
        metric_vectors[(mode, "recall_at_5")] = np.asarray(r5s)

        mode_results.append(
            RetrievalModeEval(
                mode=mode,
                n_queries=len(queries),
                hit_at_3=round(float(np.mean(h3s)), 4),
                hit_at_5=round(float(np.mean(h5s)), 4),
                hit_at_10=round(float(np.mean(h10s)), 4),
                recall_at_5=round(float(np.mean(r5s)), 4),
                recall_at_10=round(float(np.mean(r10s)), 4),
                mrr=round(float(np.mean(mrrs)), 4),
                ndcg_at_5=round(float(np.mean(n5s)), 4),
                ndcg_at_10=round(float(np.mean(n10s)), 4),
                avg_latency_ms=round(float(np.mean(lats)), 2),
                p95_latency_ms=round(float(np.percentile(lats, 95)), 2),
            )
        )

    # Paired bootstrap significance: hybrid vs bm25 and hybrid vs dense
    sig_tests: list[PairedSignificanceTest] = []
    for baseline in ("bm25", "dense"):
        for metric in ("mrr", "ndcg_at_5", "recall_at_5"):
            sig_tests.append(
                _paired_bootstrap_test(
                    metric_vectors[("hybrid", metric)],
                    metric_vectors[(baseline, metric)],
                    metric=metric,
                    cand_name="hybrid",
                    base_name=baseline,
                )
            )

    # End-to-end grounding audit sample (first 8 queries, deterministic mode for reproducible CI)
    audit_passes, cite_precs, num_rates, faiths = [], [], [], []
    for q in queries[: min(8, len(queries))]:
        flt = RagFilters(product=q.product_filter) if q.product_filter else None
        ans = answer_question(store, q.question, top_k=6, mode="hybrid", filters=flt, auto_route_filters=False)
        a = ans.grounding_audit
        audit_passes.append(1.0 if a.passed else 0.0)
        cite_precs.append(a.citation_precision)
        num_rates.append(
            a.verified_numeric_claims / a.total_numeric_claims if a.total_numeric_claims > 0 else 1.0
        )
        faiths.append(a.faithfulness_proxy)

    return RagEvalReport(
        dataset_name=dataset_name,
        embedding_backend=store.backend_name,
        n_corpus_docs=int(len(store.df)),
        n_eval_queries=int(len(queries)),
        modes=mode_results,
        significance_tests=sig_tests,
        citation_audit_pass_rate=round(float(np.mean(audit_passes)), 4) if audit_passes else 1.0,
        avg_citation_precision=round(float(np.mean(cite_precs)), 4) if cite_precs else 1.0,
        avg_numeric_grounding_rate=round(float(np.mean(num_rates)), 4) if num_rates else 1.0,
        avg_faithfulness_proxy=round(float(np.mean(faiths)), 4) if faiths else 1.0,
        per_query_results=per_query_rows,
    )
