"""Unit tests for Hybrid SQL+BM25+Dense RAG, grounding verifier, and eval harness."""

from __future__ import annotations

import pandas as pd

from voiceofchurn.nlp.pipeline import run_nlp_pipeline
from voiceofchurn.rag.copilot import answer_question, infer_filters_from_question
from voiceofchurn.rag.eval import run_rag_evaluation
from voiceofchurn.rag.store import HybridComplaintStore
from voiceofchurn.rag.verifier import verify_rag_answer
from voiceofchurn.schemas import RagFilters


def _build_store() -> HybridComplaintStore:
    rows = []
    specs = [
        ("Credit Card", "Fraud or scam", "ChaseMock", "Unauthorized fraud charges appeared on my credit card statement. Dispute denied and I will cancel my card."),
        ("Checking / Savings", "Managing an account", "BankMock", "Bank froze my checking account and blocked my direct deposit with repeated overdraft fees."),
        ("Credit Reporting", "Incorrect information on your report", "BureauMock", "Inaccurate collection entry remains on my Equifax credit report after 30 days investigation dispute."),
        ("Money Transfer / Payments", "Fraud or scam", "PayMock", "Zelle scam transferred money without authorization and customer service refused refund."),
        ("Debt Collection", "Communication tactics", "DebtMock", "Debt collector harassing me with daily calls at work over a debt that is not mine; contacting attorney general."),
        ("Mortgage", "Trouble during payment process", "MortMock", "Mortgage escrow shortage spiked monthly payment unexpectedly and servicer misapplied payment."),
    ]
    for i in range(60):
        prod, issue, comp, text = specs[i % len(specs)]
        rows.append(
            {
                "complaint_id": f"{5000 + i}",
                "date_received": f"2025-0{(i % 5) + 1}-{(i % 20) + 1:02d}",
                "product": prod,
                "sub_product": "Standard",
                "issue": issue,
                "sub_issue": "Sub",
                "company": comp,
                "state": "CA",
                "company_response": "Closed with explanation",
                "timely_response": True,
                "consumer_disputed": None,
                "narrative": text + f" ref {i}",
                "narrative_clean": text + f" ref {i}",
            }
        )
    bundle = run_nlp_pipeline(pd.DataFrame(rows), dataset_name="RAGTest", n_clusters=4, train_model=False)
    return HybridComplaintStore(bundle.df, embedding_backend="lsa")


def test_filter_inference_routes_product_and_company():
    f = infer_filters_from_question(
        "Why are Credit Card customers at ChaseMock churning?",
        known_companies=["ChaseMock", "BankMock"],
    )
    assert f.product == "Credit Card"
    assert f.company == "ChaseMock"
    assert f.churn_intent_only is True


def test_search_modes_respect_sql_filters():
    store = _build_store()
    flt = RagFilters(product="Checking / Savings")
    for mode in ("bm25", "dense", "hybrid"):
        hits, ms = store.search("frozen checking account overdraft fees", top_k=5, mode=mode, filters=flt)
        assert len(hits) == 5
        assert ms >= 0
        assert all(h.product == "Checking / Savings" for h in hits)


def test_verifier_catches_hallucinated_citation_and_unverified_number():
    store = _build_store()
    stats, idx = store.compute_sql_stats(RagFilters(product="Credit Card"))
    hits, _ = store.search("credit card fraud", top_k=4, mode="hybrid", candidate_indices=idx)

    bad_audit = verify_rag_answer(
        headline="Fraud surge of 99.7% [CFPB-9999999]",
        executive_summary="Matched 8421 complaints with fake citation [CFPB-9999999].",
        key_drivers=["Driver referencing 99.7% loss."],
        recommended_actions=["Investigate."],
        cited_ids=["9999999"],
        sql_stats=stats,
        evidence=hits,
    )
    assert bad_audit.passed is False
    assert "9999999" in bad_audit.hallucinated_citations
    assert len(bad_audit.unverified_claims) >= 1


def test_answer_question_deterministic_passes_grounding_audit():
    store = _build_store()
    ans = answer_question(
        store,
        "What drives unauthorized fraud on Credit Card complaints?",
        top_k=5,
        mode="hybrid",
    )
    assert ans.grounding_audit.passed is True
    assert ans.grounding_audit.citation_precision == 1.0
    assert ans.sql_stats.matched_complaints > 0
    assert len(ans.evidence) == 5


def test_rag_evaluation_runs_all_modes():
    store = _build_store()
    report = run_rag_evaluation(store, dataset_name="RAGTest", max_queries=6)
    assert len(report.modes) == 3
    assert {m.mode for m in report.modes} == {"bm25", "dense", "hybrid"}
    assert report.citation_audit_pass_rate == 1.0
    assert len(report.significance_tests) == 6
