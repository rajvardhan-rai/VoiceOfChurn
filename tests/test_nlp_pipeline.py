"""Unit tests for data normalization, sentiment, churn intent, topics, and spike detection."""

from __future__ import annotations

import pandas as pd
import pytest

from voiceofchurn.data.normalize import clean_narrative, normalize_product_name, normalize_uploaded_csv
from voiceofchurn.nlp.pipeline import run_nlp_pipeline
from voiceofchurn.nlp.sentiment import compute_sentiment_score, detect_churn_intent, extract_aspect_tags


def _make_sample_df(n: int = 80) -> pd.DataFrame:
    templates = [
        ("Credit Card", "Fraud or scam", "Acme Bank", "Unauthorized fraud charges appeared on my credit card and I will cancel my account immediately."),
        ("Checking / Savings", "Managing an account", "Metro Bank", "My checking account was frozen with no notice and overdraft fees were charged repeatedly."),
        ("Credit Reporting", "Incorrect information on your report", "EquiMock", "Equifax credit report contains an inaccurate debt account after my dispute was ignored."),
        ("Money Transfer / Payments", "Fraud or scam", "QuickPay", "Someone scammed me via Zelle transfer and customer service refused my refund claim."),
        ("Debt Collection", "Communication tactics", "CollectCo", "Debt collector is calling repeatedly and harassing me; I contacted the attorney general."),
        ("Mortgage", "Trouble during payment process", "HomeServ", "Mortgage escrow shortage caused my monthly payment to jump unfairly with poor support."),
    ]
    rows = []
    for i in range(n):
        prod, issue, comp, text = templates[i % len(templates)]
        month = ((i // 6) % 6) + 1
        # Inject a spike in the latest month for Checking / Savings
        if i >= n - 12:
            month = 6
            prod, issue, comp, text = templates[1]
        rows.append(
            {
                "complaint_id": f"{100000 + i}",
                "date_received": f"2025-0{month}-{(i % 25) + 1:02d}",
                "product": prod,
                "sub_product": "Standard",
                "issue": issue,
                "sub_issue": "General",
                "company": comp,
                "state": "CA" if i % 2 == 0 else "NY",
                "company_response": "Closed with monetary relief" if i % 4 == 0 else "Closed with explanation",
                "timely_response": i % 7 != 0,
                "consumer_disputed": None,
                "narrative": text + f" Ticket note {i}.",
                "narrative_clean": text + f" Ticket note {i}.",
            }
        )
    return pd.DataFrame(rows)


def test_clean_narrative_strips_redactions():
    raw = "On XX/XX/2025 my account XXXX was charged  XXXX   twice."
    cleaned = clean_narrative(raw)
    assert "XXXX" not in cleaned
    assert "[date]" in cleaned
    assert "[redacted]" in cleaned


def test_normalize_product_name():
    assert normalize_product_name("Checking or savings account") == "Checking / Savings"
    assert normalize_product_name("Credit reporting or other personal consumer reports") == "Credit Reporting"


def test_sentiment_and_churn_signals():
    neg = compute_sentiment_score("Fraud scam unauthorized charges, frozen account, terrible nightmare!")
    pos = compute_sentiment_score("Prompt, helpful, resolved and refunded. Great professional service.")
    assert neg < -0.3
    assert pos > 0.2
    assert detect_churn_intent("I am closing my account and filing with the attorney general.") is True
    assert detect_churn_intent("I asked about my monthly statement date.") is False
    tags = extract_aspect_tags("Unauthorized fraud via Zelle left my checking account locked.")
    assert "Fraud & Unauthorized" in tags
    assert "Account Access & Lock" in tags
    assert "Payments & Transfers" in tags


def test_normalize_uploaded_csv_semicolon_and_bom():
    csv_bytes = "\ufeffid;date;app;review;rating\n1;2025-03-01;WalletPro;App locked my money and I want to cancel my account.;1\n2;2025-03-02;WalletPro;Great transfer speed and helpful support staff overall.;5\n".encode("utf-8")
    df = normalize_uploaded_csv(csv_bytes)
    assert len(df) == 2
    assert df["complaint_id"].tolist() == ["1", "2"]
    assert df["company_response"].iloc[0] == "Closed"


def test_normalize_uploaded_csv_empty_raises():
    with pytest.raises(ValueError):
        normalize_uploaded_csv(b"id,text\n")


def test_full_nlp_pipeline_produces_topics_and_spikes():
    df = _make_sample_df(90)
    bundle = run_nlp_pipeline(df, dataset_name="UnitTest", n_clusters=5, train_model=False)
    assert bundle.overview.total_complaints == 90
    assert len(bundle.topics) == 5
    assert len(bundle.trends) == 6
    assert any(s.product == "Checking / Savings" for s in bundle.spikes)
