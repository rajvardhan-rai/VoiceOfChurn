"""FastAPI endpoint integration tests."""

from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from voiceofchurn.api.main import app
from voiceofchurn.nlp.pipeline import run_nlp_pipeline
from voiceofchurn.rag.store import HybridComplaintStore
from voiceofchurn.service import default_service


def _seed_service() -> None:
    rows = []
    texts = [
        ("Credit Card", "Fraud or scam", "AcmeCard", "Unauthorized credit card charge and fraud dispute denied; closing my account."),
        ("Checking / Savings", "Managing an account", "DemoBank", "Checking account frozen with overdraft fees and delayed deposit."),
        ("Credit Reporting", "Incorrect information on your report", "EquiDemo", "Wrong account on Equifax credit report after 30 days dispute."),
    ]
    for i in range(36):
        p, iss, c, t = texts[i % len(texts)]
        rows.append(
            {
                "complaint_id": f"{9000 + i}",
                "date_received": f"2025-0{(i % 4) + 1}-10",
                "product": p,
                "sub_product": "Std",
                "issue": iss,
                "sub_issue": "Sub",
                "company": c,
                "state": "TX",
                "company_response": "Closed with explanation",
                "timely_response": True,
                "consumer_disputed": None,
                "narrative": f"{t} item {i}",
                "narrative_clean": f"{t} item {i}",
            }
        )
    bundle = run_nlp_pipeline(pd.DataFrame(rows), dataset_name="APITest", n_clusters=3, train_model=False)
    default_service.bundle = bundle
    default_service.store = HybridComplaintStore(bundle.df, embedding_backend="lsa")
    default_service.eval_report = None


def test_api_endpoints_end_to_end():
    _seed_service()
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["dataset_loaded"] is True

    ov = client.get("/overview")
    assert ov.status_code == 200
    assert ov.json()["total_complaints"] == 36

    tp = client.get("/topics")
    assert tp.status_code == 200
    assert len(tp.json()) == 3

    sr = client.post("/search", json={"query": "frozen checking account", "mode": "hybrid", "top_k": 4})
    assert sr.status_code == 200
    assert sr.json()["count"] == 4

    ask = client.post("/ask", json={"question": "Why are Credit Card customers upset about fraud?", "mode": "hybrid", "top_k": 4})
    assert ask.status_code == 200
    body = ask.json()
    assert body["grounding_audit"]["passed"] is True
    assert len(body["evidence"]) == 4

    ev = client.get("/eval")
    assert ev.status_code == 200
    assert len(ev.json()["modes"]) == 3


def test_api_upload_csv():
    _seed_service()
    client = TestClient(app)
    csv_payload = (
        "id,date,product,company,text\n"
        + "\n".join(
            f"U{i},2025-02-0{i % 8 + 1},App,DemoApp,Account locked and terrible customer service cancel my account #{i}."
            for i in range(1, 20)
        )
    ).encode("utf-8")
    resp = client.post("/upload", files={"file": ("reviews.csv", csv_payload, "text/csv")})
    assert resp.status_code == 200
    assert resp.json()["total_complaints"] == 19
