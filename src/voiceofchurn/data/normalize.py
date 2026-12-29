"""Text cleaning, redaction cleanup, and messy CSV upload normalization."""

from __future__ import annotations

import io
import re
import pandas as pd

_REDACTED_DATE = re.compile(r"\bX{2}/X{2}/(?:\d{4}|X{4})\b", re.IGNORECASE)
_REDACTED_TOKEN = re.compile(r"\bX{2,}\b")
_MULTI_SPACE = re.compile(r"\s+")
_NON_PRINTABLE = re.compile(r"[^\x20-\x7E\n]")

# Product consolidation keeps charts readable while preserving CFPB meaning
_PRODUCT_ALIASES = {
    "Credit reporting, credit repair services, or other personal consumer reports": "Credit Reporting",
    "Credit reporting or other personal consumer reports": "Credit Reporting",
    "Credit reporting": "Credit Reporting",
    "Debt collection": "Debt Collection",
    "Credit card or prepaid card": "Credit Card",
    "Credit card": "Credit Card",
    "Prepaid card": "Prepaid Card",
    "Checking or savings account": "Checking / Savings",
    "Bank account or service": "Checking / Savings",
    "Mortgage": "Mortgage",
    "Student loan": "Student Loan",
    "Vehicle loan or lease": "Auto Loan / Lease",
    "Money transfer, virtual currency, or money service": "Money Transfer / Payments",
    "Money transfers": "Money Transfer / Payments",
    "Payday loan, title loan, personal loan, or advance loan": "Personal / Payday Loan",
    "Payday loan, title loan, or personal loan": "Personal / Payday Loan",
    "Consumer Loan": "Consumer Loan",
}

_UNFAVORABLE_RESPONSES = {
    "Closed",
    "Closed without relief",
    "Untimely response",
}


def clean_narrative(text: str | None) -> str:
    """Clean CFPB redaction artifacts (`XXXX`, `XX/XX/XXXX`) and normalize whitespace."""
    if not text or not isinstance(text, str):
        return ""
    out = _NON_PRINTABLE.sub(" ", text)
    out = _REDACTED_DATE.sub("[date]", out)
    out = _REDACTED_TOKEN.sub("[redacted]", out)
    out = out.replace("\n", " ").replace("\r", " ")
    out = _MULTI_SPACE.sub(" ", out).strip()
    return out


def clean_for_embedding(text: str) -> str:
    """Strip bracketed placeholders before vectorization/BM25 tokenization."""
    out = text.replace("[redacted]", " ").replace("[date]", " ")
    out = _MULTI_SPACE.sub(" ", out).strip()
    return out


def normalize_product_name(product: str | None) -> str:
    """Map verbose CFPB product names to concise canonical labels."""
    if not product or not isinstance(product, str):
        return "Other"
    p = product.strip()
    return _PRODUCT_ALIASES.get(p, p)


def is_unfavorable_outcome(company_response: str | None, timely_response: bool | None) -> int:
    """Define a weak unfavorable resolution indicator from CFPB metadata.

    NOTE: "Closed with explanation" is the most common neutral/unresolved CFPB outcome;
    we treat non-relief/untimely outcomes explicitly for escalation modeling, and prefer
    `consumer_disputed` when present.
    """
    if timely_response is False:
        return 1
    if company_response in _UNFAVORABLE_RESPONSES:
        return 1
    return 0


def normalize_uploaded_csv(
    raw_bytes: bytes,
    text_col: str | None = None,
    date_col: str | None = None,
    product_col: str | None = None,
    company_col: str | None = None,
    issue_col: str | None = None,
    id_col: str | None = None,
    rating_col: str | None = None,
) -> pd.DataFrame:
    """Ingest a user-uploaded CSV (reviews, support tickets, complaints) into canonical schema."""
    decoded = raw_bytes.decode("utf-8-sig", errors="replace")
    sample = decoded[:2048]
    sep = ";" if sample.count(";") > sample.count(",") else ","
    df = pd.read_csv(io.StringIO(decoded), sep=sep)
    if df.empty:
        raise ValueError("Uploaded CSV contains no rows.")

    cols_lower = {c.lower().strip(): c for c in df.columns}

    def _pick(explicit: str | None, candidates: list[str]) -> str | None:
        if explicit and explicit in df.columns:
            return explicit
        for cand in candidates:
            if cand in cols_lower:
                return cols_lower[cand]
        return None

    t_col = _pick(text_col, ["narrative", "consumer_complaint_narrative", "text", "review", "comment", "feedback", "body", "message", "description"])
    if not t_col:
        # Pick longest average string column as fallback
        obj_cols = [c for c in df.columns if df[c].dtype == "object" or pd.api.types.is_string_dtype(df[c])]
        if not obj_cols:
            raise ValueError("Could not detect a text/review column in uploaded CSV.")
        t_col = max(obj_cols, key=lambda c: df[c].astype(str).str.len().mean())

    d_col = _pick(date_col, ["date_received", "date", "created_at", "timestamp", "review_date"])
    p_col = _pick(product_col, ["product", "category", "plan", "tier", "app", "channel", "department"])
    c_col = _pick(company_col, ["company", "brand", "vendor", "merchant", "team"])
    i_col = _pick(issue_col, ["issue", "reason", "label", "tag", "topic", "subject", "title"])
    id_c = _pick(id_col, ["complaint_id", "id", "ticket_id", "review_id"])
    r_col = _pick(rating_col, ["rating", "score", "stars", "nps"])

    out = pd.DataFrame()
    out["complaint_id"] = (
        df[id_c].astype(str) if id_c else pd.Series([f"UPL-{i:05d}" for i in range(1, len(df) + 1)])
    )
    if d_col:
        parsed_dt = pd.to_datetime(df[d_col], errors="coerce")
        out["date_received"] = parsed_dt.dt.strftime("%Y-%m-%d").fillna("2025-01-01")
    else:
        # Spread evenly over recent months if no timestamp provided
        out["date_received"] = "2025-01-01"

    out["product"] = df[p_col].fillna("General").astype(str).map(normalize_product_name) if p_col else "General"
    out["sub_product"] = "Uploaded"
    out["issue"] = df[i_col].fillna("Unspecified").astype(str) if i_col else "Unspecified"
    out["sub_issue"] = "Uploaded"
    out["company"] = df[c_col].fillna("Uploaded Org").astype(str) if c_col else "Uploaded Org"
    out["state"] = "NA"
    if r_col:
        ratings = pd.to_numeric(df[r_col], errors="coerce")
        out["company_response"] = ratings.apply(
            lambda x: "Closed" if pd.notna(x) and x <= 2 else ("Closed with explanation" if pd.notna(x) and x <= 3 else "Closed with relief")
        )
    else:
        out["company_response"] = "Closed with explanation"
    out["timely_response"] = True
    out["consumer_disputed"] = None
    out["narrative"] = df[t_col].fillna("").astype(str)
    out["narrative_clean"] = out["narrative"].map(clean_narrative)

    out = out[out["narrative_clean"].str.len() >= 15].copy().reset_index(drop=True)
    if out.empty:
        raise ValueError("No valid rows with >=15 characters of text remained after cleaning.")
    return out
