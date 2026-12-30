"""Aspect tagging, sentiment polarity, churn-intent detection, and calibrated escalation modeling."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from voiceofchurn.data.normalize import clean_for_embedding
from voiceofchurn.schemas import ModelBenchmarkMetrics

# Domain-tuned financial/SaaS customer complaint sentiment lexicon
_NEG_WORDS = {
    "fraud": -2.2, "scam": -2.4, "stolen": -2.1, "unauthorized": -2.0, "illegal": -2.2,
    "harassment": -2.2, "harassing": -2.1, "threat": -2.0, "threatened": -2.1,
    "denied": -1.4, "refused": -1.6, "refuse": -1.5, "ignored": -1.7, "unresponsive": -1.6,
    "frozen": -1.7, "locked": -1.5, "suspended": -1.6, "closed": -1.0, "penalty": -1.5,
    "overdraft": -1.3, "charged": -0.8, "fee": -0.9, "fees": -1.0, "late": -0.9,
    "error": -1.2, "errors": -1.2, "inaccurate": -1.4, "wrong": -1.2, "false": -1.5,
    "unfair": -1.6, "deceptive": -2.0, "misleading": -1.8, "predatory": -2.2,
    "frustrated": -1.5, "furious": -2.0, "unacceptable": -1.8, "terrible": -2.0,
    "horrible": -2.0, "worst": -2.0, "awful": -1.9, "disappointed": -1.4,
    "nightmare": -2.1, "broken": -1.3, "failed": -1.3, "missing": -1.2, "lost": -1.2,
    "delay": -1.1, "delayed": -1.2, "stuck": -1.2, "unable": -1.0, "never": -0.9,
    "dispute": -0.9, "disputed": -1.0, "violated": -1.9, "violation": -1.9,
    "lawsuit": -2.0, "attorney": -1.4, "lawyer": -1.4, "foreclosure": -2.0,
    "collections": -1.1, "garnish": -1.9, "eviction": -2.2, "bankruptcy": -1.6,
    "stress": -1.3, "distress": -1.6, "damaged": -1.5, "ruined": -2.0, "drop": -0.7,
    "dropped": -0.8, "hacked": -2.2, "breach": -2.0, "compromised": -1.9,
}

_POS_WORDS = {
    "resolved": 1.3, "helpful": 1.4, "thank": 0.9, "thanks": 0.9, "appreciate": 1.0,
    "prompt": 1.1, "refunded": 1.2, "corrected": 1.1, "fixed": 1.1, "removed": 0.6,
    "approved": 1.0, "polite": 1.0, "professional": 0.8, "clear": 0.6, "fair": 0.9,
    "satisfied": 1.4, "grateful": 1.3, "good": 0.7, "great": 1.2, "responsive": 1.1,
}

_NEGATIONS = {"not", "no", "never", "neither", "hardly", "barely", "without", "didnt", "didn't", "cant", "can't", "wont", "won't"}

_TOKEN_RE = re.compile(r"[a-z']+")

# Aspect taxonomy for product-team triage
ASPECT_PATTERNS: dict[str, re.Pattern[str]] = {
    "Fees & Billing": re.compile(r"\b(fee|fees|overdraft|interest|apr|charge|charged|billing|statement|autopay|late fee)\b", re.I),
    "Fraud & Unauthorized": re.compile(r"\b(fraud|fraudulent|scam|unauthorized|stolen|hacked|identity theft|compromised|phishing|wire scam)\b", re.I),
    "Account Access & Lock": re.compile(r"\b(frozen|locked|suspend|suspended|hold|restricted|access|blocked|closed my account|account closure)\b", re.I),
    "Customer Support": re.compile(r"\b(customer service|representative|agent|hold time|wait|hung up|unresponsive|ignored|escalat|supervisor|chat|call center)\b", re.I),
    "Credit Report Error": re.compile(r"\b(credit report|bureau|equifax|experian|transunion|inquiry|inaccurate|fcra|credit score|misreported)\b", re.I),
    "Dispute & Refund": re.compile(r"\b(dispute|chargeback|refund|reimburse|provisional credit|claim denied|reversed|missing money)\b", re.I),
    "Debt Collection": re.compile(r"\b(collector|collection agency|harass|fdcpa|validation|debt buyer|cease and desist|calling repeatedly)\b", re.I),
    "Payments & Transfers": re.compile(r"\b(zelle|venmo|paypal|cash app|ach|wire|transfer|deposit|pending|missing payment|crypto|bitcoin)\b", re.I),
    "Mortgage & Escrow": re.compile(r"\b(mortgage|escrow|foreclosure|loan modification|forbearance|pmi|property tax|homeowners insurance|servicer)\b", re.I),
    "App & Digital UX": re.compile(r"\b(app|website|portal|login|password|two-factor|2fa|glitch|error message|online banking|mobile)\b", re.I),
}

# Explicit churn / legal escalation signals in customer narratives
_CHURN_RE = re.compile(
    r"\b("
    r"cancel(l?ed|ing)?\s+(my\s+)?(account|card|service|membership)"
    r"|clos(e|ed|ing)\s+(my\s+)?(account|card)"
    r"|switch(ed|ing)?\s+(to\s+another\s+|banks|providers|companies)"
    r"|tak(e|ing)\s+my\s+business\s+elsewhere"
    r"|never\s+(use|bank|do\s+business\s+with)\b"
    r"|leaving\s+(this\s+)?(bank|company|lender)"
    r"|attorney\s+general|lawsuit|legal\s+action|small\s+claims|hire\s+an?\s+attorney|sue\s+"
    r"|ftc|occ|fdic|bbb|better\s+business\s+bureau|state\s+regulator"
    r")\b",
    re.I,
)

_HIGH_SEVERITY_RE = re.compile(
    r"\b(identity theft|unauthorized|stolen|fraud|scam|frozen|foreclosure|harassment|eviction|cannot pay rent|life savings|thousands of dollars)\b",
    re.I,
)


def compute_sentiment_score(text: str) -> float:
    """Compute bounded sentiment polarity in [-1.0, +1.0] with simple negation handling."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return 0.0

    score = 0.0
    hits = 0
    for i, tok in enumerate(tokens):
        val = _NEG_WORDS.get(tok, _POS_WORDS.get(tok, 0.0))
        if val == 0.0:
            continue
        window = tokens[max(0, i - 3):i]
        if any(w in _NEGATIONS for w in window):
            val *= -0.5
        score += val
        hits += 1

    if hits == 0:
        return -0.05  # Complaints skew mildly negative by construction
    # Smooth saturation into [-1, 1]
    normalized = float(np.tanh(score / (2.5 + 0.35 * hits)))
    return round(normalized, 4)


def sentiment_label(score: float) -> str:
    if score <= -0.18:
        return "negative"
    if score >= 0.18:
        return "positive"
    return "neutral"


def extract_aspect_tags(text: str) -> list[str]:
    tags = [name for name, pat in ASPECT_PATTERNS.items() if pat.search(text)]
    return tags if tags else ["General Service"]


def detect_churn_intent(text: str) -> bool:
    return bool(_CHURN_RE.search(text))


def compute_escalation_risk_heuristic(
    text: str,
    sentiment: float,
    churn_intent: bool,
    timely_response: bool,
    company_response: str,
) -> float:
    """Transparent fallback risk score in [0, 1] combining text severity and outcome."""
    base = 0.32
    base += max(0.0, -sentiment) * 0.28
    if churn_intent:
        base += 0.22
    if _HIGH_SEVERITY_RE.search(text):
        base += 0.12
    if not timely_response:
        base += 0.12
    if company_response in {"Closed", "Closed without relief", "Untimely response"}:
        base += 0.08
    elif "monetary relief" in company_response.lower():
        base += 0.05
    return round(float(np.clip(base, 0.02, 0.99)), 4)


def select_metadata_target(df: pd.DataFrame) -> tuple[pd.Series, str]:
    """Select an honest, non-leaking binary CFPB metadata outcome target for ML modeling.

    Priority:
    1. `consumer_disputed` if both classes are sufficiently populated (classic pre-2017 CFPB label).
    2. `relief_granted` (monetary or non-monetary relief vs no relief) — strong real-world escalation/severity target.
    3. `unfavorable_or_untimely` (closed without explanation/relief or untimely).
    4. Fallback: `churn_intent` (documented clearly as text-derived proxy when uploading unlabeled CSVs).
    """
    if "consumer_disputed" in df.columns:
        valid = df["consumer_disputed"].dropna()
        if len(valid) >= 300:
            y_disp = valid.astype(int)
            rate = float(y_disp.mean())
            if 0.08 <= rate <= 0.92:
                return df["consumer_disputed"].map(lambda x: int(x) if pd.notna(x) else -1), "consumer_disputed (CFPB)"

    resp = df["company_response"].fillna("").astype(str).str.lower()
    relief = (resp.str.contains("relief")).astype(int)
    rate_relief = float(relief.mean())
    if len(df) >= 200 and 0.05 <= rate_relief <= 0.95:
        return relief, "relief_granted (monetary or non-monetary relief vs explanation only)"

    timely = df["timely_response"].fillna(True).astype(bool)
    unfav = ((~timely) | resp.isin({"closed", "closed without relief", "untimely response"})).astype(int)
    if len(df) >= 200 and 0.05 <= float(unfav.mean()) <= 0.95:
        return unfav, "unfavorable_or_untimely_response"

    return df["churn_intent"].astype(int), "churn_intent (heuristic fallback — small/unlabeled upload)"


def enrich_sentiment_and_risk(
    df: pd.DataFrame,
    train_model: bool = True,
) -> tuple[pd.DataFrame, ModelBenchmarkMetrics | None]:
    """Add sentiment, aspect tags, churn intent, and calibrated escalation probability."""
    out = df.copy()
    texts = out["narrative_clean"].fillna("").astype(str)

    out["sentiment_score"] = texts.map(compute_sentiment_score)
    out["sentiment_label"] = out["sentiment_score"].map(sentiment_label)
    out["aspect_tags"] = texts.map(extract_aspect_tags)
    out["churn_intent"] = texts.map(detect_churn_intent)

    heuristic = [
        compute_escalation_risk_heuristic(t, s, c, bool(tm), str(r))
        for t, s, c, tm, r in zip(
            texts,
            out["sentiment_score"],
            out["churn_intent"],
            out["timely_response"].fillna(True),
            out["company_response"].fillna("Unknown"),
        )
    ]
    out["escalation_risk_heuristic"] = heuristic
    out["escalation_risk"] = heuristic

    # Track unfavorable outcome explicitly for reporting
    resp_lower = out["company_response"].fillna("").astype(str).str.lower()
    out["relief_granted"] = resp_lower.str.contains("relief").astype(int)
    out["unfavorable_outcome"] = (
        (~out["timely_response"].fillna(True).astype(bool))
        | resp_lower.isin({"closed", "closed without relief", "untimely response"})
    ).astype(int)

    benchmark: ModelBenchmarkMetrics | None = None
    if train_model and len(out) >= 200:
        y_all, target_desc = select_metadata_target(out)
        mask = y_all >= 0
        y = y_all[mask].astype(int).to_numpy()
        X_raw = (
            out.loc[mask, "product"].fillna("").astype(str)
            + " | "
            + out.loc[mask, "narrative_clean"].fillna("").astype(str).map(clean_for_embedding)
        ).to_numpy()

        if len(np.unique(y)) == 2 and y.sum() >= 20 and (len(y) - y.sum()) >= 20:
            X_train, X_test, y_train, y_test = train_test_split(
                X_raw, y, test_size=0.22, random_state=42, stratify=y
            )
            pipe = Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(
                            max_features=12000,
                            ngram_range=(1, 2),
                            min_df=3,
                            max_df=0.85,
                            sublinear_tf=True,
                            stop_words="english",
                            token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
                        ),
                    ),
                    (
                        "clf",
                        LogisticRegression(
                            C=1.5,
                            max_iter=1000,
                            class_weight="balanced",
                            solver="lbfgs",
                        ),
                    ),
                ]
            )
            pipe.fit(X_train, y_train)
            proba_test = pipe.predict_proba(X_test)[:, 1]
            # Also fit un-weighted probability calibration on a standard LogReg for true Brier calibration
            cal_pipe = Pipeline(
                [
                    ("tfidf", pipe.named_steps["tfidf"]),
                    ("clf", LogisticRegression(C=1.2, max_iter=1000, solver="lbfgs")),
                ]
            )
            # Re-fit calibrated model directly using same TF-IDF vocabulary
            X_tr_vec = pipe.named_steps["tfidf"].transform(X_train)
            X_te_vec = pipe.named_steps["tfidf"].transform(X_test)
            cal_clf = LogisticRegression(C=1.2, max_iter=1000, solver="lbfgs")
            cal_clf.fit(X_tr_vec, y_train)
            cal_proba_test = cal_clf.predict_proba(X_te_vec)[:, 1]

            roc = float(roc_auc_score(y_test, cal_proba_test))
            pr = float(average_precision_score(y_test, cal_proba_test))
            brier = float(brier_score_loss(y_test, cal_proba_test))

            # Calibration curve (up to 8 quantile bins)
            frac_pos, mean_pred = calibration_curve(y_test, cal_proba_test, n_bins=8, strategy="quantile")
            cal_curve = [
                {"mean_predicted": round(float(mp), 4), "fraction_positive": round(float(fp), 4)}
                for mp, fp in zip(mean_pred, frac_pos)
            ]

            # Top predictive n-grams
            vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
            coefs = cal_clf.coef_[0]
            top_pos_idx = np.argsort(coefs)[-12:][::-1]
            top_neg_idx = np.argsort(coefs)[:12]
            top_pos = [(str(vocab[i]), round(float(coefs[i]), 3)) for i in top_pos_idx]
            top_neg = [(str(vocab[i]), round(float(coefs[i]), 3)) for i in top_neg_idx]

            # Blend calibrated model signal with transparent churn/severity risk
            X_all_vec = pipe.named_steps["tfidf"].transform(
                (out["product"].fillna("").astype(str) + " | " + out["narrative_clean"].fillna("").astype(str).map(clean_for_embedding)).to_numpy()
            )
            model_prob_all = cal_clf.predict_proba(X_all_vec)[:, 1]
            out["model_outcome_prob"] = np.round(model_prob_all, 4)
            # Final escalation risk: 65% transparent churn/severity heuristic + 35% calibrated ML signal
            out["escalation_risk"] = np.round(
                np.clip(0.65 * np.array(heuristic) + 0.35 * model_prob_all, 0.02, 0.99), 4
            )

            # Simple calibration hint
            abs_gap = float(np.mean(np.abs(frac_pos - mean_pred))) if len(frac_pos) else 0.0
            cal_hint = (
                "Well calibrated (mean bin gap < 4 pp)"
                if abs_gap < 0.04
                else f"Moderate calibration gap ({abs_gap * 100:.1f} pp)"
            )

            benchmark = ModelBenchmarkMetrics(
                model_name="TF-IDF (1-2 gram) + L2 LogisticRegression",
                target_definition=target_desc,
                n_train=int(len(X_train)),
                n_test=int(len(X_test)),
                positive_rate=round(float(y.mean()), 4),
                roc_auc=round(roc, 4),
                pr_auc=round(pr, 4),
                brier_score=round(brier, 4),
                calibration_slope_hint=cal_hint,
                top_positive_features=top_pos,
                top_negative_features=top_neg,
                calibration_curve=cal_curve,
            )

    return out, benchmark
