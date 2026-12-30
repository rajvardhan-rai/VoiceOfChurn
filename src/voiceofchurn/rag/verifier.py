"""Automated citation verification, numeric grounding audit, and faithfulness proxy."""

from __future__ import annotations

import re

from voiceofchurn.schemas import GroundingAudit, RetrievalHit, SqlAggregateStats

_CITATION_RE = re.compile(r"\[(?:CFPB|UPL|ID)-([A-Za-z0-9_]+)\]")
_NUMBER_RE = re.compile(r"(?<!\[CFPB-)(?<!\[UPL-)(?<![A-Za-z0-9_])(-?\d+(?:,\d{3})*(?:\.\d+)?)(%?)")
_WORD_RE = re.compile(r"[a-z]{4,}")
_STOPWORDS = {
    "that", "this", "with", "from", "have", "were", "they", "their", "been",
    "into", "about", "what", "when", "where", "which", "while", "would", "could",
    "should", "more", "most", "across", "among", "complaints", "complaint",
    "customers", "customer", "matched", "evidence", "driven", "primary", "top",
    "rate", "risk", "share", "average", "accounts", "review", "issues", "issue",
}


def _extract_allowed_numbers(sql_stats: SqlAggregateStats, evidence: list[RetrievalHit]) -> list[float]:
    """Collect canonical numbers from exact DuckDB stats and retrieved evidence metadata."""
    allowed: list[float] = [
        float(sql_stats.matched_complaints),
        float(sql_stats.corpus_share_pct),
        float(sql_stats.avg_sentiment),
        float(sql_stats.avg_escalation_risk),
        float(sql_stats.avg_escalation_risk * 100.0),
        float(sql_stats.churn_intent_count),
        float(sql_stats.churn_intent_rate_pct),
        float(sql_stats.unfavorable_outcome_rate_pct),
        float(len(evidence)),
        # Small structural integers commonly used in prose ("top 3", "top 5", "100%")
        0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 100.0,
    ]
    matched = max(sql_stats.matched_complaints, 1)
    for item in sql_stats.top_topics + sql_stats.top_companies + sql_stats.top_products:
        for k in ("count", "share_pct", "avg_risk"):
            if k in item:
                v = float(item[k])
                allowed.append(v)
                if k == "avg_risk":
                    allowed.append(v * 100.0)
                if k == "count":
                    allowed.append(v / matched * 100.0)
    if evidence:
        ev_sents = [h.sentiment_score for h in evidence]
        ev_risks = [h.escalation_risk for h in evidence]
        allowed.extend([
            sum(ev_sents) / len(ev_sents),
            sum(ev_risks) / len(ev_risks),
            sum(ev_risks) / len(ev_risks) * 100.0,
        ])
    for h in evidence:
        allowed.extend([
            float(h.sentiment_score),
            float(h.escalation_risk),
            float(h.escalation_risk * 100.0),
        ])
        for m in _NUMBER_RE.findall(h.full_narrative):
            try:
                allowed.append(float(m[0].replace(",", "")))
            except ValueError:
                pass
        if len(h.date_received) >= 4 and h.date_received[:4].isdigit():
            allowed.append(float(h.date_received[:4]))
    return allowed


def _is_number_grounded(val: float, is_pct: bool, allowed: list[float]) -> bool:
    for ref in allowed:
        tol = max(0.25 if is_pct else 0.06, abs(ref) * 0.02)
        if abs(val - ref) <= tol:
            return True
    return False


def verify_rag_answer(
    headline: str,
    executive_summary: str,
    key_drivers: list[str],
    recommended_actions: list[str],
    cited_ids: list[str],
    sql_stats: SqlAggregateStats,
    evidence: list[RetrievalHit],
    repair_attempted: bool = False,
) -> GroundingAudit:
    """Verify inline citations, numeric claims, and extractive evidence faithfulness."""
    valid_id_set = {h.complaint_id for h in evidence}
    full_text = " ".join([headline, executive_summary, *key_drivers, *recommended_actions])

    # 1. Check inline citations + explicitly listed cited_ids
    inline_cites = _CITATION_RE.findall(full_text)
    all_cites = list(dict.fromkeys([*inline_cites, *[str(c).replace("CFPB-", "").replace("UPL-", "") for c in cited_ids]]))
    hallucinated = [c for c in all_cites if c not in valid_id_set]
    valid_cites = [c for c in all_cites if c in valid_id_set]
    cite_prec = len(valid_cites) / len(all_cites) if all_cites else 1.0

    # 2. Check numeric claims in headline + executive_summary + key_drivers (exclude action timelines like "30 days")
    numeric_text = " ".join([headline, executive_summary, *key_drivers])
    # Strip citation tags before scanning numbers so IDs aren't treated as numeric claims
    cleaned_numeric_text = _CITATION_RE.sub("", numeric_text)
    allowed_nums = _extract_allowed_numbers(sql_stats, evidence)

    raw_claims = _NUMBER_RE.findall(cleaned_numeric_text)
    # Ignore 4-digit years 2010-2030 when not part of a metric
    total_num = 0
    verified_num = 0
    unverified: list[str] = []
    for num_str, pct in raw_claims:
        try:
            val = float(num_str.replace(",", ""))
        except ValueError:
            continue
        if not pct and 2010 <= val <= 2030 and val.is_integer():
            continue
        total_num += 1
        if _is_number_grounded(val, bool(pct), allowed_nums):
            verified_num += 1
        else:
            unverified.append(f"{num_str}{pct}")

    # 3. Extractive faithfulness proxy (overlap of content words against evidence + SQL labels)
    evidence_corpus = " ".join(
        [h.full_narrative.lower() + " " + h.product.lower() + " " + h.issue.lower() + " " + h.company.lower() + " " + h.topic_label.lower() for h in evidence]
        + [str(t.get("label", "")).lower() for t in sql_stats.top_topics]
        + [str(c.get("name", "")).lower() for c in sql_stats.top_companies]
        + [str(p.get("name", "")).lower() for p in sql_stats.top_products]
    )
    ev_words = set(_WORD_RE.findall(evidence_corpus))
    claim_words = [w for w in _WORD_RE.findall((executive_summary + " " + " ".join(key_drivers)).lower()) if w not in _STOPWORDS]
    if claim_words and ev_words:
        supported = sum(1 for w in claim_words if w in ev_words or w.rstrip("s") in ev_words)
        faithfulness = min(1.0, supported / len(claim_words))
    else:
        faithfulness = 1.0 if not claim_words else 0.0

    passed = (len(hallucinated) == 0) and (len(unverified) == 0)
    return GroundingAudit(
        passed=passed,
        total_citations=len(all_cites),
        valid_citations=len(valid_cites),
        hallucinated_citations=hallucinated,
        total_numeric_claims=total_num,
        verified_numeric_claims=verified_num,
        unverified_claims=unverified,
        citation_precision=round(cite_prec, 4),
        faithfulness_proxy=round(faithfulness, 4),
        repair_attempted=repair_attempted,
    )
