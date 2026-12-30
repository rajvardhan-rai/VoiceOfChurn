"""Evidence-grounded Hybrid SQL + Vector RAG Copilot with structured LLM & fallback."""

from __future__ import annotations

import json
import time
import httpx

from voiceofchurn.config import settings
from voiceofchurn.rag.store import HybridComplaintStore
from voiceofchurn.rag.verifier import verify_rag_answer
from voiceofchurn.schemas import (
    RagAnswer,
    RagFilters,
    RetrievalHit,
    RetrievalMode,
    SqlAggregateStats,
)

# Natural-language product keyword aliases for automatic SQL filter routing
_PRODUCT_KEYWORDS = {
    "Credit Card": ["credit card", "credit cards", "rewards card", "annual fee", "chargeback"],
    "Checking / Savings": ["checking", "savings account", "overdraft", "debit card", "bank account"],
    "Money Transfer / Payments": ["zelle", "venmo", "paypal", "cash app", "wire transfer", "crypto", "money transfer"],
    "Debt Collection": ["debt collection", "debt collector", "collector", "harass", "fdcpa"],
    "Mortgage": ["mortgage", "escrow", "foreclosure", "loan modification"],
    "Credit Reporting": ["credit report", "equifax", "experian", "transunion", "credit bureau", "hard inquiry"],
}


def infer_filters_from_question(
    question: str,
    explicit: RagFilters | None = None,
    known_companies: list[str] | None = None,
) -> RagFilters:
    """Merge explicit UI filters with lightweight rule-based SQL filter extraction."""
    f = explicit.model_copy() if explicit else RagFilters()
    q_low = question.lower()

    if not f.product:
        for prod, kws in _PRODUCT_KEYWORDS.items():
            if any(kw in q_low for kw in kws):
                f.product = prod
                break

    if not f.churn_intent_only and any(
        kw in q_low for kw in ("churn", "cancel", "closing account", "leaving", "switch bank", "lawsuit", "attorney general")
    ):
        # Soft check only when explicitly asking for churners/cancellations
        if "why are" in q_low or "churn" in q_low or "cancel" in q_low:
            f.churn_intent_only = True

    if not f.company and known_companies:
        for comp in sorted(known_companies, key=len, reverse=True):
            c_low = comp.lower()
            if len(c_low) >= 5 and c_low in q_low:
                f.company = comp
                break

    return f


def _synthesize_deterministic(
    question: str,
    sql_stats: SqlAggregateStats,
    evidence: list[RetrievalHit],
    filters: RagFilters,
) -> dict[str, object]:
    """Zero-key, 100% grounded structured synthesizer driven strictly by SQL stats + retrieved hits."""
    if sql_stats.matched_complaints == 0 or not evidence:
        return {
            "headline": "No matching complaints found for the current filters",
            "executive_summary": (
                f"0 complaints matched the active filters ({sql_stats.corpus_share_pct:.1f}% of corpus). "
                "Try loosening product, company, date, or churn-intent filters."
            ),
            "key_drivers": [],
            "recommended_actions": ["Widen active metadata filters or switch retrieval mode to Hybrid."],
            "limitations": "Insufficient matching evidence under the current filter slice.",
            "cited_complaint_ids": [],
        }

    top_topic = sql_stats.top_topics[0] if sql_stats.top_topics else {"label": "General", "count": 0, "share_pct": 0.0}
    top_comp = sql_stats.top_companies[0] if sql_stats.top_companies else {"name": "N/A", "count": 0, "share_pct": 0.0}
    top_prod = sql_stats.top_products[0] if sql_stats.top_products else {"name": "N/A", "count": 0, "share_pct": 0.0}

    filter_desc = filters.product or filters.company or ("churn-intent subset" if filters.churn_intent_only else "full corpus")
    headline = (
        f"{top_topic['label']} leads {filter_desc} complaints "
        f"({sql_stats.matched_complaints:,} matched, {sql_stats.churn_intent_rate_pct:.1f}% churn intent)"
    )

    exec_summary = (
        f"Across {sql_stats.matched_complaints:,} matching complaints ({sql_stats.corpus_share_pct:.1f}% of corpus), "
        f"average sentiment is {sql_stats.avg_sentiment:.2f} with {sql_stats.avg_escalation_risk * 100:.1f}% average "
        f"escalation risk, {sql_stats.churn_intent_rate_pct:.1f}% explicit churn/legal intent "
        f"({sql_stats.churn_intent_count:,} complaints), and {sql_stats.unfavorable_outcome_rate_pct:.1f}% "
        f"unfavorable/untimely outcomes. Volume concentrates in {top_prod['name']} ({top_prod['share_pct']:.1f}%) "
        f"and {top_comp['name']} ({top_comp['share_pct']:.1f}%)."
    )

    key_drivers: list[str] = []
    cited_ids: list[str] = []
    for hit in evidence[:4]:
        cid = hit.complaint_id
        cited_ids.append(cid)
        key_drivers.append(
            f"[CFPB-{cid}] {hit.product} — {hit.issue} ({hit.company}, risk {hit.escalation_risk * 100:.1f}%): "
            f"{hit.snippet[:160].strip()}"
        )

    actions = [
        f"Prioritize root-cause remediation for '{top_topic['label']}' ({top_topic['count']:,} complaints, {top_topic['share_pct']:.1f}% share) to reduce repeat escalations.",
        f"Audit high-risk tickets at {top_comp['name']} where explicit churn/legal language correlates with {sql_stats.churn_intent_rate_pct:.1f}% churn intent.",
        "Route newly ingested tickets with escalation risk above 0.65 into proactive specialist outreach before formal regulatory escalation.",
    ]

    limitations = (
        "Grounded exclusively in the retrieved CFPB complaint subset and DuckDB aggregate statistics; "
        "CFPB narratives self-select dissatisfied consumers and reflect public complaint submissions rather than total customer base rates."
    )

    return {
        "headline": headline,
        "executive_summary": exec_summary,
        "key_drivers": key_drivers,
        "recommended_actions": actions,
        "limitations": limitations,
        "cited_complaint_ids": cited_ids,
    }


def _build_llm_prompt(
    question: str,
    sql_stats: SqlAggregateStats,
    evidence: list[RetrievalHit],
    repair_note: str = "",
) -> str:
    ev_lines = [
        f"- [CFPB-{h.complaint_id}] | {h.date_received} | {h.product} | {h.company} | "
        f"Issue: {h.issue} | Risk: {h.escalation_risk * 100:.1f}% | ChurnIntent: {h.churn_intent} | "
        f"Snippet: {h.snippet}"
        for h in evidence[:6]
    ]
    stats_json = sql_stats.model_dump_json(indent=2)
    return (
        "You are VoiceOfChurn, an evidence-grounded Voice-of-Customer analytics copilot.\n"
        "Answer the analyst question ONLY using the canonical DuckDB SQL stats and retrieved CFPB complaints below.\n"
        "STRICT RULES:\n"
        "1. Every complaint citation MUST use exact format [CFPB-<id>] from the retrieved list. Never invent IDs.\n"
        "2. Copy every number/percentage verbatim from CANONICAL_SQL_STATS or RETRIEVED_EVIDENCE (never compute derived averages or invent numbers).\n"
        "3. Return ONLY valid JSON with keys: headline, executive_summary, key_drivers (list of 3-4 concise strings with [CFPB-id] citations), "
        "recommended_actions (list of 3 concise strings), limitations (string), cited_complaint_ids (list of raw IDs without prefix).\n"
        f"{repair_note}\n"
        f"QUESTION: {question}\n\n"
        f"CANONICAL_SQL_STATS:\n{stats_json}\n\n"
        f"RETRIEVED_EVIDENCE:\n" + "\n".join(ev_lines)
    )


def _call_gemini(prompt: str) -> dict[str, object] | None:
    if not settings.gemini_api_key:
        return None
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent?key={settings.gemini_api_key}"
    )
    schema = {
        "type": "OBJECT",
        "properties": {
            "headline": {"type": "STRING"},
            "executive_summary": {"type": "STRING"},
            "key_drivers": {"type": "ARRAY", "items": {"type": "STRING"}},
            "recommended_actions": {"type": "ARRAY", "items": {"type": "STRING"}},
            "limitations": {"type": "STRING"},
            "cited_complaint_ids": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
        "required": [
            "headline", "executive_summary", "key_drivers",
            "recommended_actions", "limitations", "cited_complaint_ids",
        ],
    }
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "responseSchema": schema,
        },
    }
    with httpx.Client(timeout=25.0) as client:
        resp = client.post(url, json=body)
        resp.raise_for_status()
        data = resp.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)


def _call_openai_compat(prompt: str, base_url: str, api_key: str, model: str) -> dict[str, object] | None:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    payload = {
        "model": model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Return strictly valid JSON adhering to requested schema."},
            {"role": "user", "content": prompt},
        ],
    }
    with httpx.Client(timeout=30.0) as client:
        resp = client.post(f"{base_url.rstrip('/')}/chat/completions", headers=headers, json=payload)
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"]
    return json.loads(text)


def _resolve_provider() -> str:
    pref = settings.voiceofchurn_llm_provider.lower().strip()
    if pref != "auto":
        return pref
    if settings.gemini_api_key:
        return "gemini"
    if settings.openai_api_key:
        return "openai"
    return "deterministic"


def _invoke_llm(provider: str, prompt: str) -> tuple[dict[str, object] | None, str]:
    try:
        if provider == "gemini":
            res = _call_gemini(prompt)
            if res is not None:
                return res, f"gemini:{settings.gemini_model}"
        elif provider == "openai" and settings.openai_api_key:
            res = _call_openai_compat(
                prompt, settings.openai_base_url, settings.openai_api_key, settings.openai_model
            )
            if res is not None:
                return res, f"openai:{settings.openai_model}"
        elif provider == "ollama":
            res = _call_openai_compat(
                prompt, f"{settings.ollama_base_url.rstrip('/')}/v1", "ollama", settings.ollama_model
            )
            if res is not None:
                return res, f"ollama:{settings.ollama_model}"
    except Exception:
        return None, "deterministic (fallback)"
    return None, "deterministic"


def answer_question(
    store: HybridComplaintStore,
    question: str,
    top_k: int = 8,
    mode: RetrievalMode = "hybrid",
    filters: RagFilters | None = None,
    auto_route_filters: bool = True,
) -> RagAnswer:
    """Run hybrid SQL + Vector/BM25 RAG with automated citation & numeric verification."""
    t0 = time.perf_counter()
    top_companies = store.df["company"].value_counts().head(25).index.astype(str).tolist()
    eff_filters = (
        infer_filters_from_question(question, filters, top_companies)
        if auto_route_filters
        else (filters or RagFilters())
    )

    sql_stats, matched_indices = store.compute_sql_stats(eff_filters)
    # If auto-routed filter returned 0 rows, gracefully relax churn_intent_only once
    if sql_stats.matched_complaints == 0 and auto_route_filters and (filters is None or not filters.churn_intent_only):
        eff_filters.churn_intent_only = False
        sql_stats, matched_indices = store.compute_sql_stats(eff_filters)

    evidence, _ = store.search(
        query=question,
        top_k=top_k,
        mode=mode,
        filters=eff_filters,
        candidate_indices=matched_indices,
    )

    provider = _resolve_provider()
    llm_used = "deterministic"
    payload: dict[str, object] | None = None
    repair_attempted = False

    if provider != "deterministic" and evidence:
        prompt = _build_llm_prompt(question, sql_stats, evidence)
        payload, llm_used = _invoke_llm(provider, prompt)

    if payload is None:
        payload = _synthesize_deterministic(question, sql_stats, evidence, eff_filters)
        llm_used = "deterministic" if llm_used == "deterministic" else llm_used

    audit = verify_rag_answer(
        headline=str(payload.get("headline", "")),
        executive_summary=str(payload.get("executive_summary", "")),
        key_drivers=[str(x) for x in payload.get("key_drivers", [])],  # type: ignore[union-attr]
        recommended_actions=[str(x) for x in payload.get("recommended_actions", [])],  # type: ignore[union-attr]
        cited_ids=[str(x) for x in payload.get("cited_complaint_ids", [])],  # type: ignore[union-attr]
        sql_stats=sql_stats,
        evidence=evidence,
        repair_attempted=False,
    )

    # Automatic single repair pass if an LLM hallucinated a citation or unverified number
    if not audit.passed and provider != "deterministic" and llm_used != "deterministic" and evidence:
        repair_attempted = True
        repair_note = (
            f"\nPREVIOUS ATTEMPT FAILED AUDIT. Hallucinated citations: {audit.hallucinated_citations}. "
            f"Unverified numbers: {audit.unverified_claims}. Remove or fix them strictly using provided data.\n"
        )
        retry_payload, _ = _invoke_llm(provider, _build_llm_prompt(question, sql_stats, evidence, repair_note))
        if retry_payload is not None:
            retry_audit = verify_rag_answer(
                headline=str(retry_payload.get("headline", "")),
                executive_summary=str(retry_payload.get("executive_summary", "")),
                key_drivers=[str(x) for x in retry_payload.get("key_drivers", [])],  # type: ignore[union-attr]
                recommended_actions=[str(x) for x in retry_payload.get("recommended_actions", [])],  # type: ignore[union-attr]
                cited_ids=[str(x) for x in retry_payload.get("cited_complaint_ids", [])],  # type: ignore[union-attr]
                sql_stats=sql_stats,
                evidence=evidence,
                repair_attempted=True,
            )
            if retry_audit.passed or (
                len(retry_audit.hallucinated_citations) + len(retry_audit.unverified_claims)
                < len(audit.hallucinated_citations) + len(audit.unverified_claims)
            ):
                payload, audit = retry_payload, retry_audit
            else:
                payload = _synthesize_deterministic(question, sql_stats, evidence, eff_filters)
                llm_used = "deterministic (audit-fallback)"
                audit = verify_rag_answer(
                    headline=str(payload.get("headline", "")),
                    executive_summary=str(payload.get("executive_summary", "")),
                    key_drivers=[str(x) for x in payload.get("key_drivers", [])],  # type: ignore[union-attr]
                    recommended_actions=[str(x) for x in payload.get("recommended_actions", [])],  # type: ignore[union-attr]
                    cited_ids=[str(x) for x in payload.get("cited_complaint_ids", [])],  # type: ignore[union-attr]
                    sql_stats=sql_stats,
                    evidence=evidence,
                    repair_attempted=True,
                )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return RagAnswer(
        question=question,
        retrieval_mode=mode,
        embedding_backend=store.backend_name,
        llm_provider=llm_used,
        filters_applied=eff_filters,
        sql_stats=sql_stats,
        headline=str(payload.get("headline", "")),
        executive_summary=str(payload.get("executive_summary", "")),
        key_drivers=[str(x) for x in payload.get("key_drivers", [])],  # type: ignore[union-attr]
        recommended_actions=[str(x) for x in payload.get("recommended_actions", [])],  # type: ignore[union-attr]
        limitations=str(payload.get("limitations", "")),
        cited_complaint_ids=[str(x) for x in payload.get("cited_complaint_ids", [])],  # type: ignore[union-attr]
        evidence=evidence,
        grounding_audit=audit,
        latency_ms=latency_ms,
    )
