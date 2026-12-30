"""VoiceOfChurn interactive Streamlit dashboard."""

from __future__ import annotations

import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from voiceofchurn.config import settings
from voiceofchurn.data.normalize import normalize_uploaded_csv
from voiceofchurn.nlp.pipeline import run_nlp_pipeline
from voiceofchurn.rag.copilot import answer_question
from voiceofchurn.rag.eval import run_rag_evaluation
from voiceofchurn.rag.store import HybridComplaintStore
from voiceofchurn.schemas import RagFilters
from voiceofchurn.service import VoiceOfChurnService

st.set_page_config(
    page_title="VoiceOfChurn — VoC & Hybrid RAG Copilot",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle executive styling matching portfolio quality
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .metric-card {
        background: linear-gradient(135deg, rgba(15,23,42,0.04), rgba(59,130,246,0.07));
        border: 1px solid rgba(148,163,184,0.28);
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
    }
    .cite-pill {
        display: inline-block;
        padding: 0.12rem 0.48rem;
        margin: 0.1rem 0.2rem 0.1rem 0;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(37, 99, 235, 0.12);
        color: #1d4ed8;
        border: 1px solid rgba(37, 99, 235, 0.25);
    }
    .audit-pass {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.82rem;
        background: rgba(16, 185, 129, 0.14);
        color: #047857;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .audit-warn {
        display: inline-block;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.82rem;
        background: rgba(245, 158, 11, 0.14);
        color: #b45309;
        border: 1px solid rgba(245, 158, 11, 0.35);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading VoiceOfChurn corpus & Hybrid RAG index...")
def load_default_service() -> VoiceOfChurnService:
    svc = VoiceOfChurnService()
    svc.load()
    return svc


def _get_active_service() -> VoiceOfChurnService:
    if "custom_service" in st.session_state and st.session_state["custom_service"] is not None:
        return st.session_state["custom_service"]
    return load_default_service()


def main() -> None:
    st.title("VoiceOfChurn")
    st.caption(
        "Voice-of-Customer Topic & Sentiment Analytics · Calibrated Escalation Risk · "
        "Evidence-Grounded Hybrid SQL + BM25 + Vector RAG Copilot"
    )

    try:
        svc = _get_active_service()
        bundle, store = svc.ensure_loaded()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.info("Run `python scripts/build_dataset.py` to fetch real CFPB complaints and build artifacts.")
        return

    ov = bundle.overview

    # Sidebar controls
    with st.sidebar:
        st.header("Active Corpus")
        st.markdown(f"**{ov.dataset_name}**")
        st.caption(
            f"{ov.total_complaints:,} records · {ov.date_min} to {ov.date_max}  \n"
            f"Dense backend: `{store.backend_name}`"
        )
        if "custom_service" in st.session_state and st.session_state["custom_service"] is not None:
            if st.button("Reset to CFPB Dataset", use_container_width=True):
                st.session_state["custom_service"] = None
                st.rerun()

        st.divider()
        st.header("Global Slice Filters")
        products = ["All"] + sorted(bundle.df["product"].dropna().astype(str).unique().tolist())
        sel_product = st.selectbox("Product", products)
        sel_min_risk = st.slider("Min Escalation Risk", 0.0, 0.9, 0.0, 0.05)
        sel_churn_only = st.checkbox("Churn / Legal Intent Only", value=False)
        st.divider()
        llm_status = (
            f"Gemini (`{settings.gemini_model}`)"
            if settings.gemini_api_key
            else (f"OpenAI (`{settings.openai_model}`)" if settings.openai_api_key else "Deterministic (zero-key grounded)")
        )
        st.caption(f"LLM synthesizer: {llm_status}")

    # Filtered DataFrame for overview/topic tabs
    fdf = bundle.df.copy()
    if sel_product != "All":
        fdf = fdf[fdf["product"] == sel_product]
    if sel_min_risk > 0:
        fdf = fdf[fdf["escalation_risk"] >= sel_min_risk]
    if sel_churn_only:
        fdf = fdf[fdf["churn_intent"]]

    tabs = st.tabs([
        "Overview",
        "Topics & Cluster Map",
        "Escalation Model & Spikes",
        "Hybrid RAG Copilot",
        "RAG Eval & Ablations",
        "Upload Custom CSV",
    ])

    # ---------------- TAB 1: OVERVIEW ----------------
    with tabs[0]:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Complaints (Slice)", f"{len(fdf):,}", f"{len(fdf) / max(len(bundle.df), 1) * 100:.1f}% of corpus")
        c2.metric("Avg Sentiment", f"{fdf['sentiment_score'].mean():.2f}" if len(fdf) else "0.00")
        c3.metric("Avg Escalation Risk", f"{fdf['escalation_risk'].mean() * 100:.1f}%" if len(fdf) else "0.0%")
        c4.metric("Churn / Legal Intent", f"{fdf['churn_intent'].mean() * 100:.1f}%" if len(fdf) else "0.0%")
        c5.metric("Active Spikes", f"{ov.active_spikes}", f"{ov.n_topics} topics (sil={ov.silhouette_score:.3f})")

        col_l, col_r = st.columns([1.3, 1.0])
        with col_l:
            st.subheader("Monthly Volume & Escalation Risk")
            tmp = fdf.copy()
            tmp["period"] = pd.to_datetime(tmp["date_received"], errors="coerce").dt.to_period("M").astype(str)
            m_df = (
                tmp.groupby("period", as_index=False)
                .agg(
                    count=("complaint_id", "count"),
                    risk_pct=("escalation_risk", lambda s: float(s.mean() * 100)),
                    churn_pct=("churn_intent", lambda s: float(s.mean() * 100)),
                )
                .sort_values("period")
            )
            if not m_df.empty:
                fig = go.Figure()
                fig.add_trace(go.Bar(x=m_df["period"], y=m_df["count"], name="Complaints", marker_color="#3b82f6", opacity=0.75))
                fig.add_trace(go.Scatter(x=m_df["period"], y=m_df["risk_pct"], name="Avg Escalation Risk (%)", yaxis="y2", line=dict(color="#ef4444", width=2.5)))
                fig.update_layout(
                    yaxis=dict(title="Volume"),
                    yaxis2=dict(title="Escalation Risk (%)", overlaying="y", side="right", range=[0, 100]),
                    legend=dict(orientation="h", y=1.12),
                    height=340,
                    margin=dict(l=20, r=20, t=30, b=20),
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("No records match current filters.")

        with col_r:
            st.subheader("Churn Intent by Product")
            p_df = (
                fdf.groupby("product", as_index=False)
                .agg(
                    count=("complaint_id", "count"),
                    churn_pct=("churn_intent", lambda s: float(s.mean() * 100)),
                    avg_risk=("escalation_risk", lambda s: float(s.mean() * 100)),
                )
                .sort_values("churn_pct", ascending=True)
            )
            if not p_df.empty:
                fig_p = px.bar(
                    p_df,
                    x="churn_pct",
                    y="product",
                    orientation="h",
                    color="avg_risk",
                    color_continuous_scale="RdYlGn_r",
                    labels={"churn_pct": "Churn / Legal Intent (%)", "product": "", "avg_risk": "Risk (%)"},
                    text_auto=".1f",
                )
                fig_p.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=20))
                st.plotly_chart(fig_p, use_container_width=True)

        st.subheader("Top Companies in Active Slice")
        comp_df = (
            fdf.groupby("company", as_index=False)
            .agg(
                complaints=("complaint_id", "count"),
                avg_sentiment=("sentiment_score", "mean"),
                avg_escalation_risk=("escalation_risk", "mean"),
                churn_intent_pct=("churn_intent", lambda s: float(s.mean() * 100)),
            )
            .sort_values("complaints", ascending=False)
            .head(12)
        )
        st.dataframe(
            comp_df.assign(
                avg_sentiment=comp_df["avg_sentiment"].round(3),
                avg_escalation_risk=(comp_df["avg_escalation_risk"] * 100).round(1),
                churn_intent_pct=comp_df["churn_intent_pct"].round(1),
            ).rename(
                columns={
                    "company": "Company",
                    "complaints": "Complaints",
                    "avg_sentiment": "Avg Sentiment",
                    "avg_escalation_risk": "Avg Risk (%)",
                    "churn_intent_pct": "Churn Intent (%)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    # ---------------- TAB 2: TOPICS ----------------
    with tabs[1]:
        st.subheader("Discovered Issue Clusters (TF-IDF + SVD + KMeans + c-TF-IDF)")
        t_rows = [t.model_dump() for t in bundle.topics]
        t_df = pd.DataFrame(t_rows)
        if not t_df.empty:
            t_df["top_terms_str"] = t_df["top_terms"].apply(lambda x: ", ".join(x[:6]))
            fig_t = px.bar(
                t_df.sort_values("avg_escalation_risk", ascending=True),
                x="count",
                y="topic_label",
                orientation="h",
                color="churn_intent_rate_pct",
                color_continuous_scale="Turbo",
                labels={"count": "Complaints", "topic_label": "", "churn_intent_rate_pct": "Churn Intent (%)"},
                hover_data=["share_pct", "top_product", "recent_delta_pct", "top_terms_str"],
            )
            fig_t.update_layout(height=390, margin=dict(l=10, r=10, t=20, b=20))
            st.plotly_chart(fig_t, use_container_width=True)

        col_map, col_tbl = st.columns([1.15, 1.0])
        with col_map:
            st.markdown("**2D Semantic Cluster Map (SVD Projection)**")
            if "umap_x" in fdf.columns and len(fdf) > 0:
                sample_df = fdf.sample(min(len(fdf), 1500), random_state=42)
                fig_s = px.scatter(
                    sample_df,
                    x="umap_x",
                    y="umap_y",
                    color="topic_label",
                    labels={
                        "umap_x": "SVD Component 1",
                        "umap_y": "SVD Component 2",
                        "topic_label": "Topic",
                    },
                    hover_data=["complaint_id", "product", "company", "escalation_risk", "churn_intent"],
                    opacity=0.65,
                )
                fig_s.update_layout(height=390, legend=dict(font=dict(size=10)), margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig_s, use_container_width=True)
        with col_tbl:
            st.markdown("**Topic Summary Table**")
            show_cols = ["topic_label", "count", "share_pct", "avg_escalation_risk", "churn_intent_rate_pct", "recent_delta_pct", "top_product"]
            st.dataframe(
                t_df[show_cols].rename(
                    columns={
                        "topic_label": "Topic",
                        "count": "Complaints",
                        "share_pct": "Share (%)",
                        "avg_escalation_risk": "Avg Risk",
                        "churn_intent_rate_pct": "Churn Intent (%)",
                        "recent_delta_pct": "Recent Δ (pp)",
                        "top_product": "Top Product",
                    }
                ),
                use_container_width=True,
                hide_index=True,
                height=390,
            )

    # ---------------- TAB 3: MODEL & SPIKES ----------------
    with tabs[2]:
        bm = bundle.model_benchmark
        st.subheader("Calibrated Escalation / Relief-Outcome Classifier")
        if bm is not None:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("ROC-AUC (holdout)", f"{bm.roc_auc:.4f}")
            m2.metric("PR-AUC (holdout)", f"{bm.pr_auc:.4f}")
            m3.metric("Brier Score", f"{bm.brier_score:.4f}")
            m4.metric("Positive Rate", f"{bm.positive_rate * 100:.1f}%", f"n_test={bm.n_test:,}")
            st.caption(f"Model: `{bm.model_name}` · Target: `{bm.target_definition}` · {bm.calibration_slope_hint}")

            c_cal, c_feat = st.columns(2)
            with c_cal:
                if bm.calibration_curve:
                    cal_df = pd.DataFrame(bm.calibration_curve)
                    fig_c = go.Figure()
                    fig_c.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Perfect Calibration", line=dict(dash="dash", color="gray")))
                    fig_c.add_trace(go.Scatter(x=cal_df["mean_predicted"], y=cal_df["fraction_positive"], name="Model", mode="lines+markers", line=dict(color="#2563eb", width=2.5)))
                    fig_c.update_layout(title="Reliability Diagram (Holdout)", xaxis_title="Mean Predicted Probability", yaxis_title="Observed Positive Rate", height=320)
                    st.plotly_chart(fig_c, use_container_width=True)
            with c_feat:
                pos_df = pd.DataFrame(bm.top_positive_features, columns=["term", "coef"])
                pos_df = pos_df[~pos_df["term"].astype(str).str.replace(" ", "", regex=False).str.isdigit()].sort_values("coef")
                fig_f = px.bar(pos_df, x="coef", y="term", orientation="h", title="Top Positive Predictive Terms", color_discrete_sequence=["#dc2626"], labels={"coef": "Log-Odds Weight", "term": ""})
                fig_f.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=20))
                st.plotly_chart(fig_f, use_container_width=True)
        else:
            st.info("No supervised model benchmark trained for this dataset slice.")

        st.divider()
        st.subheader("Emerging Issue Spikes (Rolling Baseline Z-Score)")
        if bundle.spikes:
            sp_df = pd.DataFrame([s.model_dump() for s in bundle.spikes]).rename(
                columns={
                    "period": "Month",
                    "product": "Product",
                    "topic_label": "Topic",
                    "current_count": "Current",
                    "baseline_mean": "Baseline Mean",
                    "baseline_std": "Baseline Std",
                    "z_score": "Z-Score",
                    "pct_change": "Change (%)",
                    "severity": "Severity",
                }
            )
            st.dataframe(sp_df, use_container_width=True, hide_index=True)
        else:
            st.info("No significant monthly spikes exceeded threshold.")

    # ---------------- TAB 4: HYBRID RAG COPILOT ----------------
    with tabs[3]:
        st.subheader("Evidence-Grounded Hybrid RAG Copilot")
        st.caption("Combines exact **DuckDB SQL aggregations** with **BM25 + Dense Vector RRF** retrieval and automated **citation + numeric grounding audit**.")

        sample_prompts = [
            "What is driving unauthorized fraud disputes and churn on Credit Card complaints?",
            "Why are Checking / Savings customers reporting frozen accounts or overdraft fees?",
            "Summarize recurring Zelle or PayPal payment scams and escalation patterns.",
            "Which Credit Reporting errors cause consumers to threaten legal or regulatory action?",
            "What top issues are driving debt collection harassment complaints?",
        ]
        selected_preset = st.selectbox("Try an analyst question:", ["Custom question..."] + sample_prompts, index=1)
        default_q = "" if selected_preset == "Custom question..." else selected_preset
        question = st.text_input("Ask a question about customer complaints & churn:", value=default_q, placeholder="e.g. Why are customers closing checking accounts?")

        fc1, fc2, fc3 = st.columns([1, 1, 1])
        mode = fc1.selectbox("Retrieval Mode", ["hybrid", "bm25", "dense"], index=0)
        top_k = fc2.slider("Evidence Tickets (k)", 3, 12, 6)
        auto_route = fc3.checkbox("Auto-route SQL filters from question", value=True)

        if st.button("Analyze with Grounded RAG", type="primary", use_container_width=False):
            if not question.strip():
                st.warning("Enter a question or pick one of the preset analyst prompts above.")
            else:
                eff_filters = RagFilters(
                    product=None if sel_product == "All" else sel_product,
                    min_escalation_risk=sel_min_risk,
                    churn_intent_only=sel_churn_only,
                )
                with st.spinner("Running DuckDB SQL aggregation + Hybrid RRF retrieval + grounding audit..."):
                    ans = answer_question(
                        store=store,
                        question=question.strip(),
                        top_k=top_k,
                        mode=mode,
                        filters=eff_filters,
                        auto_route_filters=auto_route,
                    )
                st.session_state["last_rag_answer"] = ans

        ans = st.session_state.get("last_rag_answer")
        if ans is not None:
            badge_cls = "audit-pass" if ans.grounding_audit.passed else "audit-warn"
            badge_lbl = (
                f"GROUNDING PASSED · {ans.grounding_audit.valid_citations}/{ans.grounding_audit.total_citations} citations · "
                f"{ans.grounding_audit.verified_numeric_claims}/{ans.grounding_audit.total_numeric_claims} numbers"
                if ans.grounding_audit.passed
                else f"GROUNDING WARNING · {len(ans.grounding_audit.hallucinated_citations)} bad cites · {len(ans.grounding_audit.unverified_claims)} unverified nums"
            )
            st.markdown(f"<span class='{badge_cls}'>{badge_lbl}</span> &nbsp; `{ans.retrieval_mode}` · `{ans.llm_provider}` · `{ans.latency_ms:.1f} ms`", unsafe_allow_html=True)
            st.markdown(f"### {ans.headline}")
            st.write(ans.executive_summary)

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("SQL Matched", f"{ans.sql_stats.matched_complaints:,}", f"{ans.sql_stats.corpus_share_pct:.1f}% of corpus")
            s2.metric("Avg Escalation Risk", f"{ans.sql_stats.avg_escalation_risk * 100:.1f}%")
            s3.metric("Churn / Legal Intent", f"{ans.sql_stats.churn_intent_rate_pct:.1f}%", f"{ans.sql_stats.churn_intent_count:,} docs")
            s4.metric("Faithfulness Proxy", f"{ans.grounding_audit.faithfulness_proxy * 100:.1f}%")

            col_d, col_a = st.columns(2)
            with col_d:
                st.markdown("**Key Evidence-Backed Drivers**")
                for d in ans.key_drivers:
                    st.markdown(f"- {d}")
            with col_a:
                st.markdown("**Recommended Actions**")
                for act in ans.recommended_actions:
                    st.markdown(f"- {act}")
                st.caption(f"Limitations: {ans.limitations}")

            st.download_button(
                "Export Answer (JSON)",
                data=ans.model_dump_json(indent=2),
                file_name="voiceofchurn_rag_answer.json",
                mime="application/json",
            )

            st.markdown("**Retrieved Evidence Complaints**")
            for h in ans.evidence:
                with st.expander(f"#{h.rank} [CFPB-{h.complaint_id}] · {h.product} · {h.company} · Risk {h.escalation_risk * 100:.0f}% · Score {h.score:.4f}"):
                    st.caption(f"Date: `{h.date_received}` | Issue: `{h.issue}` | Topic: `{h.topic_label}` | BM25 rank: `{h.bm25_rank}` | Dense rank: `{h.dense_rank}` | Churn Intent: `{h.churn_intent}`")
                    st.write(h.full_narrative[:1400])

    # ---------------- TAB 5: RAG EVAL & ABLATIONS ----------------
    with tabs[4]:
        st.subheader("Retrieval Ablation & Grounding Evaluation Suite")
        st.caption("Head-to-head comparison across metadata-grounded CFPB gold queries with paired bootstrap significance tests.")

        if st.button("Run / Refresh Live RAG Evaluation", type="secondary"):
            with st.spinner("Evaluating BM25 vs Dense vs Hybrid RRF + grounding audit..."):
                svc.eval_report = run_rag_evaluation(store=store, dataset_name=ov.dataset_name)
                st.session_state["custom_eval"] = svc.eval_report

        ev = st.session_state.get("custom_eval") or svc.eval_report
        if ev is not None:
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("Gold Queries", f"{ev.n_eval_queries}", f"{ev.n_corpus_docs:,} docs")
            e2.metric("Citation Audit Pass", f"{ev.citation_audit_pass_rate * 100:.0f}%")
            e3.metric("Numeric Grounding", f"{ev.avg_numeric_grounding_rate * 100:.1f}%")
            e4.metric("Faithfulness Proxy", f"{ev.avg_faithfulness_proxy * 100:.1f}%")
            st.caption(
                f"Benchmark dense backend: `{ev.embedding_backend}` · "
                f"Active live search backend: `{store.backend_name}` "
                "(lightweight LSA fallback is used on free-tier cloud hosts to stay within RAM limits)."
            )

            ev_df = pd.DataFrame([m.model_dump() for m in ev.modes])
            long_df = ev_df.melt(
                id_vars=["mode"],
                value_vars=["hit_at_3", "hit_at_5", "recall_at_5", "mrr", "ndcg_at_5"],
                var_name="metric",
                value_name="score",
            )
            fig_ev = px.bar(
                long_df, x="metric", y="score", color="mode", barmode="group",
                title="Retrieval Quality Comparison: BM25 vs Dense vs Hybrid RRF+Rerank",
                text_auto=".3f",
                color_discrete_map={"bm25": "#64748b", "dense": "#0ea5e9", "hybrid": "#16a34a"},
            )
            fig_ev.update_layout(yaxis=dict(range=[0, 1.05]), height=370)
            st.plotly_chart(fig_ev, use_container_width=True)

            st.markdown("**Mode Summary Table**")
            st.dataframe(
                ev_df.rename(
                    columns={
                        "mode": "Mode",
                        "n_queries": "Queries",
                        "hit_at_3": "Hit@3",
                        "hit_at_5": "Hit@5",
                        "hit_at_10": "Hit@10",
                        "recall_at_5": "Recall@5",
                        "recall_at_10": "Recall@10",
                        "mrr": "MRR",
                        "ndcg_at_5": "nDCG@5",
                        "ndcg_at_10": "nDCG@10",
                        "avg_latency_ms": "Avg ms",
                        "p95_latency_ms": "p95 ms",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("**Paired Bootstrap Significance Tests (`hybrid` vs baselines)**")
            st.dataframe(
                pd.DataFrame([s.model_dump() for s in ev.significance_tests]).rename(
                    columns={
                        "metric": "Metric",
                        "candidate_mode": "Candidate",
                        "baseline_mode": "Baseline",
                        "mean_delta": "Mean Δ",
                        "ci_lower": "95% CI Low",
                        "ci_upper": "95% CI High",
                        "p_value": "p-value",
                        "is_significant": "Significant",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

            with st.expander("Per-Query Hybrid Results"):
                st.dataframe(
                    pd.DataFrame(ev.per_query_results).rename(
                        columns={
                            "query_id": "Query ID",
                            "category": "Category",
                            "question": "Question",
                            "n_relevant": "Relevant Docs",
                            "hybrid_mrr": "Hybrid MRR",
                            "hybrid_ndcg_5": "Hybrid nDCG@5",
                            "hybrid_recall_5": "Hybrid Recall@5",
                            "latency_ms": "Latency (ms)",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
        else:
            st.info("No precomputed evaluation report loaded yet. Click the button above to run it.")

    # ---------------- TAB 6: UPLOAD CUSTOM CSV ----------------
    with tabs[5]:
        st.subheader("Analyze Your Own Customer Reviews / Support Tickets CSV")
        st.write("Upload any CSV with a text column (`review`, `comment`, `text`, `narrative`, `feedback`, etc.). VoiceOfChurn will clean, cluster, score churn intent, and build a live Hybrid RAG index in memory.")
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            raw = uploaded.read()
            try:
                preview_df = normalize_uploaded_csv(raw)
                st.success(f"Detected {len(preview_df):,} valid rows.")
                st.dataframe(preview_df[["complaint_id", "date_received", "product", "company", "narrative_clean"]].head(5), use_container_width=True, hide_index=True)
                if st.button("Run Full NLP + Hybrid RAG Pipeline on Upload", type="primary"):
                    with st.spinner("Clustering topics, scoring churn risk, and building Hybrid RAG index..."):
                        custom_svc = VoiceOfChurnService(embedding_backend="lsa")
                        custom_bundle = run_nlp_pipeline(preview_df, dataset_name=uploaded.name, train_model=len(preview_df) >= 200)
                        custom_svc.bundle = custom_bundle
                        custom_svc.store = HybridComplaintStore(df=custom_bundle.df, embedding_backend="lsa")
                        st.session_state["custom_service"] = custom_svc
                        st.session_state["last_rag_answer"] = None
                        st.session_state["custom_eval"] = None
                    st.success("Custom dataset loaded! Switch to Overview, Topics, or Hybrid RAG Copilot tabs.")
                    st.rerun()
            except Exception as exc:
                st.error(f"Could not parse uploaded CSV: {exc}")


if __name__ == "__main__":
    main()
