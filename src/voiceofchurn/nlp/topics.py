"""Topic discovery with TF-IDF + SVD + KMeans and c-TF-IDF cluster labeling."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from voiceofchurn.data.normalize import clean_for_embedding
from voiceofchurn.schemas import TopicSummary


def _build_topic_label(terms: list[str], top_product: str) -> str:
    """Create a crisp human-readable topic title from c-TF-IDF terms."""
    clean_terms = [t.title() for t in terms[:3]]
    if not clean_terms:
        return f"{top_product} Issues"
    return " / ".join(clean_terms)


def _compute_ctfidf_terms(texts_by_topic: list[str], top_n: int = 8) -> list[list[str]]:
    """Compute class-based TF-IDF (c-TF-IDF) distinctive keywords per cluster."""
    cv = CountVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_features=8000,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
    )
    tf = cv.fit_transform(texts_by_topic).toarray().astype(np.float64)
    vocab = np.array(cv.get_feature_names_out())

    # Remove generic CFPB boilerplate tokens
    banned = {"account", "bank", "company", "told", "said", "received", "called", "did", "like", "time", "month", "year", "number", "letter", "sent", "asked", "made", "know"}
    keep = np.array([all(tok not in banned for tok in term.split()) for term in vocab])
    if keep.any():
        tf = tf[:, keep]
        vocab = vocab[keep]

    df_per_term = np.maximum((tf > 0).sum(axis=0), 1)
    avg_words = np.maximum(tf.sum(axis=1).mean(), 1.0)
    idf = np.log(1.0 + avg_words / df_per_term)
    tf_norm = tf / np.maximum(tf.sum(axis=1, keepdims=True), 1.0)
    scores = tf_norm * idf

    out: list[list[str]] = []
    for row in scores:
        idx = np.argsort(row)[::-1]
        chosen: list[str] = []
        for i in idx:
            term = str(vocab[i])
            # Skip near-duplicate unigram if already covered by bigram or vice versa
            if any(term in c or c in term for c in chosen):
                continue
            chosen.append(term)
            if len(chosen) >= top_n:
                break
        out.append(chosen)
    return out


def discover_topics(
    df: pd.DataFrame,
    n_clusters: int | None = None,
    min_k: int = 7,
    max_k: int = 12,
    random_state: int = 42,
) -> tuple[pd.DataFrame, list[TopicSummary], float]:
    """Cluster customer complaints into interpretable issue topics with 2D coordinates."""
    out = df.copy()
    n_docs = len(out)
    docs = (
        out["narrative_clean"].fillna("").astype(str).map(clean_for_embedding)
    ).tolist()

    if n_docs < 15:
        out["topic_id"] = 0
        out["topic_label"] = "General Feedback"
        out["umap_x"] = np.linspace(-1, 1, n_docs)
        out["umap_y"] = np.zeros(n_docs)
        summary = TopicSummary(
            topic_id=0,
            topic_label="General Feedback",
            top_terms=["feedback", "issue", "service"],
            count=n_docs,
            share_pct=100.0,
            avg_sentiment=round(float(out["sentiment_score"].mean()), 4),
            avg_escalation_risk=round(float(out["escalation_risk"].mean()), 4),
            churn_intent_rate_pct=round(float(out["churn_intent"].mean() * 100), 2),
            unfavorable_outcome_rate_pct=round(float(out["unfavorable_outcome"].mean() * 100), 2),
            recent_delta_pct=0.0,
            top_product=str(out["product"].mode().iloc[0]),
            representative_ids=out["complaint_id"].head(5).astype(str).tolist(),
        )
        return out, [summary], 0.0

    vectorizer = TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2 if n_docs < 300 else 4,
        max_df=0.80,
        sublinear_tf=True,
        stop_words="english",
    )
    try:
        X_tfidf = vectorizer.fit_transform(docs)
    except ValueError:
        # Tiny or highly repetitive upload where max_df/min_df pruned every token
        vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 1),
            min_df=1,
            max_df=1.0,
            sublinear_tf=True,
        )
        X_tfidf = vectorizer.fit_transform(docs)

    n_comp = min(50, max(3, min(X_tfidf.shape[0] - 1, X_tfidf.shape[1] - 1)))
    svd = TruncatedSVD(n_components=n_comp, random_state=random_state)
    X_svd = normalize(svd.fit_transform(X_tfidf))

    # Choose optimal k via silhouette score on a deterministic subsample
    if n_clusters is None:
        max_valid_k = min(max_k, max(3, n_docs // 12))
        min_valid_k = min(min_k, max_valid_k)
        rng = np.random.default_rng(random_state)
        sil_idx = rng.choice(n_docs, size=min(n_docs, 1500), replace=False)
        best_k = min_valid_k
        best_sil = -1.0
        for k in range(min_valid_k, max_valid_k + 1):
            km = KMeans(n_clusters=k, n_init=8, random_state=random_state)
            labels_sub = km.fit_predict(X_svd[sil_idx])
            if len(np.unique(labels_sub)) < 2:
                continue
            sil = float(silhouette_score(X_svd[sil_idx], labels_sub, metric="cosine"))
            if sil > best_sil:
                best_sil = sil
                best_k = k
        n_clusters = best_k

    km_final = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    topic_ids = km_final.fit_predict(X_svd)
    centers = km_final.cluster_centers_

    # Final silhouette score on deterministic sample
    rng = np.random.default_rng(random_state)
    sil_idx = rng.choice(n_docs, size=min(n_docs, 2000), replace=False)
    final_sil = float(silhouette_score(X_svd[sil_idx], topic_ids[sil_idx], metric="cosine")) if len(np.unique(topic_ids[sil_idx])) > 1 else 0.0

    # 2D projection for interactive cluster scatter chart
    out["topic_id"] = topic_ids
    out["umap_x"] = np.round(X_svd[:, 0], 4)
    out["umap_y"] = np.round(X_svd[:, 1], 4)

    # c-TF-IDF labels
    texts_by_topic = [
        " ".join(out.loc[out["topic_id"] == k, "narrative_clean"].fillna("").astype(str).map(clean_for_embedding).tolist())
        for k in range(n_clusters)
    ]
    terms_per_topic = _compute_ctfidf_terms(texts_by_topic, top_n=8)

    # Compute recent-vs-earlier share delta using median date split
    dates = pd.to_datetime(out["date_received"], errors="coerce")
    median_date = dates.median()
    recent_mask = dates >= median_date
    n_recent = max(int(recent_mask.sum()), 1)
    n_early = max(int((~recent_mask).sum()), 1)

    labels_map: dict[int, str] = {}
    used_labels: dict[str, int] = {}
    summaries: list[TopicSummary] = []

    for k in range(n_clusters):
        sub_mask = out["topic_id"] == k
        sub = out[sub_mask]
        if sub.empty:
            continue
        top_product = str(sub["product"].mode().iloc[0])
        base_label = _build_topic_label(terms_per_topic[k], top_product)
        if base_label in used_labels:
            used_labels[base_label] += 1
            label = f"{base_label} ({used_labels[base_label]})"
        else:
            used_labels[base_label] = 1
            label = base_label
        labels_map[k] = label

        # Closest documents to centroid = most representative complaints
        member_idx = np.where(topic_ids == k)[0]
        dists = np.linalg.norm(X_svd[member_idx] - centers[k], axis=1)
        rep_order = member_idx[np.argsort(dists)[:5]]
        rep_ids = out.iloc[rep_order]["complaint_id"].astype(str).tolist()

        recent_share = (sub_mask & recent_mask).sum() / n_recent * 100.0
        early_share = (sub_mask & ~recent_mask).sum() / n_early * 100.0

        summaries.append(
            TopicSummary(
                topic_id=int(k),
                topic_label=label,
                top_terms=terms_per_topic[k],
                count=int(len(sub)),
                share_pct=round(float(len(sub) / n_docs * 100.0), 2),
                avg_sentiment=round(float(sub["sentiment_score"].mean()), 4),
                avg_escalation_risk=round(float(sub["escalation_risk"].mean()), 4),
                churn_intent_rate_pct=round(float(sub["churn_intent"].mean() * 100.0), 2),
                unfavorable_outcome_rate_pct=round(float(sub["unfavorable_outcome"].mean() * 100.0), 2),
                recent_delta_pct=round(float(recent_share - early_share), 2),
                top_product=top_product,
                representative_ids=rep_ids,
            )
        )

    out["topic_label"] = out["topic_id"].map(labels_map).fillna("General Feedback")
    summaries.sort(key=lambda t: t.count, reverse=True)
    return out, summaries, round(final_sil, 4)
