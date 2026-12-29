"""DuckDB SQL store + BM25Okapi + Dense Vector index with RRF fusion and reranking."""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from voiceofchurn.config import settings
from voiceofchurn.data.normalize import clean_for_embedding
from voiceofchurn.schemas import RagFilters, RetrievalHit, RetrievalMode, SqlAggregateStats

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "have", "was", "were",
    "are", "but", "not", "you", "your", "they", "them", "their", "been", "had",
    "has", "into", "about", "what", "when", "where", "which", "who", "why", "how",
    "would", "could", "should", "will", "can", "all", "any", "more", "most", "out",
    "over", "after", "before", "did", "does", "done", "got", "get", "our", "its",
}


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def _make_snippet(text: str, query_tokens: list[str], max_len: int = 320) -> str:
    """Extract the most query-relevant snippet window from a narrative."""
    clean = text.strip()
    if len(clean) <= max_len:
        return clean
    low = clean.lower()
    best_pos = 0
    best_hits = -1
    step = 80
    for start in range(0, max(1, len(clean) - max_len + 1), step):
        window = low[start : start + max_len]
        hits = sum(1 for tok in query_tokens if tok in window)
        if hits > best_hits:
            best_hits = hits
            best_pos = start
    end = min(len(clean), best_pos + max_len)
    prefix = "..." if best_pos > 0 else ""
    suffix = "..." if end < len(clean) else ""
    return f"{prefix}{clean[best_pos:end].strip()}{suffix}"


def _build_index_text(row: pd.Series) -> str:
    """Build enriched retrieval document combining metadata context + cleaned narrative."""
    body = clean_for_embedding(str(row.get("narrative_clean", "")))[:1600]
    return (
        f"Product: {row.get('product', '')} | Issue: {row.get('issue', '')} | "
        f"Sub-issue: {row.get('sub_issue', '')} | Company: {row.get('company', '')} | "
        f"Topic: {row.get('topic_label', '')} | {body}"
    )


class HybridComplaintStore:
    """In-memory DuckDB + BM25 + Dense Vector hybrid search index."""

    def __init__(
        self,
        df: pd.DataFrame,
        embedding_backend: str = "auto",
        embedding_model: str | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.df = df.reset_index(drop=True).copy()
        self.embedding_model = embedding_model or settings.voiceofchurn_embedding_model
        self.cache_dir = cache_dir

        # Prepare DuckDB in-memory analytical table for exact SQL filtering/aggregation
        self.conn = duckdb.connect(database=":memory:")
        sql_df = self.df.copy()
        if "aspect_tags" in sql_df.columns:
            sql_df["aspect_tags_str"] = sql_df["aspect_tags"].apply(
                lambda x: ", ".join(x) if isinstance(x, (list, tuple, np.ndarray)) else str(x)
            )
            sql_df = sql_df.drop(columns=["aspect_tags"])
        self.conn.register("complaints_df", sql_df)
        self.conn.execute("CREATE TABLE complaints AS SELECT * FROM complaints_df")
        self.conn.unregister("complaints_df")

        # Build BM25 lexical index
        self.index_texts = [_build_index_text(self.df.iloc[i]) for i in range(len(self.df))]
        self.tokenized_docs = [_tokenize(t) for t in self.index_texts]
        self.bm25 = BM25Okapi(self.tokenized_docs)

        # Build Dense Vector index (fastembed ONNX if available & selected, else TF-IDF + SVD LSA)
        self._fastembed_model: Any = None
        self._lsa_vectorizer: TfidfVectorizer | None = None
        self._lsa_svd: TruncatedSVD | None = None
        self.backend_name: str = "lsa"
        self.embeddings: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._build_dense_index(requested_backend=embedding_backend)

    def _build_dense_index(self, requested_backend: str) -> None:
        cache_vecs = self.cache_dir / "embeddings.npy" if self.cache_dir else None
        cache_meta = self.cache_dir / "embedding_meta.json" if self.cache_dir else None

        use_fastembed = requested_backend in {"auto", "fastembed"}
        if use_fastembed:
            try:
                from fastembed import TextEmbedding

                cache_model_dir = str(self.cache_dir / "fastembed_cache") if self.cache_dir else None
                self._fastembed_model = TextEmbedding(
                    model_name=self.embedding_model,
                    cache_dir=cache_model_dir,
                )
                self.backend_name = f"fastembed:{self.embedding_model}"

                if cache_vecs and cache_meta and cache_vecs.exists() and cache_meta.exists():
                    meta = json.loads(cache_meta.read_text(encoding="utf-8"))
                    if (
                        meta.get("backend") == self.backend_name
                        and meta.get("n_docs") == len(self.df)
                        and meta.get("first_id") == str(self.df["complaint_id"].iloc[0])
                        and meta.get("last_id") == str(self.df["complaint_id"].iloc[-1])
                    ):
                        self.embeddings = np.load(cache_vecs).astype(np.float32)
                        logger.info("Loaded cached dense embeddings (%s)", self.embeddings.shape)
                        return

                logger.info("Computing dense embeddings with %s for %d docs...", self.backend_name, len(self.index_texts))
                vecs = list(self._fastembed_model.embed(self.index_texts, batch_size=64))
                self.embeddings = normalize(np.vstack(vecs).astype(np.float32))
                if cache_vecs and cache_meta:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)  # type: ignore[union-attr]
                    np.save(cache_vecs, self.embeddings)
                    cache_meta.write_text(
                        json.dumps(
                            {
                                "backend": self.backend_name,
                                "n_docs": len(self.df),
                                "first_id": str(self.df["complaint_id"].iloc[0]),
                                "last_id": str(self.df["complaint_id"].iloc[-1]),
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                return
            except Exception as exc:
                if requested_backend == "fastembed":
                    logger.warning("fastembed requested but failed (%s); falling back to LSA.", exc)
                else:
                    logger.info("fastembed unavailable (%s); using TF-IDF+SVD dense embeddings.", exc)
                self._fastembed_model = None

        # Lightweight, zero-download semantic dense fallback (TF-IDF + TruncatedSVD)
        self.backend_name = "lsa:tfidf-svd-128"
        self._lsa_vectorizer = TfidfVectorizer(
            max_features=12000,
            ngram_range=(1, 2),
            min_df=2 if len(self.df) >= 30 else 1,
            max_df=0.85 if len(self.df) >= 30 else 1.0,
            sublinear_tf=True,
            stop_words="english",
        )
        X_tf = self._lsa_vectorizer.fit_transform(self.index_texts)
        n_comp = min(128, max(8, min(X_tf.shape[0] - 1, X_tf.shape[1] - 1)))
        self._lsa_svd = TruncatedSVD(n_components=n_comp, random_state=42)
        self.embeddings = normalize(self._lsa_svd.fit_transform(X_tf)).astype(np.float32)

    def _encode_query(self, query: str) -> np.ndarray:
        if self._fastembed_model is not None:
            vec = next(iter(self._fastembed_model.embed([query])))
            v = np.asarray(vec, dtype=np.float32)
            norm = np.linalg.norm(v)
            return v / max(norm, 1e-12)
        assert self._lsa_vectorizer is not None and self._lsa_svd is not None
        x = self._lsa_vectorizer.transform([query])
        v = self._lsa_svd.transform(x)[0].astype(np.float32)
        norm = np.linalg.norm(v)
        return v / max(norm, 1e-12)

    def _build_where_clause(self, filters: RagFilters | None) -> tuple[str, list[Any]]:
        if filters is None:
            return "1=1", []
        clauses: list[str] = []
        params: list[Any] = []
        if filters.product:
            clauses.append("product = ?")
            params.append(filters.product)
        if filters.company:
            clauses.append("LOWER(company) LIKE ?")
            params.append(f"%{filters.company.lower()}%")
        if filters.state:
            clauses.append("UPPER(state) = ?")
            params.append(filters.state.upper())
        if filters.topic_label:
            clauses.append("topic_label = ?")
            params.append(filters.topic_label)
        if filters.date_from:
            clauses.append("date_received >= ?")
            params.append(filters.date_from)
        if filters.date_to:
            clauses.append("date_received <= ?")
            params.append(filters.date_to)
        if filters.min_escalation_risk > 0:
            clauses.append("escalation_risk >= ?")
            params.append(float(filters.min_escalation_risk))
        if filters.churn_intent_only:
            clauses.append("churn_intent = TRUE")
        return (" AND ".join(clauses) if clauses else "1=1"), params

    def compute_sql_stats(self, filters: RagFilters | None = None) -> tuple[SqlAggregateStats, list[int]]:
        """Execute exact DuckDB SQL aggregations and return matched row indices."""
        where_sql, params = self._build_where_clause(filters)
        total_corpus = len(self.df)

        row = self.conn.execute(
            f"""
            SELECT
                COUNT(*)::INT AS n,
                COALESCE(AVG(sentiment_score), 0.0) AS avg_sent,
                COALESCE(AVG(escalation_risk), 0.0) AS avg_risk,
                COALESCE(SUM(CASE WHEN churn_intent THEN 1 ELSE 0 END), 0)::INT AS churn_n,
                COALESCE(AVG(CASE WHEN unfavorable_outcome = 1 THEN 1.0 ELSE 0.0 END), 0.0) AS unfav_rate
            FROM complaints
            WHERE {where_sql}
            """,
            params,
        ).fetchone()

        matched = int(row[0]) if row else 0
        if matched == 0:
            return (
                SqlAggregateStats(
                    matched_complaints=0,
                    corpus_share_pct=0.0,
                    avg_sentiment=0.0,
                    avg_escalation_risk=0.0,
                    churn_intent_count=0,
                    churn_intent_rate_pct=0.0,
                    unfavorable_outcome_rate_pct=0.0,
                    top_topics=[],
                    top_companies=[],
                    top_products=[],
                ),
                [],
            )

        top_topics_rows = self.conn.execute(
            f"""
            SELECT topic_label, COUNT(*)::INT AS cnt, AVG(escalation_risk) AS avg_risk
            FROM complaints WHERE {where_sql}
            GROUP BY topic_label ORDER BY cnt DESC LIMIT 5
            """,
            params,
        ).fetchall()
        top_companies_rows = self.conn.execute(
            f"""
            SELECT company, COUNT(*)::INT AS cnt, AVG(escalation_risk) AS avg_risk
            FROM complaints WHERE {where_sql}
            GROUP BY company ORDER BY cnt DESC LIMIT 5
            """,
            params,
        ).fetchall()
        top_products_rows = self.conn.execute(
            f"""
            SELECT product, COUNT(*)::INT AS cnt, AVG(escalation_risk) AS avg_risk
            FROM complaints WHERE {where_sql}
            GROUP BY product ORDER BY cnt DESC LIMIT 5
            """,
            params,
        ).fetchall()

        matched_ids = self.conn.execute(
            f"SELECT complaint_id FROM complaints WHERE {where_sql}", params
        ).fetchall()
        id_set = {str(r[0]) for r in matched_ids}
        matched_indices = [
            i for i, cid in enumerate(self.df["complaint_id"].astype(str).tolist()) if cid in id_set
        ]

        churn_n = int(row[3])
        stats = SqlAggregateStats(
            matched_complaints=matched,
            corpus_share_pct=round(matched / max(total_corpus, 1) * 100.0, 2),
            avg_sentiment=round(float(row[1]), 4),
            avg_escalation_risk=round(float(row[2]), 4),
            churn_intent_count=churn_n,
            churn_intent_rate_pct=round(churn_n / matched * 100.0, 2),
            unfavorable_outcome_rate_pct=round(float(row[4]) * 100.0, 2),
            top_topics=[
                {"label": str(r[0]), "count": int(r[1]), "share_pct": round(int(r[1]) / matched * 100.0, 1), "avg_risk": round(float(r[2]), 3)}
                for r in top_topics_rows
            ],
            top_companies=[
                {"name": str(r[0]), "count": int(r[1]), "share_pct": round(int(r[1]) / matched * 100.0, 1), "avg_risk": round(float(r[2]), 3)}
                for r in top_companies_rows
            ],
            top_products=[
                {"name": str(r[0]), "count": int(r[1]), "share_pct": round(int(r[1]) / matched * 100.0, 1), "avg_risk": round(float(r[2]), 3)}
                for r in top_products_rows
            ],
        )
        return stats, matched_indices

    def search(
        self,
        query: str,
        top_k: int = 8,
        mode: RetrievalMode = "hybrid",
        filters: RagFilters | None = None,
        candidate_indices: list[int] | None = None,
        rrf_k: int | None = None,
    ) -> tuple[list[RetrievalHit], float]:
        """Run BM25, Dense, or Hybrid RRF + metadata-aware rerank retrieval."""
        t0 = time.perf_counter()
        if candidate_indices is None:
            _, candidate_indices = self.compute_sql_stats(filters)
        if not candidate_indices:
            return [], 0.0

        cand = np.asarray(candidate_indices, dtype=np.int64)
        q_tokens = _tokenize(query)
        q_lower = query.lower().strip()
        k_rrf = rrf_k or settings.rrf_k
        pool_size = min(len(cand), max(top_k * 8, 60))

        bm25_scores = self.bm25.get_scores(q_tokens) if q_tokens else np.zeros(len(self.df))
        cand_bm25 = bm25_scores[cand]
        bm25_order = np.argsort(cand_bm25)[::-1][:pool_size]
        bm25_rank_map = {int(cand[pos]): rank + 1 for rank, pos in enumerate(bm25_order)}

        q_vec = self._encode_query(query)
        dense_scores = self.embeddings[cand] @ q_vec
        dense_order = np.argsort(dense_scores)[::-1][:pool_size]
        dense_rank_map = {int(cand[pos]): rank + 1 for rank, pos in enumerate(dense_order)}

        if mode == "bm25":
            final_pairs = [(int(cand[pos]), float(cand_bm25[pos])) for pos in bm25_order[:top_k]]
        elif mode == "dense":
            final_pairs = [(int(cand[pos]), float(dense_scores[pos])) for pos in dense_order[:top_k]]
        else:
            # Hybrid Reciprocal Rank Fusion (BM25 + Dense) + lightweight feature reranker
            union_ids = set(bm25_rank_map.keys()) | set(dense_rank_map.keys())
            scored: list[tuple[int, float]] = []
            q_tok_set = set(q_tokens)
            for doc_idx in union_ids:
                r_b = bm25_rank_map.get(doc_idx)
                r_d = dense_rank_map.get(doc_idx)
                rrf = (1.0 / (k_rrf + r_b) if r_b else 0.0) + (1.0 / (k_rrf + r_d) if r_d else 0.0)

                # Metadata & lexical-coverage rerank boost (small, calibrated, interpretable)
                doc_text_low = self.index_texts[doc_idx].lower()
                coverage = (
                    sum(1 for tok in q_tok_set if tok in doc_text_low) / max(len(q_tok_set), 1)
                    if q_tok_set
                    else 0.0
                )
                phrase_bonus = 0.0025 if len(q_lower) >= 6 and q_lower in doc_text_low else 0.0
                risk_tie = 0.0012 * float(self.df.iloc[doc_idx]["escalation_risk"])
                final_score = rrf + 0.004 * coverage + phrase_bonus + risk_tie
                scored.append((doc_idx, final_score))

            scored.sort(key=lambda x: x[1], reverse=True)
            final_pairs = scored[:top_k]

        hits: list[RetrievalHit] = []
        for rank, (doc_idx, score) in enumerate(final_pairs, start=1):
            row = self.df.iloc[doc_idx]
            full_text = str(row["narrative_clean"])
            hits.append(
                RetrievalHit(
                    rank=rank,
                    complaint_id=str(row["complaint_id"]),
                    score=round(float(score), 5),
                    bm25_rank=bm25_rank_map.get(doc_idx),
                    dense_rank=dense_rank_map.get(doc_idx),
                    product=str(row["product"]),
                    issue=str(row["issue"]),
                    company=str(row["company"]),
                    state=str(row["state"]),
                    date_received=str(row["date_received"]),
                    topic_label=str(row["topic_label"]),
                    sentiment_score=round(float(row["sentiment_score"]), 4),
                    escalation_risk=round(float(row["escalation_risk"]), 4),
                    churn_intent=bool(row["churn_intent"]),
                    company_response=str(row["company_response"]),
                    snippet=_make_snippet(full_text, q_tokens),
                    full_narrative=full_text,
                )
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return hits, round(elapsed_ms, 2)
