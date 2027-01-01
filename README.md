# VoiceOfChurn

Customer complaint analysis and RAG Q&A tool built on 4,715 CFPB consumer complaints (2015-03-19 to 2023-03-11, across 6 financial products and 611 companies).

Data source: `Mouwiya/cfpb-consumer-complaints` (6 time-spaced shards stored as a compressed snapshot in `data/sample/` so the app starts without downloading anything).

## Stack
- Python 3.12, DuckDB, Pandas, Scikit-learn
- Retrieval: BM25 (`BM25Okapi`) + `BAAI/bge-small-en-v1.5` ONNX embeddings (`fastembed`) merged with Reciprocal Rank Fusion (RRF), with an LSA fallback for low-RAM hosting
- LLM answer step: Gemini, OpenAI-compatible API, Ollama, or a rule-based fallback
- API & UI: FastAPI, 6-tab Streamlit dashboard, Docker Compose, GitHub Actions CI

## Results

### Topic & intent analysis
- 11 topics from TF-IDF + TruncatedSVD + KMeans + c-TF-IDF labels (cosine silhouette: `0.1509`)
- Explicit churn / legal escalation intent: `10.73%` overall

### Relief-outcome classifier (`relief_granted`)
- Model: TF-IDF (1-2 gram) + L2 Logistic Regression (`n_train = 3,677`, `n_test = 1,038`, positive rate `20.4%`)
- ROC-AUC: `0.7040` | PR-AUC: `0.3538` | Brier score: `0.1496`

### Retrieval comparison (24 queries, 4,715 complaints)

| Mode | Hit@3 | Hit@5 | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| BM25 | 1.0000 | 1.0000 | 0.6917 | 0.8264 | 0.6970 |
| Dense (`bge-small`) | 0.8333 | 0.9167 | 0.5750 | 0.6715 | 0.5630 |
| Hybrid RRF + Rerank | 0.8750 | 0.9583 | 0.6750 | 0.8108 | 0.6782 |

Paired bootstrap (`2,000` resamples):
- Hybrid beat Dense on MRR (`+0.1392`, `p = 0.0195`), nDCG@5 (`+0.1152`, `p = 0.0030`), and Recall@5 (`+0.1000`, `p = 0.0125`).
- Hybrid vs BM25 had no statistically significant difference (`MRR -0.0156`, `p = 0.8420`).

### Citation & number check
- On 8 sampled eval queries: `100%` citation precision (no made-up `[CFPB-...]` IDs) and `100%` numeric grounding against DuckDB counts. Lexical faithfulness proxy: `59.3%`.

## Limitations
- **Small retrieval test set:** Only 24 metadata-grounded queries were tested, and several share keywords with the complaint text. That makes the test set small and fairly easy (which favors BM25), so these numbers are just a sanity check, not a final benchmark.
- **Uneven time windows:** The 6 source shards have date gaps, so raw monthly spike counts are sensitive to shard density. A production version should use uniform monthly windows or topic shares.

## Run locally
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .
pytest -v
streamlit run streamlit_app.py
```
Or with Docker: `docker compose up -d --build` (Streamlit on `:8501`, FastAPI docs on `:8000/docs`).
See [DEPLOY.md](DEPLOY.md) for deployment steps.
