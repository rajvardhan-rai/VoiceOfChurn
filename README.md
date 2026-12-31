# VoiceOfChurn — VoC Topic Analytics & Evidence-Grounded Hybrid RAG Copilot

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-SQL%20Analytics-FFF000?logo=duckdb&logoColor=black)
![ONNX](https://img.shields.io/badge/FastEmbed-bge--small--en--v1.5-005CED)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

Most NLP portfolio projects either stop at a topic-modeling notebook or wrap an LLM around PDFs with zero evaluation. Product and CX analytics teams need something far more trustworthy:

**"What emerging issues are driving churn and escalation right now — and show me the exact verified customer evidence and SQL counts behind every claim?"**

**VoiceOfChurn** is an end-to-end Voice-of-Customer (VoC) analytics and **evidence-grounded Hybrid RAG copilot** built on **4,715 real CFPB Consumer Complaints** across 6 financial product categories and 611 institutions. It pairs classical NLP & calibrated ML with **DuckDB SQL + BM25 + Dense Vector (`BAAI/bge-small-en-v1.5` ONNX) Reciprocal Rank Fusion**, automated **citation & numeric grounding verification**, and a **paired-bootstrap retrieval ablation suite**.

---

## Architecture

```mermaid
flowchart LR
    A["Real CFPB Complaints (4,715 rows, 6 products) / Custom CSV Upload"] --> B["NLP Pipeline (Sentiment, Aspect Tags, Churn Intent, c-TF-IDF Topics)"]
    A --> C["Calibrated Escalation Model (TF-IDF + L2 LogReg)"]
    B --> D["DuckDB SQL Store + BM25Okapi + Dense ONNX Vectors (bge-small-en-v1.5)"]
    C --> D
    D --> E["Hybrid RRF + Metadata Reranker + Exact SQL Aggregations"]
    E --> F["LLM Synthesizer (Gemini / OpenAI / Ollama / Deterministic Fallback)"]
    F --> G["Citation & Numeric Grounding Verifier (+ Auto-Repair Retry)"]
    G --> H["FastAPI REST API + 6-Tab Streamlit Dashboard"]
    D --> I["24-Query Retrieval Ablation & Paired Bootstrap Eval Suite"]
```

---

## Verified Benchmark Results (Real CFPB Corpus)

### 1. Corpus & NLP Analytics Snapshot (`data/sample/complaints_enriched.parquet`)
Sourced from the public-domain CFPB Consumer Complaint Database mirror (`Mouwiya/cfpb-consumer-complaints`, 6 time-spaced shards spanning **2015-03-19 to 2023-03-11**):
- **4,715 complaints** with full consumer narratives across **6 products** (`Checking / Savings`, `Credit Card`, `Credit Reporting`, `Debt Collection`, `Mortgage`, `Money Transfer / Payments`) and **611 companies**
- **11 discovered topics** via TF-IDF + TruncatedSVD + KMeans + **c-TF-IDF labeling** (cosine silhouette = `0.1509`)
- **Explicit churn / legal escalation intent:** **`10.73%`** overall — highest in *Identity Theft / FCRA Credit Reporting* (`23.46%`, `+4.31 pp` rising share) and *PayPal / Money / Email* (`18.95%`), lowest in *Mortgage* (`3.62%` — high switching friction)
- **Cloud-ready snapshot:** `data/sample/` ships compressed (`4.28 MB` Parquet + `6.91 MB` cached ONNX embeddings) for zero-network cold starts

### 2. Calibrated Relief-Outcome Classifier (`relief_granted` target, zero text leakage)
- **Model:** `TF-IDF (1–2 gram) + L2 LogisticRegression` (`n_train = 3,677`, `n_test = 1,038`, positive rate = `20.4%`)
- **ROC-AUC:** **`0.7040`** | **PR-AUC:** **`0.3538`** (vs `0.2040` baseline) | **Brier Score:** **`0.1496`**
- **Calibration reliability:** Mean bin gap **`< 4 pp`** across 8 quantile bins (e.g., pred `0.206` → obs `0.208`, pred `0.406` → obs `0.408`)
- **Top positive terms:** `paypal`, `fee`, `card`, `credit`, `venmo`, `credit card`, `charged` | **Top negative terms:** `mortgage`, `chime`, `collection`, `debt`, `escrow`

### 3. Hybrid RAG Retrieval Ablation (`24` metadata-grounded queries, `4,715` docs)
Dense backend: **`fastembed:BAAI/bge-small-en-v1.5`** (quantized ONNX, no PyTorch required).

| Retrieval Mode | Hit@3 | Hit@5 | Recall@5 | MRR | nDCG@5 | Avg Latency | p95 Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BM25 Only** | `1.0000` | `1.0000` | `0.6917` | `0.8264` | `0.6970` | `120.8 ms` | `145.1 ms` |
| **Dense Only (`bge-small`)** | `0.8333` | `0.9167` | `0.5750` | `0.6715` | `0.5630` | `116.1 ms` | `142.0 ms` |
| **Hybrid RRF + Rerank** | `0.8750` | `0.9583` | `0.6750` | `0.8108` | `0.6782` | `149.8 ms` | `164.0 ms` |

**Paired Bootstrap Significance Tests (`2,000` resamples):**
- **Hybrid vs Dense (`bge-small-en-v1.5`):** **Statistically significant wins** on `MRR` (**`+0.1392`**, `p = 0.0195`), `nDCG@5` (**`+0.1152`**, `p = 0.0030`), and `Recall@5` (**`+0.1000`**, `p = 0.0125`).
- **Hybrid vs BM25:** Statistically indistinguishable (`MRR Δ = -0.0156`, `p = 0.8420`). On keyword-anchored issue queries BM25 is already strong; we report equal `1:1` RRF honestly without overfitting weights to the test set.

### 4. End-to-End Grounding Audit (with live Gemini synthesis + deterministic fallback)
- **Audit Pass Rate:** **`100.0%`** (`8/8` sampled eval queries)
- **Citation Precision:** **`100.0%`** (zero hallucinated `[CFPB-...]` IDs)
- **Numeric Grounding Rate:** **`100.0%`** (every signed number/percentage verified against canonical DuckDB stats)
- **Extractive Faithfulness Proxy:** **`59.3%`** (measures lexical overlap between LLM prose and retrieved narratives/metadata)

> **Retrieval Evaluation Caveat:** The retrieval benchmark contains only **24 metadata-grounded queries**, many of which share lexical cues with the complaint narratives. That makes the test set small and potentially too easy (favoring BM25 keyword matching and limiting statistical power), so results should be treated as a directional sanity check rather than a definitive ranking of retrieval methods.
>
> **Honest Sampling Caveat:** Because the 6 HF shards capture uneven historical snapshots with gaps between shards, raw-count monthly spike alerts in `spikes.json` are sensitive to shard density (e.g., `2023-02` / `2023-03` sit inside denser windows). For continuous production feeds, switch spike detection to uniform monthly windows or topic-share deltas.

---

## Key Capabilities

1. **NLP & Churn Analytics Pipeline ([`src/voiceofchurn/nlp/`](src/voiceofchurn/nlp/))**
   - Domain-tuned sentiment polarity with negation handling, 10-aspect taxonomy tagging, and transparent churn/legal-escalation intent detection.
   - Auto-selected KMeans clustering (silhouette-guided `k`) on TF-IDF + SVD embeddings with **c-TF-IDF keyword labels** and 2D scatter coordinates.
   - Honest metadata-outcome ML classifier (`relief_granted`) with ROC-AUC, PR-AUC, Brier score, and reliability curve.
   - Monthly trend aggregation and regularized z-score emerging-issue spike alerts.

2. **Hybrid SQL + BM25 + Vector RAG Copilot ([`src/voiceofchurn/rag/`](src/voiceofchurn/rag/))**
   - **Auto-routed SQL filters:** Parses product, company, and churn-intent cues straight from analyst questions into exact **DuckDB** queries.
   - **Hybrid Retrieval:** `BM25Okapi` + quantized ONNX **`BAAI/bge-small-en-v1.5`** (automatic LSA fallback on low-RAM environments) merged via **Reciprocal Rank Fusion (RRF)** and metadata/coverage reranking.
   - **Automated Grounding Guardrail:** Verifies every `[CFPB-<id>]` inline citation and every signed numeric claim against canonical DuckDB SQL stats, triggering an automatic repair retry (or deterministic fallback) if any claim fails.
   - **Multi-provider LLM support:** Google Gemini (`responseSchema`), OpenAI-compatible APIs, local Ollama, or **zero-key deterministic grounded synthesizer**.

3. **Production Engineering Stack**
   - **FastAPI** REST API ([`src/voiceofchurn/api/main.py`](src/voiceofchurn/api/main.py)): `/health`, `/overview`, `/topics`, `/trends`, `/spikes`, `/benchmark`, `/search`, `/ask`, `/eval`, `/upload`.
   - **6-Tab Streamlit Dashboard** ([`src/voiceofchurn/ui/app.py`](src/voiceofchurn/ui/app.py)): Overview, Topics & Cluster Map, Escalation Model & Spikes, Hybrid RAG Copilot, RAG Eval & Ablations, and **Custom Reviews CSV Upload**.
   - **Docker Compose** ([`docker-compose.yml`](docker-compose.yml)), **Render Blueprint** ([`render.yaml`](render.yaml)), **Streamlit Cloud entrypoint** ([`streamlit_app.py`](streamlit_app.py)), and **GitHub Actions CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

---

## Project Structure

```text
VoiceOfChurn/
├── .github/workflows/ci.yml      # Pytest + Docker build CI
├── Dockerfile                    # Lean Python 3.12 container (no PyTorch bloat)
├── docker-compose.yml            # FastAPI (:8000) + Streamlit (:8501)
├── render.yaml                   # Render Docker Blueprint
├── streamlit_app.py              # Streamlit Community Cloud entrypoint
├── DEPLOY.md                     # Step-by-step cloud deployment checklist
├── data/sample/                  # Committed ~11 MB snapshot for instant cold start
├── scripts/
│   ├── build_dataset.py          # Fetch real CFPB shards & run NLP pipeline
│   └── run_eval.py               # Run BM25 vs Dense vs Hybrid RRF ablation
├── src/voiceofchurn/
│   ├── data/                     # HF CFPB loader, redaction cleaner, messy CSV ingest
│   ├── nlp/                      # Sentiment, churn intent, calibrated ML, topics, spikes
│   ├── rag/                      # DuckDB+BM25+ONNX store, copilot, verifier, eval suite
│   ├── api/                      # FastAPI endpoints
│   └── ui/                       # 6-tab Streamlit dashboard
└── tests/                        # 13 unit, grounding-verifier, and API integration tests
```

---

## Quickstart

### 1. Run Locally (Python 3.12)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps --no-build-isolation -e .

# Run full test suite (13 tests)
pytest -v

# Launch interactive Streamlit dashboard (uses committed data/sample/ immediately!)
streamlit run streamlit_app.py

# Or launch FastAPI backend
uvicorn voiceofchurn.api.main:app --reload --port 8000
```

### 2. Rebuild Dataset & Re-run Evaluations
```powershell
# Optional: copy .env.example to .env and add GEMINI_API_KEY
python scripts/build_dataset.py --per-product 800 --source hf
python scripts/run_eval.py --embedding-backend auto
```

### 3. Docker Compose
```bash
docker compose up -d --build
```
- **Streamlit UI:** `http://localhost:8501`
- **FastAPI Docs:** `http://localhost:8000/docs`

---

## Deployment

See [DEPLOY.md](DEPLOY.md) for the exact step-by-step checklist to push to GitHub and deploy to **Streamlit Community Cloud** (free, zero cold-start latency using `data/sample/`) and **Render** (`render.yaml`, Docker Blueprint with `VOICEOFCHURN_EMBEDDING_BACKEND=lsa` for 512 MB RAM safety).
