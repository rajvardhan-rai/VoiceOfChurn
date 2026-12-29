# VoiceOfChurn Deployment Checklist

Your repository includes a pre-built, cloud-ready snapshot in `data/sample/` (`~11.2 MB`: `4,715` real CFPB complaints + cached `BAAI/bge-small-en-v1.5` ONNX embeddings + benchmarks), so cloud deployments boot immediately with **zero network downloads** and **zero API keys required**.

## 1. Push to GitHub
1. Create a new empty repository named **`VoiceOfChurn`** on GitHub (do not initialize with README).
2. From `C:\VoiceOfChurn`, run:
   ```powershell
   git remote add origin https://github.com/<your-username>/VoiceOfChurn.git
   git branch -M main
   git push -u origin main
   ```
3. Verify `.github/workflows/ci.yml` passes (`pytest -v` + Docker build).

## 2. Deploy Live UI on Streamlit Community Cloud (Fastest, Free)
1. Go to [https://share.streamlit.io](https://share.streamlit.io) → **New app**.
2. Select `<your-username>/VoiceOfChurn`, branch `main`, main file path **`streamlit_app.py`**.
3. Open **Advanced settings → Secrets** (optional — works zero-key without this!) and add:
   ```toml
   VOICEOFCHURN_LLM_PROVIDER = "auto"
   VOICEOFCHURN_EMBEDDING_BACKEND = "lsa"
   GEMINI_API_KEY = "your-gemini-key"
   GEMINI_MODEL = "gemini-flash-lite-latest"
   ```
   > Tip: Keep `VOICEOFCHURN_EMBEDDING_BACKEND = "lsa"` on free tiers to stay comfortably inside 512–1024 MB RAM, or set `"auto"` on larger instances to use the pre-cached `bge-small-en-v1.5` ONNX embeddings in `data/sample/embeddings.npy`.
4. Click **Deploy**.

## 3. Deploy Full API + UI Stack on Render (`render.yaml`)
1. Go to [https://dashboard.render.com](https://dashboard.render.com) → **New → Blueprint**.
2. Connect `<your-username>/VoiceOfChurn` (Render detects `render.yaml` automatically).
3. Supply `GEMINI_API_KEY` when prompted (or leave blank to run with the deterministic grounded synthesizer).
4. Click **Apply** — deploys both `voiceofchurn-api` (`/health`) and `voiceofchurn-ui` (`/_stcore/health`).

## 4. Local Docker Compose
```powershell
Copy-Item .env.example .env
# Optionally set GEMINI_API_KEY in .env
docker compose up -d --build
```
- UI: `http://localhost:8501`
- API docs: `http://localhost:8000/docs`
