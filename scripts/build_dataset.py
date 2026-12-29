"""Fetch real CFPB Consumer Complaints and build all processed VoiceOfChurn artifacts."""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

from voiceofchurn.config import settings
from voiceofchurn.data.fetch_cfpb import fetch_cfpb_complaints, save_cfpb_parquet
from voiceofchurn.nlp.pipeline import run_nlp_pipeline, save_pipeline_bundle

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build real CFPB dataset & NLP artifacts for VoiceOfChurn")
    parser.add_argument("--per-product", type=int, default=800, help="Complaints to sample per product category")
    parser.add_argument("--source", type=str, default="hf", choices=["hf", "api"], help="Public data source")
    parser.add_argument("--date-min", type=str, default="2024-01-01", help="Earliest date_received for API mode (YYYY-MM-DD)")
    parser.add_argument("--date-max", type=str, default="2025-12-31", help="Latest date_received for API mode (YYYY-MM-DD)")
    parser.add_argument("--clusters", type=int, default=None, help="Override cluster count (default: auto silhouette)")
    parser.add_argument("--skip-fetch", action="store_true", help="Reuse data/raw/cfpb_raw.parquet if present")
    parser.add_argument("--copy-sample", action="store_true", default=True, help="Copy compact artifacts to data/sample/ for cloud cold starts")
    args = parser.parse_args()

    raw_path = settings.raw_dir / "cfpb_raw.parquet"
    if args.skip_fetch and raw_path.exists():
        import pandas as pd

        logger.info("Reusing existing raw parquet: %s", raw_path)
        df_raw = pd.read_parquet(raw_path)
    else:
        logger.info("Fetching real CFPB complaints (%d per product, %s..%s)...", args.per_product, args.date_min, args.date_max)
        df_raw = fetch_cfpb_complaints(
            target_per_product=args.per_product,
            date_received_min=args.date_min,
            date_received_max=args.date_max,
            source=args.source,
            cache_dir=settings.raw_dir / "hf_shards",
        )
        save_cfpb_parquet(df_raw, raw_path)
        logger.info("Saved %d real CFPB complaints to %s", len(df_raw), raw_path)

    logger.info("Running NLP pipeline (sentiment, churn intent, calibrated ML model, topic clustering, spikes)...")
    bundle = run_nlp_pipeline(
        df_raw,
        dataset_name="CFPB Consumer Complaints",
        n_clusters=args.clusters,
        train_model=True,
    )
    save_pipeline_bundle(bundle, settings.processed_dir)
    logger.info("Saved processed artifacts to %s", settings.processed_dir)

    if args.copy_sample:
        sample_dir: Path = settings.sample_dir
        sample_dir.mkdir(parents=True, exist_ok=True)
        for fname in (
            "complaints_enriched.parquet",
            "overview.json",
            "topics.json",
            "trends.json",
            "spikes.json",
            "model_benchmark.json",
        ):
            src = settings.processed_dir / fname
            if src.exists():
                shutil.copy2(src, sample_dir / fname)
        logger.info("Copied cloud-ready snapshot to %s", sample_dir)

    ov = bundle.overview
    logger.info(
        "DONE | rows=%d | products=%d | companies=%d | topics=%d (sil=%.4f) | churn_intent=%.2f%% | spikes=%d",
        ov.total_complaints,
        ov.unique_products,
        ov.unique_companies,
        ov.n_topics,
        ov.silhouette_score,
        ov.churn_intent_rate_pct,
        ov.active_spikes,
    )
    if bundle.model_benchmark:
        bm = bundle.model_benchmark
        logger.info(
            "MODEL | target=%s | ROC-AUC=%.4f | PR-AUC=%.4f | Brier=%.4f",
            bm.target_definition,
            bm.roc_auc,
            bm.pr_auc,
            bm.brier_score,
        )


if __name__ == "__main__":
    main()
