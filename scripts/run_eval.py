"""Run reproducible Hybrid RAG retrieval ablation & grounding evaluation."""

from __future__ import annotations

import argparse
import logging
import shutil

from voiceofchurn.config import settings
from voiceofchurn.service import VoiceOfChurnService

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VoiceOfChurn RAG & retrieval evaluation suite")
    parser.add_argument("--embedding-backend", type=str, default="auto", choices=["auto", "fastembed", "lsa"])
    parser.add_argument("--copy-sample", action="store_true", default=True)
    args = parser.parse_args()

    svc = VoiceOfChurnService(embedding_backend=args.embedding_backend)
    svc.load()
    logger.info("Loaded corpus (%d docs) with dense backend=%s", len(svc.bundle.df), svc.store.backend_name)

    report = svc.run_eval()
    out_path = settings.processed_dir / "rag_eval.json"
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Saved evaluation report to %s", out_path)

    if args.copy_sample:
        settings.sample_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, settings.sample_dir / "rag_eval.json")
        # Also copy cached embeddings only if compact (<30MB)
        emb_file = settings.processed_dir / "embeddings.npy"
        meta_file = settings.processed_dir / "embedding_meta.json"
        if emb_file.exists() and meta_file.exists() and emb_file.stat().st_size < 30 * 1024 * 1024:
            shutil.copy2(emb_file, settings.sample_dir / "embeddings.npy")
            shutil.copy2(meta_file, settings.sample_dir / "embedding_meta.json")
            logger.info("Copied compact embedding cache (%.2f MB) to %s", emb_file.stat().st_size / 1e6, settings.sample_dir)

    print("\n=== RETRIEVAL ABLATION RESULTS ===")
    print(f"Dataset: {report.dataset_name} | Docs: {report.n_corpus_docs} | Queries: {report.n_eval_queries} | Backend: {report.embedding_backend}")
    for m in report.modes:
        print(
            f"  {m.mode:6s} | Hit@3={m.hit_at_3:.4f} | Hit@5={m.hit_at_5:.4f} | "
            f"Recall@5={m.recall_at_5:.4f} | MRR={m.mrr:.4f} | nDCG@5={m.ndcg_at_5:.4f} | "
            f"avg={m.avg_latency_ms:.1f}ms | p95={m.p95_latency_ms:.1f}ms"
        )
    print("\n=== PAIRED BOOTSTRAP SIGNIFICANCE (hybrid vs baselines) ===")
    for s in report.significance_tests:
        print(
            f"  {s.metric:9s} | hybrid vs {s.baseline_mode:5s} | delta={s.mean_delta:+.4f} "
            f"[{s.ci_lower:+.4f}, {s.ci_upper:+.4f}] | p={s.p_value:.4f} | sig={s.is_significant}"
        )
    print(
        f"\n=== GROUNDING AUDIT ===\n"
        f"  Audit Pass Rate: {report.citation_audit_pass_rate * 100:.1f}% | "
        f"Citation Precision: {report.avg_citation_precision * 100:.1f}% | "
        f"Numeric Grounding: {report.avg_numeric_grounding_rate * 100:.1f}% | "
        f"Faithfulness Proxy: {report.avg_faithfulness_proxy * 100:.1f}%"
    )


if __name__ == "__main__":
    main()
