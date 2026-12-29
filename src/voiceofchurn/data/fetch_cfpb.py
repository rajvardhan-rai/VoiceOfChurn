"""Download real CFPB Consumer Complaints with narratives from public Parquet mirrors or API."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from voiceofchurn.data.normalize import clean_narrative, normalize_product_name

logger = logging.getLogger(__name__)

# Sharded public-domain CFPB mirror on Hugging Face (reliable HTTPS, zero auth, fast Parquet)
HF_SHARD_BASE_URL = (
    "https://huggingface.co/datasets/Mouwiya/cfpb-consumer-complaints/resolve/main/data"
)
# Spread shards across recent history (~14-18 months) for genuine multi-month trends & spikes
DEFAULT_HF_SHARDS = (
    "complaints-00054.parquet",
    "complaints-00057.parquet",
    "complaints-00060.parquet",
    "complaints-00062.parquet",
    "complaints-00064.parquet",
    "complaints-00066.parquet",
)

# Canonical 6 consumer-banking product buckets
TARGET_PRODUCTS = (
    "Credit Card",
    "Checking / Savings",
    "Money Transfer / Payments",
    "Debt Collection",
    "Mortgage",
    "Credit Reporting",
)

CFPB_API_URL = "https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/"


def _normalize_hf_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw CFPB Parquet schema to VoiceOfChurn canonical schema."""
    narr_col = "consumer_complaint_narrative"
    if narr_col not in df.columns:
        raise ValueError(f"Expected column '{narr_col}' not found in shard: {df.columns.tolist()}")

    mask = df[narr_col].notna() & (df[narr_col].astype(str).str.len() >= 45)
    sub = df.loc[mask].copy()
    if sub.empty:
        return pd.DataFrame()

    out = pd.DataFrame()
    out["complaint_id"] = sub["complaint_id"].astype(str)
    out["date_received"] = pd.to_datetime(sub["date_received"], errors="coerce").dt.strftime("%Y-%m-%d")
    out["product_raw"] = sub["product"].fillna("Unknown").astype(str)
    out["product"] = out["product_raw"].map(normalize_product_name)
    out["sub_product"] = sub.get("sub_product", pd.Series(["Unknown"] * len(sub))).fillna("Unknown").astype(str)
    out["issue"] = sub.get("issue", pd.Series(["Unknown"] * len(sub))).fillna("Unknown").astype(str)
    out["sub_issue"] = sub.get("sub_issue", pd.Series(["Unknown"] * len(sub))).fillna("Unknown").astype(str)
    out["company"] = sub.get("company", pd.Series(["Unknown"] * len(sub))).fillna("Unknown").astype(str)
    out["state"] = sub.get("state", pd.Series(["NA"] * len(sub))).fillna("NA").astype(str)
    resp_col = "company_response_to_consumer" if "company_response_to_consumer" in sub.columns else "company_response"
    out["company_response"] = sub[resp_col].fillna("Unknown").astype(str) if resp_col in sub.columns else "Unknown"
    timely_raw = sub["timely_response"].fillna("Yes").astype(str).str.lower() if "timely_response" in sub.columns else pd.Series(["yes"] * len(sub))
    out["timely_response"] = timely_raw != "no"
    out["consumer_disputed"] = None
    out["narrative"] = sub[narr_col].astype(str).str.strip()
    out["narrative_clean"] = out["narrative"].map(clean_narrative)

    out = out[out["date_received"].notna() & (out["narrative_clean"].str.len() >= 45)].copy()
    return out


def fetch_cfpb_from_hf(
    target_per_product: int = 800,
    shards: tuple[str, ...] = DEFAULT_HF_SHARDS,
    cache_dir: Path | None = None,
    seed: int = 42,
    timeout: int = 90,
) -> pd.DataFrame:
    """Stream compact public CFPB Parquet shards from Hugging Face and build a stratified sample."""
    cache_dir = cache_dir or Path("data/raw/hf_shards")
    cache_dir.mkdir(parents=True, exist_ok=True)
    per_shard_quota = max(30, (target_per_product + len(shards) - 1) // len(shards))

    collected: list[pd.DataFrame] = []
    session = requests.Session()
    session.headers.update({"User-Agent": "VoiceOfChurn/0.1 (public-dataset-pipeline)"})

    for shard_name in shards:
        local_path = cache_dir / shard_name
        if not local_path.exists():
            url = f"{HF_SHARD_BASE_URL}/{shard_name}"
            logger.info("Downloading public CFPB shard: %s", shard_name)
            with session.get(url, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                with open(local_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
        else:
            logger.info("Using cached CFPB shard: %s", shard_name)

        raw = pd.read_parquet(local_path)
        norm = _normalize_hf_frame(raw)
        if norm.empty:
            continue

        # Keep balanced slice across the 6 target financial products inside each time shard
        norm = norm[norm["product"].isin(TARGET_PRODUCTS)]
        parts: list[pd.DataFrame] = []
        for prod in TARGET_PRODUCTS:
            grp = norm[norm["product"] == prod]
            if grp.empty:
                continue
            n_take = min(len(grp), per_shard_quota)
            parts.append(grp.sample(n=n_take, random_state=seed))
        if parts:
            shard_sample = pd.concat(parts, ignore_index=True)
            logger.info(
                "Sampled %d complaints from %s (%s .. %s)",
                len(shard_sample),
                shard_name,
                shard_sample["date_received"].min(),
                shard_sample["date_received"].max(),
            )
            collected.append(shard_sample)

    if not collected:
        raise RuntimeError("No complaints collected from Hugging Face CFPB shards.")

    df = pd.concat(collected, ignore_index=True).drop_duplicates(subset=["complaint_id"])
    # Cap each product at target_per_product while keeping uniform temporal spread
    final_parts: list[pd.DataFrame] = []
    for prod in TARGET_PRODUCTS:
        grp = df[df["product"] == prod]
        if grp.empty:
            continue
        if len(grp) > target_per_product:
            grp = grp.sample(n=target_per_product, random_state=seed)
        final_parts.append(grp)

    out = pd.concat(final_parts, ignore_index=True).sort_values("date_received").reset_index(drop=True)
    return out


def fetch_cfpb_complaints(
    target_per_product: int = 800,
    date_received_min: str = "2024-01-01",
    date_received_max: str = "2025-12-31",
    products: list[str] | None = None,
    source: str = "hf",
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """Unified CFPB loader defaulting to the reliable public Hugging Face Parquet mirror."""
    if source == "hf":
        return fetch_cfpb_from_hf(target_per_product=target_per_product, cache_dir=cache_dir)

    # Optional direct CFPB Search API fallback
    prod_list = products or [
        "Credit card",
        "Checking or savings account",
        "Money transfer, virtual currency, or money service",
        "Debt collection",
        "Mortgage",
        "Credit reporting or other personal consumer reports",
    ]
    session = requests.Session()
    session.headers.update({"User-Agent": "VoiceOfChurn/0.1 (research-analytics)"})
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for product in prod_list:
        params = {
            "has_narrative": "true",
            "product": product,
            "date_received_min": date_received_min,
            "date_received_max": date_received_max,
            "sort": "created_date_desc",
            "size": min(target_per_product, 500),
            "no_aggs": "true",
        }
        resp = session.get(CFPB_API_URL, params=params, timeout=30)
        resp.raise_for_status()
        for hit in resp.json().get("hits", {}).get("hits", []):
            src = hit.get("_source", {})
            narr = str(src.get("complaint_what_happened") or "").strip()
            cid = str(src.get("complaint_id") or "")
            if not cid or cid in seen_ids or len(narr) < 45:
                continue
            seen_ids.add(cid)
            rows.append(
                {
                    "complaint_id": cid,
                    "date_received": str(src.get("date_received") or "")[:10],
                    "product_raw": str(src.get("product") or "Unknown"),
                    "product": normalize_product_name(src.get("product")),
                    "sub_product": str(src.get("sub_product") or "Unknown"),
                    "issue": str(src.get("issue") or "Unknown"),
                    "sub_issue": str(src.get("sub_issue") or "Unknown"),
                    "company": str(src.get("company") or "Unknown"),
                    "state": str(src.get("state") or "NA"),
                    "company_response": str(src.get("company_response") or "Unknown"),
                    "timely_response": str(src.get("timely") or "Yes").lower() != "no",
                    "consumer_disputed": None,
                    "narrative": narr,
                    "narrative_clean": clean_narrative(narr),
                }
            )
        time.sleep(0.25)
    return pd.DataFrame(rows).sort_values("date_received").reset_index(drop=True)


def save_cfpb_parquet(df: pd.DataFrame, output_path: Path) -> Path:
    """Persist normalized CFPB DataFrame as compact ZSTD Parquet."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False, compression="zstd")
    return output_path
