"""Full-data (100% up to `cutoff_date`) causal feature & derived-cache builder for production deployment.

Strictly isolated from research/validation caches (`data/v2_full/deployment/`):
  1. Requires explicit `allow_full_data_deployment=True` opt-in before reading unsplit raw ERP data.
  2. Parses 100% of paid sellable merchandise (`ПРОДАЖА + ТОВАР`) strictly `< cutoff_date`
     (default `max_purchase_date + 1 day`, e.g., `2026-11-21` for `2023-01-03 .. 2026-11-20`),
     exporting `cleaned_full_purchases.csv` and `commercial_full_events.parquet` under
     `data/v2_full/deployment/interim/`.
  3. Runs delta-only `BAAI/bge-m3` company text encoding (reusing any existing dev/prior parquet
     vectors and encoding ONLY newly added customers) and builds the full `base_name` universe,
     vocabs, and static formulation representations (`trained_base_names == num_base_names`).
  4. Builds strictly causal (`< query_day`) `pos_full` and 1:1 `uniform_calendar` `neg_full`
     feature memmaps (`cand_38`, `extra_cand_5`, `replenishment_timing`, `multi_horizon_targets`,
     `span_replenishment_v1`), recomputing full-data EB `gap_priors` (`cust_log_std_prior`,
     `item_log_std_prior`) and exact full-data `neg_keep_rate` / `bayes_logit_shift_1d`.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import math
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from recommender.artifacts import atomic_json, file_digest, json_digest
from recommender.catalogue import RollingCandidatePool, select_sellable_products
from recommender.data import HISTORY_COLUMNS, aggregate_purchases, validate_purchases
from recommender.experiments.roadmap_v2.dated_baskets import (
    DatedBasket,
    aligned_commercial_events,
    basket_cases,
    first_observed_pack_indices,
)
from recommender.experiments.roadmap_v2.native_base_name import (
    CANDIDATE_38_FEATURE_NAMES,
    CUSTOMER_DYNAMIC_11_FEATURE_NAMES,
    NativeBaseNameFeatureEngine,
    build_base_name_static_representations,
    observed_pack_ids,
    representative_attr_ids,
)
from recommender.experiments.roadmap_v2.stage5_base_entity import (
    build_base_name_sequences,
    build_base_name_universe,
)
from recommender.experiments.static_enrichment.metadata import (
    load_enriched_catalogue,
    load_enriched_companies,
)
from recommender.experiments.v2_full.cache_persistence import publish_archive, read_manifest, restore_archive
from recommender.experiments.v2_full.evaluate_v2_full_test import stream_read_xlsx_all_commercial
from recommender.experiments.v2_full.extra_features import (
    NUM_EXTRA_CAND_FEATURES,
    compute_extra_cand_5_arrays,
)
from recommender.experiments.v2_full.multi_horizon import build_split_multi_horizon_targets
from recommender.experiments.v2_full.negative_dates import sample_uniform_calendar_negative_dates
from recommender.experiments.v2_full.prepare_v2_full import fit_train_only_vocabs
from recommender.experiments.v2_full.replenishment_timing import (
    compute_replenishment_timing_arrays,
    compute_train_only_replenishment_priors,
    convert_purchases_to_canonical_volume,
)
from recommender.experiments.v2_full.span_replenishment import (
    SPAN_REPLENISHMENT_CACHE_VERSION as SPAN_REPLENISHMENT_SCHEMA_VERSION,
    compute_span_replenishment_arrays,
)
from recommender.familiarity import ATTRIBUTE_COLUMNS, FamiliarityStore
from recommender.preparation import export_purchases
from recommender.scope import actual_purchase_mask
from recommender.sequences import DAYS_PER_YEAR, PURCHASE_DATE_ORIGIN
from recommender.shared_data import atomic_torch_save
from recommender.text import get_company_text, load_cached_embeddings, load_text_encoder
from recommender.train_retriever import build_customer_metadata

from .config import (
    DEPLOYMENT_INTERIM_ROOT,
    DEPLOYMENT_PREPARED_ROOT,
    DEV_COMPANY_TEXT_PARQUET_PATH,
    FULL_BN_STATIC_CACHE_NAME,
    FULL_CLEANED_PURCHASES_NAME,
    FULL_COMMERCIAL_PARQUET_NAME,
    FULL_COMPANY_TEXT_PARQUET_NAME,
    RAW_CUSTOMERS_PATH,
    RAW_ITEMS_PATH,
    RAW_WORKBOOK_PATH,
    SEED,
    SEQ_QTY_CAP_CANONICAL,
    VOLUME_UNITS_VERSION,
)

DEPLOYMENT_PREP_SCHEMA_VERSION = "v2_full_deployment_prep_v1"

PREPARED_CORE_FILES: Tuple[str, ...] = (
    "shared_meta.pt",
    "pos_full_meta.pt",
    "neg_full_meta.pt",
    "pos_full_cand_38.npy",
    "neg_full_cand_38.npy",
    "pos_full_extra_cand_5.npy",
    "neg_full_extra_cand_5.npy",
    "pos_full_cust_timing_4.pt",
    "neg_full_cust_timing_4.pt",
    "pos_full_item_timing_2.npy",
    "neg_full_item_timing_2.npy",
    "gap_priors.pt",
    "pos_full_mh.pt",
    "neg_full_mh.pt",
    "span_replenishment_full.pt",
)


@dataclass
class FullDeploymentDataset:
    """Loaded full-data prepared dataset ready for `train_deployment_model`."""

    prepared_root: Path
    manifest: Dict[str, Any]
    shared_meta: Dict[str, Any]
    pos_meta: Dict[str, Any]
    neg_meta: Dict[str, Any]
    pos_cand38: np.ndarray
    neg_cand38: np.ndarray
    pos_extra5: np.ndarray
    neg_extra5: np.ndarray
    pos_cust_timing4: torch.Tensor
    neg_cust_timing4: torch.Tensor
    pos_item_timing2: np.ndarray
    neg_item_timing2: np.ndarray
    gap_priors: Dict[str, Any]
    multi_horizon_data: Dict[str, Dict[str, Any]]
    span_replenishment_data: Dict[str, Dict[str, Any]]
    train_neg_keep_rate: float
    bayes_logit_shift_1d: float


def _require_deployment_opt_in(allow_full_data_deployment: bool) -> None:
    if not bool(allow_full_data_deployment):
        raise PermissionError(
            "Full-data deployment training touches >= TEST_START_V2 records and requires explicit "
            "`allow_full_data_deployment=True` (CLI flag `--allow-full-data-deployment`)."
        )


def _validate_full_split_causality(
    split_payload: Mapping[str, Any],
    *,
    cutoff_ts: pd.Timestamp,
    is_negative: bool,
) -> None:
    """Strict point-in-time causality checks for a full-data deployment split (< cutoff_ts)."""
    days = split_payload["prediction_days"].numpy()
    if not np.isfinite(days).all() or not np.array_equal(days, np.floor(days)):
        raise ValueError("Prediction days must be finite integer calendar days.")
    dates = pd.to_datetime(PURCHASE_DATE_ORIGIN) + pd.to_timedelta(days, unit="D")
    if bool((dates >= cutoff_ts).any()):
        raise ValueError(f"Full split contains query date >= cutoff_date ({cutoff_ts.date()}).")
    pairs = list(zip(split_payload["customer_ids"], days.astype(int), strict=True))
    if len(pairs) != len(set(pairs)):
        raise ValueError("Duplicate (customer_id, prediction_day) detected in full split.")

    valid = split_payload["attention_mask"].bool()
    ev_days = (split_payload["seq_purchase_dates"] * DAYS_PER_YEAR).round()
    if bool((valid & (ev_days >= split_payload["prediction_days"][:, None])).any()):
        raise ValueError("History sequence contains a same-day or future purchase event!")

    first = split_payload["first_observed"].bool()
    if bool((first & valid.any(dim=1)).any()):
        raise ValueError("First-observed basket unexpectedly contains prior purchase history.")

    target = split_payload["target_bn"].bool()
    new_t = split_payload["new_target_bn"].bool()
    allowed = split_payload["allowed_bn"].bool()
    unseen = split_payload["unseen_bn"].bool()
    if is_negative:
        if bool(target.any()) or bool(new_t.any()):
            raise ValueError("Negative-date split unexpectedly contains positive targets.")
        if bool(first.any()):
            raise ValueError("Negative-date split unexpectedly contains first-observed rows.")
    else:
        if not bool(torch.equal(target & unseen, new_t & allowed)):
            raise ValueError("Target novelty and eligible unseen masks disagree.")
        if bool((first[:, None] & (target ^ new_t)).any()):
            raise ValueError("First-observed basket repeat labels disagree with empty history.")


def build_or_load_full_cleaned_and_commercial(
    catalogue: pd.DataFrame,
    *,
    allow_full_data_deployment: bool,
    workbook_path: Path = RAW_WORKBOOK_PATH,
    interim_root: Path = DEPLOYMENT_INTERIM_ROOT,
    cleaned_csv_path: Optional[Path] = None,
    commercial_parquet_path: Optional[Path] = None,
    cutoff_date: Optional[str | pd.Timestamp] = None,
    force_reparse: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, Dict[str, Optional[str]]]:
    """Build or reuse 100% full-data cleaned purchases & commercial events strictly `< cutoff_ts`."""
    _require_deployment_opt_in(allow_full_data_deployment)
    interim_root = Path(interim_root)
    interim_root.mkdir(parents=True, exist_ok=True)
    clean_p = Path(cleaned_csv_path) if cleaned_csv_path is not None else (interim_root / FULL_CLEANED_PURCHASES_NAME)
    comm_p = (
        Path(commercial_parquet_path)
        if commercial_parquet_path is not None
        else (interim_root / FULL_COMMERCIAL_PARQUET_NAME)
    )

    if (not force_reparse) and clean_p.is_file() and comm_p.is_file():
        full_p = pd.read_csv(clean_p)
        full_p["purchase_date"] = pd.to_datetime(full_p["purchase_date"], format="mixed").dt.normalize()
        full_p["customer_id"] = full_p["customer_id"].astype(str).str.strip()
        full_p["product_id"] = full_p["product_id"].astype(str).str.strip()
        comm_full = pd.read_parquet(comm_p)
        comm_full["purchase_date"] = pd.to_datetime(comm_full["purchase_date"], format="mixed").dt.normalize()
        if "full_payment_date" in comm_full.columns:
            comm_full["full_payment_date"] = pd.to_datetime(
                comm_full["full_payment_date"], format="mixed", errors="coerce"
            ).dt.normalize()
    else:
        wb_p = Path(workbook_path)
        if not wb_p.is_file():
            raise FileNotFoundError(
                f"Full workbook not found at {wb_p}, and pre-exported {clean_p} / {comm_p} are missing."
            )
        raw = stream_read_xlsx_all_commercial(wb_p)
        sellable_ids = set(select_sellable_products(catalogue)["product_id"].astype(str).str.strip())
        paid_mask = (
            raw["customer_id"].notna()
            & raw["customer_id"].ne("")
            & raw["product_id"].notna()
            & raw["product_id"].ne("")
            & raw["purchase_date"].notna()
            & np.isfinite(raw["quantity"].fillna(np.nan))
            & actual_purchase_mask(raw)
            & raw["product_id"].isin(sellable_ids)
        )
        paid = raw.loc[paid_mask].copy()
        if paid.empty:
            raise ValueError("No paid sellable purchase rows found in raw workbook.")

        paid_core = paid[HISTORY_COLUMNS].copy()
        cleaned_full = aggregate_purchases(paid_core)
        validate_purchases(cleaned_full, paid_core, products=catalogue)
        export_purchases(cleaned_full, clean_p, overwrite=clean_p.is_file())
        print(f"[deploy-prep] Saved {len(cleaned_full):,} full purchases -> {clean_p}", flush=True)

        paid.to_parquet(comm_p, index=False)
        print(f"[deploy-prep] Saved {len(paid):,} full commercial lines -> {comm_p}", flush=True)

        full_p = cleaned_full.copy()
        full_p["purchase_date"] = pd.to_datetime(full_p["purchase_date"], format="mixed").dt.normalize()
        full_p["customer_id"] = full_p["customer_id"].astype(str).str.strip()
        full_p["product_id"] = full_p["product_id"].astype(str).str.strip()
        comm_full = paid

    if full_p.empty:
        raise ValueError("Cleaned full purchases table is empty.")

    if cutoff_date is None:
        cutoff_ts = (full_p["purchase_date"].max() + pd.Timedelta(days=1)).normalize()
    else:
        cutoff_ts = pd.Timestamp(cutoff_date).normalize()

    full_p = full_p.loc[full_p["purchase_date"] < cutoff_ts].copy()
    comm_full = comm_full.loc[comm_full["purchase_date"] < cutoff_ts].copy()
    if "full_payment_date" in comm_full.columns:
        comm_full.loc[comm_full["full_payment_date"] >= cutoff_ts, "full_payment_date"] = pd.NaT

    if full_p.empty:
        raise ValueError(f"No purchases found strictly < cutoff_date={cutoff_ts.date()}.")

    hashes = {
        "cleaned_full_csv": file_digest(clean_p) if clean_p.is_file() else None,
        "commercial_full_parquet": file_digest(comm_p) if comm_p.is_file() else None,
    }
    return full_p, comm_full, cutoff_ts, hashes


def ensure_full_company_text_embeddings(
    companies: pd.DataFrame,
    *,
    out_parquet_path: Path,
    seed_parquet_path: Optional[Path] = DEV_COMPANY_TEXT_PARQUET_PATH,
    encoder_loader: Callable[[], Any] = load_text_encoder,
) -> Dict[str, np.ndarray]:
    """Delta-only BGE-M3 company text encoding: reuses cached vectors and encodes ONLY new customers."""
    cached: Dict[str, np.ndarray] = {}
    for candidate in (seed_parquet_path, out_parquet_path):
        if candidate is not None and Path(candidate).is_file():
            loaded = load_cached_embeddings(Path(candidate), "customer_id")
            cached.update(loaded)

    cids = companies["customer_id"].astype(str).str.strip().tolist()
    missing_rows: List[Tuple[str, pd.Series]] = []
    seen_missing: set[str] = set()
    for cid, (_, row) in zip(cids, companies.iterrows(), strict=True):
        if cid not in cached and cid not in seen_missing:
            seen_missing.add(cid)
            missing_rows.append((cid, row))

    if missing_rows:
        miss_cids = [cid for cid, _ in missing_rows]
        miss_texts = [get_company_text(row, include_region=True) for _, row in missing_rows]
        print(
            f"[deploy-prep] Delta-encoding {len(miss_cids):,} new company profiles with BAAI/bge-m3 "
            f"(reusing {len(cached):,} cached)...",
            flush=True,
        )
        t0 = time.perf_counter()
        encoder = encoder_loader()
        embs = encoder.encode(miss_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        embs = np.asarray(embs, dtype=np.float32)
        for i, cid in enumerate(miss_cids):
            cached[cid] = embs[i]
        print(f"[deploy-prep] Delta-encoded {len(miss_cids):,} companies in {time.perf_counter() - t0:.1f}s.", flush=True)

    # Persist unified deployment company text parquet if new rows were added or file does not yet exist
    if missing_rows or not out_parquet_path.is_file():
        unique_cids = sorted(set(cids))
        out_df = pd.DataFrame(
            {
                "customer_id": unique_cids,
                "embedding": [np.asarray(cached[cid], dtype=np.float32).tolist() for cid in unique_cids],
            }
        )
        out_parquet_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_parquet(out_parquet_path, index=False)

    return cached


def _build_split_meta_and_cand38(
    *,
    rows: Sequence[DatedBasket],
    split_label: str,
    is_negative: bool,
    canon_purchases: pd.DataFrame,
    engine: NativeBaseNameFeatureEngine,
    familiarity: FamiliarityStore,
    universe: Mapping[str, Any],
    representatives: pd.DataFrame,
    vocabs: Mapping[str, Mapping[str, int]],
    profiles: Mapping[str, Mapping[str, int]],
    company_texts: Mapping[str, np.ndarray],
    cutoff_ts: pd.Timestamp,
    cand_mm_stage: Path,
    cand_mm_final: Path,
) -> Tuple[Dict[str, Any], str]:
    """Materialize causal sequences, `cand_38` fp16 memmap, `cust_11`, and split metadata."""
    n_rows = len(rows)
    n_bn = int(universe["num_base_names"])
    cids, dates, first, targets, new, allowed, unseen, _, _ = zip(*rows, strict=True)
    days = [(dt - PURCHASE_DATE_ORIGIN).days for dt in dates]

    print(f"[deploy-prep] Building {split_label} sequences ({n_rows:,} rows)...", flush=True)
    sequences = build_base_name_sequences(
        canon_purchases,
        cids,
        days,
        universe,
        representatives,
        vocabs["category_vocab"],
        vocabs["subcategory_vocab"],
        vocabs["business_line_vocab"],
        quantity_log_cap=SEQ_QTY_CAP_CANONICAL,
        allow_heldout_test=True,
        frozen_v5_replay=False,
        test_start=cutoff_ts,
    )
    sequences["sequence"][..., 3:5] = 0.0

    cand_mm = np.lib.format.open_memmap(
        cand_mm_stage,
        mode="w+",
        dtype=np.float16,
        shape=(n_rows, n_bn, len(CANDIDATE_38_FEATURE_NAMES)),
    )
    cust_11 = np.empty((n_rows, len(CUSTOMER_DYNAMIC_11_FEATURE_NAMES)), dtype=np.float32)

    t_feat = time.perf_counter()
    for i, (cid, date) in enumerate(zip(cids, dates, strict=True)):
        c38, cu11 = engine.build_split(cid, date)
        cand_mm[i] = np.clip(c38, -65500.0, 65500.0).astype(np.float16)
        cust_11[i] = cu11
        if (i + 1) % 20000 == 0 or (i + 1) == n_rows:
            cand_mm.flush()
            print(
                f"[deploy-prep] {split_label} features {i + 1:,}/{n_rows:,} ({time.perf_counter() - t_feat:.1f}s)",
                flush=True,
            )
    cand_mm.flush()
    del cand_mm
    cand_sha = file_digest(cand_mm_stage)
    cust_11 = np.nan_to_num(cust_11, nan=0.0, posinf=1.0, neginf=-1.0)

    payload: Dict[str, Any] = {
        "customer_ids": list(cids),
        "prediction_days": torch.tensor(days, dtype=torch.float32),
        "first_observed": torch.tensor(first, dtype=torch.bool),
        "is_negative_date": torch.full((n_rows,), bool(is_negative), dtype=torch.bool),
        "target_bn": torch.from_numpy(np.stack(targets)),
        "new_target_bn": torch.from_numpy(np.stack(new)),
        "allowed_bn": torch.from_numpy(np.stack(allowed)),
        "unseen_bn": torch.from_numpy(np.stack(unseen)),
        "cand_38_path": str(cand_mm_final),
        "cand_38_sha256": cand_sha,
        "feature_names": CANDIDATE_38_FEATURE_NAMES,
        "tabular_features": torch.from_numpy(cust_11),
        "customer_feature_names": CUSTOMER_DYNAMIC_11_FEATURE_NAMES,
        "familiarity_bn": torch.cat(
            [familiarity.batch_features(cids[i : i + 512], dates[i : i + 512]) for i in range(0, n_rows, 512)]
        ),
        "text_embedding": torch.from_numpy(
            np.stack([company_texts.get(cid, np.zeros(1024, np.float32)) for cid in cids])
        ),
        **{
            k: torch.tensor([profiles.get(cid, {}).get(k, 0) for cid in cids], dtype=torch.long)
            for k in ("city_id", "region_id", "industry_id")
        },
        "sales_branch": torch.zeros(n_rows, dtype=torch.long),
        "full_window": torch.tensor(
            [d <= int((cutoff_ts - PURCHASE_DATE_ORIGIN).days) - 60 for d in days], dtype=torch.bool
        ),
        **sequences,
    }
    _validate_full_split_causality(payload, cutoff_ts=cutoff_ts, is_negative=is_negative)
    return payload, cand_sha


def _verified_deployment_manifest(
    prepared_root: Path,
    *,
    expected_identity: str,
) -> Optional[Dict[str, Any]]:
    manifest = read_manifest(prepared_root / "manifest.json")
    if (
        manifest is None
        or manifest.get("schema_version") != DEPLOYMENT_PREP_SCHEMA_VERSION
        or manifest.get("identity") != expected_identity
        or manifest.get("volume_units") != VOLUME_UNITS_VERSION
        or manifest.get("span_schema_version") != SPAN_REPLENISHMENT_SCHEMA_VERSION
    ):
        return None
    output_sha = manifest.get("output_sha256")
    if not isinstance(output_sha, Mapping):
        return None
    try:
        for fname in PREPARED_CORE_FILES:
            fp = prepared_root / fname
            if (not fp.is_file()) or file_digest(fp) != output_sha.get(fname):
                return None
    except (OSError, EOFError, KeyError, TypeError, ValueError, RuntimeError, pickle.UnpicklingError):
        return None
    return manifest


def prepare_full_deployment_dataset(
    *,
    allow_full_data_deployment: bool,
    workbook_path: Path = RAW_WORKBOOK_PATH,
    items_path: Path = RAW_ITEMS_PATH,
    customers_path: Path = RAW_CUSTOMERS_PATH,
    interim_root: Path = DEPLOYMENT_INTERIM_ROOT,
    prepared_root: Path = DEPLOYMENT_PREPARED_ROOT,
    cleaned_csv_path: Optional[Path] = None,
    commercial_parquet_path: Optional[Path] = None,
    seed_company_text_parquet: Optional[Path] = DEV_COMPANY_TEXT_PARQUET_PATH,
    cutoff_date: Optional[str | pd.Timestamp] = None,
    neg_to_pos_ratio: float = 1.0,
    min_pool_size: int = 100,
    seed: int = SEED,
    max_workers: int = 8,
    force: bool = False,
    archive_dir: Optional[Path] = None,
    encoder_loader: Callable[[], Any] = load_text_encoder,
    bn_static_builder: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build & seal 100% full-data deployment caches strictly `< cutoff_date`."""
    _require_deployment_opt_in(allow_full_data_deployment)
    t_all = time.perf_counter()
    interim_root = Path(interim_root)
    prepared_root = Path(prepared_root)
    interim_root.mkdir(parents=True, exist_ok=True)
    prepared_root.mkdir(parents=True, exist_ok=True)

    catalogue = load_enriched_catalogue(Path(items_path), descriptions_path=None)
    full_purchases, comm_full_raw, cutoff_ts, data_hashes = build_or_load_full_cleaned_and_commercial(
        catalogue,
        allow_full_data_deployment=True,
        workbook_path=Path(workbook_path),
        interim_root=interim_root,
        cleaned_csv_path=cleaned_csv_path,
        commercial_parquet_path=commercial_parquet_path,
        cutoff_date=cutoff_date,
        force_reparse=force,
    )
    source_hashes = {
        "items_csv": file_digest(Path(items_path)),
        "customers_csv": file_digest(Path(customers_path)),
        **data_hashes,
    }
    identity = json_digest(
        {
            "schema_version": DEPLOYMENT_PREP_SCHEMA_VERSION,
            "volume_units": VOLUME_UNITS_VERSION,
            "span_schema_version": SPAN_REPLENISHMENT_SCHEMA_VERSION,
            "cutoff_date": str(cutoff_ts),
            "neg_to_pos_ratio": round(float(neg_to_pos_ratio), 6),
            "min_pool_size": int(min_pool_size),
            "seed": int(seed),
            "source_sha256": source_hashes,
        }
    )
    archive_files = (*PREPARED_CORE_FILES, "manifest.json")
    archive_path = (
        Path(archive_dir) / f"deployment_prepared_{identity}.tar.zst" if archive_dir is not None else None
    )

    if not force:
        existing = _verified_deployment_manifest(prepared_root, expected_identity=identity)
        if existing is None and archive_path is not None:
            existing = restore_archive(
                archive_path,
                prepared_root,
                archive_files,
                lambda root: _verified_deployment_manifest(root, expected_identity=identity),
            )
        if existing is not None:
            if archive_path is not None and not archive_path.is_file():
                publish_archive(archive_path, prepared_root, archive_files)
            print(f"[deploy-prep] Reusing verified full deployment dataset at {prepared_root}", flush=True)
            return existing

    companies = load_enriched_companies(Path(customers_path), purchases=full_purchases, minimum_purchases=0)
    company_text_out = interim_root / FULL_COMPANY_TEXT_PARQUET_NAME
    company_texts = ensure_full_company_text_embeddings(
        companies,
        out_parquet_path=company_text_out,
        seed_parquet_path=seed_company_text_parquet,
        encoder_loader=encoder_loader,
    )

    pool = RollingCandidatePool(catalogue, full_purchases)
    allowed_full_pids = observed_pack_ids(pool.first_sales, cutoff_ts)
    assert allowed_full_pids is not None

    product_ids = sorted(full_purchases["product_id"].unique().tolist())
    universe = build_base_name_universe(product_ids, catalogue, full_purchases, train_cutoff=cutoff_ts)
    reps = first_observed_pack_indices(product_ids, universe["bn_to_member_pid_indices"], pool.first_sales)
    n_bn = int(universe["num_base_names"])
    print(
        f"[deploy-prep] Full universe (< {cutoff_ts.date()}): {len(full_purchases):,} paid rows, "
        f"{len(product_ids):,} SKUs -> {n_bn:,} canonical base_names "
        f"({universe['trained_base_names']:,} observed).",
        flush=True,
    )

    vocabs, product_vocabs, product_attr_ids_all = fit_train_only_vocabs(
        full_purchases, companies, catalogue, product_ids, allowed_full_pids
    )
    enrichment = {
        "product_ids": product_ids,
        "product_vocabs": product_vocabs,
        "product_attr_ids": product_attr_ids_all,
        "customer_vocabs": {"sales_branch": {"<NONE>": 0, "<OOV>": 1}},
    }

    observed_catalogue = catalogue.loc[catalogue["product_id"].isin(allowed_full_pids)]
    representatives = catalogue.set_index("product_id").loc[np.asarray(product_ids)[reps]].reset_index()
    representatives = representatives.loc[representatives["product_id"].isin(allowed_full_pids)]

    commercial = aligned_commercial_events(comm_full_raw, full_purchases, test_start=cutoff_ts)
    canon_full_purchases = convert_purchases_to_canonical_volume(full_purchases, catalogue, universe)

    cases, case_counts = basket_cases(
        full_purchases,
        product_ids,
        universe,
        pool,
        train_cutoff=cutoff_ts,
        test_start=cutoff_ts,
    )
    pos_rows = cases["train"]
    if not pos_rows:
        raise ValueError("Full deployment dataset produced zero eligible positive baskets.")
    if cases["val"]:
        raise AssertionError(f"Expected 0 val baskets when cutoff == test_start, found {len(cases['val'])}.")

    neg_cases_map, neg_stats_map = sample_uniform_calendar_negative_dates(
        full_purchases,
        product_ids,
        universe,
        pool,
        positive_cases={"train": pos_rows, "val": []},
        train_cutoff=cutoff_ts,
        test_start=cutoff_ts,
        neg_to_pos_ratio=float(neg_to_pos_ratio),
        min_pool_size=int(min_pool_size),
        seed=int(seed),
        allow_deployment_cutoff=True,
    )
    neg_rows = neg_cases_map["train"]
    neg_stats = neg_stats_map["train"]
    train_neg_keep_rate = float(neg_stats["neg_keep_rate"])
    bayes_logit_shift_1d = float(neg_stats["bayes_logit_shift_1d"])
    print(
        f"[deploy-prep] Full baskets (< {cutoff_ts.date()}): pos={len(pos_rows):,}, "
        f"neg={len(neg_rows):,} (uniform_calendar q_-={train_neg_keep_rate:.6f}, "
        f"bayes_logit_shift_1d={bayes_logit_shift_1d:.4f}, "
        f"excluded={dict(case_counts['train'])})",
        flush=True,
    )

    profiles = build_customer_metadata(companies, vocabs)
    static_fn = build_base_name_static_representations if bn_static_builder is None else bn_static_builder
    bn_static = static_fn(
        universe,
        product_ids,
        catalogue,
        reps,
        allowed_member_pids=allowed_full_pids,
        frozen_v5_specs=False,
        cache_path=interim_root / FULL_BN_STATIC_CACHE_NAME,
    )
    bn_static["attr_ids"] = representative_attr_ids(enrichment, product_ids, reps, allowed_full_pids)

    familiarity = FamiliarityStore(
        full_purchases, observed_catalogue, np.asarray(product_ids)[reps], tuple(ATTRIBUTE_COLUMNS)
    )

    with TemporaryDirectory(dir=prepared_root, prefix=".staging_deploy_prep_") as stage_str:
        stage_dir = Path(stage_str)
        staged_moves: List[Tuple[Path, Path]] = []

        # 1. Positive & Negative cand_38 + metadata (fresh monotonic feature engine per split)
        pos_engine = NativeBaseNameFeatureEngine(
            canon_full_purchases,
            commercial,
            catalogue,
            companies,
            product_ids,
            universe,
            reps,
            allowed_member_pids=allowed_full_pids,
            frozen_v5_replay=False,
            allow_heldout_test=True,
            test_start=cutoff_ts,
        )
        pos_cand_final = prepared_root / "pos_full_cand_38.npy"
        pos_cand_stage = stage_dir / "pos_full_cand_38.npy"
        pos_meta, pos_cand_sha = _build_split_meta_and_cand38(
            rows=pos_rows,
            split_label="pos_full",
            is_negative=False,
            canon_purchases=canon_full_purchases,
            engine=pos_engine,
            familiarity=familiarity,
            universe=universe,
            representatives=representatives,
            vocabs=vocabs,
            profiles=profiles,
            company_texts=company_texts,
            cutoff_ts=cutoff_ts,
            cand_mm_stage=pos_cand_stage,
            cand_mm_final=pos_cand_final,
        )
        del pos_engine
        gc.collect()

        neg_engine = NativeBaseNameFeatureEngine(
            canon_full_purchases,
            commercial,
            catalogue,
            companies,
            product_ids,
            universe,
            reps,
            allowed_member_pids=allowed_full_pids,
            frozen_v5_replay=False,
            allow_heldout_test=True,
            test_start=cutoff_ts,
        )
        neg_cand_final = prepared_root / "neg_full_cand_38.npy"
        neg_cand_stage = stage_dir / "neg_full_cand_38.npy"
        neg_meta, neg_cand_sha = _build_split_meta_and_cand38(
            rows=neg_rows,
            split_label="neg_full",
            is_negative=True,
            canon_purchases=canon_full_purchases,
            engine=neg_engine,
            familiarity=familiarity,
            universe=universe,
            representatives=representatives,
            vocabs=vocabs,
            profiles=profiles,
            company_texts=company_texts,
            cutoff_ts=cutoff_ts,
            cand_mm_stage=neg_cand_stage,
            cand_mm_final=neg_cand_final,
        )
        del neg_engine, familiarity
        gc.collect()

        # 2. Extra 5 candidate features (mgr/region/CF) for pos_full + neg_full
        reg_map = {str(cid): int(profiles.get(cid, {}).get("region_id", 0)) for cid in profiles}
        ind_map = {str(cid): int(profiles.get(cid, {}).get("industry_id", 0)) for cid in profiles}
        pos_e5_stage = stage_dir / "pos_full_extra_cand_5.npy"
        neg_e5_stage = stage_dir / "neg_full_extra_cand_5.npy"
        print("[deploy-prep] Computing extra_cand_5 for pos_full & neg_full...", flush=True)
        compute_extra_cand_5_arrays(
            commercial_events=comm_full_raw,
            universe=universe,
            customer_region_map=reg_map,
            customer_industry_map=ind_map,
            splits={"pos_full": pos_meta, "neg_full": neg_meta},
            out_paths={"pos_full": pos_e5_stage, "neg_full": neg_e5_stage},
            test_start=cutoff_ts,
        )

        # 3. Full-data replenishment priors (< cutoff_ts) + timing arrays (cust_4 + item_4)
        print(f"[deploy-prep] Computing full-data replenishment priors (< {cutoff_ts.date()})...", flush=True)
        gap_priors = compute_train_only_replenishment_priors(
            full_purchases,
            universe,
            catalogue,
            train_cutoff=cutoff_ts,
            allow_deployment_cutoff=True,
        )
        pos_it2_stage = stage_dir / "pos_full_item_timing_2.npy"
        neg_it2_stage = stage_dir / "neg_full_item_timing_2.npy"
        cust_timing = compute_replenishment_timing_arrays(
            dev_purchases=full_purchases,
            catalogue=catalogue,
            universe=universe,
            priors=gap_priors,
            splits={"pos_full": pos_meta, "neg_full": neg_meta},
            item_out_paths={"pos_full": pos_it2_stage, "neg_full": neg_it2_stage},
            test_start=cutoff_ts,
            allow_deployment_cutoff=True,
        )

        # 4. Multi-horizon targets (right-censored cleanly at cutoff_ts)
        print("[deploy-prep] Computing multi-horizon targets (1-7d, 8-16d, 17-30d, 31-60d)...", flush=True)
        pos_mh = build_split_multi_horizon_targets(
            full_purchases,
            universe,
            customer_ids=pos_meta["customer_ids"],
            prediction_days=pos_meta["prediction_days"],
            split_end=cutoff_ts,
            test_start=cutoff_ts,
            allow_deployment_cutoff=True,
        )
        neg_mh = build_split_multi_horizon_targets(
            full_purchases,
            universe,
            customer_ids=neg_meta["customer_ids"],
            prediction_days=neg_meta["prediction_days"],
            split_end=cutoff_ts,
            test_start=cutoff_ts,
            allow_deployment_cutoff=True,
        )

        # 5. Span replenishment v5 arrays + recomputed full-data EB log-std priors
        print("[deploy-prep] Computing 5-span Log-Normal replenishment features & full-data EB priors...", flush=True)
        span_cust_tensors, span_item_csr, span_log_std_priors = compute_span_replenishment_arrays(
            dev_purchases=full_purchases,
            catalogue=catalogue,
            universe=universe,
            priors=gap_priors,
            splits={"pos_full": pos_meta, "neg_full": neg_meta},
            test_start=cutoff_ts,
            max_workers=int(max_workers),
            return_log_std_priors=True,
            allow_deployment_cutoff=True,
        )
        gap_priors["cust_log_std_prior"] = float(span_log_std_priors["cust_log_std_prior"])
        gap_priors["item_log_std_prior"] = float(span_log_std_priors["item_log_std_prior"])
        print(
            f"[deploy-prep] Full-data EB priors (< {cutoff_ts.date()}): "
            f"cust_med={gap_priors['global_cust_median_gap_days']:.1f}d "
            f"(std={gap_priors['global_cust_std_gap_days']:.1f}d, log_std={gap_priors['cust_log_std_prior']:.4f}), "
            f"item_med={gap_priors['global_item_median_gap_days']:.1f}d "
            f"(std={gap_priors['global_item_std_gap_days']:.1f}d, log_std={gap_priors['item_log_std_prior']:.4f})",
            flush=True,
        )

        # Wire final paths into split metadata
        pos_meta["extra_cand_5_path"] = str(prepared_root / "pos_full_extra_cand_5.npy")
        neg_meta["extra_cand_5_path"] = str(prepared_root / "neg_full_extra_cand_5.npy")
        pos_meta["item_timing_2_path"] = str(prepared_root / "pos_full_item_timing_2.npy")
        neg_meta["item_timing_2_path"] = str(prepared_root / "neg_full_item_timing_2.npy")

        shared_meta = {
            "universe": universe,
            "product_ids": product_ids,
            "reps": reps,
            "vocabs": vocabs,
            "enrichment": enrichment,
            "prod_inputs": {
                "text_embedding": bn_static["text_pack_free"].float(),
                "demand_features": bn_static["full_specs_multihot"].float(),
                "attr_ids": bn_static["attr_ids"],
            },
            "cutoff_date": str(cutoff_ts),
            "train_cutoff": str(cutoff_ts),
            "test_start": str(cutoff_ts),
            "volume_units": VOLUME_UNITS_VERSION,
            "deployment_full_data": True,
        }

        save_map: List[Tuple[str, Any]] = [
            ("shared_meta.pt", shared_meta),
            ("pos_full_meta.pt", pos_meta),
            ("neg_full_meta.pt", neg_meta),
            ("pos_full_cust_timing_4.pt", cust_timing["pos_full"]),
            ("neg_full_cust_timing_4.pt", cust_timing["neg_full"]),
            ("gap_priors.pt", gap_priors),
            ("pos_full_mh.pt", pos_mh),
            ("neg_full_mh.pt", neg_mh),
            (
                "span_replenishment_full.pt",
                {
                    "schema_version": SPAN_REPLENISHMENT_SCHEMA_VERSION,
                    "cust_log_std_prior": float(span_log_std_priors["cust_log_std_prior"]),
                    "item_log_std_prior": float(span_log_std_priors["item_log_std_prior"]),
                    "pos_full": {
                        "cust_span": span_cust_tensors["pos_full"],
                        "item_csr": span_item_csr["pos_full"],
                    },
                    "neg_full": {
                        "cust_span": span_cust_tensors["neg_full"],
                        "item_csr": span_item_csr["neg_full"],
                    },
                },
            ),
        ]
        for fname, obj in save_map:
            st_p = stage_dir / fname
            atomic_torch_save(obj, st_p)
            staged_moves.append((st_p, prepared_root / fname))

        for st_p, dst_name in (
            (pos_cand_stage, "pos_full_cand_38.npy"),
            (neg_cand_stage, "neg_full_cand_38.npy"),
            (pos_e5_stage, "pos_full_extra_cand_5.npy"),
            (neg_e5_stage, "neg_full_extra_cand_5.npy"),
            (pos_it2_stage, "pos_full_item_timing_2.npy"),
            (neg_it2_stage, "neg_full_item_timing_2.npy"),
        ):
            staged_moves.append((st_p, prepared_root / dst_name))

        for src_p, dst_p in staged_moves:
            src_p.replace(dst_p)

    manifest = {
        "schema_version": DEPLOYMENT_PREP_SCHEMA_VERSION,
        "identity": identity,
        "dataset": "v2_full_deployment",
        "deployment_full_data": True,
        "volume_units": VOLUME_UNITS_VERSION,
        "span_schema_version": SPAN_REPLENISHMENT_SCHEMA_VERSION,
        "cutoff_date": str(cutoff_ts),
        "min_purchase_date": str(full_purchases["purchase_date"].min().date()),
        "max_purchase_date": str(full_purchases["purchase_date"].max().date()),
        "num_paid_records": int(len(full_purchases)),
        "num_customers": int(full_purchases["customer_id"].nunique()),
        "num_skus": len(product_ids),
        "num_base_names": n_bn,
        "trained_base_names": int(universe["trained_base_names"]),
        "pos_baskets": int(len(pos_rows)),
        "pos_first_observed_baskets": int(pos_meta["first_observed"].sum().item()),
        "pos_returning_baskets": int((~pos_meta["first_observed"]).sum().item()),
        "neg_baskets": int(len(neg_rows)),
        "neg_sampling_stats": neg_stats,
        "train_neg_keep_rate": train_neg_keep_rate,
        "bayes_logit_shift_1d": bayes_logit_shift_1d,
        "gap_priors_summary": {
            "global_cust_median_gap_days": float(gap_priors["global_cust_median_gap_days"]),
            "global_cust_std_gap_days": float(gap_priors["global_cust_std_gap_days"]),
            "global_item_median_gap_days": float(gap_priors["global_item_median_gap_days"]),
            "global_item_std_gap_days": float(gap_priors["global_item_std_gap_days"]),
            "cust_log_std_prior": float(gap_priors["cust_log_std_prior"]),
            "item_log_std_prior": float(gap_priors["item_log_std_prior"]),
            "stats": gap_priors.get("stats"),
        },
        "source_sha256": source_hashes,
        "output_sha256": {fname: file_digest(prepared_root / fname) for fname in PREPARED_CORE_FILES},
        "elapsed_seconds": float(time.perf_counter() - t_all),
    }
    atomic_json(manifest, prepared_root / "manifest.json", overwrite=True)
    if archive_path is not None:
        publish_archive(archive_path, prepared_root, archive_files)
    print(
        f"[deploy-prep] Sealed full deployment dataset in {manifest['elapsed_seconds']:.1f}s -> {prepared_root / 'manifest.json'}",
        flush=True,
    )
    return manifest


def load_full_deployment_dataset(
    prepared_root: Path = DEPLOYMENT_PREPARED_ROOT,
    *,
    verify_checksums: bool = True,
) -> FullDeploymentDataset:
    """Load & verify a prepared full-data deployment dataset for training."""
    root = Path(prepared_root)
    manifest = read_manifest(root / "manifest.json")
    if manifest is None or manifest.get("schema_version") != DEPLOYMENT_PREP_SCHEMA_VERSION:
        raise ValueError(f"Missing or incompatible deployment manifest at {root / 'manifest.json'}.")
    if verify_checksums:
        out_sha = manifest.get("output_sha256") or {}
        for fname in PREPARED_CORE_FILES:
            fp = root / fname
            if (not fp.is_file()) or file_digest(fp) != out_sha.get(fname):
                raise ValueError(f"Checksum mismatch or missing file in deployment dataset: {fp}")

    shared_meta = torch.load(root / "shared_meta.pt", map_location="cpu", weights_only=False)
    pos_meta = torch.load(root / "pos_full_meta.pt", map_location="cpu", weights_only=False)
    neg_meta = torch.load(root / "neg_full_meta.pt", map_location="cpu", weights_only=False)
    pos_cu4 = torch.load(root / "pos_full_cust_timing_4.pt", map_location="cpu", weights_only=False)
    neg_cu4 = torch.load(root / "neg_full_cust_timing_4.pt", map_location="cpu", weights_only=False)
    gap_priors = torch.load(root / "gap_priors.pt", map_location="cpu", weights_only=False)
    pos_mh = torch.load(root / "pos_full_mh.pt", map_location="cpu", weights_only=False)
    neg_mh = torch.load(root / "neg_full_mh.pt", map_location="cpu", weights_only=False)
    span_obj = torch.load(root / "span_replenishment_full.pt", map_location="cpu", weights_only=False)

    n_bn = int(shared_meta["universe"]["num_base_names"])
    n_pos = len(pos_meta["customer_ids"])
    n_neg = len(neg_meta["customer_ids"])

    pos_cand38 = np.load(root / "pos_full_cand_38.npy", mmap_mode="r")
    neg_cand38 = np.load(root / "neg_full_cand_38.npy", mmap_mode="r")
    pos_extra5 = np.load(root / "pos_full_extra_cand_5.npy", mmap_mode="r")
    neg_extra5 = np.load(root / "neg_full_extra_cand_5.npy", mmap_mode="r")
    pos_it2 = np.load(root / "pos_full_item_timing_2.npy", mmap_mode="r")
    neg_it2 = np.load(root / "neg_full_item_timing_2.npy", mmap_mode="r")

    if pos_cand38.shape != (n_pos, n_bn, len(CANDIDATE_38_FEATURE_NAMES)):
        raise ValueError(f"pos_full_cand_38 shape mismatch: {pos_cand38.shape}")
    if neg_cand38.shape != (n_neg, n_bn, len(CANDIDATE_38_FEATURE_NAMES)):
        raise ValueError(f"neg_full_cand_38 shape mismatch: {neg_cand38.shape}")
    if pos_extra5.shape != (n_pos, n_bn, NUM_EXTRA_CAND_FEATURES):
        raise ValueError(f"pos_full_extra_cand_5 shape mismatch: {pos_extra5.shape}")
    if neg_extra5.shape != (n_neg, n_bn, NUM_EXTRA_CAND_FEATURES):
        raise ValueError(f"neg_full_extra_cand_5 shape mismatch: {neg_extra5.shape}")

    def _unpack_span(entry: Mapping[str, Any]) -> Dict[str, Any]:
        csr = entry["item_csr"]
        return {
            "cust_span": entry["cust_span"],
            "row_ptr_np": csr["row_ptr"].numpy(),
            "bn_idx_np": csr["bn_idx"].numpy(),
            "params_np": csr["params"].numpy(),
        }

    return FullDeploymentDataset(
        prepared_root=root,
        manifest=manifest,
        shared_meta=shared_meta,
        pos_meta=pos_meta,
        neg_meta=neg_meta,
        pos_cand38=pos_cand38,
        neg_cand38=neg_cand38,
        pos_extra5=pos_extra5,
        neg_extra5=neg_extra5,
        pos_cust_timing4=pos_cu4,
        neg_cust_timing4=neg_cu4,
        pos_item_timing2=pos_it2,
        neg_item_timing2=neg_it2,
        gap_priors=gap_priors,
        multi_horizon_data={"pos_train": pos_mh, "neg_train": neg_mh},
        span_replenishment_data={
            "pos_train": _unpack_span(span_obj["pos_full"]),
            "neg_train": _unpack_span(span_obj["neg_full"]),
        },
        train_neg_keep_rate=float(manifest["train_neg_keep_rate"]),
        bayes_logit_shift_1d=float(manifest["bayes_logit_shift_1d"]),
    )
