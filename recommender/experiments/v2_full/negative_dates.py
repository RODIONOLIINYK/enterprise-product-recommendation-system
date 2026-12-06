"""Completely negative (zero-purchase) date sampling, due-delta timing features, & cache for `v2_full`.

Generates customer-date samples strictly AFTER each customer's first purchase where the customer
bought NOTHING on `date` (`target_bn = all 0`) and `date` is **relatively far from any real
purchase** by that customer (preventing 1-2 day invoice/delivery boundary noise).

Sampling regimes (all strictly returning, strictly `< TEST_START_V2`, zero held-out Test access):
  1. **Pre-due / recently-bought negative dates (`pre_due_negative_fraction`, default `0.5`):**
     Open trading dates strictly after the customer's first purchase where:
       - `(days_from_last_order - median_days_between_orders) < 0` (the customer bought recently
         and is NOT yet due for replenishment), AND
       - `|date - real_purchase_date| >= min_buffer` for every real purchase of that customer.
     Training on these dates teaches the model to push down predicted probabilities of recently
     bought items / recently ordering customers when `(days_from_last_order - median_gap) < 0`.
  2. **Far-from-purchases general negative dates (`1 - pre_due_negative_fraction`, default `0.5`):**
     Open trading dates strictly after the customer's first purchase that are at least `min_buffer`
     days away from every real purchase by that customer (covering mid-cycle and idle/lapsed days).

Also provides zero-rebuild timing features derived directly from cached metadata & `cand_42`:
  - `cust_due_delta_norm = tanh((days_from_last_order - cust_median_gap) / max(cust_median_gap, 7))`
    (strictly `< 0` when bought recently, `0` when on cycle, `> 0` when overdue) appended to
    `CUST_7` (`CUST_8 = CUST_7 + [cust_due_delta_norm]`, dropping duplicate `customer_overdue_ratio`).
  - `item_due_delta_norm` appended as col 42 (`cand_43`): signed normalized
    `tanh((item_days_since_last - item_or_cust_median_gap) / max(gap, 7))` for repeat items
    (`0.0` for unseen items).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import torch

from recommender.artifacts import atomic_json, file_digest, json_digest
from recommender.catalogue import RollingCandidatePool
from recommender.experiments.roadmap_v2.augmentation import build_strict_60d_aux_labels
from recommender.experiments.roadmap_v2.dated_baskets import (
    DatedBasket,
    aligned_commercial_events,
    basket_cases,
    validate_dated_split,
)
from recommender.experiments.roadmap_v2.native_base_name import (
    CANDIDATE_38_FEATURE_NAMES,
    CUSTOMER_DYNAMIC_11_FEATURE_NAMES,
    NativeBaseNameFeatureEngine,
    observed_pack_ids,
)
from recommender.experiments.roadmap_v2.run_stage5 import _collapse_bool_matrix_to_bn
from recommender.experiments.roadmap_v2.stage5_base_entity import build_base_name_sequences
from recommender.experiments.rolling_candidate_v2.config import SLATE_SIZE
from recommender.experiments.static_enrichment.metadata import (
    load_enriched_catalogue,
    load_enriched_companies,
)
from recommender.familiarity import ATTRIBUTE_COLUMNS, FamiliarityStore
from recommender.sequences import DAYS_PER_YEAR, PURCHASE_DATE_ORIGIN
from recommender.shared_data import atomic_torch_save
from recommender.train_retriever import build_customer_metadata

from .config import (
    COMMERCIAL_DEV_PARQUET_PATH,
    COMPANY_TEXT_PARQUET_PATH,
    PREPARED_ROOT,
    RAW_CUSTOMERS_PATH,
    RAW_ITEMS_PATH,
    SEED,
    TEST_START_V2,
    TRAIN_CUTOFF_V2,
    load_v2_development_purchases,
)
from .extra_features import (
    NUM_CAND_42_FEATURES,
    NUM_CUST_7_FEATURES,
    _build_customer_region_industry_maps,
    assemble_cand_42,
    compute_extra_cand_5_arrays,
    prune_cust_7,
)
from .provenance import input_digest
from .prepare_v2_full import ensure_company_text_embeddings, load_prepared_metadata
from .replenishment_timing import (
    NUM_CAND_43_TIMING_FEATURES,
    NUM_CAND_44_FEATURES,
    NUM_CUST_11_TIMING_FEATURES,
    NUM_CUST_14_TIMING_FEATURES,
    assemble_cand_43_timing,
    assemble_cand_44_repeat_rich,
    build_cust_11_timing_features,
    build_cust_14_timing_features,
    compute_replenishment_timing_arrays,
    compute_train_only_replenishment_priors,
    validate_development_events,
    REPLENISHMENT_TIMING_CACHE_VERSION,
    SEQ_QTY_CAP_CANONICAL,
    VOLUME_UNITS_VERSION,
    convert_purchases_to_canonical_volume,
    fallback_cust_extra_3_from_inputs,
    fallback_cust_timing_4_from_sequence,
    fallback_item_last10_from_sequence,
    fallback_item_timing_2_from_cand42,
)


NEGATIVE_DATE_CACHE_VERSION: int = 6
NUM_CAND_43_FEATURES: int = NUM_CAND_42_FEATURES + 1  # legacy due-delta OR cand_43 timing (distinguished by cust_dim)
NUM_CUST_8_FEATURES: int = NUM_CUST_7_FEATURES + 1    # legacy due-delta schema (preserved for compat)
_LOG1P_365 = math.log1p(365.0)


def neg_share_to_ratio(neg_order_share: float) -> float:
    """Convert target share of generated empty orders `s = N_neg / (N_pos + N_neg)` to `r = N_neg / N_pos`.

    Examples:
      - `s = 0.50` -> `r = 1.0`       (50% of total orders are generated empty dates)
      - `s = 0.30` -> `r = 3/7 ≈ 0.42857` (30% of total orders are generated empty dates)
    """
    s = float(neg_order_share)
    if not (0.0 <= s < 1.0):
        raise ValueError(f"neg_order_share must be in [0, 1), got {neg_order_share}")
    return s / (1.0 - s)


def compute_train_only_gap_priors(
    dev_purchases: pd.DataFrame,
    universe: Mapping[str, Any],
    catalogue: pd.DataFrame,
    *,
    train_cutoff: pd.Timestamp = TRAIN_CUTOFF_V2,
    min_observations: int = 3,
) -> Dict[str, Any]:
    """Compute strictly train-only (`< train_cutoff`) cross-customer reorder gap priors.

    Returns:
      - `global_cust_median_gap_days`: median days between consecutive orders across all train customers
        (replaces hardcoded `30.0` when a customer has only 1 prior order).
      - `product_median_gap_days`: `(N_bn,)` float32 per-formulation median reorder gap across train
        customers, with hierarchical fallback `product (>= min_observations) -> category -> global item
        median -> global customer median`.
      - `stats`: coverage breakdown for provenance logging.
    """
    train_cutoff_ts = pd.Timestamp(train_cutoff).normalize()
    df = dev_purchases[["customer_id", "purchase_date", "product_id"]].copy()
    df["purchase_date"] = pd.to_datetime(df["purchase_date"], format="mixed").dt.normalize()
    df = df.loc[df["purchase_date"] < train_cutoff_ts].copy()
    if df.empty:
        raise ValueError(f"No training purchases found strictly < {train_cutoff_ts.date()}.")

    df["customer_id"] = df["customer_id"].astype(str).str.strip()
    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["day"] = (df["purchase_date"] - PURCHASE_DATE_ORIGIN).dt.days.astype(np.int64)

    # 1. Global cross-customer inter-order gap median (strictly < train_cutoff)
    cust_order_days = (
        df[["customer_id", "day"]]
        .drop_duplicates()
        .sort_values(["customer_id", "day"], kind="mergesort")
    )
    all_cust_gaps: List[np.ndarray] = []
    for _, grp in cust_order_days.groupby("customer_id", sort=False):
        d = grp["day"].to_numpy(dtype=np.int64)
        if len(d) >= 2:
            all_cust_gaps.append(np.diff(d))
    if all_cust_gaps:
        global_cust_gap = float(np.clip(np.median(np.concatenate(all_cust_gaps)), 1.0, 365.0))
    else:
        global_cust_gap = 30.0

    # 2. Per-product (base_name) cross-customer repeat gap median (strictly < train_cutoff)
    by_bn = universe["bn_to_idx"]
    all_pid_to_bn = universe["all_pid_to_bn"]
    n_bn = int(universe["num_base_names"])
    pid_to_bn_idx = {p: by_bn[b] for p, b in all_pid_to_bn.items() if b in by_bn}

    df["bn_idx"] = df["product_id"].map(pid_to_bn_idx)
    bn_df = df.dropna(subset=["bn_idx"])[["customer_id", "bn_idx", "day"]].drop_duplicates()
    bn_df["bn_idx"] = bn_df["bn_idx"].astype(np.int64)
    bn_df = bn_df.sort_values(["bn_idx", "customer_id", "day"], kind="mergesort")

    # Map each bn_idx -> representative category from catalogue
    cat_df = catalogue[["product_id", "product_category"]].drop_duplicates("product_id").copy()
    cat_df["product_id"] = cat_df["product_id"].astype(str).str.strip()
    cat_df["bn_idx"] = cat_df["product_id"].map(pid_to_bn_idx)
    cat_df = cat_df.dropna(subset=["bn_idx"]).copy()
    cat_df["bn_idx"] = cat_df["bn_idx"].astype(np.int64)
    bn_to_cat: Dict[int, str] = {}
    for b_i, grp in cat_df.groupby("bn_idx", sort=False):
        vals = grp["product_category"].dropna().astype(str).str.strip()
        vals = vals[vals != ""]
        if len(vals):
            bn_to_cat[int(b_i)] = str(vals.mode().iloc[0])

    bn_gaps: Dict[int, List[np.ndarray]] = {}
    cat_gaps: Dict[str, List[np.ndarray]] = {}
    all_item_gaps: List[np.ndarray] = []
    for (b_i, _), grp in bn_df.groupby(["bn_idx", "customer_id"], sort=False):
        d = grp["day"].to_numpy(dtype=np.int64)
        if len(d) >= 2:
            g = np.diff(d)
            b_int = int(b_i)
            bn_gaps.setdefault(b_int, []).append(g)
            c_name = bn_to_cat.get(b_int, "")
            if c_name:
                cat_gaps.setdefault(c_name, []).append(g)
            all_item_gaps.append(g)

    if all_item_gaps:
        global_item_gap = float(np.clip(np.median(np.concatenate(all_item_gaps)), 1.0, 365.0))
    else:
        global_item_gap = global_cust_gap

    cat_medians: Dict[str, float] = {}
    for c_name, glist in cat_gaps.items():
        merged = np.concatenate(glist)
        if len(merged) >= int(min_observations):
            cat_medians[c_name] = float(np.clip(np.median(merged), 1.0, 365.0))

    product_priors = np.empty(n_bn, dtype=np.float32)
    direct_cnt = cat_cnt = global_cnt = 0
    for b_i in range(n_bn):
        glist = bn_gaps.get(b_i)
        if glist:
            merged = np.concatenate(glist)
            if len(merged) >= int(min_observations):
                product_priors[b_i] = float(np.clip(np.median(merged), 1.0, 365.0))
                direct_cnt += 1
                continue
        c_name = bn_to_cat.get(b_i, "")
        if c_name in cat_medians:
            product_priors[b_i] = cat_medians[c_name]
            cat_cnt += 1
        else:
            product_priors[b_i] = global_item_gap
            global_cnt += 1

    return {
        "global_cust_median_gap_days": float(global_cust_gap),
        "global_item_median_gap_days": float(global_item_gap),
        "product_median_gap_days": product_priors,
        "train_cutoff": str(train_cutoff_ts),
        "min_observations": int(min_observations),
        "stats": {
            "products_direct_prior": direct_cnt,
            "products_category_fallback": cat_cnt,
            "products_global_fallback": global_cnt,
        },
    }


def compute_cust_due_delta_norm(
    prediction_days: torch.Tensor,
    seq_purchase_dates: torch.Tensor,
    attention_mask: torch.Tensor,
    cust_median_gap_days: Optional[torch.Tensor] = None,
    *,
    fallback_cust_median_gap_days: float = 30.0,
) -> torch.Tensor:
    """Compute exact signed normalized `tanh((days_from_last_order - median_gap) / max(median_gap, 7))`.

    For customers with only 1 distinct prior order date (no personal inter-order interval yet),
    automatically uses `fallback_cust_median_gap_days` (precomputed on train) instead of hardcoded `30.0`.

    Returns `(B,)` float32 in `(-1, 1)`:
      - `< 0` when the customer ordered recently (`days_from_last_order < median_gap`).
      - `== 0` when right at their median order interval (or when they have zero prior orders).
      - `> 0` when overdue (`days_from_last_order > median_gap`).
    """
    pred_d = prediction_days.to(dtype=torch.float32)
    valid = attention_mask.bool()
    has_hist = valid.any(dim=1)
    ev_days = (seq_purchase_dates.to(dtype=torch.float32) * DAYS_PER_YEAR).round()
    last_day = ev_days.masked_fill(~valid, -1e9).max(dim=1).values
    first_day = ev_days.masked_fill(~valid, 1e9).min(dim=1).values
    has_multi_order_days = has_hist & (last_day > first_day)
    days_since_last = (pred_d - last_day).clamp_min(0.0)

    fallback_t = torch.full_like(pred_d, max(1.0, float(fallback_cust_median_gap_days)))
    if cust_median_gap_days is not None:
        raw_gap = cust_median_gap_days.to(device=pred_d.device, dtype=torch.float32).clamp_min(1.0)
        med_gap = torch.where(has_multi_order_days, raw_gap, fallback_t)
    else:
        med_gap = fallback_t
    denom = med_gap.clamp_min(7.0)
    signed = torch.tanh((days_since_last - med_gap) / denom)
    return torch.where(has_hist, signed, torch.zeros_like(signed))


def build_cust_8_with_due_delta(
    tabular_features: torch.Tensor,
    prediction_days: torch.Tensor,
    seq_purchase_dates: torch.Tensor,
    attention_mask: torch.Tensor,
    cust_median_gap_days: Optional[torch.Tensor] = None,
    *,
    fallback_cust_median_gap_days: float = 30.0,
) -> torch.Tensor:
    """Build `(B, 8)` customer features: `CUST_7 + [cust_due_delta_norm]` (drops redundant overdue ratio)."""
    if tabular_features.shape[-1] == 11:
        cust_7 = prune_cust_7(tabular_features).to(dtype=torch.float32)
    elif tabular_features.shape[-1] == 7:
        cust_7 = tabular_features.to(dtype=torch.float32)
    else:
        raise ValueError(f"Expected 11 or 7 customer features, got {tabular_features.shape[-1]}")
    due_delta = compute_cust_due_delta_norm(
        prediction_days,
        seq_purchase_dates,
        attention_mask,
        cust_median_gap_days,
        fallback_cust_median_gap_days=fallback_cust_median_gap_days,
    ).unsqueeze(-1)
    return torch.cat([cust_7, due_delta], dim=-1)


def append_item_due_delta_feature(
    cand42_np: np.ndarray,
    cust_median_gap_days: Optional[np.ndarray] = None,
    *,
    product_prior_median_gap_days: Optional[np.ndarray] = None,
    fallback_cust_median_gap_days: float = 30.0,
) -> np.ndarray:
    """Append col 42 `item_due_delta_norm` in `(-1, 1)` to `(B, C, 42)` -> `(B, C, 43)` float32.

    For each previously purchased item (`has_bought_base_sku > 0.5`):
      - If `base_sku_urgency > 0` (`cnt >= 2`): uses this customer's own item cycle
        `5 * base_sku_urgency = delta_days / item_median_gap`, yielding `tanh(5 * base_sku_urgency - 1)`.
      - Else (`cnt == 1`, bought once so no personal item cycle yet): uses `delta_days = expm1(col3 * log1p(365))`
        against `product_prior_median_gap_days[c]` (strictly train-only cross-customer median reorder gap
        for this product!), falling back to `cust_median_gap_days` / `fallback_cust_median_gap_days` if
        product priors are not provided.
    For unseen items (`has_bought_base_sku <= 0.5`): strictly `0.0`.
    """
    c42 = np.asarray(cand42_np, dtype=np.float32)
    if c42.ndim != 3 or c42.shape[-1] != NUM_CAND_42_FEATURES:
        raise ValueError(f"Expected (B, C, 42) array, got shape {c42.shape}")
    b_size, n_c, _ = c42.shape
    has_bought = c42[..., 0] > 0.5
    days_norm = np.clip(c42[..., 3], 0.0, 1.0)
    urgency = np.clip(c42[..., 4], 0.0, 1.0)

    delta_days = np.expm1(days_norm * _LOG1P_365)
    if product_prior_median_gap_days is not None:
        p_gap = np.asarray(product_prior_median_gap_days, dtype=np.float32).reshape(1, n_c)
        fallback_gap = np.maximum(p_gap, 1.0)
    elif cust_median_gap_days is not None:
        c_gap = np.asarray(cust_median_gap_days, dtype=np.float32).reshape(b_size, 1)
        fallback_gap = np.maximum(c_gap, 1.0)
    else:
        fallback_gap = np.full((b_size, 1), max(1.0, float(fallback_cust_median_gap_days)), dtype=np.float32)

    has_item_cycle = has_bought & (urgency > 1e-6)
    ratio_minus_1_item = 5.0 * urgency - 1.0
    ratio_minus_1_fallback = (delta_days - fallback_gap) / np.maximum(fallback_gap, 7.0)
    due_delta = np.where(
        has_item_cycle,
        np.tanh(ratio_minus_1_item),
        np.where(has_bought, np.tanh(ratio_minus_1_fallback), 0.0),
    ).astype(np.float32)
    return np.concatenate([c42, due_delta[..., None]], axis=-1)


def _precompute_customer_timelines(
    purchases: pd.DataFrame,
    universe: Mapping[str, Any],
) -> Tuple[Dict[str, np.ndarray], Dict[str, set[int]], Dict[str, List[Tuple[int, np.ndarray]]]]:
    """Index per-customer exact purchase days, modeled base_name ownership progression, and median gaps."""
    by_bn = universe["bn_to_idx"]
    mapping = {p: by_bn[b] for p, b in universe["all_pid_to_bn"].items() if b in by_bn}

    df = purchases[["customer_id", "purchase_date", "product_id"]].copy()
    df["customer_id"] = df["customer_id"].astype(str).str.strip()
    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["purchase_date"] = pd.to_datetime(df["purchase_date"], format="mixed").dt.normalize()
    df["day"] = (df["purchase_date"] - PURCHASE_DATE_ORIGIN).dt.days.astype(np.int64)
    df = df.sort_values(["customer_id", "day"], kind="mergesort")

    cust_days: Dict[str, np.ndarray] = {}
    cust_day_sets: Dict[str, set[int]] = {}
    cust_bn_events: Dict[str, List[Tuple[int, np.ndarray]]] = {}
    for cid, grp in df.groupby("customer_id", sort=False):
        days_list: List[int] = []
        ev_list: List[Tuple[int, np.ndarray]] = []
        for day_val, dgrp in grp.groupby("day", sort=True):
            d_int = int(day_val)
            days_list.append(d_int)
            bns = sorted({mapping[p] for p in dgrp["product_id"].tolist() if p in mapping})
            ev_list.append((d_int, np.asarray(bns, dtype=np.int64)))
        arr = np.asarray(days_list, dtype=np.int64)
        cust_days[cid] = arr
        cust_day_sets[cid] = set(days_list)
        cust_bn_events[cid] = ev_list

    return cust_days, cust_day_sets, cust_bn_events


def _distance_to_next_real_purchase(buy_days: np.ndarray, query_day: int) -> int:
    """Return `next_buy_day - query_day` for the earliest real purchase >= `query_day` (large int if none)."""
    idx = int(np.searchsorted(buy_days, query_day, side="left"))
    if idx < len(buy_days):
        return int(buy_days[idx]) - int(query_day)
    return 10**9


def _distance_since_prev_real_purchase(buy_days: np.ndarray, query_day: int) -> int:
    """Return `query_day - prev_buy_day` for the latest real purchase < `query_day` (-1 if none)."""
    idx = int(np.searchsorted(buy_days, query_day, side="left"))
    if idx > 0:
        return int(query_day) - int(buy_days[idx - 1])
    return -1


def _prior_median_gap_before(
    buy_days: np.ndarray,
    query_day: int,
    *,
    fallback_cust_median_gap_days: float = 30.0,
) -> Tuple[int, float]:
    """Return `(days_since_last_order, prior_median_gap_days)` strictly `< query_day`."""
    stop = int(np.searchsorted(buy_days, query_day, side="left"))
    if stop == 0:
        return -1, max(float(fallback_cust_median_gap_days), 1.0)
    days_since = int(query_day - int(buy_days[stop - 1]))
    if stop >= 2:
        med_gap = float(np.median(np.diff(buy_days[:stop])))
    else:
        med_gap = float(fallback_cust_median_gap_days)
    return days_since, max(med_gap, 1.0)


def _prior_owned_bn_before(
    cid: str,
    query_day: int,
    cust_days: Mapping[str, np.ndarray],
    cust_bn_events: Mapping[str, List[Tuple[int, np.ndarray]]],
    n_bn: int,
) -> Tuple[np.ndarray, bool]:
    """Return `(prior_owned_bool[n_bn], is_first_observed)` strictly `< query_day`."""
    days_arr = cust_days.get(cid)
    if days_arr is None:
        return np.zeros(n_bn, dtype=bool), True
    stop = int(np.searchsorted(days_arr, query_day, side="left"))
    if stop == 0:
        return np.zeros(n_bn, dtype=bool), True
    prior = np.zeros(n_bn, dtype=bool)
    evs = cust_bn_events[cid]
    for idx in range(stop):
        bns = evs[idx][1]
        if len(bns):
            prior[bns] = True
    return prior, False


def sample_negative_date_cases(
    purchases: pd.DataFrame,
    product_ids: Sequence[str],
    universe: Mapping[str, Any],
    pool: RollingCandidatePool,
    *,
    positive_cases: Optional[Mapping[str, Sequence[DatedBasket]]] = None,
    train_cutoff: pd.Timestamp = TRAIN_CUTOFF_V2,
    test_start: pd.Timestamp = TEST_START_V2,
    neg_order_share: Optional[float] = None,
    neg_to_pos_ratio: float = 1.0,
    pre_due_negative_fraction: float = 0.5,
    min_days_after_prev_purchase: int = 1,
    min_days_before_next_purchase: int = 3,
    min_gap_fraction_before_next: float = 0.2,
    max_gap_fraction_after_prev: float = 0.8,
    max_buffer_days: int = 14,
    fallback_cust_median_gap_days: float = 30.0,
    min_pool_size: int = SLATE_SIZE,
    allow_heldout_test: bool = False,
    seed: int = SEED,
) -> Tuple[Dict[str, List[DatedBasket]], Dict[str, Dict[str, Any]]]:
    """Sample leak-free zero-purchase `(customer_id, date)` cases strictly after each customer's first order.

    Pre-next-order negatives span the full safe replenishment ramp `[prev + 1, prev + floor(0.8 * gap)]`
    stratified into early just-bought (`1-3d`), mid-cycle (`<= 0.55 * gap`), and approaching-due
    (`0.55 * gap .. 0.80 * gap`), while the remaining ~50% cover general far-from-next-buy returning days.
    When `neg_order_share` is provided (e.g. `0.50` or `0.30`), allocates the EXACT same generated
    empty-order share `s = N_neg / (N_pos + N_neg)` evenly across every split (`train`, `val`, and
    `test` when `allow_heldout_test=True`) via `neg_to_pos_ratio = s / (1 - s)`.
    """
    eff_ratio = neg_share_to_ratio(neg_order_share) if neg_order_share is not None else float(neg_to_pos_ratio)
    if eff_ratio < 0.0:
        raise ValueError(f"neg_to_pos_ratio must be >= 0, got {eff_ratio}")
    if not (0.0 <= float(pre_due_negative_fraction) <= 1.0):
        raise ValueError(f"pre_due_negative_fraction must be in [0, 1], got {pre_due_negative_fraction}")
    if int(min_days_after_prev_purchase) < 1:
        raise ValueError(f"min_days_after_prev_purchase must be >= 1, got {min_days_after_prev_purchase}")
    if int(min_days_before_next_purchase) < 1:
        raise ValueError(f"min_days_before_next_purchase must be >= 1, got {min_days_before_next_purchase}")
    if not (0.0 <= float(min_gap_fraction_before_next) < 0.5):
        raise ValueError(
            f"min_gap_fraction_before_next must be in [0, 0.5), got {min_gap_fraction_before_next}"
        )
    if not (0.5 <= float(max_gap_fraction_after_prev) < 1.0):
        raise ValueError(
            f"max_gap_fraction_after_prev must be in [0.5, 1.0), got {max_gap_fraction_after_prev}"
        )

    p_dates = pd.to_datetime(purchases["purchase_date"], format="mixed").dt.normalize()
    if bool(p_dates.isna().any()) or (not allow_heldout_test and bool(p_dates.ge(test_start).any())):
        raise ValueError(f"Expected dated development events strictly < {pd.Timestamp(test_start).date()}.")

    split_names: Tuple[str, ...] = ("train", "val", "test") if allow_heldout_test else ("train", "val")
    if positive_cases is None:
        if allow_heldout_test:
            raise ValueError("Pass explicit positive_cases when allow_heldout_test=True.")
        positive_cases, _ = basket_cases(
            purchases,
            product_ids,
            universe,
            pool,
            train_cutoff=train_cutoff,
            test_start=test_start,
        )

    n_bn = int(universe["num_base_names"])
    idx_map = universe["pid_idx_to_bn_idx"]
    pids = np.asarray(product_ids)

    all_trading_dates = sorted(p_dates.unique())
    day_lists: Dict[str, List[int]] = {s: [] for s in split_names}
    allowed_by_day: Dict[int, Tuple[pd.Timestamp, np.ndarray, np.ndarray]] = {}
    for dt in all_trading_dates:
        ts = pd.Timestamp(dt).normalize()
        allowed_sku = np.isin(pids, list(pool.eligible_on(ts)))
        allowed_bn = np.zeros(n_bn, dtype=bool)
        allowed_bn[idx_map[allowed_sku]] = True
        if int(allowed_bn.sum()) < int(min_pool_size):
            continue
        day_int = int((ts - PURCHASE_DATE_ORIGIN).days)
        allowed_by_day[day_int] = (ts, allowed_bn, allowed_sku)
        if ts < train_cutoff:
            day_lists["train"].append(day_int)
        elif ts < test_start:
            day_lists["val"].append(day_int)
        elif allow_heldout_test:
            day_lists["test"].append(day_int)
    split_trading_days = {s: np.asarray(day_lists[s], dtype=np.int64) for s in split_names}

    def _next_buffer(prior_med_gap: float) -> int:
        adaptive = int(round(float(min_gap_fraction_before_next) * prior_med_gap))
        return min(int(max_buffer_days), max(int(min_days_before_next_purchase), adaptive))

    rng = np.random.default_rng(int(seed))
    neg_cases: Dict[str, List[DatedBasket]] = {s: [] for s in split_names}
    stats: Dict[str, Dict[str, Any]] = {}

    for split in split_names:
        end = train_cutoff if split == "train" else test_start if split == "val" else None
        observed = purchases if end is None else purchases.loc[p_dates < end]
        cust_days, cust_day_sets, cust_bn_events = _precompute_customer_timelines(observed, universe)
        all_customers = sorted(cust_days)
        first_buy_day = {cid: int(days[0]) for cid, days in cust_days.items()}
        pos_split = positive_cases.get(split, ())
        n_pos = len(pos_split)
        target_total = int(round(eff_ratio * n_pos))
        days_arr = split_trading_days[split]
        if target_total and (len(days_arr) == 0 or not all_customers):
            raise ValueError(f"No eligible trading days for {target_total} requested {split} negatives")
        if target_total == 0:
            stats[split] = {
                "positive_orders": n_pos,
                "target_requested": target_total,
                "sampled_total": 0,
                "actual_neg_share": 0.0,
                "pre_due_just_bought_1_3d": 0,
                "pre_due_mid_cycle": 0,
                "pre_due_approaching_08": 0,
                "far_general_returning": 0,
            }
            continue

        min_split_day = int(days_arr[0])
        max_split_day = int(days_arr[-1])
        target_pre_due = int(round(target_total * float(pre_due_negative_fraction)))

        picked: set[Tuple[str, int]] = set()
        picked_counts: Counter[str] = Counter()

        active_cids = [cid for cid in all_customers if first_buy_day[cid] < max_split_day]
        pos_cid_counts = Counter(str(b.customer) for b in pos_split)
        active_weights = np.array([max(1, pos_cid_counts.get(c, 0)) for c in active_cids], dtype=np.float64)
        active_probs = (active_weights / active_weights.sum()) if active_weights.sum() > 0 else None

        if target_pre_due > 0 and active_cids:
            just_bought_pool: List[Tuple[str, int]] = []
            mid_pre_due_pool: List[Tuple[str, int]] = []
            approaching_08_pool: List[Tuple[str, int]] = []
            max_frac = float(max_gap_fraction_after_prev)
            for cid in active_cids:
                c_days = cust_days[cid]
                prior_end = int(np.searchsorted(c_days, max_split_day, side="left"))
                if prior_end == 0:
                    continue
                anchors = c_days[:prior_end]
                for anchor in anchors[-8:]:
                    anchor_i = int(anchor)
                    _, prior_gap = _prior_median_gap_before(
                        c_days, anchor_i + 1, fallback_cust_median_gap_days=fallback_cust_median_gap_days
                    )
                    # Determine actual gap to next real purchase if one exists in timeline
                    next_idx = int(np.searchsorted(c_days, anchor_i + 1, side="left"))
                    if next_idx == len(c_days):
                        continue  # right-censored intervals belong to the general bucket
                    ref_gap = int(c_days[next_idx]) - anchor_i
                    next_buf = _next_buffer(prior_gap)
                    lo_d = max(min_split_day, anchor_i + int(min_days_after_prev_purchase))
                    hi_cap = min(anchor_i + int(math.floor(max_frac * ref_gap)),
                                 int(c_days[next_idx]) - next_buf)
                    hi_d = min(max_split_day, hi_cap)
                    if hi_d < lo_d:
                        continue
                    i_lo = int(np.searchsorted(days_arr, lo_d, side="left"))
                    i_hi = int(np.searchsorted(days_arr, hi_d, side="right"))
                    if i_hi <= i_lo:
                        continue
                    cand_slice = days_arr[i_lo:i_hi]
                    near_after: List[int] = []
                    mid_after: List[int] = []
                    late_08_after: List[int] = []
                    mid_cut = 0.55 * ref_gap
                    for d_v in cand_slice.tolist():
                        d_i = int(d_v)
                        if d_i in cust_day_sets[cid]:
                            continue
                        if _distance_to_next_real_purchase(c_days, d_i) < next_buf:
                            continue
                        days_since = d_i - anchor_i
                        if days_since < int(min_days_after_prev_purchase):
                            continue
                        if days_since <= 3:
                            near_after.append(d_i)
                        elif days_since <= mid_cut:
                            mid_after.append(d_i)
                        else:
                            late_08_after.append(d_i)
                    if near_after:
                        just_bought_pool.append((cid, near_after[int(rng.integers(0, len(near_after)))]))
                    if mid_after:
                        mid_pre_due_pool.append((cid, mid_after[int(rng.integers(0, len(mid_after)))]))
                    if late_08_after:
                        approaching_08_pool.append((cid, late_08_after[int(rng.integers(0, len(late_08_after)))]))

            jb_unique = list(dict.fromkeys(just_bought_pool))
            mid_unique = list(dict.fromkeys(mid_pre_due_pool))
            late_unique = list(dict.fromkeys(approaching_08_pool))

            # Stratified 1/3 + 1/3 + 1/3 across early (1-3d), mid-cycle, and approaching 0.8x gap
            q_third = target_pre_due // 3
            buckets = (
                ("pre_due_just_bought_1_3d", jb_unique, q_third),
                ("pre_due_mid_cycle", mid_unique, q_third),
                ("pre_due_approaching_08", late_unique, target_pre_due - 2 * q_third),
            )
            for b_name, pool_list, quota in buckets:
                if not pool_list or quota <= 0:
                    continue
                for idx in rng.permutation(len(pool_list)):
                    pair = pool_list[int(idx)]
                    if pair in picked:
                        continue
                    picked.add(pair)
                    picked_counts[b_name] += 1
                    if picked_counts[b_name] >= quota or len(picked) >= target_pre_due:
                        break
            # Backfill any shortfall across the three ramp buckets
            for b_name, pool_list, _ in buckets:
                if len(picked) >= target_pre_due:
                    break
                for idx in rng.permutation(len(pool_list)):
                    pair = pool_list[int(idx)]
                    if pair in picked:
                        continue
                    picked.add(pair)
                    picked_counts[b_name] += 1
                    if len(picked) >= target_pre_due:
                        break

        remaining_target = target_total - len(picked)
        if remaining_target > 0 and active_cids:
            attempts = 0
            max_attempts = max(remaining_target * 80, 8000)
            while len(picked) < target_total and attempts < max_attempts:
                attempts += 1
                if active_probs is not None and attempts <= max_attempts // 2:
                    cid = active_cids[int(rng.choice(len(active_cids), p=active_probs))]
                else:
                    cid = active_cids[int(rng.integers(0, len(active_cids)))]
                c_days = cust_days[cid]
                lo_idx = int(np.searchsorted(days_arr, first_buy_day[cid] + int(min_days_after_prev_purchase), side="left"))
                if lo_idx >= len(days_arr):
                    continue
                d_val = int(days_arr[int(rng.integers(lo_idx, len(days_arr)))])
                pair = (cid, d_val)
                if pair in picked or d_val in cust_day_sets[cid]:
                    continue
                if _distance_since_prev_real_purchase(c_days, d_val) < int(min_days_after_prev_purchase):
                    continue
                _, prior_gap = _prior_median_gap_before(
                    c_days, d_val, fallback_cust_median_gap_days=fallback_cust_median_gap_days
                )
                if _distance_to_next_real_purchase(c_days, d_val) < _next_buffer(prior_gap):
                    continue
                picked.add(pair)
                picked_counts["far_general_returning"] += 1

        if len(picked) < target_total:
            for cid in active_cids:
                for day in days_arr.tolist():
                    if (cid, day) in picked or day in cust_day_sets[cid]:
                        continue
                    since, gap = _prior_median_gap_before(cust_days[cid], day,
                        fallback_cust_median_gap_days=fallback_cust_median_gap_days)
                    if since >= min_days_after_prev_purchase and _distance_to_next_real_purchase(
                        cust_days[cid], day
                    ) >= _next_buffer(gap):
                        picked.add((cid, day))
                        picked_counts["far_general_returning"] += 1
                        if len(picked) == target_total:
                            break
                if len(picked) == target_total:
                    break
        if len(picked) != target_total:
            raise ValueError(f"{split} has {len(picked)} eligible negatives, requested {target_total}")
        empty_bn = np.zeros(n_bn, dtype=bool)
        empty_sku = np.zeros(len(product_ids), dtype=bool)
        for cid, day_int in sorted(picked, key=lambda kv: (kv[1], kv[0])):
            ts, allowed_bn, allowed_sku = allowed_by_day[day_int]
            prior_bn, is_first = _prior_owned_bn_before(cid, day_int, cust_days, cust_bn_events, n_bn)
            if is_first:
                raise AssertionError(f"Negative date ({cid}, {ts.date()}) unexpectedly precedes first order.")
            neg_cases[split].append(
                DatedBasket(
                    customer=cid,
                    date=ts,
                    first=False,
                    target=empty_bn.copy(),
                    new=empty_bn.copy(),
                    allowed=allowed_bn.copy(),
                    unseen=(allowed_bn & (~prior_bn)),
                    sku_target=empty_sku.copy(),
                    sku_allowed=allowed_sku.copy(),
                )
            )

        n_sampled = len(neg_cases[split])
        stats[split] = {
            "positive_orders": n_pos,
            "target_requested": target_total,
            "sampled_total": n_sampled,
            "actual_neg_share": float(n_sampled / max(n_pos + n_sampled, 1)),
            "pre_due_just_bought_1_3d": int(picked_counts["pre_due_just_bought_1_3d"]),
            "pre_due_mid_cycle": int(picked_counts["pre_due_mid_cycle"]),
            "pre_due_approaching_08": int(picked_counts["pre_due_approaching_08"]),
            "pre_due_returning": int(
                picked_counts["pre_due_just_bought_1_3d"]
                + picked_counts["pre_due_mid_cycle"]
                + picked_counts["pre_due_approaching_08"]
            ),
            "far_general_returning": int(picked_counts["far_general_returning"]),
            "target_pre_due_requested": target_pre_due,
        }

    return neg_cases, stats


def sample_returning_calendar(purchases, product_ids, universe, pool, val_meta, *,
                              train_cutoff, test_start, min_pool_size, sample_size, seed):
    """Simple random sample without replacement of eligible returning customer/trading-day pairs."""
    validate_development_events(purchases, test_start)
    timelines, buy_sets, events = _precompute_customer_timelines(purchases, universe)
    customers = sorted(timelines, key=lambda cid: (timelines[cid][0], cid))
    first_days = np.array([timelines[cid][0] for cid in customers])
    positive_rows = dict(zip(zip(val_meta["customer_ids"], val_meta["prediction_days"].tolist(),
                                 strict=True), range(len(val_meta["customer_ids"])), strict=True))
    trading_days = pd.to_datetime(purchases["purchase_date"]).dt.normalize().unique()
    n_bn = universe["num_base_names"]
    calendar = []
    cumulative = []
    population = 0
    for dt in sorted(trading_days):
        ts = pd.Timestamp(dt)
        if ts < train_cutoff:
            continue
        day = (ts - PURCHASE_DATE_ORIGIN).days
        count = first_days.searchsorted(day, side="left")
        sku_mask = np.isin(product_ids, list(pool.eligible_on(ts)))
        allowed = np.zeros(n_bn, dtype=bool)
        allowed[universe["pid_idx_to_bn_idx"][sku_mask]] = True
        if count and allowed.sum() >= min_pool_size:
            calendar.append((ts, day, allowed, sku_mask))
            population += int(count)
            cumulative.append(population)
    if population == 0 or sample_size < 1:
        raise ValueError("Returning calibration calendar requires eligible customer-days")
    rng = np.random.default_rng(seed)
    sampled = np.sort(rng.choice(population, min(sample_size, population), replace=False))
    slots = np.searchsorted(cumulative, sampled, side="right")
    starts = np.array([0, *cumulative[:-1]])
    positives, negatives = [], []
    unmodeled_positive_days = 0
    empty_bn, empty_sku = np.zeros(n_bn, bool), np.zeros(len(product_ids), bool)
    for slot, cid_idx in zip(slots, sampled - starts[slots], strict=True):
        ts, day, allowed, sku_mask = calendar[slot]
        cid = customers[cid_idx]
        if (cid, day) in positive_rows:
            positives.append(positive_rows[cid, day])
        elif day in buy_sets[cid]:
            # Purchase day containing only unmodeled products: excluded from val_meta,
            # so neither crash on lookup nor mislabel as an empty negative date.
            unmodeled_positive_days += 1
        else:
            owned, _ = _prior_owned_bn_before(cid, day, timelines, events, n_bn)
            negatives.append(DatedBasket(cid, ts, False, empty_bn, empty_bn, allowed,
                                         allowed & ~owned, empty_sku, sku_mask))
    return negatives, {"population_pairs": population, "sample_pairs": len(sampled),
                       "positive_rows": positives, "unmodeled_positive_days": unmodeled_positive_days,
                       "sampled_total": len(negatives)}


def sample_uniform_calendar_negative_dates(
    purchases: pd.DataFrame,
    product_ids: Sequence[str],
    universe: Mapping[str, Any],
    pool: RollingCandidatePool,
    *,
    positive_cases: Mapping[str, Sequence[DatedBasket]],
    train_cutoff: pd.Timestamp = TRAIN_CUTOFF_V2,
    test_start: pd.Timestamp = TEST_START_V2,
    neg_to_pos_ratio: float = 1.0,
    min_pool_size: int = SLATE_SIZE,
    seed: int = SEED,
) -> Tuple[Dict[str, List[DatedBasket]], Dict[str, Any]]:
    """Sample returning non-purchase dates UNIFORMLY without replacement over all eligible trading days.

    Strictly eliminates all future-peeking (`next_buf`), closed-interval (`pre_due`), and recency-window
    (`anchors[-8:]`) selection biases:
      - Training split inspects ONLY purchases `< train_cutoff` (zero validation leakage).
      - Validation split inspects ONLY purchases `< test_start` (zero held-out Test leakage).
      - Records exact `population_neg_pairs` and `neg_keep_rate` ($q_- = N_{\\text{neg,sampled}} / N_{\\text{neg,pop}}$)
        so `esmm_order_logits[:, 0]` receives the exact analytic Bayes log-odds shift $+\\log q_-$ at inference,
        and `h = 1..4` (`1_7d..31_60d`) gate losses receive exact bounded Horvitz-Thompson IPW (`w = q_-` on
        `Y_0 = 1` rows, `w = 1.0` on uniformly sampled `Y_0 = 0` rows).
    """
    validate_development_events(purchases, test_start)
    if float(neg_to_pos_ratio) < 0.0:
        raise ValueError(f"neg_to_pos_ratio must be >= 0, got {neg_to_pos_ratio}")

    train_cutoff_ts = pd.Timestamp(train_cutoff).normalize()
    test_start_ts = pd.Timestamp(test_start).normalize()
    p_dates_norm = pd.to_datetime(purchases["purchase_date"], format="mixed").dt.normalize()
    train_purchases = purchases.loc[p_dates_norm < train_cutoff_ts]
    n_bn = int(universe["num_base_names"])
    pid_to_bn_arr = np.asarray(universe["pid_idx_to_bn_idx"], dtype=np.int64)
    pid_arr = np.asarray(product_ids)

    neg_cases: Dict[str, List[DatedBasket]] = {"train": [], "val": []}
    stats: Dict[str, Any] = {}

    for split_i, split in enumerate(("train", "val")):
        n_pos = len(positive_cases[split])
        target_total = int(round(n_pos * float(neg_to_pos_ratio)))
        if target_total == 0:
            stats[split] = {
                "sampling_mode": "uniform_calendar",
                "positive_orders": n_pos,
                "target_requested": 0,
                "sampled_total": 0,
                "population_pairs": 0,
                "population_pos_pairs": 0,
                "population_neg_pairs": 0,
                "neg_keep_rate": 1.0,
                "bayes_logit_shift_1d": 0.0,
                "actual_neg_share": 0.0,
            }
            continue

        split_purchases = train_purchases if split == "train" else purchases
        timelines, buy_sets, events = _precompute_customer_timelines(split_purchases, universe)
        customers = sorted(timelines, key=lambda cid: (timelines[cid][0], cid))
        first_days = np.asarray([timelines[cid][0] for cid in customers], dtype=np.int64)
        cid_to_idx = {cid: idx for idx, cid in enumerate(customers)}

        split_trading_days = sorted(
            pd.Timestamp(dt)
            for dt in pd.to_datetime(split_purchases["purchase_date"], format="mixed").dt.normalize().unique()
            if (pd.Timestamp(dt) < train_cutoff_ts if split == "train" else train_cutoff_ts <= pd.Timestamp(dt) < test_start_ts)
        )

        # Count exact returning buy days per trading day inside the eligible population
        buys_per_day: Dict[int, int] = defaultdict(int)
        for cid, bset in buy_sets.items():
            f_day = timelines[cid][0]
            for bday in bset:
                if bday > f_day:
                    buys_per_day[bday] += 1

        calendar: List[Tuple[pd.Timestamp, int, np.ndarray, np.ndarray]] = []
        cumulative: List[int] = []
        population_pairs = 0
        population_pos_pairs = 0
        for ts in split_trading_days:
            day = int((ts - PURCHASE_DATE_ORIGIN).days)
            count = int(first_days.searchsorted(day, side="left"))
            if count <= 0:
                continue
            elig_pids = pool.eligible_on(ts)
            sku_mask = np.isin(pid_arr, list(elig_pids))
            allowed = np.zeros(n_bn, dtype=bool)
            allowed[pid_to_bn_arr[sku_mask]] = True
            if int(allowed.sum()) < int(min_pool_size):
                continue
            calendar.append((ts, day, allowed, sku_mask))
            population_pairs += count
            population_pos_pairs += int(buys_per_day.get(day, 0))
            cumulative.append(population_pairs)

        population_neg_pairs = max(0, population_pairs - population_pos_pairs)
        if population_neg_pairs < target_total:
            raise ValueError(
                f"{split} uniform_calendar has only {population_neg_pairs} eligible returning non-buy pairs, "
                f"requested {target_total}."
            )

        cum_arr = np.asarray(cumulative, dtype=np.int64)
        starts_arr = np.asarray([0, *cumulative[:-1]], dtype=np.int64)
        rng = np.random.default_rng(int(seed) + 1009 * (split_i + 1))

        picked_ids: set[int] = set()
        picked_pairs: List[Tuple[int, int]] = []  # (slot, cid_idx)
        while len(picked_pairs) < target_total:
            need = target_total - len(picked_pairs)
            # Oversample slightly to account for ~1.3% buy-day rejections & rare collisions
            draw_n = min(population_pairs, max(need + 64, int(math.ceil(need * 1.08))))
            draws = rng.integers(0, population_pairs, size=draw_n, dtype=np.int64)
            slots = np.searchsorted(cum_arr, draws, side="right")
            cid_idxs = draws - starts_arr[slots]
            for raw_id, slot, c_idx in zip(draws.tolist(), slots.tolist(), cid_idxs.tolist(), strict=True):
                if raw_id in picked_ids:
                    continue
                _, day_int, _, _ = calendar[slot]
                cid = customers[c_idx]
                if day_int in buy_sets[cid]:
                    continue
                picked_ids.add(raw_id)
                picked_pairs.append((slot, c_idx))
                if len(picked_pairs) == target_total:
                    break

        picked_pairs.sort(key=lambda sc: (calendar[sc[0]][1], customers[sc[1]]))
        empty_bn = np.zeros(n_bn, dtype=bool)
        empty_sku = np.zeros(len(product_ids), dtype=bool)
        for slot, c_idx in picked_pairs:
            ts, day_int, allowed_bn, allowed_sku = calendar[slot]
            cid = customers[c_idx]
            prior_bn, is_first = _prior_owned_bn_before(cid, day_int, timelines, events, n_bn)
            if is_first:
                raise AssertionError(f"Uniform negative date ({cid}, {ts.date()}) unexpectedly precedes first order.")
            neg_cases[split].append(
                DatedBasket(
                    customer=cid,
                    date=ts,
                    first=False,
                    target=empty_bn.copy(),
                    new=empty_bn.copy(),
                    allowed=allowed_bn.copy(),
                    unseen=(allowed_bn & (~prior_bn)),
                    sku_target=empty_sku.copy(),
                    sku_allowed=allowed_sku.copy(),
                )
            )

        n_sampled = len(neg_cases[split])
        neg_keep_rate = float(n_sampled / max(population_neg_pairs, 1))
        stats[split] = {
            "sampling_mode": "uniform_calendar",
            "positive_orders": n_pos,
            "target_requested": target_total,
            "sampled_total": n_sampled,
            "population_pairs": int(population_pairs),
            "population_pos_pairs": int(population_pos_pairs),
            "population_neg_pairs": int(population_neg_pairs),
            "real_returning_buy_rate": float(population_pos_pairs / max(population_pairs, 1)),
            "neg_keep_rate": neg_keep_rate,
            "bayes_logit_shift_1d": float(math.log(max(neg_keep_rate, 1e-12))),
            "actual_neg_share": float(n_sampled / max(n_pos + n_sampled, 1)),
        }

    return neg_cases, stats


def _negative_cache_identity(
    *,
    shared_meta: Mapping[str, Any],
    tr_meta: Mapping[str, Any],
    va_meta: Mapping[str, Any],
    commercial_sha256: str,
    neg_to_pos_ratio: float,
    pre_due_negative_fraction: float,
    min_days_after_prev_purchase: int,
    min_days_before_next_purchase: int,
    min_gap_fraction_before_next: float,
    max_gap_fraction_after_prev: float,
    max_buffer_days: int,
    min_pool_size: int,
    seed: int,
    train_cutoff: pd.Timestamp,
    test_start: pd.Timestamp,
    sampling_mode: str = "stratified",
) -> str:
    payload: Dict[str, Any] = {
        "version": NEGATIVE_DATE_CACHE_VERSION,
        "neg_to_pos_ratio": float(neg_to_pos_ratio),
        "pre_due_negative_fraction": float(pre_due_negative_fraction),
        "min_days_after_prev_purchase": int(min_days_after_prev_purchase),
        "min_days_before_next_purchase": int(min_days_before_next_purchase),
        "min_gap_fraction_before_next": float(min_gap_fraction_before_next),
        "max_gap_fraction_after_prev": float(max_gap_fraction_after_prev),
        "max_buffer_days": int(max_buffer_days),
        "min_pool_size": int(min_pool_size),
        "seed": int(seed),
        "train_cutoff": str(pd.Timestamp(train_cutoff).normalize()),
        "test_start": str(pd.Timestamp(test_start).normalize()),
        "num_base_names": int(shared_meta["universe"]["num_base_names"]),
        "base_names": list(shared_meta["universe"]["base_names"]),
        "train_pos_count": len(tr_meta["customer_ids"]),
        "val_pos_count": len(va_meta["customer_ids"]),
        "commercial_sha256": str(commercial_sha256),
        "volume_units": VOLUME_UNITS_VERSION,
    }
    if str(sampling_mode) != "stratified":
        payload["sampling_mode"] = str(sampling_mode)
    return json_digest(payload)


_FORK_CAND38_CTX: Dict[str, Any] = {}


def _resolve_safe_fork_workers(n_rows: int, *, max_workers: int = 8, min_rows_per_worker: int = 1000) -> int:
    """Return a memory-bounded Linux fork worker count (1 on non-Linux, low-RAM, small splits, or active CUDA)."""
    if sys.platform != "linux" or n_rows < min_rows_per_worker * 2:
        return 1
    try:
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            return 1
    except Exception:
        return 1
    cpu_cnt = os.cpu_count() or 1
    cpu_cap = max(1, min(int(max_workers), max(1, cpu_cnt - 2)))
    mem_cap = cpu_cap
    try:
        import psutil  # type: ignore

        avail_gb = psutil.virtual_memory().available / float(1024**3)
        # Budget ~4 GB headroom per worker so CoW dirty pages + memmap page cache never pressure RAM.
        mem_cap = max(1, int(avail_gb // 4.0))
    except Exception:
        mem_cap = min(cpu_cap, 2)
    row_cap = max(1, n_rows // int(min_rows_per_worker))
    return max(1, min(cpu_cap, mem_cap, row_cap))


def _cand38_fork_worker(bounds: Tuple[int, int]) -> Tuple[int, int, np.ndarray]:
    """Build a contiguous chronological slice of `cand_38` directly into the pre-created memmap."""
    start_i, end_i = bounds
    engine: NativeBaseNameFeatureEngine = _FORK_CAND38_CTX["engine"]
    cids = _FORK_CAND38_CTX["cids"]
    dates = _FORK_CAND38_CTX["dates"]
    cand_mm_path: Path = _FORK_CAND38_CTX["cand_mm_path"]
    n_cu = len(CUSTOMER_DYNAMIC_11_FEATURE_NAMES)

    # Reset engine tables cleanly inside this child before advancing to `dates[start_i]`.
    if getattr(engine, "_last_date", None) is not None:
        for tbl in (*engine._tables.values(), engine._complements):
            tbl.reset()
        engine._last_date = None

    cand_mm = np.lib.format.open_memmap(cand_mm_path, mode="r+")
    cust_chunk = np.empty((end_i - start_i, n_cu), dtype=np.float32)
    for offset, idx in enumerate(range(start_i, end_i)):
        c38, cu11 = engine.build_split(cids[idx], dates[idx])
        cand_mm[idx] = np.clip(c38, -65500.0, 65500.0).astype(np.float16)
        cust_chunk[offset] = cu11
        if (offset + 1) % 2500 == 0:
            cand_mm.flush()
    cand_mm.flush()
    del cand_mm
    return start_i, end_i, cust_chunk


def _build_split_cand38_memmap(
    *,
    engine: NativeBaseNameFeatureEngine,
    cids: Sequence[str],
    dates: Sequence[pd.Timestamp],
    cand_mm_path: Path,
    n_bn: int,
    split: str,
    max_workers: int = 8,
) -> np.ndarray:
    """Populate `cand_mm_path` (`float16`) and return `cust_11` (`float32`), using memory-bounded fork workers."""
    n_rows = len(cids)
    n_cu = len(CUSTOMER_DYNAMIC_11_FEATURE_NAMES)
    cust_11 = np.empty((n_rows, n_cu), dtype=np.float32)
    t_feat = time.perf_counter()

    workers = _resolve_safe_fork_workers(n_rows, max_workers=max_workers)
    if workers > 1:
        # Pre-create memmap file and close it before forking so children write disjoint slices safely.
        mm_init = np.lib.format.open_memmap(
            cand_mm_path,
            mode="w+",
            dtype=np.float16,
            shape=(n_rows, n_bn, len(CANDIDATE_38_FEATURE_NAMES)),
        )
        mm_init.flush()
        del mm_init

        chunk = (n_rows + workers - 1) // workers
        bounds_list = [(s, min(n_rows, s + chunk)) for s in range(0, n_rows, chunk)]
        print(
            f"[v2-neg] {split} features using {workers} CoW fork workers ({n_rows:,} rows)...",
            flush=True,
        )
        _FORK_CAND38_CTX.clear()
        _FORK_CAND38_CTX.update(
            {"engine": engine, "cids": cids, "dates": dates, "cand_mm_path": cand_mm_path}
        )
        try:
            ctx = mp.get_context("fork")
            pool = ctx.Pool(processes=workers)
            try:
                async_tasks = [pool.apply_async(_cand38_fork_worker, (b,)) for b in bounds_list]
                for task in async_tasks:
                    start_i, end_i, cust_chunk = task.get(timeout=3600.0)
                    cust_11[start_i:end_i] = cust_chunk
                pool.close()
                pool.join()
            except BaseException:
                pool.terminate()
                pool.join()
                raise
        finally:
            _FORK_CAND38_CTX.clear()
        print(
            f"[v2-neg] {split} features {n_rows:,}/{n_rows:,} done in {time.perf_counter() - t_feat:.1f}s ({workers} workers)",
            flush=True,
        )
        return np.nan_to_num(cust_11, nan=0.0, posinf=1.0, neginf=-1.0)

    cand_mm = np.lib.format.open_memmap(
        cand_mm_path,
        mode="w+",
        dtype=np.float16,
        shape=(n_rows, n_bn, len(CANDIDATE_38_FEATURE_NAMES)),
    )
    for i, (cid, date) in enumerate(zip(cids, dates, strict=True)):
        c38, cu11 = engine.build_split(cid, date)
        cand_mm[i] = np.clip(c38, -65500.0, 65500.0).astype(np.float16)
        cust_11[i] = cu11
        if (i + 1) % 10000 == 0 or (i + 1) == n_rows:
            cand_mm.flush()
            print(
                f"[v2-neg] {split} features {i + 1:,}/{n_rows:,} ({time.perf_counter() - t_feat:.1f}s)",
                flush=True,
            )
    del cand_mm
    return np.nan_to_num(cust_11, nan=0.0, posinf=1.0, neginf=-1.0)


def _run_extra5_and_timing_parallel(
    *,
    comm_dev_raw: pd.DataFrame,
    dev_purchases: pd.DataFrame,
    catalogue: pd.DataFrame,
    universe: Mapping[str, Any],
    reg_map: Mapping[str, int],
    ind_map: Mapping[str, int],
    gap_priors: Mapping[str, Any],
    neg_metas: Mapping[str, Mapping[str, Any]],
    extra_paths: Mapping[str, Path],
    timing_paths: Mapping[str, Path],
    test_start: pd.Timestamp,
) -> Dict[str, torch.Tensor]:
    """Run independent `extra_cand_5` and `replenishment_timing` builders concurrently when RAM permits."""
    total_rows = sum(len(m["customer_ids"]) for m in neg_metas.values())
    if _resolve_safe_fork_workers(total_rows, max_workers=2, min_rows_per_worker=1000) >= 2:
        ctx = mp.get_context("fork")
        err_q: Any = ctx.Queue()

        def _extra_proc() -> None:
            try:
                compute_extra_cand_5_arrays(
                    commercial_events=comm_dev_raw,
                    universe=universe,
                    customer_region_map=reg_map,
                    customer_industry_map=ind_map,
                    splits=neg_metas,
                    out_paths=extra_paths,
                    test_start=test_start,
                )
                err_q.put(None)
            except BaseException as exc:  # pragma: no cover
                msg = f"{type(exc).__name__}: {exc}"
                if len(msg) > 4096:
                    msg = msg[:4096] + "... [truncated]"
                err_q.put(msg)

        p = ctx.Process(target=_extra_proc)
        p.start()
        err: Optional[str] = None
        got_msg = False
        try:
            neg_cust_timing = compute_replenishment_timing_arrays(
                dev_purchases=dev_purchases,
                catalogue=catalogue,
                universe=universe,
                priors=gap_priors,
                splits=neg_metas,
                item_out_paths=timing_paths,
                test_start=test_start,
            )
            # Drain error queue BEFORE join() so even large child error payloads can never deadlock the pipe.
            deadline = time.perf_counter() + 3600.0
            while True:
                try:
                    err = err_q.get(timeout=0.5)
                    got_msg = True
                    break
                except Exception:
                    if not p.is_alive():
                        break
                    if time.perf_counter() > deadline:
                        p.terminate()
                        raise TimeoutError("Parallel extra_cand_5 builder timed out after 3600s.")
            if not got_msg:
                try:
                    err = err_q.get_nowait()
                    got_msg = True
                except Exception:
                    pass
        except BaseException:
            if p.is_alive():
                p.terminate()
            raise
        finally:
            p.join(timeout=10.0)
            if p.is_alive():
                p.kill()
                p.join()
            err_q.close()
        if p.exitcode != 0 or err is not None:
            raise RuntimeError(f"Parallel extra_cand_5 builder failed (exit={p.exitcode}): {err}")
        return neg_cust_timing

    compute_extra_cand_5_arrays(
        commercial_events=comm_dev_raw,
        universe=universe,
        customer_region_map=reg_map,
        customer_industry_map=ind_map,
        splits=neg_metas,
        out_paths=extra_paths,
        test_start=test_start,
    )
    return compute_replenishment_timing_arrays(
        dev_purchases=dev_purchases,
        catalogue=catalogue,
        universe=universe,
        priors=gap_priors,
        splits=neg_metas,
        item_out_paths=timing_paths,
        test_start=test_start,
    )


def build_or_load_negative_date_cache(
    *,
    prepared_root: Path = PREPARED_ROOT,
    commercial_parquet_path: Path = COMMERCIAL_DEV_PARQUET_PATH,
    raw_items_path: Path = RAW_ITEMS_PATH,
    raw_customers_path: Path = RAW_CUSTOMERS_PATH,
    dev_purchases: Optional[pd.DataFrame] = None,
    companies: Optional[pd.DataFrame] = None,
    company_texts: Optional[Mapping[str, np.ndarray]] = None,
    neg_order_share: Optional[float] = 0.5,
    neg_to_pos_ratio: Optional[float] = None,
    pre_due_negative_fraction: float = 0.5,
    min_days_after_prev_purchase: int = 1,
    min_days_before_next_purchase: int = 3,
    min_gap_fraction_before_next: float = 0.2,
    max_gap_fraction_after_prev: float = 0.8,
    max_buffer_days: int = 14,
    min_pool_size: int = SLATE_SIZE,
    seed: int = SEED,
    train_cutoff: pd.Timestamp = TRAIN_CUTOFF_V2,
    test_start: pd.Timestamp = TEST_START_V2,
    force: bool = False,
    calendar_sample_size: Optional[int] = None,
    sampling_mode: str = "stratified",
) -> Tuple[Path, Dict[str, Any]]:
    """Build or reuse sealed negative-date feature memmaps & metadata under `prepared_root/negative_dates/`."""
    if sampling_mode not in ("stratified", "uniform_calendar"):
        raise ValueError(f"Unsupported sampling_mode={sampling_mode!r}; expected 'stratified' or 'uniform_calendar'.")
    eff_ratio = (
        float(neg_to_pos_ratio)
        if neg_to_pos_ratio is not None
        else neg_share_to_ratio(0.5 if neg_order_share is None else float(neg_order_share))
    )
    eff_share = float(eff_ratio / (1.0 + eff_ratio))
    prepared_root = Path(prepared_root)
    shared_meta, tr_meta, va_meta = load_prepared_metadata(
        prepared_root, train_cutoff=train_cutoff, test_start=test_start
    )
    if dev_purchases is None:
        dev_purchases = load_v2_development_purchases()
    validate_development_events(dev_purchases, test_start)
    catalogue = load_enriched_catalogue(raw_items_path, descriptions_path=None)
    if companies is None:
        companies = load_enriched_companies(raw_customers_path, purchases=dev_purchases, minimum_purchases=0)
    if company_texts is None:
        if COMPANY_TEXT_PARQUET_PATH.is_file():
            company_texts = ensure_company_text_embeddings(companies)
        else:
            company_texts = {}
            for sm in (tr_meta, va_meta):
                embs = sm["text_embedding"].cpu().numpy()
                for cid, emb in zip(sm["customer_ids"], embs, strict=True):
                    company_texts[str(cid)] = emb

    comm_sha = file_digest(commercial_parquet_path)
    sampling_identity = _negative_cache_identity(
        shared_meta=shared_meta,
        tr_meta=tr_meta,
        va_meta=va_meta,
        commercial_sha256=comm_sha,
        neg_to_pos_ratio=eff_ratio,
        pre_due_negative_fraction=pre_due_negative_fraction,
        min_days_after_prev_purchase=min_days_after_prev_purchase,
        min_days_before_next_purchase=min_days_before_next_purchase,
        min_gap_fraction_before_next=min_gap_fraction_before_next,
        max_gap_fraction_after_prev=max_gap_fraction_after_prev,
        max_buffer_days=max_buffer_days,
        min_pool_size=min_pool_size,
        seed=seed,
        train_cutoff=train_cutoff,
        test_start=test_start,
        sampling_mode=sampling_mode,
    )
    identity = input_digest((sampling_identity, calendar_sample_size, REPLENISHMENT_TIMING_CACHE_VERSION,
                             shared_meta, tr_meta, va_meta, dev_purchases, catalogue, companies, company_texts))
    namespace = "negative_dates" if calendar_sample_size is None else "returning_calendar"
    cache_dir = prepared_root / namespace / identity
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"

    split_names = ("train", "val") if calendar_sample_size is None else ("val",)
    expected_files = [f"neg_{split}_{suffix}" for split in split_names
                      for suffix in ("meta.pt", "cand_38.npy", "extra_cand_5.npy", "item_timing_2.npy")]
    if not force and manifest_path.is_file() and all((cache_dir / f).is_file() for f in expected_files):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("identity") == identity and all(
            manifest.get("output_sha256", {}).get(f) == file_digest(cache_dir / f) for f in expected_files
        ):
            print(f"[v2-neg] Reusing verified negative-date cache -> {manifest_path}", flush=True)
            return cache_dir, manifest

    t0 = time.perf_counter()
    test_start_ts = pd.Timestamp(test_start).normalize()
    date_field = ds.field("purchase_date")
    if ds.dataset(commercial_parquet_path, format="parquet").count_rows(
        filter=date_field.is_null() | (date_field >= test_start_ts)
    ):
        raise ValueError(f"Development events only (< {test_start_ts.date()}).")
    comm_dev_raw = pd.read_parquet(commercial_parquet_path, filters=[("purchase_date", "<", test_start_ts)])

    universe = shared_meta["universe"]
    product_ids = list(shared_meta["product_ids"])
    reps = np.asarray(shared_meta["reps"], dtype=np.int64)
    vocabs = shared_meta["vocabs"]
    n_bn = int(universe["num_base_names"])

    pool = RollingCandidatePool(catalogue, dev_purchases)
    allowed_train_pids = observed_pack_ids(pool.first_sales, train_cutoff)
    assert allowed_train_pids is not None

    observed_catalogue = catalogue.loc[catalogue["product_id"].isin(allowed_train_pids)]
    representatives = catalogue.set_index("product_id").loc[np.asarray(product_ids)[reps]].reset_index()
    representatives = representatives.loc[representatives["product_id"].isin(allowed_train_pids)]

    commercial = aligned_commercial_events(comm_dev_raw, dev_purchases, test_start=test_start)
    canon_dev_purchases = convert_purchases_to_canonical_volume(dev_purchases, catalogue, universe)
    engine = NativeBaseNameFeatureEngine(
        canon_dev_purchases,
        commercial,
        catalogue,
        companies,
        product_ids,
        universe,
        reps,
        allowed_member_pids=allowed_train_pids,
        frozen_v5_replay=False,
        test_start=test_start,
    )
    familiarity = FamiliarityStore(
        dev_purchases, observed_catalogue, np.asarray(product_ids)[reps], tuple(ATTRIBUTE_COLUMNS)
    )
    profiles = build_customer_metadata(companies, vocabs)

    gap_priors = compute_train_only_replenishment_priors(
        dev_purchases, universe, catalogue, train_cutoff=train_cutoff
    )
    if calendar_sample_size is not None:
        calendar_neg, stats = sample_returning_calendar(
            dev_purchases, product_ids, universe, pool, va_meta, train_cutoff=train_cutoff,
            test_start=test_start, min_pool_size=min_pool_size, sample_size=calendar_sample_size, seed=seed,
        )
        neg_cases, sample_stats = {"val": calendar_neg}, {"val": stats}
    else:
        pos_counts_stub = {
            "train": [
                DatedBasket(c, pd.Timestamp(train_cutoff), False, np.empty(0), np.empty(0), np.empty(0), np.empty(0), np.empty(0), np.empty(0))
                for c in tr_meta["customer_ids"]
            ],
            "val": [
                DatedBasket(c, pd.Timestamp(train_cutoff), False, np.empty(0), np.empty(0), np.empty(0), np.empty(0), np.empty(0), np.empty(0))
                for c in va_meta["customer_ids"]
            ],
        }
        if sampling_mode == "uniform_calendar":
            neg_cases, sample_stats = sample_uniform_calendar_negative_dates(
                dev_purchases,
                product_ids,
                universe,
                pool,
                positive_cases=pos_counts_stub,
                train_cutoff=train_cutoff,
                test_start=test_start,
                neg_to_pos_ratio=eff_ratio,
                min_pool_size=min_pool_size,
                seed=seed,
            )
        else:
            neg_cases, sample_stats = sample_negative_date_cases(
                dev_purchases,
                product_ids,
                universe,
                pool,
                positive_cases=pos_counts_stub,
                train_cutoff=train_cutoff,
                test_start=test_start,
                neg_to_pos_ratio=eff_ratio,
                pre_due_negative_fraction=pre_due_negative_fraction,
                min_days_after_prev_purchase=min_days_after_prev_purchase,
                min_days_before_next_purchase=min_days_before_next_purchase,
                min_gap_fraction_before_next=min_gap_fraction_before_next,
                max_gap_fraction_after_prev=max_gap_fraction_after_prev,
                max_buffer_days=max_buffer_days,
                fallback_cust_median_gap_days=gap_priors["global_cust_median_gap_days"],
                min_pool_size=min_pool_size,
                seed=seed,
            )
    print(f"[v2-neg] Sampled negative dates: {sample_stats}", flush=True)

    reg_map, ind_map = _build_customer_region_industry_maps(
        tr_meta, va_meta, companies=companies, vocabs=vocabs
    )
    neg_metas: Dict[str, Dict[str, Any]] = {}

    for split in split_names:
        rows = neg_cases[split]
        n_rows = len(rows)
        cand_mm_path = cache_dir / f"neg_{split}_cand_38.npy"
        if n_rows == 0:
            raise ValueError(f"No negative date samples could be generated for split={split!r}.")

        cids, dates, first, targets, new, allowed, unseen, _, _ = zip(*rows, strict=True)
        days = [(dt - PURCHASE_DATE_ORIGIN).days for dt in dates]

        pos_meta = tr_meta if split == "train" else va_meta
        pos_keys = set(zip(pos_meta["customer_ids"], pos_meta["prediction_days"].int().tolist(), strict=True))
        neg_keys = set(zip(cids, days, strict=True))
        overlap = pos_keys & neg_keys
        if overlap:
            raise ValueError(f"Negative dates overlapped with positive baskets in {split}: {len(overlap)} rows.")

        print(f"[v2-neg] Building {split} negative sequences & features ({n_rows:,} empty dates)...", flush=True)
        sequences = build_base_name_sequences(
            canon_dev_purchases,
            cids,
            days,
            universe,
            representatives,
            vocabs["category_vocab"],
            vocabs["subcategory_vocab"],
            vocabs["business_line_vocab"],
            quantity_log_cap=SEQ_QTY_CAP_CANONICAL,
            frozen_v5_replay=False,
            test_start=test_start,
        )
        sequences["sequence"][..., 3:5] = 0.0

        cust_11 = _build_split_cand38_memmap(
            engine=engine,
            cids=cids,
            dates=dates,
            cand_mm_path=cand_mm_path,
            n_bn=n_bn,
            split=split,
        )

        payload: Dict[str, Any] = {
            "customer_ids": list(cids),
            "prediction_days": torch.tensor(days, dtype=torch.float32),
            "first_observed": torch.tensor(first, dtype=torch.bool),
            "is_negative_date": torch.ones(n_rows, dtype=torch.bool),
            "target_bn": torch.from_numpy(np.stack(targets)),
            "new_target_bn": torch.from_numpy(np.stack(new)),
            "allowed_bn": torch.from_numpy(np.stack(allowed)),
            "unseen_bn": torch.from_numpy(np.stack(unseen)),
            "cand_38_path": str(cand_mm_path),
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
            **sequences,
        }
        validate_dated_split(payload, split, train_cutoff=train_cutoff, test_start=test_start)
        if bool(payload["target_bn"].any()):
            raise ValueError(f"Negative split {split} unexpectedly contains positive targets.")

        if split == "train":
            aux_60d_sku = build_strict_60d_aux_labels(
                dev_purchases,
                cids,
                days,
                product_ids,
                train_cutoff=train_cutoff,
                test_start=test_start,
            )
            payload["aux_60d_bn"] = _collapse_bool_matrix_to_bn(
                aux_60d_sku, universe["bn_to_member_pid_indices"]
            )
            payload["full_window"] = (
                payload["prediction_days"] <= (pd.Timestamp(train_cutoff) - PURCHASE_DATE_ORIGIN).days - 60
            )
        neg_metas[split] = payload

    # Release feature engine & familiarity store BEFORE spawning extra_cand_5 + timing workers to minimize peak RAM
    del engine, familiarity
    gc.collect()

    with TemporaryDirectory(dir=cache_dir) as scratch:
        extra_paths = {s: Path(scratch) / f"neg_{s}_extra_cand_5.npy" for s in split_names}
        timing_paths = {s: Path(scratch) / f"neg_{s}_item_timing_2.npy" for s in split_names}
        neg_cust_timing = _run_extra5_and_timing_parallel(
            comm_dev_raw=comm_dev_raw,
            dev_purchases=dev_purchases,
            catalogue=catalogue,
            universe=universe,
            reg_map=reg_map,
            ind_map=ind_map,
            gap_priors=gap_priors,
            neg_metas=neg_metas,
            extra_paths=extra_paths,
            timing_paths=timing_paths,
            test_start=test_start,
        )
        for path in (*extra_paths.values(), *timing_paths.values()):
            path.replace(cache_dir / path.name)

    for split in split_names:
        neg_metas[split]["extra_cand_5_path"] = str(cache_dir / f"neg_{split}_extra_cand_5.npy")
        neg_metas[split]["item_timing_2_path"] = str(cache_dir / f"neg_{split}_item_timing_2.npy")
        neg_metas[split]["cust_timing_4"] = neg_cust_timing[split]
        atomic_torch_save(neg_metas[split], cache_dir / f"neg_{split}_meta.pt")

    manifest = {
        "version": NEGATIVE_DATE_CACHE_VERSION,
        "volume_units": VOLUME_UNITS_VERSION,
        "identity": identity,
        "neg_order_share": None if calendar_sample_size is not None else float(eff_share),
        "neg_to_pos_ratio": float(eff_ratio),
        "pre_due_negative_fraction": float(pre_due_negative_fraction),
        "min_days_after_prev_purchase": int(min_days_after_prev_purchase),
        "min_days_before_next_purchase": int(min_days_before_next_purchase),
        "min_gap_fraction_before_next": float(min_gap_fraction_before_next),
        "max_gap_fraction_after_prev": float(max_gap_fraction_after_prev),
        "max_buffer_days": int(max_buffer_days),
        "min_pool_size": int(min_pool_size),
        "seed": int(seed),
        "train_cutoff": str(pd.Timestamp(train_cutoff).normalize()),
        "test_start": str(pd.Timestamp(test_start).normalize()),
        "heldout_access": False,
        "sampling_stats": sample_stats,
        "output_sha256": {f: file_digest(cache_dir / f) for f in expected_files},
        "elapsed_seconds": float(time.perf_counter() - t0),
    }
    atomic_json(manifest, manifest_path, overwrite=True)
    print(f"[v2-neg] Sealed negative-date cache in {manifest['elapsed_seconds']:.1f}s -> {manifest_path}", flush=True)
    return cache_dir, manifest


def load_negative_date_cache(
    cache_dir: Path,
    *,
    train_cutoff: pd.Timestamp = TRAIN_CUTOFF_V2,
    test_start: pd.Timestamp = TEST_START_V2,
    in_memory: bool = False,
) -> Tuple[
    Dict[str, Any],
    Dict[str, Any],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
    Optional[np.ndarray],
    Dict[str, Any],
]:
    """Load and validate a sealed negative-date cache directory (including optional `item_timing_4` memmaps)."""
    cache_dir = Path(cache_dir)
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    neg_tr_meta = torch.load(cache_dir / "neg_train_meta.pt", map_location="cpu", weights_only=False)
    neg_va_meta = torch.load(cache_dir / "neg_val_meta.pt", map_location="cpu", weights_only=False)
    validate_dated_split(neg_tr_meta, "train", train_cutoff=train_cutoff, test_start=test_start)
    validate_dated_split(neg_va_meta, "val", train_cutoff=train_cutoff, test_start=test_start)
    if bool(neg_tr_meta["target_bn"].any()) or bool(neg_va_meta["target_bn"].any()):
        raise ValueError("Loaded negative-date cache contains positive targets.")

    mmap_mode = None if in_memory else "r"
    neg_tr_c38 = np.load(cache_dir / "neg_train_cand_38.npy", mmap_mode=mmap_mode)
    neg_va_c38 = np.load(cache_dir / "neg_val_cand_38.npy", mmap_mode=mmap_mode)
    neg_tr_e5 = np.load(cache_dir / "neg_train_extra_cand_5.npy", mmap_mode=mmap_mode)
    neg_va_e5 = np.load(cache_dir / "neg_val_extra_cand_5.npy", mmap_mode=mmap_mode)
    tr_it2_p = cache_dir / "neg_train_item_timing_2.npy"
    va_it2_p = cache_dir / "neg_val_item_timing_2.npy"
    neg_tr_it2 = np.load(tr_it2_p, mmap_mode=mmap_mode) if tr_it2_p.is_file() else None
    neg_va_it2 = np.load(va_it2_p, mmap_mode=mmap_mode) if va_it2_p.is_file() else None
    return neg_tr_meta, neg_va_meta, neg_tr_c38, neg_va_c38, neg_tr_e5, neg_va_e5, neg_tr_it2, neg_va_it2, manifest


def load_returning_calendar_cache(
    cache_dir: Path,
    *,
    train_cutoff: pd.Timestamp = TRAIN_CUTOFF_V2,
    test_start: pd.Timestamp = TEST_START_V2,
    in_memory: bool = False,
) -> Tuple[
    Dict[str, Any],
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
    List[int],
    Dict[str, Any],
]:
    """Load a sealed validation-only returning customer-by-trading-day calendar cache."""
    cache_dir = Path(cache_dir)
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    neg_va_meta = torch.load(cache_dir / "neg_val_meta.pt", map_location="cpu", weights_only=False)
    validate_dated_split(neg_va_meta, "val", train_cutoff=train_cutoff, test_start=test_start)
    if bool(neg_va_meta["target_bn"].any()):
        raise ValueError("Loaded returning calendar cache contains positive targets in negative split.")
    mmap_mode = None if in_memory else "r"
    neg_va_c38 = np.load(cache_dir / "neg_val_cand_38.npy", mmap_mode=mmap_mode)
    neg_va_e5 = np.load(cache_dir / "neg_val_extra_cand_5.npy", mmap_mode=mmap_mode)
    va_it2_p = cache_dir / "neg_val_item_timing_2.npy"
    neg_va_it2 = np.load(va_it2_p, mmap_mode=mmap_mode) if va_it2_p.is_file() else None
    pos_rows = [int(i) for i in manifest["sampling_stats"]["val"]["positive_rows"]]
    return neg_va_meta, neg_va_c38, neg_va_e5, neg_va_it2, pos_rows, manifest


def slice_split_meta(meta: Mapping[str, Any], row_indices: Sequence[int]) -> Dict[str, Any]:
    """Slice all per-row tensors and lists in a prepared split metadata dict to `row_indices`."""
    idx_list = [int(i) for i in row_indices]
    idx_t = torch.tensor(idx_list, dtype=torch.long)
    n_rows = len(meta["customer_ids"])
    out: Dict[str, Any] = {}
    for k, v in meta.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == n_rows:
            out[k] = v[idx_t]
        elif isinstance(v, list) and len(v) == n_rows:
            out[k] = [v[i] for i in idx_list]
        else:
            out[k] = v
    return out


def build_mixed_wave2_batch(
    *,
    global_indices: np.ndarray,
    pos_meta: Mapping[str, Any],
    neg_meta: Mapping[str, Any],
    pos_cand38_mm: np.ndarray,
    pos_extra5_mm: np.ndarray,
    neg_cand38_mm: np.ndarray,
    neg_extra5_mm: np.ndarray,
    dev: torch.device,
    pos_item_timing2_mm: Optional[np.ndarray] = None,
    neg_item_timing2_mm: Optional[np.ndarray] = None,
    pos_cust_timing4: Optional[torch.Tensor] = None,
    neg_cust_timing4: Optional[torch.Tensor] = None,
    pos_item_last10_mm: Optional[np.ndarray] = None,
    neg_item_last10_mm: Optional[np.ndarray] = None,
    pos_cust_extra3: Optional[torch.Tensor] = None,
    neg_cust_extra3: Optional[torch.Tensor] = None,
    include_due_delta_features: bool = True,
    use_replenishment_timing_43: bool = True,
    use_repeat_rich_44: bool = False,
    product_prior_median_gap_days: Optional[np.ndarray] = None,
    product_prior_std_gap_days: Optional[np.ndarray] = None,
    fallback_cust_median_gap_days: float = 30.0,
    fallback_cust_std_gap_days: float = 15.0,
    pos_sample_weights: Optional[torch.Tensor] = None,
    neg_sample_weights: Optional[torch.Tensor] = None,
    pin_memory: bool = False,
    transfer_to_device: bool = True,
    cand_dtype: Optional[Any] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Assemble one mixed batch of positive baskets (`idx < n_pos`) and all-negative dates (`idx >= n_pos`).

    Feature schema modes:
      - `use_replenishment_timing_43=True` & `include_due_delta_features=True` (default):
          `candidate_features` is `(B, C, 43)` (`cand_43` timing: replaces deleted `base_sku_urgency` with
          `item_qty_due_z_norm` + appends `item_cycle_peak`; zero collinearity),
          `customer_features` is `(B, 11)` (`CUST_7` + `cust_timing_4`).
      - `use_replenishment_timing_43=False` & `include_due_delta_features=True` (legacy due-delta):
          `(B, C, 43)` & `(B, 8)`.
      - `include_due_delta_features=False` (legacy baseline):
          `(B, C, 42)` & `(B, 7)`.
    """
    n_pos = len(pos_meta["customer_ids"])
    idx_np = np.asarray(global_indices, dtype=np.int64)
    n_b = len(idx_np)
    is_neg = idx_np >= n_pos
    pos_pos = np.where(~is_neg)[0]
    neg_pos = np.where(is_neg)[0]
    p_rows = idx_np[pos_pos]
    n_rows = idx_np[neg_pos] - n_pos

    n_bn = int(pos_meta["allowed_bn"].shape[1])
    seq_len = int(pos_meta["attention_mask"].shape[1])
    text_dim = int(pos_meta["text_embedding"].shape[1])
    if include_due_delta_features and use_repeat_rich_44:
        cand_dim = NUM_CAND_44_FEATURES
        cust_dim = NUM_CUST_14_TIMING_FEATURES
    elif include_due_delta_features and use_replenishment_timing_43:
        cand_dim = NUM_CAND_43_TIMING_FEATURES
        cust_dim = NUM_CUST_11_TIMING_FEATURES
    elif include_due_delta_features:
        cand_dim = NUM_CAND_43_FEATURES
        cust_dim = NUM_CUST_8_FEATURES
    else:
        cand_dim = NUM_CAND_42_FEATURES
        cust_dim = NUM_CUST_7_FEATURES

    eff_cand_dtype = np.dtype(np.float32 if cand_dtype is None else cand_dtype)
    use_direct_pin = bool(pin_memory and dev.type == "cuda")
    if use_direct_pin:
        t_cand_dtype = torch.float16 if eff_cand_dtype == np.float16 else torch.float32
        cand_tensor = torch.empty((n_b, n_bn, cand_dim), dtype=t_cand_dtype, pin_memory=True)
        cand_out = cand_tensor.numpy()
    else:
        cand_out = np.empty((n_b, n_bn, cand_dim), dtype=eff_cand_dtype)
        cand_tensor = torch.from_numpy(cand_out)
    text_emb = torch.empty((n_b, text_dim), dtype=torch.float32)
    city_id = torch.empty((n_b,), dtype=torch.long)
    region_id = torch.empty((n_b,), dtype=torch.long)
    industry_id = torch.empty((n_b,), dtype=torch.long)
    cust_feats = torch.empty((n_b, cust_dim), dtype=torch.float32)
    sequence = torch.empty((n_b, seq_len, 9), dtype=torch.float32)
    attention_mask = torch.empty((n_b, seq_len), dtype=torch.long)
    seq_product_ids = torch.empty((n_b, seq_len), dtype=torch.long)
    seq_purchase_dates = torch.empty((n_b, seq_len), dtype=torch.float32)
    prediction_day = torch.empty((n_b,), dtype=torch.float32)
    allowed_bn = torch.empty((n_b, n_bn), dtype=torch.bool)
    unseen_bn = torch.empty((n_b, n_bn), dtype=torch.bool)
    target_bn = torch.empty((n_b, n_bn), dtype=torch.bool)
    first_observed = torch.empty((n_b,), dtype=torch.bool)
    has_aux = ("aux_60d_bn" in pos_meta) and ("aux_60d_bn" in neg_meta)
    aux_60d_bn = torch.zeros((n_b, n_bn), dtype=torch.bool) if has_aux else None
    full_window = torch.zeros((n_b,), dtype=torch.bool) if has_aux else None
    has_w = (pos_sample_weights is not None) or (neg_sample_weights is not None)
    sample_w = torch.ones((n_b,), dtype=torch.float32) if has_w else None

    def _fill(
        dst_np: np.ndarray,
        src_np: np.ndarray,
        meta: Mapping[str, Any],
        c38_mm: np.ndarray,
        e5_mm: np.ndarray,
        it2_mm: Optional[np.ndarray],
        cu4_t: Optional[torch.Tensor],
        l10_mm: Optional[np.ndarray],
        ce3_t: Optional[torch.Tensor],
        w_vec: Optional[torch.Tensor],
    ) -> None:
        if len(dst_np) == 0:
            return
        dst_t = torch.from_numpy(dst_np)
        src_t = torch.from_numpy(src_np)
        med_gap_t = meta.get("cust_median_gap_days")
        med_gap_slice = med_gap_t[src_t] if med_gap_t is not None else None
        # Fast single-pass in-place assembly when precomputed sidecar arrays exist (zero intermediate copies).
        if (
            include_due_delta_features
            and (use_replenishment_timing_43 or use_repeat_rich_44)
            and it2_mm is not None
            and (not use_repeat_rich_44 or l10_mm is not None)
        ):
            c38_s = c38_mm[src_np]
            e5_s = e5_mm[src_np]
            it2_s = it2_mm[src_np]
            cand_out[dst_np, :, :22] = c38_s[..., :22]
            cand_out[dst_np, :, 22:37] = c38_s[..., 23:]
            cand_out[dst_np, :, 37:42] = e5_s
            cand_out[dst_np, :, 4] = it2_s[..., 0]
            cand_out[dst_np, :, 42] = it2_s[..., 1]
            eff_cu4 = cu4_t if cu4_t is not None else meta.get("cust_timing_4")
            if eff_cu4 is not None:
                cu4_slice = eff_cu4[src_t]
            else:
                cu4_slice = fallback_cust_timing_4_from_sequence(
                    meta["prediction_days"][src_t],
                    meta["seq_purchase_dates"][src_t],
                    meta["attention_mask"][src_t],
                    med_gap_slice,
                    fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                    fallback_cust_std_gap_days=fallback_cust_std_gap_days,
                )
            if use_repeat_rich_44:
                assert l10_mm is not None
                l10_s = l10_mm[src_np]
                if l10_s.ndim == 3 and l10_s.shape[-1] == 1:
                    l10_s = l10_s[..., 0]
                cand_out[dst_np, :, 43] = np.clip(l10_s, 0.0, 1.0)
                eff_ce3 = ce3_t if ce3_t is not None else meta.get("cust_extra_3")
                if eff_ce3 is not None:
                    ce3_slice = eff_ce3[src_t]
                else:
                    ce3_slice = fallback_cust_extra_3_from_inputs(
                        meta["prediction_days"][src_t],
                        meta["seq_purchase_dates"][src_t],
                        meta["attention_mask"][src_t],
                        np.asarray(it2_s[..., 1], dtype=np.float32),
                        allowed_bn=meta["allowed_bn"][src_t],
                        cust_median_gap_days=med_gap_slice,
                        fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                        fallback_cust_std_gap_days=fallback_cust_std_gap_days,
                    )
                cust_feats[dst_t] = build_cust_14_timing_features(
                    meta["tabular_features"][src_t], cu4_slice, ce3_slice
                )
            else:
                cust_feats[dst_t] = build_cust_11_timing_features(meta["tabular_features"][src_t], cu4_slice)
        else:
            c42 = assemble_cand_42(c38_mm[src_np], e5_mm[src_np])
            if include_due_delta_features and (use_replenishment_timing_43 or use_repeat_rich_44):
                if it2_mm is not None:
                    it2_slice = np.asarray(it2_mm[src_np], dtype=np.float32)
                else:
                    it2_slice = fallback_item_timing_2_from_cand42(
                        c42,
                        product_prior_median_gap_days=product_prior_median_gap_days,
                        product_prior_std_gap_days=product_prior_std_gap_days,
                        fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                        fallback_cust_std_gap_days=fallback_cust_std_gap_days,
                    )
                c43 = assemble_cand_43_timing(c42, it2_slice)
                eff_cu4 = cu4_t if cu4_t is not None else meta.get("cust_timing_4")
                if eff_cu4 is not None:
                    cu4_slice = eff_cu4[src_t]
                else:
                    cu4_slice = fallback_cust_timing_4_from_sequence(
                        meta["prediction_days"][src_t],
                        meta["seq_purchase_dates"][src_t],
                        meta["attention_mask"][src_t],
                        med_gap_slice,
                        fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                        fallback_cust_std_gap_days=fallback_cust_std_gap_days,
                    )
                if use_repeat_rich_44:
                    if l10_mm is not None:
                        l10_slice = np.asarray(l10_mm[src_np], dtype=np.float32)
                    else:
                        l10_slice = fallback_item_last10_from_sequence(
                            meta["seq_product_ids"][src_t],
                            meta["seq_purchase_dates"][src_t],
                            meta["attention_mask"][src_t],
                            n_bn=n_bn,
                        )
                    cand_out[dst_np] = assemble_cand_44_repeat_rich(c43, l10_slice)
                    eff_ce3 = ce3_t if ce3_t is not None else meta.get("cust_extra_3")
                    if eff_ce3 is not None:
                        ce3_slice = eff_ce3[src_t]
                    else:
                        ce3_slice = fallback_cust_extra_3_from_inputs(
                            meta["prediction_days"][src_t],
                            meta["seq_purchase_dates"][src_t],
                            meta["attention_mask"][src_t],
                            it2_slice[..., 1],
                            allowed_bn=meta["allowed_bn"][src_t],
                            cust_median_gap_days=med_gap_slice,
                            fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                            fallback_cust_std_gap_days=fallback_cust_std_gap_days,
                        )
                    cust_feats[dst_t] = build_cust_14_timing_features(
                        meta["tabular_features"][src_t], cu4_slice, ce3_slice
                    )
                else:
                    cand_out[dst_np] = c43
                    cust_feats[dst_t] = build_cust_11_timing_features(meta["tabular_features"][src_t], cu4_slice)
            elif include_due_delta_features:
                cand_out[dst_np] = append_item_due_delta_feature(
                    c42,
                    med_gap_slice.cpu().numpy() if med_gap_slice is not None else None,
                    product_prior_median_gap_days=product_prior_median_gap_days,
                    fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                )
                cust_feats[dst_t] = build_cust_8_with_due_delta(
                    meta["tabular_features"][src_t],
                    meta["prediction_days"][src_t],
                    meta["seq_purchase_dates"][src_t],
                    meta["attention_mask"][src_t],
                    med_gap_slice,
                    fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                )
            else:
                cand_out[dst_np] = c42
                raw_cu = meta["tabular_features"][src_t]
                cust_feats[dst_t] = prune_cust_7(raw_cu) if raw_cu.shape[-1] == 11 else raw_cu
        text_emb[dst_t] = meta["text_embedding"][src_t].float()
        city_id[dst_t] = meta["city_id"][src_t]
        region_id[dst_t] = meta["region_id"][src_t]
        industry_id[dst_t] = meta["industry_id"][src_t]
        sequence[dst_t] = meta["sequence"][src_t]
        attention_mask[dst_t] = meta["attention_mask"][src_t]
        seq_product_ids[dst_t] = meta["seq_product_ids"][src_t]
        seq_purchase_dates[dst_t] = meta["seq_purchase_dates"][src_t]
        prediction_day[dst_t] = meta["prediction_days"][src_t]
        allowed_bn[dst_t] = meta["allowed_bn"][src_t].bool()
        unseen_bn[dst_t] = meta["unseen_bn"][src_t].bool()
        target_bn[dst_t] = meta["target_bn"][src_t].bool()
        first_observed[dst_t] = meta["first_observed"][src_t].bool()
        if aux_60d_bn is not None and full_window is not None:
            aux_60d_bn[dst_t] = meta["aux_60d_bn"][src_t].bool()
            full_window[dst_t] = meta["full_window"][src_t].bool()
        if sample_w is not None and w_vec is not None:
            sample_w[dst_t] = w_vec[src_t].float()

    _fill(
        pos_pos, p_rows, pos_meta, pos_cand38_mm, pos_extra5_mm,
        pos_item_timing2_mm, pos_cust_timing4, pos_item_last10_mm, pos_cust_extra3, pos_sample_weights,
    )
    _fill(
        neg_pos, n_rows, neg_meta, neg_cand38_mm, neg_extra5_mm,
        neg_item_timing2_mm, neg_cust_timing4, neg_item_last10_mm, neg_cust_extra3, neg_sample_weights,
    )

    is_neg_tensor = torch.from_numpy(is_neg)
    model_inputs_cpu: Dict[str, Any] = {
        "company_text_embedding": text_emb,
        "city_id": city_id,
        "region_id": region_id,
        "industry_id": industry_id,
        "customer_features": cust_feats,
        "sequence": sequence,
        "attention_mask": attention_mask,
        "seq_product_ids": seq_product_ids,
        "seq_purchase_dates": seq_purchase_dates,
        "prediction_day": prediction_day,
        "candidate_features": cand_tensor,
        "candidate_mask": allowed_bn,
    }
    targets_and_masks_cpu: Dict[str, Any] = {
        "allowed_bn": allowed_bn,
        "unseen_bn": unseen_bn,
        "target_bn": target_bn,
        "first_observed": first_observed,
        "is_negative_date": is_neg_tensor,
        "aux_60d_bn": aux_60d_bn,
        "full_window": full_window,
        "sample_weight": sample_w,
    }
    if pin_memory and dev.type == "cuda":
        for k, v in model_inputs_cpu.items():
            if isinstance(v, torch.Tensor) and not v.is_pinned():
                model_inputs_cpu[k] = v.pin_memory()
        for k, v in targets_and_masks_cpu.items():
            if k == "allowed_bn":
                targets_and_masks_cpu[k] = model_inputs_cpu["candidate_mask"]
            elif isinstance(v, torch.Tensor) and not v.is_pinned():
                targets_and_masks_cpu[k] = v.pin_memory()
    if not transfer_to_device:
        return model_inputs_cpu, targets_and_masks_cpu
    return move_mixed_batch_to_device(
        model_inputs_cpu,
        targets_and_masks_cpu,
        dev,
        non_blocking=bool(pin_memory and dev.type == "cuda"),
    )


def move_mixed_batch_to_device(
    model_inputs_cpu: Mapping[str, Any],
    targets_and_masks_cpu: Mapping[str, Any],
    dev: torch.device,
    *,
    non_blocking: bool = True,
    cand_to_float32: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Transfer a CPU (optionally pinned) mixed batch to `dev` with zero duplicate `allowed_bn` copy."""
    nb = bool(non_blocking and dev.type == "cuda")
    model_inputs: Dict[str, Any] = {}
    for k, v in model_inputs_cpu.items():
        if isinstance(v, torch.Tensor):
            t_dev = v.to(dev, non_blocking=nb)
            if k == "candidate_features" and cand_to_float32 and t_dev.dtype != torch.float32:
                # Transfer fp16 over PCIe first (half bandwidth), then cast on GPU in microseconds.
                t_dev = t_dev.float()
            model_inputs[k] = t_dev
        else:
            model_inputs[k] = v
    targets_and_masks: Dict[str, Any] = {}
    for k, v in targets_and_masks_cpu.items():
        if k == "allowed_bn" and "candidate_mask" in model_inputs:
            targets_and_masks[k] = model_inputs["candidate_mask"]
        elif isinstance(v, torch.Tensor):
            targets_and_masks[k] = v.to(dev, non_blocking=nb)
        else:
            targets_and_masks[k] = v
    return model_inputs, targets_and_masks


def iter_mixed_pos_neg_indices(
    n_pos: int,
    n_neg: int,
    batch_size: int,
    generator: torch.Generator,
    *,
    neg_epoch_subsample: Optional[int] = None,
) -> Iterator[np.ndarray]:
    """Yield globally shuffled index batches spanning positive (`[0, n_pos)`) and negative (`[n_pos, n_pos + n_neg)`)."""
    if neg_epoch_subsample is not None and 0 <= int(neg_epoch_subsample) < int(n_neg):
        neg_pick = torch.randperm(int(n_neg), generator=generator)[: int(neg_epoch_subsample)] + int(n_pos)
        all_idx = torch.cat([torch.arange(int(n_pos), dtype=torch.long), neg_pick], dim=0)
        order = all_idx[torch.randperm(len(all_idx), generator=generator)].numpy()
    else:
        order = torch.randperm(int(n_pos) + int(n_neg), generator=generator).numpy()
    for start in range(0, len(order), int(batch_size)):
        yield order[start : start + int(batch_size)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neg-share", type=float, default=0.5, help="Share of generated empty orders in total split (e.g. 0.50 or 0.30).")
    parser.add_argument("--neg-to-pos-ratio", type=float, default=None, help="Optional explicit N_neg/N_pos override.")
    parser.add_argument("--pre-due-negative-fraction", type=float, default=0.5)
    parser.add_argument("--min-days-after-prev-purchase", type=int, default=1)
    parser.add_argument("--min-days-before-next-purchase", type=int, default=3)
    parser.add_argument("--min-gap-fraction-before-next", type=float, default=0.2)
    parser.add_argument("--max-gap-fraction-after-prev", type=float, default=0.8)
    parser.add_argument("--max-buffer-days", type=int, default=14)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build_or_load_negative_date_cache(
        neg_order_share=args.neg_share,
        neg_to_pos_ratio=args.neg_to_pos_ratio,
        pre_due_negative_fraction=args.pre_due_negative_fraction,
        min_days_after_prev_purchase=args.min_days_after_prev_purchase,
        min_days_before_next_purchase=args.min_days_before_next_purchase,
        min_gap_fraction_before_next=args.min_gap_fraction_before_next,
        max_gap_fraction_after_prev=args.max_gap_fraction_after_prev,
        max_buffer_days=args.max_buffer_days,
        seed=args.seed,
        force=args.force,
    )


if __name__ == "__main__":
    main()
