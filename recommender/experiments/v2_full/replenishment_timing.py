"""Strictly causal (< as_of_date) replenishment timing features (`CUST_11` & `cand_43`) for `v2_full`.

Precomputes bounded nonlinear timing features using robust gap standard deviation (`sigma`) and
canonical-volume quantity adjustment so the fast bilinear cross-attention bias can interact with
replenishment timing directly without requiring a slow pairwise attention MLP.

Deleted / superseded redundant or zero-correlation features (NOT fed to the model):
  - `customer_overdue_ratio` (removed in `CUST_7`)
  - old naive `cust_due_delta_norm` (Pearson r=0.937 with `cust_due_z_norm`)
  - old naive `base_sku_urgency` (col 4 of `cand_42`, replaced in-place by `item_qty_due_z_norm`)
  - `item_due_z_norm` (Pearson r=0.929 with `item_qty_due_z_norm`; superseded by quantity-adjusted z)
  - `item_last_vs_avg_vol_norm` (near-zero standalone correlation r=-0.042; volume info folded into `item_qty_due_z_norm`)
  - raw `median_gap`, raw `std`/`IQR`, raw `last_vol`, raw `avg_vol`, raw `last_gap`, raw `n_gaps`

Kept orthogonal absolute-recency anchors (verified via train-only logistic CV):
  - `customer_age` (col 0 of `CUST_7`) and `days_since_last_base_sku_buy_norm` (col 3 of `cand_42`),
    because scale-free z-scores divide out absolute timescale (`7d` vs `180d` cycles).

Active derived timing features (ZERO collinear pairs |r| >= 0.80):
  - Customer Token 0 (`CUST_11 = CUST_7 + cust_timing_4`, 11D total):
      7. `cust_due_z_norm`    = tanh(z_cust / 2),  z_cust = (days_since_last - cust_med_gap) / sigma_cust
      8. `cust_cycle_peak`    = exp(-0.5 * z_cust^2)
      9. `cust_gap_trend`     = tanh((last_gap - cust_med_gap) / max(cust_med_gap, 7))
     10. `cust_cadence_conf`  = min(1, log1p(n_gaps) / log1p(20))
  - Per-Item Candidate (`cand_43`, keeps non-repeat cols 5..41 untouched for OptionAUnseenHead):
      4. `item_qty_due_z_norm` = tanh(z_item_qty / 2)   [replaces deleted `base_sku_urgency`; canonical-volume days-of-supply]
     42. `item_cycle_peak`     = exp(-0.5 * z_item^2)   [strongest single repeat timing signal, Train ROC-AUC 0.6981]
"""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from recommender.artifacts import atomic_json, file_digest, json_digest
from recommender.catalogue import load_product_catalogue
from recommender.experiments.roadmap_v2.parsed_spec_features import parse_pack_size_liters_kg
from recommender.sequences import DAYS_PER_YEAR, PURCHASE_DATE_ORIGIN
from recommender.shared_data import atomic_torch_save

from .cache_persistence import SealedCache
from .config import (
    PREPARED_ROOT,
    RAW_ITEMS_PATH,
    SEQ_QTY_CAP_CANONICAL,
    TEST_START_V2,
    TRAIN_CUTOFF_V2,
    VOLUME_UNITS_VERSION,
    load_v2_development_purchases,
)
from .extra_features import (
    CAND_42_FEATURE_NAMES,
    CUST_7_FEATURE_NAMES,
    NUM_CAND_42_FEATURES,
    NUM_CUST_7_FEATURES,
    prune_cust_7,
)
from .provenance import input_digest

REPLENISHMENT_TIMING_CACHE_VERSION: int = 3
REPEAT_RICH_CACHE_VERSION: int = 1
MIN_ROBUST_GAP_STD_DAYS: float = 3.0
MAX_ROBUST_GAP_STD_DAYS: float = 180.0
_IQR_TO_STD: float = 1.3489795003921634
_LOG1P_20: float = math.log1p(20.0)
_LOG1P_50: float = math.log1p(50.0)
_LOG1P_365: float = math.log1p(365.0)

CUST_TIMING_4_NAMES: Tuple[str, ...] = (
    "cust_due_z_norm",
    "cust_cycle_peak",
    "cust_gap_trend",
    "cust_cadence_conf",
)
CUST_11_TIMING_FEATURE_NAMES: Tuple[str, ...] = CUST_7_FEATURE_NAMES + CUST_TIMING_4_NAMES
NUM_CUST_11_TIMING_FEATURES: int = len(CUST_11_TIMING_FEATURE_NAMES)
assert NUM_CUST_11_TIMING_FEATURES == 11

# The 7 bounded customer replenishment/cadence features from CUST_11 (excluding payment deferral cols 3..6)
# fed directly into Main & Option A item scoring MLPs so every horizon head (1d..31_60d) directly reads
# customer-level recency, 30d/90d frequency, cycle due-z, bell-curve peak, gap trend, and cadence confidence.
CUST_11_REPLENISHMENT_MLP_INDICES: Tuple[int, ...] = (0, 1, 2, 7, 8, 9, 10)
CUST_11_REPLENISHMENT_MLP_NAMES: Tuple[str, ...] = tuple(
    CUST_11_TIMING_FEATURE_NAMES[i] for i in CUST_11_REPLENISHMENT_MLP_INDICES
)
assert CUST_11_REPLENISHMENT_MLP_NAMES == (
    "customer_age",
    "customer_30d_activity",
    "customer_90d_activity",
    "cust_due_z_norm",
    "cust_cycle_peak",
    "cust_gap_trend",
    "cust_cadence_conf",
)
NUM_CUST_REPLENISHMENT_MLP_FEATURES: int = len(CUST_11_REPLENISHMENT_MLP_INDICES)

ITEM_TIMING_2_NAMES: Tuple[str, ...] = (
    "item_qty_due_z_norm",
    "item_cycle_peak",
)
# Col 4 replaces deleted `base_sku_urgency`; cols 5..41 remain exact CAND_42_NON_REPEAT_INDICES!
CAND_43_TIMING_FEATURE_NAMES: Tuple[str, ...] = (
    CAND_42_FEATURE_NAMES[:4]
    + ("item_qty_due_z_norm",)
    + CAND_42_FEATURE_NAMES[5:]
    + ("item_cycle_peak",)
)
NUM_CAND_43_TIMING_FEATURES: int = len(CAND_43_TIMING_FEATURE_NAMES)
assert NUM_CAND_43_TIMING_FEATURES == 43
assert CAND_43_TIMING_FEATURE_NAMES[4] == "item_qty_due_z_norm"
assert CAND_43_TIMING_FEATURE_NAMES[42] == "item_cycle_peak"
assert CAND_43_TIMING_FEATURE_NAMES[5:42] == CAND_42_FEATURE_NAMES[5:42]

# Opt-in Repeat-Rich + Customer-Scale Replenishment extension (`cand_44` & `CUST_14`):
#   - Customer (`CUST_14 = CUST_11 + cust_extra_3`):
#       11. `cust_cycle_regularity`    = cust_med_gap / (cust_med_gap + sigma_cust)
#       12. `max_item_cycle_peak`      = max_{bn in eligible bought} item_cycle_peak(u, bn, t)
#       13. `log1p_sum_item_peak_norm` = min(1, log1p(sum_{bn in eligible bought} item_cycle_peak) / log1p(50))
#     All 14 enter Token 0 + Cross-Attention key statistics; 10 replenishment/activity cols enter Main & Option A MLPs.
#   - Candidate (`cand_44 = cand_43 + ("user_bn_last_10_ord_share",)`):
#       43. `user_bn_last_10_ord_share` = (# of client's last 10 order-days containing bn) / min(10, total_client_orders)
#     Enters Cross-Attention bias (44D) + Main MLP; strictly excluded from Option A (`cand_37` cols 5..41 untouched).
CUST_EXTRA_3_NAMES: Tuple[str, ...] = (
    "cust_cycle_regularity",
    "max_item_cycle_peak",
    "log1p_sum_item_peak_norm",
)
CUST_14_TIMING_FEATURE_NAMES: Tuple[str, ...] = CUST_11_TIMING_FEATURE_NAMES + CUST_EXTRA_3_NAMES
NUM_CUST_14_TIMING_FEATURES: int = len(CUST_14_TIMING_FEATURE_NAMES)
assert NUM_CUST_14_TIMING_FEATURES == 14

CUST_14_REPLENISHMENT_MLP_INDICES: Tuple[int, ...] = CUST_11_REPLENISHMENT_MLP_INDICES + (11, 12, 13)
CUST_14_REPLENISHMENT_MLP_NAMES: Tuple[str, ...] = tuple(
    CUST_14_TIMING_FEATURE_NAMES[i] for i in CUST_14_REPLENISHMENT_MLP_INDICES
)
assert len(CUST_14_REPLENISHMENT_MLP_INDICES) == 10
assert CUST_14_REPLENISHMENT_MLP_NAMES == (
    "customer_age",
    "customer_30d_activity",
    "customer_90d_activity",
    "cust_due_z_norm",
    "cust_cycle_peak",
    "cust_gap_trend",
    "cust_cadence_conf",
    "cust_cycle_regularity",
    "max_item_cycle_peak",
    "log1p_sum_item_peak_norm",
)

CAND_44_REPEAT_RICH_FEATURE_NAMES: Tuple[str, ...] = CAND_43_TIMING_FEATURE_NAMES + ("user_bn_last_10_ord_share",)
NUM_CAND_44_FEATURES: int = len(CAND_44_REPEAT_RICH_FEATURE_NAMES)
assert NUM_CAND_44_FEATURES == 44
assert CAND_44_REPEAT_RICH_FEATURE_NAMES[43] == "user_bn_last_10_ord_share"
assert CAND_44_REPEAT_RICH_FEATURE_NAMES[5:42] == CAND_42_FEATURE_NAMES[5:42]


def robust_gap_std(
    gaps: Sequence[float] | np.ndarray,
    *,
    fallback_std: float = 15.0,
    min_std: float = MIN_ROBUST_GAP_STD_DAYS,
    max_std: float = MAX_ROBUST_GAP_STD_DAYS,
) -> float:
    """Compute outlier-resistant gap spread `sigma` in days from strictly past inter-order intervals.

    - `k < 2`: returns train-only cross-customer `fallback_std` (floored at `min_std`).
    - `k == 2`: shrinks `std` 50/50 toward `fallback_std` so 2 noisy intervals don't overfit.
    - `k >= 3`: caps raw `std` at `1.5 * (IQR / 1.349)` so one anomalous shutdown doesn't explode
      `sigma`, while preserving genuine erratic buyer variance.
    """
    fb = float(np.clip(fallback_std, min_std, max_std))
    arr = np.asarray(gaps, dtype=np.float64)
    k = len(arr)
    if k < 2:
        return fb
    raw_std = float(np.std(arr, ddof=0))
    if k == 2:
        return float(np.clip(0.5 * raw_std + 0.5 * fb, min_std, max_std))
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    sigma_iqr = float((q75 - q25) / _IQR_TO_STD)
    capped = min(raw_std, 1.5 * sigma_iqr)
    return float(np.clip(capped, min_std, max_std))


def _category_by_bn(catalogue, pid_to_bn_idx):
    categories = {}
    if "product_category" in catalogue:
        for pid, category in zip(catalogue["product_id"], catalogue["product_category"], strict=True):
            bn = pid_to_bn_idx.get(str(pid).strip())
            if bn is not None and pd.notna(category) and str(category).strip():
                categories.setdefault(bn, str(category).strip())
    return categories


class _GapHistogram(Counter):
    """Exact linear quantiles of integer day gaps without retaining individual events."""

    def summary(self, fallback_std):
        days, counts = np.array(sorted(self.items()), dtype=np.float64).T
        cumulative = counts.cumsum()
        n = cumulative[-1]
        ranks = (n - 1) * np.array([0.25, 0.5, 0.75])
        lo = days[np.searchsorted(cumulative, np.floor(ranks), side="right")]
        hi = days[np.searchsorted(cumulative, np.ceil(ranks), side="right")]
        q25, median, q75 = lo + (ranks % 1) * (hi - lo)
        mean = np.dot(days, counts) / n
        std = math.sqrt(np.dot((days - mean)**2, counts) / n)
        if n < 2:
            sigma = fallback_std
        elif n == 2:
            sigma = (std + fallback_std) / 2
        else:
            sigma = min(std, 1.5 * (q75 - q25) / _IQR_TO_STD)
        return float(np.clip(median, 1, 365)), float(np.clip(sigma, 3, 180))


class _ExpandingPriors:
    def __init__(self, categories, min_observations):
        self.categories = categories
        self.minimum = int(min_observations)
        self.customers = _GapHistogram()
        self.items = _GapHistogram()
        self.by_category = defaultdict(_GapHistogram)
        self.by_product = defaultdict(_GapHistogram)
        self._cust_cache: Optional[Tuple[float, float]] = None
        self._item_cache: Optional[Tuple[float, float]] = None
        self._prod_cache: Dict[int, Tuple[float, float]] = {}
        self._cat_cache: Dict[str, Tuple[float, float]] = {}
        self._item_total: int = 0
        self._prod_totals: Dict[int, int] = defaultdict(int)
        self._cat_totals: Dict[str, int] = defaultdict(int)

    def add_customer(self, gap: int) -> None:
        self.customers[gap] += 1
        self._cust_cache = None
        if self._item_total < 3:
            self._item_cache = None

    def add_item(self, bn: int, gap: int) -> None:
        self.items[gap] += 1
        self._item_total += 1
        self._item_cache = None
        self.by_product[bn][gap] += 1
        self._prod_totals[bn] += 1
        self._prod_cache.pop(bn, None)
        cat = self.categories.get(bn)
        if cat is not None:
            self.by_category[cat][gap] += 1
            self._cat_totals[cat] += 1
            self._cat_cache.pop(cat, None)

    def customer_prior(self) -> Tuple[float, float]:
        if self._cust_cache is None:
            if self.customers:
                median, _ = self.customers.summary(15)
                self._cust_cache = self.customers.summary(max(median / 2, 10))
            else:
                self._cust_cache = (30.0, 15.0)
        return self._cust_cache

    def _global_item_prior(self) -> Tuple[float, float]:
        if self._item_cache is None:
            customer = self.customer_prior()
            self._item_cache = self.items.summary(customer[1]) if self.items else customer
        return self._item_cache

    def item_prior(self, bn: int) -> Tuple[float, float]:
        if self._prod_totals.get(bn, 0) >= self.minimum:
            if self._prod_totals[bn] >= 3:
                cached = self._prod_cache.get(bn)
                if cached is None:
                    cached = self.by_product[bn].summary(15.0)
                    self._prod_cache[bn] = cached
                return cached
            return self.by_product[bn].summary(self._global_item_prior()[1])
        cat = self.categories.get(bn)
        if cat is not None and self._cat_totals.get(cat, 0) >= self.minimum:
            if self._cat_totals[cat] >= 3:
                cached = self._cat_cache.get(cat)
                if cached is None:
                    cached = self.by_category[cat].summary(15.0)
                    self._cat_cache[cat] = cached
                return cached
            return self.by_category[cat].summary(self._global_item_prior()[1])
        return self._global_item_prior()


def _customer_timing(days, query_day, prior):
    age = query_day - days[-1]
    median, sigma = prior
    trend = confidence = 0.0
    if len(days) >= 2:
        gaps = np.diff(days)
        median = max(1.0, float(np.median(gaps)))
        sigma = robust_gap_std(gaps, fallback_std=sigma)
        trend = math.tanh((gaps[-1] - median) / max(median, 7))
        confidence = min(1.0, math.log1p(len(gaps)) / _LOG1P_20)
    z = (age - median) / sigma
    return (math.tanh(z / 2), math.exp(-0.5 * min(z*z, 60)), trend, confidence), median, sigma


def _item_timing(state, query_day, prior):
    days, total_volume, last_volume = state
    age = query_day - days[-1]
    median, sigma = prior
    ratio = 1.0
    if len(days) >= 2:
        gaps = np.diff(days)
        median = max(1.0, float(np.median(gaps)))
        sigma = robust_gap_std(gaps, fallback_std=sigma)
        prior_average = (total_volume - last_volume) / (len(days) - 1)
        if prior_average > 1e-6 and last_volume > 1e-6:
            ratio = min(4.0, max(0.25, last_volume / prior_average))
    z = (age - median) / sigma
    qty_z = (age - max(1.0, median * ratio)) / sigma
    return (math.tanh(qty_z / 2), math.exp(-0.5 * min(z*z, 60))), median, z, ratio


def validate_development_events(purchases, test_start, *, allow_deployment_cutoff: bool = False):
    boundary = pd.Timestamp(test_start).normalize()
    dates = pd.to_datetime(purchases["purchase_date"], format="mixed")
    if ((not allow_deployment_cutoff) and boundary > TEST_START_V2) or dates.isna().any() or dates.ge(boundary).any():
        raise ValueError(f"Expected development purchases strictly < {boundary.date()}")


def compute_train_only_replenishment_priors(
    dev_purchases: pd.DataFrame,
    universe: Mapping[str, Any],
    catalogue: pd.DataFrame,
    *,
    train_cutoff: pd.Timestamp = TRAIN_CUTOFF_V2,
    min_observations: int = 3,
    allow_deployment_cutoff: bool = False,
) -> Dict[str, Any]:
    """Compute strictly train-only (`< train_cutoff`) cross-customer median & robust-std gap priors.

    Every gap is computed within each `(customer_id, base_name)` (or `customer_id`) first, then
    aggregated across training customers with hierarchical backoff:
      `product (>= min_observations) -> category -> global item -> global customer`.
    """
    train_cutoff_ts = pd.Timestamp(train_cutoff).normalize()
    if (not allow_deployment_cutoff) and train_cutoff_ts > TRAIN_CUTOFF_V2:
        raise ValueError("Train cutoff exceeds TRAIN_CUTOFF_V2")
    df = dev_purchases[["customer_id", "purchase_date", "product_id"]].copy()
    df["purchase_date"] = pd.to_datetime(df["purchase_date"], format="mixed").dt.normalize()
    df = df.loc[df["purchase_date"] < train_cutoff_ts].copy()
    if df.empty:
        raise ValueError(f"No training purchases found strictly < {train_cutoff_ts.date()}.")

    df["customer_id"] = df["customer_id"].astype(str).str.strip()
    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["day"] = (df["purchase_date"] - PURCHASE_DATE_ORIGIN).dt.days.astype(np.int64)

    # 1. Global cross-customer inter-order gap median & robust std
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
        cat_cust_gaps = np.concatenate(all_cust_gaps)
        global_cust_gap = float(np.clip(np.median(cat_cust_gaps), 1.0, 365.0))
        global_cust_std = robust_gap_std(cat_cust_gaps, fallback_std=max(0.5 * global_cust_gap, 10.0))
    else:
        global_cust_gap = 30.0
        global_cust_std = 15.0

    # 2. Per-product (base_name) cross-customer within-customer reorder gap median & robust std
    by_bn = universe["bn_to_idx"]
    all_pid_to_bn = universe["all_pid_to_bn"]
    n_bn = int(universe["num_base_names"])
    pid_to_bn_idx = {str(p).strip(): by_bn[b] for p, b in all_pid_to_bn.items() if b in by_bn}

    df["bn_idx"] = df["product_id"].map(pid_to_bn_idx)
    df_bn = df.dropna(subset=["bn_idx"]).copy()
    df_bn["bn_idx"] = df_bn["bn_idx"].astype(np.int64)
    cb_days = (
        df_bn[["customer_id", "bn_idx", "day"]]
        .drop_duplicates()
        .sort_values(["bn_idx", "customer_id", "day"], kind="mergesort")
    )

    gaps_by_bn: Dict[int, List[np.ndarray]] = defaultdict(list)
    for (_, bn_i), grp in cb_days.groupby(["customer_id", "bn_idx"], sort=False):
        d = grp["day"].to_numpy(dtype=np.int64)
        if len(d) >= 2:
            gaps_by_bn[int(bn_i)].append(np.diff(d))

    bn_to_cat = _category_by_bn(catalogue, pid_to_bn_idx)

    all_item_gaps: List[np.ndarray] = []
    gaps_by_cat: Dict[str, List[np.ndarray]] = defaultdict(list)
    bn_gap_arrays: Dict[int, np.ndarray] = {}
    for bn_i, g_list in gaps_by_bn.items():
        merged = np.concatenate(g_list)
        bn_gap_arrays[bn_i] = merged
        all_item_gaps.append(merged)
        cat_name = bn_to_cat.get(bn_i)
        if cat_name is not None:
            gaps_by_cat[cat_name].append(merged)

    if all_item_gaps:
        cat_item_gaps = np.concatenate(all_item_gaps)
        global_item_gap = float(np.clip(np.median(cat_item_gaps), 1.0, 365.0))
        global_item_std = robust_gap_std(cat_item_gaps, fallback_std=global_cust_std)
    else:
        global_item_gap = global_cust_gap
        global_item_std = global_cust_std

    cat_medians: Dict[str, float] = {}
    cat_stds: Dict[str, float] = {}
    for cname, g_list in gaps_by_cat.items():
        merged = np.concatenate(g_list)
        if len(merged) >= int(min_observations):
            cat_medians[cname] = float(np.clip(np.median(merged), 1.0, 365.0))
            cat_stds[cname] = robust_gap_std(merged, fallback_std=global_item_std)

    prod_med = np.full(n_bn, global_item_gap, dtype=np.float32)
    prod_std = np.full(n_bn, global_item_std, dtype=np.float32)
    n_direct = 0
    n_cat_fb = 0
    n_global_fb = 0
    for bn_i in range(n_bn):
        g = bn_gap_arrays.get(bn_i)
        if g is not None and len(g) >= int(min_observations):
            prod_med[bn_i] = float(np.clip(np.median(g), 1.0, 365.0))
            prod_std[bn_i] = robust_gap_std(g, fallback_std=global_item_std)
            n_direct += 1
        elif bn_to_cat.get(bn_i) in cat_medians:
            cname = bn_to_cat[bn_i]
            prod_med[bn_i] = cat_medians[cname]
            prod_std[bn_i] = cat_stds[cname]
            n_cat_fb += 1
        else:
            prod_med[bn_i] = global_item_gap
            prod_std[bn_i] = global_item_std
            n_global_fb += 1

    return {
        "train_cutoff": str(train_cutoff_ts.date()),
        "min_observations": int(min_observations),
        "global_cust_median_gap_days": global_cust_gap,
        "global_cust_std_gap_days": global_cust_std,
        "global_item_median_gap_days": global_item_gap,
        "global_item_std_gap_days": global_item_std,
        "product_median_gap_days": prod_med,
        "product_std_gap_days": prod_std,
        "stats": {
            "num_base_names": n_bn,
            "products_direct_prior": n_direct,
            "products_category_fallback": n_cat_fb,
            "products_global_fallback": n_global_fb,
            "total_train_cust_gaps": int(sum(len(x) for x in all_cust_gaps)),
            "total_train_item_gaps": int(sum(len(x) for x in all_item_gaps)),
        },
    }


_ERP_ALREADY_LITERS_KG_UNITS = frozenset({"Л", "КГ"})
_ERP_TON_UNITS = frozenset({"Т"})
_ERP_MILLI_UNITS = frozenset({"МЛ", "Г"})
_ERP_LIQUID_MASS_UNITS = _ERP_ALREADY_LITERS_KG_UNITS | _ERP_TON_UNITS | _ERP_MILLI_UNITS
_ERP_PIECE_PACK_UNITS = frozenset({"ШТ", "ТУБА", "БУТ", "УПАК", "ПАЧКА", "ПАК", "МЕШОК"})


def _build_catalogue_pack_vol_map(catalogue: pd.DataFrame) -> Dict[str, float]:
    """Map every `product_id` in `catalogue` to its ERP quantity → canonical liters/kg multiplier.

    ERP unit-aware rules (verified on real `cleaned_development.csv` / `items.csv`):
      - `unit` in `{'Л', 'КГ'}` (99.1% of orders): raw ERP `quantity` is ALREADY in liters/kg → multiplier `1.0`
        (never square `209L * 209L = 43,681`!).
      - `unit == 'Т'` (metric tons): multiplier `1000.0` (tons → kg).
      - `unit` in `{'МЛ', 'Г'}`: multiplier `0.001` (mL/g → L/kg).
      - Piece units (`'ШТ'`, `'ТУБА'`, `'БУТ'`, `'УПАК'`, `'ПАЧКА'`, `'ПАК'`, `'МЕШОК'`): multiply by
        `parse_pack_size_liters_kg(product_name)` ONLY when the SKU shares a `base_name` with liquid/mass
        SKUs (e.g. a 4L promo bundle or 0.75L can billed in `ШТ`); pure piece items (filters, pumps,
        cutting inserts) keep multiplier `1.0` so part numbers like `GF25L-2` never corrupt counts.
      - Synthetic unitless DataFrames without a `unit` column fall back to `parse_pack_size_liters_kg`.
    """
    pid_vol: Dict[str, float] = {}
    if "product_id" not in catalogue.columns or "product_name" not in catalogue.columns:
        return pid_vol

    has_unit = "unit" in catalogue.columns
    if not has_unit:
        for pid, pname in zip(catalogue["product_id"], catalogue["product_name"], strict=True):
            p_str = str(pid).strip()
            vol = None if pd.isna(pname) else parse_pack_size_liters_kg(str(pname))
            pid_vol[p_str] = float(vol) if (vol is not None and math.isfinite(vol) and vol > 0.0) else 1.0
        return pid_vol

    u_series = catalogue["unit"].fillna("").astype(str).str.strip().str.upper()
    has_bn = "base_name" in catalogue.columns
    bn_series = catalogue["base_name"].fillna("").astype(str).str.strip() if has_bn else pd.Series("", index=catalogue.index)
    liquid_mass_bns = (
        {b for b in bn_series.loc[u_series.isin(_ERP_LIQUID_MASS_UNITS)] if b}
        if has_bn
        else set()
    )
    for pid, pname, u, bn in zip(catalogue["product_id"], catalogue["product_name"], u_series, bn_series, strict=True):
        p_str = str(pid).strip()
        if u in _ERP_ALREADY_LITERS_KG_UNITS:
            mult = 1.0
        elif u in _ERP_TON_UNITS:
            mult = 1000.0
        elif u in _ERP_MILLI_UNITS:
            mult = 0.001
        elif u in _ERP_PIECE_PACK_UNITS and (not has_bn or (bn and bn in liquid_mass_bns)):
            vol = None if pd.isna(pname) else parse_pack_size_liters_kg(str(pname))
            mult = float(vol) if (vol is not None and math.isfinite(vol) and vol > 0.0) else 1.0
        else:
            mult = 1.0
        pid_vol[p_str] = mult
    return pid_vol


def _build_pid_to_bn_and_pack_vol(
    catalogue: pd.DataFrame,
    universe: Mapping[str, Any],
) -> Dict[str, Tuple[int, float]]:
    """Map every modeled `product_id` to `(bn_idx, canonical_pack_volume_liters_kg)` (fallback `1.0` if unitless)."""
    by_bn = universe["bn_to_idx"]
    all_pid_to_bn = universe["all_pid_to_bn"]
    pid_to_bn_idx = {str(p).strip(): int(by_bn[b]) for p, b in all_pid_to_bn.items() if b in by_bn}
    pid_vol = _build_catalogue_pack_vol_map(catalogue)
    return {pid: (bn_i, pid_vol.get(pid, 1.0)) for pid, bn_i in pid_to_bn_idx.items()}


def convert_purchases_to_canonical_volume(
    purchases: pd.DataFrame,
    catalogue: pd.DataFrame,
    universe: Mapping[str, Any],
) -> pd.DataFrame:
    """Return a copy of `purchases` with `quantity` normalized to canonical liters/kg (`qty * pack_vol`).

    Uses the full `catalogue` pack-size parser (covering both modeled and post-cutoff SKUs) consistent with
    `replenishment_timing.py` and `span_replenishment.py`. Never mutates `purchases` in place.
    """
    del universe  # full catalogue covers all modeled + post-cutoff SKUs cleanly
    pid_vol = _build_catalogue_pack_vol_map(catalogue)
    out = purchases.copy()
    pids = out["product_id"].astype(str).str.strip()
    pack_vol = pids.map(lambda p: pid_vol.get(p, 1.0)).to_numpy(dtype=np.float64)
    qty = pd.to_numeric(out["quantity"], errors="coerce").fillna(1.0).clip(lower=0.0).to_numpy(dtype=np.float64)
    out["quantity"] = qty * pack_vol
    return out


def compute_replenishment_timing_arrays(
    *,
    dev_purchases: pd.DataFrame,
    catalogue: pd.DataFrame,
    universe: Mapping[str, Any],
    priors: Mapping[str, Any],
    splits: Mapping[str, Mapping[str, Any]],
    item_out_paths: Mapping[str, Path],
    test_start: pd.Timestamp = TEST_START_V2,
    allow_deployment_cutoff: bool = False,
) -> Dict[str, torch.Tensor]:
    """Compute strictly causal (`< as_of_date`) `cust_timing_4` & `item_timing_4` across splits.

    Single chronological pass over `< test_start` purchases:
      - Same-day multi-pack lines for the same `(customer, base_name)` are summed into one event's
        canonical volume (`quantity * pack_size_liters_kg`).
      - Every query `(cid, query_day)` reads ONLY strictly prior events (`event_day < query_day`).
      - Writes `(N_rows, N_bn, 4)` float16 memmaps to `item_out_paths[split_name]`.
      - Returns `{split_name: cust_timing_4_tensor (N_rows, 4) float32}`.
    """
    test_start_ts = pd.Timestamp(test_start).normalize()
    n_bn = int(universe["num_base_names"])
    prod_med_prior = np.asarray(priors["product_median_gap_days"], dtype=np.float32)
    prod_std_prior = np.asarray(priors["product_std_gap_days"], dtype=np.float32)
    fb_cust_med = float(priors["global_cust_median_gap_days"])
    fb_cust_std = float(priors["global_cust_std_gap_days"])

    pid_map = _build_pid_to_bn_and_pack_vol(catalogue, universe)

    validate_development_events(dev_purchases, test_start_ts, allow_deployment_cutoff=allow_deployment_cutoff)
    cutoff = pd.Timestamp(priors["train_cutoff"])
    cutoff_day = (cutoff - PURCHASE_DATE_ORIGIN).days
    if ((not allow_deployment_cutoff) and cutoff > TRAIN_CUTOFF_V2) or cutoff > test_start_ts:
        raise ValueError("Invalid prior cutoff")
    rolling = _ExpandingPriors(
        _category_by_bn(catalogue, {pid: pair[0] for pid, pair in pid_map.items()}),
        priors["min_observations"],
    )

    # Filter & aggregate purchases strictly < test_start
    df = dev_purchases[["customer_id", "purchase_date", "product_id", "quantity"]].copy()
    df["purchase_date"] = pd.to_datetime(df["purchase_date"], format="mixed").dt.normalize()
    if bool(df["purchase_date"].isna().any()) or bool(df["purchase_date"].ge(test_start_ts).any()):
        raise ValueError(f"Expected development purchases strictly < {test_start_ts.date()}.")
    df["customer_id"] = df["customer_id"].astype(str).str.strip()
    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["day"] = (df["purchase_date"] - PURCHASE_DATE_ORIGIN).dt.days.astype(np.int64)
    df["qty"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(1.0).clip(lower=0.0)

    # Collapse customer-level order days (all paid merchandise lines) and (customer, day, bn_idx) canonical volumes
    mapped_bn = df["product_id"].map(lambda p: pid_map[p][0] if p in pid_map else -1)
    mapped_pack = df["product_id"].map(lambda p: pid_map[p][1] if p in pid_map else 1.0)
    df["bn_idx"] = mapped_bn.astype(np.int64)
    df["canon_vol"] = (df["qty"].to_numpy(dtype=np.float64) * mapped_pack.to_numpy(dtype=np.float64))

    # Build day-grouped purchase stream sorted chronologically
    cust_day_events: Dict[int, List[str]] = defaultdict(list)
    for day_val, grp in df[["day", "customer_id"]].drop_duplicates().groupby("day", sort=True):
        cust_day_events[int(day_val)] = grp["customer_id"].tolist()

    df_bn = df.loc[df["bn_idx"] >= 0]
    bn_day_events: Dict[int, List[Tuple[str, int, float]]] = defaultdict(list)
    if not df_bn.empty:
        agg_bn = (
            df_bn.groupby(["day", "customer_id", "bn_idx"], sort=True)["canon_vol"]
            .sum()
            .reset_index()
        )
        for day_val, grp in agg_bn.groupby("day", sort=True):
            bn_day_events[int(day_val)] = list(
                zip(
                    grp["customer_id"].tolist(),
                    grp["bn_idx"].astype(int).tolist(),
                    grp["canon_vol"].astype(float).tolist(),
                    strict=True,
                )
            )

    event_days_sorted = sorted(set(cust_day_events.keys()) | set(bn_day_events.keys()))

    # Allocate outputs and gather all queries across splits sorted by query_day
    cust_out: Dict[str, np.ndarray] = {}
    item_mms: Dict[str, np.memmap] = {}
    queries: List[Tuple[int, str, int, str]] = []
    for s_name, meta in splits.items():
        cids = list(meta["customer_ids"])
        query_days = meta["prediction_days"]
        limit_day = (test_start_ts - PURCHASE_DATE_ORIGIN).days
        if (query_days.ndim != 1 or not torch.isfinite(query_days).all()
                or (query_days != query_days.round()).any() or (query_days >= limit_day).any()):
            raise ValueError("Timing query outside development dates")
        qdays = query_days.long().tolist()
        n_rows = len(cids)
        cust_out[s_name] = np.zeros((n_rows, 4), dtype=np.float32)
        item_out_paths[s_name].parent.mkdir(parents=True, exist_ok=True)
        mm = np.lib.format.open_memmap(
            item_out_paths[s_name],
            mode="w+",
            dtype=np.float16,
            shape=(n_rows, n_bn, 2),
        )
        mm[:] = 0.0
        item_mms[s_name] = mm
        for row_i, (cid, qd) in enumerate(zip(cids, qdays, strict=True)):
            queries.append((int(qd), s_name, row_i, str(cid)))

    queries.sort(key=lambda t: t[0])

    # Running strictly-prior per-customer and per-(customer, bn) histories with lazy per-event stats caching:
    # cust_state[cid] = [days_list, dirty, med, raw_std_k2, sigma_ge3, trend, conf]
    cust_state: Dict[str, List[Any]] = {}
    # item_state[cid][bn_idx] = [days_list, vol_sum, last_vol, dirty, med, raw_std_k2, sigma_ge3, ratio]
    item_state: Dict[str, Dict[int, List[Any]]] = defaultdict(dict)

    ev_ptr = 0
    n_ev_days = len(event_days_sorted)

    for q_day, s_name, row_i, cid in queries:
        # Advance purchase stream strictly BEFORE q_day (event_day < q_day)
        while ev_ptr < n_ev_days and event_days_sorted[ev_ptr] < q_day:
            e_day = event_days_sorted[ev_ptr]
            is_train_ev = e_day < cutoff_day
            for c_ev in cust_day_events.get(e_day, ()):
                cst = cust_state.get(c_ev)
                if cst is None:
                    cust_state[c_ev] = [[e_day], False, 0.0, 0.0, 0.0, 0.0, 0.0]
                else:
                    c_days = cst[0]
                    if is_train_ev:
                        rolling.add_customer(e_day - c_days[-1])
                    c_days.append(e_day)
                    cst[1] = True
            for c_ev, bn_i, c_vol in bn_day_events.get(e_day, ()):
                st = item_state[c_ev].get(bn_i)
                if st is None:
                    item_state[c_ev][bn_i] = [[e_day], float(c_vol), float(c_vol), False, 0.0, 0.0, 0.0, 1.0]
                else:
                    i_days = st[0]
                    if is_train_ev:
                        rolling.add_item(bn_i, e_day - i_days[-1])
                    i_days.append(e_day)
                    st[1] += float(c_vol)
                    st[2] = float(c_vol)
                    st[3] = True
            ev_ptr += 1

        is_train_q = q_day < cutoff_day

        # 1. Customer-level timing features (4D) — recompute median/sigma ONLY when dirty
        cst = cust_state.get(cid)
        if cst is not None:
            c_days = cst[0]
            n_d = len(c_days)
            age = q_day - c_days[-1]
            if n_d == 1:
                c_med, c_sigma = rolling.customer_prior() if is_train_q else (fb_cust_med, fb_cust_std)
                c_trend = 0.0
                c_conf = 0.0
            else:
                if cst[1]:
                    gaps = np.diff(c_days)
                    k = len(gaps)
                    med = max(1.0, float(np.median(gaps)))
                    cst[2] = med
                    cst[5] = math.tanh((float(gaps[-1]) - med) / max(med, 7.0))
                    cst[6] = min(1.0, math.log1p(k) / _LOG1P_20)
                    if k == 2:
                        cst[3] = float(np.std(gaps.astype(np.float64), ddof=0))
                    elif k >= 3:
                        cst[4] = robust_gap_std(gaps, fallback_std=15.0)
                    cst[1] = False
                c_med = cst[2]
                c_trend = cst[5]
                c_conf = cst[6]
                if n_d >= 4:
                    c_sigma = cst[4]
                else:
                    fb_s = rolling.customer_prior()[1] if is_train_q else fb_cust_std
                    fb_c = float(np.clip(fb_s, MIN_ROBUST_GAP_STD_DAYS, MAX_ROBUST_GAP_STD_DAYS))
                    if n_d == 2:
                        c_sigma = fb_c
                    else:
                        c_sigma = float(np.clip(0.5 * cst[3] + 0.5 * fb_c, MIN_ROBUST_GAP_STD_DAYS, MAX_ROBUST_GAP_STD_DAYS))
            z = (age - c_med) / c_sigma
            cust_out[s_name][row_i] = (math.tanh(z / 2), math.exp(-0.5 * min(z * z, 60)), c_trend, c_conf)

        # 2. Item-level timing features (2D) — recompute median/sigma/ratio ONLY when dirty
        c_items = item_state.get(cid)
        if c_items:
            mm_row = item_mms[s_name][row_i]
            for bn_i, st in c_items.items():
                i_days = st[0]
                n_d = len(i_days)
                age = q_day - i_days[-1]
                if n_d == 1:
                    # Preserve exact scalar dtype of prod_med_prior[bn_i] / prod_std_prior[bn_i] for byte parity
                    i_med, i_sigma = (
                        rolling.item_prior(bn_i) if is_train_q else (prod_med_prior[bn_i], prod_std_prior[bn_i])
                    )
                    i_ratio = 1.0
                else:
                    if st[3]:
                        gaps = np.diff(i_days)
                        k = len(gaps)
                        med = max(1.0, float(np.median(gaps)))
                        st[4] = med
                        if k == 2:
                            st[5] = float(np.std(gaps.astype(np.float64), ddof=0))
                        elif k >= 3:
                            st[6] = robust_gap_std(gaps, fallback_std=15.0)
                        prior_avg = (st[1] - st[2]) / (n_d - 1)
                        if prior_avg > 1e-6 and st[2] > 1e-6:
                            st[7] = min(4.0, max(0.25, st[2] / prior_avg))
                        else:
                            st[7] = 1.0
                        st[3] = False
                    i_med = st[4]
                    i_ratio = st[7]
                    if n_d >= 4:
                        i_sigma = st[6]
                    else:
                        fb_s = rolling.item_prior(bn_i)[1] if is_train_q else prod_std_prior[bn_i]
                        fb_c = float(np.clip(fb_s, MIN_ROBUST_GAP_STD_DAYS, MAX_ROBUST_GAP_STD_DAYS))
                        if n_d == 2:
                            i_sigma = fb_c
                        else:
                            i_sigma = float(
                                np.clip(0.5 * st[5] + 0.5 * fb_c, MIN_ROBUST_GAP_STD_DAYS, MAX_ROBUST_GAP_STD_DAYS)
                            )
                z = (age - i_med) / i_sigma
                qty_z = (age - max(1.0, i_med * i_ratio)) / i_sigma
                mm_row[bn_i] = (math.tanh(qty_z / 2), math.exp(-0.5 * min(z * z, 60)))

    for mm in item_mms.values():
        mm.flush()
    del item_mms

    return {s_name: torch.from_numpy(arr) for s_name, arr in cust_out.items()}


def build_or_load_positive_timing_cache(
    *,
    prepared_root: Path = PREPARED_ROOT,
    raw_items_path: Path = RAW_ITEMS_PATH,
    dev_purchases: Optional[pd.DataFrame] = None,
    train_cutoff: pd.Timestamp = TRAIN_CUTOFF_V2,
    test_start: pd.Timestamp = TEST_START_V2,
    force: bool = False,
    archive_dir: Optional[Path] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Build or reuse sealed positive-split replenishment timing cache (`item_timing_4`, `cust_timing_4`, `priors`)."""
    from .prepare_v2_full import load_prepared_metadata

    prepared_root = Path(prepared_root)
    shared_meta, tr_meta, va_meta = load_prepared_metadata(
        prepared_root, train_cutoff=train_cutoff, test_start=test_start
    )
    if dev_purchases is None:
        dev_purchases = load_v2_development_purchases()
    validate_development_events(dev_purchases, test_start)
    items_sha = file_digest(raw_items_path)
    identity = json_digest(
        {
            "version": REPLENISHMENT_TIMING_CACHE_VERSION,
            "volume_units": VOLUME_UNITS_VERSION,
            "train_cutoff": str(pd.Timestamp(train_cutoff).normalize()),
            "test_start": str(pd.Timestamp(test_start).normalize()),
            "num_base_names": int(shared_meta["universe"]["num_base_names"]),
            "base_names": list(shared_meta["universe"]["base_names"]),
            "train_pos_count": len(tr_meta["customer_ids"]),
            "val_pos_count": len(va_meta["customer_ids"]),
            "items_sha256": items_sha,
            "inputs": input_digest((dev_purchases, shared_meta["universe"],
                                    tr_meta["customer_ids"], tr_meta["prediction_days"],
                                    va_meta["customer_ids"], va_meta["prediction_days"])),
        }
    )
    cache_dir = prepared_root / "replenishment_timing" / identity
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"
    expected_files = (
        "priors.pt",
        "pos_train_cust_timing_4.pt",
        "pos_val_cust_timing_4.pt",
        "pos_train_item_timing_2.npy",
        "pos_val_item_timing_2.npy",
    )
    cache = SealedCache(cache_dir, {name: name for name in expected_files}, archive_dir)
    manifest = cache.load(force=force)
    if manifest is not None:
        print(f"[v2-timing] Reusing verified positive timing cache -> {manifest_path}", flush=True)
        return cache_dir, manifest

    t0 = time.perf_counter()
    catalogue = load_product_catalogue(raw_items_path)
    priors = compute_train_only_replenishment_priors(
        dev_purchases, shared_meta["universe"], catalogue, train_cutoff=train_cutoff
    )
    print(
        f"[v2-timing] Building positive replenishment timing cache ({len(tr_meta['customer_ids']):,} tr, "
        f"{len(va_meta['customer_ids']):,} va) | priors: cust_med={priors['global_cust_median_gap_days']:.1f}d, "
        f"cust_std={priors['global_cust_std_gap_days']:.1f}d, item_med={priors['global_item_median_gap_days']:.1f}d, "
        f"item_std={priors['global_item_std_gap_days']:.1f}d...",
        flush=True,
    )
    with TemporaryDirectory(dir=cache_dir) as scratch:
        tr_tmp = Path(scratch) / "pos_train_item_timing_2.npy"
        va_tmp = Path(scratch) / "pos_val_item_timing_2.npy"
        cust_tensors = compute_replenishment_timing_arrays(
            dev_purchases=dev_purchases,
            catalogue=catalogue,
            universe=shared_meta["universe"],
            priors=priors,
            splits={"train": tr_meta, "val": va_meta},
            item_out_paths={"train": tr_tmp, "val": va_tmp},
            test_start=test_start,
        )
        tr_tmp.replace(cache_dir / "pos_train_item_timing_2.npy")
        va_tmp.replace(cache_dir / "pos_val_item_timing_2.npy")
        atomic_torch_save(cust_tensors["train"], cache_dir / "pos_train_cust_timing_4.pt")
        atomic_torch_save(cust_tensors["val"], cache_dir / "pos_val_cust_timing_4.pt")
        atomic_torch_save(priors, cache_dir / "priors.pt")

    manifest = {
        "version": REPLENISHMENT_TIMING_CACHE_VERSION,
        "identity": identity,
        "cust_timing_4_names": list(CUST_TIMING_4_NAMES),
        "item_timing_2_names": list(ITEM_TIMING_2_NAMES),
        "cand_43_timing_names": list(CAND_43_TIMING_FEATURE_NAMES),
        "cust_11_names": list(CUST_11_TIMING_FEATURE_NAMES),
        "priors_summary": {
            "global_cust_median_gap_days": priors["global_cust_median_gap_days"],
            "global_cust_std_gap_days": priors["global_cust_std_gap_days"],
            "global_item_median_gap_days": priors["global_item_median_gap_days"],
            "global_item_std_gap_days": priors["global_item_std_gap_days"],
            "stats": priors["stats"],
        },
        "output_sha256": {f: file_digest(cache_dir / f) for f in expected_files},
        "elapsed_seconds": float(time.perf_counter() - t0),
    }
    atomic_json(manifest, manifest_path, overwrite=True)
    cache.publish()
    print(f"[v2-timing] Sealed positive timing cache in {manifest['elapsed_seconds']:.1f}s -> {manifest_path}", flush=True)
    return cache_dir, manifest


def load_positive_timing_cache(
    cache_dir: Path,
    *,
    in_memory: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load `(pos_tr_cust_timing_4, pos_va_cust_timing_4, pos_tr_item_timing_2, pos_va_item_timing_2, priors)`."""
    cache_dir = Path(cache_dir)
    mmap_mode = None if in_memory else "r"
    tr_cu4 = torch.load(cache_dir / "pos_train_cust_timing_4.pt", map_location="cpu", weights_only=False)
    va_cu4 = torch.load(cache_dir / "pos_val_cust_timing_4.pt", map_location="cpu", weights_only=False)
    tr_it2 = np.load(cache_dir / "pos_train_item_timing_2.npy", mmap_mode=mmap_mode)
    va_it2 = np.load(cache_dir / "pos_val_item_timing_2.npy", mmap_mode=mmap_mode)
    priors = torch.load(cache_dir / "priors.pt", map_location="cpu", weights_only=False)
    return tr_cu4, va_cu4, tr_it2, va_it2, priors


def fallback_cust_timing_4_from_sequence(
    prediction_days: torch.Tensor,
    seq_purchase_dates: torch.Tensor,
    attention_mask: torch.Tensor,
    cust_median_gap_days: Optional[torch.Tensor] = None,
    *,
    fallback_cust_median_gap_days: float = 30.0,
    fallback_cust_std_gap_days: float = 15.0,
) -> torch.Tensor:
    """Pure-tensor fallback computing `(B, 4)` `cust_timing_4` from sequence dates when cache isn't attached."""
    pred_d = prediction_days.to(dtype=torch.float32)
    b_size = int(pred_d.shape[0])
    ev_days = seq_purchase_dates.to(device=pred_d.device, dtype=torch.float32) * float(DAYS_PER_YEAR)
    valid = attention_mask.to(device=pred_d.device) > 0
    out = np.zeros((b_size, 4), dtype=np.float32)
    fb_med = max(1.0, float(fallback_cust_median_gap_days))
    fb_std = max(MIN_ROBUST_GAP_STD_DAYS, float(fallback_cust_std_gap_days))

    pred_np = pred_d.detach().cpu().numpy()
    ev_np = ev_days.detach().cpu().numpy()
    val_np = valid.detach().cpu().numpy()
    med_np = cust_median_gap_days.detach().cpu().numpy() if cust_median_gap_days is not None else None

    for i in range(b_size):
        v_days = ev_np[i, val_np[i]]
        if len(v_days) == 0:
            continue
        uniq = np.unique(np.round(v_days).astype(np.int64))
        days_since = max(0.0, float(pred_np[i]) - float(uniq[-1]))
        if len(uniq) >= 2:
            gaps = np.diff(uniq).astype(np.float64)
            c_med = max(1.0, float(med_np[i])) if med_np is not None else max(1.0, float(np.median(gaps)))
            c_sigma = robust_gap_std(gaps, fallback_std=fb_std)
            c_trend = math.tanh((float(gaps[-1]) - c_med) / max(c_med, 7.0))
            c_conf = min(1.0, math.log1p(len(gaps)) / _LOG1P_20)
        else:
            c_med = fb_med
            c_sigma = fb_std
            c_trend = 0.0
            c_conf = 0.0
        z_c = (days_since - c_med) / c_sigma
        out[i, 0] = math.tanh(z_c / 2.0)
        out[i, 1] = math.exp(-0.5 * min(z_c * z_c, 60.0))
        out[i, 2] = c_trend
        out[i, 3] = c_conf
    return torch.from_numpy(out).to(device=pred_d.device, dtype=torch.float32)


def fallback_item_timing_2_from_cand42(
    cand42_np: np.ndarray,
    *,
    product_prior_median_gap_days: Optional[np.ndarray] = None,
    product_prior_std_gap_days: Optional[np.ndarray] = None,
    fallback_cust_median_gap_days: float = 30.0,
    fallback_cust_std_gap_days: float = 15.0,
) -> np.ndarray:
    """Pure-array fallback computing `(B, C, 2)` `[item_qty_due_z_norm, item_cycle_peak]` when sidecar isn't attached."""
    c42 = np.asarray(cand42_np, dtype=np.float32)
    b_size, n_c, _ = c42.shape
    has_bought = c42[..., 0] > 0.5
    days_norm = np.clip(c42[..., 3], 0.0, 1.0)
    urgency = np.clip(c42[..., 4], 0.0, 1.0)
    delta_days = np.expm1(days_norm * _LOG1P_365)

    if product_prior_median_gap_days is not None:
        med_fb = np.maximum(np.asarray(product_prior_median_gap_days, dtype=np.float32).reshape(1, n_c), 1.0)
    else:
        med_fb = np.full((1, n_c), max(1.0, float(fallback_cust_median_gap_days)), dtype=np.float32)
    if product_prior_std_gap_days is not None:
        std_fb = np.maximum(
            np.asarray(product_prior_std_gap_days, dtype=np.float32).reshape(1, n_c),
            MIN_ROBUST_GAP_STD_DAYS,
        )
    else:
        std_fb = np.full((1, n_c), max(MIN_ROBUST_GAP_STD_DAYS, float(fallback_cust_std_gap_days)), dtype=np.float32)

    has_item_cycle = has_bought & (urgency > 1e-6)
    est_med = np.where(has_item_cycle, np.clip(delta_days / np.maximum(5.0 * urgency, 1e-4), 1.0, 365.0), med_fb)
    z_i = (delta_days - est_med) / std_fb
    due_z = np.where(has_bought, np.tanh(z_i / 2.0), 0.0).astype(np.float32)
    peak = np.where(has_bought, np.exp(-0.5 * np.minimum(z_i * z_i, 60.0)), 0.0).astype(np.float32)
    out = np.zeros((b_size, n_c, 2), dtype=np.float32)
    out[..., 0] = due_z
    out[..., 1] = peak
    return out


def assemble_cand_43_timing(
    cand42_np: np.ndarray,
    item_timing_2_np: np.ndarray,
) -> np.ndarray:
    """Build `(B, C, 43)` float32: replaces deleted col 4 (`base_sku_urgency`) with `item_qty_due_z_norm` and appends `item_cycle_peak`."""
    c42 = np.asarray(cand42_np, dtype=np.float32)
    t2 = np.asarray(item_timing_2_np, dtype=np.float32)
    if c42.ndim != 3 or c42.shape[-1] != NUM_CAND_42_FEATURES:
        raise ValueError(f"Expected cand42 shape (B, C, 42), got {c42.shape}")
    if t2.shape != (c42.shape[0], c42.shape[1], 2):
        raise ValueError(f"Expected item_timing_2 shape {(c42.shape[0], c42.shape[1], 2)}, got {t2.shape}")
    out = np.empty((c42.shape[0], c42.shape[1], NUM_CAND_43_TIMING_FEATURES), dtype=np.float32)
    out[..., :NUM_CAND_42_FEATURES] = c42
    out[..., 4] = t2[..., 0]     # replaces deleted `base_sku_urgency` in-place (cols 5..41 untouched!)
    out[..., 42] = t2[..., 1]    # `item_cycle_peak`
    return out


def build_cust_11_timing_features(
    tabular_features: torch.Tensor,
    cust_timing_4: torch.Tensor,
) -> torch.Tensor:
    """Build `(B, 11)` customer features: `CUST_7` (drops `customer_overdue_ratio` & dead cols) + `cust_timing_4`."""
    if tabular_features.shape[-1] == 11:
        cust_7 = prune_cust_7(tabular_features).to(dtype=torch.float32)
    elif tabular_features.shape[-1] == NUM_CUST_7_FEATURES:
        cust_7 = tabular_features.to(dtype=torch.float32)
    else:
        raise ValueError(f"Expected 11 or 7 customer features, got {tabular_features.shape[-1]}")
    ct4 = cust_timing_4.to(device=cust_7.device, dtype=torch.float32)
    if ct4.shape != (cust_7.shape[0], 4):
        raise ValueError(f"Expected cust_timing_4 shape {(cust_7.shape[0], 4)}, got {ct4.shape}")
    return torch.cat([cust_7, ct4], dim=-1)


def assemble_cand_44_repeat_rich(
    cand43_np: np.ndarray,
    item_last10_np: np.ndarray,
) -> np.ndarray:
    """Build `(B, C, 44)` float32: appends `user_bn_last_10_ord_share` (col 43) onto `cand_43`."""
    c43 = np.asarray(cand43_np, dtype=np.float32)
    l10 = np.asarray(item_last10_np, dtype=np.float32)
    if c43.ndim != 3 or c43.shape[-1] != NUM_CAND_43_TIMING_FEATURES:
        raise ValueError(f"Expected cand43 shape (B, C, 43), got {c43.shape}")
    if l10.ndim == 3 and l10.shape[-1] == 1:
        l10 = l10[..., 0]
    if l10.shape != (c43.shape[0], c43.shape[1]):
        raise ValueError(f"Expected item_last10 shape {(c43.shape[0], c43.shape[1])}, got {l10.shape}")
    out = np.empty((c43.shape[0], c43.shape[1], NUM_CAND_44_FEATURES), dtype=np.float32)
    out[..., :NUM_CAND_43_TIMING_FEATURES] = c43
    out[..., 43] = np.clip(l10, 0.0, 1.0)
    return out


def build_cust_14_timing_features(
    tabular_features: torch.Tensor,
    cust_timing_4: torch.Tensor,
    cust_extra_3: torch.Tensor,
) -> torch.Tensor:
    """Build `(B, 14)` customer features: `CUST_11` + `cust_extra_3` (`regularity`, `max_item_peak`, `log1p_sum_peak`)."""
    cust_11 = build_cust_11_timing_features(tabular_features, cust_timing_4)
    ce3 = cust_extra_3.to(device=cust_11.device, dtype=torch.float32)
    if ce3.shape != (cust_11.shape[0], 3):
        raise ValueError(f"Expected cust_extra_3 shape {(cust_11.shape[0], 3)}, got {ce3.shape}")
    return torch.cat([cust_11, ce3], dim=-1)


def fallback_cust_extra_3_from_inputs(
    prediction_days: torch.Tensor,
    seq_purchase_dates: torch.Tensor,
    attention_mask: torch.Tensor,
    item_cycle_peak_np: np.ndarray,
    *,
    allowed_bn: Optional[torch.Tensor] = None,
    cust_median_gap_days: Optional[torch.Tensor] = None,
    fallback_cust_median_gap_days: float = 30.0,
    fallback_cust_std_gap_days: float = 15.0,
) -> torch.Tensor:
    """Pure-array fallback computing `(B, 3)` `[cust_cycle_regularity, max_item_cycle_peak, log1p_sum_item_peak_norm]`."""
    pred_d = prediction_days.to(dtype=torch.float32)
    b_size = int(pred_d.shape[0])
    ev_days = seq_purchase_dates.to(device=pred_d.device, dtype=torch.float32) * float(DAYS_PER_YEAR)
    valid = attention_mask.to(device=pred_d.device) > 0
    out = np.zeros((b_size, 3), dtype=np.float32)
    fb_med = max(1.0, float(fallback_cust_median_gap_days))
    fb_std = max(MIN_ROBUST_GAP_STD_DAYS, float(fallback_cust_std_gap_days))

    ev_np = ev_days.detach().cpu().numpy()
    val_np = valid.detach().cpu().numpy()
    med_np = cust_median_gap_days.detach().cpu().numpy() if cust_median_gap_days is not None else None
    peaks = np.clip(np.asarray(item_cycle_peak_np, dtype=np.float64), 0.0, 1.0)
    alw_np = allowed_bn.detach().cpu().numpy().astype(bool) if allowed_bn is not None else None

    for i in range(b_size):
        v_days = ev_np[i, val_np[i]]
        if len(v_days) == 0:
            continue
        uniq = np.unique(np.round(v_days).astype(np.int64))
        if len(uniq) >= 2:
            gaps = np.diff(uniq).astype(np.float64)
            c_med = max(1.0, float(med_np[i])) if med_np is not None else max(1.0, float(np.median(gaps)))
            c_sigma = robust_gap_std(gaps, fallback_std=fb_std)
        else:
            c_med = fb_med
            c_sigma = fb_std
        out[i, 0] = float(c_med / (c_med + c_sigma))
        row_peaks = peaks[i] if alw_np is None else np.where(alw_np[i], peaks[i], 0.0)
        max_p = float(np.max(row_peaks)) if row_peaks.size > 0 else 0.0
        sum_p = float(np.sum(row_peaks)) if row_peaks.size > 0 else 0.0
        out[i, 1] = max_p
        out[i, 2] = float(min(1.0, math.log1p(max(0.0, sum_p)) / _LOG1P_50))
    return torch.from_numpy(out).to(device=pred_d.device, dtype=torch.float32)


def fallback_item_last10_from_sequence(
    seq_product_ids: torch.Tensor,
    seq_purchase_dates: torch.Tensor,
    attention_mask: torch.Tensor,
    n_bn: int,
) -> np.ndarray:
    """Pure-array fallback computing `(B, C)` `user_bn_last_10_ord_share` from sequence product IDs & dates."""
    pids_np = seq_product_ids.detach().cpu().numpy()
    ev_days = np.round(seq_purchase_dates.detach().cpu().numpy().astype(np.float64) * float(DAYS_PER_YEAR)).astype(np.int64)
    val_np = (attention_mask.detach().cpu().numpy() > 0)
    b_size = int(pids_np.shape[0])
    out = np.zeros((b_size, int(n_bn)), dtype=np.float32)
    for i in range(b_size):
        m = val_np[i]
        if not bool(m.any()):
            continue
        days_i = ev_days[i, m]
        pids_i = pids_np[i, m]
        uniq_days = np.unique(days_i)
        n_ord = len(uniq_days)
        if n_ord == 0:
            continue
        denom = float(min(10, n_ord))
        start_day = int(uniq_days[-10] if n_ord >= 10 else uniq_days[0])
        bn_days: Dict[int, set[int]] = defaultdict(set)
        for d_val, p_val in zip(days_i.tolist(), pids_i.tolist(), strict=True):
            bn_i = int(p_val) - 1
            if d_val >= start_day and 0 <= bn_i < int(n_bn):
                bn_days[bn_i].add(int(d_val))
        for bn_i, dset in bn_days.items():
            out[i, bn_i] = min(1.0, len(dset) / denom)
    return out


_FORK_RR_CTX: Dict[str, Any] = {}


def _compute_repeat_rich_for_customers(
    cids_subset: Sequence[str],
    *,
    queries_by_cid: Mapping[str, List[Tuple[int, str, int]]],
    cust_days_by_cid: Mapping[str, List[int]],
    item_days_by_cid: Mapping[str, Dict[int, List[int]]],
    cutoff_day: int,
    day_cust_prior: Mapping[int, Tuple[float, float]],
    day_item_prior: Mapping[int, Tuple[np.ndarray, np.ndarray]],
    fb_cust_med: float,
    fb_cust_std: float,
    prod_med_prior: np.ndarray,
    prod_std_prior: np.ndarray,
    allowed_mats: Mapping[str, Optional[np.ndarray]],
    item_mms: Mapping[str, np.memmap],
) -> List[Tuple[str, int, float, float, float]]:
    """Compute exact `< q_day` `cust_extra_3` & write `item_last10` memmap rows for a disjoint set of customers."""
    results: List[Tuple[str, int, float, float, float]] = []
    for cid in cids_subset:
        c_all_days = cust_days_by_cid.get(cid)
        if not c_all_days:
            continue
        q_list = queries_by_cid[cid]
        c_all_items = item_days_by_cid.get(cid)

        # Streaming pointer per customer + per item (exact match to global chronological pass)
        c_ptr = 0
        n_c_all = len(c_all_days)
        c_dirty = False
        c_med_cached = 0.0
        c_raw_std_k2 = 0.0
        c_sigma_ge3 = 0.0

        # Per-item streaming state: [all_days, ptr, dirty, med, raw_std_k2, sigma_ge3]
        active_items: Dict[int, List[Any]] = {}
        item_events_sorted: List[Tuple[int, int]] = []
        if c_all_items:
            for bn_i, d_list in c_all_items.items():
                for d_val in d_list:
                    item_events_sorted.append((d_val, bn_i))
            item_events_sorted.sort(key=lambda t: t[0])
        ie_ptr = 0
        n_ie = len(item_events_sorted)

        for q_day, s_name, row_i in q_list:
            while c_ptr < n_c_all and c_all_days[c_ptr] < q_day:
                c_ptr += 1
                if c_ptr >= 2:
                    c_dirty = True
            while ie_ptr < n_ie and item_events_sorted[ie_ptr][0] < q_day:
                e_day, bn_i = item_events_sorted[ie_ptr]
                st = active_items.get(bn_i)
                if st is None:
                    active_items[bn_i] = [[e_day], False, 0.0, 0.0, 0.0]
                else:
                    st[0].append(e_day)
                    st[1] = True
                ie_ptr += 1

            if c_ptr == 0:
                continue
            is_train_q = q_day < cutoff_day
            if c_ptr == 1:
                c_med, c_sigma = day_cust_prior[q_day] if is_train_q else (fb_cust_med, fb_cust_std)
            else:
                if c_dirty:
                    gaps = np.diff(c_all_days[:c_ptr])
                    k = len(gaps)
                    c_med_cached = max(1.0, float(np.median(gaps)))
                    if k == 2:
                        c_raw_std_k2 = float(np.std(gaps.astype(np.float64), ddof=0))
                    elif k >= 3:
                        c_sigma_ge3 = robust_gap_std(gaps, fallback_std=15.0)
                    c_dirty = False
                c_med = c_med_cached
                if c_ptr >= 4:
                    c_sigma = c_sigma_ge3
                else:
                    fb_s = day_cust_prior[q_day][1] if is_train_q else fb_cust_std
                    fb_c = float(np.clip(fb_s, MIN_ROBUST_GAP_STD_DAYS, MAX_ROBUST_GAP_STD_DAYS))
                    if c_ptr == 2:
                        c_sigma = fb_c
                    else:
                        c_sigma = float(
                            np.clip(0.5 * c_raw_std_k2 + 0.5 * fb_c, MIN_ROBUST_GAP_STD_DAYS, MAX_ROBUST_GAP_STD_DAYS)
                        )
            c_reg = float(c_med / (c_med + c_sigma))

            last10_start = c_all_days[c_ptr - 10] if c_ptr >= 10 else c_all_days[0]
            last10_denom = float(min(10, c_ptr))

            max_peak = 0.0
            sum_peak = 0.0
            if active_items:
                mm_row = item_mms[s_name][row_i]
                alw_mat = allowed_mats[s_name]
                alw_row = alw_mat[row_i] if alw_mat is not None else None
                im_med_arr, im_std_arr = day_item_prior[q_day] if is_train_q else (prod_med_prior, prod_std_prior)
                for bn_i, st in active_items.items():
                    i_days = st[0]
                    n_d = len(i_days)
                    cnt_last10 = n_d - bisect_left(i_days, last10_start)
                    if cnt_last10 > 0:
                        mm_row[bn_i] = min(1.0, cnt_last10 / last10_denom)
                    if alw_row is not None and not bool(alw_row[bn_i]):
                        continue
                    age = q_day - i_days[-1]
                    if n_d == 1:
                        i_med = float(im_med_arr[bn_i])
                        i_sigma = float(im_std_arr[bn_i])
                    else:
                        if st[1]:
                            gaps = np.diff(i_days)
                            k = len(gaps)
                            st[2] = max(1.0, float(np.median(gaps)))
                            if k == 2:
                                st[3] = float(np.std(gaps.astype(np.float64), ddof=0))
                            elif k >= 3:
                                st[4] = robust_gap_std(gaps, fallback_std=15.0)
                            st[1] = False
                        i_med = st[2]
                        if n_d >= 4:
                            i_sigma = st[4]
                        else:
                            fb_c = float(
                                np.clip(float(im_std_arr[bn_i]), MIN_ROBUST_GAP_STD_DAYS, MAX_ROBUST_GAP_STD_DAYS)
                            )
                            if n_d == 2:
                                i_sigma = fb_c
                            else:
                                i_sigma = float(
                                    np.clip(0.5 * st[3] + 0.5 * fb_c, MIN_ROBUST_GAP_STD_DAYS, MAX_ROBUST_GAP_STD_DAYS)
                                )
                    z = (age - i_med) / i_sigma
                    peak = math.exp(-0.5 * min(z * z, 60.0))
                    if peak > max_peak:
                        max_peak = peak
                    sum_peak += peak

            results.append((s_name, row_i, c_reg, max_peak, min(1.0, math.log1p(sum_peak) / _LOG1P_50)))
    return results


def _repeat_rich_fork_worker(cids_chunk: List[str]) -> List[Tuple[str, int, float, float, float]]:
    ctx = _FORK_RR_CTX
    item_mms = {s_name: np.lib.format.open_memmap(path, mode="r+") for s_name, path in ctx["item_out_paths"].items()}
    try:
        out = _compute_repeat_rich_for_customers(
            cids_chunk,
            queries_by_cid=ctx["queries_by_cid"],
            cust_days_by_cid=ctx["cust_days_by_cid"],
            item_days_by_cid=ctx["item_days_by_cid"],
            cutoff_day=ctx["cutoff_day"],
            day_cust_prior=ctx["day_cust_prior"],
            day_item_prior=ctx["day_item_prior"],
            fb_cust_med=ctx["fb_cust_med"],
            fb_cust_std=ctx["fb_cust_std"],
            prod_med_prior=ctx["prod_med_prior"],
            prod_std_prior=ctx["prod_std_prior"],
            allowed_mats=ctx["allowed_mats"],
            item_mms=item_mms,
        )
        for mm in item_mms.values():
            mm.flush()
        return out
    finally:
        del item_mms


def compute_repeat_rich_arrays(
    *,
    dev_purchases: pd.DataFrame,
    catalogue: pd.DataFrame,
    universe: Mapping[str, Any],
    priors: Mapping[str, Any],
    splits: Mapping[str, Mapping[str, Any]],
    item_out_paths: Mapping[str, Path],
    test_start: pd.Timestamp = TEST_START_V2,
    max_workers: int = 8,
) -> Dict[str, torch.Tensor]:
    """Compute strictly causal `< query_day` `cust_extra_3` (`(N, 3)` fp32) & `item_last10` (`(N, C)` fp16) across splits.

    - `cust_extra_3`: `[cust_cycle_regularity, max_item_cycle_peak, log1p_sum_item_peak_norm]`
    - `item_last10`: `user_bn_last_10_ord_share` = (# of client's last 10 order-days containing bn) / min(10, n_orders)
    Uses exact expanding `< query_day` priors for train rows (`q_day < cutoff_day`) and frozen completed
    `< train_cutoff` priors for validation rows (`q_day >= cutoff_day`), never touching held-out test (`>= test_start`).
    Parallelizes across disjoint customer subsets via memory-bounded Linux CoW `fork` workers when available.
    """
    test_start_ts = pd.Timestamp(test_start).normalize()
    cutoff_ts = pd.Timestamp(priors["train_cutoff"]).normalize()
    cutoff_day = int((cutoff_ts - PURCHASE_DATE_ORIGIN).days)
    n_bn = int(universe["num_base_names"])
    pid_map = _build_pid_to_bn_and_pack_vol(catalogue, universe)
    bn_cat = _category_by_bn(catalogue, {pid: pair[0] for pid, pair in pid_map.items()})
    rolling = _ExpandingPriors(bn_cat, int(priors.get("min_observations", 5)))
    prod_med_prior = np.asarray(priors["product_median_gap_days"], dtype=np.float64)
    prod_std_prior = np.asarray(priors["product_std_gap_days"], dtype=np.float64)
    fb_cust_med = float(priors["global_cust_median_gap_days"])
    fb_cust_std = float(priors["global_cust_std_gap_days"])

    df = dev_purchases[["customer_id", "purchase_date", "product_id"]].copy()
    df["purchase_date"] = pd.to_datetime(df["purchase_date"], format="mixed").dt.normalize()
    if not bool(df["purchase_date"].lt(test_start_ts).all()):
        raise ValueError(f"Held-out test event (>= {test_start_ts.date()}) leaked into dev_purchases!")
    df["customer_id"] = df["customer_id"].astype(str).str.strip()
    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["day"] = (df["purchase_date"] - PURCHASE_DATE_ORIGIN).dt.days.astype(np.int64)
    df["bn_idx"] = df["product_id"].map(lambda p: pid_map[p][0] if p in pid_map else -1).astype(np.int64)

    # 1. Per-customer sorted unique order days & per-(customer, bn) sorted unique order days
    cust_days_by_cid: Dict[str, List[int]] = {}
    cust_day_events: Dict[int, List[str]] = defaultdict(list)
    c_dedup = df[["customer_id", "day"]].drop_duplicates().sort_values(["customer_id", "day"], kind="mergesort")
    for cid, grp in c_dedup.groupby("customer_id", sort=False):
        d_list = grp["day"].tolist()
        cust_days_by_cid[str(cid)] = d_list
    c_train = c_dedup.loc[c_dedup["day"] < cutoff_day]
    for day_val, grp in c_train.groupby("day", sort=True):
        cust_day_events[int(day_val)] = grp["customer_id"].tolist()

    df_bn = df.loc[df["bn_idx"] >= 0]
    item_days_by_cid: Dict[str, Dict[int, List[int]]] = defaultdict(dict)
    bn_day_events: Dict[int, List[Tuple[str, int]]] = defaultdict(list)
    if not df_bn.empty:
        agg_bn = (
            df_bn[["customer_id", "bn_idx", "day"]]
            .drop_duplicates()
            .sort_values(["customer_id", "bn_idx", "day"], kind="mergesort")
        )
        for (cid, bn_i), grp in agg_bn.groupby(["customer_id", "bn_idx"], sort=False):
            item_days_by_cid[str(cid)][int(bn_i)] = grp["day"].tolist()
        bn_train = agg_bn.loc[agg_bn["day"] < cutoff_day]
        for day_val, grp in bn_train.groupby("day", sort=True):
            bn_day_events[int(day_val)] = list(
                zip(grp["customer_id"].tolist(), grp["bn_idx"].astype(int).tolist(), strict=True)
            )

    # 2. Gather queries grouped by customer & pre-create zero-initialized memmaps
    cust_extra_out: Dict[str, np.ndarray] = {}
    allowed_mats: Dict[str, Optional[np.ndarray]] = {}
    queries_by_cid: Dict[str, List[Tuple[int, str, int]]] = defaultdict(list)
    train_query_days_set = set()
    total_queries = 0
    limit_day = (test_start_ts - PURCHASE_DATE_ORIGIN).days
    for s_name, meta in splits.items():
        cids = list(meta["customer_ids"])
        query_days = meta["prediction_days"]
        if (
            query_days.ndim != 1
            or not torch.isfinite(query_days).all()
            or (query_days != query_days.round()).any()
            or (query_days >= limit_day).any()
        ):
            raise ValueError("Repeat-rich timing query outside development dates")
        qdays = query_days.long().tolist()
        n_rows = len(cids)
        total_queries += n_rows
        cust_extra_out[s_name] = np.zeros((n_rows, 3), dtype=np.float32)
        alw = meta.get("allowed_bn")
        allowed_mats[s_name] = alw.detach().cpu().numpy().astype(bool) if alw is not None else None
        item_out_paths[s_name].parent.mkdir(parents=True, exist_ok=True)
        mm = np.lib.format.open_memmap(
            item_out_paths[s_name],
            mode="w+",
            dtype=np.float16,
            shape=(n_rows, n_bn),
        )
        mm[:] = 0.0
        mm.flush()
        del mm
        for row_i, (cid, qd) in enumerate(zip(cids, qdays, strict=True)):
            qd_i = int(qd)
            queries_by_cid[str(cid)].append((qd_i, s_name, row_i))
            if qd_i < cutoff_day:
                train_query_days_set.add(qd_i)

    for q_list in queries_by_cid.values():
        q_list.sort(key=lambda t: t[0])

    # 3. Single fast chronological pass over < cutoff_day events to snapshot exact expanding priors per training day
    day_cust_prior: Dict[int, Tuple[float, float]] = {}
    day_item_prior: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    if train_query_days_set:
        train_ev_days = sorted(set(cust_day_events.keys()) | set(bn_day_events.keys()))
        last_c_day: Dict[str, int] = {}
        last_i_day: Dict[Tuple[str, int], int] = {}
        ev_ptr = 0
        n_ev = len(train_ev_days)
        for q_day in sorted(train_query_days_set):
            while ev_ptr < n_ev and train_ev_days[ev_ptr] < q_day:
                e_day = train_ev_days[ev_ptr]
                for c_ev in cust_day_events.get(e_day, ()):
                    prev = last_c_day.get(c_ev)
                    if prev is not None:
                        rolling.add_customer(e_day - prev)
                    last_c_day[c_ev] = e_day
                for c_ev, bn_i in bn_day_events.get(e_day, ()):
                    key = (c_ev, bn_i)
                    prev = last_i_day.get(key)
                    if prev is not None:
                        rolling.add_item(bn_i, e_day - prev)
                    last_i_day[key] = e_day
                ev_ptr += 1
            day_cust_prior[q_day] = rolling.customer_prior()
            med_arr = np.empty(n_bn, dtype=np.float64)
            std_arr = np.empty(n_bn, dtype=np.float64)
            for bn_i in range(n_bn):
                m_v, s_v = rolling.item_prior(bn_i)
                med_arr[bn_i] = m_v
                std_arr[bn_i] = s_v
            day_item_prior[q_day] = (med_arr, std_arr)

    # 4. Execute customer-partitioned feature computation (parallel Linux CoW fork when large; inline otherwise)
    active_cids = sorted(queries_by_cid.keys())
    can_fork = (
        sys.platform == "linux"
        and int(max_workers) > 1
        and total_queries >= 4000
        and len(active_cids) >= 8
        and not (torch.cuda.is_available() and torch.cuda.is_initialized())
        and ("torch_xla" not in sys.modules)
    )
    n_workers = 1
    if can_fork:
        cpu_cnt = os.cpu_count() or 1
        n_workers = max(1, min(int(max_workers), max(1, cpu_cnt - 2), len(active_cids) // 4))

    if n_workers > 1:
        chunks = [active_cids[i::n_workers] for i in range(n_workers)]
        chunks = [c for c in chunks if c]
        _FORK_RR_CTX.clear()
        _FORK_RR_CTX.update(
            queries_by_cid=queries_by_cid,
            cust_days_by_cid=cust_days_by_cid,
            item_days_by_cid=item_days_by_cid,
            cutoff_day=cutoff_day,
            day_cust_prior=day_cust_prior,
            day_item_prior=day_item_prior,
            fb_cust_med=fb_cust_med,
            fb_cust_std=fb_cust_std,
            prod_med_prior=prod_med_prior,
            prod_std_prior=prod_std_prior,
            allowed_mats=allowed_mats,
            item_out_paths=item_out_paths,
        )
        try:
            ctx = mp.get_context("fork")
            with ProcessPoolExecutor(max_workers=len(chunks), mp_context=ctx) as ex:
                for chunk_res in ex.map(_repeat_rich_fork_worker, chunks):
                    for s_name, row_i, c_reg, max_peak, log_sum_peak in chunk_res:
                        cust_extra_out[s_name][row_i] = (c_reg, max_peak, log_sum_peak)
        finally:
            _FORK_RR_CTX.clear()
    else:
        item_mms = {s_name: np.lib.format.open_memmap(path, mode="r+") for s_name, path in item_out_paths.items()}
        try:
            res = _compute_repeat_rich_for_customers(
                active_cids,
                queries_by_cid=queries_by_cid,
                cust_days_by_cid=cust_days_by_cid,
                item_days_by_cid=item_days_by_cid,
                cutoff_day=cutoff_day,
                day_cust_prior=day_cust_prior,
                day_item_prior=day_item_prior,
                fb_cust_med=fb_cust_med,
                fb_cust_std=fb_cust_std,
                prod_med_prior=prod_med_prior,
                prod_std_prior=prod_std_prior,
                allowed_mats=allowed_mats,
                item_mms=item_mms,
            )
            for s_name, row_i, c_reg, max_peak, log_sum_peak in res:
                cust_extra_out[s_name][row_i] = (c_reg, max_peak, log_sum_peak)
            for mm in item_mms.values():
                mm.flush()
        finally:
            del item_mms

    return {s_name: torch.from_numpy(arr) for s_name, arr in cust_extra_out.items()}


def build_or_load_repeat_rich_cache(
    *,
    shared_meta: Mapping[str, Any],
    priors: Mapping[str, Any],
    splits: Mapping[str, Mapping[str, Any]],
    prepared_root: Path = PREPARED_ROOT,
    raw_items_path: Path = RAW_ITEMS_PATH,
    dev_purchases: Optional[pd.DataFrame] = None,
    train_cutoff: pd.Timestamp = TRAIN_CUTOFF_V2,
    test_start: pd.Timestamp = TEST_START_V2,
    force: bool = False,
    archive_dir: Optional[Path] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Build or reuse sealed `repeat_rich_v1` sidecar cache (`cust_extra_3` + `item_last10`) without touching `v3`."""
    prepared_root = Path(prepared_root)
    if dev_purchases is None:
        dev_purchases = load_v2_development_purchases()
    validate_development_events(dev_purchases, test_start)
    split_names = sorted(splits.keys())
    items_sha = file_digest(raw_items_path)
    split_digests = {
        s_name: input_digest(
            (
                splits[s_name]["customer_ids"],
                splits[s_name]["prediction_days"],
                splits[s_name].get("allowed_bn"),
            )
        )
        for s_name in split_names
    }
    priors_digest = input_digest(
        (
            str(priors.get("train_cutoff")),
            int(priors.get("min_observations", 5)),
            float(priors["global_cust_median_gap_days"]),
            float(priors["global_cust_std_gap_days"]),
            np.asarray(priors["product_median_gap_days"], dtype=np.float64),
            np.asarray(priors["product_std_gap_days"], dtype=np.float64),
        )
    )
    identity = json_digest(
        {
            "version": REPEAT_RICH_CACHE_VERSION,
            "volume_units": VOLUME_UNITS_VERSION,
            "train_cutoff": str(pd.Timestamp(train_cutoff).normalize()),
            "test_start": str(pd.Timestamp(test_start).normalize()),
            "num_base_names": int(shared_meta["universe"]["num_base_names"]),
            "base_names": list(shared_meta["universe"]["base_names"]),
            "items_sha256": items_sha,
            "priors_digest": priors_digest,
            "splits": split_digests,
            "dev_purchases_digest": input_digest((dev_purchases, shared_meta["universe"])),
        }
    )
    cache_dir = prepared_root / "repeat_rich_v1" / identity
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"
    expected_files: List[str] = []
    for s_name in split_names:
        expected_files.append(f"{s_name}_cust_extra_3.pt")
        expected_files.append(f"{s_name}_item_last10.npy")
    cache = SealedCache(cache_dir, {name: name for name in expected_files}, archive_dir)
    manifest = cache.load(force=force)
    if manifest is not None:
        print(f"[v2-timing] Reusing verified repeat-rich v1 sidecar cache -> {manifest_path}", flush=True)
        return cache_dir, manifest

    t0 = time.perf_counter()
    catalogue = load_product_catalogue(raw_items_path)
    counts_str = ", ".join(f"{s}={len(splits[s]['customer_ids']):,}" for s in split_names)
    print(f"[v2-timing] Building repeat-rich v1 sidecar cache ({counts_str})...", flush=True)
    with TemporaryDirectory(dir=cache_dir) as scratch:
        item_tmps = {s_name: Path(scratch) / f"{s_name}_item_last10.npy" for s_name in split_names}
        cust_tensors = compute_repeat_rich_arrays(
            dev_purchases=dev_purchases,
            catalogue=catalogue,
            universe=shared_meta["universe"],
            priors=priors,
            splits=splits,
            item_out_paths=item_tmps,
            test_start=test_start,
        )
        for s_name in split_names:
            item_tmps[s_name].replace(cache_dir / f"{s_name}_item_last10.npy")
            atomic_torch_save(cust_tensors[s_name], cache_dir / f"{s_name}_cust_extra_3.pt")

    manifest = {
        "version": REPEAT_RICH_CACHE_VERSION,
        "identity": identity,
        "split_names": split_names,
        "cust_extra_3_names": list(CUST_EXTRA_3_NAMES),
        "cust_14_names": list(CUST_14_TIMING_FEATURE_NAMES),
        "cust_14_mlp_indices": list(CUST_14_REPLENISHMENT_MLP_INDICES),
        "cand_44_names": list(CAND_44_REPEAT_RICH_FEATURE_NAMES),
        "output_sha256": {f: file_digest(cache_dir / f) for f in expected_files},
        "elapsed_seconds": float(time.perf_counter() - t0),
    }
    atomic_json(manifest, manifest_path, overwrite=True)
    cache.publish()
    print(f"[v2-timing] Sealed repeat-rich v1 cache in {manifest['elapsed_seconds']:.1f}s -> {manifest_path}", flush=True)
    return cache_dir, manifest


def load_repeat_rich_cache(
    cache_dir: Path,
    split_names: Sequence[str],
    *,
    in_memory: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, np.ndarray]]:
    """Load `({split: cust_extra_3}, {split: item_last10})` from a sealed `repeat_rich_v1` cache."""
    cache_dir = Path(cache_dir)
    mmap_mode = None if in_memory else "r"
    cust_map: Dict[str, torch.Tensor] = {}
    item_map: Dict[str, np.ndarray] = {}
    for s_name in split_names:
        cust_map[s_name] = torch.load(cache_dir / f"{s_name}_cust_extra_3.pt", map_location="cpu", weights_only=False)
        item_map[s_name] = np.load(cache_dir / f"{s_name}_item_last10.npy", mmap_mode=mmap_mode)
    return cust_map, item_map


def _rankdata_avg(x: np.ndarray) -> np.ndarray:
    """Fast tie-averaged ranks for Spearman correlation without requiring scipy."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    sorted_x = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    xm = x64 - x64.mean()
    ym = y64 - y64.mean()
    denom = float(np.sqrt(np.sum(xm * xm) * np.sum(ym * ym)))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(np.sum(xm * ym) / denom, -1.0, 1.0))


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    return _safe_pearson(_rankdata_avg(x), _rankdata_avg(y))


def audit_feature_matrix_correlations(
    features: Mapping[str, np.ndarray],
    y: np.ndarray,
    *,
    groups: Optional[Sequence[str]] = None,
    feature_sets: Optional[Mapping[str, Sequence[str]]] = None,
    collinearity_threshold: float = 0.80,
) -> Dict[str, Any]:
    """Programmatically compute univariate ROC-AUC, PR-AUC, Spearman/Pearson correlations & collinearity.

    Returns:
      - `per_feature`: sorted list (by `abs_roc_auc_lift = |roc_auc - 0.5|`) with `roc_auc`,
        `pr_auc`, `pearson_r`, `spearman_rho`, `pos_mean`, `neg_mean`, `nonzero_rate`.
      - `high_collinearity_pairs`: all feature pairs with `|pearson_r| >= collinearity_threshold`.
      - `pearson_matrix`: full pairwise Pearson correlation dict.
      - `grouped_logistic_cv`: optional customer-grouped 2-fold LogisticRegression ROC-AUC / PR-AUC
        comparing named `feature_sets` (e.g. `old_features` vs `new_features` vs `combined`).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score

    y_bin = np.asarray(y, dtype=np.int32)
    if y_bin.ndim != 1 or len(y_bin) == 0:
        raise ValueError("Expected non-empty 1D binary label vector y.")
    n_pos = int(y_bin.sum())
    n_neg = int(len(y_bin) - n_pos)
    names = list(features.keys())
    cols = {k: np.nan_to_num(np.asarray(v, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0) for k, v in features.items()}

    per_feature: List[Dict[str, Any]] = []
    pos_mask = y_bin == 1
    neg_mask = ~pos_mask
    for name in names:
        x = cols[name]
        if len(x) != len(y_bin):
            raise ValueError(f"Feature {name!r} length {len(x)} != len(y) {len(y_bin)}")
        if n_pos > 0 and n_neg > 0 and float(np.std(x)) > 1e-12:
            raw_auc = float(roc_auc_score(y_bin, x))
            # Report both directional ROC-AUC and flipped-sign ROC-AUC (for inverse features like days_since_last)
            best_dir = "+" if raw_auc >= 0.5 else "-"
            dir_auc = raw_auc if raw_auc >= 0.5 else (1.0 - raw_auc)
            pr_auc = float(average_precision_score(y_bin, x if best_dir == "+" else -x))
            pr_r = _safe_pearson(x, y_bin)
            sp_r = _safe_spearman(x, y_bin)
        else:
            raw_auc, dir_auc, pr_auc, pr_r, sp_r, best_dir = 0.5, 0.5, 0.0, 0.0, 0.0, "+"
        per_feature.append(
            {
                "feature": name,
                "roc_auc_raw": raw_auc,
                "roc_auc_best_dir": dir_auc,
                "direction": best_dir,
                "pr_auc_best_dir": pr_auc,
                "pearson_r": pr_r,
                "spearman_rho": sp_r,
                "pos_mean": float(x[pos_mask].mean()) if n_pos else 0.0,
                "neg_mean": float(x[neg_mask].mean()) if n_neg else 0.0,
                "nonzero_rate": float(np.mean(np.abs(x) > 1e-9)),
            }
        )
    per_feature.sort(key=lambda r: abs(r["roc_auc_raw"] - 0.5), reverse=True)

    pearson_mat: Dict[str, Dict[str, float]] = {k: {} for k in names}
    high_pairs: List[Dict[str, Any]] = []
    for i, ni in enumerate(names):
        pearson_mat[ni][ni] = 1.0
        for j in range(i + 1, len(names)):
            nj = names[j]
            r_ij = _safe_pearson(cols[ni], cols[nj])
            pearson_mat[ni][nj] = r_ij
            pearson_mat[nj][ni] = r_ij
            if abs(r_ij) >= float(collinearity_threshold):
                high_pairs.append(
                    {
                        "feature_a": ni,
                        "feature_b": nj,
                        "pearson_r": r_ij,
                        "spearman_rho": _safe_spearman(cols[ni], cols[nj]),
                    }
                )
    high_pairs.sort(key=lambda p: abs(p["pearson_r"]), reverse=True)

    cv_results: Dict[str, Dict[str, float]] = {}
    if feature_sets and n_pos > 10 and n_neg > 10:
        if groups is not None:
            import hashlib

            fold_ids = np.array(
                [int(hashlib.blake2b(str(g).encode("utf-8"), digest_size=4).hexdigest(), 16) % 2 for g in groups],
                dtype=np.int32,
            )
        else:
            fold_ids = np.arange(len(y_bin), dtype=np.int32) % 2

        for set_name, f_list in feature_sets.items():
            X = np.column_stack([cols[f] for f in f_list])
            oof_p = np.zeros(len(y_bin), dtype=np.float64)
            ok = True
            for f_idx in (0, 1):
                tr_m = fold_ids != f_idx
                va_m = ~tr_m
                if y_bin[tr_m].sum() == 0 or y_bin[tr_m].sum() == tr_m.sum() or va_m.sum() == 0:
                    ok = False
                    break
                clf = LogisticRegression(C=1.0, max_iter=300)
                clf.fit(X[tr_m], y_bin[tr_m])
                oof_p[va_m] = clf.predict_proba(X[va_m])[:, 1]
            if ok:
                cv_results[set_name] = {
                    "num_features": len(f_list),
                    "oof_roc_auc": float(roc_auc_score(y_bin, oof_p)),
                    "oof_pr_auc": float(average_precision_score(y_bin, oof_p)),
                }

    return {
        "samples": int(len(y_bin)),
        "positives": n_pos,
        "negatives": n_neg,
        "positive_rate": float(n_pos / len(y_bin)),
        "per_feature": per_feature,
        "high_collinearity_pairs": high_pairs,
        "pearson_matrix": pearson_mat,
        "grouped_logistic_cv": cv_results,
    }


def run_train_only_replenishment_correlation_audit(
    *,
    dev_purchases: Optional[pd.DataFrame] = None,
    catalogue: Optional[pd.DataFrame] = None,
    raw_items_path: Path = RAW_ITEMS_PATH,
    train_cutoff: pd.Timestamp = TRAIN_CUTOFF_V2,
    neg_order_share: float = 0.5,
    max_gap_fraction_after_prev: float = 0.8,
    max_train_queries: int = 30000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Strictly TRAIN-ONLY (`< train_cutoff`) programmatic ROC-AUC & correlation audit of old vs. new timing features.

    Evaluates:
      1. Date-level Buy vs. No-Buy across returning positive train dates + generated 0.8x-ramp negative train dates.
      2. Item-level Repeat Buy vs. No-Buy across previously bought items on those exact same train dates.
    Zero Validation or Held-Out Test data is ever touched!
    """
    from recommender.catalogue import RollingCandidatePool
    from recommender.experiments.roadmap_v2.dated_baskets import basket_cases
    from recommender.experiments.roadmap_v2.stage5_base_entity import build_base_name_universe

    from .negative_dates import sample_negative_date_cases

    train_cutoff_ts = pd.Timestamp(train_cutoff).normalize()
    from recommender.experiments.roadmap_v2.native_base_name import customer_recency_features, item_recency_feature

    if train_cutoff_ts > TRAIN_CUTOFF_V2:
        raise ValueError("Audit cutoff exceeds TRAIN_CUTOFF_V2")
    if catalogue is None:
        catalogue = load_product_catalogue(raw_items_path)
    if dev_purchases is None:
        dev_purchases = load_v2_development_purchases(before=train_cutoff_ts)
    tr_df = dev_purchases.copy()
    tr_df["purchase_date"] = pd.to_datetime(tr_df["purchase_date"], format="mixed").dt.normalize()
    tr_df = tr_df.loc[tr_df["purchase_date"] < train_cutoff_ts].copy()
    if tr_df.empty:
        raise ValueError(f"No training rows < {train_cutoff_ts.date()}.")
    pids = sorted(tr_df["product_id"].astype(str).str.strip().unique().tolist())
    universe = build_base_name_universe(pids, catalogue, tr_df, train_cutoff=train_cutoff_ts)
    priors = compute_train_only_replenishment_priors(tr_df, universe, catalogue, train_cutoff=train_cutoff_ts)
    pool = RollingCandidatePool(catalogue, tr_df)
    pos_cases_all, _ = basket_cases(
        tr_df, pids, universe, pool, train_cutoff=train_cutoff_ts, test_start=train_cutoff_ts
    )
    pos_tr = [b for b in pos_cases_all["train"] if not b.first]
    neg_cases_all, sample_stats = sample_negative_date_cases(
        tr_df,
        pids,
        universe,
        pool,
        positive_cases={"train": pos_tr, "val": []},
        train_cutoff=train_cutoff_ts,
        test_start=train_cutoff_ts,
        neg_order_share=neg_order_share,
        pre_due_negative_fraction=0.5,
        max_gap_fraction_after_prev=max_gap_fraction_after_prev,
        fallback_cust_median_gap_days=priors["global_cust_median_gap_days"],
        seed=seed,
    )
    neg_tr = neg_cases_all["train"]

    rng = np.random.default_rng(int(seed))
    if max_train_queries > 0 and (len(pos_tr) + len(neg_tr)) > max_train_queries:
        half = max_train_queries // 2
        if len(pos_tr) > half:
            pos_idx = np.sort(rng.choice(len(pos_tr), size=half, replace=False))
            pos_tr = [pos_tr[int(i)] for i in pos_idx]
        rem = max_train_queries - len(pos_tr)
        if len(neg_tr) > rem:
            neg_idx = np.sort(rng.choice(len(neg_tr), size=rem, replace=False))
            neg_tr = [neg_tr[int(i)] for i in neg_idx]

    # Single chronological replay strictly < query_day comparing OLD vs NEW customer & repeat-item features
    pid_map = _build_pid_to_bn_and_pack_vol(catalogue, universe)
    tr_df["customer_id"] = tr_df["customer_id"].astype(str).str.strip()
    tr_df["product_id"] = tr_df["product_id"].astype(str).str.strip()
    tr_df["day"] = (tr_df["purchase_date"] - PURCHASE_DATE_ORIGIN).dt.days.astype(np.int64)
    tr_df["qty"] = pd.to_numeric(tr_df["quantity"], errors="coerce").fillna(0.0).clip(lower=0.0)
    tr_df["bn_idx"] = tr_df["product_id"].map(lambda p: pid_map[p][0] if p in pid_map else -1).astype(np.int64)
    tr_df["canon_vol"] = tr_df["qty"].to_numpy(dtype=np.float64) * tr_df["product_id"].map(
        lambda p: pid_map[p][1] if p in pid_map else 1.0
    ).to_numpy(dtype=np.float64)

    cust_day_ev: Dict[int, List[str]] = defaultdict(list)
    for d_v, g in tr_df[["day", "customer_id"]].drop_duplicates().groupby("day", sort=True):
        cust_day_ev[int(d_v)] = g["customer_id"].tolist()

    bn_day_ev: Dict[int, List[Tuple[str, int, float]]] = defaultdict(list)
    df_bn = tr_df.loc[tr_df["bn_idx"] >= 0]
    if not df_bn.empty:
        agg = df_bn.groupby(["day", "customer_id", "bn_idx"], sort=True)["canon_vol"].sum().reset_index()
        for d_v, g in agg.groupby("day", sort=True):
            bn_day_ev[int(d_v)] = list(
                zip(
                    g["customer_id"].tolist(),
                    g["bn_idx"].astype(int).tolist(),
                    g["canon_vol"].astype(float).tolist(),
                    strict=True,
                )
            )
    ev_days = sorted(set(cust_day_ev.keys()) | set(bn_day_ev.keys()))

    all_q: List[Tuple[int, str, int, np.ndarray, np.ndarray]] = []
    for b in pos_tr:
        all_q.append((int((b.date - PURCHASE_DATE_ORIGIN).days), str(b.customer), 1, np.asarray(b.target, dtype=bool), b.allowed))
    for b in neg_tr:
        all_q.append((int((b.date - PURCHASE_DATE_ORIGIN).days), str(b.customer), 0, np.asarray(b.target, dtype=bool), b.allowed))
    all_q.sort(key=lambda t: t[0])

    rolling = _ExpandingPriors(
        _category_by_bn(catalogue, {pid: pair[0] for pid, pair in pid_map.items()}), priors["min_observations"]
    )

    cust_cols: Dict[str, List[float]] = {
        k: []
        for k in (
            "customer_age",
            "customer_overdue_ratio_OLD",
            "cust_due_delta_norm_PREV",
            "cust_due_z_norm_NEW",
            "cust_cycle_peak_NEW",
            "cust_gap_trend_NEW",
            "cust_cadence_conf_NEW",
            "cust_gap_cv_INFO",
        )
    }
    cust_y: List[int] = []
    cust_groups: List[str] = []

    item_cols: Dict[str, List[float]] = {
        k: []
        for k in (
            "days_since_last_item_norm",
            "base_sku_urgency_OLD",
            "item_due_delta_norm_PREV",
            "item_due_z_norm_NEW",
            "item_cycle_peak_NEW",
            "item_qty_due_z_norm_NEW",
            "item_last_vs_avg_vol_norm_NEW",
            "item_order_count_norm",
        )
    }
    item_y: List[int] = []
    item_groups: List[str] = []

    c_hist: Dict[str, List[int]] = defaultdict(list)
    i_hist: Dict[str, Dict[int, List[Any]]] = defaultdict(dict)
    ev_ptr = 0
    for q_day, cid, is_pos_day, target_bn, allowed_bn in all_q:
        while ev_ptr < len(ev_days) and ev_days[ev_ptr] < q_day:
            ed = ev_days[ev_ptr]
            for ce in cust_day_ev.get(ed, ()):
                if c_hist[ce]:
                    rolling.add_customer(ed - c_hist[ce][-1])
                c_hist[ce].append(ed)
            for ce, bi, cv in bn_day_ev.get(ed, ()):
                st = i_hist[ce].get(bi)
                if st is None:
                    i_hist[ce][bi] = [[ed], float(cv), float(cv)]
                else:
                    rolling.add_item(bi, ed - st[0][-1])
                    st[0].append(ed)
                    st[1] += float(cv)
                    st[2] = float(cv)
            ev_ptr += 1

        cd = c_hist.get(cid)
        if not cd:
            continue
        days_c = float(q_day - cd[-1])
        timing, c_med, c_sig = _customer_timing(cd, q_day, rolling.customer_prior())
        age, old_over = customer_recency_features(days_c, c_med if len(cd) >= 2 else 30.0)
        cust_cols["customer_age"].append(age)
        cust_cols["customer_overdue_ratio_OLD"].append(old_over)
        cust_cols["cust_due_delta_norm_PREV"].append(math.tanh((days_c - c_med) / max(c_med, 7.0)))
        for name, value in zip(CUST_TIMING_4_NAMES, timing, strict=True):
            cust_cols[name + "_NEW"].append(float(np.float32(value)))
        cust_cols["cust_gap_cv_INFO"].append(min(3.0, c_sig / c_med))
        cust_y.append(is_pos_day)
        cust_groups.append(cid)

        for bi, st in i_hist.get(cid, {}).items():
            if not allowed_bn[bi]:
                continue
            id_list = st[0]
            days_i = q_day - id_list[-1]
            timing, i_med, z_i, vr = _item_timing(st, q_day, rolling.item_prior(bi))
            old_urg = min(1.0, days_i / i_med / 5.0) if len(id_list) >= 2 else 0.0
            item_cols["days_since_last_item_norm"].append(float(np.float16(item_recency_feature(days_i))))
            item_cols["base_sku_urgency_OLD"].append(old_urg)
            item_cols["item_due_delta_norm_PREV"].append(math.tanh((days_i - i_med) / max(i_med, 7.0)))
            item_cols["item_due_z_norm_NEW"].append(math.tanh(z_i / 2.0))
            item_cols["item_cycle_peak_NEW"].append(float(np.float16(timing[1])))
            item_cols["item_qty_due_z_norm_NEW"].append(float(np.float16(timing[0])))
            item_cols["item_last_vs_avg_vol_norm_NEW"].append(math.tanh(math.log(vr)))
            item_cols["item_order_count_norm"].append(min(1.0, math.log1p(len(id_list)) / math.log1p(50.0)))
            item_y.append(int(bool(target_bn[bi])) if bi < len(target_bn) else 0)
            item_groups.append(cid)

    cust_audit = audit_feature_matrix_correlations(
        {k: np.asarray(v, dtype=np.float64) for k, v in cust_cols.items()},
        np.asarray(cust_y, dtype=np.int32),
        groups=cust_groups,
        feature_sets={
            "old_age_plus_overdue": ["customer_age", "customer_overdue_ratio_OLD"],
            "prev_age_plus_due_delta": ["customer_age", "cust_due_delta_norm_PREV"],
            "new_timing4_only_no_age": [
                "cust_due_z_norm_NEW",
                "cust_cycle_peak_NEW",
                "cust_gap_trend_NEW",
                "cust_cadence_conf_NEW",
            ],
            "new_age_plus_timing4": [
                "customer_age",
                "cust_due_z_norm_NEW",
                "cust_cycle_peak_NEW",
                "cust_gap_trend_NEW",
                "cust_cadence_conf_NEW",
            ],
        },
    )
    item_audit = audit_feature_matrix_correlations(
        {k: np.asarray(v, dtype=np.float64) for k, v in item_cols.items()},
        np.asarray(item_y, dtype=np.int32),
        groups=item_groups,
        feature_sets={
            "old_days_plus_urgency": ["days_since_last_item_norm", "base_sku_urgency_OLD", "item_order_count_norm"],
            "prev_days_plus_due_delta": [
                "days_since_last_item_norm",
                "item_due_delta_norm_PREV",
                "item_order_count_norm",
            ],
            "final_timing_without_days": [
                "item_cycle_peak_NEW",
                "item_qty_due_z_norm_NEW",
                "item_order_count_norm",
            ],
            "final_timing_with_days": [
                "days_since_last_item_norm",
                "item_cycle_peak_NEW",
                "item_qty_due_z_norm_NEW",
                "item_order_count_norm",
            ],
        },
    )
    return {
        "timing_version": REPLENISHMENT_TIMING_CACHE_VERSION,
        "scope": f"strictly_train_only (< {train_cutoff_ts.date()})",
        "neg_order_share": float(neg_order_share),
        "max_gap_fraction_after_prev": float(max_gap_fraction_after_prev),
        "sampling_stats": sample_stats["train"],
        "priors_summary": {
            "global_cust_median_gap_days": priors["global_cust_median_gap_days"],
            "global_cust_std_gap_days": priors["global_cust_std_gap_days"],
            "global_item_median_gap_days": priors["global_item_median_gap_days"],
            "global_item_std_gap_days": priors["global_item_std_gap_days"],
        },
        "customer_buy_vs_nobuy": cust_audit,
        "repeat_item_buy_vs_nobuy": item_audit,
    }
