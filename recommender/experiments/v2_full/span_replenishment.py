"""Smooth continuous 5-span replenishment features (`span_replenishment_v1`) for `v2_full`.

Transforms all today-only (`Δ = 0`) customer and item replenishment features into a unified,
C^∞-smooth analytic renewal representation across all 5 prediction time spans:
  - Span 0: `1d`     `[t + 0,  t + 0]`  (L = 1,  mid = 0.0)
  - Span 1: `1_7d`   `[t + 1,  t + 7]`  (L = 7,  mid = 4.0)
  - Span 2: `8_16d`  `[t + 8,  t + 16]` (L = 9,  mid = 12.0)
  - Span 3: `17_30d` `[t + 17, t + 30]` (L = 14, mid = 23.5)
  - Span 4: `31_60d` `[t + 31, t + 60]` (L = 30, mid = 45.5)

Causality & date semantics:
  - Every historical quantity (`last_day`, `mu`, `sigma`, `ratio`) uses purchases strictly `< t`.
  - Lapse/survival weight `S(d; mu, sigma)` is evaluated at **today's observed silence** `d = t - last_day`
    using the customer/item's gap standard deviation `sigma`:
        `scale = max(1.5 * sigma, 0.2 * mu)`
        `z_lapse = max(0, d - mu) / scale`
        `S(d) = 1 / (1 + z_lapse^2)`  (heavy-tail survival; beat half-Gaussian on every span in train probe)
  - Expected purchases in span `h = [lo_h, hi_h]` integrates strictly positive Fenton-Wilkinson Log-Normal
    renewal cycles (`t_1 = max(1, mu * ratio)`, `t_k = t_1 + (k - 1) * mu`,
    `sigma_log_k = clamp(sqrt(log(1 + k * sigma^2 / t_k^2)), 0.15, 2.0)`) over `[d + lo_h, d + hi_h]`
    (zero negative-time probability leak!) plus an analytic steady-state tail `(1 / mu)` beyond `k = 24`,
    multiplied by `S(d)`.
  - Today's due-date position `today_due_z = tanh((log(max(d, 0.5)) - log(t_1)) / (2 * sigma_log_1))` smoothly
    indicates in ratio space whether today is already past (+1), near (~0), or before (-1) the expected due date.

Storage efficiency:
  - Customer 5-span features are tiny dense `(N, 5, 4)` float32 (~18 MB across all 275k train rows).
  - Item parameters `(d, mu, sigma, ratio)` are stored as an ultra-compact CSR sparse cache strictly for
    previously bought `(row, bn_idx)` pairs (~41 MB across all 275k train rows vs. ~6.9 GB dense), then
    expanded on-the-fly on GPU/CPU inside `Wave2BE2ERanker.forward()` via exact 6-edge `0.5 * torch.erfc`.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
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
from recommender.sequences import PURCHASE_DATE_ORIGIN
from recommender.shared_data import atomic_torch_save

from .config import (
    PREPARED_ROOT,
    RAW_ITEMS_PATH,
    TEST_START_V2,
    TRAIN_CUTOFF_V2,
    load_v2_development_purchases,
)
from .provenance import input_digest
from .replenishment_timing import (
    MAX_ROBUST_GAP_STD_DAYS,
    MIN_ROBUST_GAP_STD_DAYS,
    _ExpandingPriors,
    _build_pid_to_bn_and_pack_vol,
    _category_by_bn,
    robust_gap_std,
    validate_development_events,
)

SPAN_REPLENISHMENT_CACHE_VERSION: int = 4
SPAN_WINDOWS_5: Tuple[Tuple[int, int], ...] = (
    (0, 0),    # 1d (today)
    (1, 7),    # 1-7d
    (8, 16),   # 8-16d
    (17, 30),  # 17-30d
    (31, 60),  # 31-60d
)
SPAN_NAMES_5: Tuple[str, ...] = ("1d", "1_7d", "8_16d", "17_30d", "31_60d")
NUM_SPANS_5: int = len(SPAN_WINDOWS_5)

CUST_SPAN_FEATURE_NAMES: Tuple[str, ...] = (
    "cust_span_expected",
    "cust_today_due_z",
    "sum_item_span_expected",
    "cust_lapse_survival",
)
NUM_CUST_SPAN_FEATURES: int = len(CUST_SPAN_FEATURE_NAMES)

ITEM_SPAN_FEATURE_NAMES: Tuple[str, ...] = (
    "item_span_qty_expected",
    "item_today_qty_due_z",
    "item_lapse_survival",
)
NUM_ITEM_SPAN_FEATURES: int = len(ITEM_SPAN_FEATURE_NAMES)

ITEM_REPL_PARAM_DIM: int = 4  # (d, mu, sigma, ratio)
RENEWAL_MAX_HARMONICS: int = 24
LAPSE_SIGMA_MULT: float = 1.5
LAPSE_MU_FLOOR: float = 0.2
_LOG1P_10: float = math.log1p(10.0)
_LOG1P_50: float = math.log1p(50.0)
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)

_SPAN_LO_NP = np.asarray([float(lo) for lo, _ in SPAN_WINDOWS_5], dtype=np.float64)
_SPAN_HI_NP = np.asarray([float(hi) for _, hi in SPAN_WINDOWS_5], dtype=np.float64)
# Contiguous half-integer boundaries for SPAN_WINDOWS_5: [-0.5, 0.5, 7.5, 16.5, 30.5, 60.5]
_SPAN_EDGES_6_NP = np.asarray([-0.5, 0.5, 7.5, 16.5, 30.5, 60.5], dtype=np.float32)
_K_GRID_NP = np.arange(1, RENEWAL_MAX_HARMONICS + 1, dtype=np.float64)
_SQRT_K_GRID_NP = np.sqrt(_K_GRID_NP)
_NEG_INV_SQRT2_INV_SQRT_K_NP = (-_INV_SQRT2 / _SQRT_K_GRID_NP).astype(np.float32)

_SPAN_CONST_CACHE: Dict[Tuple[str, Optional[int]], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_FORK_SPAN_CTX: Dict[str, Any] = {}


_MIN_LOG_SIGMA: float = 0.15
_MAX_LOG_SIGMA: float = 2.0


def _get_span_device_consts(dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached `(edges_6, k_idx_24, k_grid_24)` on `dev` (zero per-step H2D copies)."""
    key = (dev.type, dev.index)
    cached = _SPAN_CONST_CACHE.get(key)
    if cached is not None:
        return cached
    edges_6 = torch.tensor(_SPAN_EDGES_6_NP, dtype=torch.float32, device=dev)
    k_idx = torch.arange(RENEWAL_MAX_HARMONICS, dtype=torch.float32, device=dev)
    k_grid = torch.tensor(_K_GRID_NP, dtype=torch.float32, device=dev)
    res = (edges_6, k_idx, k_grid)
    _SPAN_CONST_CACHE[key] = res
    return res


def _ndtr_scalar(x: float) -> float:
    return 0.5 * math.erfc(-x * _INV_SQRT2)


def compute_lapse_survival_scalar(d: float, mu: float, sigma: float) -> float:
    """Heavy-tail survival weight `S(d) = 1 / (1 + z_lapse^2)` in `(0, 1]` evaluated at today `d`."""
    eff_mu = max(1.0, float(mu))
    eff_sig = max(MIN_ROBUST_GAP_STD_DAYS, float(sigma))
    overdue = max(0.0, float(d) - eff_mu)
    if overdue <= 0.0:
        return 1.0
    scale = max(LAPSE_SIGMA_MULT * eff_sig, LAPSE_MU_FLOOR * eff_mu)
    z_l = overdue / scale
    return 1.0 / (1.0 + z_l * z_l)


def compute_span_raw_expected_and_due_z_scalar(
    d: float,
    mu: float,
    sigma: float,
    *,
    ratio: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute exact 5-span `(expected_norm[5], due_z[5], expected_raw[5], lapse_s)` for one `(d, mu, sigma, ratio)`.

    Uses strictly positive Fenton-Wilkinson Log-Normal renewal cycle integration over `k = 1..24`
    (zero negative-time probability leak, right-skewed B2B gap tail) plus an analytic steady-state
    tail beyond `k = 24`, multiplied by today's heavy-tail survival `S(d)`.
    """
    eff_d = max(0.0, float(d))
    eff_mu = max(1.0, float(mu))
    eff_sig = max(MIN_ROBUST_GAP_STD_DAYS, float(sigma))
    eff_ratio = float(min(4.0, max(0.25, ratio)))
    t1 = max(1.0, eff_mu * eff_ratio)
    lapse_s = compute_lapse_survival_scalar(eff_d, t1, eff_sig)

    raw_e = np.empty((NUM_SPANS_5,), dtype=np.float64)
    norm_e = np.empty((NUM_SPANS_5,), dtype=np.float64)
    due_z = np.empty((NUM_SPANS_5,), dtype=np.float64)

    tail_cut = t1 + (RENEWAL_MAX_HARMONICS - 0.5) * eff_mu
    inv_mu = 1.0 / eff_mu
    sig_sq = eff_sig * eff_sig
    sig_log_1 = min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, math.sqrt(math.log1p(sig_sq / (t1 * t1)))))
    today_due_z = math.tanh((math.log(max(eff_d, 0.5)) - math.log(t1)) / (2.0 * sig_log_1))

    for h_i in range(NUM_SPANS_5):
        lo = _SPAN_LO_NP[h_i]
        hi = _SPAN_HI_NP[h_i]
        a = eff_d + lo - 0.5
        b = eff_d + hi + 0.5
        log_a = math.log(a) if a > 0.0 else None
        log_b = math.log(b) if b > 0.0 else None

        e_sum = 0.0
        if log_b is not None:
            for k_i in range(RENEWAL_MAX_HARMONICS):
                tk = t1 + float(k_i) * eff_mu
                log_tk = math.log(tk)
                s_log_k = min(
                    _MAX_LOG_SIGMA,
                    max(_MIN_LOG_SIGMA, math.sqrt(math.log1p((float(k_i + 1) * sig_sq) / (tk * tk)))),
                )
                inv_sk = 1.0 / s_log_k
                zb = (log_b - log_tk) * inv_sk
                if zb < -8.0:
                    break
                cdf_b = _ndtr_scalar(zb)
                if log_a is None:
                    cdf_a = 0.0
                else:
                    za = (log_a - log_tk) * inv_sk
                    if za > 8.0:
                        continue
                    cdf_a = _ndtr_scalar(za)
                e_sum += max(0.0, cdf_b - cdf_a)

        if b > tail_cut:
            e_sum += max(0.0, b - max(a, tail_cut)) * inv_mu

        e_eff = max(0.0, lapse_s * e_sum)
        raw_e[h_i] = e_eff
        norm_e[h_i] = min(1.0, math.log1p(e_eff) / _LOG1P_10)
        due_z[h_i] = today_due_z

    return norm_e, due_z, raw_e, lapse_s


def compute_item_span_feats_from_params_torch(
    item_repl_params: torch.Tensor,
    active_mask: Optional[torch.Tensor] = None,
    *,
    return_raw_expected: bool = False,
) -> Any:
    """Vectorized exact GPU/CPU Log-Normal transform `(B, C, 4) -> (B, C, 5, 3)` matching scalar reference (`< 1e-5` diff).

    Input `item_repl_params[..., 0:4]` = `(d, mu, sigma, ratio)` where inactive/unseen items have `mu <= 0`.
    Output channels per span `h in 0..4`:
      0. `item_span_qty_expected` in `[0, 1]` = `min(1, log1p(S * E_h) / log1p(10))`
      1. `item_today_qty_due_z`   in `(-1, 1)` = `tanh((log(max(d, 0.5)) - log(t1)) / (2 * sigma_log_1))`
      2. `item_lapse_survival`    in `(0, 1]`  = `1 / (1 + (max(0, d - t1) / max(1.5*sigma, 0.2*t1))^2)`
    When `return_raw_expected=True`, returns `(out, raw_expected)` where `raw_expected` has shape `(B, C, 5)`.
    """
    dev = item_repl_params.device
    ctx = torch.no_grad() if not item_repl_params.requires_grad else torch.enable_grad()
    with ctx:
        p = item_repl_params.float()
        d = p[..., 0].clamp_min(0.0)
        mu_raw = p[..., 1]
        valid = mu_raw > 0.5
        if active_mask is not None:
            valid = valid & active_mask.bool()

        mu = mu_raw.clamp_min(1.0)
        sigma = p[..., 2].clamp_min(MIN_ROBUST_GAP_STD_DAYS)
        ratio = p[..., 3].clamp(0.25, 4.0)
        t1 = (mu * ratio).clamp_min(1.0)

        # Lapse / survival evaluated at today's observed silence `d`
        overdue = (d - t1).clamp_min(0.0)
        scale = torch.maximum(LAPSE_SIGMA_MULT * sigma, LAPSE_MU_FLOOR * t1)
        z_l = overdue / scale
        lapse_s = 1.0 / (1.0 + z_l * z_l)  # (B, C)

        # Cached device constants (zero per-step H2D copies); 6 contiguous edges via strictly positive Log-Normal `erfc`
        edges_6, k_idx, k_grid = _get_span_device_consts(dev)
        edge_pos = d.unsqueeze(-1) + edges_6  # (B, C, 6)
        pos_mask = edge_pos > 0.0
        log_edges = torch.log(edge_pos.clamp_min(1e-6))  # (B, C, 6)

        tk = t1.unsqueeze(-1) + mu.unsqueeze(-1) * k_idx  # (B, C, K)
        log_tk = torch.log(tk)  # (B, C, K)
        sig_sq = (sigma * sigma).unsqueeze(-1)  # (B, C, 1)
        s_log_k = torch.sqrt(torch.log1p((k_grid * sig_sq) / (tk * tk))).clamp(_MIN_LOG_SIGMA, _MAX_LOG_SIGMA)
        neg_inv_sqrt2_s = -_INV_SQRT2 / s_log_k  # (B, C, K)

        # (B, C, 6, K): 0.5 * erfc(-(log(edge) - log(tk)) / (sqrt(2) * s_log_k)), exact 0.0 where edge <= 0
        z_edges = (log_edges.unsqueeze(-1) - log_tk.unsqueeze(-2)) * neg_inv_sqrt2_s.unsqueeze(-2)
        cdf = torch.where(pos_mask.unsqueeze(-1), 0.5 * torch.erfc(z_edges), torch.zeros_like(z_edges))
        e_sum = (cdf[..., 1:, :] - cdf[..., :-1, :]).clamp_min(0.0).sum(dim=-1)  # (B, C, 5)

        a = edge_pos[..., :-1]
        b = edge_pos[..., 1:]
        tail_cut = (t1 + (RENEWAL_MAX_HARMONICS - 0.5) * mu).unsqueeze(-1)
        tail = (b - torch.maximum(a, tail_cut)).clamp_min(0.0) / mu.unsqueeze(-1)
        e_eff = ((e_sum + tail) * lapse_s.unsqueeze(-1)).clamp_min(0.0)
        expected_norm = (torch.log1p(e_eff) / _LOG1P_10).clamp(0.0, 1.0)

        sig_log_1 = s_log_k[..., 0]
        today_due_z = torch.tanh((torch.log(d.clamp_min(0.5)) - torch.log(t1)) / (2.0 * sig_log_1)).unsqueeze(-1).expand_as(expected_norm)
        lapse_5 = lapse_s.unsqueeze(-1).expand_as(expected_norm)

        out = torch.stack([expected_norm, today_due_z, lapse_5], dim=-1)  # (B, C, 5, 3)
        out = torch.where(valid.unsqueeze(-1).unsqueeze(-1), out, torch.zeros_like(out))
        if return_raw_expected:
            e_valid = torch.where(valid.unsqueeze(-1), e_eff, torch.zeros_like(e_eff))
            return out, e_valid
        return out


def _compute_span_replenishment_for_customers(
    cids_subset: Sequence[str],
    *,
    queries_by_cid: Mapping[str, List[Tuple[str, int, int]]],
    cust_days_by_cid: Mapping[str, List[int]],
    item_state_by_cid: Mapping[str, Dict[int, Tuple[List[int], List[float]]]],
    cutoff_day: int,
    day_cust_prior: Mapping[int, Tuple[float, float]],
    day_item_prior: Mapping[int, Tuple[np.ndarray, np.ndarray]],
    fb_cust_med: float,
    fb_cust_std: float,
    prod_med_prior: np.ndarray,
    prod_std_prior: np.ndarray,
    allowed_mats: Mapping[str, Optional[np.ndarray]],
) -> List[Tuple[str, int, np.ndarray, np.ndarray, np.ndarray]]:
    """Compute exact `< query_day` customer `(5, 5)` features and sparse bought-item `(k, 4)` params."""
    results: List[Tuple[str, int, np.ndarray, np.ndarray, np.ndarray]] = []
    for cid in cids_subset:
        q_list = queries_by_cid.get(cid)
        if not q_list:
            continue
        c_days = cust_days_by_cid.get(cid, [])
        i_dict = item_state_by_cid.get(cid, {})

        # Precompute per-item prefix states for O(log n) lookup per query
        i_pre: Dict[int, Tuple[List[int], List[float], List[float], np.ndarray, np.ndarray, np.ndarray]] = {}
        for bn_i, (idays, ivols) in i_dict.items():
            n_d = len(idays)
            cum_v: List[float] = []
            acc = 0.0
            for v in ivols:
                acc += v
                cum_v.append(acc)
            meds = np.zeros((n_d,), dtype=np.float64)
            raw_stds = np.zeros((n_d,), dtype=np.float64)
            iqr_stds = np.zeros((n_d,), dtype=np.float64)
            if n_d >= 2:
                gaps = np.diff(np.asarray(idays, dtype=np.float64))
                for k in range(1, n_d):
                    g = gaps[:k]
                    meds[k] = max(1.0, float(np.median(g)))
                    raw_stds[k] = float(np.std(g, ddof=0))
                    if k >= 3:
                        q25, q75 = np.percentile(g, [25.0, 75.0])
                        iqr_stds[k] = float(
                            np.clip(
                                min(raw_stds[k], 1.5 * ((q75 - q25) / 1.3489795003921634)),
                                MIN_ROBUST_GAP_STD_DAYS,
                                MAX_ROBUST_GAP_STD_DAYS,
                            )
                        )
            i_pre[bn_i] = (idays, ivols, cum_v, meds, raw_stds, iqr_stds)

        for s_name, row_i, q_day in q_list:
            c_idx = bisect_left(c_days, q_day)
            cust_span = np.zeros((NUM_SPANS_5, NUM_CUST_SPAN_FEATURES), dtype=np.float32)
            if c_idx == 0:
                results.append(
                    (
                        s_name,
                        row_i,
                        cust_span,
                        np.empty((0,), dtype=np.int16),
                        np.empty((0, ITEM_REPL_PARAM_DIM), dtype=np.float16),
                    )
                )
                continue

            if q_day < cutoff_day:
                c_prior = day_cust_prior.get(q_day, (fb_cust_med, fb_cust_std))
                im_med_arr, im_std_arr = day_item_prior.get(q_day, (prod_med_prior, prod_std_prior))
            else:
                c_prior = (fb_cust_med, fb_cust_std)
                im_med_arr, im_std_arr = prod_med_prior, prod_std_prior

            # 1. Customer-level smooth 5-span timing
            c_age = float(q_day - c_days[c_idx - 1])
            if c_idx >= 2:
                c_gaps = np.diff(np.asarray(c_days[:c_idx], dtype=np.float64))
                c_med = max(1.0, float(np.median(c_gaps)))
                c_sigma = robust_gap_std(c_gaps, fallback_std=c_prior[1])
            else:
                c_med, c_sigma = float(c_prior[0]), float(c_prior[1])
            c_exp_norm, c_due_z, _, c_lapse = compute_span_raw_expected_and_due_z_scalar(
                c_age, c_med, c_sigma, ratio=1.0
            )
            cust_span[:, 0] = c_exp_norm.astype(np.float32)
            cust_span[:, 1] = c_due_z.astype(np.float32)
            cust_span[:, 3] = float(c_lapse)

            # 2. Per-item bought parameters + customer-level sum item expected per span
            allowed_mat = allowed_mats.get(s_name)
            allowed_row = allowed_mat[row_i] if allowed_mat is not None else None
            bn_list: List[int] = []
            param_list: List[Tuple[float, float, float, float]] = []
            sum_item_raw = np.zeros((NUM_SPANS_5,), dtype=np.float64)

            for bn_i, (idays, ivols, cum_v, meds, raw_stds, iqr_stds) in i_pre.items():
                i_idx = bisect_left(idays, q_day)
                if i_idx <= 0:
                    continue
                i_age = float(q_day - idays[i_idx - 1])
                fb_med = float(im_med_arr[bn_i])
                fb_std = float(np.clip(float(im_std_arr[bn_i]), MIN_ROBUST_GAP_STD_DAYS, MAX_ROBUST_GAP_STD_DAYS))
                i_ratio = 1.0
                if i_idx == 1:
                    i_med, i_sigma = fb_med, fb_std
                else:
                    k_pos = i_idx - 1
                    i_med = float(meds[k_pos])
                    if i_idx >= 4:
                        i_sigma = float(iqr_stds[k_pos])
                    elif i_idx == 2:
                        i_sigma = fb_std
                    else:
                        i_sigma = float(
                            np.clip(
                                0.5 * float(raw_stds[k_pos]) + 0.5 * fb_std,
                                MIN_ROBUST_GAP_STD_DAYS,
                                MAX_ROBUST_GAP_STD_DAYS,
                            )
                        )
                    last_v = float(ivols[k_pos])
                    prior_avg = float(cum_v[k_pos] - last_v) / float(k_pos)
                    if prior_avg > 1e-6 and last_v > 1e-6:
                        i_ratio = min(4.0, max(0.25, last_v / prior_avg))

                bn_list.append(int(bn_i))
                param_list.append((i_age, i_med, i_sigma, i_ratio))

                if allowed_row is None or bool(allowed_row[bn_i]):
                    _, _, i_raw_e, _ = compute_span_raw_expected_and_due_z_scalar(
                        i_age, i_med, i_sigma, ratio=i_ratio
                    )
                    sum_item_raw += i_raw_e

            cust_span[:, 2] = np.minimum(1.0, np.log1p(sum_item_raw) / _LOG1P_50).astype(np.float32)

            if bn_list:
                order = np.argsort(bn_list)
                bn_arr = np.asarray(bn_list, dtype=np.int16)[order]
                param_arr = np.asarray(param_list, dtype=np.float16)[order]
            else:
                bn_arr = np.empty((0,), dtype=np.int16)
                param_arr = np.empty((0, ITEM_REPL_PARAM_DIM), dtype=np.float16)

            results.append((s_name, row_i, cust_span, bn_arr, param_arr))
    return results


def _span_fork_worker(cids_chunk: List[str]) -> List[Tuple[str, int, np.ndarray, np.ndarray, np.ndarray]]:
    ctx = _FORK_SPAN_CTX
    return _compute_span_replenishment_for_customers(
        cids_chunk,
        queries_by_cid=ctx["queries_by_cid"],
        cust_days_by_cid=ctx["cust_days_by_cid"],
        item_state_by_cid=ctx["item_state_by_cid"],
        cutoff_day=ctx["cutoff_day"],
        day_cust_prior=ctx["day_cust_prior"],
        day_item_prior=ctx["day_item_prior"],
        fb_cust_med=ctx["fb_cust_med"],
        fb_cust_std=ctx["fb_cust_std"],
        prod_med_prior=ctx["prod_med_prior"],
        prod_std_prior=ctx["prod_std_prior"],
        allowed_mats=ctx["allowed_mats"],
    )


def compute_span_replenishment_arrays(
    *,
    dev_purchases: pd.DataFrame,
    catalogue: pd.DataFrame,
    universe: Mapping[str, Any],
    priors: Mapping[str, Any],
    splits: Mapping[str, Mapping[str, Any]],
    test_start: pd.Timestamp = TEST_START_V2,
    max_workers: int = 8,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, torch.Tensor]]]:
    """Compute strictly causal `< query_day` 5-span customer `(N, 5, 4)` and CSR item `(d, mu, sigma, ratio)` caches."""
    test_start_ts = pd.Timestamp(test_start).normalize()
    test_start_day = int((test_start_ts - PURCHASE_DATE_ORIGIN).days)
    cutoff_ts = pd.Timestamp(priors["train_cutoff"]).normalize()
    if cutoff_ts > pd.Timestamp(TRAIN_CUTOFF_V2).normalize() or cutoff_ts > test_start_ts:
        raise ValueError(
            f"priors['train_cutoff']={cutoff_ts.date()} exceeds TRAIN_CUTOFF_V2 ({TRAIN_CUTOFF_V2.date()}) "
            f"or test_start ({test_start_ts.date()})."
        )
    cutoff_day = int((cutoff_ts - PURCHASE_DATE_ORIGIN).days)
    n_bn = int(universe["num_base_names"])
    pid_map = _build_pid_to_bn_and_pack_vol(catalogue, universe)
    bn_cat = _category_by_bn(catalogue, {pid: pair[0] for pid, pair in pid_map.items()})
    rolling = _ExpandingPriors(bn_cat, int(priors.get("min_observations", 5)))
    prod_med_prior = np.asarray(priors["product_median_gap_days"], dtype=np.float64)
    prod_std_prior = np.asarray(priors["product_std_gap_days"], dtype=np.float64)
    fb_cust_med = float(priors["global_cust_median_gap_days"])
    fb_cust_std = float(priors["global_cust_std_gap_days"])

    req_cols = ["customer_id", "purchase_date", "product_id"]
    has_qty = "quantity" in dev_purchases.columns
    if has_qty:
        req_cols.append("quantity")
    df = dev_purchases[req_cols].copy()
    df["purchase_date"] = pd.to_datetime(df["purchase_date"], format="mixed").dt.normalize()
    if not bool(df["purchase_date"].lt(test_start_ts).all()):
        raise ValueError(f"Held-out test event (>= {test_start_ts.date()}) leaked into dev_purchases!")
    df["customer_id"] = df["customer_id"].astype(str).str.strip()
    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["day"] = (df["purchase_date"] - PURCHASE_DATE_ORIGIN).dt.days.astype(np.int64)
    df["bn_idx"] = df["product_id"].map(lambda p: pid_map[p][0] if p in pid_map else -1).astype(np.int64)
    pack_vol = df["product_id"].map(lambda p: pid_map[p][1] if p in pid_map else 1.0).astype(np.float64)
    qty = pd.to_numeric(df["quantity"], errors="coerce").fillna(1.0).clip(lower=0.0) if has_qty else 1.0
    df["canon_vol"] = (qty * pack_vol).astype(np.float64)

    # 1. Per-customer sorted unique order days
    cust_days_by_cid: Dict[str, List[int]] = {}
    cust_day_events: Dict[int, List[str]] = defaultdict(list)
    c_dedup = df[["customer_id", "day"]].drop_duplicates().sort_values(["customer_id", "day"], kind="mergesort")
    for cid, grp in c_dedup.groupby("customer_id", sort=False):
        cust_days_by_cid[str(cid)] = grp["day"].tolist()
    c_train = c_dedup.loc[c_dedup["day"] < cutoff_day]
    for day_val, grp in c_train.groupby("day", sort=True):
        cust_day_events[int(day_val)] = grp["customer_id"].tolist()

    # 2. Per-(customer, bn) sorted unique order days + summed canonical volumes
    df_bn = df.loc[df["bn_idx"] >= 0]
    cb_agg = (
        df_bn.groupby(["customer_id", "bn_idx", "day"], as_index=False, sort=True)["canon_vol"]
        .sum()
        .sort_values(["customer_id", "bn_idx", "day"], kind="mergesort")
    )
    item_state_by_cid: Dict[str, Dict[int, Tuple[List[int], List[float]]]] = defaultdict(dict)
    item_day_events: Dict[int, List[Tuple[str, int]]] = defaultdict(list)
    for (cid, bn_i), grp in cb_agg.groupby(["customer_id", "bn_idx"], sort=False):
        item_state_by_cid[str(cid)][int(bn_i)] = (grp["day"].tolist(), grp["canon_vol"].tolist())
    cb_train = cb_agg.loc[cb_agg["day"] < cutoff_day]
    for day_val, grp in cb_train.groupby("day", sort=True):
        item_day_events[int(day_val)] = list(
            zip(grp["customer_id"].astype(str).tolist(), grp["bn_idx"].astype(int).tolist())
        )

    # 3. Collect all query rows grouped by customer and collect unique train query days for expanding priors
    queries_by_cid: Dict[str, List[Tuple[str, int, int]]] = defaultdict(list)
    allowed_mats: Dict[str, Optional[np.ndarray]] = {}
    train_query_days: set[int] = set()
    split_sizes: Dict[str, int] = {}

    for s_name, meta in splits.items():
        cids = [str(c).strip() for c in meta["customer_ids"]]
        pdays_f = torch.as_tensor(meta["prediction_days"], dtype=torch.float64).cpu().numpy()
        if not np.isfinite(pdays_f).all() or not np.array_equal(pdays_f, np.round(pdays_f)):
            raise ValueError(f"Split {s_name!r} has non-finite or non-integer prediction_days.")
        pdays = pdays_f.astype(np.int64)
        if len(pdays) > 0 and int(pdays.max()) >= test_start_day:
            raise ValueError(
                f"Split {s_name!r} contains held-out prediction_day >= test_start ({test_start_ts.date()})."
            )
        n_rows = len(cids)
        split_sizes[s_name] = n_rows
        alw = meta.get("allowed_bn")
        allowed_mats[s_name] = torch.as_tensor(alw, dtype=torch.bool).cpu().numpy() if alw is not None else None
        for r_i, (cid, qd) in enumerate(zip(cids, pdays, strict=True)):
            q_int = int(qd)
            queries_by_cid[cid].append((s_name, r_i, q_int))
            if q_int < cutoff_day:
                train_query_days.add(q_int)

    # 4. Compute exact expanding `< q_day` priors for every unique train query day
    day_cust_prior: Dict[int, Tuple[float, float]] = {}
    day_item_prior: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    last_cust_day: Dict[str, int] = {}
    last_item_day: Dict[Tuple[str, int], int] = {}
    all_event_days = sorted(set(cust_day_events.keys()) | set(item_day_events.keys()))
    ev_ptr = 0
    for q_day in sorted(train_query_days):
        while ev_ptr < len(all_event_days) and all_event_days[ev_ptr] < q_day:
            ed = all_event_days[ev_ptr]
            for cid in cust_day_events.get(ed, ()):
                prev = last_cust_day.get(cid)
                if prev is not None and ed > prev:
                    rolling.add_customer(ed - prev)
                last_cust_day[cid] = ed
            for cid, bn_i in item_day_events.get(ed, ()):
                prev = last_item_day.get((cid, bn_i))
                if prev is not None and ed > prev:
                    rolling.add_item(bn_i, ed - prev)
                last_item_day[(cid, bn_i)] = ed
            ev_ptr += 1
        day_cust_prior[q_day] = rolling.customer_prior()
        meds_d = np.empty((n_bn,), dtype=np.float64)
        stds_d = np.empty((n_bn,), dtype=np.float64)
        for bn_i in range(n_bn):
            m_b, s_b = rolling.item_prior(bn_i)
            meds_d[bn_i] = m_b
            stds_d[bn_i] = s_b
        day_item_prior[q_day] = (meds_d, stds_d)

    # 5. Evaluate all customers (Linux CoW fork parallelism when profitable)
    all_cids = list(queries_by_cid.keys())
    total_queries = sum(split_sizes.values())
    use_fork = (
        sys.platform == "linux"
        and int(max_workers) > 1
        and len(all_cids) >= 256
        and total_queries >= 4096
        and "fork" in mp.get_all_start_methods()
        and not (torch.cuda.is_available() and torch.cuda.is_initialized())
    )

    cust_out = {
        s_name: np.zeros((split_sizes[s_name], NUM_SPANS_5, NUM_CUST_SPAN_FEATURES), dtype=np.float32)
        for s_name in splits
    }
    row_bn_lists: Dict[str, List[np.ndarray]] = {
        s_name: [np.empty((0,), dtype=np.int16)] * split_sizes[s_name] for s_name in splits
    }
    row_param_lists: Dict[str, List[np.ndarray]] = {
        s_name: [np.empty((0, ITEM_REPL_PARAM_DIM), dtype=np.float16)] * split_sizes[s_name] for s_name in splits
    }

    if use_fork:
        n_workers = min(int(max_workers), os.cpu_count() or 1, max(1, len(all_cids) // 64))
        chunk_size = max(1, (len(all_cids) + n_workers * 4 - 1) // (n_workers * 4))
        chunks = [all_cids[i : i + chunk_size] for i in range(0, len(all_cids), chunk_size)]
        _FORK_SPAN_CTX.clear()
        _FORK_SPAN_CTX.update(
            {
                "queries_by_cid": queries_by_cid,
                "cust_days_by_cid": cust_days_by_cid,
                "item_state_by_cid": item_state_by_cid,
                "cutoff_day": cutoff_day,
                "day_cust_prior": day_cust_prior,
                "day_item_prior": day_item_prior,
                "fb_cust_med": fb_cust_med,
                "fb_cust_std": fb_cust_std,
                "prod_med_prior": prod_med_prior,
                "prod_std_prior": prod_std_prior,
                "allowed_mats": allowed_mats,
            }
        )
        try:
            ctx_mp = mp.get_context("fork")
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx_mp) as ex:
                for chunk_res in ex.map(_span_fork_worker, chunks):
                    for s_name, row_i, c_sp, bn_arr, p_arr in chunk_res:
                        cust_out[s_name][row_i] = c_sp
                        row_bn_lists[s_name][row_i] = bn_arr
                        row_param_lists[s_name][row_i] = p_arr
        finally:
            _FORK_SPAN_CTX.clear()
    else:
        res_all = _compute_span_replenishment_for_customers(
            all_cids,
            queries_by_cid=queries_by_cid,
            cust_days_by_cid=cust_days_by_cid,
            item_state_by_cid=item_state_by_cid,
            cutoff_day=cutoff_day,
            day_cust_prior=day_cust_prior,
            day_item_prior=day_item_prior,
            fb_cust_med=fb_cust_med,
            fb_cust_std=fb_cust_std,
            prod_med_prior=prod_med_prior,
            prod_std_prior=prod_std_prior,
            allowed_mats=allowed_mats,
        )
        for s_name, row_i, c_sp, bn_arr, p_arr in res_all:
            cust_out[s_name][row_i] = c_sp
            row_bn_lists[s_name][row_i] = bn_arr
            row_param_lists[s_name][row_i] = p_arr

    # 6. Pack per-split compact CSR tensors
    cust_tensors: Dict[str, torch.Tensor] = {}
    item_csr_map: Dict[str, Dict[str, torch.Tensor]] = {}
    for s_name in splits:
        cust_tensors[s_name] = torch.from_numpy(cust_out[s_name])
        lens = np.asarray([len(a) for a in row_bn_lists[s_name]], dtype=np.int64)
        row_ptr = np.zeros((len(lens) + 1,), dtype=np.int64)
        if len(lens) > 0:
            np.cumsum(lens, out=row_ptr[1:])
        total_nnz = int(row_ptr[-1])
        if total_nnz > 0:
            bn_cat_arr = np.concatenate(row_bn_lists[s_name], axis=0)
            param_cat_arr = np.concatenate(row_param_lists[s_name], axis=0)
        else:
            bn_cat_arr = np.empty((0,), dtype=np.int16)
            param_cat_arr = np.empty((0, ITEM_REPL_PARAM_DIM), dtype=np.float16)
        item_csr_map[s_name] = {
            "row_ptr": torch.from_numpy(row_ptr),
            "bn_idx": torch.from_numpy(bn_cat_arr),
            "params": torch.from_numpy(param_cat_arr),
            "num_base_names": torch.tensor(n_bn, dtype=torch.int64),
        }

    return cust_tensors, item_csr_map


def build_or_load_span_replenishment_cache(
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
) -> Tuple[Path, Dict[str, Any]]:
    """Build or reuse sealed `span_replenishment_v1` cache (`cust_span` + compact CSR `item_params`)."""
    prepared_root = Path(prepared_root)
    if dev_purchases is None:
        dev_purchases = load_v2_development_purchases()
    validate_development_events(dev_purchases, test_start)
    priors_cutoff_ts = pd.Timestamp(priors["train_cutoff"]).normalize()
    req_cutoff_ts = pd.Timestamp(train_cutoff).normalize()
    if priors_cutoff_ts != req_cutoff_ts:
        raise ValueError(
            f"priors['train_cutoff']={priors_cutoff_ts.date()} does not match train_cutoff={req_cutoff_ts.date()}."
        )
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
            "version": SPAN_REPLENISHMENT_CACHE_VERSION,
            "spans": [list(w) for w in SPAN_WINDOWS_5],
            "cust_span_feature_names": list(CUST_SPAN_FEATURE_NAMES),
            "item_span_feature_names": list(ITEM_SPAN_FEATURE_NAMES),
            "lapse_sigma_mult": LAPSE_SIGMA_MULT,
            "lapse_mu_floor": LAPSE_MU_FLOOR,
            "renewal_max_harmonics": RENEWAL_MAX_HARMONICS,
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
    cache_dir = prepared_root / "span_replenishment_v1" / identity
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"
    expected_files: List[str] = []
    for s_name in split_names:
        expected_files.append(f"{s_name}_cust_span.pt")
        expected_files.append(f"{s_name}_item_params_csr.pt")

    if not force and manifest_path.is_file() and all((cache_dir / f).is_file() for f in expected_files):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("identity") == identity and all(
            manifest.get("output_sha256", {}).get(f) == file_digest(cache_dir / f) for f in expected_files
        ):
            print(
                f"[v2-span] Reusing verified span_replenishment_v1 cache ({', '.join(split_names)}) -> {manifest_path}",
                flush=True,
            )
            return cache_dir, manifest

    t0 = time.perf_counter()
    catalogue = load_product_catalogue(raw_items_path)
    counts_str = ", ".join(f"{s}={len(splits[s]['customer_ids']):,}" for s in split_names)
    print(f"[v2-span] Building span_replenishment_v1 cache ({counts_str})...", flush=True)
    cust_tensors, item_csr_map = compute_span_replenishment_arrays(
        dev_purchases=dev_purchases,
        catalogue=catalogue,
        universe=shared_meta["universe"],
        priors=priors,
        splits=splits,
        test_start=test_start,
    )
    with TemporaryDirectory(dir=cache_dir) as scratch:
        for s_name in split_names:
            c_tmp = Path(scratch) / f"{s_name}_cust_span.pt"
            i_tmp = Path(scratch) / f"{s_name}_item_params_csr.pt"
            atomic_torch_save(cust_tensors[s_name], c_tmp)
            atomic_torch_save(item_csr_map[s_name], i_tmp)
            c_tmp.replace(cache_dir / f"{s_name}_cust_span.pt")
            i_tmp.replace(cache_dir / f"{s_name}_item_params_csr.pt")

    manifest = {
        "version": SPAN_REPLENISHMENT_CACHE_VERSION,
        "identity": identity,
        "split_names": split_names,
        "span_windows": [list(w) for w in SPAN_WINDOWS_5],
        "span_names": list(SPAN_NAMES_5),
        "cust_span_feature_names": list(CUST_SPAN_FEATURE_NAMES),
        "item_span_feature_names": list(ITEM_SPAN_FEATURE_NAMES),
        "output_sha256": {f: file_digest(cache_dir / f) for f in expected_files},
        "elapsed_seconds": float(time.perf_counter() - t0),
    }
    atomic_json(manifest, manifest_path, overwrite=True)
    print(
        f"[v2-span] Sealed span_replenishment_v1 cache in {manifest['elapsed_seconds']:.1f}s -> {manifest_path}",
        flush=True,
    )
    return cache_dir, manifest


def load_span_replenishment_cache(
    cache_dir: Path,
    split_names: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Load `{split: {"cust_span": Tensor(N,5,4), "item_csr": dict}}` into memory (~60 MB total)."""
    cache_dir = Path(cache_dir)
    out: Dict[str, Dict[str, Any]] = {}
    for s_name in split_names:
        cust_span = torch.load(cache_dir / f"{s_name}_cust_span.pt", map_location="cpu", weights_only=False)
        item_csr = torch.load(cache_dir / f"{s_name}_item_params_csr.pt", map_location="cpu", weights_only=False)
        # Pre-cache NumPy views for fast zero-copy CPU batch scattering
        out[s_name] = {
            "cust_span": cust_span,
            "row_ptr_np": item_csr["row_ptr"].numpy(),
            "bn_idx_np": item_csr["bn_idx"].numpy(),
            "params_np": item_csr["params"].numpy(),
        }
    return out


def scatter_item_repl_params_csr(
    split_span: Mapping[str, Any],
    row_indices: np.ndarray,
    n_bn: int,
    *,
    out_buf: Optional[np.ndarray] = None,
    dst_rows: Optional[np.ndarray] = None,
    dtype: Any = np.float32,
) -> np.ndarray:
    """Vectorized CPU scatter of CSR bought-item `(d, mu, sigma, ratio)` into dense `(B, C, 4)`."""
    rows = np.asarray(row_indices, dtype=np.int64)
    if out_buf is None:
        out_buf = np.zeros((len(rows), int(n_bn), ITEM_REPL_PARAM_DIM), dtype=dtype)
        dst = np.arange(len(rows), dtype=np.int64)
    else:
        assert dst_rows is not None
        dst = np.asarray(dst_rows, dtype=np.int64)

    if len(rows) == 0:
        return out_buf

    row_ptr = split_span["row_ptr_np"]
    bn_idx = split_span["bn_idx_np"]
    params = split_span["params_np"]

    starts = row_ptr[rows]
    ends = row_ptr[rows + 1]
    counts = ends - starts
    total_nnz = int(counts.sum())
    if total_nnz <= 0:
        return out_buf

    nz = counts > 0
    nz_dst = dst[nz]
    nz_starts = starts[nz]
    nz_counts = counts[nz]
    row_ids = np.repeat(nz_dst, nz_counts)
    cum = np.cumsum(nz_counts) - nz_counts
    within = np.arange(total_nnz, dtype=np.int64) - np.repeat(cum, nz_counts)
    gather_idx = np.repeat(nz_starts, nz_counts) + within
    col_ids = bn_idx[gather_idx].astype(np.int64, copy=False)
    out_buf[row_ids, col_ids, :] = params[gather_idx]
    return out_buf


def materialize_mixed_span_batch(
    *,
    global_indices: np.ndarray,
    n_pos: int,
    pos_span: Mapping[str, Any],
    neg_span: Mapping[str, Any],
    n_bn: int,
    dev: torch.device,
    pin_memory: bool = False,
    transfer_to_device: bool = True,
) -> Dict[str, torch.Tensor]:
    """Assemble `cust_span_feats (B, 5, 4)` and `item_repl_params (B, C, 4)` for a mixed pos+neg batch."""
    idx_np = np.asarray(global_indices, dtype=np.int64)
    n_b = len(idx_np)
    is_neg = idx_np >= int(n_pos)
    pos_dst = np.where(~is_neg)[0]
    neg_dst = np.where(is_neg)[0]
    p_rows = idx_np[pos_dst]
    n_rows = idx_np[neg_dst] - int(n_pos)

    cust_out = torch.zeros((n_b, NUM_SPANS_5, NUM_CUST_SPAN_FEATURES), dtype=torch.float32)
    if len(pos_dst) > 0:
        cust_out[torch.from_numpy(pos_dst)] = pos_span["cust_span"][torch.from_numpy(p_rows)]
    if len(neg_dst) > 0:
        cust_out[torch.from_numpy(neg_dst)] = neg_span["cust_span"][torch.from_numpy(n_rows)]

    # CSR source `params_np` is float16; transfer float16 on CUDA/TPU (2x less H2D bandwidth, upcast on device).
    use_fp16 = dev.type in ("cuda", "xla", "tpu")
    t_dtype = torch.float16 if use_fp16 else torch.float32
    np_dtype = np.float16 if use_fp16 else np.float32
    if pin_memory and dev.type == "cuda":
        item_t = torch.zeros((n_b, int(n_bn), ITEM_REPL_PARAM_DIM), dtype=t_dtype, pin_memory=True)
        item_np = item_t.numpy()
    else:
        item_np = np.zeros((n_b, int(n_bn), ITEM_REPL_PARAM_DIM), dtype=np_dtype)
        item_t = torch.from_numpy(item_np)

    if len(pos_dst) > 0:
        scatter_item_repl_params_csr(pos_span, p_rows, n_bn, out_buf=item_np, dst_rows=pos_dst, dtype=np_dtype)
    if len(neg_dst) > 0:
        scatter_item_repl_params_csr(neg_span, n_rows, n_bn, out_buf=item_np, dst_rows=neg_dst, dtype=np_dtype)

    if transfer_to_device:
        nb = dev.type == "cuda"
        return {
            "cust_span_feats": cust_out.to(dev, non_blocking=nb),
            "item_repl_params": item_t.to(dev, non_blocking=nb),
        }
    if pin_memory and dev.type == "cuda":
        cust_out = cust_out.pin_memory()
    return {"cust_span_feats": cust_out, "item_repl_params": item_t}


def materialize_single_split_span_slice(
    split_span: Mapping[str, Any],
    start: int,
    end: int,
    n_bn: int,
    dev: torch.device,
) -> Dict[str, torch.Tensor]:
    """Slice contiguous rows `[start:end]` from one split's span cache for validation / calendar scoring."""
    s_i, e_i = int(start), int(end)
    n_rows = max(0, e_i - s_i)
    nb = dev.type == "cuda"
    use_fp16 = dev.type in ("cuda", "xla", "tpu")
    np_dtype = np.float16 if use_fp16 else np.float32
    cust_t = split_span["cust_span"][s_i:e_i].to(dev, non_blocking=nb)
    item_np = np.zeros((n_rows, int(n_bn), ITEM_REPL_PARAM_DIM), dtype=np_dtype)
    if n_rows > 0:
        row_ptr = split_span["row_ptr_np"]
        s0 = int(row_ptr[s_i])
        e1 = int(row_ptr[e_i])
        if e1 > s0:
            counts = np.diff(row_ptr[s_i : e_i + 1])
            row_ids = np.repeat(np.arange(n_rows, dtype=np.int64), counts)
            col_ids = split_span["bn_idx_np"][s0:e1].astype(np.int64, copy=False)
            item_np[row_ids, col_ids, :] = split_span["params_np"][s0:e1]
    item_t = torch.from_numpy(item_np).to(dev, non_blocking=nb)
    return {"cust_span_feats": cust_t, "item_repl_params": item_t}


def compute_live_span_replenishment_from_history(
    *,
    query_day: int,
    cust_order_days: Sequence[int],
    item_history: Mapping[int, Tuple[Sequence[int], Sequence[float]]],
    n_bn: int,
    allowed_bn: Optional[np.ndarray] = None,
    cust_prior: Tuple[float, float] = (30.0, 15.0),
    prod_med_prior: Optional[np.ndarray] = None,
    prod_std_prior: Optional[np.ndarray] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact live `(cust_span_feats (1, 5, 4), item_repl_params (1, C, 4))` for one customer on `query_day`."""
    # Deduplicate same-day basket lines to match offline `drop_duplicates()` exactly
    past_c = sorted({int(d) for d in cust_order_days if int(d) < int(query_day)})
    cust_span = np.zeros((1, NUM_SPANS_5, NUM_CUST_SPAN_FEATURES), dtype=np.float32)
    item_params = np.zeros((1, int(n_bn), ITEM_REPL_PARAM_DIM), dtype=np.float32)
    if not past_c:
        return torch.from_numpy(cust_span), torch.from_numpy(item_params)

    c_age = float(int(query_day) - int(past_c[-1]))
    if len(past_c) >= 2:
        c_gaps = np.diff(np.asarray(past_c, dtype=np.float64))
        c_med = max(1.0, float(np.median(c_gaps)))
        c_sigma = robust_gap_std(c_gaps, fallback_std=float(cust_prior[1]))
    else:
        c_med, c_sigma = float(cust_prior[0]), float(cust_prior[1])
    c_exp_norm, c_due_z, _, c_lapse = compute_span_raw_expected_and_due_z_scalar(c_age, c_med, c_sigma, ratio=1.0)
    cust_span[0, :, 0] = c_exp_norm.astype(np.float32)
    cust_span[0, :, 1] = c_due_z.astype(np.float32)
    cust_span[0, :, 3] = float(c_lapse)

    sum_item_raw = np.zeros((NUM_SPANS_5,), dtype=np.float64)
    for bn_i, (idays_raw, ivols_raw) in item_history.items():
        if bn_i < 0 or bn_i >= int(n_bn):
            continue
        # Sum same-day multi-pack volumes for the same formulation to match offline `groupby(...).sum()`
        day_vols: Dict[int, float] = {}
        for d_raw, v_raw in zip(idays_raw, ivols_raw):
            d_int = int(d_raw)
            if d_int < int(query_day):
                day_vols[d_int] = day_vols.get(d_int, 0.0) + max(0.0, float(v_raw))
        if not day_vols:
            continue
        idays = sorted(day_vols.keys())
        ivols = [day_vols[d_int] for d_int in idays]
        i_age = float(int(query_day) - idays[-1])
        fb_m = float(prod_med_prior[bn_i]) if prod_med_prior is not None else float(cust_prior[0])
        fb_s = float(prod_std_prior[bn_i]) if prod_std_prior is not None else float(cust_prior[1])
        fb_s = float(np.clip(fb_s, MIN_ROBUST_GAP_STD_DAYS, MAX_ROBUST_GAP_STD_DAYS))
        i_ratio = 1.0
        if len(idays) >= 2:
            igaps = np.diff(np.asarray(idays, dtype=np.float64))
            i_med = max(1.0, float(np.median(igaps)))
            i_sigma = robust_gap_std(igaps, fallback_std=fb_s)
            prior_avg = float(sum(ivols[:-1])) / float(len(ivols) - 1)
            if prior_avg > 1e-6 and ivols[-1] > 1e-6:
                i_ratio = min(4.0, max(0.25, ivols[-1] / prior_avg))
        else:
            i_med, i_sigma = fb_m, fb_s
        item_params[0, bn_i, 0] = i_age
        item_params[0, bn_i, 1] = i_med
        item_params[0, bn_i, 2] = i_sigma
        item_params[0, bn_i, 3] = i_ratio
        if allowed_bn is None or bool(allowed_bn[bn_i]):
            _, _, i_raw_e, _ = compute_span_raw_expected_and_due_z_scalar(i_age, i_med, i_sigma, ratio=i_ratio)
            sum_item_raw += i_raw_e

    cust_span[0, :, 2] = np.minimum(1.0, np.log1p(sum_item_raw) / _LOG1P_50).astype(np.float32)
    return torch.from_numpy(cust_span), torch.from_numpy(item_params)
