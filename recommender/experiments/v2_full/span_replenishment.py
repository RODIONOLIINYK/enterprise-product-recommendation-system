"""Smooth continuous 5-span replenishment features (`span_replenishment_v1`, CACHE_VERSION=5) for `v2_full`.

Transforms all today-only (`Δ = 0`) customer and item replenishment features into a unified,
C^∞-smooth analytic renewal representation across all 5 prediction time spans:
  - Span 0: `1d`     `[t + 0,  t + 0]`  (L = 1,  mid = 0.0)
  - Span 1: `1_7d`   `[t + 1,  t + 7]`  (L = 7,  mid = 4.0)
  - Span 2: `8_16d`  `[t + 8,  t + 16]` (L = 9,  mid = 12.0)
  - Span 3: `17_30d` `[t + 17, t + 30]` (L = 14, mid = 23.5)
  - Span 4: `31_60d` `[t + 31, t + 60]` (L = 30, mid = 45.5)

Causality, EWMA adaptation & mathematical specification (`fw_med_lapse`, v5):
  - Every historical quantity (`last_day`, `mu`, `sigma_log`, `ratio`) uses purchases strictly `< t`.
  - Per-order EWMA log-gap center (`EWMA_GAP_GAMMA = 0.92`):
        `lmean = ewma_0.92(log(gaps))`, `mu = max(1, exp(lmean))`
    Adapts smoothly when a customer slows down or speeds up (e.g. `7d -> 14d`) without freezing on
    multi-year lifetime medians and without calendar-window cliff effects.
  - Per-order EWMA volume baseline (`EWMA_VOL_GAMMA = 0.90`):
        `ratio = clamp(last_vol / ewma_0.90(prior_vols), 0.25, 4.0)`, `t_1 = max(1, mu * ratio)`.
  - Dynamic train-only Empirical-Bayes shrunk log-spread (`EB_LOG_SIGMA_PRIOR_K = 3.0`):
        `sigma_log = clamp(sqrt(((n-1)*var(log(gaps)) + k_eb*s_prior^2) / ((n-1) + k_eb)), 0.20, 2.0)`
    where `s_prior` is tracked strictly causally `< q_day` during train and fixed at the train-cutoff
    empirical median for validation/inference (never hardcoded, refreshed automatically on every retrain).
  - Log-space heavy-tail lapse/survival evaluated at today's observed silence `d = t - last_day`:
        `z_lapse = max(0, (log(max(d, 0.5)) - log(t_1)) / (1.5 * sigma_log))`
        `S(d) = 1 / (1 + z_lapse^2)`
  - Expected purchases in span `h = [lo_h, hi_h]` integrates exact Fenton-Wilkinson Log-Normal renewal
    cycles (`k = 1`: exact `LogNormal(log(t_1), sigma_log)`; `k = 2..24`: mean-preserving
    `E[T_k] = mean_1 + (k - 1) * mean_step`, `Var(T_k) = (mean_1^2 + (k - 1) * mean_step^2) * cv2_1`,
    zero negative-time leak) plus the exact elementary-renewal tail `(1 / mean_step)` beyond `k = 24`,
    multiplied by `S(d)`.
  - Today's due-date position `today_due_z = tanh((log(max(d, 0.5)) - log(t_1)) / (2 * sigma_log))`.

Storage efficiency:
  - Customer 5-span features are tiny dense `(N, 5, 4)` float32 (~18 MB across all 275k train rows).
  - Item parameters `(d, mu, sigma_log, ratio)` are stored as an ultra-compact CSR sparse cache strictly for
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
    VOLUME_UNITS_VERSION,
    _ExpandingPriors,
    _build_pid_to_bn_and_pack_vol,
    _category_by_bn,
    robust_gap_std,
    validate_development_events,
)

SPAN_REPLENISHMENT_CACHE_VERSION: int = 5
EWMA_GAP_GAMMA: float = 0.92
EWMA_VOL_GAMMA: float = 0.90
EB_LOG_SIGMA_PRIOR_K: float = 3.0
DEFAULT_CUST_LOG_STD_PRIOR: float = 0.96
DEFAULT_ITEM_LOG_STD_PRIOR: float = 0.85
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

ITEM_REPL_PARAM_DIM: int = 4  # (d, mu, sigma_log, ratio)
RENEWAL_MAX_HARMONICS: int = 24
LAPSE_SIGMA_MULT: float = 1.5
_LOG1P_10: float = math.log1p(10.0)
_LOG1P_50: float = math.log1p(50.0)
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)

_SPAN_LO_NP = np.asarray([float(lo) for lo, _ in SPAN_WINDOWS_5], dtype=np.float64)
_SPAN_HI_NP = np.asarray([float(hi) for _, hi in SPAN_WINDOWS_5], dtype=np.float64)
# Contiguous half-integer boundaries for SPAN_WINDOWS_5: [-0.5, 0.5, 7.5, 16.5, 30.5, 60.5]
_SPAN_EDGES_6_NP = np.asarray([-0.5, 0.5, 7.5, 16.5, 30.5, 60.5], dtype=np.float32)

_SPAN_CONST_CACHE: Dict[Tuple[str, Optional[int]], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_FORK_SPAN_CTX: Dict[str, Any] = {}


_MIN_LOG_SIGMA: float = 0.20
# Keep `_MAX_LOG_SIGMA^2 <= _MAX_CV2_LOG_VAR` (1.55^2 = 2.4025 < 2.5) so Fenton-Wilkinson E[T_2] > E[T_1] strictly!
_MAX_LOG_SIGMA: float = 1.55
_MAX_CV2_LOG_VAR: float = 2.5
_EXPANDING_LOG_STD_MIN_ENTITIES: int = 5


class _ExpandingLogStdPrior:
    """Strictly causal O(1)-update expanding median tracker for per-entity sample `std(log(gaps), ddof=1)`."""

    _NUM_BINS: int = 250
    _MAX_VAL: float = 2.5

    def __init__(self, fallback: float, min_entities: int = 5) -> None:
        self.fallback = float(min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, fallback)))
        self.min_entities = max(1, int(min_entities))
        self._state: Dict[Any, Tuple[int, float, float, int]] = {}
        self._hist = np.zeros((self._NUM_BINS,), dtype=np.int64)
        self._total: int = 0

    def add_gap(self, key: Any, gap_days: float) -> None:
        lh = math.log(max(1.0, float(gap_days)))
        prev = self._state.get(key)
        if prev is None:
            self._state[key] = (1, lh, 0.0, -1)
            return
        n, mean_v, m2_v, old_bin = prev
        n += 1
        delta = lh - mean_v
        mean_v += delta / float(n)
        m2_v += delta * (lh - mean_v)
        s_val = math.sqrt(max(0.0, m2_v / float(n - 1)))
        new_bin = min(self._NUM_BINS - 1, max(0, int(s_val * (self._NUM_BINS / self._MAX_VAL))))
        if old_bin >= 0:
            self._hist[old_bin] -= 1
        else:
            self._total += 1
        self._hist[new_bin] += 1
        self._state[key] = (n, mean_v, m2_v, new_bin)

    def median_prior(self) -> float:
        if self._total < self.min_entities:
            return self.fallback
        target = self._total // 2
        acc = 0
        step = self._MAX_VAL / float(self._NUM_BINS)
        for b in range(self._NUM_BINS):
            acc += int(self._hist[b])
            if acc > target:
                return float(min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, (float(b) + 0.5) * step)))
        return _MAX_LOG_SIGMA

    def exact_median(self) -> float:
        vals = [
            math.sqrt(max(0.0, m2_v / float(n - 1)))
            for n, _, m2_v, _ in self._state.values()
            if n >= 2
        ]
        if len(vals) < self.min_entities:
            return self.fallback
        return float(min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, float(np.median(vals)))))


def _ewma_log_mean_and_eb_sigma(
    gaps: np.ndarray,
    s_prior: float,
    *,
    gamma: float = EWMA_GAP_GAMMA,
    k_eb: float = EB_LOG_SIGMA_PRIOR_K,
) -> Tuple[float, float]:
    """Return `(mu = max(1, exp(ewma_log_mean)), sigma_log_eb)` for `gaps` (length >= 1)."""
    lh = np.log(np.maximum(np.asarray(gaps, dtype=np.float64), 1.0))
    n = len(lh)
    if n <= 0:
        return 1.0, float(min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, s_prior)))
    if n == 1:
        return max(1.0, float(math.exp(float(lh[0])))), float(min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, s_prior)))
    # Per-order EWMA log-mean (newest gap gets weight 1.0, older gaps decay by `gamma`)
    w = np.power(float(gamma), np.arange(n - 1, -1, -1, dtype=np.float64))
    lmean = float(np.dot(w, lh) / float(w.sum()))
    var_emp = float(np.var(lh, ddof=1))
    s_eb = math.sqrt((float(n - 1) * var_emp + float(k_eb) * float(s_prior) * float(s_prior)) / (float(n - 1) + float(k_eb)))
    return max(1.0, float(math.exp(lmean))), float(min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, s_eb)))


def _ewma_prior_avg_vol(prior_vols: Sequence[float], *, gamma: float = EWMA_VOL_GAMMA) -> float:
    """Return per-order EWMA average over `prior_vols` (strictly before the latest purchase)."""
    n = len(prior_vols)
    if n <= 0:
        return 0.0
    v_arr = np.asarray(prior_vols, dtype=np.float64)
    w = np.power(float(gamma), np.arange(n - 1, -1, -1, dtype=np.float64))
    return float(np.dot(w, v_arr) / float(w.sum()))


def _get_span_device_consts(dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached `(edges_6, k_idx_24, is_k0_24)` on `dev` (zero per-step H2D copies)."""
    key = (dev.type, dev.index)
    cached = _SPAN_CONST_CACHE.get(key)
    if cached is not None:
        return cached
    edges_6 = torch.tensor(_SPAN_EDGES_6_NP, dtype=torch.float32, device=dev)
    k_idx = torch.arange(RENEWAL_MAX_HARMONICS, dtype=torch.float32, device=dev)
    is_k0 = k_idx == 0.0
    res = (edges_6, k_idx, is_k0)
    _SPAN_CONST_CACHE[key] = res
    return res


def _ndtr_scalar(x: float) -> float:
    return 0.5 * math.erfc(-x * _INV_SQRT2)


def compute_lapse_survival_scalar(d: float, mu: float, sigma_log: float) -> float:
    """Log-space heavy-tail survival weight `S(d) = 1 / (1 + z_lapse^2)` in `(0, 1]` evaluated at today `d`."""
    eff_d = max(0.5, float(d))
    eff_mu = max(1.0, float(mu))
    eff_s = min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, float(sigma_log)))
    overdue_log = max(0.0, math.log(eff_d) - math.log(eff_mu))
    if overdue_log <= 0.0:
        return 1.0
    z_l = overdue_log / (LAPSE_SIGMA_MULT * eff_s)
    return 1.0 / (1.0 + z_l * z_l)


def compute_span_raw_expected_and_due_z_scalar(
    d: float,
    mu: float,
    sigma_log: float,
    *,
    ratio: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute exact 5-span `(expected_norm[5], due_z[5], expected_raw[5], lapse_s)` for one `(d, mu, sigma_log, ratio)`.

    Uses exact Fenton-Wilkinson Log-Normal renewal integration (`k = 1`: exact `LogNormal(log(t1), sigma_log)`;
    `k = 2..24`: mean-preserving `E[T_k] = mean_1 + (k - 1) * mean_step`, `Var(T_k) = (mean_1^2 + (k - 1)*mean_step^2)*cv2_1`,
    zero negative-time probability leak) plus the exact elementary-renewal steady-state tail `(1 / mean_step)`
    beyond `k = 24`, multiplied by log-space heavy-tail survival `S(d)`.
    """
    eff_d = max(0.0, float(d))
    eff_mu = max(1.0, float(mu))
    s_log = min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, float(sigma_log)))
    eff_ratio = float(min(4.0, max(0.25, ratio)))
    t1 = max(1.0, eff_mu * eff_ratio)
    loc_1 = math.log(t1)
    lapse_s = compute_lapse_survival_scalar(eff_d, t1, s_log)

    raw_e = np.empty((NUM_SPANS_5,), dtype=np.float64)
    norm_e = np.empty((NUM_SPANS_5,), dtype=np.float64)
    due_z = np.empty((NUM_SPANS_5,), dtype=np.float64)

    var_cap = min(s_log * s_log, _MAX_CV2_LOG_VAR)
    cv2_1 = math.expm1(var_cap)
    mean_mult = math.exp(0.5 * var_cap)
    mean_1 = t1 * mean_mult
    mean_step = eff_mu * mean_mult
    mean_1_sq = mean_1 * mean_1
    mean_step_sq = mean_step * mean_step

    tail_cut = mean_1 + (RENEWAL_MAX_HARMONICS - 0.5) * mean_step
    inv_mean_step = 1.0 / mean_step
    today_due_z = math.tanh((math.log(max(eff_d, 0.5)) - loc_1) / (2.0 * s_log))

    # Precompute k = 1..24 Fenton-Wilkinson (loc_k, inv_s_k)
    locs = [loc_1]
    inv_ss = [1.0 / s_log]
    for k_i in range(1, RENEWAL_MAX_HARMONICS):
        ek = mean_1 + float(k_i) * mean_step
        vk = (mean_1_sq + float(k_i) * mean_step_sq) * cv2_1
        cv2_k = vk / (ek * ek)
        s_k = min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, math.sqrt(math.log1p(cv2_k))))
        loc_k = math.log(ek) - 0.5 * min(s_k * s_k, _MAX_CV2_LOG_VAR)
        locs.append(loc_k)
        inv_ss.append(1.0 / s_k)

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
                loc_k = locs[k_i]
                inv_sk = inv_ss[k_i]
                zb = (log_b - loc_k) * inv_sk
                if zb < -8.0:
                    break
                cdf_b = _ndtr_scalar(zb)
                if log_a is None:
                    cdf_a = 0.0
                else:
                    za = (log_a - loc_k) * inv_sk
                    if za > 8.0:
                        continue
                    cdf_a = _ndtr_scalar(za)
                e_sum += max(0.0, cdf_b - cdf_a)

        if b > tail_cut:
            e_sum += max(0.0, b - max(a, tail_cut)) * inv_mean_step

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
    """Vectorized exact GPU/CPU Fenton-Wilkinson Log-Normal transform `(B, C, 4) -> (B, C, 5, 3)` (`< 1e-5` parity).

    Input `item_repl_params[..., 0:4]` = `(d, mu, sigma_log, ratio)` where inactive/unseen items have `mu <= 0`.
    Output channels per span `h in 0..4`:
      0. `item_span_qty_expected` in `[0, 1]` = `min(1, log1p(S * E_h) / log1p(10))`
      1. `item_today_qty_due_z`   in `(-1, 1)` = `tanh((log(max(d, 0.5)) - log(t1)) / (2 * sigma_log))`
      2. `item_lapse_survival`    in `(0, 1]`  = `1 / (1 + (max(0, log(max(d, 0.5)) - log(t1)) / (1.5*sigma_log))^2)`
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
        s_log = p[..., 2].clamp(_MIN_LOG_SIGMA, _MAX_LOG_SIGMA)
        ratio = p[..., 3].clamp(0.25, 4.0)
        t1 = (mu * ratio).clamp_min(1.0)
        loc_1 = torch.log(t1)
        log_d_safe = torch.log(d.clamp_min(0.5))

        # Log-space heavy-tail lapse / survival evaluated at today's observed silence `d`
        overdue_log = (log_d_safe - loc_1).clamp_min(0.0)
        z_l = overdue_log / (LAPSE_SIGMA_MULT * s_log)
        lapse_s = 1.0 / (1.0 + z_l * z_l)  # (B, C)

        # Cached device constants (zero per-step H2D copies); 6 contiguous edges via strictly positive Log-Normal `erfc`
        edges_6, k_idx, is_k0 = _get_span_device_consts(dev)
        edge_pos = d.unsqueeze(-1) + edges_6  # (B, C, 6)
        pos_mask = edge_pos > 0.0
        log_edges = torch.log(edge_pos.clamp_min(1e-6))  # (B, C, 6)

        var_cap = (s_log * s_log).clamp_max(_MAX_CV2_LOG_VAR)
        cv2_1 = torch.expm1(var_cap)
        mean_mult = torch.exp(0.5 * var_cap)
        mean_1 = t1 * mean_mult
        mean_step = mu * mean_mult

        # Exact algebraic cancellation of `mean_mult^2` in CV^2(T_k): r_eff = t1 / mu
        r_eff = (t1 / mu).unsqueeze(-1)  # (B, C, 1)
        ek = mean_1.unsqueeze(-1) + mean_step.unsqueeze(-1) * k_idx  # (B, C, K)
        cv2_k = ((r_eff * r_eff + k_idx) / (r_eff + k_idx).square().clamp_min(1e-8)) * cv2_1.unsqueeze(-1)
        s_log_fw = torch.sqrt(torch.log1p(cv2_k)).clamp(_MIN_LOG_SIGMA, _MAX_LOG_SIGMA)
        loc_fw = torch.log(ek.clamp_min(1e-6)) - 0.5 * s_log_fw.square().clamp_max(_MAX_CV2_LOG_VAR)

        # Preserve exact LogNormal(loc_1, s_log) at k = 0 (first cycle); `is_k0` broadcasts directly with (..., K)
        s_log_k = torch.where(is_k0, s_log.unsqueeze(-1), s_log_fw)
        loc_k = torch.where(is_k0, loc_1.unsqueeze(-1), loc_fw)
        neg_inv_sqrt2_s = -_INV_SQRT2 / s_log_k  # (B, C, K)

        # (B, C, 6, K): 0.5 * erfc(-(log(edge) - loc_k) / (sqrt(2) * s_log_k)), factor 0.5 outside sum & scalar 0.0
        z_edges = (log_edges.unsqueeze(-1) - loc_k.unsqueeze(-2)) * neg_inv_sqrt2_s.unsqueeze(-2)
        erfc_vals = torch.where(pos_mask.unsqueeze(-1), torch.erfc(z_edges), 0.0)
        e_sum = 0.5 * (erfc_vals[..., 1:, :] - erfc_vals[..., :-1, :]).clamp_min(0.0).sum(dim=-1)  # (B, C, 5)

        a = edge_pos[..., :-1]
        b = edge_pos[..., 1:]
        tail_cut = (mean_1 + (RENEWAL_MAX_HARMONICS - 0.5) * mean_step).unsqueeze(-1)
        tail = (b - torch.maximum(a, tail_cut)).clamp_min(0.0) / mean_step.unsqueeze(-1)
        e_eff = ((e_sum + tail) * lapse_s.unsqueeze(-1)).clamp_min(0.0)
        expected_norm = (torch.log1p(e_eff) / _LOG1P_10).clamp(0.0, 1.0)

        today_due_z = torch.tanh((log_d_safe - loc_1) / (2.0 * s_log)).unsqueeze(-1).expand_as(expected_norm)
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
    day_cust_lstd_prior: Mapping[int, float],
    day_item_lstd_prior: Mapping[int, float],
    fb_cust_med: float,
    fb_cust_lstd: float,
    prod_med_prior: np.ndarray,
    fb_item_lstd: float,
    allowed_mats: Mapping[str, Optional[np.ndarray]],
) -> List[Tuple[str, int, np.ndarray, np.ndarray, np.ndarray]]:
    """Compute exact `< query_day` customer `(5, 4)` features and sparse bought-item `(k, 4)` params (O(n) prefix EWMA)."""
    results: List[Tuple[str, int, np.ndarray, np.ndarray, np.ndarray]] = []
    k_eb = float(EB_LOG_SIGMA_PRIOR_K)
    g_gap = float(EWMA_GAP_GAMMA)
    g_vol = float(EWMA_VOL_GAMMA)

    for cid in cids_subset:
        q_list = queries_by_cid.get(cid)
        if not q_list:
            continue
        c_days = cust_days_by_cid.get(cid, [])
        i_dict = item_state_by_cid.get(cid, {})

        # Precompute exact O(n) customer prefix EWMA log-mean & Welford log-variance
        n_c = len(c_days)
        c_ewma_mus = np.zeros((n_c,), dtype=np.float64)
        c_log_vars = np.zeros((n_c,), dtype=np.float64)
        if n_c >= 2:
            num = 0.0
            den = 0.0
            w_mean = 0.0
            w_m2 = 0.0
            for k in range(1, n_c):
                lh = math.log(max(1.0, float(c_days[k] - c_days[k - 1])))
                num = g_gap * num + lh
                den = g_gap * den + 1.0
                c_ewma_mus[k] = max(1.0, math.exp(num / den))
                delta = lh - w_mean
                w_mean += delta / float(k)
                w_m2 += delta * (lh - w_mean)
                if k >= 2:
                    c_log_vars[k] = max(0.0, w_m2 / float(k - 1))

        # Precompute exact O(n) per-item prefix states for O(log n) lookup per query
        i_pre: Dict[int, Tuple[List[int], List[float], np.ndarray, np.ndarray, np.ndarray]] = {}
        for bn_i, (idays, ivols) in i_dict.items():
            n_d = len(idays)
            ewma_mus = np.zeros((n_d,), dtype=np.float64)
            log_vars = np.zeros((n_d,), dtype=np.float64)
            prior_ewma_vols = np.zeros((n_d,), dtype=np.float64)
            if n_d >= 2:
                num = 0.0
                den = 0.0
                w_mean = 0.0
                w_m2 = 0.0
                v_num = 0.0
                v_den = 0.0
                for k in range(1, n_d):
                    lh = math.log(max(1.0, float(idays[k] - idays[k - 1])))
                    num = g_gap * num + lh
                    den = g_gap * den + 1.0
                    ewma_mus[k] = max(1.0, math.exp(num / den))
                    delta = lh - w_mean
                    w_mean += delta / float(k)
                    w_m2 += delta * (lh - w_mean)
                    if k >= 2:
                        log_vars[k] = max(0.0, w_m2 / float(k - 1))
                    v_num = g_vol * v_num + float(ivols[k - 1])
                    v_den = g_vol * v_den + 1.0
                    prior_ewma_vols[k] = v_num / v_den
            i_pre[bn_i] = (idays, ivols, ewma_mus, log_vars, prior_ewma_vols)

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
                c_med_fb = float(day_cust_prior.get(q_day, (fb_cust_med, 0.0))[0])
                im_med_arr = day_item_prior.get(q_day, (prod_med_prior, None))[0]
                s_prior_c = float(day_cust_lstd_prior.get(q_day, fb_cust_lstd))
                s_prior_i = float(day_item_lstd_prior.get(q_day, fb_item_lstd))
            else:
                c_med_fb = float(fb_cust_med)
                im_med_arr = prod_med_prior
                s_prior_c = float(fb_cust_lstd)
                s_prior_i = float(fb_item_lstd)

            # 1. Customer-level smooth 5-span timing (EWMA log_mean + dynamic EB sigma_log)
            c_age = float(q_day - c_days[c_idx - 1])
            if c_idx >= 2:
                k_c = c_idx - 1
                c_med = float(c_ewma_mus[k_c])
                if k_c >= 2:
                    c_s_eb = math.sqrt((float(k_c - 1) * float(c_log_vars[k_c]) + k_eb * s_prior_c * s_prior_c) / (float(k_c - 1) + k_eb))
                    c_sigma_log = min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, c_s_eb))
                else:
                    c_sigma_log = s_prior_c
            else:
                c_med, c_sigma_log = max(1.0, c_med_fb), s_prior_c
            c_exp_norm, c_due_z, _, c_lapse = compute_span_raw_expected_and_due_z_scalar(
                c_age, c_med, c_sigma_log, ratio=1.0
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

            for bn_i, (idays, ivols, ewma_mus, log_vars, prior_ewma_vols) in i_pre.items():
                i_idx = bisect_left(idays, q_day)
                if i_idx <= 0:
                    continue
                i_age = float(q_day - idays[i_idx - 1])
                fb_med = max(1.0, float(im_med_arr[bn_i]))
                i_ratio = 1.0
                if i_idx == 1:
                    i_med, i_sigma_log = fb_med, s_prior_i
                else:
                    k_pos = i_idx - 1
                    i_med = float(ewma_mus[k_pos])
                    if k_pos >= 2:
                        i_s_eb = math.sqrt(
                            (float(k_pos - 1) * float(log_vars[k_pos]) + k_eb * s_prior_i * s_prior_i)
                            / (float(k_pos - 1) + k_eb)
                        )
                        i_sigma_log = min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, i_s_eb))
                    else:
                        i_sigma_log = s_prior_i
                    last_v = float(ivols[k_pos])
                    prior_avg = float(prior_ewma_vols[k_pos])
                    if prior_avg > 1e-6 and last_v > 1e-6:
                        i_ratio = min(4.0, max(0.25, last_v / prior_avg))

                bn_list.append(int(bn_i))
                param_list.append((i_age, i_med, i_sigma_log, i_ratio))

                if allowed_row is None or bool(allowed_row[bn_i]):
                    _, _, i_raw_e, _ = compute_span_raw_expected_and_due_z_scalar(
                        i_age, i_med, i_sigma_log, ratio=i_ratio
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
        day_cust_lstd_prior=ctx["day_cust_lstd_prior"],
        day_item_lstd_prior=ctx["day_item_lstd_prior"],
        fb_cust_med=ctx["fb_cust_med"],
        fb_cust_lstd=ctx["fb_cust_lstd"],
        prod_med_prior=ctx["prod_med_prior"],
        fb_item_lstd=ctx["fb_item_lstd"],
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
    return_log_std_priors: bool = False,
) -> Any:
    """Compute strictly causal `< query_day` 5-span customer `(N, 5, 4)` and CSR item `(d, mu, sigma_log, ratio)` caches."""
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

    # 4. Compute exact expanding `< q_day` priors (including strictly causal EB log-std priors) for train + train-cutoff
    day_cust_prior: Dict[int, Tuple[float, float]] = {}
    day_item_prior: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    day_cust_lstd_prior: Dict[int, float] = {}
    day_item_lstd_prior: Dict[int, float] = {}
    lstd_cust_tracker = _ExpandingLogStdPrior(DEFAULT_CUST_LOG_STD_PRIOR, min_entities=_EXPANDING_LOG_STD_MIN_ENTITIES)
    lstd_item_tracker = _ExpandingLogStdPrior(DEFAULT_ITEM_LOG_STD_PRIOR, min_entities=_EXPANDING_LOG_STD_MIN_ENTITIES)
    last_cust_day: Dict[str, int] = {}
    last_item_day: Dict[Tuple[str, int], int] = {}
    all_event_days = sorted(set(cust_day_events.keys()) | set(item_day_events.keys()))
    ev_ptr = 0

    def _consume_event_day(ed: int) -> None:
        for cid in cust_day_events.get(ed, ()):
            prev = last_cust_day.get(cid)
            if prev is not None and ed > prev:
                gap = ed - prev
                rolling.add_customer(gap)
                lstd_cust_tracker.add_gap(cid, gap)
            last_cust_day[cid] = ed
        for cid, bn_i in item_day_events.get(ed, ()):
            prev = last_item_day.get((cid, bn_i))
            if prev is not None and ed > prev:
                gap = ed - prev
                rolling.add_item(bn_i, gap)
                lstd_item_tracker.add_gap((cid, bn_i), gap)
            last_item_day[(cid, bn_i)] = ed

    for q_day in sorted(train_query_days):
        while ev_ptr < len(all_event_days) and all_event_days[ev_ptr] < q_day:
            _consume_event_day(all_event_days[ev_ptr])
            ev_ptr += 1
        day_cust_prior[q_day] = rolling.customer_prior()
        day_cust_lstd_prior[q_day] = lstd_cust_tracker.median_prior()
        day_item_lstd_prior[q_day] = lstd_item_tracker.median_prior()
        meds_d = np.empty((n_bn,), dtype=np.float64)
        stds_d = np.empty((n_bn,), dtype=np.float64)
        for bn_i in range(n_bn):
            m_b, s_b = rolling.item_prior(bn_i)
            meds_d[bn_i] = m_b
            stds_d[bn_i] = s_b
        day_item_prior[q_day] = (meds_d, stds_d)

    # Drain all remaining `< cutoff_day` training events for exact train-cutoff EB log-std priors (used for val/inference)
    while ev_ptr < len(all_event_days):
        _consume_event_day(all_event_days[ev_ptr])
        ev_ptr += 1
    fb_cust_lstd = lstd_cust_tracker.exact_median()
    fb_item_lstd = lstd_item_tracker.exact_median()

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
        and ("torch_xla" not in sys.modules)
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
                "day_cust_lstd_prior": day_cust_lstd_prior,
                "day_item_lstd_prior": day_item_lstd_prior,
                "fb_cust_med": fb_cust_med,
                "fb_cust_lstd": fb_cust_lstd,
                "prod_med_prior": prod_med_prior,
                "fb_item_lstd": fb_item_lstd,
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
            day_cust_lstd_prior=day_cust_lstd_prior,
            day_item_lstd_prior=day_item_lstd_prior,
            fb_cust_med=fb_cust_med,
            fb_cust_lstd=fb_cust_lstd,
            prod_med_prior=prod_med_prior,
            fb_item_lstd=fb_item_lstd,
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

    if return_log_std_priors:
        return cust_tensors, item_csr_map, {"cust_log_std_prior": fb_cust_lstd, "item_log_std_prior": fb_item_lstd}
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
            "volume_units": VOLUME_UNITS_VERSION,
            "formula": "ewma_fw_lognormal_loglapse_v5",
            "ewma_gap_gamma": EWMA_GAP_GAMMA,
            "ewma_vol_gamma": EWMA_VOL_GAMMA,
            "eb_log_sigma_prior_k": EB_LOG_SIGMA_PRIOR_K,
            "default_cust_log_std_prior": DEFAULT_CUST_LOG_STD_PRIOR,
            "default_item_log_std_prior": DEFAULT_ITEM_LOG_STD_PRIOR,
            "expanding_log_std_min_entities": _EXPANDING_LOG_STD_MIN_ENTITIES,
            "min_log_sigma": _MIN_LOG_SIGMA,
            "max_log_sigma": _MAX_LOG_SIGMA,
            "max_cv2_log_var": _MAX_CV2_LOG_VAR,
            "spans": [list(w) for w in SPAN_WINDOWS_5],
            "cust_span_feature_names": list(CUST_SPAN_FEATURE_NAMES),
            "item_span_feature_names": list(ITEM_SPAN_FEATURE_NAMES),
            "lapse_sigma_mult": LAPSE_SIGMA_MULT,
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
    cust_tensors, item_csr_map, log_std_priors = compute_span_replenishment_arrays(
        dev_purchases=dev_purchases,
        catalogue=catalogue,
        universe=shared_meta["universe"],
        priors=priors,
        splits=splits,
        test_start=test_start,
        return_log_std_priors=True,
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
        "volume_units": VOLUME_UNITS_VERSION,
        "formula": "ewma_fw_lognormal_loglapse_v5",
        "identity": identity,
        "split_names": split_names,
        "span_windows": [list(w) for w in SPAN_WINDOWS_5],
        "span_names": list(SPAN_NAMES_5),
        "cust_span_feature_names": list(CUST_SPAN_FEATURE_NAMES),
        "item_span_feature_names": list(ITEM_SPAN_FEATURE_NAMES),
        "ewma_gap_gamma": EWMA_GAP_GAMMA,
        "ewma_vol_gamma": EWMA_VOL_GAMMA,
        "eb_log_sigma_prior_k": EB_LOG_SIGMA_PRIOR_K,
        "cust_log_std_prior": float(log_std_priors["cust_log_std_prior"]),
        "item_log_std_prior": float(log_std_priors["item_log_std_prior"]),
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
    cust_log_std_prior: float = DEFAULT_CUST_LOG_STD_PRIOR,
    item_log_std_prior: float = DEFAULT_ITEM_LOG_STD_PRIOR,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact live `(cust_span_feats (1, 5, 4), item_repl_params (1, C, 4))` for one customer on `query_day`."""
    del prod_std_prior  # retained in signature for backward compatibility; v5 uses EB log-space `item_log_std_prior`
    s_prior_c = float(min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, cust_log_std_prior)))
    s_prior_i = float(min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, item_log_std_prior)))

    # Deduplicate same-day basket lines to match offline `drop_duplicates()` exactly
    past_c = sorted({int(d) for d in cust_order_days if int(d) < int(query_day)})
    cust_span = np.zeros((1, NUM_SPANS_5, NUM_CUST_SPAN_FEATURES), dtype=np.float32)
    item_params = np.zeros((1, int(n_bn), ITEM_REPL_PARAM_DIM), dtype=np.float32)
    if not past_c:
        return torch.from_numpy(cust_span), torch.from_numpy(item_params)

    c_age = float(int(query_day) - int(past_c[-1]))
    if len(past_c) >= 2:
        c_gaps = np.diff(np.asarray(past_c, dtype=np.float64))
        c_med, c_sigma_log = _ewma_log_mean_and_eb_sigma(c_gaps, s_prior_c)
    else:
        c_med, c_sigma_log = max(1.0, float(cust_prior[0])), s_prior_c
    c_exp_norm, c_due_z, _, c_lapse = compute_span_raw_expected_and_due_z_scalar(
        c_age, c_med, c_sigma_log, ratio=1.0
    )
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
        fb_m = max(1.0, float(prod_med_prior[bn_i]) if prod_med_prior is not None else float(cust_prior[0]))
        i_ratio = 1.0
        if len(idays) >= 2:
            igaps = np.diff(np.asarray(idays, dtype=np.float64))
            i_med, i_sigma_log = _ewma_log_mean_and_eb_sigma(igaps, s_prior_i)
            prior_avg = _ewma_prior_avg_vol(ivols[:-1])
            if prior_avg > 1e-6 and ivols[-1] > 1e-6:
                i_ratio = min(4.0, max(0.25, ivols[-1] / prior_avg))
        else:
            i_med, i_sigma_log = fb_m, s_prior_i
        item_params[0, bn_i, 0] = i_age
        item_params[0, bn_i, 1] = i_med
        item_params[0, bn_i, 2] = i_sigma_log
        item_params[0, bn_i, 3] = i_ratio
        if allowed_bn is None or bool(allowed_bn[bn_i]):
            _, _, i_raw_e, _ = compute_span_raw_expected_and_due_z_scalar(
                i_age, i_med, i_sigma_log, ratio=i_ratio
            )
            sum_item_raw += i_raw_e

    cust_span[0, :, 2] = np.minimum(1.0, np.log1p(sum_item_raw) / _LOG1P_50).astype(np.float32)
    return torch.from_numpy(cust_span), torch.from_numpy(item_params)
