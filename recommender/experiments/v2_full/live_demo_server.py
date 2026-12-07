#!/usr/bin/env python3
"""Standalone Live Python PyTorch Inference Server for B2B AI Product Recommendations.

Zero external repository imports — requires only Python 3.9+, PyTorch (`torch`), and NumPy (`numpy`).
Loads the promoted `Wave2BE2ERanker` checkpoint (`best_discovery.pt`, Ep 10 `w2_2mem_recency_hl365`),
runs `ProductTower` once at startup to cache all 1,141 product vectors, and executes live single-order
PyTorch CPU inference (`~2–3 ms` per order) over real held-out Test orders (`2026-07-01 .. 2026-11-20`).

Works in two modes automatically:
  1. Portable ZIP mode (default): loads `./model/best_discovery.pt` + `./model/test_live_bundle.pt.gz`
     (1,000 real held-out Test orders: 700 Trained C&P + 300 Unlearned).
  2. Full-dataset repo mode (`--data-dir data/v2_full/interim/test_live_cache`): loads ALL 13,184
     real held-out Test orders (9,839 Trained C&P + 3,345 Unlearned) via zero-copy memmap.

Usage:
    python live_demo_server.py
    python live_demo_server.py --port 8799 --no-browser
    python live_demo_server.py --data-dir data/v2_full/interim/test_live_cache --port 8799
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
from datetime import date as dt_date, timedelta
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import platform
import random
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse
import webbrowser

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# ---------------------------------------------------------------------------
# Exact Wave2BE2ERanker + StaticEnrichedProductTower + OptionAUnseenHead
# (standalone mirror of recommender/experiments/v2_full/wave2b_models.py)
# ---------------------------------------------------------------------------

DAYS_PER_YEAR: float = 365.25
HISTORY_AGE_INDEX: int = 1
PURCHASE_ORIGIN = dt_date(2025, 1, 1)
CAND_42_NON_REPEAT_INDICES: Tuple[int, ...] = tuple(range(5, 42))
UNSEEN_37_GLOBAL_LOCAL_INDICES: Tuple[int, ...] = (3, 13, 14, 15, 16, 17, 18)
CUST_11_REPLENISHMENT_MLP_INDICES: Tuple[int, ...] = (0, 1, 2, 7, 8, 9, 10)
CUST_14_REPLENISHMENT_MLP_INDICES: Tuple[int, ...] = (0, 1, 2, 7, 8, 9, 10, 11, 12, 13)
ESMM_UNSEEN_AFFINITY_INDICES: Tuple[int, ...] = (25, 30, 37, 41)
ESMM_LOG_NORM_CAP: float = float(np.log(51.0))
ESMM_SEEN_COUNT_LOG_CAP: float = float(np.log(101.0))
ITEM_FUTURE_HORIZON_NAMES: Tuple[str, ...] = ("1_7d", "8_16d", "17_30d", "31_60d")
HORIZON_KEYS: Tuple[str, ...] = ("1d",) + ITEM_FUTURE_HORIZON_NAMES
NUM_SPANS_5: int = 5
NUM_CUST_SPAN_FEATURES: int = 4
NUM_HIST_SPAN_STATUS_FEATURES: int = 5
NUM_MAIN_STATIC_REL_FEATURES: int = 4
NUM_MAIN_SPAN_REL_FEATURES: int = 2
OPTION_A_REL_MAX_INDICES: Tuple[int, ...] = (9, 25, 30, 37, 38, 39, 41)
NUM_OPTION_A_STATIC_REL_FEATURES: int = 2 + len(OPTION_A_REL_MAX_INDICES)
_SPAN_WINDOWS_5: Tuple[Tuple[int, int], ...] = ((0, 0), (1, 7), (8, 16), (17, 30), (31, 60))
_SPAN_EDGES_6_NP = np.asarray([-0.5, 0.5, 7.5, 16.5, 30.5, 60.5], dtype=np.float32)
_EWMA_GAP_GAMMA: float = 0.92
_EWMA_VOL_GAMMA: float = 0.90
_EB_LOG_SIGMA_PRIOR_K: float = 3.0
_DEFAULT_CUST_LOG_STD_PRIOR: float = 0.96
_DEFAULT_ITEM_LOG_STD_PRIOR: float = 0.85
_MIN_LOG_SIGMA: float = 0.20
_MAX_LOG_SIGMA: float = 1.55
_MAX_CV2_LOG_VAR: float = 2.5
_LAPSE_SIGMA_MULT: float = 1.5
_RENEWAL_MAX_HARMONICS: int = 24
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_LOG1P_10: float = math.log1p(10.0)
_IQR_TO_STD: float = 1.3489795003921634
_LOG1P_20: float = math.log1p(20.0)
_LOG1P_50: float = math.log1p(50.0)
_LOG1P_365: float = math.log1p(365.0)


def _strip_training_aux(state_dict: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        k: v
        for k, v in state_dict.items()
        if not k.startswith("aux_60d_head.")
        and not k.startswith("unseen_attn_head.")
        and not k.startswith("option_a_head.aux_60d_head.")
        and not k.startswith("customer_cycle_head.")
    }


def _infer_standalone_arch(state: Mapping[str, torch.Tensor], base_arch: Mapping[str, Any]) -> Dict[str, Any]:
    eff = dict(base_arch)
    if any(k.startswith("esmm_order_head.") for k in state):
        raise ValueError(
            "Incompatible legacy single-head ESMM checkpoint (`esmm_order_head.*`): "
            "live_demo_server requires the 5-span dual-gate ESMM (`esmm_order_gate_head.*`)."
        )
    if any(k.startswith("main_prm_reranker.") or k == "self_attn_pair_weights" for k in state):
        raise NotImplementedError(
            "Standalone live_demo_server does not yet mirror PRM or self-attention history-bias checkpoints "
            "(`main_prm_reranker.*` / `self_attn_pair_weights`)."
        )
    eff["esmm_order_gate"] = any(k.startswith("esmm_order_gate_head.") for k in state)
    eff["span_replenishment_enabled"] = "main_span_out.weight" in state
    if "statistics_attention_weights" in state:
        ws = state["statistics_attention_weights"].shape
        inferred_heads = int(ws[0])
        inferred_cand = int(ws[1]) - 1
        hist_stats_dim = len(eff.get("active_seq_stat_indices", (0, 1, 5, 6, 8))) + (
            NUM_HIST_SPAN_STATUS_FEATURES if eff["span_replenishment_enabled"] else 0
        )
        inferred_token0_cust = int(ws[2]) - hist_stats_dim
        if eff["esmm_order_gate"] and eff["span_replenishment_enabled"]:
            if inferred_token0_cust == 9 and inferred_cand == 44:
                inferred_cust = 14
            elif inferred_token0_cust == 8 and inferred_cand == 43:
                inferred_cust = 11
            else:
                inferred_cust = inferred_token0_cust
        else:
            inferred_cust = inferred_token0_cust
        eff["num_heads"] = inferred_heads
        eff["num_candidate_features"] = inferred_cand
        eff["num_pairwise_bias_features"] = inferred_cand
        eff["num_customer_features"] = inferred_cust
    if "type_embedding.weight" in state:
        eff["d_model"] = int(state["type_embedding.weight"].shape[1])
    if "pos_embedding" in state:
        eff["max_seq_len"] = int(state["pos_embedding"].shape[1])
    mem_ids = {
        int(k.split(".")[2])
        for k in state
        if k.startswith("memory_encoder.layers.") and len(k.split(".")) > 2 and k.split(".")[2].isdigit()
    }
    if mem_ids:
        eff["memory_layers"] = max(mem_ids) + 1
    if "memory_encoder.layers.0.linear1.weight" in state:
        eff["memory_ffn_dim"] = int(state["memory_encoder.layers.0.linear1.weight"].shape[0])
    mlp_ids = sorted(
        int(k.split(".")[1])
        for k in state
        if k.startswith("mlp_blocks.") and k.endswith(".0.weight") and len(k.split(".")) == 4 and k.split(".")[1].isdigit()
    )
    if mlp_ids:
        eff["mlp_widths"] = tuple(int(state[f"mlp_blocks.{i}.0.weight"].shape[0]) for i in mlp_ids)
    if eff["span_replenishment_enabled"]:
        eff["num_item_future_horizons"] = int(state["main_span_out.weight"].shape[0]) - 1
    elif "item_horizon_head.weight" in state:
        eff["num_item_future_horizons"] = int(state["item_horizon_head.weight"].shape[0])
    else:
        eff["num_item_future_horizons"] = 0
    if "mlp_blocks.0.0.weight" in state:
        mlp_in = int(state["mlp_blocks.0.0.weight"].shape[1])
        span_extra = (
            (
                NUM_MAIN_STATIC_REL_FEATURES
                + 1
                + NUM_MAIN_SPAN_REL_FEATURES
                + (0 if eff["esmm_order_gate"] else NUM_CUST_SPAN_FEATURES)
            )
            if eff["span_replenishment_enabled"]
            else 0
        )
        extra = mlp_in - (3 * int(eff.get("d_model", 128)) + int(eff.get("num_candidate_features", 42)) + span_extra)
        if extra <= 0:
            eff["cust_mlp_feature_indices"] = ()
        elif extra == len(CUST_14_REPLENISHMENT_MLP_INDICES) and int(eff.get("num_customer_features", 7)) == 14:
            eff["cust_mlp_feature_indices"] = CUST_14_REPLENISHMENT_MLP_INDICES
        elif extra == len(CUST_11_REPLENISHMENT_MLP_INDICES) and int(eff.get("num_customer_features", 7)) == 11:
            eff["cust_mlp_feature_indices"] = CUST_11_REPLENISHMENT_MLP_INDICES
        elif extra == 3 and int(eff.get("num_customer_features", 7)) in (11, 14):
            eff["cust_mlp_feature_indices"] = (0, 1, 2)
        else:
            eff["cust_mlp_feature_indices"] = tuple(int(i) for i in eff.get("cust_mlp_feature_indices", ()))
    else:
        eff["cust_mlp_feature_indices"] = ()
    return eff


def _ewma_log_mean_and_eb_sigma(gaps: np.ndarray, s_prior: float) -> Tuple[float, float]:
    lh = np.log(np.maximum(np.asarray(gaps, dtype=np.float64), 1.0))
    n = len(lh)
    if n <= 0:
        return 1.0, float(min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, s_prior)))
    if n == 1:
        return max(1.0, float(math.exp(float(lh[0])))), float(min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, s_prior)))
    w = np.power(_EWMA_GAP_GAMMA, np.arange(n - 1, -1, -1, dtype=np.float64))
    lmean = float(np.dot(w, lh) / float(w.sum()))
    var_emp = float(np.var(lh, ddof=1))
    s_eb = math.sqrt((float(n - 1) * var_emp + _EB_LOG_SIGMA_PRIOR_K * s_prior * s_prior) / (float(n - 1) + _EB_LOG_SIGMA_PRIOR_K))
    return max(1.0, float(math.exp(lmean))), float(min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, s_eb)))


def _ewma_prior_avg_vol(prior_vols: np.ndarray) -> float:
    n = len(prior_vols)
    if n <= 0:
        return 0.0
    w = np.power(_EWMA_VOL_GAMMA, np.arange(n - 1, -1, -1, dtype=np.float64))
    return float(np.dot(w, np.asarray(prior_vols, dtype=np.float64)) / float(w.sum()))


def _compute_span_raw_expected_and_due_z_scalar(
    d: float, mu: float, sigma_log: float, *, ratio: float = 1.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    eff_d = max(0.0, float(d))
    eff_mu = max(1.0, float(mu))
    s_log = min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, float(sigma_log)))
    eff_ratio = float(min(4.0, max(0.25, ratio)))
    t1 = max(1.0, eff_mu * eff_ratio)
    loc_1 = math.log(t1)
    overdue_log = max(0.0, math.log(max(0.5, eff_d)) - loc_1)
    z_l = overdue_log / (_LAPSE_SIGMA_MULT * s_log) if overdue_log > 0.0 else 0.0
    lapse_s = 1.0 / (1.0 + z_l * z_l)

    var_cap = min(s_log * s_log, _MAX_CV2_LOG_VAR)
    cv2_1 = math.expm1(var_cap)
    mean_mult = math.exp(0.5 * var_cap)
    mean_1 = t1 * mean_mult
    mean_step = eff_mu * mean_mult
    mean_1_sq = mean_1 * mean_1
    mean_step_sq = mean_step * mean_step
    tail_cut = mean_1 + (_RENEWAL_MAX_HARMONICS - 0.5) * mean_step
    inv_mean_step = 1.0 / mean_step
    today_due_z = math.tanh((math.log(max(eff_d, 0.5)) - loc_1) / (2.0 * s_log))

    locs = [loc_1]
    inv_ss = [1.0 / s_log]
    for k_i in range(1, _RENEWAL_MAX_HARMONICS):
        ek = mean_1 + float(k_i) * mean_step
        vk = (mean_1_sq + float(k_i) * mean_step_sq) * cv2_1
        s_k = min(_MAX_LOG_SIGMA, max(_MIN_LOG_SIGMA, math.sqrt(math.log1p(vk / (ek * ek)))))
        locs.append(math.log(ek) - 0.5 * min(s_k * s_k, _MAX_CV2_LOG_VAR))
        inv_ss.append(1.0 / s_k)

    raw_e = np.empty((NUM_SPANS_5,), dtype=np.float64)
    norm_e = np.empty((NUM_SPANS_5,), dtype=np.float64)
    due_z = np.empty((NUM_SPANS_5,), dtype=np.float64)
    for h_i, (lo, hi) in enumerate(_SPAN_WINDOWS_5):
        a = eff_d + float(lo) - 0.5
        b = eff_d + float(hi) + 0.5
        log_a = math.log(a) if a > 0.0 else None
        log_b = math.log(b) if b > 0.0 else None
        e_sum = 0.0
        if log_b is not None:
            for k_i in range(_RENEWAL_MAX_HARMONICS):
                loc_k, inv_sk = locs[k_i], inv_ss[k_i]
                zb = (log_b - loc_k) * inv_sk
                if zb < -8.0:
                    break
                cdf_b = 0.5 * math.erfc(-zb * _INV_SQRT2)
                if log_a is None:
                    cdf_a = 0.0
                else:
                    za = (log_a - loc_k) * inv_sk
                    if za > 8.0:
                        continue
                    cdf_a = 0.5 * math.erfc(-za * _INV_SQRT2)
                e_sum += max(0.0, cdf_b - cdf_a)
        if b > tail_cut:
            e_sum += max(0.0, b - max(a, tail_cut)) * inv_mean_step
        e_eff = max(0.0, lapse_s * e_sum)
        raw_e[h_i] = e_eff
        norm_e[h_i] = min(1.0, math.log1p(e_eff) / _LOG1P_10)
        due_z[h_i] = today_due_z
    return norm_e, due_z, raw_e, lapse_s


def _compute_item_span_feats_from_params_torch(
    item_repl_params: torch.Tensor, active_mask: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = item_repl_params.device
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
    z_l = (log_d_safe - loc_1).clamp_min(0.0) / (_LAPSE_SIGMA_MULT * s_log)
    lapse_s = 1.0 / (1.0 + z_l * z_l)

    edges_6 = torch.tensor(_SPAN_EDGES_6_NP, dtype=torch.float32, device=dev)
    k_idx = torch.arange(_RENEWAL_MAX_HARMONICS, dtype=torch.float32, device=dev)
    is_k0 = k_idx == 0.0
    edge_pos = d.unsqueeze(-1) + edges_6
    pos_mask = edge_pos > 0.0
    log_edges = torch.log(edge_pos.clamp_min(1e-6))

    var_cap = (s_log * s_log).clamp_max(_MAX_CV2_LOG_VAR)
    cv2_1 = torch.expm1(var_cap)
    mean_mult = torch.exp(0.5 * var_cap)
    mean_1 = t1 * mean_mult
    mean_step = mu * mean_mult
    r_eff = (t1 / mu).unsqueeze(-1)
    ek = mean_1.unsqueeze(-1) + mean_step.unsqueeze(-1) * k_idx
    cv2_k = ((r_eff * r_eff + k_idx) / (r_eff + k_idx).square().clamp_min(1e-8)) * cv2_1.unsqueeze(-1)
    s_log_fw = torch.sqrt(torch.log1p(cv2_k)).clamp(_MIN_LOG_SIGMA, _MAX_LOG_SIGMA)
    loc_fw = torch.log(ek.clamp_min(1e-6)) - 0.5 * s_log_fw.square().clamp_max(_MAX_CV2_LOG_VAR)
    s_log_k = torch.where(is_k0, s_log.unsqueeze(-1), s_log_fw)
    loc_k = torch.where(is_k0, loc_1.unsqueeze(-1), loc_fw)
    neg_inv_sqrt2_s = -_INV_SQRT2 / s_log_k
    z_edges = (log_edges.unsqueeze(-1) - loc_k.unsqueeze(-2)) * neg_inv_sqrt2_s.unsqueeze(-2)
    erfc_vals = torch.where(pos_mask.unsqueeze(-1), torch.erfc(z_edges), 0.0)
    e_sum = 0.5 * (erfc_vals[..., 1:, :] - erfc_vals[..., :-1, :]).clamp_min(0.0).sum(dim=-1)
    a = edge_pos[..., :-1]
    b = edge_pos[..., 1:]
    tail_cut = (mean_1 + (_RENEWAL_MAX_HARMONICS - 0.5) * mean_step).unsqueeze(-1)
    tail = (b - torch.maximum(a, tail_cut)).clamp_min(0.0) / mean_step.unsqueeze(-1)
    e_eff = ((e_sum + tail) * lapse_s.unsqueeze(-1)).clamp_min(0.0)
    expected_norm = (torch.log1p(e_eff) / _LOG1P_10).clamp(0.0, 1.0)
    today_due_z = torch.tanh((log_d_safe - loc_1) / (2.0 * s_log)).unsqueeze(-1).expand_as(expected_norm)
    lapse_5 = lapse_s.unsqueeze(-1).expand_as(expected_norm)
    out = torch.stack([expected_norm, today_due_z, lapse_5], dim=-1)
    out = torch.where(valid.unsqueeze(-1).unsqueeze(-1), out, torch.zeros_like(out))
    e_valid = torch.where(valid.unsqueeze(-1), e_eff, torch.zeros_like(e_eff))
    return out, e_valid


def _compute_pool_z_and_gap_max(scores: torch.Tensor, pool_mask: torch.Tensor) -> torch.Tensor:
    m = pool_mask.bool()
    m_f = m.float()
    s_f = scores.float()
    cnt = m_f.sum(dim=-1, keepdim=True)
    safe_cnt = cnt.clamp_min(1.0)
    mean = (s_f * m_f).sum(dim=-1, keepdim=True) / safe_cnt
    var = (((s_f - mean) ** 2) * m_f).sum(dim=-1, keepdim=True) / safe_cnt
    std = torch.sqrt(var + 1e-6)
    z_norm = torch.where(m & (cnt > 1.5), ((s_f - mean) / (3.0 * std)).clamp(-1.0, 1.0), torch.zeros_like(s_f))
    s_max = torch.where(m, s_f, torch.full_like(s_f, -1e9)).max(dim=-1, keepdim=True).values
    gap_norm = torch.where(m & (cnt > 0.5), torch.tanh((s_f - s_max) / 2.0), torch.zeros_like(s_f))
    return torch.stack([z_norm, gap_norm], dim=-1)


def _compute_pool_rel_max(vals: torch.Tensor, pool_mask: torch.Tensor) -> torch.Tensor:
    m = pool_mask.bool().unsqueeze(-1)
    pos = torch.where(m, vals.float().clamp_min(0.0), torch.zeros_like(vals, dtype=torch.float32))
    vmax = pos.max(dim=1, keepdim=True).values
    return torch.where(m & (vmax > 1e-6), (pos / vmax.clamp_min(1e-6)).clamp(0.0, 1.0), torch.zeros_like(pos))


def _standalone_run_span_mlp(
    mlp_blocks: nn.ModuleList,
    static_in: torch.Tensor,
    *,
    item_span_in: Optional[torch.Tensor] = None,
    cust_span_in: Optional[torch.Tensor] = None,
    span_films: Optional[nn.ModuleList] = None,
) -> torch.Tensor:
    b0 = mlp_blocks[0]
    lin0: nn.Linear = b0[0]  # type: ignore[assignment]
    d_s = static_in.size(-1)
    h = F.linear(static_in, lin0.weight[:, :d_s], lin0.bias).unsqueeze(2)
    col = d_s
    if item_span_in is not None:
        d_i = item_span_in.size(-1)
        h = h + F.linear(item_span_in.to(dtype=static_in.dtype), lin0.weight[:, col : col + d_i])
        col += d_i
    if cust_span_in is not None:
        d_c = cust_span_in.size(-1)
        h = h + F.linear(cust_span_in.to(dtype=static_in.dtype), lin0.weight[:, col : col + d_c]).unsqueeze(1)
        col += d_c
    for sub_i, sub in enumerate(list(b0)[1:]):
        h = sub(h)
        if span_films is not None and sub_i == 0:
            h = span_films[0](h)
    for blk_i, block in enumerate(list(mlp_blocks)[1:], start=1):
        if span_films is not None:
            for sub_i, sub in enumerate(list(block)):
                h = sub(h)
                if sub_i == 1:
                    h = span_films[blk_i](h)
        else:
            h = block(h)
    return h


def _robust_gap_std(gaps: np.ndarray, fallback_std: float = 15.0) -> float:
    """Exact mirror of `replenishment_timing.robust_gap_std` (zero external imports)."""
    fb = float(np.clip(fallback_std, 3.0, 180.0))
    arr = np.asarray(gaps, dtype=np.float64)
    k = arr.size
    if k < 2:
        return fb
    raw_std = float(np.std(arr, ddof=0))
    if k == 2:
        return float(np.clip(0.5 * raw_std + 0.5 * fb, 3.0, 180.0))
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    sigma_iqr = float((q75 - q25) / _IQR_TO_STD)
    return float(np.clip(min(raw_std, 1.5 * sigma_iqr), 3.0, 180.0))


def _standalone_cust_timing(
    prior_order_days: Sequence[int], query_day: int, fallback_med: float = 30.0, fallback_std: float = 15.0
) -> Tuple[np.ndarray, Optional[float], float]:
    if not prior_order_days:
        return np.zeros(4, dtype=np.float32), None, float(fallback_std)
    age = float(max(0, int(query_day) - int(prior_order_days[-1])))
    n_gaps = max(0, len(prior_order_days) - 1)
    if n_gaps == 0:
        med = float(fallback_med)
        std = float(fallback_std)
        trend = 0.0
    else:
        gaps = np.diff(np.asarray(prior_order_days, dtype=np.float64))
        med = max(1.0, float(np.median(gaps)))
        std = _robust_gap_std(gaps, fallback_std=fallback_std)
        trend = math.tanh((float(gaps[-1]) - med) / max(med, 7.0))
    z = (age - med) / max(std, 3.0)
    return (
        np.asarray(
            [
                math.tanh(z / 2.0),
                math.exp(-0.5 * min(z * z, 60.0)),
                trend,
                min(1.0, math.log1p(float(n_gaps)) / _LOG1P_20),
            ],
            dtype=np.float32,
        ),
        med,
        std,
    )


def _standalone_item_timing(
    prior_days: Sequence[int], prior_qtys: np.ndarray, query_day: int, prior_med: float = 30.0, prior_std: float = 15.0
) -> Tuple[float, float, float]:
    age = float(max(0, int(query_day) - int(prior_days[-1])))
    n_gaps = max(0, len(prior_days) - 1)
    if n_gaps == 0:
        med = float(prior_med)
        std = float(prior_std)
        eff_cycle = med
    else:
        gaps = np.diff(np.asarray(prior_days, dtype=np.float64))
        med = max(1.0, float(np.median(gaps)))
        std = _robust_gap_std(gaps, fallback_std=prior_std)
        last_q = float(prior_qtys[-1])
        avg_prev = float(prior_qtys[:-1].mean())
        vol_ratio = float(np.clip(last_q / avg_prev, 0.25, 4.0)) if (avg_prev > 1e-6 and last_q > 1e-6) else 1.0
        eff_cycle = max(1.0, med * vol_ratio)
    z_qty = (age - eff_cycle) / max(std, 3.0)
    z_time = (age - med) / max(std, 3.0)
    return math.tanh(z_qty / 2.0), math.exp(-0.5 * min(z_time * z_time, 60.0)), eff_cycle


def _wait_indicator_uk(
    *, query_day: int, last_day: Optional[int], expected_cycle_days: Optional[float], is_new_entity: bool = False
) -> Dict[str, Any]:
    if last_day is None or expected_cycle_days is None or expected_cycle_days <= 0:
        return {
            "last_date": (PURCHASE_ORIGIN + timedelta(days=int(last_day))).isoformat() if last_day is not None else None,
            "days_since_last": int(query_day - int(last_day)) if last_day is not None else None,
            "expected_cycle_days": round(float(expected_cycle_days), 1) if expected_cycle_days else None,
            "expected_next_date": None,
            "days_until_due": None,
            "status": "new" if is_new_entity else "insufficient_history",
            "label": "Новий" if is_new_entity else "Без циклу",
        }
    days_since = int(query_day - int(last_day))
    cyc = max(1, int(round(float(expected_cycle_days))))
    next_day = int(last_day) + cyc
    days_until = int(next_day - query_day)
    if days_until < -3:
        status = "overdue"
        label = f"Прострочено {abs(days_until)}д"
    elif days_until <= 3:
        status = "due"
        label = "Сьогодні" if days_until == 0 else (f"Через {days_until}д" if days_until > 0 else f"Прострочено {abs(days_until)}д")
    elif days_until <= max(7, int(round(0.25 * cyc))):
        status = "approaching"
        label = f"Через {days_until}д"
    else:
        status = "early"
        label = f"Через {days_until}д"
    return {
        "last_date": (PURCHASE_ORIGIN + timedelta(days=int(last_day))).isoformat(),
        "days_since_last": days_since,
        "expected_cycle_days": round(float(expected_cycle_days), 1),
        "expected_next_date": (PURCHASE_ORIGIN + timedelta(days=next_day)).isoformat(),
        "days_until_due": days_until,
        "status": status,
        "label": label,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cumulative_from_disjoint(disjoint: Mapping[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """Estimate cumulative 'within H days' probabilities via independence approximation: 1 - prod(1 - p_h)."""
    p1 = disjoint.get("1d")
    if p1 is None:
        return {"1d": None, "7d": None, "16d": None, "30d": None, "60d": None}
    out: Dict[str, Optional[float]] = {"1d": round(float(p1), 4)}
    surv = 1.0 - float(p1)
    for h_key, cum_key in (("1_7d", "7d"), ("8_16d", "16d"), ("17_30d", "30d"), ("31_60d", "60d")):
        ph = disjoint.get(h_key)
        if ph is None:
            out[cum_key] = None
        else:
            surv *= 1.0 - max(0.0, min(1.0, float(ph)))
            out[cum_key] = round(1.0 - surv, 4)
    return out


def _noisy_or_any_buy(probs: np.ndarray, mask: np.ndarray) -> float:
    valid = np.clip(probs[mask].astype(np.float64), 0.0, 1.0 - 1e-7)
    if valid.size == 0:
        return 0.0
    return float(1.0 - math.exp(max(-50.0, float(np.log1p(-valid).sum()))))

DRIVER_IDX: Dict[str, int] = {
    "has_bought_base_sku": 0,
    "user_base_sku_order_count_norm": 1,
    "days_since_last_base_sku_buy_norm": 3,
    "base_sku_urgency": 4,
    "base_name_industry_affinity": 9,
    "base_name_recent3_lift": 25,
    "mgr_base_name_share_90d": 31,
    "user_viscosity_order_share": 34,
    "app_matches_company_equipment": 35,
    "mgr_base_name_share_30d": 37,
    "mgr_industry_base_name_share_90d": 38,
    "region_base_name_share_90d": 39,
    "full_cf_cosine": 40,
    "full_cf_recency_weighted": 41,
}


class StaticEnrichedProductTower(nn.Module):
    def __init__(
        self,
        attribute_vocab_sizes: Mapping[str, int],
        *,
        text_dim: int = 1024,
        output_dim: int = 128,
        hidden_dim: int = 128,
        num_demand_features: int = 65,
        attr_emb_dim: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attr_order = tuple(attribute_vocab_sizes.keys())
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.attr_embeddings = nn.ModuleDict(
            {name: nn.Embedding(int(size), attr_emb_dim) for name, size in attribute_vocab_sizes.items()}
        )
        total_in = hidden_dim + attr_emb_dim * len(self.attr_order) + num_demand_features
        self.mlp = nn.Sequential(
            nn.Linear(total_in, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, output_dim),
        )

    def forward(
        self,
        text_embedding: torch.Tensor,
        demand_features: torch.Tensor,
        attr_ids: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        parts = [self.text_proj(text_embedding)]
        for name in self.attr_order:
            parts.append(self.attr_embeddings[name](attr_ids[name]))
        parts.append(demand_features)
        return F.normalize(self.mlp(torch.cat(parts, dim=-1)), p=2, dim=-1)


class OptionAUnseenHead(nn.Module):
    def __init__(
        self,
        *,
        d_model: int = 128,
        non_repeat_indices: Sequence[int] = CAND_42_NON_REPEAT_INDICES,
        global_local_indices: Sequence[int] = UNSEEN_37_GLOBAL_LOCAL_INDICES,
        mlp_widths: Sequence[int] = (384, 192, 96),
        num_item_future_horizons: int = 0,
        num_cust_mlp_features: int = 0,
        span_one_hot_enabled: bool = False,
        span_extra_features: int = 0,
        static_extra_features: int = 0,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.non_repeat_indices = tuple(int(i) for i in non_repeat_indices)
        self.num_item_future_horizons = int(num_item_future_horizons)
        self.num_cust_mlp_features = int(num_cust_mlp_features)
        self.span_one_hot_enabled = bool(span_one_hot_enabled)
        self.span_extra_features = int(span_extra_features) if self.span_one_hot_enabled else 0
        self.factored_block0_span_film = bool(self.span_one_hot_enabled and self.span_extra_features == 0)
        self.static_extra_features = int(static_extra_features)
        self.num_spans: int = (1 + self.num_item_future_horizons) if self.span_one_hot_enabled else 1
        self.rel_max_local_indices: Tuple[int, ...] = tuple(
            self.non_repeat_indices.index(i) for i in OPTION_A_REL_MAX_INDICES if i in self.non_repeat_indices
        )
        global_mask = torch.zeros(len(self.non_repeat_indices), dtype=torch.float32)
        global_mask[list(global_local_indices)] = 1.0
        self.register_buffer("global_only_mask", global_mask, persistent=False)

        self.mlp_blocks = nn.ModuleList()
        prev = (
            self.d_model * 3
            + len(self.non_repeat_indices)
            + self.num_cust_mlp_features
            + self.static_extra_features
            + self.span_extra_features
        )
        for idx, width in enumerate(mlp_widths):
            w = int(width)
            dp = 0.25 if idx == 0 else (0.1 if idx == len(mlp_widths) - 1 else 0.2)
            self.mlp_blocks.append(
                nn.Sequential(nn.Linear(prev, w), nn.LayerNorm(w), nn.GELU(), nn.Dropout(dp))
            )
            prev = w
        self.span_films: Optional[nn.ModuleList] = (
            nn.ModuleList([_StandalonePerSpanFiLM(self.num_spans, int(w)) for w in mlp_widths])
            if self.span_one_hot_enabled
            else None
        )
        self.span_out: Optional[_StandalonePerSpanLinearOut] = (
            _StandalonePerSpanLinearOut(self.num_spans, prev) if self.span_one_hot_enabled else None
        )
        self.main_head: Optional[nn.Linear] = nn.Linear(prev, 1) if not self.span_one_hot_enabled else None
        self.item_horizon_head: Optional[nn.Linear] = (
            nn.Linear(prev, self.num_item_future_horizons)
            if (self.num_item_future_horizons > 0 and not self.span_one_hot_enabled)
            else None
        )

    def forward(
        self,
        v_exp: torch.Tensor,
        h_att: torch.Tensor,
        candidate_features: torch.Tensor,
        cust_mlp_feats: Optional[torch.Tensor] = None,
        *,
        span_cust_feats: Optional[torch.Tensor] = None,
        unseen_pool_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        unseen_tab = candidate_features[..., list(self.non_repeat_indices)]
        parts = [v_exp, h_att, v_exp * h_att, unseen_tab]
        if self.num_cust_mlp_features > 0 and cust_mlp_feats is not None:
            parts.append(cust_mlp_feats)
        if self.static_extra_features > 0:
            u_mask = (candidate_features[..., 0] <= 0.5) if unseen_pool_mask is None else unseen_pool_mask.bool()
            s_unseen = (v_exp.float() * h_att.float()).sum(dim=-1) / math.sqrt(float(self.d_model))
            u_neural_2 = _compute_pool_z_and_gap_max(s_unseen, u_mask)
            if self.rel_max_local_indices:
                u_rel_tab = _compute_pool_rel_max(unseen_tab[..., list(self.rel_max_local_indices)], u_mask)
                parts.append(torch.cat([u_neural_2, u_rel_tab], dim=-1).to(dtype=v_exp.dtype))
            else:
                parts.append(u_neural_2.to(dtype=v_exp.dtype))
        static_in = torch.cat(parts, dim=-1)

        if self.span_one_hot_enabled:
            assert self.span_out is not None and self.span_films is not None
            if self.factored_block0_span_film:
                b0 = self.mlp_blocks[0]
                h0 = b0[1](b0[0](static_in))
                h = self.span_films[0](h0.unsqueeze(2))
                for sub in list(b0)[2:]:
                    h = sub(h)
                for blk_i, block in enumerate(list(self.mlp_blocks)[1:], start=1):
                    for sub_i, sub in enumerate(list(block)):
                        h = sub(h)
                        if sub_i == 1:
                            h = self.span_films[blk_i](h)
                hidden_s = h
            else:
                c_sp = (
                    span_cust_feats.to(dtype=static_in.dtype)
                    if (self.span_extra_features > 0 and span_cust_feats is not None)
                    else (
                        torch.zeros(
                            (static_in.size(0), self.num_spans, self.span_extra_features),
                            dtype=static_in.dtype,
                            device=static_in.device,
                        )
                        if self.span_extra_features > 0
                        else None
                    )
                )
                hidden_s = _standalone_run_span_mlp(
                    self.mlp_blocks, static_in, cust_span_in=c_sp, span_films=self.span_films
                )
            all_logits = self.span_out(hidden_s)
            return all_logits[..., 0], (all_logits[..., 1:] if self.num_item_future_horizons > 0 else None)

        hidden = static_in
        for block in self.mlp_blocks:
            hidden = block(hidden)
        assert self.main_head is not None
        logits = self.main_head(hidden).squeeze(-1)
        mh_logits = self.item_horizon_head(hidden) if self.item_horizon_head is not None else None
        return logits, mh_logits


def _combine_esmm_logp_with_cond(gate_logp: torch.Tensor, cond_logit: torch.Tensor) -> torch.Tensor:
    """Compute exact joint logit `logit(exp(gate_logp) * sigmoid(cond_logit))` stably."""
    orig_dtype = cond_logit.dtype
    finite_mask = torch.isfinite(cond_logit)
    safe_cond = torch.where(finite_mask, cond_logit, torch.zeros_like(cond_logit)).float()
    log_p = gate_logp.float() + F.logsigmoid(safe_cond)
    neg_ln2 = -0.6931471805599453
    log_p_high = log_p.clamp_max(-1e-7)
    log_p_low = log_p.clamp_max(neg_ln2)
    log_1mp = torch.where(
        log_p > neg_ln2,
        torch.log((-torch.expm1(log_p_high)).clamp_min(1e-30)),
        torch.log1p(-torch.exp(log_p_low)),
    )
    joint = (log_p - log_1mp).to(dtype=orig_dtype)
    return torch.where(finite_mask, joint, cond_logit)


def combine_esmm_logits(order_logit: torch.Tensor, cond_logit: torch.Tensor) -> torch.Tensor:
    """Compute exact joint logit `logit(sigmoid(order_logit) * sigmoid(cond_logit))` stably."""
    return _combine_esmm_logp_with_cond(F.logsigmoid(order_logit.float()), cond_logit)


def combine_esmm_unseen_logits(
    order_logit: torch.Tensor,
    any_unseen_logit: torch.Tensor,
    cond_unseen_logit: torch.Tensor,
    has_seen: torch.Tensor,
) -> torch.Tensor:
    """Compute exact 3-factor unseen logit `logit(p_order * p_any_unseen * p_unseen)` stably."""
    ord_logp = F.logsigmoid(order_logit.float())
    un_gate_logp = torch.where(
        has_seen.bool(),
        F.logsigmoid(any_unseen_logit.float()),
        torch.zeros_like(ord_logp),
    )
    return _combine_esmm_logp_with_cond(ord_logp + un_gate_logp, cond_unseen_logit)


def _compute_legacy_due_delta_43_8(
    cand_42_np: np.ndarray,
    uniq_d: np.ndarray,
    query_day: int,
    fb_cust_med: float,
    bn_prior_med: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Exact mirror of `negative_dates.compute_cust_due_delta_norm` & `append_item_due_delta_feature`."""
    if len(uniq_d) == 0:
        cust_dd = 0.0
    else:
        days_since = float(max(0, int(query_day) - int(uniq_d[-1])))
        if len(uniq_d) >= 2:
            med_gap = float(max(1.0, float(np.median(np.diff(uniq_d.astype(np.float64))))))
        else:
            med_gap = float(max(1.0, float(fb_cust_med)))
        cust_dd = float(math.tanh((days_since - med_gap) / max(med_gap, 7.0)))

    c42 = np.asarray(cand_42_np, dtype=np.float32)
    has_bought = c42[:, 0] > 0.5
    days_norm = np.clip(c42[:, 3], 0.0, 1.0)
    urgency = np.clip(c42[:, 4], 0.0, 1.0)
    delta_days = np.expm1(days_norm * _LOG1P_365)
    fallback_gap = np.maximum(np.asarray(bn_prior_med, dtype=np.float32), 1.0)
    has_item_cycle = has_bought & (urgency > 1e-6)
    ratio_minus_1_item = 5.0 * urgency - 1.0
    ratio_minus_1_fallback = (delta_days - fallback_gap) / np.maximum(fallback_gap, 7.0)
    item_dd = np.where(
        has_item_cycle,
        np.tanh(ratio_minus_1_item),
        np.where(has_bought, np.tanh(ratio_minus_1_fallback), 0.0),
    ).astype(np.float32)
    return item_dd, cust_dd


class _StandalonePerSpanFiLM(nn.Module):
    def __init__(self, num_spans: int, dim: int) -> None:
        super().__init__()
        self.num_spans = int(num_spans)
        self.dim = int(dim)
        self.gamma = nn.Parameter(torch.zeros((self.num_spans, self.dim), dtype=torch.float32))
        self.beta = nn.Parameter(torch.zeros((self.num_spans, self.dim), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gamma.to(dtype=x.dtype).unsqueeze(0) if x.ndim == 3 else self.gamma.to(dtype=x.dtype).view(1, 1, self.num_spans, self.dim)
        b = self.beta.to(dtype=x.dtype).unsqueeze(0) if x.ndim == 3 else self.beta.to(dtype=x.dtype).view(1, 1, self.num_spans, self.dim)
        return (1.0 + g) * x + b


class _StandalonePerSpanLinearOut(nn.Module):
    def __init__(self, num_spans: int, in_dim: int) -> None:
        super().__init__()
        self.num_spans = int(num_spans)
        self.in_dim = int(in_dim)
        self.weight = nn.Parameter(torch.empty((self.num_spans, self.in_dim), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros((self.num_spans,), dtype=torch.float32))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        w = self.weight.to(dtype=h.dtype)
        b = self.bias.to(dtype=h.dtype)
        if h.ndim == 3:
            return (h * w.unsqueeze(0)).sum(dim=-1) + b.unsqueeze(0)
        return (h * w.view(1, 1, self.num_spans, self.in_dim)).sum(dim=-1) + b.view(1, 1, self.num_spans)


class _StandaloneESMMGateMLP(nn.Module):
    def __init__(self, in_dim: int, *, hidden_dim: int = 64, num_spans: int = 5, dropout: float = 0.1, init_bias: float = 0.0) -> None:
        super().__init__()
        self.fc_in = nn.Linear(int(in_dim), int(hidden_dim))
        self.norm = nn.LayerNorm(int(hidden_dim))
        self.span_film = _StandalonePerSpanFiLM(int(num_spans), int(hidden_dim))
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(dropout))
        self.span_out = _StandalonePerSpanLinearOut(int(num_spans), int(hidden_dim))
        with torch.no_grad():
            self.span_out.bias.fill_(float(init_bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.act(self.span_film(self.norm(self.fc_in(x)))))
        return self.span_out(h)


class StandaloneWave2BE2ERanker(nn.Module):
    """Exact inference mirror of `Wave2BE2ERanker` (`strict=True` compatible across 42D/7D, 43D/11D, 44D/14D, MH, ESMM & 5-span FiLM)."""

    def __init__(self, arch: Mapping[str, Any]):
        super().__init__()
        self.d_model = int(arch["d_model"])
        self.num_heads = int(arch["num_heads"])
        self.memory_layers = int(arch.get("memory_layers", 2))
        self.max_seq_len = int(arch.get("max_seq_len", 32))
        self.num_candidate_features = int(arch.get("num_candidate_features", 42))
        self.num_customer_features = int(arch.get("num_customer_features", 7))
        self.num_pairwise_bias_features = int(arch.get("num_pairwise_bias_features", self.num_candidate_features))
        self.active_seq_stat_indices = tuple(int(i) for i in arch.get("active_seq_stat_indices", (0, 1, 5, 6, 8)))
        self.pure_v_query = bool(arch.get("pure_v_query", True))
        self.num_item_future_horizons = int(arch.get("num_item_future_horizons", 0))
        self.cust_mlp_feature_indices = tuple(int(i) for i in arch.get("cust_mlp_feature_indices", ()))
        self.num_cust_mlp_features = len(self.cust_mlp_feature_indices)
        self.esmm_order_gate = bool(arch.get("esmm_order_gate", False))
        self.span_replenishment_enabled = bool(arch.get("span_replenishment_enabled", False))
        self.num_hist_extra_status = NUM_HIST_SPAN_STATUS_FEATURES if self.span_replenishment_enabled else 0
        self.num_hist_key_stats = len(self.active_seq_stat_indices) + self.num_hist_extra_status
        self.attr_emb_dim = int(arch.get("attr_emb_dim", 16))
        dropout = float(arch.get("dropout", 0.12))
        mlp_widths = tuple(int(w) for w in arch.get("mlp_widths", (384, 192, 96)))

        self.num_esmm_spans: int = 1 + self.num_item_future_horizons
        if self.span_replenishment_enabled:
            if self.num_customer_features == 14:
                self.esmm_static_cust_indices: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 10, 11)
            elif self.num_customer_features == 11:
                self.esmm_static_cust_indices = (0, 1, 2, 3, 4, 5, 6, 10)
            else:
                self.esmm_static_cust_indices = tuple(range(self.num_customer_features))
        else:
            if self.num_customer_features == 14:
                self.esmm_static_cust_indices = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13)
            elif self.num_customer_features == 11:
                self.esmm_static_cust_indices = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10)
            else:
                self.esmm_static_cust_indices = tuple(range(self.num_customer_features))
        self.token0_cust_indices: Tuple[int, ...] = (
            self.esmm_static_cust_indices
            if (self.esmm_order_gate and self.span_replenishment_enabled)
            else tuple(range(self.num_customer_features))
        )
        self.num_token0_cust_features = len(self.token0_cust_indices)

        self.product_tower = StaticEnrichedProductTower(
            attribute_vocab_sizes=arch["product_attr_vocab_sizes"],
            text_dim=1024,
            output_dim=self.d_model,
            hidden_dim=self.d_model,
            num_demand_features=int(arch.get("num_demand_features", 65)),
            attr_emb_dim=16,
            dropout=0.1,
        )
        self.cust_text_proj = nn.Sequential(
            nn.Linear(1024, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.city_embedding = nn.Embedding(int(arch["num_cities"]), 16, padding_idx=0)
        self.region_embedding = nn.Embedding(int(arch["num_regions"]), 16, padding_idx=0)
        self.industry_embedding = nn.Embedding(int(arch["num_industries"]), 16, padding_idx=0)
        tab_in = 16 * 3 + self.num_token0_cust_features
        self.cust_tab_proj = nn.Sequential(
            nn.Linear(tab_in, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model),
        )
        self.token0_fusion = nn.Sequential(
            nn.Linear(self.d_model * 2, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
        )
        self.type_embedding = nn.Embedding(2, self.d_model)
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.max_seq_len, self.d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.num_heads,
            dim_feedforward=int(arch.get("memory_ffn_dim", 384)),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.memory_encoder = nn.TransformerEncoder(
            enc_layer, num_layers=self.memory_layers, enable_nested_tensor=False
        )
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=self.num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.statistics_attention_weights = nn.Parameter(
            torch.zeros(
                self.num_heads,
                self.num_pairwise_bias_features + 1,
                self.num_hist_key_stats + self.num_token0_cust_features,
            )
        )

        self.main_static_rel_dim = NUM_MAIN_STATIC_REL_FEATURES if self.span_replenishment_enabled else 0
        self.main_span_extra_dim = (
            1 + NUM_MAIN_SPAN_REL_FEATURES + (0 if self.esmm_order_gate else NUM_CUST_SPAN_FEATURES)
            if self.span_replenishment_enabled
            else 0
        )
        if self.span_replenishment_enabled:
            self.register_buffer("_span_one_hot_5d", torch.ones(NUM_SPANS_5, dtype=torch.bool))

        self.mlp_blocks = nn.ModuleList()
        prev = (
            self.d_model * 3
            + self.num_candidate_features
            + self.num_cust_mlp_features
            + self.main_static_rel_dim
            + self.main_span_extra_dim
        )
        for idx, width in enumerate(mlp_widths):
            dp = 0.25 if idx == 0 else (0.1 if idx == len(mlp_widths) - 1 else 0.2)
            self.mlp_blocks.append(
                nn.Sequential(nn.Linear(prev, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dp))
            )
            prev = width
        self.main_span_films: Optional[nn.ModuleList] = (
            nn.ModuleList([_StandalonePerSpanFiLM(NUM_SPANS_5, int(w)) for w in mlp_widths])
            if self.span_replenishment_enabled
            else None
        )
        self.main_span_out: Optional[_StandalonePerSpanLinearOut] = (
            _StandalonePerSpanLinearOut(NUM_SPANS_5, prev) if self.span_replenishment_enabled else None
        )
        self.main_head: Optional[nn.Linear] = nn.Linear(prev, 1) if not self.span_replenishment_enabled else None
        self.item_horizon_head: Optional[nn.Linear] = (
            nn.Linear(prev, self.num_item_future_horizons)
            if (self.num_item_future_horizons > 0 and not self.span_replenishment_enabled)
            else None
        )
        self.esmm_unseen_cust_indices: Tuple[int, ...] = tuple(
            i for i in (0, 1, 2) if i < self.num_customer_features
        )
        self.esmm_order_gate_head: Optional[nn.Module] = None
        self.esmm_unseen_gate_head: Optional[nn.Module] = None
        if self.esmm_order_gate:
            order_in_dim = (
                len(self.esmm_static_cust_indices)
                + 2
                + (NUM_CUST_SPAN_FEATURES if self.span_replenishment_enabled else 0)
                + 4
            )
            unseen_gate_in_dim = (
                len(self.esmm_unseen_cust_indices) + 4 + len(ESMM_UNSEEN_AFFINITY_INDICES) + 4
            )
            self.esmm_order_gate_head = _StandaloneESMMGateMLP(
                order_in_dim, hidden_dim=64, num_spans=self.num_esmm_spans, dropout=0.1, init_bias=0.0
            )
            self.esmm_unseen_gate_head = _StandaloneESMMGateMLP(
                unseen_gate_in_dim, hidden_dim=64, num_spans=self.num_esmm_spans, dropout=0.1, init_bias=-1.4
            )
        self.option_a_head = OptionAUnseenHead(
            d_model=self.d_model,
            mlp_widths=mlp_widths,
            num_item_future_horizons=self.num_item_future_horizons,
            num_cust_mlp_features=(0 if self.esmm_order_gate else self.num_cust_mlp_features),
            span_one_hot_enabled=self.span_replenishment_enabled,
            span_extra_features=(0 if self.esmm_order_gate else NUM_CUST_SPAN_FEATURES),
            static_extra_features=(NUM_OPTION_A_STATIC_REL_FEATURES if self.span_replenishment_enabled else 0),
        )

    def _compute_esmm_gates(
        self,
        *,
        customer_features: torch.Tensor,
        industry_id: torch.Tensor,
        sequence: torch.Tensor,
        attention_mask: torch.Tensor,
        seq_product_ids: torch.Tensor,
        candidate_features: torch.Tensor,
        candidate_mask: Optional[torch.Tensor],
        cond_main_1d: Optional[torch.Tensor],
        cond_main_h: Optional[torch.Tensor],
        cond_unseen_1d: Optional[torch.Tensor],
        cond_unseen_h: Optional[torch.Tensor],
        cust_span_feats: Optional[torch.Tensor] = None,
        item_span_feats: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.esmm_order_gate_head is not None and self.esmm_unseen_gate_head is not None
        b_size, c_slate, f_cand = candidate_features.shape
        seq_len = attention_mask.size(1)
        n_spans = self.num_esmm_spans
        dev = candidate_features.device

        elig = (
            candidate_mask.bool()
            if candidate_mask is not None
            else torch.ones((b_size, c_slate), dtype=torch.bool, device=dev)
        )
        seen_flag = candidate_features[..., 0] > 0.5
        seen_mask = seen_flag & elig
        unseen_mask = (~seen_flag) & elig

        seen_count = seen_mask.sum(dim=-1, keepdim=True).float()
        has_seen = seen_mask.any(dim=-1)
        seen_sku_count_norm = (torch.log1p(seen_count) / ESMM_SEEN_COUNT_LOG_CAP).clamp(0.0, 1.0)

        valid_seq = attention_mask.bool()
        n_valid = valid_seq.sum(dim=-1, keepdim=True).float()
        mean_hist_qty = torch.where(
            n_valid > 0.0,
            (sequence[..., 0].float() * valid_seq.float()).sum(dim=-1, keepdim=True) / n_valid.clamp_min(1.0),
            torch.zeros_like(n_valid),
        ).clamp(0.0, 1.0)

        pos_idx = torch.arange(seq_len, device=dev)
        strictly_prior = pos_idx[None, :] < pos_idx[:, None]
        same_pid = (
            (seq_product_ids[:, :, None] == seq_product_ids[:, None, :])
            & valid_seq[:, None, :]
            & strictly_prior[None, :, :]
        )
        first_occ = valid_seq & (~same_pid.any(dim=-1))
        hist_unique_ratio = torch.where(
            n_valid > 0.0,
            first_occ.sum(dim=-1, keepdim=True).float() / n_valid.clamp_min(1.0),
            torch.zeros_like(n_valid),
        ).clamp(0.0, 1.0)

        recent_mask = valid_seq & (pos_idx[None, :] >= (n_valid.long() - 8))
        recent_cnt = recent_mask.sum(dim=-1, keepdim=True).float()
        novelty = (1.0 - sequence[..., 7].float()).clamp(0.0, 1.0)
        recent_novelty_rate = torch.where(
            recent_cnt > 0.0,
            (novelty * recent_mask.float()).sum(dim=-1, keepdim=True) / recent_cnt.clamp_min(1.0),
            torch.zeros_like(recent_cnt),
        ).clamp(0.0, 1.0)

        profile_4 = torch.cat(
            [seen_sku_count_norm, mean_hist_qty, hist_unique_ratio, recent_novelty_rate], dim=-1
        )

        if f_cand > max(ESMM_UNSEEN_AFFINITY_INDICES):
            aff_cols = candidate_features[..., list(ESMM_UNSEEN_AFFINITY_INDICES)].float()
            aff_masked = torch.where(unseen_mask.unsqueeze(-1), aff_cols, torch.zeros_like(aff_cols))
            raw_aff_4 = aff_masked.max(dim=1).values.clamp(0.0, 1.0)
        else:
            raw_aff_4 = torch.zeros((b_size, len(ESMM_UNSEEN_AFFINITY_INDICES)), dtype=torch.float32, device=dev)

        if cond_main_1d is not None:
            m_list = [cond_main_1d.detach().float().unsqueeze(1)]
            if self.num_item_future_horizons > 0:
                if cond_main_h is not None:
                    m_list.append(cond_main_h.detach().float().permute(0, 2, 1))
                else:
                    m_list.append(
                        torch.full((b_size, self.num_item_future_horizons, c_slate), -40.0, dtype=torch.float32, device=dev)
                    )
            main_all_s = torch.cat(m_list, dim=1)
        else:
            main_all_s = torch.full((b_size, n_spans, c_slate), -40.0, dtype=torch.float32, device=dev)

        if cond_unseen_1d is not None:
            u_list = [cond_unseen_1d.detach().float().unsqueeze(1)]
            if self.num_item_future_horizons > 0:
                if cond_unseen_h is not None:
                    u_list.append(cond_unseen_h.detach().float().permute(0, 2, 1))
                else:
                    u_list.append(
                        torch.full((b_size, self.num_item_future_horizons, c_slate), -40.0, dtype=torch.float32, device=dev)
                    )
            unseen_all_s = torch.cat(u_list, dim=1)
        else:
            unseen_all_s = torch.full((b_size, n_spans, c_slate), -40.0, dtype=torch.float32, device=dev)

        p_m = torch.where(
            seen_mask[:, None, :],
            torch.sigmoid(main_all_s.clamp(-40.0, 40.0)),
            torch.zeros_like(main_all_s),
        )
        p_u = torch.where(
            unseen_mask[:, None, :],
            torch.sigmoid(unseen_all_s.clamp(-40.0, 40.0)),
            torch.zeros_like(unseen_all_s),
        )

        if self.span_replenishment_enabled and item_span_feats is not None:
            item_peak = item_span_feats[..., 0].detach().float().permute(0, 2, 1).clamp(0.0, 1.0)
            item_qty_z = item_span_feats[..., 1].detach().float().permute(0, 2, 1).clamp(-1.0, 1.0)
        elif f_cand >= 43:
            item_peak = candidate_features[..., 42].float().clamp(0.0, 1.0)[:, None, :]
            item_qty_z = candidate_features[..., 4].float().clamp(-1.0, 1.0)[:, None, :]
        else:
            item_peak = torch.zeros((b_size, 1, c_slate), dtype=torch.float32, device=dev)
            item_qty_z = torch.zeros((b_size, 1, c_slate), dtype=torch.float32, device=dev)

        weighted_due_count = (
            torch.log1p((p_m * item_peak).sum(dim=-1).clamp_min(0.0)) / ESMM_LOG_NORM_CAP
        ).clamp(0.0, 1.0)
        qty_due_sum = (p_m * item_qty_z).sum(dim=-1)
        weighted_qty_due = (
            torch.sign(qty_due_sum) * torch.log1p(qty_due_sum.abs()) / ESMM_LOG_NORM_CAP
        ).clamp(-1.0, 1.0)
        seen_prob_sum = (torch.log1p(p_m.sum(dim=-1).clamp_min(0.0)) / ESMM_LOG_NORM_CAP).clamp(0.0, 1.0)
        seen_prob_max = p_m.max(dim=-1).values.clamp(0.0, 1.0)
        unseen_prob_sum = (torch.log1p(p_u.sum(dim=-1).clamp_min(0.0)) / ESMM_LOG_NORM_CAP).clamp(0.0, 1.0)
        unseen_prob_max = p_u.max(dim=-1).values.clamp(0.0, 1.0)

        order_seen_summaries = torch.stack(
            [weighted_due_count, weighted_qty_due, seen_prob_sum, seen_prob_max], dim=-1
        )
        unseen_gate_summaries = torch.stack(
            [unseen_prob_sum, unseen_prob_max, seen_prob_sum, seen_prob_max], dim=-1
        )
        static_cust = (
            customer_features[:, list(self.esmm_static_cust_indices)].float()
            if len(self.esmm_static_cust_indices) != self.num_customer_features
            else customer_features.float()
        )
        order_base = torch.cat([static_cust, profile_4[:, :2]], dim=-1)
        order_parts = [order_base.unsqueeze(1).expand(-1, n_spans, -1)]
        if self.span_replenishment_enabled:
            if cust_span_feats is None:
                raise ValueError("cust_span_feats is required when span_replenishment_enabled=True.")
            order_parts.append(cust_span_feats.detach().float())
        order_parts.append(order_seen_summaries)
        order_in = torch.cat(order_parts, dim=-1).float()

        unseen_cust = customer_features[:, list(self.esmm_unseen_cust_indices)].float()
        unseen_base = torch.cat([unseen_cust, profile_4, raw_aff_4], dim=-1)
        unseen_in = torch.cat(
            [unseen_base.unsqueeze(1).expand(-1, n_spans, -1), unseen_gate_summaries], dim=-1
        ).float()

        ord_logits = self.esmm_order_gate_head(order_in).float()
        un_gate_logits = self.esmm_unseen_gate_head(unseen_in).float()
        return ord_logits, un_gate_logits, has_seen

    @torch.no_grad()
    def precompute_product_vectors(self, prod_inputs: Mapping[str, Any]) -> torch.Tensor:
        return self.product_tower(
            prod_inputs["text_embedding"].float(),
            prod_inputs["demand_features"].float(),
            prod_inputs["attr_ids"],
        )

    @torch.no_grad()
    def score_single(
        self,
        *,
        company_text_embedding: torch.Tensor,
        city_id: torch.Tensor,
        region_id: torch.Tensor,
        industry_id: torch.Tensor,
        customer_features: torch.Tensor,
        sequence: torch.Tensor,
        attention_mask: torch.Tensor,
        seq_product_ids: torch.Tensor,
        seq_purchase_dates: torch.Tensor,
        prediction_day: torch.Tensor,
        candidate_features: torch.Tensor,
        candidate_mask: torch.Tensor,
        v_bn: torch.Tensor,
        cust_span_feats: Optional[torch.Tensor] = None,
        item_repl_params: Optional[torch.Tensor] = None,
        bayes_logit_shift_1d: float = 0.0,
        return_esmm_order_logits: bool = False,
    ) -> Tuple[Any, ...]:
        b_size = company_text_embedding.size(0)
        seq_len = attention_mask.size(1)
        c_slate = candidate_features.size(1)

        elig_mask = candidate_mask.bool()
        seen_flag = candidate_features[..., 0] > 0.5
        seen_active = seen_flag & elig_mask
        unseen_active = (~seen_flag) & elig_mask

        item_span_feats: Optional[torch.Tensor] = None
        item_raw_e: Optional[torch.Tensor] = None
        if self.span_replenishment_enabled:
            if item_repl_params is None or cust_span_feats is None:
                raise ValueError("cust_span_feats and item_repl_params are required when span_replenishment_enabled=True.")
            item_span_feats, item_raw_e = _compute_item_span_feats_from_params_torch(
                item_repl_params, active_mask=seen_active
            )
            if candidate_features.size(-1) >= 43:
                col4 = item_span_feats[..., 0, 1:2].to(dtype=candidate_features.dtype)
                col42 = item_span_feats[..., 0, 2:3].to(dtype=candidate_features.dtype)
                cf_parts = [candidate_features[..., :4], col4, candidate_features[..., 5:42], col42]
                if candidate_features.size(-1) > 43:
                    cf_parts.append(candidate_features[..., 43:])
                candidate_features = torch.cat(cf_parts, dim=-1)
            if (not self.esmm_order_gate) and customer_features.size(-1) >= 11:
                c0 = cust_span_feats[:, 0, :].to(dtype=customer_features.dtype)
                cu_parts = [customer_features[:, :7], c0[:, 1:2], c0[:, 3:4], customer_features[:, 9:11]]
                if customer_features.size(-1) >= 14:
                    cu_parts.extend([customer_features[:, 11:12], c0[:, 0:1], c0[:, 2:3]])
                    if customer_features.size(-1) > 14:
                        cu_parts.append(customer_features[:, 14:])
                elif customer_features.size(-1) > 11:
                    cu_parts.append(customer_features[:, 11:])
                customer_features = torch.cat(cu_parts, dim=-1)

        token0_cust = (
            customer_features[:, list(self.token0_cust_indices)]
            if len(self.token0_cust_indices) != self.num_customer_features
            else customer_features
        )

        purchase_days = (seq_purchase_dates * DAYS_PER_YEAR).round()
        age_days = (prediction_day[:, None] - purchase_days).clamp_min(0)
        age = age_days / (age_days + 90.0)

        z_text = self.cust_text_proj(company_text_embedding)
        z_tab = self.cust_tab_proj(
            torch.cat(
                [
                    self.city_embedding(city_id),
                    self.region_embedding(region_id),
                    self.industry_embedding(industry_id),
                    token0_cust,
                ],
                dim=-1,
            )
        )
        t_0 = (self.token0_fusion(torch.cat([z_text, z_tab], dim=-1)) + self.type_embedding.weight[0]).unsqueeze(1)

        safe_seq_pids = torch.where(
            (seq_product_ids >= 0) & (seq_product_ids <= c_slate),
            seq_product_ids,
            torch.zeros_like(seq_product_ids),
        )
        v_padded = F.pad(v_bn, (0, 0, 1, 0))
        t_hist = F.embedding(safe_seq_pids, v_padded, padding_idx=0)
        t_hist = t_hist + self.pos_embedding[:, :seq_len, :] + self.type_embedding.weight[1]

        m_raw = torch.cat([t_0, t_hist], dim=1)
        k_mask = torch.zeros((b_size, seq_len + 1), dtype=torch.bool, device=attention_mask.device)
        k_mask[:, 1:] = attention_mask == 0
        memory = torch.nan_to_num(self.memory_encoder(m_raw, src_key_padding_mask=k_mask), nan=0.0)

        v_exp = v_bn.unsqueeze(0).expand(b_size, -1, -1)
        seq_clean = sequence.clone()
        seq_clean[..., HISTORY_AGE_INDEX] = age
        active_hist_stats = seq_clean[..., list(self.active_seq_stat_indices)]
        if self.span_replenishment_enabled and self.num_hist_extra_status > 0:
            assert item_span_feats is not None and item_raw_e is not None
            item_exp_0_60d = (torch.log1p(item_raw_e.sum(dim=-1)) / _LOG1P_10).clamp(0.0, 1.0)
            item_lapse_now = item_span_feats[..., 0, 2].float()
            item_due_now = item_span_feats[..., 0, 1].float()
            item_last10_now = (
                candidate_features[..., 43].float()
                if candidate_features.size(-1) >= 44
                else torch.zeros((b_size, c_slate), dtype=torch.float32, device=candidate_features.device)
            )
            item_cat_share_now = (
                candidate_features[..., 5].float()
                if candidate_features.size(-1) > 5
                else torch.zeros((b_size, c_slate), dtype=torch.float32, device=candidate_features.device)
            )
            bn_status_5 = torch.stack(
                [item_exp_0_60d, item_lapse_now, item_due_now, item_last10_now, item_cat_share_now], dim=-1
            )
            bn_status_pad = F.pad(bn_status_5, (0, 0, 1, 0))
            idx_g = safe_seq_pids.unsqueeze(-1).expand(-1, -1, NUM_HIST_SPAN_STATUS_FEATURES)
            hist_curr_5 = torch.gather(bn_status_pad, 1, idx_g) * (attention_mask > 0).unsqueeze(-1).float()
            active_hist_stats = torch.cat([active_hist_stats, hist_curr_5.to(dtype=active_hist_stats.dtype)], dim=-1)

        key_statistics = torch.cat(
            (
                F.pad(token0_cust[:, None, :], (self.num_hist_key_stats, 0)),
                F.pad(active_hist_stats, (0, self.num_token0_cust_features)),
            ),
            dim=1,
        )

        cand_bias_feats = candidate_features[..., : self.num_pairwise_bias_features]
        candidate_statistics = F.pad(cand_bias_feats, (1, 0), value=1.0)
        coefficients = candidate_statistics[:, None] @ self.statistics_attention_weights
        bias = coefficients @ key_statistics.transpose(-1, -2)[:, None]
        bias = bias.masked_fill(k_mask[:, None, None, :], -torch.inf)
        attention_bias = bias.reshape(b_size * self.num_heads, c_slate, memory.size(1)).to(v_exp.dtype)

        h_att, _ = self.cross_attention(
            query=v_exp,
            key=memory,
            value=memory,
            attn_mask=attention_bias,
            need_weights=False,
        )
        h_att = torch.nan_to_num(h_att, nan=0.0)

        cust_mlp_feats: Optional[torch.Tensor] = None
        if self.num_cust_mlp_features > 0:
            cust_mlp_feats = customer_features[:, list(self.cust_mlp_feature_indices)].unsqueeze(1).expand(-1, c_slate, -1)

        main_parts = [v_exp, h_att, v_exp * h_att, candidate_features]
        if cust_mlp_feats is not None:
            main_parts.append(cust_mlp_feats)
        if self.span_replenishment_enabled and self.main_static_rel_dim > 0:
            s_main_sim = (v_exp.float() * h_att.float()).sum(dim=-1) / math.sqrt(float(self.d_model))
            main_neural_2 = _compute_pool_z_and_gap_max(s_main_sim, seen_active).to(dtype=h_att.dtype)
            if candidate_features.size(-1) >= 44:
                l10 = torch.where(seen_active, candidate_features[..., 43].float().clamp_min(0.0), torch.zeros_like(s_main_sim))
                l10_max = l10.max(dim=1, keepdim=True).values
                l10_sum = l10.sum(dim=1, keepdim=True)
                l10_vs_max = torch.where(seen_active & (l10_max > 1e-6), (l10 / l10_max.clamp_min(1e-6)).clamp(0.0, 1.0), torch.zeros_like(l10))
                l10_share = torch.where(seen_active & (l10_sum > 1e-6), (l10 / l10_sum.clamp_min(1e-6)).clamp(0.0, 1.0), torch.zeros_like(l10))
                main_l10_2 = torch.stack([l10_vs_max, l10_share], dim=-1).to(dtype=h_att.dtype)
            else:
                main_l10_2 = torch.zeros((b_size, c_slate, 2), dtype=h_att.dtype, device=h_att.device)
            main_parts.extend([main_neural_2, main_l10_2])
        static_main = torch.cat(main_parts, dim=-1)

        main_mh_t: Optional[torch.Tensor] = None
        if self.span_replenishment_enabled:
            assert item_span_feats is not None and item_raw_e is not None and self.main_span_out is not None
            sum_e_h = item_raw_e.sum(dim=1, keepdim=True)
            max_e_h = item_raw_e.max(dim=1, keepdim=True).values
            item_exp_share_h = torch.where(sum_e_h > 1e-6, (item_raw_e / sum_e_h.clamp_min(1e-6)).clamp(0.0, 1.0), torch.zeros_like(item_raw_e))
            item_exp_vs_max_h = torch.where(max_e_h > 1e-6, (item_raw_e / max_e_h.clamp_min(1e-6)).clamp(0.0, 1.0), torch.zeros_like(item_raw_e))
            item_span_3 = torch.cat(
                [
                    item_span_feats[..., 0:1].to(dtype=static_main.dtype),
                    item_exp_share_h.unsqueeze(-1).to(dtype=static_main.dtype),
                    item_exp_vs_max_h.unsqueeze(-1).to(dtype=static_main.dtype),
                ],
                dim=-1,
            )
            c_sp_m = cust_span_feats.to(dtype=static_main.dtype) if (not self.esmm_order_gate and cust_span_feats is not None) else None
            hidden_s = _standalone_run_span_mlp(
                self.mlp_blocks, static_main, item_span_in=item_span_3, cust_span_in=c_sp_m, span_films=self.main_span_films
            )
            all_main_s = self.main_span_out(hidden_s)
            main_logits = all_main_s[..., 0].masked_fill(~candidate_mask, -torch.inf)
            if all_main_s.size(-1) > 1:
                main_mh_t = all_main_s[..., 1:].masked_fill(~candidate_mask.unsqueeze(-1), -torch.inf)
        else:
            hidden = static_main
            for block in self.mlp_blocks:
                hidden = block(hidden)
            assert self.main_head is not None
            main_logits = self.main_head(hidden).squeeze(-1).masked_fill(~candidate_mask, -torch.inf)
            if self.item_horizon_head is not None:
                main_mh_t = self.item_horizon_head(hidden).masked_fill(~candidate_mask.unsqueeze(-1), -torch.inf)

        unseen_logits, unseen_mh_t = self.option_a_head(
            v_exp,
            h_att,
            candidate_features,
            cust_mlp_feats=(cust_mlp_feats if self.option_a_head.num_cust_mlp_features > 0 else None),
            span_cust_feats=(cust_span_feats if (self.span_replenishment_enabled and not self.esmm_order_gate) else None),
            unseen_pool_mask=unseen_active,
        )
        unseen_logits = unseen_logits.masked_fill(~candidate_mask, -torch.inf)
        if unseen_mh_t is not None:
            unseen_mh_t = unseen_mh_t.masked_fill(~candidate_mask.unsqueeze(-1), -torch.inf)

        esmm_ord_eff_np: Optional[np.ndarray] = None
        if self.esmm_order_gate_head is not None:
            esmm_order_logits, esmm_any_unseen_logits, has_seen = self._compute_esmm_gates(
                customer_features=customer_features,
                industry_id=industry_id,
                sequence=sequence,
                attention_mask=attention_mask,
                seq_product_ids=safe_seq_pids,
                candidate_features=candidate_features,
                candidate_mask=candidate_mask,
                cond_main_1d=main_logits,
                cond_main_h=main_mh_t,
                cond_unseen_1d=unseen_logits,
                cond_unseen_h=unseen_mh_t,
                cust_span_feats=cust_span_feats,
                item_span_feats=item_span_feats,
            )
            shift_1d = float(bayes_logit_shift_1d)
            ord_1d = esmm_order_logits[:, 0:1] + shift_1d
            un_gate_1d = esmm_any_unseen_logits[:, 0:1]
            ord_h = esmm_order_logits[:, 1:].unsqueeze(1) if self.num_item_future_horizons > 0 else None
            un_gate_h = esmm_any_unseen_logits[:, 1:].unsqueeze(1) if self.num_item_future_horizons > 0 else None
            ord_eff = esmm_order_logits.clone()
            ord_eff[:, 0:1] = ord_1d
            esmm_ord_eff_np = ord_eff.squeeze(0).cpu().numpy()

            main_joint_1d = combine_esmm_logits(ord_1d, main_logits)
            main_logits = torch.where(has_seen[:, None], main_joint_1d, main_logits.float()).masked_fill(
                ~candidate_mask, -torch.inf
            )
            if main_mh_t is not None and ord_h is not None:
                main_mh_t = combine_esmm_logits(ord_h, main_mh_t).masked_fill(~candidate_mask.unsqueeze(-1), -torch.inf)
            unseen_joint_1d = combine_esmm_unseen_logits(
                ord_1d, un_gate_1d, unseen_logits, has_seen[:, None]
            )
            unseen_logits = torch.where(has_seen[:, None], unseen_joint_1d, unseen_logits).masked_fill(
                ~candidate_mask, -torch.inf
            )
            if unseen_mh_t is not None and ord_h is not None and un_gate_h is not None:
                unseen_mh_t = combine_esmm_unseen_logits(
                    ord_h, un_gate_h, unseen_mh_t, has_seen[:, None, None]
                ).masked_fill(~candidate_mask.unsqueeze(-1), -torch.inf)

        main_mh = main_mh_t.squeeze(0).cpu().numpy() if main_mh_t is not None else None
        unseen_mh = unseen_mh_t.squeeze(0).cpu().numpy() if unseen_mh_t is not None else None
        out = (
            main_logits.squeeze(0).cpu().numpy(),
            unseen_logits.squeeze(0).cpu().numpy(),
            main_mh,
            unseen_mh,
        )
        if return_esmm_order_logits:
            return (*out, esmm_ord_eff_np)
        return out


# ---------------------------------------------------------------------------
# Live Inference Engine
# ---------------------------------------------------------------------------

def _extract_drivers_uk(f_row: np.ndarray, *, is_new_candidate: bool) -> List[str]:
    out: List[str] = []
    if f_row[DRIVER_IDX["has_bought_base_sku"]] > 0.5:
        n_ord = max(1, int(round(math.expm1(float(f_row[DRIVER_IDX["user_base_sku_order_count_norm"]]) * math.log1p(50.0)))))
        days = int(round(math.expm1(float(f_row[DRIVER_IDX["days_since_last_base_sku_buy_norm"]]) * math.log1p(365.0))))
        out.append(f"Купував {n_ord}x · {days}д тому")
        urg = float(f_row[DRIVER_IDX["base_sku_urgency"]]) * 5.0
        if urg >= 0.6:
            out.append(f"Індекс циклу {urg:.1f}x")
    else:
        cf_rec = float(f_row[DRIVER_IDX["full_cf_recency_weighted"]])
        cf_cos = float(f_row[DRIVER_IDX["full_cf_cosine"]])
        if cf_rec > 0.08:
            out.append(f"Схожі клієнти {cf_rec:.2f}")
        elif cf_cos > 0.08:
            out.append(f"CF схожість {cf_cos:.2f}")

    if f_row[DRIVER_IDX["base_name_recent3_lift"]] > 0.15:
        out.append(f"Зв'язка +{float(f_row[DRIVER_IDX['base_name_recent3_lift']]):.2f}")
    if f_row[DRIVER_IDX["mgr_base_name_share_30d"]] > 0.02:
        out.append(f"Менеджер 30д {100.0 * float(f_row[DRIVER_IDX['mgr_base_name_share_30d']]):.1f}%")
    elif f_row[DRIVER_IDX["mgr_industry_base_name_share_90d"]] > 0.02:
        out.append(f"МенxГалузь {100.0 * float(f_row[DRIVER_IDX['mgr_industry_base_name_share_90d']]):.1f}%")
    elif f_row[DRIVER_IDX["mgr_base_name_share_90d"]] > 0.02:
        out.append(f"Менеджер 90д {100.0 * float(f_row[DRIVER_IDX['mgr_base_name_share_90d']]):.1f}%")
    if f_row[DRIVER_IDX["region_base_name_share_90d"]] > 0.025 and is_new_candidate:
        out.append(f"Регіон 90д {100.0 * float(f_row[DRIVER_IDX['region_base_name_share_90d']]):.1f}%")
    if f_row[DRIVER_IDX["base_name_industry_affinity"]] > 0.03:
        out.append(f"Галузь {100.0 * float(f_row[DRIVER_IDX['base_name_industry_affinity']]):.1f}%")
    if f_row[DRIVER_IDX["app_matches_company_equipment"]] > 0.5:
        out.append("Збіг техніки")
    if f_row[DRIVER_IDX["user_viscosity_order_share"]] > 0.0 and is_new_candidate:
        out.append(f"В'язкість {100.0 * float(f_row[DRIVER_IDX['user_viscosity_order_share']]):.0f}%")
    return out[:4]


class LiveTestInferenceEngine:
    def __init__(self, *, checkpoint_path: Path, data_dir: Optional[Path] = None, bundle_path: Optional[Path] = None):
        t0 = time.perf_counter()
        self.lock = threading.Lock()
        self.dev = torch.device("cpu")
        self.checkpoint_path = Path(checkpoint_path)

        if data_dir is not None and (Path(data_dir) / "test_live_meta.pt").is_file():
            dd = Path(data_dir)
            print(f"[live-demo] Loading full held-out cache from {dd}...", flush=True)
            self.payload = torch.load(dd / "test_live_meta.pt", map_location="cpu", weights_only=False)
            self.cand42_source = np.load(dd / "test_cand_42.npy", mmap_mode="r")
            self.storage_mode = "full_memmap"
        elif bundle_path is not None and Path(bundle_path).is_file():
            bp = Path(bundle_path)
            print(f"[live-demo] Loading compressed portable bundle from {bp}...", flush=True)
            with gzip.open(bp, "rb") as gz:
                self.payload = torch.load(gz, map_location="cpu", weights_only=False)
            self.cand42_source = self.payload["cand_42_embedded"].numpy()
            self.storage_mode = "portable_bundle"
        else:
            raise FileNotFoundError(
                f"Neither full live cache ({data_dir}) nor portable bundle ({bundle_path}) found."
            )

        self.meta: Dict[str, Any] = dict(self.payload["meta"])
        self.n_cases = int(self.meta["num_cases"])
        self.n_bn = int(self.meta["num_formulations"])
        self.n_skus = int(self.meta["num_skus"])
        self.cal_a = float(self.meta["calibration"]["a"])
        self.cal_b = float(self.meta["calibration"]["b"])
        self.checkpoint_sha256 = _sha256_file(self.checkpoint_path)
        expected_ckpt_sha = self.meta.get("checkpoint_sha256")
        self.bundle_checkpoint_match = (expected_ckpt_sha is None) or (str(expected_ckpt_sha) == self.checkpoint_sha256)
        if not self.bundle_checkpoint_match:
            print(
                f"[live-demo] WARNING: Checkpoint SHA-256 ({self.checkpoint_sha256[:12]}...) does not match "
                f"bundle calibration checkpoint ({str(expected_ckpt_sha)[:12]}...); disabling bundle affine "
                "calibration (using identity a=1.0, b=0.0).",
                flush=True,
            )
            self.cal_a = 1.0
            self.cal_b = 0.0

        # Auto-detect checkpoint generation (42D/7D legacy vs 43D/11D+7MLP vs 44D/14D+10MLP vs +4 future item horizons)
        ck = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self._ck_gap_priors: Optional[Mapping[str, Any]] = (
            ck.get("gap_priors") if isinstance(ck, Mapping) and isinstance(ck.get("gap_priors"), Mapping) else None
        )
        raw_state = _strip_training_aux(ck["model_state_dict"])
        self.eff_arch = _infer_standalone_arch(raw_state, self.payload["arch"])
        self.model = StandaloneWave2BE2ERanker(self.eff_arch).to(self.dev)
        self.model.load_state_dict(raw_state, strict=True)
        self.model.eval()
        self.num_candidate_features = int(self.model.num_candidate_features)
        self.num_customer_features = int(self.model.num_customer_features)
        self.use_repeat_rich_44 = self.num_candidate_features == 44 and self.num_customer_features == 14
        self.use_timing_43 = self.num_candidate_features in (43, 44) and self.num_customer_features in (11, 14)
        self.has_multi_horizon = self.model.num_item_future_horizons >= len(ITEM_FUTURE_HORIZON_NAMES)
        self.esmm_order_gate = bool(self.model.esmm_order_gate)
        self.span_replenishment_enabled = bool(self.model.span_replenishment_enabled)
        self.bayes_logit_shift_1d = (
            float(ck.get("bayes_logit_shift_1d") or 0.0) if isinstance(ck, Mapping) else 0.0
        )
        self._cust_log_std_prior = float(
            (self._ck_gap_priors or {}).get("cust_log_std_prior", _DEFAULT_CUST_LOG_STD_PRIOR)
        )
        self._item_log_std_prior = float(
            (self._ck_gap_priors or {}).get("item_log_std_prior", _DEFAULT_ITEM_LOG_STD_PRIOR)
        )
        self.num_cust_mlp_features = int(self.model.num_cust_mlp_features)

        # Precompute product vectors via live ProductTower once at startup
        t_pt0 = time.perf_counter()
        self.v_bn = self.model.precompute_product_vectors(self.payload["prod_inputs"]).detach()
        self.product_tower_startup_ms = round(1000.0 * (time.perf_counter() - t_pt0), 2)

        # Build fast cohort index pools & search corpus
        flags = self.payload["flags"]
        tr_cp = flags["trained_cp"].astype(bool)
        fo = flags["first_observed"].astype(bool)
        hn = flags["has_new_ret"].astype(bool)
        self.cohorts: Dict[str, List[int]] = {
            "trained_cp": np.flatnonzero(tr_cp).tolist(),
            "unlearned": np.flatnonzero(~tr_cp).tolist(),
            "all": list(range(self.n_cases)),
            "first_observed": np.flatnonzero(fo).tolist(),
            "has_new_ret": np.flatnonzero(hn).tolist(),
        }
        bn_meta = self.payload["bn_meta"]
        companies = self.payload["companies"]
        cids = self.payload["customer_ids"]
        dates_s = self.payload["dates_str"]
        tgt_lists = self.payload["target_bn_lists"]
        self.search_blobs: List[str] = []
        for i in range(self.n_cases):
            cid = cids[i]
            comp = companies.get(cid, {})
            t_names = " ".join(bn_meta[b]["nm"] for b in tgt_lists[i][:4])
            blob = f"#{i} {cid} {dates_s[i]} {comp.get('nm', '')} {comp.get('ct', '')} {comp.get('rg', '')} {comp.get('ind', '')} {t_names}".lower()
            self.search_blobs.append(blob)

        # Pre-index live inference directory, latest case per customer, and replenishment gap priors
        self._init_live_indices()

        # Warm up PyTorch CPU kernels so live timings reflect steady-state latency
        for w_i in range(min(3, self.n_cases)):
            self.evaluate_case(w_i, mode="blended")

        print(
            f"[live-demo] Ready in {time.perf_counter() - t0:.2f}s | {self.n_cases:,} cases | "
            f"{len(self._company_directory):,} companies | cand={self.num_candidate_features}D cust={self.num_customer_features}D "
            f"mh={'5-horizon' if self.has_multi_horizon else '1d'} | ProductTower: {self.product_tower_startup_ms:.1f} ms",
            flush=True,
        )

    def _init_live_indices(self) -> None:
        p = self.payload
        pred_days = p["prediction_days"].long().numpy()
        self._latest_case_idx = int(np.argmax(pred_days)) if len(pred_days) > 0 else 0
        self._max_data_day = int(pred_days[self._latest_case_idx]) if len(pred_days) > 0 else 0
        self._max_data_date_str = (PURCHASE_ORIGIN + timedelta(days=self._max_data_day)).isoformat()

        cids = p["customer_ids"]
        case_order = np.argsort(pred_days, kind="stable")
        self._sorted_case_days = pred_days[case_order]
        self._sorted_case_idx = case_order.astype(np.int64)
        cust_case_pairs: Dict[str, List[Tuple[int, int]]] = {}
        self._cust_latest_case_idx: Dict[str, int] = {}
        for i, cid in enumerate(cids):
            d_v = int(pred_days[i])
            cust_case_pairs.setdefault(cid, []).append((d_v, i))
            prev = self._cust_latest_case_idx.get(cid)
            if prev is None or d_v >= int(pred_days[prev]):
                self._cust_latest_case_idx[cid] = i
        self._cust_case_days: Dict[str, np.ndarray] = {}
        self._cust_case_idx: Dict[str, np.ndarray] = {}
        for cid, pairs in cust_case_pairs.items():
            pairs.sort(key=lambda t: (t[0], t[1]))
            self._cust_case_days[cid] = np.asarray([t[0] for t in pairs], dtype=np.int64)
            self._cust_case_idx[cid] = np.asarray([t[1] for t in pairs], dtype=np.int64)

        # Compute company directory counts and STRICTLY pre-query causal gap priors:
        # 1. Prefer frozen train-only `gap_priors` stored inside the checkpoint (zero future leakage).
        # 2. Otherwise compute empirical priors strictly from purchases BEFORE `cutoff_day`
        #    (defaulting to the earliest evaluation case, and recomputing strictly `< query_day`
        #    for any historical request earlier than that cutoff).
        self._default_prior_cutoff_day = int(pred_days.min()) if len(pred_days) > 0 else 0
        self._fallback_prior_cache: Dict[int, Tuple[float, float, np.ndarray, np.ndarray]] = {}
        cust_ord_counts: Dict[str, int] = {}
        cust_last_day: Dict[str, int] = {}
        for cid, (h_days, _h_bns, _h_qtys) in p["cust_bn_hist"].items():
            if len(h_days) == 0:
                continue
            uniq_all = np.unique(h_days)
            cust_ord_counts[cid] = int(len(uniq_all))
            cust_last_day[cid] = int(uniq_all[-1])

        if (
            self._ck_gap_priors is not None
            and "product_median_gap_days" in self._ck_gap_priors
            and "product_std_gap_days" in self._ck_gap_priors
        ):
            self._has_ck_gap_priors = True
            self._fb_cust_med = float(self._ck_gap_priors.get("global_cust_median_gap_days", 30.0))
            self._fb_cust_std = float(self._ck_gap_priors.get("global_cust_std_gap_days", 15.0))
            self._bn_prior_med = np.asarray(self._ck_gap_priors["product_median_gap_days"], dtype=np.float32)
            self._bn_prior_std = np.asarray(self._ck_gap_priors["product_std_gap_days"], dtype=np.float32)
        else:
            self._has_ck_gap_priors = False
            self._fb_cust_med, self._fb_cust_std, self._bn_prior_med, self._bn_prior_std = (
                self._compute_fallback_priors_before(self._default_prior_cutoff_day)
            )

        # Build deduplicated company directory sorted by order volume descending
        directory: List[Dict[str, Any]] = []
        companies = p["companies"]
        seen_cids = set(companies.keys()) | set(self._cust_latest_case_idx.keys())
        for cid in seen_cids:
            comp = companies.get(cid, {"nm": cid, "ct": "—", "rg": "—", "ind": "—", "desc": "—"})
            n_ord = int(cust_ord_counts.get(cid, 0))
            ld = cust_last_day.get(cid)
            last_str = (PURCHASE_ORIGIN + timedelta(days=ld)).isoformat() if ld is not None else None
            nm = str(comp.get("nm", cid))
            ct = str(comp.get("ct", "—"))
            rg = str(comp.get("rg", "—"))
            ind = str(comp.get("ind", "—"))
            directory.append(
                {
                    "customer_id": cid,
                    "company_name": nm,
                    "city": ct,
                    "region": rg,
                    "industry": ind,
                    "total_orders": n_ord,
                    "last_order_date": last_str,
                    "_blob": f"{cid} {nm} {ct} {rg} {ind}".lower(),
                }
            )
        directory.sort(key=lambda r: (-r["total_orders"], r["company_name"]))
        self._company_directory = directory

    def _compute_fallback_priors_before(self, cutoff_day: int) -> Tuple[float, float, np.ndarray, np.ndarray]:
        """Compute empirical fallback gap priors strictly from purchases `< cutoff_day` (cached per cutoff)."""
        key = int(cutoff_day)
        cached = self._fallback_prior_cache.get(key)
        if cached is not None:
            return cached
        all_cust_gaps: List[float] = []
        prod_gaps: Dict[int, List[float]] = {}
        for _cid, (h_days, h_bns, _h_qtys) in self.payload["cust_bn_hist"].items():
            if len(h_days) == 0:
                continue
            stop_prior = int(h_days.searchsorted(key, side="left"))
            if stop_prior <= 0:
                continue
            sub_d = h_days[:stop_prior]
            sub_b = h_bns[:stop_prior]
            uniq_d = np.unique(sub_d)
            if len(uniq_d) >= 2:
                all_cust_gaps.extend(np.diff(uniq_d).astype(np.float64).tolist())
            by_bn: Dict[int, List[int]] = {}
            for d_v, b_v in zip(sub_d.tolist(), sub_b.tolist()):
                lst = by_bn.setdefault(int(b_v), [])
                if not lst or lst[-1] != int(d_v):
                    lst.append(int(d_v))
            for b_v, d_list in by_bn.items():
                if len(d_list) >= 2:
                    prod_gaps.setdefault(b_v, []).extend(np.diff(np.asarray(d_list, dtype=np.float64)).tolist())

        if all_cust_gaps:
            g_arr = np.asarray(all_cust_gaps, dtype=np.float64)
            fb_cust_med = float(max(1.0, float(np.median(g_arr))))
            fb_cust_std = _robust_gap_std(g_arr, fallback_std=15.0)
        else:
            fb_cust_med = 30.0
            fb_cust_std = 15.0

        bn_prior_med = np.full(self.n_bn, fb_cust_med, dtype=np.float32)
        bn_prior_std = np.full(self.n_bn, fb_cust_std, dtype=np.float32)
        for b_v, g_list in prod_gaps.items():
            if 0 <= b_v < self.n_bn and g_list:
                arr = np.asarray(g_list, dtype=np.float64)
                bn_prior_med[b_v] = float(max(1.0, float(np.median(arr))))
                bn_prior_std[b_v] = _robust_gap_std(arr, fallback_std=fb_cust_std)

        result = (fb_cust_med, fb_cust_std, bn_prior_med, bn_prior_std)
        self._fallback_prior_cache[key] = result
        return result

    def _resolve_priors_for_query(self, query_day: int) -> Tuple[float, float, np.ndarray, np.ndarray]:
        if not self._has_ck_gap_priors and int(query_day) < self._default_prior_cutoff_day:
            return self._compute_fallback_priors_before(int(query_day))
        return self._fb_cust_med, self._fb_cust_std, self._bn_prior_med, self._bn_prior_std

    def _compute_timing_and_waits(
        self, cid: str, query_day: int, allowed: Optional[np.ndarray] = None
    ) -> Tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Dict[str, Any],
        Dict[int, Dict[str, Any]],
        Dict[int, Tuple[int, float, int, float]],
        np.ndarray,
    ]:
        """Compute strictly causal customer/item timing, `cust_extra_3`, `item_last10`, & wait indicators `< query_day`."""
        fb_cust_med, fb_cust_std, bn_prior_med, bn_prior_std = self._resolve_priors_for_query(query_day)
        item_t2 = np.zeros((self.n_bn, 2), dtype=np.float32)
        item_last10 = np.zeros((self.n_bn,), dtype=np.float32)
        item_waits: Dict[int, Dict[str, Any]] = {}
        bn_live: Dict[int, Tuple[int, float, int, float]] = {}
        c_reg = 0.0
        max_peak = 0.0
        sum_peak = 0.0

        h_entry = self.payload["cust_bn_hist"].get(cid)
        if h_entry is not None:
            h_days, h_bns, h_qtys = h_entry
            stop = int(h_days.searchsorted(query_day, side="left"))
        else:
            h_days = h_bns = h_qtys = None
            stop = 0

        if stop > 0 and h_days is not None:
            sub_d = h_days[:stop]
            sub_b = h_bns[:stop]
            sub_q = h_qtys[:stop]
            uniq_d = np.unique(sub_d)
            prior_odays = uniq_d.tolist()
            cust_t4, cust_med, cust_std = _standalone_cust_timing(
                prior_odays, query_day, fallback_med=fb_cust_med, fallback_std=fb_cust_std
            )
            if cust_med is not None:
                c_reg = float(cust_med / (cust_med + max(3.0, cust_std)))
            last10_start = int(prior_odays[-10] if len(prior_odays) >= 10 else prior_odays[0])
            last10_denom = float(min(10, len(prior_odays)))
            cust_wait = _wait_indicator_uk(
                query_day=query_day,
                last_day=int(uniq_d[-1]),
                expected_cycle_days=cust_med,
                is_new_entity=False,
            )

            # Group daily quantity per base_name strictly < query_day
            bn_daily: Dict[int, Dict[int, float]] = {}
            for d_v, b_v, q_v in zip(sub_d.tolist(), sub_b.tolist(), sub_q.tolist()):
                bi = int(b_v)
                if 0 <= bi < self.n_bn:
                    dm = bn_daily.setdefault(bi, {})
                    dm[int(d_v)] = dm.get(int(d_v), 0.0) + max(0.0, float(q_v))

            for bi, dm in bn_daily.items():
                p_days = sorted(dm.keys())
                p_qtys = np.asarray([dm[d] for d in p_days], dtype=np.float64)
                due_z, peak, eff_cycle = _standalone_item_timing(
                    p_days,
                    p_qtys,
                    query_day,
                    prior_med=float(bn_prior_med[bi]),
                    prior_std=float(bn_prior_std[bi]),
                )
                item_t2[bi, 0] = float(due_z)
                item_t2[bi, 1] = float(peak)
                cnt_last10 = len(p_days) - bisect_left(p_days, last10_start)
                if cnt_last10 > 0:
                    item_last10[bi] = min(1.0, cnt_last10 / last10_denom)
                if allowed is None or bool(allowed[bi]):
                    if peak > max_peak:
                        max_peak = float(peak)
                    sum_peak += float(peak)
                delta_d = max(0, query_day - int(p_days[-1]))
                med_g = (
                    float(np.clip(np.median(np.diff(p_days)), 1.0, 365.0))
                    if len(p_days) >= 2
                    else float(bn_prior_med[bi])
                )
                bn_live[bi] = (len(p_days), float(p_qtys.sum()), delta_d, med_g)
                item_waits[bi] = _wait_indicator_uk(
                    query_day=query_day,
                    last_day=int(p_days[-1]),
                    expected_cycle_days=eff_cycle,
                    is_new_entity=False,
                )
        else:
            uniq_d = np.zeros(0, dtype=np.int64)
            cust_t4 = np.zeros(4, dtype=np.float32)
            cust_wait = _wait_indicator_uk(
                query_day=query_day, last_day=None, expected_cycle_days=None, is_new_entity=True
            )

        cust_extra_3 = np.asarray(
            [c_reg, max_peak, min(1.0, math.log1p(sum_peak) / _LOG1P_50)],
            dtype=np.float32,
        )
        return cust_t4, item_t2, cust_extra_3, item_last10, cust_wait, item_waits, bn_live, uniq_d

    def _compute_live_span_replenishment(
        self, cid: str, query_day: int, allowed: Optional[np.ndarray] = None
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.span_replenishment_enabled:
            return None, None
        fb_cust_med, _fb_cust_std, bn_prior_med, _bn_prior_std = self._resolve_priors_for_query(query_day)
        cust_span = np.zeros((NUM_SPANS_5, NUM_CUST_SPAN_FEATURES), dtype=np.float32)
        item_params = np.zeros((self.n_bn, 4), dtype=np.float32)
        h_entry = self.payload["cust_bn_hist"].get(cid)
        if h_entry is None:
            return torch.from_numpy(cust_span).unsqueeze(0), torch.from_numpy(item_params).unsqueeze(0)
        h_days, h_bns, h_qtys = h_entry
        stop = int(h_days.searchsorted(query_day, side="left"))
        if stop <= 0:
            return torch.from_numpy(cust_span).unsqueeze(0), torch.from_numpy(item_params).unsqueeze(0)

        sub_d = h_days[:stop]
        sub_b = h_bns[:stop]
        sub_q = h_qtys[:stop]
        uniq_d = np.unique(sub_d)
        c_age = float(max(0, int(query_day) - int(uniq_d[-1])))
        if len(uniq_d) >= 2:
            c_med, c_sigma_log = _ewma_log_mean_and_eb_sigma(np.diff(uniq_d.astype(np.float64)), self._cust_log_std_prior)
        else:
            c_med, c_sigma_log = max(1.0, float(fb_cust_med)), self._cust_log_std_prior
        c_exp_norm, c_due_z, _, c_lapse = _compute_span_raw_expected_and_due_z_scalar(c_age, c_med, c_sigma_log, ratio=1.0)
        cust_span[:, 0] = c_exp_norm.astype(np.float32)
        cust_span[:, 1] = c_due_z.astype(np.float32)
        cust_span[:, 3] = float(c_lapse)

        bn_daily: Dict[int, Dict[int, float]] = {}
        for d_v, b_v, q_v in zip(sub_d.tolist(), sub_b.tolist(), sub_q.tolist()):
            bi = int(b_v)
            if 0 <= bi < self.n_bn:
                dm = bn_daily.setdefault(bi, {})
                dm[int(d_v)] = dm.get(int(d_v), 0.0) + max(0.0, float(q_v))

        sum_item_raw = np.zeros((NUM_SPANS_5,), dtype=np.float64)
        for bi, dm in bn_daily.items():
            p_days = np.asarray(sorted(dm.keys()), dtype=np.int64)
            p_vols = np.asarray([dm[int(d)] for d in p_days], dtype=np.float64)
            i_age = float(max(0, int(query_day) - int(p_days[-1])))
            i_ratio = 1.0
            if len(p_days) == 1:
                i_med, i_sigma_log = max(1.0, float(bn_prior_med[bi])), self._item_log_std_prior
            else:
                i_med, i_sigma_log = _ewma_log_mean_and_eb_sigma(np.diff(p_days.astype(np.float64)), self._item_log_std_prior)
                last_v = float(p_vols[-1])
                prior_avg = _ewma_prior_avg_vol(p_vols[:-1])
                if prior_avg > 1e-6 and last_v > 1e-6:
                    i_ratio = min(4.0, max(0.25, last_v / prior_avg))
            item_params[bi, 0] = i_age
            item_params[bi, 1] = i_med
            item_params[bi, 2] = i_sigma_log
            item_params[bi, 3] = i_ratio
            if allowed is None or bool(allowed[bi]):
                _, _, i_raw_e, _ = _compute_span_raw_expected_and_due_z_scalar(i_age, i_med, i_sigma_log, ratio=i_ratio)
                sum_item_raw += i_raw_e
        cust_span[:, 2] = np.minimum(1.0, np.log1p(sum_item_raw) / _LOG1P_50).astype(np.float32)
        return torch.from_numpy(cust_span).unsqueeze(0), torch.from_numpy(item_params).unsqueeze(0)

    def _assemble_model_inputs(
        self,
        cand_42_np: np.ndarray,
        cust_7_np: np.ndarray,
        cust_t4: np.ndarray,
        item_t2: np.ndarray,
        cust_extra_3: Optional[np.ndarray] = None,
        item_last10: Optional[np.ndarray] = None,
        uniq_d: Optional[np.ndarray] = None,
        query_day: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        need_legacy_43_8 = (
            (self.num_candidate_features == 43 and not self.use_timing_43) or self.num_customer_features == 8
        )
        legacy_item_dd: Optional[np.ndarray] = None
        legacy_cust_dd: Optional[float] = None
        if need_legacy_43_8:
            if query_day is not None:
                fb_cust_med, _fb_cust_std, bn_prior_med, _bn_prior_std = self._resolve_priors_for_query(int(query_day))
            else:
                fb_cust_med, bn_prior_med = self._fb_cust_med, self._bn_prior_med
            legacy_item_dd, legacy_cust_dd_calc = _compute_legacy_due_delta_43_8(
                cand_42_np,
                uniq_d if uniq_d is not None else np.zeros(0, dtype=np.int64),
                int(query_day) if query_day is not None else 0,
                fb_cust_med,
                bn_prior_med,
            )
            legacy_cust_dd = legacy_cust_dd_calc if query_day is not None else float(cust_t4[0])

        if self.use_repeat_rich_44 and self.num_candidate_features == 44:
            cand_in = np.empty((self.n_bn, 44), dtype=np.float32)
            cand_in[:, :4] = cand_42_np[:, :4]
            cand_in[:, 4] = item_t2[:, 0]
            cand_in[:, 5:42] = cand_42_np[:, 5:42]
            cand_in[:, 42] = item_t2[:, 1]
            cand_in[:, 43] = item_last10 if item_last10 is not None else 0.0
        elif self.use_timing_43 and self.num_candidate_features == 43:
            cand_in = np.empty((self.n_bn, 43), dtype=np.float32)
            cand_in[:, :4] = cand_42_np[:, :4]
            cand_in[:, 4] = item_t2[:, 0]
            cand_in[:, 5:42] = cand_42_np[:, 5:42]
            cand_in[:, 42] = item_t2[:, 1]
        elif self.num_candidate_features == 43:
            # Legacy 43D/8D due-delta checkpoint: exact original cand_42 + append_item_due_delta_feature col 42
            cand_in = np.empty((self.n_bn, 43), dtype=np.float32)
            cand_in[:, :42] = cand_42_np
            cand_in[:, 42] = legacy_item_dd if legacy_item_dd is not None else item_t2[:, 0]
        else:
            cand_in = cand_42_np.astype(np.float32, copy=False)

        if self.num_customer_features == 14:
            ce3 = cust_extra_3 if cust_extra_3 is not None else np.zeros(3, dtype=np.float32)
            cust_in = np.concatenate([cust_7_np, cust_t4, ce3], axis=-1).astype(np.float32)
        elif self.num_customer_features == 11:
            cust_in = np.concatenate([cust_7_np, cust_t4], axis=-1).astype(np.float32)
        elif self.num_customer_features == 8:
            c_dd = np.asarray([legacy_cust_dd if legacy_cust_dd is not None else float(cust_t4[0])], dtype=np.float32)
            cust_in = np.concatenate([cust_7_np, c_dd], axis=-1).astype(np.float32)
        else:
            cust_in = cust_7_np.astype(np.float32, copy=False)
        return cand_in, cust_in

    def _build_live_sequence(self, cid: str, query_day: int, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sequence = np.zeros((1, seq_len, 9), dtype=np.float32)
        attn_mask = np.zeros((1, seq_len), dtype=np.int64)
        seq_bn_ids = np.zeros((1, seq_len), dtype=np.int64)
        seq_dates = np.zeros((1, seq_len), dtype=np.float32)

        h_entry = self.payload["cust_bn_hist"].get(cid)
        if h_entry is not None:
            h_days, h_bns, h_qtys = h_entry
            stop = int(h_days.searchsorted(query_day, side="left"))
            if stop > 0:
                start_keep = max(0, stop - seq_len)
                log_qty_cap = math.log1p(2000.0 if self.meta.get("volume_units") == "canonical_liters_kg_v2" else 60.0)
                log50 = math.log1p(50.0)
                bn_cnt: Dict[int, int] = {}
                bn_vol: Dict[int, float] = {}
                cum_vol = 0.0
                prev_day = int(h_days[0])
                last_day = int(h_days[stop - 1])
                for pos in range(stop):
                    d_i = int(h_days[pos])
                    b_i = int(h_bns[pos])
                    q_v = max(0.0, float(h_qtys[pos]))
                    prev_c = bn_cnt.get(b_i, 0)
                    bn_cnt[b_i] = prev_c + 1
                    bn_vol[b_i] = bn_vol.get(b_i, 0.0) + q_v
                    cum_vol += q_v
                    gap = max(0, d_i - prev_day) if pos > 0 else 0
                    prev_day = d_i
                    if pos >= start_keep:
                        slot = pos - start_keep
                        attn_mask[0, slot] = 1
                        seq_bn_ids[0, slot] = (b_i + 1) if 0 <= b_i < self.n_bn else 0
                        seq_dates[0, slot] = float(d_i) / DAYS_PER_YEAR
                        age_rel = max(0, last_day - d_i)
                        sequence[0, slot, 0] = min(1.0, math.log1p(q_v) / log_qty_cap)
                        sequence[0, slot, 1] = float(age_rel) / (float(age_rel) + 90.0)
                        sequence[0, slot, 2] = min(1.0, float(gap) / 365.0)
                        sequence[0, slot, 5] = min(1.0, math.log1p(prev_c) / log50)
                        sequence[0, slot, 6] = min(1.0, bn_vol[b_i] / max(cum_vol, 1e-6))
                        sequence[0, slot, 7] = 1.0 if prev_c > 0 else 0.0
                        sequence[0, slot, 8] = 1.0
        return (
            torch.from_numpy(sequence),
            torch.from_numpy(attn_mask),
            torch.from_numpy(seq_bn_ids),
            torch.from_numpy(seq_dates),
        )

    def _unpack_bool(self, packed_row: np.ndarray, length: int) -> np.ndarray:
        return np.unpackbits(packed_row)[:length].astype(bool)

    def _resolve_skus_causal(
        self, top_bns: Sequence[int], cid: str, query_day: int, sku_allowed: np.ndarray
    ) -> List[int]:
        sku_cnt: Counter[int] = Counter()
        sku_last: Dict[int, int] = {}
        cont_cnt: Counter[str] = Counter()
        sku_cont = self.payload["sku_cont"]
        entry = self.payload["cust_sku_hist"].get(cid)
        if entry is not None:
            days_arr, s_arr = entry
            stop = int(days_arr.searchsorted(query_day, side="left"))
            for pos in range(stop):
                s_i = int(s_arr[pos])
                if s_i >= 0:
                    sku_cnt[s_i] += 1
                    sku_last[s_i] = pos
                    if sku_cont[s_i]:
                        cont_cnt[sku_cont[s_i]] += 1
        dom_cont = cont_cnt.most_common(1)[0][0] if cont_cnt else ""
        bn_to_skus = self.payload["bn_to_sku_idxs"]
        sale_days = self.payload["sku_sale_days"]
        out: List[int] = []
        for b_i in top_bns:
            elig = [s_i for s_i in bn_to_skus[b_i] if sku_allowed[s_i]]
            if not elig:
                out.append(-1)
                continue
            if len(elig) == 1:
                out.append(elig[0])
                continue
            prior_m = [s_i for s_i in elig if sku_cnt[s_i] > 0]
            if prior_m:
                out.append(max(prior_m, key=lambda s_i: (sku_cnt[s_i], sku_last[s_i])))
                continue
            if dom_cont:
                cont_m = [s_i for s_i in elig if sku_cont[s_i] == dom_cont]
                if cont_m:
                    out.append(
                        max(cont_m, key=lambda s_i: int(sale_days[s_i].searchsorted(query_day, side="left")) if s_i in sale_days else 0)
                    )
                    continue
            out.append(
                max(elig, key=lambda s_i: int(sale_days[s_i].searchsorted(query_day, side="left")) if s_i in sale_days else 0)
            )
        return out

    def metadata_payload(self) -> Dict[str, Any]:
        return {
            **self.meta,
            "storage_mode": self.storage_mode,
            "product_tower_startup_ms": self.product_tower_startup_ms,
            "cohort_counts": {k: len(v) for k, v in self.cohorts.items()},
            "supports_live_inference": True,
            "has_multi_horizon": self.has_multi_horizon,
            "esmm_order_gate": self.esmm_order_gate,
            "span_replenishment_enabled": self.span_replenishment_enabled,
            "horizons": list(HORIZON_KEYS),
            "default_as_of_date": self._max_data_date_str,
            "total_companies": len(self._company_directory),
            "num_candidate_features": self.num_candidate_features,
            "num_customer_features": self.num_customer_features,
            "num_cust_mlp_features": self.num_cust_mlp_features,
            "runtime": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "device": "CPU (live PyTorch)",
                "cpu_threads": int(torch.get_num_threads()),
                "platform": platform.machine() or platform.system(),
            },
        }

    def search_companies(self, query: str = "", limit: int = 30) -> Dict[str, Any]:
        q = (query or "").strip().lower()
        lim = max(1, min(100, int(limit)))
        if not q:
            rows = self._company_directory[:lim]
            total = len(self._company_directory)
        else:
            hits = [r for r in self._company_directory if q in r["_blob"]]
            total = len(hits)
            rows = hits[:lim]
        return {
            "total": total,
            "companies": [{k: v for k, v in r.items() if k != "_blob"} for r in rows],
        }

    def search_cases(self, cohort: str = "trained_cp", query: str = "", limit: int = 2000) -> Dict[str, Any]:
        pool = self.cohorts.get(cohort, self.cohorts["all"])
        q = (query or "").strip().lower()
        if not q:
            return {"total": len(pool), "indices": pool[:limit]}
        if q.startswith("#") and q[1:].isdigit():
            target_id = int(q[1:])
            if 0 <= target_id < self.n_cases:
                return {"total": 1, "indices": [target_id]}
        if q.isdigit():
            target_id = int(q)
            if 0 <= target_id < self.n_cases:
                return {"total": 1, "indices": [target_id]}
        hits = [i for i in pool if q in self.search_blobs[i]]
        return {"total": len(hits), "indices": hits[:limit]}

    def live_infer(
        self,
        customer_id: str,
        *,
        as_of_date: Optional[str] = None,
        mode: str = "blended",
        sort_by: str = "1d",
        top_k: int = 20,
    ) -> Dict[str, Any]:
        cid = str(customer_id).strip()
        mode_clean = str(mode or "blended").strip().lower()
        if mode_clean not in ("blended", "pure_unseen", "repeat_only", "main_only"):
            mode_clean = "blended"
        sort_clean = str(sort_by or "1d").strip().lower()
        if sort_clean not in HORIZON_KEYS:
            sort_clean = "1d"
        k_lim = max(5, min(60, int(top_k)))

        if as_of_date:
            try:
                as_of_dt = dt_date.fromisoformat(str(as_of_date)[:10])
            except ValueError:
                as_of_dt = dt_date.today()
        else:
            as_of_dt = dt_date.fromisoformat(self._max_data_date_str)
        query_day = (as_of_dt - PURCHASE_ORIGIN).days

        with self.lock:
            p = self.payload
            t_f0 = time.perf_counter()
            # Strictly date-matched snapshots (`pred_day <= query_day`) so historical requests NEVER read future market/financial/eligibility data
            g_pos = int(np.searchsorted(self._sorted_case_days, query_day, side="right")) - 1
            has_global_snap = g_pos >= 0
            global_idx = int(self._sorted_case_idx[g_pos]) if has_global_snap else -1

            c_days = self._cust_case_days.get(cid)
            c_pos = int(np.searchsorted(c_days, query_day, side="right")) - 1 if c_days is not None else -1
            in_cases_at_date = c_pos >= 0
            cust_base_idx = int(self._cust_case_idx[cid][c_pos]) if in_cases_at_date else -1
            static_case_idx = self._cust_latest_case_idx.get(cid, -1)

            global_keep = {8, 18, 19, 20, 21, 22, 23}
            if in_cases_at_date:
                cand_42_np = np.asarray(self.cand42_source[cust_base_idx], dtype=np.float32).copy()
                if has_global_snap and global_idx != cust_base_idx:
                    g_cand = np.asarray(self.cand42_source[global_idx], dtype=np.float32)
                    for col_i in global_keep:
                        cand_42_np[:, col_i] = g_cand[:, col_i]
            elif has_global_snap:
                cand_42_np = np.asarray(self.cand42_source[global_idx], dtype=np.float32).copy()
                for col_i in range(42):
                    if col_i not in global_keep:
                        cand_42_np[:, col_i] = 0.0
            else:
                cand_42_np = np.zeros((self.n_bn, 42), dtype=np.float32)
            cand_42_np[:, 0:5] = 0.0
            cand_42_np[:, 3] = 1.0

            if has_global_snap:
                allowed = self._unpack_bool(p["allowed_bn_packed"][global_idx], self.n_bn)
                sku_allowed = self._unpack_bool(p["sku_allowed_packed"][global_idx], self.n_skus)
            else:
                # Pre-case date: derive strictly causal eligibility (< query_day) from sku_sale_days
                sale_days = p["sku_sale_days"]
                sku_allowed = np.zeros(self.n_skus, dtype=bool)
                for s_i, s_arr in sale_days.items():
                    if int(s_arr.searchsorted(query_day, side="left")) > 0:
                        sku_allowed[int(s_i)] = True
                allowed = np.zeros(self.n_bn, dtype=bool)
                for bn_i, s_idxs in enumerate(p["bn_to_sku_idxs"]):
                    if any(sku_allowed[int(si)] for si in s_idxs):
                        allowed[bn_i] = True

            cust_t4, item_t2, cust_extra_3, item_last10, cust_wait, item_waits, bn_live, uniq_d = (
                self._compute_timing_and_waits(cid, query_day, allowed=allowed)
            )
            unseen = np.ones(self.n_bn, dtype=bool)
            tot_qty = sum(v[1] for v in bn_live.values())
            log50 = math.log1p(50.0)
            log365 = math.log1p(365.0)
            for bi, (cnt, qty_s, delta_d, med_g) in bn_live.items():
                unseen[bi] = False
                cand_42_np[bi, 0] = 1.0
                cand_42_np[bi, 1] = min(1.0, math.log1p(cnt) / log50)
                cand_42_np[bi, 2] = min(1.0, qty_s / max(tot_qty, 1e-6))
                cand_42_np[bi, 3] = min(1.0, math.log1p(float(delta_d)) / log365)
                if cnt >= 2:
                    cand_42_np[bi, 4] = min(1.0, (float(delta_d) / max(1.0, med_g)) / 5.0)

            cust_7_np = p["cust_7"][cust_base_idx].float().numpy().copy() if in_cases_at_date else np.zeros(7, dtype=np.float32)
            if len(uniq_d) > 0:
                age_d = max(0, query_day - int(uniq_d[-1]))
                n30 = int((uniq_d >= (query_day - 30)).sum())
                n90 = int((uniq_d >= (query_day - 90)).sum())
                cust_7_np[0] = min(float(age_d) / 365.0, 1.0)
                cust_7_np[1] = min(1.0, math.log1p(n30) / math.log1p(1000.0))
                cust_7_np[2] = min(1.0, math.log1p(n90) / math.log1p(1000.0))
            else:
                cust_7_np[0] = 1.0
                cust_7_np[1] = 0.0
                cust_7_np[2] = 0.0

            cand_in, cust_in = self._assemble_model_inputs(
                cand_42_np,
                cust_7_np,
                cust_t4,
                item_t2,
                cust_extra_3,
                item_last10,
                uniq_d=uniq_d,
                query_day=query_day,
            )
            cust_span_t, item_repl_t = self._compute_live_span_replenishment(cid, query_day, allowed=allowed)
            seq, att_mask, seq_pids, seq_dates = self._build_live_sequence(cid, query_day, self.model.max_seq_len)

            if static_case_idx >= 0:
                t_idx = int(p["cust_text_idx"][static_case_idx].item())
                text_emb = p["cust_text_table"][t_idx : t_idx + 1].float()
                city_id = p["city_id"][static_case_idx : static_case_idx + 1].long()
                region_id = p["region_id"][static_case_idx : static_case_idx + 1].long()
                industry_id = p["industry_id"][static_case_idx : static_case_idx + 1].long()
            else:
                text_emb = torch.zeros((1, 1024), dtype=torch.float32)
                city_id = torch.zeros((1,), dtype=torch.long)
                region_id = torch.zeros((1,), dtype=torch.long)
                industry_id = torch.zeros((1,), dtype=torch.long)
            feat_ms = 1000.0 * (time.perf_counter() - t_f0)

            t_m0 = time.perf_counter()
            s_main, s_unseen, mh_main, mh_unseen, esmm_ord_logits = self.model.score_single(
                company_text_embedding=text_emb,
                city_id=city_id,
                region_id=region_id,
                industry_id=industry_id,
                customer_features=torch.from_numpy(cust_in).unsqueeze(0),
                sequence=seq,
                attention_mask=att_mask,
                seq_product_ids=seq_pids,
                seq_purchase_dates=seq_dates,
                prediction_day=torch.tensor([float(query_day)], dtype=torch.float32),
                candidate_features=torch.from_numpy(cand_in).unsqueeze(0),
                candidate_mask=torch.from_numpy(allowed).unsqueeze(0),
                v_bn=self.v_bn,
                cust_span_feats=cust_span_t,
                item_repl_params=item_repl_t,
                bayes_logit_shift_1d=self.bayes_logit_shift_1d,
                return_esmm_order_logits=True,
            )
            model_ms = 1000.0 * (time.perf_counter() - t_m0)

            use_legacy_affine = not self.use_timing_43
            a_cal, b_cal = (self.cal_a, self.cal_b) if use_legacy_affine else (1.0, 0.0)
            elig_unseen = allowed & unseen
            elig_repeat = allowed & (~unseen)

            if mode_clean == "pure_unseen":
                active_mask = elig_unseen
                scores_1d = np.where(elig_unseen, s_unseen, -np.inf)
            elif mode_clean == "repeat_only":
                active_mask = elig_repeat
                scores_1d = np.where(elig_repeat, s_main, -np.inf)
            elif mode_clean == "main_only":
                active_mask = allowed
                scores_1d = np.where(allowed, s_main, -np.inf)
            else:
                active_mask = allowed
                su_s = np.where(elig_unseen, a_cal * s_unseen + b_cal, 0.0)
                sm_s = np.where(allowed, s_main, 0.0)
                scores_1d = np.where(allowed, np.where(unseen, su_s, sm_s), -np.inf)

            probs_by_h: Dict[str, Optional[np.ndarray]] = {
                "1d": np.where(active_mask, 1.0 / (1.0 + np.exp(-np.clip(scores_1d, -20.0, 20.0))), 0.0)
            }
            scores_by_h: Dict[str, Optional[np.ndarray]] = {"1d": scores_1d}
            for h_i, h_name in enumerate(ITEM_FUTURE_HORIZON_NAMES):
                if mh_main is None:
                    probs_by_h[h_name] = None
                    scores_by_h[h_name] = None
                else:
                    sm_h = mh_main[:, h_i]
                    su_h = mh_unseen[:, h_i] if mh_unseen is not None else sm_h
                    if mode_clean == "pure_unseen":
                        sc_h = np.where(elig_unseen, su_h, -np.inf)
                    elif mode_clean == "repeat_only":
                        sc_h = np.where(elig_repeat, sm_h, -np.inf)
                    elif mode_clean == "main_only":
                        sc_h = np.where(allowed, sm_h, -np.inf)
                    else:
                        sc_h = np.where(allowed, np.where(unseen, su_h, sm_h), -np.inf)
                    scores_by_h[h_name] = sc_h
                    probs_by_h[h_name] = np.where(active_mask, 1.0 / (1.0 + np.exp(-np.clip(sc_h, -20.0, 20.0))), 0.0)

            sort_key = sort_clean if scores_by_h.get(sort_clean) is not None else "1d"
            sort_scores = scores_by_h[sort_key]
            assert sort_scores is not None
            order = np.argsort(-sort_scores, kind="mergesort")
            valid_count = int(active_mask.sum())
            top_bns = order[: min(k_lim, valid_count)].tolist()

            t_s0 = time.perf_counter()
            resolved_skus = self._resolve_skus_causal(top_bns, cid, query_day, sku_allowed)
            sku_ms = 1000.0 * (time.perf_counter() - t_s0)

            if self.esmm_order_gate and esmm_ord_logits is not None:
                readiness_disjoint = {
                    h: (
                        round(float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(esmm_ord_logits[h_i])))))), 4)
                        if h_i < int(esmm_ord_logits.shape[0])
                        else None
                    )
                    for h_i, h in enumerate(HORIZON_KEYS)
                }
            else:
                readiness_disjoint = {
                    h: (round(_noisy_or_any_buy(probs_by_h[h], allowed), 4) if probs_by_h[h] is not None else None)
                    for h in HORIZON_KEYS
                }
            readiness_cum = _cumulative_from_disjoint(readiness_disjoint)

            bn_meta = p["bn_meta"]
            sku_labels = p["sku_labels"]
            predictions = []
            for r0, bi in enumerate(top_bns):
                meta_b = bn_meta[bi]
                is_new_cand = bool(unseen[bi])
                p_disj: Dict[str, Optional[float]] = {
                    h: (round(float(probs_by_h[h][bi]), 4) if probs_by_h[h] is not None else None)
                    for h in HORIZON_KEYS
                }
                p_cum = _cumulative_from_disjoint(p_disj)
                wait_info = item_waits.get(
                    bi,
                    _wait_indicator_uk(
                        query_day=query_day, last_day=None, expected_cycle_days=None, is_new_entity=is_new_cand
                    ),
                )
                r_sku = resolved_skus[r0]
                predictions.append(
                    {
                        "rank": r0 + 1,
                        "bn": meta_b["nm"],
                        "br": meta_b["br"],
                        "cat": meta_b["cat"],
                        "sku": sku_labels[r_sku] if r_sku >= 0 else "—",
                        "is_repeat": not is_new_cand,
                        "wait": wait_info,
                        "probs_disjoint": p_disj,
                        "probs_cumulative": p_cum,
                        "drivers": _extract_drivers_uk(cand_42_np[bi], is_new_candidate=is_new_cand)[:3],
                    }
                )

            # Prior history strictly < query_day
            prior_hist = []
            h_entry = p["cust_bn_hist"].get(cid)
            if h_entry is not None:
                h_days, h_bns, h_qtys = h_entry
                stop = int(h_days.searchsorted(query_day, side="left"))
                if stop > 0:
                    start_show = max(0, stop - 15)
                    for pos in range(stop - 1, start_show - 1, -1):
                        dv = int(h_days[pos])
                        bi = int(h_bns[pos])
                        prior_hist.append(
                            {
                                "dt": (PURCHASE_ORIGIN + timedelta(days=dv)).isoformat(),
                                "ago": int(query_day - dv),
                                "bn": bn_meta[bi]["nm"],
                                "br": bn_meta[bi]["br"],
                                "q": round(float(h_qtys[pos]), 2),
                            }
                        )

            comp = p["companies"].get(cid, {"nm": cid, "ct": "—", "rg": "—", "ind": "—", "desc": "—"})
            fin = p["cust_fin"][cust_base_idx] if in_cases_at_date else torch.zeros(3)
            return {
                "customer_id": cid,
                "as_of_date": as_of_dt.isoformat(),
                "latest_data_date": self._max_data_date_str,
                "mode": mode_clean,
                "sort_by": sort_key,
                "has_multi_horizon": self.has_multi_horizon,
                "horizons": list(HORIZON_KEYS),
                "el": valid_count,
                "timings_ms": {
                    "feat": round(feat_ms, 2),
                    "model": round(model_ms, 2),
                    "sku": round(sku_ms, 2),
                    "total": round(feat_ms + model_ms + sku_ms, 2),
                },
                "customer_readiness": {
                    "wait": cust_wait,
                    "probs_disjoint": readiness_disjoint,
                    "probs_cumulative": readiness_cum,
                    "cumulative_method": "independent_window_approximation",
                    "smooth_no_weekday_cliffs": True,
                },
                "customer": {
                    "cid": cid,
                    "nm": comp["nm"],
                    "ct": comp["ct"],
                    "rg": comp["rg"],
                    "ind": comp["ind"],
                    "desc": comp["desc"],
                    "ord": int(len(uniq_d)),
                    "bns": int(len(bn_live)),
                    "gap": cust_wait["expected_cycle_days"],
                    "last": cust_wait["days_since_last"],
                    "prep": int(fin[0].item()),
                    "def": int(fin[1].item()),
                    "ovd": int(fin[2].item()),
                },
                "hist": prior_hist,
                "preds": predictions,
            }

    def evaluate_case(self, idx: int, *, mode: str = "blended") -> Dict[str, Any]:
        mode_clean = str(mode or "blended").strip().lower()
        if mode_clean not in ("blended", "pure_unseen", "repeat_only", "main_only"):
            mode_clean = "blended"
        i = max(0, min(self.n_cases - 1, int(idx)))

        with self.lock:
            p = self.payload
            cid = p["customer_ids"][i]
            dt_str = p["dates_str"][i]
            q_day = int(p["prediction_days"][i].item())

            # 1. Prepare tensors strictly < query_day
            t_f0 = time.perf_counter()
            cand_42_np = np.asarray(self.cand42_source[i], dtype=np.float32)
            allowed = self._unpack_bool(p["allowed_bn_packed"][i], self.n_bn)
            unseen = self._unpack_bool(p["unseen_bn_packed"][i], self.n_bn)
            t_idx = int(p["cust_text_idx"][i].item())
            text_emb = p["cust_text_table"][t_idx : t_idx + 1].float()
            city_id = p["city_id"][i : i + 1].long()
            region_id = p["region_id"][i : i + 1].long()
            industry_id = p["industry_id"][i : i + 1].long()
            cust_7_np = p["cust_7"][i].float().numpy()
            cust_t4, item_t2, cust_extra_3, item_last10, cust_wait, item_waits, _bn_live, _uniq_d = (
                self._compute_timing_and_waits(cid, q_day, allowed=allowed)
            )
            cand_in, cust_in = self._assemble_model_inputs(
                cand_42_np,
                cust_7_np,
                cust_t4,
                item_t2,
                cust_extra_3,
                item_last10,
                uniq_d=_uniq_d,
                query_day=q_day,
            )
            seq = p["sequence"][i : i + 1].float()
            att_mask = p["attention_mask"][i : i + 1].long()
            seq_pids = p["seq_product_ids"][i : i + 1].long()
            seq_dates = p["seq_purchase_dates"][i : i + 1].float()
            pred_day_t = p["prediction_days"][i : i + 1].float()
            cand_t = torch.from_numpy(cand_in).unsqueeze(0)
            cust_t = torch.from_numpy(cust_in).unsqueeze(0)
            allowed_t = torch.from_numpy(allowed).unsqueeze(0)
            cust_span_t, item_repl_t = self._compute_live_span_replenishment(cid, q_day, allowed=allowed)
            feat_ms = 1000.0 * (time.perf_counter() - t_f0)

            # 2. LIVE PyTorch forward pass over ALL products
            t_m0 = time.perf_counter()
            s_main, s_unseen, mh_main, mh_unseen, esmm_ord_logits = self.model.score_single(
                company_text_embedding=text_emb,
                city_id=city_id,
                region_id=region_id,
                industry_id=industry_id,
                customer_features=cust_t,
                sequence=seq,
                attention_mask=att_mask,
                seq_product_ids=seq_pids,
                seq_purchase_dates=seq_dates,
                prediction_day=pred_day_t,
                candidate_features=cand_t,
                candidate_mask=allowed_t,
                v_bn=self.v_bn,
                cust_span_feats=cust_span_t,
                item_repl_params=item_repl_t,
                bayes_logit_shift_1d=self.bayes_logit_shift_1d,
                return_esmm_order_logits=True,
            )
            model_ms = 1000.0 * (time.perf_counter() - t_m0)

            use_legacy_affine = not self.use_timing_43
            a_cal, b_cal = (self.cal_a, self.cal_b) if use_legacy_affine else (1.0, 0.0)
            elig_unseen = allowed & unseen
            elig_repeat = allowed & (~unseen)
            if mode_clean == "pure_unseen":
                active_mask = elig_unseen
                scores = np.where(elig_unseen, s_unseen, -np.inf)
            elif mode_clean == "repeat_only":
                active_mask = elig_repeat
                scores = np.where(elig_repeat, s_main, -np.inf)
            elif mode_clean == "main_only":
                active_mask = allowed
                scores = np.where(allowed, s_main, -np.inf)
            else:
                active_mask = allowed
                s_u_safe = np.where(elig_unseen, a_cal * s_unseen + b_cal, 0.0)
                s_m_safe = np.where(allowed, s_main, 0.0)
                scores = np.where(allowed, np.where(unseen, s_u_safe, s_m_safe), -np.inf)

            probs_by_h: Dict[str, Optional[np.ndarray]] = {
                "1d": np.where(active_mask, 1.0 / (1.0 + np.exp(-np.clip(scores, -20.0, 20.0))), 0.0)
            }
            for h_i, h_name in enumerate(ITEM_FUTURE_HORIZON_NAMES):
                if mh_main is None:
                    probs_by_h[h_name] = None
                else:
                    sm_h = mh_main[:, h_i]
                    su_h = mh_unseen[:, h_i] if mh_unseen is not None else sm_h
                    if mode_clean == "pure_unseen":
                        sc_h = np.where(elig_unseen, su_h, -np.inf)
                    elif mode_clean == "repeat_only":
                        sc_h = np.where(elig_repeat, sm_h, -np.inf)
                    elif mode_clean == "main_only":
                        sc_h = np.where(allowed, sm_h, -np.inf)
                    else:
                        sc_h = np.where(allowed, np.where(unseen, su_h, sm_h), -np.inf)
                    probs_by_h[h_name] = np.where(active_mask, 1.0 / (1.0 + np.exp(-np.clip(sc_h, -20.0, 20.0))), 0.0)

            order = np.argsort(-scores, kind="mergesort")
            valid_count = int(active_mask.sum())
            top10 = order[: min(10, valid_count)].tolist()
            rank_of_bn = {int(bn_i): pos + 1 for pos, bn_i in enumerate(order[:valid_count].tolist())}

            # 3. Live causal SKU pack-size resolution
            t_s0 = time.perf_counter()
            sku_allowed = self._unpack_bool(p["sku_allowed_packed"][i], self.n_skus)
            resolved_skus = self._resolve_skus_causal(top10, cid, q_day, sku_allowed)
            sku_ms = 1000.0 * (time.perf_counter() - t_s0)

            if self.esmm_order_gate and esmm_ord_logits is not None:
                readiness_disjoint = {
                    h: (
                        round(float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(esmm_ord_logits[h_i])))))), 4)
                        if h_i < int(esmm_ord_logits.shape[0])
                        else None
                    )
                    for h_i, h in enumerate(HORIZON_KEYS)
                }
            else:
                readiness_disjoint = {
                    h: (round(_noisy_or_any_buy(probs_by_h[h], allowed), 4) if probs_by_h[h] is not None else None)
                    for h in HORIZON_KEYS
                }
            readiness_cum = _cumulative_from_disjoint(readiness_disjoint)

            # 4. Assemble Top-10 predictions, ground truth, profile & strictly-prior history
            tgt_set = set(p["target_bn_lists"][i])
            new_set = set(p["new_target_bn_lists"][i])
            rep_set = tgt_set - new_set
            sku_tgt_set = set(p["sku_target_lists"][i])
            unmod_list = p["unmodeled_targets"][i]
            bn_meta = p["bn_meta"]
            sku_labels = p["sku_labels"]

            predictions = []
            rel_flags = []
            new_hits_10 = 0
            for r0, bn_i in enumerate(top10):
                meta_b = bn_meta[bn_i]
                is_new_cand = bool(unseen[bn_i])
                if mode_clean == "pure_unseen":
                    is_hit = bn_i in new_set
                elif mode_clean == "repeat_only":
                    is_hit = bn_i in rep_set
                else:
                    is_hit = bn_i in tgt_set
                is_new_hit = bn_i in new_set
                rel_flags.append(1.0 if is_hit else 0.0)
                if is_new_hit:
                    new_hits_10 += 1
                lv = float(scores[bn_i])
                prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, lv))))
                p_disj: Dict[str, Optional[float]] = {
                    h: (round(float(probs_by_h[h][bn_i]), 4) if probs_by_h[h] is not None else None)
                    for h in HORIZON_KEYS
                }
                p_cum = _cumulative_from_disjoint(p_disj)
                wait_info = item_waits.get(
                    bn_i,
                    _wait_indicator_uk(
                        query_day=q_day, last_day=None, expected_cycle_days=None, is_new_entity=is_new_cand
                    ),
                )
                r_sku = resolved_skus[r0]
                predictions.append(
                    {
                        "rank": r0 + 1,
                        "bn": meta_b["nm"],
                        "br": meta_b["br"],
                        "cat": meta_b["cat"],
                        "sku": sku_labels[r_sku] if r_sku >= 0 else "—",
                        "sku_hit": r_sku in sku_tgt_set,
                        "prob": round(prob, 4),
                        "logit": round(lv, 3),
                        "is_repeat": not is_new_cand,
                        "is_hit": is_hit,
                        "is_new_hit": is_new_hit,
                        "wait": wait_info,
                        "probs_disjoint": p_disj,
                        "probs_cumulative": p_cum,
                        "drivers": _extract_drivers_uk(cand_42_np[bn_i], is_new_candidate=is_new_cand),
                    }
                )

            gt_items = []
            for bn_i in p["target_bn_lists"][i]:
                meta_b = bn_meta[bn_i]
                rk = rank_of_bn.get(bn_i) if active_mask[bn_i] else None
                gt_items.append(
                    {
                        "bn": meta_b["nm"],
                        "br": meta_b["br"],
                        "cat": meta_b["cat"],
                        "is_new": bn_i in new_set,
                        "is_modeled": True,
                        "rank": rk,
                        "hit10": rk is not None and rk <= 10,
                    }
                )
            for unmod_bn, is_n in unmod_list:
                gt_items.append(
                    {
                        "bn": unmod_bn,
                        "br": "Новий запуск",
                        "cat": "Поза офлайн-каталогом",
                        "is_new": bool(is_n),
                        "is_modeled": False,
                        "rank": None,
                        "hit10": False,
                    }
                )
            gt_items.sort(key=lambda x: (x["rank"] is None, x["rank"] or 9999))

            extra_bn = len(unmod_list)
            extra_new = sum(1 for _, is_n in unmod_list if is_n)
            if mode_clean == "pure_unseen":
                n_pos = len(new_set) + extra_new
            elif mode_clean == "repeat_only":
                n_pos = len(rep_set) + (extra_bn - extra_new)
            else:
                n_pos = len(tgt_set) + extra_bn
            n_new_tot = len(new_set) + extra_new
            hits_10 = int(sum(rel_flags))
            disc = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))
            dcg = float(np.sum(np.array(rel_flags, dtype=np.float64) * disc[: len(rel_flags)]))
            idcg = float(np.sum(disc[: min(n_pos, 10)])) if n_pos > 0 else 1.0
            ndcg_10 = dcg / idcg if (n_pos > 0 and idcg > 0) else 0.0
            r10 = (hits_10 / n_pos) if n_pos > 0 else 0.0

            # Strictly-prior history stats (< query_day) via binary search
            prior_hist = []
            n_prior_ord = 0
            n_prior_bns = 0
            med_gap = None
            days_last = None
            h_entry = p["cust_bn_hist"].get(cid)
            if h_entry is not None:
                h_days, h_bns, h_qtys = h_entry
                stop = int(h_days.searchsorted(q_day, side="left"))
                if stop > 0:
                    sub_d = h_days[:stop]
                    sub_b = h_bns[:stop]
                    sub_q = h_qtys[:stop]
                    uniq_d = np.unique(sub_d)
                    n_prior_ord = int(len(uniq_d))
                    n_prior_bns = int(len(np.unique(sub_b)))
                    days_last = int(q_day - int(uniq_d[-1]))
                    if len(uniq_d) >= 2:
                        med_gap = round(float(np.median(np.diff(uniq_d))), 1)
                    start_show = max(0, stop - 15)
                    for pos in range(stop - 1, start_show - 1, -1):
                        dv = int(sub_d[pos])
                        bi = int(sub_b[pos])
                        prior_hist.append(
                            {
                                "dt": (PURCHASE_ORIGIN + timedelta(days=dv)).isoformat(),
                                "ago": int(q_day - dv),
                                "bn": bn_meta[bi]["nm"],
                                "br": bn_meta[bi]["br"],
                                "q": round(float(sub_q[pos]), 2),
                            }
                        )

            comp = p["companies"].get(cid, {"nm": cid, "ct": "—", "rg": "—", "ind": "—", "desc": "—"})
            fin = p["cust_fin"][i]
            flags = p["flags"]
            return {
                "id": i,
                "dt": dt_str,
                "mode": mode_clean,
                "has_multi_horizon": self.has_multi_horizon,
                "el": int(allowed.sum()),
                "elu": int(elig_unseen.sum()),
                "tr_c": int(flags["trained_c"][i]),
                "tr_p": int(flags["trained_p"][i]),
                "tr_cp": int(flags["trained_cp"][i]),
                "fo": int(flags["first_observed"][i]),
                "timings_ms": {
                    "feat": round(feat_ms, 2),
                    "model": round(model_ms, 2),
                    "sku": round(sku_ms, 2),
                    "total": round(feat_ms + model_ms + sku_ms, 2),
                },
                "customer_readiness": {
                    "wait": cust_wait,
                    "probs_disjoint": readiness_disjoint,
                    "probs_cumulative": readiness_cum,
                    "cumulative_method": "independent_window_approximation",
                    "smooth_no_weekday_cliffs": True,
                },
                "metrics": {
                    "r10": round(r10, 4),
                    "ndcg10": round(ndcg_10, 4),
                    "hits10": hits_10,
                    "targets": n_pos,
                    "new_hits10": new_hits_10,
                    "new_targets": n_new_tot,
                    "unmodeled_count": extra_bn,
                },
                "customer": {
                    "cid": cid,
                    "nm": comp["nm"],
                    "ct": comp["ct"],
                    "rg": comp["rg"],
                    "ind": comp["ind"],
                    "desc": comp["desc"],
                    "ord": n_prior_ord,
                    "bns": n_prior_bns,
                    "gap": med_gap,
                    "last": days_last,
                    "prep": int(fin[0].item()),
                    "def": int(fin[1].item()),
                    "ovd": int(fin[2].item()),
                },
                "hist": prior_hist,
                "preds": predictions,
                "gt": gt_items,
            }

    def run_live_benchmark(self, *, n_orders: int = 100, cohort: str = "trained_cp") -> Dict[str, Any]:
        pool = self.cohorts.get(cohort, self.cohorts["all"])
        n = max(10, min(500, int(n_orders), len(pool)))
        rng = random.Random()
        sample_ids = rng.sample(pool, n)

        model_ms_list: List[float] = []
        total_ms_list: List[float] = []
        r10_list: List[float] = []
        ndcg_list: List[float] = []
        new_hits = 0
        new_tgts = 0

        t_wall0 = time.perf_counter()
        for idx in sample_ids:
            res = self.evaluate_case(idx, mode="blended")
            model_ms_list.append(res["timings_ms"]["model"])
            total_ms_list.append(res["timings_ms"]["total"])
            if res["metrics"]["targets"] > 0:
                r10_list.append(res["metrics"]["r10"])
                ndcg_list.append(res["metrics"]["ndcg10"])
            new_hits += res["metrics"]["new_hits10"]
            new_tgts += res["metrics"]["new_targets"]
        wall_ms = 1000.0 * (time.perf_counter() - t_wall0)

        m_arr = np.array(model_ms_list, dtype=np.float64)
        t_arr = np.array(total_ms_list, dtype=np.float64)
        mean_m = float(m_arr.mean())
        mean_t = float(t_arr.mean())
        return {
            "cohort": cohort,
            "n_orders": n,
            "median_model_ms": round(float(np.median(m_arr)), 2),
            "p95_model_ms": round(float(np.percentile(m_arr, 95)), 2),
            "mean_model_ms": round(mean_m, 2),
            "median_total_ms": round(float(np.median(t_arr)), 2),
            "p95_total_ms": round(float(np.percentile(t_arr, 95)), 2),
            "throughput_model_rps": round(1000.0 / max(mean_m, 0.01), 1),
            "throughput_e2e_rps": round(1000.0 / max(mean_t, 0.01), 1),
            "wall_elapsed_ms": round(wall_ms, 1),
            "sample_recall_at_10": round(100.0 * float(np.mean(r10_list)) if r10_list else 0.0, 2),
            "sample_ndcg_at_10": round(100.0 * float(np.mean(ndcg_list)) if ndcg_list else 0.0, 2),
            "sample_new_hits": int(new_hits),
            "sample_new_targets": int(new_tgts),
            "torch_version": torch.__version__,
            "cpu_threads": int(torch.get_num_threads()),
        }


# ---------------------------------------------------------------------------
# Restrained Enterprise B2B Ukrainian UI (Monochrome Light, Zero Emojis)
# ---------------------------------------------------------------------------

LIVE_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="uk">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Прогнозування попиту B2B — Аналітична система</title>
<style>
  :root {
    --bg: #f7f8fa;
    --surface: #ffffff;
    --surface-sub: #f1f3f5;
    --border: #d5dbe2;
    --border-light: #e6eaef;
    --text: #111827;
    --text-2: #374151;
    --muted: #6b7280;
    --accent: #1e293b;
    --accent-hover: #0f172a;
    --ok-ink: #166534;
    --ok-bg: #eef5f0;
    --ok-bar: #15803d;
    --warn-ink: #9a3412;
    --warn-bg: #faf2ed;
    --warn-bar: #b45309;
    --neutral-bg: #f3f4f6;
    --radius: 6px;
    --radius-sm: 4px;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, Arial, sans-serif;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 13px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }
  .wrap { max-width: 1440px; margin: 0 auto; padding: 16px 20px 36px; display: flex; flex-direction: column; gap: 14px; }

  /* Header & Tabs */
  .topbar {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px 18px 0;
  }
  .topbar-row {
    display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 12px;
    padding-bottom: 12px;
  }
  .brand-title { font-size: 16px; font-weight: 700; letter-spacing: -0.015em; color: var(--text); display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .sys-tag {
    font-family: var(--mono); font-size: 10.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;
    padding: 2px 7px; border-radius: 3px; background: var(--surface-sub); color: var(--text-2); border: 1px solid var(--border);
  }
  .brand-sub { font-size: 12px; color: var(--muted); margin-top: 3px; font-variant-numeric: tabular-nums; }
  .top-links { display: flex; align-items: center; gap: 8px; }
  .doc-link {
    text-decoration: none; font-size: 12px; font-weight: 500; color: var(--text-2);
    padding: 5px 10px; border-radius: var(--radius-sm); border: 1px solid var(--border); background: var(--surface);
  }
  .doc-link:hover { border-color: var(--accent); color: var(--text); }

  .tabs { display: flex; gap: 20px; border-top: 1px solid var(--border-light); }
  .tab-btn {
    background: none; border: none; border-bottom: 2px solid transparent; padding: 10px 2px 9px;
    font-family: var(--sans); font-size: 13px; font-weight: 600; color: var(--muted); cursor: pointer;
    margin-bottom: -1px;
  }
  .tab-btn:hover { color: var(--text); }
  .tab-btn.active { color: var(--text); border-bottom-color: var(--accent); }

  /* Controls Toolbar */
  .toolbar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 10px 14px;
  }
  .field-group { display: flex; align-items: center; gap: 6px; }
  .field-lbl { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); white-space: nowrap; }
  select, input[type="text"], input[type="date"], button.btn {
    font-family: var(--sans); font-size: 12.5px; height: 32px;
    border-radius: var(--radius-sm); border: 1px solid var(--border);
    background: var(--surface); color: var(--text); padding: 0 10px;
  }
  select:focus, input:focus { outline: none; border-color: var(--accent); }
  input[type="date"] { font-family: var(--mono); font-size: 12px; }
  button.btn { cursor: pointer; font-weight: 600; background: var(--surface); white-space: nowrap; }
  button.btn:hover:not(:disabled) { border-color: var(--accent); background: var(--surface-sub); }
  button.btn:disabled { opacity: 0.5; cursor: wait; }
  button.btn.primary { background: var(--accent); color: #ffffff; border-color: var(--accent); }
  button.btn.primary:hover:not(:disabled) { background: var(--accent-hover); border-color: var(--accent-hover); }

  .seg-toggle { display: inline-flex; border: 1px solid var(--border); border-radius: var(--radius-sm); overflow: hidden; height: 32px; }
  .seg-toggle button {
    border: none; background: var(--surface); color: var(--muted); font-family: var(--sans); font-size: 12px; font-weight: 600;
    padding: 0 10px; cursor: pointer;
  }
  .seg-toggle button + button { border-left: 1px solid var(--border); }
  .seg-toggle button.active { background: var(--accent); color: #ffffff; }

  /* Company Autocomplete */
  .combo-wrap { position: relative; min-width: 280px; flex: 1 1 280px; }
  .combo-wrap input { width: 100%; }
  .combo-list {
    display: none; position: absolute; top: 35px; left: 0; right: 0; z-index: 40;
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-sm);
    max-height: 300px; overflow-y: auto; box-shadow: 0 6px 18px rgba(17, 24, 39, 0.08);
  }
  .combo-list.open { display: block; }
  .combo-item {
    padding: 7px 10px; border-bottom: 1px solid var(--border-light); cursor: pointer;
    display: flex; justify-content: space-between; align-items: baseline; gap: 10px;
  }
  .combo-item:last-child { border-bottom: none; }
  .combo-item:hover { background: var(--surface-sub); }
  .combo-nm { font-weight: 600; color: var(--text); font-size: 12.5px; }
  .combo-meta { font-size: 11px; color: var(--muted); margin-top: 1px; }
  .combo-cnt { font-family: var(--mono); font-size: 11px; color: var(--text-2); white-space: nowrap; }

  /* Notice Banner */
  .notice {
    display: none; background: var(--surface); border: 1px solid var(--border); border-left: 3px solid var(--warn-bar);
    border-radius: var(--radius-sm); padding: 9px 12px; font-size: 12px; color: var(--text-2);
  }
  .notice.info { border-left-color: var(--accent); }

  /* KPI Strip */
  .kpi-strip { display: grid; gap: 10px; }
  .kpi-strip.cols-6 { grid-template-columns: 1.55fr repeat(5, 1fr); }
  .kpi-strip.cols-3 { grid-template-columns: repeat(3, 1fr); }
  .kpi {
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 11px 14px;
  }
  .kpi .lbl { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); font-weight: 600; }
  .kpi .num { font-size: 20px; font-weight: 700; font-family: var(--mono); font-variant-numeric: tabular-nums; margin-top: 4px; color: var(--text); }
  .kpi .sub { font-size: 11.5px; color: var(--muted); margin-top: 3px; font-variant-numeric: tabular-nums; }
  .kpi.status-due { border-left: 3px solid var(--ok-bar); }
  .kpi.status-overdue { border-left: 3px solid var(--warn-bar); }

  /* Cards & Grid */
  .grid-main { display: grid; grid-template-columns: 1.75fr 1fr; gap: 14px; align-items: start; }
  .col-stack { display: flex; flex-direction: column; gap: 14px; }
  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    overflow: hidden;
  }
  .card-hdr {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px;
    padding: 10px 14px; background: var(--surface-sub); border-bottom: 1px solid var(--border);
  }
  .card-title { font-size: 12.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--text); }
  .card-body { padding: 12px 14px; display: flex; flex-direction: column; gap: 12px; }

  /* Tags (sharp rectangular, zero candy pills) */
  .tag {
    display: inline-block; font-size: 10.5px; font-weight: 600; letter-spacing: 0.02em;
    padding: 2px 6px; border-radius: 3px; border: 1px solid var(--border);
    background: var(--neutral-bg); color: var(--text-2); white-space: nowrap;
  }
  .tag.ok { background: var(--ok-bg); border-color: #c6dfc9; color: var(--ok-ink); }
  .tag.warn { background: var(--warn-bg); border-color: #e9cfc0; color: var(--warn-ink); }
  .tag.dark { background: var(--accent); border-color: var(--accent); color: #ffffff; }
  .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }

  /* Tables */
  .tbl-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th {
    text-align: left; font-size: 10.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em;
    color: var(--muted); padding: 8px 10px; background: var(--surface-sub); border-bottom: 1px solid var(--border);
    white-space: nowrap;
  }
  th.num-col, td.num-col { text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; }
  th.sort-active { color: var(--text); border-bottom: 2px solid var(--accent); }
  td { padding: 8px 10px; border-bottom: 1px solid var(--border-light); vertical-align: top; }
  tbody tr:hover { background: #fafbfc; }
  tbody tr:last-child td { border-bottom: none; }
  tr.row-hit td:first-child { border-left: 3px solid var(--ok-bar); }
  tr.row-newhit td:first-child { border-left: 3px solid var(--warn-bar); }

  .rank-col { font-family: var(--mono); font-weight: 600; color: var(--muted); width: 34px; }
  .prod-nm { font-weight: 600; color: var(--text); }
  .prod-sub { font-size: 11px; color: var(--muted); margin-top: 1px; }
  .drivers { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 4px; }
  .drv {
    font-size: 10.5px; font-family: var(--mono); padding: 1px 5px; border-radius: 3px;
    background: var(--surface-sub); border: 1px solid var(--border-light); color: var(--text-2);
  }
  .prob-cell { font-weight: 600; color: var(--text); white-space: nowrap; }
  .prob-muted { color: var(--muted); font-weight: 400; }
  .prob-bar { height: 3px; width: 46px; background: var(--border-light); margin-left: auto; margin-top: 3px; }
  .prob-fill { height: 100%; background: var(--accent); }
  .wait-sub { font-size: 10.5px; color: var(--muted); font-family: var(--mono); margin-top: 2px; white-space: nowrap; }

  /* Ground truth & profile */
  .gt-list { display: flex; flex-direction: column; border-top: 1px solid var(--border-light); }
  .gt-row {
    display: flex; justify-content: space-between; align-items: center; gap: 10px;
    padding: 8px 14px; border-bottom: 1px solid var(--border-light);
  }
  .gt-row:last-child { border-bottom: none; }
  .gt-row.hit { border-left: 3px solid var(--ok-bar); }
  .gt-row.newhit { border-left: 3px solid var(--warn-bar); }

  .stat-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .stat-box { background: var(--bg); border: 1px solid var(--border-light); border-radius: var(--radius-sm); padding: 8px 10px; }
  .stat-box .k { font-size: 10.5px; color: var(--muted); }
  .stat-box .v { font-size: 13px; font-weight: 700; font-family: var(--mono); margin-top: 2px; color: var(--text); }
  .desc-box {
    font-size: 12px; color: var(--text-2); background: var(--bg);
    border: 1px solid var(--border-light); border-radius: var(--radius-sm); padding: 8px 10px;
  }
  .hist-scroll { max-height: 290px; overflow-y: auto; }

  .bench-card { display: none; background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); overflow: hidden; }
  .bench-grid { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; padding: 12px 14px; }
  .bench-item { background: var(--bg); border: 1px solid var(--border-light); border-radius: var(--radius-sm); padding: 8px 10px; }
  .bench-item .k { font-size: 10.5px; color: var(--muted); text-transform: uppercase; font-weight: 600; }
  .bench-item .v { font-size: 17px; font-weight: 700; font-family: var(--mono); margin-top: 2px; color: var(--text); }
  .bench-item .s { font-size: 11px; color: var(--muted); margin-top: 2px; }

  .pane { display: none; flex-direction: column; gap: 14px; }
  .pane.active { display: flex; }

  .footer {
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; font-size: 11.5px;
    color: var(--muted); padding: 10px 14px; background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  }
  @media (max-width: 1100px) {
    .grid-main, .kpi-strip.cols-6, .kpi-strip.cols-3, .bench-grid { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="topbar-row">
      <div>
        <div class="brand-title">
          <span>Прогнозування попиту та поповнення B2B</span>
          <span class="sys-tag" id="live-badge">PYTORCH CPU</span>
        </div>
        <div class="brand-sub" id="top-subtitle">Ініціалізація параметрів моделі...</div>
      </div>
      <div class="top-links">
        <a class="doc-link" id="nav-pres" href="PRESENTATION.html" style="display:none;">Презентація</a>
        <a class="doc-link" id="nav-doc" href="DOCUMENTATION.html" style="display:none;">Документація</a>
      </div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" id="tab-live" type="button">Живий прогноз</button>
      <button class="tab-btn" id="tab-hist" type="button">Перевірка на історії</button>
    </div>
  </div>

  <!-- ================================================================== -->
  <!-- PANE 1: LIVE INFERENCE                                             -->
  <!-- ================================================================== -->
  <div class="pane active" id="pane-live">
    <div class="toolbar">
      <div class="combo-wrap">
        <input type="text" id="live-company-input" autocomplete="off" placeholder="Пошук компанії за назвою, ID, містом або галуззю..." />
        <div class="combo-list" id="live-company-list"></div>
      </div>
      <div class="field-group">
        <span class="field-lbl">Дата</span>
        <input type="date" id="live-as-of" />
      </div>
      <select id="live-mode">
        <option value="blended">Усі продукти (Повтори + Нові)</option>
        <option value="repeat_only">Лише повторні</option>
        <option value="pure_unseen">Лише нові (Крос-продаж)</option>
        <option value="main_only">Основна голова</option>
      </select>
      <select id="live-sort">
        <option value="1d">Сорт.: 1д (Сьогодні)</option>
        <option value="1_7d">Сорт.: 1–7д</option>
        <option value="8_16d">Сорт.: 8–16д</option>
        <option value="17_30d">Сорт.: 17–30д</option>
        <option value="31_60d">Сорт.: 31–60д</option>
      </select>
      <div class="seg-toggle" id="live-prob-toggle">
        <button type="button" class="active" data-view="disjoint">По інтервалах</button>
        <button type="button" data-view="cumulative">Накопичувально</button>
      </div>
      <button class="btn primary" id="btn-live-compute" type="button">Розрахувати</button>
    </div>

    <div class="notice info" id="live-single-horizon-note">
      Завантажено одно-горизонтний чекпоїнт (прогноз на 1д). Майбутні інтервали 1–7д .. 31–60д відображаються як «—» до підключення багато-горизонтної моделі.
    </div>

    <div class="kpi-strip cols-6">
      <div class="kpi" id="live-kpi-wait">
        <div class="lbl">Цикл поповнення клієнта</div>
        <div class="num" id="live-wait-main" style="font-size:17px;">—</div>
        <div class="sub" id="live-wait-sub">—</div>
      </div>
      <div class="kpi">
        <div class="lbl" id="lh-lbl-0">Ймовірність 1д</div>
        <div class="num" id="lh-val-0">—</div>
        <div class="sub" id="lh-sub-0">Сьогодні (без зламів по днях тижня)</div>
      </div>
      <div class="kpi">
        <div class="lbl" id="lh-lbl-1">Інтервал 1–7д</div>
        <div class="num" id="lh-val-1">—</div>
        <div class="sub">Будь-яка покупка</div>
      </div>
      <div class="kpi">
        <div class="lbl" id="lh-lbl-2">Інтервал 8–16д</div>
        <div class="num" id="lh-val-2">—</div>
        <div class="sub">Будь-яка покупка</div>
      </div>
      <div class="kpi">
        <div class="lbl" id="lh-lbl-3">Інтервал 17–30д</div>
        <div class="num" id="lh-val-3">—</div>
        <div class="sub">Будь-яка покупка</div>
      </div>
      <div class="kpi">
        <div class="lbl" id="lh-lbl-4">Інтервал 31–60д</div>
        <div class="num" id="lh-val-4">—</div>
        <div class="sub" id="live-ms-sub">—</div>
      </div>
    </div>

    <div class="grid-main">
      <div class="card">
        <div class="card-hdr">
          <div class="card-title">Прогноз ймовірностей по продуктах (Топ-20)</div>
          <div style="display:flex;gap:8px;align-items:center;">
            <span class="tag mono" id="live-meta-tag">—</span>
          </div>
        </div>
        <div class="tbl-wrap">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>Продукт і фактори</th>
                <th>SKU</th>
                <th>Очікування / Цикл</th>
                <th class="num-col" id="th-h-0">1д</th>
                <th class="num-col" id="th-h-1">1–7д</th>
                <th class="num-col" id="th-h-2">8–16д</th>
                <th class="num-col" id="th-h-3">17–30д</th>
                <th class="num-col" id="th-h-4">31–60д</th>
              </tr>
            </thead>
            <tbody id="live-pred-tbody"></tbody>
          </table>
        </div>
      </div>

      <div class="col-stack">
        <div class="card">
          <div class="card-hdr">
            <div class="card-title">Профіль клієнта</div>
            <span class="tag mono" id="live-cid-tag">—</span>
          </div>
          <div class="card-body">
            <div>
              <div style="font-size:14.5px;font-weight:700;" id="live-cust-name">—</div>
              <div style="font-size:12px;color:var(--muted);margin-top:2px;" id="live-cust-loc">—</div>
            </div>
            <div class="desc-box" id="live-cust-desc">—</div>
            <div class="stat-grid">
              <div class="stat-box"><div class="k">Замовлень до дати</div><div class="v" id="live-st-ord">—</div></div>
              <div class="stat-box"><div class="k">Унікальних продуктів</div><div class="v" id="live-st-bns">—</div></div>
              <div class="stat-box"><div class="k">Медіана циклу</div><div class="v" id="live-st-gap">—</div></div>
              <div class="stat-box"><div class="k">Днів з останнього</div><div class="v" id="live-st-last">—</div></div>
              <div class="stat-box"><div class="k">Передплата</div><div class="v" id="live-st-prep">—</div></div>
              <div class="stat-box"><div class="k">Відстрочка / простр.</div><div class="v" id="live-st-def">—</div></div>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-hdr">
            <div class="card-title">Історія покупок (&lt; дати розрахунку)</div>
            <span class="tag mono" id="live-hist-badge">—</span>
          </div>
          <div class="hist-scroll">
            <table>
              <thead><tr><th>Дата</th><th>Продукт</th><th class="num-col">К-сть</th></tr></thead>
              <tbody id="live-hist-tbody"></tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- ================================================================== -->
  <!-- PANE 2: HISTORICAL EVALUATION                                      -->
  <!-- ================================================================== -->
  <div class="pane" id="pane-hist">
    <div class="toolbar">
      <select id="sel-cohort"></select>
      <select id="sel-mode">
        <option value="blended">Усі продукти (Повтори + Нові)</option>
        <option value="pure_unseen">Лише нові (Крос-продаж)</option>
        <option value="repeat_only">Лише повторні</option>
        <option value="main_only">Основна голова</option>
      </select>
      <input type="text" id="inp-search" style="flex:1;min-width:200px;" placeholder="Пошук компанії, ID, міста, товару або #номера..." />
      <button class="btn" id="btn-prev" type="button">Попередній</button>
      <button class="btn" id="btn-next" type="button">Наступний</button>
      <button class="btn primary" id="btn-random" type="button">Випадковий</button>
      <button class="btn" id="btn-bench" type="button">Бенчмарк (100)</button>
      <span class="tag mono" id="pool-counter">—</span>
    </div>

    <div class="bench-card" id="bench-card">
      <div class="card-hdr">
        <div class="card-title" id="bench-title">Бенчмарк PyTorch CPU</div>
        <button class="btn" id="btn-bench-close" type="button" style="height:26px;font-size:11.5px;">Закрити</button>
      </div>
      <div class="bench-grid" id="bench-grid"></div>
    </div>

    <div class="notice" id="unlearned-warn"></div>

    <div class="kpi-strip cols-3">
      <div class="kpi">
        <div class="lbl" id="lbl-c-r10">Точність прогнозу (Recall@10)</div>
        <div class="num" id="c-r10">—</div>
        <div class="sub" id="c-hits">—</div>
      </div>
      <div class="kpi">
        <div class="lbl">Нові продукти у Топ-10</div>
        <div class="num" id="c-new">—</div>
        <div class="sub">Раніше не купувалися клієнтом</div>
      </div>
      <div class="kpi">
        <div class="lbl">Швидкість інференсу (CPU)</div>
        <div class="num" id="c-ms">—</div>
        <div class="sub" id="c-date-sub">—</div>
      </div>
    </div>

    <div class="grid-main">
      <div class="col-stack">
        <div class="card">
          <div class="card-hdr">
            <div class="card-title">Топ-10 рекомендацій на дату замовлення</div>
            <div style="display:flex;gap:6px;">
              <span class="tag ok">ЗБІГ · ПОВТОР</span>
              <span class="tag warn">ЗБІГ · НОВИЙ</span>
            </div>
          </div>
          <div class="tbl-wrap">
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  <th>Продукт і фактори</th>
                  <th>SKU</th>
                  <th>Цикл</th>
                  <th class="num-col">Оцінка 1д</th>
                  <th>Статус</th>
                </tr>
              </thead>
              <tbody id="pred-tbody"></tbody>
            </table>
          </div>
        </div>

        <div class="card">
          <div class="card-hdr">
            <div class="card-title">Фактичний кошик <span class="mono" id="gt-date"></span></div>
            <span class="tag mono" id="gt-badge">—</span>
          </div>
          <div class="gt-list" id="gt-list"></div>
        </div>
      </div>

      <div class="col-stack">
        <div class="card">
          <div class="card-hdr">
            <div class="card-title">Профіль клієнта (&lt; дати замовлення)</div>
            <span class="tag" id="cust-cohort">—</span>
          </div>
          <div class="card-body">
            <div>
              <div style="font-size:14.5px;font-weight:700;" id="cust-name">—</div>
              <div style="font-size:12px;color:var(--muted);margin-top:2px;" id="cust-loc">—</div>
            </div>
            <div class="desc-box" id="cust-desc">—</div>
            <div class="stat-grid">
              <div class="stat-box"><div class="k">Минулих замовлень</div><div class="v" id="st-ord">—</div></div>
              <div class="stat-box"><div class="k">Унікальних продуктів</div><div class="v" id="st-bns">—</div></div>
              <div class="stat-box"><div class="k">Періодичність</div><div class="v" id="st-gap">—</div></div>
              <div class="stat-box"><div class="k">Днів з останнього</div><div class="v" id="st-last">—</div></div>
              <div class="stat-box"><div class="k">Передплата</div><div class="v" id="st-prep">—</div></div>
              <div class="stat-box"><div class="k">Відстрочка / простр.</div><div class="v" id="st-def">—</div></div>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-hdr">
            <div class="card-title">Попередні покупки (&lt; дати замовлення)</div>
            <span class="tag mono" id="hist-badge">—</span>
          </div>
          <div class="hist-scroll">
            <table>
              <thead><tr><th>Дата</th><th>Продукт</th><th class="num-col">К-сть</th></tr></thead>
              <tbody id="hist-tbody"></tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  </div>

  <div class="footer">
    <div id="footer-left"></div>
    <div id="footer-right">Локальний PyTorch CPU інференс · Всі статистики обчислюються строго до дати прогнозу.</div>
  </div>
</div>

<script>
let META = null;
let activeTab = 'live';
let liveProbView = 'disjoint';
let liveLastPayload = null;
let selectedCustomerId = null;
let companyTimer = null;
let matchedIds = [];
let totalMatched = 0;
let curPos = 0;
let curCaseId = 0;
let searchTimer = null;
let histInitialized = false;

const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const fmtPct = v => (v === null || v === undefined) ? '—' : `${(100 * v).toFixed(1)}%`;

function waitTagHtml(w) {
  if (!w) return '<span class="tag">—</span>';
  const cls = w.status === 'due' ? 'ok' : (w.status === 'overdue' ? 'warn' : '');
  const sub = w.expected_next_date
    ? `<div class="wait-sub">Цикл ${w.expected_cycle_days}д · ${esc(w.expected_next_date)}</div>`
    : (w.last_date ? `<div class="wait-sub">Ост.: ${esc(w.last_date)}</div>` : '');
  return `<span class="tag ${cls}">${esc(w.label)}</span>${sub}`;
}

function switchTab(tab) {
  activeTab = tab;
  document.getElementById('tab-live').classList.toggle('active', tab === 'live');
  document.getElementById('tab-hist').classList.toggle('active', tab === 'hist');
  document.getElementById('pane-live').classList.toggle('active', tab === 'live');
  document.getElementById('pane-hist').classList.toggle('active', tab === 'hist');
  if (tab === 'hist' && !histInitialized) {
    histInitialized = true;
    refreshPool(true);
  }
}

async function init() {
  const res = await fetch('/api/meta');
  META = await res.json();
  if (META.has_presentation) document.getElementById('nav-pres').style.display = '';
  if (META.has_documentation) document.getElementById('nav-doc').style.display = '';

  const mhTag = META.has_multi_horizon ? '5-HORIZON (1Д..60Д)' : '1Д HEAD';
  document.getElementById('live-badge').textContent = `PYTORCH ${META.runtime.torch} CPU · ${mhTag}`;
  document.getElementById('top-subtitle').textContent =
    `${META.arm} (Епоха ${META.epoch}) · ${META.num_formulations.toLocaleString('uk-UA')} продуктів · ` +
    `${(META.total_companies || 0).toLocaleString('uk-UA')} компаній · ${META.num_candidate_features}D ознак · ProductTower ${META.product_tower_startup_ms} мс`;
  document.getElementById('footer-left').textContent =
    `Реліз: ${META.reference_id} · PyTorch ${META.runtime.torch} · Python ${META.runtime.python} (${META.runtime.platform}, ${META.runtime.cpu_threads} потоків)`;

  document.getElementById('live-as-of').value = META.default_as_of_date || new Date().toISOString().slice(0, 10);
  document.getElementById('live-single-horizon-note').style.display = META.has_multi_horizon ? 'none' : 'block';
  if (!META.has_multi_horizon) {
    const sortSel = document.getElementById('live-sort');
    Array.from(sortSel.options).forEach(o => { if (o.value !== '1d') o.disabled = true; });
  }

  // Populate historical cohort filter
  const cc = META.cohort_counts;
  const opts = [
    ['trained_cp', `Навчені клієнти й товари (${cc.trained_cp.toLocaleString('uk-UA')})`],
    ['unlearned', `Нові клієнти або товари (${cc.unlearned.toLocaleString('uk-UA')})`],
    ['all', `Усі історичні замовлення (${cc.all.toLocaleString('uk-UA')})`],
    ['first_observed', `Перше замовлення (${cc.first_observed.toLocaleString('uk-UA')})`],
    ['has_new_ret', `Повернені з новинками (${cc.has_new_ret.toLocaleString('uk-UA')})`],
  ];
  document.getElementById('sel-cohort').innerHTML = opts
    .filter(([k]) => (cc[k] || 0) > 0)
    .map(([k, lbl]) => `<option value="${k}">${esc(lbl)}</option>`).join('');

  // Load initial top company for Live Inference
  const compRes = await fetch('/api/companies?limit=25');
  const compData = await compRes.json();
  if (compData.companies && compData.companies.length) {
    const first = compData.companies[0];
    selectedCustomerId = first.customer_id;
    document.getElementById('live-company-input').value = `${first.company_name} (${first.customer_id})`;
    await runLiveCompute();
  }
}

async function fetchCompanySuggestions(q) {
  const res = await fetch(`/api/companies?q=${encodeURIComponent(q)}&limit=25`);
  const d = await res.json();
  const listEl = document.getElementById('live-company-list');
  if (!d.companies || !d.companies.length) {
    listEl.innerHTML = '<div class="combo-item"><span class="combo-meta">Компаній не знайдено</span></div>';
    listEl.classList.add('open');
    return;
  }
  listEl.innerHTML = d.companies.map(c => `
    <div class="combo-item" data-cid="${esc(c.customer_id)}" data-label="${esc(c.company_name)} (${esc(c.customer_id)})">
      <div>
        <div class="combo-nm">${esc(c.company_name)}</div>
        <div class="combo-meta">${esc(c.customer_id)} · ${esc(c.city)} · ${esc(c.industry)}</div>
      </div>
      <div class="combo-cnt">${c.total_orders} зам.</div>
    </div>
  `).join('');
  listEl.classList.add('open');
  listEl.querySelectorAll('.combo-item[data-cid]').forEach(el => {
    el.addEventListener('mousedown', (ev) => {
      ev.preventDefault();
      selectedCustomerId = el.getAttribute('data-cid');
      document.getElementById('live-company-input').value = el.getAttribute('data-label');
      listEl.classList.remove('open');
      runLiveCompute();
    });
  });
}

async function runLiveCompute() {
  if (!selectedCustomerId) return;
  const btn = document.getElementById('btn-live-compute');
  btn.disabled = true;
  btn.textContent = 'Розрахунок...';
  try {
    const asOf = document.getElementById('live-as-of').value;
    const mode = document.getElementById('live-mode').value;
    const sortBy = document.getElementById('live-sort').value;
    const url = `/api/live_infer?customer_id=${encodeURIComponent(selectedCustomerId)}&as_of=${encodeURIComponent(asOf)}&mode=${encodeURIComponent(mode)}&sort_by=${encodeURIComponent(sortBy)}&top_k=20`;
    const res = await fetch(url);
    liveLastPayload = await res.json();
    renderLiveResult(liveLastPayload);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Розрахувати';
  }
}

function renderLiveResult(d) {
  if (!d || d.error) return;
  const isCum = liveProbView === 'cumulative';
  const keys = isCum ? ['1d', '7d', '16d', '30d', '60d'] : ['1d', '1_7d', '8_16d', '17_30d', '31_60d'];
  const lbls = isCum ? ['1д', '≤7д', '≤16д', '≤30д', '≤60д'] : ['1д', '1–7д', '8–16д', '17–30д', '31–60д'];
  const kpiLbls = isCum
    ? ['Ймовірність 1д', 'До 7д (накоп.)', 'До 16д (накоп.)', 'До 30д (накоп.)', 'До 60д (накоп.)']
    : ['Ймовірність 1д', 'Інтервал 1–7д', 'Інтервал 8–16д', 'Інтервал 17–30д', 'Інтервал 31–60д'];

  const cr = d.customer_readiness || {};
  const w = cr.wait || {};
  const waitCard = document.getElementById('live-kpi-wait');
  waitCard.className = 'kpi' + (w.status === 'due' ? ' status-due' : (w.status === 'overdue' ? ' status-overdue' : ''));
  document.getElementById('live-wait-main').textContent = w.label || '—';
  document.getElementById('live-wait-sub').textContent = w.expected_next_date
    ? `Ост.: ${w.last_date} · Цикл ${w.expected_cycle_days}д · Наст.: ${w.expected_next_date}`
    : (w.last_date ? `Ост. замовлення: ${w.last_date}` : 'Немає попередніх замовлень до дати');

  const rProbs = isCum ? (cr.probs_cumulative || {}) : (cr.probs_disjoint || {});
  keys.forEach((k, idx) => {
    document.getElementById(`lh-lbl-${idx}`).textContent = kpiLbls[idx];
    document.getElementById(`lh-val-${idx}`).textContent = fmtPct(rProbs[k]);
    const th = document.getElementById(`th-h-${idx}`);
    th.textContent = lbls[idx];
    const sortMap = ['1d', '1_7d', '8_16d', '17_30d', '31_60d'];
    th.classList.toggle('sort-active', sortMap[idx] === d.sort_by);
  });
  document.getElementById('live-ms-sub').textContent = `PyTorch ${d.timings_ms.model.toFixed(1)} мс · усього ${d.timings_ms.total.toFixed(1)} мс`;
  document.getElementById('live-meta-tag').textContent = `На дату ${d.as_of_date} · ${d.el.toLocaleString('uk-UA')} активних`;

  document.getElementById('live-pred-tbody').innerHTML = (d.preds || []).map(p => {
    const pMap = isCum ? p.probs_cumulative : p.probs_disjoint;
    const drvs = (p.drivers || []).map(x => `<span class="drv">${esc(x)}</span>`).join('');
    const typeTag = p.is_repeat ? '<span class="tag">ПОВТОР</span>' : '<span class="tag warn">НОВИЙ</span>';
    const cells = keys.map((k, idx) => {
      const v = pMap ? pMap[k] : null;
      if (v === null || v === undefined) return '<td class="num-col prob-muted">—</td>';
      const pct = Math.min(100, Math.round(100 * v));
      const bar = idx === 0 ? `<div class="prob-bar"><div class="prob-fill" style="width:${pct}%"></div></div>` : '';
      return `<td class="num-col prob-cell">${(100 * v).toFixed(1)}%${bar}</td>`;
    }).join('');
    return `<tr>
      <td class="rank-col">${p.rank}</td>
      <td>
        <div class="prod-nm">${esc(p.bn)} ${typeTag}</div>
        <div class="prod-sub">${esc(p.br)} · ${esc(p.cat)}</div>
        ${drvs ? `<div class="drivers">${drvs}</div>` : ''}
      </td>
      <td class="mono" style="font-size:11.5px;">${esc(p.sku)}</td>
      <td>${waitTagHtml(p.wait)}</td>
      ${cells}
    </tr>`;
  }).join('');

  const c = d.customer;
  document.getElementById('live-cid-tag').textContent = c.cid;
  document.getElementById('live-cust-name').textContent = c.nm;
  document.getElementById('live-cust-loc').textContent = `${c.ct} (${c.rg}) · ${c.ind}`;
  document.getElementById('live-cust-desc').textContent = c.desc || '—';
  document.getElementById('live-st-ord').textContent = c.ord;
  document.getElementById('live-st-bns').textContent = c.bns;
  document.getElementById('live-st-gap').textContent = c.gap !== null ? `${c.gap}д` : '—';
  document.getElementById('live-st-last').textContent = c.last !== null ? `${c.last}д` : '—';
  document.getElementById('live-st-prep').textContent = `${c.prep}%`;
  document.getElementById('live-st-def').textContent = `${c.def}д / ${c.ovd}%`;

  document.getElementById('live-hist-badge').textContent = `${d.hist.length}`;
  document.getElementById('live-hist-tbody').innerHTML = d.hist.length
    ? d.hist.map(h => `<tr>
        <td class="mono" style="font-size:11.5px;white-space:nowrap;">${esc(h.dt)}<div style="color:var(--muted);font-size:10.5px;">-${h.ago}д</div></td>
        <td><div style="font-weight:600;">${esc(h.bn)}</div><div style="color:var(--muted);font-size:11px;">${esc(h.br)}</div></td>
        <td class="num-col">${h.q}</td>
      </tr>`).join('')
    : '<tr><td colspan="3" style="color:var(--muted);padding:12px;">Немає покупок до обраної дати.</td></tr>';
}

/* Historical Evaluation Pane */
async function refreshPool(pickRandom = false) {
  const cohort = document.getElementById('sel-cohort').value;
  const q = document.getElementById('inp-search').value.trim();
  const res = await fetch(`/api/search?cohort=${encodeURIComponent(cohort)}&q=${encodeURIComponent(q)}`);
  const d = await res.json();
  matchedIds = d.indices || [];
  totalMatched = d.total || 0;
  if (!matchedIds.length) {
    document.getElementById('pool-counter').textContent = '0 збігів';
    return;
  }
  curPos = pickRandom ? Math.floor(Math.random() * matchedIds.length) : 0;
  await loadCase(matchedIds[curPos]);
}

async function loadCase(caseId) {
  curCaseId = caseId;
  const mode = document.getElementById('sel-mode').value;
  const tClient0 = performance.now();
  const res = await fetch(`/api/case?idx=${caseId}&mode=${encodeURIComponent(mode)}`);
  const d = await res.json();
  const roundtripMs = (performance.now() - tClient0).toFixed(1);
  renderCase(d, roundtripMs);
}

function renderCase(d, roundtripMs) {
  const isPure = d.mode === 'pure_unseen';
  document.getElementById('pool-counter').textContent =
    `${(curPos + 1).toLocaleString('uk-UA')} / ${totalMatched.toLocaleString('uk-UA')} (#${d.id})`;

  const warnEl = document.getElementById('unlearned-warn');
  if (d.tr_cp === 0) {
    const reasons = [];
    if (d.tr_c === 0) reasons.push('клієнт не зустрічався в навчанні');
    if (d.tr_p === 0) reasons.push('у кошику є новий товар');
    warnEl.textContent = `Примітка: ${reasons.join(' та ')} — орієнтовний режим холодного старту.`;
    warnEl.style.display = 'block';
  } else {
    warnEl.style.display = 'none';
  }

  const m = d.metrics;
  document.getElementById('lbl-c-r10').textContent = isPure ? 'Точність новинок (Cross-Sell@10)' : 'Точність прогнозу (Recall@10)';
  document.getElementById('c-r10').textContent = m.targets > 0 ? `${(100 * m.r10).toFixed(1)}%` : '—';
  document.getElementById('c-hits').textContent = `${m.hits10} із ${m.targets} у Топ-10` + (m.unmodeled_count > 0 ? ` (+${m.unmodeled_count} поза каталогом)` : '');
  document.getElementById('c-new').textContent = `${m.new_hits10} / ${m.new_targets}`;

  const tm = d.timings_ms;
  document.getElementById('c-ms').textContent = `${tm.model.toFixed(2)} мс`;
  document.getElementById('c-date-sub').textContent =
    `Ознаки ${tm.feat.toFixed(2)} + Модель ${tm.model.toFixed(2)} + SKU ${tm.sku.toFixed(2)} = ${tm.total.toFixed(2)} мс · HTTP ${roundtripMs} мс · ${d.dt}`;

  document.getElementById('pred-tbody').innerHTML = d.preds.map(p => {
    const rowCls = p.is_new_hit ? 'row-newhit' : (p.is_hit ? 'row-hit' : '');
    const badge = p.is_new_hit
      ? '<span class="tag warn">ЗБІГ · НОВИЙ</span>'
      : (p.is_hit ? '<span class="tag ok">ЗБІГ · ПОВТОР</span>'
        : (p.is_repeat ? '<span class="tag">ПОВТОР</span>' : '<span class="tag">НОВИЙ</span>'));
    const drvs = p.drivers.map(x => `<span class="drv">${esc(x)}</span>`).join('');
    const skuMark = p.sku_hit ? ' <span class="tag ok" style="padding:0 4px;">SKU</span>' : '';
    const pct = Math.min(100, Math.round(100 * p.prob));
    return `<tr class="${rowCls}">
      <td class="rank-col">${p.rank}</td>
      <td>
        <div class="prod-nm">${esc(p.bn)}</div>
        <div class="prod-sub">${esc(p.br)} · ${esc(p.cat)}</div>
        <div class="drivers">${drvs}</div>
      </td>
      <td class="mono" style="font-size:11.5px;">${esc(p.sku)}${skuMark}</td>
      <td>${waitTagHtml(p.wait)}</td>
      <td class="num-col prob-cell">
        ${(100 * p.prob).toFixed(1)}%
        <div class="prob-bar"><div class="prob-fill" style="width:${pct}%"></div></div>
      </td>
      <td>${badge}</td>
    </tr>`;
  }).join('');

  document.getElementById('gt-date').textContent = `(${d.dt})`;
  document.getElementById('gt-badge').textContent = `${d.gt.length} товарів (${m.new_targets} нових)`;
  document.getElementById('gt-list').innerHTML = d.gt.map(g => {
    const cls = g.hit10 ? (g.is_new ? 'newhit' : 'hit') : '';
    const rkTxt = g.rank !== null ? `#${g.rank}` : (!g.is_modeled ? 'Поза каталогом' : (isPure && !g.is_new ? 'Повтор' : 'Неактивний'));
    const rkTag = g.hit10 ? (g.is_new ? 'warn' : 'ok') : '';
    const typeTag = g.is_new ? '<span class="tag">НОВИЙ</span>' : '<span class="tag">ПОВТОР</span>';
    return `<div class="gt-row ${cls}">
      <div><div class="prod-nm">${esc(g.bn)}</div><div class="prod-sub">${esc(g.br)} · ${esc(g.cat)}</div></div>
      <div style="display:flex;gap:6px;align-items:center;">${typeTag}<span class="tag mono ${rkTag}">${esc(rkTxt)}</span></div>
    </div>`;
  }).join('');

  const c = d.customer;
  document.getElementById('cust-cohort').textContent = d.fo ? 'Новий клієнт' : 'Постійний клієнт';
  document.getElementById('cust-name').textContent = c.nm;
  document.getElementById('cust-loc').textContent = `${c.ct} (${c.rg}) · ${c.ind} · ID: ${c.cid}`;
  document.getElementById('cust-desc').textContent = c.desc || '—';
  document.getElementById('st-ord').textContent = c.ord;
  document.getElementById('st-bns').textContent = c.bns;
  document.getElementById('st-gap').textContent = c.gap !== null ? `${c.gap}д` : '—';
  document.getElementById('st-last').textContent = c.last !== null ? `${c.last}д` : '—';
  document.getElementById('st-prep').textContent = `${c.prep}%`;
  document.getElementById('st-def').textContent = `${c.def}д / ${c.ovd}%`;

  document.getElementById('hist-badge').textContent = `${d.hist.length}`;
  document.getElementById('hist-tbody').innerHTML = d.hist.length
    ? d.hist.map(h => `<tr>
        <td class="mono" style="font-size:11.5px;white-space:nowrap;">${esc(h.dt)}<div style="color:var(--muted);font-size:10.5px;">-${h.ago}д</div></td>
        <td><div style="font-weight:600;">${esc(h.bn)}</div><div style="color:var(--muted);font-size:11px;">${esc(h.br)}</div></td>
        <td class="num-col">${h.q}</td>
      </tr>`).join('')
    : '<tr><td colspan="3" style="color:var(--muted);padding:12px;">Перше замовлення — попередніх покупок немає.</td></tr>';
}

async function runBenchmark() {
  const btn = document.getElementById('btn-bench');
  const cohort = document.getElementById('sel-cohort').value;
  btn.disabled = true;
  btn.textContent = 'Виконується...';
  try {
    const res = await fetch(`/api/benchmark?n=100&cohort=${encodeURIComponent(cohort)}`);
    const b = await res.json();
    const card = document.getElementById('bench-card');
    card.style.display = 'block';
    document.getElementById('bench-title').textContent =
      `Бенчмарк PyTorch ${b.torch_version} CPU (${b.n_orders} замовлень · ${b.cpu_threads} потоків · ${b.wall_elapsed_ms} мс)`;
    document.getElementById('bench-grid').innerHTML = `
      <div class="bench-item"><div class="k">Медіана моделі</div><div class="v">${b.median_model_ms} мс</div><div class="s">P95: ${b.p95_model_ms} мс</div></div>
      <div class="bench-item"><div class="k">Повний цикл (E2E)</div><div class="v">${b.median_total_ms} мс</div><div class="s">Ознаки + PyTorch + SKU</div></div>
      <div class="bench-item"><div class="k">Пропускна здатність</div><div class="v">${b.throughput_model_rps} /с</div><div class="s">E2E: ${b.throughput_e2e_rps} /с</div></div>
      <div class="bench-item"><div class="k">Recall@10</div><div class="v">${b.sample_recall_at_10}%</div><div class="s">NDCG@10: ${b.sample_ndcg_at_10}%</div></div>
      <div class="bench-item"><div class="k">Нові у Топ-10</div><div class="v">${b.sample_new_hits} / ${b.sample_new_targets}</div><div class="s">CPU без GPU</div></div>
    `;
  } finally {
    btn.disabled = false;
    btn.textContent = 'Бенчмарк (100)';
  }
}

document.getElementById('tab-live').addEventListener('click', () => switchTab('live'));
document.getElementById('tab-hist').addEventListener('click', () => switchTab('hist'));

const compInput = document.getElementById('live-company-input');
const compList = document.getElementById('live-company-list');
compInput.addEventListener('focus', () => fetchCompanySuggestions(compInput.value.replace(/\s*\([^)]*\)\s*$/, '').trim()));
compInput.addEventListener('input', () => {
  clearTimeout(companyTimer);
  companyTimer = setTimeout(() => fetchCompanySuggestions(compInput.value.trim()), 140);
});
compInput.addEventListener('blur', () => setTimeout(() => compList.classList.remove('open'), 150));

document.getElementById('btn-live-compute').addEventListener('click', runLiveCompute);
document.getElementById('live-mode').addEventListener('change', runLiveCompute);
document.getElementById('live-sort').addEventListener('change', runLiveCompute);
document.getElementById('live-as-of').addEventListener('change', runLiveCompute);
document.querySelectorAll('#live-prob-toggle button').forEach(btn => {
  btn.addEventListener('click', () => {
    liveProbView = btn.getAttribute('data-view');
    document.querySelectorAll('#live-prob-toggle button').forEach(b => b.classList.toggle('active', b === btn));
    if (liveLastPayload) renderLiveResult(liveLastPayload);
  });
});

document.getElementById('sel-cohort').addEventListener('change', () => refreshPool(true));
document.getElementById('sel-mode').addEventListener('change', () => loadCase(curCaseId));
document.getElementById('inp-search').addEventListener('input', () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => refreshPool(false), 180);
});
document.getElementById('btn-prev').addEventListener('click', () => {
  if (!matchedIds.length) return;
  curPos = (curPos - 1 + matchedIds.length) % matchedIds.length;
  loadCase(matchedIds[curPos]);
});
document.getElementById('btn-next').addEventListener('click', () => {
  if (!matchedIds.length) return;
  curPos = (curPos + 1) % matchedIds.length;
  loadCase(matchedIds[curPos]);
});
document.getElementById('btn-random').addEventListener('click', () => {
  if (!matchedIds.length) return;
  curPos = Math.floor(Math.random() * matchedIds.length);
  loadCase(matchedIds[curPos]);
});
document.getElementById('btn-bench').addEventListener('click', runBenchmark);
document.getElementById('btn-bench-close').addEventListener('click', () => {
  document.getElementById('bench-card').style.display = 'none';
});

init();
</script>
</body>
</html>
"""


def create_live_server(engine: LiveTestInferenceEngine, docs_dir: Path, host: str, port: int) -> ThreadingHTTPServer:
    docs_root = Path(docs_dir).resolve()
    allowed_static = {
        "/PRESENTATION.html": ("PRESENTATION.html", "text/html; charset=utf-8"),
        "/DOCUMENTATION.html": ("DOCUMENTATION.html", "text/html; charset=utf-8"),
        "/OPEN_DEMO_OFFLINE.html": ("OPEN_DEMO.html", "text/html; charset=utf-8"),
        "/PRESENTATION.pdf": ("PRESENTATION.pdf", "application/pdf"),
    }

    class LiveHandler(BaseHTTPRequestHandler):
        def _send_bytes(self, body: bytes, ctype: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: Mapping[str, Any], status: int = 200) -> None:
            self._send_bytes(json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html", "/LIVE_DEMO.html", "/OPEN_DEMO.html"):
                idx_file = docs_root / "index.html"
                body = idx_file.read_bytes() if idx_file.is_file() else LIVE_HTML_PAGE.encode("utf-8")
                self._send_bytes(body, "text/html; charset=utf-8")
                return
            if path in allowed_static:
                fn, ctype = allowed_static[path]
                target = docs_root / fn
                if target.is_file():
                    self._send_bytes(target.read_bytes(), ctype)
                    return
            if path == "/api/meta":
                mp = dict(engine.metadata_payload())
                mp["has_presentation"] = (docs_root / "PRESENTATION.html").is_file()
                mp["has_documentation"] = (docs_root / "DOCUMENTATION.html").is_file()
                self._send_json(mp)
                return
            if path == "/api/companies":
                qs = parse_qs(parsed.query)
                q = qs.get("q", [""])[0]
                limit = int(qs.get("limit", ["30"])[0])
                self._send_json(engine.search_companies(query=q, limit=limit))
                return
            if path == "/api/live_infer":
                qs = parse_qs(parsed.query)
                cid = qs.get("customer_id", [""])[0].strip()
                if not cid:
                    self._send_json({"error": "Missing customer_id"}, status=400)
                    return
                as_of = qs.get("as_of", [None])[0] or None
                mode = qs.get("mode", ["blended"])[0]
                sort_by = qs.get("sort_by", ["1d"])[0]
                top_k = int(qs.get("top_k", ["20"])[0])
                self._send_json(
                    engine.live_infer(cid, as_of_date=as_of, mode=mode, sort_by=sort_by, top_k=top_k)
                )
                return
            if path == "/api/search":
                qs = parse_qs(parsed.query)
                cohort = qs.get("cohort", ["trained_cp"])[0]
                q = qs.get("q", [""])[0]
                self._send_json(engine.search_cases(cohort=cohort, query=q))
                return
            if path == "/api/case":
                qs = parse_qs(parsed.query)
                idx = int(qs.get("idx", ["0"])[0])
                mode = qs.get("mode", ["blended"])[0]
                self._send_json(engine.evaluate_case(idx, mode=mode))
                return
            if path == "/api/benchmark":
                qs = parse_qs(parsed.query)
                n = int(qs.get("n", ["100"])[0])
                cohort = qs.get("cohort", ["trained_cp"])[0]
                self._send_json(engine.run_live_benchmark(n_orders=n, cohort=cohort))
                return
            self._send_json({"error": f"Not found: {path}"}, status=404)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), LiveHandler)


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to best_discovery.pt")
    parser.add_argument("--data-dir", type=Path, default=None, help="Full 13,184-order cache dir (test_live_cache)")
    parser.add_argument("--bundle", type=Path, default=None, help="Portable compressed bundle (test_live_bundle.pt.gz)")
    parser.add_argument("--docs-dir", type=Path, default=None, help="Directory with PRESENTATION.html & DOCUMENTATION.html")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8799)
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser window on startup.")
    args = parser.parse_args()

    # Auto-resolve paths for both standalone unzipped folder and repo invocation
    ckpt = args.checkpoint
    if ckpt is None:
        for cand in [
            here / "model" / "best_discovery.pt",
            Path("exports/demo_preview/B2B_Recommender_Demo/model/best_discovery.pt"),
            Path("checkpoints/v2_full/wave2b/arm4_w2a_2mem_recency_hl365/best_discovery.pt"),
        ]:
            if cand.is_file():
                ckpt = cand
                break
    if ckpt is None or not ckpt.is_file():
        raise FileNotFoundError("Could not locate best_discovery.pt; pass --checkpoint PATH.")

    data_dir = args.data_dir
    bundle = args.bundle
    if data_dir is None and bundle is None:
        if (here / "data" / "test_live_meta.pt").is_file():
            data_dir = here / "data"
        elif (here / "model" / "test_live_bundle.pt.gz").is_file():
            bundle = here / "model" / "test_live_bundle.pt.gz"
        elif Path("data/v2_full/interim/test_live_cache/test_live_meta.pt").is_file():
            data_dir = Path("data/v2_full/interim/test_live_cache")
        elif Path("data/v2_full/interim/test_live_bundle_1000.pt.gz").is_file():
            bundle = Path("data/v2_full/interim/test_live_bundle_1000.pt.gz")

    docs_dir = args.docs_dir
    if docs_dir is None:
        docs_dir = here if (here / "DOCUMENTATION.html").is_file() else Path("exports/demo_preview/B2B_Recommender_Demo")

    engine = LiveTestInferenceEngine(checkpoint_path=ckpt, data_dir=data_dir, bundle_path=bundle)
    server = create_live_server(engine, docs_dir=docs_dir, host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}/"
    print(f"[live-demo] Server running at {url} (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[live-demo] Stopped.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
