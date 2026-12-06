"""Confident wrong-prediction, calibration, and zero-purchase date metrics for `v2_full`.

Evaluates models on combined positive purchase dates and completely negative (no-purchase) dates,
directly quantifying and penalizing confident false positives (high predicted purchase probability
when a product was NOT purchased — especially on empty dates where nothing was bought):

  1. Proper scoring rules (strictly penalize confident wrong predictions):
       - Unweighted BCE / NLL (`bce_all`, `bce_pos_dates`, `bce_neg_dates`, `bce_neg_items`)
       - Brier score (`brier_all`, `brier_pos_dates`, `brier_neg_dates`, `brier_neg_items`)
       - Un-diluted date-level Noisy-OR NLL (`noisy_or_date_nll_all`, `_pos_dates`, `_neg_dates`)
  2. Explicit confident false-positive & false-alarm metrics at thresholds (0.5, 0.7, 0.8, 0.9):
       - `confident_fp_count@{tau}` (`all`, `pos_dates`, `neg_dates`), `confident_fp_rate@{tau}`
       - `confident_fp_nll_per_query@{tau}`, `confident_fp_brier_per_query@{tau}`
       - `neg_date_false_alarm_rate@{tau}` (fraction of empty dates where max_c p_c >= tau)
       - `neg_date_max_prob_{mean,p90,p95,max}`, `neg_date_top10_prob_mean`,
         `neg_date_expected_false_buys_mean`
  3. Probability calibration & overconfidence:
       - `ece_15` (15-bin Expected Calibration Error)
       - `overconfidence_error_15` (mean positive excess confidence max(0, mean_p - mean_y))
  4. Joint discrimination across positive + negative dates:
       - `item_pr_auc`, `item_roc_auc`
       - `date_buy_roc_auc_{max_prob,any_buy}`, `date_buy_pr_auc_{max_prob,any_buy}`
  5. Customer-grouped OOF Platt calibration (`fit_oof_platt_calibration`, `fit_oof_probability_blend`)
     for fair probability evaluation alongside raw uncalibrated logits.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from recommender.experiments.roadmap_v2.stage5_base_entity import evaluate_base_name_predictions

from .train_v2_full_baseline import rank_eligible_formulations
from .wave2b_models import _customer_fold_assignment, combine_esmm_logits, combine_esmm_unseen_logits


DEFAULT_CONFIDENCE_THRESHOLDS: Tuple[float, ...] = (0.5, 0.7, 0.8, 0.9)
_LN2 = math.log(2.0)


def _to_numpy_2d(x: Union[torch.Tensor, np.ndarray], dtype: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().float().numpy() if x.dtype == torch.bfloat16 else x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    arr = np.asarray(arr, dtype=dtype)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    return arr


def _stable_sigmoid(z: np.ndarray) -> np.ndarray:
    """Overflow-free float64 sigmoid."""
    z64 = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z64)
    pos = z64 >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z64[pos]))
    ez = np.exp(z64[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _stable_softplus(z: np.ndarray) -> np.ndarray:
    """Overflow-free softplus(z) == -log(1 - sigmoid(z))."""
    return np.logaddexp(0.0, np.asarray(z, dtype=np.float64))


def _stable_bce_from_logits(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact overflow-free binary cross-entropy from logits: softplus(z) - y * z."""
    z64 = np.asarray(z, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    return np.maximum(z64, 0.0) - z64 * y64 + np.log1p(np.exp(-np.abs(z64)))


def _exact_roc_pr_auc_single_sort(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> Tuple[float, float]:
    """Exact tie-aware (ROC-AUC, PR-AUC) matching sklearn in a single descending sort (GPU-accelerated if CUDA is active)."""
    y_u8 = np.asarray(y_true, dtype=np.uint8)
    s64 = np.asarray(y_score, dtype=np.float64)
    n = int(len(y_u8))
    n_pos = int(y_u8.sum())
    n_neg = n - n_pos

    if n >= 200_000 and torch.cuda.is_available():
        try:
            with torch.no_grad():
                s_dev = torch.from_numpy(np.ascontiguousarray(s64)).to(device="cuda", dtype=torch.float64)
                if not bool(torch.isfinite(s_dev).all().item()):
                    raise ValueError("Non-finite scores in _exact_roc_pr_auc_single_sort.")
                order = torch.argsort(s_dev, descending=True)
                s_sorted = s_dev.index_select(0, order)
                del s_dev
                y_dev = torch.from_numpy(np.ascontiguousarray(y_u8)).to(device="cuda", dtype=torch.uint8)
                y_sorted = y_dev.index_select(0, order)
                del y_dev, order

                tps_all = torch.cumsum(y_sorted.to(torch.int64), dim=0)
                del y_sorted
                diff_mask = s_sorted[:-1] != s_sorted[1:]
                del s_sorted
                distinct_idx = torch.nonzero(diff_mask, as_tuple=False).squeeze(-1)
                del diff_mask
                last_idx = torch.tensor([n - 1], device="cuda", dtype=torch.int64)
                end_idx = torch.cat([distinct_idx, last_idx], dim=0) if distinct_idx.numel() > 0 else last_idx
                del distinct_idx

                tps = tps_all.index_select(0, end_idx).to(torch.float64)
                del tps_all
                totals = (end_idx + 1).to(torch.float64)
                del end_idx
                fps = totals - tps

                zero = torch.zeros(1, device="cuda", dtype=torch.float64)
                prev_tps = torch.cat([zero, tps[:-1]], dim=0)
                prev_fps = torch.cat([zero, fps[:-1]], dim=0)

                roc_num = ((fps - prev_fps) * (tps + prev_tps)).sum()
                roc_auc = float((roc_num / (2.0 * float(n_pos) * float(n_neg))).item())

                ap_num = ((tps - prev_tps) * (tps / totals)).sum()
                pr_auc = float((ap_num / float(n_pos)).item())
                return roc_auc, pr_auc
        except RuntimeError:
            pass

    if not bool(np.isfinite(s64).all()):
        return float(roc_auc_score(y_u8, s64)), float(average_precision_score(y_u8, s64))

    order = np.argsort(-s64, kind="quicksort")
    s_sorted = s64[order]
    y_sorted = y_u8[order]
    tps_all = np.cumsum(y_sorted, dtype=np.int64)
    distinct_idx = np.flatnonzero(s_sorted[:-1] != s_sorted[1:])
    end_idx = np.append(distinct_idx, n - 1)

    tps = tps_all[end_idx].astype(np.float64)
    totals = (end_idx + 1).astype(np.float64)
    fps = totals - tps

    prev_tps = np.empty_like(tps)
    prev_tps[0] = 0.0
    prev_tps[1:] = tps[:-1]
    prev_fps = np.empty_like(fps)
    prev_fps[0] = 0.0
    prev_fps[1:] = fps[:-1]

    roc_auc = float(np.sum((fps - prev_fps) * (tps + prev_tps)) / (2.0 * float(n_pos) * float(n_neg)))
    pr_auc = float(np.sum((tps - prev_tps) * (tps / totals)) / float(n_pos))
    return roc_auc, pr_auc


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    """Compute exact (roc_auc, pr_auc), returning (None, None) when only one class is present."""
    if len(y_true) == 0:
        return None, None
    n_pos = int(np.sum(y_true))
    if n_pos == 0 or n_pos == len(y_true):
        return None, None
    if len(y_true) >= 100_000:
        return _exact_roc_pr_auc_single_sort(y_true, y_score)
    return float(roc_auc_score(y_true, y_score)), float(average_precision_score(y_true, y_score))


def _format_tau(tau: float) -> str:
    return f"{float(tau):.2f}".rstrip("0").rstrip(".")


def evaluate_confident_predictions(
    logits: Union[torch.Tensor, np.ndarray],
    target_bn: Union[torch.Tensor, np.ndarray],
    allowed_bn: Union[torch.Tensor, np.ndarray],
    *,
    is_negative_date: Optional[Union[torch.Tensor, np.ndarray]] = None,
    cust_due_delta_norm: Optional[Union[torch.Tensor, np.ndarray]] = None,
    item_due_delta_norm: Optional[Union[torch.Tensor, np.ndarray]] = None,
    thresholds: Sequence[float] = DEFAULT_CONFIDENCE_THRESHOLDS,
    n_ece_bins: int = 15,
    compute_item_auc: bool = True,
    chunk_size: int = 2048,
) -> Dict[str, Any]:
    """Evaluate probabilistic accuracy, buy-vs-no-buy decisions, replenishment slices, and confident FPs.

    Args:
        logits: `(N, C)` unnormalized log-odds (`sigmoid(logits)` = predicted purchase probability).
        target_bn: `(N, C)` bool/binary ground-truth purchases on each date.
        allowed_bn: `(N, C)` bool eligible candidate mask on each date.
        is_negative_date: Optional `(N,)` bool marking zero-purchase dates. If omitted, inferred
            as `~target_bn.any(axis=1)`.
        cust_due_delta_norm: Optional `(N,)` signed normalized `(days_from_last - median_gap)` in `(-1, 1)`.
            When provided, adds explicit `slices["pre_due_neg_dates"]` (`< 0`, bought recently) and
            `slices["due_or_overdue_neg_dates"]` (`>= 0`) breakdowns.
        item_due_delta_norm: Optional `(N, C)` signed normalized item due-delta in `(-1, 1)`.
            When provided, adds explicit `slices["recently_bought_neg_items"]` (`y == 0` & `< 0`,
            e.g. item bought yesterday with a long cycle) vs `due_or_overdue_neg_items` (`y == 0` & `>= 0`).
        thresholds: Confidence cutoffs for false-positive, false-alarm, and buy-vs-no-buy reporting.
        n_ece_bins: Number of equal-width bins in `[0, 1]` for ECE and Overconfidence Error.
        compute_item_auc: Whether to compute global item-level ROC-AUC and PR-AUC over all
            eligible `(query, item)` pairs.
        chunk_size: Row batch size for bounded peak memory on large validation sets.
    """
    lg = _to_numpy_2d(logits, np.float64)
    tgt = _to_numpy_2d(target_bn, bool)
    alw = _to_numpy_2d(allowed_bn, bool)
    if lg.shape != tgt.shape or lg.shape != alw.shape:
        raise ValueError(f"Shape mismatch: logits={lg.shape}, target={tgt.shape}, allowed={alw.shape}")
    if int(n_ece_bins) < 1:
        raise ValueError(f"n_ece_bins must be >= 1, got {n_ece_bins}")
    for tau in thresholds:
        if not (0.0 < float(tau) < 1.0):
            raise ValueError(f"Confidence thresholds must be in (0, 1), got {tau}")

    n_rows, _ = lg.shape
    if is_negative_date is None:
        neg_date = ~(tgt & alw).any(axis=1)
    else:
        neg_arr = (
            is_negative_date.detach().cpu().numpy()
            if isinstance(is_negative_date, torch.Tensor)
            else np.asarray(is_negative_date)
        )
        neg_date = np.asarray(neg_arr, dtype=bool)
        if neg_date.shape != (n_rows,):
            raise ValueError(f"is_negative_date must have shape ({n_rows},), got {neg_date.shape}")
        if bool((tgt[neg_date] & alw[neg_date]).any()):
            raise ValueError("Negative dates cannot contain positive eligible targets.")
    pos_date = ~neg_date

    cust_dd: Optional[np.ndarray] = None
    if cust_due_delta_norm is not None:
        arr = (
            cust_due_delta_norm.detach().cpu().numpy()
            if isinstance(cust_due_delta_norm, torch.Tensor)
            else np.asarray(cust_due_delta_norm)
        )
        cust_dd = np.asarray(arr, dtype=np.float64)
        if cust_dd.shape != (n_rows,):
            raise ValueError(f"cust_due_delta_norm must have shape ({n_rows},), got {cust_dd.shape}")

    item_dd: Optional[np.ndarray] = None
    if item_due_delta_norm is not None:
        item_dd = _to_numpy_2d(item_due_delta_norm, np.float64)
        if item_dd.shape != lg.shape:
            raise ValueError(f"item_due_delta_norm must have shape {lg.shape}, got {item_dd.shape}")

    tau_list = tuple(float(t) for t in thresholds)
    tau_keys = tuple(_format_tau(t) for t in tau_list)

    # Streaming accumulators
    n_elig_all = n_elig_pos_dates = n_elig_neg_dates = 0
    n_pos_items = n_neg_items = 0
    bce_sum_all = bce_sum_pos_dates = bce_sum_neg_dates = bce_sum_neg_items = bce_sum_pos_items = 0.0
    brier_sum_all = brier_sum_pos_dates = brier_sum_neg_dates = brier_sum_neg_items = 0.0
    prob_sum_pos_items = prob_sum_neg_items = prob_sum_neg_dates = 0.0

    # Confident FP accumulators per threshold
    cfp_count_all = {k: 0 for k in tau_keys}
    cfp_count_pos_dates = {k: 0 for k in tau_keys}
    cfp_count_neg_dates = {k: 0 for k in tau_keys}
    cfp_nll_all = {k: 0.0 for k in tau_keys}
    cfp_nll_neg_dates = {k: 0.0 for k in tau_keys}
    cfp_brier_all = {k: 0.0 for k in tau_keys}
    neg_date_alarms = {k: 0 for k in tau_keys}

    # Optional recently-bought item slice accumulators (item_due_delta < 0 vs >= 0 on y == 0)
    rb_neg_cnt = rb_neg_fp50 = rb_neg_fp80 = 0
    rb_neg_prob_sum = rb_neg_bce_sum = rb_neg_brier_sum = 0.0
    due_neg_cnt = due_neg_fp50 = due_neg_fp80 = 0
    due_neg_prob_sum = due_neg_bce_sum = 0.0

    # ECE / OCE bin accumulators
    bin_counts = np.zeros(int(n_ece_bins), dtype=np.int64)
    bin_prob_sums = np.zeros(int(n_ece_bins), dtype=np.float64)
    bin_true_sums = np.zeros(int(n_ece_bins), dtype=np.float64)

    # Per-date accumulators
    date_max_prob = np.zeros(n_rows, dtype=np.float64)
    date_unbought_max_prob = np.zeros(n_rows, dtype=np.float64)
    date_has_unbought = np.zeros(n_rows, dtype=bool)
    date_any_buy_score = np.zeros(n_rows, dtype=np.float64)
    date_noisy_or_nll = np.zeros(n_rows, dtype=np.float64)
    date_bce_mean = np.zeros(n_rows, dtype=np.float64)
    date_brier_mean = np.zeros(n_rows, dtype=np.float64)
    date_top10_prob_mean = np.zeros(n_rows, dtype=np.float64)
    date_expected_buys = np.zeros(n_rows, dtype=np.float64)
    date_has_elig = np.zeros(n_rows, dtype=bool)

    flat_y_chunks: List[np.ndarray] = []
    flat_p_chunks: List[np.ndarray] = []

    for s0 in range(0, n_rows, int(chunk_size)):
        s1 = min(n_rows, s0 + int(chunk_size))
        lg_c = lg[s0:s1]
        alw_c = alw[s0:s1]
        tgt_c = tgt[s0:s1] & alw_c
        neg_d_c = neg_date[s0:s1]

        if bool(alw_c.any()) and not bool(np.isfinite(lg_c[alw_c]).all()):
            raise ValueError("Eligible logits must be finite for probabilistic evaluation.")

        safe_z = np.where(alw_c, lg_c, 0.0)
        probs_c = np.where(alw_c, _stable_sigmoid(safe_z), 0.0)
        bce_c = np.where(alw_c, _stable_bce_from_logits(safe_z, tgt_c), 0.0)
        brier_c = np.where(alw_c, (probs_c - tgt_c.astype(np.float64)) ** 2, 0.0)
        sp_c = np.where(alw_c, _stable_softplus(safe_z), 0.0)

        elig_cnt = alw_c.sum(axis=1)
        has_e = elig_cnt > 0
        date_has_elig[s0:s1] = has_e
        date_bce_mean[s0:s1] = np.where(has_e, bce_c.sum(axis=1) / np.maximum(elig_cnt, 1), 0.0)
        date_brier_mean[s0:s1] = np.where(has_e, brier_c.sum(axis=1) / np.maximum(elig_cnt, 1), 0.0)

        # Date-level summaries
        row_s = sp_c.sum(axis=1)  # == -log(prod(1 - p_c))
        date_any_buy_score[s0:s1] = row_s
        date_expected_buys[s0:s1] = probs_c.sum(axis=1)

        low = -np.log(-np.expm1(-np.clip(row_s, np.finfo(float).eps, _LN2)))
        high = -np.log1p(-np.exp(-np.maximum(row_s, _LN2)))
        pos_dnll = np.where(row_s <= _LN2, low, high)
        tiny = has_e & (row_s < np.finfo(float).eps)
        if tiny.any():
            pos_dnll[tiny] = -np.logaddexp.reduce(np.where(alw_c[tiny], lg_c[tiny], -np.inf), axis=1)
        date_noisy_or_nll[s0:s1] = np.where(has_e, np.where(neg_d_c, row_s, pos_dnll), 0.0)

        masked_p_for_max = np.where(alw_c, probs_c, -1.0)
        max_p = masked_p_for_max.max(axis=1)
        date_max_prob[s0:s1] = np.where(has_e, max_p, 0.0)

        k_top = min(10, probs_c.shape[1])
        if k_top > 0:
            part = np.partition(masked_p_for_max, -k_top, axis=1)[:, -k_top:]
            valid_top = part >= 0.0
            top_sum = np.where(valid_top, part, 0.0).sum(axis=1)
            top_cnt = np.maximum(valid_top.sum(axis=1), 1)
            date_top10_prob_mean[s0:s1] = np.where(has_e, top_sum / top_cnt, 0.0)

        neg_item_c = alw_c & (~tgt_c)
        pos_item_c = alw_c & tgt_c
        has_unb_c = neg_item_c.any(axis=1)
        date_has_unbought[s0:s1] = has_unb_c
        date_unbought_max_prob[s0:s1] = np.where(
            has_unb_c, np.where(neg_item_c, probs_c, -1.0).max(axis=1), 0.0
        )
        alw_pos_d = alw_c & (~neg_d_c)[:, None]
        alw_neg_d = alw_c & neg_d_c[:, None]
        neg_item_pos_d = neg_item_c & (~neg_d_c)[:, None]
        neg_item_neg_d = neg_item_c & neg_d_c[:, None]

        n_elig_all += int(alw_c.sum())
        n_elig_pos_dates += int(alw_pos_d.sum())
        n_elig_neg_dates += int(alw_neg_d.sum())
        n_pos_items += int(pos_item_c.sum())
        n_neg_items += int(neg_item_c.sum())

        bce_sum_all += float(bce_c.sum())
        bce_sum_pos_dates += float(bce_c[~neg_d_c].sum())
        bce_sum_neg_dates += float(bce_c[neg_d_c].sum())
        bce_sum_neg_items += float(bce_c[neg_item_c].sum())
        bce_sum_pos_items += float(bce_c[pos_item_c].sum())

        brier_sum_all += float(brier_c.sum())
        brier_sum_pos_dates += float(brier_c[~neg_d_c].sum())
        brier_sum_neg_dates += float(brier_c[neg_d_c].sum())
        brier_sum_neg_items += float(brier_c[neg_item_c].sum())

        prob_sum_pos_items += float(probs_c[pos_item_c].sum())
        prob_sum_neg_items += float(probs_c[neg_item_c].sum())
        prob_sum_neg_dates += float(probs_c[alw_neg_d].sum())

        if item_dd is not None:
            idd_c = item_dd[s0:s1]
            rb_m = neg_item_c & (idd_c < -1e-6)
            due_m = neg_item_c & (idd_c > 1e-6)
            if bool(rb_m.any()):
                rb_neg_cnt += int(rb_m.sum())
                rb_neg_prob_sum += float(probs_c[rb_m].sum())
                rb_neg_bce_sum += float(bce_c[rb_m].sum())
                rb_neg_brier_sum += float(brier_c[rb_m].sum())
                rb_neg_fp50 += int((probs_c[rb_m] >= 0.5).sum())
                rb_neg_fp80 += int((probs_c[rb_m] >= 0.8).sum())
            if bool(due_m.any()):
                due_neg_cnt += int(due_m.sum())
                due_neg_prob_sum += float(probs_c[due_m].sum())
                due_neg_bce_sum += float(bce_c[due_m].sum())
                due_neg_fp50 += int((probs_c[due_m] >= 0.5).sum())
                due_neg_fp80 += int((probs_c[due_m] >= 0.8).sum())

        for tau, tk in zip(tau_list, tau_keys, strict=True):
            fp_all = neg_item_c & (probs_c >= tau)
            fp_pd = neg_item_pos_d & (probs_c >= tau)
            fp_nd = neg_item_neg_d & (probs_c >= tau)
            cfp_count_all[tk] += int(fp_all.sum())
            cfp_count_pos_dates[tk] += int(fp_pd.sum())
            cfp_count_neg_dates[tk] += int(fp_nd.sum())
            if bool(fp_all.any()):
                cfp_nll_all[tk] += float(sp_c[fp_all].sum())
                cfp_brier_all[tk] += float((probs_c[fp_all] ** 2).sum())
            if bool(fp_nd.any()):
                cfp_nll_neg_dates[tk] += float(sp_c[fp_nd].sum())
            neg_date_alarms[tk] += int((neg_d_c & has_e & (max_p >= tau)).sum())

        flat_p = probs_c[alw_c]
        flat_y = tgt_c[alw_c]
        if len(flat_p):
            bin_idx = np.minimum((flat_p * int(n_ece_bins)).astype(np.int64), int(n_ece_bins) - 1)
            bin_counts += np.bincount(bin_idx, minlength=int(n_ece_bins))
            bin_prob_sums += np.bincount(bin_idx, weights=flat_p, minlength=int(n_ece_bins))
            bin_true_sums += np.bincount(bin_idx, weights=flat_y.astype(np.float64), minlength=int(n_ece_bins))
            if compute_item_auc:
                flat_p_chunks.append(lg_c[alw_c])
                flat_y_chunks.append(flat_y.astype(np.uint8, copy=False))

    n_pos_dates = int(pos_date.sum())
    n_neg_dates = int(neg_date.sum())
    valid_pos_d = pos_date & date_has_elig
    valid_neg_d = neg_date & date_has_elig
    n_valid_all_d = int(date_has_elig.sum())
    n_valid_pos_d = int(valid_pos_d.sum())
    n_valid_neg_d = int(valid_neg_d.sum())

    if n_elig_all > 0:
        nonempty = bin_counts > 0
        avg_conf = np.zeros(int(n_ece_bins), dtype=np.float64)
        avg_acc = np.zeros(int(n_ece_bins), dtype=np.float64)
        avg_conf[nonempty] = bin_prob_sums[nonempty] / bin_counts[nonempty]
        avg_acc[nonempty] = bin_true_sums[nonempty] / bin_counts[nonempty]
        weights = bin_counts / float(n_elig_all)
        ece = float(np.sum(weights * np.abs(avg_conf - avg_acc)))
        oce = float(np.sum(weights * np.maximum(0.0, avg_conf - avg_acc)))
    else:
        ece = 0.0
        oce = 0.0

    if n_valid_neg_d > 0:
        nd_max = date_max_prob[valid_neg_d]
        neg_date_max_prob_mean = float(np.mean(nd_max))
        neg_date_max_prob_p90 = float(np.percentile(nd_max, 90))
        neg_date_max_prob_p95 = float(np.percentile(nd_max, 95))
        neg_date_max_prob_max = float(np.max(nd_max))
        neg_date_top10_mean = float(np.mean(date_top10_prob_mean[valid_neg_d]))
        neg_date_exp_buys = float(np.mean(date_expected_buys[valid_neg_d]))
    else:
        neg_date_max_prob_mean = 0.0
        neg_date_max_prob_p90 = 0.0
        neg_date_max_prob_p95 = 0.0
        neg_date_max_prob_max = 0.0
        neg_date_top10_mean = 0.0
        neg_date_exp_buys = 0.0

    date_y = pos_date[date_has_elig].astype(np.uint8)
    date_roc_max, date_pr_max = _safe_auc(date_y, date_max_prob[date_has_elig])
    date_roc_any, date_pr_any = _safe_auc(date_y, date_any_buy_score[date_has_elig])
    if compute_item_auc and flat_y_chunks:
        item_roc, item_pr = _safe_auc(np.concatenate(flat_y_chunks), np.concatenate(flat_p_chunks))
    else:
        item_roc, item_pr = None, None

    mean_p_pos = float(prob_sum_pos_items / n_pos_items) if n_pos_items > 0 else 0.0
    mean_p_neg = float(prob_sum_neg_items / n_neg_items) if n_neg_items > 0 else 0.0
    mean_p_neg_dates = float(prob_sum_neg_dates / n_elig_neg_dates) if n_elig_neg_dates > 0 else 0.0

    result: Dict[str, Any] = {
        "total_queries": int(n_rows),
        "positive_dates": n_pos_dates,
        "negative_dates": n_neg_dates,
        "eligible_pairs_all": n_elig_all,
        "positive_items": n_pos_items,
        "negative_items": n_neg_items,
        # Proper scoring rules (strictly penalize confident wrong predictions)
        "bce_all": float(bce_sum_all / max(n_elig_all, 1)),
        "bce_pos_dates": float(bce_sum_pos_dates / max(n_elig_pos_dates, 1)),
        "bce_neg_dates": float(bce_sum_neg_dates / max(n_elig_neg_dates, 1)),
        "bce_neg_items": float(bce_sum_neg_items / max(n_neg_items, 1)),
        "bce_pos_items": float(bce_sum_pos_items / max(n_pos_items, 1)),
        "brier_all": float(brier_sum_all / max(n_elig_all, 1)),
        "brier_pos_dates": float(brier_sum_pos_dates / max(n_elig_pos_dates, 1)),
        "brier_neg_dates": float(brier_sum_neg_dates / max(n_elig_neg_dates, 1)),
        "brier_neg_items": float(brier_sum_neg_items / max(n_neg_items, 1)),
        # Un-diluted date-level Noisy-OR NLL (on empty dates = sum_c -log(1 - p_c))
        "noisy_or_date_nll_all": float(date_noisy_or_nll[date_has_elig].sum() / max(n_valid_all_d, 1)),
        "noisy_or_date_nll_pos_dates": float(date_noisy_or_nll[valid_pos_d].sum() / max(n_valid_pos_d, 1)),
        "noisy_or_date_nll_neg_dates": float(date_noisy_or_nll[valid_neg_d].sum() / max(n_valid_neg_d, 1)),
        # Negative-date confidence profile
        "neg_date_max_prob_mean": neg_date_max_prob_mean,
        "neg_date_max_prob_p90": neg_date_max_prob_p90,
        "neg_date_max_prob_p95": neg_date_max_prob_p95,
        "neg_date_max_prob_max": neg_date_max_prob_max,
        "neg_date_top10_prob_mean": neg_date_top10_mean,
        "neg_date_expected_false_buys_mean": neg_date_exp_buys,
        # Worst-case wrong confidence on NOT-purchased products (across ALL dates & specifically on real order dates)
        "unbought_valid_dates": int(date_has_unbought.sum()),
        "pos_date_unbought_valid_dates": int((valid_pos_d & date_has_unbought).sum()),
        "unbought_max_prob_mean": (
            float(np.mean(date_unbought_max_prob[date_has_unbought])) if bool(date_has_unbought.any()) else None
        ),
        "unbought_max_prob_p95": (
            float(np.percentile(date_unbought_max_prob[date_has_unbought], 95))
            if bool(date_has_unbought.any())
            else None
        ),
        "unbought_max_prob_max": (
            float(np.max(date_unbought_max_prob[date_has_unbought])) if bool(date_has_unbought.any()) else None
        ),
        "unbought_fp_rate@0.5": (
            float((date_unbought_max_prob[date_has_unbought] >= 0.5).mean())
            if bool(date_has_unbought.any())
            else None
        ),
        "unbought_fp_rate@0.8": (
            float((date_unbought_max_prob[date_has_unbought] >= 0.8).mean())
            if bool(date_has_unbought.any())
            else None
        ),
        "pos_date_unbought_max_prob_mean": (
            float(np.mean(date_unbought_max_prob[valid_pos_d & date_has_unbought]))
            if bool((valid_pos_d & date_has_unbought).any())
            else None
        ),
        "pos_date_unbought_max_prob_p95": (
            float(np.percentile(date_unbought_max_prob[valid_pos_d & date_has_unbought], 95))
            if bool((valid_pos_d & date_has_unbought).any())
            else None
        ),
        "pos_date_unbought_max_prob_max": (
            float(np.max(date_unbought_max_prob[valid_pos_d & date_has_unbought]))
            if bool((valid_pos_d & date_has_unbought).any())
            else None
        ),
        # Calibration & overconfidence
        "ece_15": ece,
        "overconfidence_error_15": oce,
        "mean_prob_pos_items": mean_p_pos,
        "mean_prob_neg_items": mean_p_neg,
        "mean_prob_neg_dates": mean_p_neg_dates,
        "pos_neg_prob_gap": mean_p_pos - mean_p_neg,
        # Joint discrimination across positive + negative dates
        "item_roc_auc": item_roc,
        "item_pr_auc": item_pr,
        "date_buy_roc_auc_max_prob": date_roc_max,
        "date_buy_pr_auc_max_prob": date_pr_max,
        "date_buy_roc_auc_any_buy": date_roc_any,
        "date_buy_pr_auc_any_buy": date_pr_any,
    }

    for tau, tk in zip(tau_list, tau_keys, strict=True):
        result[f"confident_fp_count@{tk}"] = int(cfp_count_all[tk])
        result[f"confident_fp_count_pos_dates@{tk}"] = int(cfp_count_pos_dates[tk])
        result[f"confident_fp_count_neg_dates@{tk}"] = int(cfp_count_neg_dates[tk])
        result[f"confident_fp_rate@{tk}"] = float(cfp_count_all[tk] / max(n_neg_items, 1))
        result[f"confident_fp_nll_per_query@{tk}"] = float(cfp_nll_all[tk] / max(n_valid_all_d, 1))
        result[f"confident_fp_nll_per_neg_date@{tk}"] = float(cfp_nll_neg_dates[tk] / max(n_valid_neg_d, 1))
        result[f"confident_fp_brier_per_query@{tk}"] = float(cfp_brier_all[tk] / max(n_valid_all_d, 1))
        result[f"neg_date_false_alarm_rate@{tk}"] = float(neg_date_alarms[tk] / max(n_valid_neg_d, 1))

        # Date-level Buy vs. No-Buy classification using max_c p_c >= tau
        pred_buy = date_has_elig & (date_max_prob >= tau)
        tp = int((valid_pos_d & pred_buy).sum())
        fp = int((valid_neg_d & pred_buy).sum())
        tn = int((valid_neg_d & (~pred_buy)).sum())
        fn = int((valid_pos_d & (~pred_buy)).sum())
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        acc = float((tp + tn) / max(n_valid_all_d, 1))
        f1 = float(2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        result[f"date_buy_accuracy@{tk}"] = acc
        result[f"date_buy_precision@{tk}"] = prec
        result[f"date_buy_recall@{tk}"] = rec
        result[f"date_no_buy_specificity@{tk}"] = spec
        result[f"date_buy_f1@{tk}"] = f1

    # Explicit replenishment-cycle subset slices (when timing features are provided)
    slices: Dict[str, Any] = {}
    if cust_dd is not None:
        def _date_slice(mask_d: np.ndarray) -> Dict[str, Any]:
            m = mask_d & date_has_elig
            cnt = int(m.sum())
            if cnt == 0:
                return {"queries": 0}
            mx = date_max_prob[m]
            return {
                "queries": cnt,
                "bce_mean": float(date_bce_mean[m].mean()),
                "brier_mean": float(date_brier_mean[m].mean()),
                "noisy_or_date_nll_mean": float(date_noisy_or_nll[m].mean()),
                "max_prob_mean": float(mx.mean()),
                "max_prob_p95": float(np.percentile(mx, 95)),
                "expected_buys_mean": float(date_expected_buys[m].mean()),
                "pred_buy_rate@0.5": float((mx >= 0.5).mean()),
                "pred_buy_rate@0.8": float((mx >= 0.8).mean()),
            }

        slices["pre_due_neg_dates"] = _date_slice(neg_date & (cust_dd < -1e-6))
        slices["due_or_overdue_neg_dates"] = _date_slice(neg_date & (cust_dd >= -1e-6))
        slices["pre_due_pos_dates"] = _date_slice(pos_date & (cust_dd < -1e-6))
        slices["due_or_overdue_pos_dates"] = _date_slice(pos_date & (cust_dd >= -1e-6))

    if item_dd is not None:
        slices["recently_bought_neg_items"] = {
            "count": rb_neg_cnt,
            "mean_prob": float(rb_neg_prob_sum / max(rb_neg_cnt, 1)),
            "bce_mean": float(rb_neg_bce_sum / max(rb_neg_cnt, 1)),
            "brier_mean": float(rb_neg_brier_sum / max(rb_neg_cnt, 1)),
            "cfp_rate@0.5": float(rb_neg_fp50 / max(rb_neg_cnt, 1)),
            "cfp_rate@0.8": float(rb_neg_fp80 / max(rb_neg_cnt, 1)),
        }
        slices["due_or_overdue_neg_items"] = {
            "count": due_neg_cnt,
            "mean_prob": float(due_neg_prob_sum / max(due_neg_cnt, 1)),
            "bce_mean": float(due_neg_bce_sum / max(due_neg_cnt, 1)),
            "cfp_rate@0.5": float(due_neg_fp50 / max(due_neg_cnt, 1)),
            "cfp_rate@0.8": float(due_neg_fp80 / max(due_neg_cnt, 1)),
        }

    if slices:
        result["slices"] = slices

    return result


def _fit_platt_2param_chunked(
    logits: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray,
    *,
    max_iter: int = 25,
    l2_reg: float = 1e-6,
    chunk_size: int = 2048,
) -> Tuple[float, float, float]:
    """Fit exact 2-parameter logistic Platt scaling `z_cal = a * z + b` (a > 0) minimizing NLL.

    Uses chunked exact Newton-Raphson with backtracking line search so peak memory stays small
    even on tens of millions of `(query, candidate)` pairs.
    """
    n_rows = logits.shape[0]
    n_total = 0
    n_pos = 0
    for s0 in range(0, n_rows, int(chunk_size)):
        m_c = mask[s0 : s0 + int(chunk_size)]
        n_total += int(m_c.sum())
        n_pos += int((targets[s0 : s0 + int(chunk_size)] & m_c).sum())
    if n_total == 0:
        return 1.0, 0.0, 0.0
    if n_pos in (0, n_total):
        b = math.log((n_pos + 0.5) / (n_total - n_pos + 0.5))
        nll = float(np.logaddexp(0.0, -b if n_pos else b))
        return 0.0, b, nll

    # Initialize from empirical base-rate log-odds with slope a = 1.0
    base_p = float(np.clip(n_pos / float(n_total), 1e-6, 1.0 - 1e-6))
    a_init = 1.0
    b_init = math.log(base_p / (1.0 - base_p))
    inv_n = 1.0 / float(n_total)

    def _run_newton(eval_fn) -> Tuple[float, float, float]:
        a = a_init
        b = b_init
        cur_loss, grad, hess = eval_fn(a, b)
        for _ in range(int(max_iter)):
            if float(np.linalg.norm(grad)) < 1e-7:
                break
            try:
                step = np.linalg.solve(hess + np.eye(2) * 1e-8, grad)
            except np.linalg.LinAlgError:
                break
            # Backtracking line search keeping a > 0.05
            alpha = 1.0
            accepted = False
            for _ in range(12):
                cand_a = max(0.05, a - alpha * float(step[0]))
                cand_b = float(np.clip(b - alpha * float(step[1]), -30.0, 30.0))
                cand_loss, cand_grad, cand_hess = eval_fn(cand_a, cand_b)
                if cand_loss <= cur_loss + 1e-12:
                    a, b = cand_a, cand_b
                    cur_loss, grad, hess = cand_loss, cand_grad, cand_hess
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break
        return float(a), float(b), float(cur_loss)

    def _assemble_lgh(
        a_v: float, b_v: float, loss_sum: float, g_a: float, g_b: float, h_aa: float, h_ab: float, h_bb: float
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        loss = loss_sum * inv_n + 0.5 * l2_reg * ((a_v - 1.0) ** 2 + b_v**2)
        grad = np.array([g_a * inv_n + l2_reg * (a_v - 1.0), g_b * inv_n + l2_reg * b_v], dtype=np.float64)
        hess = np.array(
            [
                [h_aa * inv_n + l2_reg, h_ab * inv_n],
                [h_ab * inv_n, h_bb * inv_n + l2_reg],
            ],
            dtype=np.float64,
        )
        return loss, grad, hess

    # Try chunked CUDA float64 Newton-Raphson; fall back cleanly to CPU on ANY CUDA allocation/runtime error.
    if n_total >= 500_000 and torch.cuda.is_available():
        z_dev: Optional[torch.Tensor] = None
        y_dev: Optional[torch.Tensor] = None
        try:
            with torch.no_grad():
                z_chunks = []
                y_chunks = []
                for s0 in range(0, n_rows, int(chunk_size)):
                    s1 = min(n_rows, s0 + int(chunk_size))
                    m_c = mask[s0:s1]
                    if bool(m_c.any()):
                        z_chunks.append(logits[s0:s1][m_c].astype(np.float64, copy=False))
                        y_chunks.append(targets[s0:s1][m_c].astype(np.uint8, copy=False))
                z_dev = torch.from_numpy(np.concatenate(z_chunks)).to(device="cuda", dtype=torch.float64)
                y_dev = torch.from_numpy(np.concatenate(y_chunks)).to(device="cuda", dtype=torch.float64)
                del z_chunks, y_chunks

            cuda_chunk = 4_000_000

            def _cuda_lgh(a_v: float, b_v: float) -> Tuple[float, np.ndarray, np.ndarray]:
                assert z_dev is not None and y_dev is not None
                with torch.no_grad():
                    acc = torch.zeros(6, device=z_dev.device, dtype=torch.float64)
                    n_el = int(z_dev.numel())
                    for c0 in range(0, n_el, cuda_chunk):
                        zc_sub = z_dev[c0 : c0 + cuda_chunk]
                        yc_sub = y_dev[c0 : c0 + cuda_chunk]
                        zc = a_v * zc_sub + b_v
                        p = torch.sigmoid(zc)
                        diff = p - yc_sub
                        w = p * (1.0 - p)
                        acc[0] += torch.nn.functional.binary_cross_entropy_with_logits(zc, yc_sub, reduction="sum")
                        acc[1] += torch.dot(diff, zc_sub)
                        acc[2] += diff.sum()
                        acc[3] += torch.dot(w, zc_sub * zc_sub)
                        acc[4] += torch.dot(w, zc_sub)
                        acc[5] += w.sum()
                    stats = acc.cpu().numpy()
                return _assemble_lgh(a_v, b_v, *(float(x) for x in stats))

            return _run_newton(_cuda_lgh)
        except RuntimeError:
            del z_dev, y_dev
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except RuntimeError:
                    pass

    flat_z_cpu: Optional[np.ndarray] = None
    flat_y_cpu: Optional[np.ndarray] = None
    if n_total <= 4_000_000:
        z_chunks = []
        y_chunks = []
        for s0 in range(0, n_rows, int(chunk_size)):
            s1 = min(n_rows, s0 + int(chunk_size))
            m_c = mask[s0:s1]
            if bool(m_c.any()):
                z_chunks.append(logits[s0:s1][m_c].astype(np.float64, copy=False))
                y_chunks.append(targets[s0:s1][m_c].astype(np.float64, copy=False))
        flat_z_cpu = np.concatenate(z_chunks)
        flat_y_cpu = np.concatenate(y_chunks)

    def _cpu_lgh(a_v: float, b_v: float) -> Tuple[float, np.ndarray, np.ndarray]:
        if flat_z_cpu is not None and flat_y_cpu is not None:
            zc = a_v * flat_z_cpu + b_v
            p = _stable_sigmoid(zc)
            loss_sum = float(_stable_bce_from_logits(zc, flat_y_cpu).sum())
            diff = p - flat_y_cpu
            w = p * (1.0 - p)
            g_a = float(np.dot(diff, flat_z_cpu))
            g_b = float(diff.sum())
            h_aa = float(np.dot(w, flat_z_cpu * flat_z_cpu))
            h_ab = float(np.dot(w, flat_z_cpu))
            h_bb = float(w.sum())
        else:
            loss_sum = 0.0
            g_a = g_b = 0.0
            h_aa = h_ab = h_bb = 0.0
            for s0 in range(0, n_rows, int(chunk_size)):
                s1 = min(n_rows, s0 + int(chunk_size))
                m_c = mask[s0:s1]
                if not bool(m_c.any()):
                    continue
                z = logits[s0:s1][m_c].astype(np.float64, copy=False)
                y = targets[s0:s1][m_c].astype(np.float64, copy=False)
                zc = a_v * z + b_v
                p = _stable_sigmoid(zc)
                loss_sum += float(_stable_bce_from_logits(zc, y).sum())
                diff = p - y
                w = p * (1.0 - p)
                g_a += float(np.dot(diff, z))
                g_b += float(diff.sum())
                h_aa += float(np.dot(w, z * z))
                h_ab += float(np.dot(w, z))
                h_bb += float(w.sum())
        return _assemble_lgh(a_v, b_v, loss_sum, g_a, g_b, h_aa, h_ab, h_bb)

    return _run_newton(_cpu_lgh)


def fit_oof_platt_calibration(
    logits: Union[torch.Tensor, np.ndarray],
    *,
    target_bn: Union[torch.Tensor, np.ndarray],
    allowed_bn: Union[torch.Tensor, np.ndarray],
    customer_ids: Sequence[str],
    n_folds: int = 2,
    chunk_size: int = 2048,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Customer-grouped OOF Platt calibration (`z_cal = a * z + b`, `a > 0`) minimizing unweighted NLL."""
    lg = _to_numpy_2d(logits, np.float64)
    tgt = _to_numpy_2d(target_bn, bool)
    alw = _to_numpy_2d(allowed_bn, bool)
    folds = _customer_fold_assignment(customer_ids, n_folds=n_folds)

    oof_cal = np.full_like(lg, -np.inf, dtype=np.float64)
    fold_records: List[Dict[str, Any]] = []
    for f in range(int(n_folds)):
        val_m = folds == f
        fit_m = ~val_m
        a_f, b_f, fit_nll = _fit_platt_2param_chunked(
            lg[fit_m], tgt[fit_m], alw[fit_m], chunk_size=chunk_size
        )
        z_safe = np.where(alw[val_m], lg[val_m], 0.0)
        oof_cal[val_m] = np.where(alw[val_m], a_f * z_safe + b_f, -np.inf)
        fold_records.append(
            {
                "fold": f,
                "oof_queries": int(val_m.sum()),
                "fit_queries": int(fit_m.sum()),
                "a": float(a_f),
                "b": float(b_f),
                "fit_nll": float(fit_nll),
                "single_class": a_f == 0.0,
            }
        )

    a_full, b_full, full_nll = _fit_platt_2param_chunked(lg, tgt, alw, chunk_size=chunk_size)
    meta = {
        "n_folds": int(n_folds),
        "customer_grouped_oof": True,
        "folds": fold_records,
        "deployment_full_fit": {"a": float(a_full), "b": float(b_full), "nll": float(full_nll), "single_class": a_full == 0.0},
    }
    return torch.from_numpy(oof_cal.astype(np.float32)), meta


def fit_oof_probability_blend(
    s_main: Union[torch.Tensor, np.ndarray],
    s_unseen: Union[torch.Tensor, np.ndarray],
    *,
    allowed_bn: Union[torch.Tensor, np.ndarray],
    unseen_bn: Union[torch.Tensor, np.ndarray],
    target_bn: Union[torch.Tensor, np.ndarray],
    customer_ids: Sequence[str],
    n_folds: int = 2,
    chunk_size: int = 2048,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Customer-grouped OOF NLL-calibrated probability blend for repeat (`s_main`) + unseen (`s_unseen`).

    Fits `(a_rep, b_rep)` on eligible repeat items (`allowed & ~unseen`) and `(a_uns, b_uns)` on
    eligible unseen items (`allowed & unseen`) strictly on out-of-fold customers so every eligible
    candidate receives a calibrated log-odds on one unified probability scale across positive AND
    all-negative dates.
    """
    sm = _to_numpy_2d(s_main, np.float64)
    su = _to_numpy_2d(s_unseen, np.float64)
    alw = _to_numpy_2d(allowed_bn, bool)
    uns = _to_numpy_2d(unseen_bn, bool)
    tgt = _to_numpy_2d(target_bn, bool)
    rep_m = alw & (~uns)
    uns_m = alw & uns
    folds = _customer_fold_assignment(customer_ids, n_folds=n_folds)

    oof_cal = np.full_like(sm, -np.inf, dtype=np.float64)
    fold_records: List[Dict[str, Any]] = []
    for f in range(int(n_folds)):
        val_m = folds == f
        fit_m = ~val_m
        a_r, b_r, nll_r = _fit_platt_2param_chunked(
            sm[fit_m], tgt[fit_m], rep_m[fit_m], chunk_size=chunk_size
        )
        a_u, b_u, nll_u = _fit_platt_2param_chunked(
            su[fit_m], tgt[fit_m], uns_m[fit_m], chunk_size=chunk_size
        )
        sm_safe = np.where(rep_m[val_m], sm[val_m], 0.0)
        su_safe = np.where(uns_m[val_m], su[val_m], 0.0)
        comb = np.where(uns[val_m], a_u * su_safe + b_u, a_r * sm_safe + b_r)
        oof_cal[val_m] = np.where(alw[val_m], comb, -np.inf)
        fold_records.append(
            {
                "fold": f,
                "oof_queries": int(val_m.sum()),
                "fit_queries": int(fit_m.sum()),
                "a_repeat": float(a_r),
                "b_repeat": float(b_r),
                "fit_nll_repeat": float(nll_r),
                "single_class_repeat": a_r == 0.0,
                "a_unseen": float(a_u),
                "b_unseen": float(b_u),
                "fit_nll_unseen": float(nll_u),
                "single_class_unseen": a_u == 0.0,
            }
        )

    a_r_f, b_r_f, nll_r_f = _fit_platt_2param_chunked(sm, tgt, rep_m, chunk_size=chunk_size)
    a_u_f, b_u_f, nll_u_f = _fit_platt_2param_chunked(su, tgt, uns_m, chunk_size=chunk_size)
    meta = {
        "n_folds": int(n_folds),
        "customer_grouped_oof": True,
        "folds": fold_records,
        "deployment_full_fit": {
            "a_repeat": float(a_r_f),
            "b_repeat": float(b_r_f),
            "nll_repeat": float(nll_r_f),
            "a_unseen": float(a_u_f),
            "b_unseen": float(b_u_f),
            "nll_unseen": float(nll_u_f),
        },
    }
    return torch.from_numpy(oof_cal.astype(np.float32)), meta


def evaluate_combined_pos_neg_predictions(
    logits: torch.Tensor,
    *,
    target_bn: torch.Tensor,
    new_target_bn: torch.Tensor,
    allowed_bn: torch.Tensor,
    customer_ids: Sequence[str],
    is_negative_date: torch.Tensor,
    cust_due_delta_norm: Optional[Union[torch.Tensor, np.ndarray]] = None,
    item_due_delta_norm: Optional[Union[torch.Tensor, np.ndarray]] = None,
    thresholds: Sequence[float] = DEFAULT_CONFIDENCE_THRESHOLDS,
    compute_item_auc: bool = True,
    save_pos_ranking_npz: Optional[Path] = None,
    prediction_days: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Evaluate BOTH positive-date ranking (uncorrupted by empty rows) AND full confident-error & slice metrics."""
    neg_mask = is_negative_date.bool().cpu()
    pos_mask = ~neg_mask

    pos_indices = torch.where(pos_mask)[0]
    pos_cids = [customer_ids[int(i)] for i in pos_indices.tolist()]
    pos_days = [prediction_days[int(i)] for i in pos_indices.tolist()] if prediction_days is not None else None
    ranked_pos = rank_eligible_formulations(logits[pos_mask], allowed_bn[pos_mask])
    ranking_metrics = evaluate_base_name_predictions(
        ranked_pos,
        target_bn[pos_mask],
        new_target_bn[pos_mask],
        pos_cids,
        save_path=save_pos_ranking_npz,
        prediction_days=pos_days,
    )
    confident_metrics = evaluate_confident_predictions(
        logits,
        target_bn,
        allowed_bn,
        is_negative_date=neg_mask,
        cust_due_delta_norm=cust_due_delta_norm,
        item_due_delta_norm=item_due_delta_norm,
        thresholds=thresholds,
        compute_item_auc=compute_item_auc,
    )
    return {
        "positive_date_ranking": ranking_metrics,
        "confident_prediction_metrics": confident_metrics,
    }


def _to_numpy_1d(x: Union[torch.Tensor, np.ndarray], dtype: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().float().numpy() if x.dtype == torch.bfloat16 else x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    arr = np.asarray(arr, dtype=dtype).reshape(-1)
    return arr


def _summarize_binary_gate_logits(
    z: np.ndarray,
    y_pos: np.ndarray,
    *,
    thresholds: Sequence[float] = DEFAULT_CONFIDENCE_THRESHOLDS,
    n_ece_bins: int = 15,
) -> Dict[str, Any]:
    """Compute exact proper scoring rules, calibration, ROC/PR-AUC, and FAR directly on 1D gate logits."""
    n = int(len(z))
    y64 = y_pos.astype(np.float64)
    n_pos = int(y_pos.sum())
    n_neg = n - n_pos
    if n == 0:
        return {
            "n_dates": 0,
            "n_pos_dates": 0,
            "n_neg_dates": 0,
            "actual_pos_rate": 0.0,
            "date_roc_auc": None,
            "date_pr_auc": None,
            "date_bce": 0.0,
            "date_brier": 0.0,
            "mean_prob_all": 0.0,
            "mean_prob_pos_dates": 0.0,
            "mean_prob_neg_dates": 0.0,
            "ece_15": 0.0,
            "overconfidence_error_15": 0.0,
        }
    p = _stable_sigmoid(z)
    bce = _stable_bce_from_logits(z, y64)
    brier = (p - y64) ** 2
    roc_auc, pr_auc = _safe_auc(y_pos.astype(np.uint8), z)

    bin_idx = np.minimum((p * int(n_ece_bins)).astype(np.int64), int(n_ece_bins) - 1)
    bin_cnt = np.bincount(bin_idx, minlength=int(n_ece_bins))
    bin_p = np.bincount(bin_idx, weights=p, minlength=int(n_ece_bins))
    bin_y = np.bincount(bin_idx, weights=y64, minlength=int(n_ece_bins))
    nonempty = bin_cnt > 0
    avg_conf = np.zeros(int(n_ece_bins), dtype=np.float64)
    avg_acc = np.zeros(int(n_ece_bins), dtype=np.float64)
    avg_conf[nonempty] = bin_p[nonempty] / bin_cnt[nonempty]
    avg_acc[nonempty] = bin_y[nonempty] / bin_cnt[nonempty]
    w = bin_cnt / float(n)
    ece = float(np.sum(w * np.abs(avg_conf - avg_acc)))
    oce = float(np.sum(w * np.maximum(0.0, avg_conf - avg_acc)))

    out: Dict[str, Any] = {
        "n_dates": n,
        "n_pos_dates": n_pos,
        "n_neg_dates": n_neg,
        "actual_pos_rate": float(n_pos / float(n)),
        "date_roc_auc": roc_auc,
        "date_pr_auc": pr_auc,
        "date_bce": float(np.mean(bce)),
        "date_brier": float(np.mean(brier)),
        "mean_prob_all": float(np.mean(p)),
        "mean_prob_pos_dates": float(np.mean(p[y_pos])) if n_pos > 0 else 0.0,
        "mean_prob_neg_dates": float(np.mean(p[~y_pos])) if n_neg > 0 else 0.0,
        "ece_15": ece,
        "overconfidence_error_15": oce,
    }
    for tau in thresholds:
        tk = _format_tau(float(tau))
        out[f"neg_date_false_alarm_rate@{tk}"] = float(np.mean(p[~y_pos] >= float(tau))) if n_neg > 0 else 0.0
        out[f"pos_date_recall@{tk}"] = float(np.mean(p[y_pos] >= float(tau))) if n_pos > 0 else 0.0
    return out


def evaluate_esmm_order_gate(
    esmm_order_logits_1d: Union[torch.Tensor, np.ndarray],
    is_negative_date: Union[torch.Tensor, np.ndarray],
    *,
    has_seen: Optional[Union[torch.Tensor, np.ndarray]] = None,
    bayes_logit_shift_1d: Optional[float] = None,
    thresholds: Sequence[float] = DEFAULT_CONFIDENCE_THRESHOLDS,
    n_ece_bins: int = 15,
) -> Dict[str, Any]:
    """Evaluate the discrete ESMM `p_order_1d` gate directly (without Noisy-OR or joint-logit distortion).

    Evaluates strictly on returning rows (`has_seen == True`) when `has_seen` is supplied, matching
    how `esmm_order_head` is trained and invoked at inference (`first_observed` cold-start rows do
    not pass through the `1d` order gate).
    """
    z = _to_numpy_1d(esmm_order_logits_1d, np.float64)
    neg = _to_numpy_1d(is_negative_date, bool)
    if z.shape != neg.shape:
        raise ValueError(f"Shape mismatch: esmm_order_logits_1d={z.shape}, is_negative_date={neg.shape}")
    if has_seen is not None:
        ret = _to_numpy_1d(has_seen, bool)
        if ret.shape != z.shape:
            raise ValueError(f"Shape mismatch: has_seen={ret.shape}, esmm_order_logits_1d={z.shape}")
    else:
        ret = np.ones_like(neg, dtype=bool)

    y_pos = ~neg[ret]
    z_ret = z[ret]
    out = _summarize_binary_gate_logits(z_ret, y_pos, thresholds=thresholds, n_ece_bins=n_ece_bins)
    out["n_total_dates"] = int(len(z))
    out["n_excluded_first_observed"] = int((~ret).sum())
    if bayes_logit_shift_1d is not None:
        shift = float(bayes_logit_shift_1d)
        out["bayes_logit_shift_1d"] = shift
        out["bayes_shifted"] = _summarize_binary_gate_logits(
            z_ret + shift, y_pos, thresholds=thresholds, n_ece_bins=n_ece_bins
        )
    return out


def apply_esmm_bayes_shift_logits(
    esmm_order_logits_1d: torch.Tensor,
    esmm_any_unseen_logits_1d: Optional[torch.Tensor],
    cond_main_logits: torch.Tensor,
    cond_unseen_logits: Optional[torch.Tensor],
    *,
    allowed_bn: torch.Tensor,
    unseen_bn: torch.Tensor,
    bayes_logit_shift_1d: float,
) -> torch.Tensor:
    """Apply exact closed-form Bayes log-odds shift `+log(q_-)` strictly to `esmm_order_logits_1d` and recombine."""
    alw = allowed_bn.bool().cpu()
    uns = unseen_bn.bool().cpu()
    has_seen = (alw & (~uns)).any(dim=-1)
    ord_shifted = esmm_order_logits_1d.detach().cpu().float() + float(bayes_logit_shift_1d)
    cm = cond_main_logits.detach().cpu().float()
    seen_joint = combine_esmm_logits(ord_shifted[:, None], cm)
    if cond_unseen_logits is not None:
        cu = cond_unseen_logits.detach().cpu().float()
        if esmm_any_unseen_logits_1d is not None:
            ug = esmm_any_unseen_logits_1d.detach().cpu().float()
            uns_joint = combine_esmm_unseen_logits(ord_shifted[:, None], ug[:, None], cu, has_seen[:, None])
        else:
            uns_joint = combine_esmm_logits(ord_shifted[:, None], cu)
        uns_eff = torch.where(has_seen[:, None], uns_joint, cu)
        comb = torch.where(uns, uns_eff, seen_joint)
    else:
        comb = torch.where(has_seen[:, None], seen_joint, cm)
    return comb.masked_fill(~alw, -torch.inf)


def fit_oof_esmm_gate_calibration(
    esmm_order_logits_1d: Union[torch.Tensor, np.ndarray],
    esmm_any_unseen_logits_1d: Optional[Union[torch.Tensor, np.ndarray]],
    cond_main_logits: Union[torch.Tensor, np.ndarray],
    cond_unseen_logits: Optional[Union[torch.Tensor, np.ndarray]],
    *,
    allowed_bn: Union[torch.Tensor, np.ndarray],
    unseen_bn: Union[torch.Tensor, np.ndarray],
    target_bn: Union[torch.Tensor, np.ndarray],
    is_negative_date: Union[torch.Tensor, np.ndarray],
    customer_ids: Sequence[str],
    n_folds: int = 2,
    chunk_size: int = 2048,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Customer-grouped OOF gate-level Platt calibration for ESMM models.

    Calibrates ONLY the discrete date-level gates (`esmm_order_logits_1d` on returning dates and
    `esmm_any_unseen_logits_1d` on positive returning dates) and recombines them with the untouched
    conditional item heads (`cond_main_logits`, `cond_unseen_logits`) via exact ESMM probability
    multiplication (`combine_esmm_logits`, `combine_esmm_unseen_logits`).

    Unlike joint-logit Platt scaling, this preserves exact ESMM factorization and exact within-day
    item-to-item conditional probability ratios (`P(i)/P(j)`) while adjusting for training vs.
    deployment negative-date base-rate shifts.
    """
    z_ord = _to_numpy_1d(esmm_order_logits_1d, np.float64)
    z_ug = _to_numpy_1d(esmm_any_unseen_logits_1d, np.float64) if esmm_any_unseen_logits_1d is not None else None
    cm_np = _to_numpy_2d(cond_main_logits, np.float64)
    cu_np = _to_numpy_2d(cond_unseen_logits, np.float64) if cond_unseen_logits is not None else None
    alw = _to_numpy_2d(allowed_bn, bool)
    uns = _to_numpy_2d(unseen_bn, bool)
    tgt = _to_numpy_2d(target_bn, bool)
    neg = _to_numpy_1d(is_negative_date, bool)
    pos = ~neg
    has_seen = (alw & (~uns)).any(axis=1)
    y_any_unseen = (tgt & uns & alw).any(axis=1)
    folds = _customer_fold_assignment(customer_ids, n_folds=n_folds)

    oof_ord = z_ord.copy()
    oof_ug = z_ug.copy() if z_ug is not None else None
    fold_records: List[Dict[str, Any]] = []
    for f in range(int(n_folds)):
        val_m = folds == f
        fit_m = ~val_m
        ord_fit_mask = fit_m & has_seen
        a_ord, b_ord, nll_ord = _fit_platt_2param_chunked(
            z_ord[:, None], pos[:, None], ord_fit_mask[:, None], chunk_size=chunk_size
        )
        oof_ord[val_m] = a_ord * z_ord[val_m] + b_ord

        a_ug, b_ug, nll_ug = 1.0, 0.0, 0.0
        if z_ug is not None and oof_ug is not None:
            ug_fit_mask = fit_m & has_seen & pos
            a_ug, b_ug, nll_ug = _fit_platt_2param_chunked(
                z_ug[:, None], y_any_unseen[:, None], ug_fit_mask[:, None], chunk_size=chunk_size
            )
            oof_ug[val_m] = a_ug * z_ug[val_m] + b_ug

        fold_records.append(
            {
                "fold": f,
                "oof_queries": int(val_m.sum()),
                "fit_queries": int(fit_m.sum()),
                "a_order": float(a_ord),
                "b_order": float(b_ord),
                "fit_nll_order": float(nll_ord),
                "single_class_order": a_ord == 0.0,
                "a_unseen_gate": float(a_ug),
                "b_unseen_gate": float(b_ug),
                "fit_nll_unseen_gate": float(nll_ug),
                "single_class_unseen_gate": a_ug == 0.0,
            }
        )

    a_ord_f, b_ord_f, nll_ord_f = _fit_platt_2param_chunked(
        z_ord[:, None], pos[:, None], has_seen[:, None], chunk_size=chunk_size
    )
    a_ug_f, b_ug_f, nll_ug_f = 1.0, 0.0, 0.0
    if z_ug is not None:
        a_ug_f, b_ug_f, nll_ug_f = _fit_platt_2param_chunked(
            z_ug[:, None], y_any_unseen[:, None], (has_seen & pos)[:, None], chunk_size=chunk_size
        )

    ord_t = torch.from_numpy(oof_ord.astype(np.float32))
    cm_t = torch.from_numpy(cm_np.astype(np.float32))
    alw_t = torch.from_numpy(alw)
    uns_t = torch.from_numpy(uns)
    has_seen_t = torch.from_numpy(has_seen)
    seen_joint = combine_esmm_logits(ord_t[:, None], cm_t)
    if cu_np is not None:
        cu_t = torch.from_numpy(cu_np.astype(np.float32))
        if oof_ug is not None:
            ug_t = torch.from_numpy(oof_ug.astype(np.float32))
            uns_joint = combine_esmm_unseen_logits(ord_t[:, None], ug_t[:, None], cu_t, has_seen_t[:, None])
        else:
            uns_joint = combine_esmm_logits(ord_t[:, None], cu_t)
        uns_eff = torch.where(has_seen_t[:, None], uns_joint, cu_t)
        oof_comb = torch.where(uns_t, uns_eff, seen_joint)
    else:
        oof_comb = torch.where(has_seen_t[:, None], seen_joint, cm_t)
    oof_comb = oof_comb.masked_fill(~alw_t, -torch.inf)

    meta = {
        "calibration_mode": "esmm_gate_oof",
        "n_folds": int(n_folds),
        "customer_grouped_oof": True,
        "folds": fold_records,
        "oof_order_gate_metrics": evaluate_esmm_order_gate(oof_ord, neg, has_seen=has_seen),
        "deployment_full_fit": {
            "a_order": float(a_ord_f),
            "b_order": float(b_ord_f),
            "nll_order": float(nll_ord_f),
            "a_unseen_gate": float(a_ug_f),
            "b_unseen_gate": float(b_ug_f),
            "nll_unseen_gate": float(nll_ug_f),
        },
    }
    return oof_comb, meta
