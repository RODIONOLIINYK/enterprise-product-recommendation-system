"""Wave 2 building blocks for `v2_full` (strictly leak-free, zero held-out Test access):

1. `WeightedRankerLoss`: Exact per-basket weighted generalization of `RankerLoss` (BCE + listwise
   softmax CE) that reduces identically to `RankerLoss` when `sample_weight` is `None` or all-ones.
2. `compute_recency_sample_weights`: Strictly train-only exponential time-decay basket weights
   (`w_i = max(min_weight, 2^(-(T_cutoff - d_i) / half_life_days))`, mean-normalized to `1.0`).
3. `ensure_v2_sequences_for_length`: Builds and caches longer strictly point-in-time base-name
   purchase sequences (`seq_len = 64`, `96`, ...) directly from `cleaned_purchases.csv` (< TEST_START_V2)
   and `items.csv` without rebuilding the 12 GB `cand_38.npy` memmap.
"""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from recommender.artifacts import json_digest
from recommender.catalogue import RollingCandidatePool
from recommender.experiments.roadmap_v2.dated_baskets import validate_dated_split
from recommender.experiments.roadmap_v2.native_base_name import observed_pack_ids
from recommender.experiments.roadmap_v2.stage5_base_entity import build_base_name_sequences
from recommender.sequences import PURCHASE_DATE_ORIGIN
from recommender.shared_data import atomic_torch_save
from recommender.train_retriever import get_device

from .config import PREPARED_ROOT, TEST_START_V2, TRAIN_CUTOFF_V2

SEQUENCE_BUILDER_VERSION = "v2_seq_builder_v1"


def is_tpu_device(dev: torch.device) -> bool:
    """Return True when `dev` targets a TPU backend (`xla` via torch_xla or native `tpu`)."""
    return dev.type in ("xla", "tpu")


def supports_native_bf16(dev: torch.device) -> bool:
    """Return True only when hardware supports native bfloat16 (no software emulation)."""
    if dev.type == "cuda":
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    if is_tpu_device(dev):
        return True
    return False


def _try_get_tpu_device(preferred: Optional[str] = None) -> Optional[torch.device]:
    """Resolve an active Colab/Cloud TPU device via `torch_xla` or native `torch_tpu`."""
    if preferred != "xla":
        try:
            import torch_tpu  # noqa: F401

            return torch.device("tpu")
        except Exception:
            pass
    if preferred != "tpu":
        try:
            os.environ.setdefault("PJRT_DEVICE", "TPU")
            import torch_xla

            if hasattr(torch_xla, "device"):
                return torch_xla.device()
            import torch_xla.core.xla_model as xm

            return xm.xla_device()
        except Exception:
            pass
    return None


def resolve_wave2_device(requested_device: Optional[str] = None) -> torch.device:
    """Resolve CUDA/MPS/TPU/CPU device cleanly, supporting explicit `--device xla|tpu` and auto-detect."""
    if requested_device is not None:
        req = str(requested_device).strip().lower()
        if req in ("xla", "tpu"):
            dev = _try_get_tpu_device(preferred=req)
            if dev is None:
                raise RuntimeError(
                    f"Requested device={requested_device!r}, but no active TPU runtime "
                    "(torch_xla or torch_tpu) was found."
                )
            return dev
        return get_device(requested_device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    tpu_dev = _try_get_tpu_device()
    if tpu_dev is not None:
        return tpu_dev
    return torch.device("cpu")


def wave2_autocast_context(dev: torch.device, enabled: bool):
    """Enable native BF16 autocast on CUDA (Ampere/Ada/Hopper/Blackwell) and TPU (`xla`/`tpu`)."""
    if not enabled:
        return nullcontext()
    if dev.type == "cuda" and supports_native_bf16(dev):
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    if dev.type == "tpu":
        return torch.amp.autocast("tpu", dtype=torch.bfloat16)
    if dev.type == "xla":
        try:
            return torch.amp.autocast("xla", dtype=torch.bfloat16)
        except Exception:
            from torch_xla.amp import autocast as xla_autocast

            return xla_autocast(dev, dtype=torch.bfloat16)
    return nullcontext()


def tpu_mark_step(dev: torch.device) -> None:
    """Trigger XLA graph execution boundary on `torch_xla` devices; no-op elsewhere."""
    if dev.type != "xla":
        return
    import torch_xla

    if hasattr(torch_xla, "sync"):
        torch_xla.sync()
    else:
        import torch_xla.core.xla_model as xm

        xm.mark_step()


def tpu_optimizer_step(opt: torch.optim.Optimizer, dev: torch.device) -> None:
    """Execute optimizer step cleanly on CUDA/CPU/MPS/native-TPU and `torch_xla` TPU."""
    if dev.type == "xla":
        try:
            import torch_xla.core.xla_model as xm

            xm.optimizer_step(opt, barrier=True)
            return
        except Exception:
            opt.step()
            tpu_mark_step(dev)
            return
    opt.step()


SEQUENCE_PAYLOAD_KEYS: Tuple[str, ...] = (
    "sequence",
    "seq_rel_qty",
    "cust_median_gap_days",
    "attention_mask",
    "seq_product_ids",
    "seq_category_ids",
    "seq_subcategory_ids",
    "seq_business_line_ids",
    "seq_purchase_dates",
)


def noisy_or_date_loss(logits, candidate_mask, is_negative_date, sample_weight=None):
    """Weighted basket NLL on the routed logits, including underflow-scale positive dates."""
    # Keep float64 on CPU for reference precision; use float32 on CUDA/TPU/MPS
    # (Ada/L4 has 1:64 FP64 throughput and log-space handling below prevents float32 underflow).
    dtype = torch.float64 if logits.device.type == "cpu" else torch.float32
    z = torch.where(candidate_mask, logits, 0.0).to(dtype)
    nonempty = candidate_mask.any(dim=1)
    s = F.softplus(z).masked_fill(~candidate_mask, 0).sum(dim=1)
    # At tiny S, log(1-exp(-S)) = log(S) to machine precision. Work in
    # log space so even logits below the exp underflow limit retain a gradient.
    tiny = torch.finfo(dtype).eps
    log_sp = torch.where(z < -36, z, F.softplus(z.clamp_min(-36)).log())
    log_sp = log_sp.masked_fill(~candidate_mask, -torch.inf)
    log_s = torch.logsumexp(torch.where(nonempty[:, None], log_sp, 0.0), dim=1)
    log_two = 0.6931471805599453
    low = -torch.log(-torch.expm1(-s.clamp(min=tiny, max=log_two)))
    high = -torch.log1p(-torch.exp(-s.clamp_min(log_two)))
    positive = torch.where(s < tiny, -log_s, torch.where(s <= log_two, low, high))
    losses = torch.where(is_negative_date, s, positive)
    weights = nonempty.to(dtype)
    if sample_weight is not None:
        weights = weights * sample_weight.to(device=z.device, dtype=dtype)
    denom = weights.sum()
    return ((losses * weights).sum() / torch.where(denom > 0, denom, 1.0)).to(logits.dtype)


def esmm_order_bce_loss(
    order_logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    sample_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Weighted binary cross-entropy for ESMM scalar order-gate `P(buy any item)`."""
    dtype = torch.float64 if order_logits.device.type == "cpu" else torch.float32
    lg = order_logits.to(dtype)
    tgt = targets.to(device=lg.device, dtype=dtype)
    vm = valid_mask.to(device=lg.device, dtype=torch.bool)
    bce = F.binary_cross_entropy_with_logits(lg, tgt, reduction="none")
    w = vm.to(dtype)
    if sample_weight is not None:
        w = w * sample_weight.to(device=lg.device, dtype=dtype)
    denom = w.sum()
    return ((bce * w).sum() / torch.where(denom > 0, denom, 1.0)).to(order_logits.dtype)


class WeightedRankerLoss(nn.Module):
    """Per-basket weighted Multi-Label BCE + Listwise Softmax Cross-Entropy Loss.

    Exact generalization of `recommender.ranker.RankerLoss`:
      - Weighted BCE (`bce_reduction="mean"` or `"sum_per_basket"`):
            `"mean"` averages over valid `(basket, candidate)` entries weighted by `w_b`;
            `"sum_per_basket"` sums valid entries per basket before averaging over valid baskets.
            With `pos_weight=1.0`, BCE alone is a strictly proper scoring rule for marginal probabilities.
      - Weighted Listwise CE (`listwise_mode="softmax"` or `"rcr"`):
            - `"softmax"` (legacy): standard Softmax Cross-Entropy over positive rows only
              (`sum_{b : has_pos(b)} w_b * lw_b / sum_{b : has_pos(b)} w_b`). Trades strict
              raw-logit propriety for Top-10 ranking when combined with BCE on shared logits.
            - `"rcr"` (Regression-Compatible Listwise CE — Bai et al., CIKM 2023 / arXiv:2211.01494):
              normalizes sigmoid probabilities `q_i = sigmoid(z_i) / sum_j sigmoid(z_j)` via
              `log_softmax(logsigmoid(z))` un-normalized over positives and averaged over all
              valid rows (`-sum_i y_i * log q_i`). Shares the exact unique global minimum
              `sigmoid(z_i) = p_i*` with `pos_weight=1.0` `sum_per_basket` BCE, making the
              joint loss mathematically strictly proper on raw logits while preserving listwise
              ranking gradients.
      - Optional confident false-positive focal penalty (`confident_fp_weight > 0`):
            p^gamma * (-log(1 - p)) on negative valid entries (`y == 0`), sharply penalizing
            high-confidence wrong predictions while leaving low-probability negatives near zero.
      - Optional date-level Noisy-OR loss (`noisy_or_date_weight > 0`):
            exact NLL on P(buy any item today) = 1 - prod_{c in valid}(1 - p_c).
            On all-negative dates (0 purchases), this equals sum_c softplus(z_c), preventing
            1/C catalogue dilution when the model is confidently wrong on even a single item.
      - Optional `neg_date_bce_multiplier != 1.0`: scales BCE weight specifically on all-negative
            rows (`~row_has_pos`).
      - When `sample_weight` is `None` or all-ones and optional confident-FP terms are at defaults
        (`confident_fp_weight=0.0`, `noisy_or_date_weight=0.0`, `neg_date_bce_multiplier=1.0`),
        all terms match `RankerLoss` identically.
    """

    def __init__(
        self,
        pos_weight: float = 10.0,
        listwise_weight: float = 1.0,
        *,
        bce_weight: float = 1.0,
        bce_reduction: str = "mean",
        listwise_mode: str = "softmax",
        confident_fp_weight: float = 0.0,
        confident_fp_gamma: float = 2.0,
        noisy_or_date_weight: float = 0.0,
        neg_date_bce_multiplier: float = 1.0,
    ):
        super().__init__()
        if float(bce_weight) < 0.0:
            raise ValueError(f"bce_weight must be >= 0, got {bce_weight}")
        if bce_reduction not in ("mean", "sum_per_basket"):
            raise ValueError(
                f"bce_reduction must be 'mean' or 'sum_per_basket', got {bce_reduction!r}"
            )
        if listwise_mode not in ("softmax", "rcr"):
            raise ValueError(f"listwise_mode must be 'softmax' or 'rcr', got {listwise_mode!r}")
        if float(confident_fp_weight) < 0.0:
            raise ValueError(f"confident_fp_weight must be >= 0, got {confident_fp_weight}")
        if float(confident_fp_gamma) < 0.0:
            raise ValueError(f"confident_fp_gamma must be >= 0, got {confident_fp_gamma}")
        if float(noisy_or_date_weight) < 0.0:
            raise ValueError(f"noisy_or_date_weight must be >= 0, got {noisy_or_date_weight}")
        if float(neg_date_bce_multiplier) < 0.0:
            raise ValueError(f"neg_date_bce_multiplier must be >= 0, got {neg_date_bce_multiplier}")
        self.pos_weight = float(pos_weight)
        self.listwise_weight = float(listwise_weight)
        self.bce_weight = float(bce_weight)
        self.bce_reduction = str(bce_reduction)
        self.listwise_mode = str(listwise_mode)
        self.confident_fp_weight = float(confident_fp_weight)
        self.confident_fp_gamma = float(confident_fp_gamma)
        self.noisy_or_date_weight = float(noisy_or_date_weight)
        self.neg_date_bce_multiplier = float(neg_date_bce_multiplier)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        candidate_mask: Optional[torch.Tensor] = None,
        sample_weight: Optional[torch.Tensor] = None,
        strict_checks: Optional[bool] = None,
        is_negative_date: Optional[torch.Tensor] = None,
        include_date_loss: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if logits.ndim != 2 or targets.shape != logits.shape:
            raise ValueError("logits and targets must have matching (B, C) shapes.")
        if targets.device != logits.device:
            raise ValueError("logits and targets must be on the same device.")

        if candidate_mask is None:
            cmask = torch.ones_like(logits, dtype=torch.bool)
        else:
            if candidate_mask.dtype != torch.bool or candidate_mask.shape != logits.shape:
                raise ValueError("candidate_mask must be boolean with the same (B, C) shape as logits.")
            if candidate_mask.device != logits.device:
                raise ValueError("candidate_mask must be on the same device as logits.")
            cmask = candidate_mask

        on_tpu = is_tpu_device(logits.device)
        on_cuda = logits.device.type == "cuda"
        # Skip implicit device->host `.any()/.all()` sync checks on CUDA/TPU unless explicitly requested.
        do_checks = (not (on_tpu or on_cuda)) if strict_checks is None else bool(strict_checks)
        if do_checks:
            if not bool(torch.isfinite(logits[cmask]).all()):
                raise ValueError("Valid candidate logits must be finite.")
            if not bool(torch.isfinite(targets[cmask]).all()):
                raise ValueError("Valid candidate targets must be finite.")
            if bool(((targets > 0.5) & ~cmask).any()):
                raise ValueError("Positive targets cannot refer to masked candidates.")

        if sample_weight is None:
            w = torch.ones((logits.size(0),), dtype=logits.dtype, device=logits.device)
        else:
            if sample_weight.ndim != 1 or sample_weight.size(0) != logits.size(0):
                raise ValueError(
                    f"sample_weight must have shape ({logits.size(0)},), got {tuple(sample_weight.shape)}."
                )
            w = sample_weight.to(device=logits.device, dtype=logits.dtype)
            if do_checks:
                if not bool(torch.isfinite(w).all()):
                    raise ValueError("sample_weight must be finite.")
                if bool((w < 0.0).any()):
                    raise ValueError("sample_weight must be non-negative.")

        safe_logits = torch.where(cmask, logits, torch.zeros_like(logits))
        safe_targets = torch.where(cmask, targets, torch.zeros_like(targets))

        # Use float64 on CPU; float32 on CUDA/TPU/MPS (avoids 1:64 FP64 stalls on L4/Ada GPUs).
        acc_dtype = torch.float32 if (on_tpu or on_cuda or logits.device.type == "mps") else torch.float64
        pos_mask = (safe_targets > 0.5) & cmask
        row_has_pos = pos_mask.any(dim=-1)
        row_has_valid_1d = cmask.any(dim=-1)

        pw = logits.new_tensor([self.pos_weight])
        bce_terms = F.binary_cross_entropy_with_logits(
            safe_logits, safe_targets, pos_weight=pw, reduction="none"
        )
        bce_valid = torch.where(cmask, bce_terms, torch.zeros_like(bce_terms))
        w_acc = w.to(acc_dtype)
        empty_date = ~row_has_pos if is_negative_date is None else is_negative_date.bool()
        w_bce = (
            torch.where(empty_date, w_acc * self.neg_date_bce_multiplier, w_acc)
            if self.neg_date_bce_multiplier != 1.0
            else w_acc
        )
        if self.bce_reduction == "sum_per_basket":
            # Always normalize by unmodified base row weights so neg_date_bce_multiplier
            # scales empty-row BCE strictly in the numerator (never inflating positive rows
            # or cancelling out on all-empty batches).
            bce_denom = torch.where(row_has_valid_1d, w_acc, torch.zeros_like(w_acc)).sum()
        else:
            row_valid_count = cmask.sum(dim=-1).to(acc_dtype)
            bce_denom = (w_acc * row_valid_count).sum()
        has_bce = bce_denom > 0.0
        safe_bce_denom = torch.where(has_bce, bce_denom, torch.ones_like(bce_denom))
        bce_num = (w_bce * bce_valid.to(acc_dtype).sum(dim=-1)).sum()
        loss_bce = torch.where(has_bce, bce_num / safe_bce_denom, torch.zeros_like(bce_num)).to(logits.dtype)

        # Listwise Cross-Entropy (never feeds all -inf into softmax or 0 * -inf; branchless for XLA)
        row_has_valid = row_has_valid_1d.unsqueeze(-1)
        if self.listwise_mode == "rcr":
            # Regression-Compatible Listwise CE (Bai et al., CIKM 2023):
            # q_i = sigmoid(z_i) / sum_j sigmoid(z_j), un-normalized over positives, averaged over all valid rows.
            log_sig = F.logsigmoid(safe_logits).masked_fill(~cmask, -torch.inf)
            log_sig = torch.where(row_has_valid, log_sig, torch.zeros_like(log_sig))
            log_probs = F.log_softmax(log_sig, dim=-1)
            log_probs = torch.where(cmask, log_probs, torch.zeros_like(log_probs))
            per_row = -(safe_targets * log_probs).to(acc_dtype).sum(dim=-1)
            lw_weights = torch.where(row_has_valid_1d, w_acc, torch.zeros_like(w_acc))
        else:
            softmax_logits = safe_logits.masked_fill(~cmask, -torch.inf)
            softmax_logits = torch.where(row_has_valid, softmax_logits, torch.zeros_like(softmax_logits))
            log_probs = F.log_softmax(softmax_logits, dim=-1)
            log_probs = torch.where(cmask, log_probs, torch.zeros_like(log_probs))
            pos_counts = pos_mask.sum(dim=-1, keepdim=True).clamp_min(1)
            per_row = -((safe_targets / pos_counts) * log_probs).to(acc_dtype).sum(dim=-1)
            lw_weights = torch.where(row_has_pos, w_acc, torch.zeros_like(w_acc))
        lw_denom = lw_weights.sum()
        has_lw = lw_denom > 0.0
        safe_lw_denom = torch.where(has_lw, lw_denom, torch.ones_like(lw_denom))
        lw_num = (lw_weights * per_row).sum()
        loss_lw = torch.where(has_lw, lw_num / safe_lw_denom, torch.zeros_like(lw_num)).to(logits.dtype)

        total_loss = self.bce_weight * loss_bce + self.listwise_weight * loss_lw

        # Optional asymmetric focal penalty on confident false positives: p^gamma * softplus(z) on y == 0.
        loss_cfp = logits.new_zeros(())
        if self.confident_fp_weight > 0.0:
            neg_mask = cmask & (~pos_mask)
            neg_nll = F.softplus(safe_logits)  # == -log(1 - sigmoid(z)), numerically stable for all z
            focal_mod = torch.exp(self.confident_fp_gamma * F.logsigmoid(safe_logits))
            cfp_terms = torch.where(neg_mask, focal_mod * neg_nll, torch.zeros_like(neg_nll))
            # Sum per basket (not divided by catalogue size C) so a single confident FP is never diluted!
            cfp_row_sum = cfp_terms.to(acc_dtype).sum(dim=-1)
            cfp_weights = torch.where(neg_mask.any(dim=-1), w_acc, torch.zeros_like(w_acc))
            cfp_denom = cfp_weights.sum()
            has_cfp = cfp_denom > 0.0
            safe_cfp_denom = torch.where(has_cfp, cfp_denom, torch.ones_like(cfp_denom))
            loss_cfp = torch.where(
                has_cfp, (cfp_weights * cfp_row_sum).sum() / safe_cfp_denom, torch.zeros_like(cfp_denom)
            ).to(logits.dtype)
            total_loss = total_loss + self.confident_fp_weight * loss_cfp

        # Optional exact date-level Noisy-OR BCE on P(buy any) = 1 - prod_c (1 - p_c).
        # Let S_b = sum_{c in valid(b)} softplus(z_{b,c}) = -log(prod_c (1 - p_c)) >= 0.
        #   - Negative date (y_date = 0): -log(1 - P_any) = S_b.
        #   - Positive date (y_date = 1): -log(P_any) = -log(1 - exp(-S_b)) = -log(-expm1(-S_b)).
        loss_noisy_or = logits.new_zeros(())
        if include_date_loss and self.noisy_or_date_weight > 0.0:
            loss_noisy_or = noisy_or_date_loss(logits, cmask, empty_date, w)
            total_loss = total_loss + self.noisy_or_date_weight * loss_noisy_or

        return {
            "loss": total_loss,
            "bce_loss": loss_bce,
            "list_loss": loss_lw,
            "cfp_loss": loss_cfp,
            "noisy_or_loss": loss_noisy_or,
        }


def compute_recency_sample_weights(
    prediction_days: torch.Tensor,
    *,
    train_cutoff: pd.Timestamp = TRAIN_CUTOFF_V2,
    half_life_days: float = 365.0,
    min_weight: float = 0.1,
) -> torch.Tensor:
    """Compute strictly train-only exponential time-decay basket weights normalized to mean 1.0.

    Formula:
        age_i = max(0, cutoff_day - prediction_day_i)
        raw_i = max(min_weight, 2^(-age_i / half_life_days))
        w_i   = raw_i / mean(raw)

    Raises `ValueError` if any basket has `prediction_day >= cutoff_day` (prevents val/test leakage).
    """
    if not np.isfinite(half_life_days) or half_life_days <= 0.0:
        raise ValueError(f"half_life_days must be > 0, got {half_life_days}")
    if not (0.0 < float(min_weight) <= 1.0):
        raise ValueError(f"min_weight must be in (0, 1], got {min_weight}")
    days = torch.as_tensor(prediction_days, dtype=torch.float32)
    if days.ndim != 1 or days.numel() == 0:
        raise ValueError(f"prediction_days must be a non-empty 1D tensor, got shape {tuple(days.shape)}")
    if not bool(torch.isfinite(days).all()):
        raise ValueError("prediction_days must be finite.")

    cutoff_day = float((pd.Timestamp(train_cutoff) - PURCHASE_DATE_ORIGIN).days)
    if bool((days >= cutoff_day).any()):
        raise ValueError(
            f"Found prediction_days >= train_cutoff day ({cutoff_day}); "
            "recency sample weights are strictly for training baskets (< train_cutoff)."
        )

    age_days = (cutoff_day - days).clamp_min(0.0)
    raw = torch.pow(2.0, -age_days / float(half_life_days)).clamp_min(float(min_weight))
    return raw / raw.mean().clamp_min(1e-12)


def _split_identity_digest(customer_ids: Sequence[str], prediction_days: torch.Tensor) -> str:
    h = hashlib.sha256()
    h.update(f"n={len(customer_ids)}".encode("utf-8"))
    for cid in customer_ids:
        h.update(str(cid).encode("utf-8"))
        h.update(b"\n")
    h.update(torch.as_tensor(prediction_days, dtype=torch.int64).cpu().numpy().tobytes())
    return h.hexdigest()


def ensure_v2_sequences_for_length(
    seq_len: int,
    *,
    shared_meta: Mapping[str, Any],
    tr_meta: Mapping[str, Any],
    va_meta: Mapping[str, Any],
    dev_purchases: pd.DataFrame,
    catalogue: pd.DataFrame,
    cache_dir: Path = PREPARED_ROOT,
    train_cutoff: pd.Timestamp = TRAIN_CUTOFF_V2,
    test_start: pd.Timestamp = TEST_START_V2,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return `(tr_meta_L, va_meta_L)` with strictly point-in-time `seq_len`-event histories.

    - When `seq_len` matches the already-prepared sequence length (32), returns shallow copies
      immediately with zero compute.
    - When `seq_len > 32` (e.g. 64 or 96), builds & caches `cache_dir / f"sequences_len{seq_len}.pt"`
      using the exact `prepare_v2_full.py` representative-catalogue and zeroed-month-slot contract,
      verifying zero held-out Test (`>= test_start`) rows and validating both splits.
    """
    seq_len = int(seq_len)
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    p_dates = pd.to_datetime(dev_purchases["purchase_date"], format="mixed").dt.normalize()
    if not bool(p_dates.lt(test_start).all()):
        raise ValueError(f"Held-out test event (>= {test_start.date()}) leaked into dev_purchases!")

    if int(tr_meta["attention_mask"].size(1)) == seq_len and int(va_meta["attention_mask"].size(1)) == seq_len:
        validate_dated_split(tr_meta, "train", train_cutoff=train_cutoff, test_start=test_start)
        validate_dated_split(va_meta, "val", train_cutoff=train_cutoff, test_start=test_start)
        return dict(tr_meta), dict(va_meta)

    tr_cids = list(tr_meta["customer_ids"])
    va_cids = list(va_meta["customer_ids"])
    tr_days = [int(round(float(d))) for d in tr_meta["prediction_days"].tolist()]
    va_days = [int(round(float(d))) for d in va_meta["prediction_days"].tolist()]
    expected_ident = {
        "builder_version": SEQUENCE_BUILDER_VERSION,
        "seq_len": seq_len,
        "train_digest": _split_identity_digest(tr_cids, tr_meta["prediction_days"]),
        "val_digest": _split_identity_digest(va_cids, va_meta["prediction_days"]),
        "train_cutoff": str(train_cutoff),
        "test_start": str(test_start),
    }

    def _sequence_payload_digest(train_payload: Mapping[str, Any], val_payload: Mapping[str, Any]) -> str:
        h = hashlib.sha256()
        for split_name, payload in (("train", train_payload), ("val", val_payload)):
            h.update(split_name.encode("utf-8"))
            for key in SEQUENCE_PAYLOAD_KEYS:
                t = torch.as_tensor(payload[key]).detach().cpu().contiguous()
                h.update(f"{key}:{tuple(t.shape)}:{t.dtype}".encode("utf-8"))
                h.update(t.numpy().tobytes())
        return h.hexdigest()

    def _valid_cached_payload(cached_obj: Mapping[str, Any]) -> bool:
        if cached_obj.get("identity") != expected_ident:
            return False
        stored_digest = cached_obj.get("payload_sha256")
        if not isinstance(stored_digest, str) or not stored_digest:
            return False
        for split_name, n_expected in (("train", len(tr_cids)), ("val", len(va_cids))):
            part = cached_obj.get(split_name)
            if not isinstance(part, Mapping):
                return False
            if any(k not in part for k in SEQUENCE_PAYLOAD_KEYS):
                return False
            for key in SEQUENCE_PAYLOAD_KEYS:
                t = part[key]
                if not isinstance(t, torch.Tensor) or t.size(0) != n_expected:
                    return False
                if key == "cust_median_gap_days":
                    if t.ndim != 1:
                        return False
                elif t.ndim < 2 or t.size(1) != seq_len:
                    return False
            if bool((part["sequence"][..., 3:5] != 0.0).any()):
                return False
        return _sequence_payload_digest(cached_obj["train"], cached_obj["val"]) == stored_digest

    print(f"[v2-w2] Building strictly point-in-time seq_len={seq_len} sequences (train + val)...", flush=True)
    t0 = time.perf_counter()
    product_ids = list(shared_meta["product_ids"])
    reps = np.asarray(shared_meta["reps"], dtype=np.int64)
    universe = shared_meta["universe"]
    vocabs = shared_meta["vocabs"]

    pool = RollingCandidatePool(catalogue, dev_purchases)
    allowed_train_pids = observed_pack_ids(pool.first_sales, train_cutoff)
    if allowed_train_pids is None:
        raise RuntimeError("No train-observed pack IDs found prior to train_cutoff.")
    representatives = catalogue.set_index("product_id").loc[np.asarray(product_ids)[reps]].reset_index()
    representatives = representatives.loc[representatives["product_id"].isin(allowed_train_pids)]

    def frame_digest(frame: pd.DataFrame) -> str:
        hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy()
        return hashlib.sha256(hashes.tobytes()).hexdigest()

    expected_ident.update(
        purchases=frame_digest(dev_purchases[["customer_id", "product_id", "purchase_date", "quantity"]]),
        representatives=frame_digest(representatives[
            ["product_id", "base_name", "product_category", "product_subcategory", "business_line"]
        ]),
        encoding=json_digest([universe["all_pid_to_bn"], universe["bn_to_idx"], vocabs]),
        quantity_reference_length=32,
    )
    cache_path = Path(cache_dir) / f"sequences_len{seq_len}.pt"
    if cache_path.is_file():
        try:
            cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        except Exception:
            cached = {}
        if isinstance(cached, Mapping) and _valid_cached_payload(cached):
            print(f"[v2-w2] Loaded cached seq_len={seq_len} sequences from {cache_path}", flush=True)
            tr_out = dict(tr_meta)
            va_out = dict(va_meta)
            tr_out.update(cached["train"])
            va_out.update(cached["val"])
            validate_dated_split(tr_out, "train", train_cutoff=train_cutoff, test_start=test_start)
            validate_dated_split(va_out, "val", train_cutoff=train_cutoff, test_start=test_start)
            return tr_out, va_out

    built: Dict[str, Dict[str, torch.Tensor]] = {}
    for split, cids, days, base_meta in (
        ("train", tr_cids, tr_days, tr_meta),
        ("val", va_cids, va_days, va_meta),
    ):
        seqs = build_base_name_sequences(
            dev_purchases,
            cids,
            days,
            universe,
            representatives,
            vocabs["category_vocab"],
            vocabs["subcategory_vocab"],
            vocabs["business_line_vocab"],
            seq_len=seq_len,
            quantity_reference_length=32,
            frozen_v5_replay=False,
            test_start=test_start,
        )
        # Match prepare_v2_full.py: zero calendar month sin/cos slots (cols 3:5)
        seqs["sequence"][..., 3:5] = 0.0
        merged = dict(base_meta)
        merged.update(seqs)
        validate_dated_split(merged, split, train_cutoff=train_cutoff, test_start=test_start)
        built[split] = {k: seqs[k] for k in SEQUENCE_PAYLOAD_KEYS}

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    payload_sha = _sequence_payload_digest(built["train"], built["val"])
    atomic_torch_save(
        {
            "identity": expected_ident,
            "payload_sha256": payload_sha,
            "train": built["train"],
            "val": built["val"],
        },
        cache_path,
    )
    print(f"[v2-w2] Cached seq_len={seq_len} sequences -> {cache_path} ({time.perf_counter() - t0:.1f}s)", flush=True)

    tr_out = dict(tr_meta)
    va_out = dict(va_meta)
    tr_out.update(built["train"])
    va_out.update(built["val"])
    return tr_out, va_out
