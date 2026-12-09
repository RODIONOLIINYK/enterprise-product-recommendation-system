"""Live interactive demo engine for the canonical `v2_full` E2E Option A model.

Serves the promoted single-stage `Wave2BE2ERanker` (`v2-full-arm4-w2a-2mem-recency-hl365-cal-disc-ep10`,
2× memory blocks + 365d recency weighting, `cand_42 + CUST_7 + SEQ_5`, Pure-Q `Q = v_bn`, Full-42
cross-attention bias, clean separated `OptionAUnseenHead`, and 2-parameter customer-grouped OOF
affine blend) over the `16,623` strictly out-of-time `v2_full` Validation baskets (`2026-02-01 .. 2026-06-30`).

Strictly zero held-out Test (`>= 2026-07-01`) access.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, OrderedDict
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from recommender.artifacts import file_digest
from recommender.experiments.roadmap_v2.native_base_name import (
    CANDIDATE_38_FEATURE_NAMES,
    CUSTOMER_DYNAMIC_11_FEATURE_NAMES,
)
from recommender.experiments.roadmap_v2.parsed_spec_features import parse_company_equipment_domains
from recommender.experiments.static_enrichment.metadata import (
    load_enriched_catalogue,
    load_enriched_companies,
)
from recommender.sequences import DAYS_PER_YEAR, PURCHASE_DATE_ORIGIN

from .config import (
    PREPARED_ROOT,
    RAW_CUSTOMERS_PATH,
    RAW_ITEMS_PATH,
    TEST_START_V2,
    TRAIN_CUTOFF_V2,
    V2_FULL_REFERENCE_PATH,
    load_v2_development_purchases,
)
from .extra_features import (
    CAND_42_FEATURE_NAMES,
    NUM_CAND_42_FEATURES,
    NUM_CUST_7_FEATURES,
    NUM_EXTRA_CAND_FEATURES,
    SEQ_5_ACTIVE_INDICES,
    assemble_cand_42,
    prune_cust_7,
)
from .replenishment_timing import (
    CAND_43_TIMING_FEATURE_NAMES,
    NUM_CAND_43_TIMING_FEATURES,
    NUM_CAND_44_FEATURES,
    NUM_CUST_11_TIMING_FEATURES,
    NUM_CUST_14_TIMING_FEATURES,
    SEQ_QTY_CAP_CANONICAL,
    _build_pid_to_bn_and_pack_vol,
    _customer_timing,
    _item_timing,
    compute_train_only_replenishment_priors,
)
from .span_replenishment import (
    DEFAULT_CUST_LOG_STD_PRIOR,
    DEFAULT_ITEM_LOG_STD_PRIOR,
    ITEM_REPL_PARAM_DIM,
    NUM_CUST_SPAN_FEATURES,
    NUM_SPANS_5,
    _LOG1P_50 as _SPAN_LOG1P_50,
    _ewma_log_mean_and_eb_sigma,
    _ewma_prior_avg_vol,
    compute_span_raw_expected_and_due_z_scalar,
)
from .wave2b_models import (
    Wave2BE2ERanker,
    _customer_fold_assignment,
    _infer_wave2_cfg_from_state,
    combine_esmm_logits,
    combine_esmm_unseen_logits,
    strip_wave2b_training_aux,
)


C42_IDX: Dict[str, int] = {name: i for i, name in enumerate(CAND_42_FEATURE_NAMES)}
C43_IDX: Dict[str, int] = {name: i for i, name in enumerate(CAND_43_TIMING_FEATURE_NAMES)}
U11_IDX: Dict[str, int] = {name: i for i, name in enumerate(CUSTOMER_DYNAMIC_11_FEATURE_NAMES)}

SUPPORTED_RANKING_MODES: Tuple[str, ...] = ("blended", "pure_unseen", "main_only", "repeat_only")
ITEM_FUTURE_HORIZON_NAMES: Tuple[str, ...] = ("1_7d", "8_16d", "17_30d", "31_60d")
HORIZON_KEYS: Tuple[str, ...] = ("1d",) + ITEM_FUTURE_HORIZON_NAMES


def _sigmoid_scalar(logit: float) -> float:
    return float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(logit))))))


def validate_dated_split(
    data: Mapping[str, Any],
    split: str,
    *,
    train_cutoff: pd.Timestamp = TRAIN_CUTOFF_V2,
    test_start: pd.Timestamp = TEST_START_V2,
) -> None:
    """Verify row dates and the paid-history contract before validation replay."""
    days = data["prediction_days"]
    if split not in ("train", "val") or train_cutoff >= test_start:
        raise ValueError("Invalid development partition or split boundaries.")
    if days.ndim != 1 or not torch.isfinite(days).all() or (days != days.round()).any():
        raise ValueError("Prediction days must be finite integer calendar days.")
    dates = PURCHASE_DATE_ORIGIN + pd.to_timedelta(days.numpy(), unit="D")
    if (dates >= test_start).any() or ((dates < train_cutoff) != (split == "train")).any():
        raise ValueError("Basket outside its development partition.")
    if len(set(zip(data["customer_ids"], days.tolist(), strict=True))) != len(days):
        raise ValueError("Duplicate customer/date prediction.")
    valid = data["attention_mask"].bool()
    event_days = (data["seq_purchase_dates"] * DAYS_PER_YEAR).round()
    if not torch.isfinite(event_days[valid]).all() or ((event_days >= days[:, None]) & valid).any():
        raise ValueError("History contains a same-day or future event.")
    cold = data["first_observed"]
    if valid[cold].any() or data["familiarity_bn"][cold].any():
        raise ValueError("First observed basket contains customer history.")
    target, new = data["target_bn"], data["new_target_bn"]
    allowed, unseen = data["allowed_bn"], data["unseen_bn"]
    if (unseen & ~allowed).any() or (new & ~target).any() or not torch.equal(new & allowed, target & unseen):
        raise ValueError("Target novelty and eligible unseen masks disagree.")
    if not torch.equal(new[cold], target[cold]) or not torch.equal(unseen[cold], allowed[cold]):
        raise ValueError("First basket repeat labels disagree with its empty history.")


def _binary_roc_auc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """Exact rank-based ROC-AUC with average ranks for ties (no sklearn dependency)."""
    y = labels.astype(np.int64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    s = scores.astype(np.float64)
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_r
        i = j
    pos_rank_sum = float(ranks[y_sorted == 1].sum())
    auc = (pos_rank_sum - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)
    return float(auc)


def _wait_indicator(
    *,
    as_of_date: pd.Timestamp,
    last_date: Optional[pd.Timestamp],
    expected_cycle_days: Optional[float],
    is_new_entity: bool = False,
) -> Dict[str, Any]:
    """Compute explicit replenishment wait-time indicator (`prev_date + expected_cycle`)."""
    if last_date is None or expected_cycle_days is None or expected_cycle_days <= 0:
        return {
            "last_date": str(last_date.date()) if last_date is not None else None,
            "days_since_last": int((as_of_date - last_date).days) if last_date is not None else None,
            "expected_cycle_days": round(float(expected_cycle_days), 1) if expected_cycle_days else None,
            "expected_next_date": None,
            "days_until_due": None,
            "status": "new" if is_new_entity else "insufficient_history",
            "label": "New" if is_new_entity else "No cycle",
        }
    days_since = int((as_of_date - last_date).days)
    cycle_rounded = max(1, int(round(float(expected_cycle_days))))
    expected_next = last_date + pd.Timedelta(days=cycle_rounded)
    days_until = int((expected_next - as_of_date).days)
    if days_until < -3:
        status = "overdue"
        label = f"Overdue {abs(days_until)}d"
    elif days_until <= 3:
        status = "due"
        label = "Due today" if days_until == 0 else (f"Due in {days_until}d" if days_until > 0 else f"Overdue {abs(days_until)}d")
    elif days_until <= max(7, int(round(0.25 * cycle_rounded))):
        status = "approaching"
        label = f"Due in {days_until}d"
    else:
        status = "early"
        label = f"In {days_until}d"
    return {
        "last_date": str(last_date.date()),
        "days_since_last": days_since,
        "expected_cycle_days": round(float(expected_cycle_days), 1),
        "expected_next_date": str(expected_next.date()),
        "days_until_due": days_until,
        "status": status,
        "label": label,
    }


def _cumulative_from_disjoint(disjoint: Mapping[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """Estimate cumulative 'within H days' probabilities from marginal disjoint-window probs (independence approx: 1 - prod(1 - p_h))."""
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
    log_not = float(np.log1p(-valid).sum())
    return float(1.0 - math.exp(max(-50.0, log_not)))


def _verify_v2_checkpoint(entry: Mapping[str, Any], label: str) -> Path:
    path = Path(entry["path"])
    if not path.is_file():
        raise FileNotFoundError(f"Missing v2_full reference {label}: {path}")
    expected_sha = entry.get("sha256")
    if expected_sha:
        actual_sha = file_digest(path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Checksum mismatch for v2_full reference {label} ({path}): "
                f"expected {expected_sha}, got {actual_sha}"
            )
    return path


def _locate_verified_val_extra_cand_5(
    prepared_root: Path,
    n_val: int,
    n_bn: int,
) -> Tuple[Path, Dict[str, Any]]:
    """Find and SHA-256-verify the sealed `val_extra_cand_5.npy` memmap without loading train_meta."""
    extra_root = prepared_root / "extra_cand_5"
    if not extra_root.is_dir():
        raise FileNotFoundError(
            f"Missing extra_cand_5 directory at {extra_root}. "
            "Run `PYTHONPATH=. ./venv/bin/python -m recommender.experiments.v2_full.extra_features` first."
        )
    candidates = sorted(
        extra_root.glob("*/extra_cand_5_manifest.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for mpath in candidates:
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        val_shape = manifest.get("shapes", {}).get("val")
        if val_shape != [n_val, n_bn, NUM_EXTRA_CAND_FEATURES]:
            continue
        if pd.Timestamp(manifest.get("train_cutoff", "")) != TRAIN_CUTOFF_V2:
            continue
        if pd.Timestamp(manifest.get("test_start", "")) != TEST_START_V2:
            continue
        if manifest.get("heldout_access", True) is not False:
            continue
        va_path = mpath.parent / "val_extra_cand_5.npy"
        if not va_path.is_file():
            continue
        expected_sha = manifest.get("output_sha256", {}).get("val")
        if expected_sha and file_digest(va_path) != expected_sha:
            continue
        return va_path, manifest
    raise FileNotFoundError(
        f"No verified extra_cand_5 validation memmap with shape [{n_val}, {n_bn}, {NUM_EXTRA_CAND_FEATURES}] "
        f"found under {extra_root}."
    )


def _v2_filter_indices(
    first_observed: np.ndarray,
    target_bn: np.ndarray,
    new_target_bn: np.ndarray,
) -> Dict[str, List[int]]:
    n_rows = len(first_observed)
    returning = ~first_observed
    has_new = returning & new_target_bn.any(axis=1)
    multi_item = target_bn.sum(axis=1) >= 2
    return {
        "any": list(range(n_rows)),
        "returning": np.flatnonzero(returning).tolist(),
        "first_observed": np.flatnonzero(first_observed).tolist(),
        "has_new": np.flatnonzero(has_new).tolist(),
        "multi_item": np.flatnonzero(multi_item).tolist(),
    }


def _resolve_checkpoint_kind(
    reference: Mapping[str, Any],
    checkpoint_kind: str,
) -> Tuple[Mapping[str, Any], Mapping[str, Any]]:
    kind = str(checkpoint_kind).strip().lower()
    if kind in ("discovery", "primary"):
        return (
            reference["checkpoints"]["ranker"],
            reference["validation_metrics_primary_cal_discovery"],
        )
    if kind == "ndcg":
        return (
            reference["checkpoints"]["ndcg_ranker"],
            reference["validation_metrics_companion_cal_ndcg"],
        )
    if kind == "unseen":
        unseen_entry = reference["checkpoints"].get("unseen_ranker", reference["checkpoints"]["ranker"])
        if unseen_entry.get("path") == reference["checkpoints"]["ndcg_ranker"].get("path"):
            return unseen_entry, reference["validation_metrics_companion_cal_ndcg"]
        return unseen_entry, reference["validation_metrics_primary_cal_discovery"]
    raise ValueError(f"Unsupported checkpoint_kind={checkpoint_kind!r}; expected 'discovery', 'ndcg', or 'unseen'.")


class V2FullLiveDemoEngine:
    """Loads the canonical `v2_full` Wave2BE2ERanker + Option A head and serves live Validation cases."""

    def __init__(
        self,
        *,
        device: Optional[str] = None,
        reference_path: Path = V2_FULL_REFERENCE_PATH,
        prepared_root: Path = PREPARED_ROOT,
        checkpoint_kind: str = "discovery",
        checkpoint_override: Optional[Path] = None,
    ):
        t0 = time.perf_counter()
        self.lock = threading.Lock()
        self.dev = torch.device(device) if device else torch.device("cpu")
        self.reference_path = Path(reference_path)
        self.reference = json.loads(self.reference_path.read_text(encoding="utf-8"))
        if self.reference.get("heldout_access", True) is not False:
            raise ValueError("v2_full reference must preserve heldout_access=False.")

        self.checkpoint_kind = str(checkpoint_kind).strip().lower()
        ckpt_entry, ref_val_metrics = _resolve_checkpoint_kind(self.reference, self.checkpoint_kind)
        if checkpoint_override is not None:
            ckpt_path = Path(checkpoint_override)
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Checkpoint override not found: {ckpt_path}")
        else:
            ckpt_path = _verify_v2_checkpoint(ckpt_entry, f"ranker ({self.checkpoint_kind})")

        print(f"[demo-v2] Loading v2_full prepared validation metadata & catalogue (< {TEST_START_V2.date()})...", flush=True)
        prepared_root = Path(prepared_root)
        self.shared_meta = torch.load(prepared_root / "shared_meta.pt", map_location="cpu", weights_only=False)
        if (
            pd.Timestamp(self.shared_meta["train_cutoff"]) != TRAIN_CUTOFF_V2
            or pd.Timestamp(self.shared_meta["test_start"]) != TEST_START_V2
        ):
            raise ValueError("Prepared v2_full shared_meta split boundaries mismatch.")

        self.val_meta = torch.load(prepared_root / "val_meta.pt", map_location="cpu", weights_only=False)
        validate_dated_split(self.val_meta, "val", train_cutoff=TRAIN_CUTOFF_V2, test_start=TEST_START_V2)
        if (
            tuple(self.val_meta["feature_names"]) != CANDIDATE_38_FEATURE_NAMES
            or tuple(self.val_meta["customer_feature_names"]) != CUSTOMER_DYNAMIC_11_FEATURE_NAMES
        ):
            raise ValueError("v2_full val_meta feature schema mismatch.")

        self.universe = self.shared_meta["universe"]
        self.product_ids: List[str] = list(self.shared_meta["product_ids"])
        self.reps = self.shared_meta["reps"]
        self.vocabs = self.shared_meta["vocabs"]
        self.enrichment = self.shared_meta["enrichment"]
        self.n_bn = int(self.universe["num_base_names"])
        self.n_cases = len(self.val_meta["customer_ids"])

        # Memory-mapped float16 validation feature arrays (zero RAM duplication, <0.2ms per case)
        cand38_path = Path(self.val_meta["cand_38_path"])
        if not cand38_path.is_file():
            cand38_path = prepared_root / "val_cand_38.npy"
        self.val_cand38_mm = np.load(cand38_path, mmap_mode="r")
        if self.val_cand38_mm.shape != (self.n_cases, self.n_bn, len(CANDIDATE_38_FEATURE_NAMES)):
            raise ValueError(f"Unexpected val_cand_38 shape: {self.val_cand38_mm.shape}")

        va_extra_path, _ = _locate_verified_val_extra_cand_5(prepared_root, self.n_cases, self.n_bn)
        self.val_extra5_mm = np.load(va_extra_path, mmap_mode="r")
        if self.val_extra5_mm.shape != (self.n_cases, self.n_bn, NUM_EXTRA_CAND_FEATURES):
            raise ValueError(f"Unexpected val_extra_cand_5 shape: {self.val_extra5_mm.shape}")

        # Strictly development purchases (< 2026-07-01), catalogue & companies for human-readable display + pack resolver
        self.dev_purchases = load_v2_development_purchases()
        if bool(self.dev_purchases["purchase_date"].ge(TEST_START_V2).any()):
            raise ValueError("Held-out test event detected in development purchases!")
        self.catalogue = load_enriched_catalogue(RAW_ITEMS_PATH, descriptions_path=None)
        self.companies = load_enriched_companies(RAW_CUSTOMERS_PATH, purchases=self.dev_purchases, minimum_purchases=0)
        self.company_map = self.companies.drop_duplicates("customer_id").set_index("customer_id").to_dict("index")
        self.cat_indexed = self.catalogue.drop_duplicates("product_id").set_index("product_id")
        self.histories = dict(tuple(self.dev_purchases.groupby("customer_id", sort=False)))

        # Per-formulation display metadata
        self.bn_meta: List[Dict[str, Any]] = []
        for b_i, bn_name in enumerate(self.universe["base_names"]):
            rep_pid = self.product_ids[int(self.reps[b_i])]
            row = self.cat_indexed.loc[rep_pid] if rep_pid in self.cat_indexed.index else {}
            self.bn_meta.append(
                {
                    "bn_idx": b_i,
                    "base_name": bn_name,
                    "brand": str(row.get("brand", "")) if pd.notna(row.get("brand", "")) else "",
                    "category": str(row.get("product_category", "")) if pd.notna(row.get("product_category", "")) else "",
                    "subcategory": str(row.get("product_subcategory", "")) if pd.notna(row.get("product_subcategory", "")) else "",
                    "business_line": str(row.get("business_line", "")) if pd.notna(row.get("business_line", "")) else "",
                    "rep_pid": rep_pid,
                }
            )

        # Fast pack-size resolver timelines (strictly < date, <0.2 ms/req)
        self._init_fast_resolver_indices()

        # Pre-index validation case metadata & filters
        self.customer_ids: List[str] = [str(c) for c in self.val_meta["customer_ids"]]
        self.pred_days_np = self.val_meta["prediction_days"].cpu().numpy().astype(np.int64)
        self.pred_dates: List[pd.Timestamp] = [
            PURCHASE_DATE_ORIGIN + pd.Timedelta(days=int(d)) for d in self.pred_days_np.tolist()
        ]
        self.first_obs_np = self.val_meta["first_observed"].bool().cpu().numpy()
        self.target_np = self.val_meta["target_bn"].bool().cpu().numpy()
        self.new_target_np = self.val_meta["new_target_bn"].bool().cpu().numpy()
        self.allowed_np = self.val_meta["allowed_bn"].bool().cpu().numpy()
        self.unseen_np = self.val_meta["unseen_bn"].bool().cpu().numpy()
        self.sku_allowed_np = self.val_meta["sku_val"]["allowed"].bool().cpu().numpy()
        self.sku_target_np = self.val_meta["sku_val"]["target"].bool().cpu().numpy()

        self.filter_indices = _v2_filter_indices(self.first_obs_np, self.target_np, self.new_target_np)
        self.cohort_counts = {
            "returning_baskets": int((~self.first_obs_np).sum()),
            "first_observed_baskets": int(self.first_obs_np.sum()),
            "total_bn_targets": int(self.target_np.sum()),
            "true_new_bn_targets": int(self.new_target_np.sum()),
        }

        # Deterministic customer-grouped OOF affine calibration (exact zero-leakage validation blend)
        cal = ref_val_metrics.get("affine_oof_calibration", {})
        self.oof_n_folds = int(cal.get("n_folds", 2))
        self.oof_folds = _customer_fold_assignment(self.customer_ids, n_folds=self.oof_n_folds)
        self.fold_ab: Dict[int, Tuple[float, float]] = {
            int(f["fold"]): (float(f["a"]), float(f["b"])) for f in cal.get("folds", [])
        }
        dep_fit = cal.get("deployment_full_fit", {})
        self.full_fit_ab: Tuple[float, float] = (
            float(dep_fit.get("a", 1.0)),
            float(dep_fit.get("b", 0.0)),
        )

        # Load Wave2BE2ERanker (auto-detecting 42D/7D, 43D/11D, 7 cust MLP timing, and 4 future horizon heads)
        print("[demo-v2] Loading Wave2BE2ERanker + OptionAUnseenHead & caching 1,141 v_bn vectors...", flush=True)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_state = ck["model_state_dict"] if isinstance(ck, Mapping) and "model_state_dict" in ck else ck
        base_arch = dict(ck.get("model_cfg", self.reference["active_architecture"])) if isinstance(ck, Mapping) else dict(self.reference["active_architecture"])
        eff_arch = _infer_wave2_cfg_from_state(raw_state, base_arch)
        self.active_variant = str(
            (ck.get("run_name") if isinstance(ck, Mapping) else None)
            or (ckpt_path.parent.name if checkpoint_override is not None else eff_arch.get("arm", "w2_2mem_recency_hl365"))
        )
        self.active_ckpt_path = str(ckpt_path)
        n_demand = int(self.shared_meta["prod_inputs"]["demand_features"].shape[1])

        self.use_timing_43 = bool(eff_arch.get("use_replenishment_timing_43", False))
        self.use_repeat_rich_44 = bool(eff_arch.get("use_repeat_rich_44", False))
        self.num_candidate_features = int(eff_arch.get("num_candidate_features", NUM_CAND_42_FEATURES))
        self.num_customer_features = int(eff_arch.get("num_customer_features", NUM_CUST_7_FEATURES))
        self.num_item_future_horizons = int(eff_arch.get("num_item_future_horizons", 0))
        self.has_multi_horizon = self.num_item_future_horizons > 0
        self.cust_mlp_feature_indices = tuple(int(i) for i in eff_arch.get("cust_mlp_feature_indices", ()))
        self.esmm_order_gate = bool(eff_arch.get("esmm_order_gate", False))
        self.span_replenishment_enabled = bool(eff_arch.get("span_replenishment_enabled", False))
        self.top32_prm_reranker = bool(eff_arch.get("top32_prm_reranker", False))
        self.self_attn_hist_bias = bool(eff_arch.get("self_attn_hist_bias", False))
        self.prm_decoupled = bool(eff_arch.get("prm_decoupled", False))
        self.prm_tower_grad = bool(eff_arch.get("prm_tower_grad", False))
        self.bayes_logit_shift_1d = (
            float(ck.get("bayes_logit_shift_1d") or 0.0) if isinstance(ck, Mapping) else 0.0
        )

        # Train-only replenishment priors (< TRAIN_CUTOFF_V2) for live timing features & wait-time indicators
        ck_priors = ck.get("gap_priors") if isinstance(ck, Mapping) else None
        self.gap_priors: Dict[str, Any] = (
            dict(ck_priors)
            if isinstance(ck_priors, Mapping) and "product_median_gap_days" in ck_priors
            else compute_train_only_replenishment_priors(
                self.dev_purchases, self.universe, self.catalogue, train_cutoff=TRAIN_CUTOFF_V2
            )
        )
        self._prod_med_prior = np.asarray(self.gap_priors["product_median_gap_days"], dtype=np.float32)
        self._prod_std_prior = np.asarray(self.gap_priors["product_std_gap_days"], dtype=np.float32)
        self._fb_cust_med = float(self.gap_priors.get("global_cust_median_gap_days", 30.0))
        self._fb_cust_std = float(self.gap_priors.get("global_cust_std_gap_days", 15.0))
        self._cust_log_std_prior = float(self.gap_priors.get("cust_log_std_prior", DEFAULT_CUST_LOG_STD_PRIOR))
        self._item_log_std_prior = float(self.gap_priors.get("item_log_std_prior", DEFAULT_ITEM_LOG_STD_PRIOR))

        self.ranker = Wave2BE2ERanker(
            product_attr_vocab_sizes={k: len(v) for k, v in self.enrichment["product_vocabs"].items()},
            num_cities=len(self.vocabs["city_vocab"]) + 1,
            num_regions=len(self.vocabs["region_vocab"]) + 1,
            num_industries=len(self.vocabs["industry_vocab"]) + 1,
            num_demand_features=n_demand,
            num_candidate_features=self.num_candidate_features,
            num_customer_features=self.num_customer_features,
            num_pairwise_bias_features=int(eff_arch.get("num_pairwise_bias_features", self.num_candidate_features)),
            active_seq_stat_indices=tuple(eff_arch.get("active_seq_stat_indices", SEQ_5_ACTIVE_INDICES)),
            pure_v_query=bool(eff_arch.get("pure_v_query", True)),
            option_a_unseen_head=bool(eff_arch.get("option_a_unseen_head", True)),
            unseen_dropout_cold_prob=0.0,
            unseen_attn_aux_enabled=False,
            d_model=int(eff_arch.get("d_model", 128)),
            num_heads=int(eff_arch.get("num_heads", 8)),
            memory_ffn_dim=int(eff_arch.get("memory_ffn_dim", 384)),
            memory_layers=int(eff_arch.get("memory_layers", 2)),
            max_seq_len=int(eff_arch.get("seq_len", 32)),
            mlp_widths=tuple(int(w) for w in eff_arch.get("mlp_widths", (384, 192, 96))),
            dropout=float(eff_arch.get("dropout", 0.12)),
            aux_60d_enabled=False,
            num_item_future_horizons=self.num_item_future_horizons,
            num_cust_cycle_horizons=0,
            cust_mlp_feature_indices=self.cust_mlp_feature_indices,
            esmm_order_gate=self.esmm_order_gate,
            span_replenishment_enabled=self.span_replenishment_enabled,
            top32_prm_reranker=self.top32_prm_reranker,
            self_attn_hist_bias=self.self_attn_hist_bias,
            prm_decoupled=self.prm_decoupled,
            prm_tower_grad=self.prm_tower_grad,
        ).to(self.dev)

        self.ranker.load_state_dict(strip_wave2b_training_aux(raw_state), strict=True)
        self.ranker.eval()

        self.active_epoch = int(ck.get("epoch", ref_val_metrics.get("epoch", 0))) if isinstance(ck, Mapping) else 0
        self.active_val_metrics = {
            "bn_recall@10": float(ref_val_metrics.get("bn_recall@10", 0.0)),
            "bn_ndcg@10": float(ref_val_metrics.get("bn_ndcg@10", 0.0)),
            "true_new_bn_hits@10": int(ref_val_metrics.get("true_new_bn_hits@10", 0)),
            "true_new_bn_targets": int(self.reference.get("validation_true_new_bn_targets", self.cohort_counts["true_new_bn_targets"])),
            "pure_unseen_hits@10": int(ref_val_metrics.get("pure_unseen_hits@10", 0)),
            "pure_unseen_recall@10": float(ref_val_metrics.get("pure_unseen_recall@10", 0.0)),
            "sku_recall@10": float(ref_val_metrics.get("sku_recall@10", 0.0)),
            "sku_ndcg@10": float(ref_val_metrics.get("sku_ndcg@10", 0.0)),
        }
        self.platt_returning_calendar: Dict[str, float] = {}
        self._val_buy_now_cache: OrderedDict[Tuple[str, int], Dict[str, Any]] = OrderedDict()
        # When loading an explicit checkpoint (e.g. T2-1 `span_esmm`), populate its exact verified validation metrics
        # from the sibling `result.json` if present so the dashboard footer matches the live model.
        if checkpoint_override is not None:
            sib_res = ckpt_path.parent / "result.json"
            if sib_res.is_file():
                try:
                    rdoc = json.loads(sib_res.read_text(encoding="utf-8"))
                    sels = rdoc.get("selections") or {}
                    stem = ckpt_path.stem.lower()
                    sel_key = (
                        "discovery"
                        if "discovery" in stem and "discovery" in sels
                        else ("ndcg" if "ndcg" in stem and "ndcg" in sels else ("calibrated" if "calibrated" in stem and "calibrated" in sels else next(iter(sels), "")))
                    )
                    sel_doc = sels.get(sel_key)
                    if isinstance(sel_doc, Mapping):
                        pos_b = (sel_doc.get("positive_only_benchmark") or {}).get("oof_ranking_affine") or {}
                        pos_m = pos_b.get("bn_metrics") or pos_b.get("oof_metrics") or pos_b
                        pu_ov = (sel_doc.get("pure_unseen_positive_dates") or {}).get("overall") or {}
                        rc_doc = sel_doc.get("returning_calendar_eval") or {}
                        cal_g = rc_doc.get("esmm_order_gate_metrics") or {}
                        platt_cal = ((rc_doc.get("oof_prob_calibrated") or {}).get("platt_oof_calibration") or {})
                        oof_og = platt_cal.get("oof_order_gate_metrics") or {}
                        dep_platt = platt_cal.get("deployment_full_fit") or {}
                        if "a_order" in dep_platt and "b_order" in dep_platt:
                            self.platt_returning_calendar = {
                                "a_order": float(dep_platt["a_order"]),
                                "b_order": float(dep_platt["b_order"]),
                            }
                        ih_raw = sel_doc.get("item_horizon_metrics") or {}
                        ih_summary = {
                            h: {
                                "recall@10": round(float(hv.get("window_recall@10", 0.0)), 4),
                                "ndcg@10": round(float(hv.get("window_ndcg@10", 0.0)), 4),
                                "any_buy_roc_auc": round(float(hv.get("window_any_buy_roc_auc", 0.0)), 4),
                            }
                            for h, hv in ih_raw.items()
                            if isinstance(hv, Mapping)
                        }
                        if "recall@10" in pos_m or "bn_recall@10" in pos_m:
                            self.active_val_metrics = {
                                "bn_recall@10": float(pos_m.get("bn_recall@10", pos_m.get("recall@10", 0.0))),
                                "bn_ndcg@10": float(pos_m.get("bn_ndcg@10", pos_m.get("ndcg@10", 0.0))),
                                "true_new_bn_hits@10": int(pos_m.get("true_new_bn_hits@10", pos_m.get("true_new_hits@10", pos_m.get("new_hits@10", 0)))),
                                "true_new_bn_targets": int(pu_ov.get("total_new_targets", self.cohort_counts["true_new_bn_targets"])),
                                "pure_unseen_hits@10": int(pu_ov.get("pure_unseen_hits@10", 0)),
                                "pure_unseen_recall@10": float(pu_ov.get("pure_unseen_recall@10", 0.0)),
                                "cal_gate_roc_auc": float(cal_g.get("date_roc_auc", 0.0)) if cal_g else None,
                                "cal_gate_pr_auc": float(cal_g.get("date_pr_auc", 0.0)) if cal_g else None,
                                "oof_platt_roc_auc": float(oof_og.get("date_roc_auc", 0.0)) if oof_og else None,
                                "oof_platt_brier": float(oof_og.get("date_brier", 0.0)) if oof_og else None,
                                "oof_platt_ece15": float(oof_og.get("ece_15", 0.0)) if oof_og else None,
                                "ret_cal_buy_rate": float(cal_g.get("actual_pos_rate", 0.0)) if cal_g else None,
                                "item_horizons": ih_summary,
                            }
                except Exception:
                    pass
        self.trainable_params = sum(p.numel() for p in self.ranker.parameters())
        self.per_request_params = sum(
            p.numel() for k, p in self.ranker.named_parameters() if not k.startswith("product_tower.")
        )

        prod_inputs_dev = {
            "text_embedding": self.shared_meta["prod_inputs"]["text_embedding"].float().to(self.dev),
            "demand_features": self.shared_meta["prod_inputs"]["demand_features"].float().to(self.dev),
            "attr_ids": {k: v.to(self.dev) for k, v in self.shared_meta["prod_inputs"]["attr_ids"].items()},
        }
        with torch.no_grad():
            self.v_bn = self.ranker.precompute_product_vectors(prod_inputs_dev).detach()

        # Pre-index per-customer timelines & searchable company directory for live as-of-now inference
        self._init_live_inference_indices()

        # Warmup once so live timings reflect steady-state serving latency
        self.evaluate_case(0)
        print(
            f"[demo-v2] Ready in {time.perf_counter() - t0:.1f}s | {self.n_cases:,} v2_full validation baskets "
            f"({self.pred_dates[0].date()}..{self.pred_dates[-1].date()}, held-out >= {TEST_START_V2.date()} untouched) | "
            f"model={self.active_variant} (ep {self.active_epoch}, cand={self.num_candidate_features}, "
            f"cust={self.num_customer_features}, mh={self.num_item_future_horizons}, dev={self.dev})",
            flush=True,
        )

    def _init_fast_resolver_indices(self) -> None:
        pid_to_idx = {p: i for i, p in enumerate(self.product_ids)}
        self._pid_cont = [
            str(self.cat_indexed.at[p, "container_type"]).strip().upper()
            if p in self.cat_indexed.index and pd.notna(self.cat_indexed.at[p, "container_type"])
            else ""
            for p in self.product_ids
        ]
        df_sorted = self.dev_purchases[["customer_id", "purchase_date", "product_id"]].sort_values(
            "purchase_date", kind="stable"
        )
        self._sku_sale_dates: Dict[int, np.ndarray] = {}
        for pid, grp in df_sorted.groupby("product_id", sort=False):
            if pid in pid_to_idx:
                self._sku_sale_dates[pid_to_idx[pid]] = grp["purchase_date"].to_numpy(dtype="datetime64[ns]")
        self._cust_sku_hist: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for cid, grp in df_sorted.groupby("customer_id", sort=False):
            dts = grp["purchase_date"].to_numpy(dtype="datetime64[ns]")
            pidxs = np.array([pid_to_idx.get(p, -1) for p in grp["product_id"]], dtype=np.int64)
            self._cust_sku_hist[cid] = (dts, pidxs)

    def _fast_resolve_skus(self, top_bns: np.ndarray, cid: str, date: pd.Timestamp, row_allowed: np.ndarray) -> np.ndarray:
        """Bit-exact single-customer causal pack-size resolver strictly < date (<0.2 ms)."""
        dt_64 = date.to_datetime64()
        sku_cnt: Counter[int] = Counter()
        sku_last: Dict[int, int] = {}
        cont_cnt: Counter[str] = Counter()
        entry = self._cust_sku_hist.get(cid)
        if entry is not None:
            dts, pidxs = entry
            stop = int(dts.searchsorted(dt_64, side="left"))
            for pos_e in range(stop):
                p_i = int(pidxs[pos_e])
                if p_i >= 0:
                    sku_cnt[p_i] += 1
                    sku_last[p_i] = pos_e
                    if self._pid_cont[p_i]:
                        cont_cnt[self._pid_cont[p_i]] += 1
        dom_cont = cont_cnt.most_common(1)[0][0] if cont_cnt else ""
        members_map = self.universe["bn_to_member_pid_indices"]
        out = np.full(len(top_bns), -1, dtype=np.int64)
        for k, b_idx in enumerate(top_bns.tolist()):
            if b_idx < 0:
                continue
            elig = [p_i for p_i in members_map[b_idx] if row_allowed[p_i]]
            if not elig:
                continue
            if len(elig) == 1:
                out[k] = elig[0]
                continue
            prior_m = [p_i for p_i in elig if sku_cnt[p_i] > 0]
            if prior_m:
                out[k] = max(prior_m, key=lambda p_i: (sku_cnt[p_i], sku_last[p_i]))
                continue
            if dom_cont:
                cont_m = [p_i for p_i in elig if self._pid_cont[p_i] == dom_cont]
                if cont_m:
                    out[k] = max(
                        cont_m,
                        key=lambda p_i: int(self._sku_sale_dates[p_i].searchsorted(dt_64, side="left"))
                        if p_i in self._sku_sale_dates else 0,
                    )
                    continue
            out[k] = max(
                elig,
                key=lambda p_i: int(self._sku_sale_dates[p_i].searchsorted(dt_64, side="left"))
                if p_i in self._sku_sale_dates else 0,
            )
        return out

    def _init_live_inference_indices(self) -> None:
        """Pre-index per-customer canonical-volume timelines & searchable company directory (< 2026-07-01)."""
        pid_to_bn_vol = _build_pid_to_bn_and_pack_vol(self.catalogue, self.universe)
        df = self.dev_purchases[["customer_id", "purchase_date", "product_id", "quantity"]].copy()
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(1.0).clip(lower=0.0)
        df["day_i"] = (df["purchase_date"] - PURCHASE_DATE_ORIGIN).dt.days.astype(np.int64)
        df["bn_i"] = df["product_id"].map(lambda p: pid_to_bn_vol.get(str(p).strip(), (-1, 1.0))[0]).astype(np.int64)
        df["cvol"] = df["quantity"] * df["product_id"].map(lambda p: pid_to_bn_vol.get(str(p).strip(), (-1, 1.0))[1])

        # Per-customer distinct order days across ALL dev paid lines (matching replenishment_timing.py)
        self._cust_order_days: Dict[str, np.ndarray] = {}
        for cid, grp_all in df.groupby("customer_id", sort=False):
            self._cust_order_days[str(cid)] = np.unique(grp_all["day_i"].to_numpy(dtype=np.int64))
        self._cust_bn_daily: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        self._cust_seq_events: Dict[str, Tuple[np.ndarray, List[Tuple[int, int, float]]]] = {}

        valid_df = df.loc[df["bn_i"] >= 0].sort_values(["customer_id", "day_i", "bn_i"], kind="stable")
        agg = valid_df.groupby(["customer_id", "day_i", "bn_i"], as_index=False, sort=False)[["quantity", "cvol"]].sum()
        for cid, grp in agg.groupby("customer_id", sort=False):
            cid_s = str(cid)
            days_arr = grp["day_i"].to_numpy(dtype=np.int64)
            bns_arr = grp["bn_i"].to_numpy(dtype=np.int64)
            qty_arr = grp["quantity"].to_numpy(dtype=np.float64)
            cvol_arr = grp["cvol"].to_numpy(dtype=np.float64)
            self._cust_seq_events[cid_s] = (
                days_arr,
                [(int(d), int(b), float(q)) for d, b, q in zip(days_arr, bns_arr, qty_arr)],
            )
            per_bn: Dict[int, List[Tuple[int, float, float]]] = {}
            for d, b, q, v in zip(days_arr.tolist(), bns_arr.tolist(), qty_arr.tolist(), cvol_arr.tolist()):
                per_bn.setdefault(b, []).append((d, q, v))
            self._cust_bn_daily[cid_s] = {
                b: (
                    np.asarray([x[0] for x in rows], dtype=np.int64),
                    np.asarray([x[1] for x in rows], dtype=np.float64),
                    np.asarray([x[2] for x in rows], dtype=np.float64),
                )
                for b, rows in per_bn.items()
            }

        # Chronologically indexed validation cases globally & per customer for strictly `<= query_day` live lookups
        val_order = np.argsort(self.pred_days_np, kind="stable")
        self._sorted_val_days = self.pred_days_np[val_order]
        self._sorted_val_idx = val_order.astype(np.int64)
        cust_val_pairs: Dict[str, List[Tuple[int, int]]] = {}
        self._cust_latest_val_idx: Dict[str, int] = {}
        for i, cid in enumerate(self.customer_ids):
            d_v = int(self.pred_days_np[i])
            cust_val_pairs.setdefault(cid, []).append((d_v, i))
            self._cust_latest_val_idx[cid] = i
        self._cust_val_days: Dict[str, np.ndarray] = {}
        self._cust_val_idx: Dict[str, np.ndarray] = {}
        for cid, pairs in cust_val_pairs.items():
            pairs.sort(key=lambda t: (t[0], t[1]))
            self._cust_val_days[cid] = np.asarray([t[0] for t in pairs], dtype=np.int64)
            self._cust_val_idx[cid] = np.asarray([t[1] for t in pairs], dtype=np.int64)
        self._latest_val_idx = int(self._sorted_val_idx[-1]) if len(self._sorted_val_idx) > 0 else 0
        self._max_dev_date = pd.Timestamp(self.dev_purchases["purchase_date"].max()).normalize()

        # Searchable company directory across ALL known companies
        all_cids = sorted(set(self.company_map.keys()) | set(self._cust_order_days.keys()) | set(self._cust_latest_val_idx.keys()))
        directory: List[Dict[str, Any]] = []
        for cid in all_cids:
            comp = self.company_map.get(cid, {})
            odays = self._cust_order_days.get(cid)
            n_ord = int(len(odays)) if odays is not None else 0
            last_dt = (
                str((PURCHASE_DATE_ORIGIN + pd.Timedelta(days=int(odays[-1]))).date())
                if (odays is not None and len(odays) > 0)
                else None
            )
            nm = str(comp.get("company_name", cid)) if pd.notna(comp.get("company_name", "")) else cid
            ct = str(comp.get("city", "—")) if pd.notna(comp.get("city", "")) else "—"
            rg = str(comp.get("region_code", "—")) if pd.notna(comp.get("region_code", "")) else "—"
            ind = str(comp.get("industry_branch", "—")) if pd.notna(comp.get("industry_branch", "")) else "—"
            directory.append(
                {
                    "customer_id": cid,
                    "company_name": nm,
                    "city": ct,
                    "region": rg,
                    "industry": ind,
                    "order_days": n_ord,
                    "total_orders": n_ord,
                    "last_order_date": last_dt,
                    "in_validation": cid in self._cust_latest_val_idx,
                    "_blob": f"{cid} {nm} {ct} {rg} {ind}".lower(),
                }
            )
        directory.sort(key=lambda r: (-int(r["order_days"]), r["company_name"].lower()))
        self._company_directory = directory
        self._val_case_by_cid_day: Dict[Tuple[str, int], int] = {
            (self.customer_ids[i], int(self.pred_days_np[i])): i for i in range(self.n_cases)
        }

    def _compute_live_timing_for_query(
        self,
        cid: str,
        query_day: int,
        as_of_date: pd.Timestamp,
        allowed_row: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any], Dict[int, Dict[str, Any]]]:
        """Compute exact `cust_timing_4`, `item_timing_2`, `cust_extra_3`, `item_last10`, & wait indicators `< query_day`."""
        odays_all = self._cust_order_days.get(cid)
        if odays_all is not None:
            stop = int(odays_all.searchsorted(query_day, side="left"))
            prior_odays = odays_all[:stop].tolist()
        else:
            prior_odays = []

        if prior_odays:
            cust_t4_tuple, c_med_val, c_sig_val = _customer_timing(
                prior_odays, query_day, (self._fb_cust_med, self._fb_cust_std)
            )
            cust_t4 = np.asarray(cust_t4_tuple, dtype=np.float32)
            c_reg = float(c_med_val / (c_med_val + c_sig_val))
            last10_start = int(prior_odays[-10] if len(prior_odays) >= 10 else prior_odays[0])
            last10_denom = float(min(10, len(prior_odays)))
        else:
            cust_t4 = np.zeros(4, dtype=np.float32)
            c_reg = 0.0
            last10_start = 0
            last10_denom = 1.0

        if len(prior_odays) >= 2:
            c_med = float(np.clip(np.median(np.diff(prior_odays)), 1.0, 365.0))
        elif len(prior_odays) == 1:
            c_med = float(self._fb_cust_med)
        else:
            c_med = None
        last_ord_ts = (PURCHASE_DATE_ORIGIN + pd.Timedelta(days=int(prior_odays[-1]))) if prior_odays else None
        cust_wait = _wait_indicator(
            as_of_date=as_of_date,
            last_date=last_ord_ts,
            expected_cycle_days=c_med,
            is_new_entity=(len(prior_odays) == 0),
        )

        item_t2 = np.zeros((self.n_bn, 2), dtype=np.float32)
        item_last10 = np.zeros((self.n_bn,), dtype=np.float32)
        item_waits: Dict[int, Dict[str, Any]] = {}
        max_peak = 0.0
        sum_peak = 0.0
        bn_map = self._cust_bn_daily.get(cid, {})
        for bn_i, (d_arr, _q_arr, v_arr) in bn_map.items():
            stop = int(d_arr.searchsorted(query_day, side="left"))
            if stop <= 0:
                continue
            p_days = d_arr[:stop].tolist()
            p_vols = v_arr[:stop]
            sum_v = float(p_vols.sum())
            last_v = float(p_vols[-1])
            prior = (self._prod_med_prior[bn_i], self._prod_std_prior[bn_i])
            it_pair, *_ = _item_timing([p_days, sum_v, last_v], query_day, prior)
            item_t2[bn_i, 0] = float(it_pair[0])
            peak = float(it_pair[1])
            item_t2[bn_i, 1] = peak
            if prior_odays:
                cnt_last10 = len(p_days) - bisect_left(p_days, last10_start)
                if cnt_last10 > 0:
                    item_last10[bn_i] = min(1.0, cnt_last10 / last10_denom)
            if allowed_row is None or bool(allowed_row[bn_i]):
                if peak > max_peak:
                    max_peak = peak
                sum_peak += peak

            if len(p_days) >= 2:
                i_med = float(np.clip(np.median(np.diff(p_days)), 1.0, 365.0))
                avg_prev_v = max(1e-6, (sum_v - last_v) / (len(p_days) - 1))
                vol_ratio = float(np.clip(last_v / avg_prev_v, 0.25, 4.0))
                eff_cycle = float(np.clip(i_med * vol_ratio, 1.0, 365.0))
            else:
                eff_cycle = float(self._prod_med_prior[bn_i])
            item_waits[bn_i] = _wait_indicator(
                as_of_date=as_of_date,
                last_date=PURCHASE_DATE_ORIGIN + pd.Timedelta(days=int(p_days[-1])),
                expected_cycle_days=eff_cycle,
                is_new_entity=False,
            )
        cust_extra_3 = np.asarray(
            [c_reg, max_peak, min(1.0, math.log1p(sum_peak) / math.log1p(50.0))],
            dtype=np.float32,
        )
        return cust_t4, item_t2, cust_extra_3, item_last10, cust_wait, item_waits

    def _compute_live_span_replenishment_for_query(
        self,
        cid: str,
        query_day: int,
        allowed_row: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Compute exact v5 EWMA Fenton-Wilkinson Log-Normal `(cust_span (1,5,4), item_repl_params (1,C,4))` `< query_day`."""
        if not self.span_replenishment_enabled:
            return None, None
        cust_span = np.zeros((NUM_SPANS_5, NUM_CUST_SPAN_FEATURES), dtype=np.float32)
        item_params = np.zeros((self.n_bn, ITEM_REPL_PARAM_DIM), dtype=np.float32)

        odays_all = self._cust_order_days.get(cid)
        if odays_all is not None:
            c_idx = int(odays_all.searchsorted(query_day, side="left"))
            prior_odays = odays_all[:c_idx]
        else:
            c_idx = 0
            prior_odays = np.zeros(0, dtype=np.int64)

        if c_idx > 0:
            c_age = float(max(0, int(query_day) - int(prior_odays[-1])))
            if c_idx >= 2:
                c_gaps = np.diff(prior_odays.astype(np.float64))
                c_med, c_sigma_log = _ewma_log_mean_and_eb_sigma(c_gaps, self._cust_log_std_prior)
            else:
                c_med, c_sigma_log = max(1.0, float(self._fb_cust_med)), float(self._cust_log_std_prior)
            c_exp_norm, c_due_z, _, c_lapse = compute_span_raw_expected_and_due_z_scalar(
                c_age, c_med, c_sigma_log, ratio=1.0
            )
            cust_span[:, 0] = c_exp_norm.astype(np.float32)
            cust_span[:, 1] = c_due_z.astype(np.float32)
            cust_span[:, 3] = float(c_lapse)

            sum_item_raw = np.zeros((NUM_SPANS_5,), dtype=np.float64)
            bn_map = self._cust_bn_daily.get(cid, {})
            for bn_i, (d_arr, _q_arr, v_arr) in bn_map.items():
                i_idx = int(d_arr.searchsorted(query_day, side="left"))
                if i_idx <= 0:
                    continue
                i_age = float(max(0, int(query_day) - int(d_arr[i_idx - 1])))
                i_ratio = 1.0
                if i_idx == 1:
                    i_med = max(1.0, float(self._prod_med_prior[bn_i]))
                    i_sigma_log = float(self._item_log_std_prior)
                else:
                    i_gaps = np.diff(d_arr[:i_idx].astype(np.float64))
                    i_med, i_sigma_log = _ewma_log_mean_and_eb_sigma(i_gaps, self._item_log_std_prior)
                    last_v = float(v_arr[i_idx - 1])
                    prior_avg = _ewma_prior_avg_vol(v_arr[: i_idx - 1].tolist())
                    if prior_avg > 1e-6 and last_v > 1e-6:
                        i_ratio = min(4.0, max(0.25, last_v / prior_avg))
                item_params[bn_i, 0] = i_age
                item_params[bn_i, 1] = i_med
                item_params[bn_i, 2] = i_sigma_log
                item_params[bn_i, 3] = i_ratio
                if allowed_row is None or bool(allowed_row[bn_i]):
                    _, _, i_raw_e, _ = compute_span_raw_expected_and_due_z_scalar(
                        i_age, i_med, i_sigma_log, ratio=i_ratio
                    )
                    sum_item_raw += i_raw_e
            cust_span[:, 2] = np.minimum(1.0, np.log1p(sum_item_raw) / _SPAN_LOG1P_50).astype(np.float32)

        return (
            torch.from_numpy(cust_span).unsqueeze(0).to(self.dev),
            torch.from_numpy(item_params).unsqueeze(0).to(self.dev),
        )

    def _extract_model_logits(
        self,
        res: Mapping[str, Any],
        *,
        allowed_t: torch.Tensor,
        unseen_row: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """Extract `(s_main_1d, s_unseen_1d, mh_main, mh_unseen, esmm_ord_eff_5d)` applying analytic `bayes_logit_shift_1d`."""
        mh_main = (
            res["item_horizon_logits"].squeeze(0).float().cpu().numpy()
            if res.get("item_horizon_logits") is not None
            else None
        )
        mh_unseen = (
            res["unseen_item_horizon_logits"].squeeze(0).float().cpu().numpy()
            if res.get("unseen_item_horizon_logits") is not None
            else None
        )
        if self.esmm_order_gate and res.get("esmm_order_logits") is not None:
            ord_all = res["esmm_order_logits"].float()  # (1, S)
            un_gate_all = res["esmm_any_unseen_logits"].float()  # (1, S)
            shift_1d = float(self.bayes_logit_shift_1d)
            ord_eff = ord_all.clone()
            ord_eff[:, 0:1] = ord_eff[:, 0:1] + shift_1d
            esmm_ord_np = ord_eff.squeeze(0).cpu().numpy()

            if shift_1d != 0.0 and res.get("esmm_cond_main_logits") is not None:
                unseen_t = torch.from_numpy(unseen_row).unsqueeze(0).to(device=allowed_t.device, dtype=torch.bool)
                has_seen = (allowed_t & (~unseen_t)).any(dim=-1)
                ord_1d = ord_eff[:, 0:1]
                un_gate_1d = un_gate_all[:, 0:1]
                cm_1d = res["esmm_cond_main_logits"].float()
                cu_1d = res["esmm_cond_unseen_logits"].float()
                m_joint = combine_esmm_logits(ord_1d, cm_1d)
                m_1d_t = torch.where(has_seen[:, None], m_joint, cm_1d).masked_fill(~allowed_t, -torch.inf)
                u_joint = combine_esmm_unseen_logits(ord_1d, un_gate_1d, cu_1d, has_seen[:, None])
                u_1d_t = torch.where(has_seen[:, None], u_joint, cu_1d).masked_fill(~allowed_t, -torch.inf)
                return (
                    m_1d_t.squeeze(0).cpu().numpy(),
                    u_1d_t.squeeze(0).cpu().numpy(),
                    mh_main,
                    mh_unseen,
                    esmm_ord_np,
                )
            return (
                res["output"].logits.squeeze(0).float().cpu().numpy(),
                res["unseen_logits"].squeeze(0).float().cpu().numpy(),
                mh_main,
                mh_unseen,
                esmm_ord_np,
            )

        return (
            res["output"].logits.squeeze(0).float().cpu().numpy(),
            res["unseen_logits"].squeeze(0).float().cpu().numpy(),
            mh_main,
            mh_unseen,
            None,
        )

    def _assemble_model_inputs_for_timing(
        self,
        cand_42: np.ndarray,
        cust_7: np.ndarray,
        cust_t4: np.ndarray,
        item_t2: np.ndarray,
        cust_extra_3: Optional[np.ndarray] = None,
        item_last10: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Assemble `(cand_in, cust_in)` matching loaded checkpoint dims (`42D/7D`, `43D/11D`, or `44D/14D`)."""
        if self.use_repeat_rich_44 and self.num_candidate_features == NUM_CAND_44_FEATURES:
            cand_in = np.empty((self.n_bn, NUM_CAND_44_FEATURES), dtype=np.float32)
            cand_in[:, :4] = cand_42[:, :4]
            cand_in[:, 4] = item_t2[:, 0]
            cand_in[:, 5:42] = cand_42[:, 5:42]
            cand_in[:, 42] = item_t2[:, 1]
            cand_in[:, 43] = item_last10 if item_last10 is not None else 0.0
        elif self.use_timing_43 and self.num_candidate_features == NUM_CAND_43_TIMING_FEATURES:
            cand_in = np.empty((self.n_bn, NUM_CAND_43_TIMING_FEATURES), dtype=np.float32)
            cand_in[:, :4] = cand_42[:, :4]
            cand_in[:, 4] = item_t2[:, 0]
            cand_in[:, 5:42] = cand_42[:, 5:42]
            cand_in[:, 42] = item_t2[:, 1]
        else:
            cand_in = cand_42.astype(np.float32, copy=False)

        if self.num_customer_features == NUM_CUST_14_TIMING_FEATURES:
            ce3 = cust_extra_3 if cust_extra_3 is not None else np.zeros(3, dtype=np.float32)
            cust_in = np.concatenate([cust_7, cust_t4, ce3], axis=-1).astype(np.float32)
        elif self.num_customer_features == NUM_CUST_11_TIMING_FEATURES:
            cust_in = np.concatenate([cust_7, cust_t4], axis=-1).astype(np.float32)
        elif self.num_customer_features == 8:
            cust_in = np.concatenate([cust_7, cust_t4[:1]], axis=-1).astype(np.float32)
        else:
            cust_in = cust_7.astype(np.float32, copy=False)
        return cand_in, cust_in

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

    def _build_live_sequence(self, cid: str, query_day: int, seq_len: int = 32) -> Dict[str, torch.Tensor]:
        """Build strictly causal 32-event sequence tensor as of `query_day`."""
        sequence = np.zeros((1, seq_len, 9), dtype=np.float32)
        attn_mask = np.zeros((1, seq_len), dtype=np.int64)
        seq_bn_ids = np.zeros((1, seq_len), dtype=np.int64)
        seq_dates = np.zeros((1, seq_len), dtype=np.float32)

        entry = self._cust_seq_events.get(cid)
        if entry is not None:
            days_arr, evs = entry
            stop = int(days_arr.searchsorted(query_day, side="left"))
            if stop > 0:
                prior = evs[:stop]
                start_keep = max(0, stop - seq_len)
                log_qty_cap = math.log1p(SEQ_QTY_CAP_CANONICAL)
                log50 = math.log1p(50.0)
                bn_cnt: Dict[int, int] = {}
                bn_vol: Dict[int, float] = {}
                cum_vol = 0.0
                prev_day = prior[0][0]
                last_day = prior[-1][0]
                for i_e, (d_i, b_i, q_v) in enumerate(prior):
                    prev_c = bn_cnt.get(b_i, 0)
                    bn_cnt[b_i] = prev_c + 1
                    bn_vol[b_i] = bn_vol.get(b_i, 0.0) + q_v
                    cum_vol += q_v
                    gap = max(0, d_i - prev_day) if i_e > 0 else 0
                    prev_day = d_i
                    if i_e >= start_keep:
                        slot = i_e - start_keep
                        attn_mask[0, slot] = 1
                        seq_bn_ids[0, slot] = b_i + 1
                        seq_dates[0, slot] = float(d_i) / 365.25
                        age_rel = max(0, last_day - d_i)
                        sequence[0, slot, 0] = min(1.0, math.log1p(max(0.0, q_v)) / log_qty_cap)
                        sequence[0, slot, 1] = float(age_rel) / (float(age_rel) + 90.0)
                        sequence[0, slot, 2] = min(1.0, float(gap) / 365.0)
                        sequence[0, slot, 5] = min(1.0, math.log1p(prev_c) / log50)
                        sequence[0, slot, 6] = min(1.0, bn_vol[b_i] / max(cum_vol, 1e-6))
                        sequence[0, slot, 7] = 1.0 if prev_c > 0 else 0.0
                        sequence[0, slot, 8] = 1.0
        return {
            "sequence": torch.from_numpy(sequence),
            "attention_mask": torch.from_numpy(attn_mask),
            "seq_product_ids": torch.from_numpy(seq_bn_ids),
            "seq_purchase_dates": torch.from_numpy(seq_dates),
        }

    def live_infer(
        self,
        customer_id: str,
        *,
        as_of_date: Optional[str] = None,
        mode: str = "blended",
        sort_by: str = "1d",
        top_k: int = 20,
    ) -> Dict[str, Any]:
        """Compute live statistical state for any company as of `as_of_date` and score all 1,141 products across 1d..60d."""
        cid = str(customer_id).strip()
        mode_clean = str(mode or "blended").strip().lower()
        if mode_clean not in SUPPORTED_RANKING_MODES:
            mode_clean = "blended"
        sort_clean = str(sort_by or "1d").strip().lower()
        if sort_clean not in HORIZON_KEYS:
            sort_clean = "1d"
        k_lim = max(5, min(60, int(top_k)))

        if as_of_date:
            as_of_ts = pd.Timestamp(as_of_date).normalize()
        else:
            as_of_ts = pd.Timestamp.today().normalize()
        query_day = int((as_of_ts - PURCHASE_DATE_ORIGIN).days)

        with self.lock:
            t_feat0 = time.perf_counter()
            # Strictly date-matched snapshots (`pred_day <= query_day`) so historical requests NEVER read future market/financial/eligibility data
            g_pos = int(np.searchsorted(self._sorted_val_days, query_day, side="right")) - 1
            has_global_snap = g_pos >= 0
            global_idx = int(self._sorted_val_idx[g_pos]) if has_global_snap else -1

            c_days = self._cust_val_days.get(cid)
            c_pos = int(np.searchsorted(c_days, query_day, side="right")) - 1 if c_days is not None else -1
            in_val_at_date = c_pos >= 0
            cust_base_idx = int(self._cust_val_idx[cid][c_pos]) if in_val_at_date else -1
            static_val_idx = self._cust_latest_val_idx.get(cid, -1)

            global_keep = {8, 18, 19, 20, 21, 22, 23}
            if in_val_at_date:
                cand_42 = assemble_cand_42(self.val_cand38_mm[cust_base_idx], self.val_extra5_mm[cust_base_idx]).copy()
                if has_global_snap and global_idx != cust_base_idx:
                    # Refresh global market cols from the date-matched global snapshot (<= query_day)
                    g_cand = assemble_cand_42(self.val_cand38_mm[global_idx], self.val_extra5_mm[global_idx])
                    for col_i in global_keep:
                        cand_42[:, col_i] = g_cand[:, col_i]
            elif has_global_snap:
                cand_42 = assemble_cand_42(self.val_cand38_mm[global_idx], self.val_extra5_mm[global_idx]).copy()
                for col_i in range(NUM_CAND_42_FEATURES):
                    if col_i not in global_keep:
                        cand_42[:, col_i] = 0.0
            else:
                cand_42 = np.zeros((self.n_bn, NUM_CAND_42_FEATURES), dtype=np.float32)
            cand_42[:, 0:5] = 0.0
            cand_42[:, 3] = 1.0  # default recency = 1.0 when never bought

            if has_global_snap:
                allowed_row = self.allowed_np[global_idx].copy()
                sku_allowed_row = self.sku_allowed_np[global_idx].copy()
            else:
                # Pre-validation date: derive strictly causal eligibility (< as_of_ts) from observed prior sales
                dt_64 = np.datetime64(as_of_ts, "ns")
                sku_allowed_row = np.zeros(len(self.product_ids), dtype=bool)
                for p_i, s_dates in self._sku_sale_dates.items():
                    if int(s_dates.searchsorted(dt_64, side="left")) > 0:
                        sku_allowed_row[p_i] = True
                allowed_row = np.zeros(self.n_bn, dtype=bool)
                for bn_i, member_pidxs in enumerate(self.universe["bn_to_member_pid_indices"]):
                    if any(sku_allowed_row[int(pi)] for pi in member_pidxs):
                        allowed_row[bn_i] = True

            # Recompute live repeat stats & replenishment timing strictly < query_day
            cust_t4, item_t2, cust_extra_3, item_last10, cust_wait, item_waits = self._compute_live_timing_for_query(
                cid, query_day, as_of_ts, allowed_row=allowed_row
            )
            unseen_row = np.ones(self.n_bn, dtype=bool)
            bn_map = self._cust_bn_daily.get(cid, {})
            tot_qty = 0.0
            bn_live: Dict[int, Tuple[int, float, int, float]] = {}
            for bn_i, (d_arr, q_arr, _v_arr) in bn_map.items():
                stop = int(d_arr.searchsorted(query_day, side="left"))
                if stop <= 0:
                    continue
                cnt = stop
                qty_s = float(q_arr[:stop].sum())
                tot_qty += qty_s
                delta_d = max(0, query_day - int(d_arr[stop - 1]))
                med_g = float(np.median(np.diff(d_arr[:stop]))) if stop >= 2 else float(self._prod_med_prior[bn_i])
                bn_live[bn_i] = (cnt, qty_s, delta_d, med_g)

            log50 = math.log1p(50.0)
            log365 = math.log1p(365.0)
            for bn_i, (cnt, qty_s, delta_d, med_g) in bn_live.items():
                unseen_row[bn_i] = False
                cand_42[bn_i, 0] = 1.0
                cand_42[bn_i, 1] = min(1.0, math.log1p(cnt) / log50)
                cand_42[bn_i, 2] = min(1.0, qty_s / max(tot_qty, 1e-6))
                cand_42[bn_i, 3] = min(1.0, math.log1p(float(delta_d)) / log365)
                if cnt >= 2:
                    cand_42[bn_i, 4] = min(1.0, (float(delta_d) / max(1.0, med_g)) / 5.0)

            # Live CUST_7 (refreshing customer_age, 30d/90d activity as of query_day; financial ratios strictly <= query_day)
            if in_val_at_date:
                cust_11_base = self.val_meta["tabular_features"][cust_base_idx].float().numpy().copy()
            else:
                cust_11_base = np.zeros(len(CUSTOMER_DYNAMIC_11_FEATURE_NAMES), dtype=np.float32)
            cust_7 = cust_11_base[[0, 2, 3, 4, 5, 6, 8]].astype(np.float32, copy=True)
            odays_all = self._cust_order_days.get(cid)
            if odays_all is not None:
                stop_o = int(odays_all.searchsorted(query_day, side="left"))
                prior_o = odays_all[:stop_o]
            else:
                prior_o = np.zeros(0, dtype=np.int64)
            if len(prior_o) > 0:
                age_d = max(0, query_day - int(prior_o[-1]))
                n30 = int((prior_o >= (query_day - 30)).sum())
                n90 = int((prior_o >= (query_day - 90)).sum())
                cust_7[0] = min(float(age_d) / 365.0, 1.0)
                cust_7[1] = min(1.0, math.log1p(n30) / math.log1p(1000.0))
                cust_7[2] = min(1.0, math.log1p(n90) / math.log1p(1000.0))
            else:
                cust_7[0] = 1.0
                cust_7[1] = 0.0
                cust_7[2] = 0.0

            cand_in, cust_in = self._assemble_model_inputs_for_timing(
                cand_42, cust_7, cust_t4, item_t2, cust_extra_3, item_last10
            )
            cust_span_t, item_repl_t = self._compute_live_span_replenishment_for_query(
                cid, query_day, allowed_row=allowed_row
            )
            seq_d = self._build_live_sequence(cid, query_day, seq_len=self.ranker.max_seq_len)

            comp = self.company_map.get(cid, {})
            if static_val_idx >= 0:
                text_t = self.val_meta["text_embedding"][static_val_idx : static_val_idx + 1].float().to(self.dev)
                city_t = self.val_meta["city_id"][static_val_idx : static_val_idx + 1].long().to(self.dev)
                reg_t = self.val_meta["region_id"][static_val_idx : static_val_idx + 1].long().to(self.dev)
                ind_t = self.val_meta["industry_id"][static_val_idx : static_val_idx + 1].long().to(self.dev)
            else:
                text_t = torch.zeros((1, 1024), dtype=torch.float32, device=self.dev)
                city_t = torch.tensor([self.vocabs["city_vocab"].get(str(comp.get("city", "")), 0)], dtype=torch.long, device=self.dev)
                reg_t = torch.tensor([self.vocabs["region_vocab"].get(str(comp.get("region_code", "")), 0)], dtype=torch.long, device=self.dev)
                ind_t = torch.tensor([self.vocabs["industry_vocab"].get(str(comp.get("industry_branch", "")), 0)], dtype=torch.long, device=self.dev)
            t_feat_ms = 1000.0 * (time.perf_counter() - t_feat0)

            # Live PyTorch forward pass
            t_inf0 = time.perf_counter()
            allowed_t = torch.from_numpy(allowed_row).unsqueeze(0).to(self.dev)
            with torch.no_grad():
                res = self.ranker(
                    company_text_embedding=text_t,
                    city_id=city_t,
                    region_id=reg_t,
                    industry_id=ind_t,
                    customer_features=torch.from_numpy(cust_in).unsqueeze(0).to(self.dev),
                    sequence=seq_d["sequence"].to(self.dev),
                    attention_mask=seq_d["attention_mask"].to(self.dev),
                    seq_product_ids=seq_d["seq_product_ids"].to(self.dev),
                    seq_purchase_dates=seq_d["seq_purchase_dates"].to(self.dev),
                    prediction_day=torch.tensor([float(query_day)], dtype=torch.float32, device=self.dev),
                    candidate_features=torch.from_numpy(cand_in).unsqueeze(0).to(self.dev),
                    candidate_mask=allowed_t,
                    cust_span_feats=cust_span_t,
                    item_repl_params=item_repl_t,
                    precomputed_v_bn=self.v_bn,
                    return_aux=False,
                )
                s_main_1d, s_unseen_1d, mh_main, mh_unseen, esmm_ord_np = self._extract_model_logits(
                    res, allowed_t=allowed_t, unseen_row=unseen_row
                )
                if self.dev.type == "mps":
                    torch.mps.synchronize()
            t_inf_ms = 1000.0 * (time.perf_counter() - t_inf0)

            # Route 1d and future spans (for RCR/negative-date models, Main and Option A share the exact probability scale;
            # for legacy 42D/7D reference checkpoints, apply full-fit affine calibration for blended 1d ranking).
            use_legacy_affine = not self.use_timing_43
            a_cal, b_cal = self.full_fit_ab if use_legacy_affine else (1.0, 0.0)
            elig_unseen = allowed_row & unseen_row
            elig_repeat = allowed_row & (~unseen_row)

            def _route_1d(sm: np.ndarray, su: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
                if mode_clean == "pure_unseen":
                    return np.where(elig_unseen, su, -np.inf), elig_unseen
                if mode_clean == "repeat_only":
                    return np.where(elig_repeat, sm, -np.inf), elig_repeat
                if mode_clean == "main_only":
                    return np.where(allowed_row, sm, -np.inf), allowed_row
                su_s = np.where(elig_unseen, a_cal * su + b_cal, 0.0)
                sm_s = np.where(allowed_row, sm, 0.0)
                return np.where(allowed_row, np.where(unseen_row, su_s, sm_s), -np.inf), allowed_row

            scores_1d, active_mask = _route_1d(s_main_1d, s_unseen_1d)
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
                        sc_h = np.where(allowed_row, sm_h, -np.inf)
                    else:
                        sc_h = np.where(allowed_row, np.where(unseen_row, su_h, sm_h), -np.inf)
                    scores_by_h[h_name] = sc_h
                    probs_by_h[h_name] = np.where(active_mask, 1.0 / (1.0 + np.exp(-np.clip(sc_h, -20.0, 20.0))), 0.0)

            sort_key = sort_clean if scores_by_h.get(sort_clean) is not None else "1d"
            sort_scores = scores_by_h[sort_key]
            assert sort_scores is not None
            order = torch.from_numpy(sort_scores.astype(np.float64)).argsort(descending=True, stable=True).numpy()
            valid_count = int(active_mask.sum())
            top_bns = order[: min(k_lim, valid_count)]

            t_res0 = time.perf_counter()
            resolved_sku_idx = self._fast_resolve_skus(top_bns, cid, as_of_ts, sku_allowed_row)
            t_res_ms = 1000.0 * (time.perf_counter() - t_res0)

            # Customer readiness across all horizons: exact ESMM order gate when enabled, else Noisy-OR fallback
            if self.esmm_order_gate and esmm_ord_np is not None:
                readiness_disjoint: Dict[str, Optional[float]] = {
                    h: (round(_sigmoid_scalar(float(esmm_ord_np[h_i])), 4) if h_i < len(esmm_ord_np) else None)
                    for h_i, h in enumerate(HORIZON_KEYS)
                }
            else:
                readiness_disjoint = {
                    h: (round(_noisy_or_any_buy(probs_by_h[h], allowed_row), 4) if probs_by_h[h] is not None else None)
                    for h in HORIZON_KEYS
                }
            readiness_cum = _cumulative_from_disjoint(readiness_disjoint)

            predictions = []
            for r0, bn_i in enumerate(top_bns.tolist()):
                meta = self.bn_meta[bn_i]
                is_new = bool(unseen_row[bn_i])
                p_disj: Dict[str, Optional[float]] = {
                    h: (round(float(probs_by_h[h][bn_i]), 4) if probs_by_h[h] is not None else None)
                    for h in HORIZON_KEYS
                }
                p_cum = _cumulative_from_disjoint(p_disj)
                r_pidx = int(resolved_sku_idx[r0])
                sku_label = "—"
                if r_pidx >= 0:
                    r_pid = self.product_ids[r_pidx]
                    if r_pid in self.cat_indexed.index:
                        r_row = self.cat_indexed.loc[r_pid]
                        cont = str(r_row.get("container_type", "")) if pd.notna(r_row.get("container_type", "")) else ""
                        sku_label = f"{r_pid} ({cont})" if cont else r_pid
                    else:
                        sku_label = r_pid

                wait_info = item_waits.get(
                    bn_i,
                    _wait_indicator(as_of_date=as_of_ts, last_date=None, expected_cycle_days=None, is_new_entity=is_new),
                )
                f_row = cand_42[bn_i]
                drivers: List[str] = []
                if bn_i in bn_live:
                    cnt, _q, delta_d, _mg = bn_live[bn_i]
                    drivers.append(f"Repeat {cnt}x · {delta_d}d ago")
                else:
                    cf_rec = float(f_row[C42_IDX["full_cf_recency_weighted"]])
                    if cf_rec > 0.08:
                        drivers.append(f"CF {cf_rec:.2f}")
                if f_row[C42_IDX["mgr_base_name_share_30d"]] > 0.02:
                    drivers.append(f"Mgr 30d {100 * f_row[C42_IDX['mgr_base_name_share_30d']]:.1f}%")
                if f_row[C42_IDX["base_name_industry_affinity"]] > 0.03:
                    drivers.append(f"Industry {100 * f_row[C42_IDX['base_name_industry_affinity']]:.1f}%")
                if f_row[C42_IDX["app_matches_company_equipment"]] > 0.5:
                    drivers.append("Equipment match")

                predictions.append(
                    {
                        "rank": r0 + 1,
                        "bn_idx": bn_i,
                        "base_name": meta["base_name"],
                        "brand": meta["brand"],
                        "category": meta["category"],
                        "resolved_sku": sku_label,
                        "is_repeat_candidate": not is_new,
                        "wait": wait_info,
                        "probs_disjoint": p_disj,
                        "probs_cumulative": p_cum,
                        "drivers": drivers[:3],
                    }
                )

            # Strictly-prior history rows (< as_of_ts)
            hist_df = self.histories.get(cid)
            prior_df = (
                hist_df.loc[hist_df["purchase_date"] < as_of_ts].sort_values("purchase_date", ascending=False)
                if hist_df is not None
                else self.dev_purchases.iloc[:0]
            )
            all_pid_to_bn = self.universe["all_pid_to_bn"]
            prior_history_rows = []
            if not prior_df.empty:
                p_view = prior_df.assign(bn=prior_df["product_id"].map(all_pid_to_bn).fillna(prior_df["product_id"]))
                agg_h = (
                    p_view.groupby(["purchase_date", "bn"], as_index=False)["quantity"]
                    .sum()
                    .sort_values(["purchase_date", "quantity"], ascending=[False, False])
                )
                by_bn = self.universe["bn_to_idx"]
                for _, r in agg_h.head(18).iterrows():
                    bn_s = str(r["bn"])
                    meta = self.bn_meta[by_bn[bn_s]] if bn_s in by_bn else {"brand": "", "category": ""}
                    prior_history_rows.append(
                        {
                            "date": str(pd.Timestamp(r["purchase_date"]).date()),
                            "days_ago": int((as_of_ts - pd.Timestamp(r["purchase_date"])).days),
                            "base_name": bn_s,
                            "brand": meta["brand"],
                            "category": meta["category"],
                            "quantity": round(float(r["quantity"]), 2),
                        }
                    )

            desc_str = str(comp.get("description", "")) if pd.notna(comp.get("description", "")) else ""
            ind_str = str(comp.get("industry_branch", "")) if pd.notna(comp.get("industry_branch", "")) else ""
            equip_domains = sorted(parse_company_equipment_domains(desc_str, ind_str, frozen_v5=False))
            return {
                "customer_id": cid,
                "as_of_date": str(as_of_ts.date()),
                "latest_data_date": str(self._max_dev_date.date()),
                "ranking_mode": mode_clean,
                "sort_by": sort_key,
                "has_multi_horizon": self.has_multi_horizon,
                "horizons": list(HORIZON_KEYS),
                "eligible_formulations": valid_count,
                "total_formulations": int(self.n_bn),
                "timings_ms": {
                    "features_and_sequence": round(t_feat_ms, 2),
                    "fullpool_ups_canr": round(t_inf_ms, 2),
                    "pack_resolution": round(t_res_ms, 2),
                    "total": round(t_feat_ms + t_inf_ms + t_res_ms, 2),
                },
                "customer_readiness": {
                    "wait": cust_wait,
                    "probs_disjoint": readiness_disjoint,
                    "probs_cumulative": readiness_cum,
                    "cumulative_method": "independent_window_approximation",
                    "smooth_no_weekday_cliffs": True,
                },
                "customer": {
                    "customer_id": cid,
                    "company_name": str(comp.get("company_name", cid)) if pd.notna(comp.get("company_name", "")) else cid,
                    "city": str(comp.get("city", "—")) if pd.notna(comp.get("city", "")) else "—",
                    "region": str(comp.get("region_code", "—")) if pd.notna(comp.get("region_code", "")) else "—",
                    "industry": ind_str or "—",
                    "sales_branch": str(comp.get("sales_branch", "—")) if pd.notna(comp.get("sales_branch", "")) else "—",
                    "description_snippet": (desc_str[:220] + "...") if len(desc_str) > 220 else (desc_str or "No company description recorded."),
                    "equipment_domains": equip_domains,
                    "is_first_observed": len(prior_o) == 0,
                    "prior_order_days": int(len(prior_o)),
                    "prior_distinct_formulations": int(len(bn_live)),
                    "median_order_gap_days": cust_wait["expected_cycle_days"],
                    "days_since_last_order": cust_wait["days_since_last"],
                    "financial": {
                        "prepaid_or_cash_pct": round(100.0 * float(cust_11_base[U11_IDX["cust_prepaid_or_cash_ratio"]]), 1),
                        "avg_deferral_days": round(90.0 * float(cust_11_base[U11_IDX["cust_avg_deferral_days_norm"]]), 1),
                        "overdue_unpaid_pct": round(100.0 * float(cust_11_base[U11_IDX["cust_overdue_unpaid_ratio"]]), 1),
                    },
                },
                "prior_history": prior_history_rows,
                "predictions": predictions,
            }

    def metadata_payload(self) -> Dict[str, Any]:
        return {
            "model_family": "v2_full",
            "title": "B2B Product Demand & Replenishment Engine",
            "split_label": "Out-of-Time Validation",
            "split_window_note": f"Validation {self.pred_dates[0].date()} to {self.pred_dates[-1].date()} (Held-out Test >= {TEST_START_V2.date()} strictly untouched)",
            "pipeline_labels": {
                "step2_title": (
                    f"2. cand_{self.num_candidate_features} + CUST_{self.num_customer_features} + "
                    f"{'SEQ_10 (5-Span v5)' if self.span_replenishment_enabled else 'SEQ_5'}"
                ),
                "step2_desc": (
                    f"{self.num_candidate_features} candidate + {self.num_customer_features} customer"
                    + (" + v5 EWMA Log-Normal 5-span + SEQ_10" if self.span_replenishment_enabled else f" ({len(self.cust_mlp_feature_indices)} timing in MLP) + 5 sequence")
                ),
                "step3_title": (
                    "3. E2E Wave2BE2ERanker · PerSpanFiLM + Dual-Gate ESMM"
                    if (self.span_replenishment_enabled and self.esmm_order_gate)
                    else "3. E2E Wave2BE2ERanker + Option A"
                ),
                "step3_desc": (
                    f"{'5-horizon (1d..60d)' if self.has_multi_horizon else '1d head'}"
                    + (" · Bayes-shifted ESMM gates" if self.esmm_order_gate else "")
                    + f" · {self.n_bn:,} formulations"
                ),
            },
            "supports_ranking_modes": True,
            "supports_live_inference": True,
            "has_multi_horizon": self.has_multi_horizon,
            "esmm_order_gate": self.esmm_order_gate,
            "span_replenishment_enabled": self.span_replenishment_enabled,
            "horizons": list(HORIZON_KEYS),
            "default_as_of_date": str(self._max_dev_date.date()),
            "total_companies": len(self._company_directory),
            "ranking_modes": [
                {"value": "blended", "label": "All Products (Repeat + New)"},
                {"value": "pure_unseen", "label": "New Products Only (Cross-Sell)"},
                {"value": "repeat_only", "label": "Repeat Products Only"},
                {"value": "main_only", "label": "Main Head Only"},
            ],
            "reference_id": self.reference["reference_id"],
            "active_variant": self.active_variant,
            "active_epoch": self.active_epoch,
            "checkpoint_kind": self.checkpoint_kind,
            "trainable_params": self.trainable_params,
            "per_request_params": self.per_request_params,
            "device": str(self.dev),
            "num_base_names": self.n_bn,
            "num_features": self.num_candidate_features,
            "num_customer_features": self.num_customer_features,
            "num_cust_mlp_features": len(self.cust_mlp_feature_indices),
            "test_baskets_total": self.n_cases,
            "test_date_range": [str(self.pred_dates[0].date()), str(self.pred_dates[-1].date())],
            "cohort_counts": self.cohort_counts,
            "filter_counts": {k: len(v) for k, v in self.filter_indices.items()},
            "val_metrics": self.active_val_metrics,
            "full_fit_affine": {"a": round(self.full_fit_ab[0], 4), "b": round(self.full_fit_ab[1], 4)},
        }

    def evaluate_case(self, case_idx: int, *, mode: str = "blended") -> Dict[str, Any]:
        mode_clean = str(mode or "blended").strip().lower()
        if mode_clean not in SUPPORTED_RANKING_MODES:
            mode_clean = "blended"

        with self.lock:
            idx = max(0, min(self.n_cases - 1, int(case_idx)))
            cid = self.customer_ids[idx]
            date = self.pred_dates[idx]
            is_first = bool(self.first_obs_np[idx])
            target_row = self.target_np[idx]
            new_row = self.new_target_np[idx]
            allowed_row = self.allowed_np[idx]
            unseen_row = self.unseen_np[idx]
            sku_allowed_row = self.sku_allowed_np[idx]
            sku_target_row = self.sku_target_np[idx]

            # 1. Assemble strictly causal cand_42/cand_43 + CUST_7/CUST_11 + SEQ_5 (< date) & wait indicators
            t_feat0 = time.perf_counter()
            q_day = int(self.pred_days_np[idx])
            cand_42 = assemble_cand_42(self.val_cand38_mm[idx], self.val_extra5_mm[idx])
            cust_11_t = self.val_meta["tabular_features"][idx : idx + 1].float()
            cust_7_np = prune_cust_7(cust_11_t).squeeze(0).numpy()
            cust_11_np = cust_11_t.squeeze(0).numpy()
            cust_t4, item_t2, cust_extra_3, item_last10, cust_wait, item_waits = self._compute_live_timing_for_query(
                cid, q_day, date, allowed_row=allowed_row
            )
            cand_in, cust_in = self._assemble_model_inputs_for_timing(
                cand_42, cust_7_np, cust_t4, item_t2, cust_extra_3, item_last10
            )
            cust_span_t, item_repl_t = self._compute_live_span_replenishment_for_query(
                cid, q_day, allowed_row=allowed_row
            )
            t_feat_ms = 1000.0 * (time.perf_counter() - t_feat0)

            # 2. Live single-stage E2E Wave2BE2ERanker forward pass over ALL 1,141 formulations
            t_inf0 = time.perf_counter()
            allowed_t = self.val_meta["allowed_bn"][idx : idx + 1].bool().to(self.dev)
            with torch.no_grad():
                res = self.ranker(
                    company_text_embedding=self.val_meta["text_embedding"][idx : idx + 1].float().to(self.dev),
                    city_id=self.val_meta["city_id"][idx : idx + 1].long().to(self.dev),
                    region_id=self.val_meta["region_id"][idx : idx + 1].long().to(self.dev),
                    industry_id=self.val_meta["industry_id"][idx : idx + 1].long().to(self.dev),
                    customer_features=torch.from_numpy(cust_in).unsqueeze(0).to(self.dev),
                    sequence=self.val_meta["sequence"][idx : idx + 1].float().to(self.dev),
                    attention_mask=self.val_meta["attention_mask"][idx : idx + 1].long().to(self.dev),
                    seq_product_ids=self.val_meta["seq_product_ids"][idx : idx + 1].long().to(self.dev),
                    seq_purchase_dates=self.val_meta["seq_purchase_dates"][idx : idx + 1].float().to(self.dev),
                    prediction_day=self.val_meta["prediction_days"][idx : idx + 1].float().to(self.dev),
                    candidate_features=torch.from_numpy(cand_in).unsqueeze(0).to(self.dev),
                    candidate_mask=allowed_t,
                    cust_span_feats=cust_span_t,
                    item_repl_params=item_repl_t,
                    precomputed_v_bn=self.v_bn,
                    return_aux=False,
                )
                s_main, s_unseen, mh_main, mh_unseen, esmm_ord_np = self._extract_model_logits(
                    res, allowed_t=allowed_t, unseen_row=unseen_row
                )
                if self.dev.type == "mps":
                    torch.mps.synchronize()
            t_inf_ms = 1000.0 * (time.perf_counter() - t_inf0)

            fold_id = int(self.oof_folds[idx])
            use_legacy_affine = not self.use_timing_43
            a_cal, b_cal = self.fold_ab.get(fold_id, self.full_fit_ab) if use_legacy_affine else (1.0, 0.0)

            elig_unseen = allowed_row & unseen_row
            elig_repeat = allowed_row & (~unseen_row)
            if mode_clean == "pure_unseen":
                active_mask = elig_unseen
                scores = np.where(elig_unseen, s_unseen, -np.inf)
            elif mode_clean == "repeat_only":
                active_mask = elig_repeat
                scores = np.where(elig_repeat, s_main, -np.inf)
            elif mode_clean == "main_only":
                active_mask = allowed_row
                scores = np.where(allowed_row, s_main, -np.inf)
            else:
                active_mask = allowed_row
                s_u_safe = np.where(elig_unseen, s_unseen, 0.0)
                s_m_safe = np.where(allowed_row, s_main, 0.0)
                scores = np.where(unseen_row, a_cal * s_u_safe + b_cal, s_m_safe)
                scores = np.where(allowed_row, scores, -np.inf)

            mh_probs_routed: Dict[str, Optional[np.ndarray]] = {
                "1d": np.where(active_mask, 1.0 / (1.0 + np.exp(-np.clip(scores, -20.0, 20.0))), 0.0)
            }
            for h_i, h_name in enumerate(ITEM_FUTURE_HORIZON_NAMES):
                if mh_main is None:
                    mh_probs_routed[h_name] = None
                else:
                    sm_h = mh_main[:, h_i]
                    su_h = mh_unseen[:, h_i] if mh_unseen is not None else sm_h
                    sc_h = np.where(unseen_row, su_h, sm_h) if mode_clean == "blended" else (su_h if mode_clean == "pure_unseen" else sm_h)
                    mh_probs_routed[h_name] = np.where(active_mask, 1.0 / (1.0 + np.exp(-np.clip(sc_h, -20.0, 20.0))), 0.0)

            # Stable descending rank over active candidates (matching rank_eligible_formulations)
            scores_t = torch.from_numpy(scores.astype(np.float64))
            order = scores_t.argsort(descending=True, stable=True).numpy()
            valid_count = int(active_mask.sum())
            rank_of_bn = {
                int(bn_i): pos + 1
                for pos, bn_i in enumerate(order[:valid_count].tolist())
            }
            top10 = order[: min(10, valid_count)]

            # 3. Resolve Top-10 base_names -> concrete eligible pack SKUs strictly < date
            t_res0 = time.perf_counter()
            resolved_sku_idx = self._fast_resolve_skus(top10, cid, date, sku_allowed_row)
            t_res_ms = 1000.0 * (time.perf_counter() - t_res0)

            # 4. Human-readable strictly-prior customer stats & purchase history (< date)
            hist_df = self.histories.get(cid)
            if hist_df is not None:
                prior_df = hist_df.loc[hist_df["purchase_date"] < date].sort_values("purchase_date", ascending=False)
            else:
                prior_df = self.dev_purchases.iloc[:0]

            prior_dates = sorted(prior_df["purchase_date"].unique())
            if len(prior_dates) >= 2:
                gaps = np.diff(np.array(prior_dates, dtype="datetime64[D]")).astype(float)
                median_gap_days = float(np.median(gaps))
            else:
                median_gap_days = None
            days_since_last = int((date - pd.Timestamp(prior_dates[-1])).days) if prior_dates else None

            all_pid_to_bn = self.universe["all_pid_to_bn"]
            prior_bns = {all_pid_to_bn.get(p, "") for p in prior_df["product_id"]} - {""}
            prior_history_rows = []
            if not prior_df.empty:
                p_view = prior_df.assign(bn=prior_df["product_id"].map(all_pid_to_bn).fillna(prior_df["product_id"]))
                agg_h = (
                    p_view.groupby(["purchase_date", "bn"], as_index=False)["quantity"]
                    .sum()
                    .sort_values(["purchase_date", "quantity"], ascending=[False, False])
                )
                by_bn = self.universe["bn_to_idx"]
                for _, r in agg_h.head(18).iterrows():
                    bn_s = str(r["bn"])
                    meta = self.bn_meta[by_bn[bn_s]] if bn_s in by_bn else {"brand": "", "category": ""}
                    prior_history_rows.append(
                        {
                            "date": str(pd.Timestamp(r["purchase_date"]).date()),
                            "days_ago": int((date - pd.Timestamp(r["purchase_date"])).days),
                            "base_name": bn_s,
                            "brand": meta["brand"],
                            "category": meta["category"],
                            "quantity": round(float(r["quantity"]), 2),
                        }
                    )

            comp = self.company_map.get(cid, {})
            desc_str = str(comp.get("description", "")) if pd.notna(comp.get("description", "")) else ""
            ind_str = str(comp.get("industry_branch", "")) if pd.notna(comp.get("industry_branch", "")) else ""
            equip_domains = sorted(parse_company_equipment_domains(desc_str, ind_str, frozen_v5=False))

            customer_panel = {
                "customer_id": cid,
                "company_name": str(comp.get("company_name", cid)) if pd.notna(comp.get("company_name", "")) else cid,
                "city": str(comp.get("city", "—")) if pd.notna(comp.get("city", "")) else "—",
                "region": str(comp.get("region_code", "—")) if pd.notna(comp.get("region_code", "")) else "—",
                "industry": ind_str or "—",
                "sales_branch": str(comp.get("sales_branch", "—")) if pd.notna(comp.get("sales_branch", "")) else "—",
                "description_snippet": (desc_str[:220] + "…") if len(desc_str) > 220 else (desc_str or "No company description recorded."),
                "equipment_domains": equip_domains,
                "is_first_observed": is_first,
                "prior_order_days": int(len(prior_dates)),
                "prior_line_items": int(len(prior_df)),
                "prior_distinct_formulations": int(len(prior_bns)),
                "prior_total_quantity": round(float(prior_df["quantity"].sum()), 1) if not prior_df.empty else 0.0,
                "median_order_gap_days": round(median_gap_days, 1) if median_gap_days is not None else None,
                "days_since_last_order": days_since_last,
                "financial": {
                    "prepaid_or_cash_pct": round(100.0 * float(cust_11_np[U11_IDX["cust_prepaid_or_cash_ratio"]]), 1),
                    "avg_deferral_days": round(90.0 * float(cust_11_np[U11_IDX["cust_avg_deferral_days_norm"]]), 1),
                    "actual_vs_contract_ratio": round(2.0 * float(cust_11_np[U11_IDX["cust_actual_vs_contract_pay_ratio"]]), 2),
                    "overdue_unpaid_pct": round(100.0 * float(cust_11_np[U11_IDX["cust_overdue_unpaid_ratio"]]), 1),
                    "mgr_changed_recently": bool(cust_11_np[U11_IDX["mgr_changed_recently"]] > 0.5),
                },
            }

            # 5. Build Top-10 predictions list with cand_42 signal drivers & Option A / Main head provenance
            predictions = []
            rel_flags = []
            new_hits_10 = 0
            for rank_0, bn_i in enumerate(top10.tolist()):
                meta = self.bn_meta[bn_i]
                f_row = cand_42[bn_i]
                logit_v = float(scores[bn_i])
                prob_v = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit_v)))))
                is_new_candidate = bool(unseen_row[bn_i])
                is_hit = bool(new_row[bn_i]) if mode_clean == "pure_unseen" else bool(target_row[bn_i])
                is_new_hit = bool(new_row[bn_i])
                rel_flags.append(1.0 if is_hit else 0.0)
                if is_new_hit:
                    new_hits_10 += 1

                r_pidx = int(resolved_sku_idx[rank_0])
                resolved_sku_label = "—"
                resolved_sku_hit = False
                if r_pidx >= 0:
                    r_pid = self.product_ids[r_pidx]
                    resolved_sku_hit = bool(sku_target_row[r_pidx])
                    if r_pid in self.cat_indexed.index:
                        r_row = self.cat_indexed.loc[r_pid]
                        pname = str(r_row.get("short_name", r_row.get("product_name", r_pid)))
                        if not pname or pname == "nan":
                            pname = r_pid
                        cont = str(r_row.get("container_type", "")) if pd.notna(r_row.get("container_type", "")) else ""
                        resolved_sku_label = f"{r_pid} ({cont})" if cont else f"{r_pid}: {pname[:36]}"
                    else:
                        resolved_sku_label = r_pid

                # Build interpretable drivers from exact cand_42 causal features
                drivers: List[str] = []
                if mode_clean == "blended":
                    drivers.append("Option A Head" if is_new_candidate else "Main Head")
                elif mode_clean == "pure_unseen":
                    drivers.append("Option A Head")
                else:
                    drivers.append("Main Head")

                if f_row[C42_IDX["has_bought_base_sku"]] > 0.5:
                    approx_orders = max(
                        1, int(round(math.expm1(float(f_row[C42_IDX["user_base_sku_order_count_norm"]]) * math.log1p(50.0))))
                    )
                    approx_days = int(
                        round(math.expm1(float(f_row[C42_IDX["days_since_last_base_sku_buy_norm"]]) * math.log1p(365.0)))
                    )
                    drivers.append(f"Repeat ({approx_orders}× · {approx_days}d ago)")
                    urg = float(f_row[C42_IDX["base_sku_urgency"]]) * 5.0
                    if urg >= 0.6:
                        drivers.append(f"Due {urg:.1f}×")
                else:
                    cf_rec = float(f_row[C42_IDX["full_cf_recency_weighted"]])
                    cf_cos = float(f_row[C42_IDX["full_cf_cosine"]])
                    if cf_rec > 0.08:
                        drivers.append(f"CF rec {cf_rec:.2f}")
                    elif cf_cos > 0.08:
                        drivers.append(f"CF cos {cf_cos:.2f}")

                if f_row[C42_IDX["base_name_recent3_lift"]] > 0.15:
                    drivers.append(f"Seq lift +{f_row[C42_IDX['base_name_recent3_lift']]:.2f}")
                if f_row[C42_IDX["mgr_base_name_share_30d"]] > 0.02:
                    drivers.append(f"Mgr 30d {100*f_row[C42_IDX['mgr_base_name_share_30d']]:.1f}%")
                elif f_row[C42_IDX["mgr_industry_base_name_share_90d"]] > 0.02:
                    drivers.append(f"Mgr×Ind {100*f_row[C42_IDX['mgr_industry_base_name_share_90d']]:.1f}%")
                elif f_row[C42_IDX["mgr_base_name_share_90d"]] > 0.02:
                    drivers.append(f"Mgr 90d {100*f_row[C42_IDX['mgr_base_name_share_90d']]:.1f}%")
                if f_row[C42_IDX["region_base_name_share_90d"]] > 0.025 and is_new_candidate:
                    drivers.append(f"Reg 90d {100*f_row[C42_IDX['region_base_name_share_90d']]:.1f}%")
                if f_row[C42_IDX["base_name_industry_affinity"]] > 0.03:
                    drivers.append(f"Industry {100*f_row[C42_IDX['base_name_industry_affinity']]:.1f}%")
                if f_row[C42_IDX["app_matches_company_equipment"]] > 0.5:
                    drivers.append("Equipment match")
                if f_row[C42_IDX["user_viscosity_order_share"]] > 0.0 and is_new_candidate:
                    drivers.append(f"Viscosity {100*f_row[C42_IDX['user_viscosity_order_share']]:.0f}%")

                p_disj = {
                    h: (round(float(mh_probs_routed[h][bn_i]), 4) if mh_probs_routed[h] is not None else None)
                    for h in HORIZON_KEYS
                }
                p_cum = _cumulative_from_disjoint(p_disj)
                wait_info = item_waits.get(
                    bn_i,
                    _wait_indicator(as_of_date=date, last_date=None, expected_cycle_days=None, is_new_entity=is_new_candidate),
                )
                predictions.append(
                    {
                        "rank": rank_0 + 1,
                        "bn_idx": bn_i,
                        "base_name": meta["base_name"],
                        "brand": meta["brand"],
                        "category": meta["category"],
                        "resolved_sku": resolved_sku_label,
                        "resolved_sku_hit": resolved_sku_hit,
                        "logit": round(logit_v, 3),
                        "main_logit": round(float(s_main[bn_i]), 3) if np.isfinite(s_main[bn_i]) else None,
                        "unseen_logit": round(float(s_unseen[bn_i]), 3) if np.isfinite(s_unseen[bn_i]) else None,
                        "probability": round(prob_v, 4),
                        "probs_disjoint": p_disj,
                        "probs_cumulative": p_cum,
                        "wait": wait_info,
                        "is_repeat_candidate": not is_new_candidate,
                        "is_hit": is_hit,
                        "is_new_hit": is_new_hit,
                        "drivers": drivers[:4],
                    }
                )

            # 6. Ground-truth basket items & exact case metrics
            gt_items = []
            for bn_i in np.flatnonzero(target_row).tolist():
                meta = self.bn_meta[bn_i]
                is_elig = bool(active_mask[bn_i])
                rk = rank_of_bn.get(bn_i) if is_elig else None
                gt_items.append(
                    {
                        "base_name": meta["base_name"],
                        "brand": meta["brand"],
                        "category": meta["category"],
                        "is_new": bool(new_row[bn_i]),
                        "is_eligible": is_elig,
                        "is_modeled": True,
                        "predicted_rank": rk,
                        "hit_top10": (rk is not None and rk <= 10),
                    }
                )
            gt_items.sort(key=lambda x: (x["predicted_rank"] is None, x["predicted_rank"] or 9999))

            n_pos_all = int(new_row.sum()) if mode_clean == "pure_unseen" else int(target_row.sum())
            n_new_all = int(new_row.sum())
            hits_10 = int(sum(rel_flags))
            disc = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))
            dcg = float(np.sum(np.array(rel_flags, dtype=np.float64) * disc[: len(rel_flags)]))
            idcg = float(np.sum(disc[: min(n_pos_all, 10)])) if n_pos_all > 0 else 1.0
            case_ndcg = dcg / idcg if (n_pos_all > 0 and idcg > 0) else 0.0
            case_r10 = (hits_10 / n_pos_all) if n_pos_all > 0 else 0.0

            if self.esmm_order_gate and esmm_ord_np is not None:
                readiness_disjoint = {
                    h: (round(_sigmoid_scalar(float(esmm_ord_np[h_i])), 4) if h_i < len(esmm_ord_np) else None)
                    for h_i, h in enumerate(HORIZON_KEYS)
                }
            else:
                readiness_disjoint = {
                    h: (round(_noisy_or_any_buy(mh_probs_routed[h], allowed_row), 4) if mh_probs_routed[h] is not None else None)
                    for h in HORIZON_KEYS
                }
            return {
                "case_idx": idx,
                "ranking_mode": mode_clean,
                "has_multi_horizon": self.has_multi_horizon,
                "affine_blend": {"fold": fold_id, "a": round(a_cal, 3), "b": round(b_cal, 3)},
                "prediction_date": str(date.date()),
                "eligible_formulations": int(active_mask.sum()),
                "total_formulations": int(self.n_bn),
                "timings_ms": {
                    "features_and_sequence": round(t_feat_ms, 2),
                    "fullpool_ups_canr": round(t_inf_ms, 2),
                    "pack_resolution": round(t_res_ms, 2),
                },
                "customer_readiness": {
                    "wait": cust_wait,
                    "probs_disjoint": readiness_disjoint,
                    "probs_cumulative": _cumulative_from_disjoint(readiness_disjoint),
                    "smooth_no_weekday_cliffs": True,
                },
                "case_metrics": {
                    "hits_at_10": hits_10,
                    "total_targets": n_pos_all,
                    "basket_total_targets": int(target_row.sum()),
                    "new_hits_at_10": int(new_hits_10),
                    "total_new_targets": n_new_all,
                    "recall_at_10": round(case_r10, 4),
                    "ndcg_at_10": round(case_ndcg, 4),
                    "unmodeled_targets": 0,
                },
                "customer": customer_panel,
                "prior_history": prior_history_rows,
                "predictions_top10": predictions,
                "ground_truth_basket": gt_items,
            }

    def backtest_buy_now_on_val_date(
        self,
        *,
        as_of_date: Optional[str] = None,
        active_within_days: Optional[int] = 90,
        sort_by: str = "1d",
        query: str = "",
        limit: int = 100,
        batch_size: int = 128,
    ) -> Dict[str, Any]:
        """Run the train-split model's separated `forward_order_gate_only()` on a strictly out-of-time
        Validation split date (`2026-02-01 .. 2026-06-30`) and score against ACTUAL ground-truth purchases!

        Strictly enforces `TRAIN_CUTOFF_V2 <= as_of_date < TEST_START_V2` (zero held-out Test access).
        """
        if not self.esmm_order_gate:
            raise ValueError("Val-split p_purchase backtest requires an ESMM order-gate checkpoint.")

        as_of_ts = pd.Timestamp(as_of_date).normalize() if as_of_date else pd.Timestamp("2026-05-14")
        if as_of_ts < TRAIN_CUTOFF_V2 or as_of_ts >= TEST_START_V2:
            raise ValueError(
                f"Validation backtest date must be within [{TRAIN_CUTOFF_V2.date()}, "
                f"{(TEST_START_V2 - pd.Timedelta(days=1)).date()}], got {as_of_ts.date()}."
            )
        query_day = int((as_of_ts - PURCHASE_DATE_ORIGIN).days)
        test_start_day = int((TEST_START_V2 - PURCHASE_DATE_ORIGIN).days)
        has_full_7d_gt = (query_day + 7) < test_start_day
        eff_days = int(active_within_days) if (active_within_days is not None and int(active_within_days) > 0) else 0
        sort_clean = str(sort_by or "1d").strip().lower()
        if sort_clean not in (*HORIZON_KEYS, "platt_1d"):
            sort_clean = "1d"
        lim = max(1, min(500, int(limit)))
        q_str = (query or "").strip().lower()

        with self.lock:
            cache_key = (str(as_of_ts.date()), eff_days)
            cached = self._val_buy_now_cache.get(cache_key)
            cache_hit = cached is not None

            if cached is None:
                t_all0 = time.perf_counter()
                g_pos = int(np.searchsorted(self._sorted_val_days, query_day, side="right")) - 1
                has_global_snap = g_pos >= 0
                global_idx = int(self._sorted_val_idx[g_pos]) if has_global_snap else -1
                if not has_global_snap:
                    raise ValueError(f"No validation snapshot available on or before {as_of_ts.date()}.")

                allowed_row = self.allowed_np[global_idx]
                g_cand_42 = assemble_cand_42(self.val_cand38_mm[global_idx], self.val_extra5_mm[global_idx]).copy()
                global_keep = (8, 18, 19, 20, 21, 22, 23)
                g_cand_zero = np.zeros_like(g_cand_42)
                for col_i in global_keep:
                    g_cand_zero[:, col_i] = g_cand_42[:, col_i]

                min_last_day = (query_day - eff_days) if eff_days > 0 else -10**9
                log50 = math.log1p(50.0)
                log365 = math.log1p(365.0)
                log1000 = math.log1p(1000.0)
                t_feat0 = time.perf_counter()
                items_meta: List[Dict[str, Any]] = []

                for cid, odays_all in self._cust_order_days.items():
                    stop_o = int(odays_all.searchsorted(query_day, side="left"))
                    if stop_o <= 0:
                        continue
                    last_ord_day = int(odays_all[stop_o - 1])
                    if last_ord_day < min_last_day:
                        continue
                    bn_map = self._cust_bn_daily.get(cid)
                    if not bn_map:
                        continue
                    seen_bns_list: List[int] = []
                    for bi, (d_arr, _q_arr, _v_arr) in bn_map.items():
                        if int(d_arr.searchsorted(query_day, side="left")) > 0:
                            seen_bns_list.append(int(bi))
                    if not seen_bns_list:
                        continue
                    seen_bns_list.sort()
                    seen_arr = np.asarray(seen_bns_list, dtype=np.int64)
                    seen_elig = allowed_row[seen_arr]
                    if not bool(seen_elig.any()):
                        continue

                    # Ground-truth outcomes strictly inside Val split (< TEST_START_V2)
                    gt_1d = bool(stop_o < len(odays_all) and int(odays_all[stop_o]) == query_day)
                    if has_full_7d_gt:
                        i_w0 = int(odays_all.searchsorted(query_day + 1, side="left"))
                        gt_1_7d: Optional[bool] = bool(
                            i_w0 < len(odays_all) and int(odays_all[i_w0]) <= (query_day + 7)
                        )
                    else:
                        gt_1_7d = None

                    # Date-matched causal features (exact same logic as V2FullLiveDemoEngine.live_infer)
                    c_days = self._cust_val_days.get(cid)
                    c_pos = int(np.searchsorted(c_days, query_day, side="right")) - 1 if c_days is not None else -1
                    in_val_at_date = c_pos >= 0
                    cust_base_idx = int(self._cust_val_idx[cid][c_pos]) if in_val_at_date else -1
                    static_val_idx = self._cust_latest_val_idx.get(cid, -1)

                    if in_val_at_date:
                        cand_42_sub = assemble_cand_42(
                            self.val_cand38_mm[cust_base_idx][seen_arr],
                            self.val_extra5_mm[cust_base_idx][seen_arr],
                        ).copy()
                        if global_idx != cust_base_idx:
                            for col_i in global_keep:
                                cand_42_sub[:, col_i] = g_cand_42[seen_arr, col_i]
                        cust_11_base = self.val_meta["tabular_features"][cust_base_idx].float().numpy().copy()
                    else:
                        cand_42_sub = g_cand_zero[seen_arr].copy()
                        cust_11_base = np.zeros(len(CUSTOMER_DYNAMIC_11_FEATURE_NAMES), dtype=np.float32)

                    cand_42_sub[:, 0:5] = 0.0
                    cand_42_sub[:, 3] = 1.0
                    k_n = len(seen_bns_list)
                    tot_qty = 0.0
                    bn_live: List[Tuple[int, float, int, float]] = []
                    for bi in seen_bns_list:
                        d_arr, q_arr, _v_arr = bn_map[bi]
                        i_idx = int(d_arr.searchsorted(query_day, side="left"))
                        qty_s = float(q_arr[:i_idx].sum())
                        tot_qty += qty_s
                        delta_d = max(0, query_day - int(d_arr[i_idx - 1]))
                        med_g = float(np.median(np.diff(d_arr[:i_idx]))) if i_idx >= 2 else float(self._prod_med_prior[bi])
                        bn_live.append((i_idx, qty_s, delta_d, med_g))
                    for loc_i, (cnt, qty_s, delta_d, med_g) in enumerate(bn_live):
                        cand_42_sub[loc_i, 0] = 1.0
                        cand_42_sub[loc_i, 1] = min(1.0, math.log1p(cnt) / log50)
                        cand_42_sub[loc_i, 2] = min(1.0, qty_s / max(tot_qty, 1e-6))
                        cand_42_sub[loc_i, 3] = min(1.0, math.log1p(float(delta_d)) / log365)
                        if cnt >= 2:
                            cand_42_sub[loc_i, 4] = min(1.0, (float(delta_d) / max(1.0, med_g)) / 5.0)

                    prior_o = odays_all[:stop_o]
                    cust_7 = cust_11_base[[0, 2, 3, 4, 5, 6, 8]].astype(np.float32, copy=True)
                    c_age_i = max(0, query_day - last_ord_day)
                    n30 = int((prior_o >= (query_day - 30)).sum())
                    n90 = int((prior_o >= (query_day - 90)).sum())
                    cust_7[0] = min(float(c_age_i) / 365.0, 1.0)
                    cust_7[1] = min(1.0, math.log1p(n30) / log1000)
                    cust_7[2] = min(1.0, math.log1p(n90) / log1000)

                    cust_t4_tuple, _, _ = _customer_timing(
                        prior_o.tolist(), query_day, (self._fb_cust_med, self._fb_cust_std)
                    )
                    cust_in = np.concatenate([cust_7, np.asarray(cust_t4_tuple, dtype=np.float32)], axis=-1).astype(np.float32)

                    cand_in_sub = np.empty((k_n, NUM_CAND_43_TIMING_FEATURES), dtype=np.float32)
                    cand_in_sub[:, :4] = cand_42_sub[:, :4]
                    cand_in_sub[:, 5:42] = cand_42_sub[:, 5:42]

                    cust_span = np.zeros((NUM_SPANS_5, NUM_CUST_SPAN_FEATURES), dtype=np.float32)
                    item_params_sub = np.zeros((k_n, ITEM_REPL_PARAM_DIM), dtype=np.float32)
                    if stop_o >= 2:
                        c_gaps = np.diff(prior_o.astype(np.float64))
                        c_med_ln, c_sig_ln = _ewma_log_mean_and_eb_sigma(c_gaps, self._cust_log_std_prior)
                        c_med_disp: Optional[float] = float(np.clip(np.median(c_gaps), 1.0, 365.0))
                    else:
                        c_med_ln, c_sig_ln = max(1.0, float(self._fb_cust_med)), float(self._cust_log_std_prior)
                        c_med_disp = float(self._fb_cust_med)
                    c_exp_n, c_due_z, _, c_lapse = compute_span_raw_expected_and_due_z_scalar(
                        float(c_age_i), c_med_ln, c_sig_ln, ratio=1.0
                    )
                    cust_span[:, 0] = c_exp_n.astype(np.float32)
                    cust_span[:, 1] = c_due_z.astype(np.float32)
                    cust_span[:, 3] = float(c_lapse)

                    sum_item_raw = np.zeros((NUM_SPANS_5,), dtype=np.float64)
                    bn_to_local: Dict[int, int] = {}
                    for loc_i, bi in enumerate(seen_bns_list):
                        bn_to_local[bi] = loc_i + 1
                        d_arr, _q_arr, v_arr = bn_map[bi]
                        i_idx = int(d_arr.searchsorted(query_day, side="left"))
                        p_days = d_arr[:i_idx].tolist()
                        p_vols = v_arr[:i_idx]
                        it_pair, *_ = _item_timing(
                            [p_days, float(p_vols.sum()), float(p_vols[-1])],
                            query_day,
                            (self._prod_med_prior[bi], self._prod_std_prior[bi]),
                        )
                        cand_in_sub[loc_i, 4] = float(it_pair[0])
                        cand_in_sub[loc_i, 42] = float(it_pair[1])

                        i_age = float(max(0, query_day - int(d_arr[i_idx - 1])))
                        i_ratio = 1.0
                        if i_idx == 1:
                            i_med = max(1.0, float(self._prod_med_prior[bi]))
                            i_sig = float(self._item_log_std_prior)
                        else:
                            i_gaps = np.diff(d_arr[:i_idx].astype(np.float64))
                            i_med, i_sig = _ewma_log_mean_and_eb_sigma(i_gaps, self._item_log_std_prior)
                            last_v = float(v_arr[i_idx - 1])
                            prior_avg = _ewma_prior_avg_vol(v_arr[: i_idx - 1].tolist())
                            if prior_avg > 1e-6 and last_v > 1e-6:
                                i_ratio = min(4.0, max(0.25, last_v / prior_avg))
                        item_params_sub[loc_i, 0] = i_age
                        item_params_sub[loc_i, 1] = i_med
                        item_params_sub[loc_i, 2] = i_sig
                        item_params_sub[loc_i, 3] = i_ratio
                        if bool(seen_elig[loc_i]):
                            _, _, i_raw_e, _ = compute_span_raw_expected_and_due_z_scalar(
                                i_age, i_med, i_sig, ratio=i_ratio
                            )
                            sum_item_raw += i_raw_e
                    cust_span[:, 2] = np.minimum(1.0, np.log1p(sum_item_raw) / _SPAN_LOG1P_50).astype(np.float32)

                    seq_d = self._build_live_sequence(cid, query_day, seq_len=int(self.ranker.max_seq_len))
                    spids = seq_d["seq_product_ids"][0].numpy()
                    slocal = np.zeros_like(spids)
                    for pos_i, pid1 in enumerate(spids.tolist()):
                        if pid1 > 0:
                            slocal[pos_i] = bn_to_local.get(pid1 - 1, 0)

                    comp = self.company_map.get(cid, {})
                    if static_val_idx >= 0:
                        text_vec = self.val_meta["text_embedding"][static_val_idx].float().numpy()
                        city_i = int(self.val_meta["city_id"][static_val_idx].item())
                        reg_i = int(self.val_meta["region_id"][static_val_idx].item())
                        ind_i = int(self.val_meta["industry_id"][static_val_idx].item())
                    else:
                        text_vec = None
                        city_i = int(self.vocabs["city_vocab"].get(str(comp.get("city", "")), 0))
                        reg_i = int(self.vocabs["region_vocab"].get(str(comp.get("region_code", "")), 0))
                        ind_i = int(self.vocabs["industry_vocab"].get(str(comp.get("industry_branch", "")), 0))

                    last_ord_ts = PURCHASE_DATE_ORIGIN + pd.Timedelta(days=last_ord_day)
                    wait_info = _wait_indicator(
                        as_of_date=as_of_ts,
                        last_date=last_ord_ts,
                        expected_cycle_days=c_med_disp,
                        is_new_entity=False,
                    )
                    nm = str(comp.get("company_name", cid)) if pd.notna(comp.get("company_name", "")) else cid
                    ct = str(comp.get("city", "—")) if pd.notna(comp.get("city", "")) else "—"
                    rg = str(comp.get("region_code", "—")) if pd.notna(comp.get("region_code", "")) else "—"
                    ind_s = str(comp.get("industry_branch", "—")) if pd.notna(comp.get("industry_branch", "")) else "—"

                    items_meta.append(
                        {
                            "cid": cid,
                            "k": k_n,
                            "seen_arr": seen_arr,
                            "seen_elig": seen_elig,
                            "cand_in_sub": cand_in_sub,
                            "item_params_sub": item_params_sub,
                            "cust_in": cust_in,
                            "cust_span": cust_span,
                            "seq": seq_d["sequence"][0].numpy(),
                            "att": seq_d["attention_mask"][0].numpy(),
                            "spids": spids,
                            "slocal": slocal,
                            "sdates": seq_d["seq_purchase_dates"][0].numpy(),
                            "city_id": city_i,
                            "region_id": reg_i,
                            "industry_id": ind_i,
                            "text_vec": text_vec,
                            "row_base": {
                                "customer_id": cid,
                                "company_name": nm,
                                "city": ct,
                                "region": rg,
                                "industry": ind_s,
                                "prior_order_days": int(stop_o),
                                "seen_formulations": int(seen_elig.sum()),
                                "last_order_date": str(last_ord_ts.date()),
                                "days_since_last": int(c_age_i),
                                "wait": wait_info,
                                "actual_bought_1d": gt_1d,
                                "actual_bought_1_7d": gt_1_7d,
                                "val_case_idx": int(self._val_case_by_cid_day.get((cid, query_day), -1)),
                                "_blob": f"{cid} {nm} {ct} {rg} {ind_s}".lower(),
                            },
                        }
                    )
                t_feat_ms = 1000.0 * (time.perf_counter() - t_feat0)

                items_meta.sort(key=lambda r: r["k"])
                t_mod0 = time.perf_counter()
                seq_len = int(self.ranker.max_seq_len)
                bsz_cap = max(16, int(batch_size))
                shift_1d = float(self.bayes_logit_shift_1d)
                has_platt = "a_order" in self.platt_returning_calendar and "b_order" in self.platt_returning_calendar
                p_a = float(self.platt_returning_calendar.get("a_order", 1.0))
                p_b = float(self.platt_returning_calendar.get("b_order", 0.0))

                scored_rows: List[Dict[str, Any]] = []
                raw_logits_1d_all: List[float] = []
                raw_logits_7d_all: List[float] = []
                gt_1d_all: List[int] = []
                gt_7d_all: List[int] = []

                for start in range(0, len(items_meta), bsz_cap):
                    chunk = items_meta[start : start + bsz_cap]
                    b_n = len(chunk)
                    k_max = max(r["k"] for r in chunk)
                    txt_b = np.zeros((b_n, 1024), dtype=np.float32)
                    city_b = np.empty(b_n, dtype=np.int64)
                    reg_b = np.empty(b_n, dtype=np.int64)
                    ind_b = np.empty(b_n, dtype=np.int64)
                    cust_b = np.empty((b_n, NUM_CUST_11_TIMING_FEATURES), dtype=np.float32)
                    cspan_b = np.empty((b_n, NUM_SPANS_5, NUM_CUST_SPAN_FEATURES), dtype=np.float32)
                    seq_b = np.empty((b_n, seq_len, 9), dtype=np.float32)
                    att_b = np.empty((b_n, seq_len), dtype=np.int64)
                    spids_b = np.empty((b_n, seq_len), dtype=np.int64)
                    sloc_b = np.empty((b_n, seq_len), dtype=np.int64)
                    sdates_b = np.empty((b_n, seq_len), dtype=np.float32)
                    sidx_b = np.zeros((b_n, k_max), dtype=np.int64)
                    smask_b = np.zeros((b_n, k_max), dtype=bool)
                    scand_b = np.zeros((b_n, k_max, NUM_CAND_43_TIMING_FEATURES), dtype=np.float32)
                    srepl_b = np.zeros((b_n, k_max, ITEM_REPL_PARAM_DIM), dtype=np.float32)

                    for i, rec in enumerate(chunk):
                        tv = rec["text_vec"]
                        if tv is not None:
                            txt_b[i] = tv
                        city_b[i] = rec["city_id"]
                        reg_b[i] = rec["region_id"]
                        ind_b[i] = rec["industry_id"]
                        cust_b[i] = rec["cust_in"]
                        cspan_b[i] = rec["cust_span"]
                        seq_b[i] = rec["seq"]
                        att_b[i] = rec["att"]
                        spids_b[i] = rec["spids"]
                        sloc_b[i] = rec["slocal"]
                        sdates_b[i] = rec["sdates"]
                        kn = rec["k"]
                        sidx_b[i, :kn] = rec["seen_arr"]
                        smask_b[i, :kn] = rec["seen_elig"]
                        scand_b[i, :kn] = rec["cand_in_sub"]
                        srepl_b[i, :kn] = rec["item_params_sub"]

                    out_gate = self.ranker.forward_order_gate_only(
                        company_text_embedding=torch.from_numpy(txt_b).to(self.dev),
                        city_id=torch.from_numpy(city_b).to(self.dev),
                        region_id=torch.from_numpy(reg_b).to(self.dev),
                        industry_id=torch.from_numpy(ind_b).to(self.dev),
                        customer_features=torch.from_numpy(cust_b).to(self.dev),
                        sequence=torch.from_numpy(seq_b).to(self.dev),
                        attention_mask=torch.from_numpy(att_b).to(self.dev),
                        seq_product_ids=torch.from_numpy(spids_b).to(self.dev),
                        seq_seen_local_ids=torch.from_numpy(sloc_b).to(self.dev),
                        seq_purchase_dates=torch.from_numpy(sdates_b).to(self.dev),
                        prediction_day=torch.full((b_n,), float(query_day), dtype=torch.float32, device=self.dev),
                        seen_bn_indices=torch.from_numpy(sidx_b).to(self.dev),
                        seen_candidate_features=torch.from_numpy(scand_b).to(self.dev),
                        seen_candidate_mask=torch.from_numpy(smask_b).to(self.dev),
                        cust_span_feats=torch.from_numpy(cspan_b).to(self.dev),
                        seen_item_repl_params=torch.from_numpy(srepl_b).to(self.dev),
                        precomputed_v_bn=self.v_bn,
                    )
                    ord_raw = out_gate["esmm_order_logits"].cpu().numpy()
                    for i, rec in enumerate(chunk):
                        raw_1d = float(ord_raw[i, 0])
                        eff_logits = ord_raw[i].copy()
                        eff_logits[0] = raw_1d + shift_1d
                        p_disj = {
                            h: round(_sigmoid_scalar(float(eff_logits[h_i])), 4)
                            for h_i, h in enumerate(HORIZON_KEYS)
                        }
                        p_cum = _cumulative_from_disjoint(p_disj)
                        platt_1d = round(_sigmoid_scalar(p_a * raw_1d + p_b), 4) if has_platt else None
                        row = dict(rec["row_base"])
                        row["probs_disjoint"] = p_disj
                        row["probs_cumulative"] = p_cum
                        row["platt_1d_prob"] = platt_1d
                        row["_raw_1d"] = raw_1d
                        row["_raw_7d"] = float(ord_raw[i, 1])
                        scored_rows.append(row)
                        raw_logits_1d_all.append(raw_1d)
                        raw_logits_7d_all.append(float(ord_raw[i, 1]))
                        gt_1d_all.append(1 if row["actual_bought_1d"] else 0)
                        if has_full_7d_gt:
                            gt_7d_all.append(1 if row["actual_bought_1_7d"] else 0)

                if self.dev.type == "mps":
                    torch.mps.synchronize()
                t_mod_ms = 1000.0 * (time.perf_counter() - t_mod0)
                t_tot_ms = 1000.0 * (time.perf_counter() - t_all0)

                auc_1d = _binary_roc_auc(np.asarray(raw_logits_1d_all), np.asarray(gt_1d_all))
                auc_7d = (
                    _binary_roc_auc(np.asarray(raw_logits_7d_all), np.asarray(gt_7d_all))
                    if has_full_7d_gt
                    else None
                )
                by_1d = sorted(scored_rows, key=lambda r: r["_raw_1d"], reverse=True)
                by_7d = sorted(scored_rows, key=lambda r: r["_raw_7d"], reverse=True)
                n_sc = len(scored_rows)
                n_pos_1d = int(sum(gt_1d_all))
                n_pos_7d = int(sum(gt_7d_all)) if has_full_7d_gt else None

                cached = {
                    "rows": scored_rows,
                    "timings_ms": {
                        "features_seen_only": round(t_feat_ms, 1),
                        "order_gate_model": round(t_mod_ms, 1),
                        "total": round(t_tot_ms, 1),
                    },
                    "backtest_metrics": {
                        "scored_buyers": n_sc,
                        "actual_1d_buyers": n_pos_1d,
                        "actual_1d_rate": round(n_pos_1d / max(1, n_sc), 5),
                        "roc_auc_1d": round(auc_1d, 4) if auc_1d is not None else None,
                        "hits_1d_top20": sum(1 for r in by_1d[:20] if r["actual_bought_1d"]),
                        "hits_1d_top50": sum(1 for r in by_1d[:50] if r["actual_bought_1d"]),
                        "hits_1d_top100": sum(1 for r in by_1d[:100] if r["actual_bought_1d"]),
                        "has_full_7d_gt": has_full_7d_gt,
                        "actual_1_7d_buyers": n_pos_7d,
                        "actual_1_7d_rate": round(n_pos_7d / max(1, n_sc), 5) if n_pos_7d is not None else None,
                        "roc_auc_1_7d": round(auc_7d, 4) if auc_7d is not None else None,
                        "hits_1_7d_top20": (
                            sum(1 for r in by_7d[:20] if r["actual_bought_1_7d"]) if has_full_7d_gt else None
                        ),
                        "hits_1_7d_top50": (
                            sum(1 for r in by_7d[:50] if r["actual_bought_1_7d"]) if has_full_7d_gt else None
                        ),
                        "hits_1_7d_top100": (
                            sum(1 for r in by_7d[:100] if r["actual_bought_1_7d"]) if has_full_7d_gt else None
                        ),
                    },
                }
                self._val_buy_now_cache[cache_key] = cached
                while len(self._val_buy_now_cache) > 8:
                    self._val_buy_now_cache.popitem(last=False)
            else:
                self._val_buy_now_cache.move_to_end(cache_key)

            t_sort0 = time.perf_counter()
            all_rows = cached["rows"]
            filtered = [r for r in all_rows if q_str in r["_blob"]] if q_str else list(all_rows)
            if sort_clean == "platt_1d":
                filtered.sort(
                    key=lambda r: (
                        r["platt_1d_prob"] if r["platt_1d_prob"] is not None else r["probs_disjoint"]["1d"],
                        r["_raw_1d"],
                    ),
                    reverse=True,
                )
            elif sort_clean == "1d":
                filtered.sort(key=lambda r: r["_raw_1d"], reverse=True)
            else:
                filtered.sort(
                    key=lambda r: (r["probs_disjoint"].get(sort_clean, 0.0), r["_raw_1d"]),
                    reverse=True,
                )
            top_rows = []
            for rk, r in enumerate(filtered[:lim], start=1):
                clean_r = {k: v for k, v in r.items() if not k.startswith("_")}
                clean_r["rank"] = rk
                top_rows.append(clean_r)
            sort_ms = round(1000.0 * (time.perf_counter() - t_sort0), 2)

            return {
                "model_info": {
                    "variant": self.active_variant,
                    "epoch": self.active_epoch,
                    "train_cutoff": str(TRAIN_CUTOFF_V2.date()),
                    "val_date_range": [str(self.pred_dates[0].date()), str(self.pred_dates[-1].date())],
                    "heldout_test_start": str(TEST_START_V2.date()),
                },
                "as_of_date": str(as_of_ts.date()),
                "active_within_days": eff_days,
                "sort_by": sort_clean,
                "query": query,
                "total_matched": len(filtered),
                "backtest_metrics": cached["backtest_metrics"],
                "cache_hit": cache_hit,
                "timings_ms": {
                    **cached["timings_ms"],
                    "filter_and_sort": sort_ms,
                },
                "buyers": top_rows,
            }
