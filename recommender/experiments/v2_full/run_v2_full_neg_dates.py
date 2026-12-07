"""Colab-ready training & evaluation runner for `v2_full` with all-negative dates & confident-FP penalties.

Trains `Wave2BE2ERanker` on mixed positive purchase baskets AND completely negative (zero-purchase)
dates strictly after each customer's first order and far from real purchases, with signed due-delta
replenishment timing features (`cust_due_delta_norm` + `item_due_delta_norm`, negative when
`days_from_last_order < median_days_between_orders`), punishing confident wrong predictions via:
  1. Joint multi-label BCE + Listwise Softmax CE (`bce_weight * sum_BCE + listwise_weight * Listwise CE`
     on shared logits with `pos_weight=1.0` by default): a deliberate ranking/calibration tradeoff
     (`sum_BCE` alone is strictly proper for marginal probabilities, while `Listwise CE` preserves
     Top-10 ranking at the cost of strict raw-logit propriety, so raw calibration is evaluated
     empirically alongside OOF Platt calibration).
  2. Asymmetric focal confident-FP penalty (`p^gamma * softplus(z)` on `y == 0`, un-diluted by `C`).
  3. Exact date-level Noisy-OR NLL on `P(buy any) = 1 - prod_c(1 - p_c)` (equals `sum_c softplus(z_c)`
     on zero-purchase dates, preventing 1/C dilution of single-item false alarms).
  4. All-negative date supervision on BOTH Main Head and Option A Unseen Head.

Evaluates every epoch on combined positive + all-negative validation dates (strictly `< TEST_START_V2`,
zero held-out Test access), reporting:
  - Positive-date ranking metrics (`Recall@5/10/25/50`, `NDCG@10`, `New@10`), uncorrupted by empty rows.
  - Confident wrong-prediction metrics (`bce_all`, `bce_neg_dates`, `brier_all`, `brier_neg_dates`,
    `noisy_or_date_nll_neg_dates`, `confident_fp_count@{0.5,0.7,0.8,0.9}`,
    `neg_date_false_alarm_rate@{0.5,0.7,0.8,0.9}`, `neg_date_max_prob_{mean,p95}`, `ece_15`,
    `overconfidence_error_15`, `item_pr_auc`, `date_buy_roc_auc_{max_prob,any_buy}`).
  - Both raw-logit probabilities AND customer-grouped OOF NLL-calibrated probability blends.

Also supports:
  - `--prepare-only`: prepare all selected feature and target caches without launching training.
  - `--eval-checkpoint PATH`: evaluate any saved `Wave2BE2ERanker` checkpoint on combined positive
    + negative validation dates (auto-detecting 42D/7D legacy vs 43D/8D due-delta models!).
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Callable, Deque, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from recommender.artifacts import atomic_json, file_digest, json_digest
from recommender.experiments.roadmap_v2.dated_baskets import validate_dated_split
from recommender.experiments.roadmap_v2.stage5_base_entity import evaluate_base_name_predictions
from recommender.shared_data import atomic_torch_save

from .cache_persistence import read_manifest
from .confident_metrics import (
    DEFAULT_CONFIDENCE_THRESHOLDS,
    apply_esmm_bayes_shift_logits,
    evaluate_combined_pos_neg_predictions,
    evaluate_confident_predictions,
    evaluate_esmm_order_gate,
    fit_oof_esmm_gate_calibration,
    fit_oof_probability_blend,
)
from .config import (
    ARTIFACT_ROOT,
    EVIDENCE_ROOT,
    PREPARED_ROOT,
    SEED,
    STAGE2_BATCH_SIZE,
    STAGE2_EPOCHS,
    STAGE2_ETA_MIN,
    STAGE2_GRAD_CLIP_NORM,
    STAGE2_WEIGHT_DECAY,
    TEST_START_V2,
    TRAIN_CUTOFF_V2,
    V2_FULL_REFERENCE_PATH,
)
from .extra_features import (
    NUM_CAND_42_FEATURES,
    NUM_CUST_7_FEATURES,
    SEQ_5_ACTIVE_INDICES,
    assemble_cand_42,
    build_or_load_extra_cand_5,
    prune_cust_7,
)
from .gpu_accel import (
    GPUResidentValSplit,
    configure_cuda_backend,
    get_cuda_gpu_profile,
    resolve_5span_eval_cap,
    try_build_gpu_resident_train_store,
    try_build_gpu_resident_val_stores,
)
from .multi_horizon import (
    MultiHorizonItemAccumulator,
    NUM_CUST_CYCLE_HORIZONS,
    NUM_ITEM_FUTURE_HORIZONS,
    build_or_load_multi_horizon_cache,
    compute_multi_horizon_item_losses,
    customer_cycle_loss,
    evaluate_multi_horizon_item_validation,
    iter_paired_pos_neg_indices,
    load_multi_horizon_cache,
    materialize_mixed_multi_horizon_batch,
    move_multi_horizon_batch_to_device,
)
from .muon import MUON_HEAD_PREFIXES, MUON_TOWER_PREFIXES, HybridMuonAdamW
from .negative_dates import (
    NUM_CAND_43_FEATURES,
    NUM_CUST_8_FEATURES,
    append_item_due_delta_feature,
    build_cust_8_with_due_delta,
    build_mixed_wave2_batch,
    build_or_load_negative_date_cache,
    move_mixed_batch_to_device,
    compute_cust_due_delta_norm,
    iter_mixed_pos_neg_indices,
    load_negative_date_cache,
    load_returning_calendar_cache,
    slice_split_meta,
)
from .replenishment_timing import (
    CUST_11_REPLENISHMENT_MLP_INDICES,
    CUST_14_REPLENISHMENT_MLP_INDICES,
    NUM_CAND_43_TIMING_FEATURES,
    NUM_CAND_44_FEATURES,
    NUM_CUST_11_TIMING_FEATURES,
    NUM_CUST_14_TIMING_FEATURES,
    assemble_cand_43_timing,
    assemble_cand_44_repeat_rich,
    build_cust_11_timing_features,
    build_cust_14_timing_features,
    build_or_load_positive_timing_cache,
    build_or_load_repeat_rich_cache,
    fallback_cust_extra_3_from_inputs,
    fallback_cust_timing_4_from_sequence,
    fallback_item_last10_from_sequence,
    fallback_item_timing_2_from_cand42,
    load_positive_timing_cache,
    load_repeat_rich_cache,
    run_train_only_replenishment_correlation_audit,
)
from .prepare_v2_full import load_prepared_metadata, prepare_v2_full_dataset
from .span_replenishment import (
    NUM_CUST_SPAN_FEATURES,
    build_or_load_span_replenishment_cache,
    load_span_replenishment_cache,
    materialize_mixed_span_batch,
    materialize_single_split_span_slice,
)
from .run_v2_full_experiments import _to_dev_prod_inputs
from .run_v2_full_wave2 import (
    _pad_batch_for_static_tpu,
    compute_wave2_weighted_separated_losses,
)
from .train_v2_full_baseline import rank_eligible_formulations, sync_outputs_to_dir
from .wave2_utils import (
    WeightedRankerLoss,
    compute_recency_sample_weights,
    esmm_order_bce_loss,
    is_tpu_device,
    resolve_wave2_device,
    supports_native_bf16,
    tpu_mark_step,
    tpu_optimizer_step,
    wave2_autocast_context,
)
from .wave2b_models import (
    NUM_HIST_SPAN_STATUS_FEATURES,
    NUM_MAIN_SPAN_REL_FEATURES,
    NUM_MAIN_STATIC_REL_FEATURES,
    NUM_PRODUCT_PAIRWISE_EDGES,
    Wave2BE2ERanker,
    build_product_pairwise_edges,
    evaluate_pure_unseen_predictions,
    fit_oof_affine_unseen_blend,
    strip_wave2b_training_aux,
    _customer_fold_assignment,
)


DEFAULT_NEG_DATES_MODEL_CFG: Dict[str, Any] = {
    "d_model": 128,
    "num_heads": 8,
    "memory_layers": 2,
    "memory_ffn_dim": 384,
    "mlp_widths": (384, 192, 96),
    "attr_emb_dim": 16,
    "dropout": 0.12,
    "seq_len": 32,
    "pure_v_query": True,
    "include_due_delta_features": True,
    "use_replenishment_timing_43": True,
    "num_candidate_features": NUM_CAND_43_TIMING_FEATURES,
    "num_customer_features": NUM_CUST_11_TIMING_FEATURES,
    "num_pairwise_bias_features": NUM_CAND_43_TIMING_FEATURES,
    "cust_mlp_feature_indices": CUST_11_REPLENISHMENT_MLP_INDICES,
    "option_a_unseen_head": True,
    "unseen_dropout_cold_prob": 0.0,
    "separated_main_targets": True,
    "unseen_head_weight": 1.0,
}


SUPPORTED_OPTIMIZERS = ("adamw", "sgdm", "muon")


def build_optimizer(
    params: Any,
    *,
    optimizer_name: str = "adamw",
    lr: Optional[float] = None,
    momentum: float = 0.9,
    weight_decay: Optional[float] = None,
    nesterov: bool = False,
    model: Optional[torch.nn.Module] = None,
    muon_lr: Optional[float] = None,
    muon_weight_decay: Optional[float] = None,
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
    muon_heads_adamw: bool = False,
    muon_towers_adamw: bool = False,
) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
    """Construct AdamW, SGDM, or Hybrid Muon+AdamW with clean per-optimizer defaults."""
    name = str(optimizer_name).strip().lower()
    if name not in SUPPORTED_OPTIMIZERS:
        raise ValueError(f"Unsupported optimizer {optimizer_name!r}. Expected one of {SUPPORTED_OPTIMIZERS}.")
    if name == "muon":
        if model is None:
            raise ValueError("optimizer_name='muon' requires `model` for 2D-hidden vs. AdamW parameter partitioning.")
        eff_lr = 1e-3 if lr is None else float(lr)
        eff_muon_lr = eff_lr if muon_lr is None else float(muon_lr)
        eff_wd = float(STAGE2_WEIGHT_DECAY) if weight_decay is None else float(weight_decay)
        eff_muon_wd = eff_wd if muon_weight_decay is None else float(muon_weight_decay)
        excl_prefixes = (MUON_HEAD_PREFIXES if bool(muon_heads_adamw) else ()) + (
            MUON_TOWER_PREFIXES if bool(muon_towers_adamw) else ()
        )
        param_list = [p for p in model.parameters() if p.requires_grad]
        all_cuda = bool(param_list) and all(
            isinstance(p, torch.Tensor) and p.device.type == "cuda" for p in param_list
        )
        opt: torch.optim.Optimizer = HybridMuonAdamW(
            model,
            lr=eff_lr,
            muon_lr=eff_muon_lr,
            weight_decay=eff_wd,
            muon_weight_decay=eff_muon_wd,
            momentum=float(muon_momentum),
            nesterov=True,
            ns_steps=int(muon_ns_steps),
            fused_adamw=all_cuda,
            exclude_prefixes=excl_prefixes,
        )
        ps = getattr(opt, "partition_summary", {})
        cfg = {
            "optimizer": "muon",
            "lr": eff_lr,
            "muon_lr": eff_muon_lr,
            "weight_decay": eff_wd,
            "muon_weight_decay": eff_muon_wd,
            "muon_momentum": float(muon_momentum),
            "muon_ns_steps": int(muon_ns_steps),
            "muon_heads_adamw": bool(muon_heads_adamw),
            "muon_towers_adamw": bool(muon_towers_adamw),
            "fused_adamw": all_cuda,
            "muon_params": int(ps.get("muon_params", 0)),
            "adamw_params": int(ps.get("adamw_params", 0)),
            "muon_param_fraction": float(ps.get("muon_param_fraction", 0.0)),
        }
        return opt, cfg
    if name == "adamw":
        eff_lr = 1e-3 if lr is None else float(lr)
        eff_wd = float(STAGE2_WEIGHT_DECAY) if weight_decay is None else float(weight_decay)
        param_list = list(params)
        all_cuda = bool(param_list) and all(
            isinstance(p, torch.Tensor) and p.device.type == "cuda" for p in param_list
        )
        use_fused = False
        if all_cuda:
            try:
                opt = torch.optim.AdamW(param_list, lr=eff_lr, weight_decay=eff_wd, fused=True)
                use_fused = True
            except (TypeError, RuntimeError):
                opt = torch.optim.AdamW(param_list, lr=eff_lr, weight_decay=eff_wd)
        else:
            opt = torch.optim.AdamW(param_list, lr=eff_lr, weight_decay=eff_wd)
        cfg = {"optimizer": "adamw", "lr": eff_lr, "weight_decay": eff_wd, "fused": use_fused}
        return opt, cfg

    eff_lr = 1e-2 if lr is None else float(lr)
    eff_wd = 1e-4 if weight_decay is None else float(weight_decay)
    eff_mom = float(momentum)
    if not (0.0 <= eff_mom < 1.0):
        raise ValueError(f"SGDM momentum must be in [0, 1), got {eff_mom}")
    opt = torch.optim.SGD(
        params,
        lr=eff_lr,
        momentum=eff_mom,
        weight_decay=eff_wd,
        nesterov=bool(nesterov),
    )
    cfg = {
        "optimizer": "sgdm",
        "lr": eff_lr,
        "momentum": eff_mom,
        "weight_decay": eff_wd,
        "nesterov": bool(nesterov),
    }
    return opt, cfg


def _cohort_ranking_metrics(
    ranked_bn: np.ndarray,
    target_bn: torch.Tensor,
    new_target_bn: torch.Tensor,
    customer_ids: Sequence[str],
    first_observed: torch.Tensor,
) -> Dict[str, Dict[str, Any]]:
    """Compute returning vs. first-observed cohort ranking metrics strictly on real positive dates."""
    fo_np = first_observed.bool().cpu().numpy()
    out: Dict[str, Dict[str, Any]] = {}
    for cohort_name, mask in (("returning", ~fo_np), ("first_observed", fo_np)):
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            out[cohort_name] = {"queries": 0}
            continue
        idx_t = torch.from_numpy(idxs)
        cids_sub = [customer_ids[int(i)] for i in idxs.tolist()]
        out[cohort_name] = evaluate_base_name_predictions(
            ranked_bn[idxs],
            target_bn[idx_t],
            new_target_bn[idx_t],
            cids_sub,
        )
    return out


def _delta_vs_v2_full_reference(
    bn_metrics: Mapping[str, Any],
    cohorts: Mapping[str, Mapping[str, Any]],
    pure_unseen: Mapping[str, Mapping[str, Any]],
    *,
    reference_path: Path = V2_FULL_REFERENCE_PATH,
) -> Optional[Dict[str, Any]]:
    """Compute exact positive-only regression/gain deltas vs. `experiments/v2_full/v2_full_reference.json`."""
    if not reference_path.is_file():
        return None
    ref = json.loads(reference_path.read_text(encoding="utf-8"))
    ret = cohorts.get("returning", {})
    fo = cohorts.get("first_observed", {})
    pu_ov = pure_unseen.get("overall", {})
    current_flat = {
        "bn_recall@5": float(bn_metrics["bn_recall@5"]),
        "bn_recall@10": float(bn_metrics["bn_recall@10"]),
        "bn_recall@25": float(bn_metrics["bn_recall@25"]),
        "bn_recall@50": float(bn_metrics["bn_recall@50"]),
        "bn_ndcg@10": float(bn_metrics["bn_ndcg@10"]),
        "true_new_bn_hits@10": int(bn_metrics["true_new_bn_hits@10"]),
        "true_new_bn_recall@10": float(bn_metrics["true_new_bn_recall@10"]),
        "true_new_bn_hits@25": int(bn_metrics["true_new_bn_hits@25"]),
        "returning_bn_recall@10": float(ret.get("bn_recall@10", 0.0)),
        "returning_bn_ndcg@10": float(ret.get("bn_ndcg@10", 0.0)),
        "returning_true_new_bn_hits@10": int(ret.get("true_new_bn_hits@10", 0)),
        "first_observed_bn_recall@10": float(fo.get("bn_recall@10", 0.0)),
        "first_observed_bn_ndcg@10": float(fo.get("bn_ndcg@10", 0.0)),
        "first_observed_true_new_bn_hits@10": int(fo.get("true_new_bn_hits@10", 0)),
        "pure_unseen_hits@10": int(pu_ov.get("pure_unseen_hits@10", 0)),
        "pure_unseen_hits@25": int(pu_ov.get("pure_unseen_hits@25", 0)),
        "pure_unseen_ndcg@10_new_baskets": float(pu_ov.get("pure_unseen_ndcg@10_new_baskets", 0.0)),
    }
    deltas: Dict[str, Any] = {"reference_id": ref.get("reference_id")}
    for ref_key, label in (
        ("validation_metrics_primary_cal_discovery", "vs_primary_cal_discovery"),
        ("validation_metrics_companion_cal_ndcg", "vs_companion_cal_ndcg"),
    ):
        ref_block = ref.get(ref_key)
        if not isinstance(ref_block, Mapping):
            continue
        deltas[label] = {
            k: (
                int(current_flat[k] - ref_block[k])
                if isinstance(current_flat[k], int)
                else float(current_flat[k] - float(ref_block[k]))
            )
            for k in current_flat
            if k in ref_block
        }
    return deltas


def evaluate_positive_only_benchmark(
    pos_main_logits: torch.Tensor,
    pos_unseen_logits: Optional[torch.Tensor],
    *,
    va_pos_meta: Mapping[str, Any],
    compute_item_auc: bool = True,
    reference_path: Path = V2_FULL_REFERENCE_PATH,
) -> Dict[str, Any]:
    """Apples-to-apples evaluation strictly on real positive validation baskets (ZERO generated negatives).

    Directly measures how much positive-basket ranking & discovery changed compared to the previous
    positive-only `v2_full_reference.json` model.
    """
    allowed = va_pos_meta["allowed_bn"].bool()
    unseen = va_pos_meta["unseen_bn"].bool()
    target = va_pos_meta["target_bn"].bool()
    new_target = va_pos_meta["new_target_bn"].bool()
    first_obs = va_pos_meta["first_observed"].bool()
    cids = list(va_pos_meta["customer_ids"])
    all_pos_flag = torch.zeros(len(cids), dtype=torch.bool)

    ranked_main = rank_eligible_formulations(pos_main_logits, allowed)
    main_bn = evaluate_base_name_predictions(ranked_main, target, new_target, cids)
    main_cohorts = _cohort_ranking_metrics(ranked_main, target, new_target, cids, first_obs)
    pure_main = evaluate_pure_unseen_predictions(
        pos_main_logits,
        allowed_bn=allowed,
        unseen_bn=unseen,
        new_target_bn=new_target,
        first_observed=first_obs,
    )
    main_prob = evaluate_confident_predictions(
        pos_main_logits,
        target,
        allowed,
        is_negative_date=all_pos_flag,
        thresholds=DEFAULT_CONFIDENCE_THRESHOLDS,
        compute_item_auc=compute_item_auc,
    )

    out: Dict[str, Any] = {
        "queries": len(cids),
        "generated_negative_dates_included": 0,
        "main_only": {
            "bn_metrics": main_bn,
            "cohorts": main_cohorts,
            "pure_unseen": pure_main,
            "probabilistic_metrics": main_prob,
        },
    }

    if pos_unseen_logits is not None:
        pure_unseen = evaluate_pure_unseen_predictions(
            pos_unseen_logits,
            allowed_bn=allowed,
            unseen_bn=unseen,
            new_target_bn=new_target,
            first_observed=first_obs,
        )
        oof_scores, oof_meta = fit_oof_affine_unseen_blend(
            pos_main_logits,
            pos_unseen_logits,
            allowed_bn=allowed,
            unseen_bn=unseen,
            target_bn=target,
            new_target_bn=new_target,
            customer_ids=cids,
            n_folds=2,
        )
        ranked_oof = rank_eligible_formulations(oof_scores, allowed)
        oof_bn = evaluate_base_name_predictions(ranked_oof, target, new_target, cids)
        oof_cohorts = _cohort_ranking_metrics(ranked_oof, target, new_target, cids, first_obs)
        oof_prob = evaluate_confident_predictions(
            oof_scores,
            target,
            allowed,
            is_negative_date=all_pos_flag,
            thresholds=DEFAULT_CONFIDENCE_THRESHOLDS,
            compute_item_auc=compute_item_auc,
        )
        out["oof_ranking_affine"] = {
            "bn_metrics": oof_bn,
            "cohorts": oof_cohorts,
            "pure_unseen": pure_unseen,
            "affine_oof_calibration": oof_meta,
            "probabilistic_metrics": oof_prob,
            "delta_vs_v2_full_reference": _delta_vs_v2_full_reference(
                oof_bn, oof_cohorts, pure_unseen, reference_path=reference_path
            ),
        }
    else:
        out["main_only"]["delta_vs_v2_full_reference"] = _delta_vs_v2_full_reference(
            main_bn, main_cohorts, pure_main, reference_path=reference_path
        )

    return out


def _make_wave2_model(
    shared_meta: Mapping[str, Any],
    model_cfg: Mapping[str, Any],
    *,
    training_aux: bool,
    seed: int,
    dev: torch.device,
    product_pairwise_edges: Optional[torch.Tensor] = None,
) -> Wave2BE2ERanker:
    vocabs = shared_meta["vocabs"]
    enrichment = shared_meta["enrichment"]
    n_demand = int(shared_meta["prod_inputs"]["demand_features"].shape[1])
    n_bn_total = int(shared_meta["prod_inputs"]["demand_features"].shape[0])
    use_due = bool(model_cfg.get("include_due_delta_features", True))
    n_cand = int(
        model_cfg.get("num_candidate_features", NUM_CAND_43_FEATURES if use_due else NUM_CAND_42_FEATURES)
    )
    n_cust = int(
        model_cfg.get("num_customer_features", NUM_CUST_8_FEATURES if use_due else NUM_CUST_7_FEATURES)
    )
    n_bias = int(model_cfg.get("num_pairwise_bias_features", n_cand))
    cust_mlp_idx = (
        tuple(int(i) for i in model_cfg.get("cust_mlp_feature_indices", ()))
        if (use_due and n_cust in (NUM_CUST_11_TIMING_FEATURES, NUM_CUST_14_TIMING_FEATURES))
        else ()
    )
    use_hist_bias = bool(model_cfg.get("self_attn_hist_bias", False))
    use_prm = bool(model_cfg.get("top32_prm_reranker", False))
    use_prm_dec = bool(model_cfg.get("prm_decoupled", False)) and use_prm
    use_prm_tg = bool(model_cfg.get("prm_tower_grad", False)) and use_prm_dec
    eff_edges = product_pairwise_edges
    if eff_edges is None and (use_hist_bias or use_prm_dec):
        # Allocate matching-shape buffer so `load_state_dict(..., strict=True)` always binds sealed edges cleanly.
        eff_edges = torch.zeros((n_bn_total, n_bn_total, NUM_PRODUCT_PAIRWISE_EDGES), dtype=torch.float16)
    return Wave2BE2ERanker(
        product_attr_vocab_sizes={k: len(v) for k, v in enrichment["product_vocabs"].items()},
        num_cities=len(vocabs["city_vocab"]) + 1,
        num_regions=len(vocabs["region_vocab"]) + 1,
        num_industries=len(vocabs["industry_vocab"]) + 1,
        num_demand_features=n_demand,
        num_candidate_features=n_cand,
        num_customer_features=n_cust,
        num_pairwise_bias_features=n_bias,
        active_seq_stat_indices=SEQ_5_ACTIVE_INDICES,
        pure_v_query=bool(model_cfg.get("pure_v_query", True)),
        option_a_unseen_head=bool(model_cfg.get("option_a_unseen_head", True)),
        unseen_dropout_cold_prob=float(model_cfg.get("unseen_dropout_cold_prob", 0.0)),
        unseen_attn_aux_enabled=False,
        d_model=int(model_cfg["d_model"]),
        num_heads=int(model_cfg["num_heads"]),
        memory_ffn_dim=int(model_cfg["memory_ffn_dim"]),
        memory_layers=int(model_cfg["memory_layers"]),
        max_seq_len=int(model_cfg["seq_len"]),
        mlp_widths=tuple(int(w) for w in model_cfg["mlp_widths"]),
        attr_emb_dim=int(model_cfg.get("attr_emb_dim", 16)),
        dropout=float(model_cfg.get("dropout", 0.12)),
        aux_60d_enabled=training_aux and bool(model_cfg.get("aux_60d_enabled", True)),
        num_item_future_horizons=int(model_cfg.get("num_item_future_horizons", 0)),
        num_cust_cycle_horizons=(int(model_cfg.get("num_cust_cycle_horizons", 0)) if training_aux else 0),
        cust_mlp_feature_indices=cust_mlp_idx,
        esmm_order_gate=bool(model_cfg.get("esmm_order_gate", False)),
        span_replenishment_enabled=bool(model_cfg.get("span_replenishment_enabled", False)),
        top32_prm_reranker=use_prm,
        self_attn_hist_bias=use_hist_bias,
        prm_decoupled=use_prm_dec,
        prm_tower_grad=use_prm_tg,
        product_pairwise_edges=eff_edges,
        seed=seed,
    ).to(dev)


@torch.no_grad()
def _score_split_with_due_delta(
    model: Wave2BE2ERanker,
    *,
    split_meta: Mapping[str, Any],
    cand38_mm: np.ndarray,
    extra5_mm: np.ndarray,
    prod_inputs_dev: Mapping[str, Any],
    dev: torch.device,
    batch_size: int = 128,
    eval_batch_size: Optional[int] = None,
    item_timing2_mm: Optional[np.ndarray] = None,
    cust_timing4: Optional[torch.Tensor] = None,
    item_last10_mm: Optional[np.ndarray] = None,
    cust_extra3: Optional[torch.Tensor] = None,
    include_due_delta_features: bool = True,
    use_replenishment_timing_43: bool = True,
    use_repeat_rich_44: bool = False,
    product_prior_median_gap_days: Optional[np.ndarray] = None,
    product_prior_std_gap_days: Optional[np.ndarray] = None,
    fallback_cust_median_gap_days: float = 30.0,
    fallback_cust_std_gap_days: float = 15.0,
    amp: bool = False,
    split_mh: Optional[Mapping[str, Any]] = None,
    mh_accumulator: Optional[MultiHorizonItemAccumulator] = None,
    split_span: Optional[Mapping[str, Any]] = None,
    esmm_out: Optional[Dict[str, Optional[torch.Tensor]]] = None,
    gpu_val_split: Optional[GPUResidentValSplit] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, np.ndarray]:
    """Score one split using `cand_44 + CUST_14`, `cand_43 + CUST_11`, legacy `cand_43 + CUST_8`, or `cand_42 + CUST_7`."""
    model.eval()
    on_tpu = is_tpu_device(dev)
    on_cuda = dev.type == "cuda"
    use_bf16 = bool(amp and supports_native_bf16(dev))
    is_5span = bool(getattr(model, "span_replenishment_enabled", False))
    span_eval_cap = resolve_5span_eval_cap(dev)
    if eval_batch_size is not None:
        eval_bs = max(1, int(eval_batch_size))
    elif (on_cuda or on_tpu) and int(batch_size) >= STAGE2_BATCH_SIZE:
        eval_bs = max(int(batch_size), span_eval_cap if is_5span else 512)
    else:
        eval_bs = max(1, int(batch_size))
    # 5-span parallel PerSpanFiLM expands MLP activations 5x over 1-span models; cap eval_bs by VRAM tier
    # (128 on L4 24GB / TPU 16GB, 512 on A100 40GB, 1024 on G4 96GB / A100 80GB).
    if is_5span:
        eval_bs = min(eval_bs, span_eval_cap)

    with torch.inference_mode():
        with wave2_autocast_context(dev, use_bf16):
            v_bn = model.precompute_product_vectors(prod_inputs_dev)
        if on_tpu:
            tpu_mark_step(dev)

        n_rows = len(split_meta["customer_ids"])
        n_bn = int(split_meta["allowed_bn"].shape[1])
        med_gap_all = split_meta.get("cust_median_gap_days")
        eff_cu4_all = cust_timing4 if cust_timing4 is not None else split_meta.get("cust_timing_4")
        eff_ce3_all = cust_extra3 if cust_extra3 is not None else split_meta.get("cust_extra_3")
        main_chunks: List[torch.Tensor] = []
        unseen_chunks: List[torch.Tensor] = []
        collect_esmm = bool(esmm_out is not None and getattr(model, "esmm_order_gate", False))
        esmm_ord_chunks: List[torch.Tensor] = []
        esmm_ug_chunks: List[torch.Tensor] = []
        esmm_cm_chunks: List[torch.Tensor] = []
        esmm_cu_chunks: List[torch.Tensor] = []
        has_unseen = False
        cpu_dev = torch.device("cpu")

        if gpu_val_split is not None and gpu_val_split.dev == dev and gpu_val_split.n_rows == n_rows:
            item_dd_all = gpu_val_split.item_dd_all
            include_span = bool(is_5span and gpu_val_split.cust_span_gpu is not None)
            for s0 in range(0, n_rows, eval_bs):
                s1 = min(n_rows, s0 + eval_bs)
                real_b = s1 - s0
                inp = gpu_val_split.slice_batch(s0, s1, include_span=include_span)
                with wave2_autocast_context(dev, use_bf16):
                    res = model(**inp, precomputed_v_bn=v_bn, return_aux=False)
                if mh_accumulator is not None and split_mh is not None and res.get("item_horizon_logits") is not None:
                    rows_real = torch.arange(s0, s1, dtype=torch.long)
                    mh_b = materialize_mixed_multi_horizon_batch(
                        global_indices=rows_real.numpy(),
                        n_pos=n_rows,
                        pos_mh=split_mh,
                        neg_mh=split_mh,
                        n_bn=n_bn,
                        dev=cpu_dev,
                        pin_memory=False,
                    )
                    mh_main_r = res["item_horizon_logits"][:real_b].float().cpu()
                    mh_uns_r = (
                        res["unseen_item_horizon_logits"][:real_b].float().cpu()
                        if res.get("unseen_item_horizon_logits") is not None
                        else None
                    )
                    mh_accumulator.update(
                        mh_main=mh_main_r,
                        mh_unseen=mh_uns_r,
                        allowed_bn=split_meta["allowed_bn"][rows_real],
                        unseen_bn=split_meta["unseen_bn"][rows_real],
                        mh_item_targets=mh_b["mh_item_targets"],
                        mh_item_valid=mh_b["mh_item_valid"],
                    )
                # Keep chunks on GPU and transfer ONCE at split end (zero per-batch D2H sync stalls).
                main_chunks.append(res["output"].logits[:real_b].float())
                if res["unseen_logits"] is not None:
                    has_unseen = True
                    unseen_chunks.append(res["unseen_logits"][:real_b].float())
                if collect_esmm:
                    if res.get("esmm_order_logits") is not None:
                        esmm_ord_chunks.append(res["esmm_order_logits"][:real_b, 0].float())
                    if res.get("esmm_any_unseen_logits") is not None:
                        esmm_ug_chunks.append(res["esmm_any_unseen_logits"][:real_b, 0].float())
                    if res.get("esmm_cond_main_logits") is not None:
                        esmm_cm_chunks.append(res["esmm_cond_main_logits"][:real_b].float())
                    if res.get("esmm_cond_unseen_logits") is not None:
                        esmm_cu_chunks.append(res["esmm_cond_unseen_logits"][:real_b].float())
            main_all = torch.cat(main_chunks, dim=0).cpu()
            unseen_all = torch.cat(unseen_chunks, dim=0).cpu() if has_unseen else None
            if collect_esmm and esmm_out is not None:
                esmm_out["esmm_order_logits_1d"] = torch.cat(esmm_ord_chunks, dim=0).cpu() if esmm_ord_chunks else None
                esmm_out["esmm_any_unseen_logits_1d"] = torch.cat(esmm_ug_chunks, dim=0).cpu() if esmm_ug_chunks else None
                esmm_out["esmm_cond_main_logits"] = torch.cat(esmm_cm_chunks, dim=0).cpu() if esmm_cm_chunks else None
                esmm_out["esmm_cond_unseen_logits"] = torch.cat(esmm_cu_chunks, dim=0).cpu() if esmm_cu_chunks else None
            return main_all, unseen_all, v_bn.float().cpu(), item_dd_all

        item_dd_all = np.empty((n_rows, n_bn), dtype=np.float16)
        fast_eval_dtype = np.float16 if (on_cuda or on_tpu) else np.float32
        use_fast_inplace_chunk = bool(
            include_due_delta_features
            and (use_replenishment_timing_43 or use_repeat_rich_44)
            and item_timing2_mm is not None
            and (not use_repeat_rich_44 or item_last10_mm is not None)
        )
        for s0 in range(0, n_rows, 2048):
            s1 = min(n_rows, s0 + 2048)
            n_chunk = s1 - s0
            if use_fast_inplace_chunk:
                assert item_timing2_mm is not None
                cand_dim = NUM_CAND_44_FEATURES if use_repeat_rich_44 else NUM_CAND_43_TIMING_FEATURES
                buf_cand = np.empty((n_chunk, n_bn, cand_dim), dtype=fast_eval_dtype)
                c38_s = cand38_mm[s0:s1]
                e5_s = extra5_mm[s0:s1]
                it2_s = item_timing2_mm[s0:s1]
                buf_cand[..., :22] = c38_s[..., :22]
                buf_cand[..., 22:37] = c38_s[..., 23:]
                buf_cand[..., 37:42] = e5_s
                buf_cand[..., 4] = it2_s[..., 0]
                buf_cand[..., 42] = it2_s[..., 1]
                item_dd_all[s0:s1] = it2_s[..., 0].astype(np.float16, copy=False)
                if use_repeat_rich_44:
                    assert item_last10_mm is not None
                    l10_s = item_last10_mm[s0:s1]
                    if l10_s.ndim == 3 and l10_s.shape[-1] == 1:
                        l10_s = l10_s[..., 0]
                    buf_cand[..., 43] = np.clip(l10_s, 0.0, 1.0)
                del c38_s, e5_s, it2_s
            else:
                buf_cand42 = assemble_cand_42(cand38_mm[s0:s1], extra5_mm[s0:s1])
                mg_np = med_gap_all[s0:s1].cpu().numpy() if med_gap_all is not None else None
                if item_timing2_mm is not None:
                    buf_it2 = np.asarray(item_timing2_mm[s0:s1], dtype=np.float32)
                else:
                    buf_it2 = fallback_item_timing_2_from_cand42(
                        buf_cand42,
                        product_prior_median_gap_days=product_prior_median_gap_days,
                        product_prior_std_gap_days=product_prior_std_gap_days,
                        fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                        fallback_cust_std_gap_days=fallback_cust_std_gap_days,
                    )
                item_dd_all[s0:s1] = buf_it2[..., 0].astype(np.float16)
                if include_due_delta_features and (use_replenishment_timing_43 or use_repeat_rich_44):
                    buf_c43 = assemble_cand_43_timing(buf_cand42, buf_it2)
                    if use_repeat_rich_44:
                        if item_last10_mm is not None:
                            buf_l10 = np.asarray(item_last10_mm[s0:s1], dtype=np.float32)
                        else:
                            chunk_rows = torch.arange(s0, s1, dtype=torch.long)
                            buf_l10 = fallback_item_last10_from_sequence(
                                split_meta["seq_product_ids"][chunk_rows],
                                split_meta["seq_purchase_dates"][chunk_rows],
                                split_meta["attention_mask"][chunk_rows],
                                n_bn=n_bn,
                            )
                        buf_cand = assemble_cand_44_repeat_rich(buf_c43, buf_l10)
                    else:
                        buf_cand = buf_c43
                elif include_due_delta_features:
                    buf_cand = append_item_due_delta_feature(
                        buf_cand42,
                        mg_np,
                        product_prior_median_gap_days=product_prior_median_gap_days,
                        fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                    )
                else:
                    buf_cand = buf_cand42
                del buf_cand42, buf_it2

            chunk_main_dev: List[torch.Tensor] = []
            chunk_unseen_dev: List[torch.Tensor] = []
            chunk_ord_dev: List[torch.Tensor] = []
            chunk_ug_dev: List[torch.Tensor] = []
            chunk_cm_dev: List[torch.Tensor] = []
            chunk_cu_dev: List[torch.Tensor] = []
            for off in range(0, n_chunk, eval_bs):
                rows = torch.arange(s0 + off, min(s1, s0 + off + eval_bs), dtype=torch.long)
                cand_slice = buf_cand[off : off + len(rows)]
                real_b = int(len(rows))
                if on_tpu and real_b < eval_bs:
                    rows, cand_slice, real_b = _pad_batch_for_static_tpu(rows, cand_slice, eval_bs)
                if include_due_delta_features and (use_replenishment_timing_43 or use_repeat_rich_44):
                    if eff_cu4_all is not None:
                        cu4_slice = eff_cu4_all[rows]
                    else:
                        cu4_slice = fallback_cust_timing_4_from_sequence(
                            split_meta["prediction_days"][rows],
                            split_meta["seq_purchase_dates"][rows],
                            split_meta["attention_mask"][rows],
                            med_gap_all[rows] if med_gap_all is not None else None,
                            fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                            fallback_cust_std_gap_days=fallback_cust_std_gap_days,
                        )
                    if use_repeat_rich_44:
                        if eff_ce3_all is not None:
                            ce3_slice = eff_ce3_all[rows]
                        else:
                            peak_slice = cand_slice[..., 42]
                            ce3_slice = fallback_cust_extra_3_from_inputs(
                                split_meta["prediction_days"][rows],
                                split_meta["seq_purchase_dates"][rows],
                                split_meta["attention_mask"][rows],
                                peak_slice,
                                allowed_bn=split_meta["allowed_bn"][rows],
                                cust_median_gap_days=med_gap_all[rows] if med_gap_all is not None else None,
                                fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                                fallback_cust_std_gap_days=fallback_cust_std_gap_days,
                            )
                        cust_f = build_cust_14_timing_features(split_meta["tabular_features"][rows], cu4_slice, ce3_slice)
                    else:
                        cust_f = build_cust_11_timing_features(split_meta["tabular_features"][rows], cu4_slice)
                elif include_due_delta_features:
                    cust_f = build_cust_8_with_due_delta(
                        split_meta["tabular_features"][rows],
                        split_meta["prediction_days"][rows],
                        split_meta["seq_purchase_dates"][rows],
                        split_meta["attention_mask"][rows],
                        med_gap_all[rows] if med_gap_all is not None else None,
                        fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                    )
                else:
                    raw_cu = split_meta["tabular_features"][rows]
                    cust_f = prune_cust_7(raw_cu) if raw_cu.shape[-1] == 11 else raw_cu
                nb = on_cuda
                cand_t = torch.from_numpy(np.ascontiguousarray(cand_slice, dtype=fast_eval_dtype))
                cand_dev = cand_t.to(dev, non_blocking=nb)
                if cand_dev.dtype != torch.float32:
                    cand_dev = cand_dev.float()
                inp = {
                    "company_text_embedding": split_meta["text_embedding"][rows].to(dev, dtype=torch.float32, non_blocking=nb),
                    "city_id": split_meta["city_id"][rows].to(dev, non_blocking=nb),
                    "region_id": split_meta["region_id"][rows].to(dev, non_blocking=nb),
                    "industry_id": split_meta["industry_id"][rows].to(dev, non_blocking=nb),
                    "customer_features": cust_f.to(dev, dtype=torch.float32, non_blocking=nb),
                    "sequence": split_meta["sequence"][rows].to(dev, non_blocking=nb),
                    "attention_mask": split_meta["attention_mask"][rows].to(dev, non_blocking=nb),
                    "seq_product_ids": split_meta["seq_product_ids"][rows].to(dev, non_blocking=nb),
                    "seq_purchase_dates": split_meta["seq_purchase_dates"][rows].to(dev, non_blocking=nb),
                    "prediction_day": split_meta["prediction_days"][rows].to(dev, non_blocking=nb),
                    "candidate_features": cand_dev,
                    "candidate_mask": split_meta["allowed_bn"][rows].to(dev, non_blocking=nb),
                }
                if split_span is not None and is_5span:
                    span_b = materialize_single_split_span_slice(
                        split_span, int(rows[0]), int(rows[0]) + real_b, n_bn, dev
                    )
                    if len(rows) > real_b:
                        pad_n = len(rows) - real_b
                        span_b["cust_span_feats"] = torch.cat(
                            [span_b["cust_span_feats"], span_b["cust_span_feats"][-1:].expand(pad_n, -1, -1)], dim=0
                        )
                        span_b["item_repl_params"] = torch.cat(
                            [span_b["item_repl_params"], span_b["item_repl_params"][-1:].expand(pad_n, -1, -1)], dim=0
                        )
                    inp["cust_span_feats"] = span_b["cust_span_feats"]
                    inp["item_repl_params"] = span_b["item_repl_params"]
                with wave2_autocast_context(dev, use_bf16):
                    res = model(**inp, precomputed_v_bn=v_bn, return_aux=False)
                if on_tpu:
                    # Flush each single fixed-shape eval step so XLA compiles ONE graph and never fuses 16 steps.
                    tpu_mark_step(dev)
                if mh_accumulator is not None and split_mh is not None and res.get("item_horizon_logits") is not None:
                    rows_real = rows[:real_b]
                    mh_b = materialize_mixed_multi_horizon_batch(
                        global_indices=rows_real.numpy(),
                        n_pos=n_rows,
                        pos_mh=split_mh,
                        neg_mh=split_mh,
                        n_bn=n_bn,
                        dev=cpu_dev,
                        pin_memory=False,
                    )
                    mh_main_r = res["item_horizon_logits"][:real_b].float().cpu()
                    mh_uns_r = (
                        res["unseen_item_horizon_logits"][:real_b].float().cpu()
                        if res.get("unseen_item_horizon_logits") is not None
                        else None
                    )
                    mh_accumulator.update(
                        mh_main=mh_main_r,
                        mh_unseen=mh_uns_r,
                        allowed_bn=split_meta["allowed_bn"][rows_real],
                        unseen_bn=split_meta["unseen_bn"][rows_real],
                        mh_item_targets=mh_b["mh_item_targets"],
                        mh_item_valid=mh_b["mh_item_valid"],
                    )
                if on_cuda:
                    chunk_main_dev.append(res["output"].logits[:real_b].float())
                    if res["unseen_logits"] is not None:
                        has_unseen = True
                        chunk_unseen_dev.append(res["unseen_logits"][:real_b].float())
                    if collect_esmm:
                        if res.get("esmm_order_logits") is not None:
                            chunk_ord_dev.append(res["esmm_order_logits"][:real_b, 0].float())
                        if res.get("esmm_any_unseen_logits") is not None:
                            chunk_ug_dev.append(res["esmm_any_unseen_logits"][:real_b, 0].float())
                        if res.get("esmm_cond_main_logits") is not None:
                            chunk_cm_dev.append(res["esmm_cond_main_logits"][:real_b].float())
                        if res.get("esmm_cond_unseen_logits") is not None:
                            chunk_cu_dev.append(res["esmm_cond_unseen_logits"][:real_b].float())
                else:
                    main_chunks.append(res["output"].logits[:real_b].float().cpu())
                    if res["unseen_logits"] is not None:
                        has_unseen = True
                        unseen_chunks.append(res["unseen_logits"][:real_b].float().cpu())
                    if collect_esmm:
                        if res.get("esmm_order_logits") is not None:
                            esmm_ord_chunks.append(res["esmm_order_logits"][:real_b, 0].float().cpu())
                        if res.get("esmm_any_unseen_logits") is not None:
                            esmm_ug_chunks.append(res["esmm_any_unseen_logits"][:real_b, 0].float().cpu())
                        if res.get("esmm_cond_main_logits") is not None:
                            esmm_cm_chunks.append(res["esmm_cond_main_logits"][:real_b].float().cpu())
                        if res.get("esmm_cond_unseen_logits") is not None:
                            esmm_cu_chunks.append(res["esmm_cond_unseen_logits"][:real_b].float().cpu())
            if on_cuda:
                if chunk_main_dev:
                    main_chunks.append(torch.cat(chunk_main_dev, dim=0).cpu())
                if chunk_unseen_dev:
                    unseen_chunks.append(torch.cat(chunk_unseen_dev, dim=0).cpu())
                if chunk_ord_dev:
                    esmm_ord_chunks.append(torch.cat(chunk_ord_dev, dim=0).cpu())
                if chunk_ug_dev:
                    esmm_ug_chunks.append(torch.cat(chunk_ug_dev, dim=0).cpu())
                if chunk_cm_dev:
                    esmm_cm_chunks.append(torch.cat(chunk_cm_dev, dim=0).cpu())
                if chunk_cu_dev:
                    esmm_cu_chunks.append(torch.cat(chunk_cu_dev, dim=0).cpu())
            del buf_cand
        main_all = torch.cat(main_chunks, dim=0)
        unseen_all = torch.cat(unseen_chunks, dim=0) if has_unseen else None
        if collect_esmm and esmm_out is not None:
            esmm_out["esmm_order_logits_1d"] = torch.cat(esmm_ord_chunks, dim=0) if esmm_ord_chunks else None
            esmm_out["esmm_any_unseen_logits_1d"] = torch.cat(esmm_ug_chunks, dim=0) if esmm_ug_chunks else None
            esmm_out["esmm_cond_main_logits"] = torch.cat(esmm_cm_chunks, dim=0) if esmm_cm_chunks else None
            esmm_out["esmm_cond_unseen_logits"] = torch.cat(esmm_cu_chunks, dim=0) if esmm_cu_chunks else None
        return main_all, unseen_all, v_bn.float().cpu(), item_dd_all


@torch.no_grad()
def score_combined_pos_neg_validation(
    model: Wave2BE2ERanker,
    *,
    va_pos_meta: Mapping[str, Any],
    va_neg_meta: Mapping[str, Any],
    va_pos_cand38_mm: np.ndarray,
    va_pos_extra5_mm: np.ndarray,
    va_neg_cand38_mm: np.ndarray,
    va_neg_extra5_mm: np.ndarray,
    prod_inputs_dev: Mapping[str, Any],
    dev: torch.device,
    batch_size: int = 128,
    eval_batch_size: Optional[int] = None,
    va_pos_item_timing2_mm: Optional[np.ndarray] = None,
    va_neg_item_timing2_mm: Optional[np.ndarray] = None,
    va_pos_cust_timing4: Optional[torch.Tensor] = None,
    va_neg_cust_timing4: Optional[torch.Tensor] = None,
    va_pos_item_last10_mm: Optional[np.ndarray] = None,
    va_neg_item_last10_mm: Optional[np.ndarray] = None,
    va_pos_cust_extra3: Optional[torch.Tensor] = None,
    va_neg_cust_extra3: Optional[torch.Tensor] = None,
    include_due_delta_features: Optional[bool] = None,
    use_replenishment_timing_43: Optional[bool] = None,
    use_repeat_rich_44: Optional[bool] = None,
    product_prior_median_gap_days: Optional[np.ndarray] = None,
    product_prior_std_gap_days: Optional[np.ndarray] = None,
    fallback_cust_median_gap_days: float = 30.0,
    fallback_cust_std_gap_days: float = 15.0,
    amp: bool = False,
    va_pos_mh: Optional[Mapping[str, Any]] = None,
    va_neg_mh: Optional[Mapping[str, Any]] = None,
    va_pos_span: Optional[Mapping[str, Any]] = None,
    va_neg_span: Optional[Mapping[str, Any]] = None,
    va_pos_gpu_store: Optional[GPUResidentValSplit] = None,
    va_neg_gpu_store: Optional[GPUResidentValSplit] = None,
) -> Dict[str, Any]:
    """Score both positive validation baskets and all-negative validation dates and return aligned tensors."""
    use_rr44 = (
        (
            model.num_candidate_features == NUM_CAND_44_FEATURES
            and model.num_customer_features == NUM_CUST_14_TIMING_FEATURES
        )
        if use_repeat_rich_44 is None
        else bool(use_repeat_rich_44)
    )
    use_t43 = (
        (
            model.num_candidate_features in (NUM_CAND_43_TIMING_FEATURES, NUM_CAND_44_FEATURES)
            and model.num_customer_features in (NUM_CUST_11_TIMING_FEATURES, NUM_CUST_14_TIMING_FEATURES)
        )
        if use_replenishment_timing_43 is None
        else bool(use_replenishment_timing_43)
    )
    use_due = (
        (model.num_candidate_features in (NUM_CAND_43_FEATURES, NUM_CAND_44_FEATURES))
        if include_due_delta_features is None
        else bool(include_due_delta_features)
    )
    mh_acc = (
        MultiHorizonItemAccumulator()
        if (
            va_pos_mh is not None
            and va_neg_mh is not None
            and int(getattr(model, "num_item_future_horizons", 0)) > 0
        )
        else None
    )
    pos_esmm: Optional[Dict[str, Optional[torch.Tensor]]] = {} if getattr(model, "esmm_order_gate", False) else None
    neg_esmm: Optional[Dict[str, Optional[torch.Tensor]]] = {} if getattr(model, "esmm_order_gate", False) else None
    pos_main, pos_unseen, v_bn, pos_item_dd = _score_split_with_due_delta(
        model,
        split_meta=va_pos_meta,
        cand38_mm=va_pos_cand38_mm,
        extra5_mm=va_pos_extra5_mm,
        prod_inputs_dev=prod_inputs_dev,
        dev=dev,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        item_timing2_mm=va_pos_item_timing2_mm,
        cust_timing4=va_pos_cust_timing4,
        item_last10_mm=va_pos_item_last10_mm,
        cust_extra3=va_pos_cust_extra3,
        include_due_delta_features=use_due,
        use_replenishment_timing_43=use_t43,
        use_repeat_rich_44=use_rr44,
        product_prior_median_gap_days=product_prior_median_gap_days,
        product_prior_std_gap_days=product_prior_std_gap_days,
        fallback_cust_median_gap_days=fallback_cust_median_gap_days,
        fallback_cust_std_gap_days=fallback_cust_std_gap_days,
        amp=amp,
        split_mh=va_pos_mh,
        mh_accumulator=mh_acc,
        split_span=va_pos_span,
        esmm_out=pos_esmm,
        gpu_val_split=va_pos_gpu_store,
    )
    neg_main, neg_unseen, _, neg_item_dd = _score_split_with_due_delta(
        model,
        split_meta=va_neg_meta,
        cand38_mm=va_neg_cand38_mm,
        extra5_mm=va_neg_extra5_mm,
        prod_inputs_dev=prod_inputs_dev,
        dev=dev,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        item_timing2_mm=va_neg_item_timing2_mm,
        cust_timing4=va_neg_cust_timing4,
        item_last10_mm=va_neg_item_last10_mm,
        cust_extra3=va_neg_cust_extra3,
        include_due_delta_features=use_due,
        use_replenishment_timing_43=use_t43,
        use_repeat_rich_44=use_rr44,
        product_prior_median_gap_days=product_prior_median_gap_days,
        product_prior_std_gap_days=product_prior_std_gap_days,
        fallback_cust_median_gap_days=fallback_cust_median_gap_days,
        fallback_cust_std_gap_days=fallback_cust_std_gap_days,
        amp=amp,
        split_mh=va_neg_mh,
        mh_accumulator=mh_acc,
        split_span=va_neg_span,
        esmm_out=neg_esmm,
        gpu_val_split=va_neg_gpu_store,
    )
    n_pos = len(va_pos_meta["customer_ids"])
    n_neg = len(va_neg_meta["customer_ids"])
    is_neg = torch.cat(
        [torch.zeros(n_pos, dtype=torch.bool), torch.ones(n_neg, dtype=torch.bool)], dim=0
    )
    pos_cu4 = va_pos_cust_timing4 if va_pos_cust_timing4 is not None else va_pos_meta.get("cust_timing_4")
    neg_cu4 = va_neg_cust_timing4 if va_neg_cust_timing4 is not None else va_neg_meta.get("cust_timing_4")
    pos_cust_dd = (
        pos_cu4[:, 0].float()
        if pos_cu4 is not None
        else compute_cust_due_delta_norm(
            va_pos_meta["prediction_days"],
            va_pos_meta["seq_purchase_dates"],
            va_pos_meta["attention_mask"],
            va_pos_meta.get("cust_median_gap_days"),
            fallback_cust_median_gap_days=fallback_cust_median_gap_days,
        )
    )
    neg_cust_dd = (
        neg_cu4[:, 0].float()
        if neg_cu4 is not None
        else compute_cust_due_delta_norm(
            va_neg_meta["prediction_days"],
            va_neg_meta["seq_purchase_dates"],
            va_neg_meta["attention_mask"],
            va_neg_meta.get("cust_median_gap_days"),
            fallback_cust_median_gap_days=fallback_cust_median_gap_days,
        )
    )
    def _cat_esmm(key: str) -> Optional[torch.Tensor]:
        if pos_esmm is None or neg_esmm is None:
            return None
        p_t = pos_esmm.get(key)
        n_t = neg_esmm.get(key)
        if p_t is None or n_t is None:
            return None
        return torch.cat([p_t, n_t], dim=0)

    return {
        "main_logits": torch.cat([pos_main, neg_main], dim=0),
        "unseen_logits": (
            torch.cat([pos_unseen, neg_unseen], dim=0)
            if (pos_unseen is not None and neg_unseen is not None)
            else None
        ),
        "pos_main_logits": pos_main,
        "pos_unseen_logits": pos_unseen,
        "esmm_order_logits_1d": _cat_esmm("esmm_order_logits_1d"),
        "esmm_any_unseen_logits_1d": _cat_esmm("esmm_any_unseen_logits_1d"),
        "esmm_cond_main_logits": _cat_esmm("esmm_cond_main_logits"),
        "esmm_cond_unseen_logits": _cat_esmm("esmm_cond_unseen_logits"),
        "pos_esmm_order_logits_1d": pos_esmm.get("esmm_order_logits_1d") if pos_esmm is not None else None,
        "pos_esmm_any_unseen_logits_1d": pos_esmm.get("esmm_any_unseen_logits_1d") if pos_esmm is not None else None,
        "pos_esmm_cond_main_logits": pos_esmm.get("esmm_cond_main_logits") if pos_esmm is not None else None,
        "pos_esmm_cond_unseen_logits": pos_esmm.get("esmm_cond_unseen_logits") if pos_esmm is not None else None,
        "target_bn": torch.cat([va_pos_meta["target_bn"].bool(), va_neg_meta["target_bn"].bool()], dim=0),
        "new_target_bn": torch.cat([va_pos_meta["new_target_bn"].bool(), va_neg_meta["new_target_bn"].bool()], dim=0),
        "allowed_bn": torch.cat([va_pos_meta["allowed_bn"].bool(), va_neg_meta["allowed_bn"].bool()], dim=0),
        "unseen_bn": torch.cat([va_pos_meta["unseen_bn"].bool(), va_neg_meta["unseen_bn"].bool()], dim=0),
        "customer_ids": list(va_pos_meta["customer_ids"]) + list(va_neg_meta["customer_ids"]),
        "prediction_days": torch.cat(
            [va_pos_meta["prediction_days"], va_neg_meta["prediction_days"]], dim=0
        ),
        "cust_due_delta_norm": torch.cat([pos_cust_dd, neg_cust_dd], dim=0),
        "item_due_delta_norm": np.concatenate([pos_item_dd, neg_item_dd], axis=0),
        "is_negative_date": is_neg,
        "v_bn": v_bn,
        "item_horizon_metrics": (mh_acc.finalize() if mh_acc is not None else None),
    }


def evaluate_pos_neg_scored(
    scored: Mapping[str, Any],
    *,
    va_pos_meta: Mapping[str, Any],
    compute_item_auc: bool = True,
    save_prefix: Optional[Path] = None,
    include_extra_variants: bool = True,
    include_extra_prob_metrics: bool = True,
    bayes_logit_shift_1d: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate raw logits, OOF NLL-calibrated probability blend, and OOF ranking affine blend."""
    main_lg = scored["main_logits"]
    unseen_lg = scored["unseen_logits"]
    target_bn = scored["target_bn"]
    new_target_bn = scored["new_target_bn"]
    allowed_bn = scored["allowed_bn"]
    unseen_bn = scored["unseen_bn"]
    customer_ids = scored["customer_ids"]
    is_neg = scored["is_negative_date"]
    cust_dd = scored.get("cust_due_delta_norm")
    item_dd = scored.get("item_due_delta_norm")
    pred_days = scored["prediction_days"].int().tolist()

    raw_combined = (
        torch.where(unseen_bn, unseen_lg, main_lg).masked_fill(~allowed_bn, -torch.inf)
        if unseen_lg is not None
        else main_lg
    )
    raw_eval = evaluate_combined_pos_neg_predictions(
        raw_combined,
        target_bn=target_bn,
        new_target_bn=new_target_bn,
        allowed_bn=allowed_bn,
        customer_ids=customer_ids,
        is_negative_date=is_neg,
        cust_due_delta_norm=cust_dd,
        item_due_delta_norm=item_dd,
        thresholds=DEFAULT_CONFIDENCE_THRESHOLDS,
        compute_item_auc=compute_item_auc,
        save_pos_ranking_npz=(save_prefix.with_name(save_prefix.name + "_raw_pos.npz") if save_prefix else None),
        prediction_days=pred_days,
    )

    out: Dict[str, Any] = {
        "raw_combined": raw_eval,
    }
    esmm_ord_1d = scored.get("esmm_order_logits_1d")
    esmm_ug_1d = scored.get("esmm_any_unseen_logits_1d")
    esmm_cm = scored.get("esmm_cond_main_logits")
    esmm_cu = scored.get("esmm_cond_unseen_logits")
    if esmm_ord_1d is not None:
        has_seen = (allowed_bn.bool() & (~unseen_bn.bool())).any(dim=-1)
        out["esmm_order_gate_metrics"] = evaluate_esmm_order_gate(
            esmm_ord_1d,
            is_neg,
            has_seen=has_seen,
            bayes_logit_shift_1d=bayes_logit_shift_1d,
            thresholds=DEFAULT_CONFIDENCE_THRESHOLDS,
        )
        if bayes_logit_shift_1d is not None and esmm_cm is not None:
            bayes_logits = apply_esmm_bayes_shift_logits(
                esmm_ord_1d,
                esmm_ug_1d,
                esmm_cm,
                esmm_cu,
                allowed_bn=allowed_bn,
                unseen_bn=unseen_bn,
                bayes_logit_shift_1d=float(bayes_logit_shift_1d),
            )
            out["esmm_bayes_shifted_combined"] = evaluate_combined_pos_neg_predictions(
                bayes_logits,
                target_bn=target_bn,
                new_target_bn=new_target_bn,
                allowed_bn=allowed_bn,
                customer_ids=customer_ids,
                is_negative_date=is_neg,
                cust_due_delta_norm=cust_dd,
                item_due_delta_norm=item_dd,
                thresholds=DEFAULT_CONFIDENCE_THRESHOLDS,
                compute_item_auc=compute_item_auc,
                prediction_days=pred_days,
            )
    if include_extra_variants:
        out["positive_only_benchmark"] = evaluate_positive_only_benchmark(
            scored["pos_main_logits"],
            scored["pos_unseen_logits"],
            va_pos_meta=va_pos_meta,
            compute_item_auc=compute_item_auc,
        )
        if include_extra_prob_metrics:
            out["raw_main_confident_metrics"] = evaluate_confident_predictions(
                main_lg,
                target_bn,
                allowed_bn,
                is_negative_date=is_neg,
                cust_due_delta_norm=cust_dd,
                item_due_delta_norm=item_dd,
                thresholds=DEFAULT_CONFIDENCE_THRESHOLDS,
                compute_item_auc=compute_item_auc,
            )
        out["pure_unseen_positive_dates"] = evaluate_pure_unseen_predictions(
            scored["pos_unseen_logits"] if scored["pos_unseen_logits"] is not None else scored["pos_main_logits"],
            allowed_bn=va_pos_meta["allowed_bn"],
            unseen_bn=va_pos_meta["unseen_bn"],
            new_target_bn=va_pos_meta["new_target_bn"],
            first_observed=va_pos_meta["first_observed"],
        )

    if esmm_ord_1d is not None and esmm_cm is not None:
        cal_logits, cal_meta = fit_oof_esmm_gate_calibration(
            esmm_ord_1d,
            esmm_ug_1d,
            esmm_cm,
            esmm_cu,
            allowed_bn=allowed_bn,
            unseen_bn=unseen_bn,
            target_bn=target_bn,
            is_negative_date=is_neg,
            customer_ids=customer_ids,
            n_folds=2,
        )
        cal_eval = evaluate_combined_pos_neg_predictions(
            cal_logits,
            target_bn=target_bn,
            new_target_bn=new_target_bn,
            allowed_bn=allowed_bn,
            customer_ids=customer_ids,
            is_negative_date=is_neg,
            cust_due_delta_norm=cust_dd,
            item_due_delta_norm=item_dd,
            thresholds=DEFAULT_CONFIDENCE_THRESHOLDS,
            compute_item_auc=compute_item_auc,
            save_pos_ranking_npz=(
                save_prefix.with_name(save_prefix.name + "_prob_cal_pos.npz") if save_prefix else None
            ),
            prediction_days=pred_days,
        )
        cal_eval["platt_oof_calibration"] = cal_meta
        out["oof_prob_calibrated"] = cal_eval
    elif unseen_lg is not None:
        cal_logits, cal_meta = fit_oof_probability_blend(
            main_lg,
            unseen_lg,
            allowed_bn=allowed_bn,
            unseen_bn=unseen_bn,
            target_bn=target_bn,
            customer_ids=customer_ids,
            n_folds=2,
        )
        cal_eval = evaluate_combined_pos_neg_predictions(
            cal_logits,
            target_bn=target_bn,
            new_target_bn=new_target_bn,
            allowed_bn=allowed_bn,
            customer_ids=customer_ids,
            is_negative_date=is_neg,
            cust_due_delta_norm=cust_dd,
            item_due_delta_norm=item_dd,
            thresholds=DEFAULT_CONFIDENCE_THRESHOLDS,
            compute_item_auc=compute_item_auc,
            save_pos_ranking_npz=(
                save_prefix.with_name(save_prefix.name + "_prob_cal_pos.npz") if save_prefix else None
            ),
            prediction_days=pred_days,
        )
        cal_eval["platt_oof_calibration"] = cal_meta
        out["oof_prob_calibrated"] = cal_eval

    if unseen_lg is not None and include_extra_variants and include_extra_prob_metrics:
            pos_oof_meta = out["positive_only_benchmark"]["oof_ranking_affine"]["affine_oof_calibration"]
            pos_ids = va_pos_meta["customer_ids"]
            assignments = _customer_fold_assignment(pos_ids, n_folds=2)
            customer_folds = dict(zip(pos_ids, assignments.tolist(), strict=True))
            folds = pos_oof_meta["folds"]
            # Customers without a positive validation basket were absent from both fits.
            row_folds = [customer_folds.get(cid, 0) for cid in customer_ids]
            slopes = torch.tensor([folds[f]["a"] for f in row_folds], dtype=torch.float64)[:, None]
            offsets = torch.tensor([folds[f]["b"] for f in row_folds], dtype=torch.float64)[:, None]
            aff_all = torch.where(unseen_bn, slopes * unseen_lg + offsets, main_lg).masked_fill(~allowed_bn, -torch.inf)
            aff_eval = evaluate_combined_pos_neg_predictions(
                aff_all,
                target_bn=target_bn,
                new_target_bn=new_target_bn,
                allowed_bn=allowed_bn,
                customer_ids=customer_ids,
                is_negative_date=is_neg,
                cust_due_delta_norm=cust_dd,
                item_due_delta_norm=item_dd,
                thresholds=DEFAULT_CONFIDENCE_THRESHOLDS,
                compute_item_auc=compute_item_auc,
                save_pos_ranking_npz=(
                    save_prefix.with_name(save_prefix.name + "_ranking_oof_pos.npz") if save_prefix else None
                ),
                prediction_days=pred_days,
            )
            aff_eval["affine_oof_calibration"] = pos_oof_meta
            out["oof_ranking_affine"] = aff_eval

    return out


@torch.no_grad()
def evaluate_on_returning_calendar(
    model: Wave2BE2ERanker,
    *,
    pos_scored: Mapping[str, Any],
    va_pos_meta: Mapping[str, Any],
    calendar_bundle: Mapping[str, Any],
    prod_inputs_dev: Mapping[str, Any],
    dev: torch.device,
    batch_size: int = 128,
    eval_batch_size: Optional[int] = None,
    include_due_delta_features: bool = True,
    use_replenishment_timing_43: bool = True,
    use_repeat_rich_44: bool = False,
    product_prior_median_gap_days: Optional[np.ndarray] = None,
    product_prior_std_gap_days: Optional[np.ndarray] = None,
    fallback_cust_median_gap_days: float = 30.0,
    fallback_cust_std_gap_days: float = 15.0,
    amp: bool = False,
    bayes_logit_shift_1d: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate deployment probability calibration on a representative returning customer-by-trading-day sample."""
    cal_neg_meta = calendar_bundle["neg_va_meta"]
    cal_pos_rows = [int(i) for i in calendar_bundle["pos_row_indices"]]
    cal_manifest = calendar_bundle.get("manifest") or {}
    validate_dated_split(cal_neg_meta, "val", train_cutoff=TRAIN_CUTOFF_V2, test_start=TEST_START_V2)

    neg_esmm: Optional[Dict[str, Optional[torch.Tensor]]] = {} if getattr(model, "esmm_order_gate", False) else None
    neg_main, neg_unseen, _, neg_item_dd = _score_split_with_due_delta(
        model,
        split_meta=cal_neg_meta,
        cand38_mm=calendar_bundle["neg_va_cand38_mm"],
        extra5_mm=calendar_bundle["neg_va_extra5_mm"],
        prod_inputs_dev=prod_inputs_dev,
        dev=dev,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        item_timing2_mm=calendar_bundle.get("neg_va_item_timing2_mm"),
        item_last10_mm=calendar_bundle.get("neg_va_item_last10_mm"),
        cust_extra3=calendar_bundle.get("neg_va_cust_extra3"),
        include_due_delta_features=include_due_delta_features,
        use_replenishment_timing_43=use_replenishment_timing_43,
        use_repeat_rich_44=use_repeat_rich_44,
        product_prior_median_gap_days=product_prior_median_gap_days,
        product_prior_std_gap_days=product_prior_std_gap_days,
        fallback_cust_median_gap_days=fallback_cust_median_gap_days,
        fallback_cust_std_gap_days=fallback_cust_std_gap_days,
        amp=amp,
        split_span=calendar_bundle.get("neg_va_span"),
        esmm_out=neg_esmm,
    )
    pos_sub_meta = slice_split_meta(va_pos_meta, cal_pos_rows)
    idx_t = torch.tensor(cal_pos_rows, dtype=torch.long)
    pos_main = pos_scored["pos_main_logits"][idx_t]
    pos_unseen = pos_scored["pos_unseen_logits"][idx_t] if pos_scored["pos_unseen_logits"] is not None else None
    n_pos_full = len(va_pos_meta["customer_ids"])
    pos_cust_dd = pos_scored["cust_due_delta_norm"][:n_pos_full][idx_t]
    pos_item_dd = pos_scored["item_due_delta_norm"][:n_pos_full][cal_pos_rows]

    def _cat_cal_esmm(pos_key: str, neg_key: str) -> Optional[torch.Tensor]:
        if neg_esmm is None:
            return None
        p_t = pos_scored.get(pos_key)
        n_t = neg_esmm.get(neg_key)
        if p_t is None or n_t is None:
            return None
        return torch.cat([p_t[idx_t], n_t], dim=0)

    neg_cu4 = cal_neg_meta.get("cust_timing_4")
    neg_cust_dd = (
        neg_cu4[:, 0].float()
        if neg_cu4 is not None
        else compute_cust_due_delta_norm(
            cal_neg_meta["prediction_days"],
            cal_neg_meta["seq_purchase_dates"],
            cal_neg_meta["attention_mask"],
            cal_neg_meta.get("cust_median_gap_days"),
            fallback_cust_median_gap_days=fallback_cust_median_gap_days,
        )
    )
    n_pos_sub = len(cal_pos_rows)
    n_neg_sub = len(cal_neg_meta["customer_ids"])
    cal_scored = {
        "main_logits": torch.cat([pos_main, neg_main], dim=0),
        "unseen_logits": (
            torch.cat([pos_unseen, neg_unseen], dim=0)
            if (pos_unseen is not None and neg_unseen is not None)
            else None
        ),
        "pos_main_logits": pos_main,
        "pos_unseen_logits": pos_unseen,
        "esmm_order_logits_1d": _cat_cal_esmm("pos_esmm_order_logits_1d", "esmm_order_logits_1d"),
        "esmm_any_unseen_logits_1d": _cat_cal_esmm("pos_esmm_any_unseen_logits_1d", "esmm_any_unseen_logits_1d"),
        "esmm_cond_main_logits": _cat_cal_esmm("pos_esmm_cond_main_logits", "esmm_cond_main_logits"),
        "esmm_cond_unseen_logits": _cat_cal_esmm("pos_esmm_cond_unseen_logits", "esmm_cond_unseen_logits"),
        "target_bn": torch.cat([pos_sub_meta["target_bn"].bool(), cal_neg_meta["target_bn"].bool()], dim=0),
        "new_target_bn": torch.cat([pos_sub_meta["new_target_bn"].bool(), cal_neg_meta["new_target_bn"].bool()], dim=0),
        "allowed_bn": torch.cat([pos_sub_meta["allowed_bn"].bool(), cal_neg_meta["allowed_bn"].bool()], dim=0),
        "unseen_bn": torch.cat([pos_sub_meta["unseen_bn"].bool(), cal_neg_meta["unseen_bn"].bool()], dim=0),
        "customer_ids": list(pos_sub_meta["customer_ids"]) + list(cal_neg_meta["customer_ids"]),
        "prediction_days": torch.cat([pos_sub_meta["prediction_days"], cal_neg_meta["prediction_days"]], dim=0),
        "cust_due_delta_norm": torch.cat([pos_cust_dd, neg_cust_dd], dim=0),
        "item_due_delta_norm": np.concatenate([pos_item_dd, neg_item_dd], axis=0),
        "is_negative_date": torch.cat(
            [torch.zeros(n_pos_sub, dtype=torch.bool), torch.ones(n_neg_sub, dtype=torch.bool)], dim=0
        ),
    }
    cal_ev = evaluate_pos_neg_scored(
        cal_scored,
        va_pos_meta=pos_sub_meta,
        compute_item_auc=True,
        include_extra_variants=False,
        bayes_logit_shift_1d=bayes_logit_shift_1d,
    )
    val_stats = (cal_manifest.get("sampling_stats") or {}).get("val") or {}
    n_unmod_pos = int(val_stats.get("unmodeled_positive_days", 0))
    n_total_sampled = int(n_pos_sub + n_neg_sub + n_unmod_pos)
    out = {
        "calendar_cache_identity": cal_manifest.get("identity"),
        "population_pairs": val_stats.get("population_pairs"),
        "sample_pairs": n_total_sampled,
        "evaluated_pairs": int(n_pos_sub + n_neg_sub),
        "positive_dates": n_pos_sub,
        "unmodeled_positive_days": n_unmod_pos,
        "negative_dates": n_neg_sub,
        "true_buy_day_rate": float((n_pos_sub + n_unmod_pos) / max(n_total_sampled, 1)),
        "modeled_buy_day_rate": float(n_pos_sub / max(n_total_sampled, 1)),
        "raw_combined": cal_ev["raw_combined"],
        "oof_prob_calibrated": cal_ev.get("oof_prob_calibrated"),
    }
    if cal_ev.get("esmm_order_gate_metrics") is not None:
        out["esmm_order_gate_metrics"] = cal_ev["esmm_order_gate_metrics"]
    if cal_ev.get("esmm_bayes_shifted_combined") is not None:
        out["esmm_bayes_shifted_combined"] = cal_ev["esmm_bayes_shifted_combined"]
    return out


def _pad_global_indices_for_tpu(
    global_indices: np.ndarray,
    batch_size: int,
) -> Tuple[np.ndarray, int]:
    real_b = int(len(global_indices))
    if real_b >= int(batch_size):
        return global_indices, real_b
    pad_n = int(batch_size) - real_b
    return np.concatenate([global_indices, np.repeat(global_indices[:1], pad_n)]), real_b


def _iter_prefetched_batches(
    index_iter: Iterator[np.ndarray],
    build_fn: Callable[[np.ndarray], Any],
    *,
    num_workers: int,
    prefetch: int,
) -> Iterator[Any]:
    """Yield `(global_idx, built_payload)` in exact deterministic FIFO order using background worker threads."""
    n_workers = max(0, int(num_workers))
    n_prefetch = max(1, int(prefetch))
    if n_workers == 0 or n_prefetch <= 1:
        for global_idx in index_iter:
            yield global_idx, build_fn(global_idx)
        return

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        pending: Deque[Tuple[np.ndarray, Any]] = deque()
        exhausted = False
        while len(pending) < n_prefetch:
            try:
                g_idx = next(index_iter)
            except StopIteration:
                exhausted = True
                break
            pending.append((g_idx, pool.submit(build_fn, g_idx)))
        while pending:
            g_idx, fut = pending.popleft()
            if not exhausted:
                try:
                    nxt_idx = next(index_iter)
                    pending.append((nxt_idx, pool.submit(build_fn, nxt_idx)))
                except StopIteration:
                    exhausted = True
            yield g_idx, fut.result()


def _apply_output_bias_init(model: Wave2BE2ERanker, init_output_bias: Optional[float]) -> None:
    """Initialize next-day & future-interval output head biases to empirical prior log-odds.

    In ESMM mode (`esmm_order_gate=True`), `Main` trains strictly on seen items during real purchase
    days (~14% conditional repeat probability -> logit -1.8), while `Option A` trains over ~1,100
    unseen items (~0.25% -> `init_output_bias = -6.0`).
    """
    if init_output_bias is None:
        return
    val = float(init_output_bias)
    main_val = -1.8 if bool(getattr(model, "esmm_order_gate", False)) else val
    fut_offsets = (0.8, 1.0, 1.4, 1.8)
    with torch.no_grad():
        if getattr(model, "main_span_out", None) is not None and model.main_span_out.bias is not None:
            b = model.main_span_out.bias
            b[0] = main_val
            for i in range(1, b.numel()):
                b[i] = main_val + (fut_offsets[i - 1] if (i - 1) < len(fut_offsets) else fut_offsets[-1])
        if getattr(model, "main_head", None) is not None and model.main_head.bias is not None:
            model.main_head.bias.fill_(main_val)
        if getattr(model, "item_horizon_head", None) is not None and model.item_horizon_head.bias is not None:
            b = model.item_horizon_head.bias
            for i in range(b.numel()):
                b[i] = main_val + (fut_offsets[i] if i < len(fut_offsets) else fut_offsets[-1])
        opt_a = getattr(model, "option_a_head", None)
        if opt_a is not None and getattr(opt_a, "span_out", None) is not None and opt_a.span_out.bias is not None:
            b = opt_a.span_out.bias
            b[0] = val
            for i in range(1, b.numel()):
                b[i] = val + (fut_offsets[i - 1] if (i - 1) < len(fut_offsets) else fut_offsets[-1])
        if opt_a is not None and getattr(opt_a, "main_head", None) is not None and opt_a.main_head.bias is not None:
            opt_a.main_head.bias.fill_(val)
        if opt_a is not None and getattr(opt_a, "item_horizon_head", None) is not None and opt_a.item_horizon_head.bias is not None:
            b = opt_a.item_horizon_head.bias
            for i in range(b.numel()):
                b[i] = val + (fut_offsets[i] if i < len(fut_offsets) else fut_offsets[-1])


def train_and_eval_negative_dates(
    *,
    run_name: str = "w2_2mem_neg_dates_cfp",
    shared_meta: Mapping[str, Any],
    tr_pos_meta: Mapping[str, Any],
    va_pos_meta: Mapping[str, Any],
    neg_tr_meta: Mapping[str, Any],
    neg_va_meta: Mapping[str, Any],
    tr_pos_cand38_mm: np.ndarray,
    va_pos_cand38_mm: np.ndarray,
    tr_pos_extra5_mm: np.ndarray,
    va_pos_extra5_mm: np.ndarray,
    neg_tr_cand38_mm: np.ndarray,
    neg_va_cand38_mm: np.ndarray,
    neg_tr_extra5_mm: np.ndarray,
    neg_va_extra5_mm: np.ndarray,
    tr_pos_item_timing2_mm: Optional[np.ndarray] = None,
    va_pos_item_timing2_mm: Optional[np.ndarray] = None,
    neg_tr_item_timing2_mm: Optional[np.ndarray] = None,
    neg_va_item_timing2_mm: Optional[np.ndarray] = None,
    tr_pos_cust_timing4: Optional[torch.Tensor] = None,
    va_pos_cust_timing4: Optional[torch.Tensor] = None,
    tr_pos_item_last10_mm: Optional[np.ndarray] = None,
    va_pos_item_last10_mm: Optional[np.ndarray] = None,
    neg_tr_item_last10_mm: Optional[np.ndarray] = None,
    neg_va_item_last10_mm: Optional[np.ndarray] = None,
    tr_pos_cust_extra3: Optional[torch.Tensor] = None,
    va_pos_cust_extra3: Optional[torch.Tensor] = None,
    neg_tr_cust_extra3: Optional[torch.Tensor] = None,
    neg_va_cust_extra3: Optional[torch.Tensor] = None,
    calendar_bundle: Optional[Mapping[str, Any]] = None,
    multi_horizon_data: Optional[Mapping[str, Any]] = None,
    span_replenishment_data: Optional[Mapping[str, Any]] = None,
    item_horizon_bce_weight: float = 0.15,
    item_horizon_listwise_weight: float = 0.15,
    item_horizon_bce_weights: Optional[Sequence[float]] = None,
    item_horizon_listwise_weights: Optional[Sequence[float]] = None,
    cust_cycle_bce_weight: float = 0.0,
    cust_cycle_pair_weight: float = 0.0,
    esmm_order_bce_weight: float = 0.5,
    esmm_unseen_gate_bce_weight: float = 0.25,
    esmm_joint_bce_weight: float = 0.0,
    esmm_horizon_order_bce_weight: float = 0.15,
    esmm_horizon_unseen_gate_bce_weight: float = 0.075,
    esmm_horizon_joint_bce_weight: float = 0.0,
    esmm_horizon_order_bce_weights: Optional[Sequence[float]] = None,
    esmm_horizon_unseen_gate_bce_weights: Optional[Sequence[float]] = None,
    esmm_horizon_joint_bce_weights: Optional[Sequence[float]] = None,
    train_neg_keep_rate: Optional[float] = None,
    model_cfg: Mapping[str, Any] = DEFAULT_NEG_DATES_MODEL_CFG,
    gap_priors: Optional[Mapping[str, Any]] = None,
    out_dir: Path,
    seed: int = SEED,
    epochs: int = STAGE2_EPOCHS,
    batch_size: int = STAGE2_BATCH_SIZE,
    eval_batch_size: Optional[int] = None,
    optimizer_name: str = "adamw",
    lr: Optional[float] = None,
    muon_lr: Optional[float] = None,
    muon_weight_decay: Optional[float] = None,
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
    muon_heads_adamw: bool = False,
    muon_towers_adamw: bool = False,
    momentum: float = 0.9,
    weight_decay: Optional[float] = None,
    nesterov: bool = False,
    pos_weight: float = 1.0,
    bce_weight: float = 0.7,
    bce_reduction: str = "sum_per_basket",
    listwise_weight: float = 1.0,
    opt_a_listwise_weight: Optional[float] = None,
    listwise_mode: str = "rcr",
    confident_fp_weight: float = 0.0,
    confident_fp_gamma: float = 2.0,
    neg_date_bce_multiplier: float = 1.0,
    opt_a_zero_unseen_bce_weight: float = 1.0,
    init_output_bias: Optional[float] = -6.0,
    recency_half_life_days: Optional[float] = 365.0,
    recency_min_weight: float = 0.1,
    dev: torch.device,
    amp: bool = False,
    compile_model: Optional[bool] = None,
    compile_mode: str = "default",
    gpu_resident_data: str = "auto",
    num_workers: Optional[int] = None,
    prefetch_batches: int = 6,
    sync_dir: Optional[Path] = None,
    compute_item_auc_per_epoch: bool = False,
) -> Dict[str, Any]:
    """Train `Wave2BE2ERanker` with positive + all-negative dates and confident-FP penalties."""
    validate_dated_split(tr_pos_meta, "train", train_cutoff=TRAIN_CUTOFF_V2, test_start=TEST_START_V2)
    validate_dated_split(va_pos_meta, "val", train_cutoff=TRAIN_CUTOFF_V2, test_start=TEST_START_V2)
    validate_dated_split(neg_tr_meta, "train", train_cutoff=TRAIN_CUTOFF_V2, test_start=TEST_START_V2)
    validate_dated_split(neg_va_meta, "val", train_cutoff=TRAIN_CUTOFF_V2, test_start=TEST_START_V2)

    out_dir.mkdir(parents=True, exist_ok=True)
    on_tpu = is_tpu_device(dev)
    on_cuda = dev.type == "cuda"
    use_bf16 = bool(amp and supports_native_bf16(dev))
    gpu_prof = get_cuda_gpu_profile(dev)
    if on_cuda:
        configure_cuda_backend(dev)
    use_due = bool(model_cfg.get("include_due_delta_features", True))
    use_rr44 = bool(
        model_cfg.get(
            "use_repeat_rich_44",
            model_cfg.get("num_candidate_features") == NUM_CAND_44_FEATURES
            and model_cfg.get("num_customer_features") == NUM_CUST_14_TIMING_FEATURES,
        )
    )
    use_t43 = bool(
        model_cfg.get(
            "use_replenishment_timing_43",
            model_cfg.get("num_customer_features") in (NUM_CUST_11_TIMING_FEATURES, NUM_CUST_14_TIMING_FEATURES),
        )
    ) or use_rr44
    prod_gap_prior = (
        np.asarray(gap_priors["product_median_gap_days"], dtype=np.float32)
        if (gap_priors is not None and "product_median_gap_days" in gap_priors)
        else None
    )
    prod_std_prior = (
        np.asarray(gap_priors["product_std_gap_days"], dtype=np.float32)
        if (gap_priors is not None and "product_std_gap_days" in gap_priors)
        else None
    )
    fallback_cust_gap = (
        float(gap_priors["global_cust_median_gap_days"])
        if (gap_priors is not None and "global_cust_median_gap_days" in gap_priors)
        else 30.0
    )
    fallback_cust_std = (
        float(gap_priors["global_cust_std_gap_days"])
        if (gap_priors is not None and "global_cust_std_gap_days" in gap_priors)
        else 15.0
    )
    prod_inputs_dev = _to_dev_prod_inputs(shared_meta["prod_inputs"], dev)
    n_train_bn = int(shared_meta["universe"]["trained_base_names"])

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    want_pairwise_edges = bool(model_cfg.get("self_attn_hist_bias", False)) or (
        bool(model_cfg.get("top32_prm_reranker", False)) and bool(model_cfg.get("prm_decoupled", False))
    )
    pairwise_edges = (
        build_product_pairwise_edges(shared_meta["prod_inputs"], tr_pos_meta["target_bn"])
        if want_pairwise_edges
        else None
    )
    model = _make_wave2_model(
        shared_meta,
        model_cfg,
        training_aux=True,
        seed=seed,
        dev=dev,
        product_pairwise_edges=pairwise_edges,
    )
    _apply_output_bias_init(model, init_output_bias)
    use_prm_decoupled = bool(getattr(model, "prm_decoupled", False))
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    esmm_order_gate_params = (
        [
            p
            for n, p in model.named_parameters()
            if p.requires_grad and (n.startswith("esmm_order_gate_head.") or n.startswith("esmm_order_head."))
        ]
        if bool(getattr(model, "esmm_order_gate", False))
        else []
    )
    esmm_unseen_gate_params = (
        [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("esmm_unseen_gate_head.")]
        if bool(getattr(model, "esmm_order_gate", False))
        else []
    )
    prm_clip_params = (
        [
            p
            for n, p in model.named_parameters()
            if p.requires_grad and (n.startswith("main_prm_reranker.") or n.startswith("unseen_prm_reranker."))
        ]
        if use_prm_decoupled
        else []
    )
    isolated_clip_param_ids = (
        {id(p) for p in esmm_order_gate_params}
        | {id(p) for p in esmm_unseen_gate_params}
        | {id(p) for p in prm_clip_params}
    )
    backbone_clip_params = (
        [p for p in trainable_params if id(p) not in isolated_clip_param_ids]
        if isolated_clip_param_ids
        else trainable_params
    )
    eff_train_neg_keep_rate: Optional[float] = (
        float(train_neg_keep_rate)
        if (train_neg_keep_rate is not None and 0.0 < float(train_neg_keep_rate) < 1.0)
        else None
    )
    bayes_logit_shift_1d: Optional[float] = (
        math.log(eff_train_neg_keep_rate) if eff_train_neg_keep_rate is not None else None
    )
    opt, optimizer_cfg = build_optimizer(
        trainable_params,
        optimizer_name=optimizer_name,
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
        nesterov=nesterov,
        model=model,
        muon_lr=muon_lr,
        muon_weight_decay=muon_weight_decay,
        muon_momentum=muon_momentum,
        muon_ns_steps=muon_ns_steps,
        muon_heads_adamw=muon_heads_adamw,
        muon_towers_adamw=muon_towers_adamw,
    )
    use_esmm = bool(getattr(model, "esmm_order_gate", False))
    use_span_repl = bool(getattr(model, "span_replenishment_enabled", False))
    if use_span_repl:
        # Pre-warm cached device constants before torch.compile traces Step 1 (prevents Step-2 full recompile).
        from .span_replenishment import _get_span_device_consts

        _get_span_device_consts(dev)
    eff_compile_mode = str(compile_mode or "default").strip()
    use_compile = bool(on_cuda and hasattr(torch, "compile")) if compile_model is None else bool(compile_model)
    train_model: Any = model
    compiled_active = False
    if use_compile and hasattr(torch, "compile"):
        try:
            train_model = torch.compile(model, mode=eff_compile_mode, dynamic=False)
            compiled_active = True
        except Exception as exc:
            print(f"[v2-neg-train] torch.compile unavailable ({type(exc).__name__}: {exc}); using eager mode.", flush=True)
            train_model = model
    eff_eta_min = min(float(STAGE2_ETA_MIN), float(optimizer_cfg["lr"]) * 0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, int(epochs), eta_min=eff_eta_min)
    main_loss_fn = WeightedRankerLoss(
        pos_weight=pos_weight,
        listwise_weight=listwise_weight,
        bce_weight=bce_weight,
        bce_reduction=bce_reduction,
        listwise_mode=listwise_mode,
        confident_fp_weight=confident_fp_weight,
        confident_fp_gamma=confident_fp_gamma,
        neg_date_bce_multiplier=(1.0 if use_esmm else neg_date_bce_multiplier),
    ).to(dev)
    aux_loss_fn = WeightedRankerLoss(
        pos_weight=max(1.0, min(5.0, pos_weight)),
        listwise_weight=listwise_weight,
    ).to(dev)
    opt_a_zero_unseen_w = float(opt_a_zero_unseen_bce_weight)
    eff_opt_a_lw = float(listwise_weight if opt_a_listwise_weight is None else opt_a_listwise_weight)
    if eff_opt_a_lw < 0.0:
        raise ValueError(f"opt_a_listwise_weight must be >= 0, got {eff_opt_a_lw}")
    use_opt_a_zero_mask = opt_a_zero_unseen_w != 1.0
    unseen_next_loss_fn = WeightedRankerLoss(
        pos_weight=pos_weight,
        listwise_weight=eff_opt_a_lw,
        bce_weight=bce_weight,
        bce_reduction=bce_reduction,
        listwise_mode=listwise_mode,
        confident_fp_weight=confident_fp_weight,
        confident_fp_gamma=confident_fp_gamma,
        neg_date_bce_multiplier=(
            opt_a_zero_unseen_w if use_opt_a_zero_mask else (1.0 if use_esmm else neg_date_bce_multiplier)
        ),
    ).to(dev)
    esmm_joint_loss_fn = (
        WeightedRankerLoss(
            pos_weight=1.0,
            listwise_weight=0.0,
            bce_weight=float(esmm_joint_bce_weight),
            bce_reduction=bce_reduction,
            listwise_mode=listwise_mode,
            neg_date_bce_multiplier=1.0,
        ).to(dev)
        if (use_esmm and float(esmm_joint_bce_weight) > 0.0)
        else None
    )
    n_h_cfg = int(getattr(model, "num_item_future_horizons", NUM_ITEM_FUTURE_HORIZONS) or NUM_ITEM_FUTURE_HORIZONS)
    eff_mh_bce_ws: Tuple[float, ...] = (
        tuple(float(x) for x in item_horizon_bce_weights)
        if item_horizon_bce_weights is not None
        else tuple(float(item_horizon_bce_weight) for _ in range(n_h_cfg))
    )
    eff_mh_lw_ws: Tuple[float, ...] = (
        tuple(float(x) for x in item_horizon_listwise_weights)
        if item_horizon_listwise_weights is not None
        else tuple(float(item_horizon_listwise_weight) for _ in range(n_h_cfg))
    )
    eff_esmm_h_ord_ws: Tuple[float, ...] = (
        tuple(float(x) for x in esmm_horizon_order_bce_weights)
        if esmm_horizon_order_bce_weights is not None
        else tuple(float(esmm_horizon_order_bce_weight) for _ in range(n_h_cfg))
    )
    eff_esmm_h_un_ws: Tuple[float, ...] = (
        tuple(float(x) for x in esmm_horizon_unseen_gate_bce_weights)
        if esmm_horizon_unseen_gate_bce_weights is not None
        else tuple(float(esmm_horizon_unseen_gate_bce_weight) for _ in range(n_h_cfg))
    )
    eff_esmm_h_jnt_ws: Tuple[float, ...] = (
        tuple(float(x) for x in esmm_horizon_joint_bce_weights)
        if esmm_horizon_joint_bce_weights is not None
        else tuple(float(esmm_horizon_joint_bce_weight) for _ in range(n_h_cfg))
    )
    for w_name, w_seq in (
        ("item_horizon_bce_weights", eff_mh_bce_ws),
        ("item_horizon_listwise_weights", eff_mh_lw_ws),
        ("esmm_horizon_order_bce_weights", eff_esmm_h_ord_ws),
        ("esmm_horizon_unseen_gate_bce_weights", eff_esmm_h_un_ws),
        ("esmm_horizon_joint_bce_weights", eff_esmm_h_jnt_ws),
    ):
        if len(w_seq) != n_h_cfg:
            raise ValueError(f"{w_name} must have length {n_h_cfg}, got {len(w_seq)}: {w_seq}")

    esmm_horizon_joint_loss_fn: Optional[List[Optional[WeightedRankerLoss]]] = (
        [
            (
                WeightedRankerLoss(
                    pos_weight=1.0,
                    listwise_weight=0.0,
                    bce_weight=float(w_j),
                    bce_reduction=bce_reduction,
                    listwise_mode=listwise_mode,
                    neg_date_bce_multiplier=1.0,
                ).to(dev)
                if float(w_j) > 0.0
                else None
            )
            for w_j in eff_esmm_h_jnt_ws
        ]
        if (use_esmm and multi_horizon_data is not None and any(w_j > 0.0 for w_j in eff_esmm_h_jnt_ws))
        else None
    )
    unseen_60d_loss_fn = WeightedRankerLoss(
        pos_weight=max(1.0, min(5.0, pos_weight)),
        listwise_weight=listwise_weight,
    ).to(dev)
    item_horizon_loss_fn: Optional[List[WeightedRankerLoss]] = (
        [
            WeightedRankerLoss(
                pos_weight=pos_weight,
                bce_weight=float(wb),
                bce_reduction=bce_reduction,
                listwise_weight=float(wl),
                listwise_mode=listwise_mode,
            ).to(dev)
            for wb, wl in zip(eff_mh_bce_ws, eff_mh_lw_ws, strict=True)
        ]
        if multi_horizon_data is not None
        else None
    )
    unseen_item_horizon_loss_fn: Optional[List[WeightedRankerLoss]] = (
        [
            WeightedRankerLoss(
                pos_weight=pos_weight,
                bce_weight=float(wb),
                bce_reduction=bce_reduction,
                listwise_weight=float(wl),
                listwise_mode=listwise_mode,
                neg_date_bce_multiplier=opt_a_zero_unseen_w,
            ).to(dev)
            for wb, wl in zip(eff_mh_bce_ws, eff_mh_lw_ws, strict=True)
        ]
        if (multi_horizon_data is not None and use_opt_a_zero_mask)
        else item_horizon_loss_fn
    )

    use_cust_cycle = (
        multi_horizon_data is not None
        and getattr(model, "customer_cycle_head", None) is not None
        and (float(cust_cycle_bce_weight) > 0.0 or float(cust_cycle_pair_weight) > 0.0)
    )
    all_tr_cust_group_ids: Optional[np.ndarray] = None
    if use_cust_cycle:
        all_cids_tr = list(tr_pos_meta["customer_ids"]) + list(neg_tr_meta["customer_ids"])
        cid_to_gid = {c: i for i, c in enumerate(sorted(set(all_cids_tr)))}
        all_tr_cust_group_ids = np.asarray([cid_to_gid[c] for c in all_cids_tr], dtype=np.int64)

    pos_sample_weights: Optional[torch.Tensor] = None
    neg_sample_weights: Optional[torch.Tensor] = None
    if recency_half_life_days is not None:
        all_tr_days = torch.cat([tr_pos_meta["prediction_days"], neg_tr_meta["prediction_days"]], dim=0)
        all_w = compute_recency_sample_weights(
            all_tr_days,
            train_cutoff=TRAIN_CUTOFF_V2,
            half_life_days=float(recency_half_life_days),
            min_weight=float(recency_min_weight),
        )
        n_p = len(tr_pos_meta["customer_ids"])
        pos_sample_weights = all_w[:n_p]
        neg_sample_weights = all_w[n_p:]

    n_pos = len(tr_pos_meta["customer_ids"])
    n_neg = len(neg_tr_meta["customer_ids"])
    n_bn_total = int(tr_pos_meta["allowed_bn"].shape[1])

    # Precompute exact train-population mean HT-IPW weights E[w_gate_h | valid] per future horizon so
    # `esmm_order_bce_loss` avoids volatile per-minibatch Hajek `w.sum()` collapse on sparse Y_0=0 subsets.
    esmm_h_order_mean_ws: Optional[Tuple[float, ...]] = None
    esmm_h_unseen_gate_mean_ws: Optional[Tuple[float, ...]] = None
    if use_esmm and eff_train_neg_keep_rate is not None and multi_horizon_data is not None:
        pos_w_np = (
            pos_sample_weights.detach().cpu().numpy().astype(np.float64)
            if pos_sample_weights is not None
            else np.ones((n_pos,), dtype=np.float64)
        )
        neg_w_np = (
            neg_sample_weights.detach().cpu().numpy().astype(np.float64)
            if neg_sample_weights is not None
            else np.ones((n_neg,), dtype=np.float64)
        )
        # All day-0 positives (returning + first_observed) have inclusion prob pi=1.0 -> weight q_-;
        # uniform-calendar negatives have pi=q_- -> weight 1.0.
        pos_ht_w = pos_w_np * float(eff_train_neg_keep_rate)
        neg_ht_w = neg_w_np
        pos_mh_tr = multi_horizon_data["pos_train"]
        neg_mh_tr = multi_horizon_data["neg_train"]
        pos_valid_all = pos_mh_tr["item_valid"].detach().cpu().numpy().astype(bool)
        neg_valid_all = neg_mh_tr["item_valid"].detach().cpu().numpy().astype(bool)
        pos_indptr = pos_mh_tr["item_csr_indptr"].detach().cpu().numpy()
        neg_indptr = neg_mh_tr["item_csr_indptr"].detach().cpu().numpy()
        pos_has_seen = (
            (tr_pos_meta["allowed_bn"].bool() & (~tr_pos_meta["unseen_bn"].bool())).any(dim=-1).cpu().numpy()
        )
        neg_has_seen = (
            (neg_tr_meta["allowed_bn"].bool() & (~neg_tr_meta["unseen_bn"].bool())).any(dim=-1).cpu().numpy()
        )
        ord_mws: List[float] = []
        un_mws: List[float] = []
        for h_i in range(n_h_cfg):
            pv = pos_valid_all[:, h_i]
            nv = neg_valid_all[:, h_i]
            cnt_o = int(pv.sum()) + int(nv.sum())
            sum_o = float(pos_ht_w[pv].sum()) + float(neg_ht_w[nv].sum())
            ord_mws.append(sum_o / float(cnt_o) if cnt_o > 0 else 1.0)

            p_buy = (pos_indptr[h_i, 1:] - pos_indptr[h_i, :-1]) > 0
            n_buy = (neg_indptr[h_i, 1:] - neg_indptr[h_i, :-1]) > 0
            pu = pv & p_buy & pos_has_seen
            nu = nv & n_buy & neg_has_seen
            cnt_u = int(pu.sum()) + int(nu.sum())
            sum_u = float(pos_ht_w[pu].sum()) + float(neg_ht_w[nu].sum())
            un_mws.append(sum_u / float(cnt_u) if cnt_u > 0 else 1.0)
        esmm_h_order_mean_ws = tuple(ord_mws)
        esmm_h_unseen_gate_mean_ws = tuple(un_mws)
    eff_workers = (
        (
            min(4, max(2, (os.cpu_count() or 4) // 3))
            if ((on_cuda or on_tpu) and (n_pos + n_neg) >= 1024)
            else 0
        )
        if num_workers is None
        else max(0, int(num_workers))
    )
    eff_prefetch = max(1, int(prefetch_batches))
    option_a = bool(model_cfg.get("option_a_unseen_head", True))
    separated_main = bool(model_cfg.get("separated_main_targets", True))
    unseen_head_weight = float(model_cfg.get("unseen_head_weight", 1.0))
    gen = torch.Generator().manual_seed(int(seed))

    has_mh_train = multi_horizon_data is not None and item_horizon_loss_fn is not None
    use_device_accum = on_tpu or on_cuda
    use_static_loss = on_tpu or on_cuda
    pad_tail_batch = on_tpu or (on_cuda and compiled_active)
    cand_transfer_dtype = np.float16 if (on_cuda or on_tpu) else None

    # Auto-stage training & validation datasets in GPU VRAM when free headroom allows
    # (`full` on G4 96GB / A100 80GB; `meta` + pinned ring buffer + async H2D stream on A100 40GB).
    gpu_train_store = try_build_gpu_resident_train_store(
        requested_mode=gpu_resident_data,
        dev=dev,
        pos_meta=tr_pos_meta,
        neg_meta=neg_tr_meta,
        pos_cand38_mm=tr_pos_cand38_mm,
        pos_extra5_mm=tr_pos_extra5_mm,
        neg_cand38_mm=neg_tr_cand38_mm,
        neg_extra5_mm=neg_tr_extra5_mm,
        pos_item_timing2_mm=tr_pos_item_timing2_mm,
        neg_item_timing2_mm=neg_tr_item_timing2_mm,
        pos_cust_timing4=tr_pos_cust_timing4,
        neg_cust_timing4=None,
        pos_item_last10_mm=tr_pos_item_last10_mm,
        neg_item_last10_mm=neg_tr_item_last10_mm,
        pos_cust_extra3=tr_pos_cust_extra3,
        neg_cust_extra3=neg_tr_cust_extra3,
        include_due_delta_features=use_due,
        use_replenishment_timing_43=use_t43,
        use_repeat_rich_44=use_rr44,
        product_prior_median_gap_days=prod_gap_prior,
        product_prior_std_gap_days=prod_std_prior,
        fallback_cust_median_gap_days=fallback_cust_gap,
        fallback_cust_std_gap_days=fallback_cust_std,
        pos_sample_weights=pos_sample_weights,
        neg_sample_weights=neg_sample_weights,
        need_aux_60d=bool(model.aux_60d_enabled),
        multi_horizon_data=(multi_horizon_data if has_mh_train else None),
        span_replenishment_data=(span_replenishment_data if use_span_repl else None),
    )
    va_pos_gpu_store, va_neg_gpu_store = try_build_gpu_resident_val_stores(
        requested_mode=gpu_resident_data,
        dev=dev,
        va_pos_meta=va_pos_meta,
        va_neg_meta=neg_va_meta,
        va_pos_cand38_mm=va_pos_cand38_mm,
        va_pos_extra5_mm=va_pos_extra5_mm,
        va_neg_cand38_mm=neg_va_cand38_mm,
        va_neg_extra5_mm=neg_va_extra5_mm,
        va_pos_item_timing2_mm=va_pos_item_timing2_mm,
        va_neg_item_timing2_mm=neg_va_item_timing2_mm,
        va_pos_cust_timing4=va_pos_cust_timing4,
        va_neg_cust_timing4=None,
        va_pos_item_last10_mm=va_pos_item_last10_mm,
        va_neg_item_last10_mm=neg_va_item_last10_mm,
        va_pos_cust_extra3=va_pos_cust_extra3,
        va_neg_cust_extra3=neg_va_cust_extra3,
        include_due_delta_features=use_due,
        use_replenishment_timing_43=use_t43,
        use_repeat_rich_44=use_rr44,
        product_prior_median_gap_days=prod_gap_prior,
        product_prior_std_gap_days=prod_std_prior,
        fallback_cust_median_gap_days=fallback_cust_gap,
        fallback_cust_std_gap_days=fallback_cust_std,
        va_pos_span=(span_replenishment_data["pos_val"] if (use_span_repl and span_replenishment_data is not None) else None),
        va_neg_span=(span_replenishment_data["neg_val"] if (use_span_repl and span_replenishment_data is not None) else None),
    )

    def _compute_step_loss_core(
        out_logits: Optional[torch.Tensor],
        aux_60d_logits: Optional[torch.Tensor],
        unseen_logits: Optional[torch.Tensor],
        unseen_aux_60d_logits: Optional[torch.Tensor],
        esmm_cond_main_logits: Optional[torch.Tensor],
        esmm_cond_unseen_logits: Optional[torch.Tensor],
        esmm_order_logits: Optional[torch.Tensor],
        esmm_any_unseen_logits: Optional[torch.Tensor],
        item_horizon_logits: Optional[torch.Tensor],
        unseen_item_horizon_logits: Optional[torch.Tensor],
        esmm_cond_item_horizon_logits: Optional[torch.Tensor],
        esmm_cond_unseen_item_horizon_logits: Optional[torch.Tensor],
        prm_base_main_logits: Optional[torch.Tensor],
        prm_base_unseen_logits: Optional[torch.Tensor],
        prm_base_main_horizon_logits: Optional[torch.Tensor],
        prm_base_unseen_horizon_logits: Optional[torch.Tensor],
        allowed_bn: torch.Tensor,
        unseen_bn: torch.Tensor,
        target_bn: torch.Tensor,
        aux_60d_bn: Optional[torch.Tensor],
        full_window: Optional[torch.Tensor],
        first_observed: torch.Tensor,
        is_negative_date: torch.Tensor,
        sample_weight: Optional[torch.Tensor],
        valid_batch_mask: Optional[torch.Tensor],
        mh_item_targets: Optional[torch.Tensor],
        mh_item_valid: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if use_esmm:
            neg_mask_1d = is_negative_date.bool()
            pos_mask_1d = ~neg_mask_1d
            pos_valid_mask = pos_mask_1d if valid_batch_mask is None else (pos_mask_1d & valid_batch_mask.bool())
            ret_valid_mask = ~first_observed.bool()
            if valid_batch_mask is not None:
                ret_valid_mask = ret_valid_mask & valid_batch_mask.bool()

            base_main_1d = prm_base_main_logits if use_prm_decoupled else esmm_cond_main_logits
            base_unseen_1d = (
                (prm_base_unseen_logits if use_prm_decoupled else esmm_cond_unseen_logits)
                if option_a
                else None
            )
            assert base_main_1d is not None
            loss_dict = compute_wave2_weighted_separated_losses(
                main_logits=base_main_1d,
                main_aux_60d_logits=(aux_60d_logits if (aux_60d_logits is not None and aux_60d_bn is not None) else None),
                gen_unseen_logits=base_unseen_1d,
                gen_unseen_aux_60d_logits=(
                    unseen_aux_60d_logits
                    if (option_a and unseen_aux_60d_logits is not None and aux_60d_bn is not None)
                    else None
                ),
                allowed_bn=allowed_bn,
                unseen_bn=unseen_bn,
                target_bn=target_bn,
                aux_60d_bn=(aux_60d_bn if aux_60d_bn is not None else torch.zeros_like(target_bn)),
                full_window=(full_window if full_window is not None else torch.zeros_like(first_observed)),
                first_observed=first_observed,
                main_loss_fn=main_loss_fn,
                main_aux_loss_fn=aux_loss_fn,
                unseen_next_loss_fn=unseen_next_loss_fn,
                unseen_60d_loss_fn=unseen_60d_loss_fn,
                unseen_head_weight=unseen_head_weight,
                separated_main_targets=separated_main,
                sample_weight=sample_weight,
                static_shapes=True,
                valid_batch_mask=pos_valid_mask,
                is_negative_date=None,
                include_all_negative_in_unseen=False,
                unseen_zero_target_bce_mask=False,
                main_seen_only_mask=(separated_main and option_a),
            )
            loss = loss_dict["loss"]
            assert loss is not None

            if use_prm_decoupled:
                assert esmm_cond_main_logits is not None
                prm_loss_1d_dict = compute_wave2_weighted_separated_losses(
                    main_logits=esmm_cond_main_logits,
                    main_aux_60d_logits=None,
                    gen_unseen_logits=esmm_cond_unseen_logits if option_a else None,
                    gen_unseen_aux_60d_logits=None,
                    allowed_bn=allowed_bn,
                    unseen_bn=unseen_bn,
                    target_bn=target_bn,
                    aux_60d_bn=torch.zeros_like(target_bn),
                    full_window=torch.zeros_like(first_observed),
                    first_observed=first_observed,
                    main_loss_fn=main_loss_fn,
                    main_aux_loss_fn=None,
                    unseen_next_loss_fn=unseen_next_loss_fn,
                    unseen_60d_loss_fn=None,
                    unseen_head_weight=unseen_head_weight,
                    separated_main_targets=separated_main,
                    sample_weight=sample_weight,
                    static_shapes=True,
                    valid_batch_mask=pos_valid_mask,
                    is_negative_date=None,
                    include_all_negative_in_unseen=False,
                    unseen_zero_target_bce_mask=False,
                    main_seen_only_mask=(separated_main and option_a),
                )
                assert prm_loss_1d_dict["loss"] is not None
                loss = loss + prm_loss_1d_dict["loss"]

            has_seen_1d = ((~unseen_bn.bool()) & allowed_bn.bool()).any(dim=-1)
            if float(esmm_order_bce_weight) > 0.0 and esmm_order_logits is not None:
                loss = loss + float(esmm_order_bce_weight) * esmm_order_bce_loss(
                    esmm_order_logits[:, 0].float(),
                    pos_mask_1d.float(),
                    ret_valid_mask & has_seen_1d,
                    sample_weight,
                )
            if float(esmm_unseen_gate_bce_weight) > 0.0 and esmm_any_unseen_logits is not None:
                has_unseen_1d = (target_bn.bool() & unseen_bn.bool() & allowed_bn.bool()).any(dim=-1)
                loss = loss + float(esmm_unseen_gate_bce_weight) * esmm_order_bce_loss(
                    esmm_any_unseen_logits[:, 0].float(),
                    has_unseen_1d.float(),
                    ret_valid_mask & pos_mask_1d & has_seen_1d,
                    sample_weight,
                )

            if esmm_joint_loss_fn is not None and out_logits is not None:
                allowed_1d = allowed_bn.bool()
                unseen_1d = unseen_bn.bool()
                target_1d = target_bn.bool()
                w_1d = (
                    torch.ones((allowed_1d.size(0),), dtype=torch.float32, device=allowed_1d.device)
                    if sample_weight is None
                    else sample_weight.to(device=allowed_1d.device, dtype=torch.float32)
                )
                w_ret_1d = torch.where(ret_valid_mask, w_1d, torch.zeros_like(w_1d))
                if separated_main:
                    mask_jm_1d = allowed_1d & (~unseen_1d) & ret_valid_mask[:, None]
                    y_jm_1d = (target_1d & (~unseen_1d)).float() * mask_jm_1d.float()
                else:
                    mask_jm_1d = allowed_1d & ret_valid_mask[:, None]
                    y_jm_1d = target_1d.float() * mask_jm_1d.float()
                loss = loss + esmm_joint_loss_fn(
                    out_logits.float(),
                    y_jm_1d,
                    candidate_mask=mask_jm_1d,
                    sample_weight=w_ret_1d,
                )["loss"]
                if option_a and unseen_logits is not None:
                    mask_ju_1d = allowed_1d & unseen_1d & ret_valid_mask[:, None]
                    y_ju_1d = (target_1d & unseen_1d).float() * mask_ju_1d.float()
                    loss = loss + float(unseen_head_weight) * esmm_joint_loss_fn(
                        unseen_logits.float(),
                        y_ju_1d,
                        candidate_mask=mask_ju_1d,
                        sample_weight=w_ret_1d,
                    )["loss"]
        else:
            base_main_1d = prm_base_main_logits if use_prm_decoupled else out_logits
            base_unseen_1d = (
                (prm_base_unseen_logits if use_prm_decoupled else unseen_logits)
                if option_a
                else None
            )
            assert base_main_1d is not None
            loss_dict = compute_wave2_weighted_separated_losses(
                main_logits=base_main_1d,
                main_aux_60d_logits=(aux_60d_logits if (aux_60d_logits is not None and aux_60d_bn is not None) else None),
                gen_unseen_logits=base_unseen_1d,
                gen_unseen_aux_60d_logits=(
                    unseen_aux_60d_logits
                    if (option_a and unseen_aux_60d_logits is not None and aux_60d_bn is not None)
                    else None
                ),
                allowed_bn=allowed_bn,
                unseen_bn=unseen_bn,
                target_bn=target_bn,
                aux_60d_bn=(aux_60d_bn if aux_60d_bn is not None else torch.zeros_like(target_bn)),
                full_window=(full_window if full_window is not None else torch.zeros_like(first_observed)),
                first_observed=first_observed,
                main_loss_fn=main_loss_fn,
                main_aux_loss_fn=aux_loss_fn,
                unseen_next_loss_fn=unseen_next_loss_fn,
                unseen_60d_loss_fn=unseen_60d_loss_fn,
                unseen_head_weight=unseen_head_weight,
                separated_main_targets=separated_main,
                sample_weight=sample_weight,
                static_shapes=use_static_loss,
                valid_batch_mask=valid_batch_mask,
                is_negative_date=is_negative_date,
                include_all_negative_in_unseen=True,
                unseen_zero_target_bce_mask=use_opt_a_zero_mask,
            )
            loss = loss_dict["loss"]
            assert loss is not None
            if use_prm_decoupled:
                assert out_logits is not None
                prm_loss_1d_dict = compute_wave2_weighted_separated_losses(
                    main_logits=out_logits,
                    main_aux_60d_logits=None,
                    gen_unseen_logits=unseen_logits if option_a else None,
                    gen_unseen_aux_60d_logits=None,
                    allowed_bn=allowed_bn,
                    unseen_bn=unseen_bn,
                    target_bn=target_bn,
                    aux_60d_bn=torch.zeros_like(target_bn),
                    full_window=torch.zeros_like(first_observed),
                    first_observed=first_observed,
                    main_loss_fn=main_loss_fn,
                    main_aux_loss_fn=None,
                    unseen_next_loss_fn=unseen_next_loss_fn,
                    unseen_60d_loss_fn=None,
                    unseen_head_weight=unseen_head_weight,
                    separated_main_targets=separated_main,
                    sample_weight=sample_weight,
                    static_shapes=use_static_loss,
                    valid_batch_mask=valid_batch_mask,
                    is_negative_date=is_negative_date,
                    include_all_negative_in_unseen=True,
                    unseen_zero_target_bce_mask=use_opt_a_zero_mask,
                )
                assert prm_loss_1d_dict["loss"] is not None
                loss = loss + prm_loss_1d_dict["loss"]

        if mh_item_targets is not None and mh_item_valid is not None and item_horizon_loss_fn is not None:
            esmm_h_gate_sw: Optional[torch.Tensor] = None
            if use_esmm and eff_train_neg_keep_rate is not None:
                w_base_mh = (
                    sample_weight.to(device=allowed_bn.device, dtype=torch.float32)
                    if sample_weight is not None
                    else torch.ones((allowed_bn.size(0),), dtype=torch.float32, device=allowed_bn.device)
                )
                is_pos_1d = ~is_negative_date.bool()
                esmm_h_gate_sw = w_base_mh * torch.where(is_pos_1d, eff_train_neg_keep_rate, 1.0)
            base_mh_main = (
                prm_base_main_horizon_logits
                if (use_prm_decoupled and not use_esmm)
                else item_horizon_logits
            )
            base_mh_unseen = (
                (
                    prm_base_unseen_horizon_logits
                    if (use_prm_decoupled and not use_esmm)
                    else unseen_item_horizon_logits
                )
                if option_a
                else None
            )
            base_esmm_cond_mh_main = (
                (prm_base_main_horizon_logits if use_prm_decoupled else esmm_cond_item_horizon_logits)
                if use_esmm
                else None
            )
            base_esmm_cond_mh_unseen = (
                (prm_base_unseen_horizon_logits if use_prm_decoupled else esmm_cond_unseen_item_horizon_logits)
                if (use_esmm and option_a)
                else None
            )
            mh_item_loss = compute_multi_horizon_item_losses(
                main_horizon_logits=base_mh_main,
                unseen_horizon_logits=base_mh_unseen,
                item_targets=mh_item_targets,
                item_valid=mh_item_valid,
                allowed_bn=allowed_bn,
                unseen_bn=unseen_bn,
                first_observed=first_observed,
                horizon_loss_fn=item_horizon_loss_fn,
                unseen_horizon_loss_fn=unseen_item_horizon_loss_fn,
                sample_weight=sample_weight,
                valid_batch_mask=valid_batch_mask,
                separated_main_targets=separated_main,
                unseen_head_weight=unseen_head_weight,
                esmm_order_future_logits=(
                    esmm_order_logits[:, 1:] if (use_esmm and esmm_order_logits is not None) else None
                ),
                esmm_any_unseen_future_logits=(
                    esmm_any_unseen_logits[:, 1:] if (use_esmm and esmm_any_unseen_logits is not None) else None
                ),
                esmm_cond_main_horizon_logits=base_esmm_cond_mh_main,
                esmm_cond_unseen_horizon_logits=base_esmm_cond_mh_unseen,
                esmm_horizon_joint_loss_fn=esmm_horizon_joint_loss_fn if use_esmm else None,
                esmm_horizon_order_bce_weight=(eff_esmm_h_ord_ws if use_esmm else 0.0),
                esmm_horizon_unseen_gate_bce_weight=(eff_esmm_h_un_ws if use_esmm else 0.0),
                esmm_horizon_gate_sample_weight=esmm_h_gate_sw,
                esmm_horizon_order_mean_weights=esmm_h_order_mean_ws,
                esmm_horizon_unseen_gate_mean_weights=esmm_h_unseen_gate_mean_ws,
            )
            loss = loss + mh_item_loss
            if use_prm_decoupled:
                prm_mh_item_loss = compute_multi_horizon_item_losses(
                    main_horizon_logits=(None if use_esmm else item_horizon_logits),
                    unseen_horizon_logits=(
                        None if use_esmm else (unseen_item_horizon_logits if option_a else None)
                    ),
                    item_targets=mh_item_targets,
                    item_valid=mh_item_valid,
                    allowed_bn=allowed_bn,
                    unseen_bn=unseen_bn,
                    first_observed=first_observed,
                    horizon_loss_fn=item_horizon_loss_fn,
                    unseen_horizon_loss_fn=unseen_item_horizon_loss_fn,
                    sample_weight=sample_weight,
                    valid_batch_mask=valid_batch_mask,
                    separated_main_targets=separated_main,
                    unseen_head_weight=unseen_head_weight,
                    esmm_order_future_logits=(
                        esmm_order_logits[:, 1:].detach() if (use_esmm and esmm_order_logits is not None) else None
                    ),
                    esmm_any_unseen_future_logits=None,
                    esmm_cond_main_horizon_logits=(esmm_cond_item_horizon_logits if use_esmm else None),
                    esmm_cond_unseen_horizon_logits=(
                        esmm_cond_unseen_item_horizon_logits if (use_esmm and option_a) else None
                    ),
                    esmm_horizon_joint_loss_fn=None,
                    esmm_horizon_order_bce_weight=0.0,
                    esmm_horizon_unseen_gate_bce_weight=0.0,
                )
                loss = loss + prm_mh_item_loss

        return loss, loss_dict["main_loss"], loss_dict["option_a_loss"]

    compiled_loss_active = False
    step_loss_fn: Any = _compute_step_loss_core
    if compiled_active and on_cuda and hasattr(torch, "compile"):
        try:
            step_loss_fn = torch.compile(_compute_step_loss_core, mode=eff_compile_mode, dynamic=False)
            compiled_loss_active = True
        except Exception as exc:
            print(f"[v2-neg-train] compiled loss unavailable ({type(exc).__name__}: {exc}); using eager loss.", flush=True)
            step_loss_fn = _compute_step_loss_core

    gpu_stage_str = (
        f"gpu_train={gpu_train_store.mode}({gpu_train_store.vram_gib:.1f}GiB,{gpu_train_store.stage_seconds:.1f}s)"
        if gpu_train_store is not None
        else "gpu_train=off"
    )
    gpu_val_str = "gpu_val=on" if (va_pos_gpu_store is not None and va_neg_gpu_store is not None) else "gpu_val=off"
    gpu_hw_str = (
        f" | gpu={gpu_prof.name}({gpu_prof.total_vram_gib:.0f}GiB,sm_{gpu_prof.sm_major}{gpu_prof.sm_minor},"
        f"5span_eval_cap={gpu_prof.recommended_5span_eval_cap},{gpu_stage_str},{gpu_val_str},compile_loss={compiled_loss_active})"
        if on_cuda
        else ""
    )

    print(
        f"\n[v2-neg-train] {run_name}: opt={optimizer_cfg} | train_pos={n_pos:,} + train_neg={n_neg:,} | "
        f"val_pos={len(va_pos_meta['customer_ids']):,} + val_neg={len(neg_va_meta['customer_ids']):,} | "
        f"due_delta_feats={use_due} (cand={model.num_candidate_features}, cust={model.num_customer_features}, cust_mlp={model.num_cust_mlp_features}) | "
        f"pw={pos_weight}, bce_w={bce_weight}({bce_reduction}), lw={listwise_weight}({listwise_mode}), "
        f"optA_lw={eff_opt_a_lw}, aux60={model.aux_60d_enabled}, cust_cycle={use_cust_cycle}, "
        f"cfp_w={confident_fp_weight}(g={confident_fp_gamma}), "
        f"mh_bce={list(eff_mh_bce_ws)}, mh_lw={list(eff_mh_lw_ws)}, esmm={use_esmm}, "
        f"span_repl={use_span_repl}, top32_prm={bool(getattr(model, 'top32_prm_reranker', False))}, "
        f"hist_bias={bool(getattr(model, 'self_attn_hist_bias', False))}, "
        f"prm_dec={use_prm_decoupled}, prm_tgrad={bool(getattr(model, 'prm_tower_grad', False))}"
        + (
            f" | esmm_ws(ord={esmm_order_bce_weight},un_gate={esmm_unseen_gate_bce_weight},jnt={esmm_joint_bce_weight},"
            f"h_ord={list(eff_esmm_h_ord_ws)},h_un={list(eff_esmm_h_un_ws)},h_jnt={list(eff_esmm_h_jnt_ws)})"
            if use_esmm
            else ""
        )
        + f", neg_bce_mult={neg_date_bce_multiplier}, "
        f"optA_zero_unseen_w={opt_a_zero_unseen_w}, repeat_rich_44={use_rr44}, "
        f"init_bias={init_output_bias}, recency_hl={recency_half_life_days}, dev={dev}, bf16={use_bf16}, "
        f"compile={compiled_active}({eff_compile_mode}), workers={eff_workers}, prefetch={eff_prefetch}{gpu_hw_str}",
        flush=True,
    )

    best_cal_key = (float("inf"), float("inf"), float("-inf"))
    best_ndcg_key = (-1.0, -1, -1.0)
    best_disc_key = (-1, -1.0, -1.0)
    epoch_history: List[Dict[str, Any]] = []
    t_train = time.perf_counter()

    def _build_cpu_batch(raw_global_idx: np.ndarray):
        g_idx = raw_global_idx
        real_b = len(g_idx)
        vbm_cpu: Optional[torch.Tensor] = None
        if pad_tail_batch:
            if len(g_idx) < int(batch_size):
                g_idx, real_b = _pad_global_indices_for_tpu(g_idx, int(batch_size))
                vbm_cpu = torch.cat(
                    [
                        torch.ones(real_b, dtype=torch.bool),
                        torch.zeros(int(batch_size) - real_b, dtype=torch.bool),
                    ]
                )
            else:
                # Always pass a static (batch_size,) mask tensor on TPU & compiled CUDA to avoid 2nd graph compile on tail batch.
                vbm_cpu = torch.ones(len(g_idx), dtype=torch.bool)
        inp_cpu, meta_cpu = build_mixed_wave2_batch(
            global_indices=g_idx,
            pos_meta=tr_pos_meta,
            neg_meta=neg_tr_meta,
            pos_cand38_mm=tr_pos_cand38_mm,
            pos_extra5_mm=tr_pos_extra5_mm,
            neg_cand38_mm=neg_tr_cand38_mm,
            neg_extra5_mm=neg_tr_extra5_mm,
            dev=dev,
            pos_item_timing2_mm=tr_pos_item_timing2_mm,
            neg_item_timing2_mm=neg_tr_item_timing2_mm,
            pos_cust_timing4=tr_pos_cust_timing4,
            pos_item_last10_mm=tr_pos_item_last10_mm,
            neg_item_last10_mm=neg_tr_item_last10_mm,
            pos_cust_extra3=tr_pos_cust_extra3,
            neg_cust_extra3=neg_tr_cust_extra3,
            include_due_delta_features=use_due,
            use_replenishment_timing_43=use_t43,
            use_repeat_rich_44=use_rr44,
            product_prior_median_gap_days=prod_gap_prior,
            product_prior_std_gap_days=prod_std_prior,
            fallback_cust_median_gap_days=fallback_cust_gap,
            fallback_cust_std_gap_days=fallback_cust_std,
            pos_sample_weights=pos_sample_weights,
            neg_sample_weights=neg_sample_weights,
            pin_memory=on_cuda,
            transfer_to_device=False,
            cand_dtype=cand_transfer_dtype,
        )
        mh_cpu = (
            materialize_mixed_multi_horizon_batch(
                global_indices=g_idx,
                n_pos=n_pos,
                pos_mh=multi_horizon_data["pos_train"],
                neg_mh=multi_horizon_data["neg_train"],
                n_bn=n_bn_total,
                dev=dev,
                pin_memory=on_cuda,
                transfer_to_device=False,
            )
            if has_mh_train
            else None
        )
        span_cpu = (
            materialize_mixed_span_batch(
                global_indices=g_idx,
                n_pos=n_pos,
                pos_span=span_replenishment_data["pos_train"],
                neg_span=span_replenishment_data["neg_train"],
                n_bn=n_bn_total,
                dev=dev,
                pin_memory=on_cuda,
                transfer_to_device=False,
            )
            if (use_span_repl and span_replenishment_data is not None)
            else None
        )
        return g_idx, real_b, vbm_cpu, inp_cpu, meta_cpu, mh_cpu, span_cpu

    for ep in range(1, int(epochs) + 1):
        ep_t0 = time.perf_counter()
        if on_cuda:
            torch.cuda.reset_peak_memory_stats(dev)
        model.train()
        train_rows = 0
        optimizer_steps = 0
        losses, main_losses, opt_a_losses = [], [], []
        dev_loss_sum = torch.zeros((), dtype=torch.float32, device=dev) if use_device_accum else None
        dev_main_loss_sum = torch.zeros((), dtype=torch.float32, device=dev) if use_device_accum else None
        dev_opt_a_loss_sum = torch.zeros((), dtype=torch.float32, device=dev) if use_device_accum else None
        dev_nonfinite = torch.zeros((), dtype=torch.bool, device=dev) if on_cuda else None
        dev_steps = 0
        dev_main_steps = 0
        dev_opt_a_steps = 0

        batch_iter = (
            iter_paired_pos_neg_indices(tr_pos_meta["customer_ids"], neg_tr_meta["customer_ids"], batch_size, gen)
            if use_cust_cycle
            else iter_mixed_pos_neg_indices(n_pos, n_neg, batch_size, gen)
        )
        def _iter_dev_batches():
            if gpu_train_store is not None:
                yield from gpu_train_store.iter_epoch_batches(
                    batch_iter,
                    batch_size=int(batch_size),
                    pad_tail_batch=pad_tail_batch,
                    pad_fn=_pad_global_indices_for_tpu,
                    num_workers=eff_workers,
                    prefetch=eff_prefetch,
                )
                return
            for _raw_idx, (g_idx, real_b_i, vbm_cpu, inp_cpu, meta_cpu, mh_cpu, span_cpu) in _iter_prefetched_batches(
                batch_iter,
                _build_cpu_batch,
                num_workers=eff_workers,
                prefetch=eff_prefetch,
            ):
                vbm_dev = vbm_cpu.to(dev, non_blocking=on_cuda) if vbm_cpu is not None else None
                inp_dev, meta_dev = move_mixed_batch_to_device(inp_cpu, meta_cpu, dev, non_blocking=on_cuda)
                if span_cpu is not None:
                    inp_dev["cust_span_feats"] = span_cpu["cust_span_feats"].to(dev, non_blocking=on_cuda)
                    inp_dev["item_repl_params"] = span_cpu["item_repl_params"].to(dev, non_blocking=on_cuda)
                mh_dev = (
                    move_multi_horizon_batch_to_device(mh_cpu, dev, non_blocking=on_cuda)
                    if mh_cpu is not None
                    else None
                )
                yield g_idx, real_b_i, vbm_dev, inp_dev, meta_dev, mh_dev

        for global_idx, real_b, valid_batch_mask, inp, meta_b, mh_b in _iter_dev_batches():
            train_rows += real_b
            optimizer_steps += 1
            opt.zero_grad(set_to_none=True)

            with wave2_autocast_context(dev, use_bf16):
                res = train_model(**inp, prod_inputs=prod_inputs_dev, train_bn_limit=n_train_bn, return_aux=True)

            loss, step_main_loss, step_opt_a_loss = step_loss_fn(
                res["output"].logits if res["output"] is not None else None,
                res.get("aux_60d_logits"),
                res.get("unseen_logits"),
                res.get("unseen_aux_60d_logits"),
                res.get("esmm_cond_main_logits"),
                res.get("esmm_cond_unseen_logits"),
                res.get("esmm_order_logits"),
                res.get("esmm_any_unseen_logits"),
                res.get("item_horizon_logits"),
                res.get("unseen_item_horizon_logits"),
                res.get("esmm_cond_item_horizon_logits"),
                res.get("esmm_cond_unseen_item_horizon_logits"),
                res.get("prm_base_main_logits"),
                res.get("prm_base_unseen_logits"),
                res.get("prm_base_main_horizon_logits"),
                res.get("prm_base_unseen_horizon_logits"),
                meta_b["allowed_bn"],
                meta_b["unseen_bn"],
                meta_b["target_bn"],
                meta_b["aux_60d_bn"],
                meta_b["full_window"],
                meta_b["first_observed"],
                meta_b["is_negative_date"],
                meta_b["sample_weight"],
                valid_batch_mask,
                mh_b["mh_item_targets"] if mh_b is not None else None,
                mh_b["mh_item_valid"] if mh_b is not None else None,
            )
            if mh_b is not None and use_cust_cycle and res.get("cust_cycle_logits") is not None and all_tr_cust_group_ids is not None:
                gids_np = all_tr_cust_group_ids[global_idx].copy()
                if valid_batch_mask is not None:
                    gids_np[real_b:] = -1
                gids_t = torch.from_numpy(gids_np).to(dev, non_blocking=on_cuda)
                c_valid = mh_b["mh_cust_valid"]
                if valid_batch_mask is not None:
                    c_valid = c_valid & valid_batch_mask[:, None]
                cyc_out = customer_cycle_loss(
                    res["cust_cycle_logits"],
                    mh_b["mh_cust_targets"],
                    c_valid,
                    gids_t,
                    sample_weight=meta_b["sample_weight"],
                    bce_weight=cust_cycle_bce_weight,
                    pairwise_weight=cust_cycle_pair_weight,
                )
                loss = loss + cyc_out["loss"]

            if use_device_accum:
                loss.backward()
                if isolated_clip_param_ids:
                    grad_norm = torch.nn.utils.clip_grad_norm_(backbone_clip_params, STAGE2_GRAD_CLIP_NORM)
                    ord_gn = (
                        torch.nn.utils.clip_grad_norm_(esmm_order_gate_params, STAGE2_GRAD_CLIP_NORM)
                        if esmm_order_gate_params
                        else None
                    )
                    un_gn = (
                        torch.nn.utils.clip_grad_norm_(esmm_unseen_gate_params, STAGE2_GRAD_CLIP_NORM)
                        if esmm_unseen_gate_params
                        else None
                    )
                    prm_gn = (
                        torch.nn.utils.clip_grad_norm_(prm_clip_params, STAGE2_GRAD_CLIP_NORM)
                        if prm_clip_params
                        else None
                    )
                else:
                    grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, STAGE2_GRAD_CLIP_NORM)
                    ord_gn = un_gn = prm_gn = None
                assert dev_loss_sum is not None
                # Accumulate scalar metrics BEFORE `tpu_optimizer_step` so they fuse into the same XLA step graph.
                dev_loss_sum = dev_loss_sum + loss.detach()
                dev_steps += 1
                if step_main_loss is not None:
                    assert dev_main_loss_sum is not None
                    dev_main_loss_sum = dev_main_loss_sum + step_main_loss.detach()
                    dev_main_steps += 1
                if step_opt_a_loss is not None:
                    assert dev_opt_a_loss_sum is not None
                    dev_opt_a_loss_sum = dev_opt_a_loss_sum + step_opt_a_loss.detach()
                    dev_opt_a_steps += 1
                if on_tpu:
                    tpu_optimizer_step(opt, dev)
                else:
                    opt.step()
                    assert dev_nonfinite is not None
                    nf_step = (~torch.isfinite(loss.detach())) | (~torch.isfinite(grad_norm.detach()))
                    if ord_gn is not None:
                        nf_step = nf_step | (~torch.isfinite(ord_gn.detach()))
                    if un_gn is not None:
                        nf_step = nf_step | (~torch.isfinite(un_gn.detach()))
                    if prm_gn is not None:
                        nf_step = nf_step | (~torch.isfinite(prm_gn.detach()))
                    dev_nonfinite = dev_nonfinite | nf_step
                # Periodic non-finite guard on CUDA (every 500 steps -> ~4 syncs/epoch instead of ~10,000+)
                if on_cuda and dev_nonfinite is not None and (dev_steps % 500 == 0):
                    if bool(dev_nonfinite.item()):
                        raise FloatingPointError(f"Non-finite loss or grad_norm detected at epoch {ep} step {dev_steps}.")
            else:
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"Non-finite loss at epoch {ep}: {loss.item()}")
                loss.backward()
                if isolated_clip_param_ids:
                    grad_norm = torch.nn.utils.clip_grad_norm_(backbone_clip_params, STAGE2_GRAD_CLIP_NORM)
                    ok_gn = bool(torch.isfinite(grad_norm))
                    if esmm_order_gate_params:
                        ok_gn = ok_gn and bool(
                            torch.isfinite(torch.nn.utils.clip_grad_norm_(esmm_order_gate_params, STAGE2_GRAD_CLIP_NORM))
                        )
                    if esmm_unseen_gate_params:
                        ok_gn = ok_gn and bool(
                            torch.isfinite(torch.nn.utils.clip_grad_norm_(esmm_unseen_gate_params, STAGE2_GRAD_CLIP_NORM))
                        )
                    if prm_clip_params:
                        ok_gn = ok_gn and bool(
                            torch.isfinite(torch.nn.utils.clip_grad_norm_(prm_clip_params, STAGE2_GRAD_CLIP_NORM))
                        )
                    if not ok_gn:
                        raise FloatingPointError(f"Non-finite grad_norm at epoch {ep}")
                else:
                    grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, STAGE2_GRAD_CLIP_NORM)
                    if not bool(torch.isfinite(grad_norm)):
                        raise FloatingPointError(f"Non-finite grad_norm at epoch {ep}: {grad_norm}")
                opt.step()
                losses.append(float(loss.detach().cpu()))
                if step_main_loss is not None:
                    main_losses.append(float(step_main_loss.detach().cpu()))
                if step_opt_a_loss is not None:
                    opt_a_losses.append(float(step_opt_a_loss.detach().cpu()))

        if use_device_accum and dev_steps > 0:
            assert dev_loss_sum is not None
            if on_tpu:
                tpu_mark_step(dev)
            elif dev_nonfinite is not None and bool(dev_nonfinite.item()):
                raise FloatingPointError(f"Non-finite loss or grad_norm detected at epoch {ep}.")
            mean_ep_loss = float(dev_loss_sum.cpu().item()) / dev_steps
            if not math.isfinite(mean_ep_loss):
                raise FloatingPointError(f"Non-finite epoch loss detected at epoch {ep}: {mean_ep_loss}")
            losses = [mean_ep_loss]
            if dev_main_steps > 0:
                assert dev_main_loss_sum is not None
                main_losses = [float(dev_main_loss_sum.cpu().item()) / dev_main_steps]
            if dev_opt_a_steps > 0:
                assert dev_opt_a_loss_sum is not None
                opt_a_losses = [float(dev_opt_a_loss_sum.cpu().item()) / dev_opt_a_steps]
        sch.step()

        # The epoch-end loss read above drains accelerator training work before timing validation.
        train_finished = time.perf_counter()
        cuda_train_peak_bytes = torch.cuda.max_memory_allocated(dev) if on_cuda else None
        scored = score_combined_pos_neg_validation(
            model,
            va_pos_meta=va_pos_meta,
            va_neg_meta=neg_va_meta,
            va_pos_cand38_mm=va_pos_cand38_mm,
            va_pos_extra5_mm=va_pos_extra5_mm,
            va_neg_cand38_mm=neg_va_cand38_mm,
            va_neg_extra5_mm=neg_va_extra5_mm,
            prod_inputs_dev=prod_inputs_dev,
            dev=dev,
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
            va_pos_item_timing2_mm=va_pos_item_timing2_mm,
            va_neg_item_timing2_mm=neg_va_item_timing2_mm,
            va_pos_cust_timing4=va_pos_cust_timing4,
            va_pos_item_last10_mm=va_pos_item_last10_mm,
            va_neg_item_last10_mm=neg_va_item_last10_mm,
            va_pos_cust_extra3=va_pos_cust_extra3,
            va_neg_cust_extra3=neg_va_cust_extra3,
            include_due_delta_features=use_due,
            use_replenishment_timing_43=use_t43,
            use_repeat_rich_44=use_rr44,
            product_prior_median_gap_days=prod_gap_prior,
            product_prior_std_gap_days=prod_std_prior,
            fallback_cust_median_gap_days=fallback_cust_gap,
            fallback_cust_std_gap_days=fallback_cust_std,
            amp=amp,
            va_pos_span=(span_replenishment_data["pos_val"] if (use_span_repl and span_replenishment_data is not None) else None),
            va_neg_span=(span_replenishment_data["neg_val"] if (use_span_repl and span_replenishment_data is not None) else None),
            va_pos_gpu_store=va_pos_gpu_store,
            va_neg_gpu_store=va_neg_gpu_store,
        )
        validation_forward_finished = time.perf_counter()
        ev = evaluate_pos_neg_scored(
            scored,
            va_pos_meta=va_pos_meta,
            compute_item_auc=compute_item_auc_per_epoch,
            include_extra_prob_metrics=False,
        )

        raw_cm = ev["raw_combined"]["confident_prediction_metrics"]
        sel_block = ev.get("oof_prob_calibrated", ev["raw_combined"])
        sel_cm = sel_block["confident_prediction_metrics"]
        pos_bench = ev["positive_only_benchmark"]
        pos_rank_block = pos_bench.get("oof_ranking_affine", pos_bench["main_only"])
        sel_rank = pos_rank_block["bn_metrics"]

        cal_key = (
            float(sel_cm["bce_all"]),
            float(sel_cm["noisy_or_date_nll_neg_dates"]),
            -float(sel_rank["bn_ndcg@10"]),
        )
        nk = (float(sel_rank["bn_ndcg@10"]), int(sel_rank["true_new_bn_hits@10"]), float(sel_rank["bn_recall@10"]))
        dk = (int(sel_rank["true_new_bn_hits@10"]), float(sel_rank["bn_ndcg@10"]), float(sel_rank["bn_recall@10"]))
        checkpoint_names = []
        if cal_key < best_cal_key:
            best_cal_key = cal_key
            checkpoint_names.append("best_calibrated.pt")
        if nk > best_ndcg_key:
            best_ndcg_key = nk
            checkpoint_names.append("best_ndcg.pt")
        if dk > best_disc_key:
            best_disc_key = dk
            checkpoint_names.append("best_discovery.pt")
        if checkpoint_names:
            inf_state = {k: v.detach().cpu() for k, v in strip_wave2b_training_aux(model.state_dict()).items()}
            gap_priors_payload: Optional[Dict[str, Any]] = None
            if prod_gap_prior is not None:
                gap_priors_payload = {
                    "global_cust_median_gap_days": fallback_cust_gap,
                    "global_cust_std_gap_days": fallback_cust_std,
                    "product_median_gap_days": prod_gap_prior,
                    "product_std_gap_days": prod_std_prior,
                }
                if gap_priors is not None:
                    for name in ("cust_log_std_prior", "item_log_std_prior"):
                        if name in gap_priors:
                            gap_priors_payload[name] = float(gap_priors[name])
            ckpt_payload = {
                "epoch": ep,
                "model_cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in model_cfg.items()},
                "gap_priors": gap_priors_payload,
                "train_neg_keep_rate": eff_train_neg_keep_rate,
                "bayes_logit_shift_1d": bayes_logit_shift_1d,
                "metrics": ev,
                "model_state_dict": inf_state,
            }
            for name in checkpoint_names:
                atomic_torch_save(ckpt_payload, out_dir / name)

        cohorts = pos_rank_block.get("cohorts") or {}
        ret_new_10 = int((cohorts.get("returning") or {}).get("true_new_bn_hits@10", 0))
        fo_new_10 = int((cohorts.get("first_observed") or {}).get("true_new_bn_hits@10", 0))
        pu_block = ev.get("pure_unseen_positive_dates") or {}
        pu_ov = pu_block.get("overall") or {}
        pu_ret = pu_block.get("returning") or {}
        pu_10 = int(pu_ov.get("pure_unseen_hits@10", 0))
        pu_ret_10 = int(pu_ret.get("pure_unseen_hits@10", 0))
        pu_25 = int(pu_ov.get("pure_unseen_hits@25", 0))
        platt_fit = ((sel_block.get("platt_oof_calibration") or {}).get("deployment_full_fit")) or {}
        platt_b_rep = platt_fit.get("b_repeat")
        platt_b_un = platt_fit.get("b_unseen")
        platt_b_ord = platt_fit.get("b_order")
        platt_b_ug = platt_fit.get("b_unseen_gate")
        gate_m = ev.get("esmm_order_gate_metrics") or {}
        gate_roc = gate_m.get("date_roc_auc")
        gate_bce = gate_m.get("date_bce")

        epoch_measured = time.perf_counter()
        timings = {
            "train_seconds": train_finished - ep_t0,
            "validation_forward_seconds": validation_forward_finished - train_finished,
            "validation_metrics_and_checkpoint_seconds": epoch_measured - validation_forward_finished,
            "epoch_seconds": epoch_measured - ep_t0,
        }
        ep_rec = {
            "epoch": ep,
            "train_rows": train_rows,
            "optimizer_steps": optimizer_steps,
            "cuda_train_peak_bytes": cuda_train_peak_bytes,
            "timings": timings,
            "loss": float(np.mean(losses)) if losses else 0.0,
            "main_loss": float(np.mean(main_losses)) if main_losses else 0.0,
            "option_a_loss": float(np.mean(opt_a_losses)) if opt_a_losses else 0.0,
            "pos_bn_recall@10": float(sel_rank["bn_recall@10"]),
            "pos_bn_ndcg@10": float(sel_rank["bn_ndcg@10"]),
            "pos_new_hits@10": int(sel_rank["true_new_bn_hits@10"]),
            "pos_new_ret_hits@10": ret_new_10,
            "pos_new_fo_hits@10": fo_new_10,
            "pure_unseen_hits@10": pu_10,
            "pure_unseen_ret_hits@10": pu_ret_10,
            "pure_unseen_hits@25": pu_25,
            "raw_bce_all": float(raw_cm["bce_all"]),
            "raw_bce_neg_dates": float(raw_cm["bce_neg_dates"]),
            "raw_noisy_or_neg_dates": float(raw_cm["noisy_or_date_nll_neg_dates"]),
            "raw_far@0.5": float(raw_cm["neg_date_false_alarm_rate@0.5"]),
            "raw_far@0.8": float(raw_cm["neg_date_false_alarm_rate@0.8"]),
            "raw_cfp_count@0.8": int(raw_cm["confident_fp_count@0.8"]),
            "cal_bce_all": float(sel_cm["bce_all"]),
            "cal_brier_all": float(sel_cm["brier_all"]),
            "cal_noisy_or_neg_dates": float(sel_cm["noisy_or_date_nll_neg_dates"]),
            "cal_far@0.5": float(sel_cm["neg_date_false_alarm_rate@0.5"]),
            "cal_far@0.8": float(sel_cm["neg_date_false_alarm_rate@0.8"]),
            "cal_ece_15": float(sel_cm["ece_15"]),
            "cal_oce_15": float(sel_cm["overconfidence_error_15"]),
            "cal_date_roc_auc_any_buy": sel_cm["date_buy_roc_auc_any_buy"],
            "cal_date_roc_auc_max_prob": sel_cm["date_buy_roc_auc_max_prob"],
            "esmm_gate_roc_auc": None if gate_roc is None else float(gate_roc),
            "esmm_gate_bce": None if gate_bce is None else float(gate_bce),
            "platt_b_repeat": None if platt_b_rep is None else float(platt_b_rep),
            "platt_b_unseen": None if platt_b_un is None else float(platt_b_un),
            "platt_b_order": None if platt_b_ord is None else float(platt_b_ord),
            "platt_b_unseen_gate": None if platt_b_ug is None else float(platt_b_ug),
        }
        epoch_history.append(ep_rec)
        if platt_b_ord is not None:
            platt_str = f"GatePlatt(b_ord={platt_b_ord:+.2f}" + (
                f" b_ug={platt_b_ug:+.2f})" if platt_b_ug is not None else ")"
            )
        elif platt_b_rep is not None and platt_b_un is not None:
            platt_str = f"Platt(b_rep={platt_b_rep:+.2f} b_un={platt_b_un:+.2f})"
        else:
            platt_str = "Platt=n/a"
        opt_a_loss_str = f"{ep_rec['option_a_loss']:.3f}" if opt_a_losses else "n/a"
        date_roc_str = (
            f"{ep_rec['cal_date_roc_auc_any_buy']:.4f}"
            if ep_rec["cal_date_roc_auc_any_buy"] is not None
            else "n/a"
        )
        maxp_roc_str = (
            f"{ep_rec['cal_date_roc_auc_max_prob']:.4f}"
            if ep_rec["cal_date_roc_auc_max_prob"] is not None
            else "n/a"
        )
        gate_str = (
            f" GateROC={gate_roc:.4f} GateBCE={gate_bce:.4f}"
            if (gate_roc is not None and gate_bce is not None)
            else ""
        )
        print(
            f"[v2-neg:{run_name}] ep={ep:02d}/{epochs} "
            f"loss={ep_rec['loss']:.4f} (main={ep_rec['main_loss']:.3f} optA={opt_a_loss_str}) | "
            f"PosR@10={ep_rec['pos_bn_recall@10']:.4f} PosNDCG={ep_rec['pos_bn_ndcg@10']:.4f} "
            f"New@10={ep_rec['pos_new_hits@10']} (Ret={ret_new_10} FO={fo_new_10}) "
            f"PureU@10={pu_10} (Ret={pu_ret_10} @25={pu_25}) ({timings['epoch_seconds']:.1f}s)\n"
            f"  Time: train={timings['train_seconds']:.1f}s ({train_rows:,} rows / {optimizer_steps:,} steps), "
            f"val forward={timings['validation_forward_seconds']:.1f}s, "
            f"val metrics/checkpoint={timings['validation_metrics_and_checkpoint_seconds']:.1f}s\n"
            f"  Cal&Dates: RawNegBCE={ep_rec['raw_bce_neg_dates']:.5f} "
            f"RawNoisyOR_Neg={ep_rec['raw_noisy_or_neg_dates']:.3f} "
            f"RawFAR@0.5/0.8={ep_rec['raw_far@0.5']:.3f}/{ep_rec['raw_far@0.8']:.3f} | "
            f"CalBCE={ep_rec['cal_bce_all']:.5f} "
            f"DateROC={date_roc_str} MaxP_ROC={maxp_roc_str}{gate_str} | {platt_str}",
            flush=True,
        )

    # Free training VRAM store before final evaluation & calendar calibration so full VRAM is available.
    if gpu_train_store is not None:
        del gpu_train_store
        gpu_train_store = None
        gc.collect()
        if on_cuda:
            torch.cuda.empty_cache()

    final_eval_started = time.perf_counter()
    for stale_npz in out_dir.glob("predictions_*.npz"):
        stale_npz.unlink(missing_ok=True)
    final_evals: Dict[str, Any] = {}
    eval_by_ckpt_sha: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    for sel_name, fname in (
        ("calibrated", "best_calibrated.pt"),
        ("ndcg", "best_ndcg.pt"),
        ("discovery", "best_discovery.pt"),
    ):
        ckpt_path = out_dir / fname
        ckpt_sha = file_digest(ckpt_path)
        if ckpt_sha in eval_by_ckpt_sha:
            prev_sel, prev_ev = eval_by_ckpt_sha[ckpt_sha]
            print(
                f"[v2-neg:{run_name}] Reusing identical checkpoint eval for {sel_name} == {prev_sel} (sha256={ckpt_sha[:12]}...)",
                flush=True,
            )
            for suffix in ("raw_pos.npz", "prob_cal_pos.npz", "ranking_oof_pos.npz"):
                src_npz = out_dir / f"predictions_{prev_sel}_{suffix}"
                dst_npz = out_dir / f"predictions_{sel_name}_{suffix}"
                if src_npz.is_file():
                    shutil.copy2(src_npz, dst_npz)
            final_evals[sel_name] = json.loads(json.dumps(prev_ev))
            continue
        t_sel = time.perf_counter()
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        eval_m = _make_wave2_model(shared_meta, model_cfg, training_aux=False, seed=seed, dev=dev)
        eval_m.load_state_dict(ck["model_state_dict"], strict=True)
        want_mh_eval = multi_horizon_data is not None and int(getattr(eval_m, "num_item_future_horizons", 0)) > 0
        scored = score_combined_pos_neg_validation(
            eval_m,
            va_pos_meta=va_pos_meta,
            va_neg_meta=neg_va_meta,
            va_pos_cand38_mm=va_pos_cand38_mm,
            va_pos_extra5_mm=va_pos_extra5_mm,
            va_neg_cand38_mm=neg_va_cand38_mm,
            va_neg_extra5_mm=neg_va_extra5_mm,
            prod_inputs_dev=prod_inputs_dev,
            dev=dev,
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
            va_pos_item_timing2_mm=va_pos_item_timing2_mm,
            va_neg_item_timing2_mm=neg_va_item_timing2_mm,
            va_pos_cust_timing4=va_pos_cust_timing4,
            va_pos_item_last10_mm=va_pos_item_last10_mm,
            va_neg_item_last10_mm=neg_va_item_last10_mm,
            va_pos_cust_extra3=va_pos_cust_extra3,
            va_neg_cust_extra3=neg_va_cust_extra3,
            include_due_delta_features=use_due,
            use_replenishment_timing_43=use_t43,
            use_repeat_rich_44=use_rr44,
            product_prior_median_gap_days=prod_gap_prior,
            product_prior_std_gap_days=prod_std_prior,
            fallback_cust_median_gap_days=fallback_cust_gap,
            fallback_cust_std_gap_days=fallback_cust_std,
            amp=amp,
            va_pos_mh=(multi_horizon_data["pos_val"] if want_mh_eval else None),
            va_neg_mh=(multi_horizon_data["neg_val"] if want_mh_eval else None),
            va_pos_span=(span_replenishment_data["pos_val"] if (use_span_repl and span_replenishment_data is not None) else None),
            va_neg_span=(span_replenishment_data["neg_val"] if (use_span_repl and span_replenishment_data is not None) else None),
            va_pos_gpu_store=va_pos_gpu_store,
            va_neg_gpu_store=va_neg_gpu_store,
        )
        ev_full = evaluate_pos_neg_scored(
            scored,
            va_pos_meta=va_pos_meta,
            compute_item_auc=True,
            save_prefix=out_dir / f"predictions_{sel_name}",
        )
        if calendar_bundle is not None:
            ev_full["returning_calendar_eval"] = evaluate_on_returning_calendar(
                eval_m,
                pos_scored=scored,
                va_pos_meta=va_pos_meta,
                calendar_bundle=calendar_bundle,
                prod_inputs_dev=prod_inputs_dev,
                dev=dev,
                batch_size=batch_size,
                eval_batch_size=eval_batch_size,
                include_due_delta_features=use_due,
                use_replenishment_timing_43=use_t43,
                use_repeat_rich_44=use_rr44,
                product_prior_median_gap_days=prod_gap_prior,
                product_prior_std_gap_days=prod_std_prior,
                fallback_cust_median_gap_days=fallback_cust_gap,
                fallback_cust_std_gap_days=fallback_cust_std,
                amp=amp,
                bayes_logit_shift_1d=bayes_logit_shift_1d,
            )
        if want_mh_eval and scored.get("item_horizon_metrics") is not None:
            ev_full["item_horizon_metrics"] = scored["item_horizon_metrics"]
        ev_full["epoch"] = int(ck["epoch"])
        final_evals[sel_name] = ev_full
        eval_by_ckpt_sha[ckpt_sha] = (sel_name, ev_full)
        print(
            f"[v2-neg:{run_name}] Final eval [{sel_name}] ep={ev_full['epoch']} done in {time.perf_counter() - t_sel:.1f}s",
            flush=True,
        )

    finished = time.perf_counter()
    summary = {
        "run_name": run_name,
        "dataset": "v2_full_with_negative_dates",
        "train_cutoff": str(TRAIN_CUTOFF_V2),
        "test_start": str(TEST_START_V2),
        "heldout_access": False,
        "seed": int(seed),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "eval_batch_size": (None if eval_batch_size is None else int(eval_batch_size)),
        "device": torch.cuda.get_device_name(dev) if on_cuda else str(dev),
        "tpu_accelerator_type": os.environ.get("TPU_ACCELERATOR_TYPE") if on_tpu else None,
        "eval_precision": ("bf16" if use_bf16 else "fp32"),
        "amp_requested": bool(amp),
        "optimizer_config": optimizer_cfg,
        "gap_priors_summary": (
            {
                "global_cust_median_gap_days": fallback_cust_gap,
                "global_item_median_gap_days": gap_priors.get("global_item_median_gap_days"),
                "stats": gap_priors.get("stats"),
            }
            if gap_priors is not None
            else {"global_cust_median_gap_days": fallback_cust_gap}
        ),
        "loss_config": {
            "pos_weight": float(pos_weight),
            "bce_weight": float(bce_weight),
            "bce_reduction": str(bce_reduction),
            "listwise_weight": float(listwise_weight),
            "opt_a_listwise_weight": float(eff_opt_a_lw),
            "listwise_mode": str(listwise_mode),
            "aux_60d_enabled": bool(model.aux_60d_enabled),
            "confident_fp_weight": float(confident_fp_weight),
            "confident_fp_gamma": float(confident_fp_gamma),
            "neg_date_bce_multiplier": float(neg_date_bce_multiplier),
            "opt_a_zero_unseen_bce_weight": float(opt_a_zero_unseen_w),
            "init_output_bias": None if init_output_bias is None else float(init_output_bias),
            "recency_half_life_days": recency_half_life_days,
            "recency_min_weight": float(recency_min_weight),
            "multi_horizon_cycles": multi_horizon_data is not None,
            "span_replenishment_enabled": bool(use_span_repl),
            "top32_prm_reranker": bool(getattr(model, "top32_prm_reranker", False)),
            "self_attn_hist_bias": bool(getattr(model, "self_attn_hist_bias", False)),
            "prm_decoupled": bool(getattr(model, "prm_decoupled", False)),
            "prm_tower_grad": bool(getattr(model, "prm_tower_grad", False)),
            "item_horizon_bce_weight": float(item_horizon_bce_weight),
            "item_horizon_listwise_weight": float(item_horizon_listwise_weight),
            "item_horizon_bce_weights": list(eff_mh_bce_ws),
            "item_horizon_listwise_weights": list(eff_mh_lw_ws),
            "esmm_order_gate": bool(use_esmm),
            "esmm_order_bce_weight": float(esmm_order_bce_weight) if use_esmm else 0.0,
            "esmm_unseen_gate_bce_weight": float(esmm_unseen_gate_bce_weight) if use_esmm else 0.0,
            "esmm_joint_bce_weight": float(esmm_joint_bce_weight) if use_esmm else 0.0,
            "esmm_horizon_order_bce_weight": float(esmm_horizon_order_bce_weight) if use_esmm else 0.0,
            "esmm_horizon_unseen_gate_bce_weight": float(esmm_horizon_unseen_gate_bce_weight) if use_esmm else 0.0,
            "esmm_horizon_joint_bce_weight": float(esmm_horizon_joint_bce_weight) if use_esmm else 0.0,
            "esmm_horizon_order_bce_weights": (list(eff_esmm_h_ord_ws) if use_esmm else []),
            "esmm_horizon_unseen_gate_bce_weights": (list(eff_esmm_h_un_ws) if use_esmm else []),
            "esmm_horizon_joint_bce_weights": (list(eff_esmm_h_jnt_ws) if use_esmm else []),
            "train_neg_keep_rate": eff_train_neg_keep_rate,
            "bayes_logit_shift_1d": bayes_logit_shift_1d,
            "cust_cycle_bce_weight": float(cust_cycle_bce_weight),
            "cust_cycle_pair_weight": float(cust_cycle_pair_weight),
        },
        "model_cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in model_cfg.items()},
        "split_counts": {
            "train_pos": n_pos,
            "train_neg": n_neg,
            "val_pos": len(va_pos_meta["customer_ids"]),
            "val_neg": len(neg_va_meta["customer_ids"]),
        },
        "training_seconds": finished - t_train,
        "final_evaluation_seconds": finished - final_eval_started,
        "epoch_history": epoch_history,
        "selections": final_evals,
        "checkpoint_sha256": {
            name: file_digest(out_dir / name)
            for name in ("best_calibrated.pt", "best_ndcg.pt", "best_discovery.pt")
        },
    }
    atomic_json(summary, out_dir / "result.json", overwrite=True)
    sync_outputs_to_dir(sync_dir, (out_dir,))
    del model, opt, sch, va_pos_gpu_store, va_neg_gpu_store
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "mps":
        torch.mps.empty_cache()
    return summary


def _infer_wave2_cfg_from_state(
    state: Mapping[str, torch.Tensor],
    base_cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    """Auto-detect legacy 42D/7D, 43D/8D, or 43D/11D feature dims, heads, memory depth, seq_len, & unseen head."""
    eff_cfg = dict(base_cfg)
    if any(k.startswith("esmm_order_head.") for k in state) and not any(k.startswith("esmm_order_gate_head.") for k in state):
        raise ValueError(
            "Legacy pre-split `esmm_order_head.*` checkpoint is incompatible with split-gate "
            "`Wave2BE2ERanker` (`esmm_order_gate_head` + `esmm_unseen_gate_head`)."
        )
    if ("_span_one_hot_5d" in state) and ("main_span_out.weight" not in state):
        raise ValueError(
            "Legacy 5D-one-hot span checkpoint (without `main_span_out.weight`) is incompatible with "
            "pure `PerSpanFiLM` + `PerSpanLinearOut` `Wave2BE2ERanker`."
        )
    eff_cfg["esmm_order_gate"] = any(k.startswith("esmm_order_gate_head.") for k in state)
    eff_cfg["span_replenishment_enabled"] = "main_span_out.weight" in state
    eff_cfg["top32_prm_reranker"] = any(
        k.startswith("main_prm_reranker.") or k.startswith("unseen_prm_reranker.") for k in state
    )
    eff_cfg["self_attn_hist_bias"] = "self_attn_pair_weights" in state
    eff_cfg["prm_decoupled"] = bool(eff_cfg["top32_prm_reranker"]) and (
        any(k.endswith(".cop_edge_weights") for k in state)
        or (
            "main_prm_reranker.clone_beta_cos" in state
            and int(state["main_prm_reranker.clone_beta_cos"].ndim) == 2
        )
    )
    eff_cfg["prm_tower_grad"] = bool(eff_cfg["prm_decoupled"]) and (
        "main_prm_reranker.clone_edge_weights" not in state
    )
    if "statistics_attention_weights" in state:
        w_shape = state["statistics_attention_weights"].shape
        inferred_heads = int(w_shape[0])
        inferred_cand = int(w_shape[1]) - 1
        hist_stats_dim = len(SEQ_5_ACTIVE_INDICES) + (
            NUM_HIST_SPAN_STATUS_FEATURES if eff_cfg["span_replenishment_enabled"] else 0
        )
        inferred_token0_cust = int(w_shape[2]) - hist_stats_dim
        if eff_cfg["esmm_order_gate"] and eff_cfg["span_replenishment_enabled"]:
            if inferred_token0_cust == 9 and inferred_cand == NUM_CAND_44_FEATURES:
                inferred_cust = NUM_CUST_14_TIMING_FEATURES
            elif inferred_token0_cust == 8 and inferred_cand == NUM_CAND_43_TIMING_FEATURES:
                inferred_cust = NUM_CUST_11_TIMING_FEATURES
            else:
                inferred_cust = inferred_token0_cust
        else:
            inferred_cust = inferred_token0_cust
        eff_cfg["num_heads"] = inferred_heads
        eff_cfg["num_candidate_features"] = inferred_cand
        eff_cfg["num_pairwise_bias_features"] = inferred_cand
        eff_cfg["num_customer_features"] = inferred_cust
        eff_cfg["include_due_delta_features"] = inferred_cand in (NUM_CAND_43_FEATURES, NUM_CAND_44_FEATURES)
        eff_cfg["use_replenishment_timing_43"] = (
            inferred_cand in (NUM_CAND_43_TIMING_FEATURES, NUM_CAND_44_FEATURES)
            and inferred_cust in (NUM_CUST_11_TIMING_FEATURES, NUM_CUST_14_TIMING_FEATURES)
        )
        eff_cfg["use_repeat_rich_44"] = (
            inferred_cand == NUM_CAND_44_FEATURES and inferred_cust == NUM_CUST_14_TIMING_FEATURES
        )
    if "type_embedding.weight" in state:
        eff_cfg["d_model"] = int(state["type_embedding.weight"].shape[1])
    if "pos_embedding" in state:
        eff_cfg["seq_len"] = int(state["pos_embedding"].shape[1])
    mem_layer_ids = {
        int(k.split(".")[2])
        for k in state
        if k.startswith("memory_encoder.layers.") and len(k.split(".")) > 2 and k.split(".")[2].isdigit()
    }
    if mem_layer_ids:
        eff_cfg["memory_layers"] = max(mem_layer_ids) + 1
    if "memory_encoder.layers.0.linear1.weight" in state:
        eff_cfg["memory_ffn_dim"] = int(state["memory_encoder.layers.0.linear1.weight"].shape[0])
    eff_cfg["option_a_unseen_head"] = any(
        k.startswith("option_a_head.") or k.startswith("unseen_head.") for k in state
    )
    if "item_horizon_head.weight" in state:
        eff_cfg["num_item_future_horizons"] = int(state["item_horizon_head.weight"].shape[0])
    elif eff_cfg["span_replenishment_enabled"]:
        eff_cfg["num_item_future_horizons"] = int(state["main_span_out.weight"].shape[0]) - 1
    else:
        eff_cfg["num_item_future_horizons"] = 0
    eff_cfg["num_cust_cycle_horizons"] = 0
    mlp_layer_ids = sorted(
        int(k.split(".")[1])
        for k in state
        if k.startswith("mlp_blocks.") and k.endswith(".0.weight") and len(k.split(".")) == 4 and k.split(".")[1].isdigit()
    )
    if mlp_layer_ids:
        eff_cfg["mlp_widths"] = tuple(int(state[f"mlp_blocks.{i}.0.weight"].shape[0]) for i in mlp_layer_ids)
    if "mlp_blocks.0.0.weight" in state:
        mlp_in = int(state["mlp_blocks.0.0.weight"].shape[1])
        d_m = int(eff_cfg.get("d_model", 128))
        n_c = int(eff_cfg.get("num_candidate_features", NUM_CAND_42_FEATURES))
        has_legacy_one_hot = eff_cfg["span_replenishment_enabled"] and ("main_span_out.weight" not in state)
        span_extra = (
            (
                NUM_MAIN_STATIC_REL_FEATURES
                + 1
                + NUM_MAIN_SPAN_REL_FEATURES
                + (0 if eff_cfg["esmm_order_gate"] else NUM_CUST_SPAN_FEATURES)
                + (int(state["_span_one_hot_5d"].numel()) if has_legacy_one_hot else 0)
            )
            if eff_cfg["span_replenishment_enabled"]
            else 0
        )
        extra_mlp = mlp_in - (3 * d_m + n_c + span_extra)
        if extra_mlp <= 0:
            eff_cfg["cust_mlp_feature_indices"] = ()
        else:
            existing = tuple(int(i) for i in eff_cfg.get("cust_mlp_feature_indices", ()))
            if len(existing) != extra_mlp:
                if extra_mlp == len(CUST_14_REPLENISHMENT_MLP_INDICES) and int(eff_cfg.get("num_customer_features", 0)) == NUM_CUST_14_TIMING_FEATURES:
                    eff_cfg["cust_mlp_feature_indices"] = CUST_14_REPLENISHMENT_MLP_INDICES
                elif extra_mlp == len(CUST_11_REPLENISHMENT_MLP_INDICES) and int(eff_cfg.get("num_customer_features", 0)) == NUM_CUST_11_TIMING_FEATURES:
                    eff_cfg["cust_mlp_feature_indices"] = CUST_11_REPLENISHMENT_MLP_INDICES
                elif extra_mlp == 3 and int(eff_cfg.get("num_customer_features", 0)) in (NUM_CUST_11_TIMING_FEATURES, NUM_CUST_14_TIMING_FEATURES):
                    # ESMM stage separation: only static/activity cols (customer_age, 30d/90d_activity) enter item MLPs
                    eff_cfg["cust_mlp_feature_indices"] = (0, 1, 2)
                else:
                    raise ValueError(
                        f"Cannot infer cust_mlp_feature_indices: mlp_in={mlp_in}, 3*d_model+n_cand={3 * d_m + n_c}, "
                        f"extra_mlp={extra_mlp}, num_customer_features={eff_cfg.get('num_customer_features')}."
                    )
    return eff_cfg


def evaluate_existing_checkpoint_on_neg_dates(
    checkpoint_path: Path,
    *,
    shared_meta: Mapping[str, Any],
    va_pos_meta: Mapping[str, Any],
    neg_va_meta: Mapping[str, Any],
    va_pos_cand38_mm: np.ndarray,
    va_pos_extra5_mm: np.ndarray,
    neg_va_cand38_mm: np.ndarray,
    neg_va_extra5_mm: np.ndarray,
    va_pos_item_timing2_mm: Optional[np.ndarray] = None,
    neg_va_item_timing2_mm: Optional[np.ndarray] = None,
    va_pos_cust_timing4: Optional[torch.Tensor] = None,
    va_pos_item_last10_mm: Optional[np.ndarray] = None,
    neg_va_item_last10_mm: Optional[np.ndarray] = None,
    va_pos_cust_extra3: Optional[torch.Tensor] = None,
    neg_va_cust_extra3: Optional[torch.Tensor] = None,
    calendar_bundle: Optional[Mapping[str, Any]] = None,
    multi_horizon_data: Optional[Mapping[str, Any]] = None,
    span_replenishment_data: Optional[Mapping[str, Any]] = None,
    model_cfg: Mapping[str, Any] = DEFAULT_NEG_DATES_MODEL_CFG,
    gap_priors: Optional[Mapping[str, Any]] = None,
    neg_manifest: Optional[Mapping[str, Any]] = None,
    dev: torch.device,
    batch_size: int = 128,
    eval_batch_size: Optional[int] = None,
    amp: bool = False,
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluate any saved `Wave2BE2ERanker` checkpoint (42D/7D legacy, 43D/8D, or 43D/11D) on pos + neg dates."""
    for split in (va_pos_meta, neg_va_meta):
        validate_dated_split(split, "val", train_cutoff=TRAIN_CUTOFF_V2, test_start=TEST_START_V2)
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = ck["model_state_dict"] if isinstance(ck, Mapping) and "model_state_dict" in ck else ck
    base_cfg = dict(ck.get("model_cfg", model_cfg)) if isinstance(ck, Mapping) else dict(model_cfg)
    eff_cfg = _infer_wave2_cfg_from_state(state, base_cfg)
    eff_priors = (ck.get("gap_priors") if isinstance(ck, Mapping) else None) or gap_priors
    prod_gap_prior = (
        np.asarray(eff_priors["product_median_gap_days"], dtype=np.float32)
        if (eff_priors is not None and "product_median_gap_days" in eff_priors and eff_priors["product_median_gap_days"] is not None)
        else None
    )
    prod_std_prior = (
        np.asarray(eff_priors["product_std_gap_days"], dtype=np.float32)
        if (eff_priors is not None and "product_std_gap_days" in eff_priors and eff_priors["product_std_gap_days"] is not None)
        else None
    )
    fallback_cust_gap = (
        float(eff_priors["global_cust_median_gap_days"])
        if (eff_priors is not None and "global_cust_median_gap_days" in eff_priors)
        else 30.0
    )
    fallback_cust_std = (
        float(eff_priors["global_cust_std_gap_days"])
        if (eff_priors is not None and "global_cust_std_gap_days" in eff_priors)
        else 15.0
    )

    model = _make_wave2_model(shared_meta, eff_cfg, training_aux=False, seed=SEED, dev=dev)
    model.load_state_dict(strip_wave2b_training_aux(state), strict=True)
    prod_inputs_dev = _to_dev_prod_inputs(shared_meta["prod_inputs"], dev)

    want_mh_eval = multi_horizon_data is not None and int(getattr(model, "num_item_future_horizons", 0)) > 0
    use_bf16 = bool(amp and supports_native_bf16(dev))
    scored = score_combined_pos_neg_validation(
        model,
        va_pos_meta=va_pos_meta,
        va_neg_meta=neg_va_meta,
        va_pos_cand38_mm=va_pos_cand38_mm,
        va_pos_extra5_mm=va_pos_extra5_mm,
        va_neg_cand38_mm=neg_va_cand38_mm,
        va_neg_extra5_mm=neg_va_extra5_mm,
        prod_inputs_dev=prod_inputs_dev,
        dev=dev,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        va_pos_item_timing2_mm=va_pos_item_timing2_mm,
        va_neg_item_timing2_mm=neg_va_item_timing2_mm,
        va_pos_cust_timing4=va_pos_cust_timing4,
        va_pos_item_last10_mm=va_pos_item_last10_mm,
        va_neg_item_last10_mm=neg_va_item_last10_mm,
        va_pos_cust_extra3=va_pos_cust_extra3,
        va_neg_cust_extra3=neg_va_cust_extra3,
        include_due_delta_features=bool(eff_cfg.get("include_due_delta_features", True)),
        use_replenishment_timing_43=bool(eff_cfg.get("use_replenishment_timing_43", False)),
        use_repeat_rich_44=bool(eff_cfg.get("use_repeat_rich_44", False)),
        product_prior_median_gap_days=prod_gap_prior,
        product_prior_std_gap_days=prod_std_prior,
        fallback_cust_median_gap_days=fallback_cust_gap,
        fallback_cust_std_gap_days=fallback_cust_std,
        amp=amp,
        va_pos_mh=(multi_horizon_data["pos_val"] if want_mh_eval else None),
        va_neg_mh=(multi_horizon_data["neg_val"] if want_mh_eval else None),
        va_pos_span=(
            span_replenishment_data["pos_val"]
            if (span_replenishment_data is not None and getattr(model, "span_replenishment_enabled", False))
            else None
        ),
        va_neg_span=(
            span_replenishment_data["neg_val"]
            if (span_replenishment_data is not None and getattr(model, "span_replenishment_enabled", False))
            else None
        ),
    )
    # Only apply Bayes shift stored explicitly in the checkpoint (never infer a uniform-calendar shift
    # for a stratified checkpoint just because `--eval-checkpoint` was invoked with `--uniform-calendar-neg`).
    ck_bayes_shift = ck.get("bayes_logit_shift_1d") if isinstance(ck, Mapping) else None
    ev = evaluate_pos_neg_scored(scored, va_pos_meta=va_pos_meta, compute_item_auc=True)
    if calendar_bundle is not None:
        ev["returning_calendar_eval"] = evaluate_on_returning_calendar(
            model,
            pos_scored=scored,
            va_pos_meta=va_pos_meta,
            calendar_bundle=calendar_bundle,
            prod_inputs_dev=prod_inputs_dev,
            dev=dev,
            batch_size=batch_size,
            eval_batch_size=eval_batch_size,
            include_due_delta_features=bool(eff_cfg.get("include_due_delta_features", True)),
            use_replenishment_timing_43=bool(eff_cfg.get("use_replenishment_timing_43", False)),
            use_repeat_rich_44=bool(eff_cfg.get("use_repeat_rich_44", False)),
            product_prior_median_gap_days=prod_gap_prior,
            product_prior_std_gap_days=prod_std_prior,
            fallback_cust_median_gap_days=fallback_cust_gap,
            fallback_cust_std_gap_days=fallback_cust_std,
            amp=amp,
            bayes_logit_shift_1d=(None if ck_bayes_shift is None else float(ck_bayes_shift)),
        )
    if want_mh_eval and scored.get("item_horizon_metrics") is not None:
        ev["item_horizon_metrics"] = scored["item_horizon_metrics"]
    n_pos = len(va_pos_meta["customer_ids"])
    n_neg = len(neg_va_meta["customer_ids"])
    val_stats = ((neg_manifest or {}).get("sampling_stats") or {}).get("val") or {}
    realized_val_share = float(val_stats.get("actual_neg_share", n_neg / max(n_pos + n_neg, 1)))
    report: Dict[str, Any] = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": file_digest(checkpoint_path),
        "epoch": ck.get("epoch") if isinstance(ck, Mapping) else None,
        "eval_precision": ("bf16" if use_bf16 else "fp32"),
        "amp_requested": bool(amp),
        "batch_size": int(batch_size),
        "eval_batch_size": (None if eval_batch_size is None else int(eval_batch_size)),
        "neg_order_share": realized_val_share,
        "split_counts": {"val_pos": n_pos, "val_neg": n_neg},
        "inferred_feature_dims": {
            "num_candidate_features": model.num_candidate_features,
            "num_customer_features": model.num_customer_features,
            "num_cust_mlp_features": model.num_cust_mlp_features,
            "d_model": int(eff_cfg.get("d_model", 128)),
            "memory_layers": int(eff_cfg.get("memory_layers", 2)),
            "seq_len": int(eff_cfg.get("seq_len", 32)),
            "option_a_unseen_head": bool(eff_cfg.get("option_a_unseen_head", True)),
            "num_item_future_horizons": int(eff_cfg.get("num_item_future_horizons", 0)),
            "esmm_order_gate": bool(eff_cfg.get("esmm_order_gate", False)),
            "span_replenishment_enabled": bool(eff_cfg.get("span_replenishment_enabled", False)),
            "top32_prm_reranker": bool(eff_cfg.get("top32_prm_reranker", False)),
            "self_attn_hist_bias": bool(eff_cfg.get("self_attn_hist_bias", False)),
            "prm_decoupled": bool(eff_cfg.get("prm_decoupled", False)),
            "prm_tower_grad": bool(eff_cfg.get("prm_tower_grad", False)),
        },
        "evaluation": ev,
    }
    if neg_manifest is not None:
        report["negative_date_cache_manifest"] = neg_manifest
    if out_path is not None:
        atomic_json(report, out_path, overwrite=True)
    return report


def _reuse_completed_run(
    evidence_path: Path, out_dir: Path, run_identity: str, *, checkpoint_sha: str | None, sync_dir: Path | None,
) -> bool:
    locations = []
    if sync_dir is not None:
        cwd = Path.cwd()
        rel_ev = evidence_path
        if rel_ev.is_absolute():
            rel_ev = rel_ev.relative_to(cwd) if rel_ev.is_relative_to(cwd) else Path(rel_ev.name)
        rel_out = out_dir
        if rel_out.is_absolute():
            rel_out = rel_out.relative_to(cwd) if rel_out.is_relative_to(cwd) else Path(rel_out.name)
        locations.append((sync_dir / rel_ev, sync_dir / rel_out))
    locations.append((evidence_path, out_dir))
    for path, artifact_dir in locations:
        report = read_manifest(path)
        if report is None or report.get("run_identity") != run_identity or report.get("heldout_access") is not False:
            continue
        if checkpoint_sha is not None:
            if report.get("checkpoint_sha256") != checkpoint_sha or not report.get("evaluation"):
                continue
        else:
            checkpoints = report.get("checkpoint_sha256")
            predictions = report.get("prediction_sha256")
            if (
                not isinstance(checkpoints, dict)
                or set(checkpoints) != {"best_calibrated.pt", "best_ndcg.pt", "best_discovery.pt"}
                or not isinstance(predictions, dict)
                or not {"predictions_calibrated_raw_pos.npz", "predictions_ndcg_raw_pos.npz",
                        "predictions_discovery_raw_pos.npz"}.issubset(predictions)
                or not report.get("selections")
            ):
                continue
            try:
                outputs = checkpoints | predictions
                valid = all(Path(name).name == name and file_digest(artifact_dir / name) == digest
                            for name, digest in outputs.items())
            except OSError:
                valid = False
            if not valid:
                continue
            if artifact_dir != out_dir:
                out_dir.mkdir(parents=True, exist_ok=True)
                for name in outputs:
                    shutil.copy2(artifact_dir / name, out_dir / name)
                atomic_json(report, out_dir / "result.json", overwrite=True)
        if path != evidence_path:
            evidence_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(report, evidence_path, overwrite=True)
        elif sync_dir is not None:
            paths = (evidence_path,) if checkpoint_sha is not None else (out_dir, evidence_path)
            sync_outputs_to_dir(sync_dir, paths)
        print(f"[v2-neg] Reused verified completed result: {path}", flush=True)
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", type=str, default="w2_2mem_neg_dates_cfp")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare all caches selected by the run flags and exit.")
    parser.add_argument(
        "--check-feature-correlations",
        action="store_true",
        help="Run strictly train-only (< TRAIN_CUTOFF_V2) univariate ROC-AUC & feature correlation audit and exit.",
    )
    parser.add_argument("--eval-checkpoint", type=Path, default=None, help="Evaluate an existing checkpoint and exit.")
    parser.add_argument("--eval-out", type=Path, default=None, help="JSON path for --eval-checkpoint report.")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=STAGE2_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=STAGE2_BATCH_SIZE)
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=None,
        help=(
            "Evaluation batch size. Defaults to VRAM-aware caps on CUDA (1024 on >=70 GiB G4/A100-80GB, "
            "512 on >=36 GiB A100-40GB, 128 on <36 GiB L4/TPU for 5-span models)."
        ),
    )
    parser.add_argument("--optimizer", choices=SUPPORTED_OPTIMIZERS, default="adamw")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (default: 1e-3 adamw/muon, 1e-2 sgdm).")
    parser.add_argument(
        "--muon-lr",
        type=float,
        default=None,
        help="Optional Muon LR override for 2D hidden weight matrices (default: matches --lr via Moonlight RMS scaling).",
    )
    parser.add_argument(
        "--muon-weight-decay",
        type=float,
        default=None,
        help="Optional decoupled weight decay override strictly for Muon 2D matrix groups (default: inherits --weight-decay).",
    )
    parser.add_argument("--muon-momentum", type=float, default=0.95, help="Nesterov momentum beta for Muon groups.")
    parser.add_argument("--muon-ns-steps", type=int, default=5, help="Newton-Schulz orthogonalization steps for Muon.")
    parser.add_argument(
        "--muon-heads-adamw",
        action="store_true",
        help=(
            "When --optimizer muon is active, route both seen (Main `mlp_blocks`) and unseen (`option_a_head`) "
            "scoring MLP heads to AdamW instead of Muon (keeping towers, memory Transformer, and cross-attention in Muon)."
        ),
    )
    parser.add_argument(
        "--muon-towers-adamw",
        action="store_true",
        help=(
            "When --optimizer muon is active, route the product tower and customer tower hidden matrices "
            "(`product_tower`, `cust_text_proj`, `cust_tab_proj`, `token0_fusion`) to AdamW. Combinable with "
            "--muon-heads-adamw, leaving only the memory Transformer and cross-attention in Muon."
        ),
    )
    parser.add_argument("--momentum", type=float, default=0.9, help="Momentum for SGDM.")
    parser.add_argument("--weight-decay", type=float, default=None, help="Weight decay (default: 1e-2 adamw, 1e-4 sgdm).")
    parser.add_argument("--nesterov", action="store_true", help="Enable Nesterov momentum for SGDM.")
    parser.add_argument(
        "--neg-share",
        type=float,
        default=0.5,
        help="Target share of generated empty orders in each split (e.g. 0.50 or 0.30).",
    )
    parser.add_argument(
        "--neg-to-pos-ratio",
        type=float,
        default=None,
        help="Optional explicit N_neg/N_pos override (overrides --neg-share).",
    )
    parser.add_argument("--pre-due-negative-fraction", type=float, default=0.5)
    parser.add_argument(
        "--uniform-calendar-neg",
        action="store_true",
        help=(
            "Sample negative dates uniformly without replacement across all eligible returning trading days "
            "(zero future-interval peeking or next_buf conditioning). Enables exact Bayes log-odds shift "
            "`+log(q_-)` on `esmm_order_logits[:, 0]` and bounded Horvitz-Thompson IPW on future-span gates."
        ),
    )
    parser.add_argument("--min-days-after-prev-purchase", type=int, default=1)
    parser.add_argument("--min-days-before-next-purchase", type=int, default=3)
    parser.add_argument("--min-gap-fraction-before-next", type=float, default=0.2)
    parser.add_argument("--max-gap-fraction-after-prev", type=float, default=0.8)
    parser.add_argument("--max-buffer-days", type=int, default=14)
    parser.add_argument(
        "--calendar-sample-size",
        type=int,
        default=25000,
        help="Representative returning customer-by-trading-day validation sample size for deployment calibration (0 disables).",
    )
    parser.add_argument("--no-due-delta-features", action="store_true")
    parser.add_argument(
        "--repeat-rich-features",
        action="store_true",
        help=(
            "Enable cand_44 + CUST_14 features: adds per-item `user_bn_last_10_ord_share` (Cross-Attn + Main MLP, "
            "excluded from Option A) and 3 customer-scale replenishment features (`cust_cycle_regularity`, "
            "`max_item_cycle_peak`, `log1p_sum_item_peak_norm`) into Token 0, Cross-Attn, Main MLP, and Option A MLP."
        ),
    )
    parser.add_argument("--pos-weight", type=float, default=1.0)
    parser.add_argument("--bce-weight", type=float, default=0.7)
    parser.add_argument("--bce-reduction", choices=("sum_per_basket", "mean"), default="sum_per_basket")
    parser.add_argument("--listwise-weight", type=float, default=1.0)
    parser.add_argument(
        "--opt-a-listwise-weight",
        type=float,
        default=None,
        help=(
            "Optional listwise/RCR weight override strictly for Option A next-day head "
            "(default: inherits --listwise-weight). Preserves strict RCR calibration while strengthening Option A ranking."
        ),
    )
    parser.add_argument(
        "--listwise-mode",
        choices=("rcr", "softmax"),
        default="rcr",
        help="Listwise CE mode: 'rcr' (strictly proper Regression-Compatible Listwise CE, Bai et al. CIKM 2023) or legacy 'softmax'.",
    )
    parser.add_argument("--confident-fp-weight", type=float, default=0.0)
    parser.add_argument("--confident-fp-gamma", type=float, default=2.0)
    parser.add_argument("--neg-date-bce-multiplier", type=float, default=1.0)
    parser.add_argument(
        "--opt-a-zero-unseen-bce-weight",
        type=float,
        default=1.0,
        help=(
            "BCE weight multiplier on Option A baskets with ZERO unseen buys (both repeat-only positive orders "
            "and all-negative dates) across 1d and future horizons (e.g. 0.25; Main stays 1.0)."
        ),
    )
    parser.add_argument(
        "--init-output-bias",
        type=float,
        default=-6.0,
        help="Initial bias for next-day Main and Option A output heads (default: -6.0 -> p0 ~ 0.25%%).",
    )
    parser.add_argument("--no-init-output-bias", action="store_true")
    parser.add_argument(
        "--multi-horizon-cycles",
        action="store_true",
        help=(
            "Separate experiment: add inference-kept disjoint future item horizon heads "
            "(1_7d, 8_16d, 17_30d, 31_60d) and a training-only Token-0 customer any-buy cycle head "
            "(1d, 1_7d, 8_16d, 17_30d, 31_60d, 61_90d, 91_180d, 181_360d) with within-customer pairwise loss."
        ),
    )
    parser.add_argument("--item-horizon-bce-weight", type=float, default=0.15)
    parser.add_argument("--item-horizon-listwise-weight", type=float, default=0.15)
    parser.add_argument(
        "--item-horizon-bce-weights",
        type=str,
        default=None,
        help="Optional 4 comma-separated per-horizon BCE weights for (1_7d, 8_16d, 17_30d, 31_60d), e.g. '0.34,0.23,0.18,0.13'.",
    )
    parser.add_argument(
        "--item-horizon-listwise-weights",
        type=str,
        default=None,
        help="Optional 4 comma-separated per-horizon listwise/RCR weights for (1_7d, 8_16d, 17_30d, 31_60d), e.g. '0.42,0.29,0.22,0.15'.",
    )
    parser.add_argument(
        "--span-replenishment-features",
        action="store_true",
        help=(
            "Enable smooth continuous 5-span customer & item replenishment features (`span_replenishment_v1`: "
            "lapse-weighted expected purchases, today due-z, sum item expected, and gap-std survival across "
            "1d, 1-7d, 8-16d, 17-30d, 31-60d) aligned per span in Main, Option A, and ESMM gate."
        ),
    )
    parser.add_argument(
        "--top32-prm-reranker",
        action="store_true",
        help=(
            "Enable separate 2-step sequential Top-32 Contender PRM reranker (Step 1: Clone Suppression -> "
            "Step 2: Co-Purchase with zero-value `none` sink tokens and zero-init bounded tanh residuals) on Main & Option A."
        ),
    )
    parser.add_argument(
        "--self-attn-hist-bias",
        action="store_true",
        help=(
            "Add a 33x33 per-head self-attention bias inside `memory_encoder` using strictly dynamic/relational "
            "signals static `v_bn` cannot compute: same-basket indicator, relative inter-event gap, train-only "
            "same-basket PMI, and 4 current-as-of-today item replenishment/share scalars."
        ),
    )
    parser.add_argument(
        "--prm-decoupled",
        action="store_true",
        help=(
            "Decouple Top-32 PRM training: base heads/backbone train strictly on pre-PRM L(z0), while PRM trains "
            "independently on separate L(z0.detach() + delta) with per-span attention weights and pairwise edge biases."
        ),
    )
    parser.add_argument(
        "--prm-tower-grad",
        action="store_true",
        help=(
            "With --prm-decoupled: keep `v_bn` un-detached so PRM gradients flow into ProductTower while keeping "
            "`z0` and `hidden_s` detached (omits static clone shortcut biases; Step 2 uses PMI-only edge bias)."
        ),
    )
    parser.add_argument(
        "--esmm-order-gate",
        action="store_true",
        help=(
            "Enable stop-gradient-isolated Dual-Gate Per-Span ESMM: Main trains on all returning real orders, "
            "Option A strictly on unseen-containing orders, and esmm_order_head trains on all days with zero "
            "negative-date gradient traveling into Main or Option A."
        ),
    )
    parser.add_argument("--esmm-order-bce-weight", type=float, default=0.5)
    parser.add_argument("--esmm-unseen-gate-bce-weight", type=float, default=0.25)
    parser.add_argument("--esmm-joint-bce-weight", type=float, default=0.0)
    parser.add_argument("--esmm-horizon-order-bce-weight", type=float, default=0.15)
    parser.add_argument("--esmm-horizon-unseen-gate-bce-weight", type=float, default=0.075)
    parser.add_argument("--esmm-horizon-joint-bce-weight", type=float, default=0.0)
    parser.add_argument(
        "--esmm-horizon-order-bce-weights",
        type=str,
        default=None,
        help="Optional 4 comma-separated per-horizon p_order gate BCE weights, e.g. '0.29,0.20,0.15,0.11'.",
    )
    parser.add_argument(
        "--esmm-horizon-unseen-gate-bce-weights",
        type=str,
        default=None,
        help="Optional 4 comma-separated per-horizon p_any_unseen gate BCE weights, e.g. '0.14,0.10,0.08,0.05'.",
    )
    parser.add_argument(
        "--esmm-horizon-joint-bce-weights",
        type=str,
        default=None,
        help="Optional 4 comma-separated per-horizon joint calibration BCE weights, e.g. '0.17,0.12,0.09,0.06'.",
    )
    parser.add_argument("--cust-cycle-bce-weight", type=float, default=0.0)
    parser.add_argument("--cust-cycle-pair-weight", type=float, default=0.0)
    parser.add_argument("--recency-half-life", type=float, default=365.0)
    parser.add_argument("--no-recency", action="store_true")
    parser.add_argument("--memory-layers", type=int, default=2)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile on CUDA.")
    parser.add_argument(
        "--compile-mode",
        choices=("default", "reduce-overhead", "max-autotune-no-cudagraphs"),
        default="default",
        help="torch.compile mode on CUDA (default: 'default'; pure runtime flag, excluded from run_identity).",
    )
    parser.add_argument(
        "--gpu-resident-data",
        choices=("auto", "full", "meta", "off"),
        default="auto",
        help=(
            "GPU VRAM dataset residency policy on CUDA: 'auto' selects 'full' on G4 96GB / A100 80GB, "
            "'meta' + pinned ring buffer + async H2D stream on A100 40GB, and 'off' on L4 24GB."
        ),
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Background CPU batch-prefetch worker threads (default: 2-4 on CUDA/TPU, 0 on CPU/MPS).",
    )
    parser.add_argument(
        "--prefetch-batches",
        type=int,
        default=6,
        help="Number of prefetched batches queued ahead in host memory (default: 6).",
    )
    parser.add_argument("--in-memory", action="store_true")
    parser.add_argument("--sync-dir", type=Path, default=None)
    parser.add_argument("--cache-sync-dir", type=Path, help="Restore and persist verified feature caches in this directory.")
    parser.add_argument("--rebuild-caches", action="store_true", help="Recompute all derived caches requested by this invocation.")
    parser.add_argument("--rebuild-prepared", action="store_true", help="Recompute prepared train and validation features and their derived caches.")
    parser.add_argument("--reuse-completed", action="store_true", help="Reuse a completed result with matching run inputs and verified checkpoints.")
    args = parser.parse_args()

    # Fail fast on invalid CLI flag combinations BEFORE building multi-GB caches.
    use_due = not bool(args.no_due_delta_features)
    use_rr44 = bool(args.repeat_rich_features)
    use_mh = bool(args.multi_horizon_cycles)
    if use_rr44 and not use_due:
        raise ValueError("--repeat-rich-features cannot be combined with --no-due-delta-features.")
    if bool(args.span_replenishment_features) and not use_mh:
        raise ValueError("--span-replenishment-features requires --multi-horizon-cycles (5 spans: 1d..31-60d).")
    if bool(args.span_replenishment_features) and not use_due:
        raise ValueError("--span-replenishment-features cannot be combined with --no-due-delta-features.")
    if bool(args.prm_decoupled) and not bool(args.top32_prm_reranker):
        raise ValueError("--prm-decoupled requires --top32-prm-reranker.")
    if bool(args.prm_tower_grad) and not bool(args.prm_decoupled):
        raise ValueError("--prm-tower-grad requires --prm-decoupled.")
    if args.eval_checkpoint is not None and not args.eval_checkpoint.is_file():
        raise FileNotFoundError(f"Evaluation checkpoint not found: {args.eval_checkpoint}")
    use_span_repl = bool(args.span_replenishment_features) and use_mh and use_due

    if args.check_feature_correlations:
        audit = run_train_only_replenishment_correlation_audit(
            neg_order_share=args.neg_share,
            max_gap_fraction_after_prev=args.max_gap_fraction_after_prev,
            seed=args.seed,
        )
        out_p = args.eval_out or (EVIDENCE_ROOT / "train_feature_correlation_audit.json")
        atomic_json(audit, out_p, overwrite=True)
        sync_outputs_to_dir(args.sync_dir, (out_p,))
        print(f"[v2-neg] Saved train-only feature correlation audit -> {out_p}", flush=True)
        print(json.dumps(audit, indent=2), flush=True)
        return

    force_derived = args.rebuild_caches or args.rebuild_prepared
    prepared_manifest = prepare_v2_full_dataset(
        force_features=args.rebuild_prepared, archive_dir=args.cache_sync_dir,
    )
    cache_opts = {"force": force_derived, "archive_dir": args.cache_sync_dir}
    tr_e5_p, va_e5_p, extra_manifest = build_or_load_extra_cand_5(**cache_opts)
    pos_timing_dir, timing_manifest = build_or_load_positive_timing_cache(**cache_opts)
    from .config import RAW_CUSTOMERS_PATH, load_v2_development_purchases
    from recommender.experiments.static_enrichment.metadata import load_enriched_companies

    shared_dev_purchases = load_v2_development_purchases()
    shared_companies = load_enriched_companies(
        RAW_CUSTOMERS_PATH, purchases=shared_dev_purchases, minimum_purchases=0
    )
    neg_sampling_mode = "uniform_calendar" if args.uniform_calendar_neg else "stratified"
    neg_cache_dir, neg_manifest = build_or_load_negative_date_cache(
        dev_purchases=shared_dev_purchases,
        companies=shared_companies,
        neg_order_share=args.neg_share,
        neg_to_pos_ratio=args.neg_to_pos_ratio,
        pre_due_negative_fraction=args.pre_due_negative_fraction,
        min_days_after_prev_purchase=args.min_days_after_prev_purchase,
        min_days_before_next_purchase=args.min_days_before_next_purchase,
        min_gap_fraction_before_next=args.min_gap_fraction_before_next,
        max_gap_fraction_after_prev=args.max_gap_fraction_after_prev,
        max_buffer_days=args.max_buffer_days,
        seed=args.seed,
        sampling_mode=neg_sampling_mode,
        **cache_opts,
    )
    cal_cache_dir: Optional[Path] = None
    cal_manifest: Optional[Dict[str, Any]] = None
    if int(args.calendar_sample_size) > 0:
        cal_cache_dir, cal_manifest = build_or_load_negative_date_cache(
            dev_purchases=shared_dev_purchases,
            companies=shared_companies,
            calendar_sample_size=int(args.calendar_sample_size),
            seed=args.seed,
            **cache_opts,
        )
    del shared_dev_purchases, shared_companies

    shared_meta, tr_meta, va_meta = load_prepared_metadata(PREPARED_ROOT)
    in_memory = args.in_memory and not args.prepare_only
    mmap_mode = None if in_memory else "r"
    tr_c38 = np.load(tr_meta["cand_38_path"], mmap_mode=mmap_mode)
    va_c38 = np.load(va_meta["cand_38_path"], mmap_mode=mmap_mode)
    tr_e5 = np.load(tr_e5_p, mmap_mode=mmap_mode)
    va_e5 = np.load(va_e5_p, mmap_mode=mmap_mode)
    pos_tr_cu4, pos_va_cu4, pos_tr_it2, pos_va_it2, gap_priors = load_positive_timing_cache(
        pos_timing_dir, in_memory=in_memory
    )

    neg_tr_meta, neg_va_meta, neg_tr_c38, neg_va_c38, neg_tr_e5, neg_va_e5, neg_tr_it2, neg_va_it2, _ = (
        load_negative_date_cache(neg_cache_dir, in_memory=in_memory)
    )
    calendar_bundle: Optional[Dict[str, Any]] = None
    if cal_cache_dir is not None:
        cal_neg_meta, cal_neg_c38, cal_neg_e5, cal_neg_it2, cal_pos_rows, cal_man = load_returning_calendar_cache(
            cal_cache_dir, in_memory=in_memory
        )
        calendar_bundle = {
            "neg_va_meta": cal_neg_meta,
            "neg_va_cand38_mm": cal_neg_c38,
            "neg_va_extra5_mm": cal_neg_e5,
            "neg_va_item_timing2_mm": cal_neg_it2,
            "pos_row_indices": cal_pos_rows,
            "manifest": cal_man,
        }

    print(
        f"[v2-neg] Train-only replenishment priors (< {TRAIN_CUTOFF_V2.date()}): "
        f"cust_med={gap_priors['global_cust_median_gap_days']:.1f}d (std={gap_priors['global_cust_std_gap_days']:.1f}d), "
        f"item_med={gap_priors['global_item_median_gap_days']:.1f}d (std={gap_priors['global_item_std_gap_days']:.1f}d), "
        f"coverage={gap_priors['stats']}",
        flush=True,
    )

    def _parse_h_weights(raw: Optional[str]) -> Optional[Tuple[float, ...]]:
        if raw is None or not str(raw).strip():
            return None
        vals = tuple(float(x.strip()) for x in str(raw).split(",") if x.strip())
        if len(vals) != NUM_ITEM_FUTURE_HORIZONS:
            raise ValueError(f"Expected {NUM_ITEM_FUTURE_HORIZONS} comma-separated horizon weights, got {raw!r}")
        return vals

    enable_cust_cycle = use_mh and (float(args.cust_cycle_bce_weight) > 0.0 or float(args.cust_cycle_pair_weight) > 0.0)
    model_cfg = {
        **DEFAULT_NEG_DATES_MODEL_CFG,
        "memory_layers": int(args.memory_layers),
        "include_due_delta_features": use_due,
        "use_replenishment_timing_43": use_due,
        "use_repeat_rich_44": use_rr44,
        "num_candidate_features": (
            NUM_CAND_44_FEATURES if use_rr44 else (NUM_CAND_43_TIMING_FEATURES if use_due else NUM_CAND_42_FEATURES)
        ),
        "num_customer_features": (
            NUM_CUST_14_TIMING_FEATURES if use_rr44 else (NUM_CUST_11_TIMING_FEATURES if use_due else NUM_CUST_7_FEATURES)
        ),
        "num_pairwise_bias_features": (
            NUM_CAND_44_FEATURES if use_rr44 else (NUM_CAND_43_TIMING_FEATURES if use_due else NUM_CAND_42_FEATURES)
        ),
        "cust_mlp_feature_indices": (
            ()
            if bool(args.esmm_order_gate)
            else (
                CUST_14_REPLENISHMENT_MLP_INDICES
                if use_rr44
                else (CUST_11_REPLENISHMENT_MLP_INDICES if use_due else ())
            )
        ),
        "aux_60d_enabled": not use_mh,
        "num_item_future_horizons": NUM_ITEM_FUTURE_HORIZONS if use_mh else 0,
        "num_cust_cycle_horizons": NUM_CUST_CYCLE_HORIZONS if enable_cust_cycle else 0,
        "esmm_order_gate": bool(args.esmm_order_gate),
        "span_replenishment_enabled": bool(use_span_repl),
        "top32_prm_reranker": bool(args.top32_prm_reranker),
        "self_attn_hist_bias": bool(args.self_attn_hist_bias),
        "prm_decoupled": bool(args.prm_decoupled),
        "prm_tower_grad": bool(args.prm_tower_grad),
    }

    mh_data: Optional[Dict[str, Any]] = None
    mh_manifest: Optional[Dict[str, Any]] = None
    need_mh_cache = use_mh
    need_rr44_cache = use_rr44
    need_span_cache = use_span_repl
    if args.eval_checkpoint is not None:
        # For --eval-checkpoint, drive required caches strictly from the checkpoint weights.
        _ck_peek = torch.load(args.eval_checkpoint, map_location="cpu", weights_only=False)
        _st_peek = _ck_peek["model_state_dict"] if isinstance(_ck_peek, Mapping) and "model_state_dict" in _ck_peek else _ck_peek
        need_mh_cache = False
        need_rr44_cache = False
        need_span_cache = False
        if isinstance(_st_peek, Mapping):
            if "item_horizon_head.weight" in _st_peek or "main_span_out.weight" in _st_peek or "_span_one_hot_5d" in _st_peek:
                need_mh_cache = True
            if "statistics_attention_weights" in _st_peek and int(_st_peek["statistics_attention_weights"].shape[1]) - 1 == NUM_CAND_44_FEATURES:
                need_rr44_cache = True
            if "main_span_out.weight" in _st_peek or "_span_one_hot_5d" in _st_peek:
                need_span_cache = True
    if need_mh_cache:
        mh_dir, mh_manifest = build_or_load_multi_horizon_cache(
            shared_meta=shared_meta,
            tr_pos_meta=tr_meta,
            va_pos_meta=va_meta,
            neg_tr_meta=neg_tr_meta,
            neg_va_meta=neg_va_meta,
            **cache_opts,
        )
        mh_data = load_multi_horizon_cache(mh_dir)

    rr44_manifest: Optional[Dict[str, Any]] = None
    pos_tr_l10 = pos_va_l10 = neg_tr_l10 = neg_va_l10 = None
    pos_tr_ce3 = pos_va_ce3 = neg_tr_ce3 = neg_va_ce3 = None
    if need_rr44_cache:
        rr_splits: Dict[str, Mapping[str, Any]] = {
            "pos_train": tr_meta,
            "pos_val": va_meta,
            "neg_train": neg_tr_meta,
            "neg_val": neg_va_meta,
        }
        if calendar_bundle is not None:
            rr_splits["cal_neg_val"] = calendar_bundle["neg_va_meta"]
        rr_dir, rr44_manifest = build_or_load_repeat_rich_cache(
            shared_meta=shared_meta,
            priors=gap_priors,
            splits=rr_splits,
            **cache_opts,
        )
        rr_cust, rr_item = load_repeat_rich_cache(rr_dir, list(rr_splits.keys()), in_memory=in_memory)
        pos_tr_ce3, pos_va_ce3 = rr_cust["pos_train"], rr_cust["pos_val"]
        neg_tr_ce3, neg_va_ce3 = rr_cust["neg_train"], rr_cust["neg_val"]
        pos_tr_l10, pos_va_l10 = rr_item["pos_train"], rr_item["pos_val"]
        neg_tr_l10, neg_va_l10 = rr_item["neg_train"], rr_item["neg_val"]
        if calendar_bundle is not None:
            calendar_bundle["neg_va_cust_extra3"] = rr_cust["cal_neg_val"]
            calendar_bundle["neg_va_item_last10_mm"] = rr_item["cal_neg_val"]

    span_manifest: Optional[Dict[str, Any]] = None
    span_data: Optional[Dict[str, Any]] = None
    if need_span_cache:
        span_splits: Dict[str, Mapping[str, Any]] = {
            "pos_train": tr_meta,
            "pos_val": va_meta,
            "neg_train": neg_tr_meta,
            "neg_val": neg_va_meta,
        }
        if calendar_bundle is not None:
            span_splits["cal_neg_val"] = calendar_bundle["neg_va_meta"]
        span_dir, span_manifest = build_or_load_span_replenishment_cache(
            shared_meta=shared_meta,
            priors=gap_priors,
            splits=span_splits,
            **cache_opts,
        )
        # Forward dynamic train-cutoff EB log-std priors into `gap_priors` so saved checkpoints seal them!
        if "cust_log_std_prior" in span_manifest:
            gap_priors["cust_log_std_prior"] = float(span_manifest["cust_log_std_prior"])
        if "item_log_std_prior" in span_manifest:
            gap_priors["item_log_std_prior"] = float(span_manifest["item_log_std_prior"])
        span_loaded = load_span_replenishment_cache(span_dir, list(span_splits.keys()))
        span_data = {k: span_loaded[k] for k in ("pos_train", "pos_val", "neg_train", "neg_val")}
        if calendar_bundle is not None:
            calendar_bundle["neg_va_span"] = span_loaded["cal_neg_val"]

    cache_manifests = {
        "extra_candidate_cache_manifest": extra_manifest,
        "positive_timing_cache_manifest": timing_manifest,
        "negative_date_cache_manifest": neg_manifest,
        "returning_calendar_manifest": cal_manifest,
        "multi_horizon_cache_manifest": mh_manifest,
        "repeat_rich_cache_manifest": rr44_manifest,
        "span_replenishment_cache_manifest": span_manifest,
    }
    cache_manifests = {name: manifest for name, manifest in cache_manifests.items() if manifest is not None}
    cache_ids = {name: manifest["identity"] for name, manifest in cache_manifests.items()}
    if args.prepare_only:
        print(f"[v2-neg] Prepared run caches: {json.dumps(cache_ids)}", flush=True)
        return

    dev = resolve_wave2_device(args.device)
    if dev.type == "cuda":
        configure_cuda_backend(dev)
    out_dir = ARTIFACT_ROOT / f"neg_dates_{args.run_name}-seed{args.seed}"
    evidence_path = EVIDENCE_ROOT / f"v2_full_neg_dates_{args.run_name}_seed{args.seed}.json"
    checkpoint_sha = None
    if args.eval_checkpoint is not None:
        checkpoint_sha = file_digest(args.eval_checkpoint)
        evidence_path = args.eval_out or (
            EVIDENCE_ROOT / f"eval_neg_dates_{args.eval_checkpoint.stem}_{checkpoint_sha[:10]}.json"
        )
    # Exclude pure runtime/orchestration flags that do not alter numerical outputs.
    control_flags = {
        "cache_sync_dir", "check_feature_correlations", "compile_mode", "device", "eval_checkpoint", "eval_out",
        "gpu_resident_data", "in_memory", "no_compile", "num_workers", "prefetch_batches", "prepare_only",
        "rebuild_caches", "rebuild_prepared", "reuse_completed", "sync_dir",
    }
    precision_str = "bf16" if args.amp and supports_native_bf16(dev) else "fp32"
    cache_seals = {
        name: (manifest["identity"], manifest["output_sha256"]) for name, manifest in cache_manifests.items()
    }
    if checkpoint_sha is not None:
        run_identity = json_digest({
            "version": 3,
            "mode": "eval_checkpoint",
            "checkpoint_sha256": checkpoint_sha,
            "precision": precision_str,
            "prepared_sources": prepared_manifest["source_sha256"],
            "cache_seals": cache_seals,
            "calendar_sample_size": int(args.calendar_sample_size),
            "neg_share": float(args.neg_share),
            "uniform_calendar_neg": bool(args.uniform_calendar_neg),
        })
    else:
        run_identity = json_digest({
            "version": 3,
            "mode": "train",
            "arguments": {key: value for key, value in vars(args).items() if key not in control_flags},
            "model_cfg": {
                k: (list(v) if isinstance(v, tuple) else v) for k, v in model_cfg.items()
            },
            "precision": precision_str,
            "prepared_sources": prepared_manifest["source_sha256"],
            "cache_seals": cache_seals,
            "checkpoint_sha256": None,
        })
    if args.reuse_completed and not force_derived and _reuse_completed_run(
        evidence_path, out_dir, run_identity, checkpoint_sha=checkpoint_sha, sync_dir=args.sync_dir,
    ):
        return

    if args.eval_checkpoint is not None:
        report = evaluate_existing_checkpoint_on_neg_dates(
            args.eval_checkpoint,
            shared_meta=shared_meta,
            va_pos_meta=va_meta,
            neg_va_meta=neg_va_meta,
            va_pos_cand38_mm=va_c38,
            va_pos_extra5_mm=va_e5,
            neg_va_cand38_mm=neg_va_c38,
            neg_va_extra5_mm=neg_va_e5,
            va_pos_item_timing2_mm=pos_va_it2,
            neg_va_item_timing2_mm=neg_va_it2,
            va_pos_cust_timing4=pos_va_cu4,
            va_pos_item_last10_mm=pos_va_l10,
            neg_va_item_last10_mm=neg_va_l10,
            va_pos_cust_extra3=pos_va_ce3,
            neg_va_cust_extra3=neg_va_ce3,
            calendar_bundle=calendar_bundle,
            multi_horizon_data=mh_data,
            span_replenishment_data=span_data,
            model_cfg=model_cfg,
            gap_priors=gap_priors,
            neg_manifest=neg_manifest,
            dev=dev,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            amp=args.amp,
            out_path=None,
        )
        report.update(cache_manifests, run_identity=run_identity, heldout_access=False)
        atomic_json(report, evidence_path, overwrite=True)
        sync_outputs_to_dir(args.sync_dir, (evidence_path,))
        print(f"[v2-neg] Saved checkpoint evaluation -> {evidence_path}", flush=True)
        print(json.dumps(report["evaluation"]["raw_combined"]["confident_prediction_metrics"], indent=2), flush=True)
        return

    summary = train_and_eval_negative_dates(
        run_name=args.run_name,
        shared_meta=shared_meta,
        tr_pos_meta=tr_meta,
        va_pos_meta=va_meta,
        neg_tr_meta=neg_tr_meta,
        neg_va_meta=neg_va_meta,
        tr_pos_cand38_mm=tr_c38,
        va_pos_cand38_mm=va_c38,
        tr_pos_extra5_mm=tr_e5,
        va_pos_extra5_mm=va_e5,
        neg_tr_cand38_mm=neg_tr_c38,
        neg_va_cand38_mm=neg_va_c38,
        neg_tr_extra5_mm=neg_tr_e5,
        neg_va_extra5_mm=neg_va_e5,
        tr_pos_item_timing2_mm=pos_tr_it2,
        va_pos_item_timing2_mm=pos_va_it2,
        neg_tr_item_timing2_mm=neg_tr_it2,
        neg_va_item_timing2_mm=neg_va_it2,
        tr_pos_cust_timing4=pos_tr_cu4,
        va_pos_cust_timing4=pos_va_cu4,
        tr_pos_item_last10_mm=pos_tr_l10,
        va_pos_item_last10_mm=pos_va_l10,
        neg_tr_item_last10_mm=neg_tr_l10,
        neg_va_item_last10_mm=neg_va_l10,
        tr_pos_cust_extra3=pos_tr_ce3,
        va_pos_cust_extra3=pos_va_ce3,
        neg_tr_cust_extra3=neg_tr_ce3,
        neg_va_cust_extra3=neg_va_ce3,
        calendar_bundle=calendar_bundle,
        multi_horizon_data=mh_data,
        span_replenishment_data=span_data,
        item_horizon_bce_weight=args.item_horizon_bce_weight,
        item_horizon_listwise_weight=args.item_horizon_listwise_weight,
        item_horizon_bce_weights=_parse_h_weights(args.item_horizon_bce_weights),
        item_horizon_listwise_weights=_parse_h_weights(args.item_horizon_listwise_weights),
        cust_cycle_bce_weight=args.cust_cycle_bce_weight,
        cust_cycle_pair_weight=args.cust_cycle_pair_weight,
        esmm_order_bce_weight=args.esmm_order_bce_weight,
        esmm_unseen_gate_bce_weight=args.esmm_unseen_gate_bce_weight,
        esmm_joint_bce_weight=args.esmm_joint_bce_weight,
        esmm_horizon_order_bce_weight=args.esmm_horizon_order_bce_weight,
        esmm_horizon_unseen_gate_bce_weight=args.esmm_horizon_unseen_gate_bce_weight,
        esmm_horizon_joint_bce_weight=args.esmm_horizon_joint_bce_weight,
        esmm_horizon_order_bce_weights=_parse_h_weights(args.esmm_horizon_order_bce_weights),
        esmm_horizon_unseen_gate_bce_weights=_parse_h_weights(args.esmm_horizon_unseen_gate_bce_weights),
        esmm_horizon_joint_bce_weights=_parse_h_weights(args.esmm_horizon_joint_bce_weights),
        train_neg_keep_rate=(
            (neg_manifest.get("sampling_stats") or {}).get("train", {}).get("neg_keep_rate")
            if args.uniform_calendar_neg
            else None
        ),
        model_cfg=model_cfg,
        gap_priors=gap_priors,
        out_dir=out_dir,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        optimizer_name=args.optimizer,
        lr=args.lr,
        muon_lr=args.muon_lr,
        muon_weight_decay=args.muon_weight_decay,
        muon_momentum=args.muon_momentum,
        muon_ns_steps=args.muon_ns_steps,
        muon_heads_adamw=args.muon_heads_adamw,
        muon_towers_adamw=args.muon_towers_adamw,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        nesterov=args.nesterov,
        pos_weight=args.pos_weight,
        bce_weight=args.bce_weight,
        bce_reduction=args.bce_reduction,
        listwise_weight=args.listwise_weight,
        opt_a_listwise_weight=args.opt_a_listwise_weight,
        listwise_mode=args.listwise_mode,
        confident_fp_weight=args.confident_fp_weight,
        confident_fp_gamma=args.confident_fp_gamma,
        neg_date_bce_multiplier=args.neg_date_bce_multiplier,
        opt_a_zero_unseen_bce_weight=args.opt_a_zero_unseen_bce_weight,
        init_output_bias=None if args.no_init_output_bias else float(args.init_output_bias),
        recency_half_life_days=None if args.no_recency else float(args.recency_half_life),
        dev=dev,
        amp=args.amp,
        compile_model=(False if args.no_compile else None),
        compile_mode=args.compile_mode,
        gpu_resident_data=args.gpu_resident_data,
        num_workers=args.num_workers,
        prefetch_batches=args.prefetch_batches,
        sync_dir=args.sync_dir,
    )
    summary.update(
        cache_manifests,
        run_identity=run_identity,
        prediction_sha256={path.name: file_digest(path) for path in out_dir.glob("predictions_*.npz")},
    )
    atomic_json(summary, out_dir / "result.json", overwrite=True)
    atomic_json(summary, evidence_path, overwrite=True)
    sync_outputs_to_dir(args.sync_dir, (out_dir / "result.json", evidence_path))
    print(f"[v2-neg] Saved experiment summary -> {evidence_path}", flush=True)


if __name__ == "__main__":
    main()
