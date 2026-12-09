"""Full-data (100%) GPU-accelerated deployment trainer for the promoted `T2-1` 5-span ESMM recipe.

Trains the approved `T2-1` (`Wave2BE2ERanker` + `span_replenishment_v1` + 5-span ESMM + 4 disjoint
future item horizons + All-Muon + uniform-calendar neg50) on 100% of all accessible paid purchases
strictly `< cutoff_date` with zero validation holdout:
  - Uses the exact validated 7-epoch `CosineAnnealingLR` trajectory so target epochs experience the
    identical LR schedule validated on `2026-02-01..2026-06-30`.
  - Saves inference-stripped, `demo_engine`-compatible checkpoints at target epochs:
      Ep 1 -> `best_calibrated.pt`
      Ep 2 -> `best_discovery.pt`
      Ep 4 -> `best_ndcg.pt`
    each sealed with full-data `gap_priors`, full-data `bayes_logit_shift_1d` (`log q_-`),
    `train_neg_keep_rate`, and carried-over validation OOF calibrators.
  - Full G4 (96 GiB) & A100 (40/80 GiB) acceleration: `GPUResidentTrainStore` (`full`/`meta` + pinned
    ring buffer + async H2D stream), compiled 28-term step loss, `torch.compile`, native `bf16`,
    and fused Tensor-Core mega-bucketed Muon (`MuonAdamW`).
"""

from __future__ import annotations

import gc
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from recommender.artifacts import atomic_json, file_digest
from recommender.experiments.v2_full.gpu_accel import (
    configure_cuda_backend,
    get_cuda_gpu_profile,
    try_build_gpu_resident_train_store,
)
from recommender.experiments.v2_full.multi_horizon import (
    NUM_ITEM_FUTURE_HORIZONS,
    compute_multi_horizon_item_losses,
    materialize_mixed_multi_horizon_batch,
    move_multi_horizon_batch_to_device,
)
from recommender.experiments.v2_full.negative_dates import (
    build_mixed_wave2_batch,
    iter_mixed_pos_neg_indices,
    move_mixed_batch_to_device,
)
from recommender.experiments.v2_full.run_v2_full_neg_dates import (
    _apply_output_bias_init,
    _iter_prefetched_batches,
    _make_wave2_model,
    _pad_global_indices_for_tpu,
    _to_dev_prod_inputs,
    build_optimizer,
    compute_wave2_weighted_separated_losses,
    esmm_order_bce_loss,
    wave2_autocast_context,
)
from recommender.experiments.v2_full.span_replenishment import (
    _get_span_device_consts,
    materialize_mixed_span_batch,
)
from recommender.experiments.v2_full.wave2_utils import (
    WeightedRankerLoss,
    compute_recency_sample_weights,
)
from recommender.experiments.v2_full.wave2b_models import strip_wave2b_training_aux
from recommender.shared_data import atomic_torch_save
from recommender.train_retriever import get_device

from .config import (
    DEPLOYMENT_CHECKPOINT_ROOT,
    STAGE2_ETA_MIN,
    STAGE2_GRAD_CLIP_NORM,
    get_deployment_recipe,
    resolve_deployment_calibrators,
)
from .prepare_full_data import FullDeploymentDataset, _require_deployment_opt_in


def _current_git_sha() -> Optional[str]:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        return out or None
    except Exception:
        return None


def _resolve_device(device_str: str) -> torch.device:
    if str(device_str).strip().lower() == "auto":
        return get_device()
    return torch.device(device_str)


def _atomic_sync_file(src: Path, dst_dir: Path) -> Path:
    """Copy a file to `dst_dir` atomically via a temporary sibling file (safe on Drive FUSE)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    tmp = dst_dir / f".{src.name}.tmp.{os.getpid()}"
    try:
        shutil.copy2(src, tmp)
        tmp.replace(dst)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dst


def _format_gpu_banner(
    *,
    on_cuda: bool,
    gpu_profile: Any,
    gpu_train_store: Any,
    compiled_loss_active: bool,
) -> str:
    if not on_cuda:
        return ""
    store_str = (
        f"gpu_train={gpu_train_store.mode}({gpu_train_store.vram_gib:.1f}GiB,{gpu_train_store.stage_seconds:.1f}s)"
        if gpu_train_store is not None
        else "gpu_train=off"
    )
    return (
        f" | gpu={gpu_profile.name}({gpu_profile.total_vram_gib:.0f}GiB,"
        f"sm_{gpu_profile.sm_major}{gpu_profile.sm_minor},"
        f"{store_str},compile_loss={compiled_loss_active})"
    )


def train_deployment_model(
    dataset: FullDeploymentDataset,
    *,
    allow_full_data_deployment: bool,
    release_id: str,
    recipe_name: str = "t2_1",
    out_dir: Optional[Path] = None,
    checkpoint_sync_dir: Optional[Path] = None,
    val_summary_json: Optional[Path] = None,
    device: str = "auto",
    amp: bool = True,
    compile_model: Optional[bool] = None,
    compile_mode: str = "default",
    gpu_resident_data: str = "auto",
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    save_epochs_override: Optional[Mapping[int, str]] = None,
    stop_after_last_save: bool = True,
    seed_override: Optional[int] = None,
    num_workers: Optional[int] = None,
    prefetch_batches: int = 6,
    model_cfg_overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Train the approved deployment recipe on 100% full data and save target-epoch checkpoints."""
    _require_deployment_opt_in(allow_full_data_deployment)
    t_total = time.perf_counter()

    recipe = get_deployment_recipe(recipe_name)
    model_cfg = dict(recipe["model_cfg"])
    if model_cfg_overrides:
        model_cfg.update(model_cfg_overrides)
    opt_cfg_req = dict(recipe["optimizer_cfg"])
    loss_cfg = dict(recipe["loss_cfg"])

    epochs = int(recipe["epochs"] if epochs_override is None else epochs_override)
    batch_size = int(recipe["batch_size"] if batch_size_override is None else batch_size_override)
    seed = int(recipe["seed"] if seed_override is None else seed_override)
    save_epochs: Dict[int, str] = {
        int(k): str(v) for k, v in (recipe["save_epochs"] if save_epochs_override is None else save_epochs_override).items()
    }
    ep_sel_names: Dict[int, str] = {int(k): str(v) for k, v in recipe["epoch_selection_names"].items()}
    for ep_k in save_epochs:
        if ep_k < 1 or ep_k > epochs:
            raise ValueError(f"Requested save epoch {ep_k} outside training range 1..{epochs}.")
    stop_epoch = max(save_epochs) if (stop_after_last_save and save_epochs) else epochs

    calibrators = resolve_deployment_calibrators(val_summary_json)

    ckpt_dir = Path(out_dir) if out_dir is not None else (DEPLOYMENT_CHECKPOINT_ROOT / str(release_id))
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sync_dir = Path(checkpoint_sync_dir) if checkpoint_sync_dir is not None else None
    if sync_dir is not None:
        sync_dir.mkdir(parents=True, exist_ok=True)

    dev = _resolve_device(device)
    on_cuda = dev.type == "cuda"
    use_bf16 = bool(amp and on_cuda and torch.cuda.is_bf16_supported(including_emulation=False))
    if on_cuda:
        configure_cuda_backend(dev)
    gpu_profile = get_cuda_gpu_profile(dev)

    shared_meta = dataset.shared_meta
    pos_meta = dataset.pos_meta
    neg_meta = dataset.neg_meta
    gap_priors = dataset.gap_priors
    cutoff_ts = pd.Timestamp(dataset.manifest["cutoff_date"]).normalize()

    prod_gap_prior = np.asarray(gap_priors["product_median_gap_days"], dtype=np.float32)
    prod_std_prior = np.asarray(gap_priors["product_std_gap_days"], dtype=np.float32)
    fallback_cust_gap = float(gap_priors["global_cust_median_gap_days"])
    fallback_cust_std = float(gap_priors["global_cust_std_gap_days"])

    prod_inputs_dev = _to_dev_prod_inputs(shared_meta["prod_inputs"], dev)
    n_train_bn = int(shared_meta["universe"]["trained_base_names"])
    n_bn_total = int(shared_meta["universe"]["num_base_names"])
    n_pos = len(pos_meta["customer_ids"])
    n_neg = len(neg_meta["customer_ids"])

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = _make_wave2_model(
        shared_meta,
        model_cfg,
        training_aux=True,
        seed=seed,
        dev=dev,
        product_pairwise_edges=None,
    )
    _apply_output_bias_init(model, float(loss_cfg["init_output_bias"]))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    use_esmm = bool(getattr(model, "esmm_order_gate", False))
    use_span_repl = bool(getattr(model, "span_replenishment_enabled", False))
    option_a = bool(model_cfg.get("option_a_unseen_head", True))
    separated_main = bool(model_cfg.get("separated_main_targets", True))
    unseen_head_weight = float(model_cfg.get("unseen_head_weight", 1.0))

    esmm_order_gate_params = (
        [
            p
            for n, p in model.named_parameters()
            if p.requires_grad and (n.startswith("esmm_order_gate_head.") or n.startswith("esmm_order_head."))
        ]
        if use_esmm
        else []
    )
    esmm_unseen_gate_params = (
        [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("esmm_unseen_gate_head.")]
        if use_esmm
        else []
    )
    isolated_clip_ids = {id(p) for p in esmm_order_gate_params} | {id(p) for p in esmm_unseen_gate_params}
    backbone_clip_params = (
        [p for p in trainable_params if id(p) not in isolated_clip_ids] if isolated_clip_ids else trainable_params
    )

    opt, optimizer_cfg = build_optimizer(
        trainable_params,
        optimizer_name=str(opt_cfg_req["optimizer"]),
        lr=float(opt_cfg_req["lr"]),
        momentum=float(opt_cfg_req.get("momentum", 0.9)),
        weight_decay=float(opt_cfg_req["weight_decay"]),
        nesterov=bool(opt_cfg_req.get("nesterov", True)),
        model=model,
        muon_lr=float(opt_cfg_req["muon_lr"]),
        muon_weight_decay=float(opt_cfg_req["muon_weight_decay"]),
        muon_momentum=float(opt_cfg_req["muon_momentum"]),
        muon_ns_steps=int(opt_cfg_req["muon_ns_steps"]),
        muon_heads_adamw=bool(opt_cfg_req.get("muon_heads_adamw", False)),
        muon_towers_adamw=bool(opt_cfg_req.get("muon_towers_adamw", False)),
    )

    if use_span_repl:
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
            print(f"[deploy-train] torch.compile unavailable ({type(exc).__name__}: {exc}); using eager mode.", flush=True)
            train_model = model

    eff_eta_min = min(float(STAGE2_ETA_MIN), float(optimizer_cfg["lr"]) * 0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, int(epochs), eta_min=eff_eta_min)

    # Exact T2-1 loss modules
    pos_weight = float(loss_cfg["pos_weight"])
    bce_weight = float(loss_cfg["bce_weight"])
    bce_reduction = str(loss_cfg["bce_reduction"])
    listwise_weight = float(loss_cfg["listwise_weight"])
    opt_a_lw = float(loss_cfg["opt_a_listwise_weight"])
    listwise_mode = str(loss_cfg["listwise_mode"])
    cfp_w = float(loss_cfg["confident_fp_weight"])
    cfp_g = float(loss_cfg["confident_fp_gamma"])
    opt_a_zero_w = float(loss_cfg["opt_a_zero_unseen_bce_weight"])
    use_opt_a_zero_mask = opt_a_zero_w != 1.0

    main_loss_fn = WeightedRankerLoss(
        pos_weight=pos_weight,
        listwise_weight=listwise_weight,
        bce_weight=bce_weight,
        bce_reduction=bce_reduction,
        listwise_mode=listwise_mode,
        confident_fp_weight=cfp_w,
        confident_fp_gamma=cfp_g,
        neg_date_bce_multiplier=1.0,
    ).to(dev)
    unseen_next_loss_fn = WeightedRankerLoss(
        pos_weight=pos_weight,
        listwise_weight=opt_a_lw,
        bce_weight=bce_weight,
        bce_reduction=bce_reduction,
        listwise_mode=listwise_mode,
        confident_fp_weight=cfp_w,
        confident_fp_gamma=cfp_g,
        neg_date_bce_multiplier=(opt_a_zero_w if use_opt_a_zero_mask else 1.0),
    ).to(dev)

    n_h_cfg = int(getattr(model, "num_item_future_horizons", NUM_ITEM_FUTURE_HORIZONS) or NUM_ITEM_FUTURE_HORIZONS)
    eff_mh_bce_ws = tuple(float(x) for x in loss_cfg["item_horizon_bce_weights"])
    eff_mh_lw_ws = tuple(float(x) for x in loss_cfg["item_horizon_listwise_weights"])
    eff_esmm_h_ord_ws = tuple(float(x) for x in loss_cfg["esmm_horizon_order_bce_weights"])
    eff_esmm_h_un_ws = tuple(float(x) for x in loss_cfg["esmm_horizon_unseen_gate_bce_weights"])
    esmm_order_bce_weight = float(loss_cfg["esmm_order_bce_weight"])
    esmm_unseen_gate_bce_weight = float(loss_cfg["esmm_unseen_gate_bce_weight"])

    item_horizon_loss_fn = [
        WeightedRankerLoss(
            pos_weight=1.0,
            listwise_weight=wl,
            bce_weight=wb,
            bce_reduction=bce_reduction,
            listwise_mode=listwise_mode,
            neg_date_bce_multiplier=1.0,
        ).to(dev)
        for wb, wl in zip(eff_mh_bce_ws, eff_mh_lw_ws, strict=True)
    ]
    unseen_item_horizon_loss_fn = item_horizon_loss_fn

    # Recency sample weighting anchored to full-data cutoff_ts
    all_days = torch.cat([pos_meta["prediction_days"], neg_meta["prediction_days"]], dim=0)
    all_w = compute_recency_sample_weights(
        all_days,
        train_cutoff=cutoff_ts,
        half_life_days=float(loss_cfg["recency_half_life_days"]),
        min_weight=float(loss_cfg["recency_min_weight"]),
    )
    pos_sample_weights = all_w[:n_pos]
    neg_sample_weights = all_w[n_pos:]

    eff_train_neg_keep_rate = float(dataset.train_neg_keep_rate)
    bayes_logit_shift_1d = float(dataset.bayes_logit_shift_1d)

    # Precompute exact full-population mean HT-IPW weights E[w_gate_h | valid] per future horizon
    pos_w_np = pos_sample_weights.detach().cpu().numpy().astype(np.float64)
    neg_w_np = neg_sample_weights.detach().cpu().numpy().astype(np.float64)
    pos_ht_w = pos_w_np * eff_train_neg_keep_rate
    neg_ht_w = neg_w_np
    pos_mh_tr = dataset.multi_horizon_data["pos_train"]
    neg_mh_tr = dataset.multi_horizon_data["neg_train"]
    pos_valid_all = pos_mh_tr["item_valid"].detach().cpu().numpy().astype(bool)
    neg_valid_all = neg_mh_tr["item_valid"].detach().cpu().numpy().astype(bool)
    pos_indptr = pos_mh_tr["item_csr_indptr"].detach().cpu().numpy()
    neg_indptr = neg_mh_tr["item_csr_indptr"].detach().cpu().numpy()
    pos_has_seen = (pos_meta["allowed_bn"].bool() & (~pos_meta["unseen_bn"].bool())).any(dim=-1).cpu().numpy()
    neg_has_seen = (neg_meta["allowed_bn"].bool() & (~neg_meta["unseen_bn"].bool())).any(dim=-1).cpu().numpy()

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
        (min(4, max(2, (os.cpu_count() or 4) // 3)) if (on_cuda and (n_pos + n_neg) >= 1024) else 0)
        if num_workers is None
        else max(0, int(num_workers))
    )
    eff_prefetch = max(1, int(prefetch_batches))
    pad_tail_batch = bool(on_cuda and compiled_active)
    cand_transfer_dtype = np.float16 if on_cuda else None

    gpu_train_store = try_build_gpu_resident_train_store(
        requested_mode=gpu_resident_data,
        dev=dev,
        pos_meta=pos_meta,
        neg_meta=neg_meta,
        pos_cand38_mm=dataset.pos_cand38,
        pos_extra5_mm=dataset.pos_extra5,
        neg_cand38_mm=dataset.neg_cand38,
        neg_extra5_mm=dataset.neg_extra5,
        pos_item_timing2_mm=dataset.pos_item_timing2,
        neg_item_timing2_mm=dataset.neg_item_timing2,
        pos_cust_timing4=dataset.pos_cust_timing4,
        neg_cust_timing4=dataset.neg_cust_timing4,
        pos_item_last10_mm=None,
        neg_item_last10_mm=None,
        pos_cust_extra3=None,
        neg_cust_extra3=None,
        include_due_delta_features=True,
        use_replenishment_timing_43=True,
        use_repeat_rich_44=False,
        product_prior_median_gap_days=prod_gap_prior,
        product_prior_std_gap_days=prod_std_prior,
        fallback_cust_median_gap_days=fallback_cust_gap,
        fallback_cust_std_gap_days=fallback_cust_std,
        pos_sample_weights=pos_sample_weights,
        neg_sample_weights=neg_sample_weights,
        need_aux_60d=False,
        multi_horizon_data=dataset.multi_horizon_data,
        span_replenishment_data=(dataset.span_replenishment_data if use_span_repl else None),
    )

    def _compute_step_loss_core(
        esmm_cond_main_logits: Optional[torch.Tensor],
        esmm_cond_unseen_logits: Optional[torch.Tensor],
        esmm_order_logits: Optional[torch.Tensor],
        esmm_any_unseen_logits: Optional[torch.Tensor],
        item_horizon_logits: Optional[torch.Tensor],
        unseen_item_horizon_logits: Optional[torch.Tensor],
        esmm_cond_item_horizon_logits: Optional[torch.Tensor],
        esmm_cond_unseen_item_horizon_logits: Optional[torch.Tensor],
        allowed_bn: torch.Tensor,
        unseen_bn: torch.Tensor,
        target_bn: torch.Tensor,
        full_window: Optional[torch.Tensor],
        first_observed: torch.Tensor,
        is_negative_date: torch.Tensor,
        sample_weight: Optional[torch.Tensor],
        valid_batch_mask: Optional[torch.Tensor],
        mh_item_targets: torch.Tensor,
        mh_item_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        neg_mask_1d = is_negative_date.bool()
        pos_mask_1d = ~neg_mask_1d
        pos_valid_mask = pos_mask_1d if valid_batch_mask is None else (pos_mask_1d & valid_batch_mask.bool())
        ret_valid_mask = ~first_observed.bool()
        if valid_batch_mask is not None:
            ret_valid_mask = ret_valid_mask & valid_batch_mask.bool()

        assert esmm_cond_main_logits is not None
        loss_dict = compute_wave2_weighted_separated_losses(
            main_logits=esmm_cond_main_logits,
            main_aux_60d_logits=None,
            gen_unseen_logits=(esmm_cond_unseen_logits if option_a else None),
            gen_unseen_aux_60d_logits=None,
            allowed_bn=allowed_bn,
            unseen_bn=unseen_bn,
            target_bn=target_bn,
            aux_60d_bn=torch.zeros_like(target_bn),
            full_window=(full_window if full_window is not None else torch.zeros_like(first_observed)),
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
        loss = loss_dict["loss"]
        assert loss is not None

        has_seen_1d = ((~unseen_bn.bool()) & allowed_bn.bool()).any(dim=-1)
        if esmm_order_bce_weight > 0.0 and esmm_order_logits is not None:
            loss = loss + esmm_order_bce_weight * esmm_order_bce_loss(
                esmm_order_logits[:, 0].float(),
                pos_mask_1d.float(),
                ret_valid_mask & has_seen_1d,
                sample_weight,
            )
        if esmm_unseen_gate_bce_weight > 0.0 and esmm_any_unseen_logits is not None:
            has_unseen_1d = (target_bn.bool() & unseen_bn.bool() & allowed_bn.bool()).any(dim=-1)
            loss = loss + esmm_unseen_gate_bce_weight * esmm_order_bce_loss(
                esmm_any_unseen_logits[:, 0].float(),
                has_unseen_1d.float(),
                ret_valid_mask & pos_mask_1d & has_seen_1d,
                sample_weight,
            )

        w_base_mh = (
            sample_weight.to(device=allowed_bn.device, dtype=torch.float32)
            if sample_weight is not None
            else torch.ones((allowed_bn.size(0),), dtype=torch.float32, device=allowed_bn.device)
        )
        esmm_h_gate_sw = w_base_mh * torch.where(pos_mask_1d, eff_train_neg_keep_rate, 1.0)
        mh_item_loss = compute_multi_horizon_item_losses(
            main_horizon_logits=item_horizon_logits,
            unseen_horizon_logits=(unseen_item_horizon_logits if option_a else None),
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
            esmm_order_future_logits=(esmm_order_logits[:, 1:] if esmm_order_logits is not None else None),
            esmm_any_unseen_future_logits=(esmm_any_unseen_logits[:, 1:] if esmm_any_unseen_logits is not None else None),
            esmm_cond_main_horizon_logits=esmm_cond_item_horizon_logits,
            esmm_cond_unseen_horizon_logits=(esmm_cond_unseen_item_horizon_logits if option_a else None),
            esmm_horizon_joint_loss_fn=None,
            esmm_horizon_order_bce_weight=eff_esmm_h_ord_ws,
            esmm_horizon_unseen_gate_bce_weight=eff_esmm_h_un_ws,
            esmm_horizon_gate_sample_weight=esmm_h_gate_sw,
            esmm_horizon_order_mean_weights=esmm_h_order_mean_ws,
            esmm_horizon_unseen_gate_mean_weights=esmm_h_unseen_gate_mean_ws,
        )
        loss = loss + mh_item_loss
        return loss, loss_dict.get("main_loss"), loss_dict.get("option_a_loss")

    step_loss_fn: Any = _compute_step_loss_core
    compiled_loss_active = False
    if compiled_active and on_cuda and hasattr(torch, "compile"):
        try:
            step_loss_fn = torch.compile(_compute_step_loss_core, mode=eff_compile_mode, dynamic=False)
            compiled_loss_active = True
        except Exception as exc:
            print(f"[deploy-train] step-loss torch.compile unavailable ({type(exc).__name__}: {exc}); eager loss.", flush=True)
            step_loss_fn = _compute_step_loss_core

    gpu_banner = _format_gpu_banner(
        on_cuda=on_cuda,
        gpu_profile=gpu_profile,
        gpu_train_store=gpu_train_store,
        compiled_loss_active=compiled_loss_active,
    )
    print(
        f"\n[deploy-train] release={release_id} recipe={recipe['recipe_id']} cutoff=<{cutoff_ts.date()} | "
        f"pos={n_pos:,} + neg={n_neg:,} (q_-={eff_train_neg_keep_rate:.6f}, shift_1d={bayes_logit_shift_1d:.4f}) | "
        f"n_bn={n_bn_total:,} (trained={n_train_bn:,}) | schedule_epochs={epochs} stop_epoch={stop_epoch} save_epochs={save_epochs} | "
        f"opt={optimizer_cfg['optimizer']}(muon_frac={optimizer_cfg.get('muon_param_fraction', 0.0):.4f}) | "
        f"dev={dev}, bf16={use_bf16}, compile={compiled_active}{gpu_banner}",
        flush=True,
    )

    def _build_cpu_batch(raw_idx: np.ndarray):
        if pad_tail_batch:
            g_idx, real_b = _pad_global_indices_for_tpu(raw_idx, int(batch_size))
            vbm_cpu = torch.arange(int(batch_size), dtype=torch.long) < real_b
        else:
            g_idx = raw_idx
            real_b = int(len(raw_idx))
            vbm_cpu = None
        inp_cpu, meta_cpu = build_mixed_wave2_batch(
            global_indices=g_idx,
            pos_meta=pos_meta,
            neg_meta=neg_meta,
            pos_cand38_mm=dataset.pos_cand38,
            pos_extra5_mm=dataset.pos_extra5,
            neg_cand38_mm=dataset.neg_cand38,
            neg_extra5_mm=dataset.neg_extra5,
            dev=dev,
            pos_item_timing2_mm=dataset.pos_item_timing2,
            neg_item_timing2_mm=dataset.neg_item_timing2,
            pos_cust_timing4=dataset.pos_cust_timing4,
            neg_cust_timing4=dataset.neg_cust_timing4,
            include_due_delta_features=True,
            use_replenishment_timing_43=True,
            use_repeat_rich_44=False,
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
        mh_cpu = materialize_mixed_multi_horizon_batch(
            global_indices=g_idx,
            n_pos=n_pos,
            pos_mh=dataset.multi_horizon_data["pos_train"],
            neg_mh=dataset.multi_horizon_data["neg_train"],
            n_bn=n_bn_total,
            dev=dev,
            pin_memory=on_cuda,
            transfer_to_device=False,
        )
        span_cpu = (
            materialize_mixed_span_batch(
                global_indices=g_idx,
                n_pos=n_pos,
                pos_span=dataset.span_replenishment_data["pos_train"],
                neg_span=dataset.span_replenishment_data["neg_train"],
                n_bn=n_bn_total,
                dev=dev,
                pin_memory=on_cuda,
                transfer_to_device=False,
            )
            if use_span_repl
            else None
        )
        return g_idx, real_b, vbm_cpu, inp_cpu, meta_cpu, mh_cpu, span_cpu

    gen = torch.Generator().manual_seed(seed)
    epoch_history: List[Dict[str, Any]] = []
    saved_checkpoints: Dict[str, Dict[str, Any]] = {}

    gap_priors_payload: Dict[str, Any] = {
        "global_cust_median_gap_days": fallback_cust_gap,
        "global_cust_std_gap_days": fallback_cust_std,
        "global_item_median_gap_days": float(gap_priors["global_item_median_gap_days"]),
        "global_item_std_gap_days": float(gap_priors["global_item_std_gap_days"]),
        "product_median_gap_days": prod_gap_prior,
        "product_std_gap_days": prod_std_prior,
        "cust_log_std_prior": float(gap_priors["cust_log_std_prior"]),
        "item_log_std_prior": float(gap_priors["item_log_std_prior"]),
        "train_cutoff": str(cutoff_ts),
    }

    est_steps_per_epoch = math.ceil((n_pos + n_neg) / max(1, int(batch_size)))
    for ep in range(1, stop_epoch + 1):
        ep_t0 = time.perf_counter()
        if on_cuda:
            torch.cuda.reset_peak_memory_stats(dev)
        model.train()
        train_rows = 0
        optimizer_steps = 0
        losses: List[float] = []
        main_losses: List[float] = []
        opt_a_losses: List[float] = []
        dev_loss_sum = torch.zeros((), dtype=torch.float32, device=dev) if on_cuda else None
        dev_main_sum = torch.zeros((), dtype=torch.float32, device=dev) if on_cuda else None
        dev_opt_a_sum = torch.zeros((), dtype=torch.float32, device=dev) if on_cuda else None
        dev_nonfinite = torch.zeros((), dtype=torch.bool, device=dev) if on_cuda else None
        dev_steps = 0
        dev_main_steps = 0
        dev_opt_a_steps = 0

        batch_iter = iter_mixed_pos_neg_indices(n_pos, n_neg, batch_size, gen)

        def _iter_dev_batches(store=gpu_train_store):
            if store is not None:
                yield from store.iter_epoch_batches(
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
                mh_dev = move_multi_horizon_batch_to_device(mh_cpu, dev, non_blocking=on_cuda)
                yield g_idx, real_b_i, vbm_dev, inp_dev, meta_dev, mh_dev

        for _g_idx, real_b, valid_batch_mask, inp, meta_b, mh_b in _iter_dev_batches():
            train_rows += real_b
            optimizer_steps += 1
            opt.zero_grad(set_to_none=True)

            with wave2_autocast_context(dev, use_bf16):
                res = train_model(**inp, prod_inputs=prod_inputs_dev, train_bn_limit=n_train_bn, return_aux=True)

            loss, step_main_loss, step_opt_a_loss = step_loss_fn(
                res.get("esmm_cond_main_logits"),
                res.get("esmm_cond_unseen_logits"),
                res.get("esmm_order_logits"),
                res.get("esmm_any_unseen_logits"),
                res.get("item_horizon_logits"),
                res.get("unseen_item_horizon_logits"),
                res.get("esmm_cond_item_horizon_logits"),
                res.get("esmm_cond_unseen_item_horizon_logits"),
                meta_b["allowed_bn"],
                meta_b["unseen_bn"],
                meta_b["target_bn"],
                meta_b["full_window"],
                meta_b["first_observed"],
                meta_b["is_negative_date"],
                meta_b["sample_weight"],
                valid_batch_mask,
                mh_b["mh_item_targets"],
                mh_b["mh_item_valid"],
            )

            if on_cuda:
                loss.backward()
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
                opt.step()
                assert dev_loss_sum is not None and dev_nonfinite is not None
                dev_loss_sum = dev_loss_sum + loss.detach()
                dev_steps += 1
                if step_main_loss is not None:
                    assert dev_main_sum is not None
                    dev_main_sum = dev_main_sum + step_main_loss.detach()
                    dev_main_steps += 1
                if step_opt_a_loss is not None:
                    assert dev_opt_a_sum is not None
                    dev_opt_a_sum = dev_opt_a_sum + step_opt_a_loss.detach()
                    dev_opt_a_steps += 1
                nf = (~torch.isfinite(loss.detach())) | (~torch.isfinite(grad_norm.detach()))
                if ord_gn is not None:
                    nf = nf | (~torch.isfinite(ord_gn.detach()))
                if un_gn is not None:
                    nf = nf | (~torch.isfinite(un_gn.detach()))
                dev_nonfinite = dev_nonfinite | nf
                if dev_steps % 500 == 0:
                    if bool(dev_nonfinite.item()):
                        raise FloatingPointError(f"Non-finite loss or grad_norm at epoch {ep} step {dev_steps}.")
                    step_avg = float((dev_loss_sum / max(dev_steps, 1)).item())
                    print(
                        f"[deploy-train:{release_id}] ep={ep:02d}/{stop_epoch:02d} "
                        f"step={dev_steps:,}/{est_steps_per_epoch:,} loss={step_avg:.4f} "
                        f"elapsed={time.perf_counter() - ep_t0:.1f}s",
                        flush=True,
                    )
            else:
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f"Non-finite loss at epoch {ep}: {loss.item()}")
                loss.backward()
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
                if not ok_gn:
                    raise FloatingPointError(f"Non-finite grad_norm at epoch {ep}.")
                opt.step()
                losses.append(float(loss.item()))
                if step_main_loss is not None:
                    main_losses.append(float(step_main_loss.item()))
                if step_opt_a_loss is not None:
                    opt_a_losses.append(float(step_opt_a_loss.item()))

        if on_cuda:
            assert dev_nonfinite is not None and dev_loss_sum is not None
            if bool(dev_nonfinite.item()):
                raise FloatingPointError(f"Non-finite loss or grad_norm detected during epoch {ep}.")
            mean_loss = float((dev_loss_sum / max(dev_steps, 1)).item())
            mean_main = float((dev_main_sum / max(dev_main_steps, 1)).item()) if dev_main_steps else 0.0
            mean_opt_a = float((dev_opt_a_sum / max(dev_opt_a_steps, 1)).item()) if dev_opt_a_steps else 0.0
            cuda_peak_bytes = int(torch.cuda.max_memory_allocated(dev))
        else:
            mean_loss = float(np.mean(losses)) if losses else 0.0
            mean_main = float(np.mean(main_losses)) if main_losses else 0.0
            mean_opt_a = float(np.mean(opt_a_losses)) if opt_a_losses else 0.0
            cuda_peak_bytes = 0

        lr_before_step = [float(pg["lr"]) for pg in opt.param_groups]
        sch.step()
        train_sec = time.perf_counter() - ep_t0

        saved_name: Optional[str] = None
        if ep in save_epochs:
            saved_name = save_epochs[ep]
            sel_name = ep_sel_names.get(ep, f"ep{ep}")
            sel_cal = (calibrators.get("selections") or {}).get(sel_name)
            inf_state = {k: v.detach().cpu() for k, v in strip_wave2b_training_aux(model.state_dict()).items()}
            ckpt_payload = {
                "epoch": ep,
                "run_name": recipe["run_name"],
                "recipe_id": recipe["recipe_id"],
                "release_id": str(release_id),
                "selection_role": sel_name,
                "cutoff_date": str(cutoff_ts),
                "deployment_full_data": True,
                "model_cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in model_cfg.items()},
                "gap_priors": gap_priors_payload,
                "train_neg_keep_rate": eff_train_neg_keep_rate,
                "bayes_logit_shift_1d": bayes_logit_shift_1d,
                "deployment_calibrator": sel_cal,
                "calibrator_source": calibrators.get("source"),
                "model_state_dict": inf_state,
            }
            dst_ckpt = ckpt_dir / saved_name
            atomic_torch_save(ckpt_payload, dst_ckpt)
            if sync_dir is not None:
                _atomic_sync_file(dst_ckpt, sync_dir)
                print(f"[deploy-train:{release_id}] Synced {saved_name} -> {sync_dir}", flush=True)
            saved_checkpoints[sel_name] = {
                "epoch": ep,
                "filename": saved_name,
                "path": str(dst_ckpt),
                "sha256": file_digest(dst_ckpt),
            }

        ep_rec = {
            "epoch": ep,
            "train_rows": train_rows,
            "optimizer_steps": optimizer_steps,
            "loss": mean_loss,
            "main_loss": mean_main,
            "option_a_loss": mean_opt_a,
            "lrs": lr_before_step,
            "train_seconds": train_sec,
            "cuda_train_peak_bytes": cuda_peak_bytes,
            "saved_checkpoint": saved_name,
        }
        epoch_history.append(ep_rec)
        print(
            f"[deploy-train:{release_id}] ep={ep:02d}/{stop_epoch:02d} (sched={epochs}) loss={mean_loss:.4f} "
            f"(main={mean_main:.3f} optA={mean_opt_a:.3f}) | rows={train_rows:,} steps={optimizer_steps:,} | "
            f"{train_sec:.1f}s"
            + (f" | peak={cuda_peak_bytes / 1024**3:.2f}GiB" if on_cuda else "")
            + (f" | SAVED {saved_name}" if saved_name else ""),
            flush=True,
        )

    gpu_resident_mode = gpu_train_store.mode if gpu_train_store is not None else "off"
    summary = {
        "release_id": str(release_id),
        "recipe_id": recipe["recipe_id"],
        "run_name": recipe["run_name"],
        "deployment_full_data": True,
        "git_sha": _current_git_sha(),
        "cutoff_date": str(cutoff_ts),
        "prepared_manifest_identity": dataset.manifest.get("identity"),
        "seed": seed,
        "epochs": epochs,
        "executed_epochs": stop_epoch,
        "batch_size": batch_size,
        "device": gpu_profile.name if on_cuda else str(dev),
        "bf16": use_bf16,
        "compiled_model": compiled_active,
        "compiled_loss": compiled_loss_active,
        "gpu_resident_mode": gpu_resident_mode,
        "num_base_names": n_bn_total,
        "trained_base_names": n_train_bn,
        "pos_baskets": n_pos,
        "neg_baskets": n_neg,
        "train_neg_keep_rate": eff_train_neg_keep_rate,
        "bayes_logit_shift_1d": bayes_logit_shift_1d,
        "model_cfg": model_cfg,
        "optimizer_config": optimizer_cfg,
        "loss_config": loss_cfg,
        "calibrators": calibrators,
        "saved_checkpoints": saved_checkpoints,
        "epoch_history": epoch_history,
        "training_seconds": float(time.perf_counter() - t_total),
    }
    summary_dst = ckpt_dir / "deployment_training_summary.json"
    atomic_json(summary, summary_dst, overwrite=True)
    if sync_dir is not None:
        _atomic_sync_file(summary_dst, sync_dir)
    print(
        f"[deploy-train] Completed {stop_epoch}/{epochs} epochs in {summary['training_seconds'] / 60:.1f}m -> "
        f"{summary_dst}",
        flush=True,
    )
    gpu_train_store = None
    train_model = None
    model = None
    opt = None
    prod_inputs_dev = None
    gc.collect()
    if on_cuda:
        torch.cuda.empty_cache()
    return summary
