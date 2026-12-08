"""Configuration, pinned T2-1 production recipe, and carried-over OOF calibrators for deployment training."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from recommender.artifacts import file_digest
from recommender.experiments.v2_full.config import (
    COMPANY_TEXT_PARQUET_PATH as DEV_COMPANY_TEXT_PARQUET_PATH,
    RAW_CUSTOMERS_PATH,
    RAW_ITEMS_PATH,
    RAW_WORKBOOK_PATH,
    SEED,
    SEQ_QTY_CAP_CANONICAL,
    STAGE2_BATCH_SIZE,
    STAGE2_ETA_MIN,
    STAGE2_GRAD_CLIP_NORM,
    VOLUME_UNITS_VERSION,
)

# Isolated roots — NEVER overlap with dev/validation research artifacts
DEPLOYMENT_DATA_ROOT = Path("data/v2_full/deployment")
DEPLOYMENT_INTERIM_ROOT = DEPLOYMENT_DATA_ROOT / "interim"
DEPLOYMENT_PREPARED_ROOT = DEPLOYMENT_DATA_ROOT / "prepared"
DEPLOYMENT_CHECKPOINT_ROOT = Path("checkpoints/v2_full_deployment")
RELEASE_ROOT = Path("release")

FULL_CLEANED_PURCHASES_NAME = "cleaned_full_purchases.csv"
FULL_COMMERCIAL_PARQUET_NAME = "commercial_full_events.parquet"
FULL_COMPANY_TEXT_PARQUET_NAME = "company_text_bge_m3_full.parquet"
FULL_BN_STATIC_CACHE_NAME = "bn_static_full.pt"

# Pinned T2-1 (`w2_2mem_neg50_mh_rcr_muon_ep7_all_muon_span_esmm`) production recipe
# Exact match to validated T2-1 (`cache_match=True`, `canonical_liters_kg_v2`, 5-span ESMM, All-Muon)
T2_1_DEPLOYMENT_RECIPE: Dict[str, Any] = {
    "recipe_id": "t2_1_span_esmm_all_muon",
    "run_name": "deploy_v2_full_t2_1_span_esmm_all_muon",
    "description": (
        "T2-1 5-Span ESMM Wave2BE2ERanker (canonical_liters_kg_v2, uniform-calendar neg50, "
        "4 disjoint item horizons, All-Muon, 7-epoch cosine schedule saving Ep 1/2/4)"
    ),
    "seed": SEED,
    "epochs": 7,
    "batch_size": STAGE2_BATCH_SIZE,
    "save_epochs": {
        1: "best_calibrated.pt",
        2: "best_discovery.pt",
        4: "best_ndcg.pt",
    },
    "epoch_selection_names": {
        1: "calibrated",
        2: "discovery",
        4: "ndcg",
    },
    "primary_selection": "ndcg",
    "volume_units": VOLUME_UNITS_VERSION,
    "seq_qty_cap_canonical": SEQ_QTY_CAP_CANONICAL,
    "neg_order_share": 0.50,
    "neg_to_pos_ratio": 1.0,
    "sampling_mode": "uniform_calendar",
    "min_pool_size": 100,
    "model_cfg": {
        "d_model": 128,
        "num_heads": 8,
        "memory_layers": 2,
        "memory_ffn_dim": 384,
        "mlp_widths": [384, 192, 96],
        "attr_emb_dim": 16,
        "dropout": 0.12,
        "seq_len": 32,
        "pure_v_query": True,
        "include_due_delta_features": True,
        "use_replenishment_timing_43": True,
        "num_candidate_features": 43,
        "num_customer_features": 11,
        "num_pairwise_bias_features": 43,
        "cust_mlp_feature_indices": [],
        "option_a_unseen_head": True,
        "unseen_dropout_cold_prob": 0.0,
        "separated_main_targets": True,
        "unseen_head_weight": 1.0,
        "use_repeat_rich_44": False,
        "aux_60d_enabled": False,
        "num_item_future_horizons": 4,
        "num_cust_cycle_horizons": 0,
        "esmm_order_gate": True,
        "span_replenishment_enabled": True,
        "top32_prm_reranker": False,
        "self_attn_hist_bias": False,
        "prm_decoupled": False,
        "prm_tower_grad": False,
    },
    "optimizer_cfg": {
        "optimizer": "muon",
        "lr": 1e-3,
        "muon_lr": 4e-4,
        "weight_decay": 1e-2,
        "muon_weight_decay": 0.1,
        "muon_momentum": 0.95,
        "muon_ns_steps": 5,
        "momentum": 0.9,
        "nesterov": True,
        "muon_heads_adamw": False,
        "muon_towers_adamw": False,
    },
    "loss_cfg": {
        "pos_weight": 1.0,
        "bce_weight": 0.7,
        "bce_reduction": "sum_per_basket",
        "listwise_weight": 1.0,
        "opt_a_listwise_weight": 1.0,
        "listwise_mode": "rcr",
        "aux_60d_enabled": False,
        "confident_fp_weight": 0.0,
        "confident_fp_gamma": 2.0,
        "neg_date_bce_multiplier": 1.0,
        "opt_a_zero_unseen_bce_weight": 1.0,
        "init_output_bias": -6.0,
        "recency_half_life_days": 365.0,
        "recency_min_weight": 0.1,
        "multi_horizon_cycles": True,
        "item_horizon_bce_weight": 0.15,
        "item_horizon_listwise_weight": 0.15,
        "item_horizon_bce_weights": [0.15, 0.15, 0.15, 0.15],
        "item_horizon_listwise_weights": [0.15, 0.15, 0.15, 0.15],
        "esmm_order_gate": True,
        "esmm_order_bce_weight": 0.5,
        "esmm_unseen_gate_bce_weight": 0.25,
        "esmm_joint_bce_weight": 0.0,
        "esmm_horizon_order_bce_weight": 0.15,
        "esmm_horizon_unseen_gate_bce_weight": 0.075,
        "esmm_horizon_joint_bce_weight": 0.0,
        "esmm_horizon_order_bce_weights": [0.15, 0.15, 0.15, 0.15],
        "esmm_horizon_unseen_gate_bce_weights": [0.075, 0.075, 0.075, 0.075],
        "esmm_horizon_joint_bce_weights": [0.0, 0.0, 0.0, 0.0],
        "cust_cycle_bce_weight": 0.0,
        "cust_cycle_pair_weight": 0.0,
    },
}

DEPLOYMENT_RECIPES: Dict[str, Dict[str, Any]] = {
    "t2_1": T2_1_DEPLOYMENT_RECIPE,
    "t2_1_span_esmm_all_muon": T2_1_DEPLOYMENT_RECIPE,
}

# Verified carried-over OOF calibrators from the validated T2-1 (`span_esmm`, seed=42) run
# (`w2_2mem_neg50_mh_rcr_muon_ep7_all_muon_span_esmm_seed42.json`, Val 2026-02-01..2026-06-30).
# For future bi-monthly retrainings, pass `--val-summary-json <fresh_val_summary.json>` to override.
DEFAULT_T2_1_VALIDATION_CALIBRATORS: Dict[str, Any] = {
    "source": "embedded_verified_t2_1_val_2026_02_01_to_2026_06_30",
    "source_run_name": "w2_2mem_neg50_mh_rcr_muon_ep7_all_muon_span_esmm",
    "source_seed": 42,
    "validation_window": "2026-02-01..2026-06-30",
    "selections": {
        "calibrated": {
            "epoch": 1,
            "ranking_affine": {
                "a": 1.08,
                "b": 0.15137231582442906,
                "val_ndcg@10": 0.654163,
                "val_recall@10": 0.819612,
                "val_new_hits@10": 1172,
            },
            "platt_50_50": {
                "a_order": 1.0831218750479414,
                "b_order": 0.31936487626322296,
                "a_unseen_gate": 1.0324025898706637,
                "b_unseen_gate": 0.011472739817862322,
            },
            "platt_returning_calendar": {
                "a_order": 1.159444223369056,
                "b_order": -4.095221497011968,
                "a_unseen_gate": 1.1192247156354342,
                "b_unseen_gate": 0.22535104425878805,
            },
        },
        "discovery": {
            "epoch": 2,
            "ranking_affine": {
                "a": 0.69,
                "b": -1.7212808721912043,
                "val_ndcg@10": 0.656087,
                "val_recall@10": 0.821968,
                "val_new_hits@10": 1216,
                "val_pure_unseen_hits@10": 2280,
            },
            "platt_50_50": {
                "a_order": 1.0812466870669208,
                "b_order": 0.3452417908978097,
                "a_unseen_gate": 0.9222045865147241,
                "b_unseen_gate": -0.061165850315711305,
            },
            "platt_returning_calendar": {
                "a_order": 1.0955820719466753,
                "b_order": -4.068054696766543,
                "a_unseen_gate": 0.9880385880500441,
                "b_unseen_gate": 0.13289358168565285,
            },
        },
        "ndcg": {
            "epoch": 4,
            "ranking_affine": {
                "a": 0.74,
                "b": -1.4361822878656474,
                "val_ndcg@10": 0.656144,
                "val_recall@10": 0.820851,
                "val_new_hits@10": 1168,
                "val_pure_unseen_hits@10": 2153,
            },
            "platt_50_50": {
                "a_order": 1.06726502548323,
                "b_order": 0.24332423812562076,
                "a_unseen_gate": 0.9280241786989796,
                "b_unseen_gate": 0.06430682929205166,
            },
            "platt_returning_calendar": {
                "a_order": 1.0465509288112744,
                "b_order": -4.1678281983292305,
                "a_unseen_gate": 0.9856885065281173,
                "b_unseen_gate": 0.2548710308493863,
            },
        },
    },
}


def get_deployment_recipe(name: str = "t2_1") -> Dict[str, Any]:
    """Return a deep copy of a registered deployment recipe."""
    key = str(name).strip().lower()
    if key not in DEPLOYMENT_RECIPES:
        raise ValueError(f"Unknown deployment recipe {name!r}; expected one of {sorted(DEPLOYMENT_RECIPES)}.")
    return deepcopy(DEPLOYMENT_RECIPES[key])


def extract_calibrators_from_validation_summary(summary_path: Path) -> Dict[str, Any]:
    """Extract carried-over OOF ranking affine and Platt gate calibrators from a validation summary JSON."""
    path = Path(summary_path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    sels = doc.get("selections")
    if not isinstance(sels, Mapping):
        raise ValueError(f"Validation summary {path} missing 'selections' block.")

    out_sels: Dict[str, Any] = {}
    for sel_name in ("calibrated", "discovery", "ndcg"):
        sb = sels.get(sel_name)
        if not isinstance(sb, Mapping):
            continue
        pb = (sb.get("positive_only_benchmark") or {}).get("oof_ranking_affine") or {}
        bm = pb.get("bn_metrics") or {}
        pu = (pb.get("pure_unseen") or {}).get("overall") or {}
        ra_fit = ((sb.get("oof_ranking_affine") or {}).get("affine_oof_calibration") or {}).get("deployment_full_fit") or {}
        p50_fit = ((sb.get("oof_prob_calibrated") or {}).get("platt_oof_calibration") or {}).get("deployment_full_fit") or {}
        pcal_fit = (
            (((sb.get("returning_calendar_eval") or {}).get("oof_prob_calibrated") or {}).get("platt_oof_calibration") or {}).get(
                "deployment_full_fit"
            )
            or {}
        )
        out_sels[sel_name] = {
            "epoch": int(sb.get("epoch", 0)),
            "ranking_affine": {
                "a": float(ra_fit.get("a", 1.0)),
                "b": float(ra_fit.get("b", 0.0)),
                "val_ndcg@10": float(bm.get("bn_ndcg@10", 0.0)),
                "val_recall@10": float(bm.get("bn_recall@10", 0.0)),
                "val_new_hits@10": int(bm.get("true_new_bn_hits@10", 0)),
                "val_pure_unseen_hits@10": int(pu.get("pure_unseen_hits@10", 0)),
            },
            "platt_50_50": {k: float(v) for k, v in p50_fit.items() if isinstance(v, (int, float))},
            "platt_returning_calendar": {k: float(v) for k, v in pcal_fit.items() if isinstance(v, (int, float))},
        }
    if not out_sels:
        raise ValueError(f"No valid selections extracted from validation summary {path}.")
    return {
        "source": str(path),
        "source_sha256": file_digest(path),
        "source_run_name": str(doc.get("run_name", "")),
        "source_seed": int(doc.get("seed", SEED)),
        "source_train_cutoff": str(doc.get("train_cutoff", "")),
        "source_test_start": str(doc.get("test_start", "")),
        "selections": out_sels,
    }


def resolve_deployment_calibrators(val_summary_json: Optional[Path] = None) -> Dict[str, Any]:
    """Load carried-over OOF calibrators from `val_summary_json` or fall back to verified embedded T2-1 defaults."""
    if val_summary_json is not None:
        return extract_calibrators_from_validation_summary(val_summary_json)
    return deepcopy(DEFAULT_T2_1_VALIDATION_CALIBRATORS)


__all__ = [
    "DEFAULT_T2_1_VALIDATION_CALIBRATORS",
    "DEPLOYMENT_CHECKPOINT_ROOT",
    "DEPLOYMENT_DATA_ROOT",
    "DEPLOYMENT_INTERIM_ROOT",
    "DEPLOYMENT_PREPARED_ROOT",
    "DEPLOYMENT_RECIPES",
    "DEV_COMPANY_TEXT_PARQUET_PATH",
    "FULL_BN_STATIC_CACHE_NAME",
    "FULL_CLEANED_PURCHASES_NAME",
    "FULL_COMMERCIAL_PARQUET_NAME",
    "FULL_COMPANY_TEXT_PARQUET_NAME",
    "RAW_CUSTOMERS_PATH",
    "RAW_ITEMS_PATH",
    "RAW_WORKBOOK_PATH",
    "RELEASE_ROOT",
    "SEED",
    "SEQ_QTY_CAP_CANONICAL",
    "STAGE2_BATCH_SIZE",
    "STAGE2_ETA_MIN",
    "STAGE2_GRAD_CLIP_NORM",
    "T2_1_DEPLOYMENT_RECIPE",
    "VOLUME_UNITS_VERSION",
    "extract_calibrators_from_validation_summary",
    "get_deployment_recipe",
    "resolve_deployment_calibrators",
]
