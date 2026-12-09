"""Production live inference engine & HTTP serving layer for sealed `release/<release_id>/` bundles.

Loads the active immutable release bundle (`release/ACTIVE_RELEASE.json` -> `release/v2_full_YYYYMM/`),
verifies SHA-256 digests, reuses `precomputed_v_bn_<selection>.pt` (zero ProductTower compute per request),
and computes 100% training-serving-exact causal (`< as_of_date`) features over all active formulations:
  - `cand_43` (`cand_38` via `NativeBaseNameFeatureEngine` + `extra_cand_5` + `item_timing_2`)
  - `cust_11` (`CUST_7` + `cust_timing_4`)
  - 32-event canonical-volume (`canonical_liters_kg_v2`, `log1p(2000)`) sequence
  - v5 EWMA Fenton-Wilkinson Log-Normal 5-span features (`cust_span_feats` + `item_repl_params`)
    using the sealed full-data EB `gap_priors.pt`
  - Analytic `bayes_logit_shift_1d` (`log q_-`) applied to the 1d ESMM order gate + optional
    carried-over OOF Platt returning-calendar probability (`calibrators.json`).

Supports:
  - Instant switching between sealed checkpoints (`ndcg` Ep 4 / `discovery` Ep 2 / `calibrated` Ep 1)
  - Zero-downtime hot-reload (`reload_if_changed`) when `release/ACTIVE_RELEASE.json` is swapped
  - Single-customer (`live_infer`), batch (`predict_batch`), company search (`search_companies`),
    and a built-in REST API + interactive dashboard server (`create_deployment_server`).
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import platform
import random
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import torch

from recommender.artifacts import file_digest
from recommender.catalogue import RollingCandidatePool
from recommender.experiments.roadmap_v2.native_base_name import (
    NativeBaseNameFeatureEngine,
    observed_pack_ids,
)
from recommender.experiments.roadmap_v2.parsed_spec_features import parse_company_equipment_domains
from recommender.experiments.static_enrichment.metadata import (
    load_enriched_catalogue,
    load_enriched_companies,
)
from recommender.scope import actual_purchase_mask
from recommender.experiments.v2_full.demo_engine import (
    C42_IDX,
    HORIZON_KEYS,
    ITEM_FUTURE_HORIZON_NAMES,
    SUPPORTED_RANKING_MODES,
    U11_IDX,
    _cumulative_from_disjoint,
    _noisy_or_any_buy,
    _sigmoid_scalar,
    _wait_indicator,
)
from recommender.experiments.v2_full.extra_features import (
    CF_RECENCY_HALF_LIFE_DAYS,
    NUM_EXTRA_CAND_FEATURES,
    _RollingWindowCounter,
    assemble_cand_42,
)
from recommender.experiments.v2_full.replenishment_timing import (
    NUM_CAND_43_TIMING_FEATURES,
    NUM_CUST_11_TIMING_FEATURES,
    SEQ_QTY_CAP_CANONICAL,
    _build_pid_to_bn_and_pack_vol,
    _customer_timing,
    _item_timing,
    convert_purchases_to_canonical_volume,
)
from recommender.experiments.v2_full.span_replenishment import (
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
from recommender.experiments.v2_full.wave2b_models import (
    Wave2BE2ERanker,
    _infer_wave2_cfg_from_state,
    combine_esmm_logits,
    combine_esmm_unseen_logits,
    strip_wave2b_training_aux,
)
from recommender.sequences import PURCHASE_DATE_ORIGIN
from recommender.text import get_company_text, load_cached_embeddings, load_text_encoder

from .config import (
    DEPLOYMENT_INTERIM_ROOT,
    DEV_COMPANY_TEXT_PARQUET_PATH,
    FULL_CLEANED_PURCHASES_NAME,
    FULL_COMMERCIAL_PARQUET_NAME,
    FULL_COMPANY_TEXT_PARQUET_NAME,
    RAW_CUSTOMERS_PATH,
    RAW_ITEMS_PATH,
    RELEASE_ROOT,
)

ACTIVE_POINTER_FILENAME = "ACTIVE_RELEASE.json"
RELEASE_BUNDLE_SCHEMA_VERSION = "v2_full_release_bundle_v1"

_FAR_FUTURE_CUTOFF = pd.Timestamp("2100-01-01")
_LN2_OVER_CF_HL = math.log(2.0) / float(CF_RECENCY_HALF_LIFE_DAYS)


def aligned_commercial_events(
    events: pd.DataFrame, purchases: pd.DataFrame, *, test_start: pd.Timestamp = _FAR_FUTURE_CUTOFF
) -> pd.DataFrame:
    """Require the commercial lines to reconstruct exactly the cleaned paid-sale timeline."""
    paid = events.loc[actual_purchase_mask(events)].copy()
    keys = ["customer_id", "purchase_date", "product_id"]
    paid["customer_id"] = paid["customer_id"].astype(str).str.strip()
    paid["product_id"] = paid["product_id"].astype(str).str.strip()
    paid["purchase_date"] = pd.to_datetime(paid["purchase_date"], format="mixed").dt.normalize().astype("datetime64[ns]")
    purch = purchases[keys + ["quantity"]].copy()
    purch["customer_id"] = purch["customer_id"].astype(str).str.strip()
    purch["product_id"] = purch["product_id"].astype(str).str.strip()
    purch["purchase_date"] = pd.to_datetime(purch["purchase_date"], format="mixed").dt.normalize().astype("datetime64[ns]")
    totals = paid.groupby(keys).quantity.sum().sort_index()
    expected = purch.set_index(keys).quantity.sort_index()
    if not totals.index.equals(expected.index) or not np.allclose(totals, expected, rtol=1e-7, atol=1e-7):
        raise ValueError("Commercial and cleaned purchase snapshots disagree.")
    settlements = pd.to_datetime(paid["full_payment_date"], errors="coerce")
    incomplete = settlements.isna() | settlements.ge(test_start)
    incomplete_basket = incomplete.groupby([paid.customer_id, paid.purchase_date]).transform("any")
    paid["full_payment_date"] = settlements.mask(incomplete_basket)
    return paid


def get_device(requested_device: Optional[str] = None) -> torch.device:
    """Select compute device with automatic MPS/CUDA/CPU detection."""
    if requested_device is not None:
        return torch.device(requested_device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_customer_metadata(
    companies_df: pd.DataFrame, vocabs: Mapping[str, Mapping[str, int]]
) -> Dict[str, Dict[str, int]]:
    """Look up company attributes using the fitted deployment vocabularies."""
    return {
        str(row.customer_id): {
            "city_id": vocabs["city_vocab"].get(str(row.city).strip(), 0),
            "region_id": vocabs["region_vocab"].get(str(row.region_code).strip(), 0),
            "industry_id": vocabs["industry_vocab"].get(str(row.industry_branch).strip(), 0),
        }
        for row in companies_df.itertuples(index=False)
    }


def _load_ranker_for_checkpoint(
    ckpt_payload: Mapping[str, Any],
    universe_and_vocabs: Mapping[str, Any],
    dev: torch.device,
) -> Tuple[Wave2BE2ERanker, Dict[str, Any]]:
    """Instantiate & strictly load a sealed `Wave2BE2ERanker` checkpoint for live inference."""
    raw_state = ckpt_payload["model_state_dict"]
    eff_cfg = _infer_wave2_cfg_from_state(raw_state, dict(ckpt_payload["model_cfg"]))
    vocabs = universe_and_vocabs["vocabs"]
    enrichment = universe_and_vocabs["enrichment"]
    attr_vocab_sizes = {k: len(v) for k, v in enrichment["product_vocabs"].items()}
    n_demand = int(
        raw_state["product_tower.demand_proj.0.weight"].shape[1]
        if "product_tower.demand_proj.0.weight" in raw_state
        else 65
    )
    model = Wave2BE2ERanker(
        product_attr_vocab_sizes=attr_vocab_sizes,
        num_cities=len(vocabs["city_vocab"]) + 1,
        num_regions=len(vocabs["region_vocab"]) + 1,
        num_industries=len(vocabs["industry_vocab"]) + 1,
        num_demand_features=n_demand,
        num_candidate_features=int(eff_cfg.get("num_candidate_features", NUM_CAND_43_TIMING_FEATURES)),
        num_customer_features=int(eff_cfg.get("num_customer_features", NUM_CUST_11_TIMING_FEATURES)),
        num_pairwise_bias_features=int(eff_cfg.get("num_pairwise_bias_features", NUM_CAND_43_TIMING_FEATURES)),
        pure_v_query=bool(eff_cfg.get("pure_v_query", True)),
        option_a_unseen_head=bool(eff_cfg.get("option_a_unseen_head", True)),
        unseen_dropout_cold_prob=0.0,
        unseen_attn_aux_enabled=False,
        d_model=int(eff_cfg.get("d_model", 128)),
        num_heads=int(eff_cfg.get("num_heads", 8)),
        memory_ffn_dim=int(eff_cfg.get("memory_ffn_dim", 384)),
        memory_layers=int(eff_cfg.get("memory_layers", 2)),
        max_seq_len=int(eff_cfg.get("seq_len", 32)),
        mlp_widths=tuple(int(w) for w in eff_cfg.get("mlp_widths", (384, 192, 96))),
        attr_emb_dim=int(eff_cfg.get("attr_emb_dim", 16)),
        dropout=float(eff_cfg.get("dropout", 0.12)),
        aux_60d_enabled=False,
        num_item_future_horizons=int(eff_cfg.get("num_item_future_horizons", 4)),
        num_cust_cycle_horizons=0,
        cust_mlp_feature_indices=tuple(int(i) for i in eff_cfg.get("cust_mlp_feature_indices", ())),
        esmm_order_gate=bool(eff_cfg.get("esmm_order_gate", True)),
        span_replenishment_enabled=bool(eff_cfg.get("span_replenishment_enabled", True)),
        top32_prm_reranker=bool(eff_cfg.get("top32_prm_reranker", False)),
        self_attn_hist_bias=bool(eff_cfg.get("self_attn_hist_bias", False)),
        prm_decoupled=bool(eff_cfg.get("prm_decoupled", False)),
        prm_tower_grad=bool(eff_cfg.get("prm_tower_grad", False)),
    ).to(dev)
    model.load_state_dict(strip_wave2b_training_aux(raw_state), strict=True)
    model.eval()
    return model, eff_cfg


def resolve_active_release_dir(
    *,
    release_root: Path = RELEASE_ROOT,
    bundle_dir: Optional[Path] = None,
    selection: Optional[str] = None,
) -> Tuple[Path, str, str, Dict[str, Any]]:
    """Resolve `(bundle_dir, release_id, selection, manifest)` from an explicit dir or `ACTIVE_RELEASE.json`."""
    pointer_selection: Optional[str] = None
    if bundle_dir is not None:
        bdir = Path(bundle_dir)
    else:
        rel_root = Path(release_root)
        pointer_path = rel_root / ACTIVE_POINTER_FILENAME
        if not pointer_path.is_file():
            raise FileNotFoundError(
                f"Active release pointer not found at {pointer_path}. "
                "Activate a release bundle or pass `--bundle-dir release/<release_id>`."
            )
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        active_id = str(pointer.get("active_release_id") or "").strip()
        if not active_id:
            raise ValueError(f"Invalid active release pointer at {pointer_path}: missing active_release_id.")
        pointer_selection = str(pointer.get("primary_selection") or "").strip() or None
        cand_in_root = rel_root / active_id
        raw_dir = Path(pointer.get("active_bundle_dir", "")) if pointer.get("active_bundle_dir") else cand_in_root
        bdir = cand_in_root if cand_in_root.is_dir() else raw_dir

    manifest_path = bdir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Release manifest not found at {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != RELEASE_BUNDLE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported release bundle schema: {manifest.get('schema_version')!r}")

    release_id = str(manifest.get("release_id") or bdir.name)
    eff_selection = str(selection or pointer_selection or manifest.get("primary_selection") or "ndcg").strip().lower()
    available = manifest.get("checkpoints") or {}
    if eff_selection not in available:
        raise ValueError(
            f"Requested selection {eff_selection!r} not in release {release_id!r} checkpoints {sorted(available)}."
        )
    return bdir, release_id, eff_selection, manifest


class _LiveExtraCand5Engine:
    """Exact point-in-time (`event_day < query_day`) causal `extra_cand_5` feature engine for live inference.

    Computes the identical 5 features used during training (`extra_features.py`):
      0. `mgr_base_name_share_30d`
      1. `mgr_industry_base_name_share_90d`
      2. `region_base_name_share_90d`
      3. `full_cf_cosine`
      4. `full_cf_recency_weighted`

    Pre-advances cleanly for live queries (`>= max_event_day + 1`) and transparently resets & replays
    when a historical query moves backward in time.
    """

    def __init__(
        self,
        commercial_events: pd.DataFrame,
        universe: Mapping[str, Any],
        customer_region_map: Mapping[str, int],
        customer_industry_map: Mapping[str, int],
    ) -> None:
        self.n_bn = int(universe["num_base_names"])
        all_pid_to_bn = universe["all_pid_to_bn"]
        bn_to_idx = universe["bn_to_idx"]
        self._region_map = dict(customer_region_map)
        self._industry_map = dict(customer_industry_map)

        ev = commercial_events.copy()
        if not ev.empty:
            ev["purchase_date"] = pd.to_datetime(ev["purchase_date"], format="mixed").dt.normalize()
            ev["customer_id"] = ev["customer_id"].astype(str).str.strip()
            ev["product_id"] = ev["product_id"].astype(str).str.strip()
            ev["bn_idx"] = ev["product_id"].map(all_pid_to_bn).map(bn_to_idx)
            ev = ev.dropna(subset=["bn_idx"]).copy()
            ev["bn_idx"] = ev["bn_idx"].astype(np.int32)
            ev["day"] = (ev["purchase_date"] - PURCHASE_DATE_ORIGIN).dt.days.astype(np.int32)
            if "manager_id" in ev.columns:
                ev["manager_id"] = ev["manager_id"].fillna("").astype(str).str.strip()
            else:
                ev["manager_id"] = ""
            ev = ev.sort_values(["day", "customer_id", "bn_idx", "manager_id"], kind="mergesort")
            ev = ev.drop_duplicates(subset=["day", "customer_id", "bn_idx"], keep="last").reset_index(drop=True)
            self._ev_days = ev["day"].to_numpy(dtype=np.int32)
            self._ev_cids = ev["customer_id"].tolist()
            self._ev_bns = ev["bn_idx"].to_numpy(dtype=np.int32)
            self._ev_mgrs = ev["manager_id"].tolist()
            self._ev_regs = np.array([int(self._region_map.get(c, 0)) for c in self._ev_cids], dtype=np.int32)
            self._ev_inds = np.array([int(self._industry_map.get(c, 0)) for c in self._ev_cids], dtype=np.int32)
        else:
            self._ev_days = np.empty(0, dtype=np.int32)
            self._ev_cids = []
            self._ev_bns = np.empty(0, dtype=np.int32)
            self._ev_mgrs = []
            self._ev_regs = np.empty(0, dtype=np.int32)
            self._ev_inds = np.empty(0, dtype=np.int32)

        self._n_events = len(self._ev_days)
        self._reset_state()

    def _reset_state(self) -> None:
        self._ev_ptr = 0
        self._last_query_day: Optional[int] = None
        self._mgr_30 = _RollingWindowCounter(30, self.n_bn)
        self._mgr_ind_90 = _RollingWindowCounter(90, self.n_bn)
        self._reg_90 = _RollingWindowCounter(90, self.n_bn)
        self._cust_last_mgr: Dict[str, str] = {}
        self._cust_seen_bns: Dict[str, List[int]] = {}
        self._cust_seen_sets: Dict[str, set[int]] = {}
        self._cust_last_bn_day: Dict[str, Dict[int, int]] = {}
        self._cooc = np.zeros((self.n_bn, self.n_bn), dtype=np.float32)
        self._deg = np.zeros(self.n_bn, dtype=np.float32)
        self._cf_dirty = False
        self._sim_mat = np.zeros((self.n_bn, self.n_bn), dtype=np.float32)

    def advance_to(self, query_day: int) -> None:
        q_day = int(query_day)
        if self._last_query_day is not None and q_day < self._last_query_day:
            self._reset_state()
        self._last_query_day = q_day

        while self._ev_ptr < self._n_events and int(self._ev_days[self._ev_ptr]) < q_day:
            d = int(self._ev_days[self._ev_ptr])
            cid = self._ev_cids[self._ev_ptr]
            bn = int(self._ev_bns[self._ev_ptr])
            mgr = self._ev_mgrs[self._ev_ptr]
            reg = int(self._ev_regs[self._ev_ptr])
            ind = int(self._ev_inds[self._ev_ptr])

            if mgr:
                self._cust_last_mgr[cid] = mgr
                self._mgr_30.add(d, mgr, bn)
                if ind > 0:
                    self._mgr_ind_90.add(d, (mgr, ind), bn)
            if reg > 0:
                self._reg_90.add(d, reg, bn)

            last_map = self._cust_last_bn_day.get(cid)
            if last_map is None:
                last_map = {}
                self._cust_last_bn_day[cid] = last_map
            last_map[bn] = d

            seen_set = self._cust_seen_sets.get(cid)
            if seen_set is None:
                self._cust_seen_sets[cid] = {bn}
                self._cust_seen_bns[cid] = [bn]
                self._deg[bn] += 1.0
                self._cf_dirty = True
            elif bn not in seen_set:
                prev_list = self._cust_seen_bns[cid]
                if prev_list:
                    prev_arr = np.asarray(prev_list, dtype=np.int64)
                    self._cooc[prev_arr, bn] += 1.0
                    self._cooc[bn, prev_arr] += 1.0
                seen_set.add(bn)
                prev_list.append(bn)
                self._deg[bn] += 1.0
                self._cf_dirty = True
            self._ev_ptr += 1

        self._mgr_30.expire_before(q_day - 30)
        self._mgr_ind_90.expire_before(q_day - 90)
        self._reg_90.expire_before(q_day - 90)

        if self._cf_dirty:
            inv_sqrt = np.zeros(self.n_bn, dtype=np.float32)
            nz = self._deg > 0.0
            inv_sqrt[nz] = 1.0 / np.sqrt(self._deg[nz])
            self._sim_mat = self._cooc * inv_sqrt[:, None] * inv_sqrt[None, :]
            np.fill_diagonal(self._sim_mat, 0.0)
            self._cf_dirty = False

    def build_for_customer(self, customer_id: str, query_day: int) -> np.ndarray:
        """Compute exact `(n_bn, 5)` float32 `extra_cand_5` vector strictly `< query_day`."""
        q_day = int(query_day)
        self.advance_to(q_day)

        cid = str(customer_id).strip()
        reg = int(self._region_map.get(cid, 0))
        ind = int(self._industry_map.get(cid, 0))
        curr_mgr = self._cust_last_mgr.get(cid, "")

        out = np.zeros((self.n_bn, NUM_EXTRA_CAND_FEATURES), dtype=np.float32)
        if curr_mgr:
            v30, _ = self._mgr_30.share_vector(curr_mgr)
            if v30 is not None:
                out[:, 0] = v30
            if ind > 0:
                vmi, _ = self._mgr_ind_90.share_vector((curr_mgr, ind))
                if vmi is not None:
                    out[:, 1] = vmi
        if reg > 0:
            vr, _ = self._reg_90.share_vector(reg)
            if vr is not None:
                out[:, 2] = vr

        seen_list = self._cust_seen_bns.get(cid)
        if seen_list:
            idx_arr = np.asarray(seen_list, dtype=np.int64)
            w_unit = np.zeros(self.n_bn, dtype=np.float32)
            w_unit[idx_arr] = 1.0 / math.sqrt(float(len(seen_list)))

            last_map = self._cust_last_bn_day[cid]
            ages = np.array([max(0, q_day - last_map[b]) for b in seen_list], dtype=np.float32)
            raw_w = np.exp(-_LN2_OVER_CF_HL * ages)
            norm_w = float(np.linalg.norm(raw_w))
            w_rec = np.zeros(self.n_bn, dtype=np.float32)
            if norm_w > 0.0:
                w_rec[idx_arr] = raw_w / norm_w

            raw_u = np.maximum(w_unit @ self._sim_mat, 0.0)
            raw_r = np.maximum(w_rec @ self._sim_mat, 0.0)
            out[:, 3] = raw_u / (raw_u + 1.0)
            out[:, 4] = raw_r / (raw_r + 1.0)

        return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)

    def build_for_customer_subset(
        self, customer_id: str, query_day: int, bn_indices: np.ndarray
    ) -> np.ndarray:
        """Compute exact `(K, 5)` float32 `extra_cand_5` strictly for `bn_indices` (avoids 1,231-col CF matmul)."""
        q_day = int(query_day)
        self.advance_to(q_day)
        b_idx = np.asarray(bn_indices, dtype=np.int64)
        k_n = int(len(b_idx))
        if k_n == 0:
            return np.zeros((0, NUM_EXTRA_CAND_FEATURES), dtype=np.float32)

        cid = str(customer_id).strip()
        reg = int(self._region_map.get(cid, 0))
        ind = int(self._industry_map.get(cid, 0))
        curr_mgr = self._cust_last_mgr.get(cid, "")

        out = np.zeros((k_n, NUM_EXTRA_CAND_FEATURES), dtype=np.float32)
        if curr_mgr:
            v30, _ = self._mgr_30.share_vector(curr_mgr)
            if v30 is not None:
                out[:, 0] = v30[b_idx]
            if ind > 0:
                vmi, _ = self._mgr_ind_90.share_vector((curr_mgr, ind))
                if vmi is not None:
                    out[:, 1] = vmi[b_idx]
        if reg > 0:
            vr, _ = self._reg_90.share_vector(reg)
            if vr is not None:
                out[:, 2] = vr[b_idx]

        seen_list = self._cust_seen_bns.get(cid)
        if seen_list:
            idx_arr = np.asarray(seen_list, dtype=np.int64)
            w_u_s = np.full(len(seen_list), 1.0 / math.sqrt(float(len(seen_list))), dtype=np.float32)
            last_map = self._cust_last_bn_day[cid]
            ages = np.array([max(0, q_day - last_map[b]) for b in seen_list], dtype=np.float32)
            raw_w = np.exp(-_LN2_OVER_CF_HL * ages)
            norm_w = float(np.linalg.norm(raw_w))
            w_r_s = (raw_w / norm_w) if norm_w > 0.0 else np.zeros(len(seen_list), dtype=np.float32)

            sim_sub = self._sim_mat[np.ix_(idx_arr, b_idx)]  # (|seen|, K)
            raw_u = np.maximum(w_u_s @ sim_sub, 0.0)
            raw_r = np.maximum(w_r_s @ sim_sub, 0.0)
            out[:, 3] = raw_u / (raw_u + 1.0)
            out[:, 4] = raw_r / (raw_r + 1.0)

        return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)


class DeploymentLiveInferenceEngine:
    """Production live inference engine serving a verified immutable `release/<release_id>/` bundle."""

    def __init__(
        self,
        *,
        release_root: Path = RELEASE_ROOT,
        bundle_dir: Optional[Path] = None,
        selection: Optional[str] = None,
        items_path: Path = RAW_ITEMS_PATH,
        customers_path: Path = RAW_CUSTOMERS_PATH,
        cleaned_csv_path: Optional[Path] = None,
        commercial_parquet_path: Optional[Path] = None,
        company_text_parquet_path: Optional[Path] = None,
        device: Optional[str] = None,
        verify_checksums: bool = True,
        lazy_text_encoder: bool = True,
        encoder_loader: Callable[[], Any] = load_text_encoder,
        company_texts_override: Optional[Mapping[str, np.ndarray]] = None,
    ) -> None:
        t0 = time.perf_counter()
        self.lock = threading.RLock()
        self.release_root = Path(release_root)
        self._explicit_bundle_dir = Path(bundle_dir) if bundle_dir is not None else None
        self.dev = torch.device(device) if device else get_device()
        self._verify_checksums = bool(verify_checksums)
        self._lazy_text_encoder = bool(lazy_text_encoder)
        self._encoder_loader = encoder_loader
        self._text_encoder: Any = None
        self._text_encoder_failed = False
        self._buy_now_cache: "OrderedDict[Tuple[str, int, str, str], Dict[str, Any]]" = OrderedDict()

        # 1. Resolve & load immutable release bundle
        self._load_release_artifacts(bundle_dir=self._explicit_bundle_dir, selection=selection)

        # 2. Load ERP catalogue, companies, full purchases, and commercial events
        self._items_path = Path(items_path)
        self._customers_path = Path(customers_path)
        self._cleaned_csv_path = (
            Path(cleaned_csv_path)
            if cleaned_csv_path is not None
            else (DEPLOYMENT_INTERIM_ROOT / FULL_CLEANED_PURCHASES_NAME)
        )
        self._commercial_parquet_path = (
            Path(commercial_parquet_path)
            if commercial_parquet_path is not None
            else (DEPLOYMENT_INTERIM_ROOT / FULL_COMMERCIAL_PARQUET_NAME)
        )

        self.catalogue = load_enriched_catalogue(self._items_path, descriptions_path=None)
        self.cat_indexed = self.catalogue.drop_duplicates("product_id").set_index("product_id")
        self.full_purchases, self.commercial_raw = self._load_erp_transactions()
        self.companies_df = load_enriched_companies(
            self._customers_path, purchases=self.full_purchases, minimum_purchases=0
        )
        self.company_map: Dict[str, Dict[str, Any]] = {
            str(r["customer_id"]).strip(): r.to_dict() for _, r in self.companies_df.iterrows()
        }
        self._profiles = build_customer_metadata(self.companies_df, self.vocabs)

        # 3. Load cached company BGE-M3 text embeddings (delta/lazy fallback for missing customers)
        self._company_texts: Dict[str, np.ndarray] = {}
        if company_texts_override is not None:
            for cid, vec in company_texts_override.items():
                self._company_texts[str(cid).strip()] = np.asarray(vec, dtype=np.float32)
        else:
            candidates = (
                [Path(company_text_parquet_path)]
                if company_text_parquet_path is not None
                else [
                    DEPLOYMENT_INTERIM_ROOT / FULL_COMPANY_TEXT_PARQUET_NAME,
                    DEV_COMPANY_TEXT_PARQUET_PATH,
                ]
            )
            for cand_p in candidates:
                if cand_p.is_file():
                    loaded = load_cached_embeddings(cand_p, "customer_id")
                    for cid, vec in loaded.items():
                        self._company_texts.setdefault(str(cid).strip(), np.asarray(vec, dtype=np.float32))

        # 4. Build strictly causal full-data feature engines & rolling eligibility pool
        self._init_feature_engines()

        # 5. Warm up PyTorch forward pass so first real request reports steady-state latency
        self._warmup_model()

        self.startup_seconds = round(time.perf_counter() - t0, 2)
        print(
            f"[deploy-live] Ready in {self.startup_seconds:.2f}s | release={self.release_id} "
            f"selection={self.active_selection} (ep {self.active_epoch}) | "
            f"{self.n_bn:,} formulations ({len(self.product_ids):,} SKUs) | "
            f"{len(self._company_directory):,} companies | data<= {self._max_data_date.date()} | "
            f"dev={self.dev} | cached_company_texts={len(self._company_texts):,}",
            flush=True,
        )

    def _verify_file_sha(self, rel_name: str, expected_hashes: Mapping[str, str]) -> Path:
        fp = self.bundle_dir / rel_name
        if not fp.is_file():
            raise FileNotFoundError(f"Missing release artifact: {fp}")
        if self._verify_checksums:
            expected = expected_hashes.get(rel_name)
            if not expected:
                raise ValueError(f"Release manifest missing SHA-256 entry for {rel_name!r}")
            actual = file_digest(fp)
            if actual != expected:
                raise ValueError(f"SHA-256 mismatch for {fp}: expected {expected}, got {actual}")
        return fp

    def _load_release_artifacts(self, *, bundle_dir: Optional[Path], selection: Optional[str]) -> None:
        bdir, release_id, eff_selection, manifest = resolve_active_release_dir(
            release_root=self.release_root,
            bundle_dir=bundle_dir,
            selection=selection,
        )
        self.bundle_dir = bdir
        self.release_id = release_id
        self.manifest = manifest
        self.manifest_sha256 = file_digest(bdir / "manifest.json")
        file_hashes = manifest.get("file_sha256") or {}

        u_path = self._verify_file_sha("universe_and_vocabs.pt", file_hashes)
        g_path = self._verify_file_sha("gap_priors.pt", file_hashes)
        cal_path = self._verify_file_sha("calibrators.json", file_hashes)

        self.universe_bundle = torch.load(u_path, map_location="cpu", weights_only=False)
        self.universe = self.universe_bundle["universe"]
        self.product_ids: List[str] = list(self.universe_bundle["product_ids"])
        self.reps = self.universe_bundle["reps"]
        self.vocabs = self.universe_bundle["vocabs"]
        self.enrichment = self.universe_bundle["enrichment"]
        self.n_bn = int(self.universe["num_base_names"])
        self.model_cutoff_date = str(manifest.get("cutoff_date") or self.universe_bundle.get("cutoff_date") or "")

        self.gap_priors: Dict[str, Any] = dict(torch.load(g_path, map_location="cpu", weights_only=False))
        self._prod_med_prior = np.asarray(self.gap_priors["product_median_gap_days"], dtype=np.float32)
        self._prod_std_prior = np.asarray(self.gap_priors["product_std_gap_days"], dtype=np.float32)
        self._fb_cust_med = float(self.gap_priors.get("global_cust_median_gap_days", 30.0))
        self._fb_cust_std = float(self.gap_priors.get("global_cust_std_gap_days", 15.0))
        self._cust_log_std_prior = float(self.gap_priors.get("cust_log_std_prior", DEFAULT_CUST_LOG_STD_PRIOR))
        self._item_log_std_prior = float(self.gap_priors.get("item_log_std_prior", DEFAULT_ITEM_LOG_STD_PRIOR))

        self.calibrators_doc: Dict[str, Any] = json.loads(cal_path.read_text(encoding="utf-8"))
        self.train_neg_keep_rate = float(self.calibrators_doc.get("train_neg_keep_rate", 1.0))
        self.bayes_logit_shift_1d = float(self.calibrators_doc.get("bayes_logit_shift_1d", 0.0))
        self.available_selections: List[str] = sorted((manifest.get("checkpoints") or {}).keys())

        self._load_selection_weights(eff_selection)

    def _load_selection_weights(self, selection: str) -> None:
        sel = str(selection).strip().lower()
        ck_entries = self.manifest.get("checkpoints") or {}
        if sel not in ck_entries:
            raise ValueError(f"Unknown selection {sel!r}; available={sorted(ck_entries)}")
        file_hashes = self.manifest.get("file_sha256") or {}
        ck_fname = str(ck_entries[sel]["filename"])
        ck_path = self._verify_file_sha(ck_fname, file_hashes)
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)

        model, eff_cfg = _load_ranker_for_checkpoint(ck, self.universe_bundle, self.dev)
        self.ranker = model
        self.eff_cfg = eff_cfg
        self.active_selection = sel
        self.active_epoch = int(ck.get("epoch", ck_entries[sel].get("epoch", 0)))
        self.active_ckpt_path = str(ck_path)
        self.active_variant = str(ck.get("run_name") or self.manifest.get("run_name") or self.release_id)

        self.num_candidate_features = int(eff_cfg.get("num_candidate_features", NUM_CAND_43_TIMING_FEATURES))
        self.num_customer_features = int(eff_cfg.get("num_customer_features", NUM_CUST_11_TIMING_FEATURES))
        self.num_item_future_horizons = int(eff_cfg.get("num_item_future_horizons", 4))
        self.has_multi_horizon = self.num_item_future_horizons >= len(ITEM_FUTURE_HORIZON_NAMES)
        self.esmm_order_gate = bool(eff_cfg.get("esmm_order_gate", True))
        self.span_replenishment_enabled = bool(eff_cfg.get("span_replenishment_enabled", True))

        # Load exact precomputed float32 v_bn from sealed bundle (zero ProductTower cost at request time)
        v_entries = self.manifest.get("precomputed_v_bn") or {}
        if sel in v_entries:
            v_path = self._verify_file_sha(str(v_entries[sel]["filename"]), file_hashes)
            v_obj = torch.load(v_path, map_location="cpu", weights_only=False)
            self.v_bn = v_obj["v_bn"].float().to(self.dev)
        else:
            prod_in = {
                "text_embedding": self.universe_bundle["prod_inputs"]["text_embedding"].float().to(self.dev),
                "demand_features": self.universe_bundle["prod_inputs"]["demand_features"].float().to(self.dev),
                "attr_ids": {k: v.to(self.dev) for k, v in self.universe_bundle["prod_inputs"]["attr_ids"].items()},
            }
            with torch.no_grad():
                self.v_bn = self.ranker.precompute_product_vectors(prod_in).detach().float()

        # Selection-specific carried-over OOF calibrators (ranking affine + Platt returning calendar)
        carried = (self.calibrators_doc.get("carried_over_validation_calibrators") or {}).get("selections") or {}
        sel_cal = ck.get("deployment_calibrator") or carried.get(sel) or {}
        self.active_calibrator: Dict[str, Any] = dict(sel_cal) if isinstance(sel_cal, Mapping) else {}
        self.trainable_params = int(sum(p.numel() for p in self.ranker.parameters()))
        pt_params = int(sum(p.numel() for p in self.ranker.product_tower.parameters()))
        self.per_request_params = self.trainable_params - pt_params

    def switch_selection(self, selection: str) -> Dict[str, Any]:
        """Atomically switch between sealed checkpoints (`ndcg`, `discovery`, `calibrated`)."""
        with self.lock:
            self._load_selection_weights(selection)
            self._buy_now_cache.clear()
            self._warmup_model()
            return {
                "release_id": self.release_id,
                "selection": self.active_selection,
                "epoch": self.active_epoch,
                "active_ckpt_path": self.active_ckpt_path,
            }

    def reload_if_changed(self, *, selection: Optional[str] = None) -> Dict[str, Any]:
        """Check `ACTIVE_RELEASE.json` and hot-reload weights/universe if a new release was activated."""
        with self.lock:
            bdir, rel_id, eff_sel, _ = resolve_active_release_dir(
                release_root=self.release_root,
                bundle_dir=self._explicit_bundle_dir,
                selection=selection or self.active_selection,
            )
            new_sha = file_digest(bdir / "manifest.json")
            if bdir == self.bundle_dir and new_sha == self.manifest_sha256 and eff_sel == self.active_selection:
                return {"reloaded": False, "release_id": self.release_id, "selection": self.active_selection}
            old_rel = self.release_id
            old_n_bn = self.n_bn
            self._load_release_artifacts(bundle_dir=self._explicit_bundle_dir, selection=eff_sel)
            self._buy_now_cache.clear()
            if self.n_bn != old_n_bn or rel_id != old_rel:
                self._init_feature_engines()
            self._warmup_model()
            return {
                "reloaded": True,
                "previous_release_id": old_rel,
                "release_id": self.release_id,
                "selection": self.active_selection,
                "epoch": self.active_epoch,
            }

    def _load_erp_transactions(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        if not self._cleaned_csv_path.is_file():
            raise FileNotFoundError(
                f"Full cleaned purchases CSV not found at {self._cleaned_csv_path}. "
                "Provide `--cleaned-csv-path` or run deployment prepare first."
            )
        purchases = pd.read_csv(self._cleaned_csv_path)
        purchases["purchase_date"] = pd.to_datetime(purchases["purchase_date"], format="mixed").dt.normalize()
        purchases["customer_id"] = purchases["customer_id"].astype(str).str.strip()
        purchases["product_id"] = purchases["product_id"].astype(str).str.strip()
        purchases["quantity"] = pd.to_numeric(purchases["quantity"], errors="coerce").fillna(1.0).clip(lower=0.0)

        if self._commercial_parquet_path.is_file():
            comm = pd.read_parquet(self._commercial_parquet_path)
            comm["purchase_date"] = pd.to_datetime(comm["purchase_date"], format="mixed").dt.normalize()
            comm["customer_id"] = comm["customer_id"].astype(str).str.strip()
            comm["product_id"] = comm["product_id"].astype(str).str.strip()
            if "full_payment_date" in comm.columns:
                comm["full_payment_date"] = pd.to_datetime(
                    comm["full_payment_date"], format="mixed", errors="coerce"
                ).dt.normalize()
        else:
            comm = purchases.copy()
        return purchases, comm

    def _init_feature_engines(self) -> None:
        self._max_data_date = pd.Timestamp(self.full_purchases["purchase_date"].max()).normalize()
        self._default_as_of_date = (self._max_data_date + pd.Timedelta(days=1)).normalize()
        self._default_as_of_day = int((self._default_as_of_date - PURCHASE_DATE_ORIGIN).days)

        # Rolling eligibility pool & exact NativeBaseNameFeatureEngine (allow_non_monotonic=True for arbitrary dates)
        self._pool = RollingCandidatePool(self.catalogue, self.full_purchases)
        self._allowed_member_pids = observed_pack_ids(self._pool.first_sales, _FAR_FUTURE_CUTOFF)
        self._canon_purchases = convert_purchases_to_canonical_volume(
            self.full_purchases, self.catalogue, self.universe
        )
        self._commercial_aligned = aligned_commercial_events(
            self.commercial_raw, self.full_purchases, test_start=_FAR_FUTURE_CUTOFF
        )
        self._native_engine = NativeBaseNameFeatureEngine(
            self._canon_purchases,
            self._commercial_aligned,
            self.catalogue,
            self.companies_df,
            self.product_ids,
            self.universe,
            self.reps,
            allowed_member_pids=self._allowed_member_pids,
            frozen_v5_replay=False,
            allow_heldout_test=True,
            allow_non_monotonic=True,
            test_start=_FAR_FUTURE_CUTOFF,
        )

        reg_map = {str(cid): int(self._profiles.get(cid, {}).get("region_id", 0)) for cid in self._profiles}
        ind_map = {str(cid): int(self._profiles.get(cid, {}).get("industry_id", 0)) for cid in self._profiles}
        self._extra5_engine = _LiveExtraCand5Engine(
            self.commercial_raw,
            self.universe,
            customer_region_map=reg_map,
            customer_industry_map=ind_map,
        )
        # Pre-advance both causal engines to default live cutoff so even the 1st live request is fast
        self._native_engine.build_split("__warmup__", self._default_as_of_date)
        self._extra5_engine.advance_to(self._default_as_of_day)

        # Build fast per-customer canonical-volume timelines, sequences, and SKU resolution indices
        self._pid_to_idx: Dict[str, int] = {pid: i for i, pid in enumerate(self.product_ids)}
        self._sku_sale_dates: Dict[int, np.ndarray] = {}
        for pid, grp in self.full_purchases.groupby("product_id", sort=False):
            p_i = self._pid_to_idx.get(str(pid).strip())
            if p_i is not None:
                self._sku_sale_dates[p_i] = np.sort(grp["purchase_date"].to_numpy(dtype="datetime64[ns]"))

        self._cust_sku_history: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self.histories: Dict[str, pd.DataFrame] = {}
        for cid, grp in self.full_purchases.sort_values("purchase_date", kind="stable").groupby("customer_id", sort=False):
            cid_s = str(cid)
            self.histories[cid_s] = grp[["purchase_date", "product_id", "quantity"]].copy()
            pidxs = grp["product_id"].map(self._pid_to_idx).fillna(-1).to_numpy(dtype=np.int32)
            mask = pidxs >= 0
            if mask.any():
                self._cust_sku_history[cid_s] = (
                    grp["purchase_date"].to_numpy(dtype="datetime64[ns]")[mask],
                    pidxs[mask],
                )

        # Base-name metadata table for human-readable predictions
        bn_meta: List[Dict[str, str]] = []
        for bn_i, bn_name in enumerate(self.universe["base_names"]):
            rep_pidx = int(self.reps[bn_i])
            rep_pid = self.product_ids[rep_pidx] if 0 <= rep_pidx < len(self.product_ids) else ""
            if rep_pid in self.cat_indexed.index:
                r = self.cat_indexed.loc[rep_pid]
                br = str(r.get("brand", "")) if pd.notna(r.get("brand", "")) else ""
                cat = str(r.get("product_category", "")) if pd.notna(r.get("product_category", "")) else ""
                sub = str(r.get("product_subcategory", "")) if pd.notna(r.get("product_subcategory", "")) else ""
            else:
                br = cat = sub = ""
            bn_meta.append({"base_name": str(bn_name), "brand": br, "category": cat, "subcategory": sub})
        self.bn_meta = bn_meta

        # Canonical-volume daily timelines matching replenishment_timing.py & span_replenishment.py
        pid_to_bn_vol = _build_pid_to_bn_and_pack_vol(self.catalogue, self.universe)
        df = self.full_purchases[["customer_id", "purchase_date", "product_id", "quantity"]].copy()
        df["day_i"] = (df["purchase_date"] - PURCHASE_DATE_ORIGIN).dt.days.astype(np.int64)
        df["bn_i"] = df["product_id"].map(lambda p: pid_to_bn_vol.get(str(p).strip(), (-1, 1.0))[0]).astype(np.int64)
        df["cvol"] = df["quantity"] * df["product_id"].map(lambda p: pid_to_bn_vol.get(str(p).strip(), (-1, 1.0))[1])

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
            # Sequence uses canonical volume (matching `canon_full_purchases` in prepare_full_data.py)
            self._cust_seq_events[cid_s] = (
                days_arr,
                [(int(d), int(b), float(v)) for d, b, v in zip(days_arr, bns_arr, cvol_arr)],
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

        # Searchable directory across ALL ERP companies
        all_cids = sorted(set(self.company_map.keys()) | set(self._cust_order_days.keys()))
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
                    "_blob": f"{cid} {nm} {ct} {rg} {ind}".lower(),
                }
            )
        directory.sort(key=lambda r: (-int(r["order_days"]), r["company_name"].lower()))
        self._company_directory = directory

    def _warmup_model(self) -> None:
        seq_len = int(self.ranker.max_seq_len)
        with torch.no_grad():
            self.ranker(
                company_text_embedding=torch.zeros((1, 1024), dtype=torch.float32, device=self.dev),
                city_id=torch.zeros((1,), dtype=torch.long, device=self.dev),
                region_id=torch.zeros((1,), dtype=torch.long, device=self.dev),
                industry_id=torch.zeros((1,), dtype=torch.long, device=self.dev),
                customer_features=torch.zeros((1, self.num_customer_features), dtype=torch.float32, device=self.dev),
                sequence=torch.zeros((1, seq_len, 9), dtype=torch.float32, device=self.dev),
                attention_mask=torch.zeros((1, seq_len), dtype=torch.bool, device=self.dev),
                seq_product_ids=torch.zeros((1, seq_len), dtype=torch.long, device=self.dev),
                seq_purchase_dates=torch.zeros((1, seq_len), dtype=torch.float32, device=self.dev),
                prediction_day=torch.tensor([float(self._default_as_of_day)], dtype=torch.float32, device=self.dev),
                candidate_features=torch.zeros(
                    (1, self.n_bn, self.num_candidate_features), dtype=torch.float32, device=self.dev
                ),
                candidate_mask=torch.ones((1, self.n_bn), dtype=torch.bool, device=self.dev),
                cust_span_feats=(
                    torch.zeros((1, NUM_SPANS_5, NUM_CUST_SPAN_FEATURES), dtype=torch.float32, device=self.dev)
                    if self.span_replenishment_enabled
                    else None
                ),
                item_repl_params=(
                    torch.zeros((1, self.n_bn, ITEM_REPL_PARAM_DIM), dtype=torch.float32, device=self.dev)
                    if self.span_replenishment_enabled
                    else None
                ),
                precomputed_v_bn=self.v_bn,
                return_aux=False,
            )

    def _get_company_text_embedding(self, cid: str) -> torch.Tensor:
        vec = self._company_texts.get(cid)
        if vec is not None:
            return torch.from_numpy(vec).unsqueeze(0).float().to(self.dev)
        comp = self.company_map.get(cid)
        if comp is not None and self._lazy_text_encoder and not self._text_encoder_failed:
            try:
                if self._text_encoder is None:
                    self._text_encoder = self._encoder_loader()
                txt = get_company_text(pd.Series(comp), include_region=True)
                emb = np.asarray(
                    self._text_encoder.encode([txt], batch_size=1, normalize_embeddings=True, show_progress_bar=False),
                    dtype=np.float32,
                )[0]
                self._company_texts[cid] = emb
                return torch.from_numpy(emb).unsqueeze(0).float().to(self.dev)
            except Exception as exc:
                self._text_encoder_failed = True
                print(
                    f"[deploy-live] Warning: lazy BGE-M3 company text encoder unavailable ({type(exc).__name__}: {exc}); "
                    "falling back to zero text vector for uncached companies.",
                    flush=True,
                )
        return torch.zeros((1, 1024), dtype=torch.float32, device=self.dev)

    def _compute_causal_eligibility(self, as_of_ts: pd.Timestamp) -> Tuple[np.ndarray, np.ndarray]:
        eligible_pids = self._pool.eligible_on(as_of_ts)
        sku_allowed = np.zeros(len(self.product_ids), dtype=bool)
        for pid in eligible_pids:
            p_i = self._pid_to_idx.get(pid)
            if p_i is not None:
                sku_allowed[p_i] = True
        bn_allowed = np.zeros(self.n_bn, dtype=bool)
        for bn_i, member_pidxs in enumerate(self.universe["bn_to_member_pid_indices"]):
            if any(sku_allowed[int(pi)] for pi in member_pidxs):
                bn_allowed[bn_i] = True
        return bn_allowed, sku_allowed

    def _compute_live_timing(
        self, cid: str, query_day: int, as_of_ts: pd.Timestamp
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], Dict[int, Dict[str, Any]]]:
        odays_all = self._cust_order_days.get(cid)
        if odays_all is not None:
            stop = int(odays_all.searchsorted(query_day, side="left"))
            prior_odays = odays_all[:stop].tolist()
        else:
            prior_odays = []

        if prior_odays:
            cust_t4_tuple, _c_med_val, _c_sig_val = _customer_timing(
                prior_odays, query_day, (self._fb_cust_med, self._fb_cust_std)
            )
            cust_t4 = np.asarray(cust_t4_tuple, dtype=np.float32)
        else:
            cust_t4 = np.zeros(4, dtype=np.float32)

        if len(prior_odays) >= 2:
            c_med: Optional[float] = float(np.clip(np.median(np.diff(prior_odays)), 1.0, 365.0))
        elif len(prior_odays) == 1:
            c_med = float(self._fb_cust_med)
        else:
            c_med = None
        last_ord_ts = (PURCHASE_DATE_ORIGIN + pd.Timedelta(days=int(prior_odays[-1]))) if prior_odays else None
        cust_wait = _wait_indicator(
            as_of_date=as_of_ts,
            last_date=last_ord_ts,
            expected_cycle_days=c_med,
            is_new_entity=(len(prior_odays) == 0),
        )

        item_t2 = np.zeros((self.n_bn, 2), dtype=np.float32)
        item_waits: Dict[int, Dict[str, Any]] = {}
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
            item_t2[bn_i, 1] = float(it_pair[1])

            if len(p_days) >= 2:
                i_med = float(np.clip(np.median(np.diff(p_days)), 1.0, 365.0))
                avg_prev_v = max(1e-6, (sum_v - last_v) / (len(p_days) - 1))
                vol_ratio = float(np.clip(last_v / avg_prev_v, 0.25, 4.0))
                eff_cycle = float(np.clip(i_med * vol_ratio, 1.0, 365.0))
            else:
                eff_cycle = float(self._prod_med_prior[bn_i])
            item_waits[bn_i] = _wait_indicator(
                as_of_date=as_of_ts,
                last_date=PURCHASE_DATE_ORIGIN + pd.Timedelta(days=int(p_days[-1])),
                expected_cycle_days=eff_cycle,
                is_new_entity=False,
            )
        return cust_t4, item_t2, cust_wait, item_waits

    def _compute_live_span_replenishment(
        self, cid: str, query_day: int, allowed_row: np.ndarray
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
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
                if bool(allowed_row[bn_i]):
                    _, _, i_raw_e, _ = compute_span_raw_expected_and_due_z_scalar(
                        i_age, i_med, i_sigma_log, ratio=i_ratio
                    )
                    sum_item_raw += i_raw_e
            cust_span[:, 2] = np.minimum(1.0, np.log1p(sum_item_raw) / _SPAN_LOG1P_50).astype(np.float32)

        return (
            torch.from_numpy(cust_span).unsqueeze(0).to(self.dev),
            torch.from_numpy(item_params).unsqueeze(0).to(self.dev),
        )

    def _build_live_sequence(self, cid: str, query_day: int, seq_len: int = 32) -> Dict[str, torch.Tensor]:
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

    def _fast_resolve_skus(
        self,
        top_bns: Sequence[int],
        cid: str,
        as_of_ts: pd.Timestamp,
        sku_allowed_row: np.ndarray,
    ) -> List[int]:
        dt_64 = np.datetime64(as_of_ts, "ns")
        cust_counts: Counter[int] = Counter()
        cust_last: Dict[int, int] = {}
        entry = self._cust_sku_history.get(cid)
        if entry is not None:
            dts, pidxs = entry
            stop = int(dts.searchsorted(dt_64, side="left"))
            if stop > 0:
                sub_p = pidxs[:stop]
                for pos, p_i in enumerate(sub_p.tolist()):
                    cust_counts[p_i] += 1
                    cust_last[p_i] = pos

        resolved: List[int] = []
        members_all = self.universe["bn_to_member_pid_indices"]
        for bn_i in top_bns:
            elig = [int(p_i) for p_i in members_all[int(bn_i)] if sku_allowed_row[int(p_i)]]
            if not elig:
                resolved.append(-1)
                continue
            cust_elig = [p_i for p_i in elig if cust_counts.get(p_i, 0) > 0]
            if cust_elig:
                best = max(cust_elig, key=lambda p_i: (cust_counts[p_i], cust_last.get(p_i, -1), -p_i))
                resolved.append(best)
                continue
            best = max(
                elig,
                key=lambda p_i: (
                    int(self._sku_sale_dates[p_i].searchsorted(dt_64, side="left"))
                    if p_i in self._sku_sale_dates
                    else 0,
                    -p_i,
                ),
            )
            resolved.append(best)
        return resolved

    def _extract_model_logits(
        self,
        res: Mapping[str, Any],
        *,
        allowed_t: torch.Tensor,
        unseen_row: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[float]]:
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
            ord_all = res["esmm_order_logits"].float()
            un_gate_all = res["esmm_any_unseen_logits"].float()
            ord_raw_1d = float(ord_all[0, 0].item())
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
                    ord_raw_1d,
                )
            return (
                res["output"].logits.squeeze(0).float().cpu().numpy(),
                res["unseen_logits"].squeeze(0).float().cpu().numpy(),
                mh_main,
                mh_unseen,
                esmm_ord_np,
                ord_raw_1d,
            )

        return (
            res["output"].logits.squeeze(0).float().cpu().numpy(),
            res["unseen_logits"].squeeze(0).float().cpu().numpy(),
            mh_main,
            mh_unseen,
            None,
            None,
        )

    def search_companies(self, query: str = "", limit: int = 50) -> Dict[str, Any]:
        q = (query or "").strip().lower()
        lim = max(1, min(200, int(limit)))
        if not q:
            rows = self._company_directory[:lim]
            total = len(self._company_directory)
        else:
            hits = [r for r in self._company_directory if q in r["_blob"]]
            total = len(hits)
            rows = hits[:lim]
        return {
            "total": total,
            "active_buyers": len(self._cust_order_days),
            "companies": [{k: v for k, v in r.items() if k != "_blob"} for r in rows],
        }

    def health_payload(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "release_id": self.release_id,
            "selection": self.active_selection,
            "epoch": self.active_epoch,
            "manifest_sha256": self.manifest_sha256,
            "num_base_names": self.n_bn,
            "num_skus": len(self.product_ids),
            "model_cutoff_date": self.model_cutoff_date,
            "latest_data_date": str(self._max_data_date.date()),
            "device": str(self.dev),
        }

    def metadata_payload(self) -> Dict[str, Any]:
        ra = self.active_calibrator.get("ranking_affine") or {}
        val_metrics: Dict[str, Any] = {}
        if ra.get("val_recall@10") is not None:
            val_metrics = {
                "bn_recall@10": float(ra.get("val_recall@10", 0.0)),
                "bn_ndcg@10": float(ra.get("val_ndcg@10", 0.0)),
                "true_new_bn_hits@10": int(ra.get("val_new_hits@10", 0)),
                "true_new_bn_targets": 4496,
                "pure_unseen_hits@10": int(ra.get("val_pure_unseen_hits@10", 0)),
                "pure_unseen_recall@10": float(ra.get("val_pure_unseen_hits@10", 0)) / 4496.0,
            }
        return {
            "model_family": "v2_full_deployment",
            "title": f"B2B Production Live Inference — Release {self.release_id} (T2-1 5-Span ESMM)",
            "release_id": self.release_id,
            "active_selection": self.active_selection,
            "available_selections": self.available_selections,
            "active_variant": f"{self.release_id} [{self.active_selection}]",
            "active_epoch": self.active_epoch,
            "manifest_sha256": self.manifest_sha256,
            "git_sha": self.manifest.get("git_sha"),
            "device": str(self.dev),
            "trainable_params": self.trainable_params,
            "per_request_params": self.per_request_params,
            "num_base_names": self.n_bn,
            "num_skus": len(self.product_ids),
            "model_cutoff_date": self.model_cutoff_date,
            "latest_data_date": str(self._max_data_date.date()),
            "default_as_of_date": str(self._default_as_of_date.date()),
            "split_window_note": (
                f"100% Full-Data Production Refit ({self.manifest.get('min_purchase_date')} .. "
                f"{self.manifest.get('max_purchase_date')}, cutoff < {self.model_cutoff_date[:10]})"
            ),
            "test_date_range": [
                str(self.manifest.get("min_purchase_date", "")),
                str(self.manifest.get("max_purchase_date", "")),
            ],
            "test_baskets_total": 0,
            "filter_counts": {"any": 0, "returning": 0, "first_observed": 0, "has_new": 0, "multi_item": 0},
            "supports_ranking_modes": True,
            "ranking_modes": [
                {"value": "blended", "label": "Blended (Main + Option A)"},
                {"value": "pure_unseen", "label": "Pure Unseen Discovery (Option A)"},
                {"value": "repeat_only", "label": "Repeat Purchases Only (Main)"},
                {"value": "main_only", "label": "Main Head Only (All Items)"},
            ],
            "supports_live_inference": True,
            "supports_buy_now_radar": bool(self.esmm_order_gate),
            "active_buyers_total": len(self._cust_order_days),
            "has_multi_horizon": self.has_multi_horizon,
            "esmm_order_gate": self.esmm_order_gate,
            "span_replenishment_enabled": self.span_replenishment_enabled,
            "horizons": list(HORIZON_KEYS),
            "total_companies": len(self._company_directory),
            "bayes_logit_shift_1d": self.bayes_logit_shift_1d,
            "train_neg_keep_rate": self.train_neg_keep_rate,
            "val_metrics": val_metrics,
            "runtime": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "device": str(self.dev),
                "cpu_threads": int(torch.get_num_threads()),
                "platform": platform.machine() or platform.system(),
                "startup_seconds": self.startup_seconds,
            },
        }

    def live_infer(
        self,
        customer_id: str,
        *,
        as_of_date: Optional[str] = None,
        mode: str = "blended",
        sort_by: str = "1d",
        top_k: int = 20,
        selection: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run exact causal 5-span ESMM production inference for any company as of `as_of_date`."""
        cid = str(customer_id).strip()
        mode_clean = str(mode or "blended").strip().lower()
        if mode_clean not in SUPPORTED_RANKING_MODES:
            mode_clean = "blended"
        sort_clean = str(sort_by or "1d").strip().lower()
        if sort_clean not in HORIZON_KEYS:
            sort_clean = "1d"
        k_lim = max(1, min(100, int(top_k)))

        if as_of_date:
            as_of_ts = pd.Timestamp(as_of_date).normalize()
        else:
            as_of_ts = self._default_as_of_date
        query_day = int((as_of_ts - PURCHASE_DATE_ORIGIN).days)

        with self.lock:
            if selection is not None and str(selection).strip().lower() != self.active_selection:
                self._load_selection_weights(selection)

            t_feat0 = time.perf_counter()
            allowed_row, sku_allowed_row = self._compute_causal_eligibility(as_of_ts)

            # Exact training-serving parity: cand_38 + cust_11 + extra_cand_5 -> cand_42 + CUST_7
            cand_38, cust_11_raw = self._native_engine.build_split(cid, as_of_ts)
            extra_5 = self._extra5_engine.build_for_customer(cid, query_day)
            cand_42 = assemble_cand_42(cand_38, extra_5)
            cust_7 = cust_11_raw[[0, 2, 3, 4, 5, 6, 8]].astype(np.float32, copy=True)

            # Live replenishment timing -> cand_43 & cust_11 + wait indicators
            cust_t4, item_t2, cust_wait, item_waits = self._compute_live_timing(cid, query_day, as_of_ts)
            cand_in = np.empty((self.n_bn, NUM_CAND_43_TIMING_FEATURES), dtype=np.float32)
            cand_in[:, :4] = cand_42[:, :4]
            cand_in[:, 4] = item_t2[:, 0]
            cand_in[:, 5:42] = cand_42[:, 5:42]
            cand_in[:, 42] = item_t2[:, 1]
            cust_in = np.concatenate([cust_7, cust_t4], axis=-1).astype(np.float32)

            unseen_row = cand_42[:, 0] < 0.5
            cust_span_t, item_repl_t = self._compute_live_span_replenishment(cid, query_day, allowed_row)
            seq_d = self._build_live_sequence(cid, query_day, seq_len=int(self.ranker.max_seq_len))

            comp = self.company_map.get(cid, {})
            prof = self._profiles.get(cid, {})
            text_t = self._get_company_text_embedding(cid)
            city_t = torch.tensor([int(prof.get("city_id", 0))], dtype=torch.long, device=self.dev)
            reg_t = torch.tensor([int(prof.get("region_id", 0))], dtype=torch.long, device=self.dev)
            ind_t = torch.tensor([int(prof.get("industry_id", 0))], dtype=torch.long, device=self.dev)
            t_feat_ms = 1000.0 * (time.perf_counter() - t_feat0)

            # Live PyTorch forward pass using precomputed_v_bn (zero ProductTower compute)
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
                s_main_1d, s_unseen_1d, mh_main, mh_unseen, esmm_ord_np, ord_raw_1d = self._extract_model_logits(
                    res, allowed_t=allowed_t, unseen_row=unseen_row
                )
                if self.dev.type == "mps":
                    torch.mps.synchronize()
                elif self.dev.type == "cuda":
                    torch.cuda.synchronize(self.dev)
            t_inf_ms = 1000.0 * (time.perf_counter() - t_inf0)

            elig_unseen = allowed_row & unseen_row
            elig_repeat = allowed_row & (~unseen_row)
            if mode_clean == "pure_unseen":
                active_mask = elig_unseen
                scores_1d = np.where(elig_unseen, s_unseen_1d, -np.inf)
            elif mode_clean == "repeat_only":
                active_mask = elig_repeat
                scores_1d = np.where(elig_repeat, s_main_1d, -np.inf)
            elif mode_clean == "main_only":
                active_mask = allowed_row
                scores_1d = np.where(allowed_row, s_main_1d, -np.inf)
            else:
                active_mask = allowed_row
                scores_1d = np.where(allowed_row, np.where(unseen_row, s_unseen_1d, s_main_1d), -np.inf)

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
            top_bns = order[: min(k_lim, valid_count)].tolist()

            t_res0 = time.perf_counter()
            resolved_sku_idx = self._fast_resolve_skus(top_bns, cid, as_of_ts, sku_allowed_row)
            t_res_ms = 1000.0 * (time.perf_counter() - t_res0)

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

            # Optional OOF Platt returning-calendar calibrated 1d order probability
            platt_1d_prob: Optional[float] = None
            platt_rc = self.active_calibrator.get("platt_returning_calendar") or {}
            if ord_raw_1d is not None and "a_order" in platt_rc and "b_order" in platt_rc:
                # `platt_returning_calendar` was fit on raw 50/50 order-gate logits; compute calibrated prob
                platt_1d_prob = round(
                    _sigmoid_scalar(float(platt_rc["a_order"]) * ord_raw_1d + float(platt_rc["b_order"])),
                    4,
                )

            # Build per-prediction rows with causal SKU resolution, wait indicators, and drivers
            bn_map = self._cust_bn_daily.get(cid, {})
            predictions = []
            for r0, bn_i in enumerate(top_bns):
                meta = self.bn_meta[bn_i]
                is_new = bool(unseen_row[bn_i])
                p_disj: Dict[str, Optional[float]] = {
                    h: (round(float(probs_by_h[h][bn_i]), 4) if probs_by_h[h] is not None else None)
                    for h in HORIZON_KEYS
                }
                p_cum = _cumulative_from_disjoint(p_disj)
                r_pidx = int(resolved_sku_idx[r0])
                r_pid_str = ""
                sku_label = "—"
                if r_pidx >= 0:
                    r_pid_str = self.product_ids[r_pidx]
                    if r_pid_str in self.cat_indexed.index:
                        r_row = self.cat_indexed.loc[r_pid_str]
                        cont = str(r_row.get("container_type", "")) if pd.notna(r_row.get("container_type", "")) else ""
                        sku_label = f"{r_pid_str} ({cont})" if cont else r_pid_str
                    else:
                        sku_label = r_pid_str

                wait_info = item_waits.get(
                    bn_i,
                    _wait_indicator(as_of_date=as_of_ts, last_date=None, expected_cycle_days=None, is_new_entity=is_new),
                )
                f_row = cand_42[bn_i]
                drivers: List[str] = []
                if not is_new and bn_i in bn_map:
                    d_arr = bn_map[bn_i][0]
                    stop = int(d_arr.searchsorted(query_day, side="left"))
                    if stop > 0:
                        delta_d = max(0, query_day - int(d_arr[stop - 1]))
                        drivers.append(f"Repeat {stop}x · {delta_d}d ago")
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
                        "resolved_sku_id": r_pid_str or None,
                        "resolved_sku": sku_label,
                        "is_repeat_candidate": not is_new,
                        "wait": wait_info,
                        "probs_disjoint": p_disj,
                        "probs_cumulative": p_cum,
                        "drivers": drivers[:3],
                    }
                )

            # Strictly-prior purchase history (< as_of_ts)
            hist_df = self.histories.get(cid)
            prior_df = (
                hist_df.loc[hist_df["purchase_date"] < as_of_ts].sort_values("purchase_date", ascending=False)
                if hist_df is not None
                else self.full_purchases.iloc[:0]
            )
            all_pid_to_bn = self.universe["all_pid_to_bn"]
            by_bn = self.universe["bn_to_idx"]
            prior_history_rows = []
            if not prior_df.empty:
                p_view = prior_df.assign(bn=prior_df["product_id"].map(all_pid_to_bn).fillna(prior_df["product_id"]))
                agg_h = (
                    p_view.groupby(["purchase_date", "bn"], as_index=False)["quantity"]
                    .sum()
                    .sort_values(["purchase_date", "quantity"], ascending=[False, False])
                )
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

            odays_all = self._cust_order_days.get(cid)
            if odays_all is not None:
                stop_o = int(odays_all.searchsorted(query_day, side="left"))
                prior_o = odays_all[:stop_o]
            else:
                prior_o = np.zeros(0, dtype=np.int64)

            desc_str = str(comp.get("description", "")) if pd.notna(comp.get("description", "")) else ""
            ind_str = str(comp.get("industry_branch", "")) if pd.notna(comp.get("industry_branch", "")) else ""
            equip_domains = sorted(parse_company_equipment_domains(desc_str, ind_str, frozen_v5=False))

            return {
                "release_info": {
                    "release_id": self.release_id,
                    "selection": self.active_selection,
                    "epoch": self.active_epoch,
                    "manifest_sha256": self.manifest_sha256,
                    "model_cutoff_date": self.model_cutoff_date,
                },
                "customer_id": cid,
                "as_of_date": str(as_of_ts.date()),
                "latest_data_date": str(self._max_data_date.date()),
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
                    "platt_calibrated_1d_order_prob": platt_1d_prob,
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
                    "prior_distinct_formulations": int((~unseen_row).sum()),
                    "median_order_gap_days": (
                        round(float(np.median(np.diff(prior_o))), 1) if len(prior_o) >= 2 else None
                    ),
                    "days_since_last_order": (int(max(0, query_day - int(prior_o[-1]))) if len(prior_o) > 0 else None),
                    "financial": {
                        "prepaid_or_cash_pct": round(100.0 * float(cust_11_raw[U11_IDX["cust_prepaid_or_cash_ratio"]]), 1),
                        "avg_deferral_days": round(float(cust_11_raw[U11_IDX["cust_avg_deferral_days_norm"]]) * 90.0, 1),
                        "overdue_unpaid_pct": round(100.0 * float(cust_11_raw[U11_IDX["cust_overdue_unpaid_ratio"]]), 1),
                    },
                },
                "prior_history": prior_history_rows,
                "predictions": predictions,
            }

    def rank_buyers_by_purchase_prob(
        self,
        *,
        as_of_date: Optional[str] = None,
        sort_by: str = "1d",
        active_within_days: Optional[int] = 90,
        query: str = "",
        limit: int = 100,
        selection: Optional[str] = None,
        batch_size: int = 128,
    ) -> Dict[str, Any]:
        """Fast separated `p_purchase` scoring across all active buyers using `forward_order_gate_only()`.

        Runs strictly on each buyer's seen formulations (`K ~ 4..19` instead of `1,231`, skipping
        `OptionAUnseenHead` and `esmm_unseen_gate_head` completely) with `< 1e-5` bit-exact parity
        to the full model's `esmm_order_logits`. Results per `(as_of_date, active_within_days, selection)`
        are cached so re-sorting across horizons or filtering is instant (`< 2 ms`).
        """
        if not self.esmm_order_gate:
            raise ValueError("Separated p_purchase ranking requires an ESMM order-gate checkpoint.")

        as_of_ts = pd.Timestamp(as_of_date).normalize() if as_of_date else self._default_as_of_date
        query_day = int((as_of_ts - PURCHASE_DATE_ORIGIN).days)
        eff_days = int(active_within_days) if (active_within_days is not None and int(active_within_days) > 0) else 0
        sort_clean = str(sort_by or "1d").strip().lower()
        if sort_clean not in (*HORIZON_KEYS, "platt_1d"):
            sort_clean = "1d"
        lim = max(1, min(500, int(limit)))
        q_str = (query or "").strip().lower()

        with self.lock:
            if selection is not None and str(selection).strip().lower() != self.active_selection:
                self._load_selection_weights(selection)
                self._buy_now_cache.clear()

            cache_key = (str(as_of_ts.date()), eff_days, self.active_selection, self.manifest_sha256)
            cached_entry = self._buy_now_cache.get(cache_key)
            cache_hit = cached_entry is not None

            if cached_entry is None:
                t_all0 = time.perf_counter()
                allowed_row, _ = self._compute_causal_eligibility(as_of_ts)

                # Collect buyers with >= 1 prior order strictly < query_day (and within active window if set)
                min_last_day = (query_day - eff_days) if eff_days > 0 else -10**9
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

                    cand_38, cust_11_raw = self._native_engine.build_split(cid, as_of_ts)
                    extra_5_sub = self._extra5_engine.build_for_customer_subset(cid, query_day, seen_arr)
                    cand_42_sub = assemble_cand_42(cand_38[seen_arr], extra_5_sub)
                    cust_7 = cust_11_raw[[0, 2, 3, 4, 5, 6, 8]].astype(np.float32, copy=True)

                    # Customer & seen-only item timing + 5-span Log-Normal params
                    prior_odays = odays_all[:stop_o].tolist()
                    cust_t4_tuple, _, _ = _customer_timing(
                        prior_odays, query_day, (self._fb_cust_med, self._fb_cust_std)
                    )
                    cust_t4 = np.asarray(cust_t4_tuple, dtype=np.float32)
                    cust_in = np.concatenate([cust_7, cust_t4], axis=-1).astype(np.float32)

                    k_n = len(seen_bns_list)
                    cand_in_sub = np.empty((k_n, NUM_CAND_43_TIMING_FEATURES), dtype=np.float32)
                    cand_in_sub[:, :4] = cand_42_sub[:, :4]
                    cand_in_sub[:, 5:42] = cand_42_sub[:, 5:42]

                    cust_span = np.zeros((NUM_SPANS_5, NUM_CUST_SPAN_FEATURES), dtype=np.float32)
                    item_params_sub = np.zeros((k_n, ITEM_REPL_PARAM_DIM), dtype=np.float32)

                    c_age = float(max(0, query_day - last_ord_day))
                    if stop_o >= 2:
                        c_gaps = np.diff(odays_all[:stop_o].astype(np.float64))
                        c_med_ln, c_sig_ln = _ewma_log_mean_and_eb_sigma(c_gaps, self._cust_log_std_prior)
                        c_med_disp: Optional[float] = float(np.clip(np.median(c_gaps), 1.0, 365.0))
                    else:
                        c_med_ln, c_sig_ln = max(1.0, float(self._fb_cust_med)), float(self._cust_log_std_prior)
                        c_med_disp = float(self._fb_cust_med)
                    c_exp_n, c_due_z, _, c_lapse = compute_span_raw_expected_and_due_z_scalar(
                        c_age, c_med_ln, c_sig_ln, ratio=1.0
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

                    prof = self._profiles.get(cid, {})
                    comp = self.company_map.get(cid, {})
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
                            "city_id": int(prof.get("city_id", 0)),
                            "region_id": int(prof.get("region_id", 0)),
                            "industry_id": int(prof.get("industry_id", 0)),
                            "text_vec": self._company_texts.get(cid),
                            "row_base": {
                                "customer_id": cid,
                                "company_name": nm,
                                "city": ct,
                                "region": rg,
                                "industry": ind_s,
                                "prior_order_days": int(stop_o),
                                "seen_formulations": int(seen_elig.sum()),
                                "last_order_date": str(last_ord_ts.date()),
                                "days_since_last": int(max(0, query_day - last_ord_day)),
                                "wait": wait_info,
                                "_blob": f"{cid} {nm} {ct} {rg} {ind_s}".lower(),
                            },
                        }
                    )
                t_feat_ms = 1000.0 * (time.perf_counter() - t_feat0)

                # Length-bucket by `k` so padded `K_max` per batch stays tiny (~4..19 instead of 1,231!)
                items_meta.sort(key=lambda r: r["k"])
                t_mod0 = time.perf_counter()
                seq_len = int(self.ranker.max_seq_len)
                bsz_cap = max(16, int(batch_size))
                shift_1d = float(self.bayes_logit_shift_1d)
                platt_rc = self.active_calibrator.get("platt_returning_calendar") or {}
                has_platt = "a_order" in platt_rc and "b_order" in platt_rc
                p_a = float(platt_rc.get("a_order", 1.0))
                p_b = float(platt_rc.get("b_order", 0.0))

                scored_rows: List[Dict[str, Any]] = []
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
                    ord_raw = out_gate["esmm_order_logits"].cpu().numpy()  # (b_n, 5)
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
                        scored_rows.append(row)

                if self.dev.type == "mps":
                    torch.mps.synchronize()
                elif self.dev.type == "cuda":
                    torch.cuda.synchronize(self.dev)
                t_mod_ms = 1000.0 * (time.perf_counter() - t_mod0)
                t_tot_ms = 1000.0 * (time.perf_counter() - t_all0)

                cached_entry = {
                    "rows": scored_rows,
                    "timings_ms": {
                        "features_seen_only": round(t_feat_ms, 1),
                        "order_gate_model": round(t_mod_ms, 1),
                        "total": round(t_tot_ms, 1),
                    },
                    "summary": {
                        "scored_buyers": len(scored_rows),
                        "high_intent_1d_ge_20pct": sum(1 for r in scored_rows if r["probs_disjoint"]["1d"] >= 0.20),
                        "high_intent_7d_ge_50pct": sum(1 for r in scored_rows if r["probs_disjoint"]["1_7d"] >= 0.50),
                        "due_or_overdue": sum(1 for r in scored_rows if r["wait"]["status"] in ("due", "overdue")),
                    },
                }
                self._buy_now_cache[cache_key] = cached_entry
                while len(self._buy_now_cache) > 8:
                    self._buy_now_cache.popitem(last=False)
            else:
                self._buy_now_cache.move_to_end(cache_key)

            t_sort0 = time.perf_counter()
            all_rows = cached_entry["rows"]
            filtered = [r for r in all_rows if q_str in r["_blob"]] if q_str else list(all_rows)
            if sort_clean == "platt_1d":
                filtered.sort(
                    key=lambda r: (
                        r["platt_1d_prob"] if r["platt_1d_prob"] is not None else r["probs_disjoint"]["1d"],
                        r["probs_disjoint"]["1_7d"],
                    ),
                    reverse=True,
                )
            else:
                filtered.sort(
                    key=lambda r: (r["probs_disjoint"].get(sort_clean, 0.0), r["probs_disjoint"]["1d"]),
                    reverse=True,
                )
            top_rows = []
            for rank_i, r in enumerate(filtered[:lim], start=1):
                clean_r = {k: v for k, v in r.items() if k != "_blob"}
                clean_r["rank"] = rank_i
                top_rows.append(clean_r)
            sort_ms = round(1000.0 * (time.perf_counter() - t_sort0), 2)

            return {
                "release_info": {
                    "release_id": self.release_id,
                    "selection": self.active_selection,
                    "epoch": self.active_epoch,
                },
                "as_of_date": str(as_of_ts.date()),
                "active_within_days": eff_days,
                "sort_by": sort_clean,
                "query": query,
                "total_matched": len(filtered),
                "summary": cached_entry["summary"],
                "cache_hit": cache_hit,
                "timings_ms": {
                    **cached_entry["timings_ms"],
                    "filter_and_sort": sort_ms,
                },
                "buyers": top_rows,
            }

    def predict_batch(self, requests: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        """Score a batch of inference requests (`[{customer_id, as_of_date?, mode?, sort_by?, top_k?, selection?}]`)."""
        results: List[Dict[str, Any]] = []
        for req in requests:
            cid = str(req.get("customer_id", "")).strip()
            if not cid:
                results.append({"error": "Missing customer_id"})
                continue
            results.append(
                self.live_infer(
                    cid,
                    as_of_date=req.get("as_of_date") or req.get("as_of"),
                    mode=str(req.get("mode", "blended")),
                    sort_by=str(req.get("sort_by", "1d")),
                    top_k=int(req.get("top_k", 20)),
                    selection=req.get("selection"),
                )
            )
        return results


def load_default_train_split_validation_engine(
    *,
    device: Optional[str] = None,
    checkpoint_kind: str = "ndcg",
    checkpoint_override: Optional[Path] = None,
) -> Optional[Any]:
    """Load the strictly train-split T2-1 5-Span ESMM `V2FullLiveDemoEngine` for Val-split validation
    (`Train < 2026-02-01` -> `Val 2026-02-02 .. 2026-06-30`, zero held-out Test `>= 2026-07-01` access)
    when its local checkpoint and prepared validation cache exist. Returns `None` gracefully otherwise.
    """
    from recommender.experiments.v2_full.config import PREPARED_ROOT, V2_FULL_REFERENCE_PATH
    from recommender.experiments.v2_full.demo_engine import V2FullLiveDemoEngine

    if not (PREPARED_ROOT / "val_meta.pt").is_file() or not V2_FULL_REFERENCE_PATH.is_file():
        return None

    ckpt_path = Path(checkpoint_override) if checkpoint_override is not None else None
    if ckpt_path is None:
        t2_dir = Path("checkpoints/v2_full/neg_dates_w2_2mem_neg50_mh_rcr_muon_ep7_all_muon_span_esmm-seed42")
        fname = "best_discovery.pt" if str(checkpoint_kind).strip().lower() == "discovery" else "best_ndcg.pt"
        cand = t2_dir / fname
        if cand.is_file():
            ckpt_path = cand

    try:
        return V2FullLiveDemoEngine(
            device=device,
            checkpoint_kind=checkpoint_kind,
            checkpoint_override=ckpt_path,
        )
    except Exception as exc:
        print(
            f"[deploy-live] Warning: could not attach train-split validation engine ({type(exc).__name__}: {exc}); "
            "Historical Validation tab will be hidden.",
            flush=True,
        )
        return None


def create_deployment_server(
    engine: DeploymentLiveInferenceEngine,
    *,
    validation_engine: Optional[Any] = None,
    host: str = "127.0.0.1",
    port: int = 8780,
    allow_web_shutdown: bool = False,
) -> ThreadingHTTPServer:
    """Create a production HTTP API + interactive dashboard server backed by `DeploymentLiveInferenceEngine`,
    optionally attaching a companion strictly train-split `validation_engine` (`V2FullLiveDemoEngine`)
    for the Historical Validation tab (`Train < 2026-02-01` -> `Val 2026-02-02 .. 2026-06-30`)."""
    from .dashboard_html import HTML_PAGE

    val_n_cases = int(getattr(validation_engine, "n_cases", 0)) if validation_engine is not None else 0
    server_ref: Dict[str, Optional[ThreadingHTTPServer]] = {"server": None}
    docs_dir = Path("docs")

    def _merged_metadata() -> Dict[str, Any]:
        meta = engine.metadata_payload()
        meta["supports_web_shutdown"] = bool(allow_web_shutdown)
        meta["has_architecture_3d"] = (docs_dir / "architecture_3d.html").is_file()
        ckpts = engine.manifest.get("checkpoints") or {}
        meta["available_selections"] = [
            {"value": k, "epoch": int(v.get("epoch", 0))}
            for k, v in ckpts.items()
        ]
        meta["active_selection"] = engine.active_selection
        if validation_engine is not None and val_n_cases > 0:
            vmeta = validation_engine.metadata_payload()
            meta["test_baskets_total"] = val_n_cases
            meta["test_date_range"] = vmeta.get("test_date_range", ["2026-02-02", "2026-06-30"])
            meta["filter_counts"] = vmeta.get("filter_counts", meta.get("filter_counts", {}))
            meta["cohort_counts"] = vmeta.get("cohort_counts", {})
            meta["supports_ranking_modes"] = bool(vmeta.get("supports_ranking_modes", True))
            meta["ranking_modes"] = vmeta.get("ranking_modes", [])
            if vmeta.get("val_metrics"):
                meta["val_metrics"] = vmeta["val_metrics"]
            meta["validation_model_info"] = {
                "variant": vmeta.get("active_variant", "T2-1 5-Span ESMM"),
                "epoch": vmeta.get("active_epoch", 4),
                "checkpoint_kind": vmeta.get("checkpoint_kind", "ndcg"),
                "train_cutoff": "2026-02-01",
                "val_date_range": vmeta.get("test_date_range", ["2026-02-02", "2026-06-30"]),
                "heldout_test_start": "2026-07-01",
                "num_base_names": int(vmeta.get("num_base_names", 0)),
                "n_cases": val_n_cases,
                "supports_val_buy_now_backtest": bool(
                    hasattr(validation_engine, "backtest_buy_now_on_val_date")
                    and getattr(validation_engine, "esmm_order_gate", False)
                ),
            }
        return meta

    class DeploymentHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Mapping[str, Any], status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path in (
                "/docs/architecture_3d.html",
                "/docs/architecture_3d.svg",
                "/docs/TECHNICAL_ARCHITECTURE.md",
                "/docs/PROJECT_EVOLUTION.md",
            ):
                doc_file = docs_dir / Path(parsed.path).name
                if not doc_file.is_file():
                    self._send_json({"error": f"Document not found: {parsed.path}"}, status=404)
                    return
                ctype = (
                    "text/html; charset=utf-8"
                    if doc_file.suffix == ".html"
                    else ("image/svg+xml" if doc_file.suffix == ".svg" else "text/markdown; charset=utf-8")
                )
                body = doc_file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/health":
                hp = engine.health_payload()
                hp["validation_attached"] = validation_engine is not None and val_n_cases > 0
                hp["validation_cases"] = val_n_cases
                self._send_json(hp)
            elif parsed.path == "/api/meta":
                self._send_json(_merged_metadata())
            elif parsed.path == "/api/companies":
                qs = parse_qs(parsed.query)
                q = qs.get("q", [""])[0]
                limit = int(qs.get("limit", ["30"])[0])
                self._send_json(engine.search_companies(query=q, limit=limit))
            elif parsed.path == "/api/case":
                if validation_engine is None or val_n_cases <= 0:
                    self._send_json(
                        {"error": "Train-split validation engine is not attached on this server."}, status=501
                    )
                    return
                qs = parse_qs(parsed.query)
                mode = qs.get("mode", ["blended"])[0]
                if "idx" in qs:
                    idx = max(0, min(val_n_cases - 1, int(qs["idx"][0])))
                else:
                    flt = qs.get("filter", ["any"])[0]
                    pool_ids = validation_engine.filter_indices.get(flt, validation_engine.filter_indices["any"])
                    idx = random.choice(pool_ids)
                self._send_json(validation_engine.evaluate_case(idx, mode=mode))
            elif parsed.path == "/api/val_buy_now":
                if validation_engine is None or not hasattr(validation_engine, "backtest_buy_now_on_val_date"):
                    self._send_json(
                        {"error": "Train-split validation p_purchase backtest is not available on this server."},
                        status=501,
                    )
                    return
                qs = parse_qs(parsed.query)
                as_of = qs.get("as_of", [None])[0] or None
                sort_by = qs.get("sort_by", ["1d"])[0]
                active_days_raw = qs.get("active_days", ["90"])[0]
                active_days = int(active_days_raw) if str(active_days_raw).isdigit() else 90
                q = qs.get("q", [""])[0]
                limit = int(qs.get("limit", ["100"])[0])
                try:
                    self._send_json(
                        validation_engine.backtest_buy_now_on_val_date(
                            as_of_date=as_of,
                            active_within_days=active_days,
                            sort_by=sort_by,
                            query=q,
                            limit=limit,
                        )
                    )
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=400)
            elif parsed.path == "/api/buy_now":
                qs = parse_qs(parsed.query)
                as_of = qs.get("as_of", [None])[0] or None
                sort_by = qs.get("sort_by", ["1d"])[0]
                active_days_raw = qs.get("active_days", ["90"])[0]
                active_days = int(active_days_raw) if str(active_days_raw).isdigit() else 90
                q = qs.get("q", [""])[0]
                limit = int(qs.get("limit", ["100"])[0])
                sel = qs.get("selection", [None])[0] or None
                try:
                    self._send_json(
                        engine.rank_buyers_by_purchase_prob(
                            as_of_date=as_of,
                            sort_by=sort_by,
                            active_within_days=active_days,
                            query=q,
                            limit=limit,
                            selection=sel,
                        )
                    )
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=400)
            elif parsed.path == "/api/live_infer":
                qs = parse_qs(parsed.query)
                cid = qs.get("customer_id", [""])[0].strip()
                if not cid:
                    self._send_json({"error": "Missing customer_id"}, status=400)
                    return
                as_of = qs.get("as_of", [None])[0] or None
                mode = qs.get("mode", ["blended"])[0]
                sort_by = qs.get("sort_by", ["1d"])[0]
                top_k = int(qs.get("top_k", ["20"])[0])
                sel = qs.get("selection", [None])[0] or None
                try:
                    self._send_json(
                        engine.live_infer(
                            cid,
                            as_of_date=as_of,
                            mode=mode,
                            sort_by=sort_by,
                            top_k=top_k,
                            selection=sel,
                        )
                    )
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=400)
            else:
                self._send_json({"error": f"Not found: {parsed.path}"}, status=404)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            content_len = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(content_len) if content_len > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            except (UnicodeDecodeError, ValueError) as exc:
                self._send_json({"error": f"Invalid JSON body: {exc}"}, status=400)
                return

            if parsed.path == "/api/live_infer":
                if isinstance(body.get("requests"), list):
                    self._send_json(
                        {
                            "release_id": engine.release_id,
                            "selection": engine.active_selection,
                            "results": engine.predict_batch(body["requests"]),
                        }
                    )
                    return
                cid = str(body.get("customer_id", "")).strip()
                if not cid:
                    self._send_json({"error": "Missing customer_id"}, status=400)
                    return
                try:
                    self._send_json(
                        engine.live_infer(
                            cid,
                            as_of_date=body.get("as_of_date") or body.get("as_of"),
                            mode=str(body.get("mode", "blended")),
                            sort_by=str(body.get("sort_by", "1d")),
                            top_k=int(body.get("top_k", 20)),
                            selection=body.get("selection"),
                        )
                    )
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=400)
            elif parsed.path == "/api/reload":
                try:
                    self._send_json(engine.reload_if_changed(selection=body.get("selection")))
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
            elif parsed.path == "/api/selection":
                sel = str(body.get("selection", "")).strip()
                if not sel:
                    self._send_json({"error": "Missing selection"}, status=400)
                    return
                try:
                    self._send_json(engine.switch_selection(sel))
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=400)
            elif parsed.path == "/api/shutdown":
                if not allow_web_shutdown:
                    self._send_json(
                        {"error": "Web shutdown is disabled on this server (start with --allow-web-shutdown)."},
                        status=403,
                    )
                    return
                self._send_json({"status": "shutting_down", "message": "Server shutting down cleanly."})
                srv_obj = server_ref.get("server")
                if srv_obj is not None:
                    def _do_shutdown() -> None:
                        time.sleep(0.15)
                        srv_obj.shutdown()
                    threading.Thread(target=_do_shutdown, daemon=True).start()
            else:
                self._send_json({"error": f"Not found: {parsed.path}"}, status=404)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer((host, port), DeploymentHandler)
    server_ref["server"] = server
    return server


__all__ = [
    "DeploymentLiveInferenceEngine",
    "create_deployment_server",
    "load_default_train_split_validation_engine",
    "resolve_active_release_dir",
]
