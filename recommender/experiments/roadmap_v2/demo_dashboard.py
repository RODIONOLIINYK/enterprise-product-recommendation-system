"""Interactive live demo dashboard for the active recommendation model (`v2_full` default, `v1` optional).

Usage:
    # Default: canonical v2_full single-stage E2E Wave2BE2ERanker + Option A (strictly Validation, zero Test access):
    PYTHONPATH=. ./venv/bin/python -m recommender.experiments.roadmap_v2.demo_dashboard --port 8765

    # Legacy v1 Stage 5 Shared-UV model on held-out Test baskets (>= 2026-02-19):
    PYTHONPATH=. ./venv/bin/python -m recommender.experiments.roadmap_v2.demo_dashboard --model v1 --allow-heldout-test --port 8765
"""

import argparse
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import random
import sys
import threading
import time
from typing import Any, Dict, List, Mapping, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import torch

from recommender.catalogue import RollingCandidatePool, load_product_catalogue
from recommender.development import load_development_purchases
from recommender.experiments.rolling_candidate_v2.config import DEFAULT_RETRIEVER
from recommender.experiments.static_enrichment.metadata import load_enriched_companies
from recommender.scope import get_datasets_locs
from recommender.sequences import PURCHASE_DATE_ORIGIN
from recommender.split import TEST_START, TRAIN_CUTOFF
from recommender.text import load_cached_embeddings
from recommender.train_ranker import company_embeddings_path
from recommender.train_retriever import build_customer_metadata

from .clean_ranker import CleanStage5BaseNameRanker, SharedUVStage5Ranker
from .config import EVIDENCE_ROOT
from .dated_baskets import (
    ENRICHMENT,
    VOCABS,
    first_observed_pack_indices,
)
from .evaluate_stage5_test import (
    CLEANED_PURCHASES_PATH,
    RAW_WORKBOOK_PATH,
    build_test_basket_cases,
    load_aligned_full_commercial_events,
    load_all_cleaned_purchases,
)
from .native_base_name import (
    CANDIDATE_38_FEATURE_NAMES,
    CUSTOMER_DYNAMIC_11_FEATURE_NAMES,
    NativeBaseNameFeatureEngine,
    build_base_name_static_representations,
    candidate_storage_dtype,
    observed_pack_ids,
    representative_attr_ids,
)
from .parsed_spec_features import parse_company_equipment_domains
from .run_stage5 import _stage5_tower, _verify_reference_files
from .stage5_base_entity import build_base_name_universe


ACTIVE_REF_PATH = EVIDENCE_ROOT / "stage5_reference.json"
C_IDX = {name: i for i, name in enumerate(CANDIDATE_38_FEATURE_NAMES)}
U_IDX = {name: i for i, name in enumerate(CUSTOMER_DYNAMIC_11_FEATURE_NAMES)}


def _case_filter_indices(cases):
    return {
        "any": list(range(len(cases))),
        "returning": [i for i, c in enumerate(cases) if not c.first],
        "first_observed": [i for i, c in enumerate(cases) if c.first],
        "has_new": [i for i, c in enumerate(cases) if (c.new.any() or c.extra_new_bn_targets > 0) and not c.first],
        "multi_item": [i for i, c in enumerate(cases) if int(c.target.sum()) + c.extra_bn_targets >= 2],
    }


def _live_candidate_features(values, storage_dtype):
    return values.astype(storage_dtype, copy=False).astype(np.float32, copy=False)


class Stage5LiveDemoEngine:
    """Loads the frozen Stage 5 No-MLP Full-Pool UPS-CANR pipeline and evaluates real Test baskets live."""

    def __init__(
        self,
        *,
        allow_heldout_test: bool = False,
        device: Optional[str] = None,
        variant_override: Optional[str] = None,
        checkpoint_override: Optional[Path] = None,
        frozen_v5_replay: bool = False,
    ):
        if not allow_heldout_test:
            raise PermissionError("Demo uses held-out Test baskets (>= 2026-02-19); pass --allow-heldout-test.")

        t0 = time.perf_counter()
        self.lock = threading.Lock()
        # Default to CPU for single-request real-time serving (~1.13 ms median, zero MPS sync overhead!)
        self.dev = torch.device(device) if device else torch.device("cpu")
        self.reference = json.loads(ACTIVE_REF_PATH.read_text(encoding="utf-8"))
        _verify_reference_files(self.reference)
        self.frozen_v5_replay = frozen_v5_replay
        if frozen_v5_replay and self.reference.get("reference_id") != "stage5-v5-shared-uv-ep10":
            raise ValueError("Historical v5 replay requires the pinned stage5-v5-shared-uv-ep10 reference.")
        self.candidate_dtype = candidate_storage_dtype(self.reference.get("candidate_feature_storage_dtype", "float16"))

        print("[demo] Loading catalogue, purchases, companies & frozen static bundles...", flush=True)
        dev_purchases = load_development_purchases(str(CLEANED_PURCHASES_PATH))
        self.all_purchases = load_all_cleaned_purchases(CLEANED_PURCHASES_PATH)
        self.catalogue = load_product_catalogue(get_datasets_locs("items"))
        self.companies = load_enriched_companies(purchases=self.all_purchases, minimum_purchases=0)
        self.company_map = self.companies.drop_duplicates("customer_id").set_index("customer_id").to_dict("index")

        enrichment = torch.load(ENRICHMENT, map_location="cpu", weights_only=False)
        self.product_ids = list(enrichment["product_ids"])
        self.vocabs = torch.load(VOCABS, map_location="cpu", weights_only=False)["vocabs"]
        config = torch.load(DEFAULT_RETRIEVER, map_location="cpu", weights_only=False)["config"]
        text_file = company_embeddings_path(DEFAULT_RETRIEVER, config["company_cache_name"])
        self.texts = load_cached_embeddings(text_file, "customer_id")
        self.profiles = build_customer_metadata(self.companies, self.vocabs)

        dev_pool = RollingCandidatePool(self.catalogue, dev_purchases)
        observed_before = (None if self.reference.get("metadata_policy") == "snapshot_unverified"
                           else self.reference.get("observed_before", TRAIN_CUTOFF))
        allowed_members = observed_pack_ids(dev_pool.first_sales, observed_before)
        self.universe = build_base_name_universe(self.product_ids, self.catalogue, dev_purchases)
        self.n_bn = self.universe["num_base_names"]
        self.reps = first_observed_pack_indices(
            self.product_ids, self.universe["bn_to_member_pid_indices"], dev_pool.first_sales
        )
        self.representatives = (
            self.catalogue.set_index("product_id").loc[np.asarray(self.product_ids)[self.reps]].reset_index()
        )
        self.cat_indexed = self.catalogue.drop_duplicates("product_id").set_index("product_id")

        # Per-formulation display metadata
        self.bn_meta: List[Dict[str, str]] = []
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

        # Load commercial events & single unified NativeBaseNameFeatureEngine (~0.55 ms/req!)
        print("[demo] Reconciling commercial ledger & initializing NativeBaseNameFeatureEngine...", flush=True)
        full_commercial = load_aligned_full_commercial_events(RAW_WORKBOOK_PATH, self.all_purchases, self.catalogue)
        self.test_pool = RollingCandidatePool(self.catalogue, self.all_purchases)
        self.native_engine = NativeBaseNameFeatureEngine(
            self.all_purchases[["purchase_date", "customer_id", "product_id", "quantity"]],
            full_commercial,
            self.catalogue,
            self.companies,
            self.product_ids,
            self.universe,
            self.reps,
            allowed_member_pids=allowed_members,
            frozen_v5_replay=frozen_v5_replay,
            allow_non_monotonic=True,
            allow_heldout_test=True,
        )
        self.histories = dict(tuple(self.all_purchases.groupby("customer_id", sort=False)))

        # Fast startup pre-indexing (eliminates per-click DataFrame scans & 2.5-year table replays!)
        self._init_fast_sequence_and_resolver_indices()
        self._init_relationship_checkpoints()

        # Precompute held-out test basket index (>= 2026-02-19)
        self.cases, self.cohort_counts = build_test_basket_cases(
            self.all_purchases, self.product_ids, self.universe, self.test_pool
        )
        # Pre-index filter pools for instant UI filtering
        self.filter_indices = _case_filter_indices(self.cases)

        # Load frozen Pure Pack-Free + 65D Structured Multi-Hot Two-Tower (keep CustomerTower live for per-request u_bn!)
        print("[demo] Loading frozen 65D Two-Tower (cached v_bn + live CustomerTower u_bn) & active ranker...", flush=True)
        bn_static = build_base_name_static_representations(
            self.universe, self.product_ids, self.catalogue, self.reps, allowed_member_pids=allowed_members,
            frozen_v5_specs=self.reference["reference_id"] == "stage5-v5-shared-uv-ep10",
        )
        attr_ids = representative_attr_ids(enrichment, self.product_ids, self.reps, allowed_members)
        tt_ckpt_path = Path(self.reference["checkpoints"]["two_tower"]["path"])
        spec_dim = int(self.reference.get("num_product_structured_specs", 65))
        self.tower = _stage5_tower(
            self.universe,
            enrichment,
            num_demand_features=spec_dim,
            num_customer_tabular_features=0,
            drop_sales_branch=not bool(self.reference.get("sales_branch_enabled", False)),
        ).to(self.dev)
        tt_ckpt = torch.load(tt_ckpt_path, map_location="cpu", weights_only=False)
        self.tower.load_state_dict(tt_ckpt["model_state_dict"], strict=True)
        self.tower.eval()
        with torch.no_grad():
            p_dev = {
                "text_embedding": bn_static["text_pack_free"].float().to(self.dev),
                "demand_features": bn_static["full_specs_multihot"].float().to(self.dev),
                "attr_ids": {k: v.to(self.dev) for k, v in attr_ids.items()},
            }
            self.v_bn = self.tower.product_vectors(p_dev).detach()  # (585, 128) on device

        orig_s = torch.load(DEFAULT_RETRIEVER, map_location="cpu", weights_only=False)["model_state_dict"]
        arch = dict(self.reference["ranker_architecture"])
        ckpt_path = checkpoint_override or Path(self.reference["checkpoints"]["ranker"]["path"])
        self.active_variant = str(variant_override or arch.get("variant", "v5_shared_uv"))
        self.active_ranker_class = str(arch.get("class", "SharedUVStage5Ranker"))
        self.active_ckpt_path = str(ckpt_path)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.active_epoch = int(ck.get("epoch", 0))
        self.active_val_metrics = ck.get("metrics", {})

        if self.active_ranker_class == "SharedUVStage5Ranker":
            self.ranker: torch.nn.Module = SharedUVStage5Ranker(
                num_candidate_features=int(arch.get("num_candidate_features", len(CANDIDATE_38_FEATURE_NAMES))),
                num_customer_features=int(arch.get("num_customer_features", len(CUSTOMER_DYNAMIC_11_FEATURE_NAMES))),
                num_pairwise_bias_features=13,
                d_model=int(arch["d_model"]),
                num_heads=int(arch["num_heads"]),
                memory_ffn_dim=int(arch["memory_ffn_dim"]),
                mlp_widths=tuple(arch["mlp_widths"]),
                dropout=float(arch.get("dropout", 0.12)),
                aux_60d_enabled=False,
            ).to(self.dev)
        else:
            self.ranker = CleanStage5BaseNameRanker(
                num_base_names=self.n_bn,
                num_candidate_features=int(arch.get("num_candidate_features", len(CANDIDATE_38_FEATURE_NAMES))),
                num_customer_features=int(arch.get("num_customer_features", len(CUSTOMER_DYNAMIC_11_FEATURE_NAMES))),
                num_pairwise_bias_features=13,
                num_cities=orig_s["customer_tower.city_embedding.weight"].shape[0],
                num_regions=orig_s["customer_tower.region_embedding.weight"].shape[0],
                num_industries=orig_s["customer_tower.industry_embedding.weight"].shape[0],
                num_sales_branches=int(arch.get("num_sales_branches", 0)),
                num_categories=len(self.vocabs["category_vocab"]) + 1,
                num_subcategories=len(self.vocabs["subcategory_vocab"]) + 1,
                num_business_lines=len(self.vocabs["business_line_vocab"]) + 1,
                d_model=int(arch["d_model"]),
                num_heads=int(arch["num_heads"]),
                memory_ffn_dim=int(arch["memory_ffn_dim"]),
                mlp_widths=tuple(arch["mlp_widths"]),
                dropout=float(arch.get("dropout", 0.12)),
                aux_60d_enabled=False,
            ).to(self.dev)
        self.ranker.load_state_dict(ck["model_state_dict"], strict=True)
        self.ranker.eval()
        self.trainable_params = sum(p.numel() for p in self.ranker.parameters() if p.requires_grad)

        # Warmup once so live inference timings reflect steady-state latency
        self.evaluate_case(0)
        print(
            f"[demo] Ready in {time.perf_counter() - t0:.1f}s | {len(self.cases):,} held-out test baskets | "
            f"model={self.active_variant} (ep {self.active_epoch}, {self.trainable_params:,} params, dev={self.dev})",
            flush=True,
        )

    def _init_fast_sequence_and_resolver_indices(self) -> None:
        """Pre-index customer base_name sequences & pack-resolver timelines ONCE at startup (<0.2 ms/req)."""
        from .base_name_features import _clean_base_name

        # 1. Pre-index base_name -> (cat_id, subcat_id, line_id) from representatives
        cat_vocab = self.vocabs["category_vocab"]
        subcat_vocab = self.vocabs["subcategory_vocab"]
        line_vocab = self.vocabs["business_line_vocab"]
        rep_df = self.representatives.copy()
        rep_df["bn"] = rep_df["base_name"].map(_clean_base_name)
        bn_meta_ids: Dict[str, tuple[int, int, int]] = {}
        for bn, grp in rep_df.loc[rep_df["bn"] != ""].groupby("bn", sort=False):
            c_v = str(grp["product_category"].dropna().mode().iloc[0]).strip() if grp["product_category"].notna().any() else ""
            sc_v = str(grp["product_subcategory"].dropna().mode().iloc[0]).strip() if grp["product_subcategory"].notna().any() else ""
            bl_v = str(grp["business_line"].dropna().mode().iloc[0]).strip() if grp["business_line"].notna().any() else ""
            bn_meta_ids[bn] = (
                int(cat_vocab.get(c_v, 0)),
                int(subcat_vocab.get(sc_v, 0)),
                int(line_vocab.get(bl_v, 0)),
            )

        all_pid_to_bn = self.universe["all_pid_to_bn"]
        bn_to_idx = self.universe["bn_to_idx"]
        df = self.all_purchases[["customer_id", "purchase_date", "product_id", "quantity"]].copy()
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(1.0).clip(lower=0.0)
        df["bn"] = df["product_id"].map(all_pid_to_bn).fillna("")
        agg = (
            df.loc[df["bn"] != ""]
            .groupby(["customer_id", "purchase_date", "bn"], as_index=False, sort=False)["quantity"]
            .sum()
            .sort_values(["customer_id", "purchase_date", "bn"], kind="stable")
        )
        self._cust_seq_events: Dict[str, tuple[np.ndarray, list[tuple[int, str, int, float, int, int, int, int]]]] = {}
        for cid, grp in agg.groupby("customer_id", sort=False):
            dts = ((grp["purchase_date"] - PURCHASE_DATE_ORIGIN).dt.days).to_numpy(dtype=np.int64)
            months = grp["purchase_date"].dt.month.to_numpy(dtype=np.int64)
            evs = []
            for d_i, bn_s, q_v, m_i in zip(dts.tolist(), grp["bn"].tolist(), grp["quantity"].tolist(), months.tolist()):
                b_id = bn_to_idx.get(bn_s, -1) + 1
                c_i, sc_i, bl_i = bn_meta_ids.get(bn_s, (0, 0, 0))
                evs.append((d_i, bn_s, b_id, float(q_v), c_i, sc_i, bl_i, int(m_i)))
            self._cust_seq_events[cid] = (dts, evs)

        # 2. Pre-index pack-size resolver timelines
        pid_to_idx = {p: i for i, p in enumerate(self.product_ids)}
        self._pid_cont = [
            str(self.cat_indexed.at[p, "container_type"]).strip().upper()
            if p in self.cat_indexed.index and pd.notna(self.cat_indexed.at[p, "container_type"])
            else ""
            for p in self.product_ids
        ]
        df_sorted = df.sort_values("purchase_date", kind="stable")
        self._sku_sale_dates: Dict[int, np.ndarray] = {}
        for pid, grp in df_sorted.groupby("product_id", sort=False):
            if pid in pid_to_idx:
                self._sku_sale_dates[pid_to_idx[pid]] = grp["purchase_date"].to_numpy(dtype="datetime64[ns]")
        self._cust_sku_hist: Dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for cid, grp in df_sorted.groupby("customer_id", sort=False):
            dts = grp["purchase_date"].to_numpy(dtype="datetime64[ns]")
            pidxs = np.array([pid_to_idx.get(p, -1) for p in grp["product_id"]], dtype=np.int64)
            self._cust_sku_hist[cid] = (dts, pidxs)

    def _init_relationship_checkpoints(self) -> None:
        """Snapshot native 585-BN RelationshipTable states biweekly across Test window so random jumps advance <=14d."""
        self._rel_tables = (
            *self.native_engine._tables.values(),
            self.native_engine._complements,
        )
        max_dt = self.all_purchases["purchase_date"].max()
        anchors = list(pd.date_range(TEST_START, max_dt, freq="14D"))
        self._rel_checkpoints: list[tuple[pd.Timestamp, list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]]]] = []
        for tbl in self._rel_tables:
            tbl.reset()
        for dt in anchors:
            snap = []
            for tbl in self._rel_tables:
                tbl.advance(dt)
                snap.append((
                    tbl.pairs.astype(np.float32, copy=True),
                    tbl.source.astype(np.float32, copy=True),
                    tbl.dest.astype(np.float32, copy=True),
                    int(tbl.total),
                    int(tbl.cursor),
                ))
            self._rel_checkpoints.append((dt, snap))
        self.native_engine._last_date = anchors[-1]

    def _seek_relationship_tables(self, target_date: pd.Timestamp) -> None:
        """Restore nearest <= biweekly snapshot whenever target_date jumps backward or >14 days forward."""
        if self.native_engine._last_date is not None and 0 <= (target_date - self.native_engine._last_date).days <= 14:
            return
        chosen_dt, chosen_snap = self._rel_checkpoints[0]
        for dt, snap in self._rel_checkpoints:
            if dt <= target_date:
                chosen_dt, chosen_snap = dt, snap
            else:
                break
        for tbl, (pairs, src, dst, tot, cur) in zip(self._rel_tables, chosen_snap):
            tbl.pairs = pairs.astype(np.float64, copy=True)
            tbl.source = src.astype(np.float64, copy=True)
            tbl.dest = dst.astype(np.float64, copy=True)
            tbl.total = tot
            tbl.cursor = cur
        self.native_engine._last_date = chosen_dt

    def _fast_build_sequence(self, cid: str, pday: int, seq_len: int = 32, *, frozen_v5_replay=False) -> Dict[str, torch.Tensor]:
        """Bit-exact single-customer base_name 32-event sequence builder (<0.1 ms)."""
        sequence = np.zeros((1, seq_len, 9), dtype=np.float32)
        seq_rel_qty = np.zeros((1, seq_len), dtype=np.float32)
        cust_median_gap_days = np.full((1,), 30.0, dtype=np.float32)
        attn_mask = np.zeros((1, seq_len), dtype=np.int64)
        seq_bn_ids = np.zeros((1, seq_len), dtype=np.int64)
        seq_cat_ids = np.zeros((1, seq_len), dtype=np.int64)
        seq_subcat_ids = np.zeros((1, seq_len), dtype=np.int64)
        seq_line_ids = np.zeros((1, seq_len), dtype=np.int64)
        seq_dates = np.zeros((1, seq_len), dtype=np.float32)

        entry = self._cust_seq_events.get(cid)
        if entry is not None:
            dts, evs = entry
            stop = int(dts.searchsorted(pday, side="left"))
            if stop > 0:
                log60 = math.log1p(60.0)
                log50 = math.log1p(50.0)
                prior_evs = evs[:stop]
                uniq_days = []
                for ev in prior_evs:
                    if not uniq_days or ev[0] != uniq_days[-1]:
                        uniq_days.append(ev[0])
                if len(uniq_days) >= 2:
                    day_gaps = [b - a for a, b in zip(uniq_days, uniq_days[1:])]
                    cust_median_gap_days[0] = float(np.median(day_gaps))
                bn_counts: Dict[str, int] = {}
                bn_vols: Dict[str, float] = {}
                cum_vol = 0.0
                start_keep = max(0, stop - seq_len)
                max_window_log_q = max(
                    (math.log1p(max(0.0, ev[3])) for ev in prior_evs[start_keep:]),
                    default=0.0,
                )
                prev_day = prior_evs[0][0]
                last_day = prior_evs[-1][0]
                for idx_e, (d_i, bn_s, b_id, q_v, c_i, sc_i, bl_i, m_i) in enumerate(prior_evs):
                    if frozen_v5_replay and b_id == 0:
                        bn_s = ""
                    prev_cnt = bn_counts.get(bn_s, 0)
                    bn_counts[bn_s] = prev_cnt + 1
                    bn_vols[bn_s] = bn_vols.get(bn_s, 0.0) + q_v
                    cum_vol += q_v
                    gap_days = max(0, d_i - prev_day) if idx_e > 0 else 0
                    prev_day = d_i
                    if idx_e >= start_keep:
                        slot = idx_e - start_keep
                        attn_mask[0, slot] = 1
                        seq_bn_ids[0, slot] = b_id
                        seq_cat_ids[0, slot] = c_i
                        seq_subcat_ids[0, slot] = sc_i
                        seq_line_ids[0, slot] = bl_i
                        seq_dates[0, slot] = float(d_i) / 365.25
                        seq_rel_qty[0, slot] = (
                            math.log1p(max(0.0, q_v)) / max_window_log_q
                            if max_window_log_q > 0.0
                            else 0.0
                        )
                        age_rel = max(0, last_day - d_i)
                        angle = 2.0 * math.pi * (m_i - 1) / 12.0
                        sequence[0, slot, 0] = min(1.0, math.log1p(q_v) / log60)
                        sequence[0, slot, 1] = float(age_rel) / (float(age_rel) + 90.0)
                        sequence[0, slot, 2] = min(1.0, float(gap_days) / 365.0)
                        sequence[0, slot, 3] = math.sin(angle)
                        sequence[0, slot, 4] = math.cos(angle)
                        sequence[0, slot, 5] = min(1.0, math.log1p(prev_cnt) / log50)
                        sequence[0, slot, 6] = min(1.0, bn_vols[bn_s] / max(cum_vol, 1e-6))
                        sequence[0, slot, 7] = 1.0 if prev_cnt > 0 else 0.0
                        sequence[0, slot, 8] = 1.0
        return {
            "sequence": torch.from_numpy(sequence),
            "seq_rel_qty": torch.from_numpy(seq_rel_qty),
            "cust_median_gap_days": torch.from_numpy(cust_median_gap_days),
            "attention_mask": torch.from_numpy(attn_mask),
            "seq_product_ids": torch.from_numpy(seq_bn_ids),
            "seq_category_ids": torch.from_numpy(seq_cat_ids),
            "seq_subcategory_ids": torch.from_numpy(seq_subcat_ids),
            "seq_business_line_ids": torch.from_numpy(seq_line_ids),
            "seq_purchase_dates": torch.from_numpy(seq_dates),
        }

    def _fast_resolve_skus(self, top_bns: np.ndarray, cid: str, date: pd.Timestamp, row_allowed: np.ndarray) -> np.ndarray:
        """Bit-exact single-customer causal pack-size resolver (<0.2 ms)."""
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

    def metadata_payload(self) -> Dict[str, Any]:
        return {
            "model_family": "v1",
            "title": "Stage 5 No-MLP Full-Pool UPS-CANR — Live Held-Out Test Demo",
            "split_label": "Held-Out Test",
            "split_window_note": f"Held-out Test window {self.cases[0].date.date()} → {self.cases[-1].date.date()}",
            "pipeline_labels": {
                "step2_title": "2. 38D Cand + 11D Cust + 32-Seq",
                "step2_desc": "base_name + 3A fin + 3C mgr + 3E specs",
                "step3_title": "3. Full-Pool UPS-CANR (No MLP)",
                "step3_desc": f"Scores all {self.n_bn} formulations directly",
            },
            "supports_ranking_modes": False,
            "ranking_modes": [],
            "reference_id": self.reference["reference_id"],
            "active_variant": self.active_variant,
            "active_epoch": self.active_epoch,
            "trainable_params": self.trainable_params,
            "device": str(self.dev),
            "num_base_names": self.n_bn,
            "num_features": len(CANDIDATE_38_FEATURE_NAMES),
            "num_customer_features": len(CUSTOMER_DYNAMIC_11_FEATURE_NAMES),
            "test_baskets_total": len(self.cases),
            "test_date_range": [str(self.cases[0].date.date()), str(self.cases[-1].date.date())],
            "cohort_counts": self.cohort_counts,
            "filter_counts": {k: len(v) for k, v in self.filter_indices.items()},
            "val_metrics": self.active_val_metrics,
        }

    def evaluate_case(self, case_idx: int, *, mode: str = "blended") -> Dict[str, Any]:
        with self.lock:
            c = self.cases[case_idx]
            cid = c.customer
            date = c.date
            day_int = int((date - PURCHASE_DATE_ORIGIN).days)

            # Time-travel seek (demo-only artifact; live production stays at 'today'!)
            self._seek_relationship_tables(date)

            # 1. Strictly-prior native 38D candidate + 11D current customer state + 32-event sequence (< date)
            t_feat0 = time.perf_counter()
            cand_38, cust_11 = self.native_engine.build_split(cid, date)
            cand_38 = _live_candidate_features(cand_38, self.candidate_dtype)
            seqs = self._fast_build_sequence(cid, day_int, frozen_v5_replay=self.frozen_v5_replay)
            seqs["sequence"][..., 3:5] = 0.0  # calendar month permanently zeroed
            t_feat_ms = 1000.0 * (time.perf_counter() - t_feat0)

            hist_df = self.histories[cid]
            prior_df = hist_df.loc[hist_df["purchase_date"] < date].sort_values("purchase_date", ascending=False)

            # 2. Live CustomerTower u_bn + Full-Pool UPS-CANR forward pass (ALL 585 eligible formulations!)
            t_inf0 = time.perf_counter()
            prof_ids = self.profiles.get(cid, {})
            text_vec = torch.from_numpy(self.texts.get(cid, np.zeros(1024, dtype=np.float32))).unsqueeze(0).to(self.dev)
            city_t = torch.tensor([prof_ids.get("city_id", 0)], dtype=torch.long, device=self.dev)
            reg_t = torch.tensor([prof_ids.get("region_id", 0)], dtype=torch.long, device=self.dev)
            ind_t = torch.tensor([prof_ids.get("industry_id", 0)], dtype=torch.long, device=self.dev)
            seq_t = seqs["sequence"].to(self.dev)
            mask_t = seqs["attention_mask"].to(self.dev)
            seq_pid_t = seqs["seq_product_ids"].to(self.dev)
            seq_dt_t = seqs["seq_purchase_dates"].to(self.dev)
            pday_t = torch.tensor([float(day_int)], dtype=torch.float32, device=self.dev)
            allowed_t = torch.from_numpy(c.allowed).unsqueeze(0).to(self.dev)
            with torch.no_grad():
                if isinstance(self.ranker, SharedUVStage5Ranker):
                    c_in = {
                        "text_embedding": text_vec,
                        "city_id": city_t,
                        "region_id": reg_t,
                        "industry_id": ind_t,
                        "tabular_features": torch.zeros((1, 0), dtype=torch.float32, device=self.dev),
                        "sequence": seq_t,
                        "attention_mask": mask_t,
                        "seq_product_ids": seq_pid_t,
                        "seq_purchase_dates": seq_dt_t,
                    }
                    u_bn = self.tower.encode_purchase(c_in, self.v_bn).squeeze(1)  # (1, 128) live!
                    inp = {
                        "customer_vector": u_bn,
                        "customer_features": torch.from_numpy(cust_11).unsqueeze(0).to(self.dev),
                        "catalog_product_vectors": self.v_bn,
                        "sequence": seq_t,
                        "attention_mask": mask_t,
                        "seq_product_ids": seq_pid_t,
                        "seq_purchase_dates": seq_dt_t,
                        "prediction_day": pday_t,
                        "candidate_features": torch.from_numpy(cand_38).unsqueeze(0).to(self.dev),
                        "candidate_mask": allowed_t,
                    }
                else:
                    inp = {
                        "text_embedding": text_vec,
                        "city_id": city_t,
                        "region_id": reg_t,
                        "industry_id": ind_t,
                        "customer_features": torch.from_numpy(cust_11).unsqueeze(0).to(self.dev),
                        "sequence": seq_t,
                        "attention_mask": mask_t,
                        "seq_product_ids": seq_pid_t,
                        "seq_category_ids": seqs["seq_category_ids"].to(self.dev),
                        "seq_subcategory_ids": seqs["seq_subcategory_ids"].to(self.dev),
                        "seq_business_line_ids": seqs["seq_business_line_ids"].to(self.dev),
                        "seq_purchase_dates": seq_dt_t,
                        "prediction_day": pday_t,
                        "candidate_features": torch.from_numpy(cand_38).unsqueeze(0).to(self.dev),
                        "candidate_vectors": self.v_bn.unsqueeze(0),
                        "candidate_mask": allowed_t,
                    }
                logits = self.ranker(**inp).logits.squeeze(0).cpu()
                if self.dev.type == "mps":
                    torch.mps.synchronize()
            t_inf_ms = 1000.0 * (time.perf_counter() - t_inf0)

            order = logits.argsort(descending=True, stable=True).numpy()
            rank_of_bn = {int(bn_i): pos + 1 for pos, bn_i in enumerate(order.tolist())}
            top10 = order[:10]

            # 3. Resolve Top-10 base_names -> concrete eligible pack SKUs strictly < date
            t_res0 = time.perf_counter()
            resolved_sku_idx = self._fast_resolve_skus(top10, cid, date, c.sku_allowed)
            t_res_ms = 1000.0 * (time.perf_counter() - t_res0)

            # 4. Human-readable strictly-prior customer stats & purchase history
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
                # Aggregate same-day same-base_name lines (matching model sequence view!)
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

            # Customer profile + financial/equipment signals from feats_np[0] (customer-level columns are broadcast)
            comp = self.company_map.get(cid, {})
            desc_str = str(comp.get("description", "")) if pd.notna(comp.get("description", "")) else ""
            ind_str = str(comp.get("industry_branch", "")) if pd.notna(comp.get("industry_branch", "")) else ""
            equip_domains = sorted(parse_company_equipment_domains(desc_str, ind_str, frozen_v5=self.frozen_v5_replay))

            customer_panel = {
                "customer_id": cid,
                "company_name": str(comp.get("company_name", cid)) if pd.notna(comp.get("company_name", "")) else cid,
                "city": str(comp.get("city", "—")) if pd.notna(comp.get("city", "")) else "—",
                "region": str(comp.get("region_code", "—")) if pd.notna(comp.get("region_code", "")) else "—",
                "industry": ind_str or "—",
                "sales_branch": str(comp.get("sales_branch", "—")) if pd.notna(comp.get("sales_branch", "")) else "—",
                "description_snippet": (desc_str[:220] + "…") if len(desc_str) > 220 else (desc_str or "No company description recorded."),
                "equipment_domains": equip_domains,
                "is_first_observed": bool(c.first),
                "prior_order_days": int(len(prior_dates)),
                "prior_line_items": int(len(prior_df)),
                "prior_distinct_formulations": int(len(prior_bns)),
                "prior_total_quantity": round(float(prior_df["quantity"].sum()), 1) if not prior_df.empty else 0.0,
                "median_order_gap_days": round(median_gap_days, 1) if median_gap_days is not None else None,
                "days_since_last_order": days_since_last,
                "financial": {
                    "prepaid_or_cash_pct": round(100.0 * float(cust_11[U_IDX["cust_prepaid_or_cash_ratio"]]), 1),
                    "avg_deferral_days": round(90.0 * float(cust_11[U_IDX["cust_avg_deferral_days_norm"]]), 1),
                    "actual_vs_contract_ratio": round(2.0 * float(cust_11[U_IDX["cust_actual_vs_contract_pay_ratio"]]), 2),
                    "overdue_unpaid_pct": round(100.0 * float(cust_11[U_IDX["cust_overdue_unpaid_ratio"]]), 1),
                    "mgr_changed_recently": bool(cust_11[U_IDX["mgr_changed_recently"]] > 0.5),
                },
            }

            # 5. Build Top-10 predictions list with signal drivers & hit highlighting
            predictions = []
            rel_flags = []
            new_hits_10 = 0
            for rank_0, bn_i in enumerate(top10.tolist()):
                meta = self.bn_meta[bn_i]
                f_row = cand_38[bn_i]
                logit_v = float(logits[bn_i])
                prob_v = float(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit_v)))))
                is_hit = bool(c.target[bn_i])
                is_new_candidate = bool(c.unseen[bn_i])
                is_new_hit = bool(c.new[bn_i])
                rel_flags.append(1.0 if is_hit else 0.0)
                if is_new_hit:
                    new_hits_10 += 1

                # Concrete resolved pack SKU name
                r_pidx = int(resolved_sku_idx[rank_0])
                resolved_sku_label = "—"
                if r_pidx >= 0:
                    r_pid = self.product_ids[r_pidx]
                    if r_pid in self.cat_indexed.index:
                        r_row = self.cat_indexed.loc[r_pid]
                        pname = str(r_row.get("product_name", r_pid)) if pd.notna(r_row.get("product_name", "")) else r_pid
                        cont = str(r_row.get("container_type", "")) if pd.notna(r_row.get("container_type", "")) else ""
                        resolved_sku_label = f"{r_pid} ({cont})" if cont else f"{r_pid}: {pname[:36]}"
                    else:
                        resolved_sku_label = r_pid

                # Build interpretable drivers from the exact 38 causal candidate features
                drivers: List[str] = []
                if f_row[C_IDX["has_bought_base_sku"]] > 0.5:
                    approx_orders = max(1, int(round(math.expm1(float(f_row[C_IDX["user_base_sku_order_count_norm"]]) * math.log1p(50.0)))))
                    approx_days = int(round(math.expm1(float(f_row[C_IDX["days_since_last_base_sku_buy_norm"]]) * math.log1p(365.0))))
                    drivers.append(f"Repeat ({approx_orders}× · {approx_days}d ago)")
                    urg = float(f_row[C_IDX["base_sku_urgency"]]) * 5.0
                    if urg >= 0.6:
                        drivers.append(f"Due ratio {urg:.1f}×")
                else:
                    drivers.append("New to customer")
                if f_row[C_IDX["base_name_recent3_lift"]] > 0.15:
                    drivers.append(f"Seq lift +{f_row[C_IDX['base_name_recent3_lift']]:.2f}")
                if f_row[C_IDX["mgr_base_name_share_90d"]] > 0.02:
                    drivers.append(f"Mgr 90d {100*f_row[C_IDX['mgr_base_name_share_90d']]:.1f}%")
                if f_row[C_IDX["base_name_industry_affinity"]] > 0.03:
                    drivers.append(f"Industry {100*f_row[C_IDX['base_name_industry_affinity']]:.1f}%")
                if f_row[C_IDX["app_matches_company_equipment"]] > 0.5:
                    drivers.append("Equipment match")
                if f_row[C_IDX["user_viscosity_order_share"]] > 0.0 and is_new_candidate:
                    drivers.append(f"Viscosity {100*f_row[C_IDX['user_viscosity_order_share']]:.0f}%")

                predictions.append(
                    {
                        "rank": rank_0 + 1,
                        "bn_idx": bn_i,
                        "base_name": meta["base_name"],
                        "brand": meta["brand"],
                        "category": meta["category"],
                        "resolved_sku": resolved_sku_label,
                        "logit": round(logit_v, 3),
                        "probability": round(prob_v, 4),
                        "is_repeat_candidate": not is_new_candidate,
                        "is_hit": is_hit,
                        "is_new_hit": is_new_hit,
                        "drivers": drivers[:4],
                    }
                )

            # 6. Ground-truth basket items & exact case metrics (Full Catalogue denominator)
            gt_items = []
            for bn_i in np.flatnonzero(c.target).tolist():
                meta = self.bn_meta[bn_i]
                rk = rank_of_bn.get(bn_i) if c.allowed[bn_i] else None
                gt_items.append(
                    {
                        "base_name": meta["base_name"],
                        "brand": meta["brand"],
                        "category": meta["category"],
                        "is_new": bool(c.new[bn_i]),
                        "is_eligible": bool(c.allowed[bn_i]),
                        "is_modeled": True,
                        "predicted_rank": rk,
                        "hit_top10": (rk is not None and rk <= 10),
                    }
                )
            for u_bn, is_new in c.unmodeled_novelty:
                gt_items.append(
                    {
                        "base_name": u_bn,
                        "brand": "",
                        "category": "Unmodeled (>2026-02-18)",
                        "is_new": is_new,
                        "is_eligible": False,
                        "is_modeled": False,
                        "predicted_rank": None,
                        "hit_top10": False,
                    }
                )
            gt_items.sort(key=lambda x: (x["predicted_rank"] is None, x["predicted_rank"] or 9999))

            n_pos_all = int(c.target.sum()) + int(c.extra_bn_targets)
            n_new_all = int(c.new.sum()) + int(c.extra_new_bn_targets)
            hits_10 = int(sum(rel_flags))
            disc = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))
            dcg = float(np.sum(np.array(rel_flags, dtype=np.float64) * disc[: len(rel_flags)]))
            idcg = float(np.sum(disc[: min(n_pos_all, 10)])) if n_pos_all > 0 else 1.0
            case_ndcg = dcg / idcg if idcg > 0 else 0.0
            case_r10 = (hits_10 / n_pos_all) if n_pos_all > 0 else 0.0

            return {
                "case_idx": int(case_idx),
                "prediction_date": str(date.date()),
                "eligible_formulations": int(c.allowed.sum()),
                "total_formulations": int(self.n_bn),
                "timings_ms": {
                    "features_and_sequence": round(t_feat_ms, 2),
                    "fullpool_ups_canr": round(t_inf_ms, 2),
                    "pack_resolution": round(t_res_ms, 2),
                },
                "case_metrics": {
                    "hits_at_10": hits_10,
                    "total_targets": n_pos_all,
                    "new_hits_at_10": int(new_hits_10),
                    "total_new_targets": n_new_all,
                    "recall_at_10": round(case_r10, 4),
                    "ndcg_at_10": round(case_ndcg, 4),
                    "unmodeled_targets": int(c.extra_bn_targets),
                },
                "customer": customer_panel,
                "prior_history": prior_history_rows,
                "predictions_top10": predictions,
                "ground_truth_basket": gt_items,
            }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>B2B Product Demand &amp; Replenishment Engine</title>
<style>
  :root {
    color-scheme: light;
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
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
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
  .tabs { display: flex; gap: 20px; border-top: 1px solid var(--border-light); }
  .tab-btn {
    background: none; border: none; border-bottom: 2px solid transparent; padding: 10px 2px 9px;
    font-family: var(--sans); font-size: 13px; font-weight: 600; color: var(--muted); cursor: pointer;
    margin-bottom: -1px;
  }
  .tab-btn:hover { color: var(--text); }
  .tab-btn.active { color: var(--text); border-bottom-color: var(--accent); }

  /* Toolbar */
  .toolbar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
    padding: 10px 14px;
  }
  .field-group { display: flex; align-items: center; gap: 6px; }
  .field-lbl { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); white-space: nowrap; }
  select, input[type="text"], input[type="date"], input[type="number"], button.btn {
    font-family: var(--sans); font-size: 12.5px; height: 32px;
    border-radius: var(--radius-sm); border: 1px solid var(--border);
    background: var(--surface); color: var(--text); padding: 0 10px;
  }
  select:focus, input:focus { outline: none; border-color: var(--accent); }
  input[type="date"], input[type="number"] { font-family: var(--mono); font-size: 12px; }
  input[type="number"] { width: 88px; }
  button.btn { cursor: pointer; font-weight: 600; background: var(--surface); white-space: nowrap; }
  button.btn:hover:not(:disabled) { border-color: var(--accent); background: var(--surface-sub); }
  button.btn:disabled { opacity: 0.5; cursor: wait; }
  button.btn.primary { background: var(--accent); color: #ffffff; border-color: var(--accent); }
  button.btn.primary:hover:not(:disabled) { background: var(--accent-hover); border-color: var(--accent-hover); }
  button.btn.danger { color: var(--warn-ink); border-color: #e9cfc0; background: var(--warn-bg); }
  button.btn.danger:hover:not(:disabled) { background: #f5e2d7; border-color: var(--warn-ink); }
  .topbar-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }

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
    max-height: 360px; overflow-y: auto; box-shadow: 0 6px 18px rgba(17, 24, 39, 0.08);
  }
  .combo-list.open { display: block; }
  .combo-hdr {
    position: sticky; top: 0; z-index: 2; padding: 6px 10px;
    background: var(--surface-sub); border-bottom: 1px solid var(--border);
    font-size: 11px; color: var(--muted); font-family: var(--mono);
  }
  .combo-item {
    padding: 7px 10px; border-bottom: 1px solid var(--border-light); cursor: pointer;
    display: flex; justify-content: space-between; align-items: baseline; gap: 10px;
  }
  .combo-item:last-child { border-bottom: none; }
  .combo-item:hover { background: var(--surface-sub); }
  .combo-nm { font-weight: 600; color: var(--text); font-size: 12.5px; }
  .combo-meta { font-size: 11px; color: var(--muted); margin-top: 1px; }
  .combo-cnt { font-family: var(--mono); font-size: 11px; color: var(--text-2); white-space: nowrap; }

  .notice {
    display: none; background: var(--surface); border: 1px solid var(--border); border-left: 3px solid var(--accent);
    border-radius: var(--radius-sm); padding: 9px 12px; font-size: 12px; color: var(--text-2);
  }

  /* KPI Strip */
  .kpi-strip { display: grid; gap: 10px; }
  .kpi-strip.cols-6 { grid-template-columns: 1.55fr repeat(5, 1fr); }
  .kpi-strip.cols-5 { grid-template-columns: repeat(5, 1fr); }
  .kpi-strip.cols-4 { grid-template-columns: repeat(4, 1fr); }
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
  .card-title { font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--text); }
  .card-body { padding: 12px 14px; display: flex; flex-direction: column; gap: 12px; }

  .tag {
    display: inline-block; font-size: 10.5px; font-weight: 600; letter-spacing: 0.02em;
    padding: 2px 6px; border-radius: 3px; border: 1px solid var(--border);
    background: var(--neutral-bg); color: var(--text-2); white-space: nowrap;
  }
  .tag.ok { background: var(--ok-bg); border-color: #c6dfc9; color: var(--ok-ink); }
  .tag.warn { background: var(--warn-bg); border-color: #e9cfc0; color: var(--warn-ink); }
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
  tbody tr.row-clickable { cursor: pointer; }
  tbody tr.row-clickable:hover { background: #f3f5f8; }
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

  .gt-list { display: flex; flex-direction: column; }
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

  .pane { display: none; flex-direction: column; gap: 14px; }
  .pane.active { display: flex; }

  .footer {
    display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; font-size: 11.5px;
    color: var(--muted); padding: 10px 14px; background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius);
  }
  @media (max-width: 1100px) {
    .grid-main, .kpi-strip.cols-6, .kpi-strip.cols-5, .kpi-strip.cols-4 { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div class="topbar-row">
      <div>
        <div class="brand-title">
          <span id="page-title">B2B Product Demand &amp; Replenishment Engine</span>
          <span class="sys-tag" id="sys-badge">LOADING</span>
        </div>
        <div class="brand-sub" id="model-subtitle">Initializing model configuration...</div>
      </div>
      <div class="topbar-actions">
        <select id="prod-selection-select" style="display:none;" title="Switch production checkpoint"></select>
        <button class="btn danger" id="btn-shutdown-server" type="button" style="display:none;">Shut Down Server</button>
      </div>
    </div>
    <div class="tabs">
      <button class="tab-btn active" id="tab-live" type="button">Live Inference</button>
      <button class="tab-btn" id="tab-radar" type="button" style="display:none;">Buy Now Radar (All Users)</button>
      <button class="tab-btn" id="tab-hist" type="button">Historical Validation (Train → Val Split)</button>
    </div>
  </div>

  <!-- ================================================================== -->
  <!-- PANE 1: LIVE INFERENCE                                             -->
  <!-- ================================================================== -->
  <div class="pane active" id="pane-live">
    <div class="toolbar">
      <div class="combo-wrap">
        <input type="text" id="live-company-input" autocomplete="off" placeholder="Search company by name, ID, city, or industry..." />
        <div class="combo-list" id="live-company-list"></div>
      </div>
      <div class="field-group">
        <span class="field-lbl">As-of Date</span>
        <input type="date" id="live-as-of" />
      </div>
      <select id="live-mode">
        <option value="blended">All Products (Repeat + New)</option>
        <option value="repeat_only">Repeat Products Only</option>
        <option value="pure_unseen">New Products Only (Cross-Sell)</option>
        <option value="main_only">Main Head Only</option>
      </select>
      <select id="live-sort">
        <option value="1d">Sort: 1d (Today)</option>
        <option value="1_7d">Sort: 1-7d</option>
        <option value="8_16d">Sort: 8-16d</option>
        <option value="17_30d">Sort: 17-30d</option>
        <option value="31_60d">Sort: 31-60d</option>
      </select>
      <div class="seg-toggle" id="live-prob-toggle">
        <button type="button" class="active" data-view="disjoint">Per-window</button>
        <button type="button" data-view="cumulative">Cumulative</button>
      </div>
      <button class="btn primary" id="btn-live-compute" type="button">Compute</button>
    </div>

    <div class="notice" id="live-single-horizon-note">
      Single-horizon checkpoint loaded (1d head only). Future spans (1-7d through 31-60d) display as «—» until a multi-horizon checkpoint is loaded.
    </div>

    <div class="kpi-strip cols-6">
      <div class="kpi" id="live-kpi-wait">
        <div class="lbl">Customer Replenishment Status</div>
        <div class="num" id="live-wait-main" style="font-size:17px;">—</div>
        <div class="sub" id="live-wait-sub">—</div>
      </div>
      <div class="kpi">
        <div class="lbl" id="lh-lbl-0">Any-Buy 1d</div>
        <div class="num" id="lh-val-0">—</div>
        <div class="sub">Smooth continuous curve</div>
      </div>
      <div class="kpi">
        <div class="lbl" id="lh-lbl-1">Window 1-7d</div>
        <div class="num" id="lh-val-1">—</div>
        <div class="sub">Customer readiness</div>
      </div>
      <div class="kpi">
        <div class="lbl" id="lh-lbl-2">Window 8-16d</div>
        <div class="num" id="lh-val-2">—</div>
        <div class="sub">Customer readiness</div>
      </div>
      <div class="kpi">
        <div class="lbl" id="lh-lbl-3">Window 17-30d</div>
        <div class="num" id="lh-val-3">—</div>
        <div class="sub">Customer readiness</div>
      </div>
      <div class="kpi">
        <div class="lbl" id="lh-lbl-4">Window 31-60d</div>
        <div class="num" id="lh-val-4">—</div>
        <div class="sub" id="live-ms-sub">—</div>
      </div>
    </div>

    <div class="grid-main">
      <div class="card">
        <div class="card-hdr">
          <div class="card-title">Product Purchase Probability Matrix (Top-20)</div>
          <span class="tag mono" id="live-meta-tag">—</span>
        </div>
        <div class="tbl-wrap">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>Product &amp; Drivers</th>
                <th>Pack SKU</th>
                <th>Wait / Cycle</th>
                <th class="num-col" id="th-h-0">1d</th>
                <th class="num-col" id="th-h-1">1-7d</th>
                <th class="num-col" id="th-h-2">8-16d</th>
                <th class="num-col" id="th-h-3">17-30d</th>
                <th class="num-col" id="th-h-4">31-60d</th>
              </tr>
            </thead>
            <tbody id="live-pred-tbody"></tbody>
          </table>
        </div>
      </div>

      <div class="col-stack">
        <div class="card">
          <div class="card-hdr">
            <div class="card-title">Company Profile</div>
            <span class="tag mono" id="live-cid-tag">—</span>
          </div>
          <div class="card-body">
            <div>
              <div style="font-size:14.5px;font-weight:700;" id="live-cust-name">—</div>
              <div style="font-size:12px;color:var(--muted);margin-top:2px;" id="live-cust-loc">—</div>
            </div>
            <div class="desc-box" id="live-cust-desc">—</div>
            <div class="drivers" id="live-cust-equip"></div>
            <div class="stat-grid">
              <div class="stat-box"><div class="k">Prior Orders</div><div class="v" id="live-s-orders">—</div></div>
              <div class="stat-box"><div class="k">Distinct Formulations</div><div class="v" id="live-s-bns">—</div></div>
              <div class="stat-box"><div class="k">Median Cycle</div><div class="v" id="live-s-gap">—</div></div>
              <div class="stat-box"><div class="k">Days Since Last</div><div class="v" id="live-s-last">—</div></div>
              <div class="stat-box"><div class="k">Prepaid / Cash</div><div class="v" id="live-s-prep">—</div></div>
              <div class="stat-box"><div class="k">Deferral / Overdue</div><div class="v" id="live-s-fin">—</div></div>
            </div>
          </div>
        </div>

        <div class="card">
          <div class="card-hdr">
            <div class="card-title">Purchase History (&lt; As-of Date)</div>
            <span class="tag mono" id="live-hist-count">—</span>
          </div>
          <div class="hist-scroll">
            <table>
              <thead><tr><th>Date</th><th>Formulation</th><th class="num-col">Qty</th></tr></thead>
              <tbody id="live-hist-tbody"></tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  </div>

  <!-- ================================================================== -->
  <!-- PANE 1B: BUY NOW RADAR (SEPARATED P_PURCHASE GATE ACROSS ALL USERS)-->
  <!-- ================================================================== -->
  <div class="pane" id="pane-radar">
    <div class="toolbar">
      <div class="field-group">
        <span class="field-lbl">As-of Date</span>
        <input type="date" id="radar-as-of" />
      </div>
      <select id="radar-active-days">
        <option value="30">Active 30d</option>
        <option value="90" selected>Active 90d</option>
        <option value="180">Active 180d</option>
        <option value="365">Active 365d</option>
        <option value="0">All Buyers (Full ERP)</option>
      </select>
      <select id="radar-sort">
        <option value="1d">Sort: 1d (Today)</option>
        <option value="platt_1d">Sort: Platt Cal 1d</option>
        <option value="1_7d">Sort: 1-7d</option>
        <option value="8_16d">Sort: 8-16d</option>
        <option value="17_30d">Sort: 17-30d</option>
        <option value="31_60d">Sort: 31-60d</option>
      </select>
      <select id="radar-limit">
        <option value="50">Top 50</option>
        <option value="100" selected>Top 100</option>
        <option value="250">Top 250</option>
      </select>
      <input type="text" id="radar-query" placeholder="Filter company, ID, city, or industry..." style="flex:1 1 200px;min-width:180px;" />
      <div class="seg-toggle" id="radar-prob-toggle">
        <button type="button" class="active" data-view="disjoint">Per-window</button>
        <button type="button" data-view="cumulative">Cumulative</button>
      </div>
      <button class="btn primary" id="btn-radar-scan" type="button">Scan Buyers</button>
    </div>

    <div class="notice" style="display:block;">
      <strong>Separated Order Gate (<code>esmm_order_gate_head</code>):</strong> runs only each buyer&apos;s seen formulations (median 4 vs 1,231 catalogue) with &lt;1e-5 exact parity to the full model, skipping all unseen cross-sell heads. Click any buyer row to open their full 1,231-product Live Inference.
    </div>

    <div class="kpi-strip cols-5">
      <div class="kpi">
        <div class="lbl">Scored Buyers</div>
        <div class="num" id="rk-total">—</div>
        <div class="sub" id="rk-total-sub">—</div>
      </div>
      <div class="kpi status-due">
        <div class="lbl">High Intent 1d (&gt;=20%)</div>
        <div class="num" id="rk-hi1d">—</div>
        <div class="sub" id="rk-hi1d-sub">Likely ordering today</div>
      </div>
      <div class="kpi">
        <div class="lbl">High Intent 1-7d (&gt;=50%)</div>
        <div class="num" id="rk-hi7d">—</div>
        <div class="sub" id="rk-hi7d-sub">Likely ordering this week</div>
      </div>
      <div class="kpi">
        <div class="lbl">Due / Overdue Cycle</div>
        <div class="num" id="rk-due">—</div>
        <div class="sub">Replenishment timing</div>
      </div>
      <div class="kpi">
        <div class="lbl">Separated Gate Speed</div>
        <div class="num" id="rk-ms">—</div>
        <div class="sub" id="rk-ms-sub">—</div>
      </div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <div class="card-title">All-Users Purchase Likelihood Ranking (p_purchase)</div>
        <span class="tag mono" id="radar-meta-tag">—</span>
      </div>
      <div class="tbl-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Company &amp; Location</th>
              <th>History</th>
              <th>Wait / Cycle</th>
              <th class="num-col" id="rth-platt">Platt 1d</th>
              <th class="num-col" id="rth-h-0">1d</th>
              <th class="num-col" id="rth-h-1">1-7d</th>
              <th class="num-col" id="rth-h-2">8-16d</th>
              <th class="num-col" id="rth-h-3">17-30d</th>
              <th class="num-col" id="rth-h-4">31-60d</th>
              <th>Inspect</th>
            </tr>
          </thead>
          <tbody id="radar-tbody">
            <tr><td colspan="11" style="color:var(--muted);padding:16px;">Click &ldquo;Scan Buyers&rdquo; to rank buyers by purchase probability.</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>

  <!-- ================================================================== -->
  <!-- PANE 2: HISTORICAL VALIDATION (TRAIN-SPLIT MODEL -> VAL SPLIT)     -->
  <!-- ================================================================== -->
  <div class="pane" id="pane-hist">
    <div class="notice" id="val-model-banner" style="display:none;"></div>

    <div class="kpi-strip cols-5" id="val-summary-strip" style="display:none;">
      <div class="kpi status-due">
        <div class="lbl">Val Split Recall@10</div>
        <div class="num" id="vs-r10">—</div>
        <div class="sub" id="vs-ndcg">—</div>
      </div>
      <div class="kpi">
        <div class="lbl">Val New &amp; Pure Unseen@10</div>
        <div class="num" id="vs-new">—</div>
        <div class="sub" id="vs-pure">—</div>
      </div>
      <div class="kpi">
        <div class="lbl">Val Order Gate ROC-AUC</div>
        <div class="num" id="vs-gate-auc">—</div>
        <div class="sub" id="vs-gate-sub">—</div>
      </div>
      <div class="kpi">
        <div class="lbl">Val Multi-Horizon Recall@10</div>
        <div class="num" id="vs-mh-r10">—</div>
        <div class="sub" id="vs-mh-r10-sub">1-7d / 8-16d / 17-30d / 31-60d</div>
      </div>
      <div class="kpi">
        <div class="lbl">Val Multi-Horizon Any-Buy AUC</div>
        <div class="num" id="vs-mh-auc">—</div>
        <div class="sub" id="vs-mh-auc-sub">Strictly out-of-time Val split</div>
      </div>
    </div>

    <div class="toolbar" id="hist-subview-bar" style="display:none;justify-content:space-between;">
      <div class="seg-toggle" id="hist-subview-toggle">
        <button type="button" class="active" data-subview="baskets">Basket Ranking Validation (16,623 Val Baskets)</button>
        <button type="button" data-subview="backtest">p_purchase Buy-Now Backtest (Val Dates)</button>
      </div>
      <span class="tag mono" id="val-split-badge">Train &lt; 2026-02-01 → Val 2026-02-02..2026-06-30 · Held-out Test Untouched</span>
    </div>

    <div id="hist-sub-baskets" style="display:flex;flex-direction:column;gap:14px;">
      <div class="toolbar">
        <select id="cohort-filter">
          <option value="any">Any Basket</option>
          <option value="returning">Returning Customers</option>
          <option value="first_observed">First-Observed / Cold-Start</option>
          <option value="has_new">Returning w/ True New Product</option>
          <option value="multi_item">Multi-Product Baskets (&gt;=2)</option>
        </select>
        <select id="ranking-mode" style="display:none;"></select>
        <div class="field-group">
          <span class="field-lbl">Case #</span>
          <input type="number" id="case-idx-input" min="0" placeholder="Index" />
          <button class="btn" id="btn-go" type="button">Load</button>
        </div>
        <button class="btn primary" id="btn-random" type="button">Random Case</button>
        <span class="tag mono" id="hist-timing-tag">—</span>
      </div>

      <div class="kpi-strip cols-4">
        <div class="kpi">
          <div class="lbl" id="lbl-r10">Case Recall@10</div>
          <div class="num" id="m-r10">—</div>
          <div class="sub" id="m-hits">—</div>
        </div>
        <div class="kpi">
          <div class="lbl" id="lbl-ndcg">Case NDCG@10</div>
          <div class="num" id="m-ndcg">—</div>
          <div class="sub" id="m-new-sub">—</div>
        </div>
        <div class="kpi">
          <div class="lbl">Customer Cohort</div>
          <div class="num" id="m-cohort" style="font-size:15px;">—</div>
          <div class="sub" id="m-prior-summary">—</div>
        </div>
        <div class="kpi">
          <div class="lbl">Session Running Recall@10</div>
          <div class="num" id="m-sess-r10">—</div>
          <div class="sub" id="m-sess-cnt">0 sampled</div>
        </div>
      </div>

      <div class="grid-main">
        <div class="col-stack">
          <div class="card">
            <div class="card-hdr">
              <div class="card-title">Top-10 Predictions on Order Date</div>
              <div style="display:flex;gap:6px;">
                <span class="tag ok">HIT · REPEAT</span>
                <span class="tag warn">HIT · NEW</span>
              </div>
            </div>
            <div class="tbl-wrap">
              <table>
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Formulation &amp; Drivers</th>
                    <th>Pack SKU</th>
                    <th>Wait / Cycle</th>
                    <th class="num-col">Prob 1d</th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody id="pred-tbody"></tbody>
              </table>
            </div>
          </div>

          <div class="card">
            <div class="card-hdr">
              <div class="card-title">Actual Ground-Truth Basket (<span class="mono" id="gt-date">—</span>)</div>
              <span class="tag mono" id="gt-count">—</span>
            </div>
            <div class="gt-list" id="gt-list"></div>
          </div>
        </div>

        <div class="col-stack">
          <div class="card">
            <div class="card-hdr">
              <div class="card-title">Customer Profile (&lt; Order Date)</div>
              <span class="tag mono" id="cust-id-pill">—</span>
            </div>
            <div class="card-body">
              <div>
                <div style="font-size:14.5px;font-weight:700;" id="cust-name">—</div>
                <div style="font-size:12px;color:var(--muted);margin-top:2px;" id="cust-loc">—</div>
              </div>
              <div class="desc-box" id="cust-desc">—</div>
              <div class="drivers" id="cust-equip"></div>
              <div class="stat-grid">
                <div class="stat-box"><div class="k">Prior Order Days</div><div class="v" id="s-orders">—</div></div>
                <div class="stat-box"><div class="k">Distinct Formulations</div><div class="v" id="s-bns">—</div></div>
                <div class="stat-box"><div class="k">Median Cadence</div><div class="v" id="s-gap">—</div></div>
                <div class="stat-box"><div class="k">Days Since Last</div><div class="v" id="s-last">—</div></div>
                <div class="stat-box"><div class="k">Prepaid / Cash</div><div class="v" id="s-prep">—</div></div>
                <div class="stat-box"><div class="k">Deferral / Overdue</div><div class="v" id="s-fin">—</div></div>
              </div>
            </div>
          </div>

          <div class="card">
            <div class="card-hdr">
              <div class="card-title">Strictly-Prior History (&lt; Order Date)</div>
              <span class="tag mono" id="hist-count">—</span>
            </div>
            <div class="hist-scroll">
              <table>
                <thead><tr><th>Date</th><th>Formulation</th><th class="num-col">Qty</th></tr></thead>
                <tbody id="hist-tbody"></tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>

    <div id="hist-sub-backtest" style="display:none;flex-direction:column;gap:14px;">
      <div class="toolbar">
        <div class="field-group">
          <span class="field-lbl">Val Date</span>
          <input type="date" id="vbt-as-of" min="2026-02-02" max="2026-06-30" value="2026-05-14" />
        </div>
        <select id="vbt-active-days">
          <option value="30">Active 30d</option>
          <option value="90" selected>Active 90d</option>
          <option value="180">Active 180d</option>
          <option value="0">All Prior Buyers</option>
        </select>
        <select id="vbt-sort">
          <option value="1d">Sort: 1d (Order Day)</option>
          <option value="platt_1d">Sort: Platt Cal 1d</option>
          <option value="1_7d">Sort: 1-7d</option>
          <option value="8_16d">Sort: 8-16d</option>
          <option value="17_30d">Sort: 17-30d</option>
          <option value="31_60d">Sort: 31-60d</option>
        </select>
        <select id="vbt-limit">
          <option value="50">Top 50</option>
          <option value="100" selected>Top 100</option>
          <option value="250">Top 250</option>
        </select>
        <input type="text" id="vbt-query" placeholder="Filter company, ID, city, or industry..." style="flex:1 1 200px;min-width:180px;" />
        <button class="btn primary" id="btn-vbt-run" type="button">Backtest Val Date</button>
      </div>

      <div class="kpi-strip cols-5">
        <div class="kpi status-due">
          <div class="lbl">Val-Date ROC-AUC (1d)</div>
          <div class="num" id="vbt-auc1d">—</div>
          <div class="sub" id="vbt-auc7d">—</div>
        </div>
        <div class="kpi">
          <div class="lbl">Actual 1d Hits (Top-20)</div>
          <div class="num" id="vbt-h20-1d">—</div>
          <div class="sub" id="vbt-h-1d-sub">—</div>
        </div>
        <div class="kpi">
          <div class="lbl">Actual 1-7d Hits (Top-20)</div>
          <div class="num" id="vbt-h20-7d">—</div>
          <div class="sub" id="vbt-h-7d-sub">—</div>
        </div>
        <div class="kpi">
          <div class="lbl">Actual Val-Day Buyers</div>
          <div class="num" id="vbt-pos">—</div>
          <div class="sub" id="vbt-pos-sub">—</div>
        </div>
        <div class="kpi">
          <div class="lbl">Backtest Speed</div>
          <div class="num" id="vbt-ms">—</div>
          <div class="sub" id="vbt-ms-sub">—</div>
        </div>
      </div>

      <div class="card">
        <div class="card-hdr">
          <div class="card-title">Train-Split p_purchase Predictions vs Actual Val-Split Purchases</div>
          <span class="tag mono" id="vbt-meta-tag">—</span>
        </div>
        <div class="tbl-wrap">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>Company &amp; Location</th>
                <th>History</th>
                <th>Wait / Cycle</th>
                <th class="num-col">Platt 1d</th>
                <th class="num-col">Pred 1d</th>
                <th class="num-col">Pred 1-7d</th>
                <th>Actual 1d</th>
                <th>Actual 1-7d</th>
                <th>Basket</th>
              </tr>
            </thead>
            <tbody id="vbt-tbody">
              <tr><td colspan="10" style="color:var(--muted);padding:16px;">Click &ldquo;Backtest Val Date&rdquo; to evaluate train-split p_purchase against actual validation orders.</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>

  <div class="footer">
    <div id="benchmark-footer">Loading validation summary...</div>
    <div>Strict temporal causality: all features, history tokens, and replenishment stats are computed strictly &lt; query date.</div>
  </div>
</div>

<script>
const session = { count: 0, sumR10: 0, sumNdcg: 0, hits: 0, targets: 0, newHits: 0, newTargets: 0 };
let activeMeta = null;
let currentCaseIdx = null;
let liveProbView = 'disjoint';
let liveLastPayload = null;
let radarProbView = 'disjoint';
let radarLastPayload = null;
let radarInitialized = false;
let radarQueryTimer = null;
let selectedCustomerId = null;
let selectedCustomerLabel = '';
let companyTimer = null;
let histInitialized = false;
let histSubview = 'baskets';
let vbtInitialized = false;
let vbtQueryTimer = null;

const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const fmtPct = v => (v === null || v === undefined) ? '—' : `${(100 * v).toFixed(1)}%`;

function waitTagHtml(w) {
  if (!w) return '<span class="tag">—</span>';
  const cls = w.status === 'due' ? 'ok' : (w.status === 'overdue' ? 'warn' : '');
  const sub = w.expected_next_date
    ? `<div class="wait-sub">Cycle ${w.expected_cycle_days}d · ${esc(w.expected_next_date)}</div>`
    : (w.last_date ? `<div class="wait-sub">Last: ${esc(w.last_date)}</div>` : '');
  return `<span class="tag ${cls}">${esc(w.label)}</span>${sub}`;
}

function switchHistSubview(view) {
  histSubview = view;
  document.querySelectorAll('#hist-subview-toggle button').forEach(b =>
    b.classList.toggle('active', b.getAttribute('data-subview') === view)
  );
  document.getElementById('hist-sub-baskets').style.display = view === 'baskets' ? 'flex' : 'none';
  document.getElementById('hist-sub-backtest').style.display = view === 'backtest' ? 'flex' : 'none';
  if (view === 'backtest' && !vbtInitialized) {
    vbtInitialized = true;
    runValBacktest();
  }
}

function switchTab(tab) {
  document.getElementById('tab-live').classList.toggle('active', tab === 'live');
  document.getElementById('tab-radar').classList.toggle('active', tab === 'radar');
  document.getElementById('tab-hist').classList.toggle('active', tab === 'hist');
  document.getElementById('pane-live').classList.toggle('active', tab === 'live');
  document.getElementById('pane-radar').classList.toggle('active', tab === 'radar');
  document.getElementById('pane-hist').classList.toggle('active', tab === 'hist');
  if (tab === 'radar' && !radarInitialized) {
    radarInitialized = true;
    runRadarScan();
  }
  if (tab === 'hist' && !histInitialized) {
    histInitialized = true;
    loadRandomCase();
  }
}

function activeMode() {
  const sel = document.getElementById('ranking-mode');
  return (sel && sel.style.display !== 'none' && sel.value) ? sel.value : 'blended';
}

async function loadMeta() {
  const res = await fetch('/api/meta');
  const m = await res.json();
  activeMeta = m;

  if (m.title) {
    document.title = m.title;
    document.getElementById('page-title').textContent = m.title;
  }
  const mhTag = m.has_multi_horizon ? '5-HORIZON (1D..60D)' : '1D HEAD';
  document.getElementById('sys-badge').textContent = `${String(m.device || 'CPU').toUpperCase()} · ${mhTag}`;

  const paramStr = m.per_request_params
    ? `${(m.per_request_params / 1e3).toFixed(0)}K per-req / ${(m.trainable_params / 1e6).toFixed(2)}M total`
    : `${(m.trainable_params / 1e3).toFixed(0)}K params`;
  const splitNote = m.split_window_note || `${m.test_date_range[0]} to ${m.test_date_range[1]}`;
  document.getElementById('model-subtitle').textContent =
    `${m.active_variant} (ep ${m.active_epoch}, ${paramStr}) · ${m.num_base_names.toLocaleString()} formulations · ${splitNote}`;

  const selBox = document.getElementById('prod-selection-select');
  if (m.available_selections && m.available_selections.length > 1) {
    selBox.innerHTML = m.available_selections
      .map(s => `<option value="${esc(s.value)}">Prod Ckpt: ${esc(s.value.toUpperCase())} (ep ${s.epoch})</option>`)
      .join('');
    if (m.active_selection) selBox.value = m.active_selection;
    selBox.style.display = '';
  } else {
    selBox.style.display = 'none';
  }
  document.getElementById('btn-shutdown-server').style.display = m.supports_web_shutdown ? '' : 'none';

  const modeSel = document.getElementById('ranking-mode');
  if (m.supports_ranking_modes && m.ranking_modes && m.ranking_modes.length) {
    modeSel.innerHTML = m.ranking_modes.map(o => `<option value="${esc(o.value)}">${esc(o.label)}</option>`).join('');
    modeSel.style.display = '';
  } else {
    modeSel.style.display = 'none';
  }

  const sel = document.getElementById('cohort-filter');
  const splitPrefix = (m.model_family === 'v2_full' || Boolean(m.validation_model_info)) ? 'Validation' : 'Test';
  sel.options[0].text = `Any ${splitPrefix} Basket (${m.filter_counts.any.toLocaleString()})`;
  sel.options[1].text = `Returning Customers (${m.filter_counts.returning.toLocaleString()})`;
  sel.options[2].text = `First-Observed / Cold-Start (${m.filter_counts.first_observed.toLocaleString()})`;
  sel.options[3].text = `Returning w/ True New Product (${m.filter_counts.has_new.toLocaleString()})`;
  sel.options[4].text = `Multi-Product Baskets >=2 (${m.filter_counts.multi_item.toLocaleString()})`;
  document.getElementById('case-idx-input').max = String(Math.max(0, m.test_baskets_total - 1));

  if (m.test_baskets_total === 0) {
    document.getElementById('tab-hist').style.display = 'none';
    switchTab('live');
  } else {
    const vinfo = m.validation_model_info;
    const bannerEl = document.getElementById('val-model-banner');
    if (vinfo) {
      bannerEl.innerHTML =
        `<strong>Train-Split Validation Model:</strong> <code>${esc(vinfo.variant)}</code> (ep ${vinfo.epoch}, ${vinfo.checkpoint_kind}) trained strictly on <strong>Train (&lt; ${esc(vinfo.train_cutoff)})</strong>, evaluated strictly out-of-time on <strong>Val Split (${esc(vinfo.val_date_range[0])} .. ${esc(vinfo.val_date_range[1])} · ${vinfo.n_cases.toLocaleString()} baskets · ${vinfo.num_base_names.toLocaleString()} formulations)</strong>. Held-out Test (&gt;= ${esc(vinfo.heldout_test_start)}) is untouched.`;
      bannerEl.style.display = 'block';
    } else if (m.model_family === 'v2_full') {
      bannerEl.innerHTML =
        `<strong>Train-Split Validation Model:</strong> <code>${esc(m.active_variant)}</code> (ep ${m.active_epoch}) trained strictly on <strong>Train (&lt; 2026-02-01)</strong>, evaluated out-of-time on <strong>Val Split (${esc(m.test_date_range[0])} .. ${esc(m.test_date_range[1])} · ${m.test_baskets_total.toLocaleString()} baskets)</strong>.`;
      bannerEl.style.display = 'block';
    }
    const supportsVbt = Boolean((vinfo && vinfo.supports_val_buy_now_backtest) || (m.model_family === 'v2_full' && m.esmm_order_gate));
    if (supportsVbt) {
      document.getElementById('hist-subview-bar').style.display = 'flex';
      const bBtn = document.querySelector('#hist-subview-toggle button[data-subview="baskets"]');
      if (bBtn) bBtn.textContent = `Basket Ranking Validation (${m.test_baskets_total.toLocaleString()} Val Baskets)`;
    }
  }

  const vm = m.val_metrics || {};
  if (vm['bn_recall@10'] !== undefined) {
    const pureTxt = vm['pure_unseen_hits@10'] !== undefined
      ? ` · Pure Unseen@10 ${vm['pure_unseen_hits@10'].toLocaleString()}/${vm['true_new_bn_targets'].toLocaleString()} (${(100 * vm['pure_unseen_recall@10']).toFixed(1)}%)`
      : '';
    const gateTxt = vm['cal_gate_roc_auc'] ? ` · Cal GateROC ${vm['cal_gate_roc_auc'].toFixed(4)}` : '';
    const nValStr = m.test_baskets_total > 0
      ? m.test_baskets_total.toLocaleString()
      : (m.model_family === 'v2_full_deployment' ? 'Carried-over Val 16,623' : '6,480');
    document.getElementById('benchmark-footer').textContent =
      `Validation (${nValStr} baskets): Recall@10 ${(100 * vm['bn_recall@10']).toFixed(2)}% · NDCG@10 ${vm['bn_ndcg@10'].toFixed(5)} · New@10 ${vm['true_new_bn_hits@10'].toLocaleString()}/${vm['true_new_bn_targets'].toLocaleString()}${pureTxt}${gateTxt}`;

    if (m.test_baskets_total > 0) {
      document.getElementById('val-summary-strip').style.display = 'grid';
      document.getElementById('vs-r10').textContent = `${(100 * vm['bn_recall@10']).toFixed(2)}%`;
      document.getElementById('vs-ndcg').textContent = `NDCG@10 ${vm['bn_ndcg@10'].toFixed(5)} (${m.test_baskets_total.toLocaleString()} baskets)`;
      document.getElementById('vs-new').textContent = `${vm['true_new_bn_hits@10'].toLocaleString()} / ${vm['true_new_bn_targets'].toLocaleString()}`;
      document.getElementById('vs-pure').textContent = vm['pure_unseen_hits@10'] !== undefined
        ? `Pure Unseen@10: ${vm['pure_unseen_hits@10'].toLocaleString()} (${(100 * vm['pure_unseen_recall@10']).toFixed(1)}%)`
        : 'Returning + Cold-start new items';
      document.getElementById('vs-gate-auc').textContent = vm['cal_gate_roc_auc'] ? vm['cal_gate_roc_auc'].toFixed(4) : '—';
      const eceStr = vm['oof_platt_ece15'] !== undefined ? `OOF Platt ECE ${vm['oof_platt_ece15'].toFixed(4)}` : 'Returning calendar';
      const brierStr = vm['oof_platt_brier'] !== undefined ? ` · Brier ${vm['oof_platt_brier'].toFixed(4)}` : '';
      document.getElementById('vs-gate-sub').textContent = `${eceStr}${brierStr}`;
      const ih = vm['item_horizons'] || {};
      const hOrder = ['1_7d', '8_16d', '17_30d', '31_60d'].filter(k => ih[k]);
      if (hOrder.length) {
        const rVals = hOrder.map(k => (100 * ih[k]['recall@10']).toFixed(1) + '%');
        const aVals = hOrder.map(k => ih[k]['any_buy_roc_auc'].toFixed(3));
        document.getElementById('vs-mh-r10').textContent = `${rVals[0]} – ${rVals[rVals.length - 1]}`;
        document.getElementById('vs-mh-r10-sub').textContent = hOrder.map((k, i) => `${k.replace('_', '-')}: ${rVals[i]}`).join(' · ');
        document.getElementById('vs-mh-auc').textContent = `${aVals[0]} – ${aVals[aVals.length - 1]}`;
        document.getElementById('vs-mh-auc-sub').textContent = hOrder.map((k, i) => `${k.replace('_', '-')}: ${aVals[i]}`).join(' · ');
      }
    }
  }

  if (m.supports_live_inference) {
    const defAsOf = m.default_as_of_date || new Date().toISOString().slice(0, 10);
    document.getElementById('live-as-of').value = defAsOf;
    document.getElementById('radar-as-of').value = defAsOf;
    if (m.supports_buy_now_radar) {
      document.getElementById('tab-radar').style.display = '';
      if (m.active_buyers_total) {
        const allOpt = document.querySelector('#radar-active-days option[value="0"]');
        if (allOpt) allOpt.textContent = `All Buyers (${m.active_buyers_total.toLocaleString()})`;
      }
    }
    document.getElementById('live-single-horizon-note').style.display = m.has_multi_horizon ? 'none' : 'block';
    if (!m.has_multi_horizon) {
      Array.from(document.getElementById('live-sort').options).forEach(o => { if (o.value !== '1d') o.disabled = true; });
    }
    const compRes = await fetch('/api/companies?limit=50');
    const compData = await compRes.json();
    if (compData.companies && compData.companies.length) {
      const first = compData.companies[0];
      selectedCustomerId = first.customer_id;
      selectedCustomerLabel = `${first.company_name} (${first.customer_id})`;
      document.getElementById('live-company-input').value = selectedCustomerLabel;
      const totalStr = compData.total ? compData.total.toLocaleString() : 'all';
      const buyersStr = compData.active_buyers ? ` · ${compData.active_buyers.toLocaleString()} buyers` : '';
      document.getElementById('live-company-input').placeholder =
        `Search ${totalStr} companies${buyersStr} by name, ID, city, or industry...`;
      await runLiveCompute();
    }
  } else {
    document.getElementById('tab-live').style.display = 'none';
    switchTab('hist');
  }
}

async function fetchCompanySuggestions(q) {
  const res = await fetch(`/api/companies?q=${encodeURIComponent(q)}&limit=100`);
  const d = await res.json();
  const listEl = document.getElementById('live-company-list');
  const shown = (d.companies || []).length;
  const total = d.total || 0;
  const buyersTxt = d.active_buyers ? ` (${d.active_buyers.toLocaleString()} buyers)` : '';
  const hdrTxt = q
    ? `Showing ${shown} of ${total.toLocaleString()} matches for "${q}"`
    : `Top ${shown} of ${total.toLocaleString()} companies${buyersTxt} — type name, ID, city, or industry to search all`;
  if (!d.companies || !d.companies.length) {
    listEl.innerHTML = `<div class="combo-hdr">${esc(hdrTxt)}</div><div class="combo-item"><span class="combo-meta">No matching companies</span></div>`;
    listEl.classList.add('open');
    return;
  }
  listEl.innerHTML = `<div class="combo-hdr">${esc(hdrTxt)}</div>` + d.companies.map(c => `
    <div class="combo-item" data-cid="${esc(c.customer_id)}" data-label="${esc(c.company_name)} (${esc(c.customer_id)})">
      <div>
        <div class="combo-nm">${esc(c.company_name)}</div>
        <div class="combo-meta">${esc(c.customer_id)} · ${esc(c.city)} · ${esc(c.industry)}</div>
      </div>
      <div class="combo-cnt">${c.total_orders} ord</div>
    </div>
  `).join('');
  listEl.classList.add('open');
  listEl.querySelectorAll('.combo-item[data-cid]').forEach(el => {
    el.addEventListener('mousedown', (ev) => {
      ev.preventDefault();
      selectedCustomerId = el.getAttribute('data-cid');
      selectedCustomerLabel = el.getAttribute('data-label');
      document.getElementById('live-company-input').value = selectedCustomerLabel;
      listEl.classList.remove('open');
      runLiveCompute();
    });
  });
}

async function runRadarScan() {
  const btn = document.getElementById('btn-radar-scan');
  btn.disabled = true;
  btn.textContent = 'Scanning...';
  try {
    const asOf = document.getElementById('radar-as-of').value;
    const activeDays = document.getElementById('radar-active-days').value;
    const sortBy = document.getElementById('radar-sort').value;
    const limit = document.getElementById('radar-limit').value;
    const q = document.getElementById('radar-query').value.trim();
    const url = `/api/buy_now?as_of=${encodeURIComponent(asOf)}&active_days=${encodeURIComponent(activeDays)}&sort_by=${encodeURIComponent(sortBy)}&limit=${encodeURIComponent(limit)}&q=${encodeURIComponent(q)}`;
    const res = await fetch(url);
    radarLastPayload = await res.json();
    renderRadarResult(radarLastPayload);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Scan Buyers';
  }
}

function openBuyerInLive(cid, label, asOf) {
  selectedCustomerId = cid;
  selectedCustomerLabel = label;
  document.getElementById('live-company-input').value = label;
  if (asOf) document.getElementById('live-as-of').value = asOf;
  switchTab('live');
  runLiveCompute();
}

function renderRadarResult(d) {
  if (!d || d.error) {
    document.getElementById('radar-tbody').innerHTML =
      `<tr><td colspan="11" style="color:var(--warn-ink);padding:14px;">${esc((d && d.error) || 'Failed to scan buyers')}</td></tr>`;
    return;
  }
  const isCum = radarProbView === 'cumulative';
  const keys = isCum ? ['1d', '7d', '16d', '30d', '60d'] : ['1d', '1_7d', '8_16d', '17_30d', '31_60d'];
  const lbls = isCum ? ['1d', '<=7d', '<=16d', '<=30d', '<=60d'] : ['1d', '1-7d', '8-16d', '17-30d', '31-60d'];
  const sortMap = ['1d', '1_7d', '8_16d', '17_30d', '31_60d'];

  const s = d.summary || {};
  const scored = s.scored_buyers || 0;
  const scopeTxt = d.active_within_days > 0 ? `Active ${d.active_within_days}d` : 'All ERP Buyers';
  document.getElementById('rk-total').textContent = scored.toLocaleString();
  document.getElementById('rk-total-sub').textContent = `${scopeTxt} · ${d.total_matched.toLocaleString()} matched`;
  document.getElementById('rk-hi1d').textContent = (s.high_intent_1d_ge_20pct || 0).toLocaleString();
  document.getElementById('rk-hi1d-sub').textContent = scored > 0
    ? `${(100 * (s.high_intent_1d_ge_20pct || 0) / scored).toFixed(1)}% of scored buyers` : '—';
  document.getElementById('rk-hi7d').textContent = (s.high_intent_7d_ge_50pct || 0).toLocaleString();
  document.getElementById('rk-hi7d-sub').textContent = scored > 0
    ? `${(100 * (s.high_intent_7d_ge_50pct || 0) / scored).toFixed(1)}% of scored buyers` : '—';
  document.getElementById('rk-due').textContent = (s.due_or_overdue || 0).toLocaleString();

  const tm = d.timings_ms || {};
  document.getElementById('rk-ms').textContent = d.cache_hit
    ? `${(tm.filter_and_sort || 0).toFixed(1)} ms`
    : `${((tm.total || 0) / 1000).toFixed(2)} s`;
  document.getElementById('rk-ms-sub').textContent = d.cache_hit
    ? `Cached scan (${(tm.order_gate_model || 0).toFixed(0)} ms model)`
    : `Gate ${(tm.order_gate_model || 0).toFixed(0)} ms · Feat ${(tm.features_seen_only || 0).toFixed(0)} ms`;

  document.getElementById('radar-meta-tag').textContent =
    `As-of ${d.as_of_date} · Showing ${(d.buyers || []).length} of ${d.total_matched.toLocaleString()} · ${d.cache_hit ? 'CACHED' : 'FRESH'}`;

  document.getElementById('rth-platt').classList.toggle('sort-active', d.sort_by === 'platt_1d');
  keys.forEach((k, idx) => {
    const th = document.getElementById(`rth-h-${idx}`);
    th.textContent = lbls[idx];
    th.classList.toggle('sort-active', sortMap[idx] === d.sort_by);
  });

  const tbody = document.getElementById('radar-tbody');
  if (!d.buyers || !d.buyers.length) {
    tbody.innerHTML = '<tr><td colspan="11" style="color:var(--muted);padding:14px;">No matching buyers for the selected window and filter.</td></tr>';
    return;
  }
  tbody.innerHTML = d.buyers.map(b => {
    const pMap = isCum ? b.probs_cumulative : b.probs_disjoint;
    const label = `${b.company_name} (${b.customer_id})`;
    const plattCell = b.platt_1d_prob !== null && b.platt_1d_prob !== undefined
      ? `<td class="num-col prob-cell">${(100 * b.platt_1d_prob).toFixed(1)}%</td>`
      : '<td class="num-col prob-muted">—</td>';
    const cells = keys.map((k, idx) => {
      const v = pMap ? pMap[k] : null;
      if (v === null || v === undefined) return '<td class="num-col prob-muted">—</td>';
      const pct = Math.min(100, Math.round(100 * v));
      const bar = idx === 0 ? `<div class="prob-bar"><div class="prob-fill" style="width:${pct}%"></div></div>` : '';
      return `<td class="num-col prob-cell">${(100 * v).toFixed(1)}%${bar}</td>`;
    }).join('');
    return `<tr class="row-clickable" data-cid="${esc(b.customer_id)}" data-label="${esc(label)}">
      <td class="rank-col">${b.rank}</td>
      <td>
        <div class="prod-nm">${esc(b.company_name)}</div>
        <div class="prod-sub">${esc(b.customer_id)} · ${esc(b.city)} (${esc(b.region)}) · ${esc(b.industry)}</div>
      </td>
      <td class="mono" style="font-size:11.5px;white-space:nowrap;">
        ${b.prior_order_days} ord · ${b.seen_formulations} SKUs
        <div style="color:var(--muted);font-size:10.5px;">Last: ${esc(b.last_order_date)} (-${b.days_since_last}d)</div>
      </td>
      <td>${waitTagHtml(b.wait)}</td>
      ${plattCell}
      ${cells}
      <td><button class="btn" type="button" style="height:26px;font-size:11.5px;padding:0 8px;">Products</button></td>
    </tr>`;
  }).join('');

  tbody.querySelectorAll('tr[data-cid]').forEach(tr => {
    tr.addEventListener('click', () => {
      openBuyerInLive(tr.getAttribute('data-cid'), tr.getAttribute('data-label'), d.as_of_date);
    });
  });
}

async function runLiveCompute() {
  if (!selectedCustomerId) return;
  const btn = document.getElementById('btn-live-compute');
  btn.disabled = true;
  btn.textContent = 'Computing...';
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
    btn.textContent = 'Compute';
  }
}

function renderLiveResult(d) {
  if (!d || d.error) return;
  const isCum = liveProbView === 'cumulative';
  const keys = isCum ? ['1d', '7d', '16d', '30d', '60d'] : ['1d', '1_7d', '8_16d', '17_30d', '31_60d'];
  const lbls = isCum ? ['1d', '<=7d', '<=16d', '<=30d', '<=60d'] : ['1d', '1-7d', '8-16d', '17-30d', '31-60d'];
  const kpiLbls = isCum
    ? ['Any-Buy 1d', 'Within 7d', 'Within 16d', 'Within 30d', 'Within 60d']
    : ['Any-Buy 1d', 'Window 1-7d', 'Window 8-16d', 'Window 17-30d', 'Window 31-60d'];
  const sortMap = ['1d', '1_7d', '8_16d', '17_30d', '31_60d'];

  const cr = d.customer_readiness || {};
  const w = cr.wait || {};
  const waitCard = document.getElementById('live-kpi-wait');
  waitCard.className = 'kpi' + (w.status === 'due' ? ' status-due' : (w.status === 'overdue' ? ' status-overdue' : ''));
  document.getElementById('live-wait-main').textContent = w.label || '—';
  document.getElementById('live-wait-sub').textContent = w.expected_next_date
    ? `Last: ${w.last_date} · Cycle ${w.expected_cycle_days}d · Next: ${w.expected_next_date}`
    : (w.last_date ? `Last order: ${w.last_date}` : 'No prior orders before selected date');

  const rProbs = isCum ? (cr.probs_cumulative || {}) : (cr.probs_disjoint || {});
  keys.forEach((k, idx) => {
    document.getElementById(`lh-lbl-${idx}`).textContent = kpiLbls[idx];
    document.getElementById(`lh-val-${idx}`).textContent = fmtPct(rProbs[k]);
    const th = document.getElementById(`th-h-${idx}`);
    th.textContent = lbls[idx];
    th.classList.toggle('sort-active', sortMap[idx] === d.sort_by);
  });
  document.getElementById('live-ms-sub').textContent =
    `Model ${d.timings_ms.fullpool_ups_canr.toFixed(1)} ms · Total ${d.timings_ms.total.toFixed(1)} ms`;
  document.getElementById('live-meta-tag').textContent =
    `As-of ${d.as_of_date} · ${d.eligible_formulations.toLocaleString()} active`;

  document.getElementById('live-pred-tbody').innerHTML = (d.predictions || []).map(p => {
    const pMap = isCum ? p.probs_cumulative : p.probs_disjoint;
    const drvs = (p.drivers || []).map(x => `<span class="drv">${esc(x)}</span>`).join('');
    const typeTag = p.is_repeat_candidate ? '<span class="tag">REPEAT</span>' : '<span class="tag warn">NEW</span>';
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
        <div class="prod-nm">${esc(p.base_name)} ${typeTag}</div>
        <div class="prod-sub">${esc(p.brand)} · ${esc(p.category)}</div>
        ${drvs ? `<div class="drivers">${drvs}</div>` : ''}
      </td>
      <td class="mono" style="font-size:11.5px;">${esc(p.resolved_sku)}</td>
      <td>${waitTagHtml(p.wait)}</td>
      ${cells}
    </tr>`;
  }).join('');

  const c = d.customer;
  document.getElementById('live-cid-tag').textContent = c.customer_id;
  document.getElementById('live-cust-name').textContent = c.company_name;
  document.getElementById('live-cust-loc').textContent = `${c.city} (${c.region}) · ${c.industry} · Branch: ${c.sales_branch}`;
  document.getElementById('live-cust-desc').textContent = c.description_snippet;
  document.getElementById('live-cust-equip').innerHTML = (c.equipment_domains && c.equipment_domains.length)
    ? c.equipment_domains.map(e => `<span class="drv">equip:${esc(e)}</span>`).join('')
    : '<span class="drv">No parsed equipment tags</span>';
  document.getElementById('live-s-orders').textContent = c.prior_order_days;
  document.getElementById('live-s-bns').textContent = c.prior_distinct_formulations;
  document.getElementById('live-s-gap').textContent = c.median_order_gap_days !== null ? `${c.median_order_gap_days}d` : '—';
  document.getElementById('live-s-last').textContent = c.days_since_last_order !== null ? `${c.days_since_last_order}d` : 'Cold';
  document.getElementById('live-s-prep').textContent = `${c.financial.prepaid_or_cash_pct}%`;
  document.getElementById('live-s-fin').textContent = `${c.financial.avg_deferral_days}d / ${c.financial.overdue_unpaid_pct}%`;

  document.getElementById('live-hist-count').textContent = `${d.prior_history.length} recent`;
  document.getElementById('live-hist-tbody').innerHTML = d.prior_history.length
    ? d.prior_history.map(h => `<tr>
        <td class="mono" style="font-size:11.5px;white-space:nowrap;">${esc(h.date)}<div style="color:var(--muted);font-size:10.5px;">-${h.days_ago}d</div></td>
        <td><div style="font-weight:600;">${esc(h.base_name)}</div><div style="color:var(--muted);font-size:11px;">${esc(h.brand)} · ${esc(h.category)}</div></td>
        <td class="num-col">${h.quantity}</td>
      </tr>`).join('')
    : '<tr><td colspan="3" style="color:var(--muted);padding:12px;">No prior orders before selected date.</td></tr>';
}

/* Val-Split p_purchase Buy-Now Backtest */
async function runValBacktest() {
  const btn = document.getElementById('btn-vbt-run');
  btn.disabled = true;
  btn.textContent = 'Backtesting...';
  try {
    const asOf = document.getElementById('vbt-as-of').value;
    const activeDays = document.getElementById('vbt-active-days').value;
    const sortBy = document.getElementById('vbt-sort').value;
    const limit = document.getElementById('vbt-limit').value;
    const q = document.getElementById('vbt-query').value.trim();
    const url = `/api/val_buy_now?as_of=${encodeURIComponent(asOf)}&active_days=${encodeURIComponent(activeDays)}&sort_by=${encodeURIComponent(sortBy)}&limit=${encodeURIComponent(limit)}&q=${encodeURIComponent(q)}`;
    const res = await fetch(url);
    const d = await res.json();
    renderValBacktest(d);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Backtest Val Date';
  }
}

function renderValBacktest(d) {
  const tbody = document.getElementById('vbt-tbody');
  if (!d || d.error) {
    tbody.innerHTML = `<tr><td colspan="10" style="color:var(--warn-ink);padding:14px;">${esc((d && d.error) || 'Backtest failed')}</td></tr>`;
    return;
  }
  const bm = d.backtest_metrics || {};
  document.getElementById('vbt-auc1d').textContent = bm.roc_auc_1d !== null && bm.roc_auc_1d !== undefined ? bm.roc_auc_1d.toFixed(4) : '—';
  document.getElementById('vbt-auc7d').textContent = bm.roc_auc_1_7d !== null && bm.roc_auc_1_7d !== undefined
    ? `1-7d ROC-AUC: ${bm.roc_auc_1_7d.toFixed(4)}` : '1-7d window crosses Test cutoff';
  document.getElementById('vbt-h20-1d').textContent = `${bm.hits_1d_top20 ?? 0} / 20 (${(5 * (bm.hits_1d_top20 ?? 0)).toFixed(0)}%)`;
  document.getElementById('vbt-h-1d-sub').textContent = `Top-50: ${bm.hits_1d_top50 ?? 0} · Top-100: ${bm.hits_1d_top100 ?? 0}`;
  if (bm.has_full_7d_gt) {
    document.getElementById('vbt-h20-7d').textContent = `${bm.hits_1_7d_top20 ?? 0} / 20 (${(5 * (bm.hits_1_7d_top20 ?? 0)).toFixed(0)}%)`;
    document.getElementById('vbt-h-7d-sub').textContent = `Top-50: ${bm.hits_1_7d_top50 ?? 0} · Top-100: ${bm.hits_1_7d_top100 ?? 0}`;
  } else {
    document.getElementById('vbt-h20-7d').textContent = 'N/A';
    document.getElementById('vbt-h-7d-sub').textContent = 'Pick <= 2026-06-23 for full 7d Val GT';
  }
  document.getElementById('vbt-pos').textContent = `${(bm.actual_1d_buyers ?? 0).toLocaleString()} / ${(bm.scored_buyers ?? 0).toLocaleString()}`;
  const r7Txt = bm.actual_1_7d_rate !== null && bm.actual_1_7d_rate !== undefined
    ? ` · 1-7d: ${(100 * bm.actual_1_7d_rate).toFixed(1)}%` : '';
  document.getElementById('vbt-pos-sub').textContent = `Base 1d: ${(100 * (bm.actual_1d_rate || 0)).toFixed(2)}%${r7Txt}`;

  const tm = d.timings_ms || {};
  document.getElementById('vbt-ms').textContent = d.cache_hit
    ? `${(tm.filter_and_sort || 0).toFixed(1)} ms`
    : `${((tm.total || 0) / 1000).toFixed(2)} s`;
  document.getElementById('vbt-ms-sub').textContent = d.cache_hit
    ? `Cached (${(tm.order_gate_model || 0).toFixed(0)} ms gate)`
    : `Gate ${(tm.order_gate_model || 0).toFixed(0)} ms · Feat ${(tm.features_seen_only || 0).toFixed(0)} ms`;
  document.getElementById('vbt-meta-tag').textContent =
    `Val ${d.as_of_date} · Showing ${(d.buyers || []).length} of ${d.total_matched.toLocaleString()} · ${d.cache_hit ? 'CACHED' : 'FRESH'}`;

  if (!d.buyers || !d.buyers.length) {
    tbody.innerHTML = '<tr><td colspan="10" style="color:var(--muted);padding:14px;">No matching buyers for this Val date and filter.</td></tr>';
    return;
  }
  tbody.innerHTML = d.buyers.map(b => {
    const cls = b.actual_bought_1d ? 'row-hit' : '';
    const gt1dBadge = b.actual_bought_1d ? '<span class="tag ok">BOUGHT 1D</span>' : '<span class="tag">—</span>';
    const gt7dBadge = b.actual_bought_1_7d === true
      ? '<span class="tag ok">BOUGHT 1-7D</span>'
      : (b.actual_bought_1_7d === false ? '<span class="tag">—</span>' : '<span class="tag">N/A</span>');
    const plattCell = b.platt_1d_prob !== null && b.platt_1d_prob !== undefined
      ? `<td class="num-col prob-cell">${(100 * b.platt_1d_prob).toFixed(1)}%</td>`
      : '<td class="num-col prob-muted">—</td>';
    const p1 = b.probs_disjoint ? b.probs_disjoint['1d'] : null;
    const p7 = b.probs_disjoint ? b.probs_disjoint['1_7d'] : null;
    const actBtn = b.val_case_idx >= 0
      ? `<button class="btn vbt-open-case" type="button" data-cidx="${b.val_case_idx}" style="height:26px;font-size:11.5px;padding:0 8px;">Case #${b.val_case_idx}</button>`
      : '<span class="prob-muted" style="font-size:11px;">No order</span>';
    return `<tr class="${cls}">
      <td class="rank-col">${b.rank}</td>
      <td>
        <div class="prod-nm">${esc(b.company_name)}</div>
        <div class="prod-sub">${esc(b.customer_id)} · ${esc(b.city)} (${esc(b.region)}) · ${esc(b.industry)}</div>
      </td>
      <td class="mono" style="font-size:11.5px;white-space:nowrap;">
        ${b.prior_order_days} ord · ${b.seen_formulations} SKUs
        <div style="color:var(--muted);font-size:10.5px;">Last: ${esc(b.last_order_date)} (-${b.days_since_last}d)</div>
      </td>
      <td>${waitTagHtml(b.wait)}</td>
      ${plattCell}
      <td class="num-col prob-cell">${fmtPct(p1)}</td>
      <td class="num-col prob-cell">${fmtPct(p7)}</td>
      <td>${gt1dBadge}</td>
      <td>${gt7dBadge}</td>
      <td>${actBtn}</td>
    </tr>`;
  }).join('');

  tbody.querySelectorAll('.vbt-open-case').forEach(btn => {
    btn.addEventListener('click', (ev) => {
      ev.stopPropagation();
      const cidx = parseInt(btn.getAttribute('data-cidx'), 10);
      if (!Number.isNaN(cidx)) {
        switchHistSubview('baskets');
        loadCaseByIdx(cidx, { countSession: true });
      }
    });
  });
}

/* Historical Validation Pane */
async function fetchCase(url, { countSession = true } = {}) {
  const btn = document.getElementById('btn-random');
  btn.disabled = true;
  btn.textContent = 'Computing...';
  try {
    const res = await fetch(url);
    const d = await res.json();
    renderCase(d, { countSession });
  } finally {
    btn.disabled = false;
    btn.textContent = 'Random Case';
  }
}

async function loadRandomCase() {
  const flt = document.getElementById('cohort-filter').value;
  const mode = activeMode();
  await fetchCase(`/api/case?filter=${encodeURIComponent(flt)}&mode=${encodeURIComponent(mode)}`, { countSession: true });
}

async function loadCaseByIdx(idx, { countSession = true } = {}) {
  const mode = activeMode();
  await fetchCase(`/api/case?idx=${encodeURIComponent(idx)}&mode=${encodeURIComponent(mode)}`, { countSession });
}

function renderCase(d, { countSession = true } = {}) {
  currentCaseIdx = d.case_idx;
  document.getElementById('case-idx-input').value = String(d.case_idx);

  const isPureUnseen = d.ranking_mode === 'pure_unseen';
  if (countSession) {
    session.count += 1;
    session.sumR10 += d.case_metrics.recall_at_10;
    session.sumNdcg += d.case_metrics.ndcg_at_10;
    session.hits += d.case_metrics.hits_at_10;
    session.targets += d.case_metrics.total_targets;
    session.newHits += d.case_metrics.new_hits_at_10;
    session.newTargets += d.case_metrics.total_new_targets;
  }

  document.getElementById('hist-timing-tag').textContent =
    `${d.prediction_date} · #${d.case_idx} · Model ${d.timings_ms.fullpool_ups_canr.toFixed(1)} ms`;

  const cm = d.case_metrics;
  document.getElementById('lbl-r10').textContent = isPureUnseen ? 'Pure Unseen Recall@10' : 'Case Recall@10';
  document.getElementById('lbl-ndcg').textContent = isPureUnseen ? 'Pure Unseen NDCG@10' : 'Case NDCG@10';
  document.getElementById('m-r10').textContent = cm.total_targets > 0 ? `${(100 * cm.recall_at_10).toFixed(1)}%` : 'N/A';
  document.getElementById('m-hits').textContent = `${cm.hits_at_10} of ${cm.total_targets} bought formulations in Top-10`;
  document.getElementById('m-ndcg').textContent = cm.total_targets > 0 ? cm.ndcg_at_10.toFixed(3) : 'N/A';
  document.getElementById('m-new-sub').textContent = `New hits@10: ${cm.new_hits_at_10} / ${cm.total_new_targets}`;

  const c = d.customer;
  document.getElementById('m-cohort').textContent = c.is_first_observed ? 'First-Observed' : 'Returning';
  document.getElementById('m-prior-summary').textContent = c.is_first_observed
    ? '0 prior orders — profile & market signals'
    : `${c.prior_order_days} prior orders · ${c.prior_distinct_formulations} formulations`;

  document.getElementById('m-sess-r10').textContent = session.count > 0
    ? `${(100 * session.sumR10 / session.count).toFixed(1)}%`
    : '—';
  document.getElementById('m-sess-cnt').textContent =
    `${session.count} sampled · ${session.hits}/${session.targets} hits · ${session.newHits}/${session.newTargets} new`;

  document.getElementById('pred-tbody').innerHTML = d.predictions_top10.map(p => {
    const cls = p.is_new_hit ? 'row-newhit' : (p.is_hit ? 'row-hit' : '');
    const badge = p.is_new_hit
      ? '<span class="tag warn">HIT · NEW</span>'
      : (p.is_hit
          ? '<span class="tag ok">HIT · REPEAT</span>'
          : (p.is_repeat_candidate ? '<span class="tag">REPEAT</span>' : '<span class="tag">NEW</span>'));
    const drvHtml = (p.drivers || []).map(x => `<span class="drv">${esc(x)}</span>`).join('');
    const skuMark = p.resolved_sku_hit ? ' <span class="tag ok" style="padding:0 4px;">SKU</span>' : '';
    const pct = Math.min(100, Math.round(100 * p.probability));
    return `<tr class="${cls}">
      <td class="rank-col">${p.rank}</td>
      <td>
        <div class="prod-nm">${esc(p.base_name)}</div>
        <div class="prod-sub">${esc(p.brand)} · ${esc(p.category)}</div>
        <div class="drivers">${drvHtml}</div>
      </td>
      <td class="mono" style="font-size:11.5px;">${esc(p.resolved_sku)}${skuMark}</td>
      <td>${waitTagHtml(p.wait)}</td>
      <td class="num-col prob-cell">
        ${(100 * p.probability).toFixed(1)}%
        <div class="prob-bar"><div class="prob-fill" style="width:${pct}%"></div></div>
      </td>
      <td>${badge}</td>
    </tr>`;
  }).join('');

  const basketTotal = cm.basket_total_targets !== undefined ? cm.basket_total_targets : cm.total_targets;
  document.getElementById('gt-date').textContent = d.prediction_date;
  document.getElementById('gt-count').textContent = `${basketTotal} formulations (${cm.total_new_targets} new)`;
  document.getElementById('gt-list').innerHTML = d.ground_truth_basket.map(g => {
    const cls = g.hit_top10 ? (g.is_new ? 'newhit' : 'hit') : '';
    const rkTxt = g.predicted_rank !== null
      ? `#${g.predicted_rank}`
      : (isPureUnseen && !g.is_new ? 'Masked' : (g.is_modeled ? 'Ineligible' : 'Unmodeled'));
    const rkTag = g.hit_top10 ? (g.is_new ? 'warn' : 'ok') : '';
    const typeTag = g.is_new ? '<span class="tag">NEW</span>' : '<span class="tag">REPEAT</span>';
    return `<div class="gt-row ${cls}">
      <div>
        <div class="prod-nm">${esc(g.base_name)}</div>
        <div class="prod-sub">${esc(g.brand)} · ${esc(g.category)}</div>
      </div>
      <div style="display:flex;align-items:center;gap:6px;">
        ${typeTag}
        <span class="tag mono ${rkTag}">${esc(rkTxt)}</span>
      </div>
    </div>`;
  }).join('');

  document.getElementById('cust-id-pill').textContent = c.customer_id;
  document.getElementById('cust-name').textContent = c.company_name;
  document.getElementById('cust-loc').textContent = `${c.city} (${c.region}) · ${c.industry} · Branch: ${c.sales_branch}`;
  document.getElementById('cust-desc').textContent = c.description_snippet;
  document.getElementById('cust-equip').innerHTML = c.equipment_domains.length
    ? c.equipment_domains.map(e => `<span class="drv">equip:${esc(e)}</span>`).join('')
    : '<span class="drv">No parsed equipment tags</span>';

  document.getElementById('s-orders').textContent = c.prior_order_days;
  document.getElementById('s-bns').textContent = c.prior_distinct_formulations;
  document.getElementById('s-gap').textContent = c.median_order_gap_days !== null ? `${c.median_order_gap_days}d` : '—';
  document.getElementById('s-last').textContent = c.days_since_last_order !== null ? `${c.days_since_last_order}d` : 'Cold';
  document.getElementById('s-prep').textContent = `${c.financial.prepaid_or_cash_pct}%`;
  document.getElementById('s-fin').textContent = `${c.financial.avg_deferral_days}d / ${c.financial.overdue_unpaid_pct}%`;

  document.getElementById('hist-count').textContent =
    c.is_first_observed ? '0 prior orders' : `${d.prior_history.length} of ${c.prior_line_items}`;
  const hbody = document.getElementById('hist-tbody');
  hbody.innerHTML = d.prior_history.length
    ? d.prior_history.map(h => `<tr>
        <td class="mono" style="font-size:11.5px;white-space:nowrap;">${esc(h.date)}<div style="color:var(--muted);font-size:10.5px;">-${h.days_ago}d</div></td>
        <td><div style="font-weight:600;">${esc(h.base_name)}</div><div style="color:var(--muted);font-size:11px;">${esc(h.brand)} · ${esc(h.category)}</div></td>
        <td class="num-col">${h.quantity}</td>
      </tr>`).join('')
    : '<tr><td colspan="3" style="color:var(--muted);padding:12px;">First observed order — zero prior history.</td></tr>';
}

document.getElementById('tab-live').addEventListener('click', () => switchTab('live'));
document.getElementById('tab-radar').addEventListener('click', () => switchTab('radar'));
document.getElementById('tab-hist').addEventListener('click', () => switchTab('hist'));

const compInput = document.getElementById('live-company-input');
const compList = document.getElementById('live-company-list');
compInput.addEventListener('focus', () => {
  compInput.select();
  const cur = compInput.value.trim();
  fetchCompanySuggestions(cur === selectedCustomerLabel ? '' : cur);
});
compInput.addEventListener('input', () => {
  clearTimeout(companyTimer);
  companyTimer = setTimeout(() => fetchCompanySuggestions(compInput.value.trim()), 140);
});
compInput.addEventListener('blur', () => setTimeout(() => {
  compList.classList.remove('open');
  if (!compInput.value.trim() && selectedCustomerLabel) {
    compInput.value = selectedCustomerLabel;
  }
}, 150));

document.getElementById('btn-radar-scan').addEventListener('click', runRadarScan);
document.getElementById('radar-as-of').addEventListener('change', runRadarScan);
document.getElementById('radar-active-days').addEventListener('change', runRadarScan);
document.getElementById('radar-sort').addEventListener('change', runRadarScan);
document.getElementById('radar-limit').addEventListener('change', runRadarScan);
document.getElementById('radar-query').addEventListener('input', () => {
  clearTimeout(radarQueryTimer);
  radarQueryTimer = setTimeout(runRadarScan, 160);
});
document.querySelectorAll('#radar-prob-toggle button').forEach(btn => {
  btn.addEventListener('click', () => {
    radarProbView = btn.getAttribute('data-view');
    document.querySelectorAll('#radar-prob-toggle button').forEach(b => b.classList.toggle('active', b === btn));
    if (radarLastPayload) renderRadarResult(radarLastPayload);
  });
});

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

document.querySelectorAll('#hist-subview-toggle button').forEach(btn => {
  btn.addEventListener('click', () => switchHistSubview(btn.getAttribute('data-subview')));
});
document.getElementById('btn-vbt-run').addEventListener('click', runValBacktest);
document.getElementById('vbt-as-of').addEventListener('change', runValBacktest);
document.getElementById('vbt-active-days').addEventListener('change', runValBacktest);
document.getElementById('vbt-sort').addEventListener('change', runValBacktest);
document.getElementById('vbt-limit').addEventListener('change', runValBacktest);
document.getElementById('vbt-query').addEventListener('input', () => {
  clearTimeout(vbtQueryTimer);
  vbtQueryTimer = setTimeout(runValBacktest, 160);
});

document.getElementById('btn-random').addEventListener('click', loadRandomCase);
document.getElementById('cohort-filter').addEventListener('change', loadRandomCase);
document.getElementById('ranking-mode').addEventListener('change', () => {
  if (currentCaseIdx !== null) {
    loadCaseByIdx(currentCaseIdx, { countSession: false });
  } else {
    loadRandomCase();
  }
});
document.getElementById('btn-go').addEventListener('click', () => {
  const val = parseInt(document.getElementById('case-idx-input').value, 10);
  if (!Number.isNaN(val)) loadCaseByIdx(val, { countSession: true });
});
document.getElementById('case-idx-input').addEventListener('keydown', (ev) => {
  if (ev.key === 'Enter') {
    const val = parseInt(ev.target.value, 10);
    if (!Number.isNaN(val)) loadCaseByIdx(val, { countSession: true });
  }
});

document.getElementById('prod-selection-select').addEventListener('change', async (ev) => {
  const sel = ev.target.value;
  if (!sel) return;
  ev.target.disabled = true;
  try {
    const res = await fetch('/api/selection', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ selection: sel }),
    });
    const d = await res.json();
    if (!d.error) {
      await loadMeta();
      if (radarInitialized) runRadarScan();
    }
  } finally {
    ev.target.disabled = false;
  }
});

document.getElementById('btn-shutdown-server').addEventListener('click', async () => {
  if (!window.confirm('Shut down the local B2B Recommendation Demo server?')) return;
  const btn = document.getElementById('btn-shutdown-server');
  btn.disabled = true;
  btn.textContent = 'Shutting down...';
  try {
    await fetch('/api/shutdown', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
  } catch (_e) {
    // Connection may close as server stops
  }
  document.body.innerHTML = `
    <div style="max-width:520px;margin:96px auto;padding:28px;background:#fff;border:1px solid #d5dbe3;border-radius:8px;font-family:-apple-system,BlinkMacSystemFont,Inter,sans-serif;text-align:center;">
      <div style="font-size:18px;font-weight:700;color:#111827;margin-bottom:8px;">Demo Server Stopped</div>
      <div style="font-size:13px;color:#636b78;line-height:1.5;">
        The local B2B Product Demand &amp; Replenishment server has shut down cleanly.<br/>
        You can close this browser tab, or relaunch anytime via <code>start_demo</code>.
      </div>
    </div>`;
});

loadMeta();
</script>
</body>
</html>
"""


def create_server(engine: Any, host: str, port: int) -> ThreadingHTTPServer:
    n_cases = int(getattr(engine, "n_cases", 0) or len(engine.cases))

    class DemoHandler(BaseHTTPRequestHandler):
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
            elif parsed.path == "/api/meta":
                self._send_json(engine.metadata_payload())
            elif parsed.path == "/api/companies":
                if not hasattr(engine, "search_companies"):
                    self._send_json({"error": "Live company search is not supported by this engine"}, status=501)
                    return
                qs = parse_qs(parsed.query)
                q = qs.get("q", [""])[0]
                limit = int(qs.get("limit", ["30"])[0])
                self._send_json(engine.search_companies(query=q, limit=limit))
            elif parsed.path == "/api/live_infer":
                if not hasattr(engine, "live_infer"):
                    self._send_json({"error": "Live inference is not supported by this engine"}, status=501)
                    return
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
            elif parsed.path == "/api/case":
                qs = parse_qs(parsed.query)
                mode = qs.get("mode", ["blended"])[0]
                if "idx" in qs:
                    idx = max(0, min(n_cases - 1, int(qs["idx"][0])))
                else:
                    flt = qs.get("filter", ["any"])[0]
                    pool_ids = engine.filter_indices.get(flt, engine.filter_indices["any"])
                    idx = random.choice(pool_ids)
                self._send_json(engine.evaluate_case(idx, mode=mode))
            elif parsed.path == "/api/val_buy_now":
                if not hasattr(engine, "backtest_buy_now_on_val_date"):
                    self._send_json({"error": "Val-split p_purchase backtest is not supported by this engine"}, status=501)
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
                        engine.backtest_buy_now_on_val_date(
                            as_of_date=as_of,
                            active_within_days=active_days,
                            sort_by=sort_by,
                            query=q,
                            limit=limit,
                        )
                    )
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=400)
            else:
                self._send_json({"error": "Not found"}, status=404)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), DemoHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=str,
        choices=("deployment", "v2_full", "v1"),
        default="v2_full",
        help="Model engine to serve: 'deployment' (active 100%% full-data release bundle), 'v2_full' (Validation demo), or 'v1'.",
    )
    parser.add_argument(
        "--checkpoint-kind",
        type=str,
        choices=("discovery", "ndcg", "calibrated"),
        default="discovery",
        help="Checkpoint selection: 'ndcg' (Ep 4), 'discovery' (Ep 2), or 'calibrated' (Ep 1).",
    )
    parser.add_argument("--release-root", type=Path, default=Path("release"), help="Deployment release root (for --model deployment).")
    parser.add_argument("--bundle-dir", type=Path, default=None, help="Explicit deployment release/<id> dir (for --model deployment).")
    parser.add_argument("--no-lazy-text", action="store_true", help="Disable lazy BGE-M3 company text encoding in --model deployment.")
    parser.add_argument(
        "--allow-heldout-test",
        action="store_true",
        help="Required only for legacy --model v1 live demo over held-out Test baskets (>= 2026-02-19).",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--variant", type=str, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--replay-frozen-features", action="store_true", help="Legacy v1: reproduce original v5 validation feature recipe.")
    args = parser.parse_args()

    if args.model == "deployment":
        from recommender.deployment_training.live_inference import (
            DeploymentLiveInferenceEngine,
            create_deployment_server,
            load_default_train_split_validation_engine,
        )

        engine: Any = DeploymentLiveInferenceEngine(
            release_root=args.release_root,
            bundle_dir=args.bundle_dir,
            selection=args.checkpoint_kind if "--checkpoint-kind" in sys.argv else None,
            device=args.device,
            lazy_text_encoder=(not args.no_lazy_text),
        )
        val_engine = load_default_train_split_validation_engine(
            device=args.device,
            checkpoint_kind="discovery" if args.checkpoint_kind == "discovery" else "ndcg",
        )
        server = create_deployment_server(engine, validation_engine=val_engine, host=args.host, port=args.port)
        val_note = f", val_cases={val_engine.n_cases:,}" if val_engine is not None else ", val_tab=off"
        print(
            f"[demo] Production deployment live dashboard running at http://{args.host}:{args.port} "
            f"(release={engine.release_id}, selection={engine.active_selection}{val_note}, Ctrl+C to stop)",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n[demo] Shutting down.", flush=True)
        finally:
            server.server_close()
        return

    if args.model == "v2_full":
        from recommender.experiments.v2_full.demo_engine import V2FullLiveDemoEngine

        ckpt_override = args.checkpoint
        if ckpt_override is None:
            t2_dir = Path("checkpoints/v2_full/neg_dates_w2_2mem_neg50_mh_rcr_muon_ep7_all_muon_span_esmm-seed42")
            t2_cand = t2_dir / ("best_ndcg.pt" if args.checkpoint_kind == "ndcg" else "best_discovery.pt")
            if t2_cand.is_file():
                ckpt_override = t2_cand
        engine: Any = V2FullLiveDemoEngine(
            device=args.device,
            checkpoint_kind=args.checkpoint_kind,
            checkpoint_override=ckpt_override,
        )
    else:
        engine = Stage5LiveDemoEngine(
            allow_heldout_test=args.allow_heldout_test,
            device=args.device,
            variant_override=args.variant,
            checkpoint_override=args.checkpoint,
            frozen_v5_replay=args.replay_frozen_features,
        )
    server = create_server(engine, args.host, args.port)
    print(f"[demo] Live dashboard running at http://{args.host}:{args.port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[demo] Shutting down.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
