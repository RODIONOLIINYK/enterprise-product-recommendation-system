"""Disjoint multi-horizon targets, customer cycle head losses, & paired sampler for `v2_full` experiments.

Implements the separate `--multi-horizon-cycles` experiment cleanly without modifying baseline runs:
  1. **Per-Product Disjoint Horizon Intervals (KEPT at inference):**
     - `1d` (`Δ = 0`, primary `main_head` / `option_a_head.main_head`)
     - `1_7d` (`1 <= Δ <= 7`)
     - `8_16d` (`8 <= Δ <= 16`)
     - `17_30d` (`17 <= Δ <= 30`)
     - `31_60d` (`31 <= Δ <= 60`)
     Each future interval predicts the exact probability of purchase *inside that specific window*
     (e.g., `17_30d` = bought between day 17 and day 30, disjoint from `1_7d` and `8_16d`).
  2. **Customer Any-Buy Cycle Head (TRAINING-ONLY, stripped at inference):**
     Attached to Token 0 (`h_cust`, 128D), predicting 8 disjoint any-buy windows:
     `1d` (`0..0`), `1_7d` (`1..7`), `8_16d` (`8..16`), `17_30d` (`17..30`),
     `31_60d` (`31..60`), `61_90d` (`61..90`), `91_180d` (`91..180`), `181_360d` (`181..360`).
     Supervised with right-censoring masked BCE + within-customer pairwise cycle ranking loss.
  3. **Zero Split Leakage:**
     Train targets read ONLY purchases `< TRAIN_CUTOFF_V2` with right-censoring mask
     `(q_day + hi) < train_cutoff_day`. Validation targets read ONLY `< TEST_START_V2` with
     `(q_day + hi) < test_start_day`. Held-out Test (`>= TEST_START_V2`) is never accessed.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from recommender.artifacts import atomic_json, file_digest, json_digest
from recommender.sequences import PURCHASE_DATE_ORIGIN
from recommender.shared_data import atomic_torch_save

from .cache_persistence import SealedCache
from .config import PREPARED_ROOT, TEST_START_V2, TRAIN_CUTOFF_V2, load_v2_development_purchases
from .provenance import input_digest
from .replenishment_timing import validate_development_events
from .wave2_utils import esmm_order_bce_loss

MULTI_HORIZON_CACHE_VERSION: int = 1

# Per-product future disjoint intervals AFTER 1d (Δ = 0 is the existing primary head).
ITEM_FUTURE_HORIZON_NAMES: Tuple[str, ...] = ("1_7d", "8_16d", "17_30d", "31_60d")
ITEM_FUTURE_HORIZON_BOUNDS: Tuple[Tuple[int, int], ...] = (
    (1, 7),
    (8, 16),
    (17, 30),
    (31, 60),
)
ITEM_ALL_HORIZON_NAMES: Tuple[str, ...] = ("1d",) + ITEM_FUTURE_HORIZON_NAMES
NUM_ITEM_FUTURE_HORIZONS: int = len(ITEM_FUTURE_HORIZON_BOUNDS)  # 4

# Customer any-buy disjoint intervals (Token 0 training-only cycle head, removed at inference).
CUST_CYCLE_HORIZON_NAMES: Tuple[str, ...] = (
    "1d",
    "1_7d",
    "8_16d",
    "17_30d",
    "31_60d",
    "61_90d",
    "91_180d",
    "181_360d",
)
CUST_CYCLE_HORIZON_BOUNDS: Tuple[Tuple[int, int], ...] = (
    (0, 0),
    (1, 7),
    (8, 16),
    (17, 30),
    (31, 60),
    (61, 90),
    (91, 180),
    (181, 360),
)
NUM_CUST_CYCLE_HORIZONS: int = len(CUST_CYCLE_HORIZON_BOUNDS)  # 8


def build_split_multi_horizon_targets(
    dev_purchases: pd.DataFrame,
    universe: Mapping[str, Any],
    *,
    customer_ids: Sequence[str],
    prediction_days: torch.Tensor | np.ndarray,
    split_end: pd.Timestamp,
    test_start: pd.Timestamp = TEST_START_V2,
    allow_deployment_cutoff: bool = False,
) -> Dict[str, Any]:
    """Build compact sparse per-item future horizon CSR targets & dense customer any-buy targets.

    Reads ONLY purchases strictly `< split_end` (`TRAIN_CUTOFF_V2` for train, `TEST_START_V2` for val).
    A horizon `(lo, hi)` is valid iff `(q_day + hi) < split_end_day` (exact right-censoring).
    """
    split_end_ts = pd.Timestamp(split_end).normalize()
    test_start_ts = pd.Timestamp(test_start).normalize()
    if (not allow_deployment_cutoff) and test_start_ts > TEST_START_V2:
        raise ValueError(f"test_start ({test_start_ts.date()}) exceeds TEST_START_V2 ({TEST_START_V2.date()}).")
    if split_end_ts > test_start_ts:
        raise ValueError(f"split_end ({split_end_ts.date()}) exceeds test_start ({test_start_ts.date()}).")
    validate_development_events(dev_purchases, test_start_ts, allow_deployment_cutoff=allow_deployment_cutoff)
    split_end_day = int((split_end_ts - PURCHASE_DATE_ORIGIN).days)

    q_days_arr = (
        prediction_days.detach().cpu().numpy()
        if isinstance(prediction_days, torch.Tensor)
        else np.asarray(prediction_days)
    ).astype(np.int64)
    n_rows = len(customer_ids)
    if len(q_days_arr) != n_rows:
        raise ValueError(f"customer_ids ({n_rows}) and prediction_days ({len(q_days_arr)}) mismatch.")
    if n_rows > 0 and int(q_days_arr.max()) >= split_end_day:
        raise ValueError(f"Query day >= split_end ({split_end_ts.date()}).")

    df = dev_purchases[["customer_id", "purchase_date", "product_id"]].copy()
    df["purchase_date"] = pd.to_datetime(df["purchase_date"], format="mixed").dt.normalize()
    df = df.loc[df["purchase_date"] < split_end_ts].copy()
    df["customer_id"] = df["customer_id"].astype(str).str.strip()
    df["product_id"] = df["product_id"].astype(str).str.strip()
    df["day"] = (df["purchase_date"] - PURCHASE_DATE_ORIGIN).dt.days.astype(np.int64)

    # Sorted unique order days per customer (all paid merchandise lines)
    cust_order_days: Dict[str, List[int]] = {}
    if not df.empty:
        c_days = (
            df[["customer_id", "day"]]
            .drop_duplicates()
            .sort_values(["customer_id", "day"], kind="mergesort")
        )
        for cid, grp in c_days.groupby("customer_id", sort=False):
            cust_order_days[str(cid)] = grp["day"].tolist()

    # Sorted (day, bn_idx) events per customer for fast per-window item extraction
    by_bn = universe["bn_to_idx"]
    all_pid_to_bn = universe["all_pid_to_bn"]
    pid_to_bn_idx = {str(p).strip(): int(by_bn[b]) for p, b in all_pid_to_bn.items() if b in by_bn}
    df["bn_idx"] = df["product_id"].map(pid_to_bn_idx)
    df_bn = df.dropna(subset=["bn_idx"]).copy()
    df_bn["bn_idx"] = df_bn["bn_idx"].astype(np.int64)

    cust_bn_days: Dict[str, List[int]] = {}
    cust_bn_ids: Dict[str, List[int]] = {}
    if not df_bn.empty:
        cb = (
            df_bn[["customer_id", "day", "bn_idx"]]
            .drop_duplicates()
            .sort_values(["customer_id", "day", "bn_idx"], kind="mergesort")
        )
        for cid, grp in cb.groupby("customer_id", sort=False):
            cust_bn_days[str(cid)] = grp["day"].tolist()
            cust_bn_ids[str(cid)] = grp["bn_idx"].tolist()

    cust_targets = np.zeros((n_rows, NUM_CUST_CYCLE_HORIZONS), dtype=np.bool_)
    cust_valid = np.zeros((n_rows, NUM_CUST_CYCLE_HORIZONS), dtype=np.bool_)
    item_valid = np.zeros((n_rows, NUM_ITEM_FUTURE_HORIZONS), dtype=np.bool_)

    csr_indptr = np.zeros((NUM_ITEM_FUTURE_HORIZONS, n_rows + 1), dtype=np.int64)
    csr_lists: List[List[int]] = [[] for _ in range(NUM_ITEM_FUTURE_HORIZONS)]

    for h_i, (_lo, hi) in enumerate(CUST_CYCLE_HORIZON_BOUNDS):
        cust_valid[:, h_i] = (q_days_arr + int(hi)) < split_end_day
    for h_i, (_lo, hi) in enumerate(ITEM_FUTURE_HORIZON_BOUNDS):
        item_valid[:, h_i] = (q_days_arr + int(hi)) < split_end_day

    for row_i in range(n_rows):
        cid = str(customer_ids[row_i])
        qd = int(q_days_arr[row_i])

        # 1. Customer any-buy targets across 8 disjoint intervals
        odays = cust_order_days.get(cid)
        if odays:
            for h_i, (lo, hi) in enumerate(CUST_CYCLE_HORIZON_BOUNDS):
                if not cust_valid[row_i, h_i]:
                    continue
                pos = bisect_left(odays, qd + lo)
                if pos < len(odays) and odays[pos] <= qd + hi:
                    cust_targets[row_i, h_i] = True

        # 2. Per-item future disjoint interval targets (CSR)
        bdays = cust_bn_days.get(cid)
        if bdays:
            bids = cust_bn_ids[cid]
            for h_i, (lo, hi) in enumerate(ITEM_FUTURE_HORIZON_BOUNDS):
                if item_valid[row_i, h_i]:
                    l_idx = bisect_left(bdays, qd + lo)
                    r_idx = bisect_right(bdays, qd + hi)
                    if r_idx > l_idx:
                        # Deduplicate bn_idx within the same window
                        seen = set(bids[l_idx:r_idx])
                        csr_lists[h_i].extend(sorted(seen))
                csr_indptr[h_i, row_i + 1] = len(csr_lists[h_i])
        else:
            for h_i in range(NUM_ITEM_FUTURE_HORIZONS):
                csr_indptr[h_i, row_i + 1] = len(csr_lists[h_i])

    csr_indices = [np.asarray(lst, dtype=np.int16) for lst in csr_lists]
    return {
        "cust_targets": torch.from_numpy(cust_targets),
        "cust_valid": torch.from_numpy(cust_valid),
        "item_valid": torch.from_numpy(item_valid),
        "item_csr_indptr": torch.from_numpy(csr_indptr),
        "item_csr_indices": [torch.from_numpy(arr) for arr in csr_indices],
        "split_end": str(split_end_ts.date()),
        "cust_horizon_names": list(CUST_CYCLE_HORIZON_NAMES),
        "item_future_horizon_names": list(ITEM_FUTURE_HORIZON_NAMES),
    }


_FORK_MH_CTX: Dict[str, Any] = {}


def _mh_split_fork_worker(spec_idx: int) -> Tuple[str, Dict[str, Any]]:
    fname, meta, boundary = _FORK_MH_CTX["specs"][spec_idx]
    payload = build_split_multi_horizon_targets(
        _FORK_MH_CTX["dev_purchases"],
        _FORK_MH_CTX["universe"],
        customer_ids=meta["customer_ids"],
        prediction_days=meta["prediction_days"],
        split_end=boundary,
        test_start=_FORK_MH_CTX["test_start"],
    )
    atomic_torch_save(payload, _FORK_MH_CTX["cache_dir"] / fname)
    ct = payload["cust_targets"].numpy()
    cv = payload["cust_valid"].numpy()
    stat = {
        "rows": int(ct.shape[0]),
        "cust_valid_counts": [int(cv[:, i].sum()) for i in range(NUM_CUST_CYCLE_HORIZONS)],
        "cust_pos_rates": [
            round(float(ct[cv[:, i], i].mean()), 4) if int(cv[:, i].sum()) > 0 else None
            for i in range(NUM_CUST_CYCLE_HORIZONS)
        ],
        "item_nnz": [int(len(idx)) for idx in payload["item_csr_indices"]],
    }
    return fname, stat


def build_or_load_multi_horizon_cache(
    *,
    shared_meta: Mapping[str, Any],
    tr_pos_meta: Mapping[str, Any],
    va_pos_meta: Mapping[str, Any],
    neg_tr_meta: Mapping[str, Any],
    neg_va_meta: Mapping[str, Any],
    dev_purchases: Optional[pd.DataFrame] = None,
    prepared_root: Path = PREPARED_ROOT,
    train_cutoff: pd.Timestamp = TRAIN_CUTOFF_V2,
    test_start: pd.Timestamp = TEST_START_V2,
    force: bool = False,
    archive_dir: Optional[Path] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Build or reuse sealed compact multi-horizon targets for pos/neg train & val splits."""
    train_cutoff_ts = pd.Timestamp(train_cutoff).normalize()
    test_start_ts = pd.Timestamp(test_start).normalize()
    if train_cutoff_ts > TRAIN_CUTOFF_V2:
        raise ValueError(
            f"train_cutoff ({train_cutoff_ts.date()}) exceeds TRAIN_CUTOFF_V2 ({TRAIN_CUTOFF_V2.date()})."
        )
    if test_start_ts > TEST_START_V2:
        raise ValueError(f"test_start ({test_start_ts.date()}) exceeds TEST_START_V2 ({TEST_START_V2.date()}).")
    if train_cutoff_ts > test_start_ts:
        raise ValueError(f"train_cutoff ({train_cutoff_ts.date()}) exceeds test_start ({test_start_ts.date()}).")
    if dev_purchases is None:
        dev_purchases = load_v2_development_purchases()
    validate_development_events(dev_purchases, test_start_ts)

    identity = json_digest(
        {
            "version": MULTI_HORIZON_CACHE_VERSION,
            "train_cutoff": str(pd.Timestamp(train_cutoff).normalize()),
            "test_start": str(pd.Timestamp(test_start).normalize()),
            "item_bounds": list(ITEM_FUTURE_HORIZON_BOUNDS),
            "cust_bounds": list(CUST_CYCLE_HORIZON_BOUNDS),
            "inputs": input_digest(
                (
                    dev_purchases,
                    shared_meta["universe"],
                    tr_pos_meta["customer_ids"],
                    tr_pos_meta["prediction_days"],
                    va_pos_meta["customer_ids"],
                    va_pos_meta["prediction_days"],
                    neg_tr_meta["customer_ids"],
                    neg_tr_meta["prediction_days"],
                    neg_va_meta["customer_ids"],
                    neg_va_meta["prediction_days"],
                )
            ),
        }
    )
    cache_dir = Path(prepared_root) / "multi_horizon_targets" / identity
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / "manifest.json"
    expected_files = ("pos_train.pt", "neg_train.pt", "pos_val.pt", "neg_val.pt")
    cache = SealedCache(cache_dir, {name: name for name in expected_files}, archive_dir)
    manifest = cache.load(force=force)
    if manifest is not None:
        print(f"[v2-mh] Reusing verified multi-horizon targets cache -> {manifest_path}", flush=True)
        return cache_dir, manifest

    t0 = time.perf_counter()
    universe = shared_meta["universe"]
    specs = (
        ("pos_train.pt", tr_pos_meta, train_cutoff),
        ("neg_train.pt", neg_tr_meta, train_cutoff),
        ("pos_val.pt", va_pos_meta, test_start),
        ("neg_val.pt", neg_va_meta, test_start),
    )
    stats: Dict[str, Any] = {}
    total_rows = sum(len(meta["customer_ids"]) for _, meta, _ in specs)
    can_fork = (
        sys.platform == "linux"
        and total_rows >= 4000
        and (os.cpu_count() or 1) >= 4
        and not (torch.cuda.is_available() and torch.cuda.is_initialized())
    )
    if can_fork:
        n_workers = min(len(specs), max(2, (os.cpu_count() or 2) - 2))
        _FORK_MH_CTX.clear()
        _FORK_MH_CTX.update(
            dev_purchases=dev_purchases,
            universe=universe,
            specs=specs,
            cache_dir=cache_dir,
            test_start=test_start,
        )
        try:
            ctx = mp.get_context("fork")
            with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
                for fname, stat in ex.map(_mh_split_fork_worker, range(len(specs))):
                    stats[fname] = stat
        finally:
            _FORK_MH_CTX.clear()
    else:
        for fname, meta, boundary in specs:
            payload = build_split_multi_horizon_targets(
                dev_purchases,
                universe,
                customer_ids=meta["customer_ids"],
                prediction_days=meta["prediction_days"],
                split_end=boundary,
                test_start=test_start,
            )
            atomic_torch_save(payload, cache_dir / fname)
            ct = payload["cust_targets"].numpy()
            cv = payload["cust_valid"].numpy()
            stats[fname] = {
                "rows": int(ct.shape[0]),
                "cust_valid_counts": [int(cv[:, i].sum()) for i in range(NUM_CUST_CYCLE_HORIZONS)],
                "cust_pos_rates": [
                    round(float(ct[cv[:, i], i].mean()), 4) if int(cv[:, i].sum()) > 0 else None
                    for i in range(NUM_CUST_CYCLE_HORIZONS)
                ],
                "item_nnz": [int(len(idx)) for idx in payload["item_csr_indices"]],
            }

    manifest = {
        "version": MULTI_HORIZON_CACHE_VERSION,
        "identity": identity,
        "train_cutoff": str(pd.Timestamp(train_cutoff).normalize()),
        "test_start": str(pd.Timestamp(test_start).normalize()),
        "item_future_horizons": list(ITEM_FUTURE_HORIZON_NAMES),
        "cust_cycle_horizons": list(CUST_CYCLE_HORIZON_NAMES),
        "stats": stats,
        "output_sha256": {f: file_digest(cache_dir / f) for f in expected_files},
        "elapsed_seconds": float(time.perf_counter() - t0),
    }
    atomic_json(manifest, manifest_path, overwrite=True)
    cache.publish()
    print(f"[v2-mh] Built multi-horizon target cache in {manifest['elapsed_seconds']:.1f}s -> {manifest_path}", flush=True)
    return cache_dir, manifest


def load_multi_horizon_cache(cache_dir: Path) -> Dict[str, Dict[str, Any]]:
    cache_dir = Path(cache_dir)
    return {
        key: torch.load(cache_dir / f"{key}.pt", map_location="cpu", weights_only=False)
        for key in ("pos_train", "neg_train", "pos_val", "neg_val")
    }


def materialize_mixed_multi_horizon_batch(
    *,
    global_indices: np.ndarray,
    n_pos: int,
    pos_mh: Mapping[str, Any],
    neg_mh: Mapping[str, Any],
    n_bn: int,
    dev: torch.device,
    pin_memory: bool = False,
    transfer_to_device: bool = True,
) -> Dict[str, torch.Tensor]:
    """Materialize `(B, 4, n_bn)` bool item targets + `(B, 8)` customer cycle targets for a mixed batch."""
    idx_np = np.asarray(global_indices, dtype=np.int64)
    b_size = len(idx_np)
    is_neg = idx_np >= n_pos
    pos_sel = np.where(~is_neg)[0]
    neg_sel = np.where(is_neg)[0]
    pos_local = idx_np[pos_sel]
    neg_local = idx_np[neg_sel] - n_pos

    cust_targets = torch.zeros((b_size, NUM_CUST_CYCLE_HORIZONS), dtype=torch.bool)
    cust_valid = torch.zeros((b_size, NUM_CUST_CYCLE_HORIZONS), dtype=torch.bool)
    item_valid = torch.zeros((b_size, NUM_ITEM_FUTURE_HORIZONS), dtype=torch.bool)
    item_targets_np = np.zeros((b_size, NUM_ITEM_FUTURE_HORIZONS, n_bn), dtype=np.bool_)

    def _fill(slot_positions: np.ndarray, local_rows: np.ndarray, src: Mapping[str, Any]) -> None:
        if len(slot_positions) == 0:
            return
        row_t = torch.from_numpy(local_rows.astype(np.int64, copy=False))
        slot_t = torch.from_numpy(slot_positions.astype(np.int64, copy=False))
        cust_targets[slot_t] = src["cust_targets"][row_t]
        cust_valid[slot_t] = src["cust_valid"][row_t]
        item_valid[slot_t] = src["item_valid"][row_t]
        indptr = src["item_csr_indptr"].numpy()
        indices_list = [arr.numpy() for arr in src["item_csr_indices"]]
        for h_i in range(NUM_ITEM_FUTURE_HORIZONS):
            h_indptr = indptr[h_i]
            h_idx = indices_list[h_i]
            starts = h_indptr[local_rows]
            ends = h_indptr[local_rows + 1]
            counts = ends - starts
            total_nnz = int(counts.sum())
            if total_nnz <= 0:
                continue
            nz = counts > 0
            nz_slots = slot_positions[nz]
            nz_starts = starts[nz]
            nz_counts = counts[nz]
            row_ids = np.repeat(nz_slots, nz_counts)
            cum = np.cumsum(nz_counts) - nz_counts
            within = np.arange(total_nnz, dtype=np.int64) - np.repeat(cum, nz_counts)
            gather_idx = np.repeat(nz_starts, nz_counts) + within
            col_ids = h_idx[gather_idx].astype(np.int64, copy=False)
            item_targets_np[row_ids, h_i, col_ids] = True

    _fill(pos_sel, pos_local, pos_mh)
    _fill(neg_sel, neg_local, neg_mh)

    mh_cpu = {
        "mh_cust_targets": cust_targets,
        "mh_cust_valid": cust_valid,
        "mh_item_valid": item_valid,
        "mh_item_targets": torch.from_numpy(item_targets_np),
    }
    if pin_memory and dev.type == "cuda":
        mh_cpu = {k: v.pin_memory() for k, v in mh_cpu.items()}
    if not transfer_to_device:
        return mh_cpu
    return move_multi_horizon_batch_to_device(mh_cpu, dev, non_blocking=bool(pin_memory and dev.type == "cuda"))


def move_multi_horizon_batch_to_device(
    mh_cpu: Mapping[str, torch.Tensor],
    dev: torch.device,
    *,
    non_blocking: bool = True,
) -> Dict[str, torch.Tensor]:
    """Transfer materialized multi-horizon target tensors to `dev`."""
    nb = bool(non_blocking and dev.type == "cuda")
    return {k: v.to(dev, non_blocking=nb) for k, v in mh_cpu.items()}


def iter_paired_pos_neg_indices(
    pos_customer_ids: Sequence[str],
    neg_customer_ids: Sequence[str],
    batch_size: int,
    generator: torch.Generator,
) -> Iterator[np.ndarray]:
    """Yield mixed pos+neg batches while co-locating same-customer (pos, neg) pairs inside batches.

    Preserves 100% exact epoch dataset coverage (zero duplicate rows, zero dropped rows) so
    within-customer pairwise cycle ranking loss sees dense same-customer contrasts every batch.
    """
    n_pos = len(pos_customer_ids)
    n_neg = len(neg_customer_ids)
    if n_pos + n_neg == 0:
        return

    by_cust_pos: Dict[str, List[int]] = defaultdict(list)
    by_cust_neg: Dict[str, List[int]] = defaultdict(list)
    for i, c in enumerate(pos_customer_ids):
        by_cust_pos[str(c)].append(i)
    for j, c in enumerate(neg_customer_ids):
        by_cust_neg[str(c)].append(n_pos + j)

    # Shuffle within each customer deterministically using `generator`
    seed_int = int(torch.randint(0, 2**31 - 1, (1,), generator=generator).item())
    rng = np.random.default_rng(seed_int)

    pairs: List[Tuple[int, int]] = []
    singles: List[int] = []
    all_custs = sorted(set(by_cust_pos.keys()) | set(by_cust_neg.keys()))
    for c in all_custs:
        ps = by_cust_pos.get(c, [])
        ns = by_cust_neg.get(c, [])
        if len(ps) > 1:
            rng.shuffle(ps)
        if len(ns) > 1:
            rng.shuffle(ns)
        k = min(len(ps), len(ns))
        for idx in range(k):
            pairs.append((ps[idx], ns[idx]))
        if len(ps) > k:
            singles.extend(ps[k:])
        if len(ns) > k:
            singles.extend(ns[k:])

    # Shuffle pairs and singles, then pack atomic 2-row units so designated pairs NEVER cross batch boundaries.
    if pairs:
        p_ord = rng.permutation(len(pairs))
        pairs = [pairs[int(k)] for k in p_ord]
    if singles:
        s_ord = rng.permutation(len(singles))
        singles = [singles[int(k)] for k in s_ord]

    b_sz = int(batch_size)
    if b_sz >= 2 and b_sz % 2 == 0:
        # Pair up singles into 2-element blocks so every unit has length 2 -> cutting every even batch_size
        # never splits a designated pair, and every non-final batch has exact size `batch_size`.
        units: List[Tuple[int, int]] = list(pairs)
        n_s_pairs = len(singles) // 2
        for k in range(n_s_pairs):
            units.append((singles[2 * k], singles[2 * k + 1]))
        leftover_single = singles[2 * n_s_pairs :]
        if units:
            u_ord = rng.permutation(len(units))
            ordered: List[int] = []
            for u_idx in u_ord:
                a, b = units[int(u_idx)]
                ordered.append(a)
                ordered.append(b)
            ordered.extend(leftover_single)
        else:
            ordered = list(leftover_single)
        arr = np.asarray(ordered, dtype=np.int64)
        for start in range(0, len(arr), b_sz):
            yield arr[start : start + b_sz]
        return

    # General fallback for odd batch_size (keeps pairs intact whenever b_sz >= 2)
    p_ptr = 0
    s_ptr = 0
    n_pairs = len(pairs)
    n_singles = len(singles)
    cur: List[int] = []
    while p_ptr < n_pairs or s_ptr < n_singles:
        rem_slots = b_sz - len(cur)
        if rem_slots == 0:
            yield np.asarray(cur, dtype=np.int64)
            cur = []
            rem_slots = b_sz
        if rem_slots == 1:
            if s_ptr < n_singles:
                cur.append(singles[s_ptr])
                s_ptr += 1
            elif b_sz >= 2:
                yield np.asarray(cur, dtype=np.int64)
                cur = []
            else:
                a, b = pairs[p_ptr]
                p_ptr += 1
                yield np.asarray([a], dtype=np.int64)
                yield np.asarray([b], dtype=np.int64)
            continue
        rem_p = n_pairs - p_ptr
        rem_s = n_singles - s_ptr
        pick_pair = rem_p > 0 and (rem_s == 0 or float(rng.random()) < (rem_p / float(rem_p + rem_s)))
        if pick_pair:
            a, b = pairs[p_ptr]
            p_ptr += 1
            cur.append(a)
            cur.append(b)
        else:
            cur.append(singles[s_ptr])
            s_ptr += 1
    if cur:
        yield np.asarray(cur, dtype=np.int64)


def customer_cycle_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    customer_group_ids: torch.Tensor,
    *,
    sample_weight: Optional[torch.Tensor] = None,
    bce_weight: float = 0.5,
    pairwise_weight: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """Compute masked multi-horizon customer any-buy BCE + within-customer pairwise cycle ranking loss.

    All operations are strictly branchless and TPU/bf16 safe (float32 accumulation).
    """
    lg = logits.float()
    tgt = targets.float()
    vm = valid_mask.bool()
    # Sanitize invalid/masked slots BEFORE BCE and pairwise subtraction so -inf never creates -inf - (-inf) NaN gradients
    safe_lg = torch.where(vm, lg, torch.zeros_like(lg))
    b_size = lg.size(0)
    w = (
        torch.ones((b_size,), dtype=torch.float32, device=lg.device)
        if sample_weight is None
        else sample_weight.to(device=lg.device, dtype=torch.float32)
    )

    # 1. Right-censoring masked multi-horizon BCE
    bce_raw = F.binary_cross_entropy_with_logits(safe_lg, tgt, reduction="none")
    bce_masked = torch.where(vm, bce_raw, torch.zeros_like(bce_raw))
    w_2d = w[:, None] * vm.float()
    bce_denom = w_2d.sum()
    has_bce = bce_denom > 0.0
    loss_bce = torch.where(has_bce, (w_2d * bce_masked).sum() / torch.where(has_bce, bce_denom, torch.ones_like(bce_denom)), torch.zeros_like(bce_denom))

    # 2. Within-customer pairwise cycle ranking loss: softplus(-(s_i - s_j)) where c_i == c_j, y_i == 1, y_j == 0
    same_c = (customer_group_ids[:, None] == customer_group_ids[None, :]) & (customer_group_ids[:, None] >= 0)
    # Shape: (B, B, H)
    valid_pair = (
        same_c[:, :, None]
        & vm[:, None, :]
        & vm[None, :, :]
        & (targets[:, None, :].bool())
        & (~targets[None, :, :].bool())
    )
    diff = safe_lg[:, None, :] - safe_lg[None, :, :]
    pair_loss_mat = F.softplus(-diff)
    pair_w = (0.5 * (w[:, None] + w[None, :]))[:, :, None] * valid_pair.float()
    pair_denom = pair_w.sum()
    has_pair = pair_denom > 0.0
    loss_pair = torch.where(
        has_pair,
        (pair_w * torch.where(valid_pair, pair_loss_mat, torch.zeros_like(pair_loss_mat))).sum()
        / torch.where(has_pair, pair_denom, torch.ones_like(pair_denom)),
        torch.zeros_like(pair_denom),
    )

    total = float(bce_weight) * loss_bce + float(pairwise_weight) * loss_pair
    return {
        "loss": total,
        "cust_cycle_bce": loss_bce,
        "cust_cycle_pair": loss_pair,
    }


def compute_multi_horizon_item_losses(
    *,
    main_horizon_logits: Optional[torch.Tensor],
    unseen_horizon_logits: Optional[torch.Tensor],
    item_targets: torch.Tensor,
    item_valid: torch.Tensor,
    allowed_bn: torch.Tensor,
    unseen_bn: torch.Tensor,
    first_observed: torch.Tensor,
    horizon_loss_fn: Any,
    unseen_horizon_loss_fn: Optional[Any] = None,
    sample_weight: Optional[torch.Tensor] = None,
    valid_batch_mask: Optional[torch.Tensor] = None,
    separated_main_targets: bool = True,
    unseen_head_weight: float = 1.0,
    esmm_order_future_logits: Optional[torch.Tensor] = None,
    esmm_any_unseen_future_logits: Optional[torch.Tensor] = None,
    esmm_cond_main_horizon_logits: Optional[torch.Tensor] = None,
    esmm_cond_unseen_horizon_logits: Optional[torch.Tensor] = None,
    esmm_horizon_joint_loss_fn: Optional[Any] = None,
    esmm_horizon_order_bce_weight: float | Sequence[float] = 0.0,
    esmm_horizon_unseen_gate_bce_weight: float | Sequence[float] = 0.0,
    esmm_horizon_gate_sample_weight: Optional[torch.Tensor] = None,
    esmm_horizon_order_mean_weights: Optional[Sequence[float]] = None,
    esmm_horizon_unseen_gate_mean_weights: Optional[Sequence[float]] = None,
) -> torch.Tensor:
    """Compute disjoint future-interval item losses (`1_7d, 8_16d, 17_30d, 31_60d`) on Main & Option A heads.

    Strictly applies right-censoring validity mask `item_valid[:, h]` (`q_day + hi < TRAIN_CUTOFF_V2`).
    Supports per-horizon loss modules / weights (passing a length-`n_h` sequence for `horizon_loss_fn`,
    `unseen_horizon_loss_fn`, `esmm_horizon_joint_loss_fn`, or the ESMM gate weights) and stop-gradient-isolated
    Dual-Gate ESMM:
      - `esmm_cond_main_horizon_logits`: supervised strictly on ALL returning real-purchase windows (`pos_h_valid & returning`).
      - `esmm_cond_unseen_horizon_logits`: supervised strictly on unseen-containing purchase windows (`h_valid & has_any_unseen_h`).
      - `esmm_order_future_logits` / `esmm_any_unseen_future_logits` + joint calibration (`main_horizon_logits` &
        `unseen_horizon_logits` with detached conditional logits): supervised across all uncensored windows,
        updating ONLY `esmm_order_head` with zero negative-window gradient flowing into Main or Option A.
    """
    dev = item_targets.device
    b_size = item_targets.size(0)
    w_base = (
        torch.ones((b_size,), dtype=torch.float32, device=dev)
        if sample_weight is None
        else sample_weight.to(device=dev, dtype=torch.float32)
    )
    if valid_batch_mask is not None:
        w_base = torch.where(valid_batch_mask.bool(), w_base, torch.zeros_like(w_base))
    w_gate_h = (
        w_base
        if esmm_horizon_gate_sample_weight is None
        else esmm_horizon_gate_sample_weight.to(device=dev, dtype=torch.float32)
    )
    if valid_batch_mask is not None and esmm_horizon_gate_sample_weight is not None:
        w_gate_h = torch.where(valid_batch_mask.bool(), w_gate_h, torch.zeros_like(w_gate_h))
    zeros_w = torch.zeros_like(w_base)
    returning = ~first_observed.bool()
    allowed = allowed_bn.bool()
    unseen = unseen_bn.bool()

    total = torch.zeros((), dtype=torch.float32, device=dev)
    n_h = item_targets.size(1)
    use_esmm = esmm_order_future_logits is not None

    def _pick_fn(fn_or_seq: Any, idx: int) -> Any:
        if isinstance(fn_or_seq, (list, tuple)):
            return fn_or_seq[idx]
        return fn_or_seq

    def _pick_w(w_or_seq: float | Sequence[float], idx: int) -> float:
        if isinstance(w_or_seq, (list, tuple)):
            return float(w_or_seq[idx])
        return float(w_or_seq)

    for h_i in range(n_h):
        h_valid = item_valid[:, h_i].bool()
        if valid_batch_mask is not None:
            h_valid = h_valid & valid_batch_mask.bool()
        tgt_h = item_targets[:, h_i, :].bool()
        has_any_buy_h = (tgt_h & allowed).any(dim=-1)
        h_fn = _pick_fn(horizon_loss_fn, h_i)
        h_unseen_fn = h_fn if unseen_horizon_loss_fn is None else _pick_fn(unseen_horizon_loss_fn, h_i)
        h_joint_fn = None if esmm_horizon_joint_loss_fn is None else _pick_fn(esmm_horizon_joint_loss_fn, h_i)
        w_ord_h = _pick_w(esmm_horizon_order_bce_weight, h_i)
        w_un_gate_h = _pick_w(esmm_horizon_unseen_gate_bce_weight, h_i)

        if use_esmm:
            has_any_unseen_h = (tgt_h & unseen & allowed).any(dim=-1)
            has_seen = ((~unseen) & allowed).any(dim=-1)
            # 1. Exact discrete gate BCE (trains ONLY esmm_order_head):
            #    p_order across ALL uncensored rows; p_any_unseen on real-purchase windows with seen pool
            #    (matching `combine_esmm_unseen_logits` 1:1 where `~has_seen` forces `p_any_unseen = 1.0`).
            if w_ord_h > 0.0:
                exp_ord_mw = (
                    float(esmm_horizon_order_mean_weights[h_i])
                    if esmm_horizon_order_mean_weights is not None
                    else None
                )
                total = total + w_ord_h * esmm_order_bce_loss(
                    esmm_order_future_logits[:, h_i].float(),
                    has_any_buy_h.float(),
                    h_valid,
                    w_gate_h,
                    expected_mean_weight=exp_ord_mw,
                )
            if esmm_any_unseen_future_logits is not None and w_un_gate_h > 0.0:
                exp_un_mw = (
                    float(esmm_horizon_unseen_gate_mean_weights[h_i])
                    if esmm_horizon_unseen_gate_mean_weights is not None
                    else None
                )
                total = total + w_un_gate_h * esmm_order_bce_loss(
                    esmm_any_unseen_future_logits[:, h_i].float(),
                    has_any_unseen_h.float(),
                    h_valid & has_any_buy_h & has_seen,
                    w_gate_h,
                    expected_mean_weight=exp_un_mw,
                )

            # 2. Pure conditional ranking (BCE + RCR):
            #    Main strictly on ALL returning real-purchase windows over seen eligible items (`allowed & ~unseen`)
            #    so ~1,100 discarded unseen logits never pollute Main's RCR denominator; Option A on unseen-purchase windows.
            pos_h_valid = h_valid & has_any_buy_h
            if esmm_cond_main_horizon_logits is not None:
                if separated_main_targets:
                    active_m = pos_h_valid & returning
                    mask_m = (
                        allowed & (~unseen) & active_m[:, None]
                        if esmm_cond_unseen_horizon_logits is not None
                        else allowed & (~(tgt_h & unseen)) & active_m[:, None]
                    )
                    y_m = (tgt_h & (~unseen)).float() * mask_m.float()
                    w_m = torch.where(active_m, w_base, zeros_w)
                else:
                    mask_m = allowed & pos_h_valid[:, None]
                    y_m = tgt_h.float() * mask_m.float()
                    w_m = torch.where(pos_h_valid, w_base, zeros_w)
                lg_cm = esmm_cond_main_horizon_logits[:, :, h_i].float()
                total = total + h_fn(lg_cm, y_m, candidate_mask=mask_m, sample_weight=w_m)["loss"]

            if esmm_cond_unseen_horizon_logits is not None:
                unseen_m = unseen & allowed
                y_u = (tgt_h & unseen_m).float()
                unseen_h_valid = h_valid & has_any_unseen_h
                mask_u = unseen_m & unseen_h_valid[:, None]
                w_u = torch.where(unseen_h_valid, w_base, zeros_w)
                lg_cu = esmm_cond_unseen_horizon_logits[:, :, h_i].float()
                total = total + float(unseen_head_weight) * h_unseen_fn(
                    lg_cu, y_u * mask_u.float(), candidate_mask=mask_u, sample_weight=w_u
                )["loss"]

            # 3. End-to-end joint calibration BCE across ALL uncensored rows (pos + neg).
            #    Because `main_horizon_logits` and `unseen_horizon_logits` detach conditional logits in
            #    `Wave2BE2ERanker.forward()`, gradients flow ONLY into `esmm_order_head` (zero distortion).
            #    Under separated targets, restrict `L_joint_main` strictly to returning rows (`h_valid & returning`)
            #    and seen eligible items (`allowed & (~unseen)`) so unbought unseen items and cold-start negatives
            #    never create phantom negative buys pulling `p_order` down (C1 & C2 fixes).
            if h_joint_fn is not None:
                if main_horizon_logits is not None:
                    if separated_main_targets:
                        active_jm = h_valid & returning
                        mask_jm = allowed & (~unseen) & active_jm[:, None]
                        y_jm = (tgt_h & (~unseen)).float() * mask_jm.float()
                        w_jm = torch.where(active_jm, w_gate_h, zeros_w)
                    else:
                        mask_jm = allowed & h_valid[:, None]
                        y_jm = tgt_h.float() * mask_jm.float()
                        w_jm = torch.where(h_valid, w_gate_h, zeros_w)
                    lg_jm = main_horizon_logits[:, :, h_i].float()
                    total = total + h_joint_fn(
                        lg_jm, y_jm, candidate_mask=mask_jm, sample_weight=w_jm
                    )["loss"]
                if unseen_horizon_logits is not None:
                    unseen_m = unseen & allowed
                    y_ju = (tgt_h & unseen_m).float()
                    mask_ju = unseen_m & h_valid[:, None]
                    w_ju = torch.where(h_valid, w_gate_h, zeros_w)
                    lg_ju = unseen_horizon_logits[:, :, h_i].float()
                    total = total + float(unseen_head_weight) * h_joint_fn(
                        lg_ju, y_ju * mask_ju.float(), candidate_mask=mask_ju, sample_weight=w_ju
                    )["loss"]
            continue

        if main_horizon_logits is not None:
            if separated_main_targets:
                active_m = h_valid & returning
                mask_m = allowed & (~(tgt_h & unseen)) & active_m[:, None]
                y_m = (tgt_h & (~unseen)).float() * mask_m.float()
                w_m = torch.where(active_m, w_base, zeros_w)
            else:
                mask_m = allowed & h_valid[:, None]
                y_m = tgt_h.float() * mask_m.float()
                w_m = torch.where(h_valid, w_base, zeros_w)
            lg_m = main_horizon_logits[:, :, h_i].float()
            total = total + h_fn(lg_m, y_m, candidate_mask=mask_m, sample_weight=w_m)["loss"]

        if unseen_horizon_logits is not None:
            unseen_m = unseen & allowed
            y_u = (tgt_h & unseen_m).float()
            # Supervise Option A on rows with unseen future hits OR valid uncensored rows with zero hits
            mask_u = unseen_m & h_valid[:, None]
            w_u = torch.where(h_valid, w_base, zeros_w)
            lg_u = unseen_horizon_logits[:, :, h_i].float()
            total = total + float(unseen_head_weight) * h_unseen_fn(
                lg_u, y_u * mask_u.float(), candidate_mask=mask_u, sample_weight=w_u
            )["loss"]

    return total


class MultiHorizonItemAccumulator:
    """Streaming, low-memory, vectorized accumulator for the 4 disjoint future item horizons (`1_7d..31_60d`).

    Can be fed directly from a single-pass validation loop (avoiding a duplicate 33k-row GPU forward pass)
    or standalone from `evaluate_multi_horizon_item_validation`. Produces exact identical metrics.
    """

    def __init__(self) -> None:
        n_h = NUM_ITEM_FUTURE_HORIZONS
        self.n_h = n_h
        self.bce_sum = np.zeros(n_h, dtype=np.float64)
        self.brier_sum = np.zeros(n_h, dtype=np.float64)
        self.n_items = np.zeros(n_h, dtype=np.int64)
        self.pos_prob_sum = np.zeros(n_h, dtype=np.float64)
        self.pos_cnt = np.zeros(n_h, dtype=np.int64)
        self.neg_prob_sum = np.zeros(n_h, dtype=np.float64)
        self.neg_bce_sum = np.zeros(n_h, dtype=np.float64)
        self.neg_cnt = np.zeros(n_h, dtype=np.int64)
        self.neg_cfp50 = np.zeros(n_h, dtype=np.int64)
        self.neg_cfp80 = np.zeros(n_h, dtype=np.int64)
        self.rec10_sum = np.zeros(n_h, dtype=np.float64)
        self.ndcg10_sum = np.zeros(n_h, dtype=np.float64)
        self.rank_cnt = np.zeros(n_h, dtype=np.int64)
        self._dcg_disc = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))
        self._idcg_lut = np.concatenate([[0.0], np.cumsum(self._dcg_disc)])
        self._date_y_chunks: List[List[np.ndarray]] = [[] for _ in range(n_h)]
        self._date_s_chunks: List[List[np.ndarray]] = [[] for _ in range(n_h)]
        self._date_maxp_pos_chunks: List[List[np.ndarray]] = [[] for _ in range(n_h)]
        self._date_maxp_neg_chunks: List[List[np.ndarray]] = [[] for _ in range(n_h)]
        self._unbought_maxp_chunks: List[List[np.ndarray]] = [[] for _ in range(n_h)]
        self._pos_win_unbought_maxp_chunks: List[List[np.ndarray]] = [[] for _ in range(n_h)]
        self.has_logits = False

    @torch.no_grad()
    def update(
        self,
        *,
        mh_main: Optional[torch.Tensor],
        mh_unseen: Optional[torch.Tensor],
        allowed_bn: torch.Tensor,
        unseen_bn: torch.Tensor,
        mh_item_targets: torch.Tensor,
        mh_item_valid: torch.Tensor,
    ) -> None:
        if mh_main is None:
            return
        self.has_logits = True
        # Always run streaming evaluation reductions on CPU in float64 to avoid:
        #   - 1,000+ dynamic boolean-indexing XLA recompiles on TPU (`routed[hv]`, `lg_h[has_any]`)
        #   - slow FP64 emulation/stalls on NVIDIA L4 (`acc_dtype=float64`)
        mh_main_cpu = mh_main.detach().float().cpu()
        mh_unseen_cpu = mh_unseen.detach().float().cpu() if mh_unseen is not None else None
        allowed = allowed_bn.detach().bool().cpu()
        unseen_m = unseen_bn.detach().bool().cpu().unsqueeze(-1)
        mh_targets_cpu = mh_item_targets.detach().bool().cpu()
        mh_valid_cpu = mh_item_valid.detach().bool().cpu()

        routed = torch.where(unseen_m, mh_unseen_cpu, mh_main_cpu) if mh_unseen_cpu is not None else mh_main_cpu
        valid_any = mh_valid_cpu.any(dim=0).tolist()

        for h_i in range(self.n_h):
            if not valid_any[h_i]:
                continue
            hv = mh_valid_cpu[:, h_i]
            lg_h = routed[hv, :, h_i]
            alw_h = allowed[hv]
            tgt_h = mh_targets_cpu[hv, h_i, :] & alw_h

            safe_lg = torch.where(alw_h, lg_h, torch.zeros_like(lg_h))
            probs = torch.sigmoid(safe_lg)
            tgt_f = tgt_h.float()
            bce = F.binary_cross_entropy_with_logits(safe_lg, tgt_f, reduction="none")
            brier = (probs - tgt_f).pow(2)

            acc_dtype = torch.float64
            alw_f = alw_h.to(acc_dtype)
            pos_f = (tgt_h & alw_h).to(acc_dtype)
            neg_m = (~tgt_h) & alw_h
            neg_f = neg_m.to(acc_dtype)
            probs_acc = probs.to(acc_dtype)
            bce_acc = bce.to(acc_dtype)

            scalars = torch.stack(
                [
                    (bce_acc * alw_f).sum(),
                    (brier.to(acc_dtype) * alw_f).sum(),
                    alw_f.sum(),
                    (probs_acc * pos_f).sum(),
                    pos_f.sum(),
                    (probs_acc * neg_f).sum(),
                    (bce_acc * neg_f).sum(),
                    neg_f.sum(),
                    ((probs >= 0.5) & neg_m).sum().to(acc_dtype),
                    ((probs >= 0.8) & neg_m).sum().to(acc_dtype),
                ]
            ).numpy()
            self.bce_sum[h_i] += float(scalars[0])
            self.brier_sum[h_i] += float(scalars[1])
            self.n_items[h_i] += int(round(scalars[2]))
            self.pos_prob_sum[h_i] += float(scalars[3])
            self.pos_cnt[h_i] += int(round(scalars[4]))
            self.neg_prob_sum[h_i] += float(scalars[5])
            self.neg_bce_sum[h_i] += float(scalars[6])
            self.neg_cnt[h_i] += int(round(scalars[7]))
            self.neg_cfp50[h_i] += int(round(scalars[8]))
            self.neg_cfp80[h_i] += int(round(scalars[9]))

            has_elig_row = alw_h.any(dim=-1)
            has_any = tgt_h.any(dim=-1) & has_elig_row
            has_unb = neg_m.any(dim=-1) & has_elig_row
            unb_mp = torch.where(neg_m, probs, torch.full_like(probs, -1.0)).max(dim=-1).values
            s_vec = torch.where(alw_h, F.softplus(safe_lg), torch.zeros_like(safe_lg)).sum(dim=-1)
            max_p = torch.where(alw_h, probs, torch.zeros_like(probs)).max(dim=-1).values

            # Move compact 1D per-row summaries to CPU in one batch
            has_elig_np = has_elig_row.cpu().numpy()
            has_any_np = has_any.cpu().numpy()
            has_unb_np = has_unb.cpu().numpy()
            unb_mp_np = unb_mp.cpu().numpy().astype(np.float64, copy=False)
            s_vec_np = s_vec.cpu().numpy().astype(np.float64, copy=False)
            max_p_np = max_p.cpu().numpy().astype(np.float64, copy=False)

            if bool(has_unb_np.any()):
                self._unbought_maxp_chunks[h_i].append(unb_mp_np[has_unb_np])
            pos_has_unb_np = has_unb_np & has_any_np
            if bool(pos_has_unb_np.any()):
                self._pos_win_unbought_maxp_chunks[h_i].append(unb_mp_np[pos_has_unb_np])

            if bool(has_any_np.any()):
                k_eff = min(10, lg_h.size(1))
                ranked_lg = torch.where(alw_h[has_any], lg_h[has_any], torch.full_like(lg_h[has_any], -torch.inf))
                top_idx = torch.topk(ranked_lg, k=k_eff, dim=-1).indices
                tgt_pos_rows = tgt_h[has_any]
                hits_top = tgt_pos_rows.gather(1, top_idx).cpu().numpy().astype(np.float64)
                n_rel = tgt_pos_rows.sum(dim=-1).cpu().numpy().astype(np.int64)
                self.rec10_sum[h_i] += float((hits_top.sum(axis=1) / np.maximum(n_rel, 1)).sum())
                dcg = (hits_top * self._dcg_disc[:k_eff][None, :]).sum(axis=1)
                idcg = self._idcg_lut[np.minimum(n_rel, k_eff)]
                self.ndcg10_sum[h_i] += float((dcg / np.maximum(idcg, 1e-12)).sum())
                self.rank_cnt[h_i] += int(len(n_rel))

            if bool(has_elig_np.any()):
                y_elig = has_any_np[has_elig_np]
                self._date_y_chunks[h_i].append(y_elig.astype(np.int32))
                self._date_s_chunks[h_i].append(s_vec_np[has_elig_np])
                mp_elig = max_p_np[has_elig_np]
                if bool(y_elig.any()):
                    self._date_maxp_pos_chunks[h_i].append(mp_elig[y_elig])
                if bool((~y_elig).any()):
                    self._date_maxp_neg_chunks[h_i].append(mp_elig[~y_elig])

    def finalize(self) -> Dict[str, Any]:
        from .confident_metrics import _safe_auc

        if not self.has_logits:
            return {}
        out: Dict[str, Any] = {}
        for h_i, h_name in enumerate(ITEM_FUTURE_HORIZON_NAMES):
            lo, hi = ITEM_FUTURE_HORIZON_BOUNDS[h_i]
            ys = np.concatenate(self._date_y_chunks[h_i]) if self._date_y_chunks[h_i] else np.empty(0, dtype=np.int32)
            ss = np.concatenate(self._date_s_chunks[h_i]) if self._date_s_chunks[h_i] else np.empty(0, dtype=np.float64)
            unb_arr = (
                np.concatenate(self._unbought_maxp_chunks[h_i])
                if self._unbought_maxp_chunks[h_i]
                else np.empty(0, dtype=np.float64)
            )
            pos_unb_arr = (
                np.concatenate(self._pos_win_unbought_maxp_chunks[h_i])
                if self._pos_win_unbought_maxp_chunks[h_i]
                else np.empty(0, dtype=np.float64)
            )
            mp_pos_arr = (
                np.concatenate(self._date_maxp_pos_chunks[h_i])
                if self._date_maxp_pos_chunks[h_i]
                else np.empty(0, dtype=np.float64)
            )
            mp_neg_arr = (
                np.concatenate(self._date_maxp_neg_chunks[h_i])
                if self._date_maxp_neg_chunks[h_i]
                else np.empty(0, dtype=np.float64)
            )
            out[h_name] = {
                "window_days": [lo, hi],
                "eligible_target_denominator": "query_day_eligible_items_only",
                "valid_dates": int(len(ys)),
                "window_buy_queries": int(self.rank_cnt[h_i]),
                "date_any_buy_rate": float(ys.mean()) if len(ys) > 0 else None,
                "window_recall@10": float(self.rec10_sum[h_i] / self.rank_cnt[h_i]) if self.rank_cnt[h_i] > 0 else None,
                "window_ndcg@10": float(self.ndcg10_sum[h_i] / self.rank_cnt[h_i]) if self.rank_cnt[h_i] > 0 else None,
                "bce_all": float(self.bce_sum[h_i] / max(self.n_items[h_i], 1)) if self.n_items[h_i] > 0 else None,
                "brier_all": float(self.brier_sum[h_i] / max(self.n_items[h_i], 1)) if self.n_items[h_i] > 0 else None,
                "mean_prob_bought_item": float(self.pos_prob_sum[h_i] / self.pos_cnt[h_i]) if self.pos_cnt[h_i] > 0 else None,
                "mean_prob_unbought_item": float(self.neg_prob_sum[h_i] / self.neg_cnt[h_i]) if self.neg_cnt[h_i] > 0 else None,
                "unbought_bce_mean": float(self.neg_bce_sum[h_i] / self.neg_cnt[h_i]) if self.neg_cnt[h_i] > 0 else None,
                "unbought_valid_dates": int(len(unb_arr)),
                "unbought_max_prob_mean": float(unb_arr.mean()) if len(unb_arr) > 0 else None,
                "unbought_max_prob_p95": float(np.percentile(unb_arr, 95)) if len(unb_arr) > 0 else None,
                "unbought_max_prob_max": float(unb_arr.max()) if len(unb_arr) > 0 else None,
                "pos_window_unbought_valid_dates": int(len(pos_unb_arr)),
                "pos_window_unbought_max_prob_mean": float(pos_unb_arr.mean()) if len(pos_unb_arr) > 0 else None,
                "pos_window_unbought_max_prob_p95": float(np.percentile(pos_unb_arr, 95)) if len(pos_unb_arr) > 0 else None,
                "pos_window_unbought_max_prob_max": float(pos_unb_arr.max()) if len(pos_unb_arr) > 0 else None,
                "unbought_fp_rate@0.5": float((unb_arr >= 0.5).mean()) if len(unb_arr) > 0 else None,
                "unbought_fp_rate@0.8": float((unb_arr >= 0.8).mean()) if len(unb_arr) > 0 else None,
                "unbought_cfp_count@0.5": int(self.neg_cfp50[h_i]),
                "unbought_cfp_count@0.8": int(self.neg_cfp80[h_i]),
                "bought_item_count": int(self.pos_cnt[h_i]),
                "mean_max_prob_buy_window": float(mp_pos_arr.mean()) if len(mp_pos_arr) > 0 else None,
                "mean_max_prob_empty_window": float(mp_neg_arr.mean()) if len(mp_neg_arr) > 0 else None,
                "window_any_buy_roc_auc": _safe_auc(ys, ss)[0] if len(ys) > 0 else None,
            }
        return out


@torch.no_grad()
def evaluate_multi_horizon_item_validation(
    model: Any,
    *,
    va_pos_meta: Mapping[str, Any],
    va_neg_meta: Mapping[str, Any],
    va_pos_cand38_mm: Any,
    va_pos_extra5_mm: Any,
    va_neg_cand38_mm: Any,
    va_neg_extra5_mm: Any,
    va_pos_mh: Mapping[str, Any],
    va_neg_mh: Mapping[str, Any],
    prod_inputs_dev: Mapping[str, Any],
    dev: torch.device,
    batch_size: int = 128,
    va_pos_item_timing2_mm: Optional[Any] = None,
    va_neg_item_timing2_mm: Optional[Any] = None,
    va_pos_cust_timing4: Optional[torch.Tensor] = None,
    va_pos_item_last10_mm: Optional[Any] = None,
    va_neg_item_last10_mm: Optional[Any] = None,
    va_pos_cust_extra3: Optional[torch.Tensor] = None,
    va_neg_cust_extra3: Optional[torch.Tensor] = None,
    include_due_delta_features: bool = True,
    use_replenishment_timing_43: bool = True,
    use_repeat_rich_44: bool = False,
    product_prior_median_gap_days: Optional[np.ndarray] = None,
    product_prior_std_gap_days: Optional[np.ndarray] = None,
    fallback_cust_median_gap_days: float = 30.0,
    fallback_cust_std_gap_days: float = 15.0,
    amp: bool = False,
    eval_batch_size: Optional[int] = None,
    va_pos_span: Optional[Mapping[str, Any]] = None,
    va_neg_span: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Stream-evaluate the 4 inference-kept disjoint future item horizon heads (`1_7d..31_60d`) with <5 MB RAM."""
    from .config import STAGE2_BATCH_SIZE
    from .negative_dates import build_mixed_wave2_batch
    from .span_replenishment import materialize_mixed_span_batch
    from .wave2_utils import is_tpu_device, supports_native_bf16, tpu_mark_step, wave2_autocast_context

    if int(getattr(model, "num_item_future_horizons", 0)) <= 0 and getattr(model, "item_horizon_head", None) is None:
        return {}

    model.eval()
    use_bf16 = bool(amp and supports_native_bf16(dev))
    on_cuda = dev.type == "cuda"
    on_tpu = is_tpu_device(dev)
    with wave2_autocast_context(dev, use_bf16):
        v_bn = model.precompute_product_vectors(prod_inputs_dev)
    if on_tpu:
        tpu_mark_step(dev)
    use_span_repl = bool(getattr(model, "span_replenishment_enabled", False))
    if eval_batch_size is not None:
        eval_bs = max(1, int(eval_batch_size))
    elif (on_cuda or on_tpu) and int(batch_size) >= STAGE2_BATCH_SIZE:
        eval_bs = max(int(batch_size), 512)
    else:
        eval_bs = max(1, int(batch_size))
    if use_span_repl:
        eval_bs = min(eval_bs, 128)
    n_pos = len(va_pos_meta["customer_ids"])
    n_neg = len(va_neg_meta["customer_ids"])
    n_tot = n_pos + n_neg
    n_bn = int(va_pos_meta["allowed_bn"].shape[1])

    acc = MultiHorizonItemAccumulator()
    all_idx = np.arange(n_tot, dtype=np.int64)
    cpu_dev = torch.device("cpu")
    for start in range(0, n_tot, eval_bs):
        idx = all_idx[start : start + eval_bs]
        inp, meta_b = build_mixed_wave2_batch(
            global_indices=idx,
            pos_meta=va_pos_meta,
            neg_meta=va_neg_meta,
            pos_cand38_mm=va_pos_cand38_mm,
            pos_extra5_mm=va_pos_extra5_mm,
            neg_cand38_mm=va_neg_cand38_mm,
            neg_extra5_mm=va_neg_extra5_mm,
            dev=dev,
            pos_item_timing2_mm=va_pos_item_timing2_mm,
            neg_item_timing2_mm=va_neg_item_timing2_mm,
            pos_cust_timing4=va_pos_cust_timing4,
            pos_item_last10_mm=va_pos_item_last10_mm,
            neg_item_last10_mm=va_neg_item_last10_mm,
            pos_cust_extra3=va_pos_cust_extra3,
            neg_cust_extra3=va_neg_cust_extra3,
            include_due_delta_features=include_due_delta_features,
            use_replenishment_timing_43=use_replenishment_timing_43,
            use_repeat_rich_44=use_repeat_rich_44,
            product_prior_median_gap_days=product_prior_median_gap_days,
            product_prior_std_gap_days=product_prior_std_gap_days,
            fallback_cust_median_gap_days=fallback_cust_median_gap_days,
            fallback_cust_std_gap_days=fallback_cust_std_gap_days,
            pin_memory=on_cuda,
            cand_dtype=(np.float16 if (on_cuda or on_tpu) else None),
        )
        mh_b = materialize_mixed_multi_horizon_batch(
            global_indices=idx,
            n_pos=n_pos,
            pos_mh=va_pos_mh,
            neg_mh=va_neg_mh,
            n_bn=n_bn,
            dev=cpu_dev,
            pin_memory=False,
        )
        if use_span_repl and va_pos_span is not None and va_neg_span is not None:
            span_b = materialize_mixed_span_batch(
                global_indices=idx,
                n_pos=n_pos,
                pos_span=va_pos_span,
                neg_span=va_neg_span,
                n_bn=n_bn,
                dev=dev,
                pin_memory=on_cuda,
            )
            inp["cust_span_feats"] = span_b["cust_span_feats"]
            inp["item_repl_params"] = span_b["item_repl_params"]
        with wave2_autocast_context(dev, use_bf16):
            res = model(**inp, precomputed_v_bn=v_bn, return_aux=False)
        if on_tpu:
            tpu_mark_step(dev)
        if res["item_horizon_logits"] is None:
            return {}
        acc.update(
            mh_main=res["item_horizon_logits"],
            mh_unseen=res["unseen_item_horizon_logits"],
            allowed_bn=meta_b["allowed_bn"],
            unseen_bn=meta_b["unseen_bn"],
            mh_item_targets=mh_b["mh_item_targets"],
            mh_item_valid=mh_b["mh_item_valid"],
        )
    return acc.finalize()
