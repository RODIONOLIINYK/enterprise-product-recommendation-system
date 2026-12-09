"""G4 (RTX PRO 6000 Blackwell) & A100 (40/80 GB) CUDA training/validation acceleration for `v2_full`.

All optimizations are strictly mathematically faithful (zero change to batch size, RNG order,
loss definitions, precision boundaries, checkpoint schemas, or `run_identity`):
  1. Hardware profiling & backend tuning (`get_cuda_gpu_profile`, `configure_cuda_backend`):
     TF32, cuDNN benchmark, Flash/Mem-Efficient/cuDNN SDPA, and VRAM-aware 5-span eval batch caps
     (`1024` on >=70 GiB G4/A100-80GB, `512` on >=36 GiB A100-40GB, `128` on <36 GiB L4/TPU).
  2. Auto-adaptive GPU-resident dataset staging (`GPUResidentTrainStore`, `GPUResidentValSplit`):
     - `full` (auto on G4 96 GB & A100 80 GB): streams `(N_tot, C, F_cand)` FP16 + all metadata +
       CSR span/MH tables into GPU VRAM ONCE (in 2048-row chunks -> zero host RAM spike),
       eliminating ~28.5 GB/epoch of CPU gathers, `cudaHostAlloc`, and PCIe traffic.
     - `meta` (auto on A100 40 GB): stages all ~2.2 GB metadata + CSR params on GPU, while
       streaming `cand_fp16` through a reusable pre-allocated pinned ring buffer (zero per-step
       `cudaHostAlloc`/`cudaFreeHost` driver locks) overlapped on a dedicated CUDA H2D copy stream.
     - `val` store (auto on A100 40/80 GB & G4 96 GB): stages `va_pos`/`va_neg` (~3.4 GB) ONCE on
       GPU and reuses across all epochs + final checkpoint evaluations with zero per-batch `.cpu()` stalls.
  3. Zero-sync CSR scatter helper (`build_csr_scatter_indices_cpu` / `scatter_span_csr_on_device` /
     `scatter_mh_csr_on_device`): transfers only ~18-24 KB of sparse indices per step instead of
     ~1.8 MB of dense buffers, with zero GPU->CPU synchronization.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
import threading
import time
from typing import Any, Callable, Deque, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from .extra_features import (
    NUM_CAND_42_FEATURES,
    NUM_CUST_7_FEATURES,
    assemble_cand_42,
    prune_cust_7,
)
from .multi_horizon import NUM_CUST_CYCLE_HORIZONS, NUM_ITEM_FUTURE_HORIZONS
from .negative_dates import (
    NUM_CAND_43_FEATURES,
    NUM_CUST_8_FEATURES,
    append_item_due_delta_feature,
    build_cust_8_with_due_delta,
)
from .replenishment_timing import (
    NUM_CAND_43_TIMING_FEATURES,
    NUM_CAND_44_FEATURES,
    NUM_CUST_11_TIMING_FEATURES,
    NUM_CUST_14_TIMING_FEATURES,
    assemble_cand_43_timing,
    assemble_cand_44_repeat_rich,
    build_cust_11_timing_features,
    build_cust_14_timing_features,
    fallback_cust_extra_3_from_inputs,
    fallback_cust_timing_4_from_sequence,
    fallback_item_last10_from_sequence,
    fallback_item_timing_2_from_cand42,
)
from .span_replenishment import ITEM_REPL_PARAM_DIM, NUM_CUST_SPAN_FEATURES, NUM_SPANS_5

_GIB = float(1024**3)
# Conservative headroom reserved for model parameters, gradients, optimizer states, compiled Inductor
# workspaces, and 5-span BF16 activations on B=128 training + eval_bs=512/1024 validation.
_FULL_TRAIN_HEADROOM_BYTES = int(18.0 * _GIB)
_META_TRAIN_HEADROOM_BYTES = int(14.0 * _GIB)
_VAL_STORE_HEADROOM_BYTES = int(12.0 * _GIB)


@dataclass(frozen=True)
class CudaGpuProfile:
    is_cuda: bool
    name: str
    total_vram_gib: float
    free_vram_gib: float
    sm_major: int
    sm_minor: int
    recommended_5span_eval_cap: int


def get_cuda_gpu_profile(dev: torch.device) -> CudaGpuProfile:
    """Return GPU hardware & VRAM profile for adaptive G4/A100/L4 tuning."""
    if dev.type != "cuda" or not torch.cuda.is_available():
        return CudaGpuProfile(
            is_cuda=False,
            name=str(dev),
            total_vram_gib=0.0,
            free_vram_gib=0.0,
            sm_major=0,
            sm_minor=0,
            recommended_5span_eval_cap=128,
        )
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    total_b = int(props.total_memory)
    try:
        free_b, _ = torch.cuda.mem_get_info(idx)
    except Exception:
        free_b = total_b
    total_gib = total_b / _GIB
    free_gib = free_b / _GIB
    if total_gib >= 70.0:
        cap = 1024
    elif total_gib >= 36.0:
        cap = 512
    else:
        cap = 128
    return CudaGpuProfile(
        is_cuda=True,
        name=str(props.name),
        total_vram_gib=total_gib,
        free_vram_gib=free_gib,
        sm_major=int(props.major),
        sm_minor=int(props.minor),
        recommended_5span_eval_cap=cap,
    )


def resolve_5span_eval_cap(dev: torch.device, *, total_vram_gib: Optional[float] = None) -> int:
    """Compute safe max evaluation batch size for 5-span PerSpanFiLM models by VRAM tier."""
    if dev.type != "cuda":
        return 128
    gib = get_cuda_gpu_profile(dev).total_vram_gib if total_vram_gib is None else float(total_vram_gib)
    if gib >= 70.0:
        return 1024
    if gib >= 36.0:
        return 512
    return 128


def configure_cuda_backend(dev: torch.device) -> None:
    """Enable TF32, cuDNN autotuning, and fast SDPA kernels for Ampere (A100) & Blackwell (G4)."""
    if dev.type != "cuda":
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    for fn_name in ("enable_flash_sdp", "enable_mem_efficient_sdp", "enable_cudnn_sdp"):
        fn = getattr(torch.backends.cuda, fn_name, None)
        if callable(fn):
            try:
                fn(True)
            except Exception:
                pass


def resolve_cand_and_cust_dims(
    *,
    include_due_delta_features: bool,
    use_replenishment_timing_43: bool,
    use_repeat_rich_44: bool,
) -> Tuple[int, int]:
    if include_due_delta_features and use_repeat_rich_44:
        return NUM_CAND_44_FEATURES, NUM_CUST_14_TIMING_FEATURES
    if include_due_delta_features and use_replenishment_timing_43:
        return NUM_CAND_43_TIMING_FEATURES, NUM_CUST_11_TIMING_FEATURES
    if include_due_delta_features:
        return NUM_CAND_43_FEATURES, NUM_CUST_8_FEATURES
    return NUM_CAND_42_FEATURES, NUM_CUST_7_FEATURES


def assemble_cand_chunk_into_buf(
    out_buf: np.ndarray,
    *,
    s0: int,
    s1: int,
    split_meta: Mapping[str, Any],
    cand38_mm: np.ndarray,
    extra5_mm: np.ndarray,
    item_timing2_mm: Optional[np.ndarray],
    item_last10_mm: Optional[np.ndarray],
    include_due_delta_features: bool,
    use_replenishment_timing_43: bool,
    use_repeat_rich_44: bool,
    product_prior_median_gap_days: Optional[np.ndarray],
    product_prior_std_gap_days: Optional[np.ndarray],
    fallback_cust_median_gap_days: float,
    fallback_cust_std_gap_days: float,
    item_dd_out: Optional[np.ndarray] = None,
) -> None:
    """Assemble contiguous slice `[s0:s1]` into `out_buf[:s1-s0]` (fp16 or fp32) with minimal temporaries."""
    n_chunk = s1 - s0
    if n_chunk <= 0:
        return
    n_bn = int(out_buf.shape[1])
    dst = out_buf[:n_chunk]
    fast_path = bool(
        include_due_delta_features
        and (use_replenishment_timing_43 or use_repeat_rich_44)
        and item_timing2_mm is not None
        and (not use_repeat_rich_44 or item_last10_mm is not None)
    )
    if fast_path:
        assert item_timing2_mm is not None
        c38_s = cand38_mm[s0:s1]
        e5_s = extra5_mm[s0:s1]
        it2_s = item_timing2_mm[s0:s1]
        dst[..., :22] = c38_s[..., :22]
        dst[..., 22:37] = c38_s[..., 23:]
        dst[..., 37:42] = e5_s
        dst[..., 4] = it2_s[..., 0]
        dst[..., 42] = it2_s[..., 1]
        if item_dd_out is not None:
            item_dd_out[s0:s1] = it2_s[..., 0].astype(np.float16, copy=False)
        if use_repeat_rich_44:
            assert item_last10_mm is not None
            l10_s = item_last10_mm[s0:s1]
            if l10_s.ndim == 3 and l10_s.shape[-1] == 1:
                l10_s = l10_s[..., 0]
            dst[..., 43] = np.clip(l10_s, 0.0, 1.0)
        return

    c42 = assemble_cand_42(cand38_mm[s0:s1], extra5_mm[s0:s1])
    med_gap_all = split_meta.get("cust_median_gap_days")
    mg_np = med_gap_all[s0:s1].cpu().numpy() if med_gap_all is not None else None
    if item_timing2_mm is not None:
        buf_it2 = np.asarray(item_timing2_mm[s0:s1], dtype=np.float32)
    else:
        buf_it2 = fallback_item_timing_2_from_cand42(
            c42,
            product_prior_median_gap_days=product_prior_median_gap_days,
            product_prior_std_gap_days=product_prior_std_gap_days,
            fallback_cust_median_gap_days=fallback_cust_median_gap_days,
            fallback_cust_std_gap_days=fallback_cust_std_gap_days,
        )
    if item_dd_out is not None:
        item_dd_out[s0:s1] = buf_it2[..., 0].astype(np.float16)
    if include_due_delta_features and (use_replenishment_timing_43 or use_repeat_rich_44):
        c43 = assemble_cand_43_timing(c42, buf_it2)
        if use_repeat_rich_44:
            if item_last10_mm is not None:
                l10_s = np.asarray(item_last10_mm[s0:s1], dtype=np.float32)
            else:
                rows_t = torch.arange(s0, s1, dtype=torch.long)
                l10_s = fallback_item_last10_from_sequence(
                    split_meta["seq_product_ids"][rows_t],
                    split_meta["seq_purchase_dates"][rows_t],
                    split_meta["attention_mask"][rows_t],
                    n_bn=n_bn,
                )
            dst[...] = assemble_cand_44_repeat_rich(c43, l10_s)
        else:
            dst[...] = c43
    elif include_due_delta_features:
        dst[...] = append_item_due_delta_feature(
            c42,
            mg_np,
            product_prior_median_gap_days=product_prior_median_gap_days,
            fallback_cust_median_gap_days=fallback_cust_median_gap_days,
        )
    else:
        dst[...] = c42


def assemble_split_customer_features(
    split_meta: Mapping[str, Any],
    *,
    cust_timing4: Optional[torch.Tensor],
    cust_extra3: Optional[torch.Tensor],
    cand38_mm: Optional[np.ndarray],
    extra5_mm: Optional[np.ndarray],
    item_timing2_mm: Optional[np.ndarray],
    include_due_delta_features: bool,
    use_replenishment_timing_43: bool,
    use_repeat_rich_44: bool,
    product_prior_median_gap_days: Optional[np.ndarray],
    product_prior_std_gap_days: Optional[np.ndarray],
    fallback_cust_median_gap_days: float,
    fallback_cust_std_gap_days: float,
) -> torch.Tensor:
    """Pre-assemble `(N, F_cust)` float32 customer features for a split once."""
    med_gap_all = split_meta.get("cust_median_gap_days")
    if include_due_delta_features and (use_replenishment_timing_43 or use_repeat_rich_44):
        eff_cu4 = cust_timing4 if cust_timing4 is not None else split_meta.get("cust_timing_4")
        if eff_cu4 is None:
            eff_cu4 = fallback_cust_timing_4_from_sequence(
                split_meta["prediction_days"],
                split_meta["seq_purchase_dates"],
                split_meta["attention_mask"],
                med_gap_all,
                fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                fallback_cust_std_gap_days=fallback_cust_std_gap_days,
            )
        if use_repeat_rich_44:
            eff_ce3 = cust_extra3 if cust_extra3 is not None else split_meta.get("cust_extra_3")
            if eff_ce3 is None:
                if item_timing2_mm is not None:
                    peak_np = np.asarray(item_timing2_mm[..., 1], dtype=np.float32)
                else:
                    assert cand38_mm is not None and extra5_mm is not None
                    c42 = assemble_cand_42(cand38_mm, extra5_mm)
                    peak_np = fallback_item_timing_2_from_cand42(
                        c42,
                        product_prior_median_gap_days=product_prior_median_gap_days,
                        product_prior_std_gap_days=product_prior_std_gap_days,
                        fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                        fallback_cust_std_gap_days=fallback_cust_std_gap_days,
                    )[..., 1]
                eff_ce3 = fallback_cust_extra_3_from_inputs(
                    split_meta["prediction_days"],
                    split_meta["seq_purchase_dates"],
                    split_meta["attention_mask"],
                    peak_np,
                    allowed_bn=split_meta["allowed_bn"],
                    cust_median_gap_days=med_gap_all,
                    fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                    fallback_cust_std_gap_days=fallback_cust_std_gap_days,
                )
            return build_cust_14_timing_features(split_meta["tabular_features"], eff_cu4, eff_ce3).float()
        return build_cust_11_timing_features(split_meta["tabular_features"], eff_cu4).float()
    if include_due_delta_features:
        return build_cust_8_with_due_delta(
            split_meta["tabular_features"],
            split_meta["prediction_days"],
            split_meta["seq_purchase_dates"],
            split_meta["attention_mask"],
            med_gap_all,
            fallback_cust_median_gap_days=fallback_cust_median_gap_days,
        ).float()
    raw_cu = split_meta["tabular_features"]
    return (prune_cust_7(raw_cu) if raw_cu.shape[-1] == 11 else raw_cu).float()


def _combine_csr_arrays(
    pos_ptr: np.ndarray,
    pos_idx: np.ndarray,
    neg_ptr: np.ndarray,
    neg_idx: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Concatenate two CSR index tables `(pos, neg)` along rows into a single contiguous CSR."""
    p_ptr = np.asarray(pos_ptr, dtype=np.int64)
    n_ptr = np.asarray(neg_ptr, dtype=np.int64)
    p_nnz = int(p_ptr[-1])
    comb_ptr = np.concatenate([p_ptr, n_ptr[1:] + p_nnz], axis=0)
    comb_idx = np.concatenate(
        [np.asarray(pos_idx, dtype=np.int32), np.asarray(neg_idx, dtype=np.int32)],
        axis=0,
    )
    return comb_ptr, comb_idx


def build_csr_scatter_indices_cpu(
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    rows: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute tiny 1D `(dst_row_ids, col_ids, gather_idx)` arrays on CPU for zero-sync GPU scatter."""
    r_np = np.asarray(rows, dtype=np.int64)
    starts = row_ptr[r_np]
    ends = row_ptr[r_np + 1]
    counts = ends - starts
    total_nnz = int(counts.sum())
    if total_nnz <= 0:
        empty = np.empty((0,), dtype=np.int64)
        return empty, empty, empty
    nz = counts > 0
    nz_dst = np.flatnonzero(nz)
    nz_starts = starts[nz]
    nz_counts = counts[nz]
    row_ids = np.repeat(nz_dst, nz_counts)
    cum = np.cumsum(nz_counts) - nz_counts
    within = np.arange(total_nnz, dtype=np.int64) - np.repeat(cum, nz_counts)
    gather_idx = np.repeat(nz_starts, nz_counts) + within
    col_ids = col_idx[gather_idx].astype(np.int64, copy=False)
    return row_ids, col_ids, gather_idx


def _estimate_train_store_bytes(
    *,
    n_pos: int,
    n_neg: int,
    n_bn: int,
    seq_len: int,
    text_dim: int,
    text_elem_size: int,
    cand_dim: int,
    cust_dim: int,
    has_aux_60d: bool,
    has_span: bool,
    span_nnz: int,
    has_mh: bool,
) -> Tuple[int, int]:
    """Return `(cand_fp16_bytes, meta_bytes)` for combined train `[pos, neg]` residency."""
    n_tot = int(n_pos + n_neg)
    cand_bytes = n_tot * int(n_bn) * int(cand_dim) * 2
    meta_bytes = (
        n_tot * int(text_dim) * int(text_elem_size)
        + n_tot * 3 * 8  # city, region, industry int64
        + n_tot * int(cust_dim) * 4
        + n_tot * int(seq_len) * 9 * 4  # sequence fp32
        + n_tot * int(seq_len) * 2 * 8  # attention_mask + seq_product_ids int64
        + n_tot * int(seq_len) * 4  # seq_purchase_dates fp32
        + n_tot * 4  # prediction_day fp32
        + n_tot * int(n_bn) * 3  # allowed_bn, unseen_bn, target_bn bool
        + n_tot * 2  # first_observed, is_negative_date bool
        + n_tot * 4  # sample_weight fp32
    )
    if has_aux_60d:
        meta_bytes += n_tot * int(n_bn) + n_tot
    if has_span:
        meta_bytes += n_tot * NUM_SPANS_5 * NUM_CUST_SPAN_FEATURES * 4
        meta_bytes += int(span_nnz) * ITEM_REPL_PARAM_DIM * 2
    if has_mh:
        meta_bytes += n_tot * (NUM_CUST_CYCLE_HORIZONS * 2 + NUM_ITEM_FUTURE_HORIZONS)
    return int(cand_bytes), int(meta_bytes)


def resolve_gpu_residency_mode(
    requested: str,
    dev: torch.device,
    *,
    cand_bytes: int,
    meta_bytes: int,
    free_vram_bytes: Optional[int] = None,
) -> str:
    """Resolve `'auto'|'full'|'meta'|'off'` against actual available CUDA VRAM with safety headroom."""
    req = str(requested).strip().lower()
    if req not in ("auto", "full", "meta", "off"):
        raise ValueError(f"Unsupported gpu_resident_data mode {requested!r}; expected auto|full|meta|off.")
    if req == "off" or dev.type != "cuda":
        return "off"
    if free_vram_bytes is None:
        try:
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            free_vram_bytes, _ = torch.cuda.mem_get_info(idx)
        except Exception:
            free_vram_bytes = 0
    free_b = int(free_vram_bytes)
    if req == "full":
        if free_b >= cand_bytes + meta_bytes + _FULL_TRAIN_HEADROOM_BYTES:
            return "full"
        if free_b >= meta_bytes + _META_TRAIN_HEADROOM_BYTES:
            return "meta"
        return "off"
    if req == "meta":
        return "meta" if free_b >= meta_bytes + _META_TRAIN_HEADROOM_BYTES else "off"
    # auto: pick `full` on G4 96GB / A100 80GB, `meta` on A100 40GB, `off` on L4 24GB
    if free_b >= cand_bytes + meta_bytes + _FULL_TRAIN_HEADROOM_BYTES:
        return "full"
    if free_b >= meta_bytes + _META_TRAIN_HEADROOM_BYTES:
        return "meta"
    return "off"


class PinnedCandRingBuffer:
    """Fixed pool of pre-allocated pinned `(batch_size, C, F)` fp16 buffers guarded by CUDA events.

    Eliminates per-batch `cudaHostAlloc`/`cudaFreeHost` CUDA driver lock contention when `cand_fp16`
    streams from host RAM (e.g., A100-40GB / L4).
    """

    def __init__(self, n_slots: int, shape: Tuple[int, int, int], *, use_pin_memory: bool = True) -> None:
        self.n_slots = max(2, int(n_slots))
        self.shape = tuple(int(x) for x in shape)
        self._buffers: List[torch.Tensor] = [
            torch.empty(self.shape, dtype=torch.float16, pin_memory=use_pin_memory)
            for _ in range(self.n_slots)
        ]
        self._events: List[Optional[torch.cuda.Event]] = [None] * self.n_slots
        self._free_queue: Deque[int] = deque(range(self.n_slots))
        self._cond = threading.Condition()
        self._aborted = False

    def acquire(self) -> Tuple[int, torch.Tensor]:
        with self._cond:
            while not self._free_queue and not self._aborted:
                self._cond.wait()
            if self._aborted:
                raise RuntimeError("PinnedCandRingBuffer aborted.")
            slot = self._free_queue.popleft()
        ev = self._events[slot]
        if ev is not None:
            ev.synchronize()
            self._events[slot] = None
        return slot, self._buffers[slot]

    def release(self, slot: int, *, event: Optional[torch.cuda.Event] = None) -> None:
        with self._cond:
            self._events[slot] = event
            self._free_queue.append(slot)
            self._cond.notify()

    def abort(self) -> None:
        """Unblock any worker threads waiting in `acquire()` during exception/interrupt teardown."""
        with self._cond:
            self._aborted = True
            self._cond.notify_all()


class GPUResidentTrainStore:
    """Device-resident training store supporting `'full'` (G4 96GB / A100 80GB) and `'meta'` (A100 40GB)."""

    def __init__(
        self,
        *,
        mode: str,
        dev: torch.device,
        pos_meta: Mapping[str, Any],
        neg_meta: Mapping[str, Any],
        pos_cand38_mm: np.ndarray,
        pos_extra5_mm: np.ndarray,
        neg_cand38_mm: np.ndarray,
        neg_extra5_mm: np.ndarray,
        pos_item_timing2_mm: Optional[np.ndarray],
        neg_item_timing2_mm: Optional[np.ndarray],
        pos_cust_timing4: Optional[torch.Tensor],
        neg_cust_timing4: Optional[torch.Tensor],
        pos_item_last10_mm: Optional[np.ndarray],
        neg_item_last10_mm: Optional[np.ndarray],
        pos_cust_extra3: Optional[torch.Tensor],
        neg_cust_extra3: Optional[torch.Tensor],
        include_due_delta_features: bool,
        use_replenishment_timing_43: bool,
        use_repeat_rich_44: bool,
        product_prior_median_gap_days: Optional[np.ndarray],
        product_prior_std_gap_days: Optional[np.ndarray],
        fallback_cust_median_gap_days: float,
        fallback_cust_std_gap_days: float,
        pos_sample_weights: Optional[torch.Tensor],
        neg_sample_weights: Optional[torch.Tensor],
        need_aux_60d: bool,
        multi_horizon_data: Optional[Mapping[str, Any]],
        span_replenishment_data: Optional[Mapping[str, Any]],
        chunk_rows: int = 2048,
    ) -> None:
        self.mode = str(mode)
        self.dev = dev
        self.n_pos = len(pos_meta["customer_ids"])
        self.n_neg = len(neg_meta["customer_ids"])
        self.n_total = self.n_pos + self.n_neg
        self.n_bn = int(pos_meta["allowed_bn"].shape[1])
        self.cand_dim, self.cust_dim = resolve_cand_and_cust_dims(
            include_due_delta_features=include_due_delta_features,
            use_replenishment_timing_43=use_replenishment_timing_43,
            use_repeat_rich_44=use_repeat_rich_44,
        )
        # Keep references to host arrays for `mode == "meta"` candidate streaming
        self._pos_meta = pos_meta
        self._neg_meta = neg_meta
        self._pos_cand38_mm = pos_cand38_mm
        self._pos_extra5_mm = pos_extra5_mm
        self._neg_cand38_mm = neg_cand38_mm
        self._neg_extra5_mm = neg_extra5_mm
        self._pos_item_timing2_mm = pos_item_timing2_mm
        self._neg_item_timing2_mm = neg_item_timing2_mm
        self._pos_item_last10_mm = pos_item_last10_mm
        self._neg_item_last10_mm = neg_item_last10_mm
        self._include_due = include_due_delta_features
        self._use_t43 = use_replenishment_timing_43
        self._use_rr44 = use_repeat_rich_44
        self._prod_gap_prior = product_prior_median_gap_days
        self._prod_std_prior = product_prior_std_gap_days
        self._fallback_cust_gap = fallback_cust_median_gap_days
        self._fallback_cust_std = fallback_cust_std_gap_days

        t0 = time.perf_counter()
        # 1. Stage metadata tensors onto device
        pos_cust = assemble_split_customer_features(
            pos_meta,
            cust_timing4=pos_cust_timing4,
            cust_extra3=pos_cust_extra3,
            cand38_mm=pos_cand38_mm,
            extra5_mm=pos_extra5_mm,
            item_timing2_mm=pos_item_timing2_mm,
            include_due_delta_features=include_due_delta_features,
            use_replenishment_timing_43=use_replenishment_timing_43,
            use_repeat_rich_44=use_repeat_rich_44,
            product_prior_median_gap_days=product_prior_median_gap_days,
            product_prior_std_gap_days=product_prior_std_gap_days,
            fallback_cust_median_gap_days=fallback_cust_median_gap_days,
            fallback_cust_std_gap_days=fallback_cust_std_gap_days,
        )
        neg_cust = assemble_split_customer_features(
            neg_meta,
            cust_timing4=neg_cust_timing4,
            cust_extra3=neg_cust_extra3,
            cand38_mm=neg_cand38_mm,
            extra5_mm=neg_extra5_mm,
            item_timing2_mm=neg_item_timing2_mm,
            include_due_delta_features=include_due_delta_features,
            use_replenishment_timing_43=use_replenishment_timing_43,
            use_repeat_rich_44=use_repeat_rich_44,
            product_prior_median_gap_days=product_prior_median_gap_days,
            product_prior_std_gap_days=product_prior_std_gap_days,
            fallback_cust_median_gap_days=fallback_cust_median_gap_days,
            fallback_cust_std_gap_days=fallback_cust_std_gap_days,
        )

        def _cat_dev(key: str, *, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
            t_p = pos_meta[key]
            t_n = neg_meta[key]
            if dtype is not None:
                t_p = t_p.to(dtype=dtype)
                t_n = t_n.to(dtype=dtype)
            return torch.cat([t_p, t_n], dim=0).to(dev)

        self.text_embedding = _cat_dev("text_embedding")
        self.city_id = _cat_dev("city_id", dtype=torch.long)
        self.region_id = _cat_dev("region_id", dtype=torch.long)
        self.industry_id = _cat_dev("industry_id", dtype=torch.long)
        self.customer_features = torch.cat([pos_cust, neg_cust], dim=0).to(dev)
        self.sequence = _cat_dev("sequence", dtype=torch.float32)
        self.attention_mask = _cat_dev("attention_mask", dtype=torch.long)
        self.seq_product_ids = _cat_dev("seq_product_ids", dtype=torch.long)
        self.seq_purchase_dates = _cat_dev("seq_purchase_dates", dtype=torch.float32)
        self.prediction_day = _cat_dev("prediction_days", dtype=torch.float32)
        self.allowed_bn = _cat_dev("allowed_bn", dtype=torch.bool)
        self.unseen_bn = _cat_dev("unseen_bn", dtype=torch.bool)
        self.target_bn = _cat_dev("target_bn", dtype=torch.bool)
        self.first_observed = _cat_dev("first_observed", dtype=torch.bool)
        self.is_negative_date = torch.cat(
            [
                torch.zeros(self.n_pos, dtype=torch.bool),
                torch.ones(self.n_neg, dtype=torch.bool),
            ],
            dim=0,
        ).to(dev)
        has_aux = need_aux_60d and ("aux_60d_bn" in pos_meta) and ("aux_60d_bn" in neg_meta)
        self.aux_60d_bn: Optional[torch.Tensor] = _cat_dev("aux_60d_bn", dtype=torch.bool) if has_aux else None
        self.full_window: Optional[torch.Tensor] = _cat_dev("full_window", dtype=torch.bool) if has_aux else None

        if pos_sample_weights is not None or neg_sample_weights is not None:
            pw = (
                pos_sample_weights.float()
                if pos_sample_weights is not None
                else torch.ones(self.n_pos, dtype=torch.float32)
            )
            nw = (
                neg_sample_weights.float()
                if neg_sample_weights is not None
                else torch.ones(self.n_neg, dtype=torch.float32)
            )
            self.sample_weight: Optional[torch.Tensor] = torch.cat([pw, nw], dim=0).to(dev)
        else:
            self.sample_weight = None

        # 2. Stage unified Span replenishment CSR onto device (params on GPU; row_ptr/bn_idx on CPU for 0-sync scatter)
        self.has_span = span_replenishment_data is not None
        self.cust_span_gpu: Optional[torch.Tensor] = None
        self.span_params_gpu: Optional[torch.Tensor] = None
        self.span_row_ptr_np: Optional[np.ndarray] = None
        self.span_bn_idx_np: Optional[np.ndarray] = None
        if span_replenishment_data is not None:
            p_sp = span_replenishment_data["pos_train"]
            n_sp = span_replenishment_data["neg_train"]
            self.cust_span_gpu = torch.cat([p_sp["cust_span"], n_sp["cust_span"]], dim=0).to(dev)
            self.span_row_ptr_np, self.span_bn_idx_np = _combine_csr_arrays(
                p_sp["row_ptr_np"], p_sp["bn_idx_np"], n_sp["row_ptr_np"], n_sp["bn_idx_np"]
            )
            params_comb = np.concatenate(
                [
                    np.asarray(p_sp["params_np"], dtype=np.float16),
                    np.asarray(n_sp["params_np"], dtype=np.float16),
                ],
                axis=0,
            )
            self.span_params_gpu = torch.from_numpy(params_comb).to(dev)

        # 3. Stage unified Multi-Horizon targets (cust/valid on GPU; sparse CSR indices on CPU for 18 KB/step scatter)
        self.has_mh = multi_horizon_data is not None
        self.mh_cust_targets_gpu: Optional[torch.Tensor] = None
        self.mh_cust_valid_gpu: Optional[torch.Tensor] = None
        self.mh_item_valid_gpu: Optional[torch.Tensor] = None
        self.mh_csr_ptrs: Optional[List[np.ndarray]] = None
        self.mh_csr_cols: Optional[List[np.ndarray]] = None
        if multi_horizon_data is not None:
            p_mh = multi_horizon_data["pos_train"]
            n_mh = multi_horizon_data["neg_train"]
            self.mh_cust_targets_gpu = torch.cat([p_mh["cust_targets"], n_mh["cust_targets"]], dim=0).to(dev)
            self.mh_cust_valid_gpu = torch.cat([p_mh["cust_valid"], n_mh["cust_valid"]], dim=0).to(dev)
            self.mh_item_valid_gpu = torch.cat([p_mh["item_valid"], n_mh["item_valid"]], dim=0).to(dev)
            p_ind = p_mh["item_csr_indptr"].numpy()
            n_ind = n_mh["item_csr_indptr"].numpy()
            self.mh_csr_ptrs = []
            self.mh_csr_cols = []
            for h_i in range(NUM_ITEM_FUTURE_HORIZONS):
                c_ptr, c_col = _combine_csr_arrays(
                    p_ind[h_i],
                    p_mh["item_csr_indices"][h_i].numpy(),
                    n_ind[h_i],
                    n_mh["item_csr_indices"][h_i].numpy(),
                )
                self.mh_csr_ptrs.append(c_ptr)
                self.mh_csr_cols.append(c_col)

        # 4. In `full` mode, stream-stage combined `(N_total, C, F_cand)` fp16 directly into VRAM in 2048-row chunks
        self.cand_fp16: Optional[torch.Tensor] = None
        if self.mode == "full":
            use_pin = dev.type == "cuda"
            self.cand_fp16 = torch.empty((self.n_total, self.n_bn, self.cand_dim), dtype=torch.float16, device=dev)
            stage_t = torch.empty((min(chunk_rows, max(self.n_pos, self.n_neg, 1)), self.n_bn, self.cand_dim), dtype=torch.float16, pin_memory=use_pin)
            stage_np = stage_t.numpy()
            for offset, split_m, c38, e5, it2, l10 in (
                (0, pos_meta, pos_cand38_mm, pos_extra5_mm, pos_item_timing2_mm, pos_item_last10_mm),
                (self.n_pos, neg_meta, neg_cand38_mm, neg_extra5_mm, neg_item_timing2_mm, neg_item_last10_mm),
            ):
                n_s = len(split_m["customer_ids"])
                for s0 in range(0, n_s, chunk_rows):
                    s1 = min(n_s, s0 + chunk_rows)
                    assemble_cand_chunk_into_buf(
                        stage_np,
                        s0=s0,
                        s1=s1,
                        split_meta=split_m,
                        cand38_mm=c38,
                        extra5_mm=e5,
                        item_timing2_mm=it2,
                        item_last10_mm=l10,
                        include_due_delta_features=include_due_delta_features,
                        use_replenishment_timing_43=use_replenishment_timing_43,
                        use_repeat_rich_44=use_repeat_rich_44,
                        product_prior_median_gap_days=product_prior_median_gap_days,
                        product_prior_std_gap_days=product_prior_std_gap_days,
                        fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                        fallback_cust_std_gap_days=fallback_cust_std_gap_days,
                    )
                    self.cand_fp16[offset + s0 : offset + s1].copy_(stage_t[: s1 - s0], non_blocking=use_pin)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            del stage_t

        self.stage_seconds = time.perf_counter() - t0
        self.vram_gib = (
            (self.cand_fp16.nbytes if self.cand_fp16 is not None else 0)
            + self.text_embedding.nbytes
            + self.customer_features.nbytes
            + self.sequence.nbytes
            + self.attention_mask.nbytes
            + self.seq_product_ids.nbytes
            + self.seq_purchase_dates.nbytes
            + self.allowed_bn.nbytes * 3
            + (self.cust_span_gpu.nbytes if self.cust_span_gpu is not None else 0)
            + (self.span_params_gpu.nbytes if self.span_params_gpu is not None else 0)
        ) / _GIB

    def fill_cand_host_buffer(self, global_indices: np.ndarray, out_np: np.ndarray) -> None:
        """Assemble `cand_fp16` for arbitrary mixed `global_indices` into a pre-allocated pinned host buffer."""
        idx_np = np.asarray(global_indices, dtype=np.int64)
        is_neg = idx_np >= self.n_pos
        pos_dst = np.where(~is_neg)[0]
        neg_dst = np.where(is_neg)[0]
        p_rows = idx_np[pos_dst]
        n_rows = idx_np[neg_dst] - self.n_pos

        def _fill_part(
            dst_pos: np.ndarray,
            src_rows: np.ndarray,
            meta: Mapping[str, Any],
            c38_mm: np.ndarray,
            e5_mm: np.ndarray,
            it2_mm: Optional[np.ndarray],
            l10_mm: Optional[np.ndarray],
        ) -> None:
            if len(dst_pos) == 0:
                return
            fast_path = bool(
                self._include_due
                and (self._use_t43 or self._use_rr44)
                and it2_mm is not None
                and (not self._use_rr44 or l10_mm is not None)
            )
            if fast_path:
                assert it2_mm is not None
                c38_s = c38_mm[src_rows]
                e5_s = e5_mm[src_rows]
                it2_s = it2_mm[src_rows]
                tmp = np.empty((len(dst_pos), self.n_bn, self.cand_dim), dtype=np.float16)
                tmp[:, :, :22] = c38_s[:, :, :22]
                tmp[:, :, 22:37] = c38_s[:, :, 23:]
                tmp[:, :, 37:42] = e5_s
                tmp[:, :, 4] = it2_s[:, :, 0]
                tmp[:, :, 42] = it2_s[:, :, 1]
                if self._use_rr44:
                    assert l10_mm is not None
                    l10_s = l10_mm[src_rows]
                    if l10_s.ndim == 3 and l10_s.shape[-1] == 1:
                        l10_s = l10_s[..., 0]
                    tmp[:, :, 43] = np.clip(l10_s, 0.0, 1.0)
                out_np[dst_pos] = tmp
                return
            c42 = assemble_cand_42(c38_mm[src_rows], e5_mm[src_rows])
            med_gap_t = meta.get("cust_median_gap_days")
            mg_np = med_gap_t[torch.from_numpy(src_rows)].cpu().numpy() if med_gap_t is not None else None
            if self._include_due and (self._use_t43 or self._use_rr44):
                it2_s = (
                    np.asarray(it2_mm[src_rows], dtype=np.float32)
                    if it2_mm is not None
                    else fallback_item_timing_2_from_cand42(
                        c42,
                        product_prior_median_gap_days=self._prod_gap_prior,
                        product_prior_std_gap_days=self._prod_std_prior,
                        fallback_cust_median_gap_days=self._fallback_cust_gap,
                        fallback_cust_std_gap_days=self._fallback_cust_std,
                    )
                )
                c43 = assemble_cand_43_timing(c42, it2_s)
                if self._use_rr44:
                    if l10_mm is not None:
                        l10_s = np.asarray(l10_mm[src_rows], dtype=np.float32)
                    else:
                        st = torch.from_numpy(src_rows)
                        l10_s = fallback_item_last10_from_sequence(
                            meta["seq_product_ids"][st],
                            meta["seq_purchase_dates"][st],
                            meta["attention_mask"][st],
                            n_bn=self.n_bn,
                        )
                    out_np[dst_pos] = assemble_cand_44_repeat_rich(c43, l10_s)
                else:
                    out_np[dst_pos] = c43
            elif self._include_due:
                out_np[dst_pos] = append_item_due_delta_feature(
                    c42,
                    mg_np,
                    product_prior_median_gap_days=self._prod_gap_prior,
                    fallback_cust_median_gap_days=self._fallback_cust_gap,
                )
            else:
                out_np[dst_pos] = c42

        _fill_part(
            pos_dst, p_rows, self._pos_meta, self._pos_cand38_mm, self._pos_extra5_mm,
            self._pos_item_timing2_mm, self._pos_item_last10_mm,
        )
        _fill_part(
            neg_dst, n_rows, self._neg_meta, self._neg_cand38_mm, self._neg_extra5_mm,
            self._neg_item_timing2_mm, self._neg_item_last10_mm,
        )

    def prepare_sparse_cpu_indices(
        self, global_indices: np.ndarray
    ) -> Tuple[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]], Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        """Build tiny CPU sparse scatter index triplets for Span (~24 KB) and Multi-Horizon (~18 KB)."""
        span_idx_t = None
        if self.has_span and self.span_row_ptr_np is not None and self.span_bn_idx_np is not None:
            r_id, c_id, g_id = build_csr_scatter_indices_cpu(self.span_row_ptr_np, self.span_bn_idx_np, global_indices)
            span_idx_t = (
                torch.from_numpy(r_id),
                torch.from_numpy(c_id),
                torch.from_numpy(g_id),
            )
        mh_idx_t = None
        if self.has_mh and self.mh_csr_ptrs is not None and self.mh_csr_cols is not None:
            r_parts, h_parts, c_parts = [], [], []
            for h_i in range(NUM_ITEM_FUTURE_HORIZONS):
                r_h, c_h, _ = build_csr_scatter_indices_cpu(self.mh_csr_ptrs[h_i], self.mh_csr_cols[h_i], global_indices)
                if len(r_h) > 0:
                    r_parts.append(r_h)
                    h_parts.append(np.full(len(r_h), h_i, dtype=np.int64))
                    c_parts.append(c_h)
            if r_parts:
                mh_idx_t = (
                    torch.from_numpy(np.concatenate(r_parts)),
                    torch.from_numpy(np.concatenate(h_parts)),
                    torch.from_numpy(np.concatenate(c_parts)),
                )
            else:
                empty = torch.empty((0,), dtype=torch.long)
                mh_idx_t = (empty, empty, empty)
        return span_idx_t, mh_idx_t

    def materialize_batch_on_device(
        self,
        global_indices_cpu: np.ndarray,
        *,
        cand_dev_fp16: Optional[torch.Tensor],
        span_idx_cpu: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        mh_idx_cpu: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        non_blocking: bool = True,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[Dict[str, torch.Tensor]]]:
        """Gather a complete training batch on `self.dev` from VRAM-resident tensors + sparse indices."""
        nb = bool(non_blocking and self.dev.type == "cuda")
        b_size = int(len(global_indices_cpu))
        idx_dev = torch.from_numpy(np.asarray(global_indices_cpu, dtype=np.int64)).to(self.dev, non_blocking=nb)

        if cand_dev_fp16 is None:
            assert self.cand_fp16 is not None
            cand_dev = self.cand_fp16.index_select(0, idx_dev).float()
        else:
            cand_dev = cand_dev_fp16.float()

        allowed_b = self.allowed_bn.index_select(0, idx_dev)
        inp: Dict[str, Any] = {
            "company_text_embedding": self.text_embedding.index_select(0, idx_dev).float(),
            "city_id": self.city_id.index_select(0, idx_dev),
            "region_id": self.region_id.index_select(0, idx_dev),
            "industry_id": self.industry_id.index_select(0, idx_dev),
            "customer_features": self.customer_features.index_select(0, idx_dev),
            "sequence": self.sequence.index_select(0, idx_dev),
            "attention_mask": self.attention_mask.index_select(0, idx_dev),
            "seq_product_ids": self.seq_product_ids.index_select(0, idx_dev),
            "seq_purchase_dates": self.seq_purchase_dates.index_select(0, idx_dev),
            "prediction_day": self.prediction_day.index_select(0, idx_dev),
            "candidate_features": cand_dev,
            "candidate_mask": allowed_b,
        }
        meta_b: Dict[str, Any] = {
            "allowed_bn": allowed_b,
            "unseen_bn": self.unseen_bn.index_select(0, idx_dev),
            "target_bn": self.target_bn.index_select(0, idx_dev),
            "first_observed": self.first_observed.index_select(0, idx_dev),
            "is_negative_date": self.is_negative_date.index_select(0, idx_dev),
            "aux_60d_bn": self.aux_60d_bn.index_select(0, idx_dev) if self.aux_60d_bn is not None else None,
            "full_window": self.full_window.index_select(0, idx_dev) if self.full_window is not None else None,
            "sample_weight": self.sample_weight.index_select(0, idx_dev) if self.sample_weight is not None else None,
        }

        if self.has_span and self.cust_span_gpu is not None and self.span_params_gpu is not None:
            inp["cust_span_feats"] = self.cust_span_gpu.index_select(0, idx_dev)
            item_repl = torch.zeros((b_size, self.n_bn, ITEM_REPL_PARAM_DIM), dtype=torch.float16, device=self.dev)
            if span_idx_cpu is not None and span_idx_cpu[0].numel() > 0:
                r_d = span_idx_cpu[0].to(self.dev, non_blocking=nb)
                c_d = span_idx_cpu[1].to(self.dev, non_blocking=nb)
                g_d = span_idx_cpu[2].to(self.dev, non_blocking=nb)
                item_repl[r_d, c_d] = self.span_params_gpu.index_select(0, g_d)
            inp["item_repl_params"] = item_repl

        mh_b: Optional[Dict[str, torch.Tensor]] = None
        if (
            self.has_mh
            and self.mh_cust_targets_gpu is not None
            and self.mh_cust_valid_gpu is not None
            and self.mh_item_valid_gpu is not None
        ):
            mh_item_targets = torch.zeros(
                (b_size, NUM_ITEM_FUTURE_HORIZONS, self.n_bn), dtype=torch.bool, device=self.dev
            )
            if mh_idx_cpu is not None and mh_idx_cpu[0].numel() > 0:
                r_d = mh_idx_cpu[0].to(self.dev, non_blocking=nb)
                h_d = mh_idx_cpu[1].to(self.dev, non_blocking=nb)
                c_d = mh_idx_cpu[2].to(self.dev, non_blocking=nb)
                mh_item_targets[r_d, h_d, c_d] = True
            mh_b = {
                "mh_cust_targets": self.mh_cust_targets_gpu.index_select(0, idx_dev),
                "mh_cust_valid": self.mh_cust_valid_gpu.index_select(0, idx_dev),
                "mh_item_valid": self.mh_item_valid_gpu.index_select(0, idx_dev),
                "mh_item_targets": mh_item_targets,
            }
        return inp, meta_b, mh_b

    def iter_epoch_batches(
        self,
        index_iter: Iterator[np.ndarray],
        *,
        batch_size: int,
        pad_tail_batch: bool,
        pad_fn: Callable[[np.ndarray, int], Tuple[np.ndarray, int]],
        num_workers: int,
        prefetch: int,
    ) -> Iterator[Tuple[np.ndarray, int, Optional[torch.Tensor], Dict[str, Any], Dict[str, Any], Optional[Dict[str, torch.Tensor]]]]:
        """Yield `(global_idx, real_b, valid_batch_mask, inp, meta_b, mh_b)` already on `self.dev`.

        - In `full` mode: overlaps tiny ~42 KB CPU CSR index prep + on-GPU gather with compute.
        - In `meta` mode: uses a reusable `PinnedCandRingBuffer` (zero `cudaHostAlloc`) and a dedicated
          CUDA H2D copy stream to overlap PCIe transfer of batch `t+1` with GPU compute of batch `t`.
        """
        is_cuda = self.dev.type == "cuda"
        use_ring = self.mode == "meta"
        ring = (
            PinnedCandRingBuffer(max(3, int(prefetch) + 2), (int(batch_size), self.n_bn, self.cand_dim), use_pin_memory=is_cuda)
            if use_ring
            else None
        )
        copy_stream = torch.cuda.Stream(device=self.dev) if (is_cuda and use_ring) else None
        full_vbm_dev = torch.ones(int(batch_size), dtype=torch.bool, device=self.dev) if pad_tail_batch else None

        def _prep_cpu(raw_idx: np.ndarray):
            g_idx = raw_idx
            real_b = int(len(g_idx))
            is_padded = False
            if pad_tail_batch and real_b < int(batch_size):
                g_idx, real_b = pad_fn(g_idx, int(batch_size))
                is_padded = True
            span_idx, mh_idx = self.prepare_sparse_cpu_indices(g_idx)
            slot = None
            cand_buf = None
            if ring is not None:
                slot, cand_buf = ring.acquire()
                self.fill_cand_host_buffer(g_idx, cand_buf[: len(g_idx)].numpy())
            return g_idx, real_b, is_padded, span_idx, mh_idx, slot, cand_buf

        def _stage_to_gpu(item):
            g_idx, real_b, is_padded, span_idx, mh_idx, slot, cand_buf = item
            if copy_stream is not None and cand_buf is not None:
                with torch.cuda.stream(copy_stream):
                    cand_dev_fp16 = cand_buf[: len(g_idx)].to(self.dev, non_blocking=True)
                    dma_ev = copy_stream.record_event()
            elif cand_buf is not None:
                cand_dev_fp16 = cand_buf[: len(g_idx)].to(self.dev, non_blocking=is_cuda)
                dma_ev = None
            else:
                cand_dev_fp16 = None
                dma_ev = None
            return g_idx, real_b, is_padded, span_idx, mh_idx, slot, cand_dev_fp16, dma_ev

        def _finalize_on_compute(staged):
            g_idx, real_b, is_padded, span_idx, mh_idx, slot, cand_dev_fp16, dma_ev = staged
            if copy_stream is not None:
                cur_stream = torch.cuda.current_stream(self.dev)
                cur_stream.wait_stream(copy_stream)
                if cand_dev_fp16 is not None:
                    cand_dev_fp16.record_stream(cur_stream)
            if ring is not None and slot is not None:
                # DMA read from pinned slot completes at `dma_ev` (or immediately on CPU)
                ring.release(slot, event=dma_ev)
            if pad_tail_batch:
                if is_padded:
                    vbm = torch.cat(
                        [
                            torch.ones(real_b, dtype=torch.bool, device=self.dev),
                            torch.zeros(int(batch_size) - real_b, dtype=torch.bool, device=self.dev),
                        ]
                    )
                else:
                    vbm = full_vbm_dev
            else:
                vbm = None
            inp, meta_b, mh_b = self.materialize_batch_on_device(
                g_idx,
                cand_dev_fp16=cand_dev_fp16,
                span_idx_cpu=span_idx,
                mh_idx_cpu=mh_idx,
                non_blocking=is_cuda,
            )
            return g_idx, real_b, vbm, inp, meta_b, mh_b

        n_w = max(0, int(num_workers)) if use_ring else min(2, max(0, int(num_workers)))
        n_pf = max(1, int(prefetch))
        if n_w == 0 or n_pf <= 1:
            for raw_idx in index_iter:
                yield _finalize_on_compute(_stage_to_gpu(_prep_cpu(raw_idx)))
            return

        with ThreadPoolExecutor(max_workers=n_w) as pool:
            pending: Deque[Any] = deque()
            exhausted = False
            try:
                while len(pending) < n_pf:
                    try:
                        pending.append(pool.submit(_prep_cpu, next(index_iter)))
                    except StopIteration:
                        exhausted = True
                        break
                staged_next = None
                if pending:
                    staged_next = _stage_to_gpu(pending.popleft().result())
                    if not exhausted:
                        try:
                            pending.append(pool.submit(_prep_cpu, next(index_iter)))
                        except StopIteration:
                            exhausted = True
                while staged_next is not None:
                    cur_staged = staged_next
                    # Overlap copy_stream H2D of the NEXT batch while finalizing/yielding CURRENT batch!
                    if pending:
                        nxt_item = pending.popleft().result()
                        if not exhausted:
                            try:
                                pending.append(pool.submit(_prep_cpu, next(index_iter)))
                            except StopIteration:
                                exhausted = True
                        staged_next = _stage_to_gpu(nxt_item)
                    else:
                        staged_next = None
                    yield _finalize_on_compute(cur_staged)
            except BaseException:
                if ring is not None:
                    ring.abort()
                raise


class GPUResidentValSplit:
    """GPU-resident validation split (`cand_fp16` + metadata + span CSR) reused across all epochs & final eval."""

    def __init__(
        self,
        *,
        dev: torch.device,
        split_meta: Mapping[str, Any],
        cand38_mm: np.ndarray,
        extra5_mm: np.ndarray,
        item_timing2_mm: Optional[np.ndarray],
        cust_timing4: Optional[torch.Tensor],
        item_last10_mm: Optional[np.ndarray],
        cust_extra3: Optional[torch.Tensor],
        include_due_delta_features: bool,
        use_replenishment_timing_43: bool,
        use_repeat_rich_44: bool,
        product_prior_median_gap_days: Optional[np.ndarray],
        product_prior_std_gap_days: Optional[np.ndarray],
        fallback_cust_median_gap_days: float,
        fallback_cust_std_gap_days: float,
        split_span: Optional[Mapping[str, Any]] = None,
        chunk_rows: int = 2048,
    ) -> None:
        self.dev = dev
        self.n_rows = len(split_meta["customer_ids"])
        self.n_bn = int(split_meta["allowed_bn"].shape[1])
        self.cand_dim, _ = resolve_cand_and_cust_dims(
            include_due_delta_features=include_due_delta_features,
            use_replenishment_timing_43=use_replenishment_timing_43,
            use_repeat_rich_44=use_repeat_rich_44,
        )
        cust_f = assemble_split_customer_features(
            split_meta,
            cust_timing4=cust_timing4,
            cust_extra3=cust_extra3,
            cand38_mm=cand38_mm,
            extra5_mm=extra5_mm,
            item_timing2_mm=item_timing2_mm,
            include_due_delta_features=include_due_delta_features,
            use_replenishment_timing_43=use_replenishment_timing_43,
            use_repeat_rich_44=use_repeat_rich_44,
            product_prior_median_gap_days=product_prior_median_gap_days,
            product_prior_std_gap_days=product_prior_std_gap_days,
            fallback_cust_median_gap_days=fallback_cust_median_gap_days,
            fallback_cust_std_gap_days=fallback_cust_std_gap_days,
        )
        self.text_embedding = split_meta["text_embedding"].to(dev)
        self.city_id = split_meta["city_id"].to(dev, dtype=torch.long)
        self.region_id = split_meta["region_id"].to(dev, dtype=torch.long)
        self.industry_id = split_meta["industry_id"].to(dev, dtype=torch.long)
        self.customer_features = cust_f.to(dev)
        self.sequence = split_meta["sequence"].to(dev, dtype=torch.float32)
        self.attention_mask = split_meta["attention_mask"].to(dev, dtype=torch.long)
        self.seq_product_ids = split_meta["seq_product_ids"].to(dev, dtype=torch.long)
        self.seq_purchase_dates = split_meta["seq_purchase_dates"].to(dev, dtype=torch.float32)
        self.prediction_day = split_meta["prediction_days"].to(dev, dtype=torch.float32)
        self.allowed_bn = split_meta["allowed_bn"].to(dev, dtype=torch.bool)

        self.cust_span_gpu: Optional[torch.Tensor] = None
        self.span_params_gpu: Optional[torch.Tensor] = None
        self.span_row_ptr_np: Optional[np.ndarray] = None
        self.span_bn_idx_np: Optional[np.ndarray] = None
        if split_span is not None:
            self.cust_span_gpu = split_span["cust_span"].to(dev)
            self.span_row_ptr_np = np.asarray(split_span["row_ptr_np"], dtype=np.int64)
            self.span_bn_idx_np = np.asarray(split_span["bn_idx_np"], dtype=np.int32)
            self.span_params_gpu = torch.from_numpy(np.asarray(split_span["params_np"], dtype=np.float16)).to(dev)

        self.item_dd_all = np.empty((self.n_rows, self.n_bn), dtype=np.float16)
        self.cand_fp16 = torch.empty((self.n_rows, self.n_bn, self.cand_dim), dtype=torch.float16, device=dev)
        use_pin = dev.type == "cuda"
        stage_t = torch.empty((min(chunk_rows, max(self.n_rows, 1)), self.n_bn, self.cand_dim), dtype=torch.float16, pin_memory=use_pin)
        stage_np = stage_t.numpy()
        for s0 in range(0, self.n_rows, chunk_rows):
            s1 = min(self.n_rows, s0 + chunk_rows)
            assemble_cand_chunk_into_buf(
                stage_np,
                s0=s0,
                s1=s1,
                split_meta=split_meta,
                cand38_mm=cand38_mm,
                extra5_mm=extra5_mm,
                item_timing2_mm=item_timing2_mm,
                item_last10_mm=item_last10_mm,
                include_due_delta_features=include_due_delta_features,
                use_replenishment_timing_43=use_replenishment_timing_43,
                use_repeat_rich_44=use_repeat_rich_44,
                product_prior_median_gap_days=product_prior_median_gap_days,
                product_prior_std_gap_days=product_prior_std_gap_days,
                fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                fallback_cust_std_gap_days=fallback_cust_std_gap_days,
                item_dd_out=self.item_dd_all,
            )
            self.cand_fp16[s0:s1].copy_(stage_t[: s1 - s0], non_blocking=use_pin)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        del stage_t

    def slice_batch(self, s0: int, s1: int, *, include_span: bool) -> Dict[str, Any]:
        nb = self.dev.type == "cuda"
        inp: Dict[str, Any] = {
            "company_text_embedding": self.text_embedding[s0:s1].float(),
            "city_id": self.city_id[s0:s1],
            "region_id": self.region_id[s0:s1],
            "industry_id": self.industry_id[s0:s1],
            "customer_features": self.customer_features[s0:s1],
            "sequence": self.sequence[s0:s1],
            "attention_mask": self.attention_mask[s0:s1],
            "seq_product_ids": self.seq_product_ids[s0:s1],
            "seq_purchase_dates": self.seq_purchase_dates[s0:s1],
            "prediction_day": self.prediction_day[s0:s1],
            "candidate_features": self.cand_fp16[s0:s1].float(),
            "candidate_mask": self.allowed_bn[s0:s1],
        }
        if include_span and self.cust_span_gpu is not None and self.span_params_gpu is not None:
            assert self.span_row_ptr_np is not None and self.span_bn_idx_np is not None
            n_b = s1 - s0
            inp["cust_span_feats"] = self.cust_span_gpu[s0:s1]
            item_repl = torch.zeros((n_b, self.n_bn, ITEM_REPL_PARAM_DIM), dtype=torch.float16, device=self.dev)
            p0 = int(self.span_row_ptr_np[s0])
            p1 = int(self.span_row_ptr_np[s1])
            if p1 > p0:
                counts = np.diff(self.span_row_ptr_np[s0 : s1 + 1])
                r_ids = np.repeat(np.arange(n_b, dtype=np.int64), counts)
                c_ids = self.span_bn_idx_np[p0:p1].astype(np.int64, copy=False)
                r_d = torch.from_numpy(r_ids).to(self.dev, non_blocking=nb)
                c_d = torch.from_numpy(c_ids).to(self.dev, non_blocking=nb)
                item_repl[r_d, c_d] = self.span_params_gpu[p0:p1]
            inp["item_repl_params"] = item_repl
        return inp


def try_build_gpu_resident_train_store(
    *,
    requested_mode: str,
    dev: torch.device,
    pos_meta: Mapping[str, Any],
    neg_meta: Mapping[str, Any],
    pos_cand38_mm: np.ndarray,
    pos_extra5_mm: np.ndarray,
    neg_cand38_mm: np.ndarray,
    neg_extra5_mm: np.ndarray,
    pos_item_timing2_mm: Optional[np.ndarray],
    neg_item_timing2_mm: Optional[np.ndarray],
    pos_cust_timing4: Optional[torch.Tensor],
    neg_cust_timing4: Optional[torch.Tensor],
    pos_item_last10_mm: Optional[np.ndarray],
    neg_item_last10_mm: Optional[np.ndarray],
    pos_cust_extra3: Optional[torch.Tensor],
    neg_cust_extra3: Optional[torch.Tensor],
    include_due_delta_features: bool,
    use_replenishment_timing_43: bool,
    use_repeat_rich_44: bool,
    product_prior_median_gap_days: Optional[np.ndarray],
    product_prior_std_gap_days: Optional[np.ndarray],
    fallback_cust_median_gap_days: float,
    fallback_cust_std_gap_days: float,
    pos_sample_weights: Optional[torch.Tensor],
    neg_sample_weights: Optional[torch.Tensor],
    need_aux_60d: bool,
    multi_horizon_data: Optional[Mapping[str, Any]],
    span_replenishment_data: Optional[Mapping[str, Any]],
) -> Optional[GPUResidentTrainStore]:
    """Attempt to stage train data on GPU according to `requested_mode` (`auto|full|meta|off`) with OOM fallback."""
    if dev.type != "cuda" or str(requested_mode).strip().lower() == "off":
        return None
    cand_dim, cust_dim = resolve_cand_and_cust_dims(
        include_due_delta_features=include_due_delta_features,
        use_replenishment_timing_43=use_replenishment_timing_43,
        use_repeat_rich_44=use_repeat_rich_44,
    )
    span_nnz = 0
    if span_replenishment_data is not None:
        span_nnz = int(len(span_replenishment_data["pos_train"]["bn_idx_np"])) + int(
            len(span_replenishment_data["neg_train"]["bn_idx_np"])
        )
    cand_bytes, meta_bytes = _estimate_train_store_bytes(
        n_pos=len(pos_meta["customer_ids"]),
        n_neg=len(neg_meta["customer_ids"]),
        n_bn=int(pos_meta["allowed_bn"].shape[1]),
        seq_len=int(pos_meta["attention_mask"].shape[1]),
        text_dim=int(pos_meta["text_embedding"].shape[1]),
        text_elem_size=int(pos_meta["text_embedding"].element_size()),
        cand_dim=cand_dim,
        cust_dim=cust_dim,
        has_aux_60d=need_aux_60d and ("aux_60d_bn" in pos_meta) and ("aux_60d_bn" in neg_meta),
        has_span=span_replenishment_data is not None,
        span_nnz=span_nnz,
        has_mh=multi_horizon_data is not None,
    )
    mode = resolve_gpu_residency_mode(requested_mode, dev, cand_bytes=cand_bytes, meta_bytes=meta_bytes)
    if mode == "off":
        return None
    for try_mode in ([mode, "meta"] if mode == "full" else [mode]):
        try:
            return GPUResidentTrainStore(
                mode=try_mode,
                dev=dev,
                pos_meta=pos_meta,
                neg_meta=neg_meta,
                pos_cand38_mm=pos_cand38_mm,
                pos_extra5_mm=pos_extra5_mm,
                neg_cand38_mm=neg_cand38_mm,
                neg_extra5_mm=neg_extra5_mm,
                pos_item_timing2_mm=pos_item_timing2_mm,
                neg_item_timing2_mm=neg_item_timing2_mm,
                pos_cust_timing4=pos_cust_timing4,
                neg_cust_timing4=neg_cust_timing4,
                pos_item_last10_mm=pos_item_last10_mm,
                neg_item_last10_mm=neg_item_last10_mm,
                pos_cust_extra3=pos_cust_extra3,
                neg_cust_extra3=neg_cust_extra3,
                include_due_delta_features=include_due_delta_features,
                use_replenishment_timing_43=use_replenishment_timing_43,
                use_repeat_rich_44=use_repeat_rich_44,
                product_prior_median_gap_days=product_prior_median_gap_days,
                product_prior_std_gap_days=product_prior_std_gap_days,
                fallback_cust_median_gap_days=fallback_cust_median_gap_days,
                fallback_cust_std_gap_days=fallback_cust_std_gap_days,
                pos_sample_weights=pos_sample_weights,
                neg_sample_weights=neg_sample_weights,
                need_aux_60d=need_aux_60d,
                multi_horizon_data=multi_horizon_data,
                span_replenishment_data=span_replenishment_data,
            )
        except torch.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            print(
                f"[v2-gpu-accel] CUDA OOM while staging train store mode={try_mode!r}; falling back.",
                flush=True,
            )
    return None


def try_build_gpu_resident_val_stores(
    *,
    requested_mode: str,
    dev: torch.device,
    va_pos_meta: Mapping[str, Any],
    va_neg_meta: Mapping[str, Any],
    va_pos_cand38_mm: np.ndarray,
    va_pos_extra5_mm: np.ndarray,
    va_neg_cand38_mm: np.ndarray,
    va_neg_extra5_mm: np.ndarray,
    va_pos_item_timing2_mm: Optional[np.ndarray],
    va_neg_item_timing2_mm: Optional[np.ndarray],
    va_pos_cust_timing4: Optional[torch.Tensor],
    va_neg_cust_timing4: Optional[torch.Tensor],
    va_pos_item_last10_mm: Optional[np.ndarray],
    va_neg_item_last10_mm: Optional[np.ndarray],
    va_pos_cust_extra3: Optional[torch.Tensor],
    va_neg_cust_extra3: Optional[torch.Tensor],
    include_due_delta_features: bool,
    use_replenishment_timing_43: bool,
    use_repeat_rich_44: bool,
    product_prior_median_gap_days: Optional[np.ndarray],
    product_prior_std_gap_days: Optional[np.ndarray],
    fallback_cust_median_gap_days: float,
    fallback_cust_std_gap_days: float,
    va_pos_span: Optional[Mapping[str, Any]] = None,
    va_neg_span: Optional[Mapping[str, Any]] = None,
) -> Tuple[Optional[GPUResidentValSplit], Optional[GPUResidentValSplit]]:
    """Stage both validation splits on GPU when free VRAM has >= 12 GiB headroom (A100 40/80GB & G4 96GB)."""
    if dev.type != "cuda" or str(requested_mode).strip().lower() == "off":
        return None, None
    cand_dim, cust_dim = resolve_cand_and_cust_dims(
        include_due_delta_features=include_due_delta_features,
        use_replenishment_timing_43=use_replenishment_timing_43,
        use_repeat_rich_44=use_repeat_rich_44,
    )
    span_nnz = 0
    if va_pos_span is not None:
        span_nnz += int(len(va_pos_span["bn_idx_np"]))
    if va_neg_span is not None:
        span_nnz += int(len(va_neg_span["bn_idx_np"]))
    cand_b, meta_b = _estimate_train_store_bytes(
        n_pos=len(va_pos_meta["customer_ids"]),
        n_neg=len(va_neg_meta["customer_ids"]),
        n_bn=int(va_pos_meta["allowed_bn"].shape[1]),
        seq_len=int(va_pos_meta["attention_mask"].shape[1]),
        text_dim=int(va_pos_meta["text_embedding"].shape[1]),
        text_elem_size=int(va_pos_meta["text_embedding"].element_size()),
        cand_dim=cand_dim,
        cust_dim=cust_dim,
        has_aux_60d=False,
        has_span=(va_pos_span is not None or va_neg_span is not None),
        span_nnz=span_nnz,
        has_mh=False,
    )
    try:
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        free_b, _ = torch.cuda.mem_get_info(idx)
    except Exception:
        free_b = 0
    if free_b < cand_b + meta_b + _VAL_STORE_HEADROOM_BYTES:
        return None, None
    try:
        pos_store = GPUResidentValSplit(
            dev=dev,
            split_meta=va_pos_meta,
            cand38_mm=va_pos_cand38_mm,
            extra5_mm=va_pos_extra5_mm,
            item_timing2_mm=va_pos_item_timing2_mm,
            cust_timing4=va_pos_cust_timing4,
            item_last10_mm=va_pos_item_last10_mm,
            cust_extra3=va_pos_cust_extra3,
            include_due_delta_features=include_due_delta_features,
            use_replenishment_timing_43=use_replenishment_timing_43,
            use_repeat_rich_44=use_repeat_rich_44,
            product_prior_median_gap_days=product_prior_median_gap_days,
            product_prior_std_gap_days=product_prior_std_gap_days,
            fallback_cust_median_gap_days=fallback_cust_median_gap_days,
            fallback_cust_std_gap_days=fallback_cust_std_gap_days,
            split_span=va_pos_span,
        )
        neg_store = GPUResidentValSplit(
            dev=dev,
            split_meta=va_neg_meta,
            cand38_mm=va_neg_cand38_mm,
            extra5_mm=va_neg_extra5_mm,
            item_timing2_mm=va_neg_item_timing2_mm,
            cust_timing4=va_neg_cust_timing4,
            item_last10_mm=va_neg_item_last10_mm,
            cust_extra3=va_neg_cust_extra3,
            include_due_delta_features=include_due_delta_features,
            use_replenishment_timing_43=use_replenishment_timing_43,
            use_repeat_rich_44=use_repeat_rich_44,
            product_prior_median_gap_days=product_prior_median_gap_days,
            product_prior_std_gap_days=product_prior_std_gap_days,
            fallback_cust_median_gap_days=fallback_cust_median_gap_days,
            fallback_cust_std_gap_days=fallback_cust_std_gap_days,
            split_span=va_neg_span,
        )
        return pos_store, neg_store
    except torch.OutOfMemoryError:
        gc.collect()
        torch.cuda.empty_cache()
        print("[v2-gpu-accel] CUDA OOM while staging validation store; falling back to host streaming.", flush=True)
        return None, None
