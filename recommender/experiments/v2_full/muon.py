"""Hybrid Muon + Fused AdamW optimizer for v2_full Wave 2B neural rankers.

Implements Moonlight-scaled Muon (Jordan et al., 2024; Liu et al., 2025 arXiv:2502.16982):
  - Applies Nesterov momentum + 5-step quintic Newton-Schulz orthogonalization with
    Moonlight RMS update scaling (`0.2 * sqrt(max(m, n))`) strictly to 2D hidden weight
    matrices (towers, Transformer encoder, cross-attention, hidden MLP blocks).
  - Splits packed MultiheadAttention `in_proj_weight` `(3*D, D)` into 3 independent
    `(D, D)` Q/K/V blocks before orthogonalization so Q, K, and V are each well-conditioned.
  - Routes all embeddings (`nn.Embedding`), 1D biases/LayerNorms, 3D tensors
    (`pos_embedding`, `statistics_attention_weights`), and low-rank/final readout layers
    (`min(shape) <= 8`) to AdamW (using CUDA fused kernels when available).
  - Subclasses `torch.optim.Optimizer` directly so standard PyTorch LR schedulers
    (`CosineAnnealingLR`), `clip_grad_norm_`, and `state_dict()` work transparently.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim import _functional as optim_F


# Standard quintic Newton-Schulz coefficients (Keller Jordan's Muon).
_NS_A = 3.4445
_NS_B = -4.7750
_NS_C = 2.0315


_CUDA_BF16_SUPPORTED_CACHE: Optional[bool] = None
_COMPILED_NS5_CUDA_FN: Optional[Any] = None
_COMPILED_NS5_CUDA_TRIED: bool = False


def _cuda_bf16_supported() -> bool:
    global _CUDA_BF16_SUPPORTED_CACHE
    if _CUDA_BF16_SUPPORTED_CACHE is None:
        _CUDA_BF16_SUPPORTED_CACHE = bool(
            torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)
        )
    return _CUDA_BF16_SUPPORTED_CACHE


def _cuda_ns5_bucket_shape(r: int, c: int) -> Tuple[int, int]:
    """Map wide matrix shape `(r <= c)` to a Tensor-Core-aligned (mult-of-128) bucket on CUDA.

    Zero-padding `(r, c) -> (R, C)` is algebraically exact for quintic Newton-Schulz:
    `||[[X,0],[0,0]]||_F == ||X||_F` and every iterate preserves the top-left `(r, c)` block
    identically while collapsing ~17 tiny shapes into ~4 batched Tensor Core GEMMs on A100/G4.
    """
    if r <= 128 and c <= 128:
        return (128, 128)
    if r <= 128 and c <= 384:
        return (128, 384)
    if r <= 384 and c <= 512:
        return (384, 512)
    return (r, c)


def _ns5_core(x: torch.Tensor, steps: int, eps: float, use_addmm: bool) -> torch.Tensor:
    # Normalize spectral norm <= 1 via Frobenius upper bound (zero-grad safe, exact per matrix in 3D).
    if x.ndim == 3:
        norm = x.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(eps)
    else:
        norm = x.norm().clamp_min(eps)
    x = x / norm

    if use_addmm:
        if x.ndim == 3:
            for _ in range(steps):
                a = torch.bmm(x, x.mT)
                b = torch.baddbmm(a, a, a, beta=_NS_B, alpha=_NS_C)
                x = torch.baddbmm(x, b, x, beta=_NS_A, alpha=1.0)
        else:
            for _ in range(steps):
                a = torch.mm(x, x.mT)
                b = torch.addmm(a, a, a, beta=_NS_B, alpha=_NS_C)
                x = torch.addmm(x, b, x, beta=_NS_A, alpha=1.0)
    else:
        for _ in range(steps):
            a = x @ x.mT
            b = _NS_B * a + _NS_C * (a @ a)
            x = _NS_A * x + b @ x
    return x


def _get_compiled_ns5_cuda():
    global _COMPILED_NS5_CUDA_FN, _COMPILED_NS5_CUDA_TRIED
    if not _COMPILED_NS5_CUDA_TRIED:
        _COMPILED_NS5_CUDA_TRIED = True
        if hasattr(torch, "compile"):
            try:
                _COMPILED_NS5_CUDA_FN = torch.compile(_ns5_core, mode="default", dynamic=False)
            except Exception:
                _COMPILED_NS5_CUDA_FN = None
    return _COMPILED_NS5_CUDA_FN


def zeropower_via_newtonschulz5(
    grad: torch.Tensor,
    *,
    steps: int = 5,
    eps: float = 1e-7,
    use_bf16_on_cuda: bool = True,
    use_compiled_cuda: bool = False,
) -> torch.Tensor:
    """Compute approximate orthogonal polar factor U V^T of 2D `(R, C)` or batched 3D `(K, R, C)` via NS-5.

    Uses native `bfloat16` on bf16-capable CUDA GPUs (Tensor Cores) AND Google TPUs (`xla`/`tpu` MXU),
    and `float32` on CPU/MPS. On CUDA/CPU/MPS, uses fused `addmm`/`baddbmm` cuBLAS epilogues.
    """
    if grad.ndim not in (2, 3):
        raise ValueError(f"Newton-Schulz expects a 2D or batched 3D matrix, got shape {tuple(grad.shape)}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    dev_type = grad.device.type
    use_bf16 = use_bf16_on_cuda and (
        dev_type in ("xla", "tpu")
        or (dev_type == "cuda" and _cuda_bf16_supported())
    )
    work_dtype = torch.bfloat16 if use_bf16 else torch.float32
    x = grad.to(dtype=work_dtype)
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT

    use_addmm = dev_type not in ("xla", "tpu")
    if use_compiled_cuda and dev_type == "cuda":
        compiled_fn = _get_compiled_ns5_cuda()
        if compiled_fn is not None:
            x = compiled_fn(x, int(steps), float(eps), True)
        else:
            x = _ns5_core(x, int(steps), float(eps), True)
    else:
        x = _ns5_core(x, int(steps), float(eps), use_addmm)

    if transposed:
        x = x.mT
    return x


MUON_HEAD_PREFIXES: Tuple[str, ...] = (
    "mlp_blocks.",
    "main_span_films.",
    "main_span_out.",
    "option_a_head.",
    "unseen_head.",
    "unseen_attn_head.",
    "main_head.",
    "item_horizon_head.",
    "aux_60d_head.",
    "esmm_order_head.",
    "esmm_order_gate_head.",
    "esmm_unseen_gate_head.",
    "customer_cycle_head.",
    "main_prm_reranker.",
    "unseen_prm_reranker.",
)

# Product + customer tower hidden matrices (embedding tables are always AdamW regardless).
# `candidate_mlp.` only exists when `pure_v_query=False`; listing it is harmless otherwise.
MUON_TOWER_PREFIXES: Tuple[str, ...] = (
    "product_tower.",
    "cust_text_proj.",
    "cust_tab_proj.",
    "token0_fusion.",
    "candidate_mlp.",
)


def partition_muon_parameters(
    model: nn.Module,
    *,
    min_readout_dim: int = 8,
    exclude_prefixes: Iterable[str] = (),
) -> Tuple[List[nn.Parameter], List[nn.Parameter], List[nn.Parameter], Dict[str, Any]]:
    """Partition model parameters into `(muon_2d, muon_qkv_3x, adamw_other, summary)`.

    Rules:
      1. Any parameter belonging to `nn.Embedding` -> AdamW.
      2. Any parameter whose name starts with any prefix in `exclude_prefixes` -> AdamW.
      3. Any parameter with `ndim != 2` (1D biases/norms, 3D pos/stat tensors) -> AdamW.
      4. Any 2D parameter with `min(shape) <= min_readout_dim` (final scalar/horizon readouts) -> AdamW.
      5. Packed MultiheadAttention `in_proj_weight` with `rows == 3 * cols` -> `muon_qkv_3x`
         (orthogonalized as 3 independent `(D, D)` blocks).
      6. All other trainable 2D weight matrices -> `muon_2d`.
    """
    excl_tuple = tuple(str(pref) for pref in exclude_prefixes if str(pref))
    adamw_only_param_ids = set()
    for mod in model.modules():
        cls_name = type(mod).__name__
        if isinstance(mod, nn.Embedding) or cls_name in (
            "PerSpanFiLM",
            "PerSpanLinearOut",
            "_StandalonePerSpanFiLM",
            "_StandalonePerSpanLinearOut",
        ):
            for p in mod.parameters(recurse=False):
                adamw_only_param_ids.add(id(p))

    muon_2d: List[nn.Parameter] = []
    muon_qkv: List[nn.Parameter] = []
    adamw_other: List[nn.Parameter] = []
    muon_names: List[str] = []
    muon_qkv_names: List[str] = []
    adamw_names: List[str] = []

    seen_ids = set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        pid = id(p)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)

        is_emb = pid in adamw_only_param_ids
        is_excluded = bool(excl_tuple) and name.startswith(excl_tuple)
        is_2d = p.ndim == 2
        is_readout = is_2d and (min(p.shape[0], p.shape[1]) <= int(min_readout_dim))

        if is_2d and not is_emb and not is_excluded and not is_readout:
            if name.endswith("in_proj_weight") and p.shape[0] == 3 * p.shape[1]:
                muon_qkv.append(p)
                muon_qkv_names.append(name)
            else:
                muon_2d.append(p)
                muon_names.append(name)
        else:
            adamw_other.append(p)
            adamw_names.append(name)

    muon_numel = sum(p.numel() for p in muon_2d) + sum(p.numel() for p in muon_qkv)
    adamw_numel = sum(p.numel() for p in adamw_other)
    total_numel = muon_numel + adamw_numel
    summary = {
        "muon_2d_tensors": len(muon_2d),
        "muon_qkv_tensors": len(muon_qkv),
        "adamw_tensors": len(adamw_other),
        "muon_params": int(muon_numel),
        "adamw_params": int(adamw_numel),
        "total_params": int(total_numel),
        "muon_param_fraction": round(float(muon_numel) / max(1, total_numel), 4),
        "exclude_prefixes": list(excl_tuple),
        "muon_names": muon_names,
        "muon_qkv_names": muon_qkv_names,
        "adamw_names": adamw_names,
    }
    return muon_2d, muon_qkv, adamw_other, summary


class HybridMuonAdamW(Optimizer):
    """Unified `torch.optim.Optimizer` applying Moonlight-scaled Muon to 2D hidden matrices
    and (fused) AdamW to embeddings, 1D norms/biases, 3D tensors, and final readout heads.
    """

    def __init__(
        self,
        model_or_param_groups: nn.Module | Iterable[Dict[str, Any]],
        *,
        lr: float = 1e-3,
        muon_lr: Optional[float] = None,
        weight_decay: float = 1e-2,
        muon_weight_decay: Optional[float] = None,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        rms_scale: float = 0.2,
        adamw_betas: Tuple[float, float] = (0.9, 0.999),
        adamw_eps: float = 1e-8,
        fused_adamw: bool = False,
        min_readout_dim: int = 8,
        exclude_prefixes: Iterable[str] = (),
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid lr: {lr}")
        eff_muon_lr = float(lr) if muon_lr is None else float(muon_lr)
        if eff_muon_lr < 0.0:
            raise ValueError(f"Invalid muon_lr: {eff_muon_lr}")
        eff_muon_wd = float(weight_decay) if muon_weight_decay is None else float(muon_weight_decay)
        if not (0.0 <= float(momentum) < 1.0):
            raise ValueError(f"Invalid momentum: {momentum}")
        if int(ns_steps) < 1:
            raise ValueError(f"Invalid ns_steps: {ns_steps}")
        if float(rms_scale) <= 0.0:
            raise ValueError(f"Invalid rms_scale: {rms_scale}")

        self.partition_summary: Dict[str, Any] = {}
        if isinstance(model_or_param_groups, nn.Module):
            muon_2d, muon_qkv, adamw_other, summary = partition_muon_parameters(
                model_or_param_groups,
                min_readout_dim=min_readout_dim,
                exclude_prefixes=exclude_prefixes,
            )
            self.partition_summary = summary
            param_groups: List[Dict[str, Any]] = []
            if muon_2d:
                param_groups.append(
                    {
                        "params": muon_2d,
                        "lr": eff_muon_lr,
                        "weight_decay": eff_muon_wd,
                        "use_muon": True,
                        "qkv_chunks": 1,
                    }
                )
            if muon_qkv:
                param_groups.append(
                    {
                        "params": muon_qkv,
                        "lr": eff_muon_lr,
                        "weight_decay": eff_muon_wd,
                        "use_muon": True,
                        "qkv_chunks": 3,
                    }
                )
            if adamw_other:
                param_groups.append(
                    {
                        "params": adamw_other,
                        "lr": float(lr),
                        "weight_decay": float(weight_decay),
                        "use_muon": False,
                        "qkv_chunks": 1,
                    }
                )
        else:
            param_groups = list(model_or_param_groups)

        defaults = {
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "ns_steps": int(ns_steps),
            "rms_scale": float(rms_scale),
            "betas": tuple(float(b) for b in adamw_betas),
            "eps": float(adamw_eps),
            "fused_adamw": bool(fused_adamw),
            "use_muon": False,
            "qkv_chunks": 1,
        }
        super().__init__(param_groups, defaults)
        # Keep TPU device-resident 0D scalar buffers outside `param_groups` so `state_dict()` stays portable
        self._tpu_lr_bufs: Dict[int, Tuple[torch.Tensor, float]] = {}

    def _get_tpu_lr_tensor(self, group_idx: int, lr: float, dev: torch.device) -> torch.Tensor:
        cached = self._tpu_lr_bufs.get(group_idx)
        if cached is None or cached[0].device != dev:
            lr_t = torch.tensor(lr, dtype=torch.float32, device=dev)
            self._tpu_lr_bufs[group_idx] = (lr_t, lr)
            return lr_t
        lr_t, prev_lr = cached
        if prev_lr != lr:
            # Host-to-device copy avoids baking Python float literals into HLO graphs across epochs
            lr_t.copy_(torch.tensor(lr, dtype=torch.float32), non_blocking=False)
            self._tpu_lr_bufs[group_idx] = (lr_t, lr)
        return lr_t

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Any]] = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Collect CUDA Muon groups so `muon_2d` and `muon_qkv` share Tensor-Core-aligned padded NS-5 buckets.
        cuda_muon_entries: List[Tuple[int, Dict[str, Any], List[torch.Tensor], List[torch.Tensor], int]] = []
        cuda_muon_buckets: Dict[
            Tuple[int, int, int, torch.dtype, torch.device],
            List[Tuple[int, int, torch.Tensor, bool, int, int, int, int]],
        ] = {}

        for g_idx, group in enumerate(self.param_groups):
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            if group.get("use_muon", False):
                beta = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                rms_scale = float(group["rms_scale"])
                qkv_chunks = int(group.get("qkv_chunks", 1))

                muon_params: List[torch.Tensor] = []
                muon_grads: List[torch.Tensor] = []
                muon_bufs: List[torch.Tensor] = []
                for p in group["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    if grad.is_sparse:
                        raise RuntimeError("HybridMuonAdamW does not support sparse gradients in Muon groups.")
                    state = self.state[p]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = torch.zeros_like(grad)
                        state["momentum_buffer"] = buf
                    muon_params.append(p)
                    muon_grads.append(grad)
                    muon_bufs.append(buf)

                if not muon_params:
                    continue

                dev0 = muon_params[0].device
                is_cuda = dev0.type == "cuda"
                is_tpu = dev0.type in ("xla", "tpu")

                # Update momentum buffers (vectorized via _foreach on CUDA)
                if is_cuda and len(muon_bufs) > 1:
                    torch._foreach_lerp_(muon_bufs, muon_grads, 1.0 - beta)
                    g_effs = torch._foreach_lerp(muon_grads, muon_bufs, beta) if nesterov else muon_bufs
                else:
                    g_effs = []
                    for buf, grad in zip(muon_bufs, muon_grads):
                        buf.lerp_(grad, 1.0 - beta)
                        g_effs.append(grad.lerp(buf, beta) if nesterov else buf)

                if is_cuda:
                    entry_idx = len(cuda_muon_entries)
                    cuda_muon_entries.append((g_idx, group, muon_params, g_effs, qkv_chunks))
                    for p_idx, (p, g_eff) in enumerate(zip(muon_params, g_effs)):
                        if qkv_chunks > 1:
                            r_c = g_eff.size(0) // qkv_chunks
                            c_c = g_eff.size(1)
                            mats = g_eff.view(qkv_chunks, r_c, c_c)
                            trans = r_c > c_c
                            norm_mats = mats.mT if trans else mats
                        else:
                            r_c, c_c = p.size(0), p.size(1)
                            trans = r_c > c_c
                            norm_mats = (g_eff.mT if trans else g_eff).unsqueeze(0)
                        rn, cn = norm_mats.size(-2), norm_mats.size(-1)
                        br, bc = _cuda_ns5_bucket_shape(rn, cn)
                        bkey = (ns_steps, br, bc, norm_mats.dtype, norm_mats.device)
                        cuda_muon_buckets.setdefault(bkey, []).append(
                            (entry_idx, p_idx, norm_mats, trans, r_c, c_c, rn, cn)
                        )
                    continue

                # Group same-shape matrices (splitting Q/K/V chunks & normalizing tall->wide) for batched 3D NS-5
                buckets: Dict[Tuple[int, int, torch.dtype, torch.device], List[Tuple[int, torch.Tensor, bool, int, int]]] = {}
                for idx, (p, g_eff) in enumerate(zip(muon_params, g_effs)):
                    if qkv_chunks > 1:
                        r_c = g_eff.size(0) // qkv_chunks
                        c_c = g_eff.size(1)
                        mats = g_eff.view(qkv_chunks, r_c, c_c)
                        trans = r_c > c_c
                        norm_mats = mats.mT if trans else mats
                        bkey_nt = (norm_mats.size(-2), norm_mats.size(-1), norm_mats.dtype, norm_mats.device)
                        buckets.setdefault(bkey_nt, []).append((idx, norm_mats, trans, r_c, c_c))
                    else:
                        r_c, c_c = p.size(0), p.size(1)
                        trans = r_c > c_c
                        norm_mat = (g_eff.mT if trans else g_eff).unsqueeze(0)
                        bkey_nt = (norm_mat.size(-2), norm_mat.size(-1), norm_mat.dtype, norm_mat.device)
                        buckets.setdefault(bkey_nt, []).append((idx, norm_mat, trans, r_c, c_c))

                updates: List[Optional[torch.Tensor]] = [None] * len(muon_params)
                scales: List[float] = [0.0] * len(muon_params)
                for items in buckets.values():
                    if len(items) == 1 and items[0][1].size(0) == 1:
                        idx, mat_1, trans, r_c, c_c = items[0]
                        orth = zeropower_via_newtonschulz5(mat_1.squeeze(0), steps=ns_steps)
                        updates[idx] = (orth.mT if trans else orth).to(dtype=muon_params[idx].dtype)
                        scales[idx] = rms_scale * math.sqrt(float(max(r_c, c_c)))
                    else:
                        stacked = torch.cat([it[1] for it in items], dim=0)  # (K_tot, R_min, C_max)
                        orth_all = zeropower_via_newtonschulz5(stacked, steps=ns_steps)
                        off = 0
                        for idx, mat_k, trans, r_c, c_c in items:
                            k_n = mat_k.size(0)
                            orth_k = orth_all[off : off + k_n]
                            off += k_n
                            if trans:
                                orth_k = orth_k.mT
                            if qkv_chunks > 1:
                                upd = orth_k.reshape(qkv_chunks * r_c, c_c)
                            else:
                                upd = orth_k.squeeze(0)
                            updates[idx] = upd.to(dtype=muon_params[idx].dtype)
                            scales[idx] = rms_scale * math.sqrt(float(max(r_c, c_c)))

                if is_tpu:
                    # Keep lr as a 0D device tensor on TPU so epoch LR changes cause ZERO XLA recompiles
                    lr_t = self._get_tpu_lr_tensor(g_idx, lr, dev0)
                    decay_t = (1.0 - lr_t * wd) if wd != 0.0 else None
                    for p, upd, sc in zip(muon_params, updates, scales):
                        assert upd is not None
                        if decay_t is not None:
                            p.mul_(decay_t.to(dtype=p.dtype))
                        p.add_(upd * (-sc * lr_t).to(dtype=p.dtype))
                else:
                    for p, upd, sc in zip(muon_params, updates, scales):
                        assert upd is not None
                        if wd != 0.0:
                            p.mul_(1.0 - lr * wd)
                        p.add_(upd, alpha=-lr * sc)
            else:
                params_with_grad: List[torch.Tensor] = []
                grads: List[torch.Tensor] = []
                exp_avgs: List[torch.Tensor] = []
                exp_avg_sqs: List[torch.Tensor] = []
                state_steps: List[torch.Tensor] = []
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                use_fused = bool(group["fused_adamw"])

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    params_with_grad.append(p)
                    grads.append(p.grad)
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = (
                            torch.zeros((), dtype=torch.float32, device=p.device)
                            if (use_fused or p.device.type in ("xla", "tpu"))
                            else torch.zeros((), dtype=torch.float32)
                        )
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    exp_avgs.append(state["exp_avg"])
                    exp_avg_sqs.append(state["exp_avg_sq"])
                    state_steps.append(state["step"])

                if not params_with_grad:
                    continue

                dev0 = params_with_grad[0].device
                if dev0.type in ("xla", "tpu"):
                    # Device-resident per-param step + 0D lr AdamW on TPU: accurate even when params have
                    # intermittent `grad is None`, portable `state_dict()`, and zero CPU syncs.
                    lr_t = self._get_tpu_lr_tensor(g_idx, lr, dev0)
                    decay_t = (1.0 - lr_t * wd) if wd != 0.0 else None
                    for p, g, m, v, st_t in zip(params_with_grad, grads, exp_avgs, exp_avg_sqs, state_steps):
                        st_t.add_(1.0)
                        bc1 = 1.0 - (beta1 ** st_t)
                        bc2_sqrt = torch.sqrt(1.0 - (beta2 ** st_t))
                        step_size = lr_t / bc1
                        if decay_t is not None:
                            p.mul_(decay_t.to(dtype=p.dtype))
                        m.lerp_(g, 1.0 - beta1)
                        v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                        denom = (v.sqrt() / bc2_sqrt.to(dtype=v.dtype)).add_(eps)
                        p.add_(m / denom * (-step_size).to(dtype=p.dtype))
                    continue

                # Only enable fused kernel when all tensors in this group live on CUDA with floating dtype.
                can_fuse = use_fused and all(
                    t.device.type == "cuda" and t.is_floating_point() for t in params_with_grad
                )
                optim_F.adamw(
                    params_with_grad,
                    grads,
                    exp_avgs,
                    exp_avg_sqs,
                    [],
                    state_steps,
                    amsgrad=False,
                    beta1=beta1,
                    beta2=beta2,
                    lr=lr,
                    weight_decay=wd,
                    eps=eps,
                    maximize=False,
                    foreach=None if can_fuse else False,
                    capturable=False,
                    differentiable=False,
                    fused=can_fuse,
                )

        if cuda_muon_entries:
            entry_updates: List[List[Optional[torch.Tensor]]] = [
                [None] * len(ent[2]) for ent in cuda_muon_entries
            ]
            entry_scales: List[List[float]] = [
                [0.0] * len(ent[2]) for ent in cuda_muon_entries
            ]
            use_bf16_cuda = _cuda_bf16_supported()
            for (ns_steps, br, bc, src_dtype, b_dev), items in cuda_muon_buckets.items():
                k_tot = sum(int(it[2].size(0)) for it in items)
                work_dtype = torch.bfloat16 if use_bf16_cuda else src_dtype
                all_exact = all(it[6] == br and it[7] == bc for it in items)
                if all_exact:
                    stacked = torch.cat([it[2] for it in items], dim=0).to(dtype=work_dtype)
                else:
                    stacked = torch.zeros((k_tot, br, bc), dtype=work_dtype, device=b_dev)
                    off = 0
                    for _e_idx, _p_idx, mat_k, _trans, _rc, _cc, rn, cn in items:
                        k_n = mat_k.size(0)
                        stacked[off : off + k_n, :rn, :cn].copy_(mat_k)
                        off += k_n
                orth_all = zeropower_via_newtonschulz5(
                    stacked,
                    steps=ns_steps,
                    use_bf16_on_cuda=use_bf16_cuda,
                    use_compiled_cuda=True,
                )
                off = 0
                for e_idx, p_idx, mat_k, trans, r_c, c_c, rn, cn in items:
                    k_n = mat_k.size(0)
                    orth_k = orth_all[off : off + k_n, :rn, :cn]
                    off += k_n
                    if trans:
                        orth_k = orth_k.mT
                    qkv_c = cuda_muon_entries[e_idx][4]
                    if qkv_c > 1:
                        upd = orth_k.reshape(qkv_c * r_c, c_c)
                    else:
                        upd = orth_k.squeeze(0)
                    p_dst = cuda_muon_entries[e_idx][2][p_idx]
                    rms_sc = float(cuda_muon_entries[e_idx][1]["rms_scale"])
                    entry_updates[e_idx][p_idx] = upd.to(dtype=p_dst.dtype)
                    entry_scales[e_idx][p_idx] = rms_sc * math.sqrt(float(max(r_c, c_c)))

            for e_idx, (_g_idx, group, muon_params, _g_effs, _qkv_c) in enumerate(cuda_muon_entries):
                lr = float(group["lr"])
                wd = float(group["weight_decay"])
                upds = entry_updates[e_idx]
                scs = entry_scales[e_idx]
                if len(muon_params) > 1:
                    if wd != 0.0:
                        torch._foreach_mul_(muon_params, 1.0 - lr * wd)
                    valid_upds = [u for u in upds if u is not None]
                    torch._foreach_mul_(valid_upds, [-lr * sc for sc in scs])
                    torch._foreach_add_(muon_params, valid_upds)
                else:
                    p = muon_params[0]
                    upd = upds[0]
                    assert upd is not None
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(upd, alpha=-lr * scs[0])

        return loss
