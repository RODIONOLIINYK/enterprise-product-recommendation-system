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


def zeropower_via_newtonschulz5(
    grad: torch.Tensor,
    *,
    steps: int = 5,
    eps: float = 1e-7,
    use_bf16_on_cuda: bool = True,
) -> torch.Tensor:
    """Compute approximate orthogonal polar factor U V^T of a 2D matrix via 5-step Newton-Schulz.

    Uses `bfloat16` on bf16-capable CUDA GPUs (Tensor Cores) and `float32` on CPU/MPS.
    """
    if grad.ndim != 2:
        raise ValueError(f"Newton-Schulz expects a 2D matrix, got shape {tuple(grad.shape)}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    use_bf16 = (
        use_bf16_on_cuda
        and grad.device.type == "cuda"
        and torch.cuda.is_bf16_supported(including_emulation=False)
    )
    work_dtype = torch.bfloat16 if use_bf16 else torch.float32
    x = grad.to(dtype=work_dtype)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.mT

    # Normalize spectral norm <= 1 via Frobenius upper bound (zero-grad safe).
    norm = x.norm().clamp_min(eps)
    x = x / norm

    for _ in range(int(steps)):
        a = x @ x.mT
        b = _NS_B * a + _NS_C * (a @ a)
        x = _NS_A * x + b @ x

    if transposed:
        x = x.mT
    return x


MUON_HEAD_PREFIXES: Tuple[str, ...] = (
    "mlp_blocks.",
    "option_a_head.",
    "unseen_head.",
    "main_head.",
    "item_horizon_head.",
    "aux_60d_head.",
    "esmm_order_head.",
    "customer_cycle_head.",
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
    embedding_param_ids = set()
    for mod in model.modules():
        if isinstance(mod, nn.Embedding):
            for p in mod.parameters(recurse=False):
                embedding_param_ids.add(id(p))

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

        is_emb = pid in embedding_param_ids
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

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Any]] = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            if group.get("use_muon", False):
                beta = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                rms_scale = float(group["rms_scale"])
                qkv_chunks = int(group.get("qkv_chunks", 1))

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

                    buf.lerp_(grad, 1.0 - beta)
                    g_eff = grad.lerp(buf, beta) if nesterov else buf

                    if qkv_chunks > 1:
                        chunks = g_eff.chunk(qkv_chunks, dim=0)
                        orth_chunks = [zeropower_via_newtonschulz5(c, steps=ns_steps) for c in chunks]
                        upd = torch.cat(orth_chunks, dim=0)
                        rows = chunks[0].size(0)
                        cols = chunks[0].size(1)
                    else:
                        upd = zeropower_via_newtonschulz5(g_eff, steps=ns_steps)
                        rows, cols = p.size(0), p.size(1)

                    # Moonlight RMS scaling: matches AdamW's empirical ~0.2 update RMS so shared LR works cleanly.
                    scale = rms_scale * math.sqrt(float(max(rows, cols)))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(upd.to(dtype=p.dtype), alpha=-lr * scale)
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
                            if use_fused
                            else torch.zeros((), dtype=torch.float32)
                        )
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    exp_avgs.append(state["exp_avg"])
                    exp_avg_sqs.append(state["exp_avg_sq"])
                    state_steps.append(state["step"])

                if not params_with_grad:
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

        return loss
