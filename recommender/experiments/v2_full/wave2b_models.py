"""Wave 2B E2E neural architecture (`arm4_e2e_unseen_attn_aux`), Option A 70/30 Unseen Head, Pure Unseen metrics & OOF affine blend.

Built exclusively on the active single-stage E2E architecture (`Wave2BE2ERanker`) with the canonical
42-feature pruned schema (`cand_42 + CUST_7 + SEQ_5`):
  - Pruned schemas: `cand_42` (drops dead col 22 + weak `mgr_growth`; adds `extra_cand_5`), `CUST_7`
    (drops cols `1, 7, 9, 10`), `SEQ_5` (`(0, 1, 5, 6, 8)`, keeping `live_age` col `1` and dropping
    `gap_days`).
  - Pure Query `Q = v_bn` (`pure_v_query=True`): removes `candidate_mlp([v_bn, cand_42])` before
    cross-attention so candidate queries remain purely in the semantic product space matching
    history keys `Tokens 1..S = v_bn`, removing the duplicate tabular shortcut and reducing CPU latency.
  - Full-42 Cross-Attention Bias (`num_pairwise_bias_features=42`): expands `statistics_attention_weights`
    from 13 to all 42 candidate features (+1 constant intercept) paired with `SEQ_5 + CUST_7`.
  - Option A Dedicated Inference Unseen-Only Discovery Head (`OptionAUnseenHead`):
    - Takes `[v_bn, h_att, v_bn * h_att, cand_non_repeat_37]` (uses pure `v_bn`, NEVER `z_cand`,
      so masked customer-specific tabular features cannot leak past feature-group dropout!).
    - Applies per-basket 70/30 unscaled feature-group dropout during `model.training`:
        * 70% of baskets: all 37 non-repeat `cand_42` columns active.
        * 30% of baskets: only the 7 global product-level columns (`UNSEEN_37_GLOBAL_LOCAL_INDICES`)
          active; the 30 customer-specific non-repeat columns are zeroed, matching real cold-start
          distributions without inverted-dropout rescaling distortion.
        * 100% of 37 non-repeat columns active at inference (`eval()`).
    - Supervised strictly on `unseen_bn & allowed_bn` (`L_unseen_next + 0.3 * L_unseen_60d`).
  - 2-Parameter Customer-Grouped OOF Affine Calibration (`fit_oof_affine_unseen_blend`):
    - Fits `(a, b)` with `a > 0` for `s_blend = where(is_repeat, s_main, a * s_unseen + b)`
      using deterministic 2-fold customer-grouped CV and exact
      Top-K pre-filtering mathematically identical to full-pool ranking.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from recommender.experiments.static_enrichment.model import StaticEnrichedProductTower
from recommender.ranker import DEFAULT_SEQUENCE_LENGTH, RankerOutput
from recommender.sequences import DAYS_PER_YEAR, HISTORY_AGE_INDEX

from .extra_features import (
    CAND_42_NON_REPEAT_INDICES,
    NUM_CAND_42_FEATURES,
    NUM_CUST_7_FEATURES,
    SEQ_5_ACTIVE_INDICES,
    UNSEEN_37_GLOBAL_LOCAL_INDICES,
)
from .span_replenishment import (
    NUM_CUST_SPAN_FEATURES,
    NUM_ITEM_SPAN_FEATURES,
    NUM_SPANS_5,
    _LOG1P_10,
    compute_item_span_feats_from_params_torch,
)

# Current-as-of-today history-token status features appended ONLY to Cross-Attention `key_statistics`
# (SEQ_5 -> SEQ_10) when `span_replenishment_enabled=True` (`t_hist` / `V` stays 100% pure `v_bn`):
#   0. hist_item_expected_0_60d   = min(1, log1p(sum_{h=0..4} E_h^raw) / log1p(10))
#   1. hist_item_lapse_survival   = S_item(d) in (0, 1]
#   2. hist_item_today_due_z      = tanh((d - t1) / (2 * sigma))
#   3. hist_item_last10_share     = cand_44[..., 43]
#   4. hist_user_cat_share        = cand_44[..., 5]
NUM_HIST_SPAN_STATUS_FEATURES: int = 5

# Post-Transformer O(C) per-pool relative competition features (Approach A, no softmax_share, no g_pool):
# Main static (4): seen_neural_sim_z, seen_neural_sim_gap_max, last10_vs_max, last10_share
NUM_MAIN_STATIC_REL_FEATURES: int = 4
NUM_MAIN_SPAN_REL_FEATURES: int = 2    # (item_expected_share_h, item_expected_vs_max_h)
# Option A rel_vs_max (7): industry_affinity, recent3_lift, same_basket_lift,
#                          mgr_30d, mgr_ind_90d, region_90d, full_cf_recency_weighted
OPTION_A_REL_MAX_INDICES: Tuple[int, ...] = (9, 25, 30, 37, 38, 39, 41)
NUM_OPTION_A_STATIC_REL_FEATURES: int = 2 + len(OPTION_A_REL_MAX_INDICES)  # 2 neural + 7 rel_vs_max = 9


def _compute_pool_z_and_gap_max(scores: torch.Tensor, pool_mask: torch.Tensor) -> torch.Tensor:
    """Compute bounded per-pool `(z_norm, gap_to_max_norm)` in `float32` strictly over `pool_mask`.

    Returns `(B, C, 2)` with:
      - `z_norm` in `[-1, 1]` = `clamp((s - mean) / (3 * std), -1, 1)` (0 when pool has < 2 items)
      - `gap_norm` in `[-1, 0]` = `tanh((s - max) / 2)` (0 for the #1 item or outside `pool_mask`)
    """
    m = pool_mask.bool()
    m_f = m.float()
    s_f = scores.float()
    cnt = m_f.sum(dim=-1, keepdim=True)
    safe_cnt = cnt.clamp_min(1.0)
    mean = (s_f * m_f).sum(dim=-1, keepdim=True) / safe_cnt
    var = (((s_f - mean) ** 2) * m_f).sum(dim=-1, keepdim=True) / safe_cnt
    std = torch.sqrt(var + 1e-6)
    z_norm = torch.where(m & (cnt > 1.5), ((s_f - mean) / (3.0 * std)).clamp(-1.0, 1.0), torch.zeros_like(s_f))

    neg_inf = torch.full_like(s_f, -1e9)
    s_max = torch.where(m, s_f, neg_inf).max(dim=-1, keepdim=True).values
    gap_norm = torch.where(m & (cnt > 0.5), torch.tanh((s_f - s_max) / 2.0), torch.zeros_like(s_f))
    return torch.stack([z_norm, gap_norm], dim=-1)


def _compute_pool_rel_max(vals: torch.Tensor, pool_mask: torch.Tensor) -> torch.Tensor:
    """Compute bounded per-pool `pos(x) / max_pool(pos(x))` in `[0, 1]` strictly over `pool_mask`."""
    m = pool_mask.bool().unsqueeze(-1)
    pos = torch.where(m, vals.float().clamp_min(0.0), torch.zeros_like(vals, dtype=torch.float32))
    vmax = pos.max(dim=1, keepdim=True).values
    return torch.where(m & (vmax > 1e-6), (pos / vmax.clamp_min(1e-6)).clamp(0.0, 1.0), torch.zeros_like(pos))


class PerSpanFiLM(nn.Module):
    """Feature-wise Linear Modulation per time span: `(1 + gamma_h) * x + beta_h`, zero-initialized."""

    def __init__(self, num_spans: int, dim: int) -> None:
        super().__init__()
        self.num_spans = int(num_spans)
        self.dim = int(dim)
        self.gamma = nn.Parameter(torch.zeros((self.num_spans, self.dim), dtype=torch.float32))
        self.beta = nn.Parameter(torch.zeros((self.num_spans, self.dim), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Restore active AMP dtype (e.g. bf16) after LayerNorm's FP32 promotion so 5-span FiLM/GELU/readout
        # stay in bf16 (~2x less activation VRAM/HBM on L4 & TPU without losing LayerNorm stability).
        dev_type = x.device.type
        if dev_type in ("cuda", "xla") and torch.is_autocast_enabled(dev_type):
            ac_dtype = torch.get_autocast_dtype(dev_type)
            if x.dtype != ac_dtype:
                x = x.to(dtype=ac_dtype)
        if x.ndim == 3:
            g = self.gamma.to(dtype=x.dtype).unsqueeze(0)
            b = self.beta.to(dtype=x.dtype).unsqueeze(0)
        elif x.ndim == 4:
            g = self.gamma.to(dtype=x.dtype).view(1, 1, self.num_spans, self.dim)
            b = self.beta.to(dtype=x.dtype).view(1, 1, self.num_spans, self.dim)
        else:
            raise ValueError(f"Expected 3D or 4D tensor for PerSpanFiLM, got shape {tuple(x.shape)}")
        return (1.0 + g) * x + b


class PerSpanLinearOut(nn.Module):
    """Independent per-span linear output head: `sum_d h[..., s, d] * W[s, d] + b[s]`."""

    def __init__(self, num_spans: int, in_dim: int) -> None:
        super().__init__()
        self.num_spans = int(num_spans)
        self.in_dim = int(in_dim)
        self.weight = nn.Parameter(torch.empty((self.num_spans, self.in_dim), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros((self.num_spans,), dtype=torch.float32))
        bound = 1.0 / math.sqrt(float(max(1, self.in_dim)))
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # Always compute final readout logits in float32 (cost ~1.5 MB) to avoid 7-bit bf16 quantization
        # on [-16, -4] Option A / Main logits while keeping PerSpanFiLM hidden activations in bf16.
        hf = h.float()
        w = self.weight.float()
        b = self.bias.float()
        if hf.ndim == 3:
            return (hf * w.unsqueeze(0)).sum(dim=-1) + b.unsqueeze(0)
        if hf.ndim == 4:
            return (hf * w.view(1, 1, self.num_spans, self.in_dim)).sum(dim=-1) + b.view(1, 1, self.num_spans)
        raise ValueError(f"Expected 3D or 4D tensor for PerSpanLinearOut, got shape {tuple(h.shape)}")


class ESMMGateMLP(nn.Module):
    """Dedicated per-span scalar ESMM gate MLP with LayerNorm + PerSpanFiLM + PerSpanLinearOut."""

    def __init__(
        self,
        in_dim: int,
        *,
        hidden_dim: int = 64,
        num_spans: int = 5,
        dropout: float = 0.1,
        init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_spans = int(num_spans)
        self.fc_in = nn.Linear(self.in_dim, self.hidden_dim)
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.span_film = PerSpanFiLM(self.num_spans, self.hidden_dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(float(dropout))
        self.span_out = PerSpanLinearOut(self.num_spans, self.hidden_dim)
        with torch.no_grad():
            self.span_out.bias.fill_(float(init_bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, in_dim) -> (B, S)
        h = self.fc_in(x)
        h = self.norm(h)
        h = self.span_film(h)
        h = self.drop(self.act(h))
        return self.span_out(h)


def _run_span_mlp(
    mlp_blocks: nn.ModuleList,
    static_in: torch.Tensor,
    span_in: Optional[torch.Tensor] = None,
    *,
    item_span_in: Optional[torch.Tensor] = None,
    cust_span_in: Optional[torch.Tensor] = None,
    num_spans: Optional[int] = None,
    include_span_eye: bool = True,
    span_films: Optional[nn.ModuleList] = None,
) -> torch.Tensor:
    """Run standard `mlp_blocks` across all S spans via exact factored linear-split on block 0 + optional PerSpanFiLM."""
    b0 = mlp_blocks[0]
    lin0: nn.Linear = b0[0]  # type: ignore[assignment]
    d_s = static_in.size(-1)
    h = F.linear(static_in, lin0.weight[:, :d_s], lin0.bias).unsqueeze(2)
    if span_in is not None:
        h = h + F.linear(span_in.to(dtype=static_in.dtype), lin0.weight[:, d_s:])
    else:
        col = d_s
        if item_span_in is not None:
            d_i = item_span_in.size(-1)
            h = h + F.linear(item_span_in.to(dtype=static_in.dtype), lin0.weight[:, col : col + d_i])
            col += d_i
        if cust_span_in is not None:
            d_c = cust_span_in.size(-1)
            h = h + F.linear(cust_span_in.to(dtype=static_in.dtype), lin0.weight[:, col : col + d_c]).unsqueeze(1)
            col += d_c
        if include_span_eye:
            s_dim = int(num_spans) if num_spans is not None else int(lin0.weight.size(1) - col)
            w_eye = lin0.weight[:, col : col + s_dim]
            h = h + w_eye.to(dtype=h.dtype).transpose(0, 1).view(1, 1, s_dim, -1)
            col += s_dim
        if col != lin0.weight.size(1):
            raise ValueError(f"_run_span_mlp weight column mismatch: consumed {col}, expected {lin0.weight.size(1)}")
    # Apply block 0 post-linear layers (injecting PerSpanFiLM right after LayerNorm when provided)
    b0_rest = list(b0)[1:]
    for sub_i, sub in enumerate(b0_rest):
        h = sub(h)
        if span_films is not None and sub_i == 0:
            h = span_films[0](h)
    for blk_i, block in enumerate(list(mlp_blocks)[1:], start=1):
        if span_films is not None:
            blk_subs = list(block)
            for sub_i, sub in enumerate(blk_subs):
                h = sub(h)
                if sub_i == 1:  # right after LayerNorm (index 1: Linear=0, LN=1, GELU=2, Dropout=3)
                    h = span_films[blk_i](h)
        else:
            h = block(h)
    return h


def _autocast_disabled_ctx(device: torch.device):
    """Return a context manager disabling AMP autocast safely across CUDA, CPU, MPS, XLA, and TPU."""
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    if device.type in ("xla", "tpu"):
        try:
            return torch.amp.autocast(device_type="xla", enabled=False)
        except Exception:
            try:
                import torch_xla.amp as xla_amp  # type: ignore

                return xla_amp.autocast(device, enabled=False)
            except Exception:
                return torch.amp.autocast(device_type="cpu", enabled=False)
    return torch.amp.autocast(device_type="cpu", enabled=False)


class OptionAUnseenHead(nn.Module):
    """Inference-capable Unseen-Only Discovery Head with per-basket 70/30 feature-group dropout."""

    def __init__(
        self,
        *,
        d_model: int = 128,
        non_repeat_indices: Sequence[int] = CAND_42_NON_REPEAT_INDICES,
        global_local_indices: Sequence[int] = UNSEEN_37_GLOBAL_LOCAL_INDICES,
        mlp_widths: Sequence[int] = (384, 192, 96),
        cold_dropout_prob: float = 0.30,
        aux_60d_enabled: bool = True,
        num_item_future_horizons: int = 0,
        num_cust_mlp_features: int = 0,
        span_one_hot_enabled: bool = False,
        span_extra_features: int = 0,
        static_extra_features: int = 0,
    ):
        super().__init__()
        if not (0.0 <= float(cold_dropout_prob) <= 1.0):
            raise ValueError(f"cold_dropout_prob must be in [0, 1], got {cold_dropout_prob}")
        self.d_model = int(d_model)
        self.non_repeat_indices: Tuple[int, ...] = tuple(int(i) for i in non_repeat_indices)
        self.global_local_indices: Tuple[int, ...] = tuple(int(i) for i in global_local_indices)
        self.num_non_repeat = len(self.non_repeat_indices)
        self.cold_dropout_prob = float(cold_dropout_prob)
        self.aux_60d_enabled = bool(aux_60d_enabled)
        self.num_item_future_horizons = int(num_item_future_horizons)
        self.num_cust_mlp_features = int(num_cust_mlp_features)
        self.span_one_hot_enabled = bool(span_one_hot_enabled)
        self.span_extra_features = int(span_extra_features) if self.span_one_hot_enabled else 0
        self.factored_block0_span_film = bool(self.span_one_hot_enabled and self.span_extra_features == 0)
        self.static_extra_features = int(static_extra_features)
        self.rel_max_local_indices: Tuple[int, ...] = tuple(
            self.non_repeat_indices.index(i) for i in OPTION_A_REL_MAX_INDICES if i in self.non_repeat_indices
        )
        self.num_spans: int = (1 + self.num_item_future_horizons) if self.span_one_hot_enabled else 1
        self._non_repeat_slice: Optional[Tuple[int, int]] = (
            (self.non_repeat_indices[0], self.non_repeat_indices[-1] + 1)
            if (
                self.non_repeat_indices
                and self.non_repeat_indices == tuple(range(self.non_repeat_indices[0], self.non_repeat_indices[-1] + 1))
            )
            else None
        )
        self.register_buffer(
            "_non_repeat_idx",
            torch.tensor(self.non_repeat_indices, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_rel_max_local_idx",
            torch.tensor(self.rel_max_local_indices, dtype=torch.long),
            persistent=False,
        )

        global_mask = torch.zeros(self.num_non_repeat, dtype=torch.float32)
        global_mask[list(self.global_local_indices)] = 1.0
        self.register_buffer("global_only_mask", global_mask, persistent=False)

        total_in = (
            self.d_model * 3
            + self.num_non_repeat
            + self.num_cust_mlp_features
            + self.static_extra_features
            + self.span_extra_features
        )
        self.mlp_blocks = nn.ModuleList()
        prev = total_in
        for idx, width in enumerate(mlp_widths):
            w = int(width)
            dp = 0.25 if idx == 0 else (0.1 if idx == len(mlp_widths) - 1 else 0.2)
            self.mlp_blocks.append(
                nn.Sequential(
                    nn.Linear(prev, w),
                    nn.LayerNorm(w),
                    nn.GELU(),
                    nn.Dropout(dp),
                )
            )
            prev = w
        self.span_films: Optional[nn.ModuleList] = (
            nn.ModuleList([PerSpanFiLM(self.num_spans, int(w)) for w in mlp_widths])
            if self.span_one_hot_enabled
            else None
        )
        self.span_out: Optional[PerSpanLinearOut] = (
            PerSpanLinearOut(self.num_spans, prev) if self.span_one_hot_enabled else None
        )
        self.main_head: Optional[nn.Linear] = nn.Linear(prev, 1) if not self.span_one_hot_enabled else None
        self.aux_60d_head: Optional[nn.Linear] = nn.Linear(prev, 1) if self.aux_60d_enabled else None
        # When 5-span mode is active, `span_out` scores all 5 spans (no separate item_horizon_head).
        self.item_horizon_head: Optional[nn.Linear] = (
            nn.Linear(prev, self.num_item_future_horizons)
            if (self.num_item_future_horizons > 0 and not self.span_one_hot_enabled)
            else None
        )

    def select_non_repeat(self, candidate_features: torch.Tensor) -> torch.Tensor:
        if self._non_repeat_slice is not None:
            s0, s1 = self._non_repeat_slice
            return candidate_features[..., s0:s1]
        return candidate_features.index_select(-1, self._non_repeat_idx)

    def apply_feature_group_dropout(
        self,
        unseen_tab: torch.Tensor,
        *,
        force_cold_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply unscaled 70/30 per-basket feature-group masking during training.

        Returns `(masked_unseen_tab, is_cold_branch_bool)` where `is_cold_branch_bool` has shape `(B,)`.
        At inference (`not self.training` and `force_cold_mask is None`), returns `unseen_tab` unchanged.
        Branchless (zero `.any()` device-to-host sync).
        """
        b_size = unseen_tab.size(0)
        device = unseen_tab.device
        if force_cold_mask is not None:
            cold_b = force_cold_mask.to(device=device, dtype=torch.bool)
        elif self.training and self.cold_dropout_prob > 0.0:
            cold_b = torch.rand(b_size, device=device) < self.cold_dropout_prob
        else:
            return unseen_tab, torch.zeros(b_size, dtype=torch.bool, device=device)

        keep_cold = self.global_only_mask.to(dtype=unseen_tab.dtype, device=device).view(1, 1, -1)
        per_basket_mask = torch.where(cold_b.view(b_size, 1, 1), keep_cold, 1.0)
        return unseen_tab * per_basket_mask, cold_b

    def forward(
        self,
        *,
        v_exp: torch.Tensor,               # (B, C, d_model) pure product vectors (NO z_cand!)
        h_att: torch.Tensor,               # (B, C, d_model) attended memory context
        candidate_features: torch.Tensor,  # (B, C, F_cand)
        force_cold_mask: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        unseen_tab = self.select_non_repeat(candidate_features)
        unseen_tab, _ = self.apply_feature_group_dropout(unseen_tab, force_cold_mask=force_cold_mask)
        logits, aux = self.score_masked(v_exp, h_att, unseen_tab, return_aux)
        return (logits, aux) if return_aux else logits

    def score_masked(self, v_exp, h_att, unseen_tab, return_aux, cust_mlp_feats=None):
        logits, aux_logits, _ = self.score_masked_with_horizons(
            v_exp, h_att, unseen_tab, return_aux, cust_mlp_feats=cust_mlp_feats
        )
        return logits, aux_logits

    def score_masked_with_horizons(
        self,
        v_exp,
        h_att,
        unseen_tab,
        return_aux,
        cust_mlp_feats=None,
        span_cust_feats=None,
        static_rel_feats=None,
        return_hidden: bool = False,
    ):
        target_dtype = h_att.dtype
        v_in = v_exp.to(dtype=target_dtype)
        parts = [v_in, h_att, v_in * h_att, unseen_tab.to(dtype=target_dtype)]
        if self.num_cust_mlp_features > 0:
            if cust_mlp_feats is None:
                raise ValueError("cust_mlp_feats is required when num_cust_mlp_features > 0.")
            parts.append(cust_mlp_feats.to(dtype=target_dtype))
        if self.static_extra_features > 0:
            if static_rel_feats is None:
                parts.append(
                    torch.zeros(
                        (v_exp.size(0), v_exp.size(1), self.static_extra_features),
                        dtype=target_dtype,
                        device=v_exp.device,
                    )
                )
            else:
                parts.append(static_rel_feats.to(dtype=target_dtype))
        static_in = torch.cat(parts, dim=-1)

        if self.span_one_hot_enabled:
            assert self.span_out is not None and self.span_films is not None
            if self.factored_block0_span_film:
                # Factored Block 0 Linear+LN ONCE (skips 5x duplication of largest 430->384 matmul),
                # then fans out via PerSpanFiLM(5) before GELU in Block 0 AND parallel Blocks 1..N!
                b0 = self.mlp_blocks[0]
                h0 = b0[1](b0[0](static_in))  # (B, C, w0)
                h = self.span_films[0](h0.unsqueeze(2))  # (B, C, 5, w0) via clean broadcasting
                for sub in list(b0)[2:]:
                    h = sub(h)
                for blk_i, block in enumerate(list(self.mlp_blocks)[1:], start=1):
                    blk_subs = list(block)
                    for sub_i, sub in enumerate(blk_subs):
                        h = sub(h)
                        if sub_i == 1:  # right after LayerNorm, before GELU
                            h = self.span_films[blk_i](h)
                hidden_s = h  # (B, C, 5, prev)
            else:
                b_size = static_in.size(0)
                c_sp: Optional[torch.Tensor] = None
                if self.span_extra_features > 0:
                    if span_cust_feats is None:
                        c_sp = torch.zeros(
                            (b_size, self.num_spans, self.span_extra_features),
                            dtype=static_in.dtype,
                            device=static_in.device,
                        )
                    else:
                        c_sp = span_cust_feats.to(dtype=static_in.dtype)
                hidden_s = _run_span_mlp(
                    self.mlp_blocks,
                    static_in,
                    cust_span_in=c_sp,
                    num_spans=self.num_spans,
                    include_span_eye=False,
                    span_films=self.span_films,
                )  # (B, C, 5, prev)
            all_logits = self.span_out(hidden_s)  # (B, C, 5)
            logits = all_logits[..., 0]
            horizon_logits = all_logits[..., 1:] if self.num_item_future_horizons > 0 else None
            aux_logits = (
                self.aux_60d_head(hidden_s[:, :, 0, :]).squeeze(-1)
                if (return_aux and self.aux_60d_head is not None)
                else None
            )
            if return_hidden:
                return logits, aux_logits, horizon_logits, hidden_s
            return logits, aux_logits, horizon_logits

        hidden = static_in
        for block in self.mlp_blocks:
            hidden = block(hidden)
        assert self.main_head is not None
        logits = self.main_head(hidden).squeeze(-1)
        aux_logits = self.aux_60d_head(hidden).squeeze(-1) if return_aux and self.aux_60d_head is not None else None
        horizon_logits = self.item_horizon_head(hidden) if self.item_horizon_head is not None else None
        if return_hidden:
            n_spans = 1 + (self.num_item_future_horizons if horizon_logits is not None else 0)
            hidden_s = hidden.unsqueeze(2).expand(-1, -1, n_spans, -1)
            return logits, aux_logits, horizon_logits, hidden_s
        return logits, aux_logits, horizon_logits


class _Wave2BCandidateAttention(nn.Module):
    def _compute_bilinear_attention_bias(
        self,
        cand_bias_feats: torch.Tensor,
        key_statistics: torch.Tensor,
        k_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute exact bilinear attention bias `(B, H, C, M)` without `F.pad` copies.

        Splits `W = statistics_attention_weights` `(H, 1 + F, K)` into intercept `w0` `(H, K)` and
        feature weights `w_f` `(H, F, K)` and automatically picks the lower-FLOP / lower-memory
        contraction order (`right-associated` when `F * M <= K * (F + M)`, e.g. `SEQ_10 + CUST_9`).
        """
        b_size, c_slate, f_bias = cand_bias_feats.shape
        m_len, k_stat = key_statistics.shape[1], key_statistics.shape[2]
        w = self.statistics_attention_weights
        w0 = w[:, 0, :]    # (H, K)
        w_f = w[:, 1:, :]  # (H, F, K)

        # Intercept term (independent of C): (B, M, K) @ (K, H) -> (B, H, 1, M)
        bias0 = F.linear(key_statistics, w0).transpose(1, 2).unsqueeze(2)

        if f_bias * m_len <= k_stat * (f_bias + m_len):
            # Right-associate: (B, M, K) @ (K, H*F) -> (B, F, H*M), then single BMM (B, C, F) @ (B, F, H*M)
            wk = (
                F.linear(key_statistics, w_f.reshape(self.num_heads * f_bias, k_stat))
                .view(b_size, m_len, self.num_heads, f_bias)
                .permute(0, 3, 2, 1)
                .reshape(b_size, f_bias, self.num_heads * m_len)
            )
            bias_f = (
                torch.bmm(cand_bias_feats.to(dtype=wk.dtype), wk)
                .view(b_size, c_slate, self.num_heads, m_len)
                .permute(0, 2, 1, 3)
            )
        else:
            # Left-associate without F.pad: ((B, 1, C, F) @ (H, F, K)) @ (B, 1, K, M)
            coeffs = cand_bias_feats[:, None] @ w_f
            bias_f = coeffs @ key_statistics.transpose(-1, -2)[:, None]

        bias = bias_f + bias0.to(dtype=bias_f.dtype)
        return bias.masked_fill(k_mask[:, None, None, :], -torch.inf)

    def _attend_candidates(
        self,
        v_exp,
        candidate_features,
        memory,
        k_mask,
        key_statistics,
        return_diagnostics,
        *,
        v_shared: Optional[torch.Tensor] = None,
    ):
        b_size, c_slate = candidate_features.shape[:2]
        if self.pure_v_query:
            z_cand = v_exp
        else:
            assert self.candidate_mlp is not None and self.candidate_norm is not None
            z_cand = self.candidate_norm(v_exp + self.candidate_mlp(torch.cat([v_exp, candidate_features], dim=-1)))

        cand_bias_feats = candidate_features[..., : self.num_pairwise_bias_features]
        bias = self._compute_bilinear_attention_bias(cand_bias_feats, key_statistics, k_mask)

        # Fast exact SDPA path for Pure-Q (`pure_v_query=True`, `not return_diagnostics`):
        # 1. Projects `v_bn` ONCE (`(C, D)` -> `(1, H, C, d_h)`) instead of `(B*C, D)` (128x fewer Q-proj FLOPs).
        # 2. Fuses K+V projection in one GEMM over `(B, M, D)`.
        # 3. On CUDA, pads `M=33 -> 40` (multiple of 8) with `-inf` bias to unlock CUTLASS Memory-Efficient SDPA.
        mha = self.cross_attention
        if (
            self.pure_v_query
            and not return_diagnostics
            and v_shared is not None
            and getattr(mha, "_qkv_same_embed_dim", False)
            and mha.in_proj_weight is not None
        ):
            d_m = self.d_model
            n_h = self.num_heads
            d_h = d_m // n_h
            m_len = memory.size(1)
            w_q = mha.in_proj_weight[:d_m]
            w_kv = mha.in_proj_weight[d_m:]
            b_q = mha.in_proj_bias[:d_m] if mha.in_proj_bias is not None else None
            b_kv = mha.in_proj_bias[d_m:] if mha.in_proj_bias is not None else None

            q_1 = F.linear(v_shared, w_q, b_q).view(1, c_slate, n_h, d_h).transpose(1, 2)
            q = q_1.expand(b_size, -1, -1, -1)
            kv = F.linear(memory, w_kv, b_kv).view(b_size, m_len, 2, n_h, d_h)
            k = kv[:, :, 0].transpose(1, 2)
            v = kv[:, :, 1].transpose(1, 2)
            sdpa_bias = bias.to(dtype=q.dtype)
            if memory.device.type == "cuda" and (m_len % 8) != 0:
                pad_m = 8 - (m_len % 8)
                k = F.pad(k, (0, 0, 0, pad_m))
                v = F.pad(v, (0, 0, 0, pad_m))
                sdpa_bias = F.pad(sdpa_bias, (0, pad_m), value=-torch.inf)
            drop_p = float(mha.dropout) if self.training else 0.0
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_bias, dropout_p=drop_p)
            h_att = mha.out_proj(attn_out.transpose(1, 2).reshape(b_size, c_slate, d_m))
            h_att = torch.nan_to_num(h_att, nan=0.0)
            return z_cand, h_att, None

        attention_bias = bias.reshape(b_size * self.num_heads, c_slate, memory.size(1)).to(z_cand.dtype)
        h_att, attn_w = mha(
            query=z_cand,
            key=memory,
            value=memory,
            attn_mask=attention_bias,
            need_weights=return_diagnostics,
            average_attn_weights=True,
        )
        h_att = torch.nan_to_num(h_att, nan=0.0)
        return z_cand, h_att, attn_w

    def _score_unseen(
        self,
        v_exp,
        features,
        h_att,
        memory,
        k_mask,
        key_statistics,
        force_cold_mask,
        return_aux,
        cust_mlp_feats=None,
        span_cust_feats=None,
        unseen_pool_mask=None,
        return_hidden: bool = False,
        return_cold_mask: bool = False,
        v_shared: Optional[torch.Tensor] = None,
    ):
        head = self.option_a_head
        unseen_tab, cold = head.apply_feature_group_dropout(
            head.select_non_repeat(features), force_cold_mask=force_cold_mask
        )
        # Reuse the main attention for warm baskets. Cold baskets must mask both
        # the candidate query and its statistics bias before attending to memory.
        # On XLA or torch.compile, stay 100% static-shape & branchless (zero host sync / graph break).
        cold_active = (self.training and head.cold_dropout_prob > 0.0) or (force_cold_mask is not None)
        if cold_active:
            is_static_backend = (
                features.device.type == "xla"
                or (hasattr(torch, "compiler") and bool(torch.compiler.is_compiling()))
            )
            if is_static_backend:
                if head._non_repeat_slice is not None:
                    s0, s1 = head._non_repeat_slice
                    parts_cf = []
                    if s0 > 0:
                        parts_cf.append(torch.zeros_like(features[..., :s0]))
                    parts_cf.append(unseen_tab)
                    if s1 < features.size(-1):
                        parts_cf.append(torch.zeros_like(features[..., s1:]))
                    cold_features = torch.cat(parts_cf, dim=-1)
                else:
                    cold_features = torch.zeros_like(features)
                    cold_features.index_copy_(-1, head._non_repeat_idx, unseen_tab)
                _, cold_context, _ = self._attend_candidates(
                    v_exp, cold_features, memory, k_mask, key_statistics, False, v_shared=v_shared
                )
                cold_3d = cold.view(-1, 1, 1)
                h_att = torch.where(cold_3d, cold_context, h_att)
                if cust_mlp_feats is not None:
                    cust_mlp_feats = torch.where(cold_3d, torch.zeros_like(cust_mlp_feats), cust_mlp_feats)
                if span_cust_feats is not None:
                    span_cust_feats = torch.where(cold.view(-1, 1, 1), torch.zeros_like(span_cust_feats), span_cust_feats)
            elif bool(cold.any()):
                cold_features = torch.zeros_like(features[cold])
                if head._non_repeat_slice is not None:
                    s0, s1 = head._non_repeat_slice
                    cold_features[..., s0:s1] = unseen_tab[cold]
                else:
                    cold_features[..., head._non_repeat_idx] = unseen_tab[cold]
                _, cold_context, _ = self._attend_candidates(
                    v_exp[cold], cold_features, memory[cold], k_mask[cold], key_statistics[cold], False, v_shared=v_shared
                )
                h_att = h_att.clone()
                h_att[cold] = cold_context
                if cust_mlp_feats is not None:
                    cust_mlp_feats = cust_mlp_feats.clone()
                    cust_mlp_feats[cold] = 0.0
                if span_cust_feats is not None:
                    span_cust_feats = span_cust_feats.clone()
                    span_cust_feats[cold] = 0.0

        static_rel_feats: Optional[torch.Tensor] = None
        if head.static_extra_features > 0:
            if unseen_pool_mask is None:
                u_mask = features[..., 0] <= 0.5
            else:
                u_mask = unseen_pool_mask.bool()
            s_unseen = (v_exp.float() * h_att.float()).sum(dim=-1) / math.sqrt(float(head.d_model))
            u_neural_2 = _compute_pool_z_and_gap_max(s_unseen, u_mask)
            if head.rel_max_local_indices:
                u_rel_tab = _compute_pool_rel_max(unseen_tab.index_select(-1, head._rel_max_local_idx), u_mask)
                static_rel_feats = torch.cat([u_neural_2, u_rel_tab], dim=-1).to(dtype=v_exp.dtype)
            else:
                static_rel_feats = u_neural_2.to(dtype=v_exp.dtype)

        res = head.score_masked_with_horizons(
            v_exp,
            h_att,
            unseen_tab,
            return_aux,
            cust_mlp_feats=cust_mlp_feats,
            span_cust_feats=span_cust_feats,
            static_rel_feats=static_rel_feats,
            return_hidden=return_hidden,
        )
        if return_cold_mask:
            return (*res, cold)
        return res


def _combine_esmm_logp_with_cond(gate_logp: torch.Tensor, cond_logit: torch.Tensor) -> torch.Tensor:
    """Compute exact joint logit `logit(exp(gate_logp) * sigmoid(cond_logit))` stably in `float32`.

    Always returns `float32` (never truncating joint logits back to 7-bit `bf16` mantissa),
    preserving `-inf` masks without underflow or NaN.
    """
    cond_f = cond_logit.float()
    finite_mask = torch.isfinite(cond_f)
    safe_cond = torch.where(finite_mask, cond_f, torch.zeros_like(cond_f))
    log_p = gate_logp.float() + F.logsigmoid(safe_cond)
    # Split at -ln(2): -expm1(log_p) is exact near 0; log1p(-exp(log_p)) is exact for large negative log_p.
    neg_ln2 = -0.6931471805599453
    log_p_high = log_p.clamp_max(-1e-7)
    log_p_low = log_p.clamp_max(neg_ln2)
    log_1mp = torch.where(
        log_p > neg_ln2,
        torch.log((-torch.expm1(log_p_high)).clamp_min(1e-30)),
        torch.log1p(-torch.exp(log_p_low)),
    )
    joint = log_p - log_1mp
    return torch.where(finite_mask, joint, cond_f)


def combine_esmm_logits(order_logit: torch.Tensor, cond_logit: torch.Tensor) -> torch.Tensor:
    """Compute exact joint logit `logit(sigmoid(order_logit) * sigmoid(cond_logit))` stably."""
    return _combine_esmm_logp_with_cond(F.logsigmoid(order_logit.float()), cond_logit)


def combine_esmm_unseen_logits(
    order_logit: torch.Tensor,
    any_unseen_logit: torch.Tensor,
    cond_unseen_logit: torch.Tensor,
    has_seen: torch.Tensor,
) -> torch.Tensor:
    """Compute exact 3-factor unseen logit `logit(p_order * p_any_unseen * p_unseen)` stably.

    For cold-start customers (`~has_seen`), `p_any_unseen` is exact `1.0` (`log(1.0) = 0.0`).
    """
    ord_logp = F.logsigmoid(order_logit.float())
    un_gate_logp = torch.where(
        has_seen.bool(),
        F.logsigmoid(any_unseen_logit.float()),
        torch.zeros_like(ord_logp),
    )
    return _combine_esmm_logp_with_cond(ord_logp + un_gate_logp, cond_unseen_logit)


ESMM_UNSEEN_AFFINITY_INDICES: Tuple[int, ...] = (25, 30, 37, 41)
ESMM_LOG_NORM_CAP: float = float(np.log(51.0))
ESMM_SEEN_COUNT_LOG_CAP: float = float(np.log(101.0))

TOP32_PRM_K: int = 32
TOP32_PRM_PARTNER_K: int = 16

NUM_PRODUCT_PAIRWISE_EDGES: int = 7
# Channel layout of `(C, C, 7)` float16 pairwise product edge table:
#   0: same_basket_pmi         (strictly train-only < TRAIN_CUTOFF_V2 positive PMI, tanh(pmi_pos/3) in [0, 1])
#   1: same_category           ((cat[i] == cat[j]) & (cat[i] > 0))
#   2: same_subcategory        ((sub[i] == sub[j]) & (sub[i] > 0))
#   3: same_viscosity          (cosine overlap of active 33D viscosity grades [31:64], excluding NONE col 64)
#   4: same_business_line      ((line[i] == line[j]) & (line[i] > 0))
#   5: same_application_domain (cosine overlap of active 10D app domains [20:30], excluding OTHER col 30)
#   6: same_tier               ((tier[i] == tier[j]) & (tier[i] > 0))
PRM_CLONE_STATIC_EDGE_INDICES: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)
PRM_COP_FULL_EDGE_INDICES: Tuple[int, ...] = (0, 1, 2, 4, 5)
PRM_COP_PMI_ONLY_EDGE_INDICES: Tuple[int, ...] = (0,)
_LOG1P_365: float = math.log1p(365.0)


@torch.no_grad()
def build_product_pairwise_edges(
    prod_inputs: Mapping[str, Any],
    train_target_bn: Optional[torch.Tensor] = None,
    *,
    pmi_shrink_k: float = 5.0,
) -> torch.Tensor:
    """Build `(C, C, 7)` float16 pairwise product edge table strictly from static specs + train baskets.

    Zero validation/test data is ever touched (`train_target_bn` must be strictly `< TRAIN_CUTOFF_V2`).
    Diagonal `(i == j)` is always `0.0`.
    """
    demand = torch.as_tensor(prod_inputs["demand_features"], dtype=torch.float32)
    c_num = int(demand.size(0))
    attr_ids = prod_inputs.get("attr_ids") or {}
    eye = torch.eye(c_num, dtype=torch.bool)

    # Channel 0: Train-only empirical positive same-basket PMI shrunk by c_ij / (c_ij + k)
    pmi_norm = torch.zeros((c_num, c_num), dtype=torch.float32)
    if train_target_bn is not None and int(train_target_bn.size(0)) > 0:
        y_tr = torch.as_tensor(train_target_bn, dtype=torch.float32)
        if int(y_tr.size(1)) == c_num:
            n_tr = float(y_tr.size(0))
            co = y_tr.t() @ y_tr
            co.fill_diagonal_(0.0)
            cnt = y_tr.sum(dim=0)
            p_i = (cnt + 1.0) / (n_tr + 2.0)
            p_ij = co / max(n_tr, 1.0)
            denom = (p_i[:, None] * p_i[None, :]).clamp_min(1e-12)
            raw_pmi = torch.log((p_ij / denom).clamp_min(1e-12)).clamp_min(0.0)
            shrink = co / (co + float(pmi_shrink_k))
            pmi_norm = torch.tanh((shrink * raw_pmi) / 3.0)
            pmi_norm.masked_fill_(eye, 0.0)

    def _same_attr(key: str) -> torch.Tensor:
        if key not in attr_ids:
            return torch.zeros((c_num, c_num), dtype=torch.float32)
        a = torch.as_tensor(attr_ids[key], dtype=torch.long)
        # Exclude both `<NONE>` (id 0) and `<OOV>` (id 1) so distinct post-cutoff OOV values never collide.
        same = (a[:, None] == a[None, :]) & (a[:, None] > 1) & (~eye)
        return same.float()

    def _slice_cos(s0: int, s1: int) -> torch.Tensor:
        if int(demand.size(1)) < s1:
            return torch.zeros((c_num, c_num), dtype=torch.float32)
        sub = demand[:, s0:s1].clamp_min(0.0)
        norm = sub.norm(p=2, dim=-1, keepdim=True)
        has = norm.squeeze(-1) > 1e-6
        unit = torch.where(has[:, None], sub / norm.clamp_min(1e-6), torch.zeros_like(sub))
        sim = (unit @ unit.t()).clamp(0.0, 1.0)
        sim.masked_fill_(eye, 0.0)
        return sim

    same_cat = _same_attr("category")
    same_subcat = _same_attr("subcategory")
    same_visc = _slice_cos(31, 64)   # active 33D SAE/ISO/NLGI grades (excludes NONE at col 64)
    same_line = _same_attr("business_line")
    same_app = _slice_cos(20, 30)    # active 10D application domains (excludes OTHER at col 30)
    same_tier = _same_attr("tier")

    edges = torch.stack(
        [pmi_norm, same_cat, same_subcat, same_visc, same_line, same_app, same_tier],
        dim=-1,
    )
    return edges.to(dtype=torch.float16)


class TopKCloneCopurchaseReranker(nn.Module):
    """2-Step Sequential Top-K Contender Reranker (Step 1: Clone Suppression -> Step 2: Co-Purchase).

    Runs strictly on the Top-K highest-scoring candidates within a pool (default K=32), completely immune
    to the ~1,100 low-scoring negatives, and uses a zero-value `none` attention sink in both steps so
    unique items without clones or co-purchase partners receive exact zero interference:
      1. Clone Suppression (j != i + `none` sink):
         `ell_ij = Q_cl(v_i) . K_cl(v_j) / sqrt(dh) + beta_cos * cos(v_i, v_j) + gamma_z * sigmoid(z0_j) + W_cl . E_cl(i,j)`
         Extracts clone vector `r_cl`, attention-weighted gap `sum_j A_ij (z0_j - z0_i)`, and clone mass
         `1 - A_{i,none}`; adds zero-initialized bounded residual `max_delta * tanh(FFN_cl(...))` -> `z1`.
      2. Co-Purchase Boost (j != i over Top-K resolved `z1` + optional detached Top-16 seen anchors + `none` sink):
         `ell_ij = Q_cop(v_i) . K_cop(v_j) / sqrt(dh) + gamma_cop * sigmoid(z1_j) + W_cop . E_cop(i,j)`
         Extracts partner vector `r_cop`, weighted partner strength `sum_j A_ij sigmoid(z1_j)`, and partner mass;
         adds zero-initialized bounded residual `max_delta * tanh(FFN_cop(...))` -> `z_final`.
    """

    def __init__(
        self,
        *,
        d_model: int = 128,
        d_hidden: int = 96,
        d_prm: int = 64,
        num_heads: int = 4,
        k_top: int = TOP32_PRM_K,
        max_delta: float = 1.5,
        accept_partner_anchors: bool = False,
        dropout: float = 0.1,
        num_spans: int = 1,
        num_clone_edge_features: int = 0,
        num_cop_edge_features: int = 0,
    ):
        super().__init__()
        if int(d_prm) % int(num_heads) != 0:
            raise ValueError(f"d_prm={d_prm} must be divisible by num_heads={num_heads}")
        self.d_model = int(d_model)
        self.d_hidden = int(d_hidden)
        self.d_prm = int(d_prm)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_prm // self.num_heads
        self.k_top = int(k_top)
        self.max_delta = float(max_delta)
        self.accept_partner_anchors = bool(accept_partner_anchors)
        self.num_spans = int(num_spans)
        self.num_clone_edge_features = int(num_clone_edge_features)
        self.num_cop_edge_features = int(num_cop_edge_features)

        self.in_proj = nn.Sequential(
            nn.Linear(self.d_model + self.d_hidden + 1, self.d_prm),
            nn.LayerNorm(self.d_prm),
            nn.GELU(),
        )
        self.partner_in_proj: Optional[nn.Sequential] = (
            nn.Sequential(
                nn.Linear(self.d_model + self.d_hidden + 1, self.d_prm),
                nn.LayerNorm(self.d_prm),
                nn.GELU(),
            )
            if self.accept_partner_anchors
            else None
        )

        # Step 1: Clone Suppression Attention (product-space Q/K + cos + z0_j bias + optional E_cl + `none` sink)
        self.clone_q = nn.Linear(self.d_model, self.d_prm, bias=False)
        self.clone_k = nn.Linear(self.d_model, self.d_prm, bias=False)
        self.clone_v = nn.Linear(self.d_prm, self.d_prm, bias=False)
        p_shape = (self.num_heads,) if self.num_spans == 1 else (self.num_spans, self.num_heads)
        self.clone_beta_cos = nn.Parameter(torch.full(p_shape, 2.0))
        self.clone_gamma_z = nn.Parameter(torch.full(p_shape, 0.5))
        self.clone_none_bias = nn.Parameter(torch.full(p_shape, 1.5))
        self.clone_edge_weights: Optional[nn.Parameter] = (
            nn.Parameter(torch.zeros((self.num_spans, self.num_heads, self.num_clone_edge_features)))
            if self.num_clone_edge_features > 0
            else None
        )

        cl_ffn_in = self.d_prm * 2 + self.num_heads * 2
        self.clone_norm = nn.LayerNorm(cl_ffn_in)
        clone_out = nn.Linear(self.d_prm, 1)
        nn.init.zeros_(clone_out.weight)
        nn.init.zeros_(clone_out.bias)
        self.clone_ffn = nn.Sequential(
            nn.Linear(cl_ffn_in, self.d_prm),
            nn.GELU(),
            nn.Dropout(dropout),
            clone_out,
        )

        # Step 2: Co-Purchase Attention (runs AFTER Step 1 on resolved z1 + optional partner anchors + E_cop + `none` sink)
        self.z1_delta_proj = nn.Linear(1, self.d_prm)
        self.cop_q = nn.Linear(self.d_model, self.d_prm, bias=False)
        self.cop_k = nn.Linear(self.d_model, self.d_prm, bias=False)
        self.cop_v = nn.Linear(self.d_prm, self.d_prm, bias=False)
        self.cop_gamma_z = nn.Parameter(torch.full(p_shape, 0.5))
        self.cop_none_bias = nn.Parameter(torch.full(p_shape, 1.0))
        self.cop_edge_weights: Optional[nn.Parameter] = (
            nn.Parameter(torch.zeros((self.num_spans, self.num_heads, self.num_cop_edge_features)))
            if self.num_cop_edge_features > 0
            else None
        )

        cop_ffn_in = self.d_prm * 2 + self.num_heads * 2
        self.cop_norm = nn.LayerNorm(cop_ffn_in)
        cop_out = nn.Linear(self.d_prm, 1)
        nn.init.zeros_(cop_out.weight)
        nn.init.zeros_(cop_out.bias)
        self.cop_ffn = nn.Sequential(
            nn.Linear(cop_ffn_in, self.d_prm),
            nn.GELU(),
            nn.Dropout(dropout),
            cop_out,
        )
        self.register_buffer(
            "_eye_k",
            torch.eye(self.k_top, dtype=torch.bool).unsqueeze(0).unsqueeze(0),
            persistent=False,
        )

    def _expand_head_param(self, param: torch.Tensor, b_size: int, n_spans: int) -> torch.Tensor:
        pf = param.float()
        if pf.ndim == 1:
            return pf.view(1, self.num_heads, 1, 1)
        return pf[:n_spans].unsqueeze(0).expand(b_size, -1, -1).reshape(b_size * n_spans, self.num_heads, 1, 1)

    def forward(
        self,
        *,
        v_exp: torch.Tensor,          # (B, C, d_model)
        hidden_s: torch.Tensor,       # (B, C, S, d_hidden)
        z0: torch.Tensor,             # (B, C, S)
        pool_mask: torch.Tensor,      # (B, C) bool
        partner_ctx: Optional[Dict[str, torch.Tensor]] = None,
        return_anchor_ctx: bool = False,
        anchor_k: int = TOP32_PRM_PARTNER_K,
        v_shared: Optional[torch.Tensor] = None,
        clone_edge_table: Optional[torch.Tensor] = None,  # (C, C, E_cl)
        cop_edge_table: Optional[torch.Tensor] = None,    # (C, C, E_cop)
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        b_size, c_slate, n_spans = z0.shape
        k_eff = min(self.k_top, c_slate)
        orig_dtype = z0.dtype

        # Permute z0 to (B, S, C) BEFORE topk so topk runs on the contiguous minor dim (fast on CUDA & XLA)
        bs = b_size * n_spans
        z_bsc = z0.float().transpose(1, 2).contiguous()  # (B, S, C) float32
        p_mask_bsc = pool_mask.bool().unsqueeze(1).expand(-1, n_spans, -1)  # (B, S, C)
        z_masked_bsc = torch.where(p_mask_bsc, z_bsc, torch.full_like(z_bsc, -1e9))
        top_z0_bsk, top_idx_bsk = torch.topk(z_masked_bsc, k=k_eff, dim=-1)  # (B, S, K)

        idx_bsk = top_idx_bsk.reshape(bs, k_eff)          # (BS, K)
        top_z0 = top_z0_bsk.reshape(bs, k_eff)            # (BS, K) float32
        top_valid = torch.gather(p_mask_bsc.reshape(bs, c_slate), 1, idx_bsk)  # (BS, K) bool
        top_z0 = torch.where(top_valid, top_z0, torch.zeros_like(top_z0))

        # Zero-copy gathers directly from shared `v_bn` (C, D) and `hidden_s` (B, C, S, H) — avoids
        # materializing multi-GB contiguous (B*S, C, D/H) copies on L4/TPU!
        if v_shared is not None:
            top_v = F.embedding(idx_bsk, v_shared)  # (BS, K, d_model)
        else:
            v_g_idx = top_idx_bsk.reshape(b_size, n_spans * k_eff, 1).expand(-1, -1, self.d_model)
            top_v = torch.gather(v_exp, 1, v_g_idx).reshape(bs, k_eff, self.d_model)
        h_g_idx = top_idx_bsk.transpose(1, 2).unsqueeze(-1).expand(-1, -1, -1, self.d_hidden)  # (B, K, S, H)
        top_h = torch.gather(hidden_s, 1, h_g_idx).transpose(1, 2).reshape(bs, k_eff, self.d_hidden)  # (BS, K, H)

        x = self.in_proj(
            torch.cat([top_v, top_h.to(dtype=top_v.dtype), top_z0.unsqueeze(-1).to(dtype=top_v.dtype)], dim=-1)
        )  # (BS, K, d_prm)
        v_unit = F.normalize(top_v.float(), p=2, dim=-1)
        cos_mat = torch.bmm(v_unit, v_unit.transpose(1, 2))  # (BS, K, K) float32

        eye_k = self._eye_k[:, :, :k_eff, :k_eff]  # (1, 1, K, K)
        neg_inf = -1e9
        inv_sqrt_dh = 1.0 / math.sqrt(float(self.head_dim))

        # --- Step 1: Clone Suppression (j != i + zero-value `none` sink) ---
        q_cl = self.clone_q(top_v).view(bs, k_eff, self.num_heads, self.head_dim).transpose(1, 2)
        k_cl = self.clone_k(top_v).view(bs, k_eff, self.num_heads, self.head_dim).transpose(1, 2)
        v_cl = self.clone_v(x).view(bs, k_eff, self.num_heads, self.head_dim).transpose(1, 2)

        # Bound partner priority via sigmoid(top_z0) in [0, 1] (matching Step 2) so Option A's -6.0 bias init
        # does not starve Step 1 clone attention and high-logit Main items cannot overpower cosine similarity.
        top_p0 = torch.sigmoid(top_z0)
        beta_cos_cl = self._expand_head_param(self.clone_beta_cos, b_size, n_spans)
        gamma_z_cl = self._expand_head_param(self.clone_gamma_z, b_size, n_spans)
        logits_cl = (
            torch.matmul(q_cl, k_cl.transpose(-1, -2)).float() * inv_sqrt_dh
            + beta_cos_cl * cos_mat.unsqueeze(1)
            + gamma_z_cl * top_p0[:, None, None, :]
        )
        if self.clone_edge_weights is not None and clone_edge_table is not None:
            t_c = int(clone_edge_table.size(0))
            flat_cl_idx = idx_bsk[:, :, None] * t_c + idx_bsk[:, None, :]
            e_cl = F.embedding(
                flat_cl_idx, clone_edge_table.reshape(t_c * t_c, self.num_clone_edge_features)
            ).float()  # (BS, K, K, E_cl)
            w_cl = self.clone_edge_weights.float()
            if self.num_spans == 1:
                cl_edge_bias = torch.matmul(e_cl, w_cl[0].t()).permute(0, 3, 1, 2)
            else:
                e_cl_s = e_cl.view(b_size, n_spans, k_eff * k_eff, self.num_clone_edge_features)
                cl_edge_bias = (
                    torch.matmul(e_cl_s, w_cl[:n_spans].transpose(-1, -2))
                    .view(b_size, n_spans, k_eff, k_eff, self.num_heads)
                    .permute(0, 1, 4, 2, 3)
                    .reshape(bs, self.num_heads, k_eff, k_eff)
                )
            logits_cl = logits_cl + cl_edge_bias
        invalid_cl = (~top_valid[:, None, None, :]) | eye_k
        logits_cl = logits_cl.masked_fill(invalid_cl, neg_inf)
        sink_cl = self._expand_head_param(self.clone_none_bias, b_size, n_spans).expand(bs, self.num_heads, k_eff, 1)
        attn_cl_all = torch.softmax(torch.cat([logits_cl, sink_cl], dim=-1), dim=-1)
        attn_cl = attn_cl_all[..., :k_eff]              # (BS, H, K, K) float32
        clone_mass = (1.0 - attn_cl_all[..., k_eff]).transpose(1, 2)  # (BS, K, H) float32

        r_cl = torch.matmul(attn_cl.to(dtype=v_cl.dtype), v_cl).transpose(1, 2).reshape(bs, k_eff, self.d_prm)
        z_diff = top_z0[:, None, :] - top_z0[:, :, None]  # (BS, K, K): z0_j - z0_i
        clone_gap = (attn_cl * z_diff.unsqueeze(1)).sum(dim=-1).transpose(1, 2)  # (BS, K, H)
        cl_in = self.clone_norm(
            torch.cat(
                [
                    x,
                    r_cl.to(dtype=x.dtype),
                    torch.tanh(clone_gap / 3.0).to(dtype=x.dtype),
                    clone_mass.to(dtype=x.dtype),
                ],
                dim=-1,
            )
        )
        # Gate residual by max clone attention mass so A_{i,none} = 1.0 mathematically enforces delta1 = 0.0
        cl_gate = clone_mass.max(dim=-1).values
        with _autocast_disabled_ctx(z0.device):
            delta1 = cl_gate * self.max_delta * torch.tanh(self.clone_ffn(cl_in.float()).squeeze(-1).float())
        delta1 = torch.where(top_valid, delta1, torch.zeros_like(delta1))
        z1 = top_z0 + delta1  # (BS, K) resolved post-clone score

        # --- Step 2: Co-Purchase Boost (resolved z1 + optional detached seen anchors + `none` sink) ---
        x1 = x + self.z1_delta_proj(delta1.unsqueeze(-1).to(dtype=x.dtype))
        if self.accept_partner_anchors and self.partner_in_proj is not None and partner_ctx is not None:
            p_v = partner_ctx["v"].detach().to(dtype=top_v.dtype)       # (BS, Kp, d_model)
            p_h = partner_ctx["h"].detach().to(dtype=top_h.dtype)       # (BS, Kp, d_hidden)
            p_z = partner_ctx["z"].detach().float()                     # (BS, Kp)
            p_val = partner_ctx["valid"].detach().bool()                # (BS, Kp)
            p_x = self.partner_in_proj(
                torch.cat([p_v, p_h, p_z.unsqueeze(-1).to(dtype=p_v.dtype)], dim=-1)
            ).to(dtype=x1.dtype)
            kv_v_in = torch.cat([top_v, p_v], dim=1)                    # (BS, K + Kp, d_model)
            kv_x_in = torch.cat([x1, p_x], dim=1)                       # (BS, K + Kp, d_prm)
            kv_z = torch.cat([z1, p_z], dim=1)                          # (BS, K + Kp)
            kv_valid = torch.cat([top_valid, p_val], dim=1)             # (BS, K + Kp)
            kv_idx = torch.cat([idx_bsk, partner_ctx["idx"].detach()], dim=1) if "idx" in partner_ctx else None
            m_kv = kv_v_in.size(1)
            self_mask = F.pad(eye_k, (0, m_kv - k_eff), value=False)
        else:
            kv_v_in = top_v
            kv_x_in = x1
            kv_z = z1
            kv_valid = top_valid
            kv_idx = idx_bsk
            m_kv = k_eff
            self_mask = eye_k

        q_cop = self.cop_q(top_v).view(bs, k_eff, self.num_heads, self.head_dim).transpose(1, 2)
        k_cop = self.cop_k(kv_v_in).view(bs, m_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v_cop = self.cop_v(kv_x_in).view(bs, m_kv, self.num_heads, self.head_dim).transpose(1, 2)

        # Map partner logits to bounded probabilities [0, 1] so high-logit seen anchors (p_z)
        # cannot hijack Option A Step 2 attention over unseen contenders (z1).
        kv_p = torch.sigmoid(kv_z)
        gamma_z_cop = self._expand_head_param(self.cop_gamma_z, b_size, n_spans)
        logits_cop = (
            torch.matmul(q_cop, k_cop.transpose(-1, -2)).float() * inv_sqrt_dh
            + gamma_z_cop * kv_p[:, None, None, :]
        )
        if self.cop_edge_weights is not None and cop_edge_table is not None and kv_idx is not None:
            t_c = int(cop_edge_table.size(0))
            flat_cop_idx = idx_bsk[:, :, None] * t_c + kv_idx[:, None, :]
            e_cop = F.embedding(
                flat_cop_idx, cop_edge_table.reshape(t_c * t_c, self.num_cop_edge_features)
            ).float()  # (BS, K, M_kv, E_cop)
            w_cop = self.cop_edge_weights.float()
            if self.num_spans == 1:
                cop_edge_bias = torch.matmul(e_cop, w_cop[0].t()).permute(0, 3, 1, 2)
            else:
                e_cop_s = e_cop.view(b_size, n_spans, k_eff * m_kv, self.num_cop_edge_features)
                cop_edge_bias = (
                    torch.matmul(e_cop_s, w_cop[:n_spans].transpose(-1, -2))
                    .view(b_size, n_spans, k_eff, m_kv, self.num_heads)
                    .permute(0, 1, 4, 2, 3)
                    .reshape(bs, self.num_heads, k_eff, m_kv)
                )
            logits_cop = logits_cop + cop_edge_bias
        invalid_cop = (~kv_valid[:, None, None, :]) | self_mask
        logits_cop = logits_cop.masked_fill(invalid_cop, neg_inf)
        sink_cop = self._expand_head_param(self.cop_none_bias, b_size, n_spans).expand(bs, self.num_heads, k_eff, 1)
        attn_cop_all = torch.softmax(torch.cat([logits_cop, sink_cop], dim=-1), dim=-1)
        attn_cop = attn_cop_all[..., :m_kv]
        cop_mass = (1.0 - attn_cop_all[..., m_kv]).transpose(1, 2)  # (BS, K, H)

        r_cop = torch.matmul(attn_cop.to(dtype=v_cop.dtype), v_cop).transpose(1, 2).reshape(bs, k_eff, self.d_prm)
        partner_z_w = (attn_cop * kv_p[:, None, None, :]).sum(dim=-1).transpose(1, 2)  # (BS, K, H)
        cop_in = self.cop_norm(
            torch.cat(
                [
                    x1,
                    r_cop.to(dtype=x1.dtype),
                    partner_z_w.to(dtype=x1.dtype),
                    cop_mass.to(dtype=x1.dtype),
                ],
                dim=-1,
            )
        )
        # Gate residual by max co-purchase attention mass so A_{i,none} = 1.0 mathematically enforces delta2 = 0.0
        cop_gate = cop_mass.max(dim=-1).values
        with _autocast_disabled_ctx(z0.device):
            delta2 = cop_gate * self.max_delta * torch.tanh(self.cop_ffn(cop_in.float()).squeeze(-1).float())
        delta2 = torch.where(top_valid, delta2, torch.zeros_like(delta2))

        total_delta_bsk = torch.where(top_valid, delta1 + delta2, torch.zeros_like(top_z0))
        delta_full_bsc = torch.zeros_like(z_bsc).scatter_add(
            2, top_idx_bsk, total_delta_bsk.view(b_size, n_spans, k_eff)
        )
        # Keep reranked logits in float32 (matching PerSpanLinearOut & ESMM calibration precision).
        z_out = z0.float() + delta_full_bsc.transpose(1, 2)

        anchor_out: Optional[Dict[str, torch.Tensor]] = None
        if return_anchor_ctx:
            kp = min(int(anchor_k), k_eff)
            z_final_top = z1 + delta2
            anchor_out = {
                "v": top_v[:, :kp, :].detach(),
                "h": top_h[:, :kp, :].detach(),
                "z": z_final_top[:, :kp].detach(),
                "valid": top_valid[:, :kp].detach(),
                "idx": idx_bsk[:, :kp].detach(),
            }
        return z_out, anchor_out


class Wave2BE2ERanker(_Wave2BCandidateAttention):
    """Wave 2B Single-Stage E2E ranker (`arm4` base) with `cand_42`, Pure-Q, Full-42 bias & Option A."""

    def __init__(
        self,
        *,
        product_attr_vocab_sizes: Mapping[str, int],
        num_cities: int,
        num_regions: int,
        num_industries: int,
        num_demand_features: int = 65,
        num_candidate_features: int = NUM_CAND_42_FEATURES,
        num_customer_features: int = NUM_CUST_7_FEATURES,
        num_pairwise_bias_features: int = 13,
        active_seq_stat_indices: Sequence[int] = SEQ_5_ACTIVE_INDICES,
        pure_v_query: bool = False,
        option_a_unseen_head: bool = False,
        unseen_dropout_cold_prob: float = 0.30,
        unseen_attn_aux_enabled: bool = True,
        text_dim: int = 1024,
        d_model: int = 128,
        num_heads: int = 8,
        memory_ffn_dim: int = 384,
        memory_layers: int = 1,
        max_seq_len: int = DEFAULT_SEQUENCE_LENGTH,
        mlp_widths: Sequence[int] = (384, 192, 96),
        product_tower_hidden_dim: Optional[int] = None,
        cust_tower_hidden_dim: Optional[int] = None,
        attr_emb_dim: int = 16,
        dropout: float = 0.12,
        aux_60d_enabled: bool = True,
        num_item_future_horizons: int = 0,
        num_cust_cycle_horizons: int = 0,
        cust_mlp_feature_indices: Sequence[int] = (),
        esmm_order_gate: bool = False,
        span_replenishment_enabled: bool = False,
        top32_prm_reranker: bool = False,
        self_attn_hist_bias: bool = False,
        prm_decoupled: bool = False,
        prm_tower_grad: bool = False,
        product_pairwise_edges: Optional[torch.Tensor] = None,
        seed: int = 42,
    ):
        super().__init__()
        if int(memory_layers) < 1 or int(max_seq_len) < 1:
            raise ValueError(f"memory_layers and max_seq_len must be >= 1, got {memory_layers}, {max_seq_len}")
        if int(attr_emb_dim) < 1:
            raise ValueError(f"attr_emb_dim must be >= 1, got {attr_emb_dim}")
        if product_tower_hidden_dim is not None and int(product_tower_hidden_dim) < 1:
            raise ValueError(f"product_tower_hidden_dim must be >= 1, got {product_tower_hidden_dim}")
        if cust_tower_hidden_dim is not None and int(cust_tower_hidden_dim) < 1:
            raise ValueError(f"cust_tower_hidden_dim must be >= 1, got {cust_tower_hidden_dim}")
        if not active_seq_stat_indices:
            raise ValueError("active_seq_stat_indices must be non-empty.")
        if int(num_pairwise_bias_features) > int(num_candidate_features):
            raise ValueError(
                f"num_pairwise_bias_features={num_pairwise_bias_features} > num_candidate_features={num_candidate_features}"
            )
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.memory_layers = int(memory_layers)
        self.max_seq_len = int(max_seq_len)
        self.product_tower_hidden_dim = (
            int(product_tower_hidden_dim) if product_tower_hidden_dim is not None else self.d_model
        )
        self.cust_tower_hidden_dim = (
            int(cust_tower_hidden_dim) if cust_tower_hidden_dim is not None else self.d_model
        )
        self.attr_emb_dim = int(attr_emb_dim)
        self.num_candidate_features = int(num_candidate_features)
        self.num_customer_features = int(num_customer_features)
        self.num_pairwise_bias_features = int(num_pairwise_bias_features)
        self.active_seq_stat_indices: Tuple[int, ...] = tuple(int(i) for i in active_seq_stat_indices)
        self.pure_v_query = bool(pure_v_query)
        self.option_a_unseen_head_enabled = bool(option_a_unseen_head)
        self.aux_60d_enabled = bool(aux_60d_enabled)
        self.num_item_future_horizons = int(num_item_future_horizons)
        self.num_cust_cycle_horizons = int(num_cust_cycle_horizons)
        self.esmm_order_gate = bool(esmm_order_gate)
        self.span_replenishment_enabled = bool(span_replenishment_enabled)
        self.top32_prm_reranker = bool(top32_prm_reranker)
        self.self_attn_hist_bias = bool(self_attn_hist_bias)
        self.prm_decoupled = bool(prm_decoupled) and self.top32_prm_reranker
        self.prm_tower_grad = bool(prm_tower_grad) and self.prm_decoupled
        self.num_hist_extra_status: int = NUM_HIST_SPAN_STATUS_FEATURES if self.span_replenishment_enabled else 0
        self.num_hist_key_stats = len(self.active_seq_stat_indices) + self.num_hist_extra_status
        if self.span_replenishment_enabled and (1 + self.num_item_future_horizons) != NUM_SPANS_5:
            raise ValueError(
                f"span_replenishment_enabled=True requires 5 spans (1d + 4 future horizons), "
                f"got num_item_future_horizons={self.num_item_future_horizons}"
            )
        self.cust_mlp_feature_indices: Tuple[int, ...] = tuple(int(i) for i in cust_mlp_feature_indices)
        if any(i < 0 or i >= self.num_customer_features for i in self.cust_mlp_feature_indices):
            raise ValueError(
                f"cust_mlp_feature_indices={self.cust_mlp_feature_indices} out of range for "
                f"num_customer_features={self.num_customer_features}"
            )
        self.num_cust_mlp_features = len(self.cust_mlp_feature_indices)
        # When Option A is active, it supersedes the discarded training-only unseen_attn_head
        self.unseen_attn_aux_enabled = bool(unseen_attn_aux_enabled) and not self.option_a_unseen_head_enabled

        self.product_tower = StaticEnrichedProductTower(
            attribute_vocab_sizes=product_attr_vocab_sizes,
            text_dim=int(text_dim),
            output_dim=self.d_model,
            hidden_dim=self.product_tower_hidden_dim,
            num_demand_features=int(num_demand_features),
            attr_emb_dim=self.attr_emb_dim,
            dropout=0.1,
        )

        self.cust_text_proj = nn.Sequential(
            nn.Linear(int(text_dim), self.cust_tower_hidden_dim),
            nn.LayerNorm(self.cust_tower_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Compute ESMM / Token-0 static customer indices before constructing Token-0 and attention bias.
        # In ESMM + 5-span mode, Token 0 + Cross-Attention drop all 1d-only / whether-to-buy / deleted customer
        # timing cols (7: due_z, 8: lapse_survival, 9: gap_trend, 12: cust_span_expected[1d], 13: sum_item[1d])
        # so the shared Transformer backbone focuses purely on WHAT the customer buys across all 5 spans.
        self.num_esmm_spans: int = 1 + self.num_item_future_horizons
        if self.span_replenishment_enabled:
            if self.num_customer_features == 14:
                self.esmm_static_cust_indices: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 10, 11)
            elif self.num_customer_features == 11:
                self.esmm_static_cust_indices = (0, 1, 2, 3, 4, 5, 6, 10)
            else:
                self.esmm_static_cust_indices = tuple(range(self.num_customer_features))
        else:
            if self.num_customer_features == 14:
                self.esmm_static_cust_indices = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13)
            elif self.num_customer_features == 11:
                self.esmm_static_cust_indices = (0, 1, 2, 3, 4, 5, 6, 7, 8, 10)
            else:
                self.esmm_static_cust_indices = tuple(range(self.num_customer_features))
        self.token0_cust_indices: Tuple[int, ...] = (
            self.esmm_static_cust_indices
            if (self.esmm_order_gate and self.span_replenishment_enabled)
            else tuple(range(self.num_customer_features))
        )
        self.num_token0_cust_features: int = len(self.token0_cust_indices)
        self.register_buffer(
            "_token0_cust_idx", torch.tensor(self.token0_cust_indices, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "_active_seq_stat_idx", torch.tensor(self.active_seq_stat_indices, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "_cust_mlp_idx",
            torch.tensor(self.cust_mlp_feature_indices, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_esmm_static_cust_idx",
            torch.tensor(self.esmm_static_cust_indices, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_esmm_aff_idx",
            torch.tensor(ESMM_UNSEEN_AFFINITY_INDICES, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_esmm_span_eye",
            torch.eye(self.num_esmm_spans, dtype=torch.float32),
            persistent=False,
        )
        pos_idx_buf = torch.arange(self.max_seq_len, dtype=torch.long)
        self.register_buffer("_esmm_pos_idx", pos_idx_buf, persistent=False)
        self.register_buffer("_esmm_strictly_prior", pos_idx_buf[None, :] < pos_idx_buf[:, None], persistent=False)

        self.city_embedding = nn.Embedding(int(num_cities), self.attr_emb_dim, padding_idx=0)
        self.region_embedding = nn.Embedding(int(num_regions), self.attr_emb_dim, padding_idx=0)
        self.industry_embedding = nn.Embedding(int(num_industries), self.attr_emb_dim, padding_idx=0)
        tab_in = self.attr_emb_dim * 3 + self.num_token0_cust_features
        self.cust_tab_proj = nn.Sequential(
            nn.Linear(tab_in, self.cust_tower_hidden_dim),
            nn.LayerNorm(self.cust_tower_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.cust_tower_hidden_dim, self.cust_tower_hidden_dim),
            nn.LayerNorm(self.cust_tower_hidden_dim),
        )
        self.token0_fusion = nn.Sequential(
            nn.Linear(self.cust_tower_hidden_dim * 2, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.GELU(),
        )
        self.type_embedding = nn.Embedding(2, self.d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.max_seq_len, self.d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.num_heads,
            dim_feedforward=int(memory_ffn_dim),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
        )
        self.memory_encoder = nn.TransformerEncoder(
            enc_layer, num_layers=self.memory_layers, enable_nested_tensor=False
        )

        if self.pure_v_query:
            self.candidate_mlp: Optional[nn.Sequential] = None
            self.candidate_norm: Optional[nn.LayerNorm] = None
        else:
            self.candidate_mlp = nn.Sequential(
                nn.Linear(self.d_model + self.num_candidate_features, self.d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.d_model, self.d_model),
            )
            self.candidate_norm = nn.LayerNorm(self.d_model)

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=self.num_heads,
            dropout=float(dropout),
            batch_first=True,
        )
        self.statistics_attention_weights = nn.Parameter(
            torch.zeros(
                self.num_heads,
                self.num_pairwise_bias_features + 1,
                self.num_hist_key_stats + self.num_token0_cust_features,
            )
        )

        # When `span_replenishment_enabled=True`, ALL FOUR heads (`Main`, `Option A`, `esmm_order_gate_head`,
        # `esmm_unseen_gate_head`) specialize across the 5 parallel spans via `PerSpanFiLM(5)` after LayerNorm
        # (before GELU) + `PerSpanLinearOut(5)` — zero redundant 5D span one-hot inputs in Block 0!
        self.main_static_rel_dim: int = NUM_MAIN_STATIC_REL_FEATURES if self.span_replenishment_enabled else 0
        self.main_span_extra_dim: int = (
            1
            + NUM_MAIN_SPAN_REL_FEATURES
            + (0 if self.esmm_order_gate else NUM_CUST_SPAN_FEATURES)
            if self.span_replenishment_enabled
            else 0
        )
        if self.span_replenishment_enabled:
            self.register_buffer("_span_one_hot_5d", torch.ones(NUM_SPANS_5, dtype=torch.bool))

        total_in = (
            self.d_model * 3
            + self.num_candidate_features
            + self.num_cust_mlp_features
            + self.main_static_rel_dim
            + self.main_span_extra_dim
        )
        self.mlp_blocks = nn.ModuleList()
        prev = total_in
        for idx, width in enumerate(mlp_widths):
            w = int(width)
            dp = 0.25 if idx == 0 else (0.1 if idx == len(mlp_widths) - 1 else 0.2)
            self.mlp_blocks.append(
                nn.Sequential(
                    nn.Linear(prev, w),
                    nn.LayerNorm(w),
                    nn.GELU(),
                    nn.Dropout(dp),
                )
            )
            prev = w
        self.main_span_films: Optional[nn.ModuleList] = (
            nn.ModuleList([PerSpanFiLM(NUM_SPANS_5, int(w)) for w in mlp_widths])
            if self.span_replenishment_enabled
            else None
        )
        self.main_span_out: Optional[PerSpanLinearOut] = (
            PerSpanLinearOut(NUM_SPANS_5, prev) if self.span_replenishment_enabled else None
        )
        self.main_head: Optional[nn.Linear] = nn.Linear(prev, 1) if not self.span_replenishment_enabled else None
        self.aux_60d_head: Optional[nn.Linear] = nn.Linear(prev, 1) if self.aux_60d_enabled else None
        self.item_horizon_head: Optional[nn.Linear] = (
            nn.Linear(prev, self.num_item_future_horizons)
            if (self.num_item_future_horizons > 0 and not self.span_replenishment_enabled)
            else None
        )
        # Training-only Token-0 customer any-buy cycle head (stripped at inference by strip_wave2b_training_aux)
        self.customer_cycle_head: Optional[nn.Sequential] = (
            nn.Sequential(
                nn.Linear(self.d_model, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(64, self.num_cust_cycle_horizons),
            )
            if self.num_cust_cycle_horizons > 0
            else None
        )

        # Inference-kept Split Feature-Separated Per-Span ESMM Gate Heads (zero shared params, zero memory vectors):
        #   1. `esmm_order_gate_head`: predicts `p_order_h` ("will place ANY order in span h") strictly from
        #      customer timing/cadence/finance/activity + `cust_span_feats_h` + seen breadth/size + detached Main
        #      seen urgency summaries (zero unseen discovery affinities or Option A summaries).
        #   2. `esmm_unseen_gate_head`: predicts `p_any_unseen_h | order` ("given order, will buy >= 1 unseen")
        #      strictly from customer age/activity + novelty/exploration profile + 4 max-unseen discovery affinities
        #      + detached Option A vs Main summaries (zero shared params -> exact 0.0 cross-gradient to p_order!).
        self.esmm_unseen_cust_indices: Tuple[int, ...] = tuple(
            i for i in (0, 1, 2) if i < self.num_customer_features
        )
        self.register_buffer(
            "_esmm_unseen_cust_idx",
            torch.tensor(self.esmm_unseen_cust_indices, dtype=torch.long),
            persistent=False,
        )
        self.esmm_order_gate_head: Optional[ESMMGateMLP] = None
        self.esmm_unseen_gate_head: Optional[ESMMGateMLP] = None
        if self.esmm_order_gate:
            order_in_dim = (
                len(self.esmm_static_cust_indices)
                + (NUM_CUST_SPAN_FEATURES if self.span_replenishment_enabled else 0)
                + 2  # seen_sku_count_norm, mean_hist_qty
                + 4  # weighted_due_count, weighted_qty_due, seen_prob_sum, seen_prob_max
            )
            unseen_gate_in_dim = (
                len(self.esmm_unseen_cust_indices)  # customer_age, 30d_activity, 90d_activity
                + 4  # seen_sku_count_norm, mean_hist_qty, hist_unique_ratio, recent_novelty_rate
                + len(ESMM_UNSEEN_AFFINITY_INDICES)  # 4 raw max-unseen discovery affinities
                + 4  # unseen_prob_sum, unseen_prob_max, seen_prob_sum, seen_prob_max
            )
            self.esmm_order_gate_head = ESMMGateMLP(
                order_in_dim,
                hidden_dim=64,
                num_spans=self.num_esmm_spans,
                dropout=0.1,
                init_bias=0.0,   # p_order ~ 0.50 at init (50/50 split)
            )
            self.esmm_unseen_gate_head = ESMMGateMLP(
                unseen_gate_in_dim,
                hidden_dim=64,
                num_spans=self.num_esmm_spans,
                dropout=0.1,
                init_bias=-1.4,  # p_any_unseen|order ~ 0.20 at init (empirical returning unseen rate)
            )

        self.unseen_attn_head: Optional[nn.Sequential] = (
            nn.Sequential(
                nn.Linear(self.d_model * 3, self.d_model),
                nn.LayerNorm(self.d_model),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(self.d_model, 1),
            )
            if self.unseen_attn_aux_enabled
            else None
        )
        option_a_cust_mlp_dim = (
            0
            if (self.esmm_order_gate or self.span_replenishment_enabled)
            else self.num_cust_mlp_features
        )
        self.option_a_head: Optional[OptionAUnseenHead] = (
            OptionAUnseenHead(
                d_model=self.d_model,
                non_repeat_indices=CAND_42_NON_REPEAT_INDICES,
                global_local_indices=UNSEEN_37_GLOBAL_LOCAL_INDICES,
                mlp_widths=mlp_widths,
                cold_dropout_prob=unseen_dropout_cold_prob,
                aux_60d_enabled=self.aux_60d_enabled,
                num_item_future_horizons=self.num_item_future_horizons,
                num_cust_mlp_features=option_a_cust_mlp_dim,
                span_one_hot_enabled=self.span_replenishment_enabled,
                span_extra_features=(0 if self.esmm_order_gate else NUM_CUST_SPAN_FEATURES),
                static_extra_features=(NUM_OPTION_A_STATIC_REL_FEATURES if self.span_replenishment_enabled else 0),
            )
            if self.option_a_unseen_head_enabled
            else None
        )

        # Optional separate 2-Step Clone -> Co-Purchase Top-32 Contender Reranker (`--top32-prm-reranker`)
        # - Legacy (`prm_decoupled=False`): 1-span shared params, 0 edge biases (backward compatible).
        # - Decoupled Detached (`prm_decoupled=True, prm_tower_grad=False`): per-span params + full static/PMI edges;
        #   `z0`, `hidden_s`, and `v_bn` all detached -> zero grad to base or towers.
        # - Decoupled Tower-Grad (`prm_decoupled=True, prm_tower_grad=True`): per-span params + PMI-only Step 2 edge;
        #   `z0` and `hidden_s` detached while `v_bn` stays UN-detached -> relational PRM grads regularize ProductTower.
        self.self_attn_pair_weights: Optional[nn.Parameter] = (
            nn.Parameter(torch.zeros((self.num_heads, 3), dtype=torch.float32))
            if self.self_attn_hist_bias
            else None
        )
        self.self_attn_key_weights: Optional[nn.Parameter] = (
            nn.Parameter(torch.zeros((self.num_heads, 4), dtype=torch.float32))
            if self.self_attn_hist_bias
            else None
        )
        if self.self_attn_hist_bias:
            self.register_buffer(
                "_seq_eye",
                torch.eye(self.max_seq_len, dtype=torch.bool).unsqueeze(0),
                persistent=False,
            )

        self.prm_clone_edge_indices: Tuple[int, ...] = (
            ()
            if (not self.prm_decoupled or self.prm_tower_grad)
            else PRM_CLONE_STATIC_EDGE_INDICES
        )
        self.prm_cop_edge_indices: Tuple[int, ...] = (
            ()
            if not self.prm_decoupled
            else (PRM_COP_PMI_ONLY_EDGE_INDICES if self.prm_tower_grad else PRM_COP_FULL_EDGE_INDICES)
        )
        if self.prm_clone_edge_indices:
            self.register_buffer(
                "_prm_clone_edge_idx",
                torch.tensor(self.prm_clone_edge_indices, dtype=torch.long),
                persistent=False,
            )
        if self.prm_cop_edge_indices:
            self.register_buffer(
                "_prm_cop_edge_idx",
                torch.tensor(self.prm_cop_edge_indices, dtype=torch.long),
                persistent=False,
            )
        need_edges = self.self_attn_hist_bias or self.prm_decoupled
        if need_edges and product_pairwise_edges is not None:
            self.register_buffer(
                "_product_pairwise_edges",
                torch.as_tensor(product_pairwise_edges, dtype=torch.float16).contiguous(),
                persistent=True,
            )
        else:
            self.register_buffer("_product_pairwise_edges", None, persistent=True)
        self.register_buffer("_pmi_edge_mat", None, persistent=False)
        self.register_buffer("_prm_clone_edge_table", None, persistent=False)
        self.register_buffer("_prm_cop_edge_table", None, persistent=False)
        self._refresh_pairwise_edge_views()

        prm_dim = min(64, max(16, (self.d_model // 2) // 4 * 4))
        prm_num_spans = (
            (NUM_SPANS_5 if self.span_replenishment_enabled else (1 + self.num_item_future_horizons))
            if self.prm_decoupled
            else 1
        )
        self.main_prm_reranker: Optional[TopKCloneCopurchaseReranker] = (
            TopKCloneCopurchaseReranker(
                d_model=self.d_model,
                d_hidden=prev,
                d_prm=prm_dim,
                num_heads=4,
                k_top=TOP32_PRM_K,
                max_delta=1.5,
                accept_partner_anchors=False,
                dropout=float(dropout),
                num_spans=prm_num_spans,
                num_clone_edge_features=len(self.prm_clone_edge_indices),
                num_cop_edge_features=len(self.prm_cop_edge_indices),
            )
            if self.top32_prm_reranker
            else None
        )
        self.unseen_prm_reranker: Optional[TopKCloneCopurchaseReranker] = (
            TopKCloneCopurchaseReranker(
                d_model=self.d_model,
                d_hidden=prev,
                d_prm=prm_dim,
                num_heads=4,
                k_top=TOP32_PRM_K,
                max_delta=1.5,
                accept_partner_anchors=True,
                dropout=float(dropout),
                num_spans=prm_num_spans,
                num_clone_edge_features=len(self.prm_clone_edge_indices),
                num_cop_edge_features=len(self.prm_cop_edge_indices),
            )
            if (self.top32_prm_reranker and self.option_a_head is not None)
            else None
        )

    def _refresh_pairwise_edge_views(self) -> None:
        """Pre-slice contiguous non-persistent edge views so forward() never copies 31 MB/step."""
        edges = self._product_pairwise_edges
        if edges is None:
            self._pmi_edge_mat = None
            self._prm_clone_edge_table = None
            self._prm_cop_edge_table = None
            return
        self._pmi_edge_mat = edges[..., 0].contiguous() if self.self_attn_hist_bias else None
        if self.prm_decoupled and self.prm_clone_edge_indices:
            self._prm_clone_edge_table = edges.index_select(
                -1, self._prm_clone_edge_idx.to(device=edges.device)
            ).contiguous()
        else:
            self._prm_clone_edge_table = None
        if self.prm_decoupled and self.prm_cop_edge_indices:
            self._prm_cop_edge_table = edges.index_select(
                -1, self._prm_cop_edge_idx.to(device=edges.device)
            ).contiguous()
        else:
            self._prm_cop_edge_table = None

    def set_product_pairwise_edges(self, edges: Optional[torch.Tensor]) -> None:
        """Attach or replace the persistent `(C, C, 7)` float16 pairwise product edge buffer."""
        if edges is None:
            self._product_pairwise_edges = None
            self._refresh_pairwise_edge_views()
            return
        dev = next(self.parameters()).device
        self._product_pairwise_edges = torch.as_tensor(edges, dtype=torch.float16, device=dev).contiguous()
        self._refresh_pairwise_edge_views()

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        edge_key = f"{prefix}_product_pairwise_edges"
        if edge_key in state_dict and self._product_pairwise_edges is None:
            src_t = state_dict[edge_key]
            dev = next(self.parameters()).device
            self._product_pairwise_edges = torch.empty(
                src_t.shape, dtype=src_t.dtype, device=dev
            )
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        self._refresh_pairwise_edge_views()

    def _run_memory_encoder_with_bias(
        self,
        m_raw: torch.Tensor,
        bias_full: torch.Tensor,
    ) -> torch.Tensor:
        """Run `memory_encoder` with `(B, H, M, M)` additive attention bias via direct SDPA.

        Uses `F.scaled_dot_product_attention` with `memory_encoder`'s exact layer weights/norms/dropout:
          - On CUDA, pads `M` (e.g., 33 -> 40, multiple of 8) with `-inf` bias to unlock CUTLASS
            Memory-Efficient SDPA.
          - Across all devices, avoids PyTorch's `nn.TransformerEncoder` eval+no_grad C++ fast-path
            NaN bug on 3D float additive masks with `-inf` entries.
        """
        if all(
            (not getattr(layer, "norm_first", False))
            and getattr(layer.self_attn, "_qkv_same_embed_dim", False)
            and layer.self_attn.in_proj_weight is not None
            for layer in self.memory_encoder.layers
        ):
            b_size, m_len, d_m = m_raw.shape
            n_h = self.num_heads
            d_h = d_m // n_h
            pad_m = (8 - (m_len % 8)) if (m_raw.device.type == "cuda" and (m_len % 8) != 0) else 0
            x = m_raw
            sdpa_bias = bias_full.to(dtype=x.dtype)
            if pad_m > 0:
                sdpa_bias = F.pad(sdpa_bias, (0, pad_m), value=-torch.inf)
            for layer in self.memory_encoder.layers:
                mha = layer.self_attn
                qkv = F.linear(x, mha.in_proj_weight, mha.in_proj_bias).view(b_size, m_len, 3, n_h, d_h)
                q = qkv[:, :, 0].transpose(1, 2)
                k = qkv[:, :, 1].transpose(1, 2)
                v = qkv[:, :, 2].transpose(1, 2)
                if pad_m > 0:
                    k = F.pad(k, (0, 0, 0, pad_m))
                    v = F.pad(v, (0, 0, 0, pad_m))
                drop_p = float(mha.dropout) if self.training else 0.0
                attn_out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=sdpa_bias.to(dtype=q.dtype), dropout_p=drop_p
                )
                sa_out = mha.out_proj(attn_out.transpose(1, 2).reshape(b_size, m_len, d_m))
                x = layer.norm1(x + layer.dropout1(sa_out))
                ff_out = layer.linear2(layer.dropout(layer.activation(layer.linear1(x))))
                x = layer.norm2(x + layer.dropout2(ff_out))
            if self.memory_encoder.norm is not None:
                x = self.memory_encoder.norm(x)
            return torch.nan_to_num(x, nan=0.0)

        b_size, m_len, _ = m_raw.shape
        attn_mask_3d = bias_full.reshape(b_size * self.num_heads, m_len, m_len).to(dtype=m_raw.dtype)
        return torch.nan_to_num(self.memory_encoder(m_raw, mask=attn_mask_3d), nan=0.0)

    @torch.no_grad()
    def precompute_product_vectors(self, prod_inputs: Mapping[str, Any]) -> torch.Tensor:
        return self.product_tower(
            prod_inputs["text_embedding"],
            prod_inputs["demand_features"],
            prod_inputs["attr_ids"],
        )

    def _compute_product_vectors(
        self,
        prod_inputs: Optional[Mapping[str, Any]],
        precomputed_v_bn: Optional[torch.Tensor],
        *,
        train_bn_limit: Optional[int] = None,
        total_bn: Optional[int] = None,
    ) -> torch.Tensor:
        if precomputed_v_bn is not None:
            return precomputed_v_bn
        if prod_inputs is None:
            raise ValueError("Provide either prod_inputs or precomputed_v_bn.")
        if train_bn_limit is not None:
            v_tr = self.product_tower(
                prod_inputs["text_embedding"][:train_bn_limit],
                prod_inputs["demand_features"][:train_bn_limit],
                {k: v[:train_bn_limit] for k, v in prod_inputs["attr_ids"].items()},
            )
            n_tot = int(total_bn) if total_bn is not None else int(prod_inputs["text_embedding"].size(0))
            if n_tot > train_bn_limit:
                pad = torch.zeros((n_tot - train_bn_limit, v_tr.size(1)), dtype=v_tr.dtype, device=v_tr.device)
                return torch.cat([v_tr, pad], dim=0)
            return v_tr
        return self.product_tower(
            prod_inputs["text_embedding"],
            prod_inputs["demand_features"],
            prod_inputs["attr_ids"],
        )

    def _compute_esmm_gates(
        self,
        *,
        customer_features: torch.Tensor,
        industry_id: torch.Tensor,
        sequence: torch.Tensor,
        attention_mask: torch.Tensor,
        seq_product_ids: torch.Tensor,
        candidate_features: torch.Tensor,
        candidate_mask: Optional[torch.Tensor],
        cond_main_1d: Optional[torch.Tensor],
        cond_main_h: Optional[torch.Tensor],
        cond_unseen_1d: Optional[torch.Tensor],
        cond_unseen_h: Optional[torch.Tensor],
        cust_span_feats: Optional[torch.Tensor] = None,
        item_span_feats: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-span `(esmm_order_logits, esmm_any_unseen_logits, has_seen)` via two isolated gate heads."""
        assert self.esmm_order_gate_head is not None and self.esmm_unseen_gate_head is not None
        b_size, c_slate, f_cand = candidate_features.shape
        seq_len = attention_mask.size(1)
        n_spans = self.num_esmm_spans
        dev = candidate_features.device

        elig = (
            candidate_mask.bool()
            if candidate_mask is not None
            else torch.ones((b_size, c_slate), dtype=torch.bool, device=dev)
        )
        seen_flag = candidate_features[..., 0] > 0.5
        seen_mask = seen_flag & elig
        unseen_mask = (~seen_flag) & elig

        seen_count = seen_mask.sum(dim=-1, keepdim=True).float()
        has_seen = seen_mask.any(dim=-1)
        seen_sku_count_norm = (torch.log1p(seen_count) / ESMM_SEEN_COUNT_LOG_CAP).clamp(0.0, 1.0)

        valid_seq = attention_mask.bool()
        n_valid = valid_seq.sum(dim=-1, keepdim=True).float()
        mean_hist_qty = torch.where(
            n_valid > 0.0,
            (sequence[..., 0].float() * valid_seq.float()).sum(dim=-1, keepdim=True) / n_valid.clamp_min(1.0),
            torch.zeros_like(n_valid),
        ).clamp(0.0, 1.0)

        # Exact vectorized unique-SKU ratio over valid history events (zero Python loops, compile-safe)
        pos_idx = self._esmm_pos_idx[:seq_len]
        strictly_prior = self._esmm_strictly_prior[:seq_len, :seq_len]  # (L, L): col < row
        same_pid = (
            (seq_product_ids[:, :, None] == seq_product_ids[:, None, :])
            & valid_seq[:, None, :]
            & strictly_prior[None, :, :]
        )
        first_occ = valid_seq & (~same_pid.any(dim=-1))
        hist_unique_ratio = torch.where(
            n_valid > 0.0,
            first_occ.sum(dim=-1, keepdim=True).float() / n_valid.clamp_min(1.0),
            torch.zeros_like(n_valid),
        ).clamp(0.0, 1.0)

        # Recent novelty rate: fraction of last 8 valid events with is_repeat_purchase == 0
        recent_mask = valid_seq & (pos_idx[None, :] >= (n_valid.long() - 8))
        recent_cnt = recent_mask.sum(dim=-1, keepdim=True).float()
        novelty = (1.0 - sequence[..., 7].float()).clamp(0.0, 1.0)
        recent_novelty_rate = torch.where(
            recent_cnt > 0.0,
            (novelty * recent_mask.float()).sum(dim=-1, keepdim=True) / recent_cnt.clamp_min(1.0),
            torch.zeros_like(recent_cnt),
        ).clamp(0.0, 1.0)

        profile_4 = torch.cat(
            [seen_sku_count_norm, mean_hist_qty, hist_unique_ratio, recent_novelty_rate], dim=-1
        )

        # 4 raw normalized max-unseen affinity peaks over eligible unseen items
        if f_cand > max(ESMM_UNSEEN_AFFINITY_INDICES):
            aff_cols = candidate_features.index_select(-1, self._esmm_aff_idx).float()
            aff_masked = torch.where(unseen_mask.unsqueeze(-1), aff_cols, torch.zeros_like(aff_cols))
            raw_aff_4 = aff_masked.max(dim=1).values.clamp(0.0, 1.0)
        else:
            raw_aff_4 = torch.zeros((b_size, len(ESMM_UNSEEN_AFFINITY_INDICES)), dtype=torch.float32, device=dev)

        # Stack all S spans of conditional Main and Option A logits -> (B, S, C)
        if cond_main_1d is not None:
            m_list = [cond_main_1d.detach().float().unsqueeze(1)]
            if self.num_item_future_horizons > 0:
                if cond_main_h is not None:
                    m_list.append(cond_main_h.detach().float().permute(0, 2, 1))
                else:
                    m_list.append(
                        torch.full((b_size, self.num_item_future_horizons, c_slate), -40.0, dtype=torch.float32, device=dev)
                    )
            main_all_s = torch.cat(m_list, dim=1)
        else:
            main_all_s = torch.full((b_size, n_spans, c_slate), -40.0, dtype=torch.float32, device=dev)

        if cond_unseen_1d is not None:
            u_list = [cond_unseen_1d.detach().float().unsqueeze(1)]
            if self.num_item_future_horizons > 0:
                if cond_unseen_h is not None:
                    u_list.append(cond_unseen_h.detach().float().permute(0, 2, 1))
                else:
                    u_list.append(
                        torch.full((b_size, self.num_item_future_horizons, c_slate), -40.0, dtype=torch.float32, device=dev)
                    )
            unseen_all_s = torch.cat(u_list, dim=1)
        else:
            unseen_all_s = torch.full((b_size, n_spans, c_slate), -40.0, dtype=torch.float32, device=dev)

        p_m = torch.where(
            seen_mask[:, None, :],
            torch.sigmoid(main_all_s.clamp(-40.0, 40.0)),
            torch.zeros_like(main_all_s),
        )
        p_u = torch.where(
            unseen_mask[:, None, :],
            torch.sigmoid(unseen_all_s.clamp(-40.0, 40.0)),
            torch.zeros_like(unseen_all_s),
        )

        if self.span_replenishment_enabled and item_span_feats is not None:
            # Exact per-span item replenishment signals: (B, C, S, 3) -> (B, S, C)
            item_peak = item_span_feats[..., 0].detach().float().permute(0, 2, 1).clamp(0.0, 1.0)
            item_qty_z = item_span_feats[..., 1].detach().float().permute(0, 2, 1).clamp(-1.0, 1.0)
        elif f_cand >= 43:
            item_peak = candidate_features[..., 42].float().clamp(0.0, 1.0)[:, None, :]
            item_qty_z = candidate_features[..., 4].float().clamp(-1.0, 1.0)[:, None, :]
        else:
            item_peak = torch.zeros((b_size, 1, c_slate), dtype=torch.float32, device=dev)
            item_qty_z = torch.zeros((b_size, 1, c_slate), dtype=torch.float32, device=dev)

        weighted_due_count = (
            torch.log1p((p_m * item_peak).sum(dim=-1).clamp_min(0.0)) / ESMM_LOG_NORM_CAP
        ).clamp(0.0, 1.0)
        qty_due_sum = (p_m * item_qty_z).sum(dim=-1)
        weighted_qty_due = (
            torch.sign(qty_due_sum) * torch.log1p(qty_due_sum.abs()) / ESMM_LOG_NORM_CAP
        ).clamp(-1.0, 1.0)
        seen_prob_sum = (torch.log1p(p_m.sum(dim=-1).clamp_min(0.0)) / ESMM_LOG_NORM_CAP).clamp(0.0, 1.0)
        seen_prob_max = p_m.max(dim=-1).values.clamp(0.0, 1.0)
        unseen_prob_sum = (torch.log1p(p_u.sum(dim=-1).clamp_min(0.0)) / ESMM_LOG_NORM_CAP).clamp(0.0, 1.0)
        unseen_prob_max = p_u.max(dim=-1).values.clamp(0.0, 1.0)

        order_seen_summaries = torch.stack(
            [
                weighted_due_count,
                weighted_qty_due,
                seen_prob_sum,
                seen_prob_max,
            ],
            dim=-1,
        )  # (B, S, 4)
        unseen_gate_summaries = torch.stack(
            [
                unseen_prob_sum,
                unseen_prob_max,
                seen_prob_sum,
                seen_prob_max,
            ],
            dim=-1,
        )  # (B, S, 4)

        # 1. Order gate input (strictly timing/cadence/finance/activity + seen breadth/size + seen urgency)
        static_cust = (
            customer_features.index_select(-1, self._esmm_static_cust_idx).float()
            if len(self.esmm_static_cust_indices) != self.num_customer_features
            else customer_features.float()
        )
        order_profile_2 = profile_4[:, :2]  # seen_sku_count_norm, mean_hist_qty
        order_base = torch.cat([static_cust, order_profile_2], dim=-1)
        order_parts = [order_base.unsqueeze(1).expand(-1, n_spans, -1)]
        if self.span_replenishment_enabled:
            if cust_span_feats is None:
                raise ValueError("cust_span_feats is required when span_replenishment_enabled=True.")
            order_parts.append(cust_span_feats.detach().float())
        order_parts.append(order_seen_summaries)
        order_in = torch.cat(order_parts, dim=-1).float()

        # 2. Unseen gate input (strictly age/activity + novelty/exploration + 4 max-unseen affinities + Option A/Main)
        unseen_cust = customer_features.index_select(-1, self._esmm_unseen_cust_idx).float()
        unseen_base = torch.cat([unseen_cust, profile_4, raw_aff_4], dim=-1)
        unseen_in = torch.cat(
            [unseen_base.unsqueeze(1).expand(-1, n_spans, -1), unseen_gate_summaries], dim=-1
        ).float()

        # Run both isolated gate MLPs strictly in float32 (avoid 7-bit bf16 rounding on calibration logits)
        with _autocast_disabled_ctx(dev):
            ord_logits = self.esmm_order_gate_head(order_in).float()       # (B, S)
            un_gate_logits = self.esmm_unseen_gate_head(unseen_in).float()  # (B, S)
        return ord_logits, un_gate_logits, has_seen

    def forward(
        self,
        *,
        company_text_embedding: torch.Tensor,
        city_id: torch.Tensor,
        region_id: torch.Tensor,
        industry_id: torch.Tensor,
        customer_features: torch.Tensor,
        sequence: torch.Tensor,
        attention_mask: torch.Tensor,
        seq_product_ids: torch.Tensor,
        seq_purchase_dates: torch.Tensor,
        prediction_day: torch.Tensor,
        candidate_features: torch.Tensor,
        candidate_mask: Optional[torch.Tensor] = None,
        cust_span_feats: Optional[torch.Tensor] = None,
        item_repl_params: Optional[torch.Tensor] = None,
        prod_inputs: Optional[Mapping[str, Any]] = None,
        precomputed_v_bn: Optional[torch.Tensor] = None,
        train_bn_limit: Optional[int] = None,
        force_cold_mask: Optional[torch.Tensor] = None,
        skip_main_head: bool = False,
        return_aux: bool = False,
        return_diagnostics: bool = False,
    ) -> Dict[str, Any]:
        if skip_main_head and self.option_a_head is None:
            raise ValueError("skip_main_head=True requires option_a_unseen_head=True.")
        b_size = company_text_embedding.size(0)
        seq_len = attention_mask.size(1)
        c_slate = candidate_features.size(1)
        if seq_len > self.pos_embedding.size(1):
            raise ValueError(f"Input sequence length {seq_len} exceeds max_seq_len={self.pos_embedding.size(1)}.")

        # When span_replenishment_enabled=True, compute exact 5-span item features on device and replace
        # old today-only `cycle_peak` / `due_z` cols in `candidate_features` & `customer_features` everywhere
        # (Token 0, Cross-Attention, Main trunk) so old `cycle_peak` is completely removed.
        elig_mask = (
            candidate_mask.bool()
            if candidate_mask is not None
            else torch.ones((b_size, c_slate), dtype=torch.bool, device=candidate_features.device)
        )
        seen_flag = candidate_features[..., 0] > 0.5
        seen_active = seen_flag & elig_mask
        unseen_active = (~seen_flag) & elig_mask

        item_span_feats: Optional[torch.Tensor] = None
        item_raw_e: Optional[torch.Tensor] = None
        if self.span_replenishment_enabled:
            if item_repl_params is None or cust_span_feats is None:
                raise ValueError(
                    "Both `item_repl_params` and `cust_span_feats` are required when "
                    "`span_replenishment_enabled=True` (never silently zero span features)."
                )
            item_span_feats, item_raw_e = compute_item_span_feats_from_params_torch(
                item_repl_params, active_mask=seen_active, return_raw_expected=True
            )
            if candidate_features.size(-1) >= 43:
                col4 = item_span_feats[..., 0, 1:2].to(dtype=candidate_features.dtype)   # item_today_qty_due_z
                col42 = item_span_feats[..., 0, 2:3].to(dtype=candidate_features.dtype)  # item_lapse_survival
                cf_parts = [
                    candidate_features[..., :4],
                    col4,
                    candidate_features[..., 5:42],
                    col42,
                ]
                if candidate_features.size(-1) > 43:
                    cf_parts.append(candidate_features[..., 43:])
                candidate_features = torch.cat(cf_parts, dim=-1)
            if (not self.esmm_order_gate) and customer_features.size(-1) >= 11:
                c0 = cust_span_feats[:, 0, :].to(dtype=customer_features.dtype)
                cu_parts = [
                    customer_features[:, :7],
                    c0[:, 1:2],  # cust_today_due_z
                    c0[:, 3:4],  # cust_lapse_survival
                    customer_features[:, 9:11],
                ]
                if customer_features.size(-1) >= 14:
                    cu_parts.extend([customer_features[:, 11:12], c0[:, 0:1], c0[:, 2:3]])
                    if customer_features.size(-1) > 14:
                        cu_parts.append(customer_features[:, 14:])
                elif customer_features.size(-1) > 11:
                    cu_parts.append(customer_features[:, 11:])
                customer_features = torch.cat(cu_parts, dim=-1)

        token0_cust = (
            customer_features.index_select(-1, self._token0_cust_idx)
            if len(self.token0_cust_indices) != self.num_customer_features
            else customer_features
        )

        v_bn = self._compute_product_vectors(
            prod_inputs, precomputed_v_bn, train_bn_limit=train_bn_limit, total_bn=c_slate
        )
        purchase_days = (seq_purchase_dates * DAYS_PER_YEAR).round()
        age_days = (prediction_day[:, None] - purchase_days).clamp_min(0)
        age = age_days / (age_days + 90.0)

        z_text = self.cust_text_proj(company_text_embedding)
        z_tab = self.cust_tab_proj(
            torch.cat(
                [
                    self.city_embedding(city_id),
                    self.region_embedding(region_id),
                    self.industry_embedding(industry_id),
                    token0_cust,
                ],
                dim=-1,
            )
        )
        t_0 = (self.token0_fusion(torch.cat([z_text, z_tab], dim=-1)) + self.type_embedding.weight[0]).unsqueeze(1)

        safe_seq_pids = torch.where(
            (seq_product_ids >= 0) & (seq_product_ids <= c_slate),
            seq_product_ids,
            torch.zeros_like(seq_product_ids),
        )
        v_padded = F.pad(v_bn, (0, 0, 1, 0))
        t_hist = F.embedding(safe_seq_pids, v_padded, padding_idx=0)
        t_hist = t_hist + self.pos_embedding[:, :seq_len, :] + self.type_embedding.weight[1]

        m_raw = torch.cat([t_0, t_hist], dim=1)
        k_mask = F.pad(attention_mask == 0, (1, 0), value=False)

        # Precompute current-as-of-today item status per history token when needed by SEQ_10 or self_attn_hist_bias
        hist_curr_5: Optional[torch.Tensor] = None
        if self.span_replenishment_enabled and (self.num_hist_extra_status > 0 or self.self_attn_hist_bias):
            assert item_span_feats is not None and item_raw_e is not None
            item_exp_0_60d = (torch.log1p(item_raw_e.sum(dim=-1)) / _LOG1P_10).clamp(0.0, 1.0)
            item_lapse_now = item_span_feats[..., 0, 2].float()
            item_due_now = item_span_feats[..., 0, 1].float()
            item_last10_now = (
                candidate_features[..., 43].float()
                if candidate_features.size(-1) >= 44
                else torch.zeros((b_size, c_slate), dtype=torch.float32, device=candidate_features.device)
            )
            item_cat_share_now = (
                candidate_features[..., 5].float()
                if candidate_features.size(-1) > 5
                else torch.zeros((b_size, c_slate), dtype=torch.float32, device=candidate_features.device)
            )
            bn_status_5 = torch.stack(
                [item_exp_0_60d, item_lapse_now, item_due_now, item_last10_now, item_cat_share_now], dim=-1
            )  # (B, C, 5)
            bn_status_pad = F.pad(bn_status_5, (0, 0, 1, 0))  # index 0 = padding zeros -> (B, C+1, 5)
            idx_g = safe_seq_pids.unsqueeze(-1).expand(-1, -1, NUM_HIST_SPAN_STATUS_FEATURES)
            hist_curr_5 = torch.gather(bn_status_pad, 1, idx_g)
            hist_curr_5 = hist_curr_5 * (attention_mask > 0).unsqueeze(-1).float()

        if self.self_attn_hist_bias and self.self_attn_pair_weights is not None and self.self_attn_key_weights is not None:
            valid_seq = attention_mask > 0
            pair_valid = valid_seq[:, :, None] & valid_seq[:, None, :]
            not_self = ~self._seq_eye[:, :seq_len, :seq_len]
            pair_active = pair_valid & not_self
            dt = purchase_days[:, None, :] - purchase_days[:, :, None]  # (B, L, L): day_j - day_i
            same_day = ((dt.abs() < 0.5) & pair_active).float()
            rel_dt = (
                (torch.sign(dt) * torch.log1p(dt.abs()) / _LOG1P_365).clamp(-1.0, 1.0) * pair_active.float()
            )
            if self._product_pairwise_edges is not None and int(self._product_pairwise_edges.size(0)) >= c_slate:
                pid0 = (safe_seq_pids - 1).clamp(0, c_slate - 1)
                pid_pos = safe_seq_pids > 0
                pmi_mat = (
                    self._pmi_edge_mat
                    if (self._pmi_edge_mat is not None and int(self._pmi_edge_mat.size(0)) >= c_slate)
                    else self._product_pairwise_edges[..., 0].contiguous()
                )
                pmi_c = int(pmi_mat.size(0))
                pmi_flat_idx = pid0[:, :, None] * pmi_c + pid0[:, None, :]
                pmi_ij = (
                    F.embedding(pmi_flat_idx, pmi_mat.reshape(pmi_c * pmi_c, 1)).squeeze(-1).float()
                    * (pair_active & pid_pos[:, :, None] & pid_pos[:, None, :]).float()
                )
            else:
                pmi_ij = torch.zeros_like(same_day)
            pair_3 = torch.stack([same_day, rel_dt, pmi_ij], dim=-1)  # (B, L, L, 3)
            if hist_curr_5 is not None:
                # 4 live signals: expected_0_60d, lapse_survival, today_due_z, cat_share (skipping dead last10 on cand_43)
                hist_curr_4 = torch.stack(
                    [hist_curr_5[..., 0], hist_curr_5[..., 1], hist_curr_5[..., 2], hist_curr_5[..., 4]], dim=-1
                )
            else:
                hist_curr_4 = torch.zeros((b_size, seq_len, 4), dtype=torch.float32, device=m_raw.device)
            bias_hh = (
                F.linear(pair_3, self.self_attn_pair_weights.float()).permute(0, 3, 1, 2)
                + F.linear(hist_curr_4, self.self_attn_key_weights.float()).transpose(1, 2).unsqueeze(2)
            )
            bias_hh = bias_hh * pair_valid[:, None, :, :].float()
            bias_full = F.pad(bias_hh, (1, 0, 1, 0), value=0.0)  # Token 0 row/col = 0.0
            # Token 0 is never masked (`k_mask[:, 0] == False`), so `-inf` on padded keys is always NaN-free.
            bias_full = bias_full.masked_fill(k_mask[:, None, None, :], -torch.inf)
            memory = self._run_memory_encoder_with_bias(m_raw, bias_full)
        else:
            memory = torch.nan_to_num(self.memory_encoder(m_raw, src_key_padding_mask=k_mask), nan=0.0)

        v_exp = v_bn.unsqueeze(0).expand(b_size, -1, -1)
        seq_clean = torch.cat(
            [
                sequence[..., :HISTORY_AGE_INDEX],
                age.to(dtype=sequence.dtype).unsqueeze(-1),
                sequence[..., HISTORY_AGE_INDEX + 1 :],
            ],
            dim=-1,
        )
        active_hist_stats = seq_clean.index_select(-1, self._active_seq_stat_idx)
        if self.span_replenishment_enabled and self.num_hist_extra_status > 0:
            assert hist_curr_5 is not None
            active_hist_stats = torch.cat(
                [active_hist_stats, hist_curr_5.to(dtype=active_hist_stats.dtype)], dim=-1
            )

        key_statistics = torch.cat(
            (
                F.pad(token0_cust[:, None, :], (self.num_hist_key_stats, 0)),
                F.pad(active_hist_stats, (0, self.num_token0_cust_features)),
            ),
            dim=1,
        )
        z_cand, h_att, attn_w = self._attend_candidates(
            v_exp, candidate_features, memory, k_mask, key_statistics, return_diagnostics, v_shared=v_bn
        )

        token_0_weight = history_weights = None
        if return_diagnostics and attn_w is not None:
            attn_w = torch.nan_to_num(attn_w, nan=0.0)
            mask_exp = k_mask.unsqueeze(1).expand(-1, c_slate, -1)
            attn_w = attn_w.masked_fill(mask_exp, 0.0)
            attn_w = attn_w / attn_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            token_0_weight = attn_w[..., 0]
            history_weights = attn_w[..., 1:].sum(dim=-1)

        cust_mlp: Optional[torch.Tensor] = None
        if self.num_cust_mlp_features > 0:
            cust_mlp = (
                customer_features.index_select(-1, self._cust_mlp_idx)
                .to(dtype=z_cand.dtype)
                .unsqueeze(1)
                .expand(-1, c_slate, -1)
            )

        prm_clone_edge_table: Optional[torch.Tensor] = None
        prm_cop_edge_table: Optional[torch.Tensor] = None
        if (
            self.prm_decoupled
            and self._product_pairwise_edges is not None
            and int(self._product_pairwise_edges.size(0)) >= c_slate
        ):
            if self.prm_clone_edge_indices:
                prm_clone_edge_table = (
                    self._prm_clone_edge_table
                    if (
                        self._prm_clone_edge_table is not None
                        and int(self._prm_clone_edge_table.size(0)) >= c_slate
                    )
                    else self._product_pairwise_edges.index_select(-1, self._prm_clone_edge_idx)
                )
            if self.prm_cop_edge_indices:
                prm_cop_edge_table = (
                    self._prm_cop_edge_table
                    if (
                        self._prm_cop_edge_table is not None
                        and int(self._prm_cop_edge_table.size(0)) >= c_slate
                    )
                    else self._product_pairwise_edges.index_select(-1, self._prm_cop_edge_idx)
                )

        prm_base_main_logits: Optional[torch.Tensor] = None
        prm_base_main_horizon_logits: Optional[torch.Tensor] = None
        prm_base_unseen_logits: Optional[torch.Tensor] = None
        prm_base_unseen_horizon_logits: Optional[torch.Tensor] = None

        hidden = None
        logits = None
        item_horizon_logits = None
        seen_partner_ctx: Optional[Dict[str, torch.Tensor]] = None
        if not skip_main_head:
            m_dtype = h_att.dtype
            z_cand_in = z_cand.to(dtype=m_dtype)
            main_parts = [z_cand_in, h_att, z_cand_in * h_att, candidate_features.to(dtype=m_dtype)]
            if cust_mlp is not None:
                main_parts.append(cust_mlp.to(dtype=m_dtype))
            if self.span_replenishment_enabled and self.main_static_rel_dim > 0:
                s_main = (z_cand.float() * h_att.float()).sum(dim=-1) / math.sqrt(float(self.d_model))
                main_neural_2 = _compute_pool_z_and_gap_max(s_main, seen_active).to(dtype=m_dtype)
                if candidate_features.size(-1) >= 44:
                    l10 = torch.where(
                        seen_active,
                        candidate_features[..., 43].float().clamp_min(0.0),
                        torch.zeros_like(s_main),
                    )
                    l10_max = l10.max(dim=1, keepdim=True).values
                    l10_sum = l10.sum(dim=1, keepdim=True)
                    l10_vs_max = torch.where(
                        seen_active & (l10_max > 1e-6),
                        (l10 / l10_max.clamp_min(1e-6)).clamp(0.0, 1.0),
                        torch.zeros_like(l10),
                    )
                    l10_share = torch.where(
                        seen_active & (l10_sum > 1e-6),
                        (l10 / l10_sum.clamp_min(1e-6)).clamp(0.0, 1.0),
                        torch.zeros_like(l10),
                    )
                    main_l10_2 = torch.stack([l10_vs_max, l10_share], dim=-1).to(dtype=m_dtype)
                else:
                    main_l10_2 = torch.zeros((b_size, c_slate, 2), dtype=m_dtype, device=z_cand.device)
                main_parts.append(main_neural_2)
                main_parts.append(main_l10_2)
            static_main = torch.cat(main_parts, dim=-1)

            if self.span_replenishment_enabled:
                assert item_span_feats is not None and item_raw_e is not None
                # Per-span relative repeat competition (O(C), exact Bayes-rule share + vs-max):
                sum_e_h = item_raw_e.sum(dim=1, keepdim=True)  # (B, 1, 5)
                max_e_h = item_raw_e.max(dim=1, keepdim=True).values  # (B, 1, 5)
                item_expected_share_h = torch.where(
                    sum_e_h > 1e-6, (item_raw_e / sum_e_h.clamp_min(1e-6)).clamp(0.0, 1.0), torch.zeros_like(item_raw_e)
                )
                item_expected_vs_max_h = torch.where(
                    max_e_h > 1e-6, (item_raw_e / max_e_h.clamp_min(1e-6)).clamp(0.0, 1.0), torch.zeros_like(item_raw_e)
                )
                item_span_3 = torch.cat(
                    [
                        item_span_feats[..., 0:1].to(dtype=static_main.dtype),
                        item_expected_share_h.unsqueeze(-1).to(dtype=static_main.dtype),
                        item_expected_vs_max_h.unsqueeze(-1).to(dtype=static_main.dtype),
                    ],
                    dim=-1,
                )
                c_sp_m: Optional[torch.Tensor] = (
                    cust_span_feats.to(dtype=static_main.dtype)
                    if (not self.esmm_order_gate and cust_span_feats is not None)
                    else None
                )
                hidden_s = _run_span_mlp(
                    self.mlp_blocks,
                    static_main,
                    item_span_in=item_span_3,
                    cust_span_in=c_sp_m,
                    num_spans=NUM_SPANS_5,
                    include_span_eye=False,
                    span_films=self.main_span_films,
                )  # (B, C, 5, prev)
                assert self.main_span_out is not None
                all_main_s = self.main_span_out(hidden_s)  # (B, C, 5)
                hidden = hidden_s[:, :, 0, :]
            else:
                hidden = static_main
                for block in self.mlp_blocks:
                    hidden = block(hidden)
                assert self.main_head is not None
                logits_1d = self.main_head(hidden).squeeze(-1)
                if self.item_horizon_head is not None:
                    mh_0 = self.item_horizon_head(hidden)
                    all_main_s = torch.cat([logits_1d.unsqueeze(-1), mh_0], dim=-1)
                else:
                    all_main_s = logits_1d.unsqueeze(-1)
                hidden_s = hidden.unsqueeze(2).expand(-1, -1, all_main_s.size(-1), -1)

            if self.main_prm_reranker is not None:
                if self.prm_decoupled:
                    prm_base_main_logits = all_main_s[..., 0]
                    prm_base_main_horizon_logits = all_main_s[..., 1:] if all_main_s.size(-1) > 1 else None
                    if candidate_mask is not None:
                        prm_base_main_logits = prm_base_main_logits.masked_fill(~candidate_mask, -torch.inf)
                        if prm_base_main_horizon_logits is not None:
                            prm_base_main_horizon_logits = prm_base_main_horizon_logits.masked_fill(
                                ~candidate_mask.unsqueeze(-1), -torch.inf
                            )
                    prm_v_exp = v_exp if self.prm_tower_grad else v_exp.detach()
                    prm_v_bn = v_bn if self.prm_tower_grad else v_bn.detach()
                    all_main_s, seen_partner_ctx = self.main_prm_reranker(
                        v_exp=prm_v_exp,
                        hidden_s=hidden_s.detach(),
                        z0=all_main_s.detach(),
                        pool_mask=seen_active,
                        return_anchor_ctx=(self.unseen_prm_reranker is not None),
                        v_shared=prm_v_bn,
                        clone_edge_table=prm_clone_edge_table,
                        cop_edge_table=prm_cop_edge_table,
                    )
                else:
                    all_main_s, seen_partner_ctx = self.main_prm_reranker(
                        v_exp=v_exp,
                        hidden_s=hidden_s,
                        z0=all_main_s,
                        pool_mask=seen_active,
                        return_anchor_ctx=(self.unseen_prm_reranker is not None),
                        v_shared=v_bn,
                    )

            logits = all_main_s[..., 0]
            item_horizon_logits = all_main_s[..., 1:] if all_main_s.size(-1) > 1 else None
            if candidate_mask is not None:
                logits = logits.masked_fill(~candidate_mask, -torch.inf)
                if item_horizon_logits is not None:
                    item_horizon_logits = item_horizon_logits.masked_fill(~candidate_mask.unsqueeze(-1), -torch.inf)

        unseen_logits = unseen_aux_60d_logits = unseen_item_horizon_logits = None
        if self.option_a_head is not None:
            want_unseen_prm = self.unseen_prm_reranker is not None
            unseen_res = self._score_unseen(
                v_exp,
                candidate_features,
                h_att,
                memory,
                k_mask,
                key_statistics,
                force_cold_mask,
                return_aux,
                cust_mlp_feats=(cust_mlp if self.option_a_head.num_cust_mlp_features > 0 else None),
                span_cust_feats=(cust_span_feats if (self.span_replenishment_enabled and not self.esmm_order_gate) else None),
                unseen_pool_mask=unseen_active,
                return_hidden=want_unseen_prm,
                return_cold_mask=want_unseen_prm,
                v_shared=v_bn,
            )
            if want_unseen_prm:
                unseen_logits, unseen_aux_60d_logits, unseen_item_horizon_logits, unseen_hidden_s, unseen_cold = unseen_res
                all_unseen_s = (
                    torch.cat([unseen_logits.unsqueeze(-1), unseen_item_horizon_logits], dim=-1)
                    if unseen_item_horizon_logits is not None
                    else unseen_logits.unsqueeze(-1)
                )
                assert self.unseen_prm_reranker is not None
                eff_partner_ctx = seen_partner_ctx
                if eff_partner_ctx is not None:
                    n_sp_u = all_unseen_s.size(-1)
                    cold_bs = unseen_cold[:, None].expand(-1, n_sp_u).reshape(b_size * n_sp_u, 1)
                    eff_partner_ctx = {
                        **eff_partner_ctx,
                        "valid": eff_partner_ctx["valid"] & (~cold_bs),
                    }
                if self.prm_decoupled:
                    prm_base_unseen_logits = all_unseen_s[..., 0]
                    prm_base_unseen_horizon_logits = all_unseen_s[..., 1:] if all_unseen_s.size(-1) > 1 else None
                    if candidate_mask is not None:
                        prm_base_unseen_logits = prm_base_unseen_logits.masked_fill(~candidate_mask, -torch.inf)
                        if prm_base_unseen_horizon_logits is not None:
                            prm_base_unseen_horizon_logits = prm_base_unseen_horizon_logits.masked_fill(
                                ~candidate_mask.unsqueeze(-1), -torch.inf
                            )
                    prm_v_exp_u = v_exp if self.prm_tower_grad else v_exp.detach()
                    prm_v_bn_u = v_bn if self.prm_tower_grad else v_bn.detach()
                    all_unseen_s, _ = self.unseen_prm_reranker(
                        v_exp=prm_v_exp_u,
                        hidden_s=unseen_hidden_s.detach(),
                        z0=all_unseen_s.detach(),
                        pool_mask=unseen_active,
                        partner_ctx=eff_partner_ctx,
                        v_shared=prm_v_bn_u,
                        clone_edge_table=prm_clone_edge_table,
                        cop_edge_table=prm_cop_edge_table,
                    )
                else:
                    all_unseen_s, _ = self.unseen_prm_reranker(
                        v_exp=v_exp,
                        hidden_s=unseen_hidden_s,
                        z0=all_unseen_s,
                        pool_mask=unseen_active,
                        partner_ctx=eff_partner_ctx,
                        v_shared=v_bn,
                    )
                unseen_logits = all_unseen_s[..., 0]
                unseen_item_horizon_logits = all_unseen_s[..., 1:] if all_unseen_s.size(-1) > 1 else None
            else:
                unseen_logits, unseen_aux_60d_logits, unseen_item_horizon_logits = unseen_res
            if candidate_mask is not None:
                unseen_logits = unseen_logits.masked_fill(~candidate_mask, -torch.inf)
                if unseen_aux_60d_logits is not None:
                    unseen_aux_60d_logits = unseen_aux_60d_logits.masked_fill(~candidate_mask, -torch.inf)
                if unseen_item_horizon_logits is not None:
                    unseen_item_horizon_logits = unseen_item_horizon_logits.masked_fill(
                        ~candidate_mask.unsqueeze(-1), -torch.inf
                    )

        esmm_order_logits: Optional[torch.Tensor] = None
        esmm_any_unseen_logits: Optional[torch.Tensor] = None
        esmm_cond_main_logits: Optional[torch.Tensor] = None
        esmm_cond_item_horizon_logits: Optional[torch.Tensor] = None
        esmm_cond_unseen_logits: Optional[torch.Tensor] = None
        esmm_cond_unseen_item_horizon_logits: Optional[torch.Tensor] = None
        if self.esmm_order_gate_head is not None:
            esmm_cond_main_logits = logits
            esmm_cond_item_horizon_logits = item_horizon_logits
            esmm_cond_unseen_logits = unseen_logits
            esmm_cond_unseen_item_horizon_logits = unseen_item_horizon_logits

            esmm_order_logits, esmm_any_unseen_logits, has_seen = self._compute_esmm_gates(
                customer_features=customer_features,
                industry_id=industry_id,
                sequence=sequence,
                attention_mask=attention_mask,
                seq_product_ids=safe_seq_pids,
                candidate_features=candidate_features,
                candidate_mask=candidate_mask,
                cond_main_1d=logits,
                cond_main_h=item_horizon_logits,
                cond_unseen_1d=unseen_logits,
                cond_unseen_h=unseen_item_horizon_logits,
                cust_span_feats=cust_span_feats,
                item_span_feats=item_span_feats,
            )
            ord_1d = esmm_order_logits[:, 0:1]
            un_gate_1d = esmm_any_unseen_logits[:, 0:1]
            ord_h = esmm_order_logits[:, 1:].unsqueeze(1) if self.num_item_future_horizons > 0 else None
            un_gate_h = esmm_any_unseen_logits[:, 1:].unsqueeze(1) if self.num_item_future_horizons > 0 else None

            # Stop-gradient on conditional logits inside joint products so negative-date gradients
            # (from L_gate and L_joint) flow ONLY into `esmm_order_head` and NEVER distort Main,
            # Option A, or the shared backbone!
            if logits is not None:
                main_joint_1d = combine_esmm_logits(ord_1d, logits.detach())
                logits = torch.where(has_seen[:, None], main_joint_1d, logits.detach().float())
                if candidate_mask is not None:
                    logits = logits.masked_fill(~candidate_mask, -torch.inf)
            if item_horizon_logits is not None and ord_h is not None:
                item_horizon_logits = combine_esmm_logits(ord_h, item_horizon_logits.detach())
                if candidate_mask is not None:
                    item_horizon_logits = item_horizon_logits.masked_fill(~candidate_mask.unsqueeze(-1), -torch.inf)
            if unseen_logits is not None:
                # On 1d, `ord_1d` is trained strictly on returning customers (`has_seen`), never on cold-start
                # `first_observed` (`~has_seen`), so keep cold-start 1d unseen logits strictly conditional
                # (avoid multiplying cold-start by an untrained OOD `ord_1d`).
                unseen_joint_1d = combine_esmm_unseen_logits(ord_1d, un_gate_1d, unseen_logits.detach(), has_seen[:, None])
                unseen_logits = torch.where(has_seen[:, None], unseen_joint_1d, unseen_logits.detach().float())
                if candidate_mask is not None:
                    unseen_logits = unseen_logits.masked_fill(~candidate_mask, -torch.inf)
            if unseen_item_horizon_logits is not None and ord_h is not None and un_gate_h is not None:
                unseen_item_horizon_logits = combine_esmm_unseen_logits(
                    ord_h, un_gate_h, unseen_item_horizon_logits.detach(), has_seen[:, None, None]
                )
                if candidate_mask is not None:
                    unseen_item_horizon_logits = unseen_item_horizon_logits.masked_fill(
                        ~candidate_mask.unsqueeze(-1), -torch.inf
                    )

        out = None
        if not skip_main_head and logits is not None:
            out = RankerOutput(
                scores=logits,
                raw_scores=logits,
                attn_weights=attn_w if return_diagnostics else None,
                h_attended=h_att,
                z_candidate=z_cand,
                token_0_weight=token_0_weight,
                history_weights=history_weights,
                memory=memory,
            )

        aux_60d_logits = None
        unseen_attn_logits = None
        cust_cycle_logits = None
        if return_aux:
            if not skip_main_head and hidden is not None and self.aux_60d_head is not None:
                aux_60d_logits = self.aux_60d_head(hidden).squeeze(-1)
                if candidate_mask is not None:
                    aux_60d_logits = aux_60d_logits.masked_fill(~candidate_mask, -torch.inf)
            if self.unseen_attn_head is not None:
                attn_feat = torch.cat([v_exp, h_att, v_exp * h_att], dim=-1)
                unseen_attn_logits = self.unseen_attn_head(attn_feat).squeeze(-1)
            if self.customer_cycle_head is not None:
                cust_cycle_logits = self.customer_cycle_head(memory[:, 0, :])

        return {
            "output": out,
            "v_bn": v_bn,
            "aux_60d_logits": aux_60d_logits,
            "unseen_logits": unseen_logits,
            "unseen_aux_60d_logits": unseen_aux_60d_logits,
            "unseen_attn_logits": unseen_attn_logits,
            "item_horizon_logits": item_horizon_logits,
            "unseen_item_horizon_logits": unseen_item_horizon_logits,
            "cust_cycle_logits": cust_cycle_logits,
            "esmm_order_logits": esmm_order_logits,
            "esmm_any_unseen_logits": esmm_any_unseen_logits,
            "esmm_cond_main_logits": esmm_cond_main_logits,
            "esmm_cond_unseen_logits": esmm_cond_unseen_logits,
            "esmm_cond_item_horizon_logits": esmm_cond_item_horizon_logits if return_aux else None,
            "esmm_cond_unseen_item_horizon_logits": esmm_cond_unseen_item_horizon_logits if return_aux else None,
            "prm_base_main_logits": prm_base_main_logits,
            "prm_base_main_horizon_logits": prm_base_main_horizon_logits if return_aux else None,
            "prm_base_unseen_logits": prm_base_unseen_logits,
            "prm_base_unseen_horizon_logits": prm_base_unseen_horizon_logits if return_aux else None,
        }

    @torch.no_grad()
    def forward_order_gate_only(
        self,
        *,
        company_text_embedding: torch.Tensor,
        city_id: torch.Tensor,
        region_id: torch.Tensor,
        industry_id: torch.Tensor,
        customer_features: torch.Tensor,
        sequence: torch.Tensor,
        attention_mask: torch.Tensor,
        seq_product_ids: torch.Tensor,
        seq_seen_local_ids: torch.Tensor,
        seq_purchase_dates: torch.Tensor,
        prediction_day: torch.Tensor,
        seen_bn_indices: torch.Tensor,
        seen_candidate_features: torch.Tensor,
        seen_candidate_mask: torch.Tensor,
        cust_span_feats: torch.Tensor,
        seen_item_repl_params: torch.Tensor,
        precomputed_v_bn: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Fast exact separated `p_purchase` inference (`esmm_order_gate_head`) strictly over each buyer's `K` seen items.

        Mathematically identical (`< 1e-5`) to `forward(...)["esmm_order_logits"]` because `esmm_order_gate_head`
        depends strictly on customer state + seen-item repeat summaries (zero unseen items, zero `OptionAUnseenHead`,
        zero `esmm_unseen_gate_head`). Reduces candidate slate size from `C = 1,231` to `K ~ 4..19` (~150x smaller).
        """
        if not self.esmm_order_gate or self.esmm_order_gate_head is None:
            raise ValueError("forward_order_gate_only requires esmm_order_gate=True.")
        if self.main_prm_reranker is not None or self.self_attn_hist_bias:
            raise ValueError("forward_order_gate_only supports non-PRM / non-hist-bias ESMM rankers (T2-1).")

        b_size = company_text_embedding.size(0)
        seq_len = attention_mask.size(1)
        k_slate = seen_candidate_features.size(1)
        c_total = precomputed_v_bn.size(0)
        dev = seen_candidate_features.device
        n_spans = self.num_esmm_spans

        elig_mask = seen_candidate_mask.bool()
        seen_flag = seen_candidate_features[..., 0] > 0.5
        seen_active = seen_flag & elig_mask

        item_span_feats: Optional[torch.Tensor] = None
        item_raw_e: Optional[torch.Tensor] = None
        cand_f = seen_candidate_features
        if self.span_replenishment_enabled:
            item_span_feats, item_raw_e = compute_item_span_feats_from_params_torch(
                seen_item_repl_params, active_mask=seen_active, return_raw_expected=True
            )
            if cand_f.size(-1) >= 43:
                col4 = item_span_feats[..., 0, 1:2].to(dtype=cand_f.dtype)
                col42 = item_span_feats[..., 0, 2:3].to(dtype=cand_f.dtype)
                cf_parts = [cand_f[..., :4], col4, cand_f[..., 5:42], col42]
                if cand_f.size(-1) > 43:
                    cf_parts.append(cand_f[..., 43:])
                cand_f = torch.cat(cf_parts, dim=-1)

        token0_cust = (
            customer_features.index_select(-1, self._token0_cust_idx)
            if len(self.token0_cust_indices) != self.num_customer_features
            else customer_features
        )

        v_bn = precomputed_v_bn
        purchase_days = (seq_purchase_dates * DAYS_PER_YEAR).round()
        age_days = (prediction_day[:, None] - purchase_days).clamp_min(0)
        age = age_days / (age_days + 90.0)

        z_text = self.cust_text_proj(company_text_embedding)
        z_tab = self.cust_tab_proj(
            torch.cat(
                [
                    self.city_embedding(city_id),
                    self.region_embedding(region_id),
                    self.industry_embedding(industry_id),
                    token0_cust,
                ],
                dim=-1,
            )
        )
        t_0 = (self.token0_fusion(torch.cat([z_text, z_tab], dim=-1)) + self.type_embedding.weight[0]).unsqueeze(1)

        safe_seq_pids = torch.where(
            (seq_product_ids >= 0) & (seq_product_ids <= c_total),
            seq_product_ids,
            torch.zeros_like(seq_product_ids),
        )
        v_padded = F.pad(v_bn, (0, 0, 1, 0))
        t_hist = F.embedding(safe_seq_pids, v_padded, padding_idx=0)
        t_hist = t_hist + self.pos_embedding[:, :seq_len, :] + self.type_embedding.weight[1]

        m_raw = torch.cat([t_0, t_hist], dim=1)
        k_mask = F.pad(attention_mask == 0, (1, 0), value=False)

        hist_curr_5: Optional[torch.Tensor] = None
        if self.span_replenishment_enabled and self.num_hist_extra_status > 0:
            assert item_span_feats is not None and item_raw_e is not None
            item_exp_0_60d = (torch.log1p(item_raw_e.sum(dim=-1)) / _LOG1P_10).clamp(0.0, 1.0)
            item_lapse_now = item_span_feats[..., 0, 2].float()
            item_due_now = item_span_feats[..., 0, 1].float()
            item_last10_now = (
                cand_f[..., 43].float()
                if cand_f.size(-1) >= 44
                else torch.zeros((b_size, k_slate), dtype=torch.float32, device=dev)
            )
            item_cat_share_now = (
                cand_f[..., 5].float()
                if cand_f.size(-1) > 5
                else torch.zeros((b_size, k_slate), dtype=torch.float32, device=dev)
            )
            bn_status_5 = torch.stack(
                [item_exp_0_60d, item_lapse_now, item_due_now, item_last10_now, item_cat_share_now], dim=-1
            )  # (B, K, 5)
            bn_status_pad = F.pad(bn_status_5, (0, 0, 1, 0))  # (B, K+1, 5)
            safe_local_ids = torch.where(
                (seq_seen_local_ids >= 0) & (seq_seen_local_ids <= k_slate),
                seq_seen_local_ids,
                torch.zeros_like(seq_seen_local_ids),
            )
            idx_g = safe_local_ids.unsqueeze(-1).expand(-1, -1, NUM_HIST_SPAN_STATUS_FEATURES)
            hist_curr_5 = torch.gather(bn_status_pad, 1, idx_g)
            hist_curr_5 = hist_curr_5 * (attention_mask > 0).unsqueeze(-1).float()

        memory = torch.nan_to_num(self.memory_encoder(m_raw, src_key_padding_mask=k_mask), nan=0.0)

        seq_clean = torch.cat(
            [
                sequence[..., :HISTORY_AGE_INDEX],
                age.to(dtype=sequence.dtype).unsqueeze(-1),
                sequence[..., HISTORY_AGE_INDEX + 1 :],
            ],
            dim=-1,
        )
        active_hist_stats = seq_clean.index_select(-1, self._active_seq_stat_idx)
        if self.span_replenishment_enabled and self.num_hist_extra_status > 0:
            assert hist_curr_5 is not None
            active_hist_stats = torch.cat(
                [active_hist_stats, hist_curr_5.to(dtype=active_hist_stats.dtype)], dim=-1
            )

        key_statistics = torch.cat(
            (
                F.pad(token0_cust[:, None, :], (self.num_hist_key_stats, 0)),
                F.pad(active_hist_stats, (0, self.num_token0_cust_features)),
            ),
            dim=1,
        )

        # Attend ONLY over each customer's K seen items (zero unseen compute!)
        safe_seen_idx = seen_bn_indices.clamp(0, max(0, c_total - 1))
        v_seen = F.embedding(safe_seen_idx, v_bn)  # (B, K, D)
        z_cand, h_att, _ = self._attend_candidates(
            v_seen, cand_f, memory, k_mask, key_statistics, return_diagnostics=False, v_shared=None
        )

        m_dtype = h_att.dtype
        z_cand_in = z_cand.to(dtype=m_dtype)
        main_parts = [z_cand_in, h_att, z_cand_in * h_att, cand_f.to(dtype=m_dtype)]
        if self.num_cust_mlp_features > 0:
            cust_mlp = (
                customer_features.index_select(-1, self._cust_mlp_idx)
                .to(dtype=m_dtype)
                .unsqueeze(1)
                .expand(-1, k_slate, -1)
            )
            main_parts.append(cust_mlp)
        if self.span_replenishment_enabled and self.main_static_rel_dim > 0:
            s_main = (z_cand.float() * h_att.float()).sum(dim=-1) / math.sqrt(float(self.d_model))
            main_neural_2 = _compute_pool_z_and_gap_max(s_main, seen_active).to(dtype=m_dtype)
            main_l10_2 = torch.zeros((b_size, k_slate, 2), dtype=m_dtype, device=dev)
            main_parts.append(main_neural_2)
            main_parts.append(main_l10_2)
        static_main = torch.cat(main_parts, dim=-1)

        if self.span_replenishment_enabled:
            assert item_span_feats is not None and item_raw_e is not None
            sum_e_h = item_raw_e.sum(dim=1, keepdim=True)
            max_e_h = item_raw_e.max(dim=1, keepdim=True).values
            item_expected_share_h = torch.where(
                sum_e_h > 1e-6, (item_raw_e / sum_e_h.clamp_min(1e-6)).clamp(0.0, 1.0), torch.zeros_like(item_raw_e)
            )
            item_expected_vs_max_h = torch.where(
                max_e_h > 1e-6, (item_raw_e / max_e_h.clamp_min(1e-6)).clamp(0.0, 1.0), torch.zeros_like(item_raw_e)
            )
            item_span_3 = torch.cat(
                [
                    item_span_feats[..., 0:1].to(dtype=static_main.dtype),
                    item_expected_share_h.unsqueeze(-1).to(dtype=static_main.dtype),
                    item_expected_vs_max_h.unsqueeze(-1).to(dtype=static_main.dtype),
                ],
                dim=-1,
            )
            hidden_s = _run_span_mlp(
                self.mlp_blocks,
                static_main,
                item_span_in=item_span_3,
                cust_span_in=None,
                num_spans=NUM_SPANS_5,
                include_span_eye=False,
                span_films=self.main_span_films,
            )
            assert self.main_span_out is not None
            all_main_s = self.main_span_out(hidden_s)  # (B, K, 5)
        else:
            hidden = static_main
            for block in self.mlp_blocks:
                hidden = block(hidden)
            assert self.main_head is not None
            logits_1d = self.main_head(hidden).squeeze(-1)
            if self.item_horizon_head is not None:
                all_main_s = torch.cat([logits_1d.unsqueeze(-1), self.item_horizon_head(hidden)], dim=-1)
            else:
                all_main_s = logits_1d.unsqueeze(-1)

        # Compute exact order-gate inputs strictly from seen summaries + customer timing/profile
        seen_count = seen_active.sum(dim=-1, keepdim=True).float()
        has_seen = seen_active.any(dim=-1)
        seen_sku_count_norm = (torch.log1p(seen_count) / ESMM_SEEN_COUNT_LOG_CAP).clamp(0.0, 1.0)

        valid_seq = attention_mask.bool()
        n_valid = valid_seq.sum(dim=-1, keepdim=True).float()
        mean_hist_qty = torch.where(
            n_valid > 0.0,
            (sequence[..., 0].float() * valid_seq.float()).sum(dim=-1, keepdim=True) / n_valid.clamp_min(1.0),
            torch.zeros_like(n_valid),
        ).clamp(0.0, 1.0)

        main_all_s = all_main_s.float().permute(0, 2, 1)  # (B, S, K)
        p_m = torch.where(
            seen_active[:, None, :],
            torch.sigmoid(main_all_s.clamp(-40.0, 40.0)),
            torch.zeros_like(main_all_s),
        )
        if self.span_replenishment_enabled and item_span_feats is not None:
            item_peak = item_span_feats[..., 0].float().permute(0, 2, 1).clamp(0.0, 1.0)
            item_qty_z = item_span_feats[..., 1].float().permute(0, 2, 1).clamp(-1.0, 1.0)
        elif cand_f.size(-1) >= 43:
            item_peak = cand_f[..., 42].float().clamp(0.0, 1.0)[:, None, :]
            item_qty_z = cand_f[..., 4].float().clamp(-1.0, 1.0)[:, None, :]
        else:
            item_peak = torch.zeros((b_size, 1, k_slate), dtype=torch.float32, device=dev)
            item_qty_z = torch.zeros((b_size, 1, k_slate), dtype=torch.float32, device=dev)

        weighted_due_count = (
            torch.log1p((p_m * item_peak).sum(dim=-1).clamp_min(0.0)) / ESMM_LOG_NORM_CAP
        ).clamp(0.0, 1.0)
        qty_due_sum = (p_m * item_qty_z).sum(dim=-1)
        weighted_qty_due = (
            torch.sign(qty_due_sum) * torch.log1p(qty_due_sum.abs()) / ESMM_LOG_NORM_CAP
        ).clamp(-1.0, 1.0)
        seen_prob_sum = (torch.log1p(p_m.sum(dim=-1).clamp_min(0.0)) / ESMM_LOG_NORM_CAP).clamp(0.0, 1.0)
        seen_prob_max = p_m.max(dim=-1).values.clamp(0.0, 1.0)

        order_seen_summaries = torch.stack(
            [weighted_due_count, weighted_qty_due, seen_prob_sum, seen_prob_max], dim=-1
        )  # (B, S, 4)

        static_cust = (
            customer_features.index_select(-1, self._esmm_static_cust_idx).float()
            if len(self.esmm_static_cust_indices) != self.num_customer_features
            else customer_features.float()
        )
        order_base = torch.cat([static_cust, seen_sku_count_norm, mean_hist_qty], dim=-1)
        order_parts = [order_base.unsqueeze(1).expand(-1, n_spans, -1)]
        if self.span_replenishment_enabled:
            order_parts.append(cust_span_feats.float())
        order_parts.append(order_seen_summaries)
        order_in = torch.cat(order_parts, dim=-1).float()

        with _autocast_disabled_ctx(dev):
            ord_logits = self.esmm_order_gate_head(order_in).float()  # (B, S)
        return {
            "esmm_order_logits": ord_logits,
            "has_seen": has_seen,
        }


def strip_wave2b_training_aux(state_dict: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Strip training-only aux heads while PRESERVING inference `option_a_head` & `item_horizon_head`."""
    return {
        k: v
        for k, v in state_dict.items()
        if not k.startswith("aux_60d_head.")
        and not k.startswith("unseen_attn_head.")
        and not k.startswith("option_a_head.aux_60d_head.")
        and not k.startswith("customer_cycle_head.")
    }


def evaluate_pure_unseen_predictions(
    scores: torch.Tensor,
    *,
    allowed_bn: torch.Tensor,
    unseen_bn: torch.Tensor,
    new_target_bn: torch.Tensor,
    first_observed: torch.Tensor,
) -> Dict[str, Any]:
    """Evaluate Pure Unseen Ranking (masking all previously bought formulations out).

    Reports exact overall, returning-customer, and first-observed-customer Pure Unseen@10 / @25
    hits, recall, and NDCG@10 (over baskets containing >= 1 new target).
    """
    elig_unseen = allowed_bn.bool() & unseen_bn.bool()
    if not torch.isfinite(scores[elig_unseen]).all():
        raise ValueError("Eligible unseen formulations require finite scores.")
    masked = scores.masked_fill(~elig_unseen, -torch.inf)
    k_max = min(25, scores.size(1))
    order = masked.argsort(dim=-1, descending=True, stable=True)[:, :k_max]
    valid_top = elig_unseen.gather(1, order)
    hits_mat = (new_target_bn.bool() & elig_unseen).gather(1, order) & valid_top

    new_counts = new_target_bn.bool().sum(dim=-1)
    fo_np = first_observed.bool().cpu().numpy()
    ret_np = ~fo_np
    hits_np = hits_mat.cpu().numpy().astype(np.float64)
    new_cnt_np = new_counts.cpu().numpy()
    discounts = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))

    def _cohort(mask_b: np.ndarray) -> Dict[str, Any]:
        tot_new = int(new_cnt_np[mask_b].sum())
        has_new = mask_b & (new_cnt_np > 0)
        n_new_baskets = int(has_new.sum())
        h10 = int(hits_np[mask_b, :10].sum())
        h25 = int(hits_np[mask_b, :k_max].sum())
        if n_new_baskets > 0:
            dcg = (hits_np[has_new, :10] * discounts[:min(10, k_max)]).sum(axis=1)
            k_ideal = np.minimum(new_cnt_np[has_new], 10)
            cum_disc = np.concatenate([[0.0], np.cumsum(discounts)])
            idcg = cum_disc[k_ideal]
            ndcg10 = float(np.mean(dcg / np.maximum(idcg, 1e-12)))
        else:
            ndcg10 = 0.0
        return {
            "baskets_with_new": n_new_baskets,
            "total_new_targets": tot_new,
            "pure_unseen_hits@10": h10,
            "pure_unseen_recall@10": float(h10 / tot_new) if tot_new > 0 else 0.0,
            "pure_unseen_hits@25": h25,
            "pure_unseen_recall@25": float(h25 / tot_new) if tot_new > 0 else 0.0,
            "pure_unseen_ndcg@10_new_baskets": ndcg10,
        }

    all_mask = np.ones(len(fo_np), dtype=bool)
    return {
        "overall": _cohort(all_mask),
        "returning": _cohort(ret_np),
        "first_observed": _cohort(fo_np),
    }


def _customer_fold_assignment(customer_ids: Sequence[str], n_folds: int = 2) -> np.ndarray:
    """Deterministic cross-process SHA-256 customer-grouped fold assignment."""
    ids = [str(cid).strip() for cid in customer_ids]
    keys = sorted(set(ids), key=lambda cid: (hashlib.sha256(cid.encode()).digest(), cid))
    if not 2 <= n_folds <= len(keys):
        raise ValueError("Customer-grouped calibration requires at least one customer per fold and two folds.")
    assignments = {cid: i % n_folds for i, cid in enumerate(keys)}
    return np.asarray([assignments[cid] for cid in ids], dtype=np.int64)


def _prepare_exact_top_candidates(
    s_main: np.ndarray,
    s_unseen: np.ndarray,
    allowed: np.ndarray,
    unseen: np.ndarray,
    target: np.ndarray,
    new_target: np.ndarray,
    top_k_each: int = 25,
) -> Dict[str, np.ndarray]:
    """Pre-extract Top-K repeat items (by `s_main`) + Top-K unseen items (by `s_unseen`) per basket.

    Because `a > 0` preserves relative ordering among unseen items and repeats are untouched, the
    Top-10 (and Top-25) of `where(is_repeat, s_main, a * s_unseen + b)` is mathematically identical
    to ranking all `C` candidates whenever `top_k_each >= 10` (25 gives exact Top-25 parity too).
    """
    n_rows, n_c = s_main.shape
    k_rep = min(int(top_k_each), n_c)
    k_uns = min(int(top_k_each), n_c)

    rep_elig = allowed & (~unseen)
    uns_elig = allowed & unseen

    rep_scores_full = np.where(rep_elig, s_main, -np.inf)
    uns_scores_full = np.where(uns_elig, s_unseen, -np.inf)

    rep_idx = np.argsort(-rep_scores_full, axis=1, kind="mergesort")[:, :k_rep]
    uns_idx = np.argsort(-uns_scores_full, axis=1, kind="mergesort")[:, :k_uns]

    rows = np.arange(n_rows)[:, None]
    rep_s = rep_scores_full[rows, rep_idx]
    uns_s = uns_scores_full[rows, uns_idx]
    rep_y = (target[rows, rep_idx] & rep_elig[rows, rep_idx]).astype(np.float64)
    uns_y = (target[rows, uns_idx] & uns_elig[rows, uns_idx]).astype(np.float64)
    uns_new = (new_target[rows, uns_idx] & uns_elig[rows, uns_idx]).astype(np.float64)
    tot_pos = target.sum(axis=1)

    return {
        "candidate_indices": np.concatenate([rep_idx, uns_idx], axis=1),
        "rep_s": rep_s,
        "uns_s": uns_s,
        "rep_y": rep_y,
        "uns_y": uns_y,
        "uns_new": uns_new,
        "tot_pos": tot_pos,
    }


def _eval_affine_ab_fast(
    rep_s: np.ndarray,
    uns_s: np.ndarray,
    cand_y: np.ndarray,
    cand_new: np.ndarray,
    cand_idx: np.ndarray,
    tot_pos: np.ndarray,
    a: float,
    b: float,
) -> Tuple[float, int, float]:
    """Fast exact Top-10 evaluation over pre-sliced `(N_sub, <=10)` repeat + unseen arrays."""
    cand_s = np.concatenate([rep_s, a * uns_s + b], axis=1)
    order = np.lexsort((cand_idx, -cand_s), axis=1)[:, :10]
    rows = np.arange(len(cand_s))[:, None]
    return _mixed_top10_metrics(cand_y[rows, order], cand_new[rows, order], tot_pos)


def _eval_affine_ab_on_subset(
    pre: Mapping[str, np.ndarray],
    row_mask: np.ndarray,
    a: float,
    b: float,
) -> Tuple[float, int, float]:
    """Compute exact `(ndcg@10, new_hits@10, recall@10)` on `row_mask` for `(a, b)` with `a > 0`."""
    k_rep = min(10, pre["rep_s"].shape[1])
    k_uns = min(10, pre["uns_s"].shape[1])
    rep_s = pre["rep_s"][row_mask, :k_rep]
    uns_s = pre["uns_s"][row_mask, :k_uns]
    rep_y = pre["rep_y"][row_mask, :k_rep]
    uns_y = pre["uns_y"][row_mask, :k_uns]
    uns_new = pre["uns_new"][row_mask, :k_uns]
    tot_pos = pre["tot_pos"][row_mask]
    n_rep_full = pre["rep_s"].shape[1]
    cand_idx = np.concatenate(
        [pre["candidate_indices"][row_mask, :k_rep], pre["candidate_indices"][row_mask, n_rep_full : n_rep_full + k_uns]],
        axis=1,
    )
    cand_y = np.concatenate([rep_y, uns_y], axis=1)
    cand_new = np.concatenate([np.zeros_like(rep_y), uns_new], axis=1)
    return _eval_affine_ab_fast(rep_s, uns_s, cand_y, cand_new, cand_idx, tot_pos, a, b)


def _mixed_top10_metrics(hits, new_hits, target_counts):
    """Match evaluate_base_name_predictions, including ineligible targets and zero-hit rows."""
    if not len(target_counts):
        return 0.0, 0, 0.0
    discounts = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))
    dcg = (hits * discounts[:hits.shape[1]]).sum(axis=1)
    ideal = np.r_[0.0, discounts.cumsum()][np.minimum(target_counts, 10)]
    ndcg = np.divide(dcg, ideal, out=np.zeros_like(dcg), where=ideal > 0)
    recall = hits.sum(axis=1) / np.maximum(target_counts, 1)
    return float(ndcg.mean()), int(new_hits.sum()), float(recall.mean())


def _fit_affine_ab_on_subset(
    pre: Mapping[str, np.ndarray],
    s_main: np.ndarray,
    s_unseen: np.ndarray,
    elig_unseen: np.ndarray,
    fit_mask: np.ndarray,
) -> Tuple[float, float, Tuple[float, int, float]]:
    """Coarse-to-fine deterministic search over `(a > 0, b)` maximizing `(ndcg@10, new_hits@10, rec@10)`.

    Centers the `b` search grid using the active competition boundary between finite Top-10 repeat
    `s_main` scores (`pre["rep_s"]`) and finite Top-10 unseen `s_unseen` scores (`pre["uns_s"]`),
    never relying on `s_main[elig_unseen]` (which can collapse arbitrarily negative under separated
    repeat-only Main Head training while being unused by `where(unseen, a * s_unseen + b, s_main)`).
    """
    k_rep = min(10, pre["rep_s"].shape[1])
    k_uns = min(10, pre["uns_s"].shape[1])
    n_rep_full = pre["rep_s"].shape[1]
    rep_top = pre["rep_s"][fit_mask, :k_rep]
    uns_top = pre["uns_s"][fit_mask, :k_uns]
    rep_y_sub = pre["rep_y"][fit_mask, :k_rep]
    uns_y_sub = pre["uns_y"][fit_mask, :k_uns]
    uns_new_sub = pre["uns_new"][fit_mask, :k_uns]
    tot_pos_sub = pre["tot_pos"][fit_mask]
    cand_idx_sub = np.concatenate(
        [pre["candidate_indices"][fit_mask, :k_rep], pre["candidate_indices"][fit_mask, n_rep_full : n_rep_full + k_uns]],
        axis=1,
    )
    cand_y_sub = np.concatenate([rep_y_sub, uns_y_sub], axis=1)
    cand_new_sub = np.concatenate([np.zeros_like(rep_y_sub), uns_new_sub], axis=1)

    def _eval(a_v: float, b_v: float) -> Tuple[float, int, float]:
        return _eval_affine_ab_fast(rep_top, uns_top, cand_y_sub, cand_new_sub, cand_idx_sub, tot_pos_sub, a_v, b_v)

    rep_vals = rep_top[np.isfinite(rep_top)]
    uns_vals = uns_top[np.isfinite(uns_top)]

    if len(rep_vals) and len(uns_vals):
        rep_ref = float(np.median(rep_vals))
        uns_ref = float(np.median(uns_vals))
        rep_std = float(np.std(rep_vals)) if len(rep_vals) > 1 else 1.0
        uns_std = float(np.std(uns_vals)) if len(uns_vals) > 1 else 1.0
    else:
        u_m = elig_unseen[fit_mask]
        rep_ref = float(s_main[fit_mask][u_m].mean()) if bool(u_m.any()) else 0.0
        uns_ref = float(s_unseen[fit_mask][u_m].mean()) if bool(u_m.any()) else 0.0
        rep_std, uns_std = 1.0, 1.0

    # Also include legacy unseen-mean center as a candidate seed when finite
    u_m = elig_unseen[fit_mask]
    legacy_main_u = float(s_main[fit_mask][u_m].mean()) if bool(u_m.any()) else rep_ref
    legacy_uns_u = float(s_unseen[fit_mask][u_m].mean()) if bool(u_m.any()) else uns_ref

    best_a, best_b = 1.0, rep_ref - uns_ref
    best_key = _eval(best_a, best_b)
    leg_b = legacy_main_u - legacy_uns_u
    leg_key = _eval(1.0, leg_b)
    if leg_key > best_key:
        best_key = leg_key
        best_a, best_b = 1.0, leg_b

    # Adaptive span covers full repeat-vs-unseen transition regardless of logit scale
    b_span = float(np.clip(max(6.0, 3.0 * (rep_std + uns_std)), 6.0, 24.0))
    a_list = np.linspace(0.2, 2.0, 19).tolist()
    if uns_std > 1e-3 and rep_std > 1e-3:
        a_scale = float(np.clip(rep_std / uns_std, 0.05, 5.0))
        if a_scale < 0.2 or a_scale > 2.0:
            a_list.append(a_scale)
    b_offsets = np.linspace(-b_span, b_span, 25)
    for a in a_list:
        b_center = rep_ref - float(a) * uns_ref
        for db in b_offsets:
            b = b_center + float(db)
            key = _eval(float(a), b)
            if key > best_key:
                best_key = key
                best_a, best_b = float(a), b

    # Multi-stage fine refinement around coarse winner (handles wider b_span cleanly)
    coarse_b_step = (2.0 * b_span) / 24.0
    for step_a, step_b in (
        (0.05, max(0.25, coarse_b_step * 0.5)),
        (0.02, 0.08),
        (0.01, 0.03),
    ):
        cand_as = [max(0.05, best_a + da) for da in (-2 * step_a, -step_a, 0.0, step_a, 2 * step_a)]
        cand_bs = [best_b + db for db in (-2 * step_b, -step_b, 0.0, step_b, 2 * step_b)]
        for a in cand_as:
            for b in cand_bs:
                key = _eval(float(a), float(b))
                if key > best_key:
                    best_key = key
                    best_a, best_b = float(a), float(b)

    return best_a, best_b, best_key


def fit_oof_affine_unseen_blend(
    s_main: torch.Tensor,
    s_unseen: torch.Tensor,
    *,
    allowed_bn: torch.Tensor,
    unseen_bn: torch.Tensor,
    target_bn: torch.Tensor,
    new_target_bn: torch.Tensor,
    customer_ids: Sequence[str],
    n_folds: int = 2,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Produce strictly out-of-fold 2-param affine blended scores `where(is_repeat, s_main, a*s_unseen + b)`.

    Splits customers into `n_folds` disjoint deterministic SHA-256 folds so every basket's `(a, b)`
    is fit strictly on OTHER customers. Also fits and reports the full-validation `(a, b)` pair for
    deployment inspection.
    """
    s_main_np = s_main.detach().cpu().numpy().astype(np.float64)
    s_unseen_np = s_unseen.detach().cpu().numpy().astype(np.float64)
    allowed_np = allowed_bn.detach().cpu().numpy().astype(bool)
    unseen_np = unseen_bn.detach().cpu().numpy().astype(bool)
    target_np = target_bn.detach().cpu().numpy().astype(bool)
    new_target_np = new_target_bn.detach().cpu().numpy().astype(bool)
    elig_unseen_np = allowed_np & unseen_np

    folds = _customer_fold_assignment(customer_ids, n_folds=n_folds)
    pre = _prepare_exact_top_candidates(
        s_main_np, s_unseen_np, allowed_np, unseen_np, target_np, new_target_np, top_k_each=25
    )

    oof_blended = np.empty_like(s_main_np)
    fold_records = []
    for f in range(int(n_folds)):
        val_m = folds == f
        fit_m = ~val_m
        a_f, b_f, (fit_ndcg, fit_new, fit_rec) = _fit_affine_ab_on_subset(
            pre, s_main_np, s_unseen_np, elig_unseen_np, fit_m
        )
        s_u_safe = np.where(elig_unseen_np[val_m], s_unseen_np[val_m], 0.0)
        s_m_safe = np.where(allowed_np[val_m], s_main_np[val_m], 0.0)
        oof_scores_f = np.where(unseen_np[val_m], a_f * s_u_safe + b_f, s_m_safe)
        oof_scores_f = np.where(allowed_np[val_m], oof_scores_f, -np.inf)
        oof_blended[val_m] = oof_scores_f
        fold_records.append(
            {
                "fold": f,
                "oof_baskets": int(val_m.sum()),
                "fit_baskets": int(fit_m.sum()),
                "a": float(a_f),
                "b": float(b_f),
                "fit_ndcg@10": float(fit_ndcg),
                "fit_new_hits@10": int(fit_new),
                "fit_recall@10": float(fit_rec),
            }
        )

    all_mask = np.ones(len(customer_ids), dtype=bool)
    a_full, b_full, (full_ndcg, full_new, full_rec) = _fit_affine_ab_on_subset(
        pre, s_main_np, s_unseen_np, elig_unseen_np, all_mask
    )
    meta = {
        "n_folds": int(n_folds),
        "customer_grouped_oof": True,
        "folds": fold_records,
        "deployment_full_fit": {
            "a": float(a_full),
            "b": float(b_full),
            "ndcg@10": float(full_ndcg),
            "new_hits@10": int(full_new),
            "recall@10": float(full_rec),
        },
    }
    return torch.from_numpy(oof_blended), meta


def _infer_wave2_cfg_from_state(
    state: Mapping[str, torch.Tensor],
    base_cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    """Auto-detect legacy 42D/7D, 43D/8D, or 43D/11D feature dims, heads, memory depth, seq_len, & unseen head."""
    from .replenishment_timing import (
        CUST_11_REPLENISHMENT_MLP_INDICES,
        CUST_14_REPLENISHMENT_MLP_INDICES,
        NUM_CAND_43_TIMING_FEATURES,
        NUM_CAND_44_FEATURES,
        NUM_CUST_11_TIMING_FEATURES,
        NUM_CUST_14_TIMING_FEATURES,
    )
    num_cand_43_features = NUM_CAND_42_FEATURES + 1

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
        eff_cfg["include_due_delta_features"] = inferred_cand in (num_cand_43_features, NUM_CAND_44_FEATURES)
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
                    eff_cfg["cust_mlp_feature_indices"] = (0, 1, 2)
                else:
                    raise ValueError(
                        f"Cannot infer cust_mlp_feature_indices: mlp_in={mlp_in}, 3*d_model+n_cand={3 * d_m + n_c}, "
                        f"extra_mlp={extra_mlp}, num_customer_features={eff_cfg.get('num_customer_features')}."
                    )
    return eff_cfg
