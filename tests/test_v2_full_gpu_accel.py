"""Unit & numerical-parity tests for G4 (RTX PRO 6000 Blackwell) & A100 training/eval optimizations."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch._dynamo as dynamo
from torch.nn import functional as F

from recommender.experiments.v2_full.gpu_accel import (
    GPUResidentTrainStore,
    GPUResidentValSplit,
    PinnedCandRingBuffer,
    _estimate_train_store_bytes,
    resolve_5span_eval_cap,
    resolve_gpu_residency_mode,
)
from recommender.experiments.v2_full.multi_horizon import (
    NUM_CUST_CYCLE_HORIZONS,
    NUM_ITEM_FUTURE_HORIZONS,
    materialize_mixed_multi_horizon_batch,
)
from recommender.experiments.v2_full.muon import (
    _NS_A,
    _NS_B,
    _NS_C,
    _cuda_ns5_bucket_shape,
    zeropower_via_newtonschulz5,
)
from recommender.experiments.v2_full.negative_dates import build_mixed_wave2_batch
from recommender.experiments.v2_full.run_v2_full_neg_dates import (
    _pad_global_indices_for_tpu,
    _score_split_with_due_delta,
)
from recommender.experiments.v2_full.span_replenishment import (
    ITEM_REPL_PARAM_DIM,
    NUM_CUST_SPAN_FEATURES,
    NUM_SPANS_5,
    _get_span_device_consts,
    materialize_mixed_span_batch,
)
from recommender.experiments.v2_full.wave2b_models import (
    Wave2BE2ERanker,
    build_product_pairwise_edges,
)


def _naive_ns5(grad: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    x = grad.float()
    trans = x.size(-2) > x.size(-1)
    if trans:
        x = x.mT
    norm = x.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1).clamp_min(eps) if x.ndim == 3 else x.norm().clamp_min(eps)
    x = x / norm
    for _ in range(steps):
        a = x @ x.mT
        b = _NS_B * a + _NS_C * (a @ a)
        x = _NS_A * x + b @ x
    return x.mT if trans else x


def test_muon_addmm_and_zero_padded_megabucketing_exact_parity():
    torch.manual_seed(7)
    tier2b_shapes = [
        (15, 64),
        (18, 64),
        (56, 128),
        (64, 64),
        (64, 128),
        (128, 128),
        (64, 136),
        (64, 225),
        (96, 192),
        (128, 256),
        (128, 384),
        (192, 384),
        (256, 289),
        (384, 430),
        (384, 434),
        (128, 1024),
    ]
    buckets = {}
    mats = []
    for r, c in tier2b_shapes:
        g = torch.randn(r, c, dtype=torch.float32)
        ref = _naive_ns5(g, steps=5)
        fast = zeropower_via_newtonschulz5(g, steps=5, use_bf16_on_cuda=False)
        assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-5), f"addmm mismatch for {(r, c)}"
        br, bc = _cuda_ns5_bucket_shape(r, c)
        assert br >= r and bc >= c
        buckets.setdefault((br, bc), []).append((len(mats), g, ref, r, c))
        mats.append((r, c))

    # All 16 Tier 2b matrix shapes should pack into at most 4 Tensor-Core-aligned buckets.
    assert len(buckets) <= 4
    for (br, bc), items in buckets.items():
        stacked = torch.zeros((len(items), br, bc), dtype=torch.float32)
        for k, (_idx, g, _ref, r, c) in enumerate(items):
            stacked[k, :r, :c].copy_(g)
        orth_all = zeropower_via_newtonschulz5(stacked, steps=5, use_bf16_on_cuda=False)
        for k, (_idx, _g, ref, r, c) in enumerate(items):
            got = orth_all[k, :r, :c]
            assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5), f"padded bucket mismatch for {(r, c)} in {(br, bc)}"


def test_vram_tier_policies_for_g4_a100_l4():
    dev_cuda = torch.device("cuda", 0)
    # 5-span eval batch size caps by VRAM tier
    assert resolve_5span_eval_cap(dev_cuda, total_vram_gib=96.0) == 1024  # G4 RTX PRO 6000 Blackwell
    assert resolve_5span_eval_cap(dev_cuda, total_vram_gib=80.0) == 1024  # A100 80GB
    assert resolve_5span_eval_cap(dev_cuda, total_vram_gib=40.0) == 512   # A100 40GB
    assert resolve_5span_eval_cap(dev_cuda, total_vram_gib=22.5) == 128   # L4 24GB
    assert resolve_5span_eval_cap(torch.device("cpu")) == 128

    # Realistic v2_full dataset footprint (~28.5 GiB cand_43 fp16 + ~2.2 GiB metadata)
    cand_b, meta_b = _estimate_train_store_bytes(
        n_pos=138_297,
        n_neg=138_297,
        n_bn=1200,
        seq_len=32,
        text_dim=1024,
        text_elem_size=2,
        cand_dim=43,
        cust_dim=11,
        has_aux_60d=False,
        has_span=True,
        span_nnz=4_000_000,
        has_mh=True,
    )
    gib = 1024**3
    assert resolve_gpu_residency_mode("auto", dev_cuda, cand_bytes=cand_b, meta_bytes=meta_b, free_vram_bytes=int(94 * gib)) == "full"
    assert resolve_gpu_residency_mode("auto", dev_cuda, cand_bytes=cand_b, meta_bytes=meta_b, free_vram_bytes=int(78 * gib)) == "full"
    assert resolve_gpu_residency_mode("auto", dev_cuda, cand_bytes=cand_b, meta_bytes=meta_b, free_vram_bytes=int(38 * gib)) == "meta"
    assert resolve_gpu_residency_mode("auto", dev_cuda, cand_bytes=cand_b, meta_bytes=meta_b, free_vram_bytes=int(15 * gib)) == "off"
    assert resolve_gpu_residency_mode("off", dev_cuda, cand_bytes=cand_b, meta_bytes=meta_b, free_vram_bytes=int(94 * gib)) == "off"
    # Explicit `full` safely downgrades to `meta` on A100-40GB
    assert resolve_gpu_residency_mode("full", dev_cuda, cand_bytes=cand_b, meta_bytes=meta_b, free_vram_bytes=int(38 * gib)) == "meta"


def _make_synthetic_split(n: int, c: int, seq_len: int, seed: int):
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    allowed = torch.ones((n, c), dtype=torch.bool)
    unseen = torch.rand((n, c), generator=g) > 0.35
    target = (torch.rand((n, c), generator=g) < 0.05) & allowed
    meta = {
        "customer_ids": [f"c_{seed}_{i}" for i in range(n)],
        "text_embedding": torch.randn((n, 1024), generator=g, dtype=torch.float16),
        "city_id": torch.randint(0, 10, (n,), generator=g, dtype=torch.long),
        "region_id": torch.randint(0, 5, (n,), generator=g, dtype=torch.long),
        "industry_id": torch.randint(0, 5, (n,), generator=g, dtype=torch.long),
        "tabular_features": torch.rand((n, 7), generator=g, dtype=torch.float32),
        "cust_timing_4": torch.rand((n, 4), generator=g, dtype=torch.float32),
        "sequence": torch.rand((n, seq_len, 9), generator=g, dtype=torch.float32),
        "attention_mask": torch.ones((n, seq_len), dtype=torch.long),
        "seq_product_ids": torch.randint(1, c + 1, (n, seq_len), generator=g, dtype=torch.long),
        "seq_purchase_dates": torch.rand((n, seq_len), generator=g, dtype=torch.float32) * 3.0,
        "prediction_days": torch.full((n,), 1200.0, dtype=torch.float32),
        "allowed_bn": allowed,
        "unseen_bn": unseen,
        "target_bn": target,
        "first_observed": torch.zeros((n,), dtype=torch.bool),
    }
    c38 = rng.uniform(-1.0, 1.0, size=(n, c, 38)).astype(np.float16)
    e5 = rng.uniform(0.0, 1.0, size=(n, c, 5)).astype(np.float16)
    it2 = rng.uniform(-1.0, 1.0, size=(n, c, 2)).astype(np.float16)

    # Synthetic Span CSR
    row_ptr = [0]
    bn_idx = []
    params = []
    for r in range(n):
        cols = np.sort(rng.choice(c, size=rng.integers(0, min(6, c)), replace=False)).astype(np.int32)
        bn_idx.append(cols)
        params.append(rng.uniform(0.5, 20.0, size=(len(cols), ITEM_REPL_PARAM_DIM)).astype(np.float16))
        row_ptr.append(row_ptr[-1] + len(cols))
    span = {
        "cust_span": torch.rand((n, NUM_SPANS_5, NUM_CUST_SPAN_FEATURES), generator=g, dtype=torch.float32),
        "row_ptr_np": np.asarray(row_ptr, dtype=np.int64),
        "bn_idx_np": np.concatenate(bn_idx) if bn_idx else np.empty((0,), dtype=np.int32),
        "params_np": np.concatenate(params, axis=0) if params else np.empty((0, ITEM_REPL_PARAM_DIM), dtype=np.float16),
    }

    # Synthetic Multi-Horizon CSR
    indptr = np.zeros((NUM_ITEM_FUTURE_HORIZONS, n + 1), dtype=np.int64)
    mh_indices = []
    for h in range(NUM_ITEM_FUTURE_HORIZONS):
        h_cols = []
        for r in range(n):
            cols = np.sort(rng.choice(c, size=rng.integers(0, min(4, c)), replace=False)).astype(np.int32)
            h_cols.append(cols)
            indptr[h, r + 1] = indptr[h, r] + len(cols)
        mh_indices.append(torch.from_numpy(np.concatenate(h_cols) if h_cols else np.empty((0,), dtype=np.int32)))
    mh = {
        "cust_targets": torch.rand((n, NUM_CUST_CYCLE_HORIZONS), generator=g) < 0.2,
        "cust_valid": torch.ones((n, NUM_CUST_CYCLE_HORIZONS), dtype=torch.bool),
        "item_valid": torch.ones((n, NUM_ITEM_FUTURE_HORIZONS), dtype=torch.bool),
        "item_csr_indptr": torch.from_numpy(indptr),
        "item_csr_indices": mh_indices,
    }
    return meta, c38, e5, it2, span, mh


@pytest.mark.parametrize("mode", ["full", "meta"])
def test_gpu_resident_train_store_exact_parity_with_reference_builder(mode: str):
    n_pos, n_neg, c, seq_len = 13, 11, 24, 8
    pos_meta, p_c38, p_e5, p_it2, p_span, p_mh = _make_synthetic_split(n_pos, c, seq_len, seed=11)
    neg_meta, n_c38, n_e5, n_it2, n_span, n_mh = _make_synthetic_split(n_neg, c, seq_len, seed=22)
    pos_w = torch.linspace(0.5, 1.5, n_pos)
    neg_w = torch.linspace(0.6, 1.4, n_neg)
    dev = torch.device("cpu")

    store = GPUResidentTrainStore(
        mode=mode,
        dev=dev,
        pos_meta=pos_meta,
        neg_meta=neg_meta,
        pos_cand38_mm=p_c38,
        pos_extra5_mm=p_e5,
        neg_cand38_mm=n_c38,
        neg_extra5_mm=n_e5,
        pos_item_timing2_mm=p_it2,
        neg_item_timing2_mm=n_it2,
        pos_cust_timing4=None,
        neg_cust_timing4=None,
        pos_item_last10_mm=None,
        neg_item_last10_mm=None,
        pos_cust_extra3=None,
        neg_cust_extra3=None,
        include_due_delta_features=True,
        use_replenishment_timing_43=True,
        use_repeat_rich_44=False,
        product_prior_median_gap_days=None,
        product_prior_std_gap_days=None,
        fallback_cust_median_gap_days=30.0,
        fallback_cust_std_gap_days=15.0,
        pos_sample_weights=pos_w,
        neg_sample_weights=neg_w,
        need_aux_60d=False,
        multi_horizon_data={"pos_train": p_mh, "neg_train": n_mh},
        span_replenishment_data={"pos_train": p_span, "neg_train": n_span},
        chunk_rows=7,
    )

    # Test shuffled full batch + padded tail batch
    batches = [
        np.array([0, 15, 3, 23, 7, 13, 12, 18], dtype=np.int64),
        np.array([20, 4, 19], dtype=np.int64),
    ]
    yielded = list(
        store.iter_epoch_batches(
            iter(batches),
            batch_size=8,
            pad_tail_batch=True,
            pad_fn=_pad_global_indices_for_tpu,
            num_workers=2,
            prefetch=2,
        )
    )
    assert len(yielded) == 2
    for raw_idx, (g_idx, real_b, vbm, inp, meta_b, mh_b) in zip(batches, yielded, strict=True):
        expected_g_idx, expected_real_b = _pad_global_indices_for_tpu(raw_idx, 8)
        assert real_b == expected_real_b
        assert np.array_equal(g_idx, expected_g_idx)
        assert vbm is not None and int(vbm.sum().item()) == expected_real_b

        ref_inp, ref_meta = build_mixed_wave2_batch(
            global_indices=expected_g_idx,
            pos_meta=pos_meta,
            neg_meta=neg_meta,
            pos_cand38_mm=p_c38,
            pos_extra5_mm=p_e5,
            neg_cand38_mm=n_c38,
            neg_extra5_mm=n_e5,
            dev=dev,
            pos_item_timing2_mm=p_it2,
            neg_item_timing2_mm=n_it2,
            include_due_delta_features=True,
            use_replenishment_timing_43=True,
            use_repeat_rich_44=False,
            pos_sample_weights=pos_w,
            neg_sample_weights=neg_w,
            cand_dtype=np.float16,
        )
        ref_span = materialize_mixed_span_batch(
            global_indices=expected_g_idx,
            n_pos=n_pos,
            pos_span=p_span,
            neg_span=n_span,
            n_bn=c,
            dev=dev,
        )
        ref_mh = materialize_mixed_multi_horizon_batch(
            global_indices=expected_g_idx,
            n_pos=n_pos,
            pos_mh=p_mh,
            neg_mh=n_mh,
            n_bn=c,
            dev=dev,
        )
        for k, v_ref in ref_inp.items():
            assert torch.equal(inp[k], v_ref), f"Mismatch in inp[{k!r}] for mode={mode}"
        for k, v_ref in ref_meta.items():
            if v_ref is None:
                assert meta_b[k] is None
            else:
                assert torch.equal(meta_b[k], v_ref), f"Mismatch in meta[{k!r}] for mode={mode}"
        assert torch.equal(inp["cust_span_feats"], ref_span["cust_span_feats"])
        assert torch.equal(inp["item_repl_params"].float(), ref_span["item_repl_params"].float())
        assert mh_b is not None
        for k, v_ref in ref_mh.items():
            assert torch.equal(mh_b[k], v_ref), f"Mismatch in mh[{k!r}] for mode={mode}"


def test_gpu_resident_val_split_and_tier2b_edge_caching_parity():
    n, c, seq_len = 11, 24, 8
    dev = torch.device("cpu")
    _get_span_device_consts(dev)
    meta, c38, e5, it2, span, _mh = _make_synthetic_split(n, c, seq_len, seed=33)
    attr_vocabs = {"category": 6, "subcategory": 8, "business_line": 4, "tier": 4, "unit": 4, "country_of_origin": 4}
    prod_inputs = {
        "text_embedding": torch.randn(c, 1024),
        "demand_features": torch.rand(c, 65),
        "attr_ids": {k: torch.randint(1, v, (c,)) for k, v in attr_vocabs.items()},
    }
    edges = build_product_pairwise_edges(prod_inputs, meta["target_bn"].float())

    for kw in (
        dict(self_attn_hist_bias=True),
        dict(top32_prm_reranker=True, prm_decoupled=True),
        dict(top32_prm_reranker=True, prm_decoupled=True, prm_tower_grad=True),
    ):
        model = Wave2BE2ERanker(
            product_attr_vocab_sizes=attr_vocabs,
            num_cities=10,
            num_regions=5,
            num_industries=5,
            num_candidate_features=43,
            num_customer_features=11,
            num_pairwise_bias_features=43,
            pure_v_query=True,
            option_a_unseen_head=True,
            unseen_dropout_cold_prob=0.0,
            aux_60d_enabled=False,
            num_item_future_horizons=4,
            esmm_order_gate=True,
            span_replenishment_enabled=True,
            memory_layers=2,
            product_pairwise_edges=edges,
            **kw,
        )
        model.eval()
        # Non-persistent edge views must NEVER enter state_dict()
        sd_keys = set(model.state_dict().keys())
        assert "_pmi_edge_mat" not in sd_keys
        assert "_prm_clone_edge_table" not in sd_keys
        assert "_prm_cop_edge_table" not in sd_keys

        # Reloading state_dict must repopulate non-persistent edge views automatically
        reloaded = Wave2BE2ERanker(
            product_attr_vocab_sizes=attr_vocabs,
            num_cities=10,
            num_regions=5,
            num_industries=5,
            num_candidate_features=43,
            num_customer_features=11,
            num_pairwise_bias_features=43,
            pure_v_query=True,
            option_a_unseen_head=True,
            unseen_dropout_cold_prob=0.0,
            aux_60d_enabled=False,
            num_item_future_horizons=4,
            esmm_order_gate=True,
            span_replenishment_enabled=True,
            memory_layers=2,
            **kw,
        )
        reloaded.load_state_dict(model.state_dict(), strict=True)
        reloaded.eval()
        if kw.get("self_attn_hist_bias"):
            assert reloaded._pmi_edge_mat is not None
        if kw.get("prm_decoupled") and not kw.get("prm_tower_grad"):
            assert reloaded._prm_clone_edge_table is not None
            assert reloaded._prm_cop_edge_table is not None
        if kw.get("prm_tower_grad"):
            assert reloaded._prm_clone_edge_table is None
            assert reloaded._prm_cop_edge_table is not None

        val_store = GPUResidentValSplit(
            dev=dev,
            split_meta=meta,
            cand38_mm=c38,
            extra5_mm=e5,
            item_timing2_mm=it2,
            cust_timing4=None,
            item_last10_mm=None,
            cust_extra3=None,
            include_due_delta_features=True,
            use_replenishment_timing_43=True,
            use_repeat_rich_44=False,
            product_prior_median_gap_days=None,
            product_prior_std_gap_days=None,
            fallback_cust_median_gap_days=30.0,
            fallback_cust_std_gap_days=15.0,
            split_span=span,
            chunk_rows=5,
        )
        esmm_ref: dict = {}
        m_ref, u_ref, v_ref, dd_ref = _score_split_with_due_delta(
            reloaded,
            split_meta=meta,
            cand38_mm=c38,
            extra5_mm=e5,
            prod_inputs_dev=prod_inputs,
            dev=dev,
            batch_size=4,
            eval_batch_size=4,
            item_timing2_mm=it2,
            split_span=span,
            esmm_out=esmm_ref,
        )
        esmm_gpu: dict = {}
        m_gpu, u_gpu, v_gpu, dd_gpu = _score_split_with_due_delta(
            reloaded,
            split_meta=meta,
            cand38_mm=c38,
            extra5_mm=e5,
            prod_inputs_dev=prod_inputs,
            dev=dev,
            batch_size=4,
            eval_batch_size=4,
            item_timing2_mm=it2,
            split_span=span,
            esmm_out=esmm_gpu,
            gpu_val_split=val_store,
        )
        assert torch.allclose(m_gpu, m_ref, atol=1e-5, rtol=1e-5)
        assert u_gpu is not None and u_ref is not None
        assert torch.allclose(u_gpu, u_ref, atol=1e-5, rtol=1e-5)
        assert torch.allclose(v_gpu, v_ref, atol=1e-5, rtol=1e-5)
        assert np.array_equal(dd_gpu, dd_ref)
        for k in ("esmm_order_logits_1d", "esmm_any_unseen_logits_1d", "esmm_cond_main_logits", "esmm_cond_unseen_logits"):
            assert torch.allclose(esmm_gpu[k], esmm_ref[k], atol=1e-5, rtol=1e-5)


def test_padded_memory_encoder_sdpa_matches_standard_transformer():
    torch.manual_seed(123)
    b_size, seq_len, d_model, n_heads = 4, 32, 128, 8
    m_len = 1 + seq_len  # 33 (not a multiple of 8 -> pads to 40 on CUDA)
    enc_layer = torch.nn.TransformerEncoderLayer(
        d_model=d_model, nhead=n_heads, dim_feedforward=384, dropout=0.0, activation="gelu", batch_first=True
    )
    # Use train() with dropout=0.0 for the PyTorch reference because PyTorch's eval+no_grad C++ fast path
    # returns NaNs on 3D float additive masks containing `-inf`.
    enc = torch.nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False).train()
    m_raw = torch.randn(b_size, m_len, d_model)
    k_mask = torch.zeros(b_size, m_len, dtype=torch.bool)
    k_mask[:, -5:] = True
    bias_full = torch.randn(b_size, n_heads, m_len, m_len) * 0.2
    bias_full = bias_full.masked_fill(k_mask[:, None, None, :], -torch.inf)

    with torch.no_grad():
        ref = enc(m_raw, mask=bias_full.reshape(b_size * n_heads, m_len, m_len))
        assert torch.isfinite(ref).all()

        # Exact padded-to-8 SDPA formula used in `_run_memory_encoder_with_bias` on CUDA
        pad_m = 8 - (m_len % 8)
        d_h = d_model // n_heads
        x = m_raw
        sdpa_bias = F.pad(bias_full, (0, pad_m), value=-torch.inf)
        for layer in enc.layers:
            mha = layer.self_attn
            qkv = F.linear(x, mha.in_proj_weight, mha.in_proj_bias).view(b_size, m_len, 3, n_heads, d_h)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            k = F.pad(k, (0, 0, 0, pad_m))
            v = F.pad(v, (0, 0, 0, pad_m))
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_bias, dropout_p=0.0)
            sa_out = mha.out_proj(attn_out.transpose(1, 2).reshape(b_size, m_len, d_model))
            x = layer.norm1(x + sa_out)
            x = layer.norm2(x + layer.linear2(layer.activation(layer.linear1(x))))
        assert torch.allclose(x, ref, atol=1e-5, rtol=1e-5)

    # Also verify Wave2BE2ERanker(self_attn_hist_bias=True).eval() under inference_mode produces non-zero finite memory.
    attr_vocabs = {"category": 6, "subcategory": 8, "business_line": 4, "tier": 4, "unit": 4, "country_of_origin": 4}
    m = Wave2BE2ERanker(
        product_attr_vocab_sizes=attr_vocabs, num_cities=10, num_regions=5, num_industries=5,
        num_candidate_features=43, num_customer_features=11, num_pairwise_bias_features=43,
        pure_v_query=True, option_a_unseen_head=True, unseen_dropout_cold_prob=0.0,
        aux_60d_enabled=False, num_item_future_horizons=4, esmm_order_gate=True,
        span_replenishment_enabled=True, memory_layers=2, self_attn_hist_bias=True,
    ).eval()
    with torch.inference_mode():
        mem_eval = m._run_memory_encoder_with_bias(m_raw, bias_full)
        assert torch.isfinite(mem_eval).all()
        assert float(mem_eval.abs().max().item()) > 0.1


def test_pinned_cand_ring_buffer_acquire_release_reuse():
    ring = PinnedCandRingBuffer(3, (4, 16, 43), use_pin_memory=False)
    seen_slots = []
    for _ in range(7):
        slot, buf = ring.acquire()
        assert buf.shape == (4, 16, 43) and buf.dtype == torch.float16
        seen_slots.append(slot)
        ring.release(slot, event=None)
    assert seen_slots == [0, 1, 2, 0, 1, 2, 0]


def test_tier2b_models_compile_zero_graph_breaks():
    dev = torch.device("cpu")
    _get_span_device_consts(dev)
    b_size, c, seq_len = 4, 32, 16
    attr_vocabs = {"category": 6, "subcategory": 8, "business_line": 4, "tier": 4, "unit": 4, "country_of_origin": 4}
    prod_inputs = {
        "text_embedding": torch.randn(c, 1024),
        "demand_features": torch.rand(c, 65),
        "attr_ids": {k: torch.randint(1, v, (c,)) for k, v in attr_vocabs.items()},
    }
    edges = build_product_pairwise_edges(prod_inputs, (torch.rand(40, c) < 0.05).float())
    inp = {
        "company_text_embedding": torch.randn(b_size, 1024),
        "city_id": torch.randint(0, 10, (b_size,)),
        "region_id": torch.randint(0, 5, (b_size,)),
        "industry_id": torch.randint(0, 5, (b_size,)),
        "customer_features": torch.rand(b_size, 11),
        "sequence": torch.rand(b_size, seq_len, 9),
        "attention_mask": torch.ones(b_size, seq_len, dtype=torch.long),
        "seq_product_ids": torch.randint(1, c + 1, (b_size, seq_len)),
        "seq_purchase_dates": torch.rand(b_size, seq_len) * 3.0,
        "prediction_day": torch.full((b_size,), 1200.0),
        "candidate_features": torch.rand(b_size, c, 43),
        "candidate_mask": torch.ones(b_size, c, dtype=torch.bool),
        "cust_span_feats": torch.rand(b_size, 5, 4),
        "item_repl_params": torch.rand(b_size, c, 4) * 10.0,
    }
    for kw in (
        dict(self_attn_hist_bias=True),
        dict(top32_prm_reranker=True, prm_decoupled=True),
        dict(top32_prm_reranker=True, prm_decoupled=True, prm_tower_grad=True),
    ):
        m = Wave2BE2ERanker(
            product_attr_vocab_sizes=attr_vocabs,
            num_cities=10,
            num_regions=5,
            num_industries=5,
            num_candidate_features=43,
            num_customer_features=11,
            num_pairwise_bias_features=43,
            pure_v_query=True,
            option_a_unseen_head=True,
            unseen_dropout_cold_prob=0.0,
            aux_60d_enabled=False,
            num_item_future_horizons=4,
            esmm_order_gate=True,
            span_replenishment_enabled=True,
            memory_layers=2,
            product_pairwise_edges=edges,
            **kw,
        ).train()
        exp = dynamo.explain(m)(**inp, prod_inputs=prod_inputs, train_bn_limit=c, return_aux=True)
        assert exp.graph_break_count == 0, f"Unexpected graph breaks for {kw}: {exp.break_reasons}"
