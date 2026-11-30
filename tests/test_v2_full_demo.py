"""Tests for v2_full Live Inference & Enterprise Demo UI (demo_engine, live_demo_server, demo_dashboard)."""

from __future__ import annotations

import gzip
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
import torch

from recommender.experiments.roadmap_v2.demo_dashboard import HTML_PAGE, create_server
from recommender.experiments.v2_full.demo_engine import (
    _cumulative_from_disjoint as engine_cumulative,
    _noisy_or_any_buy as engine_noisy_or,
    _wait_indicator as engine_wait_indicator,
)
from recommender.experiments.v2_full.live_demo_server import (
    CUST_11_REPLENISHMENT_MLP_INDICES,
    LIVE_HTML_PAGE,
    LiveTestInferenceEngine,
    StandaloneWave2BE2ERanker,
    _cumulative_from_disjoint,
    _infer_standalone_arch,
    _noisy_or_any_buy,
    _strip_training_aux,
    _wait_indicator_uk,
    create_live_server,
)
from recommender.experiments.v2_full.wave2b_models import Wave2BE2ERanker


def _pack_bool(arr: np.ndarray) -> np.ndarray:
    return np.packbits(arr.astype(np.uint8))


def _build_synthetic_bundle_and_ckpt(
    tmp_path: Path,
    *,
    num_candidate_features: int = 43,
    num_customer_features: int = 11,
    cust_mlp_feature_indices: tuple[int, ...] = CUST_11_REPLENISHMENT_MLP_INDICES,
    num_item_future_horizons: int = 4,
) -> tuple[Path, Path]:
    """Create a real Wave2BE2ERanker checkpoint + synthetic portable bundle (zero real data access)."""
    n_bn = 12
    n_skus = 16
    n_cases = 6
    seq_len = 8
    attr_vocabs = {"category": 5, "subcategory": 5, "business_line": 4, "tier": 4, "unit": 4, "country": 4}

    real_model = Wave2BE2ERanker(
        product_attr_vocab_sizes=attr_vocabs,
        num_cities=6,
        num_regions=5,
        num_industries=5,
        num_demand_features=65,
        num_candidate_features=num_candidate_features,
        num_customer_features=num_customer_features,
        num_pairwise_bias_features=num_candidate_features,
        pure_v_query=True,
        option_a_unseen_head=True,
        d_model=32,
        num_heads=4,
        memory_ffn_dim=64,
        memory_layers=2,
        max_seq_len=seq_len,
        mlp_widths=(48, 24),
        aux_60d_enabled=(num_item_future_horizons == 0),
        num_item_future_horizons=num_item_future_horizons,
        num_cust_cycle_horizons=0,
        cust_mlp_feature_indices=cust_mlp_feature_indices,
        seed=42,
    )
    real_model.eval()
    ckpt_path = tmp_path / f"ckpt_{num_candidate_features}_{num_item_future_horizons}.pt"
    torch.save({"model_state_dict": real_model.state_dict(), "epoch": 5}, ckpt_path)

    rng = np.random.default_rng(123)
    prod_inputs = {
        "text_embedding": torch.from_numpy(rng.standard_normal((n_bn, 1024)).astype(np.float32)),
        "demand_features": torch.from_numpy(rng.uniform(0.0, 1.0, size=(n_bn, 65)).astype(np.float32)),
        "attr_ids": {k: torch.randint(0, v, (n_bn,), dtype=torch.long) for k, v in attr_vocabs.items()},
    }

    cids = ["C001", "C001", "C002", "C002", "C003", "C001"]
    pred_days = np.array([2200, 2225, 2210, 2240, 2230, 2255], dtype=np.int64)
    dates_str = [
        (pd.Timestamp("2020-01-01") + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in pred_days
    ]

    allowed_bn = np.ones((n_cases, n_bn), dtype=bool)
    unseen_bn = np.ones((n_cases, n_bn), dtype=bool)
    unseen_bn[0, :3] = False
    unseen_bn[1, :4] = False
    unseen_bn[5, :4] = False
    sku_allowed = np.ones((n_cases, n_skus), dtype=bool)

    cust_bn_hist = {
        "C001": (
            np.array([2140, 2170, 2200, 2225], dtype=np.int64),
            np.array([0, 1, 0, 2], dtype=np.int64),
            np.array([10.0, 20.0, 12.0, 15.0], dtype=np.float32),
        ),
        "C002": (
            np.array([2180, 2210], dtype=np.int64),
            np.array([3, 4], dtype=np.int64),
            np.array([5.0, 8.0], dtype=np.float32),
        ),
    }
    cust_sku_hist = {
        "C001": (np.array([2140, 2170, 2200], dtype=np.int64), np.array([0, 1, 0], dtype=np.int64)),
        "C002": (np.array([2180], dtype=np.int64), np.array([3], dtype=np.int64)),
    }
    bn_to_sku_idxs = [[i] for i in range(n_bn)]
    bn_to_sku_idxs[0] = [0, 12]

    payload: Dict[str, Any] = {
        "meta": {
            "reference_id": "test-synthetic-v2",
            "arm": "w2_2mem_neg50_mh_rcr_adamw",
            "epoch": 5,
            "num_cases": n_cases,
            "num_formulations": n_bn,
            "num_skus": n_skus,
            "date_range": [dates_str[0], dates_str[-1]],
            "calibration": {"a": 1.0, "b": 0.0},
        },
        "arch": {
            "d_model": 32,
            "num_heads": 4,
            "memory_layers": 2,
            "memory_ffn_dim": 64,
            "max_seq_len": seq_len,
            "num_candidate_features": 42,
            "num_customer_features": 7,
            "num_pairwise_bias_features": 42,
            "active_seq_stat_indices": (0, 1, 5, 6, 8),
            "pure_v_query": True,
            "mlp_widths": (48, 24),
            "product_attr_vocab_sizes": attr_vocabs,
            "num_cities": 6,
            "num_regions": 5,
            "num_industries": 5,
            "num_demand_features": 65,
        },
        "prod_inputs": prod_inputs,
        "cand_42_embedded": torch.from_numpy(rng.uniform(0.0, 0.5, size=(n_cases, n_bn, 42)).astype(np.float32)),
        "allowed_bn_packed": np.stack([_pack_bool(r) for r in allowed_bn]),
        "unseen_bn_packed": np.stack([_pack_bool(r) for r in unseen_bn]),
        "sku_allowed_packed": np.stack([_pack_bool(r) for r in sku_allowed]),
        "cust_text_table": torch.from_numpy(rng.standard_normal((3, 1024)).astype(np.float32)),
        "cust_text_idx": torch.tensor([0, 0, 1, 1, 2, 0], dtype=torch.long),
        "city_id": torch.tensor([1, 1, 2, 2, 3, 1], dtype=torch.long),
        "region_id": torch.tensor([1, 1, 2, 2, 3, 1], dtype=torch.long),
        "industry_id": torch.tensor([1, 1, 2, 2, 3, 1], dtype=torch.long),
        "cust_7": torch.from_numpy(rng.uniform(0.0, 1.0, size=(n_cases, 7)).astype(np.float32)),
        "cust_fin": torch.tensor([[80, 15, 2]] * n_cases, dtype=torch.long),
        "sequence": torch.zeros((n_cases, seq_len, 9), dtype=torch.float32),
        "attention_mask": torch.ones((n_cases, seq_len), dtype=torch.long),
        "seq_product_ids": torch.ones((n_cases, seq_len), dtype=torch.long),
        "seq_purchase_dates": torch.full((n_cases, seq_len), 5.8, dtype=torch.float32),
        "prediction_days": torch.from_numpy(pred_days),
        "customer_ids": cids,
        "dates_str": dates_str,
        "target_bn_lists": [[0, 5], [1, 6], [3], [4, 7], [2], [0, 8]],
        "new_target_bn_lists": [[5], [6], [], [7], [2], [8]],
        "sku_target_lists": [[0], [1], [3], [4], [2], [0]],
        "unmodeled_targets": [[] for _ in range(n_cases)],
        "bn_meta": [{"nm": f"Product {i}", "br": "BrandX", "cat": "Lubricants"} for i in range(n_bn)],
        "sku_labels": [f"SKU-{i:03d} (20L)" for i in range(n_skus)],
        "sku_cont": ["20L"] * n_skus,
        "bn_to_sku_idxs": bn_to_sku_idxs,
        "sku_sale_days": {i: np.array([2100, 2150], dtype=np.int64) for i in range(n_skus)},
        "cust_bn_hist": cust_bn_hist,
        "cust_sku_hist": cust_sku_hist,
        "companies": {
            "C001": {"nm": "Alpha Agro LLC", "ct": "Kyiv", "rg": "UA-30", "ind": "Agriculture", "desc": "Tractors and combines"},
            "C002": {"nm": "Beta Logistics", "ct": "Lviv", "rg": "UA-46", "ind": "Transport", "desc": "Heavy fleet"},
            "C003": {"nm": "Gamma ColdStart", "ct": "Odesa", "rg": "UA-51", "ind": "Marine", "desc": "New client"},
        },
        "flags": {
            "trained_c": np.array([1, 1, 1, 1, 0, 1], dtype=np.int8),
            "trained_p": np.array([1, 1, 1, 1, 1, 1], dtype=np.int8),
            "trained_cp": np.array([1, 1, 1, 1, 0, 1], dtype=np.int8),
            "first_observed": np.array([0, 0, 0, 0, 1, 0], dtype=np.int8),
            "has_new_ret": np.array([1, 1, 0, 1, 0, 1], dtype=np.int8),
        },
    }
    bundle_path = tmp_path / f"bundle_{num_candidate_features}_{num_item_future_horizons}.pt.gz"
    with gzip.open(bundle_path, "wb") as gz:
        torch.save(payload, gz)
    return ckpt_path, bundle_path


@pytest.mark.parametrize(
    "cand_d,cust_d,mlp_idx,n_mh",
    [
        (42, 7, (), 0),
        (43, 11, CUST_11_REPLENISHMENT_MLP_INDICES, 0),
        (43, 11, CUST_11_REPLENISHMENT_MLP_INDICES, 4),
    ],
)
def test_standalone_strict_load_and_parity(
    tmp_path: Path, cand_d: int, cust_d: int, mlp_idx: tuple[int, ...], n_mh: int
) -> None:
    ckpt_path, bundle_path = _build_synthetic_bundle_and_ckpt(
        tmp_path,
        num_candidate_features=cand_d,
        num_customer_features=cust_d,
        cust_mlp_feature_indices=mlp_idx,
        num_item_future_horizons=n_mh,
    )
    engine = LiveTestInferenceEngine(checkpoint_path=ckpt_path, bundle_path=bundle_path)
    assert engine.num_candidate_features == cand_d
    assert engine.num_customer_features == cust_d
    assert engine.has_multi_horizon == (n_mh == 4)
    assert engine.num_cust_mlp_features == len(mlp_idx)

    # Company search
    found = engine.search_companies("alpha")
    assert found["total"] == 1
    assert found["companies"][0]["customer_id"] == "C001"

    # Live inference on returning customer + cold-start customer
    res = engine.live_infer("C001", as_of_date="2026-03-10", mode="blended", sort_by="1_7d" if n_mh == 4 else "1d", top_k=8)
    assert res["customer_id"] == "C001"
    assert res["has_multi_horizon"] == (n_mh == 4)
    assert len(res["preds"]) == 8
    assert res["customer_readiness"]["smooth_no_weekday_cliffs"] is True
    assert res["customer_readiness"]["wait"]["expected_cycle_days"] is not None

    first_pred = res["preds"][0]
    assert 0.0 <= first_pred["probs_disjoint"]["1d"] <= 1.0
    if n_mh == 4:
        for h in ("1_7d", "8_16d", "17_30d", "31_60d"):
            assert 0.0 <= first_pred["probs_disjoint"][h] <= 1.0
        # Cumulative must be monotonically non-decreasing
        cum = first_pred["probs_cumulative"]
        assert cum["1d"] <= cum["7d"] + 1e-6 <= cum["16d"] + 1e-6 <= cum["30d"] + 1e-6 <= cum["60d"] + 1e-6
    else:
        for h in ("1_7d", "8_16d", "17_30d", "31_60d"):
            assert first_pred["probs_disjoint"][h] is None
        assert first_pred["probs_cumulative"]["7d"] is None

    # Cold-start company
    cold_res = engine.live_infer("C003", as_of_date="2026-03-10", mode="pure_unseen", top_k=6)
    assert cold_res["customer"]["ord"] == 0
    assert cold_res["customer_readiness"]["wait"]["status"] == "new"

    # Historical evaluation
    case_res = engine.evaluate_case(0, mode="blended")
    assert case_res["id"] == 0
    assert len(case_res["preds"]) == 10
    assert "wait" in case_res["preds"][0]
    assert "customer_readiness" in case_res


def test_wait_indicators_and_survival_math() -> None:
    # Standalone Ukrainian wait indicator
    w_due = _wait_indicator_uk(query_day=130, last_day=100, expected_cycle_days=30.0)
    assert w_due["status"] == "due"
    assert w_due["days_until_due"] == 0

    w_ovd = _wait_indicator_uk(query_day=145, last_day=100, expected_cycle_days=30.0)
    assert w_ovd["status"] == "overdue"
    assert w_ovd["days_until_due"] == -15

    w_new = _wait_indicator_uk(query_day=145, last_day=None, expected_cycle_days=None, is_new_entity=True)
    assert w_new["status"] == "new"

    # Demo engine English wait indicator
    ew_due = engine_wait_indicator(
        as_of_date=pd.Timestamp("2026-03-15"),
        last_date=pd.Timestamp("2026-02-13"),
        expected_cycle_days=30.0,
    )
    assert ew_due["status"] == "due"
    assert ew_due["label"] == "Due today"

    ew_ovd = engine_wait_indicator(
        as_of_date=pd.Timestamp("2026-03-25"),
        last_date=pd.Timestamp("2026-02-13"),
        expected_cycle_days=30.0,
    )
    assert ew_ovd["status"] == "overdue"
    assert "Overdue" in ew_ovd["label"]

    # Survival cumulative calculation
    disj = {"1d": 0.1, "1_7d": 0.2, "8_16d": 0.25, "17_30d": 0.3, "31_60d": 0.4}
    c1 = _cumulative_from_disjoint(disj)
    c2 = engine_cumulative(disj)
    assert c1 == c2
    assert c1["1d"] == pytest.approx(0.1)
    assert c1["7d"] == pytest.approx(1.0 - 0.9 * 0.8, abs=1e-4)
    assert c1["60d"] > c1["30d"] > c1["16d"] > c1["7d"] > c1["1d"]

    # Noisy-OR probability
    probs = np.array([0.2, 0.5, 0.9], dtype=np.float32)
    mask = np.array([True, True, False])
    expected_or = 1.0 - (1.0 - 0.2) * (1.0 - 0.5)
    assert _noisy_or_any_buy(probs, mask) == pytest.approx(expected_or, abs=1e-6)
    assert engine_noisy_or(probs, mask) == pytest.approx(expected_or, abs=1e-6)


def test_http_endpoints_for_both_servers(tmp_path: Path) -> None:
    ckpt_path, bundle_path = _build_synthetic_bundle_and_ckpt(tmp_path, num_item_future_horizons=4)
    engine = LiveTestInferenceEngine(checkpoint_path=ckpt_path, bundle_path=bundle_path)

    # 1. Test standalone live_demo_server HTTP routes
    srv_live = create_live_server(engine, docs_dir=tmp_path, host="127.0.0.1", port=0)
    port_live = srv_live.server_address[1]
    t_live = threading.Thread(target=srv_live.serve_forever, daemon=True)
    t_live.start()
    try:
        html = urllib.request.urlopen(f"http://127.0.0.1:{port_live}/").read().decode("utf-8")
        assert "Живий прогноз" in html
        meta = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port_live}/api/meta").read().decode("utf-8"))
        assert meta["supports_live_inference"] is True
        assert meta["has_multi_horizon"] is True

        comps = json.loads(
            urllib.request.urlopen(f"http://127.0.0.1:{port_live}/api/companies?q=beta").read().decode("utf-8")
        )
        assert comps["total"] == 1
        assert comps["companies"][0]["customer_id"] == "C002"

        live_r = json.loads(
            urllib.request.urlopen(
                f"http://127.0.0.1:{port_live}/api/live_infer?customer_id=C001&as_of=2026-03-10&sort_by=1_7d"
            )
            .read()
            .decode("utf-8")
        )
        assert live_r["customer_id"] == "C001"
        assert live_r["sort_by"] == "1_7d"
        assert len(live_r["preds"]) > 0

        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"http://127.0.0.1:{port_live}/api/live_infer")
        assert exc.value.code == 400
    finally:
        srv_live.shutdown()
        srv_live.server_close()

    # 2. Test roadmap_v2 demo_dashboard HTTP routes via lightweight mock engine
    class _MockRepoEngine:
        n_cases = 2
        filter_indices = {"any": [0, 1]}

        def metadata_payload(self) -> Dict[str, Any]:
            return {"supports_live_inference": True, "has_multi_horizon": True}

        def search_companies(self, query: str = "", limit: int = 30) -> Dict[str, Any]:
            return {"total": 1, "companies": [{"customer_id": "C001", "company_name": "Alpha"}]}

        def live_infer(self, cid: str, **kwargs: Any) -> Dict[str, Any]:
            return {"customer_id": cid, "as_of_date": kwargs.get("as_of_date"), "predictions": []}

        def evaluate_case(self, idx: int, *, mode: str = "blended") -> Dict[str, Any]:
            return {"case_idx": idx, "ranking_mode": mode}

    srv_repo = create_server(_MockRepoEngine(), host="127.0.0.1", port=0)
    port_repo = srv_repo.server_address[1]
    t_repo = threading.Thread(target=srv_repo.serve_forever, daemon=True)
    t_repo.start()
    try:
        html_en = urllib.request.urlopen(f"http://127.0.0.1:{port_repo}/").read().decode("utf-8")
        assert "Live Inference" in html_en
        c_en = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port_repo}/api/companies?q=a").read().decode("utf-8"))
        assert c_en["total"] == 1
        li_en = json.loads(
            urllib.request.urlopen(f"http://127.0.0.1:{port_repo}/api/live_infer?customer_id=C001&as_of=2026-03-10")
            .read()
            .decode("utf-8")
        )
        assert li_en["customer_id"] == "C001"
        assert li_en["as_of_date"] == "2026-03-10"
    finally:
        srv_repo.shutdown()
        srv_repo.server_close()


def test_enterprise_ui_has_zero_kiddy_emojis_or_candy_pills() -> None:
    banned_chars = ("⚡", "🎲", "★", "⚠️", "⏳", "🚀", "🔥", "🎉")
    for page_name, html in (("LIVE_HTML_PAGE", LIVE_HTML_PAGE), ("HTML_PAGE", HTML_PAGE)):
        for ch in banned_chars:
            assert ch not in html, f"Found banned emoji {ch!r} in {page_name}"
        assert "border-radius: 999px" not in html, f"Found candy 999px pill radius in {page_name}"
        assert "live_infer" in html and "companies" in html


def test_strip_training_aux_and_infer_arch_helpers() -> None:
    fake_state = {
        "statistics_attention_weights": torch.zeros(8, 44, 16),
        "type_embedding.weight": torch.zeros(2, 128),
        "pos_embedding": torch.zeros(1, 32, 128),
        "mlp_blocks.0.0.weight": torch.zeros(384, 3 * 128 + 43 + 7),
        "item_horizon_head.weight": torch.zeros(4, 96),
        "aux_60d_head.weight": torch.zeros(1, 96),
        "customer_cycle_head.0.weight": torch.zeros(64, 128),
        "option_a_head.aux_60d_head.weight": torch.zeros(1, 96),
    }
    cleaned = _strip_training_aux(fake_state)
    assert "aux_60d_head.weight" not in cleaned
    assert "customer_cycle_head.0.weight" not in cleaned
    assert "option_a_head.aux_60d_head.weight" not in cleaned
    assert "item_horizon_head.weight" in cleaned

    arch = _infer_standalone_arch(cleaned, {"active_seq_stat_indices": (0, 1, 5, 6, 8)})
    assert arch["num_candidate_features"] == 43
    assert arch["num_customer_features"] == 11
    assert arch["num_item_future_horizons"] == 4
    assert arch["cust_mlp_feature_indices"] == CUST_11_REPLENISHMENT_MLP_INDICES
    assert isinstance(StandaloneWave2BE2ERanker, type)


def test_standalone_live_demo_auto_detects_44d_14d_10mlp():
    """Verify standalone live_demo_server auto-detects 44D/14D + 10 cust MLP features + 4 horizons strictly."""
    from recommender.experiments.v2_full.live_demo_server import (
        CUST_14_REPLENISHMENT_MLP_INDICES,
        StandaloneWave2BE2ERanker,
        _infer_standalone_arch,
    )

    state = {
        "statistics_attention_weights": torch.zeros((4, 45, 5 + 14)),
        "type_embedding.weight": torch.zeros((2, 32)),
        "pos_embedding": torch.zeros((1, 8, 32)),
        "memory_encoder.layers.0.linear1.weight": torch.zeros((64, 32)),
        "mlp_blocks.0.0.weight": torch.zeros((64, 3 * 32 + 44 + 10)),
        "mlp_blocks.1.0.weight": torch.zeros((32, 64)),
        "item_horizon_head.weight": torch.zeros((4, 32)),
    }
    base = {
        "product_attr_vocab_sizes": {"category": 2, "subcategory": 2, "business_line": 2, "tier": 2, "unit": 2, "country_of_origin": 2},
        "num_cities": 4,
        "num_regions": 4,
        "num_industries": 4,
        "num_demand_features": 12,
        "d_model": 128,
        "num_heads": 8,
        "active_seq_stat_indices": (0, 1, 5, 6, 8),
    }
    eff = _infer_standalone_arch(state, base)
    assert eff["num_candidate_features"] == 44
    assert eff["num_customer_features"] == 14
    assert eff["num_item_future_horizons"] == 4
    assert eff["cust_mlp_feature_indices"] == CUST_14_REPLENISHMENT_MLP_INDICES
    mdl = StandaloneWave2BE2ERanker(eff)
    assert mdl.num_candidate_features == 44
    assert mdl.num_customer_features == 14
    assert mdl.num_cust_mlp_features == 10
    assert mdl.option_a_head.num_cust_mlp_features == 10
    assert len(mdl.option_a_head.non_repeat_indices) == 37  # col 43 strictly excluded from Option A!


def test_standalone_live_demo_causal_priors_and_43d8d_warmup(tmp_path: Path):
    """Regression test for P1 future-purchase prior leakage and 43D/8D standalone warmup compatibility."""
    import gzip

    from recommender.experiments.v2_full.live_demo_server import (
        CUST_14_REPLENISHMENT_MLP_INDICES,
        LiveTestInferenceEngine,
        StandaloneWave2BE2ERanker,
    )

    n_bn, n_skus, seq_len = 4, 4, 4
    base_arch = {
        "product_attr_vocab_sizes": {
            "category": 2, "subcategory": 2, "business_line": 2, "tier": 2, "unit": 2, "country_of_origin": 2,
        },
        "num_cities": 4,
        "num_regions": 4,
        "num_industries": 4,
        "num_demand_features": 8,
        "d_model": 16,
        "num_heads": 2,
        "memory_layers": 1,
        "memory_ffn_dim": 32,
        "max_seq_len": seq_len,
        "mlp_widths": (32, 16),
        "active_seq_stat_indices": (0, 1, 5, 6, 8),
        "pure_v_query": True,
    }

    def _make_bundle(path: Path, extra_future_other_cust: bool) -> None:
        h_hist = {
            # C1 has 1 prior order at day 100 -> relies directly on customer gap prior!
            "C1": (np.array([100], dtype=np.int64), np.array([0], dtype=np.int64), np.array([1.0], dtype=np.float32)),
            # C2 has pre-query orders at days 10, 40, 70 (30d gap); optionally add huge future orders at days 500..510
            "C2": (
                np.array([10, 40, 70, 500, 502, 504, 506, 508, 510] if extra_future_other_cust else [10, 40, 70], dtype=np.int64),
                np.array([0, 0, 0, 0, 0, 0, 0, 0, 0] if extra_future_other_cust else [0, 0, 0], dtype=np.int64),
                np.ones(9 if extra_future_other_cust else 3, dtype=np.float32),
            ),
        }
        packed_bn = np.packbits(np.ones((1, n_bn), dtype=np.uint8), axis=1)
        packed_un = np.packbits(np.array([[0, 1, 1, 1]], dtype=np.uint8), axis=1)
        packed_sku = np.packbits(np.ones((1, n_skus), dtype=np.uint8), axis=1)
        payload = {
            "meta": {
                "num_cases": 1,
                "num_formulations": n_bn,
                "num_skus": n_skus,
                "calibration": {"a": 1.0, "b": 0.0},
            },
            "arch": base_arch,
            "prod_inputs": {
                "text_embedding": torch.zeros((n_bn, 1024), dtype=torch.float32),
                "demand_features": torch.zeros((n_bn, 8), dtype=torch.float32),
                "attr_ids": {k: torch.zeros((n_bn,), dtype=torch.long) for k in base_arch["product_attr_vocab_sizes"]},
            },
            "flags": {
                "trained_c": np.array([True]),
                "trained_p": np.array([True]),
                "trained_cp": np.array([True]),
                "first_observed": np.array([False]),
                "has_new_ret": np.array([False]),
            },
            "bn_meta": [{"nm": f"bn{i}", "br": "B", "cat": "C"} for i in range(n_bn)],
            "sku_labels": [f"SKU{i}" for i in range(n_skus)],
            "sku_cont": ["20L"] * n_skus,
            "bn_to_sku_idxs": [[i] for i in range(n_bn)],
            "sku_sale_days": {i: np.array([10], dtype=np.int64) for i in range(n_skus)},
            "companies": {
                "C1": {"nm": "Comp 1", "ct": "Kyiv", "rg": "UA", "ind": "Auto", "desc": ""},
                "C2": {"nm": "Comp 2", "ct": "Kyiv", "rg": "UA", "ind": "Auto", "desc": ""},
            },
            "customer_ids": ["C1"],
            "dates_str": ["2020-05-10"],
            "prediction_days": torch.tensor([130], dtype=torch.float32),
            "target_bn_lists": [[0]],
            "new_target_bn_lists": [[]],
            "sku_target_lists": [[0]],
            "unmodeled_targets": [[]],
            "allowed_bn_packed": packed_bn,
            "unseen_bn_packed": packed_un,
            "sku_allowed_packed": packed_sku,
            "cust_text_idx": torch.tensor([0], dtype=torch.long),
            "cust_text_table": torch.zeros((1, 1024), dtype=torch.float32),
            "city_id": torch.tensor([1], dtype=torch.long),
            "region_id": torch.tensor([1], dtype=torch.long),
            "industry_id": torch.tensor([1], dtype=torch.long),
            "cust_7": torch.zeros((1, 7), dtype=torch.float32),
            "sequence": torch.zeros((1, seq_len, 9), dtype=torch.float32),
            "attention_mask": torch.tensor([[1, 0, 0, 0]], dtype=torch.long),
            "seq_product_ids": torch.tensor([[1, 0, 0, 0]], dtype=torch.long),
            "seq_purchase_dates": torch.tensor([[100.0 / 365.25, 0.0, 0.0, 0.0]], dtype=torch.float32),
            "cand_42_embedded": torch.zeros((1, n_bn, 42), dtype=torch.float16),
            "cust_bn_hist": h_hist,
            "cust_sku_hist": {"C1": (np.array([100], dtype=np.int64), np.array([0], dtype=np.int64))},
            "cust_fin": torch.zeros((1, 3), dtype=torch.int32),
            "cust_stats": torch.zeros((1, 4), dtype=torch.int32),
        }
        with gzip.open(path, "wb") as gz:
            torch.save(payload, gz)

    # 1. P1 causality: future purchases for C2 after query day 130 MUST NOT change C1's CUST_14 extras!
    b_no_fut = tmp_path / "b_no_fut.pt.gz"
    b_with_fut = tmp_path / "b_with_fut.pt.gz"
    _make_bundle(b_no_fut, extra_future_other_cust=False)
    _make_bundle(b_with_fut, extra_future_other_cust=True)

    arch_44 = {
        **base_arch,
        "num_candidate_features": 44,
        "num_customer_features": 14,
        "num_pairwise_bias_features": 44,
        "num_item_future_horizons": 4,
        "cust_mlp_feature_indices": CUST_14_REPLENISHMENT_MLP_INDICES,
    }
    ckpt_44 = tmp_path / "ckpt_44.pt"
    torch.save({"model_state_dict": StandaloneWave2BE2ERanker(arch_44).state_dict()}, ckpt_44)

    eng_a = LiveTestInferenceEngine(checkpoint_path=ckpt_44, bundle_path=b_no_fut)
    eng_b = LiveTestInferenceEngine(checkpoint_path=ckpt_44, bundle_path=b_with_fut)
    _, _, ce3_a, _, _, _, _, _ = eng_a._compute_timing_and_waits("C1", 130, allowed=np.ones(n_bn, dtype=bool))
    _, _, ce3_b, _, _, _, _, _ = eng_b._compute_timing_and_waits("C1", 130, allowed=np.ones(n_bn, dtype=bool))
    assert np.allclose(ce3_a, ce3_b, atol=1e-7)

    # 2. Legacy 43D/8D checkpoint must pass standalone initialization & warmup cleanly!
    arch_43_8 = {
        **base_arch,
        "num_candidate_features": 43,
        "num_customer_features": 8,
        "num_pairwise_bias_features": 43,
        "num_item_future_horizons": 0,
        "cust_mlp_feature_indices": (),
    }
    ckpt_43_8 = tmp_path / "ckpt_43_8.pt"
    torch.save({"model_state_dict": StandaloneWave2BE2ERanker(arch_43_8).state_dict()}, ckpt_43_8)
    eng_43_8 = LiveTestInferenceEngine(checkpoint_path=ckpt_43_8, bundle_path=b_no_fut)
    assert eng_43_8.num_candidate_features == 43 and eng_43_8.num_customer_features == 8


def test_standalone_live_demo_date_matched_and_bundle_sha_guard(tmp_path: Path):
    """Regression test for P1 past-dated live_infer leakage & P2 mismatched bundle checkpoint SHA calibration guard."""
    import gzip

    from recommender.experiments.v2_full.live_demo_server import (
        LiveTestInferenceEngine,
        StandaloneWave2BE2ERanker,
    )

    n_bn, n_skus, seq_len = 4, 4, 4
    arch_42 = {
        "product_attr_vocab_sizes": {
            "category": 2, "subcategory": 2, "business_line": 2, "tier": 2, "unit": 2, "country_of_origin": 2,
        },
        "num_cities": 4,
        "num_regions": 4,
        "num_industries": 4,
        "num_demand_features": 8,
        "d_model": 16,
        "num_heads": 2,
        "memory_layers": 1,
        "memory_ffn_dim": 32,
        "max_seq_len": seq_len,
        "mlp_widths": (32, 16),
        "active_seq_stat_indices": (0, 1, 5, 6, 8),
        "pure_v_query": True,
        "num_candidate_features": 42,
        "num_customer_features": 7,
        "num_pairwise_bias_features": 42,
    }
    ckpt = tmp_path / "ckpt_42.pt"
    torch.save({"model_state_dict": StandaloneWave2BE2ERanker(arch_42).state_dict()}, ckpt)

    # Case 0 at day 130 (2020-05-10): bn 3 is INELIGIBLE (allowed=[1,1,1,0]), fin=[10, 5, 0]
    # Case 1 at day 200 (2020-07-19): bn 3 is ELIGIBLE (allowed=[1,1,1,1]), fin=[90, 45, 50]
    allowed_mat = np.packbits(np.array([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=np.uint8), axis=1)
    unseen_mat = np.packbits(np.array([[0, 1, 1, 1], [0, 1, 1, 1]], dtype=np.uint8), axis=1)
    sku_allowed_mat = np.packbits(np.array([[1, 1, 1, 0], [1, 1, 1, 1]], dtype=np.uint8), axis=1)
    cand42 = np.zeros((2, n_bn, 42), dtype=np.float16)
    cand42[0, :, 8] = 0.2
    cand42[1, :, 8] = 0.9

    payload = {
        "meta": {
            "num_cases": 2,
            "num_formulations": n_bn,
            "num_skus": n_skus,
            "calibration": {"a": 2.5, "b": -1.5},
            "checkpoint_sha256": "0" * 64,  # deliberately mismatched SHA!
        },
        "arch": arch_42,
        "prod_inputs": {
            "text_embedding": torch.zeros((n_bn, 1024), dtype=torch.float32),
            "demand_features": torch.zeros((n_bn, 8), dtype=torch.float32),
            "attr_ids": {k: torch.zeros((n_bn,), dtype=torch.long) for k in arch_42["product_attr_vocab_sizes"]},
        },
        "flags": {
            "trained_c": np.array([True, True]),
            "trained_p": np.array([True, True]),
            "trained_cp": np.array([True, True]),
            "first_observed": np.array([False, False]),
            "has_new_ret": np.array([False, False]),
        },
        "bn_meta": [{"nm": f"bn{i}", "br": "B", "cat": "C"} for i in range(n_bn)],
        "sku_labels": [f"SKU{i}" for i in range(n_skus)],
        "sku_cont": ["20L"] * n_skus,
        "bn_to_sku_idxs": [[i] for i in range(n_bn)],
        "sku_sale_days": {i: np.array([10 if i < 3 else 180], dtype=np.int64) for i in range(n_skus)},
        "companies": {"C1": {"nm": "Comp 1", "ct": "Kyiv", "rg": "UA", "ind": "Auto", "desc": ""}},
        "customer_ids": ["C1", "C1"],
        "dates_str": ["2020-05-10", "2020-07-19"],
        "prediction_days": torch.tensor([130, 200], dtype=torch.float32),
        "target_bn_lists": [[0], [0]],
        "new_target_bn_lists": [[], []],
        "sku_target_lists": [[0], [0]],
        "unmodeled_targets": [[], []],
        "allowed_bn_packed": allowed_mat,
        "unseen_bn_packed": unseen_mat,
        "sku_allowed_packed": sku_allowed_mat,
        "cust_text_idx": torch.tensor([0, 0], dtype=torch.long),
        "cust_text_table": torch.zeros((1, 1024), dtype=torch.float32),
        "city_id": torch.tensor([1, 1], dtype=torch.long),
        "region_id": torch.tensor([1, 1], dtype=torch.long),
        "industry_id": torch.tensor([1, 1], dtype=torch.long),
        "cust_7": torch.tensor([[0, 0, 0, 0.1, 0.05, 0.0, 0], [0, 0, 0, 0.9, 0.45, 0.5, 0]], dtype=torch.float32),
        "sequence": torch.zeros((2, seq_len, 9), dtype=torch.float32),
        "attention_mask": torch.tensor([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=torch.long),
        "seq_product_ids": torch.tensor([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=torch.long),
        "seq_purchase_dates": torch.tensor([[100.0 / 365.25, 0, 0, 0], [100.0 / 365.25, 0, 0, 0]], dtype=torch.float32),
        "cand_42_embedded": torch.from_numpy(cand42),
        "cust_bn_hist": {"C1": (np.array([100], dtype=np.int64), np.array([0], dtype=np.int64), np.array([1.0], dtype=np.float32))},
        "cust_sku_hist": {"C1": (np.array([100], dtype=np.int64), np.array([0], dtype=np.int64))},
        "cust_fin": torch.tensor([[10, 5, 0], [90, 45, 50]], dtype=torch.int32),
        "cust_stats": torch.zeros((2, 4), dtype=torch.int32),
    }
    bundle_p = tmp_path / "bundle_dated.pt.gz"
    with gzip.open(bundle_p, "wb") as gz:
        torch.save(payload, gz)

    eng = LiveTestInferenceEngine(checkpoint_path=ckpt, bundle_path=bundle_p)
    # P2: mismatched SHA disables bundle affine calibration instead of applying another model's (a=2.5, b=-1.5)
    assert eng.bundle_checkpoint_match is False
    assert eng.cal_a == pytest.approx(1.0) and eng.cal_b == pytest.approx(0.0)

    # P1: historical live_infer on day 130 (2020-05-10) must NOT score bn 3 and must NOT use day 200 financial ratios!
    res_early = eng.live_infer("C1", as_of_date="2020-05-10", top_k=10)
    assert res_early["el"] == 3
    assert all(row["bn"] != "bn3" for row in res_early["preds"])
    assert res_early["customer"]["prep"] == 10
    assert res_early["customer_readiness"]["cumulative_method"] == "independent_window_approximation"

    # Pre-case date (2020-04-10, day 100): bn 3 still ineligible via causal sku_sale_days (< 100), fin zeroed
    res_pre = eng.live_infer("C1", as_of_date="2020-04-10", top_k=10)
    assert res_pre["el"] == 3
    assert res_pre["customer"]["prep"] == 0
