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
    # 2025-01-01 origin: day 373 = 2026-01-09 .. day 428 = 2026-03-05
    pred_days = np.array([373, 398, 383, 413, 403, 428], dtype=np.int64)
    dates_str = [
        (pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in pred_days
    ]

    allowed_bn = np.ones((n_cases, n_bn), dtype=bool)
    unseen_bn = np.ones((n_cases, n_bn), dtype=bool)
    unseen_bn[0, :3] = False
    unseen_bn[1, :4] = False
    unseen_bn[5, :4] = False
    sku_allowed = np.ones((n_cases, n_skus), dtype=bool)

    cust_bn_hist = {
        "C001": (
            np.array([313, 343, 373, 398], dtype=np.int64),
            np.array([0, 1, 0, 2], dtype=np.int64),
            np.array([10.0, 20.0, 12.0, 15.0], dtype=np.float32),
        ),
        "C002": (
            np.array([353, 383], dtype=np.int64),
            np.array([3, 4], dtype=np.int64),
            np.array([5.0, 8.0], dtype=np.float32),
        ),
    }
    cust_sku_hist = {
        "C001": (np.array([313, 343, 373], dtype=np.int64), np.array([0, 1, 0], dtype=np.int64)),
        "C002": (np.array([353], dtype=np.int64), np.array([3], dtype=np.int64)),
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
        "seq_purchase_dates": torch.full((n_cases, seq_len), 350.0 / 365.25, dtype=torch.float32),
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
        "sku_sale_days": {i: np.array([273, 323], dtype=np.int64) for i in range(n_skus)},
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
    direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    # 1. Test standalone live_demo_server HTTP routes
    srv_live = create_live_server(engine, docs_dir=tmp_path, host="127.0.0.1", port=0)
    port_live = srv_live.server_address[1]
    t_live = threading.Thread(target=srv_live.serve_forever, daemon=True)
    t_live.start()
    try:
        html = direct_opener.open(f"http://127.0.0.1:{port_live}/").read().decode("utf-8")
        assert "Живий прогноз" in html
        meta = json.loads(direct_opener.open(f"http://127.0.0.1:{port_live}/api/meta").read().decode("utf-8"))
        assert meta["supports_live_inference"] is True
        assert meta["has_multi_horizon"] is True

        comps = json.loads(
            direct_opener.open(f"http://127.0.0.1:{port_live}/api/companies?q=beta").read().decode("utf-8")
        )
        assert comps["total"] == 1
        assert comps["companies"][0]["customer_id"] == "C002"

        live_r = json.loads(
            direct_opener.open(
                f"http://127.0.0.1:{port_live}/api/live_infer?customer_id=C001&as_of=2026-03-10&sort_by=1_7d"
            )
            .read()
            .decode("utf-8")
        )
        assert live_r["customer_id"] == "C001"
        assert live_r["sort_by"] == "1_7d"
        assert len(live_r["preds"]) > 0

        with pytest.raises(urllib.error.HTTPError) as exc:
            direct_opener.open(f"http://127.0.0.1:{port_live}/api/live_infer")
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
        html_en = direct_opener.open(f"http://127.0.0.1:{port_repo}/").read().decode("utf-8")
        assert "Live Inference" in html_en
        c_en = json.loads(direct_opener.open(f"http://127.0.0.1:{port_repo}/api/companies?q=a").read().decode("utf-8"))
        assert c_en["total"] == 1
        li_en = json.loads(
            direct_opener.open(f"http://127.0.0.1:{port_repo}/api/live_infer?customer_id=C001&as_of=2026-03-10")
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
            "dates_str": ["2025-05-11"],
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

    # Case 0 at day 130 (2025-05-11): bn 3 is INELIGIBLE (allowed=[1,1,1,0]), fin=[10, 5, 0]
    # Case 1 at day 200 (2025-07-20): bn 3 is ELIGIBLE (allowed=[1,1,1,1]), fin=[90, 45, 50]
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
        "dates_str": ["2025-05-11", "2025-07-20"],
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

    # P1: historical live_infer on day 130 (2025-05-11) must NOT score bn 3 and must NOT use day 200 financial ratios!
    res_early = eng.live_infer("C1", as_of_date="2025-05-11", top_k=10)
    assert res_early["el"] == 3
    assert all(row["bn"] != "bn3" for row in res_early["preds"])
    assert res_early["customer"]["prep"] == 10
    assert res_early["customer_readiness"]["cumulative_method"] == "independent_window_approximation"

    # Pre-case date (2025-04-11, day 100): bn 3 still ineligible via causal sku_sale_days (< 100), fin zeroed
    res_pre = eng.live_infer("C1", as_of_date="2025-04-11", top_k=10)
    assert res_pre["el"] == 3
    assert res_pre["customer"]["prep"] == 0


def test_standalone_live_demo_origin_causality_and_historical_priors(tmp_path: Path):
    """Regression tests for P1 writer-origin causality (2025-01-01) and P1 historical fallback gap-prior leakage."""
    import gzip

    from recommender.experiments.v2_full.live_demo_server import (
        CUST_14_REPLENISHMENT_MLP_INDICES,
        PURCHASE_ORIGIN,
        LiveTestInferenceEngine,
        StandaloneWave2BE2ERanker,
    )
    from recommender.sequences import PURCHASE_DATE_ORIGIN

    assert PURCHASE_ORIGIN.isoformat() == PURCHASE_DATE_ORIGIN.strftime("%Y-%m-%d") == "2025-01-01"

    n_bn, n_skus, seq_len = 4, 4, 4
    arch_44 = {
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
        "num_candidate_features": 44,
        "num_customer_features": 14,
        "num_pairwise_bias_features": 44,
        "num_item_future_horizons": 4,
        "cust_mlp_feature_indices": CUST_14_REPLENISHMENT_MLP_INDICES,
    }
    ckpt = tmp_path / "ckpt_44_no_priors.pt"
    # Deliberately omit gap_priors so fallback prior computation is exercised
    torch.save({"model_state_dict": StandaloneWave2BE2ERanker(arch_44).state_dict()}, ckpt)

    day_jan06 = int((pd.Timestamp("2025-01-06") - PURCHASE_DATE_ORIGIN).days)  # 5
    day_jan20 = int((pd.Timestamp("2025-01-20") - PURCHASE_DATE_ORIGIN).days)  # 19

    def _write_bundle(path: Path, *, include_c2_days_44_52: bool) -> None:
        h_hist = {
            "C1": (
                np.array([day_jan06, day_jan20], dtype=np.int64),
                np.array([0, 1], dtype=np.int64),
                np.array([10.0, 20.0], dtype=np.float32),
            ),
            "C2": (
                np.array([10, 20] + ([44, 48, 52] if include_c2_days_44_52 else []), dtype=np.int64),
                np.array([0, 0] + ([0, 0, 0] if include_c2_days_44_52 else []), dtype=np.int64),
                np.array([1.0, 1.0] + ([1.0, 1.0, 1.0] if include_c2_days_44_52 else []), dtype=np.float32),
            ),
        }
        payload = {
            "meta": {"num_cases": 1, "num_formulations": n_bn, "num_skus": n_skus, "calibration": {"a": 1.0, "b": 0.0}},
            "arch": arch_44,
            "prod_inputs": {
                "text_embedding": torch.zeros((n_bn, 1024), dtype=torch.float32),
                "demand_features": torch.zeros((n_bn, 8), dtype=torch.float32),
                "attr_ids": {k: torch.zeros((n_bn,), dtype=torch.long) for k in arch_44["product_attr_vocab_sizes"]},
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
            "sku_sale_days": {i: np.array([1], dtype=np.int64) for i in range(n_skus)},
            "companies": {
                "C1": {"nm": "Comp 1", "ct": "Kyiv", "rg": "UA", "ind": "Auto", "desc": ""},
                "C2": {"nm": "Comp 2", "ct": "Kyiv", "rg": "UA", "ind": "Auto", "desc": ""},
            },
            "customer_ids": ["C1"],
            "dates_str": ["2025-05-11"],
            "prediction_days": torch.tensor([130], dtype=torch.float32),
            "target_bn_lists": [[0]],
            "new_target_bn_lists": [[]],
            "sku_target_lists": [[0]],
            "unmodeled_targets": [[]],
            "allowed_bn_packed": np.packbits(np.ones((1, n_bn), dtype=np.uint8), axis=1),
            "unseen_bn_packed": np.packbits(np.array([[0, 0, 1, 1]], dtype=np.uint8), axis=1),
            "sku_allowed_packed": np.packbits(np.ones((1, n_skus), dtype=np.uint8), axis=1),
            "cust_text_idx": torch.tensor([0], dtype=torch.long),
            "cust_text_table": torch.zeros((1, 1024), dtype=torch.float32),
            "city_id": torch.tensor([1], dtype=torch.long),
            "region_id": torch.tensor([1], dtype=torch.long),
            "industry_id": torch.tensor([1], dtype=torch.long),
            "cust_7": torch.zeros((1, 7), dtype=torch.float32),
            "sequence": torch.zeros((1, seq_len, 9), dtype=torch.float32),
            "attention_mask": torch.tensor([[1, 0, 0, 0]], dtype=torch.long),
            "seq_product_ids": torch.tensor([[1, 0, 0, 0]], dtype=torch.long),
            "seq_purchase_dates": torch.tensor([[float(day_jan06) / 365.25, 0.0, 0.0, 0.0]], dtype=torch.float32),
            "cand_42_embedded": torch.zeros((1, n_bn, 42), dtype=torch.float16),
            "cust_bn_hist": h_hist,
            "cust_sku_hist": {"C1": (np.array([day_jan06, day_jan20], dtype=np.int64), np.array([0, 1], dtype=np.int64))},
            "cust_fin": torch.zeros((1, 3), dtype=torch.int32),
            "cust_stats": torch.zeros((1, 4), dtype=torch.int32),
        }
        with gzip.open(path, "wb") as gz:
            torch.save(payload, gz)

    b_base = tmp_path / "b_base.pt.gz"
    b_fut = tmp_path / "b_fut.pt.gz"
    _write_bundle(b_base, include_c2_days_44_52=False)
    _write_bundle(b_fut, include_c2_days_44_52=True)

    eng_base = LiveTestInferenceEngine(checkpoint_path=ckpt, bundle_path=b_base)
    eng_fut = LiveTestInferenceEngine(checkpoint_path=ckpt, bundle_path=b_fut)

    # Finding #7: Jan 11, 2025 request must include Jan 6 purchase and MUST NOT include Jan 20 purchase
    res_jan11 = eng_base.live_infer("C1", as_of_date="2025-01-11", top_k=10)
    assert [h["dt"] for h in res_jan11["hist"]] == ["2025-01-06"]
    assert res_jan11["customer"]["ord"] == 1
    assert res_jan11["customer"]["last"] == 5

    # Finding #8: Historical day-40 request (2025-02-10) must be completely invariant to C2 purchases on days 44..52
    ct4_a, it2_a, ce3_a, _, _, _, _, _ = eng_base._compute_timing_and_waits("C1", 40, allowed=np.ones(n_bn, dtype=bool))
    ct4_b, it2_b, ce3_b, _, _, _, _, _ = eng_fut._compute_timing_and_waits("C1", 40, allowed=np.ones(n_bn, dtype=bool))
    assert np.allclose(ct4_a, ct4_b, atol=1e-7)
    assert np.allclose(it2_a, it2_b, atol=1e-7)
    assert np.allclose(ce3_a, ce3_b, atol=1e-7)
    res_40_a = eng_base.live_infer("C1", as_of_date="2025-02-10", top_k=10)
    res_40_b = eng_fut.live_infer("C1", as_of_date="2025-02-10", top_k=10)
    assert res_40_a["preds"] == res_40_b["preds"]


def test_standalone_live_demo_legacy_43d_8d_matches_original_due_delta(tmp_path: Path):
    """Regression test for P2 legacy 43D/8D checkpoints receiving exact original due-delta formulas."""
    import gzip

    from recommender.experiments.v2_full.live_demo_server import (
        LiveTestInferenceEngine,
        StandaloneWave2BE2ERanker,
    )
    from recommender.experiments.v2_full.negative_dates import (
        append_item_due_delta_feature,
        compute_cust_due_delta_norm,
    )

    n_bn, n_skus, seq_len = 4, 4, 4
    arch_43_8 = {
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
        "num_candidate_features": 43,
        "num_customer_features": 8,
        "num_pairwise_bias_features": 43,
        "num_item_future_horizons": 0,
        "cust_mlp_feature_indices": (),
    }
    prod_med = np.array([25.0, 40.0, 15.0, 30.0], dtype=np.float32)
    prod_std = np.array([10.0, 12.0, 6.0, 15.0], dtype=np.float32)
    ckpt = tmp_path / "ckpt_43_8.pt"
    torch.save(
        {
            "model_state_dict": StandaloneWave2BE2ERanker(arch_43_8).state_dict(),
            "gap_priors": {
                "global_cust_median_gap_days": 22.0,
                "global_cust_std_gap_days": 9.0,
                "product_median_gap_days": prod_med,
                "product_std_gap_days": prod_std,
            },
        },
        ckpt,
    )

    # C1 bought bn 0 twice with wildly different quantities (1.0 then 10.0 -> qty-adjusted timing differs from legacy urgency!)
    # and bn 1 once (fallback to product_prior_median_gap_days[1]=40.0)
    cand42 = np.zeros((1, n_bn, 42), dtype=np.float32)
    cand42[0, 0, 0] = 1.0
    cand42[0, 0, 3] = np.log1p(30.0) / np.log1p(365.0)
    cand42[0, 0, 4] = min(1.0, (30.0 / 20.0) / 5.0)  # urgency = 0.30 -> 5*0.30 - 1 = +0.50
    cand42[0, 1, 0] = 1.0
    cand42[0, 1, 3] = np.log1p(15.0) / np.log1p(365.0)
    cand42[0, 1, 4] = 0.0  # bought once -> fallback to prod_med[1] = 40.0

    payload = {
        "meta": {"num_cases": 1, "num_formulations": n_bn, "num_skus": n_skus, "calibration": {"a": 1.0, "b": 0.0}},
        "arch": arch_43_8,
        "prod_inputs": {
            "text_embedding": torch.zeros((n_bn, 1024), dtype=torch.float32),
            "demand_features": torch.zeros((n_bn, 8), dtype=torch.float32),
            "attr_ids": {k: torch.zeros((n_bn,), dtype=torch.long) for k in arch_43_8["product_attr_vocab_sizes"]},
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
        "sku_sale_days": {i: np.array([1], dtype=np.int64) for i in range(n_skus)},
        "companies": {"C1": {"nm": "Comp 1", "ct": "Kyiv", "rg": "UA", "ind": "Auto", "desc": ""}},
        "customer_ids": ["C1"],
        "dates_str": ["2025-05-11"],
        "prediction_days": torch.tensor([130], dtype=torch.float32),
        "target_bn_lists": [[0]],
        "new_target_bn_lists": [[]],
        "sku_target_lists": [[0]],
        "unmodeled_targets": [[]],
        "allowed_bn_packed": np.packbits(np.ones((1, n_bn), dtype=np.uint8), axis=1),
        "unseen_bn_packed": np.packbits(np.array([[0, 0, 1, 1]], dtype=np.uint8), axis=1),
        "sku_allowed_packed": np.packbits(np.ones((1, n_skus), dtype=np.uint8), axis=1),
        "cust_text_idx": torch.tensor([0], dtype=torch.long),
        "cust_text_table": torch.zeros((1, 1024), dtype=torch.float32),
        "city_id": torch.tensor([1], dtype=torch.long),
        "region_id": torch.tensor([1], dtype=torch.long),
        "industry_id": torch.tensor([1], dtype=torch.long),
        "cust_7": torch.zeros((1, 7), dtype=torch.float32),
        "sequence": torch.zeros((1, seq_len, 9), dtype=torch.float32),
        "attention_mask": torch.tensor([[1, 1, 1, 0]], dtype=torch.long),
        "seq_product_ids": torch.tensor([[1, 1, 2, 0]], dtype=torch.long),
        "seq_purchase_dates": torch.tensor([[80.0 / 365.25, 100.0 / 365.25, 115.0 / 365.25, 0.0]], dtype=torch.float32),
        "cand_42_embedded": torch.from_numpy(cand42.astype(np.float16)),
        "cust_bn_hist": {
            "C1": (
                np.array([80, 100, 115], dtype=np.int64),
                np.array([0, 0, 1], dtype=np.int64),
                np.array([1.0, 10.0, 2.0], dtype=np.float32),
            )
        },
        "cust_sku_hist": {"C1": (np.array([80, 100, 115], dtype=np.int64), np.array([0, 0, 1], dtype=np.int64))},
        "cust_fin": torch.zeros((1, 3), dtype=torch.int32),
        "cust_stats": torch.zeros((1, 4), dtype=torch.int32),
    }
    bundle_p = tmp_path / "bundle_43_8.pt.gz"
    with gzip.open(bundle_p, "wb") as gz:
        torch.save(payload, gz)

    eng = LiveTestInferenceEngine(checkpoint_path=ckpt, bundle_path=bundle_p)
    assert eng.num_candidate_features == 43 and eng.num_customer_features == 8 and not eng.use_timing_43

    ct4, it2, ce3, il10, _, _, _, uniq_d = eng._compute_timing_and_waits("C1", 130, allowed=np.ones(n_bn, dtype=bool))
    cand_in, cust_in = eng._assemble_model_inputs(
        cand42[0], np.zeros(7, dtype=np.float32), ct4, it2, ce3, il10, uniq_d=uniq_d, query_day=130
    )

    ref_cand43 = append_item_due_delta_feature(
        cand42,
        cust_median_gap_days=np.array([17.5], dtype=np.float32),
        product_prior_median_gap_days=prod_med,
        fallback_cust_median_gap_days=22.0,
    )[0]
    ref_cust_dd = float(
        compute_cust_due_delta_norm(
            torch.tensor([130.0]),
            torch.tensor([[80.0 / 365.25, 100.0 / 365.25, 115.0 / 365.25, 0.0]]),
            torch.tensor([[1, 1, 1, 0]]),
            cust_median_gap_days=torch.tensor([17.5]),
            fallback_cust_median_gap_days=22.0,
        ).item()
    )
    assert np.allclose(cand_in, ref_cand43, atol=1e-6)
    assert cust_in[7] == pytest.approx(ref_cust_dd, abs=1e-6)
    # Confirm legacy col 42 actually differs from quantity-adjusted item_t2[:, 0] on bn 0
    assert abs(float(cand_in[0, 42]) - float(it2[0, 0])) > 0.1


def test_standalone_live_demo_esmm_strict_load_and_parity(tmp_path: Path):
    """Regression test: standalone demo loads ESMM checkpoints with strict=True and matches Wave2BE2ERanker.forward."""
    import gzip

    from recommender.experiments.v2_full.live_demo_server import LiveTestInferenceEngine
    from recommender.experiments.v2_full.wave2b_models import Wave2BE2ERanker

    n_bn, n_skus, seq_len = 6, 6, 8
    attr_vocabs = {
        "category": 3, "subcategory": 3, "business_line": 2, "tier": 2, "unit": 2, "country_of_origin": 2,
    }
    real_model = Wave2BE2ERanker(
        product_attr_vocab_sizes=attr_vocabs,
        num_cities=5,
        num_regions=4,
        num_industries=4,
        num_demand_features=8,
        num_candidate_features=44,
        num_customer_features=14,
        num_pairwise_bias_features=44,
        active_seq_stat_indices=(0, 1, 5, 6, 8),
        pure_v_query=True,
        option_a_unseen_head=True,
        unseen_attn_aux_enabled=False,
        d_model=16,
        num_heads=2,
        memory_ffn_dim=32,
        memory_layers=1,
        max_seq_len=seq_len,
        mlp_widths=(32, 16),
        attr_emb_dim=16,
        dropout=0.0,
        aux_60d_enabled=False,
        num_item_future_horizons=4,
        num_cust_cycle_horizons=0,
        cust_mlp_feature_indices=(0, 1, 2),
        esmm_order_gate=True,
        seed=42,
    )
    real_model.eval()
    ckpt_path = tmp_path / "esmm_ckpt.pt"
    torch.save({"model_state_dict": real_model.state_dict(), "epoch": 3}, ckpt_path)

    rng = np.random.default_rng(7)
    prod_inputs = {
        "text_embedding": torch.from_numpy(rng.standard_normal((n_bn, 1024)).astype(np.float32)),
        "demand_features": torch.from_numpy(rng.uniform(0.0, 1.0, size=(n_bn, 8)).astype(np.float32)),
        "attr_ids": {k: torch.randint(0, v, (n_bn,), dtype=torch.long) for k, v in attr_vocabs.items()},
    }
    base_arch = {
        "product_attr_vocab_sizes": attr_vocabs,
        "num_cities": 5,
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
    payload = {
        "meta": {"num_cases": 1, "num_formulations": n_bn, "num_skus": n_skus, "calibration": {"a": 1.0, "b": 0.0}},
        "arch": base_arch,
        "prod_inputs": prod_inputs,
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
        "sku_sale_days": {i: np.array([1], dtype=np.int64) for i in range(n_skus)},
        "companies": {"C1": {"nm": "Comp 1", "ct": "Kyiv", "rg": "UA", "ind": "Auto", "desc": ""}},
        "customer_ids": ["C1"],
        "dates_str": ["2025-05-11"],
        "prediction_days": torch.tensor([130], dtype=torch.float32),
        "target_bn_lists": [[0]],
        "new_target_bn_lists": [[]],
        "sku_target_lists": [[0]],
        "unmodeled_targets": [[]],
        "allowed_bn_packed": np.packbits(np.ones((1, n_bn), dtype=np.uint8), axis=1),
        "unseen_bn_packed": np.packbits(np.array([[0, 0, 1, 1, 1, 1]], dtype=np.uint8), axis=1),
        "sku_allowed_packed": np.packbits(np.ones((1, n_skus), dtype=np.uint8), axis=1),
        "cust_text_idx": torch.tensor([0], dtype=torch.long),
        "cust_text_table": torch.from_numpy(rng.standard_normal((1, 1024)).astype(np.float32)),
        "city_id": torch.tensor([1], dtype=torch.long),
        "region_id": torch.tensor([2], dtype=torch.long),
        "industry_id": torch.tensor([3], dtype=torch.long),
        "cust_7": torch.from_numpy(rng.uniform(0.0, 1.0, size=(1, 7)).astype(np.float32)),
        "sequence": torch.from_numpy(rng.uniform(0.0, 1.0, size=(1, seq_len, 9)).astype(np.float32)),
        "attention_mask": torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.long),
        "seq_product_ids": torch.tensor([[1, 2, 1, 0, 0, 0, 0, 0]], dtype=torch.long),
        "seq_purchase_dates": torch.tensor([[60.0 / 365.25, 90.0 / 365.25, 110.0 / 365.25, 0, 0, 0, 0, 0]], dtype=torch.float32),
        "cand_42_embedded": torch.from_numpy(rng.uniform(0.0, 1.0, size=(1, n_bn, 42)).astype(np.float16)),
        "cust_bn_hist": {
            "C1": (np.array([60, 90, 110], dtype=np.int64), np.array([0, 1, 0], dtype=np.int64), np.array([5.0, 8.0, 6.0], dtype=np.float32))
        },
        "cust_sku_hist": {"C1": (np.array([60, 90, 110], dtype=np.int64), np.array([0, 1, 0], dtype=np.int64))},
        "cust_fin": torch.zeros((1, 3), dtype=torch.int32),
        "cust_stats": torch.zeros((1, 4), dtype=torch.int32),
    }
    bundle_p = tmp_path / "esmm_bundle.pt.gz"
    with gzip.open(bundle_p, "wb") as gz:
        torch.save(payload, gz)

    eng = LiveTestInferenceEngine(checkpoint_path=ckpt_path, bundle_path=bundle_p)
    assert eng.esmm_order_gate is True
    assert eng.num_candidate_features == 44 and eng.num_customer_features == 14
    assert eng.model.cust_mlp_feature_indices == (0, 1, 2)

    # Exact forward parity against Wave2BE2ERanker on both warm (has_seen=True) and cold (has_seen=False) inputs
    for has_seen_flag in (True, False):
        cand_44 = torch.from_numpy(rng.uniform(0.0, 1.0, size=(1, n_bn, 44)).astype(np.float32))
        cand_44[:, :, 0] = 0.0
        if has_seen_flag:
            cand_44[:, :2, 0] = 1.0
        cust_14 = torch.from_numpy(rng.uniform(0.0, 1.0, size=(1, 14)).astype(np.float32))
        cand_mask = torch.tensor([[True, True, True, True, True, False]])
        kw = dict(
            company_text_embedding=payload["cust_text_table"],
            city_id=payload["city_id"],
            region_id=payload["region_id"],
            industry_id=payload["industry_id"],
            customer_features=cust_14,
            sequence=payload["sequence"],
            attention_mask=payload["attention_mask"],
            seq_product_ids=payload["seq_product_ids"],
            seq_purchase_dates=payload["seq_purchase_dates"],
            prediction_day=torch.tensor([130.0], dtype=torch.float32),
            candidate_features=cand_44,
            candidate_mask=cand_mask,
        )
        with torch.no_grad():
            ref = real_model(**kw, prod_inputs=prod_inputs, return_aux=False)
            s_m, s_u, mh_m, mh_u = eng.model.score_single(**kw, v_bn=eng.v_bn)
        valid = cand_mask[0].numpy()
        assert np.allclose(s_m[valid], ref["output"].logits[0].numpy()[valid], atol=1e-5)
        assert np.allclose(s_u[valid], ref["unseen_logits"][0].numpy()[valid], atol=1e-5)
        assert not np.isfinite(s_m[~valid]).any() and not np.isfinite(s_u[~valid]).any()
        assert mh_m is not None and mh_u is not None
        assert np.allclose(mh_m[valid], ref["item_horizon_logits"][0].numpy()[valid], atol=1e-5)
        assert np.allclose(mh_u[valid], ref["unseen_item_horizon_logits"][0].numpy()[valid], atol=1e-5)

    # Verify bayes_logit_shift_1d shifts 1d order gate & returning (has_seen=True) joint logits consistently,
    # while leaving cold-start (has_seen=False) logits untouched.
    kw_ret = dict(kw)
    cand_ret = kw["candidate_features"].clone()
    cand_ret[:, :2, 0] = 1.0
    kw_ret["candidate_features"] = cand_ret
    s_m0, _s_u0, _mh_m0, _mh_u0, ord0 = eng.model.score_single(
        **kw_ret, v_bn=eng.v_bn, bayes_logit_shift_1d=0.0, return_esmm_order_logits=True
    )
    s_ms, _s_us, _mh_ms, _mh_us, ords = eng.model.score_single(
        **kw_ret, v_bn=eng.v_bn, bayes_logit_shift_1d=-2.5, return_esmm_order_logits=True
    )
    assert ord0 is not None and ords is not None
    assert float(ords[0]) == pytest.approx(float(ord0[0]) - 2.5, abs=1e-5)
    assert np.allclose(ords[1:], ord0[1:], atol=1e-6)
    assert float(np.nanmean(s_ms[valid])) < float(np.nanmean(s_m0[valid]))
    s_cold0, s_coldu0, _, _ = eng.model.score_single(**kw, v_bn=eng.v_bn, bayes_logit_shift_1d=0.0)
    s_colds, s_coldus, _, _ = eng.model.score_single(**kw, v_bn=eng.v_bn, bayes_logit_shift_1d=-2.5)
    assert np.allclose(s_colds[valid], s_cold0[valid], atol=1e-6)
    assert np.allclose(s_coldus[valid], s_coldu0[valid], atol=1e-6)


def test_standalone_t2_5span_esmm_strict_load_and_parity(tmp_path: Path, request: pytest.FixtureRequest):
    """Verify StandaloneWave2BE2ERanker & LiveTestInferenceEngine mirror T2-1 (`span_esmm`: cand_43 + CUST_11 +
    5-span PerSpanFiLM + PerSpanLinearOut + SEQ_10 + O(C) relative competition + v5 EWMA Log-Normal + Dual-Gate ESMM)
    with strict=True loading and <1e-5 forward parity against Wave2BE2ERanker (both warm & cold-start)."""
    import gzip

    from recommender.experiments.v2_full.live_demo_server import (
        LiveTestInferenceEngine,
        StandaloneWave2BE2ERanker,
        _infer_standalone_arch,
        _strip_training_aux,
    )
    from recommender.experiments.v2_full.wave2b_models import Wave2BE2ERanker

    torch.manual_seed(17)
    rng = np.random.default_rng(17)
    n_bn, seq_len = 6, 8
    attr_vocabs = {
        k: 4 for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")
    }
    real_model = Wave2BE2ERanker(
        product_attr_vocab_sizes=attr_vocabs,
        num_cities=4,
        num_regions=4,
        num_industries=4,
        num_demand_features=65,
        num_candidate_features=43,
        num_customer_features=11,
        num_pairwise_bias_features=43,
        pure_v_query=True,
        option_a_unseen_head=True,
        aux_60d_enabled=False,
        num_item_future_horizons=4,
        d_model=32,
        num_heads=4,
        memory_ffn_dim=64,
        memory_layers=2,
        max_seq_len=seq_len,
        mlp_widths=(64, 32),
        cust_mlp_feature_indices=(),
        esmm_order_gate=True,
        span_replenishment_enabled=True,
        seed=17,
    ).eval()

    ckpt_path = tmp_path / "t2_span_esmm.pt"
    torch.save(
        {
            "model_state_dict": real_model.state_dict(),
            "epoch": 2,
            "bayes_logit_shift_1d": -3.45,
            "gap_priors": {
                "global_cust_median_gap_days": 20.0,
                "global_cust_std_gap_days": 10.0,
                "product_median_gap_days": np.full(n_bn, 18.0, dtype=np.float32),
                "product_std_gap_days": np.full(n_bn, 8.0, dtype=np.float32),
                "cust_log_std_prior": 0.96,
                "item_log_std_prior": 0.85,
            },
        },
        ckpt_path,
    )

    prod_inputs = {
        "text_embedding": torch.randn(n_bn, 1024),
        "demand_features": torch.rand(n_bn, 65),
        "attr_ids": {k: torch.randint(0, 4, (n_bn,), dtype=torch.long) for k in attr_vocabs},
    }
    cand_42_arr = rng.uniform(0.0, 1.0, size=(1, n_bn, 42)).astype(np.float32)
    cand_42_arr[0, :, 0] = 0.0
    cand_42_arr[0, :2, 0] = 1.0
    payload = {
        "meta": {
            "num_cases": 1,
            "num_formulations": n_bn,
            "num_skus": n_bn,
            "calibration": {"a": 1.0, "b": 0.0},
            "volume_units": "canonical_liters_kg_v2",
        },
        "arch": {
            "d_model": 32,
            "num_heads": 4,
            "memory_layers": 2,
            "max_seq_len": seq_len,
            "num_cities": 4,
            "num_regions": 4,
            "num_industries": 4,
            "num_demand_features": 65,
            "product_attr_vocab_sizes": attr_vocabs,
        },
        "prod_inputs": prod_inputs,
        "cand_42_embedded": torch.from_numpy(cand_42_arr),
        "customer_ids": ["C1"],
        "dates_str": ["2026-04-10"],
        "prediction_days": torch.tensor([464], dtype=torch.int64),
        "cust_text_idx": torch.tensor([0], dtype=torch.int64),
        "cust_text_table": torch.randn(1, 1024),
        "city_id": torch.tensor([1], dtype=torch.int64),
        "region_id": torch.tensor([1], dtype=torch.int64),
        "industry_id": torch.tensor([1], dtype=torch.int64),
        "cust_7": torch.rand(1, 7),
        "sequence": torch.rand(1, seq_len, 9),
        "attention_mask": torch.tensor([[1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.int64),
        "seq_product_ids": torch.tensor([[1, 2, 1, 0, 0, 0, 0, 0]], dtype=torch.int64),
        "seq_purchase_dates": torch.tensor([[0.9, 1.0, 1.1, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32),
        "allowed_bn_packed": np.packbits(np.ones((1, n_bn), dtype=np.uint8), axis=1),
        "unseen_bn_packed": np.packbits(np.array([[0, 0, 1, 1, 1, 1]], dtype=np.uint8), axis=1),
        "sku_allowed_packed": np.packbits(np.ones((1, n_bn), dtype=np.uint8), axis=1),
        "flags": {
            "trained_c": np.array([True]),
            "trained_p": np.array([True]),
            "trained_cp": np.array([True]),
            "first_observed": np.array([False]),
            "has_new_ret": np.array([True]),
        },
        "target_bn_lists": [[0, 2]],
        "new_target_bn_lists": [[2]],
        "sku_target_lists": [[0, 2]],
        "unmodeled_targets": [[]],
        "bn_meta": [{"nm": f"BN{i}", "br": "B", "cat": "C"} for i in range(n_bn)],
        "sku_labels": [f"SKU{i}" for i in range(n_bn)],
        "sku_cont": ["20L"] * n_bn,
        "bn_to_sku_idxs": [[i] for i in range(n_bn)],
        "sku_sale_days": {i: np.array([100], dtype=np.int64) for i in range(n_bn)},
        "companies": {"C1": {"nm": "Acme", "ct": "Kyiv", "rg": "UA", "ind": "Agro", "desc": "Tractor"}},
        "cust_bn_hist": {
            "C1": (
                np.array([390, 415, 440], dtype=np.int64),
                np.array([0, 1, 0], dtype=np.int64),
                np.array([20.0, 40.0, 25.0], dtype=np.float32),
            )
        },
        "cust_sku_hist": {"C1": (np.array([390, 415, 440], dtype=np.int64), np.array([0, 1, 0], dtype=np.int64))},
        "cust_fin": torch.zeros((1, 3), dtype=torch.int32),
        "cust_stats": torch.zeros((1, 4), dtype=torch.int32),
    }
    bundle_p = tmp_path / "t2_bundle.pt.gz"
    with gzip.open(bundle_p, "wb") as gz:
        torch.save(payload, gz)

    eng = LiveTestInferenceEngine(checkpoint_path=ckpt_path, bundle_path=bundle_p)
    assert eng.esmm_order_gate is True
    assert eng.span_replenishment_enabled is True
    assert eng.num_candidate_features == 43 and eng.num_customer_features == 11
    assert eng.has_multi_horizon is True

    # Exact bit-parity check against Wave2BE2ERanker on both warm & cold-start inputs
    for has_seen_flag in (True, False):
        cand_43 = torch.from_numpy(rng.uniform(0.0, 1.0, size=(1, n_bn, 43)).astype(np.float32))
        cand_43[:, :, 0] = 0.0
        if has_seen_flag:
            cand_43[:, :2, 0] = 1.0
        cust_11 = torch.from_numpy(rng.uniform(0.0, 1.0, size=(1, 11)).astype(np.float32))
        cand_mask = torch.tensor([[True, True, True, True, True, False]])
        cust_span = torch.rand(1, 5, 4)
        item_repl = torch.zeros(1, n_bn, 4)
        if has_seen_flag:
            item_repl[0, 0] = torch.tensor([14.0, 20.0, 0.85, 1.2])
            item_repl[0, 1] = torch.tensor([35.0, 25.0, 0.90, 0.8])
        kw = dict(
            company_text_embedding=payload["cust_text_table"],
            city_id=payload["city_id"],
            region_id=payload["region_id"],
            industry_id=payload["industry_id"],
            customer_features=cust_11,
            sequence=payload["sequence"],
            attention_mask=payload["attention_mask"],
            seq_product_ids=payload["seq_product_ids"],
            seq_purchase_dates=payload["seq_purchase_dates"],
            prediction_day=torch.tensor([464.0], dtype=torch.float32),
            candidate_features=cand_43,
            candidate_mask=cand_mask,
            cust_span_feats=cust_span,
            item_repl_params=item_repl,
        )
        with torch.no_grad():
            ref = real_model(**kw, prod_inputs=prod_inputs, return_aux=False)
            s_m, s_u, mh_m, mh_u, ord_eff = eng.model.score_single(
                **kw, v_bn=eng.v_bn, bayes_logit_shift_1d=0.0, return_esmm_order_logits=True
            )
        valid = cand_mask[0].numpy()
        assert np.allclose(s_m[valid], ref["output"].logits[0].numpy()[valid], atol=1e-5)
        assert np.allclose(s_u[valid], ref["unseen_logits"][0].numpy()[valid], atol=1e-5)
        assert np.allclose(mh_m[valid], ref["item_horizon_logits"][0].numpy()[valid], atol=1e-5)
        assert np.allclose(mh_u[valid], ref["unseen_item_horizon_logits"][0].numpy()[valid], atol=1e-5)
        assert np.allclose(ord_eff, ref["esmm_order_logits"][0].numpy(), atol=1e-5)

    # Also verify real live_infer() and evaluate_case() execute cleanly end-to-end
    live_out = eng.live_infer("C1", as_of_date="2026-04-10", mode="blended", sort_by="1d", top_k=5)
    assert live_out["has_multi_horizon"] is True
    assert len(live_out["preds"]) == 5
    assert live_out["customer_readiness"]["probs_disjoint"]["1d"] is not None

    # If the real downloaded T2-1 checkpoint is present locally (and not in --synthetic-only mode), verify strict=True loading!
    real_t2_ckpt = Path(
        "checkpoints/v2_full/neg_dates_w2_2mem_neg50_mh_rcr_muon_ep7_all_muon_span_esmm-seed42/best_discovery.pt"
    )
    if (not request.config.getoption("--synthetic-only", default=False)) and real_t2_ckpt.is_file():
        ck_real = torch.load(real_t2_ckpt, map_location="cpu", weights_only=False)
        st_real = _strip_training_aux(ck_real["model_state_dict"])
        base_a = {
            "num_cities": int(st_real["city_embedding.weight"].shape[0]),
            "num_regions": int(st_real["region_embedding.weight"].shape[0]),
            "num_industries": int(st_real["industry_embedding.weight"].shape[0]),
            "num_demand_features": 65,
            "product_attr_vocab_sizes": {
                k.split(".")[2]: int(v.shape[0])
                for k, v in st_real.items()
                if k.startswith("product_tower.attr_embeddings.") and k.endswith(".weight")
            },
        }
        inf_real = _infer_standalone_arch(st_real, base_a)
        assert inf_real["esmm_order_gate"] is True
        assert inf_real["span_replenishment_enabled"] is True
        assert inf_real["num_candidate_features"] == 43
        assert inf_real["num_customer_features"] == 11
        m_real_st = StandaloneWave2BE2ERanker(inf_real)
        m_real_st.load_state_dict(st_real, strict=True)


