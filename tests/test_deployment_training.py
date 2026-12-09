"""Unit and synthetic end-to-end integration tests for `recommender.deployment_training`.

Strictly synthetic (zero access to real held-out data; offline deterministic embeddings).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd
import pytest
import torch

from recommender.deployment_training import (
    activate_release_pointer,
    build_release_bundle,
    extract_calibrators_from_validation_summary,
    load_full_deployment_dataset,
    prepare_full_deployment_dataset,
    train_deployment_model,
    verify_release_bundle,
)
from recommender.data import HISTORY_COLUMNS, aggregate_purchases
from recommender.deployment_training.cli import main as cli_main
from recommender.preparation import export_purchases
from recommender.deployment_training.prepare_full_data import ensure_full_company_text_embeddings
from recommender.experiments.v2_full.multi_horizon import build_split_multi_horizon_targets
from recommender.experiments.v2_full.replenishment_timing import (
    compute_train_only_replenishment_priors,
    validate_development_events,
)
from recommender.experiments.v2_full.span_replenishment import compute_span_replenishment_arrays


class _CountingFakeEncoder:
    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.encoded_texts: List[str] = []

    def encode(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 64,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.encoded_texts.extend(list(texts))
        rng = np.random.default_rng(12345 + len(texts))
        arr = rng.standard_normal((len(texts), self.dim)).astype(np.float32)
        if normalize_embeddings:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.maximum(norms, 1e-8)
        return arr


def _fake_bn_static_builder(
    universe: Mapping[str, Any],
    product_ids: Sequence[str],
    catalogue: pd.DataFrame,
    reps: Sequence[int],
    *,
    allowed_member_pids=None,
    frozen_v5_specs: bool = False,
    cache_path: Path | None = None,
) -> Dict[str, Any]:
    n_bn = int(universe["num_base_names"])
    rng = np.random.default_rng(777)
    txt = rng.standard_normal((n_bn, 1024)).astype(np.float32)
    txt /= np.maximum(np.linalg.norm(txt, axis=1, keepdims=True), 1e-8)
    specs = np.zeros((n_bn, 65), dtype=np.float32)
    specs[np.arange(n_bn), np.arange(n_bn) % 12] = 1.0
    return {
        "text_pack_free": torch.from_numpy(txt),
        "full_specs_multihot": torch.from_numpy(specs),
    }


def _build_synthetic_erp_fixture(tmp_path: Path) -> Dict[str, Path]:
    """Create a realistic synthetic ERP fixture spanning pre- and post-TEST_START_V2 dates."""
    rng = np.random.default_rng(42)
    n_skus = 104
    n_custs = 14

    items_rows = []
    for i in range(n_skus):
        row = [""] * 135
        row[1] = f"SKU_{i:03d}"
        row[3] = f"Synth {i:03d} 20L"
        row[5] = "МОТОРНОЕ МАСЛО"
        row[6] = "Л"
        row[46] = "0"
        row[47] = "1753-01-01"
        row[50] = "ТОВАР"
        row[59] = f"LINE_{i % 3}"
        row[83] = f"BRAND_{i % 5}"
        row[84] = f"CAT_{i % 4}"
        row[86] = f"SUBCAT_{i % 6}"
        row[100] = "КАНИСТРА"
        row[121] = f"Олива Моторна Synth {i:03d} 20л"
        row[125] = f"FAM_{i % 5}"
        row[132] = f"Масло Моторне Synth {i:03d} 20л"
        row[133] = f"SYNTH_{i:03d}"
        items_rows.append(row)
    items_path = tmp_path / "items.csv"
    pd.DataFrame(items_rows).to_csv(items_path, sep=";", header=False, index=False)

    cust_rows = []
    for c in range(n_custs):
        row = [""] * 100
        row[1] = f"CUST_{c:03d}"
        row[2] = f"ТОВ Агро Сервіс {c:03d}"
        row[44] = f"BRANCH_{c % 2}"
        row[82] = f"ТОВ Агро Сервіс {c:03d}"
        row[85] = f"REG_{c % 3}"
        row[88] = f"м. Київ, вул. Тестова {c + 1}"
        row[90] = "Сільське господарство"
        row[94] = f"IND_{c % 3}"
        cust_rows.append(row)
    customers_path = tmp_path / "customers.csv"
    pd.DataFrame(cust_rows).to_csv(customers_path, sep=";", header=False, index=False)

    # Generate chronological orders spanning 2026-01-05 .. 2026-10-15 (crosses TEST_START_V2 = 2026-07-01!)
    start = pd.Timestamp("2026-01-05")
    trading_days = [start + pd.Timedelta(days=int(d)) for d in range(0, 285, 4)]

    # Day 0: seed all 56 SKUs so pool.eligible_on >= 50 immediately after day 0
    comm_rows = []
    for i in range(n_skus):
        cid = f"CUST_{i % n_custs:03d}"
        pid = f"SKU_{i:03d}"
        comm_rows.append(
            {
                "transaction_type": "ПРОДАЖА",
                "item_type": "ТОВАР",
                "business_line": f"Line_{i % 3}",
                "product_category": f"Cat_{i % 4}",
                "customer_id": cid,
                "warehouse": "WH_1",
                "product_id": pid,
                "product_name": f"Масло Моторне Synth {i:03d} 20л",
                "manager_id": f"MGR_{i % 3}",
                "purchase_date": trading_days[0],
                "full_payment_date": trading_days[0] + pd.Timedelta(days=5),
                "payment_terms": "14d",
                "payment_type": "Bank",
                "quantity": float(20 * (1 + (i % 3))),
                "cost": 100.0,
                "cost_usd": 2.5,
                "revenue": 150.0,
                "doc_bonus": 0.0,
            }
        )

    # Subsequent trading days: repeat + new purchases across customers up to 2026-10-15
    for day_idx, dt in enumerate(trading_days[1:], start=1):
        buyers = rng.choice(n_custs, size=4, replace=False)
        for b_c in buyers:
            cid = f"CUST_{int(b_c):03d}"
            # Mix favorite SKUs and occasional new SKUs
            n_items = int(rng.integers(1, 4))
            chosen = set()
            for _ in range(n_items):
                if rng.random() < 0.7:
                    sku_i = int((b_c * 3 + rng.integers(0, 4)) % n_skus)
                else:
                    sku_i = int(rng.integers(0, n_skus))
                chosen.add(sku_i)
            for sku_i in sorted(chosen):
                comm_rows.append(
                    {
                        "transaction_type": "ПРОДАЖА",
                        "item_type": "ТОВАР",
                        "business_line": f"Line_{sku_i % 3}",
                        "product_category": f"Cat_{sku_i % 4}",
                        "customer_id": cid,
                        "warehouse": "WH_1",
                        "product_id": f"SKU_{sku_i:03d}",
                        "product_name": f"Масло Моторне Synth {sku_i:03d} 20л",
                        "manager_id": f"MGR_{b_c % 3}",
                        "purchase_date": dt,
                        "full_payment_date": dt + pd.Timedelta(days=7),
                        "payment_terms": "14d",
                        "payment_type": "Bank",
                        "quantity": float(20 * int(rng.integers(1, 5))),
                        "cost": 100.0,
                        "cost_usd": 2.5,
                        "revenue": 150.0,
                        "doc_bonus": 0.0,
                    }
                )

    comm_df = pd.DataFrame(comm_rows)
    cleaned_df = aggregate_purchases(comm_df[HISTORY_COLUMNS].copy())
    cleaned_path = tmp_path / "cleaned_full_purchases.csv"
    comm_path = tmp_path / "commercial_full_events.parquet"
    export_purchases(cleaned_df, cleaned_path, overwrite=True)
    comm_df.to_parquet(comm_path, index=False)
    return {
        "items": items_path,
        "customers": customers_path,
        "cleaned": cleaned_path,
        "commercial": comm_path,
        "max_date": pd.to_datetime(cleaned_df["purchase_date"]).max(),
    }


def test_opt_in_guards_and_dev_cutoffs_remain_enforced(tmp_path: Path) -> None:
    # 1. Deployment prepare refuses without explicit opt-in
    with pytest.raises(PermissionError, match="allow_full_data_deployment"):
        prepare_full_deployment_dataset(allow_full_data_deployment=False, prepared_root=tmp_path / "prep")

    # 2. CLI prepare without --allow-full-data-deployment refuses
    with pytest.raises(PermissionError):
        cli_main(["prepare", "--prepared-root", str(tmp_path / "prep")])

    # 3. Existing dev-only safety guards MUST still reject post-TEST_START_V2 / post-TRAIN_CUTOFF_V2 by default!
    df_post = pd.DataFrame(
        {
            "customer_id": ["C1", "C1"],
            "product_id": ["P1", "P1"],
            "purchase_date": [pd.Timestamp("2026-08-01"), pd.Timestamp("2026-08-15")],
            "quantity": [10.0, 10.0],
        }
    )
    with pytest.raises(ValueError, match="Expected development purchases"):
        validate_development_events(df_post, pd.Timestamp("2026-09-01"))
    with pytest.raises(ValueError, match="TRAIN_CUTOFF_V2"):
        compute_train_only_replenishment_priors(
            df_post,
            {"bn_to_idx": {"b1": 0}, "all_pid_to_bn": {"P1": "b1"}, "num_base_names": 1},
            pd.DataFrame({"product_id": ["P1"], "product_category": ["Cat"]}),
            train_cutoff=pd.Timestamp("2026-09-01"),
        )
    with pytest.raises(ValueError, match="TEST_START_V2"):
        build_split_multi_horizon_targets(
            df_post,
            {"bn_to_idx": {"b1": 0}, "all_pid_to_bn": {"P1": "b1"}, "num_base_names": 1},
            customer_ids=["C1"],
            prediction_days=np.array([1300]),
            split_end=pd.Timestamp("2026-09-01"),
            test_start=pd.Timestamp("2026-09-01"),
        )
    with pytest.raises(ValueError, match="TRAIN_CUTOFF_V2"):
        compute_span_replenishment_arrays(
            dev_purchases=df_post,
            catalogue=pd.DataFrame({"product_id": ["P1"], "product_category": ["Cat"], "unit": ["л"], "container_type": ["20л"]}),
            universe={"bn_to_idx": {"b1": 0}, "all_pid_to_bn": {"P1": "b1"}, "num_base_names": 1},
            priors={
                "train_cutoff": "2026-09-01",
                "min_observations": 3,
                "product_median_gap_days": np.array([14.0]),
                "product_std_gap_days": np.array([7.0]),
                "global_cust_median_gap_days": 14.0,
                "global_cust_std_gap_days": 7.0,
            },
            splits={},
            test_start=pd.Timestamp("2026-09-01"),
        )


def test_delta_company_text_embedding_reuses_existing_cache(tmp_path: Path) -> None:
    seed_p = tmp_path / "dev_company_text.parquet"
    out_p = tmp_path / "deploy_company_text.parquet"
    v0 = np.ones(1024, dtype=np.float32) / math.sqrt(1024.0)
    pd.DataFrame({"customer_id": ["CUST_000", "CUST_001"], "embedding": [v0.tolist(), v0.tolist()]}).to_parquet(
        seed_p, index=False
    )
    companies = pd.DataFrame(
        {
            "customer_id": ["CUST_000", "CUST_001", "CUST_002"],
            "company_name": ["A", "B", "C"],
            "city": ["Kyiv", "Lviv", "Odesa"],
            "region_code": ["R1", "R2", "R3"],
            "industry_branch": ["Agro", "Auto", "Fleet"],
        }
    )
    enc = _CountingFakeEncoder()
    embs = ensure_full_company_text_embeddings(
        companies,
        out_parquet_path=out_p,
        seed_parquet_path=seed_p,
        encoder_loader=lambda: enc,
    )
    assert len(enc.encoded_texts) == 1  # ONLY CUST_002 encoded!
    assert set(embs.keys()) == {"CUST_000", "CUST_001", "CUST_002"}
    assert np.allclose(embs["CUST_000"], v0, atol=1e-6)
    assert out_p.is_file()


def test_extract_calibrators_from_validation_summary(tmp_path: Path) -> None:
    val_json = tmp_path / "val_summary.json"
    val_json.write_text(
        json.dumps(
            {
                "run_name": "t2_1_test",
                "seed": 42,
                "train_cutoff": "2026-02-01",
                "test_start": "2026-07-01",
                "selections": {
                    "ndcg": {
                        "epoch": 4,
                        "positive_only_benchmark": {
                            "oof_ranking_affine": {
                                "bn_metrics": {"bn_ndcg@10": 0.6561, "bn_recall@10": 0.8209, "true_new_bn_hits@10": 1168},
                                "pure_unseen": {"overall": {"pure_unseen_hits@10": 2153}},
                            }
                        },
                        "oof_ranking_affine": {"affine_oof_calibration": {"deployment_full_fit": {"a": 0.74, "b": -1.44}}},
                        "oof_prob_calibrated": {
                            "platt_oof_calibration": {"deployment_full_fit": {"a_order": 1.07, "b_order": 0.24}}
                        },
                        "returning_calendar_eval": {
                            "oof_prob_calibrated": {
                                "platt_oof_calibration": {"deployment_full_fit": {"a_order": 1.05, "b_order": -4.17}}
                            }
                        },
                    },
                    "discovery": {
                        "epoch": 2,
                        "positive_only_benchmark": {
                            "oof_ranking_affine": {
                                "bn_metrics": {"bn_ndcg@10": 0.6560, "bn_recall@10": 0.8220, "true_new_bn_hits@10": 1216},
                                "pure_unseen": {"overall": {"pure_unseen_hits@10": 2280}},
                            }
                        },
                        "oof_ranking_affine": {"affine_oof_calibration": {"deployment_full_fit": {"a": 0.69, "b": -1.72}}},
                        "oof_prob_calibrated": {"platt_oof_calibration": {"deployment_full_fit": {"a_order": 1.08, "b_order": 0.35}}},
                        "returning_calendar_eval": {
                            "oof_prob_calibrated": {"platt_oof_calibration": {"deployment_full_fit": {"a_order": 1.10, "b_order": -4.07}}}
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    extracted = extract_calibrators_from_validation_summary(val_json)
    assert extracted["source_run_name"] == "t2_1_test"
    assert extracted["selections"]["ndcg"]["epoch"] == 4
    assert extracted["selections"]["ndcg"]["ranking_affine"]["a"] == pytest.approx(0.74)
    assert extracted["selections"]["discovery"]["platt_returning_calendar"]["b_order"] == pytest.approx(-4.07)


def test_full_end_to_end_deployment_prepare_train_bundle_verify_activate(tmp_path: Path) -> None:
    fx = _build_synthetic_erp_fixture(tmp_path)
    interim_root = tmp_path / "deploy_interim"
    prepared_root = tmp_path / "deploy_prepared"
    ckpt_root = tmp_path / "deploy_ckpts"
    release_root = tmp_path / "release"
    enc = _CountingFakeEncoder()

    # 1. Prepare 100% full-data deployment dataset (includes dates > TEST_START_V2 = 2026-07-01)
    manifest = prepare_full_deployment_dataset(
        allow_full_data_deployment=True,
        items_path=fx["items"],
        customers_path=fx["customers"],
        cleaned_csv_path=fx["cleaned"],
        commercial_parquet_path=fx["commercial"],
        interim_root=interim_root,
        prepared_root=prepared_root,
        seed_company_text_parquet=None,
        cutoff_date=None,
        neg_to_pos_ratio=1.0,
        min_pool_size=100,
        seed=42,
        max_workers=1,
        encoder_loader=lambda: enc,
        bn_static_builder=_fake_bn_static_builder,
    )
    expected_cutoff = (fx["max_date"] + pd.Timedelta(days=1)).normalize()
    assert pd.Timestamp(manifest["cutoff_date"]) == expected_cutoff
    assert manifest["trained_base_names"] == manifest["num_base_names"] == 104
    assert manifest["pos_baskets"] > 0
    assert manifest["neg_baskets"] == manifest["pos_baskets"]
    assert 0.0 < manifest["train_neg_keep_rate"] <= 1.0
    assert manifest["bayes_logit_shift_1d"] == pytest.approx(math.log(manifest["train_neg_keep_rate"]))
    assert manifest["gap_priors_summary"]["cust_log_std_prior"] > 0.0
    assert manifest["gap_priors_summary"]["item_log_std_prior"] > 0.0

    # Verify idempotent cache reuse
    manifest_reuse = prepare_full_deployment_dataset(
        allow_full_data_deployment=True,
        items_path=fx["items"],
        customers_path=fx["customers"],
        cleaned_csv_path=fx["cleaned"],
        commercial_parquet_path=fx["commercial"],
        interim_root=interim_root,
        prepared_root=prepared_root,
        seed_company_text_parquet=None,
        cutoff_date=None,
        neg_to_pos_ratio=1.0,
        min_pool_size=100,
        seed=42,
        max_workers=1,
        encoder_loader=lambda: (_ for _ in ()).throw(AssertionError("Should reuse verified cache!")),
        bn_static_builder=_fake_bn_static_builder,
    )
    assert manifest_reuse["identity"] == manifest["identity"]

    # 2. Load & train compact T2-1 5-span ESMM on CPU (All-Muon, 4 epochs, saving Ep 1/2/4)
    ds = load_full_deployment_dataset(prepared_root, verify_checksums=True)
    # Deployment Wave2BE2ERanker does not use Stage-1 familiarity_bn; omitting it saves ~6.6 GB disk / ~10 GB RAM
    assert "familiarity_bn" not in ds.pos_meta
    assert "familiarity_bn" not in ds.neg_meta
    ckpt_dir = ckpt_root / "v2_full_202612"
    summary = train_deployment_model(
        ds,
        allow_full_data_deployment=True,
        release_id="v2_full_202612",
        recipe_name="t2_1",
        out_dir=ckpt_dir,
        device="cpu",
        amp=False,
        compile_model=False,
        gpu_resident_data="off",
        epochs_override=4,
        batch_size_override=32,
        save_epochs_override={1: "best_calibrated.pt", 2: "best_discovery.pt", 4: "best_ndcg.pt"},
        num_workers=0,
        model_cfg_overrides={
            "d_model": 32,
            "num_heads": 4,
            "memory_layers": 1,
            "memory_ffn_dim": 64,
            "mlp_widths": [64, 32],
            "attr_emb_dim": 8,
        },
    )
    assert len(summary["epoch_history"]) == 4
    assert set(summary["saved_checkpoints"].keys()) == {"calibrated", "discovery", "ndcg"}
    for ep_rec in summary["epoch_history"]:
        assert math.isfinite(ep_rec["loss"]) and ep_rec["loss"] > 0.0
    # Verify cosine LR actually decays over epochs
    assert summary["epoch_history"][3]["lrs"][0] < summary["epoch_history"][0]["lrs"][0]

    # Verify demo_engine-compatible checkpoint keys
    ck_ndcg = torch.load(ckpt_dir / "best_ndcg.pt", map_location="cpu", weights_only=False)
    for req_k in (
        "epoch",
        "model_cfg",
        "gap_priors",
        "train_neg_keep_rate",
        "bayes_logit_shift_1d",
        "deployment_calibrator",
        "model_state_dict",
    ):
        assert req_k in ck_ndcg
    assert ck_ndcg["epoch"] == 4
    assert ck_ndcg["deployment_calibrator"]["ranking_affine"]["a"] == pytest.approx(0.74)

    # 3. Build & verify immutable release bundle
    rel_manifest = build_release_bundle(
        release_id="v2_full_202612",
        checkpoint_dir=ckpt_dir,
        prepared_root=prepared_root,
        release_root=release_root,
        primary_selection="ndcg",
        overwrite=False,
        verify=True,
    )
    assert rel_manifest["smoke_test"]["passed"] is True
    assert set(rel_manifest["checkpoints"].keys()) == {"calibrated", "discovery", "ndcg"}
    assert set(rel_manifest["precomputed_v_bn"].keys()) == {"calibrated", "discovery", "ndcg"}

    # Immutability check
    with pytest.raises(FileExistsError):
        build_release_bundle(
            release_id="v2_full_202612",
            checkpoint_dir=ckpt_dir,
            prepared_root=prepared_root,
            release_root=release_root,
            overwrite=False,
        )

    # 4. Activate release pointer & verify rollback history across two releases
    ptr1 = activate_release_pointer(release_root=release_root, release_id="v2_full_202612", primary_selection="ndcg")
    assert ptr1["active_release_id"] == "v2_full_202612"
    assert ptr1["previous_release_id"] is None

    build_release_bundle(
        release_id="v2_full_202702",
        checkpoint_dir=ckpt_dir,
        prepared_root=prepared_root,
        release_root=release_root,
        primary_selection="discovery",
        overwrite=False,
        verify=True,
    )
    ptr2 = activate_release_pointer(release_root=release_root, release_id="v2_full_202702")
    assert ptr2["active_release_id"] == "v2_full_202702"
    assert ptr2["primary_selection"] == "discovery"
    assert ptr2["previous_release_id"] == "v2_full_202612"

    # 5. Tamper check: mutating any sealed file must fail verify_release_bundle
    cal_file = release_root / "v2_full_202612" / "calibrators.json"
    cal_file.write_text(cal_file.read_text() + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_release_bundle(release_root / "v2_full_202612")


def test_colab_deployment_notebook_streams_output_and_installs_zstd() -> None:
    nb_path = Path("notebooks/colab_v2_full_deployment_training.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = ["".join(c.get("source", [])) for c in nb["cells"]]
    full_src = "\n".join(cells)
    assert "DRIVE_LOG_DIR" in full_src
    assert "DRIVE_CKPT_DIR" in full_src
    assert 'shutil.which("zstd")' in full_src
    assert "has_drive_prepared_cache" in full_src
    assert "--checkpoint-sync-dir" in full_src
    assert "subprocess.Popen(" in cells[3]
    assert 'env["PYTHONUNBUFFERED"] = "1"' in cells[3]
    assert "stderr=subprocess.STDOUT" in cells[3]
    assert "finally:" in cells[3]


def test_gpu_resident_store_modes_banner_sync_and_stop_after_last_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise GPUResidentTrainStore (`full` + `meta`), GPU banner formatting, early stop after Ep 4 on 7-ep cosine,
    immediate checkpoint syncing, and PinnedCandRingBuffer abort safety on exception."""
    from recommender.deployment_training import train_deployment as td_mod
    from recommender.experiments.v2_full.gpu_accel import (
        CudaGpuProfile,
        GPUResidentTrainStore,
        PinnedCandRingBuffer,
    )

    fx = _build_synthetic_erp_fixture(tmp_path)
    prepared_root = tmp_path / "deploy_prepared"
    prepare_full_deployment_dataset(
        allow_full_data_deployment=True,
        items_path=fx["items"],
        customers_path=fx["customers"],
        cleaned_csv_path=fx["cleaned"],
        commercial_parquet_path=fx["commercial"],
        interim_root=tmp_path / "deploy_interim",
        prepared_root=prepared_root,
        seed_company_text_parquet=None,
        cutoff_date=None,
        neg_to_pos_ratio=1.0,
        min_pool_size=100,
        seed=42,
        max_workers=1,
        encoder_loader=lambda: _CountingFakeEncoder(),
        bn_static_builder=_fake_bn_static_builder,
    )
    ds = load_full_deployment_dataset(prepared_root, verify_checksums=True)

    # 1. Verify GPUResidentTrainStore (`full` and `meta`) + exact `_format_gpu_banner` (regression for Dec 8 crash)
    fake_profile = CudaGpuProfile(
        is_cuda=True,
        name="NVIDIA A100-SXM4-80GB",
        total_vram_gib=80.0,
        free_vram_gib=78.0,
        sm_major=8,
        sm_minor=0,
        recommended_5span_eval_cap=1024,
    )
    for store_mode in ("full", "meta"):
        built_stores: List[GPUResidentTrainStore] = []

        def _make_cpu_store(**kwargs):
            st = GPUResidentTrainStore(
                mode=store_mode,
                dev=torch.device("cpu"),
                pos_meta=kwargs["pos_meta"],
                neg_meta=kwargs["neg_meta"],
                pos_cand38_mm=kwargs["pos_cand38_mm"],
                pos_extra5_mm=kwargs["pos_extra5_mm"],
                neg_cand38_mm=kwargs["neg_cand38_mm"],
                neg_extra5_mm=kwargs["neg_extra5_mm"],
                pos_item_timing2_mm=kwargs["pos_item_timing2_mm"],
                neg_item_timing2_mm=kwargs["neg_item_timing2_mm"],
                pos_cust_timing4=kwargs["pos_cust_timing4"],
                neg_cust_timing4=kwargs["neg_cust_timing4"],
                pos_item_last10_mm=kwargs["pos_item_last10_mm"],
                neg_item_last10_mm=kwargs["neg_item_last10_mm"],
                pos_cust_extra3=kwargs["pos_cust_extra3"],
                neg_cust_extra3=kwargs["neg_cust_extra3"],
                include_due_delta_features=kwargs["include_due_delta_features"],
                use_replenishment_timing_43=kwargs["use_replenishment_timing_43"],
                use_repeat_rich_44=kwargs["use_repeat_rich_44"],
                product_prior_median_gap_days=kwargs["product_prior_median_gap_days"],
                product_prior_std_gap_days=kwargs["product_prior_std_gap_days"],
                fallback_cust_median_gap_days=kwargs["fallback_cust_median_gap_days"],
                fallback_cust_std_gap_days=kwargs["fallback_cust_std_gap_days"],
                pos_sample_weights=kwargs["pos_sample_weights"],
                neg_sample_weights=kwargs["neg_sample_weights"],
                need_aux_60d=kwargs["need_aux_60d"],
                multi_horizon_data=kwargs["multi_horizon_data"],
                span_replenishment_data=kwargs["span_replenishment_data"],
            )
            banner = td_mod._format_gpu_banner(
                on_cuda=True,
                gpu_profile=fake_profile,
                gpu_train_store=st,
                compiled_loss_active=True,
            )
            assert f"gpu_train={store_mode}(" in banner
            assert "GiB," in banner
            assert "s),compile_loss=True)" in banner
            built_stores.append(st)
            return st

        monkeypatch.setattr(td_mod, "try_build_gpu_resident_train_store", _make_cpu_store)
        sync_dir = tmp_path / f"drive_sync_{store_mode}"
        summary = train_deployment_model(
            ds,
            allow_full_data_deployment=True,
            release_id=f"v2_full_test_{store_mode}",
            recipe_name="t2_1",
            out_dir=tmp_path / f"ckpt_{store_mode}",
            checkpoint_sync_dir=sync_dir,
            device="cpu",
            amp=False,
            compile_model=False,
            gpu_resident_data=store_mode,
            epochs_override=7,
            batch_size_override=32,
            save_epochs_override={1: "best_calibrated.pt", 2: "best_discovery.pt", 4: "best_ndcg.pt"},
            stop_after_last_save=True,
            num_workers=2,
            prefetch_batches=2,
            model_cfg_overrides={
                "d_model": 32,
                "num_heads": 4,
                "memory_layers": 1,
                "memory_ffn_dim": 64,
                "mlp_widths": [64, 32],
                "attr_emb_dim": 8,
            },
        )
        assert len(built_stores) == 1
        assert summary["gpu_resident_mode"] == store_mode
        assert summary["epochs"] == 7
        assert summary["executed_epochs"] == 4
        assert len(summary["epoch_history"]) == 4
        # Verify exact 7-epoch cosine trajectory at epoch 4 (not collapsed to eta_min as in a 4-epoch schedule)
        lr_ep1 = summary["epoch_history"][0]["lrs"][-1]
        lr_ep4 = summary["epoch_history"][3]["lrs"][-1]
        expected_ep4_ratio = 0.5 * (1.0 + math.cos(math.pi * 3.0 / 7.0))
        assert lr_ep4 == pytest.approx(1e-5 + (lr_ep1 - 1e-5) * expected_ep4_ratio, rel=1e-4)
        for fname in ("best_calibrated.pt", "best_discovery.pt", "best_ndcg.pt", "deployment_training_summary.json"):
            assert (sync_dir / fname).is_file()

    # 2. Verify PinnedCandRingBuffer.abort() unblocks cleanly when iter_epoch_batches breaks on exception
    ring = PinnedCandRingBuffer(n_slots=2, shape=(2, 4, 3), use_pin_memory=False)
    s0, _ = ring.acquire()
    s1, _ = ring.acquire()
    ring.abort()
    with pytest.raises(RuntimeError, match="aborted"):
        ring.acquire()
    ring.release(s0)
    ring.release(s1)


def test_full_size_t2_1_model_checkpoint_bundle_and_smoke_verify(tmp_path: Path) -> None:
    """Verify full un-shrunk production T2-1 `model_cfg` (d=128, 8 heads, 2 mem layers, [384,192,96] MLP, All-Muon)
    trains, saves, bundles precomputed v_bn, and passes strict live 5-span ESMM smoke verification."""
    fx = _build_synthetic_erp_fixture(tmp_path)
    prepared_root = tmp_path / "deploy_prepared"
    prepare_full_deployment_dataset(
        allow_full_data_deployment=True,
        items_path=fx["items"],
        customers_path=fx["customers"],
        cleaned_csv_path=fx["cleaned"],
        commercial_parquet_path=fx["commercial"],
        interim_root=tmp_path / "deploy_interim",
        prepared_root=prepared_root,
        seed_company_text_parquet=None,
        cutoff_date=None,
        neg_to_pos_ratio=1.0,
        min_pool_size=100,
        seed=42,
        max_workers=1,
        encoder_loader=lambda: _CountingFakeEncoder(),
        bn_static_builder=_fake_bn_static_builder,
    )
    ds = load_full_deployment_dataset(prepared_root, verify_checksums=True)
    ckpt_dir = tmp_path / "ckpt_full_t2_1"
    summary = train_deployment_model(
        ds,
        allow_full_data_deployment=True,
        release_id="v2_full_fullsize",
        recipe_name="t2_1",
        out_dir=ckpt_dir,
        device="cpu",
        amp=False,
        compile_model=False,
        gpu_resident_data="off",
        epochs_override=7,
        batch_size_override=64,
        save_epochs_override={1: "best_ndcg.pt"},
        stop_after_last_save=True,
        num_workers=0,
    )
    assert summary["executed_epochs"] == 1
    assert summary["optimizer_config"]["optimizer"] == "muon"
    assert summary["optimizer_config"]["muon_param_fraction"] > 0.90
    manifest = build_release_bundle(
        release_id="v2_full_fullsize",
        checkpoint_dir=ckpt_dir,
        prepared_root=prepared_root,
        release_root=tmp_path / "release",
        primary_selection="calibrated",
        overwrite=False,
        verify=True,
    )
    assert manifest["smoke_test"]["passed"] is True
    assert manifest["precomputed_v_bn"]["calibrated"]["shape"] == [104, 128]
