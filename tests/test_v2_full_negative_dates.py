"""Unit & integration tests for all-negative date sampling, confident-FP losses, and metrics (`v2_full`)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from recommender.catalogue import RollingCandidatePool
from recommender.experiments.roadmap_v2.dated_baskets import validate_dated_split
from recommender.experiments.roadmap_v2.stage5_base_entity import (
    build_base_name_universe,
    evaluate_base_name_predictions,
)
from recommender.experiments.v2_full.confident_metrics import (
    evaluate_combined_pos_neg_predictions,
    evaluate_confident_predictions,
    fit_oof_platt_calibration,
    fit_oof_probability_blend,
)
from recommender.experiments.v2_full.config import TEST_START_V2, TRAIN_CUTOFF_V2
from recommender.experiments.v2_full.negative_dates import (
    append_item_due_delta_feature,
    build_cust_8_with_due_delta,
    build_mixed_wave2_batch,
    compute_cust_due_delta_norm,
    compute_train_only_gap_priors,
    iter_mixed_pos_neg_indices,
    neg_share_to_ratio,
    sample_negative_date_cases,
)
from recommender.experiments.v2_full.run_v2_full_neg_dates import (
    DEFAULT_NEG_DATES_MODEL_CFG,
    build_optimizer,
    evaluate_existing_checkpoint_on_neg_dates,
    train_and_eval_negative_dates,
)
from recommender.experiments.v2_full.run_v2_full_wave2 import (
    compute_wave2_weighted_separated_losses,
)
from recommender.experiments.v2_full.train_v2_full_baseline import rank_eligible_formulations
from recommender.experiments.v2_full.wave2_utils import WeightedRankerLoss
from recommender.ranker import RankerLoss
from recommender.sequences import PURCHASE_DATE_ORIGIN


def test_weighted_ranker_loss_confident_fp_and_noisy_or():
    torch.manual_seed(7)
    ref = RankerLoss(pos_weight=10.0, listwise_weight=1.0)
    default_loss = WeightedRankerLoss(pos_weight=10.0, listwise_weight=1.0)

    logits = torch.randn(4, 12, requires_grad=True)
    cmask = torch.ones(4, 12, dtype=torch.bool)
    cmask[:, 10:] = False
    targets = torch.zeros(4, 12)
    targets[0, [1, 3]] = 1.0
    targets[1, 2] = 1.0
    # rows 2 & 3 are all-negative dates

    r_ref = ref(logits, targets, candidate_mask=cmask)
    r_def = default_loss(logits, targets, candidate_mask=cmask)
    assert torch.allclose(r_ref["loss"], r_def["loss"], atol=1e-6)
    assert float(r_def["cfp_loss"].item()) == 0.0

    # Confident FP penalty must punish z=+3 (p~0.95) drastically harder than z=-3 (p~0.05) on all-negative rows
    cfp_loss_fn = WeightedRankerLoss(
        pos_weight=1.0,
        listwise_weight=0.0,
        confident_fp_weight=1.0,
        confident_fp_gamma=2.0,
    )
    z_hi = torch.full((1, 10), -6.0)
    z_hi[0, 0] = 3.0  # ONE confident wrong prediction
    z_hi.requires_grad_(True)
    z_lo = torch.full((1, 10), -6.0)
    z_lo[0, 0] = -3.0  # low-confidence negative
    z_lo.requires_grad_(True)
    y_zero = torch.zeros(1, 10)
    m_all = torch.ones(1, 10, dtype=torch.bool)

    out_hi = cfp_loss_fn(z_hi, y_zero, candidate_mask=m_all)
    out_lo = cfp_loss_fn(z_lo, y_zero, candidate_mask=m_all)
    assert float(out_hi["cfp_loss"].item()) > 100.0 * float(out_lo["cfp_loss"].item())

    out_hi["loss"].backward()
    out_lo["loss"].backward()
    assert abs(float(z_hi.grad[0, 0].item())) > 50.0 * abs(float(z_lo.grad[0, 0].item()))

    # Numerical stability at extreme logits +-40 on both positive and negative rows
    z_ext = torch.tensor([[40.0, -40.0, 0.0, -40.0], [40.0, -40.0, 35.0, -40.0]], requires_grad=True)
    y_ext = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    res_ext = cfp_loss_fn(z_ext, y_ext)
    assert torch.isfinite(res_ext["loss"])
    res_ext["loss"].backward()
    assert torch.isfinite(z_ext.grad).all()


def test_separated_losses_include_all_negative_in_both_heads_and_static_parity():
    torch.manual_seed(13)
    b, c = 6, 10
    main_lg = torch.randn(b, c, requires_grad=True)
    unseen_lg = torch.randn(b, c, requires_grad=True)
    allowed = torch.ones(b, c, dtype=torch.bool)
    allowed[:, 8:] = False
    unseen = torch.zeros(b, c, dtype=torch.bool)
    unseen[:, 4:8] = True
    first_obs = torch.tensor([False, False, True, False, False, True])
    is_neg_date = torch.tensor([False, False, False, True, True, True])
    target = torch.zeros(b, c, dtype=torch.bool)
    target[0, 1] = True  # repeat positive
    target[1, 5] = True  # unseen positive
    target[2, 6] = True  # first-obs unseen positive
    # rows 3, 4, 5 are completely negative dates (including row 5 first_obs negative)
    aux60 = torch.zeros(b, c, dtype=torch.bool)
    full_w = torch.zeros(b, dtype=torch.bool)

    loss_fn = WeightedRankerLoss(pos_weight=1.0, listwise_weight=1.0, confident_fp_weight=1.0)

    out_dyn = compute_wave2_weighted_separated_losses(
        main_logits=main_lg,
        main_aux_60d_logits=None,
        gen_unseen_logits=unseen_lg,
        gen_unseen_aux_60d_logits=None,
        allowed_bn=allowed,
        unseen_bn=unseen,
        target_bn=target,
        aux_60d_bn=aux60,
        full_window=full_w,
        first_observed=first_obs,
        main_loss_fn=loss_fn,
        main_aux_loss_fn=loss_fn,
        unseen_next_loss_fn=loss_fn,
        unseen_60d_loss_fn=loss_fn,
        static_shapes=False,
        is_negative_date=is_neg_date,
        include_all_negative_in_unseen=True,
    )
    out_sta = compute_wave2_weighted_separated_losses(
        main_logits=main_lg,
        main_aux_60d_logits=None,
        gen_unseen_logits=unseen_lg,
        gen_unseen_aux_60d_logits=None,
        allowed_bn=allowed,
        unseen_bn=unseen,
        target_bn=target,
        aux_60d_bn=aux60,
        full_window=full_w,
        first_observed=first_obs,
        main_loss_fn=loss_fn,
        main_aux_loss_fn=loss_fn,
        unseen_next_loss_fn=loss_fn,
        unseen_60d_loss_fn=loss_fn,
        static_shapes=True,
        is_negative_date=is_neg_date,
        include_all_negative_in_unseen=True,
    )
    assert torch.allclose(out_dyn["loss"], out_sta["loss"], atol=1e-5)
    assert torch.allclose(out_dyn["main_loss"], out_sta["main_loss"], atol=1e-5)
    assert torch.allclose(out_dyn["option_a_loss"], out_sta["option_a_loss"], atol=1e-5)

    out_dyn["loss"].backward()
    # Both Main Head and Option A Unseen Head receive non-zero gradients on all-negative dates (rows 3, 4, 5)!
    assert main_lg.grad[3:, :8].abs().sum().item() > 0.0
    assert unseen_lg.grad[3:, 4:8].abs().sum().item() > 0.0
    # Masked candidates receive strictly zero gradient
    assert torch.allclose(main_lg.grad[:, 8:], torch.zeros_like(main_lg.grad[:, 8:]))
    assert torch.allclose(unseen_lg.grad[:, :4], torch.zeros_like(unseen_lg.grad[:, :4]))


def test_confident_metrics_monotonicity_uncorrupted_ranking_and_oof_calibration():
    n_pos, n_neg, c = 20, 20, 15
    rng = np.random.default_rng(42)
    allowed = np.ones((n_pos + n_neg, c), dtype=bool)
    allowed[:, 12:] = False
    target = np.zeros((n_pos + n_neg, c), dtype=bool)
    new_target = np.zeros((n_pos + n_neg, c), dtype=bool)
    unseen = np.zeros((n_pos + n_neg, c), dtype=bool)
    unseen[:, 6:12] = True
    for i in range(n_pos):
        target[i, i % 6] = True
        if i % 3 == 0:
            target[i, 6 + (i % 6)] = True
            new_target[i, 6 + (i % 6)] = True
    is_neg = np.array([False] * n_pos + [True] * n_neg, dtype=bool)
    cids = [f"C{i % 10}" for i in range(n_pos + n_neg)]

    # Good calibrated logits vs overconfident-wrong logits (same positive-date ranking order!)
    good_lg = np.where(target, 2.5, -4.5) + rng.normal(0.0, 0.2, size=(n_pos + n_neg, c))
    overconf_lg = good_lg.copy()
    overconf_lg[n_pos:, 0] = 4.0  # confidently wrong (p ~ 0.982) on every negative date!
    overconf_lg[:n_pos, 11] = 2.0  # confidently wrong on positive dates too (below target 2.5)

    m_good = evaluate_confident_predictions(good_lg, target, allowed, is_negative_date=is_neg)
    m_bad = evaluate_confident_predictions(overconf_lg, target, allowed, is_negative_date=is_neg)

    assert m_bad["bce_neg_dates"] > m_good["bce_neg_dates"] * 5.0
    assert m_bad["brier_neg_dates"] > m_good["brier_neg_dates"] * 5.0
    assert m_bad["noisy_or_date_nll_neg_dates"] > m_good["noisy_or_date_nll_neg_dates"] + 2.0
    assert m_bad["neg_date_false_alarm_rate@0.8"] == pytest.approx(1.0)
    assert m_good["neg_date_false_alarm_rate@0.8"] == pytest.approx(0.0)
    assert m_bad["confident_fp_count_neg_dates@0.8"] == n_neg
    assert m_bad["overconfidence_error_15"] > m_good["overconfidence_error_15"]
    assert m_good["date_buy_roc_auc_max_prob"] > 0.99

    # Check replenishment-cycle subset slices & date-level buy vs no-buy classification
    cust_dd = np.array([0.4] * n_pos + [-0.6] * (n_neg // 2) + [0.5] * (n_neg - n_neg // 2), dtype=np.float64)
    item_dd = np.zeros_like(good_lg)
    item_dd[n_pos:, 0] = -0.8  # recently bought (e.g. yesterday with big cycle)
    item_dd[n_pos:, 1] = 0.6   # overdue
    m_slices_bad = evaluate_confident_predictions(
        overconf_lg, target, allowed, is_negative_date=is_neg, cust_due_delta_norm=cust_dd, item_due_delta_norm=item_dd
    )
    assert m_slices_bad["date_buy_accuracy@0.8"] == pytest.approx(0.5)
    assert m_slices_bad["date_no_buy_specificity@0.8"] == pytest.approx(0.0)
    assert m_slices_bad["slices"]["pre_due_neg_dates"]["queries"] == n_neg // 2
    assert m_slices_bad["slices"]["pre_due_neg_dates"]["pred_buy_rate@0.8"] == pytest.approx(1.0)
    assert m_slices_bad["slices"]["recently_bought_neg_items"]["count"] == n_neg
    assert m_slices_bad["slices"]["recently_bought_neg_items"]["cfp_rate@0.8"] == pytest.approx(1.0)

    m_slices_good = evaluate_confident_predictions(
        good_lg, target, allowed, is_negative_date=is_neg, cust_due_delta_norm=cust_dd, item_due_delta_norm=item_dd
    )
    assert m_slices_good["date_buy_accuracy@0.5"] > 0.95
    assert m_slices_good["date_no_buy_specificity@0.5"] == pytest.approx(1.0)
    assert m_slices_good["slices"]["recently_bought_neg_items"]["mean_prob"] < 0.05

    # Combined evaluator must keep positive-date ranking metrics IDENTICAL to positive-only evaluation
    comb = evaluate_combined_pos_neg_predictions(
        torch.from_numpy(good_lg),
        target_bn=torch.from_numpy(target),
        new_target_bn=torch.from_numpy(new_target),
        allowed_bn=torch.from_numpy(allowed),
        customer_ids=cids,
        is_negative_date=torch.from_numpy(is_neg),
    )
    ranked_pos_only = rank_eligible_formulations(
        torch.from_numpy(good_lg[:n_pos]), torch.from_numpy(allowed[:n_pos])
    )
    pos_only_ref = evaluate_base_name_predictions(
        ranked_pos_only,
        torch.from_numpy(target[:n_pos]),
        torch.from_numpy(new_target[:n_pos]),
        cids[:n_pos],
    )
    assert comb["positive_date_ranking"] == pos_only_ref

    # OOF Platt calibration & OOF probability blend reduce NLL on globally shifted overconfident logits
    shifted_lg = good_lg + 3.5
    m_shifted = evaluate_confident_predictions(shifted_lg, target, allowed, is_negative_date=is_neg)
    cal_lg, cal_meta = fit_oof_platt_calibration(
        shifted_lg, target_bn=target, allowed_bn=allowed, customer_ids=cids, n_folds=2
    )
    m_cal = evaluate_confident_predictions(cal_lg, target, allowed, is_negative_date=is_neg)
    assert m_cal["bce_all"] < m_shifted["bce_all"] * 0.5
    assert m_cal["overconfidence_error_15"] < m_shifted["overconfidence_error_15"] * 0.5
    assert cal_meta["customer_grouped_oof"] is True

    blend_lg, blend_meta = fit_oof_probability_blend(
        shifted_lg,
        shifted_lg + 1.0,
        allowed_bn=allowed,
        unseen_bn=unseen,
        target_bn=target,
        customer_ids=cids,
        n_folds=2,
    )
    m_blend = evaluate_confident_predictions(blend_lg, target, allowed, is_negative_date=is_neg)
    assert m_blend["bce_all"] < m_shifted["bce_all"] * 0.5
    assert "a_repeat" in blend_meta["deployment_full_fit"]
    assert "a_unseen" in blend_meta["deployment_full_fit"]


def test_due_delta_features_negative_when_bought_yesterday_big_cycle():
    # Row 0: bought yesterday (1 day ago), multi-order customer with median gap = 45d -> strongly negative (< 0)
    # Row 1: bought 30 days ago, multi-order customer with median gap = 30d -> 0.0
    # Row 2: bought 60 days ago, multi-order customer with median gap = 30d -> strongly positive (> 0)
    # Row 3: single-order customer (only 1 distinct prior day!) bought 10d ago -> uses train fallback 50d -> negative!
    # Row 4: first-observed (no history) -> 0.0
    pred_days = torch.tensor([100.0, 100.0, 100.0, 100.0, 100.0])
    seq_dates = torch.zeros(5, 4)
    attn_mask = torch.zeros(5, 4, dtype=torch.long)
    # Row 0: 2 distinct prior days (54, 99) -> multi-order
    seq_dates[0, :2] = torch.tensor([54.0, 99.0]) / 365.25
    attn_mask[0, :2] = 1
    # Row 1: 2 distinct prior days (40, 70) -> multi-order
    seq_dates[1, :2] = torch.tensor([40.0, 70.0]) / 365.25
    attn_mask[1, :2] = 1
    # Row 2: 2 distinct prior days (10, 40) -> multi-order
    seq_dates[2, :2] = torch.tensor([10.0, 40.0]) / 365.25
    attn_mask[2, :2] = 1
    # Row 3: only 1 distinct prior day (90) -> falls back to train-only global median (50d)
    seq_dates[3, 0] = 90.0 / 365.25
    attn_mask[3, 0] = 1
    med_gaps = torch.tensor([45.0, 30.0, 30.0, 30.0, 30.0])

    cdd = compute_cust_due_delta_norm(
        pred_days, seq_dates, attn_mask, med_gaps, fallback_cust_median_gap_days=50.0
    )
    assert float(cdd[0].item()) < -0.70
    assert abs(float(cdd[1].item())) < 1e-5
    assert float(cdd[2].item()) > 0.70
    assert float(cdd[3].item()) == pytest.approx(math.tanh((10.0 - 50.0) / 50.0), rel=1e-5)
    assert float(cdd[4].item()) == 0.0

    tab11 = torch.rand(5, 11)
    cust8 = build_cust_8_with_due_delta(
        tab11, pred_days, seq_dates, attn_mask, med_gaps, fallback_cust_median_gap_days=50.0
    )
    assert cust8.shape == (5, 8)
    assert torch.allclose(cust8[:, 7], cdd)

    # Item-level due delta:
    #   item 0: bought >=2x (urgency=(1/45)/5) -> personal cycle -0.75
    #   item 1: bought ONCE (urgency=0) 10d ago -> uses cross-customer train product prior (60d!) -> tanh((10-60)/60)
    #   item 2: unseen -> 0.0
    c42 = np.zeros((1, 3, 42), dtype=np.float32)
    c42[0, 0, 0] = 1.0
    c42[0, 0, 3] = math.log1p(1.0) / math.log1p(365.0)
    c42[0, 0, 4] = (1.0 / 45.0) / 5.0
    c42[0, 1, 0] = 1.0
    c42[0, 1, 3] = math.log1p(10.0) / math.log1p(365.0)
    c42[0, 1, 4] = 0.0
    prod_priors = np.array([20.0, 60.0, 30.0], dtype=np.float32)
    c43 = append_item_due_delta_feature(c42, np.array([15.0]), product_prior_median_gap_days=prod_priors)
    assert c43.shape == (1, 3, 43)
    assert float(c43[0, 0, 42]) < -0.70
    assert float(c43[0, 1, 42]) == pytest.approx(math.tanh((10.0 - 60.0) / 60.0), abs=1e-3)
    assert float(c43[0, 2, 42]) == 0.0

    # Verify compute_train_only_gap_priors strictly ignores >= TRAIN_CUTOFF_V2 and computes product + cat fallbacks
    rows = []
    # P0 (oil 0, CAT1): 3 customers each repeat every 40 days strictly < TRAIN_CUTOFF_V2
    for c_i in range(3):
        rows.append({"customer_id": f"C{c_i}", "purchase_date": pd.Timestamp("2025-06-01"), "product_id": "P0", "quantity": 1.0})
        rows.append({"customer_id": f"C{c_i}", "purchase_date": pd.Timestamp("2025-07-11"), "product_id": "P0", "quantity": 1.0})
    # P1 (oil 1, CAT1): only 1 purchase in train -> falls back to CAT1 median (40d)
    rows.append({"customer_id": "C0", "purchase_date": pd.Timestamp("2025-06-05"), "product_id": "P1", "quantity": 1.0})
    # Val-date purchase with huge 300d gap that MUST be ignored (< TRAIN_CUTOFF_V2)
    rows.append({"customer_id": "C0", "purchase_date": pd.Timestamp("2026-05-01"), "product_id": "P0", "quantity": 1.0})
    dev_p = pd.DataFrame(rows)
    cat_df = pd.DataFrame(
        {
            "product_id": ["P0", "P1"],
            "base_name": ["oil 0", "oil 1"],
            "product_category": ["CAT1", "CAT1"],
            "item_type": ["ТОВАР", "ТОВАР"],
        }
    )
    univ = build_base_name_universe(["P0", "P1"], cat_df, dev_p, train_cutoff=TRAIN_CUTOFF_V2)
    priors = compute_train_only_gap_priors(dev_p, univ, cat_df, train_cutoff=TRAIN_CUTOFF_V2, min_observations=3)
    assert priors["product_median_gap_days"][univ["bn_to_idx"]["oil 0"]] == pytest.approx(40.0)
    assert priors["product_median_gap_days"][univ["bn_to_idx"]["oil 1"]] == pytest.approx(40.0)
    assert priors["stats"]["products_direct_prior"] == 1
    assert priors["stats"]["products_category_fallback"] == 1


def test_negative_date_sampling_strict_invariants():
    # Build synthetic purchases across 2025-05 .. 2026-06 (< TEST_START_V2):
    # Open trading days every day, while each customer buys every 25 days (big cycle)
    pids = [f"P{i}" for i in range(6)]
    rows = []
    seed_day = pd.Timestamp("2025-05-01")
    for i, pid in enumerate(pids):
        rows.append(
            {"customer_id": f"C{i % 3}", "purchase_date": seed_day + pd.Timedelta(days=i), "product_id": pid, "quantity": 2.0}
        )
    # 20 customers buying on staggered 25-day cycles so every calendar day is an open trading day
    cur = pd.Timestamp("2025-06-01")
    step = 0
    while cur < pd.Timestamp("2026-06-25"):
        cid = f"C{step % 25}"
        pid = pids[step % len(pids)]
        rows.append({"customer_id": cid, "purchase_date": cur, "product_id": pid, "quantity": 3.0})
        cur += pd.Timedelta(days=1)
        step += 1

    purchases = pd.DataFrame(rows)
    purchases["item_type"] = "ТОВАР"
    purchases["transaction_type"] = "ПРОДАЖА"
    catalogue = pd.DataFrame(
        {
            "product_id": pids,
            "product_name": [f"Oil {i} 4L" for i in range(6)],
            "base_name": [f"oil {i}" for i in range(6)],
            "product_category": ["CAT1"] * 6,
            "product_subcategory": ["SUB1"] * 6,
            "business_line": ["BL1"] * 6,
            "item_type": ["ТОВАР"] * 6,
            "is_blocked": [False] * 6,
        }
    )

    universe = build_base_name_universe(pids, catalogue, purchases, train_cutoff=TRAIN_CUTOFF_V2)
    pool = RollingCandidatePool(catalogue, purchases)
    dummy_pos = {
        "train": [type("B", (), {"customer": f"C{i % 25}"})() for i in range(30)],
        "val": [type("B", (), {"customer": f"C{i % 25}"})() for i in range(20)],
    }
    neg_cases, stats = sample_negative_date_cases(
        purchases,
        pids,
        universe,
        pool,
        positive_cases=dummy_pos,
        train_cutoff=TRAIN_CUTOFF_V2,
        test_start=TEST_START_V2,
        neg_to_pos_ratio=1.0,
        pre_due_negative_fraction=0.5,
        min_days_after_prev_purchase=1,
        min_days_before_next_purchase=3,
        min_gap_fraction_before_next=0.2,
        min_pool_size=4,
        seed=42,
    )
    assert stats["train"]["sampled_total"] == 30
    assert stats["val"]["sampled_total"] == 20
    assert stats["train"]["pre_due_just_bought_1_3d"] > 0
    assert stats["val"]["pre_due_just_bought_1_3d"] > 0
    assert stats["train"]["pre_due_approaching_08"] > 0
    assert stats["val"]["pre_due_approaching_08"] > 0

    # Check every single invariant: strictly after first order, never on a real buy date, and far before next buy!
    actual_buy_pairs = set(zip(purchases["customer_id"], purchases["purchase_date"]))
    by_cust_dates = {
        cid: sorted(grp["purchase_date"].unique()) for cid, grp in purchases.groupby("customer_id")
    }
    trading_dates = set(purchases["purchase_date"].unique())
    for split, cases in neg_cases.items():
        seen_keys = set()
        for case in cases:
            assert not case.first  # strictly AFTER first user order
            assert (case.customer, case.date) not in actual_buy_pairs
            assert case.date in trading_dates
            assert (case.customer, case.date) not in seen_keys
            seen_keys.add((case.customer, case.date))
            assert not bool(case.target.any())
            assert not bool(case.new.any())
            assert int(case.allowed.sum()) >= 4
            assert not bool((case.unseen & ~case.allowed).any())
            c_dates = by_cust_dates[case.customer]
            assert case.date > c_dates[0]
            next_buys = [d for d in c_dates if d >= case.date]
            if next_buys:
                assert (next_buys[0] - case.date).days >= 3
            if split == "train":
                assert case.date < TRAIN_CUTOFF_V2
            else:
                assert TRAIN_CUTOFF_V2 <= case.date < TEST_START_V2

    # Verify exact 50% and 30% generated-order shares allocated evenly across train, val, AND authorized test
    assert neg_share_to_ratio(0.50) == pytest.approx(1.0)
    assert neg_share_to_ratio(0.30) == pytest.approx(3.0 / 7.0)
    with pytest.raises(ValueError, match="neg_order_share"):
        neg_share_to_ratio(1.0)

    # Extend synthetic timeline into held-out test (>= TEST_START_V2) to verify uniform 50% & 30% split allocation
    test_rows = []
    t_cur = TEST_START_V2 + pd.Timedelta(days=1)
    t_step = 0
    while t_cur < TEST_START_V2 + pd.Timedelta(days=100):
        test_rows.append(
            {
                "customer_id": f"C{t_step % 25}",
                "purchase_date": t_cur,
                "product_id": pids[t_step % len(pids)],
                "quantity": 2.0,
                "item_type": "ТОВАР",
                "transaction_type": "ПРОДАЖА",
            }
        )
        t_cur += pd.Timedelta(days=1)
        t_step += 1
    full_with_test = pd.concat([purchases, pd.DataFrame(test_rows)], ignore_index=True)
    dummy_pos_3 = {
        "train": [type("B", (), {"customer": f"C{i % 25}"})() for i in range(70)],
        "val": [type("B", (), {"customer": f"C{i % 25}"})() for i in range(35)],
        "test": [type("B", (), {"customer": f"C{i % 25}"})() for i in range(35)],
    }
    for share, exp_tr, exp_va, exp_te in ((0.50, 70, 35, 35), (0.30, 30, 15, 15)):
        nc3, st3 = sample_negative_date_cases(
            full_with_test,
            pids,
            universe,
            pool,
            positive_cases=dummy_pos_3,
            train_cutoff=TRAIN_CUTOFF_V2,
            test_start=TEST_START_V2,
            neg_order_share=share,
            pre_due_negative_fraction=0.5,
            min_pool_size=4,
            allow_heldout_test=True,
            seed=42,
        )
        assert len(nc3["train"]) == exp_tr
        assert len(nc3["val"]) == exp_va
        assert len(nc3["test"]) == exp_te
        assert st3["train"]["actual_neg_share"] == pytest.approx(share, abs=1e-6)
        assert st3["val"]["actual_neg_share"] == pytest.approx(share, abs=1e-6)
        assert st3["test"]["actual_neg_share"] == pytest.approx(share, abs=1e-6)
        assert all(c.date >= TEST_START_V2 for c in nc3["test"])

    # Leak guard: any held-out test row (>= TEST_START_V2) must fail loudly unless allow_heldout_test=True
    leaked = pd.concat(
        [
            purchases,
            pd.DataFrame(
                [
                    {
                        "customer_id": "C0",
                        "purchase_date": TEST_START_V2,
                        "product_id": "P0",
                        "quantity": 1.0,
                        "item_type": "ТОВАР",
                        "transaction_type": "ПРОДАЖА",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="strictly <"):
        sample_negative_date_cases(
            leaked, pids, universe, pool, positive_cases=dummy_pos, min_pool_size=4
        )


def _make_synthetic_split(
    *,
    n_rows: int,
    n_bn: int,
    n_train_bn: int,
    seq_len: int,
    base_day: int,
    is_neg: bool,
    seed: int,
):
    rng = np.random.default_rng(seed)
    cids = [f"C{i % 8}" for i in range(n_rows)]
    days = torch.tensor([base_day + (i // 8) * 3 + (1 if is_neg else 0) for i in range(n_rows)], dtype=torch.float32)
    first = torch.zeros(n_rows, dtype=torch.bool)
    if not is_neg:
        first[:2] = True
    allowed = torch.zeros(n_rows, n_bn, dtype=torch.bool)
    allowed[:, :n_train_bn] = True
    unseen = torch.zeros(n_rows, n_bn, dtype=torch.bool)
    unseen[:, n_train_bn // 2 : n_train_bn] = True
    unseen[first] = allowed[first]
    target = torch.zeros(n_rows, n_bn, dtype=torch.bool)
    new_target = torch.zeros(n_rows, n_bn, dtype=torch.bool)
    if not is_neg:
        for i in range(n_rows):
            if first[i]:
                target[i, n_train_bn // 2] = True
                new_target[i, n_train_bn // 2] = True
            else:
                target[i, i % (n_train_bn // 2)] = True
                if i % 2 == 0:
                    u_idx = n_train_bn // 2 + (i % (n_train_bn - n_train_bn // 2))
                    target[i, u_idx] = True
                    new_target[i, u_idx] = True

    attn_mask = torch.zeros(n_rows, seq_len, dtype=torch.long)
    seq_pids = torch.zeros(n_rows, seq_len, dtype=torch.long)
    seq_dates = torch.zeros(n_rows, seq_len, dtype=torch.float32)
    for i in range(n_rows):
        if not first[i]:
            attn_mask[i, :4] = 1
            seq_pids[i, :4] = torch.arange(1, 5)
            seq_dates[i, :4] = (days[i] - torch.tensor([40.0, 30.0, 20.0, 10.0])) / 365.25

    meta = {
        "customer_ids": cids,
        "prediction_days": days,
        "first_observed": first,
        "is_negative_date": torch.full((n_rows,), is_neg, dtype=torch.bool),
        "target_bn": target,
        "new_target_bn": new_target,
        "allowed_bn": allowed,
        "unseen_bn": unseen,
        "tabular_features": torch.rand(n_rows, 11),
        "familiarity_bn": torch.zeros(n_rows, n_bn, 4),
        "text_embedding": torch.randn(n_rows, 32),
        "city_id": torch.randint(0, 4, (n_rows,)),
        "region_id": torch.randint(0, 4, (n_rows,)),
        "industry_id": torch.randint(0, 4, (n_rows,)),
        "sequence": torch.rand(n_rows, seq_len, 9),
        "attention_mask": attn_mask,
        "seq_product_ids": seq_pids,
        "seq_purchase_dates": seq_dates,
        "cust_median_gap_days": torch.full((n_rows,), 30.0, dtype=torch.float32),
        "aux_60d_bn": target.clone(),
        "full_window": torch.ones(n_rows, dtype=torch.bool),
    }
    cand38 = rng.random((n_rows, n_bn, 38)).astype(np.float16)
    extra5 = rng.random((n_rows, n_bn, 5)).astype(np.float16)
    return meta, cand38, extra5


def test_end_to_end_negative_dates_train_and_eval_smoke(tmp_path: Path):
    n_bn, n_train_bn, seq_len = 12, 10, 8
    tr_base = int((pd.Timestamp("2025-10-01") - PURCHASE_DATE_ORIGIN).days)
    va_base = int((pd.Timestamp("2026-03-01") - PURCHASE_DATE_ORIGIN).days)

    tr_pos, tr_pos_c38, tr_pos_e5 = _make_synthetic_split(
        n_rows=16, n_bn=n_bn, n_train_bn=n_train_bn, seq_len=seq_len, base_day=tr_base, is_neg=False, seed=1
    )
    tr_neg, tr_neg_c38, tr_neg_e5 = _make_synthetic_split(
        n_rows=16, n_bn=n_bn, n_train_bn=n_train_bn, seq_len=seq_len, base_day=tr_base, is_neg=True, seed=2
    )
    va_pos, va_pos_c38, va_pos_e5 = _make_synthetic_split(
        n_rows=16, n_bn=n_bn, n_train_bn=n_train_bn, seq_len=seq_len, base_day=va_base, is_neg=False, seed=3
    )
    va_neg, va_neg_c38, va_neg_e5 = _make_synthetic_split(
        n_rows=16, n_bn=n_bn, n_train_bn=n_train_bn, seq_len=seq_len, base_day=va_base, is_neg=True, seed=4
    )
    validate_dated_split(tr_pos, "train", train_cutoff=TRAIN_CUTOFF_V2, test_start=TEST_START_V2)
    validate_dated_split(tr_neg, "train", train_cutoff=TRAIN_CUTOFF_V2, test_start=TEST_START_V2)
    validate_dated_split(va_pos, "val", train_cutoff=TRAIN_CUTOFF_V2, test_start=TEST_START_V2)
    validate_dated_split(va_neg, "val", train_cutoff=TRAIN_CUTOFF_V2, test_start=TEST_START_V2)

    # Check mixed batch iterator covers all positive + negative rows
    gen = torch.Generator().manual_seed(0)
    batches = list(iter_mixed_pos_neg_indices(16, 16, 10, gen))
    assert sorted(np.concatenate(batches).tolist()) == list(range(32))
    inp, meta_b = build_mixed_wave2_batch(
        global_indices=batches[0],
        pos_meta=tr_pos,
        neg_meta=tr_neg,
        pos_cand38_mm=tr_pos_c38,
        pos_extra5_mm=tr_pos_e5,
        neg_cand38_mm=tr_neg_c38,
        neg_extra5_mm=tr_neg_e5,
        dev=torch.device("cpu"),
    )
    assert inp["candidate_features"].shape == (10, n_bn, 43)
    assert inp["customer_features"].shape == (10, 11)
    assert meta_b["is_negative_date"].shape == (10,)

    attr_vocabs = {
        "category": {"A": 1, "B": 2},
        "subcategory": {"S1": 1},
        "business_line": {"L1": 1},
        "tier": {"T1": 1},
        "unit": {"U1": 1},
        "country_of_origin": {"C1": 1},
    }
    shared_meta = {
        "universe": {"num_base_names": n_bn, "trained_base_names": n_train_bn, "base_names": [f"b{i}" for i in range(n_bn)]},
        "vocabs": {"city_vocab": {"c1": 1, "c2": 2, "c3": 3}, "region_vocab": {"r1": 1, "r2": 2, "r3": 3}, "industry_vocab": {"i1": 1, "i2": 2, "i3": 3}},
        "enrichment": {"product_vocabs": {k: {**v, "<NONE>": 0} for k, v in attr_vocabs.items()}},
        "prod_inputs": {
            "text_embedding": torch.randn(n_bn, 32),
            "demand_features": torch.rand(n_bn, 12),
            "attr_ids": {k: torch.zeros(n_bn, dtype=torch.long) for k in attr_vocabs},
        },
    }
    tiny_cfg = {
        **DEFAULT_NEG_DATES_MODEL_CFG,
        "d_model": 32,
        "num_heads": 4,
        "memory_layers": 1,
        "memory_ffn_dim": 64,
        "mlp_widths": (64, 32),
        "seq_len": seq_len,
    }
    # Patch text_dim=32 by monkeypatching Wave2BE2ERanker default? No, pass text_dim via test model helper:
    # Actually Wave2BE2ERanker defaults text_dim=1024, so use 1024D text embeddings for full parity!
    for m in (tr_pos, tr_neg, va_pos, va_neg):
        m["text_embedding"] = torch.randn(len(m["customer_ids"]), 1024)
    shared_meta["prod_inputs"]["text_embedding"] = torch.randn(n_bn, 1024)

    out_dir = tmp_path / "neg_run"
    summary = train_and_eval_negative_dates(
        run_name="smoke_neg",
        shared_meta=shared_meta,
        tr_pos_meta=tr_pos,
        va_pos_meta=va_pos,
        neg_tr_meta=tr_neg,
        neg_va_meta=va_neg,
        tr_pos_cand38_mm=tr_pos_c38,
        va_pos_cand38_mm=va_pos_c38,
        tr_pos_extra5_mm=tr_pos_e5,
        va_pos_extra5_mm=va_pos_e5,
        neg_tr_cand38_mm=tr_neg_c38,
        neg_va_cand38_mm=va_neg_c38,
        neg_tr_extra5_mm=tr_neg_e5,
        neg_va_extra5_mm=va_neg_e5,
        model_cfg=tiny_cfg,
        out_dir=out_dir,
        seed=42,
        epochs=2,
        batch_size=8,
        pos_weight=1.0,
        confident_fp_weight=1.0,
        dev=torch.device("cpu"),
    )
    assert (out_dir / "best_calibrated.pt").is_file()
    assert (out_dir / "best_ndcg.pt").is_file()
    assert (out_dir / "best_discovery.pt").is_file()
    assert (out_dir / "result.json").is_file()
    assert len(summary["epoch_history"]) == 2
    assert summary["device"] == "cpu"
    assert 0 < summary["final_evaluation_seconds"] < summary["training_seconds"]
    for epoch in summary["epoch_history"]:
        assert epoch["train_rows"] == 32
        assert epoch["optimizer_steps"] == 4
        assert epoch["cuda_train_peak_bytes"] is None
        timings = epoch["timings"]
        phases = (
            timings["train_seconds"],
            timings["validation_forward_seconds"],
            timings["validation_metrics_and_checkpoint_seconds"],
        )
        assert all(seconds > 0 for seconds in phases)
        assert sum(phases) == pytest.approx(timings["epoch_seconds"])

    cal_sel = summary["selections"]["calibrated"]
    assert "positive_only_benchmark" in cal_sel
    pb = cal_sel["positive_only_benchmark"]
    assert pb["queries"] == 16
    assert pb["generated_negative_dates_included"] == 0
    assert "oof_ranking_affine" in pb
    assert pb["oof_ranking_affine"]["bn_metrics"]["queries"] == 16
    assert pb["oof_ranking_affine"]["probabilistic_metrics"]["negative_dates"] == 0
    assert pb["oof_ranking_affine"]["delta_vs_v2_full_reference"] is not None
    assert "vs_primary_cal_discovery" in pb["oof_ranking_affine"]["delta_vs_v2_full_reference"]

    assert "raw_combined" in cal_sel
    assert "oof_prob_calibrated" in cal_sel
    assert "oof_ranking_affine" in cal_sel
    cm = cal_sel["oof_prob_calibrated"]["confident_prediction_metrics"]
    assert cm["positive_dates"] == 16
    assert cm["negative_dates"] == 16
    assert math.isfinite(cm["bce_neg_dates"])
    assert math.isfinite(cm["noisy_or_date_nll_neg_dates"])
    assert cm["item_pr_auc"] is not None
    assert "slices" in cm and "pre_due_neg_dates" in cm["slices"]
    assert "recently_bought_neg_items" in cm["slices"]
    assert "date_buy_accuracy@0.5" in cm
    assert "date_no_buy_specificity@0.5" in cm

    # Verify SGDM optimizer builder and smoke training
    p_dummy = [torch.nn.Parameter(torch.zeros(4))]
    opt_sgdm, cfg_sgdm = build_optimizer(p_dummy, optimizer_name="sgdm", lr=0.02, momentum=0.9, nesterov=True)
    assert isinstance(opt_sgdm, torch.optim.SGD)
    assert cfg_sgdm == {"optimizer": "sgdm", "lr": 0.02, "momentum": 0.9, "weight_decay": 1e-4, "nesterov": True}
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        build_optimizer(p_dummy, optimizer_name="rmsprop")

    sgdm_summary = train_and_eval_negative_dates(
        run_name="smoke_sgdm",
        shared_meta=shared_meta,
        tr_pos_meta=tr_pos,
        va_pos_meta=va_pos,
        neg_tr_meta=tr_neg,
        neg_va_meta=va_neg,
        tr_pos_cand38_mm=tr_pos_c38,
        va_pos_cand38_mm=va_pos_c38,
        tr_pos_extra5_mm=tr_pos_e5,
        va_pos_extra5_mm=va_pos_e5,
        neg_tr_cand38_mm=tr_neg_c38,
        neg_va_cand38_mm=va_neg_c38,
        neg_tr_extra5_mm=tr_neg_e5,
        neg_va_extra5_mm=va_neg_e5,
        model_cfg=tiny_cfg,
        out_dir=tmp_path / "neg_run_sgdm",
        seed=42,
        epochs=1,
        batch_size=8,
        optimizer_name="sgdm",
        lr=0.01,
        momentum=0.9,
        dev=torch.device("cpu"),
    )
    assert sgdm_summary["optimizer_config"]["optimizer"] == "sgdm"
    assert (tmp_path / "neg_run_sgdm" / "best_calibrated.pt").is_file()

    # Verify standalone checkpoint evaluation helper replays identically
    eval_report = evaluate_existing_checkpoint_on_neg_dates(
        out_dir / "best_calibrated.pt",
        shared_meta=shared_meta,
        va_pos_meta=va_pos,
        neg_va_meta=va_neg,
        va_pos_cand38_mm=va_pos_c38,
        va_pos_extra5_mm=va_pos_e5,
        neg_va_cand38_mm=va_neg_c38,
        neg_va_extra5_mm=va_neg_e5,
        model_cfg=tiny_cfg,
        dev=torch.device("cpu"),
        batch_size=8,
        out_path=tmp_path / "eval_report.json",
    )
    assert (tmp_path / "eval_report.json").is_file()
    assert (
        eval_report["evaluation"]["raw_combined"]["confident_prediction_metrics"]["bce_all"]
        == pytest.approx(cal_sel["raw_combined"]["confident_prediction_metrics"]["bce_all"], rel=1e-6)
    )
    assert eval_report["neg_order_share"] == pytest.approx(0.5)

    # Verify standalone checkpoint evaluation auto-detects legacy 42D/7D reference checkpoints (no model_cfg key!)
    from recommender.experiments.v2_full.run_v2_full_neg_dates import _make_wave2_model
    from recommender.experiments.v2_full.wave2b_models import strip_wave2b_training_aux

    legacy_cfg = {
        **tiny_cfg,
        "include_due_delta_features": False,
        "num_candidate_features": 42,
        "num_customer_features": 7,
        "num_pairwise_bias_features": 42,
    }
    legacy_model = _make_wave2_model(shared_meta, legacy_cfg, training_aux=False, seed=42, dev=torch.device("cpu"))
    legacy_ckpt_path = tmp_path / "legacy_ref_best_discovery.pt"
    torch.save(
        {
            "epoch": 8,
            "model_state_dict": strip_wave2b_training_aux(legacy_model.state_dict()),
        },
        legacy_ckpt_path,
    )
    legacy_eval = evaluate_existing_checkpoint_on_neg_dates(
        legacy_ckpt_path,
        shared_meta=shared_meta,
        va_pos_meta=va_pos,
        neg_va_meta=va_neg,
        va_pos_cand38_mm=va_pos_c38,
        va_pos_extra5_mm=va_pos_e5,
        neg_va_cand38_mm=va_neg_c38,
        neg_va_extra5_mm=va_neg_e5,
        model_cfg=tiny_cfg,  # passes new 43D/8D defaults — helper must auto-detect 42D/7D!
        neg_manifest={"neg_order_share": 0.30},
        dev=torch.device("cpu"),
        batch_size=8,
        out_path=tmp_path / "legacy_ref_eval.json",
    )
    assert (tmp_path / "legacy_ref_eval.json").is_file()
    assert legacy_eval["inferred_feature_dims"]["num_candidate_features"] == 42
    assert legacy_eval["inferred_feature_dims"]["num_customer_features"] == 7
    assert legacy_eval["inferred_feature_dims"]["memory_layers"] == 1
    assert legacy_eval["inferred_feature_dims"]["d_model"] == 32
    assert legacy_eval["neg_order_share"] == pytest.approx(0.5)  # realized val share (16 / 32), never stale label
    assert "positive_only_benchmark" in legacy_eval["evaluation"]
    assert "oof_prob_calibrated" in legacy_eval["evaluation"]
    assert "recently_bought_neg_items" in legacy_eval["evaluation"]["raw_combined"]["confident_prediction_metrics"]["slices"]


def test_robust_gap_std_volume_timing_and_correlation_audit(tmp_path: Path):
    from recommender.experiments.v2_full.replenishment_timing import (
        CAND_43_TIMING_FEATURE_NAMES,
        assemble_cand_43_timing,
        audit_feature_matrix_correlations,
        compute_replenishment_timing_arrays,
        compute_train_only_replenishment_priors,
        robust_gap_std,
    )

    # 1. Verify outlier-resistant robust_gap_std
    assert robust_gap_std([28, 30, 31, 29, 32], fallback_std=15.0) == pytest.approx(3.0)
    # Single 120-day shutdown outlier must NOT blow up sigma!
    assert robust_gap_std([28, 30, 31, 29, 120], fallback_std=15.0) == pytest.approx(3.0)
    # Genuinely erratic buyer keeps real variance
    assert robust_gap_std([5, 18, 30, 45, 65], fallback_std=15.0) > 15.0
    # Fewer than 2 gaps falls back to prior
    assert robust_gap_std([30], fallback_std=12.0) == pytest.approx(12.0)

    # 2. Verify canonical-volume quantity adjustment + strict < as_of_date causality
    # Customer C0 buys Oil 0 every 30 days: 100L (5x20L) on days 0, 30, 60, then stocks up 200L (10x20L) on day 90.
    base = pd.Timestamp("2025-01-01")
    rows = [
        {"customer_id": "C0", "purchase_date": base + pd.Timedelta(days=0), "product_id": "P0", "quantity": 5.0},
        {"customer_id": "C0", "purchase_date": base + pd.Timedelta(days=30), "product_id": "P0", "quantity": 5.0},
        {"customer_id": "C0", "purchase_date": base + pd.Timedelta(days=60), "product_id": "P0", "quantity": 5.0},
        {"customer_id": "C0", "purchase_date": base + pd.Timedelta(days=90), "product_id": "P0", "quantity": 10.0},
    ]
    dev_p = pd.DataFrame(rows)
    cat_df = pd.DataFrame(
        {
            "product_id": ["P0", "P1"],
            "product_name": ["Synthetic Oil 20L", "Other Oil 4L"],
            "base_name": ["synthetic oil", "other oil"],
            "product_category": ["CAT1", "CAT1"],
            "item_type": ["ТОВАР", "ТОВАР"],
        }
    )
    univ = build_base_name_universe(["P0", "P1"], cat_df, dev_p, train_cutoff=TRAIN_CUTOFF_V2)
    priors = compute_train_only_replenishment_priors(dev_p, univ, cat_df, train_cutoff=TRAIN_CUTOFF_V2, min_observations=2)
    assert priors["product_median_gap_days"][univ["bn_to_idx"]["synthetic oil"]] == pytest.approx(30.0)
    assert priors["product_std_gap_days"][univ["bn_to_idx"]["synthetic oil"]] == pytest.approx(3.0)

    q_day_120 = int((base + pd.Timedelta(days=120) - PURCHASE_DATE_ORIGIN).days)
    q_day_150 = int((base + pd.Timedelta(days=150) - PURCHASE_DATE_ORIGIN).days)
    splits = {
        "val": {
            "customer_ids": ["C0", "C0"],
            "prediction_days": torch.tensor([q_day_120, q_day_150], dtype=torch.float32),
        }
    }
    it2_path = tmp_path / "val_it2.npy"
    cu4_dict = compute_replenishment_timing_arrays(
        dev_purchases=dev_p,
        catalogue=cat_df,
        universe=univ,
        priors=priors,
        splits=splits,
        item_out_paths={"val": it2_path},
        test_start=TEST_START_V2,
    )
    it2 = np.load(it2_path)
    p0_idx = univ["bn_to_idx"]["synthetic oil"]
    p1_idx = univ["bn_to_idx"]["other oil"]
    # At day 120 (30d after 200L stock-up vs prior avg 100L -> vol_ratio = 2.0 -> qty_expected_gap = 60d):
    # item_qty_due_z_norm (col 0) is strongly NEGATIVE (still 30d pre-due due to 200L stock-up!),
    # while time-based item_cycle_peak (col 1) is ~1.0 (on time for calendar 30d cadence).
    assert float(it2[0, p0_idx, 0]) < -0.95
    assert float(it2[0, p0_idx, 1]) == pytest.approx(1.0, abs=1e-2)
    # At day 150 (60d after 200L stock-up): qty_expected_gap == 60d -> item_qty_due_z_norm ~ 0.0,
    # while calendar time peak decayed near 0.
    assert float(it2[1, p0_idx, 0]) == pytest.approx(0.0, abs=1e-2)
    assert float(it2[1, p0_idx, 1]) < 0.01
    # Unseen item P1 stays strictly 0.0 across both timing features
    assert np.allclose(it2[:, p1_idx, :], 0.0)
    # Customer timing: day 120 is right on 30d cycle (peak ~1.0), day 150 is +10 sigma overdue (peak ~0)
    assert float(cu4_dict["val"][0, 1]) == pytest.approx(1.0, abs=1e-2)
    assert float(cu4_dict["val"][1, 1]) < 0.01

    # Verify assemble_cand_43_timing replaces col 4 (`base_sku_urgency`) and preserves cols 5..41 verbatim
    c42 = np.random.default_rng(0).random((2, 2, 42)).astype(np.float32)
    c43 = assemble_cand_43_timing(c42, it2)
    assert c43.shape == (2, 2, 43)
    assert CAND_43_TIMING_FEATURE_NAMES[4] == "item_qty_due_z_norm"
    assert CAND_43_TIMING_FEATURE_NAMES[42] == "item_cycle_peak"
    assert np.allclose(c43[..., 5:42], c42[..., 5:42])
    assert np.allclose(c43[..., 4], it2[..., 0].astype(np.float32))
    assert np.allclose(c43[..., 42], it2[..., 1].astype(np.float32))

    # 3. Verify programmatic correlation & univariate ROC-AUC audit
    rng = np.random.default_rng(7)
    y_bin = np.array([0] * 100 + [1] * 100, dtype=np.int32)
    strong = y_bin.astype(np.float64) + rng.normal(0.0, 0.3, size=200)
    dup_strong = strong * 2.0 + rng.normal(0.0, 0.05, size=200)
    noise = rng.normal(0.0, 1.0, size=200)
    audit = audit_feature_matrix_correlations(
        {"strong": strong, "dup_strong": dup_strong, "noise": noise},
        y_bin,
        groups=[f"C{i % 20}" for i in range(200)],
        feature_sets={"noise_only": ["noise"], "strong_only": ["strong"]},
        collinearity_threshold=0.80,
    )
    assert audit["per_feature"][0]["feature"] in ("strong", "dup_strong")
    assert audit["per_feature"][0]["roc_auc_best_dir"] > 0.95
    assert any(
        {p["feature_a"], p["feature_b"]} == {"strong", "dup_strong"} and p["pearson_r"] > 0.95
        for p in audit["high_collinearity_pairs"]
    )
    assert audit["grouped_logistic_cv"]["strong_only"]["oof_roc_auc"] > (
        audit["grouped_logistic_cv"]["noise_only"]["oof_roc_auc"] + 0.3
    )


def test_audit_regressions_isolation_noisy_or_priors_calendar_and_loader(tmp_path: Path):
    """Regression suite locking down every Critical, High, and Medium finding from the code audit."""
    from recommender.experiments.v2_full.confident_metrics import fit_oof_platt_calibration
    from recommender.experiments.v2_full.negative_dates import sample_returning_calendar
    from recommender.experiments.v2_full.replenishment_timing import (
        compute_replenishment_timing_arrays,
        compute_train_only_replenishment_priors,
        input_digest,
        robust_gap_std,
    )
    from recommender.experiments.v2_full.run_v2_full_neg_dates import (
        _infer_wave2_cfg_from_state,
        _make_wave2_model,
        evaluate_on_returning_calendar,
    )
    from recommender.experiments.v2_full.run_v2_full_wave2 import compute_wave2_weighted_separated_losses

    # Medium #1: zero IQR must still cap outlier raw_std at min_std = 3.0
    assert robust_gap_std([30, 30, 30, 30, 120], fallback_std=15.0) == pytest.approx(3.0)

    # High #2 (eval NLL) & Medium #3 (logit-based AUC/AP at saturating logits 40 vs 50)
    ev_ext = evaluate_confident_predictions(
        torch.tensor([[-50.0], [40.0], [50.0]]),
        torch.tensor([[True], [False], [True]]),
        torch.ones((3, 1), dtype=torch.bool),
        is_negative_date=torch.tensor([False, True, False]),
        compute_item_auc=True,
    )
    assert ev_ext["noisy_or_date_nll_pos_dates"] == pytest.approx(25.0, abs=1e-3)
    ev_sat = evaluate_confident_predictions(
        torch.tensor([[40.0], [50.0]]),
        torch.tensor([[False], [True]]),
        torch.ones((2, 1), dtype=torch.bool),
        is_negative_date=torch.tensor([True, False]),
        compute_item_auc=True,
    )
    assert ev_sat["date_buy_roc_auc_any_buy"] == pytest.approx(1.0)
    assert ev_sat["item_pr_auc"] == pytest.approx(1.0)

    # Medium #4: single-class Platt fold returns slope=0, finite actual NLL, and single_class=True
    _, platt_meta = fit_oof_platt_calibration(
        torch.full((6, 2), 50.0),
        target_bn=torch.zeros((6, 2), dtype=torch.bool),
        allowed_bn=torch.ones((6, 2), dtype=torch.bool),
        customer_ids=[f"C{i}" for i in range(6)],
        n_folds=2,
    )
    assert platt_meta["deployment_full_fit"]["single_class"] is True
    assert platt_meta["deployment_full_fit"]["a"] == pytest.approx(0.0)
    assert platt_meta["deployment_full_fit"]["nll"] > 0.0

    # Critical #1: Editing/appending validation purchases MUST NOT change sampled train negative keys
    pids = [f"P{i}" for i in range(6)]
    tr_rows = []
    cur = pd.Timestamp("2025-07-01")
    step = 0
    while cur < TRAIN_CUTOFF_V2:
        tr_rows.append(
            {
                "customer_id": f"C{step % 20}",
                "purchase_date": cur,
                "product_id": pids[step % len(pids)],
                "quantity": 2.0,
                "item_type": "ТОВАР",
                "transaction_type": "ПРОДАЖА",
            }
        )
        cur += pd.Timedelta(days=1)
        step += 1
    df_train_only = pd.DataFrame(tr_rows)
    val_rows = []
    cur = TRAIN_CUTOFF_V2 + pd.Timedelta(days=2)
    step = 0
    while cur < pd.Timestamp("2026-05-01"):
        val_rows.append(
            {
                "customer_id": f"C{step % 20}",
                "purchase_date": cur,
                "product_id": pids[(step + 1) % len(pids)],
                "quantity": 3.0,
                "item_type": "ТОВАР",
                "transaction_type": "ПРОДАЖА",
            }
        )
        cur += pd.Timedelta(days=1)
        step += 1
    df_with_val = pd.concat([df_train_only, pd.DataFrame(val_rows)], ignore_index=True)
    catalogue = pd.DataFrame(
        {
            "product_id": pids,
            "product_name": [f"Oil {i} 20L" for i in range(6)],
            "base_name": [f"oil {i}" for i in range(6)],
            "product_category": ["CAT1"] * 6,
            "item_type": ["ТОВАР"] * 6,
            "is_blocked": [False] * 6,
        }
    )
    univ = build_base_name_universe(pids, catalogue, df_with_val, train_cutoff=TRAIN_CUTOFF_V2)
    dummy_pos = {
        "train": [type("B", (), {"customer": f"C{i % 20}"})() for i in range(40)],
        "val": [],
    }
    neg_a, _ = sample_negative_date_cases(
        df_train_only, pids, univ, RollingCandidatePool(catalogue, df_train_only),
        positive_cases=dummy_pos, train_cutoff=TRAIN_CUTOFF_V2, test_start=TEST_START_V2,
        neg_order_share=0.5, min_pool_size=4, seed=42,
    )
    neg_b, _ = sample_negative_date_cases(
        df_with_val, pids, univ, RollingCandidatePool(catalogue, df_with_val),
        positive_cases=dummy_pos, train_cutoff=TRAIN_CUTOFF_V2, test_start=TEST_START_V2,
        neg_order_share=0.5, min_pool_size=4, seed=42,
    )
    keys_a = [(b.customer, b.date) for b in neg_a["train"]]
    keys_b = [(b.customer, b.date) for b in neg_b["train"]]
    assert keys_a == keys_b

    # High #3: Later training purchases MUST NOT change earlier training query timing features
    q_early = int((pd.Timestamp("2025-09-15") - PURCHASE_DATE_ORIGIN).days)
    tr_splits = {"train": {"customer_ids": ["C0", "C1"], "prediction_days": torch.tensor([q_early, q_early], dtype=torch.float32)}}
    priors_1 = compute_train_only_replenishment_priors(df_train_only, univ, catalogue, train_cutoff=TRAIN_CUTOFF_V2)
    cu_1 = compute_replenishment_timing_arrays(
        dev_purchases=df_train_only, catalogue=catalogue, universe=univ, priors=priors_1,
        splits=tr_splits, item_out_paths={"train": tmp_path / "t1.npy"}, test_start=TEST_START_V2,
    )
    it_1 = np.load(tmp_path / "t1.npy").copy()

    # Append heavy late-training purchases strictly AFTER q_early
    late_extra = pd.DataFrame(
        [
            {"customer_id": "C0", "purchase_date": pd.Timestamp("2025-12-01") + pd.Timedelta(days=d), "product_id": "P0", "quantity": 5.0}
            for d in range(0, 40, 2)
        ]
    )
    df_train_mut = pd.concat([df_train_only, late_extra], ignore_index=True)
    priors_2 = compute_train_only_replenishment_priors(df_train_mut, univ, catalogue, train_cutoff=TRAIN_CUTOFF_V2)
    cu_2 = compute_replenishment_timing_arrays(
        dev_purchases=df_train_mut, catalogue=catalogue, universe=univ, priors=priors_2,
        splits=tr_splits, item_out_paths={"train": tmp_path / "t2.npy"}, test_start=TEST_START_V2,
    )
    it_2 = np.load(tmp_path / "t2.npy").copy()
    assert torch.allclose(cu_1["train"], cu_2["train"])
    assert np.allclose(it_1, it_2)

    # High #4 & Medium #6: input_digest detects reordering/quantity edits; timing rejects >= TEST_START_V2
    d_orig = input_digest((df_train_only, ["C0", "C1"], torch.tensor([1, 2])))
    d_reord = input_digest((df_train_only, ["C1", "C0"], torch.tensor([2, 1])))
    assert d_orig != d_reord
    bad_day = int((TEST_START_V2 - PURCHASE_DATE_ORIGIN).days)
    with pytest.raises(ValueError, match="development dates"):
        compute_replenishment_timing_arrays(
            dev_purchases=df_train_only, catalogue=catalogue, universe=univ, priors=priors_1,
            splits={"val": {"customer_ids": ["C0"], "prediction_days": torch.tensor([bad_day], dtype=torch.float32)}},
            item_out_paths={"val": tmp_path / "bad.npy"}, test_start=TEST_START_V2,
        )

    # High #6: Unseen-only real basket uses explicit is_negative_date cleanly
    loss_fn = WeightedRankerLoss(pos_weight=1.0, listwise_weight=1.0, neg_date_bce_multiplier=4.0)
    res_loss = compute_wave2_weighted_separated_losses(
        main_logits=torch.zeros((2, 4), requires_grad=True),
        main_aux_60d_logits=None,
        gen_unseen_logits=torch.zeros((2, 4), requires_grad=True),
        gen_unseen_aux_60d_logits=None,
        allowed_bn=torch.ones((2, 4), dtype=torch.bool),
        unseen_bn=torch.tensor([[False, False, True, True], [False, False, True, True]]),
        target_bn=torch.tensor([[False, False, True, False], [False, False, False, False]]),
        aux_60d_bn=torch.zeros((2, 4), dtype=torch.bool),
        full_window=torch.zeros((2,), dtype=torch.bool),
        first_observed=torch.zeros((2,), dtype=torch.bool),
        main_loss_fn=loss_fn,
        main_aux_loss_fn=loss_fn,
        unseen_next_loss_fn=loss_fn,
        unseen_60d_loss_fn=loss_fn,
        separated_main_targets=True,
        is_negative_date=torch.tensor([False, True]),
        include_all_negative_in_unseen=True,
    )
    assert res_loss["loss"] is not None and torch.isfinite(res_loss["loss"])

    # High #7: Representative returning calendar sampler + evaluation helper
    va_pairs = (
        df_with_val.loc[df_with_val["purchase_date"] >= TRAIN_CUTOFF_V2, ["customer_id", "purchase_date"]]
        .drop_duplicates()
        .sort_values(["purchase_date", "customer_id"])
    )
    va_meta_cal = {
        "customer_ids": va_pairs["customer_id"].tolist(),
        "prediction_days": torch.tensor(
            [(pd.Timestamp(d) - PURCHASE_DATE_ORIGIN).days for d in va_pairs["purchase_date"]],
            dtype=torch.float32,
        ),
    }
    cal_neg, cal_stats = sample_returning_calendar(
        df_with_val, pids, univ, RollingCandidatePool(catalogue, df_with_val), va_meta_cal,
        train_cutoff=TRAIN_CUTOFF_V2, test_start=TEST_START_V2, min_pool_size=4, sample_size=60, seed=42,
    )
    assert cal_stats["sample_pairs"] == 60
    assert len(cal_neg) + len(cal_stats["positive_rows"]) == 60

    # Medium #8: _infer_wave2_cfg_from_state reads pos_embedding.shape[1] (seq_len=64)
    inferred = _infer_wave2_cfg_from_state(
        {"pos_embedding": torch.zeros((1, 64, 32)), "type_embedding.weight": torch.zeros((2, 32))},
        {"seq_len": 32, "d_model": 128},
    )
    assert inferred["seq_len"] == 64 and inferred["d_model"] == 32

    # End-to-end smoke of evaluate_on_returning_calendar on synthetic tensors
    n_bn, n_tr_bn, seq_len = 12, 10, 8
    va_base = int((pd.Timestamp("2026-03-01") - PURCHASE_DATE_ORIGIN).days)
    va_p, va_p_c38, va_p_e5 = _make_synthetic_split(
        n_rows=10, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=False, seed=11
    )
    cal_n, cal_n_c38, cal_n_e5 = _make_synthetic_split(
        n_rows=12, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=True, seed=12
    )
    for m in (va_p, cal_n):
        m["text_embedding"] = torch.randn(len(m["customer_ids"]), 1024)
    attr_vocabs = {k: {"X": 1, "<NONE>": 0} for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")}
    sh = {
        "universe": {"num_base_names": n_bn, "trained_base_names": n_tr_bn, "base_names": [f"b{i}" for i in range(n_bn)]},
        "vocabs": {"city_vocab": {"c1": 1, "c2": 2, "c3": 3}, "region_vocab": {"r1": 1, "r2": 2, "r3": 3}, "industry_vocab": {"i1": 1, "i2": 2, "i3": 3}},
        "enrichment": {"product_vocabs": attr_vocabs},
        "prod_inputs": {"text_embedding": torch.randn(n_bn, 1024), "demand_features": torch.rand(n_bn, 12), "attr_ids": {k: torch.zeros(n_bn, dtype=torch.long) for k in attr_vocabs}},
    }
    tiny = {**DEFAULT_NEG_DATES_MODEL_CFG, "d_model": 32, "num_heads": 4, "memory_layers": 1, "memory_ffn_dim": 64, "mlp_widths": (64, 32), "seq_len": seq_len}
    mdl = _make_wave2_model(sh, tiny, training_aux=False, seed=42, dev=torch.device("cpu"))
    pos_scored = {
        "pos_main_logits": torch.randn(10, n_bn),
        "pos_unseen_logits": torch.randn(10, n_bn),
        "cust_due_delta_norm": torch.zeros(10),
        "item_due_delta_norm": np.zeros((10, n_bn), dtype=np.float16),
    }
    cal_rep = evaluate_on_returning_calendar(
        mdl,
        pos_scored=pos_scored,
        va_pos_meta=va_p,
        calendar_bundle={
            "neg_va_meta": cal_n,
            "neg_va_cand38_mm": cal_n_c38,
            "neg_va_extra5_mm": cal_n_e5,
            "pos_row_indices": [2, 3, 4, 5],
            "manifest": {"identity": "cal_test_id", "sampling_stats": {"val": {"population_pairs": 100}}},
        },
        prod_inputs_dev=sh["prod_inputs"],
        dev=torch.device("cpu"),
        batch_size=8,
    )
    assert cal_rep["sample_pairs"] == 16
    assert cal_rep["positive_dates"] == 4
    assert cal_rep["negative_dates"] == 12
    assert cal_rep["oof_prob_calibrated"] is not None


def test_sum_per_basket_bce_weight_07_and_output_bias_init():
    """Verify 0.7 * sum_BCE + 1.0 * Listwise CE exact math, TPU padding invariance, and -6.0 bias init."""
    from recommender.experiments.v2_full.run_v2_full_neg_dates import (
        DEFAULT_NEG_DATES_MODEL_CFG,
        _apply_output_bias_init,
        _make_wave2_model,
    )
    from recommender.experiments.v2_full.wave2_utils import WeightedRankerLoss

    torch.manual_seed(7)
    logits = torch.tensor(
        [
            [-1.0, -4.0, -5.0, -6.0, 0.0],
            [-6.0, -6.0, -6.0, -6.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],  # simulated TPU padded row (cmask all False)
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    targets = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    cmask = torch.tensor(
        [
            [True, True, True, True, False],
            [True, True, True, True, False],
            [False, False, False, False, False],
        ]
    )
    weights = torch.tensor([1.5, 0.5, 0.0], dtype=torch.float32)

    loss_sum = WeightedRankerLoss(
        pos_weight=1.0,
        bce_weight=0.7,
        bce_reduction="sum_per_basket",
        listwise_weight=1.0,
        confident_fp_weight=0.0,
    )
    out = loss_sum(logits, targets, candidate_mask=cmask, sample_weight=weights, is_negative_date=torch.tensor([False, True, True]))

    # Exact manual check on the 2 valid rows (ignoring padded row 2 and masked col 4)
    bce_per_item = torch.nn.functional.binary_cross_entropy_with_logits(logits[:2, :4], targets[:2, :4], reduction="none")
    row_sums = bce_per_item.sum(dim=-1)
    expected_bce = (weights[:2] * row_sums).sum() / weights[:2].sum()
    expected_lw = -torch.nn.functional.log_softmax(logits[0, :4], dim=-1)[0]
    expected_total = 0.7 * expected_bce + 1.0 * expected_lw

    assert torch.allclose(out["bce_loss"], expected_bce, atol=1e-6)
    assert torch.allclose(out["list_loss"], expected_lw, atol=1e-6)
    assert torch.allclose(out["loss"], expected_total, atol=1e-6)
    assert float(out["cfp_loss"]) == 0.0

    # Padded row invariance: removing row 2 gives identical loss & gradients
    out_unpadded = loss_sum(
        logits[:2], targets[:2], candidate_mask=cmask[:2], sample_weight=weights[:2], is_negative_date=torch.tensor([False, True])
    )
    assert torch.allclose(out["loss"], out_unpadded["loss"], atol=1e-6)
    out["loss"].backward()
    assert torch.isfinite(logits.grad).all()
    assert float(logits.grad[2].abs().max()) == 0.0

    # Verify -6.0 output bias init targets ONLY next-day Main and Option A heads
    n_bn, seq_len = 8, 6
    attr_vocabs = {k: {"X": 1, "<NONE>": 0} for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")}
    sh = {
        "universe": {"num_base_names": n_bn, "trained_base_names": n_bn, "base_names": [f"b{i}" for i in range(n_bn)]},
        "vocabs": {"city_vocab": {"c1": 1}, "region_vocab": {"r1": 1}, "industry_vocab": {"i1": 1}},
        "enrichment": {"product_vocabs": attr_vocabs},
        "prod_inputs": {"text_embedding": torch.randn(n_bn, 1024), "demand_features": torch.rand(n_bn, 12), "attr_ids": {k: torch.zeros(n_bn, dtype=torch.long) for k in attr_vocabs}},
    }
    tiny = {**DEFAULT_NEG_DATES_MODEL_CFG, "d_model": 32, "num_heads": 4, "memory_layers": 1, "memory_ffn_dim": 64, "mlp_widths": (64, 32), "seq_len": seq_len}
    mdl = _make_wave2_model(sh, tiny, training_aux=True, seed=42, dev=torch.device("cpu"))
    aux_bias_before = mdl.aux_60d_head.bias.detach().clone()
    _apply_output_bias_init(mdl, -6.0)
    assert torch.allclose(mdl.main_head.bias, torch.full_like(mdl.main_head.bias, -6.0))
    assert mdl.option_a_head is not None
    assert torch.allclose(mdl.option_a_head.main_head.bias, torch.full_like(mdl.option_a_head.main_head.bias, -6.0))
    assert torch.allclose(mdl.aux_60d_head.bias, aux_bias_before)


def test_fast_replenishment_timing_matches_reference_formulas_bit_for_bit(tmp_path: Path):
    """Verify event-cached compute_replenishment_timing_arrays matches _customer_timing/_item_timing across k=1,2,3,4+."""
    from recommender.experiments.roadmap_v2.stage5_base_entity import build_base_name_universe
    from recommender.experiments.v2_full.config import TEST_START_V2, TRAIN_CUTOFF_V2
    from recommender.experiments.v2_full.replenishment_timing import (
        _ExpandingPriors,
        _category_by_bn,
        _customer_timing,
        _item_timing,
        compute_replenishment_timing_arrays,
        compute_train_only_replenishment_priors,
    )
    from recommender.sequences import PURCHASE_DATE_ORIGIN

    rows = []
    # Mix of customers with 1, 2, 3, 5 prior orders across train and val
    schedule = [
        ("C1", "P0", "2025-07-01", 10.0),
        ("C2", "P0", "2025-07-01", 10.0),
        ("C2", "P0", "2025-07-15", 20.0),
        ("C3", "P1", "2025-07-01", 5.0),
        ("C3", "P1", "2025-07-11", 5.0),
        ("C3", "P1", "2025-07-26", 15.0),
        ("C4", "P0", "2025-07-01", 10.0),
        ("C4", "P0", "2025-07-10", 10.0),
        ("C4", "P0", "2025-07-22", 20.0),
        ("C4", "P0", "2025-08-05", 10.0),
        ("C4", "P1", "2025-08-05", 4.0),
        ("C4", "P0", "2025-08-25", 30.0),
        ("C4", "P0", "2026-02-10", 10.0),
    ]
    for cid, pid, dt, qty in schedule:
        rows.append({"customer_id": cid, "purchase_date": pd.Timestamp(dt), "product_id": pid, "quantity": qty})
    df = pd.DataFrame(rows)
    pids = ["P0", "P1", "P2"]
    catalogue = pd.DataFrame(
        {
            "product_id": pids,
            "product_name": ["Oil A 20L", "Oil B 10L", "Oil C 5L"],
            "base_name": ["oil a", "oil b", "oil c"],
            "product_category": ["CAT1", "CAT1", "CAT2"],
            "item_type": ["ТОВАР"] * 3,
            "is_blocked": [False] * 3,
        }
    )
    univ = build_base_name_universe(pids, catalogue, df, train_cutoff=TRAIN_CUTOFF_V2)
    priors = compute_train_only_replenishment_priors(df, univ, catalogue, train_cutoff=TRAIN_CUTOFF_V2)

    # Query repeatedly on multiple days without new events (cache hits) AND after new events (dirty recomputes)
    q_tr_days = [
        int((pd.Timestamp(d) - PURCHASE_DATE_ORIGIN).days)
        for d in ("2025-07-12", "2025-07-20", "2025-08-01", "2025-08-10", "2025-09-01", "2025-09-10")
    ]
    q_va_days = [
        int((pd.Timestamp(d) - PURCHASE_DATE_ORIGIN).days)
        for d in ("2026-02-05", "2026-02-20")
    ]
    splits = {
        "train": {
            "customer_ids": ["C1", "C2", "C3", "C4", "C4", "C4"],
            "prediction_days": torch.tensor(q_tr_days, dtype=torch.float32),
        },
        "val": {
            "customer_ids": ["C4", "C4"],
            "prediction_days": torch.tensor(q_va_days, dtype=torch.float32),
        },
    }
    out_paths = {"train": tmp_path / "tr.npy", "val": tmp_path / "va.npy"}
    fast_cust = compute_replenishment_timing_arrays(
        dev_purchases=df, catalogue=catalogue, universe=univ, priors=priors,
        splits=splits, item_out_paths=out_paths, test_start=TEST_START_V2,
    )
    fast_tr_it = np.load(out_paths["train"])
    fast_va_it = np.load(out_paths["val"])

    # Brute-force reference replay using _customer_timing / _item_timing directly
    by_bn = univ["bn_to_idx"]
    pid_to_bn = {p: by_bn[b] for p, b in univ["all_pid_to_bn"].items() if b in by_bn}
    pack_vol = {"P0": 20.0, "P1": 10.0, "P2": 5.0}
    cutoff_day = int((TRAIN_CUTOFF_V2 - PURCHASE_DATE_ORIGIN).days)

    for s_name, meta in splits.items():
        it_arr = fast_tr_it if s_name == "train" else fast_va_it
        for row_i, (cid, q_day) in enumerate(zip(meta["customer_ids"], meta["prediction_days"].long().tolist())):
            sub = df.loc[df["purchase_date"] < PURCHASE_DATE_ORIGIN + pd.Timedelta(days=q_day)]
            # Recompute exact expanding priors strictly < min(q_day, cutoff_day)
            ref_priors = _ExpandingPriors(_category_by_bn(catalogue, pid_to_bn), priors["min_observations"])
            c_seen = {}
            i_seen = {}
            for _, r in sub.sort_values("purchase_date").iterrows():
                ed = int((r["purchase_date"] - PURCHASE_DATE_ORIGIN).days)
                rc = r["customer_id"]
                rb = pid_to_bn[r["product_id"]]
                if ed < cutoff_day:
                    if rc in c_seen and c_seen[rc] != ed:
                        ref_priors.add_customer(ed - c_seen[rc])
                    if (rc, rb) in i_seen and i_seen[(rc, rb)] != ed:
                        ref_priors.add_item(rb, ed - i_seen[(rc, rb)])
                c_seen[rc] = ed
                i_seen[(rc, rb)] = ed
            c_sub = sub.loc[sub["customer_id"] == cid]
            c_days = sorted({int((d - PURCHASE_DATE_ORIGIN).days) for d in c_sub["purchase_date"]})
            c_prior = ref_priors.customer_prior() if q_day < cutoff_day else (
                priors["global_cust_median_gap_days"], priors["global_cust_std_gap_days"]
            )
            ref_c = torch.tensor(_customer_timing(c_days, q_day, c_prior)[0], dtype=torch.float32)
            assert torch.allclose(fast_cust[s_name][row_i], ref_c, atol=1e-6)
            for bn_i in range(univ["num_base_names"]):
                b_sub = c_sub.loc[c_sub["product_id"].map(pid_to_bn) == bn_i]
                if b_sub.empty:
                    assert np.allclose(it_arr[row_i, bn_i], 0.0)
                    continue
                by_day = b_sub.assign(vol=b_sub["quantity"] * b_sub["product_id"].map(pack_vol)).groupby("purchase_date")["vol"].sum()
                i_days = [int((d - PURCHASE_DATE_ORIGIN).days) for d in by_day.index]
                i_vols = by_day.tolist()
                i_prior = ref_priors.item_prior(bn_i) if q_day < cutoff_day else (
                    priors["product_median_gap_days"][bn_i], priors["product_std_gap_days"][bn_i]
                )
                ref_i = np.array(_item_timing([i_days, sum(i_vols), i_vols[-1]], q_day, i_prior)[0], dtype=np.float16)
                assert np.array_equal(it_arr[row_i, bn_i].view(np.uint16), ref_i.view(np.uint16))


def test_multi_horizon_disjoint_intervals_cycle_head_and_inference_stripping(tmp_path: Path):
    """Verify disjoint item intervals (1_7d, 8_16d, 17_30d, 31_60d), customer cycle head (1d..360d),
    exact right-censoring, paired batch sampler, inference stripping, and 1-epoch smoke training."""
    from recommender.experiments.roadmap_v2.stage5_base_entity import build_base_name_universe
    from recommender.experiments.v2_full.config import TEST_START_V2, TRAIN_CUTOFF_V2
    from recommender.experiments.v2_full.multi_horizon import (
        NUM_CUST_CYCLE_HORIZONS,
        NUM_ITEM_FUTURE_HORIZONS,
        build_split_multi_horizon_targets,
        customer_cycle_loss,
        iter_paired_pos_neg_indices,
        materialize_mixed_multi_horizon_batch,
    )
    from recommender.experiments.v2_full.run_v2_full_neg_dates import (
        DEFAULT_NEG_DATES_MODEL_CFG,
        _apply_output_bias_init,
        _infer_wave2_cfg_from_state,
        _make_wave2_model,
        train_and_eval_negative_dates,
    )
    from recommender.experiments.v2_full.wave2b_models import strip_wave2b_training_aux
    from recommender.sequences import PURCHASE_DATE_ORIGIN

    # 1. Disjoint interval target assignment + right-censoring boundary check
    # Query at 2025-01-01; purchases at offsets: +0 (P0), +5 (P1 -> 1_7d), +12 (P2 -> 8_16d),
    # +22 (P3 -> 17_30d), +45 (P4 -> 31_60d), +75 (P0 -> cust 61_90d), +120 (P0 -> cust 91_180d),
    # +250 (P0 -> cust 181_360d)
    q0 = pd.Timestamp("2025-01-01")
    offsets = [(0, "P0"), (5, "P1"), (12, "P2"), (22, "P3"), (45, "P4"), (75, "P0"), (120, "P0"), (250, "P0")]
    rows = [
        {"customer_id": "C0", "purchase_date": q0 + pd.Timedelta(days=off), "product_id": pid, "quantity": 1.0}
        for off, pid in offsets
    ]
    # Add a late query close to TRAIN_CUTOFF_V2 (2026-01-20) to verify right-censoring masks
    rows.append({"customer_id": "C1", "purchase_date": pd.Timestamp("2026-01-20"), "product_id": "P0", "quantity": 1.0})
    df = pd.DataFrame(rows)
    pids = [f"P{i}" for i in range(5)]
    catalogue = pd.DataFrame(
        {
            "product_id": pids,
            "product_name": [f"Oil {i} 20L" for i in range(5)],
            "base_name": [f"oil {i}" for i in range(5)],
            "product_category": ["CAT1"] * 5,
            "item_type": ["ТОВАР"] * 5,
            "is_blocked": [False] * 5,
        }
    )
    univ = build_base_name_universe(pids, catalogue, df, train_cutoff=TRAIN_CUTOFF_V2)
    bn_of = {p: univ["bn_to_idx"][b] for p, b in univ["all_pid_to_bn"].items()}

    q_days = torch.tensor(
        [(q0 - PURCHASE_DATE_ORIGIN).days, (pd.Timestamp("2026-01-20") - PURCHASE_DATE_ORIGIN).days],
        dtype=torch.float32,
    )
    mh = build_split_multi_horizon_targets(
        df, univ, customer_ids=["C0", "C1"], prediction_days=q_days, split_end=TRAIN_CUTOFF_V2, test_start=TEST_START_V2
    )
    # Row 0 (2025-01-01): all 8 customer horizons valid (< 2026-02-01) and all 8 are True
    assert mh["cust_valid"][0].all()
    assert mh["cust_targets"][0].all()
    # Row 1 (2026-01-20 -> 12 days before 2026-02-01): only 1d (hi=0) and 1_7d (hi=7) are valid; 8_16d..181_360d censored!
    assert mh["cust_valid"][1].tolist() == [True, True, False, False, False, False, False, False]
    assert mh["item_valid"][1].tolist() == [True, False, False, False]

    # Verify disjoint item assignment on Row 0: P1 ONLY in 1_7d, P2 ONLY in 8_16d, P3 ONLY in 17_30d, P4 ONLY in 31_60d
    mat = materialize_mixed_multi_horizon_batch(
        global_indices=np.array([0]), n_pos=2, pos_mh=mh, neg_mh=mh, n_bn=5, dev=torch.device("cpu")
    )
    it = mat["mh_item_targets"][0]  # (4, 5)
    assert it[0, bn_of["P1"]].item() and int(it[0].sum()) == 1
    assert it[1, bn_of["P2"]].item() and int(it[1].sum()) == 1
    assert it[2, bn_of["P3"]].item() and int(it[2].sum()) == 1
    assert it[3, bn_of["P4"]].item() and int(it[3].sum()) == 1

    # 2. Paired batch sampler preserves exact 100% dataset coverage & co-locates same-customer pairs
    pos_c = [f"C{i % 5}" for i in range(15)]
    neg_c = [f"C{i % 5}" for i in range(15)]
    gen = torch.Generator().manual_seed(42)
    batches = list(iter_paired_pos_neg_indices(pos_c, neg_c, batch_size=8, generator=gen))
    flat = np.concatenate(batches)
    assert sorted(flat.tolist()) == list(range(30))
    # First batch must have at least one shared customer across pos and neg
    b0 = batches[0]
    b0_pos_c = {pos_c[i] for i in b0 if i < 15}
    b0_neg_c = {neg_c[i - 15] for i in b0 if i >= 15}
    assert len(b0_pos_c & b0_neg_c) >= 1

    # 3. Within-customer pairwise cycle loss is finite with valid gradients (and handles zero pairs cleanly)
    lg = torch.randn((4, NUM_CUST_CYCLE_HORIZONS), requires_grad=True)
    tg = torch.tensor([[1] * 8, [0] * 8, [1] * 8, [0] * 8], dtype=torch.bool)
    vm = torch.ones((4, 8), dtype=torch.bool)
    gids = torch.tensor([0, 0, 1, -1], dtype=torch.long)  # -1 = padded row
    cl = customer_cycle_loss(lg, tg, vm, gids, bce_weight=0.5, pairwise_weight=0.5)
    assert torch.isfinite(cl["loss"]) and float(cl["cust_cycle_pair"].detach().item()) > 0.0
    cl["loss"].backward()
    assert torch.isfinite(lg.grad).all()

    # 4. Model head stripping & inference auto-detection + 1-epoch smoke test
    n_bn, n_tr_bn, seq_len = 8, 6, 6
    tr_base = int((pd.Timestamp("2025-09-01") - PURCHASE_DATE_ORIGIN).days)
    va_base = int((pd.Timestamp("2026-03-01") - PURCHASE_DATE_ORIGIN).days)
    tr_p, tr_p_c38, tr_p_e5 = _make_synthetic_split(n_rows=12, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=tr_base, is_neg=False, seed=31)
    tr_n, tr_n_c38, tr_n_e5 = _make_synthetic_split(n_rows=12, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=tr_base, is_neg=True, seed=32)
    va_p, va_p_c38, va_p_e5 = _make_synthetic_split(n_rows=8, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=False, seed=33)
    va_n, va_n_c38, va_n_e5 = _make_synthetic_split(n_rows=8, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=True, seed=34)
    for m in (tr_p, tr_n, va_p, va_n):
        m["text_embedding"] = torch.randn(len(m["customer_ids"]), 1024)
    attr_vocabs = {k: {"X": 1, "<NONE>": 0} for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")}
    sh = {
        "universe": {"num_base_names": n_bn, "trained_base_names": n_tr_bn, "base_names": [f"b{i}" for i in range(n_bn)]},
        "vocabs": {"city_vocab": {"c1": 1, "c2": 2, "c3": 3}, "region_vocab": {"r1": 1, "r2": 2, "r3": 3}, "industry_vocab": {"i1": 1, "i2": 2, "i3": 3}},
        "enrichment": {"product_vocabs": attr_vocabs},
        "prod_inputs": {"text_embedding": torch.randn(n_bn, 1024), "demand_features": torch.rand(n_bn, 12), "attr_ids": {k: torch.zeros(n_bn, dtype=torch.long) for k in attr_vocabs}},
    }
    mh_cfg = {
        **DEFAULT_NEG_DATES_MODEL_CFG,
        "d_model": 32,
        "num_heads": 4,
        "memory_layers": 1,
        "memory_ffn_dim": 64,
        "mlp_widths": (64, 32),
        "seq_len": seq_len,
        "num_item_future_horizons": NUM_ITEM_FUTURE_HORIZONS,
        "num_cust_cycle_horizons": NUM_CUST_CYCLE_HORIZONS,
    }
    train_mdl = _make_wave2_model(sh, mh_cfg, training_aux=True, seed=42, dev=torch.device("cpu"))
    _apply_output_bias_init(train_mdl, -6.0)
    assert train_mdl.customer_cycle_head is not None
    assert train_mdl.item_horizon_head is not None
    assert train_mdl.option_a_head is not None and train_mdl.option_a_head.item_horizon_head is not None
    assert torch.allclose(train_mdl.item_horizon_head.bias, torch.tensor([-5.2, -5.0, -4.6, -4.2]))

    stripped = strip_wave2b_training_aux(train_mdl.state_dict())
    assert not any(k.startswith("customer_cycle_head.") for k in stripped)
    assert any(k.startswith("item_horizon_head.") for k in stripped)
    assert any(k.startswith("option_a_head.item_horizon_head.") for k in stripped)

    inferred = _infer_wave2_cfg_from_state(stripped, mh_cfg)
    assert inferred["num_item_future_horizons"] == 4
    assert inferred["num_cust_cycle_horizons"] == 0
    inf_mdl = _make_wave2_model(sh, inferred, training_aux=False, seed=42, dev=torch.device("cpu"))
    inf_mdl.load_state_dict(stripped, strict=True)

    # Synthetic multi_horizon_data for 1-epoch end-to-end training & evaluation smoke test
    def _dummy_mh(n_r: int):
        indptr = torch.zeros((4, n_r + 1), dtype=torch.long)
        idxs = []
        for h in range(4):
            lst = []
            for r in range(n_r):
                if (r + h) % 3 == 0:
                    lst.append((r + h) % n_tr_bn)
                indptr[h, r + 1] = len(lst)
            idxs.append(torch.tensor(lst, dtype=torch.int16))
        return {
            "cust_targets": torch.randint(0, 2, (n_r, 8), dtype=torch.bool),
            "cust_valid": torch.ones((n_r, 8), dtype=torch.bool),
            "item_valid": torch.ones((n_r, 4), dtype=torch.bool),
            "item_csr_indptr": indptr,
            "item_csr_indices": idxs,
        }

    mh_bundle = {
        "pos_train": _dummy_mh(12),
        "neg_train": _dummy_mh(12),
        "pos_val": _dummy_mh(8),
        "neg_val": _dummy_mh(8),
    }
    summary = train_and_eval_negative_dates(
        run_name="mh_smoke",
        shared_meta=sh,
        tr_pos_meta=tr_p,
        va_pos_meta=va_p,
        neg_tr_meta=tr_n,
        neg_va_meta=va_n,
        tr_pos_cand38_mm=tr_p_c38,
        va_pos_cand38_mm=va_p_c38,
        tr_pos_extra5_mm=tr_p_e5,
        va_pos_extra5_mm=va_p_e5,
        neg_tr_cand38_mm=tr_n_c38,
        neg_va_cand38_mm=va_n_c38,
        neg_tr_extra5_mm=tr_n_e5,
        neg_va_extra5_mm=va_n_e5,
        multi_horizon_data=mh_bundle,
        model_cfg=mh_cfg,
        gap_priors=None,
        out_dir=tmp_path / "mh_out",
        seed=42,
        epochs=1,
        batch_size=8,
        dev=torch.device("cpu"),
    )
    ihm = summary["selections"]["calibrated"].get("item_horizon_metrics")
    assert ihm is not None and set(ihm.keys()) == {"1_7d", "8_16d", "17_30d", "31_60d"}
    for hm in ihm.values():
        assert hm["valid_dates"] == 16 and hm["bce_all"] is not None
        assert 0.0 <= hm["window_recall@10"] <= 1.0
        assert 0.0 <= hm["window_ndcg@10"] <= 1.0
        assert 0.0 <= hm["unbought_max_prob_mean"] <= hm["unbought_max_prob_max"] <= 1.0
        assert 0.0 <= hm["unbought_fp_rate@0.5"] <= 1.0
    c1d = summary["selections"]["calibrated"]["raw_combined"]["confident_prediction_metrics"]
    assert 0.0 <= c1d["unbought_max_prob_mean"] <= c1d["unbought_max_prob_max"] <= 1.0
    assert 0.0 <= c1d["pos_date_unbought_max_prob_p95"] <= 1.0

    # Low #1: summary loss_config records multi-horizon weights
    lc = summary["loss_config"]
    assert lc["multi_horizon_cycles"] is True
    for k in ("item_horizon_bce_weight", "item_horizon_listwise_weight", "cust_cycle_bce_weight", "cust_cycle_pair_weight"):
        assert k in lc and isinstance(lc[k], float)

    # Medium #4: checkpoint SHA deduplication still materializes all selection-specific NPZs
    mh_out = tmp_path / "mh_out"
    for sel_name in ("calibrated", "ndcg", "discovery"):
        for suffix in ("raw_pos", "prob_cal_pos", "ranking_oof_pos"):
            assert (mh_out / f"predictions_{sel_name}_{suffix}.npz").is_file()

    # Medium #7: evaluate_existing_checkpoint_on_neg_dates regenerates item_horizon_metrics
    from recommender.experiments.v2_full.run_v2_full_neg_dates import evaluate_existing_checkpoint_on_neg_dates

    ev_rep = evaluate_existing_checkpoint_on_neg_dates(
        mh_out / "best_calibrated.pt",
        shared_meta=sh,
        va_pos_meta=va_p,
        neg_va_meta=va_n,
        va_pos_cand38_mm=va_p_c38,
        va_pos_extra5_mm=va_p_e5,
        neg_va_cand38_mm=va_n_c38,
        neg_va_extra5_mm=va_n_e5,
        multi_horizon_data=mh_bundle,
        model_cfg=mh_cfg,
        gap_priors=None,
        dev=torch.device("cpu"),
        batch_size=8,
    )
    assert ev_rep["inferred_feature_dims"]["num_item_future_horizons"] == 4
    ev_ihm = ev_rep["evaluation"].get("item_horizon_metrics")
    assert ev_ihm is not None and set(ev_ihm.keys()) == {"1_7d", "8_16d", "17_30d", "31_60d"}


def test_audit_regressions_all_findings(tmp_path: Path, monkeypatch):
    """Regression suite locking down every High/Medium/Low finding from the pre-launch audit."""
    from recommender.experiments.roadmap_v2.stage5_base_entity import build_base_name_universe
    from recommender.experiments.v2_full import negative_dates as nd_mod
    from recommender.experiments.v2_full.confident_metrics import evaluate_confident_predictions
    from recommender.experiments.v2_full.config import TEST_START_V2, TRAIN_CUTOFF_V2
    from recommender.experiments.v2_full.multi_horizon import (
        NUM_CUST_CYCLE_HORIZONS,
        build_or_load_multi_horizon_cache,
        build_split_multi_horizon_targets,
        customer_cycle_loss,
        evaluate_multi_horizon_item_validation,
        iter_paired_pos_neg_indices,
    )
    from recommender.experiments.v2_full.replenishment_timing import (
        _item_timing,
        compute_replenishment_timing_arrays,
        compute_train_only_replenishment_priors,
    )
    from recommender.experiments.v2_full.run_v2_full_neg_dates import DEFAULT_NEG_DATES_MODEL_CFG, _make_wave2_model
    from recommender.experiments.v2_full.run_v2_full_wave2 import compute_wave2_weighted_separated_losses
    from recommender.experiments.v2_full.wave2_utils import WeightedRankerLoss
    from recommender.sequences import PURCHASE_DATE_ORIGIN

    # High #1: Exact float16 bit-for-bit parity on gaps=[187, 189, 48], age=16, 2 packs same day, min_obs in {1, 2, 3}
    t0 = pd.Timestamp("2024-01-01")
    d1 = t0 + pd.Timedelta(days=187)
    d2 = d1 + pd.Timedelta(days=189)
    d3 = d2 + pd.Timedelta(days=48)
    val_q = pd.Timestamp("2026-02-15")
    val_prev = val_q - pd.Timedelta(days=16)
    purch = pd.DataFrame(
        [
            {"customer_id": "C_TRAIN", "purchase_date": t0, "product_id": "P_20", "quantity": 1.0},
            {"customer_id": "C_TRAIN", "purchase_date": d1, "product_id": "P_20", "quantity": 1.0},
            {"customer_id": "C_TRAIN", "purchase_date": d2, "product_id": "P_20", "quantity": 1.0},
            {"customer_id": "C_TRAIN", "purchase_date": d3, "product_id": "P_20", "quantity": 1.0},
            # Validation customer with 2 pack sizes on the same prior day, age=16 at val_q
            {"customer_id": "C_VAL", "purchase_date": val_prev, "product_id": "P_20", "quantity": 1.0},
            {"customer_id": "C_VAL", "purchase_date": val_prev, "product_id": "P_200", "quantity": 1.0},
        ]
    )
    cat = pd.DataFrame(
        {
            "product_id": ["P_20", "P_200"],
            "product_name": ["Oil X 20L", "Oil X 200L"],
            "base_name": ["oil x", "oil x"],
            "product_category": ["CAT", "CAT"],
            "item_type": ["ТОВАР", "ТОВАР"],
            "is_blocked": [False, False],
        }
    )
    univ = build_base_name_universe(["P_20", "P_200"], cat, purch, train_cutoff=TRAIN_CUTOFF_V2)
    q_day_val = int((val_q - PURCHASE_DATE_ORIGIN).days)
    for min_obs in (1, 2, 3):
        priors = compute_train_only_replenishment_priors(
            purch, univ, cat, train_cutoff=TRAIN_CUTOFF_V2, min_observations=min_obs
        )
        out_npy = tmp_path / f"it_minobs_{min_obs}.npy"
        compute_replenishment_timing_arrays(
            dev_purchases=purch,
            catalogue=cat,
            universe=univ,
            priors=priors,
            splits={
                "val": {
                    "customer_ids": ["C_VAL"],
                    "prediction_days": torch.tensor([float(q_day_val)], dtype=torch.float32),
                }
            },
            item_out_paths={"val": out_npy},
            test_start=TEST_START_V2,
        )
        got = np.load(out_npy)
        ref_prior = (priors["product_median_gap_days"][0], priors["product_std_gap_days"][0])
        prev_day = int((val_prev - PURCHASE_DATE_ORIGIN).days)
        ref = np.array(_item_timing([[prev_day], 220.0, 220.0], q_day_val, ref_prior)[0], dtype=np.float16)
        assert np.array_equal(got[0, 0].view(np.uint16), ref.view(np.uint16))
        assert int(got[0, 0, 1].view(np.uint16)) == 10358

    # High #3: train_cutoff override past TRAIN_CUTOFF_V2 is rejected before cache lookup or construction
    with pytest.raises(ValueError, match="exceeds TRAIN_CUTOFF_V2"):
        build_or_load_multi_horizon_cache(
            shared_meta={"universe": univ},
            tr_pos_meta={"customer_ids": ["C_TRAIN"], "prediction_days": torch.tensor([100.0])},
            va_pos_meta={"customer_ids": ["C_VAL"], "prediction_days": torch.tensor([float(q_day_val)])},
            neg_tr_meta={"customer_ids": [], "prediction_days": torch.zeros(0)},
            neg_va_meta={"customer_ids": [], "prediction_days": torch.zeros(0)},
            dev_purchases=purch,
            prepared_root=tmp_path / "mh_guard",
            train_cutoff=pd.Timestamp("2026-02-10"),
            test_start=TEST_START_V2,
        )
    with pytest.raises(ValueError, match="exceeds TEST_START_V2"):
        build_split_multi_horizon_targets(
            purch,
            univ,
            customer_ids=["C_TRAIN"],
            prediction_days=torch.tensor([100.0]),
            split_end=pd.Timestamp("2026-07-05"),
            test_start=pd.Timestamp("2026-07-10"),
        )

    # Medium #1: Option A unconditional BCE supervises repeat-only positive dates when include_all_negative_in_unseen=True
    crit = WeightedRankerLoss(pos_weight=1.0, bce_weight=0.7, bce_reduction="sum_per_basket", listwise_weight=1.0)
    for use_static in (False, True):
        main_lg = torch.zeros((1, 4), requires_grad=True)
        opt_lg = torch.zeros((1, 4), requires_grad=True)
        # Row 0: repeat-only positive date (item 0 is repeat & bought; items 1,2,3 are unseen & NOT bought)
        tgt = torch.tensor([[True, False, False, False]])
        alw = torch.ones((1, 4), dtype=torch.bool)
        unseen_m = torch.tensor([[False, True, True, True]])
        out_loss = compute_wave2_weighted_separated_losses(
            main_logits=main_lg,
            main_aux_60d_logits=None,
            gen_unseen_logits=opt_lg,
            gen_unseen_aux_60d_logits=None,
            allowed_bn=alw,
            unseen_bn=unseen_m,
            target_bn=tgt,
            aux_60d_bn=tgt,
            full_window=torch.tensor([False]),
            first_observed=torch.tensor([False]),
            main_loss_fn=crit,
            main_aux_loss_fn=crit,
            unseen_next_loss_fn=crit,
            unseen_60d_loss_fn=crit,
            unseen_head_weight=1.0,
            separated_main_targets=True,
            static_shapes=use_static,
            is_negative_date=torch.tensor([False]),
            include_all_negative_in_unseen=True,
        )
        assert out_loss["loss"] is not None
        out_loss["loss"].backward()
        assert opt_lg.grad is not None
        assert float(opt_lg.grad[0, 0].abs().item()) == 0.0  # repeat item masked out of Option A
        assert bool((opt_lg.grad[0, 1:].abs() > 0.0).all())  # unseen items receive BCE gradient on repeat-only pos date!

    # Medium #2: Paired sampler never splits designated (pos, neg) pairs across batch boundaries
    pos_c = [f"C{i % 140}" for i in range(220)]
    neg_c = [f"C{i}" for i in range(140)]
    batches = list(iter_paired_pos_neg_indices(pos_c, neg_c, batch_size=128, generator=torch.Generator().manual_seed(42)))
    flat = np.concatenate(batches)
    assert sorted(flat.tolist()) == list(range(360))
    # Every customer in C0..C139 has at least one pos and one neg; at least one pair per matched customer must share a batch
    for cid_i in range(140):
        cid = f"C{cid_i}"
        in_same_batch = any(
            any(idx < 220 and pos_c[idx] == cid for idx in b)
            and any(idx >= 220 and neg_c[idx - 220] == cid for idx in b)
            for b in batches
        )
        assert in_same_batch, f"Matched customer {cid} pair was split across batches!"
    # Odd batch size also preserves 100% coverage & zero split pairs
    batches_odd = list(iter_paired_pos_neg_indices(["A", "B", "C", "D"], ["A", "B", "E"], batch_size=3, generator=torch.Generator().manual_seed(7)))
    assert sorted(np.concatenate(batches_odd).tolist()) == list(range(7))
    for cid in ("A", "B"):
        assert any(
            any(idx < 4 and ["A", "B", "C", "D"][idx] == cid for idx in b)
            and any(idx >= 4 and ["A", "B", "E"][idx - 4] == cid for idx in b)
            for b in batches_odd
        )

    # Medium #3: -inf logit on a masked padded row produces finite loss & 0.0 (non-NaN) gradient in float32 & bf16
    for dt in (torch.float32, torch.bfloat16):
        lg = torch.tensor(
            [[0.5] * NUM_CUST_CYCLE_HORIZONS, [-0.5] * NUM_CUST_CYCLE_HORIZONS, [float("-inf")] * NUM_CUST_CYCLE_HORIZONS],
            dtype=dt,
            requires_grad=True,
        )
        tg = torch.tensor(
            [[True] * NUM_CUST_CYCLE_HORIZONS, [False] * NUM_CUST_CYCLE_HORIZONS, [False] * NUM_CUST_CYCLE_HORIZONS],
            dtype=torch.bool,
        )
        vm = torch.tensor(
            [[True] * NUM_CUST_CYCLE_HORIZONS, [True] * NUM_CUST_CYCLE_HORIZONS, [False] * NUM_CUST_CYCLE_HORIZONS],
            dtype=torch.bool,
        )
        gids = torch.tensor([0, 0, -1], dtype=torch.long)
        res = customer_cycle_loss(lg, tg, vm, gids, bce_weight=0.5, pairwise_weight=0.5)
        assert torch.isfinite(res["loss"])
        res["loss"].backward()
        assert lg.grad is not None and torch.isfinite(lg.grad).all()
        assert float(lg.grad[2].abs().max().item()) == 0.0

    # Medium #5: 1 MiB child exception in _run_extra5_and_timing_parallel propagates cleanly without deadlock
    monkeypatch.setattr(nd_mod, "_resolve_safe_fork_workers", lambda *a, **kw: 2)
    monkeypatch.setattr(nd_mod, "compute_extra_cand_5_arrays", lambda **kw: (_ for _ in ()).throw(RuntimeError("E" * (1024 * 1024))))
    monkeypatch.setattr(nd_mod, "compute_replenishment_timing_arrays", lambda **kw: {"train": torch.zeros((1, 4))})
    with pytest.raises(RuntimeError, match="truncated"):
        nd_mod._run_extra5_and_timing_parallel(
            dev_purchases=purch,
            comm_dev_raw=pd.DataFrame(),
            catalogue=cat,
            universe=univ,
            reg_map={},
            ind_map={},
            gap_priors={},
            neg_metas={"train": {"customer_ids": ["C0"]}},
            extra_paths={"train": tmp_path / "e5.npy"},
            timing_paths={"train": tmp_path / "t2.npy"},
            test_start=TEST_START_V2,
        )

    # Low #2: Empty unbought cohort returns None (not 0.0) and unbought_valid_dates == 0
    m_empty = evaluate_confident_predictions(
        logits=np.array([[2.0, 2.0]], dtype=np.float32),
        target_bn=np.array([[True, True]], dtype=bool),
        allowed_bn=np.array([[True, True]], dtype=bool),
        is_negative_date=np.array([False], dtype=bool),
    )
    assert m_empty["unbought_valid_dates"] == 0
    assert m_empty["pos_date_unbought_valid_dates"] == 0
    assert m_empty["unbought_max_prob_mean"] is None
    assert m_empty["unbought_fp_rate@0.5"] is None
    assert m_empty["pos_date_unbought_max_prob_p95"] is None

    # Medium #6: Fully masked row excluded from future-window denominator & pos_window_unbought_max_prob_p95 reported
    n_bn, n_tr_bn, seq_len = 6, 4, 4
    va_base = int((pd.Timestamp("2026-03-01") - PURCHASE_DATE_ORIGIN).days)
    va_p, va_p_c38, va_p_e5 = _make_synthetic_split(n_rows=3, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=False, seed=41)
    va_n, va_n_c38, va_n_e5 = _make_synthetic_split(n_rows=2, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=True, seed=42)
    for m in (va_p, va_n):
        m["text_embedding"] = torch.randn(len(m["customer_ids"]), 1024)
    # Mask ALL candidates on row 0 of va_n to verify exclusion from window_any_buy_roc_auc / date_any_buy_rate
    va_n["allowed_bn"][0] = False
    attr_vocabs = {k: {"X": 1, "<NONE>": 0} for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")}
    sh = {
        "universe": {"num_base_names": n_bn, "trained_base_names": n_tr_bn, "base_names": [f"b{i}" for i in range(n_bn)]},
        "vocabs": {"city_vocab": {"c1": 1, "c2": 2, "c3": 3}, "region_vocab": {"r1": 1, "r2": 2, "r3": 3}, "industry_vocab": {"i1": 1, "i2": 2, "i3": 3}},
        "enrichment": {"product_vocabs": attr_vocabs},
        "prod_inputs": {"text_embedding": torch.randn(n_bn, 1024), "demand_features": torch.rand(n_bn, 12), "attr_ids": {k: torch.zeros(n_bn, dtype=torch.long) for k in attr_vocabs}},
    }
    mh_cfg = {
        **DEFAULT_NEG_DATES_MODEL_CFG,
        "d_model": 32,
        "num_heads": 4,
        "memory_layers": 1,
        "memory_ffn_dim": 64,
        "mlp_widths": (64, 32),
        "seq_len": seq_len,
        "num_item_future_horizons": 4,
        "num_cust_cycle_horizons": 0,
    }
    mdl = _make_wave2_model(sh, mh_cfg, training_aux=False, seed=42, dev=torch.device("cpu"))
    def _mk_mh(n_r: int, pos_row: bool):
        indptr = torch.zeros((4, n_r + 1), dtype=torch.long)
        idxs = []
        for h in range(4):
            lst = []
            for r in range(n_r):
                if pos_row and r == 0:
                    lst.append(0)
                indptr[h, r + 1] = len(lst)
            idxs.append(torch.tensor(lst, dtype=torch.int16))
        return {
            "cust_targets": torch.zeros((n_r, 8), dtype=torch.bool),
            "cust_valid": torch.ones((n_r, 8), dtype=torch.bool),
            "item_valid": torch.ones((n_r, 4), dtype=torch.bool),
            "item_csr_indptr": indptr,
            "item_csr_indices": idxs,
        }

    ev_mh = evaluate_multi_horizon_item_validation(
        mdl,
        va_pos_meta=va_p,
        va_neg_meta=va_n,
        va_pos_cand38_mm=va_p_c38,
        va_pos_extra5_mm=va_p_e5,
        va_neg_cand38_mm=va_n_c38,
        va_neg_extra5_mm=va_n_e5,
        va_pos_mh=_mk_mh(3, pos_row=True),
        va_neg_mh=_mk_mh(2, pos_row=False),
        prod_inputs_dev=sh["prod_inputs"],
        dev=torch.device("cpu"),
        batch_size=4,
    )
    hm0 = ev_mh["1_7d"]
    assert hm0["eligible_target_denominator"] == "query_day_eligible_items_only"
    # 5 total rows, 1 fully masked -> 4 valid dates for window buy rate (1 positive out of 4 = 0.25)
    assert hm0["date_any_buy_rate"] == pytest.approx(0.25)
    assert hm0["pos_window_unbought_valid_dates"] == 1
    assert hm0["pos_window_unbought_max_prob_p95"] is not None


def test_rcr_strict_propriety_cust_mlp_timing_and_mh_aux60_disabled(tmp_path: Path):
    """Verify RCR strict propriety (zero grad at true marginals), 7 cust timing features in MLPs,
    auto-detection of legacy vs 7-cust-MLP checkpoints, aux_60d disabled in MH mode, and cycle head off."""
    from recommender.experiments.v2_full.replenishment_timing import (
        CUST_11_REPLENISHMENT_MLP_INDICES,
        NUM_CAND_43_TIMING_FEATURES,
        NUM_CUST_11_TIMING_FEATURES,
    )
    from recommender.experiments.v2_full.run_v2_full_neg_dates import (
        DEFAULT_NEG_DATES_MODEL_CFG,
        _infer_wave2_cfg_from_state,
        _make_wave2_model,
        evaluate_existing_checkpoint_on_neg_dates,
        train_and_eval_negative_dates,
    )
    from recommender.experiments.v2_full.wave2_utils import WeightedRankerLoss
    from recommender.experiments.v2_full.wave2b_models import strip_wave2b_training_aux
    from recommender.sequences import PURCHASE_DATE_ORIGIN

    # 1. Exact strict propriety check on WeightedRankerLoss(listwise_mode="rcr")
    crit_rcr = WeightedRankerLoss(
        pos_weight=1.0,
        bce_weight=0.7,
        bce_reduction="sum_per_basket",
        listwise_weight=1.0,
        listwise_mode="rcr",
    )
    # 1a. Auditor's 2-product (0.8, 0.2) counterexample
    p_true = torch.tensor([0.8, 0.2], dtype=torch.float64)
    z = torch.logit(p_true).clone().detach().requires_grad_(True)
    y_pair = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
    w_pair = torch.tensor([0.8, 0.2], dtype=torch.float64)
    out = crit_rcr(z.unsqueeze(0).expand(2, 2), y_pair, sample_weight=w_pair)
    out["loss"].backward()
    assert z.grad is not None and float(z.grad.abs().max().item()) < 1e-12

    # 1b. Correlated multi-item baskets + 40% empty dates
    Y = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0]],
        dtype=torch.float64,
    )
    W = torch.tensor([0.40, 0.20, 0.25, 0.15], dtype=torch.float64)
    p_marg = (W[:, None] * Y).sum(dim=0)
    z_m = torch.logit(p_marg).clone().detach().requires_grad_(True)
    out_m = crit_rcr(z_m.unsqueeze(0).expand_as(Y), Y, sample_weight=W)
    out_m["loss"].backward()
    assert z_m.grad is not None and float(z_m.grad.abs().max().item()) < 1e-12

    # 1c. All-empty batch and extreme logits stay finite
    z_e = torch.tensor([[-50.0, -45.0, -6.0]], dtype=torch.float32, requires_grad=True)
    out_e = crit_rcr(z_e, torch.zeros_like(z_e))
    assert torch.isfinite(out_e["loss"]) and float(out_e["list_loss"].item()) == 0.0
    out_e["loss"].backward()
    assert z_e.grad is not None and torch.isfinite(z_e.grad).all()

    # 2. Model wiring: 7 customer replenishment features in Main & Option A MLPs + legacy vs new auto-detection
    n_bn, n_tr_bn, seq_len = 8, 6, 6
    attr_vocabs = {k: {"X": 1, "<NONE>": 0} for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")}
    sh = {
        "universe": {"num_base_names": n_bn, "trained_base_names": n_tr_bn, "base_names": [f"b{i}" for i in range(n_bn)]},
        "vocabs": {"city_vocab": {"c1": 1, "c2": 2, "c3": 3}, "region_vocab": {"r1": 1, "r2": 2, "r3": 3}, "industry_vocab": {"i1": 1, "i2": 2, "i3": 3}},
        "enrichment": {"product_vocabs": attr_vocabs},
        "prod_inputs": {"text_embedding": torch.randn(n_bn, 1024), "demand_features": torch.rand(n_bn, 12), "attr_ids": {k: torch.zeros(n_bn, dtype=torch.long) for k in attr_vocabs}},
    }
    legacy_cfg = {
        **DEFAULT_NEG_DATES_MODEL_CFG,
        "d_model": 32,
        "num_heads": 4,
        "memory_layers": 1,
        "memory_ffn_dim": 64,
        "mlp_widths": (64, 32),
        "seq_len": seq_len,
        "num_candidate_features": 42,
        "num_customer_features": 7,
        "num_pairwise_bias_features": 42,
        "cust_mlp_feature_indices": (),
    }
    leg_m = _make_wave2_model(sh, legacy_cfg, training_aux=False, seed=42, dev=torch.device("cpu"))
    assert leg_m.num_cust_mlp_features == 0
    inferred_leg = _infer_wave2_cfg_from_state(leg_m.state_dict(), DEFAULT_NEG_DATES_MODEL_CFG)
    assert tuple(inferred_leg["cust_mlp_feature_indices"]) == ()
    leg_reload = _make_wave2_model(sh, inferred_leg, training_aux=False, seed=42, dev=torch.device("cpu"))
    leg_reload.load_state_dict(leg_m.state_dict(), strict=True)

    mh_cfg = {
        **DEFAULT_NEG_DATES_MODEL_CFG,
        "d_model": 32,
        "num_heads": 4,
        "memory_layers": 1,
        "memory_ffn_dim": 64,
        "mlp_widths": (64, 32),
        "seq_len": seq_len,
        "num_candidate_features": NUM_CAND_43_TIMING_FEATURES,
        "num_customer_features": NUM_CUST_11_TIMING_FEATURES,
        "num_pairwise_bias_features": NUM_CAND_43_TIMING_FEATURES,
        "cust_mlp_feature_indices": CUST_11_REPLENISHMENT_MLP_INDICES,
        "aux_60d_enabled": False,
        "num_item_future_horizons": 4,
        "num_cust_cycle_horizons": 0,
    }
    new_m = _make_wave2_model(sh, mh_cfg, training_aux=True, seed=42, dev=torch.device("cpu"))
    assert new_m.num_cust_mlp_features == 7
    assert new_m.option_a_head is not None and new_m.option_a_head.num_cust_mlp_features == 7
    assert new_m.aux_60d_head is None and new_m.option_a_head.aux_60d_head is None
    assert new_m.customer_cycle_head is None
    inferred_new = _infer_wave2_cfg_from_state(strip_wave2b_training_aux(new_m.state_dict()), {"d_model": 32, "mlp_widths": (64, 32)})
    assert tuple(inferred_new["cust_mlp_feature_indices"]) == CUST_11_REPLENISHMENT_MLP_INDICES
    new_reload = _make_wave2_model(sh, inferred_new, training_aux=False, seed=42, dev=torch.device("cpu"))
    new_reload.load_state_dict(strip_wave2b_training_aux(new_m.state_dict()), strict=True)

    # 3. 1-epoch smoke train + eval with RCR, 7 cust MLP timing features, aux_60d=False, cycle head off
    tr_base = int((pd.Timestamp("2025-09-01") - PURCHASE_DATE_ORIGIN).days)
    va_base = int((pd.Timestamp("2026-03-01") - PURCHASE_DATE_ORIGIN).days)
    tr_p, tr_p_c38, tr_p_e5 = _make_synthetic_split(n_rows=8, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=tr_base, is_neg=False, seed=51)
    tr_n, tr_n_c38, tr_n_e5 = _make_synthetic_split(n_rows=8, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=tr_base, is_neg=True, seed=52)
    va_p, va_p_c38, va_p_e5 = _make_synthetic_split(n_rows=6, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=False, seed=53)
    va_n, va_n_c38, va_n_e5 = _make_synthetic_split(n_rows=6, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=True, seed=54)
    for m in (tr_p, tr_n, va_p, va_n):
        m["text_embedding"] = torch.randn(len(m["customer_ids"]), 1024)

    def _mk_mh(n_r: int):
        indptr = torch.zeros((4, n_r + 1), dtype=torch.long)
        idxs = []
        for h in range(4):
            lst = []
            for r in range(n_r):
                if (r + h) % 3 == 0:
                    lst.append((r + h) % n_tr_bn)
                indptr[h, r + 1] = len(lst)
            idxs.append(torch.tensor(lst, dtype=torch.int16))
        return {
            "cust_targets": torch.zeros((n_r, 8), dtype=torch.bool),
            "cust_valid": torch.ones((n_r, 8), dtype=torch.bool),
            "item_valid": torch.ones((n_r, 4), dtype=torch.bool),
            "item_csr_indptr": indptr,
            "item_csr_indices": idxs,
        }

    mh_bundle = {"pos_train": _mk_mh(8), "neg_train": _mk_mh(8), "pos_val": _mk_mh(6), "neg_val": _mk_mh(6)}
    out_dir = tmp_path / "rcr_mh_out"
    summary = train_and_eval_negative_dates(
        run_name="rcr_mh_smoke",
        shared_meta=sh,
        tr_pos_meta=tr_p,
        va_pos_meta=va_p,
        neg_tr_meta=tr_n,
        neg_va_meta=va_n,
        tr_pos_cand38_mm=tr_p_c38,
        va_pos_cand38_mm=va_p_c38,
        tr_pos_extra5_mm=tr_p_e5,
        va_pos_extra5_mm=va_p_e5,
        neg_tr_cand38_mm=tr_n_c38,
        neg_va_cand38_mm=va_n_c38,
        neg_tr_extra5_mm=tr_n_e5,
        neg_va_extra5_mm=va_n_e5,
        multi_horizon_data=mh_bundle,
        cust_cycle_bce_weight=0.0,
        cust_cycle_pair_weight=0.0,
        listwise_mode="rcr",
        model_cfg=mh_cfg,
        gap_priors=None,
        out_dir=out_dir,
        seed=42,
        epochs=1,
        batch_size=8,
        dev=torch.device("cpu"),
    )
    assert summary["loss_config"]["listwise_mode"] == "rcr"
    assert summary["loss_config"]["aux_60d_enabled"] is False
    ev_rep = evaluate_existing_checkpoint_on_neg_dates(
        out_dir / "best_calibrated.pt",
        shared_meta=sh,
        va_pos_meta=va_p,
        neg_va_meta=va_n,
        va_pos_cand38_mm=va_p_c38,
        va_pos_extra5_mm=va_p_e5,
        neg_va_cand38_mm=va_n_c38,
        neg_va_extra5_mm=va_n_e5,
        multi_horizon_data=mh_bundle,
        model_cfg=mh_cfg,
        gap_priors=None,
        dev=torch.device("cpu"),
        batch_size=8,
    )
    assert ev_rep["inferred_feature_dims"]["num_cust_mlp_features"] == 7
    assert set(ev_rep["evaluation"]["item_horizon_metrics"].keys()) == {"1_7d", "8_16d", "17_30d", "31_60d"}


def test_opt_a_zero_unseen_bce_weight_and_routed_noisy_or():
    """Verify Option A zero-unseen BCE weighting covers repeat-only positive orders AND negative dates (1d + MH)."""
    from recommender.experiments.v2_full.multi_horizon import compute_multi_horizon_item_losses
    from recommender.experiments.v2_full.run_v2_full_wave2 import compute_wave2_weighted_separated_losses

    # Row 0: returning basket with unseen buy (pos unseen);
    # Row 1: repeat-only returning positive basket (ZERO unseen buys, is_negative_date=False!);
    # Row 2: negative date (ZERO unseen buys, is_negative_date=True).
    main_lg = torch.tensor([[0.2, -0.3, -1.0, -1.0], [1.2, -0.5, -0.8, -0.9], [-0.4, -0.7, -0.6, -0.5]], requires_grad=True)
    unseen_lg = torch.tensor([[-1.0, -1.0, 0.5, -0.4], [-1.0, -1.0, 0.8, 0.7], [-1.0, -1.0, 0.6, 0.4]], requires_grad=True)
    allowed = torch.ones((3, 4), dtype=torch.bool)
    unseen = torch.tensor([[False, False, True, True]] * 3)
    target = torch.tensor(
        [
            [False, False, True, False],  # unseen buy
            [True, False, False, False],  # repeat-only positive order!
            [False, False, False, False],  # negative date
        ],
        dtype=torch.bool,
    )
    aux60 = torch.zeros_like(target)
    full_w = torch.zeros((3,), dtype=torch.bool)
    first_obs = torch.zeros((3,), dtype=torch.bool)
    is_neg = torch.tensor([False, False, True], dtype=torch.bool)

    main_fn = WeightedRankerLoss(
        pos_weight=1.0, bce_weight=0.7, bce_reduction="sum_per_basket", listwise_weight=1.0, listwise_mode="rcr",
    )
    opt_a_full = WeightedRankerLoss(
        pos_weight=1.0, bce_weight=0.7, bce_reduction="sum_per_basket", listwise_weight=1.0, listwise_mode="rcr",
        neg_date_bce_multiplier=1.0,
    )
    opt_a_025 = WeightedRankerLoss(
        pos_weight=1.0, bce_weight=0.7, bce_reduction="sum_per_basket", listwise_weight=1.0, listwise_mode="rcr",
        neg_date_bce_multiplier=0.25,
    )

    out_base = compute_wave2_weighted_separated_losses(
        main_logits=main_lg, main_aux_60d_logits=None, gen_unseen_logits=unseen_lg, gen_unseen_aux_60d_logits=None,
        allowed_bn=allowed, unseen_bn=unseen, target_bn=target, aux_60d_bn=aux60, full_window=full_w,
        first_observed=first_obs, main_loss_fn=main_fn, main_aux_loss_fn=main_fn,
        unseen_next_loss_fn=opt_a_full, unseen_60d_loss_fn=opt_a_full, separated_main_targets=True,
        is_negative_date=is_neg, include_all_negative_in_unseen=True, unseen_zero_target_bce_mask=False,
    )
    out_025_dyn = compute_wave2_weighted_separated_losses(
        main_logits=main_lg, main_aux_60d_logits=None, gen_unseen_logits=unseen_lg, gen_unseen_aux_60d_logits=None,
        allowed_bn=allowed, unseen_bn=unseen, target_bn=target, aux_60d_bn=aux60, full_window=full_w,
        first_observed=first_obs, main_loss_fn=main_fn, main_aux_loss_fn=main_fn,
        unseen_next_loss_fn=opt_a_025, unseen_60d_loss_fn=opt_a_025, separated_main_targets=True,
        is_negative_date=is_neg, include_all_negative_in_unseen=True, unseen_zero_target_bce_mask=True,
        static_shapes=False,
    )
    out_025_static = compute_wave2_weighted_separated_losses(
        main_logits=main_lg, main_aux_60d_logits=None, gen_unseen_logits=unseen_lg, gen_unseen_aux_60d_logits=None,
        allowed_bn=allowed, unseen_bn=unseen, target_bn=target, aux_60d_bn=aux60, full_window=full_w,
        first_observed=first_obs, main_loss_fn=main_fn, main_aux_loss_fn=main_fn,
        unseen_next_loss_fn=opt_a_025, unseen_60d_loss_fn=opt_a_025, separated_main_targets=True,
        is_negative_date=is_neg, include_all_negative_in_unseen=True, unseen_zero_target_bce_mask=True,
        static_shapes=True,
    )
    # Main loss is completely identical; static & dynamic paths match identically.
    assert float(out_base["main_loss"].detach()) == pytest.approx(float(out_025_dyn["main_loss"].detach()), rel=1e-6)
    assert float(out_025_dyn["option_a_loss"].detach()) == pytest.approx(float(out_025_static["option_a_loss"].detach()), rel=1e-6)

    # Verify repeat-only positive row (Row 1) WAS downweighted to 0.25x (differs from using is_negative_date alone!)
    out_025_neg_only = compute_wave2_weighted_separated_losses(
        main_logits=main_lg, main_aux_60d_logits=None, gen_unseen_logits=unseen_lg, gen_unseen_aux_60d_logits=None,
        allowed_bn=allowed, unseen_bn=unseen, target_bn=target, aux_60d_bn=aux60, full_window=full_w,
        first_observed=first_obs, main_loss_fn=main_fn, main_aux_loss_fn=main_fn,
        unseen_next_loss_fn=opt_a_025, unseen_60d_loss_fn=opt_a_025, separated_main_targets=True,
        is_negative_date=is_neg, include_all_negative_in_unseen=True, unseen_zero_target_bce_mask=False,
    )
    assert float(out_025_dyn["option_a_loss"].detach()) != pytest.approx(
        float(out_025_neg_only["option_a_loss"].detach()), rel=1e-3
    )

    # Verify multi-horizon Option A uses unseen_horizon_loss_fn (0.25x on zero-unseen rows) while Main stays 1.0x
    mh_main_lg = main_lg.detach().unsqueeze(-1).repeat(1, 1, 4)
    mh_un_lg = unseen_lg.detach().unsqueeze(-1).repeat(1, 1, 4)
    mh_tgt = target.unsqueeze(1).repeat(1, 4, 1)
    mh_val = torch.ones((3, 4), dtype=torch.bool)
    h_main_fn = WeightedRankerLoss(pos_weight=1.0, bce_weight=0.15, bce_reduction="sum_per_basket", listwise_weight=0.15, listwise_mode="rcr")
    h_un_fn = WeightedRankerLoss(pos_weight=1.0, bce_weight=0.15, bce_reduction="sum_per_basket", listwise_weight=0.15, listwise_mode="rcr", neg_date_bce_multiplier=0.25)
    l_mh_same = compute_multi_horizon_item_losses(
        main_horizon_logits=mh_main_lg, unseen_horizon_logits=mh_un_lg, item_targets=mh_tgt, item_valid=mh_val,
        allowed_bn=allowed, unseen_bn=unseen, first_observed=first_obs, horizon_loss_fn=h_main_fn,
    )
    l_mh_025 = compute_multi_horizon_item_losses(
        main_horizon_logits=mh_main_lg, unseen_horizon_logits=mh_un_lg, item_targets=mh_tgt, item_valid=mh_val,
        allowed_bn=allowed, unseen_bn=unseen, first_observed=first_obs, horizon_loss_fn=h_main_fn,
        unseen_horizon_loss_fn=h_un_fn,
    )
    assert torch.isfinite(l_mh_025) and float(l_mh_025) != pytest.approx(float(l_mh_same), rel=1e-3)


def test_repeat_rich_44_cust14_causality_and_end_to_end_smoke(tmp_path: Path):
    """Verify cand_44 + CUST_14 exact causality, Option A col-43 exclusion, and strict=True train+eval roundtrip."""
    from recommender.experiments.v2_full.replenishment_timing import (
        CAND_44_REPEAT_RICH_FEATURE_NAMES,
        CUST_14_REPLENISHMENT_MLP_INDICES,
        NUM_CAND_44_FEATURES,
        NUM_CUST_14_TIMING_FEATURES,
        assemble_cand_44_repeat_rich,
        compute_repeat_rich_arrays,
        compute_train_only_replenishment_priors,
    )
    from recommender.experiments.v2_full.run_v2_full_neg_dates import (
        evaluate_existing_checkpoint_on_neg_dates,
        train_and_eval_negative_dates,
    )

    # 1. Exact causal formula check: 12 orders for C1 (P0 bought only in first 2 orders -> last10_share = 0.0;
    #    P1 bought in 5 of the last 10 orders -> last10_share = 0.5; same-day buy on q_day MUST NOT leak!)
    catalogue = pd.DataFrame(
        {
            "product_id": ["P0", "P1"],
            "product_name": ["Oil A 20L", "Oil B 20L"],
            "base_name": ["oil a", "oil b"],
            "product_category": ["CAT1", "CAT1"],
            "item_type": ["ТОВАР", "ТОВАР"],
            "is_blocked": [False, False],
        }
    )
    rows = []
    base_ts = pd.Timestamp("2025-06-01")
    for k in range(12):
        dt = base_ts + pd.Timedelta(days=10 * k)
        if k < 2:
            rows.append({"customer_id": "C1", "purchase_date": dt, "product_id": "P0", "quantity": 1.0})
        else:
            pid = "P1" if (k % 2 == 0) else "P0_UNUSED"
            if pid == "P1":
                rows.append({"customer_id": "C1", "purchase_date": dt, "product_id": "P1", "quantity": 1.0})
            else:
                # Customer still placed an order (counting toward last 10 orders) without P0 or P1
                rows.append({"customer_id": "C1", "purchase_date": dt, "product_id": "P_OTHER", "quantity": 1.0})
    q_ts = base_ts + pd.Timedelta(days=120)  # 10 days after 12th order (k=11 at day 110)
    # Same-day purchase of P0 on q_ts MUST NOT leak into strictly < q_day features!
    rows.append({"customer_id": "C1", "purchase_date": q_ts, "product_id": "P0", "quantity": 9.0})
    dev_df = pd.DataFrame(rows)
    univ = build_base_name_universe(["P0", "P1"], catalogue, dev_df, train_cutoff=TRAIN_CUTOFF_V2)
    priors = compute_train_only_replenishment_priors(dev_df, univ, catalogue, train_cutoff=TRAIN_CUTOFF_V2)
    q_day = int((q_ts - PURCHASE_DATE_ORIGIN).days)
    splits = {
        "val": {
            "customer_ids": ["C1"],
            "prediction_days": torch.tensor([q_day], dtype=torch.float32),
            "allowed_bn": torch.ones((1, 2), dtype=torch.bool),
        }
    }
    out_p = tmp_path / "rr_item.npy"
    ce3_dict = compute_repeat_rich_arrays(
        dev_purchases=dev_df, catalogue=catalogue, universe=univ, priors=priors,
        splits=splits, item_out_paths={"val": out_p}, test_start=TEST_START_V2,
    )
    l10 = np.load(out_p)
    assert l10.shape == (1, 2)
    # P0 was only bought in orders 0, 1 (NOT in last 10 orders 2..11), and same-day P0 buy did NOT leak!
    assert float(l10[0, 0]) == pytest.approx(0.0, abs=1e-4)
    # P1 was bought in orders 2, 4, 6, 8, 10 -> 5 / 10 = 0.5
    assert float(l10[0, 1]) == pytest.approx(0.5, abs=1e-3)
    ce3 = ce3_dict["val"][0].numpy()
    # Perfect 10-day regular customer: c_med=10, c_sigma=3.0 (min_std) -> regularity = 10 / 13
    assert float(ce3[0]) == pytest.approx(10.0 / 13.0, rel=1e-3)
    assert 0.0 < float(ce3[1]) <= 1.0  # max_item_cycle_peak
    assert 0.0 < float(ce3[2]) <= 1.0  # log1p_sum_item_peak_norm

    # Verify assemble_cand_44_repeat_rich preserves cols 5..41 verbatim (Option A never sees col 43)
    c43 = np.random.default_rng(1).random((1, 2, 43)).astype(np.float32)
    c44 = assemble_cand_44_repeat_rich(c43, l10)
    assert c44.shape == (1, 2, 44)
    assert CAND_44_REPEAT_RICH_FEATURE_NAMES[43] == "user_bn_last_10_ord_share"
    assert np.allclose(c44[..., 5:42], c43[..., 5:42])
    assert np.allclose(c44[..., 43], l10.astype(np.float32))

    # 2. End-to-end 1-epoch train + strict=True checkpoint reload for cand_44 + CUST_14 + MH + optA025 + nor05
    n_bn, n_tr_bn, seq_len = 12, 10, 8
    tr_base = int((pd.Timestamp("2025-11-01") - PURCHASE_DATE_ORIGIN).days)
    va_base = int((pd.Timestamp("2026-03-01") - PURCHASE_DATE_ORIGIN).days)
    tr_p, tr_p_c38, tr_p_e5 = _make_synthetic_split(
        n_rows=8, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=tr_base, is_neg=False, seed=111
    )
    tr_n, tr_n_c38, tr_n_e5 = _make_synthetic_split(
        n_rows=8, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=tr_base, is_neg=True, seed=112
    )
    va_p, va_p_c38, va_p_e5 = _make_synthetic_split(
        n_rows=6, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=False, seed=113
    )
    va_n, va_n_c38, va_n_e5 = _make_synthetic_split(
        n_rows=6, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=True, seed=114
    )
    for m in (tr_p, tr_n, va_p, va_n):
        m["text_embedding"] = torch.randn(len(m["customer_ids"]), 1024)
    attr_vocabs = {k: {"X": 1, "<NONE>": 0} for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")}
    sh = {
        "universe": {"num_base_names": n_bn, "trained_base_names": n_tr_bn, "base_names": [f"b{i}" for i in range(n_bn)]},
        "vocabs": {"city_vocab": {"c1": 1, "c2": 2, "c3": 3}, "region_vocab": {"r1": 1, "r2": 2, "r3": 3}, "industry_vocab": {"i1": 1, "i2": 2, "i3": 3}},
        "enrichment": {"product_vocabs": attr_vocabs},
        "prod_inputs": {"text_embedding": torch.randn(n_bn, 1024), "demand_features": torch.rand(n_bn, 12), "attr_ids": {k: torch.zeros(n_bn, dtype=torch.long) for k in attr_vocabs}},
    }
    rr_cfg = {
        **DEFAULT_NEG_DATES_MODEL_CFG,
        "d_model": 32,
        "num_heads": 4,
        "memory_layers": 1,
        "memory_ffn_dim": 64,
        "mlp_widths": (64, 32),
        "seq_len": seq_len,
        "use_replenishment_timing_43": True,
        "use_repeat_rich_44": True,
        "num_candidate_features": NUM_CAND_44_FEATURES,
        "num_customer_features": NUM_CUST_14_TIMING_FEATURES,
        "num_pairwise_bias_features": NUM_CAND_44_FEATURES,
        "cust_mlp_feature_indices": CUST_14_REPLENISHMENT_MLP_INDICES,
        "aux_60d_enabled": False,
        "num_item_future_horizons": 4,
        "num_cust_cycle_horizons": 0,
    }

    def _mk_mh(n_r: int):
        indptr = torch.zeros((4, n_r + 1), dtype=torch.int64)
        idxs = []
        for h in range(4):
            lst = []
            for r in range(n_r):
                if (r + h) % 3 == 0:
                    lst.append((r + h) % n_tr_bn)
                indptr[h, r + 1] = len(lst)
            idxs.append(torch.tensor(lst, dtype=torch.int16))
        return {
            "cust_targets": torch.zeros((n_r, 8), dtype=torch.bool),
            "cust_valid": torch.ones((n_r, 8), dtype=torch.bool),
            "item_valid": torch.ones((n_r, 4), dtype=torch.bool),
            "item_csr_indptr": indptr,
            "item_csr_indices": idxs,
        }

    mh_bundle = {"pos_train": _mk_mh(8), "neg_train": _mk_mh(8), "pos_val": _mk_mh(6), "neg_val": _mk_mh(6)}
    out_dir = tmp_path / "rr44_out"
    summary = train_and_eval_negative_dates(
        run_name="rr44_smoke",
        shared_meta=sh,
        tr_pos_meta=tr_p,
        va_pos_meta=va_p,
        neg_tr_meta=tr_n,
        neg_va_meta=va_n,
        tr_pos_cand38_mm=tr_p_c38,
        va_pos_cand38_mm=va_p_c38,
        tr_pos_extra5_mm=tr_p_e5,
        va_pos_extra5_mm=va_p_e5,
        neg_tr_cand38_mm=tr_n_c38,
        neg_va_cand38_mm=va_n_c38,
        neg_tr_extra5_mm=tr_n_e5,
        neg_va_extra5_mm=va_n_e5,
        multi_horizon_data=mh_bundle,
        opt_a_zero_unseen_bce_weight=0.25,
        listwise_mode="rcr",
        model_cfg=rr_cfg,
        gap_priors=None,
        out_dir=out_dir,
        seed=42,
        epochs=1,
        batch_size=8,
        dev=torch.device("cpu"),
    )
    assert summary["loss_config"]["opt_a_zero_unseen_bce_weight"] == pytest.approx(0.25)
    ev_rep = evaluate_existing_checkpoint_on_neg_dates(
        out_dir / "best_calibrated.pt",
        shared_meta=sh,
        va_pos_meta=va_p,
        neg_va_meta=va_n,
        va_pos_cand38_mm=va_p_c38,
        va_pos_extra5_mm=va_p_e5,
        neg_va_cand38_mm=va_n_c38,
        neg_va_extra5_mm=va_n_e5,
        multi_horizon_data=mh_bundle,
        model_cfg=DEFAULT_NEG_DATES_MODEL_CFG,  # verify auto-detection from checkpoint weights alone!
        gap_priors=None,
        dev=torch.device("cpu"),
        batch_size=8,
    )
    dims = ev_rep["inferred_feature_dims"]
    assert dims["num_candidate_features"] == 44
    assert dims["num_customer_features"] == 14
    assert dims["num_cust_mlp_features"] == 10
    assert dims["num_item_future_horizons"] == 4


def test_repeat_rich_cache_builder_import_priors_identity_and_unmapped_order_parity(tmp_path: Path, monkeypatch):
    """Regression test for P1 ImportError, P2 stale priors cache identity, and P2 unmapped order-day parity."""
    from recommender.experiments.v2_full import replenishment_timing as rt_mod
    from recommender.experiments.v2_full.demo_engine import V2FullLiveDemoEngine
    from recommender.experiments.v2_full.replenishment_timing import (
        build_or_load_repeat_rich_cache,
        load_repeat_rich_cache,
    )

    items_csv = tmp_path / "items.csv"
    catalogue = pd.DataFrame(
        {
            "product_id": ["P0", "P1"],
            "product_name": ["Oil A 20L", "Oil B 20L"],
            "base_name": ["oil a", "oil b"],
            "product_category": ["CAT1", "CAT1"],
            "item_type": ["ТОВАР", "ТОВАР"],
            "is_blocked": [False, False],
        }
    )
    catalogue.to_csv(items_csv, index=False)
    monkeypatch.setattr(rt_mod, "load_product_catalogue", lambda _p: catalogue)

    # C1: single-order customer (depends directly on global_cust_median_gap_days prior!)
    # C2: 1 mapped order-day (P0) + 2 unmapped order-days (P_UNMAPPED) -> last_10_ord_share for P0 MUST be 1/3!
    dev_df = pd.DataFrame(
        [
            {"customer_id": "C1", "purchase_date": pd.Timestamp("2025-10-01"), "product_id": "P0", "quantity": 1.0},
            {"customer_id": "C2", "purchase_date": pd.Timestamp("2025-10-01"), "product_id": "P0", "quantity": 1.0},
            {"customer_id": "C2", "purchase_date": pd.Timestamp("2025-10-10"), "product_id": "P_UNMAPPED", "quantity": 1.0},
            {"customer_id": "C2", "purchase_date": pd.Timestamp("2025-10-20"), "product_id": "P_UNMAPPED", "quantity": 1.0},
        ]
    )
    univ = build_base_name_universe(["P0", "P1"], catalogue, dev_df, train_cutoff=TRAIN_CUTOFF_V2)
    sh = {"universe": univ}
    q_ts = pd.Timestamp("2026-03-01")  # Val date (>= TRAIN_CUTOFF_V2) so frozen priors are used directly
    q_day = int((q_ts - PURCHASE_DATE_ORIGIN).days)
    splits = {
        "pos_val": {
            "customer_ids": ["C1", "C2"],
            "prediction_days": torch.tensor([q_day, q_day], dtype=torch.float32),
            "allowed_bn": torch.ones((2, 2), dtype=torch.bool),
        }
    }
    priors_a = {
        "train_cutoff": str(TRAIN_CUTOFF_V2),
        "min_observations": 5,
        "global_cust_median_gap_days": 15.0,
        "global_cust_std_gap_days": 15.0,
        "product_median_gap_days": np.array([20.0, 20.0], dtype=np.float32),
        "product_std_gap_days": np.array([10.0, 10.0], dtype=np.float32),
    }
    priors_b = {**priors_a, "global_cust_median_gap_days": 45.0}

    # P1: Calling build_or_load_repeat_rich_cache directly must NOT raise ImportError
    dir_a, man_a = build_or_load_repeat_rich_cache(
        shared_meta=sh, priors=priors_a, splits=splits,
        prepared_root=tmp_path, raw_items_path=items_csv, dev_purchases=dev_df,
    )
    cust_a, item_a = load_repeat_rich_cache(dir_a, ["pos_val"])
    assert float(cust_a["pos_val"][0, 0]) == pytest.approx(15.0 / 30.0, rel=1e-4)  # 0.50
    assert float(item_a["pos_val"][1, 0]) == pytest.approx(1.0 / 3.0, abs=1e-3)   # C2: 1 mapped / 3 total orders

    # P2: Changing priors MUST change cache identity and recompute regularity -> 45 / 60 = 0.75
    dir_b, man_b = build_or_load_repeat_rich_cache(
        shared_meta=sh, priors=priors_b, splits=splits,
        prepared_root=tmp_path, raw_items_path=items_csv, dev_purchases=dev_df,
    )
    assert man_b["identity"] != man_a["identity"]
    cust_b, _ = load_repeat_rich_cache(dir_b, ["pos_val"])
    assert float(cust_b["pos_val"][0, 0]) == pytest.approx(45.0 / 60.0, rel=1e-4)  # 0.75

    # P2: Demo engine must count ALL order-days (including unmapped items) matching repeat_rich_v1 cache (1/3)
    eng = object.__new__(V2FullLiveDemoEngine)
    eng.catalogue = catalogue
    eng.universe = univ
    eng.dev_purchases = dev_df.copy()
    eng.company_map = {}
    eng.customer_ids = ["C1", "C2"]
    eng.pred_days_np = np.array([q_day, q_day], dtype=np.int64)
    eng.n_cases = 2
    eng.n_bn = 2
    eng._fb_cust_med = 15.0
    eng._fb_cust_std = 15.0
    eng._prod_med_prior = np.array([20.0, 20.0], dtype=np.float32)
    eng._prod_std_prior = np.array([10.0, 10.0], dtype=np.float32)
    eng._init_live_inference_indices()
    _, _, _, demo_l10, _, _ = eng._compute_live_timing_for_query("C2", q_day, q_ts, allowed_row=np.ones(2, dtype=bool))
    assert float(demo_l10[0]) == pytest.approx(float(item_a["pos_val"][1, 0]), abs=1e-3)


def test_load_all_cleaned_purchases_preserves_leading_zeros_and_prepare_sha_guard(tmp_path: Path):
    """Regression test for P2 leading-zero ID preservation & P1 corrupted cand_38 SHA detection."""
    from recommender.experiments.roadmap_v2.evaluate_stage5_test import load_all_cleaned_purchases
    from recommender.experiments.roadmap_v2.native_base_name import (
        CANDIDATE_38_FEATURE_NAMES,
        CUSTOMER_DYNAMIC_11_FEATURE_NAMES,
    )
    from recommender.experiments.v2_full.prepare_v2_full import load_prepared_metadata

    csv_p = tmp_path / "cleaned.csv"
    csv_p.write_text(
        "customer_id,product_id,purchase_date,quantity\n001,007,2025-05-01,2\n1,7,2025-05-02,3\n",
        encoding="utf-8",
    )
    df = load_all_cleaned_purchases(csv_p)
    assert set(df["customer_id"].tolist()) == {"001", "1"}
    assert set(df["product_id"].tolist()) == {"007", "7"}

    # Verify load_prepared_metadata rejects a corrupted cand_38.npy when cand_38_sha256 is recorded
    prep = tmp_path / "prep"
    prep.mkdir()
    cand_tr = prep / "train_cand_38.npy"
    cand_va = prep / "val_cand_38.npy"
    np.save(cand_tr, np.zeros((2, 2, 38), dtype=np.float16))
    np.save(cand_va, np.zeros((2, 2, 38), dtype=np.float16))
    torch.save(
        {
            "train_cutoff": str(TRAIN_CUTOFF_V2),
            "test_start": str(TEST_START_V2),
            "universe": {"num_base_names": 2},
        },
        prep / "shared_meta.pt",
    )
    tr_day = int((pd.Timestamp("2025-10-01") - PURCHASE_DATE_ORIGIN).days)
    va_day = int((pd.Timestamp("2026-03-01") - PURCHASE_DATE_ORIGIN).days)
    for name, p_day, c_path, sha in (
        ("train", tr_day, cand_tr, "deadbeef" * 8),
        ("val", va_day, cand_va, None),
    ):
        torch.save(
            {
                "customer_ids": ["C1", "C2"],
                "prediction_days": torch.tensor([p_day, p_day], dtype=torch.float32),
                "allowed_bn": torch.ones((2, 2), dtype=torch.bool),
                "target_bn": torch.zeros((2, 2), dtype=torch.bool),
                "new_target_bn": torch.zeros((2, 2), dtype=torch.bool),
                "unseen_bn": torch.ones((2, 2), dtype=torch.bool),
                "first_observed": torch.zeros((2,), dtype=torch.bool),
                "attention_mask": torch.ones((2, 4), dtype=torch.long),
                "seq_purchase_dates": torch.zeros((2, 4), dtype=torch.float32),
                "familiarity_bn": torch.zeros((2, 2, 4), dtype=torch.float32),
                "feature_names": CANDIDATE_38_FEATURE_NAMES,
                "customer_feature_names": CUSTOMER_DYNAMIC_11_FEATURE_NAMES,
                "cand_38_path": str(c_path),
                **({"cand_38_sha256": sha} if sha else {}),
                "tabular_features": torch.zeros((2, 11), dtype=torch.float32),
            },
            prep / f"{name}_meta.pt",
        )
    with pytest.raises(ValueError, match="SHA-256 integrity check"):
        load_prepared_metadata(prep)


def test_weighted_ranker_loss_bce_denom_uses_unmodified_base_weights():
    """Verify neg_date_bce_multiplier scales empty rows strictly in the numerator (mixed & all-zero batches)."""
    from recommender.experiments.v2_full.wave2_utils import WeightedRankerLoss

    torch.manual_seed(7)
    logits = torch.randn((4, 6), dtype=torch.float32)
    targets = torch.zeros((4, 6), dtype=torch.float32)
    targets[0, 1] = 1.0  # Row 0 has a positive; Rows 1..3 are zero-target rows
    weights = torch.tensor([1.5, 0.8, 1.2, 0.5], dtype=torch.float32)

    for reduction in ("sum_per_basket", "mean"):
        fn_1 = WeightedRankerLoss(
            pos_weight=1.0, bce_weight=1.0, bce_reduction=reduction, listwise_weight=0.0, neg_date_bce_multiplier=1.0
        )
        fn_half = WeightedRankerLoss(
            pos_weight=1.0, bce_weight=1.0, bce_reduction=reduction, listwise_weight=0.0, neg_date_bce_multiplier=0.5
        )
        l1 = logits.clone().detach().requires_grad_(True)
        l2 = logits.clone().detach().requires_grad_(True)
        o1 = fn_1(l1, targets, sample_weight=weights)["bce_loss"]
        o2 = fn_half(l2, targets, sample_weight=weights)["bce_loss"]
        g1 = torch.autograd.grad(o1, l1)[0]
        g2 = torch.autograd.grad(o2, l2)[0]
        # Positive row gradient MUST be unchanged (1.0x, never inflated!); empty rows MUST be exact 0.5x.
        assert torch.allclose(g2[0], g1[0], atol=1e-6, rtol=1e-6)
        assert torch.allclose(g2[1:], 0.5 * g1[1:], atol=1e-6, rtol=1e-6)
        assert float(o2.detach()) < float(o1.detach())

        # All-zero batch edge case: 0.5x MUST NOT cancel out in the denominator!
        zeros_t = torch.zeros_like(targets)
        z_loss_1 = float(fn_1(logits, zeros_t, sample_weight=weights)["bce_loss"].detach())
        z_loss_half = float(fn_half(logits, zeros_t, sample_weight=weights)["bce_loss"].detach())
        assert z_loss_half == pytest.approx(0.5 * z_loss_1, rel=1e-6)


def test_opt_a_listwise_weight_and_two_row_epoch_logging(tmp_path: Path, capsys):
    """Verify --opt-a-listwise-weight wiring, loss_config recording, and 2-row per-epoch CLI printout."""
    from recommender.experiments.v2_full.run_v2_full_neg_dates import (
        DEFAULT_NEG_DATES_MODEL_CFG,
        train_and_eval_negative_dates,
    )

    n_bn, n_tr_bn, seq_len = 12, 10, 8
    tr_base = int((pd.Timestamp("2025-11-01") - PURCHASE_DATE_ORIGIN).days)
    va_base = int((pd.Timestamp("2026-03-01") - PURCHASE_DATE_ORIGIN).days)
    tr_p, tr_p_c38, tr_p_e5 = _make_synthetic_split(
        n_rows=8, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=tr_base, is_neg=False, seed=211
    )
    tr_n, tr_n_c38, tr_n_e5 = _make_synthetic_split(
        n_rows=8, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=tr_base, is_neg=True, seed=212
    )
    va_p, va_p_c38, va_p_e5 = _make_synthetic_split(
        n_rows=6, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=False, seed=213
    )
    va_n, va_n_c38, va_n_e5 = _make_synthetic_split(
        n_rows=6, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=True, seed=214
    )
    for m in (tr_p, tr_n, va_p, va_n):
        m["text_embedding"] = torch.randn(len(m["customer_ids"]), 1024)
    attr_vocabs = {
        k: {"X": 1, "<NONE>": 0}
        for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")
    }
    sh = {
        "universe": {"num_base_names": n_bn, "trained_base_names": n_tr_bn, "base_names": [f"b{i}" for i in range(n_bn)]},
        "vocabs": {
            "city_vocab": {"c1": 1, "c2": 2, "c3": 3},
            "region_vocab": {"r1": 1, "r2": 2, "r3": 3},
            "industry_vocab": {"i1": 1, "i2": 2, "i3": 3},
        },
        "enrichment": {"product_vocabs": attr_vocabs},
        "prod_inputs": {
            "text_embedding": torch.randn(n_bn, 1024),
            "demand_features": torch.rand(n_bn, 12),
            "attr_ids": {k: torch.zeros(n_bn, dtype=torch.long) for k in attr_vocabs},
        },
    }
    cfg = {
        **DEFAULT_NEG_DATES_MODEL_CFG,
        "d_model": 32,
        "num_heads": 4,
        "memory_layers": 1,
        "memory_ffn_dim": 64,
        "mlp_widths": (64, 32),
        "seq_len": seq_len,
        "aux_60d_enabled": False,
        "num_item_future_horizons": 0,
        "num_cust_cycle_horizons": 0,
    }
    summary = train_and_eval_negative_dates(
        run_name="smoke_optA_lw4",
        shared_meta=sh,
        tr_pos_meta=tr_p,
        va_pos_meta=va_p,
        neg_tr_meta=tr_n,
        neg_va_meta=va_n,
        tr_pos_cand38_mm=tr_p_c38,
        va_pos_cand38_mm=va_p_c38,
        tr_pos_extra5_mm=tr_p_e5,
        va_pos_extra5_mm=va_p_e5,
        neg_tr_cand38_mm=tr_n_c38,
        neg_va_cand38_mm=va_n_c38,
        neg_tr_extra5_mm=tr_n_e5,
        neg_va_extra5_mm=va_n_e5,
        model_cfg=cfg,
        out_dir=tmp_path / "run_out",
        seed=42,
        epochs=1,
        batch_size=4,
        listwise_weight=2.0,
        opt_a_listwise_weight=4.0,
        dev=torch.device("cpu"),
        amp=False,
    )
    out_txt = capsys.readouterr().out
    assert summary["loss_config"]["listwise_weight"] == pytest.approx(2.0)
    assert summary["loss_config"]["opt_a_listwise_weight"] == pytest.approx(4.0)
    assert "optA_lw=4.0" in out_txt
    assert "PureU@10=" in out_txt and "New@10=" in out_txt
    assert "  Cal&Dates: RawNegBCE=" in out_txt and "MaxP_ROC=" in out_txt and "Platt(" in out_txt
    ep0 = summary["epoch_history"][0]
    for key in (
        "pos_new_ret_hits@10",
        "pos_new_fo_hits@10",
        "pure_unseen_hits@10",
        "pure_unseen_hits@25",
        "cal_date_roc_auc_max_prob",
    ):
        assert key in ep0


def test_colab_notebook_syntax_cache_guard_and_tpu_head_losses(tmp_path: Path, monkeypatch, capsys):
    """Regression test: notebook AST validity, strict cache-ID verification, and TPU head-loss reporting."""
    import ast
    import json

    import recommender.experiments.v2_full.run_v2_full_neg_dates as neg_mod

    nb_path = Path("notebooks/colab_v2_full_negative_dates.ipynb")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            ast.parse("".join(cell["source"]), filename=f"{nb_path}#cell{idx}")

    # Extract and execute verify_matching_cache_identity from Cell 4
    cell4_tree = ast.parse("".join(nb["cells"][4]["source"]))
    fn_node = next(
        n for n in cell4_tree.body if isinstance(n, ast.FunctionDef) and n.name == "verify_matching_cache_identity"
    )
    ns = {"ref_cache_ids": {}, "REQUIRE_PINNED_REFERENCE": True}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(nb_path), "exec"), ns)
    verify_fn = ns["verify_matching_cache_identity"]

    # Must reject missing ref_cache_ids["0.50"], missing/blank doc identity, None==None, and mismatches
    with pytest.raises(ValueError, match="Missing live reference"):
        verify_fn("exp1", "0.50", {"negative_date_cache_manifest": {"identity": "abc123"}}, require_ref=True)
    ns["ref_cache_ids"]["0.50"] = None
    with pytest.raises(ValueError, match="Missing negative_date_cache_manifest.identity"):
        verify_fn("exp1", "0.50", {"negative_date_cache_manifest": {}}, require_ref=True)
    with pytest.raises(ValueError, match="Missing live reference"):
        verify_fn("exp1", "0.50", {"negative_date_cache_manifest": {"identity": "abc123"}}, require_ref=True)
    ns["ref_cache_ids"]["0.50"] = "abc123"
    with pytest.raises(ValueError, match="Missing negative_date_cache_manifest.identity"):
        verify_fn("exp1", "0.50", {"negative_date_cache_manifest": {"identity": "  "}}, require_ref=True)
    with pytest.raises(ValueError, match="mismatch"):
        verify_fn("exp1", "0.50", {"negative_date_cache_manifest": {"identity": "deadbeef"}}, require_ref=True)
    assert verify_fn("exp1", "0.50", {"negative_date_cache_manifest": {"identity": "abc123"}}, require_ref=True) == "abc123"

    # Verify TPU epoch accumulation populates non-zero main_loss and option_a_loss
    monkeypatch.setattr(neg_mod, "is_tpu_device", lambda _dev: True)
    monkeypatch.setattr(neg_mod, "tpu_optimizer_step", lambda opt, _dev: opt.step())
    monkeypatch.setattr(neg_mod, "tpu_mark_step", lambda _dev: None)

    n_bn, n_tr_bn, seq_len = 12, 10, 8
    tr_base = int((pd.Timestamp("2025-11-01") - PURCHASE_DATE_ORIGIN).days)
    va_base = int((pd.Timestamp("2026-03-01") - PURCHASE_DATE_ORIGIN).days)
    tr_p, tr_p_c38, tr_p_e5 = _make_synthetic_split(
        n_rows=8, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=tr_base, is_neg=False, seed=311
    )
    tr_n, tr_n_c38, tr_n_e5 = _make_synthetic_split(
        n_rows=8, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=tr_base, is_neg=True, seed=312
    )
    va_p, va_p_c38, va_p_e5 = _make_synthetic_split(
        n_rows=6, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=False, seed=313
    )
    va_n, va_n_c38, va_n_e5 = _make_synthetic_split(
        n_rows=6, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=True, seed=314
    )
    for m in (tr_p, tr_n, va_p, va_n):
        m["text_embedding"] = torch.randn(len(m["customer_ids"]), 1024)
    attr_vocabs = {
        k: {"X": 1, "<NONE>": 0}
        for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")
    }
    sh = {
        "universe": {"num_base_names": n_bn, "trained_base_names": n_tr_bn, "base_names": [f"b{i}" for i in range(n_bn)]},
        "vocabs": {
            "city_vocab": {"c1": 1, "c2": 2, "c3": 3},
            "region_vocab": {"r1": 1, "r2": 2, "r3": 3},
            "industry_vocab": {"i1": 1, "i2": 2, "i3": 3},
        },
        "enrichment": {"product_vocabs": attr_vocabs},
        "prod_inputs": {
            "text_embedding": torch.randn(n_bn, 1024),
            "demand_features": torch.rand(n_bn, 12),
            "attr_ids": {k: torch.zeros(n_bn, dtype=torch.long) for k in attr_vocabs},
        },
    }
    cfg = {
        **neg_mod.DEFAULT_NEG_DATES_MODEL_CFG,
        "d_model": 32,
        "num_heads": 4,
        "memory_layers": 1,
        "memory_ffn_dim": 64,
        "mlp_widths": (64, 32),
        "seq_len": seq_len,
        "aux_60d_enabled": False,
        "num_item_future_horizons": 0,
        "num_cust_cycle_horizons": 0,
    }
    summary = neg_mod.train_and_eval_negative_dates(
        run_name="smoke_tpu_heads",
        shared_meta=sh,
        tr_pos_meta=tr_p,
        va_pos_meta=va_p,
        neg_tr_meta=tr_n,
        neg_va_meta=va_n,
        tr_pos_cand38_mm=tr_p_c38,
        va_pos_cand38_mm=va_p_c38,
        tr_pos_extra5_mm=tr_p_e5,
        va_pos_extra5_mm=va_p_e5,
        neg_tr_cand38_mm=tr_n_c38,
        neg_va_cand38_mm=va_n_c38,
        neg_tr_extra5_mm=tr_n_e5,
        neg_va_extra5_mm=va_n_e5,
        model_cfg=cfg,
        out_dir=tmp_path / "tpu_out",
        seed=42,
        epochs=1,
        batch_size=4,
        dev=torch.device("cpu"),
        amp=False,
    )
    out_txt = capsys.readouterr().out
    ep0 = summary["epoch_history"][0]
    assert ep0["loss"] > 0.0
    assert ep0["main_loss"] > 0.0
    assert ep0["option_a_loss"] > 0.0
    assert "main=0.000" not in out_txt and "optA=0.000" not in out_txt


def test_l4_pipeline_optimizations_parity_and_determinism():
    """Verify fast in-place float16 batch assembly, vectorized MH CSR scatter, and ordered prefetcher parity."""
    from recommender.experiments.v2_full.multi_horizon import (
        materialize_mixed_multi_horizon_batch,
        move_multi_horizon_batch_to_device,
    )
    from recommender.experiments.v2_full.negative_dates import (
        build_mixed_wave2_batch,
        move_mixed_batch_to_device,
    )
    from recommender.experiments.v2_full.run_v2_full_neg_dates import _iter_prefetched_batches

    n_bn, n_tr_bn, seq_len = 16, 12, 8
    tr_base = int((pd.Timestamp("2025-11-01") - PURCHASE_DATE_ORIGIN).days)
    tr_p, tr_p_c38, tr_p_e5 = _make_synthetic_split(
        n_rows=10, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=tr_base, is_neg=False, seed=401
    )
    tr_n, tr_n_c38, tr_n_e5 = _make_synthetic_split(
        n_rows=10, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=tr_base, is_neg=True, seed=402
    )
    for m in (tr_p, tr_n):
        m["text_embedding"] = torch.randn(len(m["customer_ids"]), 16)
    rng = np.random.default_rng(403)
    it2_p = rng.random((10, n_bn, 2)).astype(np.float16)
    it2_n = rng.random((10, n_bn, 2)).astype(np.float16)
    l10_p = rng.random((10, n_bn)).astype(np.float16)
    l10_n = rng.random((10, n_bn)).astype(np.float16)
    cu4_p = torch.randn((10, 4), dtype=torch.float32)
    cu4_n = torch.randn((10, 4), dtype=torch.float32)
    ce3_p = torch.randn((10, 3), dtype=torch.float32)
    ce3_n = torch.randn((10, 3), dtype=torch.float32)
    tr_n["cust_timing_4"] = cu4_n
    tr_n["cust_extra_3"] = ce3_n
    g_idx = np.array([0, 12, 3, 19, 7, 10, 1, 15], dtype=np.int64)
    dev = torch.device("cpu")

    # 1. Fast float16 in-place assembly + move_mixed_batch_to_device matches float32 path identically (43D & 44D)
    for use_rr44 in (False, True):
        inp_ref, meta_ref = build_mixed_wave2_batch(
            global_indices=g_idx,
            pos_meta=tr_p,
            neg_meta=tr_n,
            pos_cand38_mm=tr_p_c38,
            pos_extra5_mm=tr_p_e5,
            neg_cand38_mm=tr_n_c38,
            neg_extra5_mm=tr_n_e5,
            dev=dev,
            pos_item_timing2_mm=it2_p,
            neg_item_timing2_mm=it2_n,
            pos_cust_timing4=cu4_p,
            pos_item_last10_mm=l10_p if use_rr44 else None,
            neg_item_last10_mm=l10_n if use_rr44 else None,
            pos_cust_extra3=ce3_p if use_rr44 else None,
            neg_cust_extra3=ce3_n if use_rr44 else None,
            include_due_delta_features=True,
            use_replenishment_timing_43=True,
            use_repeat_rich_44=use_rr44,
        )
        inp_cpu, meta_cpu = build_mixed_wave2_batch(
            global_indices=g_idx,
            pos_meta=tr_p,
            neg_meta=tr_n,
            pos_cand38_mm=tr_p_c38,
            pos_extra5_mm=tr_p_e5,
            neg_cand38_mm=tr_n_c38,
            neg_extra5_mm=tr_n_e5,
            dev=dev,
            pos_item_timing2_mm=it2_p,
            neg_item_timing2_mm=it2_n,
            pos_cust_timing4=cu4_p,
            pos_item_last10_mm=l10_p if use_rr44 else None,
            neg_item_last10_mm=l10_n if use_rr44 else None,
            pos_cust_extra3=ce3_p if use_rr44 else None,
            neg_cust_extra3=ce3_n if use_rr44 else None,
            include_due_delta_features=True,
            use_replenishment_timing_43=True,
            use_repeat_rich_44=use_rr44,
            transfer_to_device=False,
            cand_dtype=np.float16,
        )
        assert inp_cpu["candidate_features"].dtype == torch.float16
        inp_fast, meta_fast = move_mixed_batch_to_device(inp_cpu, meta_cpu, dev, non_blocking=False)
        assert inp_fast["candidate_features"].dtype == torch.float32
        assert torch.equal(inp_fast["candidate_features"], inp_ref["candidate_features"])
        assert torch.equal(inp_fast["customer_features"], inp_ref["customer_features"])
        assert meta_fast["allowed_bn"].data_ptr() == inp_fast["candidate_mask"].data_ptr()

    # 2. Vectorized CSR multi-horizon materialization matches brute-force loop exactly
    def _mk_mh(seed_v: int):
        r = np.random.default_rng(seed_v)
        indptr = np.zeros((4, 11), dtype=np.int64)
        idx_lists = []
        for h in range(4):
            flat = []
            for row in range(10):
                k = int(r.integers(0, 4))
                if k > 0:
                    flat.extend(sorted(r.choice(n_bn, size=k, replace=False).tolist()))
                indptr[h, row + 1] = len(flat)
            idx_lists.append(torch.tensor(flat, dtype=torch.int16))
        return {
            "cust_targets": torch.zeros((10, 8), dtype=torch.bool),
            "cust_valid": torch.ones((10, 8), dtype=torch.bool),
            "item_valid": torch.ones((10, 4), dtype=torch.bool),
            "item_csr_indptr": torch.from_numpy(indptr),
            "item_csr_indices": idx_lists,
        }

    mh_p, mh_n = _mk_mh(501), _mk_mh(502)
    mh_cpu = materialize_mixed_multi_horizon_batch(
        global_indices=g_idx, n_pos=10, pos_mh=mh_p, neg_mh=mh_n, n_bn=n_bn, dev=dev, transfer_to_device=False
    )
    mh_dev = move_multi_horizon_batch_to_device(mh_cpu, dev, non_blocking=False)
    expected = torch.zeros((len(g_idx), 4, n_bn), dtype=torch.bool)
    for slot, gi in enumerate(g_idx.tolist()):
        src = mh_p if gi < 10 else mh_n
        lrow = gi if gi < 10 else gi - 10
        for h in range(4):
            a = int(src["item_csr_indptr"][h, lrow])
            b = int(src["item_csr_indptr"][h, lrow + 1])
            for c in src["item_csr_indices"][h][a:b].tolist():
                expected[slot, h, int(c)] = True
    assert torch.equal(mh_dev["mh_item_targets"], expected)

    # 3. Ordered background prefetcher preserves exact FIFO determinism across threads
    batches = [np.array([i, i + 100], dtype=np.int64) for i in range(15)]
    seq_out = [b.tolist() for _, b in _iter_prefetched_batches(iter(batches), lambda x: x * 2, num_workers=0, prefetch=1)]
    par_out = [b.tolist() for _, b in _iter_prefetched_batches(iter(batches), lambda x: x * 2, num_workers=2, prefetch=4)]
    assert par_out == seq_out


def test_hybrid_muon_optimizer_partition_ns5_and_scheduler() -> None:
    """Verify NS-5 orthogonalization, exact Muon/AdamW parameter partitioning, and scheduler stepping."""
    from recommender.experiments.v2_full.muon import (
        HybridMuonAdamW,
        partition_muon_parameters,
        zeropower_via_newtonschulz5,
    )
    from recommender.experiments.v2_full.wave2b_models import Wave2BE2ERanker

    torch.manual_seed(42)
    for shape in ((16, 32), (32, 16), (24, 24)):
        g = torch.randn(shape)
        if shape[0] == shape[1]:
            g = g + 2.0 * torch.eye(shape[0])
        u = zeropower_via_newtonschulz5(g, steps=5)
        assert u.shape == shape and torch.isfinite(u).all()
        # Quintic NS-5 (3.4445, -4.7750, 2.0315) maps singular values tightly around 1.0 (designed ~[0.5, 1.3])
        sv = torch.linalg.svdvals(u)
        assert float(sv.min()) > 0.50 and float(sv.max()) < 1.35
        gram = u @ u.T if shape[0] <= shape[1] else u.T @ u
        eye = torch.eye(min(shape))
        assert float((gram - eye).abs().mean()) < 0.08
    # Zero gradient must stay finite (no NaN)
    z_out = zeropower_via_newtonschulz5(torch.zeros((16, 32)), steps=5)
    assert torch.isfinite(z_out).all() and float(z_out.abs().max()) == 0.0

    attr_vocabs = {k: 6 for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")}
    model = Wave2BE2ERanker(
        product_attr_vocab_sizes=attr_vocabs,
        num_cities=10,
        num_regions=6,
        num_industries=8,
        num_demand_features=12,
        num_candidate_features=44,
        num_customer_features=14,
        num_pairwise_bias_features=44,
        pure_v_query=True,
        option_a_unseen_head=True,
        d_model=32,
        num_heads=4,
        memory_ffn_dim=64,
        memory_layers=2,
        max_seq_len=8,
        mlp_widths=(64, 32),
        aux_60d_enabled=False,
        num_item_future_horizons=4,
        cust_mlp_feature_indices=(0, 1, 2, 7, 8, 9, 10, 11, 12, 13),
        esmm_order_gate=True,
        seed=42,
    )
    m2d, mqkv, adamw, summary = partition_muon_parameters(model)
    all_trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(m2d) + len(mqkv) + len(adamw) == len(all_trainable)
    assert summary["total_params"] == sum(p.numel() for p in all_trainable)
    assert summary["muon_param_fraction"] > 0.85
    # Packed QKV in_proj_weight tensors go to muon_qkv (2 memory layers + 1 cross_attention = 3)
    assert len(mqkv) == 3
    assert all(n.endswith("in_proj_weight") for n in summary["muon_qkv_names"])
    # Embeddings, 3D tensors, biases, norms, and readout heads MUST stay in AdamW
    adamw_set = set(summary["adamw_names"])
    for req_adamw in (
        "city_embedding.weight",
        "type_embedding.weight",
        "pos_embedding",
        "statistics_attention_weights",
        "main_head.weight",
        "item_horizon_head.weight",
        "option_a_head.main_head.weight",
        "option_a_head.item_horizon_head.weight",
        "esmm_order_gate_head.span_out.weight",
        "esmm_order_gate_head.span_film.gamma",
        "esmm_unseen_gate_head.span_out.weight",
        "esmm_unseen_gate_head.span_film.gamma",
    ):
        assert req_adamw in adamw_set, f"{req_adamw} must be routed to AdamW, not Muon"
    assert "esmm_order_gate_head.fc_in.weight" in set(summary["muon_names"])
    assert "esmm_unseen_gate_head.fc_in.weight" in set(summary["muon_names"])

    opt, cfg = build_optimizer(
        all_trainable,
        optimizer_name="muon",
        lr=1e-3,
        weight_decay=1e-2,
        model=model,
    )
    assert isinstance(opt, HybridMuonAdamW)
    assert cfg["optimizer"] == "muon" and cfg["muon_params"] == summary["muon_params"]
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=4, eta_min=1e-5)

    # Verify parameter update + CosineAnnealingLR + state_dict round-trip
    before_w = model.mlp_blocks[0][0].weight.detach().clone()
    before_head = model.main_head.weight.detach().clone()
    for p in all_trainable:
        p.grad = torch.randn_like(p) * 0.05
    opt.step()
    sch.step()
    assert not torch.equal(model.mlp_blocks[0][0].weight, before_w)
    assert not torch.equal(model.main_head.weight, before_head)
    assert all(torch.isfinite(p).all() for p in all_trainable)
    sd = opt.state_dict()
    opt.load_state_dict(sd)
    assert all(g["lr"] < 1e-3 for g in opt.param_groups)


def test_esmm_and_equal_5span_losses_and_e2e_muon_training(tmp_path: Path) -> None:
    """Verify ESMM combine_esmm_logits stability, checkpoint auto-detect, and E2E Muon+ESMM & Equal-5-Span runs."""
    from recommender.experiments.v2_full.multi_horizon import (
        NUM_ITEM_FUTURE_HORIZONS,
        compute_multi_horizon_item_losses,
    )
    from recommender.experiments.v2_full.run_v2_full_neg_dates import _infer_wave2_cfg_from_state
    from recommender.experiments.v2_full.wave2b_models import (
        combine_esmm_logits,
        combine_esmm_unseen_logits,
        strip_wave2b_training_aux,
    )

    # 1. combine_esmm_logits & combine_esmm_unseen_logits exactness, extreme stability, -inf preservation, finite grads
    o = torch.tensor([[0.0], [20.0], [-40.0]], requires_grad=True)
    u_g = torch.tensor([[-1.0], [15.0], [-30.0]], requires_grad=True)
    c = torch.tensor([[0.0, -2.0, -float("inf")], [20.0, -5.0, -float("inf")], [-40.0, 5.0, -float("inf")]], requires_grad=True)
    j = combine_esmm_logits(o, c)
    assert torch.isneginf(j[:, 2]).all()
    assert torch.isfinite(j[:, :2]).all()
    # Exact check at (0.0, 0.0): sigmoid(0)*sigmoid(0) = 0.25 -> logit(0.25) = -ln(3)
    assert abs(float(j[0, 0].item()) - (-float(np.log(3.0)))) < 1e-5
    # Exact check at (0.0, -2.0)
    p_ref = float(torch.sigmoid(torch.tensor(0.0)) * torch.sigmoid(torch.tensor(-2.0)))
    assert abs(float(torch.sigmoid(j[0, 1]).item()) - p_ref) < 1e-5

    # Exact 3-factor unseen composition: row 0 returning (has_seen=True), row 1 cold-start (has_seen=False -> p_any_unseen=1)
    has_seen = torch.tensor([[True], [False], [True]])
    ju = combine_esmm_unseen_logits(o, u_g, c, has_seen)
    assert torch.isneginf(ju[:, 2]).all() and torch.isfinite(ju[:, :2]).all()
    p_u_ret_ref = float(
        torch.sigmoid(torch.tensor(0.0)) * torch.sigmoid(torch.tensor(-1.0)) * torch.sigmoid(torch.tensor(-2.0))
    )
    assert abs(float(torch.sigmoid(ju[0, 1]).item()) - p_u_ret_ref) < 1e-5
    # Cold-start row 1 must match 2-factor p_order * p_unseen identically (p_any_unseen pinned to 1.0)
    assert torch.allclose(ju[1, :2], j[1, :2], atol=1e-5)

    (j[:, :2].sum() + ju[:, :2].sum()).backward()
    assert o.grad is not None and torch.isfinite(o.grad).all()
    assert u_g.grad is not None and torch.isfinite(u_g.grad).all()
    assert c.grad is not None and torch.isfinite(c.grad[:, :2]).all()

    # 2. Synthetic E2E 1-epoch training for BOTH Muon+ESMM (M2a) AND Muon+Equal-5-Span (M2b)
    n_bn, n_tr_bn, seq_len = 12, 10, 8
    tr_base = int((pd.Timestamp("2025-10-01") - PURCHASE_DATE_ORIGIN).days)
    va_base = int((pd.Timestamp("2026-03-01") - PURCHASE_DATE_ORIGIN).days)
    tr_p, tr_p_c38, tr_p_e5 = _make_synthetic_split(
        n_rows=12, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=tr_base, is_neg=False, seed=31
    )
    tr_n, tr_n_c38, tr_n_e5 = _make_synthetic_split(
        n_rows=12, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=tr_base, is_neg=True, seed=32
    )
    va_p, va_p_c38, va_p_e5 = _make_synthetic_split(
        n_rows=8, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=False, seed=33
    )
    va_n, va_n_c38, va_n_e5 = _make_synthetic_split(
        n_rows=8, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=True, seed=34
    )
    for m in (tr_p, tr_n, va_p, va_n):
        m["text_embedding"] = torch.randn(len(m["customer_ids"]), 1024)

    def _mk_mh_split(n_rows: int, seed_v: int) -> dict:
        r = np.random.default_rng(seed_v)
        indptr = np.zeros((NUM_ITEM_FUTURE_HORIZONS, n_rows + 1), dtype=np.int64)
        idx_lists = []
        for h in range(NUM_ITEM_FUTURE_HORIZONS):
            flat = []
            for row in range(n_rows):
                k = int(r.integers(0, 3))
                if k > 0:
                    flat.extend(sorted(r.choice(n_tr_bn, size=k, replace=False).tolist()))
                indptr[h, row + 1] = len(flat)
            idx_lists.append(torch.tensor(flat, dtype=torch.int16))
        return {
            "cust_targets": torch.zeros((n_rows, 8), dtype=torch.bool),
            "cust_valid": torch.ones((n_rows, 8), dtype=torch.bool),
            "item_valid": torch.ones((n_rows, NUM_ITEM_FUTURE_HORIZONS), dtype=torch.bool),
            "item_csr_indptr": torch.from_numpy(indptr),
            "item_csr_indices": idx_lists,
        }

    mh_data = {
        "pos_train": _mk_mh_split(12, 41),
        "neg_train": _mk_mh_split(12, 42),
        "pos_val": _mk_mh_split(8, 43),
        "neg_val": _mk_mh_split(8, 44),
    }
    # Verify genuine positive future-span targets on negative dates produce finite gradients
    h_loss_fn = WeightedRankerLoss(pos_weight=1.0, bce_weight=0.26, bce_reduction="sum_per_basket", listwise_weight=0.32, listwise_mode="rcr")
    h_main = torch.randn((4, n_bn, 4), requires_grad=True)
    h_un = torch.randn((4, n_bn, 4), requires_grad=True)
    h_tgt = torch.zeros((4, 4, n_bn), dtype=torch.bool)
    h_tgt[0, 0, 1] = True
    h_tgt[2, 2, 5] = True  # genuine future purchase on a negative 1d date
    hl = compute_multi_horizon_item_losses(
        main_horizon_logits=h_main,
        unseen_horizon_logits=h_un,
        item_targets=h_tgt,
        item_valid=torch.ones((4, 4), dtype=torch.bool),
        allowed_bn=torch.ones((4, n_bn), dtype=torch.bool),
        unseen_bn=torch.tensor([[i >= 4 for i in range(n_bn)]] * 4),
        first_observed=torch.zeros((4,), dtype=torch.bool),
        horizon_loss_fn=h_loss_fn,
    )
    assert torch.isfinite(hl)
    hl.backward()
    assert h_main.grad is not None and torch.isfinite(h_main.grad).all()
    assert h_un.grad is not None and torch.isfinite(h_un.grad).all()

    attr_vocabs = {k: {"X": 1, "<NONE>": 0} for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")}
    shared_meta = {
        "universe": {"num_base_names": n_bn, "trained_base_names": n_tr_bn, "base_names": [f"b{i}" for i in range(n_bn)]},
        "vocabs": {"city_vocab": {"c1": 1, "c2": 2, "c3": 3}, "region_vocab": {"r1": 1, "r2": 2, "r3": 3}, "industry_vocab": {"i1": 1, "i2": 2, "i3": 3}},
        "enrichment": {"product_vocabs": attr_vocabs},
        "prod_inputs": {"text_embedding": torch.randn(n_bn, 1024), "demand_features": torch.rand(n_bn, 12), "attr_ids": {k: torch.zeros(n_bn, dtype=torch.long) for k in attr_vocabs}},
    }
    base_tiny = {
        **DEFAULT_NEG_DATES_MODEL_CFG,
        "d_model": 32,
        "num_heads": 4,
        "memory_layers": 1,
        "memory_ffn_dim": 64,
        "mlp_widths": (64, 32),
        "seq_len": seq_len,
        "aux_60d_enabled": False,
        "num_item_future_horizons": NUM_ITEM_FUTURE_HORIZONS,
    }
    # Run A: Muon + Dual-Gate Per-Span ESMM (with stage separation: cust_mlp_feature_indices=(0, 1, 2))
    esmm_dir = tmp_path / "muon_esmm"
    esmm_cfg = {**base_tiny, "esmm_order_gate": True, "cust_mlp_feature_indices": (0, 1, 2)}
    s_esmm = train_and_eval_negative_dates(
        run_name="smoke_muon_esmm",
        shared_meta=shared_meta,
        tr_pos_meta=tr_p,
        va_pos_meta=va_p,
        neg_tr_meta=tr_n,
        neg_va_meta=va_n,
        tr_pos_cand38_mm=tr_p_c38,
        va_pos_cand38_mm=va_p_c38,
        tr_pos_extra5_mm=tr_p_e5,
        va_pos_extra5_mm=va_p_e5,
        neg_tr_cand38_mm=tr_n_c38,
        neg_va_cand38_mm=va_n_c38,
        neg_tr_extra5_mm=tr_n_e5,
        neg_va_extra5_mm=va_n_e5,
        multi_horizon_data=mh_data,
        model_cfg=esmm_cfg,
        out_dir=esmm_dir,
        seed=42,
        epochs=1,
        batch_size=8,
        optimizer_name="muon",
        lr=1e-3,
        weight_decay=1e-2,
        esmm_order_bce_weight=0.5,
        esmm_unseen_gate_bce_weight=0.25,
        esmm_joint_bce_weight=0.35,
        esmm_horizon_order_bce_weight=0.15,
        esmm_horizon_unseen_gate_bce_weight=0.075,
        esmm_horizon_joint_bce_weight=0.075,
        dev=torch.device("cpu"),
    )
    assert s_esmm["optimizer_config"]["optimizer"] == "muon"
    assert s_esmm["loss_config"]["esmm_order_gate"] is True
    assert s_esmm["loss_config"]["esmm_unseen_gate_bce_weight"] == pytest.approx(0.25)
    # Verify saved checkpoint preserves split esmm_order_gate_head.* & esmm_unseen_gate_head.* and auto-infers esmm_order_gate=True
    ckpt = torch.load(esmm_dir / "best_calibrated.pt", map_location="cpu", weights_only=False)
    st = ckpt["model_state_dict"]
    assert any(k.startswith("esmm_order_gate_head.") for k in st)
    assert any(k.startswith("esmm_unseen_gate_head.") for k in st)
    assert st["esmm_order_gate_head.span_out.weight"].shape == (5, 64)
    assert st["esmm_unseen_gate_head.span_out.weight"].shape == (5, 64)
    assert any(k.startswith("esmm_order_gate_head.") for k in strip_wave2b_training_aux(st))
    assert any(k.startswith("esmm_unseen_gate_head.") for k in strip_wave2b_training_aux(st))
    inferred_esmm = _infer_wave2_cfg_from_state(st, base_tiny)
    assert inferred_esmm["esmm_order_gate"] is True
    assert inferred_esmm["cust_mlp_feature_indices"] == (0, 1, 2)

    # Run B: Muon + Equal 5-Span Weighting (0.26 BCE / 0.32 RCR across all 5 spans)
    eq_dir = tmp_path / "muon_eq5span"
    s_eq = train_and_eval_negative_dates(
        run_name="smoke_muon_eq5span",
        shared_meta=shared_meta,
        tr_pos_meta=tr_p,
        va_pos_meta=va_p,
        neg_tr_meta=tr_n,
        neg_va_meta=va_n,
        tr_pos_cand38_mm=tr_p_c38,
        va_pos_cand38_mm=va_p_c38,
        tr_pos_extra5_mm=tr_p_e5,
        va_pos_extra5_mm=va_p_e5,
        neg_tr_cand38_mm=tr_n_c38,
        neg_va_cand38_mm=va_n_c38,
        neg_tr_extra5_mm=tr_n_e5,
        neg_va_extra5_mm=va_n_e5,
        multi_horizon_data=mh_data,
        item_horizon_bce_weight=0.26,
        item_horizon_listwise_weight=0.32,
        model_cfg=base_tiny,
        out_dir=eq_dir,
        seed=42,
        epochs=1,
        batch_size=8,
        optimizer_name="muon",
        lr=1e-3,
        weight_decay=1e-2,
        bce_weight=0.26,
        listwise_weight=0.32,
        dev=torch.device("cpu"),
    )
    assert s_eq["optimizer_config"]["optimizer"] == "muon"
    assert abs(s_eq["loss_config"]["item_horizon_bce_weight"] - 0.26) < 1e-6


def test_exact_single_sort_roc_pr_auc_matches_sklearn_including_ties():
    """Verify `_exact_roc_pr_auc_single_sort` matches sklearn to < 1e-12 across normal, tied, and all-equal arrays."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    from recommender.experiments.v2_full.confident_metrics import _exact_roc_pr_auc_single_sort

    rng = np.random.default_rng(123)
    # 1. Continuous scores
    y1 = (rng.random(5000) < 0.08).astype(np.uint8)
    s1 = rng.standard_normal(5000) + 1.5 * y1
    r_fast, p_fast = _exact_roc_pr_auc_single_sort(y1, s1)
    assert abs(r_fast - roc_auc_score(y1, s1)) < 1e-12
    assert abs(p_fast - average_precision_score(y1, s1)) < 1e-12

    # 2. Heavy ties (quantized scores)
    s2 = np.round(s1, 1)
    r_fast2, p_fast2 = _exact_roc_pr_auc_single_sort(y1, s2)
    assert abs(r_fast2 - roc_auc_score(y1, s2)) < 1e-12
    assert abs(p_fast2 - average_precision_score(y1, s2)) < 1e-12

    # 3. All identical scores (single tie group)
    s3 = np.full(1000, -2.5, dtype=np.float64)
    y3 = np.zeros(1000, dtype=np.uint8)
    y3[:37] = 1
    r_fast3, p_fast3 = _exact_roc_pr_auc_single_sort(y3, s3)
    assert abs(r_fast3 - roc_auc_score(y3, s3)) < 1e-12
    assert abs(p_fast3 - average_precision_score(y3, s3)) < 1e-12


def test_muon_weight_decay_override_and_heads_adamw_partitioning():
    """Verify `--muon-weight-decay` and `--muon-heads-adamw` route seen+unseen scoring MLPs to AdamW cleanly."""
    from recommender.experiments.v2_full.run_v2_full_neg_dates import build_optimizer
    from recommender.experiments.v2_full.wave2b_models import Wave2BE2ERanker

    model = Wave2BE2ERanker(
        product_attr_vocab_sizes={"category": 5, "subcategory": 8, "business_line": 4, "tier": 3, "unit": 4, "country": 4},
        num_cities=10,
        num_regions=5,
        num_industries=5,
        memory_layers=2,
        num_candidate_features=43,
        num_customer_features=11,
        cust_mlp_feature_indices=(0, 1, 2, 7, 8, 9, 10),
        pure_v_query=True,
        num_pairwise_bias_features=42,
        option_a_unseen_head=True,
        unseen_dropout_cold_prob=0.0,
        unseen_attn_aux_enabled=False,
        num_item_future_horizons=4,
        aux_60d_enabled=False,
        d_model=32,
        num_heads=4,
        memory_ffn_dim=64,
        mlp_widths=(64, 32),
    )

    opt_all, cfg_all = build_optimizer(
        model.parameters(),
        optimizer_name="muon",
        model=model,
        lr=1e-3,
        muon_lr=4e-4,
        weight_decay=0.01,
        muon_weight_decay=0.1,
        muon_heads_adamw=False,
    )
    opt_heads_adamw, cfg_heads_adamw = build_optimizer(
        model.parameters(),
        optimizer_name="muon",
        model=model,
        lr=1e-3,
        muon_lr=4e-4,
        weight_decay=0.01,
        muon_weight_decay=0.1,
        muon_heads_adamw=True,
    )

    assert cfg_all["muon_lr"] == pytest.approx(4e-4)
    assert cfg_all["muon_weight_decay"] == pytest.approx(0.1)
    assert cfg_all["weight_decay"] == pytest.approx(0.01)
    assert cfg_all["muon_heads_adamw"] is False
    assert cfg_heads_adamw["muon_heads_adamw"] is True
    assert cfg_heads_adamw["muon_params"] < cfg_all["muon_params"]
    assert cfg_heads_adamw["adamw_params"] > cfg_all["adamw_params"]

    ps = opt_heads_adamw.partition_summary
    # Seen (`mlp_blocks.*`) and unseen (`option_a_head.*`) scoring MLPs must be in AdamW, not Muon
    assert not any(n.startswith(("mlp_blocks.", "option_a_head.")) for n in ps["muon_names"])
    assert any(n.startswith("mlp_blocks.") for n in ps["adamw_names"])
    assert any(n.startswith("option_a_head.mlp_blocks.") for n in ps["adamw_names"])
    # Backbone (towers, memory Transformer, cross-attention) stays in Muon
    assert any(n.startswith("memory_encoder.") for n in ps["muon_names"])
    assert any(n.startswith("product_tower.") for n in ps["muon_names"])

    # Verify per-group LR and weight_decay assignments
    for g in opt_heads_adamw.param_groups:
        if g["use_muon"]:
            assert g["lr"] == pytest.approx(4e-4)
            assert g["weight_decay"] == pytest.approx(0.1)
        else:
            assert g["lr"] == pytest.approx(1e-3)
            assert g["weight_decay"] == pytest.approx(0.01)


def test_muon_towers_adamw_partitioning_alone_and_with_heads():
    """`--muon-towers-adamw` routes tower matrices to AdamW; combined with heads only memory + cross-attn stay Muon."""
    from recommender.experiments.v2_full.run_v2_full_neg_dates import build_optimizer
    from recommender.experiments.v2_full.wave2b_models import Wave2BE2ERanker

    model = Wave2BE2ERanker(
        product_attr_vocab_sizes={"category": 5, "subcategory": 8, "business_line": 4, "tier": 3, "unit": 4, "country": 4},
        num_cities=10,
        num_regions=5,
        num_industries=5,
        memory_layers=2,
        num_candidate_features=43,
        num_customer_features=11,
        cust_mlp_feature_indices=(0, 1, 2, 7, 8, 9, 10),
        pure_v_query=True,
        num_pairwise_bias_features=42,
        option_a_unseen_head=True,
        unseen_dropout_cold_prob=0.0,
        unseen_attn_aux_enabled=False,
        num_item_future_horizons=4,
        aux_60d_enabled=False,
        d_model=32,
        num_heads=4,
        memory_ffn_dim=64,
        mlp_widths=(64, 32),
    )
    tower_prefixes = ("product_tower.", "cust_text_proj.", "cust_tab_proj.", "token0_fusion.")
    head_prefixes = ("mlp_blocks.", "option_a_head.")
    common = dict(optimizer_name="muon", model=model, lr=1e-3, muon_lr=4e-4, weight_decay=0.01, muon_weight_decay=0.1)

    opt_t, cfg_t = build_optimizer(model.parameters(), muon_towers_adamw=True, **common)
    opt_th, cfg_th = build_optimizer(model.parameters(), muon_towers_adamw=True, muon_heads_adamw=True, **common)
    _, cfg_h = build_optimizer(model.parameters(), muon_heads_adamw=True, **common)

    assert cfg_t["muon_towers_adamw"] is True and cfg_t["muon_heads_adamw"] is False
    assert cfg_th["muon_towers_adamw"] is True and cfg_th["muon_heads_adamw"] is True

    ps_t = opt_t.partition_summary
    muon_t = ps_t["muon_names"] + ps_t["muon_qkv_names"]
    assert not any(n.startswith(tower_prefixes) for n in muon_t)
    assert all(any(n.startswith(p) for n in ps_t["adamw_names"]) for p in tower_prefixes)
    assert any(n.startswith(head_prefixes) for n in muon_t)  # heads stay on Muon in the towers-only arm

    ps_th = opt_th.partition_summary
    muon_th = ps_th["muon_names"] + ps_th["muon_qkv_names"]
    assert muon_th and all(n.startswith(("memory_encoder.", "cross_attention.")) for n in muon_th)

    assert cfg_th["muon_params"] < cfg_t["muon_params"]
    assert cfg_th["muon_params"] < cfg_h["muon_params"]
    assert cfg_t["muon_params"] + cfg_t["adamw_params"] == cfg_th["muon_params"] + cfg_th["adamw_params"]


def test_span_replenishment_math_parity_and_sigma_sensitivity(tmp_path: Path):
    """Verify 5-span smooth renewal parity (scalar vs torch), gap-std lapse sensitivity, and CSR cache roundtrip."""
    from recommender.experiments.v2_full.span_replenishment import (
        NUM_CUST_SPAN_FEATURES,
        NUM_ITEM_SPAN_FEATURES,
        NUM_SPANS_5,
        compute_item_span_feats_from_params_torch,
        compute_lapse_survival_scalar,
        compute_live_span_replenishment_from_history,
        compute_span_raw_expected_and_due_z_scalar,
        materialize_mixed_span_batch,
    )

    # 1. Exact scalar vs PyTorch parity across diverse regimes (d, mu, sigma_log, ratio)
    cases = [
        (3.0, 7.0, 0.45, 1.0),    # active weekly buyer
        (40.0, 20.0, 0.25, 1.0),  # steady 20d buyer silent 40d -> lapsed
        (40.0, 20.0, 1.20, 1.0),  # erratic 20d buyer silent 40d -> still moderate
        (15.0, 60.0, 0.25, 1.0),  # 60d buyer due in 45d -> peaks in 31-60d
        (2.0, 2.0, 0.60, 1.0),    # ultra-fast buyer exercising steady-state tail
        (10.0, 14.0, 0.35, 2.0),  # bought 2x normal volume -> shifted first cycle
    ]
    params_t = torch.tensor([cases + [(0.0, 0.0, 0.0, 0.0)]], dtype=torch.float32)  # (1, 7, 4)
    out_t = compute_item_span_feats_from_params_torch(params_t)
    assert out_t.shape == (1, 7, NUM_SPANS_5, NUM_ITEM_SPAN_FEATURES)
    # Inactive item (mu=0) must be strictly zero
    assert float(out_t[0, 6].abs().max()) == pytest.approx(0.0)
    for idx, (d, mu, s_log, ratio) in enumerate(cases):
        e_norm, due_z, _, lapse_s = compute_span_raw_expected_and_due_z_scalar(d, mu, s_log, ratio=ratio)
        np.testing.assert_allclose(out_t[0, idx, :, 0].numpy(), e_norm, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(out_t[0, idx, :, 1].numpy(), due_z, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(out_t[0, idx, :, 2].numpy(), np.full(5, lapse_s), atol=1e-5, rtol=1e-5)

    # 2. Behavioral sanity checks:
    # Weekly buyer (idx 0): expected purchases monotonically increase across wider spans
    w_exp = out_t[0, 0, :, 0].numpy()
    assert w_exp[0] < w_exp[1] < w_exp[2] < w_exp[3] < w_exp[4]
    assert w_exp[4] > 0.65
    # 60d buyer due in 45d (idx 3): 31-60d >> 1-7d
    slow_exp = out_t[0, 3, :, 0].numpy()
    assert slow_exp[4] > 5.0 * slow_exp[1]
    # Log-space sigma sensitivity: at d=40, mu=20, tight (s_log=0.25) drops sharply while erratic (s_log=1.20) stays high
    s_steady = compute_lapse_survival_scalar(40.0, 20.0, 0.25)
    s_erratic = compute_lapse_survival_scalar(40.0, 20.0, 1.20)
    assert s_steady < 0.25
    assert s_erratic > 0.80
    assert compute_lapse_survival_scalar(10.0, 5.0, 0.35) < 0.40

    # 2b. Per-order EWMA adaptation: 50 old 7d gaps -> 10 new 14d gaps shifts mu > 10.5d (unlike frozen median=7d)
    #     and permanent 2x volume growth adapts prior_avg_vol so i_ratio relaxes near 1.0!
    days_shift = [0]
    for _ in range(50):
        days_shift.append(days_shift[-1] + 7)
    for _ in range(10):
        days_shift.append(days_shift[-1] + 14)
    vols_shift = [10.0] * 46 + [20.0] * 15
    _, i_shift = compute_live_span_replenishment_from_history(
        query_day=days_shift[-1] + 14,
        cust_order_days=days_shift,
        item_history={0: (days_shift, vols_shift)},
        n_bn=2,
    )
    assert float(i_shift[0, 0, 1]) > 10.0  # EWMA median adapted well past 7.0d (exact ~10.39d)
    assert float(i_shift[0, 0, 1]) < 14.0
    assert 1.0 <= float(i_shift[0, 0, 3]) < 1.20  # EWMA vol ratio relaxed near 1.0 (not stuck at ~1.6)

    # 2c. Exact offline O(n) prefix vs live parity check
    from recommender.experiments.v2_full.span_replenishment import _compute_span_replenishment_for_customers
    off_res = _compute_span_replenishment_for_customers(
        ["C1"],
        queries_by_cid={"C1": [("val", 0, days_shift[-1] + 14)]},
        cust_days_by_cid={"C1": days_shift},
        item_state_by_cid={"C1": {0: (days_shift, vols_shift)}},
        cutoff_day=days_shift[-1] + 1,
        day_cust_prior={},
        day_item_prior={},
        day_cust_lstd_prior={},
        day_item_lstd_prior={},
        fb_cust_med=30.0,
        fb_cust_lstd=0.96,
        prod_med_prior=np.array([30.0, 30.0], dtype=np.float64),
        fb_item_lstd=0.85,
        allowed_mats={"val": None},
    )
    c_live_s, i_live_s = compute_live_span_replenishment_from_history(
        query_day=days_shift[-1] + 14,
        cust_order_days=days_shift,
        item_history={0: (days_shift, vols_shift)},
        n_bn=2,
        cust_log_std_prior=0.96,
        item_log_std_prior=0.85,
    )
    np.testing.assert_allclose(off_res[0][2], c_live_s[0].numpy(), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(off_res[0][4][0].astype(np.float32), i_live_s[0, 0].numpy(), atol=1e-2, rtol=1e-3)

    # 3. Live history helper + CSR batch scatter roundtrip
    c_live, i_live = compute_live_span_replenishment_from_history(
        query_day=100,
        cust_order_days=[70, 80, 90, 105],  # 105 is future and must be strictly ignored!
        item_history={2: ([70, 90, 105], [10.0, 20.0, 30.0])},
        n_bn=6,
    )
    assert c_live.shape == (1, NUM_SPANS_5, NUM_CUST_SPAN_FEATURES)
    assert i_live.shape == (1, 6, 4)
    assert float(i_live[0, 2, 0]) == pytest.approx(10.0)  # 100 - 90 (105 ignored)
    assert float(i_live[0, 2, 3]) == pytest.approx(2.0)   # 20 / 10 ratio

    fake_split = {
        "cust_span": c_live,
        "row_ptr_np": np.array([0, 1], dtype=np.int64),
        "bn_idx_np": np.array([2], dtype=np.int16),
        "params_np": i_live[0, 2:3].numpy().astype(np.float16),
    }
    mb = materialize_mixed_span_batch(
        global_indices=np.array([0, 1], dtype=np.int64),
        n_pos=1,
        pos_span=fake_split,
        neg_span=fake_split,
        n_bn=6,
        dev=torch.device("cpu"),
    )
    np.testing.assert_allclose(mb["cust_span_feats"][0].numpy(), c_live[0].numpy(), atol=1e-5)
    np.testing.assert_allclose(mb["item_repl_params"][0, 2].numpy(), i_live[0, 2].numpy(), atol=1e-2)


def test_esmm_stop_gradient_isolation_and_decaying_span_weights(tmp_path: Path):
    """Verify ESMM strictly blocks negative-date gradients from Main/Option A/backbone & runs decaying 5-span E2E."""
    from recommender.experiments.v2_full.multi_horizon import (
        NUM_ITEM_FUTURE_HORIZONS,
        compute_multi_horizon_item_losses,
    )
    from recommender.experiments.v2_full.run_v2_full_neg_dates import (
        _infer_wave2_cfg_from_state,
        train_and_eval_negative_dates,
    )
    from recommender.experiments.v2_full.run_v2_full_wave2 import compute_wave2_weighted_separated_losses
    from recommender.experiments.v2_full.span_replenishment import (
        NUM_CUST_SPAN_FEATURES,
        NUM_SPANS_5,
    )
    from recommender.experiments.v2_full.wave2_utils import WeightedRankerLoss, esmm_order_bce_loss
    from recommender.experiments.v2_full.wave2b_models import Wave2BE2ERanker, strip_wave2b_training_aux

    # 1. Exact autograd stop-gradient proof on Wave2BE2ERanker with span_replenishment_enabled + esmm_order_gate
    b_size, c_slate, seq_len = 4, 8, 6
    model = Wave2BE2ERanker(
        product_attr_vocab_sizes={"category": 5, "subcategory": 6, "business_line": 4, "tier": 3, "unit": 4, "country": 4},
        num_cities=6,
        num_regions=4,
        num_industries=4,
        num_demand_features=8,
        num_candidate_features=44,
        num_customer_features=14,
        num_pairwise_bias_features=44,
        pure_v_query=True,
        option_a_unseen_head=True,
        unseen_dropout_cold_prob=0.0,
        unseen_attn_aux_enabled=False,
        text_dim=16,
        d_model=16,
        num_heads=4,
        memory_ffn_dim=32,
        memory_layers=1,
        max_seq_len=seq_len,
        mlp_widths=(32, 16),
        aux_60d_enabled=False,
        num_item_future_horizons=NUM_ITEM_FUTURE_HORIZONS,
        cust_mlp_feature_indices=(),
        esmm_order_gate=True,
        span_replenishment_enabled=True,
        seed=42,
    )
    assert model.num_cust_mlp_features == 0
    assert model.num_token0_cust_features == 9
    assert model.num_hist_key_stats == 10
    assert model.main_static_rel_dim == 4
    assert model.main_span_extra_dim == 3
    assert model.option_a_head is not None and model.option_a_head.static_extra_features == 9
    assert model.option_a_head.factored_block0_span_film is True
    assert model.option_a_head.span_films is not None and len(model.option_a_head.span_films) == 2
    assert model.esmm_order_gate_head is not None and model.esmm_order_gate_head.fc_in.in_features == 19
    assert model.esmm_unseen_gate_head is not None and model.esmm_unseen_gate_head.fc_in.in_features == 15
    prod_inputs = {
        "text_embedding": torch.randn(c_slate, 16),
        "demand_features": torch.zeros(c_slate, 8),
        "attr_ids": {
            "category": torch.ones(c_slate, dtype=torch.long),
            "subcategory": torch.ones(c_slate, dtype=torch.long),
            "business_line": torch.ones(c_slate, dtype=torch.long),
            "tier": torch.ones(c_slate, dtype=torch.long),
            "unit": torch.ones(c_slate, dtype=torch.long),
            "country": torch.ones(c_slate, dtype=torch.long),
        },
    }
    cand_f = torch.rand(b_size, c_slate, 44)
    cand_f[:, :4, 0] = 1.0
    cand_f[:, 4:, 0] = 0.0
    item_params = torch.zeros(b_size, c_slate, 4)
    item_params[:, :4, 0] = 10.0
    item_params[:, :4, 1] = 14.0
    item_params[:, :4, 2] = 4.0
    item_params[:, :4, 3] = 1.0
    inp = dict(
        company_text_embedding=torch.randn(b_size, 16),
        city_id=torch.ones(b_size, dtype=torch.long),
        region_id=torch.ones(b_size, dtype=torch.long),
        industry_id=torch.ones(b_size, dtype=torch.long),
        customer_features=torch.rand(b_size, 14),
        sequence=torch.rand(b_size, seq_len, 9),
        attention_mask=torch.ones(b_size, seq_len, dtype=torch.long),
        seq_product_ids=torch.ones(b_size, seq_len, dtype=torch.long),
        seq_purchase_dates=torch.linspace(0.1, 0.5, seq_len).unsqueeze(0).expand(b_size, -1),
        prediction_day=torch.full((b_size,), 200.0),
        candidate_features=cand_f,
        candidate_mask=torch.ones(b_size, c_slate, dtype=torch.bool),
        cust_span_feats=torch.rand(b_size, NUM_SPANS_5, NUM_CUST_SPAN_FEATURES),
        item_repl_params=item_params,
        prod_inputs=prod_inputs,
        return_aux=True,
    )

    # (a) Backprop L_gate + L_joint on ALL-NEGATIVE batch -> ONLY esmm_order_head receives gradients!
    model.zero_grad(set_to_none=True)
    res = model(**inp)
    zero_tgt = torch.zeros(b_size, c_slate, dtype=torch.bool)
    allowed = torch.ones(b_size, c_slate, dtype=torch.bool)
    unseen = cand_f[..., 0] < 0.5
    first_obs = torch.zeros(b_size, dtype=torch.bool)
    w_ones = torch.ones(b_size, dtype=torch.float32)
    jnt_fn = WeightedRankerLoss(pos_weight=1.0, bce_weight=0.35, listwise_weight=0.0, bce_reduction="sum_per_basket")
    l_gate = esmm_order_bce_loss(res["esmm_order_logits"][:, 0], torch.zeros(b_size), torch.ones(b_size, dtype=torch.bool), w_ones)
    l_jnt = compute_wave2_weighted_separated_losses(
        main_logits=res["output"].logits,
        main_aux_60d_logits=None,
        gen_unseen_logits=res["unseen_logits"],
        gen_unseen_aux_60d_logits=None,
        allowed_bn=allowed,
        unseen_bn=unseen,
        target_bn=zero_tgt,
        aux_60d_bn=zero_tgt,
        full_window=first_obs,
        first_observed=first_obs,
        main_loss_fn=jnt_fn,
        main_aux_loss_fn=jnt_fn,
        unseen_next_loss_fn=jnt_fn,
        unseen_60d_loss_fn=jnt_fn,
        separated_main_targets=True,
        sample_weight=w_ones,
        static_shapes=True,
        is_negative_date=torch.ones(b_size, dtype=torch.bool),
        include_all_negative_in_unseen=True,
    )["loss"]
    l_mh_jnt = compute_multi_horizon_item_losses(
        main_horizon_logits=res["item_horizon_logits"],
        unseen_horizon_logits=res["unseen_item_horizon_logits"],
        item_targets=torch.zeros(b_size, NUM_ITEM_FUTURE_HORIZONS, c_slate, dtype=torch.bool),
        item_valid=torch.ones(b_size, NUM_ITEM_FUTURE_HORIZONS, dtype=torch.bool),
        allowed_bn=allowed,
        unseen_bn=unseen,
        first_observed=first_obs,
        horizon_loss_fn=jnt_fn,
        esmm_order_future_logits=res["esmm_order_logits"][:, 1:],
        esmm_any_unseen_future_logits=res["esmm_any_unseen_logits"][:, 1:],
        esmm_cond_main_horizon_logits=res["esmm_cond_item_horizon_logits"],
        esmm_cond_unseen_horizon_logits=res["esmm_cond_unseen_item_horizon_logits"],
        esmm_horizon_joint_loss_fn=[jnt_fn] * NUM_ITEM_FUTURE_HORIZONS,
        esmm_horizon_order_bce_weight=(0.29, 0.20, 0.15, 0.11),
        esmm_horizon_unseen_gate_bce_weight=(0.14, 0.10, 0.08, 0.05),
    )
    (l_gate + l_jnt + l_mh_jnt).backward()
    def _is_gate_param(name: str) -> bool:
        return name.startswith("esmm_order_gate_head.") or name.startswith("esmm_unseen_gate_head.")

    gate_grad_sum = sum(
        float(p.grad.abs().sum()) for n, p in model.named_parameters() if _is_gate_param(n) and p.grad is not None
    )
    non_gate_grad_sum = sum(
        float(p.grad.abs().sum()) for n, p in model.named_parameters() if not _is_gate_param(n) and p.grad is not None
    )
    assert gate_grad_sum > 0.0
    assert non_gate_grad_sum == pytest.approx(0.0)

    # (a2) Verify ZERO cross-gradient between esmm_unseen_gate_head (p_any_unseen) and esmm_order_gate_head (p_order)
    model.zero_grad(set_to_none=True)
    res_ug = model(**inp)
    l_ug_only = esmm_order_bce_loss(
        res_ug["esmm_any_unseen_logits"][:, 0], torch.ones(b_size), torch.ones(b_size, dtype=torch.bool), w_ones
    )
    l_ug_only.backward()
    ug_grad = sum(
        float(p.grad.abs().sum())
        for n, p in model.named_parameters()
        if n.startswith("esmm_unseen_gate_head.") and p.grad is not None
    )
    ord_grad_from_ug = sum(
        float(p.grad.abs().sum())
        for n, p in model.named_parameters()
        if n.startswith("esmm_order_gate_head.") and p.grad is not None
    )
    assert ug_grad > 0.0
    assert ord_grad_from_ug == pytest.approx(0.0)

    # (b) Backprop L_cond on repeat-only orders -> Main gets grad, Option A gets ZERO grad, esmm_order_head gets ZERO grad
    model.zero_grad(set_to_none=True)
    res2 = model(**inp)
    rep_tgt = torch.zeros(b_size, c_slate, dtype=torch.bool)
    rep_tgt[:, 0] = True
    cond_fn = WeightedRankerLoss(pos_weight=1.0, bce_weight=0.42, listwise_weight=0.52, bce_reduction="sum_per_basket", listwise_mode="rcr")
    ld_cond = compute_wave2_weighted_separated_losses(
        main_logits=res2["esmm_cond_main_logits"],
        main_aux_60d_logits=None,
        gen_unseen_logits=res2["esmm_cond_unseen_logits"],
        gen_unseen_aux_60d_logits=None,
        allowed_bn=allowed,
        unseen_bn=unseen,
        target_bn=rep_tgt,
        aux_60d_bn=zero_tgt,
        full_window=first_obs,
        first_observed=first_obs,
        main_loss_fn=cond_fn,
        main_aux_loss_fn=cond_fn,
        unseen_next_loss_fn=cond_fn,
        unseen_60d_loss_fn=cond_fn,
        separated_main_targets=True,
        sample_weight=w_ones,
        static_shapes=True,
        valid_batch_mask=torch.ones(b_size, dtype=torch.bool),
        include_all_negative_in_unseen=False,
    )
    ld_cond["loss"].backward()
    assert float(ld_cond["option_a_loss"].detach()) == pytest.approx(0.0)
    assert not hasattr(model, "main_span_head")
    assert model.item_horizon_head is None
    assert model.option_a_head is not None and model.option_a_head.item_horizon_head is None
    assert model.option_a_head.num_cust_mlp_features == 0
    assert sum(float(p.grad.abs().sum()) for n, p in model.named_parameters() if n.startswith("main_span_out.") and p.grad is not None) > 0.0
    assert sum(float(p.grad.abs().sum()) for n, p in model.named_parameters() if n.startswith("main_span_films.") and p.grad is not None) > 0.0
    assert sum(float(p.grad.abs().sum()) for n, p in model.named_parameters() if n.startswith("option_a_head.") and p.grad is not None) == pytest.approx(0.0)
    assert sum(float(p.grad.abs().sum()) for n, p in model.named_parameters() if _is_gate_param(n) and p.grad is not None) == pytest.approx(0.0)

    # 2. E2E 1-epoch smoke train of ESMM + 5-Span Replenishment + Decaying 5-Span Weights + checkpoint auto-detect
    n_bn_e2e, n_tr_e2e, seq_e2e = 10, 8, 8
    tr_base = int((pd.Timestamp("2025-10-01") - PURCHASE_DATE_ORIGIN).days)
    va_base = int((pd.Timestamp("2026-03-01") - PURCHASE_DATE_ORIGIN).days)
    tr_p, tr_p_c38, tr_p_e5 = _make_synthetic_split(
        n_rows=12, n_bn=n_bn_e2e, n_train_bn=n_tr_e2e, seq_len=seq_e2e, base_day=tr_base, is_neg=False, seed=61
    )
    tr_n, tr_n_c38, tr_n_e5 = _make_synthetic_split(
        n_rows=12, n_bn=n_bn_e2e, n_train_bn=n_tr_e2e, seq_len=seq_e2e, base_day=tr_base, is_neg=True, seed=62
    )
    va_p, va_p_c38, va_p_e5 = _make_synthetic_split(
        n_rows=8, n_bn=n_bn_e2e, n_train_bn=n_tr_e2e, seq_len=seq_e2e, base_day=va_base, is_neg=False, seed=63
    )
    va_n, va_n_c38, va_n_e5 = _make_synthetic_split(
        n_rows=8, n_bn=n_bn_e2e, n_train_bn=n_tr_e2e, seq_len=seq_e2e, base_day=va_base, is_neg=True, seed=64
    )
    for m in (tr_p, tr_n, va_p, va_n):
        m["text_embedding"] = torch.randn(len(m["customer_ids"]), 1024)
    attr_vocabs = {k: {"X": 1, "<NONE>": 0} for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")}
    shared_meta = {
        "universe": {"num_base_names": n_bn_e2e, "trained_base_names": n_tr_e2e, "base_names": [f"b{i}" for i in range(n_bn_e2e)]},
        "vocabs": {"city_vocab": {"c1": 1, "c2": 2, "c3": 3}, "region_vocab": {"r1": 1, "r2": 2, "r3": 3}, "industry_vocab": {"i1": 1, "i2": 2, "i3": 3}},
        "enrichment": {"product_vocabs": attr_vocabs},
        "prod_inputs": {"text_embedding": torch.randn(n_bn_e2e, 1024), "demand_features": torch.rand(n_bn_e2e, 12), "attr_ids": {k: torch.zeros(n_bn_e2e, dtype=torch.long) for k in attr_vocabs}},
    }

    def _csr_mh(n_rows: int, seed_v: int) -> dict:
        r = np.random.default_rng(seed_v)
        indptr = np.zeros((NUM_ITEM_FUTURE_HORIZONS, n_rows + 1), dtype=np.int64)
        idx_lists = []
        for h in range(NUM_ITEM_FUTURE_HORIZONS):
            flat = []
            for row in range(n_rows):
                k = int(r.integers(0, 3))
                if k > 0:
                    flat.extend(sorted(r.choice(n_tr_e2e, size=k, replace=False).tolist()))
                indptr[h, row + 1] = len(flat)
            idx_lists.append(torch.tensor(flat, dtype=torch.int16))
        return {
            "cust_targets": torch.zeros((n_rows, 8), dtype=torch.bool),
            "cust_valid": torch.ones((n_rows, 8), dtype=torch.bool),
            "item_valid": torch.ones((n_rows, NUM_ITEM_FUTURE_HORIZONS), dtype=torch.bool),
            "item_csr_indptr": torch.from_numpy(indptr),
            "item_csr_indices": idx_lists,
        }

    def _fake_span(meta):
        n = len(meta["customer_ids"])
        rp = np.arange(n + 1, dtype=np.int64)
        bi = np.zeros(n, dtype=np.int16)
        pr = np.tile(np.array([[10.0, 14.0, 4.0, 1.0]], dtype=np.float16), (n, 1))
        return {
            "cust_span": torch.rand(n, NUM_SPANS_5, NUM_CUST_SPAN_FEATURES),
            "row_ptr_np": rp,
            "bn_idx_np": bi,
            "params_np": pr,
        }

    mh_data = {"pos_train": _csr_mh(12, 71), "neg_train": _csr_mh(12, 72), "pos_val": _csr_mh(8, 73), "neg_val": _csr_mh(8, 74)}
    span_data = {"pos_train": _fake_span(tr_p), "pos_val": _fake_span(va_p), "neg_train": _fake_span(tr_n), "neg_val": _fake_span(va_n)}
    cfg = {
        **DEFAULT_NEG_DATES_MODEL_CFG,
        "d_model": 32,
        "num_heads": 4,
        "memory_ffn_dim": 64,
        "memory_layers": 1,
        "seq_len": seq_e2e,
        "mlp_widths": (64, 32),
        "use_repeat_rich_44": True,
        "num_candidate_features": 44,
        "num_customer_features": 14,
        "num_pairwise_bias_features": 44,
        "cust_mlp_feature_indices": (),
        "aux_60d_enabled": False,
        "num_item_future_horizons": NUM_ITEM_FUTURE_HORIZONS,
        "num_cust_cycle_horizons": 0,
        "esmm_order_gate": True,
        "span_replenishment_enabled": True,
    }
    out_d = tmp_path / "esmm_span_decay"
    summary = train_and_eval_negative_dates(
        run_name="smoke_esmm_span_decay",
        shared_meta=shared_meta,
        tr_pos_meta=tr_p,
        va_pos_meta=va_p,
        neg_tr_meta=tr_n,
        neg_va_meta=va_n,
        tr_pos_cand38_mm=tr_p_c38,
        va_pos_cand38_mm=va_p_c38,
        tr_pos_extra5_mm=tr_p_e5,
        va_pos_extra5_mm=va_p_e5,
        neg_tr_cand38_mm=tr_n_c38,
        neg_va_cand38_mm=va_n_c38,
        neg_tr_extra5_mm=tr_n_e5,
        neg_va_extra5_mm=va_n_e5,
        multi_horizon_data=mh_data,
        span_replenishment_data=span_data,
        bce_weight=0.42,
        listwise_weight=0.52,
        item_horizon_bce_weights=(0.34, 0.23, 0.18, 0.13),
        item_horizon_listwise_weights=(0.42, 0.29, 0.22, 0.15),
        esmm_order_bce_weight=0.35,
        esmm_unseen_gate_bce_weight=0.18,
        esmm_joint_bce_weight=0.21,
        esmm_horizon_order_bce_weights=(0.29, 0.20, 0.15, 0.11),
        esmm_horizon_unseen_gate_bce_weights=(0.14, 0.10, 0.08, 0.05),
        esmm_horizon_joint_bce_weights=(0.17, 0.12, 0.09, 0.06),
        model_cfg=cfg,
        out_dir=out_d,
        seed=42,
        epochs=1,
        batch_size=8,
        optimizer_name="muon",
        lr=1e-3,
        muon_lr=4e-4,
        weight_decay=0.01,
        muon_weight_decay=0.1,
        muon_heads_adamw=True,
        dev=torch.device("cpu"),
    )
    assert summary["loss_config"]["span_replenishment_enabled"] is True
    assert summary["loss_config"]["item_horizon_bce_weights"] == [0.34, 0.23, 0.18, 0.13]
    assert summary["loss_config"]["esmm_horizon_order_bce_weights"] == [0.29, 0.20, 0.15, 0.11]
    ckpt = torch.load(out_d / "best_calibrated.pt", map_location="cpu", weights_only=False)
    st = ckpt["model_state_dict"]
    assert "_span_one_hot_5d" in st
    assert "_span_one_hot_5d" in strip_wave2b_training_aux(st)
    assert not any(k.startswith("main_span_head.") for k in st)
    assert any(k.startswith("main_span_films.") for k in st)
    assert "main_span_out.weight" in st
    assert "option_a_head.span_films.0.gamma" in st
    assert "option_a_head.span_out.weight" in st
    inferred = _infer_wave2_cfg_from_state(st, cfg)
    assert inferred["span_replenishment_enabled"] is True
    assert inferred["esmm_order_gate"] is True
    assert inferred["num_customer_features"] == 14
    assert inferred["use_repeat_rich_44"] is True
    assert inferred["cust_mlp_feature_indices"] == ()
    # Verify strict=True roundtrip reload from inferred config
    from recommender.experiments.v2_full.run_v2_full_neg_dates import _make_wave2_model
    reloaded = _make_wave2_model(shared_meta, inferred, training_aux=False, seed=42, dev=torch.device("cpu"))
    reloaded.load_state_dict(strip_wave2b_training_aux(st), strict=True)


def test_top32_clone_copurchase_prm_reranker_isolation_and_roundtrip(tmp_path: Path):
    """Verify separate Top-32 2-step Clone->CoPurchase PRM arm: zero-init identity, cold-start safety,
    bounded residuals, ESMM stop-grad isolation, Muon head routing, and E2E strict=True reload."""
    from recommender.experiments.v2_full.multi_horizon import NUM_ITEM_FUTURE_HORIZONS
    from recommender.experiments.v2_full.muon import MUON_HEAD_PREFIXES, partition_muon_parameters
    from recommender.experiments.v2_full.run_v2_full_neg_dates import (
        _infer_wave2_cfg_from_state,
        _make_wave2_model,
        train_and_eval_negative_dates,
    )
    from recommender.experiments.v2_full.span_replenishment import (
        NUM_CUST_SPAN_FEATURES,
        NUM_SPANS_5,
    )
    from recommender.experiments.v2_full.wave2_utils import esmm_order_bce_loss
    from recommender.experiments.v2_full.wave2b_models import (
        TopKCloneCopurchaseReranker,
        Wave2BE2ERanker,
        strip_wave2b_training_aux,
    )

    # 1. Direct module test: zero-init identity, cold-start (0 seen & 1 seen) finite safety, bounded delta
    torch.manual_seed(11)
    prm = TopKCloneCopurchaseReranker(
        d_model=16, d_hidden=12, d_prm=16, num_heads=4, k_top=6, max_delta=1.5, accept_partner_anchors=True
    )
    b_size, c_slate, n_spans = 3, 10, 5
    v_exp = torch.randn(b_size, c_slate, 16)
    h_s = torch.randn(b_size, c_slate, n_spans, 12)
    z0 = torch.randn(b_size, c_slate, n_spans, requires_grad=True)
    # Row 0: 6 valid items; Row 1: 1 valid item; Row 2: 0 valid items (cold-start)
    pmask = torch.zeros(b_size, c_slate, dtype=torch.bool)
    pmask[0, :6] = True
    pmask[1, 0] = True
    z_out_init, anchor_ctx = prm(v_exp=v_exp, hidden_s=h_s, z0=z0, pool_mask=pmask, return_anchor_ctx=True)
    assert torch.isfinite(z_out_init).all()
    assert torch.allclose(z_out_init, z0, atol=1e-6)  # exact zero-init identity
    assert anchor_ctx is not None and not anchor_ctx["z"].requires_grad

    # Perturb output readouts to verify bounded residual & non-zero gradients across both steps
    with torch.no_grad():
        prm.clone_ffn[-1].weight.fill_(0.5)
        prm.cop_ffn[-1].weight.fill_(0.5)
    z_out_act, _ = prm(v_exp=v_exp, hidden_s=h_s, z0=z0, pool_mask=pmask, partner_ctx=anchor_ctx)
    assert torch.isfinite(z_out_act).all()
    delta = (z_out_act - z0).detach()
    assert float(delta.abs().max()) <= 3.0 + 1e-5  # <= 2 * max_delta
    assert float(delta[2].abs().max()) == pytest.approx(0.0)  # 0 valid items -> 0 residual
    loss = (z_out_act * pmask.unsqueeze(-1).float()).sum()
    loss.backward()
    assert prm.clone_ffn[-1].weight.grad is not None and float(prm.clone_ffn[-1].weight.grad.abs().max()) > 0.0
    assert prm.cop_ffn[-1].weight.grad is not None and float(prm.cop_ffn[-1].weight.grad.abs().max()) > 0.0
    assert prm.clone_beta_cos.grad is not None and torch.isfinite(prm.clone_beta_cos.grad).all()
    assert prm.cop_gamma_z.grad is not None and torch.isfinite(prm.cop_gamma_z.grad).all()

    # 2. Model integration: Muon head routing + ESMM negative-date stop-grad isolation
    seq_len = 6
    model = Wave2BE2ERanker(
        product_attr_vocab_sizes={"category": 5, "subcategory": 6, "business_line": 4, "tier": 3, "unit": 4, "country": 4},
        num_cities=6,
        num_regions=4,
        num_industries=4,
        num_demand_features=8,
        num_candidate_features=44,
        num_customer_features=14,
        num_pairwise_bias_features=44,
        pure_v_query=True,
        option_a_unseen_head=True,
        unseen_dropout_cold_prob=0.0,
        unseen_attn_aux_enabled=False,
        text_dim=16,
        d_model=16,
        num_heads=4,
        memory_ffn_dim=32,
        memory_layers=1,
        max_seq_len=seq_len,
        mlp_widths=(32, 16),
        aux_60d_enabled=False,
        num_item_future_horizons=NUM_ITEM_FUTURE_HORIZONS,
        cust_mlp_feature_indices=(),
        esmm_order_gate=True,
        span_replenishment_enabled=True,
        top32_prm_reranker=True,
        seed=42,
    )
    assert model.main_prm_reranker is not None and model.unseen_prm_reranker is not None
    muon_2d, muon_qkv, _, _ = partition_muon_parameters(model, exclude_prefixes=MUON_HEAD_PREFIXES)
    muon_ids = {id(p) for p in (*muon_2d, *muon_qkv)}
    for n, p in model.named_parameters():
        if n.startswith("main_prm_reranker.") or n.startswith("unseen_prm_reranker."):
            assert id(p) not in muon_ids  # routed to AdamW under --muon-heads-adamw

    # Negative-date ESMM loss must send EXACT 0.0 gradient to main_prm_reranker & unseen_prm_reranker
    prod_inputs = {
        "text_embedding": torch.randn(c_slate, 16),
        "demand_features": torch.zeros(c_slate, 8),
        "attr_ids": {
            k: torch.ones(c_slate, dtype=torch.long)
            for k in ("category", "subcategory", "business_line", "tier", "unit", "country")
        },
    }
    cand_f = torch.rand(4, c_slate, 44)
    cand_f[:3, :4, 0] = 1.0
    cand_f[:3, 4:, 0] = 0.0
    cand_f[3, :, 0] = 0.0  # cold-start row with 0 seen items!
    out = model(
        company_text_embedding=torch.randn(4, 16),
        city_id=torch.ones(4, dtype=torch.long),
        region_id=torch.ones(4, dtype=torch.long),
        industry_id=torch.ones(4, dtype=torch.long),
        customer_features=torch.rand(4, 14),
        sequence=torch.rand(4, seq_len, 9),
        attention_mask=torch.ones(4, seq_len, dtype=torch.long),
        seq_product_ids=torch.ones(4, seq_len, dtype=torch.long),
        seq_purchase_dates=torch.linspace(0.1, 0.5, seq_len).unsqueeze(0).expand(4, -1),
        prediction_day=torch.full((4,), 400.0),
        candidate_features=cand_f,
        candidate_mask=torch.ones(4, c_slate, dtype=torch.bool),
        cust_span_feats=torch.rand(4, NUM_SPANS_5, NUM_CUST_SPAN_FEATURES),
        item_repl_params=torch.rand(4, c_slate, 4),
        prod_inputs=prod_inputs,
        return_aux=True,
    )
    neg_loss = (
        esmm_order_bce_loss(out["esmm_order_logits"][:, 0], torch.zeros(4), torch.ones(4, dtype=torch.bool))
        + torch.nn.functional.binary_cross_entropy_with_logits(out["output"].scores, torch.zeros(4, c_slate))
        + torch.nn.functional.binary_cross_entropy_with_logits(out["unseen_logits"], torch.zeros(4, c_slate))
    )
    model.zero_grad(set_to_none=True)
    neg_loss.backward()
    for n, p in model.named_parameters():
        if n.startswith("main_prm_reranker.") or n.startswith("unseen_prm_reranker."):
            assert p.grad is None or float(p.grad.abs().max()) == 0.0

    # 3. Full 1-epoch E2E smoke training + checkpoint auto-inference + strict=True reload
    from recommender.sequences import PURCHASE_DATE_ORIGIN
    n_bn, n_tr_bn, seq_e2e = 10, 8, 6
    tr_base = int((pd.Timestamp("2025-09-01") - PURCHASE_DATE_ORIGIN).days)
    va_base = int((pd.Timestamp("2026-03-01") - PURCHASE_DATE_ORIGIN).days)
    tr_p, tr_p_c38, tr_p_e5 = _make_synthetic_split(n_rows=12, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_e2e, base_day=tr_base, is_neg=False, seed=81)
    tr_n, tr_n_c38, tr_n_e5 = _make_synthetic_split(n_rows=12, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_e2e, base_day=tr_base, is_neg=True, seed=82)
    va_p, va_p_c38, va_p_e5 = _make_synthetic_split(n_rows=8, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_e2e, base_day=va_base, is_neg=False, seed=83)
    va_n, va_n_c38, va_n_e5 = _make_synthetic_split(n_rows=8, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_e2e, base_day=va_base, is_neg=True, seed=84)
    for m in (tr_p, tr_n, va_p, va_n):
        m["text_embedding"] = torch.randn(len(m["customer_ids"]), 1024)
    attr_vocabs = {k: {"X": 1, "<NONE>": 0} for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")}
    shared_meta = {
        "universe": {"num_base_names": n_bn, "trained_base_names": n_tr_bn, "base_names": [f"b{i}" for i in range(n_bn)]},
        "vocabs": {"city_vocab": {"c1": 1, "c2": 2, "c3": 3}, "region_vocab": {"r1": 1, "r2": 2, "r3": 3}, "industry_vocab": {"i1": 1, "i2": 2, "i3": 3}},
        "enrichment": {"product_vocabs": attr_vocabs},
        "prod_inputs": {
            "text_embedding": torch.randn(n_bn, 1024),
            "demand_features": torch.rand(n_bn, 12),
            "attr_ids": {k: torch.zeros(n_bn, dtype=torch.long) for k in attr_vocabs},
        },
    }

    def _dummy_mh(n: int):
        indptr = torch.zeros((4, n + 1), dtype=torch.long)
        idxs = []
        for h in range(4):
            lst = []
            for r in range(n):
                if (r + h) % 2 == 0:
                    lst.append((r + h) % n_tr_bn)
                indptr[h, r + 1] = len(lst)
            idxs.append(torch.tensor(lst, dtype=torch.int16))
        return {
            "cust_targets": torch.randint(0, 2, (n, 8), dtype=torch.bool),
            "cust_valid": torch.ones((n, 8), dtype=torch.bool),
            "item_valid": torch.ones((n, 4), dtype=torch.bool),
            "item_csr_indptr": indptr,
            "item_csr_indices": idxs,
        }

    def _dummy_span(n: int):
        return {
            "cust_span": torch.rand(n, NUM_SPANS_5, NUM_CUST_SPAN_FEATURES),
            "row_ptr_np": np.arange(n + 1, dtype=np.int64),
            "bn_idx_np": np.zeros(n, dtype=np.int16),
            "params_np": np.tile(np.array([[10.0, 14.0, 4.0, 1.0]], dtype=np.float16), (n, 1)),
        }

    from recommender.experiments.v2_full.run_v2_full_neg_dates import DEFAULT_NEG_DATES_MODEL_CFG
    cfg = {
        **DEFAULT_NEG_DATES_MODEL_CFG,
        "d_model": 32,
        "num_heads": 4,
        "memory_ffn_dim": 64,
        "memory_layers": 1,
        "seq_len": seq_e2e,
        "mlp_widths": (64, 32),
        "use_repeat_rich_44": True,
        "num_candidate_features": 44,
        "num_customer_features": 14,
        "num_pairwise_bias_features": 44,
        "cust_mlp_feature_indices": (),
        "aux_60d_enabled": False,
        "num_item_future_horizons": NUM_ITEM_FUTURE_HORIZONS,
        "num_cust_cycle_horizons": 0,
        "esmm_order_gate": True,
        "span_replenishment_enabled": True,
        "top32_prm_reranker": True,
    }
    out_d = tmp_path / "esmm_top32prm"
    summary = train_and_eval_negative_dates(
        run_name="smoke_esmm_top32prm",
        shared_meta=shared_meta,
        tr_pos_meta=tr_p,
        va_pos_meta=va_p,
        neg_tr_meta=tr_n,
        neg_va_meta=va_n,
        tr_pos_cand38_mm=tr_p_c38,
        va_pos_cand38_mm=va_p_c38,
        tr_pos_extra5_mm=tr_p_e5,
        va_pos_extra5_mm=va_p_e5,
        neg_tr_cand38_mm=tr_n_c38,
        neg_va_cand38_mm=va_n_c38,
        neg_tr_extra5_mm=tr_n_e5,
        neg_va_extra5_mm=va_n_e5,
        multi_horizon_data={"pos_train": _dummy_mh(12), "neg_train": _dummy_mh(12), "pos_val": _dummy_mh(8), "neg_val": _dummy_mh(8)},
        span_replenishment_data={"pos_train": _dummy_span(12), "neg_train": _dummy_span(12), "pos_val": _dummy_span(8), "neg_val": _dummy_span(8)},
        model_cfg=cfg,
        out_dir=out_d,
        seed=42,
        epochs=1,
        batch_size=8,
        optimizer_name="muon",
        lr=1e-3,
        muon_lr=4e-4,
        weight_decay=0.01,
        muon_weight_decay=0.1,
        muon_heads_adamw=True,
        dev=torch.device("cpu"),
    )
    assert summary["loss_config"]["top32_prm_reranker"] is True
    st = torch.load(out_d / "best_calibrated.pt", map_location="cpu", weights_only=False)["model_state_dict"]
    inferred = _infer_wave2_cfg_from_state(st, cfg)
    assert inferred["top32_prm_reranker"] is True
    assert inferred["span_replenishment_enabled"] is True
    assert inferred["esmm_order_gate"] is True
    reloaded_prm = _make_wave2_model(shared_meta, inferred, training_aux=False, seed=42, dev=torch.device("cpu"))
    reloaded_prm.load_state_dict(strip_wave2b_training_aux(st), strict=True)



def test_single_pass_multi_horizon_eval_matches_standalone_exactly():
    """Verify single-pass `score_combined_pos_neg_validation(..., va_pos_mh, va_neg_mh)` matches standalone MH eval."""
    from recommender.experiments.v2_full.multi_horizon import (
        NUM_ITEM_FUTURE_HORIZONS,
        evaluate_multi_horizon_item_validation,
    )
    from recommender.experiments.v2_full.run_v2_full_neg_dates import (
        DEFAULT_NEG_DATES_MODEL_CFG,
        _make_wave2_model,
        score_combined_pos_neg_validation,
    )
    from recommender.sequences import PURCHASE_DATE_ORIGIN

    n_bn, n_tr_bn, seq_len = 8, 6, 6
    va_base = int((pd.Timestamp("2026-03-01") - PURCHASE_DATE_ORIGIN).days)
    va_p, va_p_c38, va_p_e5 = _make_synthetic_split(n_rows=10, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=False, seed=71)
    va_n, va_n_c38, va_n_e5 = _make_synthetic_split(n_rows=10, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=True, seed=72)
    for m in (va_p, va_n):
        m["text_embedding"] = torch.randn(len(m["customer_ids"]), 1024)
    attr_vocabs = {k: {"X": 1, "<NONE>": 0} for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")}
    sh = {
        "universe": {"num_base_names": n_bn, "trained_base_names": n_tr_bn, "base_names": [f"b{i}" for i in range(n_bn)]},
        "vocabs": {"city_vocab": {"c1": 1, "c2": 2, "c3": 3}, "region_vocab": {"r1": 1, "r2": 2, "r3": 3}, "industry_vocab": {"i1": 1, "i2": 2, "i3": 3}},
        "enrichment": {"product_vocabs": attr_vocabs},
        "prod_inputs": {"text_embedding": torch.randn(n_bn, 1024), "demand_features": torch.rand(n_bn, 12), "attr_ids": {k: torch.zeros(n_bn, dtype=torch.long) for k in attr_vocabs}},
    }
    cfg = {
        **DEFAULT_NEG_DATES_MODEL_CFG,
        "d_model": 32,
        "num_heads": 4,
        "memory_layers": 1,
        "memory_ffn_dim": 64,
        "mlp_widths": (64, 32),
        "seq_len": seq_len,
        "num_item_future_horizons": NUM_ITEM_FUTURE_HORIZONS,
        "num_cust_cycle_horizons": 0,
    }
    dev = torch.device("cpu")
    mdl = _make_wave2_model(sh, cfg, training_aux=False, seed=42, dev=dev)

    def _dummy_mh(n_r: int, offset: int):
        indptr = torch.zeros((4, n_r + 1), dtype=torch.long)
        idxs = []
        for h in range(4):
            lst = []
            for r in range(n_r):
                if (r + h + offset) % 2 == 0:
                    lst.append((r + h) % n_tr_bn)
                indptr[h, r + 1] = len(lst)
            idxs.append(torch.tensor(lst, dtype=torch.int16))
        return {
            "cust_targets": torch.zeros((n_r, 8), dtype=torch.bool),
            "cust_valid": torch.ones((n_r, 8), dtype=torch.bool),
            "item_valid": torch.ones((n_r, 4), dtype=torch.bool),
            "item_csr_indptr": indptr,
            "item_csr_indices": idxs,
        }

    va_pos_mh = _dummy_mh(10, 0)
    va_neg_mh = _dummy_mh(10, 1)

    scored = score_combined_pos_neg_validation(
        mdl,
        va_pos_meta=va_p,
        va_neg_meta=va_n,
        va_pos_cand38_mm=va_p_c38,
        va_pos_extra5_mm=va_p_e5,
        va_neg_cand38_mm=va_n_c38,
        va_neg_extra5_mm=va_n_e5,
        prod_inputs_dev=sh["prod_inputs"],
        dev=dev,
        batch_size=4,
        va_pos_mh=va_pos_mh,
        va_neg_mh=va_neg_mh,
    )
    standalone = evaluate_multi_horizon_item_validation(
        mdl,
        va_pos_meta=va_p,
        va_neg_meta=va_n,
        va_pos_cand38_mm=va_p_c38,
        va_pos_extra5_mm=va_p_e5,
        va_neg_cand38_mm=va_n_c38,
        va_neg_extra5_mm=va_n_e5,
        va_pos_mh=va_pos_mh,
        va_neg_mh=va_neg_mh,
        prod_inputs_dev=sh["prod_inputs"],
        dev=dev,
        batch_size=4,
    )
    single_pass = scored["item_horizon_metrics"]
    assert single_pass is not None
    assert set(single_pass.keys()) == set(standalone.keys())
    for h_name in standalone:
        for k, v in standalone[h_name].items():
            if isinstance(v, float):
                assert single_pass[h_name][k] == pytest.approx(v, abs=1e-6)
            else:
                assert single_pass[h_name][k] == v


def test_calendar_sampler_handles_unmodeled_only_buy_days():
    """Regression test: sample_returning_calendar neither crashes with KeyError nor mislabels unmodeled buy days."""
    from recommender.experiments.roadmap_v2.stage5_base_entity import build_base_name_universe
    from recommender.experiments.v2_full.config import TEST_START_V2, TRAIN_CUTOFF_V2
    from recommender.experiments.v2_full.negative_dates import sample_returning_calendar
    from recommender.sequences import PURCHASE_DATE_ORIGIN

    class _DummyPool:
        def eligible_on(self, _ts):
            return ["P1", "P2"]

    d_train = pd.Timestamp("2025-12-01")
    d_val_modeled = pd.Timestamp("2026-03-10")
    d_val_unmodeled = pd.Timestamp("2026-03-20")
    d_val_empty = pd.Timestamp("2026-03-30")
    purchases = pd.DataFrame(
        [
            {"customer_id": "C1", "purchase_date": d_train, "product_id": "P1", "quantity": 1.0},
            {"customer_id": "C1", "purchase_date": d_val_modeled, "product_id": "P1", "quantity": 1.0},
            # C1 buys ONLY an unmodeled product P_UNMOD on 2026-03-20 (absent from val_meta)
            {"customer_id": "C1", "purchase_date": d_val_unmodeled, "product_id": "P_UNMOD", "quantity": 1.0},
            # Another customer buys on 2026-03-30 so it is a valid trading day where C1 did NOT buy
            {"customer_id": "C2", "purchase_date": d_train, "product_id": "P2", "quantity": 1.0},
            {"customer_id": "C2", "purchase_date": d_val_empty, "product_id": "P2", "quantity": 1.0},
        ]
    )
    cat = pd.DataFrame(
        {
            "product_id": ["P1", "P2"],
            "product_name": ["Prod 1", "Prod 2"],
            "base_name": ["prod 1", "prod 2"],
            "product_category": ["CAT", "CAT"],
            "item_type": ["ТОВАР", "ТОВАР"],
            "is_blocked": [False, False],
        }
    )
    univ = build_base_name_universe(["P1", "P2"], cat, purchases, train_cutoff=TRAIN_CUTOFF_V2)
    val_meta = {
        "customer_ids": ["C1", "C2"],
        "prediction_days": torch.tensor(
            [
                float((d_val_modeled - PURCHASE_DATE_ORIGIN).days),
                float((d_val_empty - PURCHASE_DATE_ORIGIN).days),
            ],
            dtype=torch.float32,
        ),
    }
    neg_baskets, stats = sample_returning_calendar(
        purchases,
        ["P1", "P2"],
        univ,
        _DummyPool(),
        val_meta,
        train_cutoff=TRAIN_CUTOFF_V2,
        test_start=TEST_START_V2,
        min_pool_size=2,
        sample_size=100,
        seed=42,
    )
    # 2 customers x 3 validation trading days = 6 pairs:
    #   2 modeled positives ((C1, d_val_modeled), (C2, d_val_empty))
    #   1 unmodeled-only positive ((C1, d_val_unmodeled))
    #   3 true negative dates
    assert stats["population_pairs"] == 6
    assert stats["sample_pairs"] == 6
    assert len(stats["positive_rows"]) == 2
    assert stats["unmodeled_positive_days"] == 1
    assert stats["sampled_total"] == len(neg_baskets) == 3
    neg_pairs = {(b.customer, b.date) for b in neg_baskets}
    assert ("C1", d_val_unmodeled) not in neg_pairs


def test_eval_batch_size_override_and_eval_precision_metadata(tmp_path: Path, monkeypatch):
    """Regression tests: small batch_size / eval_batch_size honored on CUDA, and eval_precision recorded."""
    from recommender.experiments.v2_full import multi_horizon as mh_mod
    from recommender.experiments.v2_full import run_v2_full_neg_dates as run_mod
    from recommender.experiments.v2_full.multi_horizon import (
        NUM_ITEM_FUTURE_HORIZONS,
        evaluate_multi_horizon_item_validation,
    )
    from recommender.experiments.v2_full.run_v2_full_neg_dates import (
        DEFAULT_NEG_DATES_MODEL_CFG,
        _make_wave2_model,
        _score_split_with_due_delta,
        evaluate_existing_checkpoint_on_neg_dates,
    )
    from recommender.sequences import PURCHASE_DATE_ORIGIN

    n_bn, n_tr_bn, seq_len = 8, 6, 6
    va_base = int((pd.Timestamp("2026-03-01") - PURCHASE_DATE_ORIGIN).days)
    va_p, va_p_c38, va_p_e5 = _make_synthetic_split(n_rows=10, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=False, seed=81)
    va_n, va_n_c38, va_n_e5 = _make_synthetic_split(n_rows=10, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_len, base_day=va_base, is_neg=True, seed=82)
    for m in (va_p, va_n):
        m["text_embedding"] = torch.randn(len(m["customer_ids"]), 1024)
    attr_vocabs = {k: {"X": 1, "<NONE>": 0} for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")}
    sh = {
        "universe": {"num_base_names": n_bn, "trained_base_names": n_tr_bn, "base_names": [f"b{i}" for i in range(n_bn)]},
        "vocabs": {"city_vocab": {"c1": 1, "c2": 2, "c3": 3}, "region_vocab": {"r1": 1, "r2": 2, "r3": 3}, "industry_vocab": {"i1": 1, "i2": 2, "i3": 3}},
        "enrichment": {"product_vocabs": attr_vocabs},
        "prod_inputs": {"text_embedding": torch.randn(n_bn, 1024), "demand_features": torch.rand(n_bn, 12), "attr_ids": {k: torch.zeros(n_bn, dtype=torch.long) for k in attr_vocabs}},
    }
    cfg = {
        **DEFAULT_NEG_DATES_MODEL_CFG,
        "d_model": 32,
        "num_heads": 4,
        "memory_layers": 1,
        "memory_ffn_dim": 64,
        "mlp_widths": (64, 32),
        "seq_len": seq_len,
        "num_item_future_horizons": NUM_ITEM_FUTURE_HORIZONS,
        "num_cust_cycle_horizons": 0,
    }
    mdl = _make_wave2_model(sh, cfg, training_aux=False, seed=42, dev=torch.device("cpu"))

    seen_bs: list[int] = []
    orig_fwd = mdl.forward

    def _recording_fwd(*args, **kwargs):
        seen_bs.append(int(kwargs["candidate_features"].shape[0]))
        return orig_fwd(*args, **kwargs)

    monkeypatch.setattr(mdl, "forward", _recording_fwd)

    # Explicit eval_batch_size=3 must chunk 10 rows as [3, 3, 3, 1]
    _score_split_with_due_delta(
        mdl,
        split_meta=va_p,
        cand38_mm=va_p_c38,
        extra5_mm=va_p_e5,
        prod_inputs_dev=sh["prod_inputs"],
        dev=torch.device("cpu"),
        batch_size=128,
        eval_batch_size=3,
    )
    assert seen_bs == [3, 3, 3, 1]

    # Small batch_size=4 must NOT be boosted to 256 even when device claims cuda
    seen_bs.clear()
    _score_split_with_due_delta(
        mdl,
        split_meta=va_p,
        cand38_mm=va_p_c38,
        extra5_mm=va_p_e5,
        prod_inputs_dev=sh["prod_inputs"],
        dev=torch.device("cpu"),
        batch_size=4,
    )
    assert seen_bs == [4, 4, 2]

    # Same eval_batch_size honoring in evaluate_multi_horizon_item_validation
    dummy_mh = {
        "cust_targets": torch.zeros((10, 8), dtype=torch.bool),
        "cust_valid": torch.ones((10, 8), dtype=torch.bool),
        "item_valid": torch.ones((10, 4), dtype=torch.bool),
        "item_csr_indptr": torch.zeros((4, 11), dtype=torch.long),
        "item_csr_indices": [torch.zeros(0, dtype=torch.int16) for _ in range(4)],
    }
    seen_bs.clear()
    evaluate_multi_horizon_item_validation(
        mdl,
        va_pos_meta=va_p,
        va_neg_meta=va_n,
        va_pos_cand38_mm=va_p_c38,
        va_pos_extra5_mm=va_p_e5,
        va_neg_cand38_mm=va_n_c38,
        va_neg_extra5_mm=va_n_e5,
        va_pos_mh=dummy_mh,
        va_neg_mh=dummy_mh,
        prod_inputs_dev=sh["prod_inputs"],
        dev=torch.device("cpu"),
        batch_size=128,
        eval_batch_size=3,
    )
    assert seen_bs == [3, 3, 3, 3, 3, 3, 2]

    # evaluate_existing_checkpoint_on_neg_dates records eval_precision & amp_requested
    ckpt_p = tmp_path / "prec_ckpt.pt"
    torch.save({"model_state_dict": mdl.state_dict(), "model_cfg": cfg, "epoch": 2}, ckpt_p)
    rep_fp32 = evaluate_existing_checkpoint_on_neg_dates(
        ckpt_p,
        shared_meta=sh,
        va_pos_meta=va_p,
        neg_va_meta=va_n,
        va_pos_cand38_mm=va_p_c38,
        va_pos_extra5_mm=va_p_e5,
        neg_va_cand38_mm=va_n_c38,
        neg_va_extra5_mm=va_n_e5,
        model_cfg=cfg,
        dev=torch.device("cpu"),
        batch_size=4,
        eval_batch_size=3,
        amp=False,
    )
    assert rep_fp32["eval_precision"] == "fp32"
    assert rep_fp32["amp_requested"] is False
    assert rep_fp32["eval_batch_size"] == 3

    monkeypatch.setattr(run_mod, "supports_native_bf16", lambda _d: True)
    rep_bf16 = evaluate_existing_checkpoint_on_neg_dates(
        ckpt_p,
        shared_meta=sh,
        va_pos_meta=va_p,
        neg_va_meta=va_n,
        va_pos_cand38_mm=va_p_c38,
        va_pos_extra5_mm=va_p_e5,
        neg_va_cand38_mm=va_n_c38,
        neg_va_extra5_mm=va_n_e5,
        model_cfg=cfg,
        dev=torch.device("cpu"),
        batch_size=4,
        amp=True,
    )
    assert rep_bf16["eval_precision"] == "bf16"
    assert rep_bf16["amp_requested"] is True
    assert hasattr(mh_mod, "evaluate_multi_horizon_item_validation")


def test_multi_horizon_accumulator_mps_matches_cpu():
    """Regression test: MultiHorizonItemAccumulator.update runs cleanly on MPS (float32 accum) and matches CPU."""
    from recommender.experiments.v2_full.multi_horizon import MultiHorizonItemAccumulator

    rng = np.random.default_rng(19)
    n_rows, n_bn, n_h = 12, 8, 4
    lg_m = torch.from_numpy(rng.standard_normal((n_rows, n_bn, n_h)).astype(np.float32))
    lg_u = torch.from_numpy(rng.standard_normal((n_rows, n_bn, n_h)).astype(np.float32))
    alw = torch.ones((n_rows, n_bn), dtype=torch.bool)
    alw[:, -1] = False
    unseen = torch.zeros((n_rows, n_bn), dtype=torch.bool)
    unseen[:, 3:] = True
    tgt = torch.from_numpy(rng.uniform(0.0, 1.0, size=(n_rows, n_h, n_bn)) < 0.2)
    valid = torch.ones((n_rows, n_h), dtype=torch.bool)
    valid[0, 3] = False

    acc_cpu = MultiHorizonItemAccumulator()
    acc_cpu.update(
        mh_main=lg_m,
        mh_unseen=lg_u,
        allowed_bn=alw,
        unseen_bn=unseen,
        mh_item_targets=tgt,
        mh_item_valid=valid,
    )
    res_cpu = acc_cpu.finalize()

    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available on this host")

    mps_dev = torch.device("mps")
    acc_mps = MultiHorizonItemAccumulator()
    acc_mps.update(
        mh_main=lg_m.to(mps_dev),
        mh_unseen=lg_u.to(mps_dev),
        allowed_bn=alw.to(mps_dev),
        unseen_bn=unseen.to(mps_dev),
        mh_item_targets=tgt.to(mps_dev),
        mh_item_valid=valid.to(mps_dev),
    )
    res_mps = acc_mps.finalize()
    for h_name in res_cpu:
        for k, v in res_cpu[h_name].items():
            if isinstance(v, float):
                assert res_mps[h_name][k] == pytest.approx(v, abs=1e-5)
            else:
                assert res_mps[h_name][k] == v


def test_platt_calibration_cuda_newton_oom_fallback_matches_cpu(monkeypatch):
    """Regression test: CUDA allocation failure inside the Newton step falls back cleanly to CPU chunked fit."""
    from recommender.experiments.v2_full import confident_metrics as cm

    rng = np.random.default_rng(77)
    # >= 500_000 active pairs so the CUDA fast-path is entered
    z = rng.standard_normal((5000, 105)).astype(np.float32)
    p = 1.0 / (1.0 + np.exp(-(1.3 * z - 0.7)))
    y = rng.uniform(0.0, 1.0, size=(5000, 105)) < p
    mask = np.ones((5000, 105), dtype=bool)
    mask[:, -1] = False

    a_ref, b_ref, _ = cm._fit_platt_2param_chunked(z, y, mask)

    # Simulate CUDA being available, copy succeeding, and allocation failing inside the Newton step
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    orig_to = torch.Tensor.to
    orig_sigmoid = torch.sigmoid

    def _fake_to(self, *args, **kwargs):
        if kwargs.get("device") == "cuda":
            kw = dict(kwargs)
            kw["device"] = "cpu"
            return orig_to(self, *args, **kw)
        if args and str(args[0]) == "cuda":
            return orig_to(self, "cpu", *args[1:], **kwargs)
        return orig_to(self, *args, **kwargs)

    call_count = {"n": 0}

    def _oom_sigmoid(t):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise RuntimeError("CUDA out of memory during Newton step")
        return orig_sigmoid(t)

    monkeypatch.setattr(torch.Tensor, "to", _fake_to)
    monkeypatch.setattr(torch, "sigmoid", _oom_sigmoid)

    a_fb, b_fb, _ = cm._fit_platt_2param_chunked(z, y, mask)
    assert call_count["n"] >= 1
    assert a_fb == pytest.approx(a_ref, abs=1e-9)
    assert b_fb == pytest.approx(b_ref, abs=1e-9)


def test_colab_notebook_review_fixes_guarded_and_compiles(tmp_path: Path):
    """Keep live cache validation, guarded historical comparisons, and CPU-only Tier 2 preparation."""
    import json

    nb_path = Path("notebooks/colab_v2_full_negative_dates.ipynb")
    nb = json.loads(nb_path.read_text())
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for idx, src in enumerate(code_cells):
        compile(src, f"colab_cell_{idx}", "exec")

    # The script restores the exact sealed cache names used by the builders.
    sync_cell = next(c for c in code_cells if "cache_sync_args =" in c)
    assert '"--cache-sync-dir"' in sync_cell
    assert "restore_derived_caches_from_drive" not in sync_cell

    # Live reference evaluation uses the runner's verified reuse path.
    ref_cell = next(c for c in code_cells if "EXPECTED_REF_EVAL_PRECISION =" in c)
    assert 'dataset_args.append("--reuse-completed")' in ref_cell
    assert '"--eval-checkpoint", str(ref_ckpt)' in ref_cell

    # Finding #6: Historical RUN_NEXT_GEN_2EXPS block is strictly load-only (no retraining under nor075 names)
    ng_cell = next(c for c in code_cells if "RUN_NEXT_GEN_2EXPS" in c)
    assert "load-only" in ng_cell.lower()
    assert "run_module(" not in ng_cell

    # Finding #1: Optional 30% comparison must NOT crash when 30% ref report is absent, even if 50% ref is mandatory
    import ast

    tier_cell = next(c for c in code_cells if "def prepare_tier2_caches" in c)
    tier_tree = ast.parse(tier_cell)
    prepare = next(node for node in tier_tree.body if isinstance(node, ast.FunctionDef)
                   and node.name == "prepare_tier2_caches")
    calls = []
    ns = {
        "run_module": lambda *args: calls.append(args),
        "TIER1_COMMON_BASE_ARGS": ["--multi-horizon-cycles"],
        "TIER2_ESMM_STD_ARGS": ["--uniform-calendar-neg", "--span-replenishment-features"],
    }
    exec(compile(ast.Module(body=[prepare], type_ignores=[]), str(nb_path), "exec"), ns)
    ns["prepare_tier2_caches"]()
    assert calls == [("run_v2_full_neg_dates", "--prepare-only", "--multi-horizon-cycles",
                      "--uniform-calendar-neg", "--span-replenishment-features")]
    calls.clear()
    ns["prepare_tier2_caches"](force_rebuild=True)
    assert calls == [("run_v2_full_neg_dates", "--prepare-only", "--rebuild-caches", "--multi-horizon-cycles",
                      "--uniform-calendar-neg", "--span-replenishment-features")]

    cmp_cell = next(c for c in code_cells if "def verify_matching_cache_identity" in c)
    assert 'if share_str != "0.50" and share_str not in ref_cache_ids:' in cmp_cell
    tree = ast.parse(cmp_cell)
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "verify_matching_cache_identity"
    )
    fn_src = ast.get_source_segment(cmp_cell, fn_node)
    assert fn_src is not None
    ns = {"ref_cache_ids": {"0.50": "id_50"}}
    exec(fn_src, ns)
    verify_fn = ns["verify_matching_cache_identity"]
    doc_30 = {"negative_date_cache_manifest": {"identity": "id_30"}}
    doc_50_ok = {"negative_date_cache_manifest": {"identity": "id_50"}}
    doc_50_bad = {"negative_date_cache_manifest": {"identity": "wrong_50"}}
    # Optional 30% comparison (require_ref=False) returns identity without raising when 30% ref is absent
    assert verify_fn("arm_30", "0.30", doc_30, require_ref=False) == "id_30"
    # Mandatory check (require_ref=True) still raises when ref is missing or mismatched
    with pytest.raises(ValueError):
        verify_fn("arm_30", "0.30", doc_30, require_ref=True)
    assert verify_fn("arm_50", "0.50", doc_50_ok, require_ref=True) == "id_50"
    with pytest.raises(ValueError):
        verify_fn("arm_50", "0.50", doc_50_bad, require_ref=True)


def test_v2_full_all_internal_imports_resolve():
    """Verify every top-level and lazy internal import across recommender/experiments/v2_full/*.py resolves."""
    import ast
    import importlib

    pkg = "recommender.experiments.v2_full"
    bad = []
    for py_path in sorted(Path("recommender/experiments/v2_full").glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            mod_name = node.module or ""
            if node.level:
                parts = pkg.split(".")
                base = ".".join(parts[: len(parts) - node.level + 1])
                full = f"{base}.{mod_name}" if mod_name else base
            else:
                full = mod_name
            if not full.startswith("recommender"):
                continue
            mod = importlib.import_module(full)
            for alias in node.names:
                if alias.name != "*" and not hasattr(mod, alias.name):
                    bad.append((str(py_path), node.lineno, full, alias.name))
    assert bad == []


def test_audit_wave2_fixes_and_optimization_exact_parity():
    """Verify exact numerical parity and bug fixes from the hostile ESMM/Features/TPU/L4 audit."""
    import json
    from recommender.experiments.v2_full.multi_horizon import (
        NUM_ITEM_FUTURE_HORIZONS,
        compute_multi_horizon_item_losses,
    )
    from recommender.experiments.v2_full.muon import zeropower_via_newtonschulz5
    from recommender.experiments.v2_full.span_replenishment import (
        NUM_SPANS_5,
        compute_item_span_feats_from_params_torch,
        compute_live_span_replenishment_from_history,
        compute_span_raw_expected_and_due_z_scalar,
    )
    from recommender.experiments.v2_full.wave2_utils import WeightedRankerLoss, esmm_order_bce_loss
    from recommender.experiments.v2_full.wave2b_models import (
        Wave2BE2ERanker,
        _combine_esmm_logp_with_cond,
        _run_span_mlp,
    )

    torch.manual_seed(123)
    # 1. 6-edge erfc span expansion exact parity vs scalar reference
    params = torch.zeros((2, 4, 4), dtype=torch.float32)
    params[0, 0] = torch.tensor([12.0, 20.0, 0.55, 1.3])
    params[0, 1] = torch.tensor([0.0, 5.0, 0.85, 0.8])
    params[1, 2] = torch.tensor([45.0, 14.0, 0.40, 2.1])
    active = torch.tensor([[True, True, False, False], [False, False, True, False]])
    feats_t, raw_e_t = compute_item_span_feats_from_params_torch(params, active_mask=active, return_raw_expected=True)
    for b in range(2):
        for c in range(4):
            if not active[b, c]:
                assert torch.all(feats_t[b, c] == 0.0)
                continue
            d, mu, sig, ratio = [float(x) for x in params[b, c].tolist()]
            ref_norm, ref_dz, ref_e, ref_s = compute_span_raw_expected_and_due_z_scalar(d, mu, sig, ratio=ratio)
            np.testing.assert_allclose(raw_e_t[b, c].numpy(), ref_e, atol=1e-5, rtol=1e-4)
            np.testing.assert_allclose(feats_t[b, c, :, 0].numpy(), ref_norm, atol=1e-5, rtol=1e-4)
            np.testing.assert_allclose(feats_t[b, c, :, 1].numpy(), ref_dz, atol=1e-5, rtol=1e-4)
            np.testing.assert_allclose(feats_t[b, c, :, 2].numpy(), np.full(NUM_SPANS_5, ref_s), atol=1e-5, rtol=1e-4)

    # 2. Live span same-day order dedup & multi-pack volume summing
    c_a, i_a = compute_live_span_replenishment_from_history(
        query_day=40,
        cust_order_days=[10, 10, 10, 30],
        item_history={0: ([10, 10, 30], [5.0, 3.0, 4.0]), 1: ([10], [2.0])},
        n_bn=2,
        cust_prior=(20.0, 8.0),
        prod_med_prior=np.array([20.0, 25.0], dtype=np.float32),
        prod_std_prior=np.array([6.0, 7.0], dtype=np.float32),
    )
    c_b, i_b = compute_live_span_replenishment_from_history(
        query_day=40,
        cust_order_days=[10, 30],
        item_history={0: ([10, 30], [8.0, 4.0]), 1: ([10], [2.0])},
        n_bn=2,
        cust_prior=(20.0, 8.0),
        prod_med_prior=np.array([20.0, 25.0], dtype=np.float32),
        prod_std_prior=np.array([6.0, 7.0], dtype=np.float32),
    )
    np.testing.assert_allclose(c_a.numpy(), c_b.numpy(), atol=1e-6)
    np.testing.assert_allclose(i_a.numpy(), i_b.numpy(), atol=1e-6)

    # 3. Batched 3D Muon NS exact parity vs 2D NS
    mats = torch.randn((4, 32, 48), dtype=torch.float32)
    out_3d = zeropower_via_newtonschulz5(mats, steps=5)
    out_2d = torch.stack([zeropower_via_newtonschulz5(mats[i], steps=5) for i in range(4)], dim=0)
    assert torch.allclose(out_3d, out_2d, atol=1e-5, rtol=1e-4)

    # 4. Pure-Q SDPA + right-associated bilinear bias + factored _run_span_mlp exact parity
    vocab = {k: 3 for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")}
    mdl = Wave2BE2ERanker(
        product_attr_vocab_sizes=vocab,
        num_cities=4,
        num_regions=4,
        num_industries=4,
        num_demand_features=12,
        num_candidate_features=44,
        num_customer_features=14,
        num_pairwise_bias_features=44,
        pure_v_query=True,
        option_a_unseen_head=True,
        unseen_dropout_cold_prob=0.0,
        d_model=32,
        num_heads=4,
        memory_ffn_dim=64,
        memory_layers=1,
        max_seq_len=8,
        mlp_widths=(64, 32),
        aux_60d_enabled=False,
        num_item_future_horizons=NUM_ITEM_FUTURE_HORIZONS,
        esmm_order_gate=True,
        span_replenishment_enabled=True,
        top32_prm_reranker=True,
        seed=42,
    ).eval()
    with torch.no_grad():
        mdl.statistics_attention_weights.normal_(0.0, 0.2)
    b_s, c_s, m_s = 3, 10, 9
    v_bn = torch.randn(c_s, 32)
    v_exp = v_bn.unsqueeze(0).expand(b_s, -1, -1)
    cand_f = torch.randn(b_s, c_s, 44)
    mem = torch.randn(b_s, m_s, 32)
    k_mask = torch.zeros(b_s, m_s, dtype=torch.bool)
    k_mask[:, -2:] = True
    ks = torch.randn(b_s, m_s, mdl.statistics_attention_weights.size(2))
    # Compare fast SDPA + right-associated bias (return_diagnostics=False, v_shared=v_bn) vs MHA (return_diagnostics=True)
    _, h_fast, _ = mdl._attend_candidates(v_exp, cand_f, mem, k_mask, ks, False, v_shared=v_bn)
    _, h_ref, _ = mdl._attend_candidates(v_exp, cand_f, mem, k_mask, ks, True, v_shared=None)
    assert torch.allclose(h_fast, h_ref, atol=1e-5, rtol=1e-4)

    # Factored _run_span_mlp parity vs dense torch.cat(..., span_eye)
    static_m = torch.randn(b_s, c_s, mdl.mlp_blocks[0][0].in_features - (3 + NUM_SPANS_5))
    item_sp3 = torch.randn(b_s, c_s, NUM_SPANS_5, 3)
    eye_dense = torch.eye(NUM_SPANS_5).view(1, 1, NUM_SPANS_5, NUM_SPANS_5).expand(b_s, c_s, -1, -1)
    h_fact = _run_span_mlp(mdl.mlp_blocks, static_m, item_span_in=item_sp3, num_spans=NUM_SPANS_5, include_span_eye=True)
    h_dense = _run_span_mlp(mdl.mlp_blocks, static_m, torch.cat([item_sp3, eye_dense], dim=-1))
    assert torch.allclose(h_fact, h_dense, atol=1e-5, rtol=1e-4)

    # 5. Missing span tensors raises ValueError when span_replenishment_enabled=True
    with pytest.raises(ValueError, match="item_repl_params"):
        mdl(
            company_text_embedding=torch.randn(b_s, 1024),
            city_id=torch.ones(b_s, dtype=torch.long),
            region_id=torch.ones(b_s, dtype=torch.long),
            industry_id=torch.ones(b_s, dtype=torch.long),
            customer_features=torch.randn(b_s, 14),
            sequence=torch.zeros(b_s, 8, 9),
            attention_mask=torch.ones(b_s, 8, dtype=torch.long),
            seq_product_ids=torch.ones(b_s, 8, dtype=torch.long),
            seq_purchase_dates=torch.zeros(b_s, 8),
            prediction_day=torch.full((b_s,), 100.0),
            candidate_features=cand_f,
            precomputed_v_bn=v_bn,
        )

    # 6. M3: _combine_esmm_logp_with_cond stays float32 even on bf16 cond_logit
    j_bf16 = _combine_esmm_logp_with_cond(torch.tensor([-0.5]), torch.tensor([-2.0], dtype=torch.bfloat16))
    assert j_bf16.dtype == torch.float32

    # 7. esmm_order_bce_loss sanitizes NaN/inf on invalid slots
    bad_lg = torch.tensor([0.5, float("nan"), float("-inf")], requires_grad=True)
    loss_gate = esmm_order_bce_loss(bad_lg, torch.tensor([1.0, 0.0, 1.0]), torch.tensor([True, False, False]))
    assert torch.isfinite(loss_gate)
    loss_gate.backward()
    assert torch.isfinite(bad_lg.grad).all()
    assert bad_lg.grad[1].item() == 0.0 and bad_lg.grad[2].item() == 0.0

    # 8. C1, C2 & H2 in compute_multi_horizon_item_losses:
    #    Row 0: first_observed, all targets 0 -> C2: must produce ZERO grad on L_joint_main
    #    Row 1: returning, has_seen=False (all items unseen), buys item 0 -> H2: ZERO grad on L_gate_unseen; C1: ZERO grad on L_joint_main
    lg_jm = torch.zeros((2, 4, 4), requires_grad=True)
    lg_un_gate = torch.zeros((2, 4), requires_grad=True)
    allowed_b = torch.ones((2, 4), dtype=torch.bool)
    unseen_b = torch.ones((2, 4), dtype=torch.bool)  # zero seen items on both rows
    first_obs = torch.tensor([True, False])
    item_t = torch.zeros((2, 4, 4), dtype=torch.bool)
    item_t[1, 0, 0] = True
    item_v = torch.ones((2, 4), dtype=torch.bool)
    j_fn = WeightedRankerLoss(pos_weight=1.0, bce_weight=1.0, listwise_weight=0.0)
    l_mh = compute_multi_horizon_item_losses(
        main_horizon_logits=lg_jm,
        unseen_horizon_logits=None,
        item_targets=item_t,
        item_valid=item_v,
        allowed_bn=allowed_b,
        unseen_bn=unseen_b,
        first_observed=first_obs,
        horizon_loss_fn=j_fn,
        separated_main_targets=True,
        esmm_order_future_logits=torch.zeros((2, 4)),
        esmm_any_unseen_future_logits=lg_un_gate,
        esmm_cond_main_horizon_logits=None,
        esmm_cond_unseen_horizon_logits=None,
        esmm_horizon_joint_loss_fn=j_fn,
        esmm_horizon_order_bce_weight=0.0,
        esmm_horizon_unseen_gate_bce_weight=1.0,
    )
    l_mh.backward()
    assert lg_jm.grad is None or float(lg_jm.grad.abs().max()) == 0.0
    assert lg_un_gate.grad is None or float(lg_un_gate.grad.abs().max()) == 0.0

    # 9. Colab notebook config guards
    nb = json.loads(Path("notebooks/colab_v2_full_negative_dates.ipynb").read_text(encoding="utf-8"))
    nb_src = "\n".join("".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code")
    assert "TORCHINDUCTOR_FX_GRAPH_CACHE" in nb_src
    assert "XLA_PERSISTENT_CACHE_PATH" in nb_src
    assert '"--eval-batch-size", "512"' in nb_src
    assert "RUN_TIER1_EXTRA_NON_ESMM" not in nb_src
    assert '"--esmm-joint-bce-weight", "0.0"' in nb_src
    assert '"--esmm-joint-bce-weight", "0.35"' not in nb_src


def test_bucket_a_pure_bug_sampling_and_eval_fixes():
    """Verify all Bucket A pure-bug, uniform-calendar sampling, IPW, bias-init, and ESMM gate-eval fixes."""
    import json
    import math
    from pathlib import Path
    import pandas as pd

    from recommender.experiments.v2_full.confident_metrics import (
        apply_esmm_bayes_shift_logits,
        evaluate_esmm_order_gate,
        fit_oof_esmm_gate_calibration,
    )
    from recommender.experiments.v2_full.multi_horizon import compute_multi_horizon_item_losses
    from recommender.experiments.v2_full.negative_dates import (
        _negative_cache_identity,
        sample_uniform_calendar_negative_dates,
    )
    from recommender.experiments.v2_full.run_v2_full_neg_dates import _apply_output_bias_init
    from recommender.experiments.v2_full.run_v2_full_wave2 import (
        WeightedRankerLoss,
        compute_wave2_weighted_separated_losses,
    )
    from recommender.experiments.v2_full.wave2b_models import (
        TopKCloneCopurchaseReranker,
        Wave2BE2ERanker,
        combine_esmm_logits,
    )

    # 1. Uniform-calendar negative sampling: zero buy-day overlap, zero next_buf peeking, exact q_- & Bayes shift, distinct cache id
    days = pd.date_range("2025-01-01", periods=10, freq="D")
    # Customer A buys on day 0 and day 5 -> days 1,2,3,4,6,7,8,9 are ALL valid returning non-buy days (incl. day 4 = 1d before buy!)
    # Customer B buys on day 0 and day 9 -> days 1..8 are valid returning non-buy days
    # Customer C buys every day -> establishes all 10 trading days (and pool eligibility from day 1 onwards)
    rows_synth = [
        {"customer_id": "A", "purchase_date": days[0], "product_id": "s1"},
        {"customer_id": "A", "purchase_date": days[5], "product_id": "s1"},
        {"customer_id": "B", "purchase_date": days[0], "product_id": "s1"},
        {"customer_id": "B", "purchase_date": days[9], "product_id": "s1"},
    ] + [{"customer_id": "C", "purchase_date": d, "product_id": "s1"} for d in days]
    df_all = pd.DataFrame(rows_synth)
    prod_ids = ["s1"]
    uni_synth = {
        "num_base_names": 1,
        "bn_to_idx": {"bn1": 0},
        "all_pid_to_bn": {"s1": "bn1"},
        "pid_idx_to_bn_idx": np.array([0], dtype=np.int64),
    }

    class _MiniPool:
        def eligible_on(self, _ts):
            return {"s1"}

    pos_cases_synth = {
        "train": [None] * 16,  # request 16 negatives at ratio=1.0 (all 16 returning non-buy pairs for A + B)
        "val": [],
    }
    tc = days[-1] + pd.Timedelta(days=1)
    ts_end = tc + pd.Timedelta(days=5)
    sampled_all_dict, stats_all_dict = sample_uniform_calendar_negative_dates(
        df_all,
        prod_ids,
        uni_synth,
        _MiniPool(),
        positive_cases=pos_cases_synth,
        train_cutoff=tc,
        test_start=ts_end,
        neg_to_pos_ratio=1.0,
        min_pool_size=1,
        seed=42,
    )
    sampled_all = sampled_all_dict["train"]
    stats_all = stats_all_dict["train"]
    assert len(sampled_all) == 16
    # Day 4 (1 day before A's buy on day 5) MUST be sampled when all 16 pairs are requested (zero next_buf peeking!)
    assert days[4] in {b.date for b in sampled_all if b.customer == "A"}
    assert stats_all["sampling_mode"] == "uniform_calendar"
    assert stats_all["population_neg_pairs"] == 16
    assert stats_all["neg_keep_rate"] == pytest.approx(1.0)
    assert stats_all["bayes_logit_shift_1d"] == pytest.approx(0.0)

    # Subsample 4 out of 16 -> exact q_- = 0.25, shift = log(0.25) < 0
    sampled_sub_dict, stats_sub_dict = sample_uniform_calendar_negative_dates(
        df_all,
        prod_ids,
        uni_synth,
        _MiniPool(),
        positive_cases={"train": [None] * 4, "val": []},
        train_cutoff=tc,
        test_start=ts_end,
        neg_to_pos_ratio=1.0,
        min_pool_size=1,
        seed=42,
    )
    sampled_sub = sampled_sub_dict["train"]
    stats_sub = stats_sub_dict["train"]
    assert len(sampled_sub) == 4
    assert stats_sub["neg_keep_rate"] == pytest.approx(0.25)
    assert stats_sub["bayes_logit_shift_1d"] == pytest.approx(math.log(0.25))
    # Zero overlap with any positive purchase date
    buy_pairs = {(r.customer_id, pd.Timestamp(r.purchase_date).normalize()) for r in df_all.itertuples()}
    assert not ({(b.customer, b.date) for b in sampled_sub} & buy_pairs)

    id_kw = dict(
        shared_meta={"universe": {"num_base_names": 2, "base_names": ["a", "b"]}},
        tr_meta={"customer_ids": ["A", "B"]},
        va_meta={"customer_ids": ["A"]},
        commercial_sha256="sha_dummy",
        neg_to_pos_ratio=1.0,
        pre_due_negative_fraction=0.5,
        min_days_after_prev_purchase=1,
        min_days_before_next_purchase=3,
        min_gap_fraction_before_next=0.2,
        max_gap_fraction_after_prev=0.8,
        max_buffer_days=14,
        min_pool_size=1,
        seed=42,
        train_cutoff=tc,
        test_start=ts_end,
    )
    id_strat = _negative_cache_identity(**id_kw, sampling_mode="stratified")
    id_strat_default = _negative_cache_identity(**id_kw)
    id_unif = _negative_cache_identity(**id_kw, sampling_mode="uniform_calendar")
    assert id_strat == id_strat_default
    assert id_unif != id_strat

    # 2. Main seen-only mask in ESMM (1d + future horizons): unseen slots receive EXACT 0.0 gradient
    B, C = 3, 6
    main_lg_1d = torch.randn(B, C, requires_grad=True)
    unseen_lg_1d = torch.randn(B, C, requires_grad=True)
    allowed = torch.ones(B, C, dtype=torch.bool)
    unseen = torch.zeros(B, C, dtype=torch.bool)
    unseen[:, 3:] = True  # cols 0..2 seen, cols 3..5 unseen
    target = torch.zeros(B, C, dtype=torch.bool)
    target[:, 0] = True
    target[0, 4] = True
    fo = torch.zeros(B, dtype=torch.bool)
    loss_fn = WeightedRankerLoss(pos_weight=1.0, bce_weight=0.7, listwise_weight=1.0, listwise_mode="rcr")
    ld = compute_wave2_weighted_separated_losses(
        main_logits=main_lg_1d,
        main_aux_60d_logits=None,
        gen_unseen_logits=unseen_lg_1d,
        gen_unseen_aux_60d_logits=None,
        allowed_bn=allowed,
        unseen_bn=unseen,
        target_bn=target,
        aux_60d_bn=torch.zeros_like(target),
        full_window=torch.zeros(B, dtype=torch.bool),
        first_observed=fo,
        main_loss_fn=loss_fn,
        main_aux_loss_fn=loss_fn,
        unseen_next_loss_fn=loss_fn,
        unseen_60d_loss_fn=loss_fn,
        separated_main_targets=True,
        static_shapes=True,
        main_seen_only_mask=True,
    )
    ld["loss"].backward()
    assert float(main_lg_1d.grad[:, 3:].abs().max()) == 0.0
    assert float(main_lg_1d.grad[:, :3].abs().max()) > 0.0

    # Same for future horizons + bounded Horvitz-Thompson IPW on esmm_horizon_gate_sample_weight
    cond_mh_m = torch.randn(2, C, 4, requires_grad=True)
    cond_mh_u = torch.randn(2, C, 4, requires_grad=True)
    ord_fut = torch.zeros(2, 4, requires_grad=True)
    ug_fut = torch.zeros(2, 4, requires_grad=True)
    mh_tgt = torch.zeros(2, 4, C, dtype=torch.bool)
    mh_tgt[:, :, 0] = True
    mh_tgt[:, :, 4] = True
    mh_val = torch.ones(2, 4, dtype=torch.bool)
    q_minus = 0.2
    ipw_w = torch.tensor([q_minus, 1.0], dtype=torch.float32)  # row 0 = Y_0=1, row 1 = Y_0=0
    l_mh = compute_multi_horizon_item_losses(
        main_horizon_logits=None,
        unseen_horizon_logits=None,
        item_targets=mh_tgt,
        item_valid=mh_val,
        allowed_bn=allowed[:2],
        unseen_bn=unseen[:2],
        first_observed=fo[:2],
        horizon_loss_fn=loss_fn,
        unseen_horizon_loss_fn=loss_fn,
        separated_main_targets=True,
        esmm_order_future_logits=ord_fut,
        esmm_any_unseen_future_logits=ug_fut,
        esmm_cond_main_horizon_logits=cond_mh_m,
        esmm_cond_unseen_horizon_logits=cond_mh_u,
        esmm_horizon_order_bce_weight=1.0,
        esmm_horizon_unseen_gate_bce_weight=1.0,
        esmm_horizon_gate_sample_weight=ipw_w,
    )
    l_mh.backward()
    assert float(cond_mh_m.grad[:, 3:, :].abs().max()) == 0.0
    assert float(cond_mh_m.grad[:, :3, :].abs().max()) > 0.0
    # Row 0 gate grad magnitude must be exactly q_minus * Row 1 gate grad magnitude (identical targets & logits!)
    ratio_ord = float((ord_fut.grad[0] / ord_fut.grad[1]).mean())
    ratio_ug = float((ug_fut.grad[0] / ug_fut.grad[1]).mean())
    assert ratio_ord == pytest.approx(q_minus, rel=1e-5)
    assert ratio_ug == pytest.approx(q_minus, rel=1e-5)

    # 3. Output bias init: ESMM Main = -1.8, Option A = -6.0; non-ESMM Main = -6.0
    vocab = {k: 3 for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")}
    common_m_kw = dict(
        product_attr_vocab_sizes=vocab,
        num_cities=3,
        num_regions=3,
        num_industries=3,
        num_demand_features=12,
        d_model=16,
        num_heads=2,
        memory_layers=1,
        memory_ffn_dim=32,
        mlp_widths=(16,),
        max_seq_len=4,
        num_candidate_features=44,
        num_customer_features=14,
        num_pairwise_bias_features=44,
        pure_v_query=True,
        option_a_unseen_head=True,
        unseen_dropout_cold_prob=0.0,
        aux_60d_enabled=False,
        num_item_future_horizons=4,
        span_replenishment_enabled=True,
    )
    m_esmm = Wave2BE2ERanker(**common_m_kw, esmm_order_gate=True)
    _apply_output_bias_init(m_esmm, -6.0)
    assert m_esmm.main_span_out is not None and float(m_esmm.main_span_out.bias[0].item()) == pytest.approx(-1.8)
    assert m_esmm.option_a_head.span_out is not None and float(m_esmm.option_a_head.span_out.bias[0].item()) == pytest.approx(-6.0)
    assert m_esmm.option_a_head.factored_block0_span_film is True

    m_std = Wave2BE2ERanker(**common_m_kw, esmm_order_gate=False)
    _apply_output_bias_init(m_std, -6.0)
    assert m_std.main_span_out is not None and float(m_std.main_span_out.bias[0].item()) == pytest.approx(-6.0)

    # 4. TopKCloneCopurchaseReranker: true none-sink guarantee + bounded Step 2 sigmoid anchor scaling
    prm = TopKCloneCopurchaseReranker(
        d_model=16, d_hidden=16, d_prm=16, num_heads=2, k_top=4, accept_partner_anchors=True
    ).eval()
    with torch.no_grad():
        prm.clone_ffn[-1].weight.fill_(0.5)
        prm.clone_ffn[-1].bias.fill_(0.5)
        prm.cop_ffn[-1].weight.fill_(0.5)
        prm.cop_ffn[-1].bias.fill_(0.5)
        prm.clone_none_bias.fill_(100.0)
        prm.cop_none_bias.fill_(100.0)
    z0 = torch.randn(2, 6, 5)
    v_exp_prm = torch.randn(2, 6, 16)
    h_s_prm = torch.randn(2, 6, 5, 16)
    mask_c = torch.ones(2, 6, dtype=torch.bool)
    partner_ctx = {
        "v": torch.randn(10, 2, 16),
        "h": torch.randn(10, 2, 16),
        "z": torch.full((10, 2), 50.0),
        "valid": torch.ones(10, 2, dtype=torch.bool),
    }
    z_out, _ = prm(v_exp=v_exp_prm, hidden_s=h_s_prm, z0=z0, pool_mask=mask_c, partner_ctx=partner_ctx)
    assert float((z_out.detach() - z0).abs().max()) < 1e-6

    # 5. first_observed (~has_seen) 1d unseen_logits bypass untrained ord_1d
    m_esmm.eval()
    cand_fo = torch.zeros(2, 6, 44)
    cand_fo[0, :, 0] = 0.0  # row 0: cold-start first_observed (~has_seen)
    cand_fo[1, :3, 0] = 1.0  # row 1: returning (has_seen)
    v_bn_6 = torch.randn(6, 16)
    span_c = torch.zeros(2, 5, 4)
    span_i = torch.zeros(2, 6, 4)
    fwd_kw = dict(
        company_text_embedding=torch.zeros(2, 1024),
        city_id=torch.ones(2, dtype=torch.long),
        region_id=torch.ones(2, dtype=torch.long),
        industry_id=torch.ones(2, dtype=torch.long),
        customer_features=torch.zeros(2, 14),
        sequence=torch.zeros(2, 4, 9),
        attention_mask=torch.ones(2, 4, dtype=torch.long),
        seq_product_ids=torch.ones(2, 4, dtype=torch.long),
        seq_purchase_dates=torch.zeros(2, 4),
        prediction_day=torch.full((2,), 50.0),
        candidate_features=cand_fo,
        candidate_mask=torch.ones(2, 6, dtype=torch.bool),
        precomputed_v_bn=v_bn_6,
        cust_span_feats=span_c,
        item_repl_params=span_i,
        return_aux=False,
    )
    with torch.no_grad():
        m_esmm.esmm_order_gate_head.span_out.bias.fill_(5.0)
        r_hi = m_esmm(**fwd_kw)
        m_esmm.esmm_order_gate_head.span_out.bias.fill_(-5.0)
        r_lo = m_esmm(**fwd_kw)
    # Row 0 (first_observed) 1d unseen_logits must be IDENTICAL regardless of ord_1d; Row 1 (returning) must change!
    assert torch.allclose(r_hi["unseen_logits"][0], r_lo["unseen_logits"][0], atol=1e-6)
    assert float((r_hi["unseen_logits"][1] - r_lo["unseen_logits"][1]).abs().max()) > 1.0
    # Even with return_aux=False, ESMM conditional logits are returned for gate-only calibration
    assert r_hi["esmm_cond_main_logits"] is not None and r_hi["esmm_cond_unseen_logits"] is not None

    # 6. Direct ESMM gate evaluation, analytic Bayes shift, and OOF gate-only calibration
    n_d = 40
    is_neg = torch.tensor([False] * 20 + [True] * 20, dtype=torch.bool)
    ord_lg = torch.tensor([2.5] * 20 + [-2.5] * 20, dtype=torch.float32)
    ug_lg = torch.zeros(n_d, dtype=torch.float32)
    cm_lg = torch.randn(n_d, 6)
    cu_lg = torch.randn(n_d, 6)
    alw_d = torch.ones(n_d, 6, dtype=torch.bool)
    uns_d = torch.zeros(n_d, 6, dtype=torch.bool)
    uns_d[:, 3:] = True
    uns_d[0, :] = True  # row 0 is cold-start first_observed (~has_seen)
    tgt_d = torch.zeros(n_d, 6, dtype=torch.bool)
    tgt_d[:20, 0] = True
    tgt_d[:5, 4] = True
    cids = [f"c{i % 10}" for i in range(n_d)]

    gm = evaluate_esmm_order_gate(ord_lg, is_neg, has_seen=(alw_d & ~uns_d).any(dim=-1), bayes_logit_shift_1d=math.log(0.1))
    assert gm["date_roc_auc"] == pytest.approx(1.0)
    assert gm["n_excluded_first_observed"] == 1
    assert gm["bayes_shifted"]["mean_prob_all"] < gm["mean_prob_all"]

    cal_lg, cal_meta = fit_oof_esmm_gate_calibration(
        ord_lg,
        ug_lg,
        cm_lg,
        cu_lg,
        allowed_bn=alw_d,
        unseen_bn=uns_d,
        target_bn=tgt_d,
        is_negative_date=is_neg,
        customer_ids=cids,
        n_folds=2,
    )
    assert cal_meta["calibration_mode"] == "esmm_gate_oof"
    # Cold-start row 0 keeps exact untouched cond_unseen_logits
    assert torch.allclose(cal_lg[0], cu_lg[0], atol=1e-6)
    # Returning row 1: within-seen item probability ratio P(0)/P(1) MUST equal exact sigmoid(cm[1,0])/sigmoid(cm[1,1])!
    p_cal_seen = torch.sigmoid(cal_lg[1, :3])
    p_cond_seen = torch.sigmoid(cm_lg[1, :3])
    assert float(p_cal_seen[0] / p_cal_seen[1]) == pytest.approx(float(p_cond_seen[0] / p_cond_seen[1]), rel=1e-5)

    # Analytic Bayes shift helper matches exact combine_esmm_logits
    shift_v = math.log(0.05)
    bs_lg = apply_esmm_bayes_shift_logits(
        ord_lg, ug_lg, cm_lg, cu_lg, allowed_bn=alw_d, unseen_bn=uns_d, bayes_logit_shift_1d=shift_v
    )
    exp_seen_r1 = combine_esmm_logits(ord_lg[1:2, None] + shift_v, cm_lg[1:2, :3])
    assert torch.allclose(bs_lg[1:2, :3], exp_seen_r1, atol=1e-6)
    assert torch.allclose(bs_lg[0], cu_lg[0], atol=1e-6)

    # 7. Notebook guard: all 3 ESMM arms unpack TIER2_ESMM_BASE_ARGS (with --uniform-calendar-neg)
    # while Tier 1 keeps the stratified cache and exposes all 4 Muon routing arms (M0a..M0d) with M2b/M2c removed
    nb = json.loads(Path("notebooks/colab_v2_full_negative_dates.ipynb").read_text(encoding="utf-8"))
    t_cell = next("".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code" and "RUN_TIER2_ESMM" in "".join(c["source"]))
    assert '"--uniform-calendar-neg"' in t_cell
    assert "TIER2_ESMM_BASE_ARGS" in t_cell
    assert "RUN_TIER1_EXTRA_NON_ESMM" not in t_cell
    assert "eq5span" not in t_cell and "neg17" not in t_cell
    tier1_block, tier2_block = t_cell.split("TIER2_ESMM_BASE_ARGS = [")
    assert "--uniform-calendar-neg" not in tier1_block
    assert 'MUON_BASE_MODE = "all_muon"' in tier1_block
    for opt_arm in (
        "w2_2mem_neg50_mh_rcr_muon_ep7_mlr4e4_mwd01",
        "w2_2mem_neg50_mh_rcr_muon_ep7_mlr4e4_mwd01_heads_adamw",
        "w2_2mem_neg50_mh_rcr_muon_ep7_mlr4e4_mwd01_towers_adamw",
        "w2_2mem_neg50_mh_rcr_muon_ep7_mlr4e4_mwd01_towers_heads_adamw",
    ):
        assert opt_arm in tier1_block
    tier2_base_list = tier2_block.split("]", 1)[0]
    assert "--repeat-rich-features" not in tier2_base_list
    assert "_rr44_span_esmm" not in tier2_block
    assert "RUN_TIER2_TOP32_PRM" not in t_cell
    assert "TIER2_ESMM_DECAY5SPAN_ARGS" in tier2_block
    assert '[*TIER2_ESMM_DECAY5SPAN_ARGS, "--top32-prm-reranker"]' in tier2_block
    assert tier2_block.count("*TIER2_ESMM_BASE_ARGS") + tier2_block.count("*TIER2_ESMM_STD_ARGS") + tier2_block.count("*TIER2_ESMM_DECAY5SPAN_ARGS") >= 3

    # 7b. Verify cand_43 + CUST_11 (no --repeat-rich-features) + 5-span + ESMM + Top32 PRM forward & state-inference
    from recommender.experiments.v2_full.run_v2_full_neg_dates import _infer_wave2_cfg_from_state
    from recommender.experiments.v2_full.wave2b_models import Wave2BE2ERanker, strip_wave2b_training_aux

    m_c43 = Wave2BE2ERanker(
        product_attr_vocab_sizes={
            "category": 4, "subcategory": 4, "business_line": 4,
            "tier": 4, "unit": 4, "country_of_origin": 4,
        },
        num_cities=5,
        num_regions=5,
        num_industries=5,
        num_candidate_features=43,
        num_customer_features=11,
        num_pairwise_bias_features=43,
        pure_v_query=True,
        option_a_unseen_head=True,
        aux_60d_enabled=False,
        num_item_future_horizons=4,
        num_cust_cycle_horizons=0,
        cust_mlp_feature_indices=(),
        esmm_order_gate=True,
        span_replenishment_enabled=True,
        top32_prm_reranker=True,
    )
    out_c43 = m_c43(
        company_text_embedding=torch.randn(2, 1024),
        city_id=torch.ones(2, dtype=torch.long),
        region_id=torch.ones(2, dtype=torch.long),
        industry_id=torch.ones(2, dtype=torch.long),
        customer_features=torch.randn(2, 11),
        sequence=torch.randn(2, 8, 9),
        attention_mask=torch.ones(2, 8, dtype=torch.long),
        seq_product_ids=torch.randint(1, 17, (2, 8)),
        seq_purchase_dates=torch.linspace(1.0, 2.0, 8).unsqueeze(0).expand(2, -1),
        prediction_day=torch.full((2,), 800.0),
        candidate_features=torch.rand(2, 16, 43),
        candidate_mask=torch.ones(2, 16, dtype=torch.bool),
        cust_span_feats=torch.rand(2, 5, 4),
        item_repl_params=torch.rand(2, 16, 4),
        prod_inputs={
            "text_embedding": torch.randn(16, 1024),
            "demand_features": torch.randn(16, 65),
            "attr_ids": {
                k: torch.ones(16, dtype=torch.long)
                for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")
            },
        },
        return_aux=True,
    )
    assert out_c43["output"].scores.shape == (2, 16)
    assert out_c43["esmm_order_logits"].shape == (2, 5)
    assert out_c43["esmm_any_unseen_logits"].shape == (2, 5)
    inferred_c43 = _infer_wave2_cfg_from_state(strip_wave2b_training_aux(m_c43.state_dict()), {})
    assert inferred_c43["num_candidate_features"] == 43
    assert inferred_c43["num_customer_features"] == 11
    assert inferred_c43["use_replenishment_timing_43"] is True
    assert inferred_c43["use_repeat_rich_44"] is False
    assert inferred_c43["esmm_order_gate"] is True
    assert inferred_c43["span_replenishment_enabled"] is True
    assert inferred_c43["top32_prm_reranker"] is True

    # 7c. Neon Pro audit regressions: FP32 readout under bf16 autocast, cold-start output.logits guard,
    #     and unbiased expected_mean_weight normalization in esmm_order_bce_loss
    cf_cold = torch.rand(2, 16, 43)
    cf_cold[0, :, 0] = 0.0  # row 0 = cold-start (~has_seen)
    cf_cold[1, :4, 0] = 1.0  # row 1 = returning
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf16 = m_c43(
            company_text_embedding=torch.randn(2, 1024),
            city_id=torch.ones(2, dtype=torch.long),
            region_id=torch.ones(2, dtype=torch.long),
            industry_id=torch.ones(2, dtype=torch.long),
            customer_features=torch.randn(2, 11),
            sequence=torch.randn(2, 8, 9),
            attention_mask=torch.ones(2, 8, dtype=torch.long),
            seq_product_ids=torch.randint(1, 17, (2, 8)),
            seq_purchase_dates=torch.linspace(1.0, 2.0, 8).unsqueeze(0).expand(2, -1),
            prediction_day=torch.full((2,), 800.0),
            candidate_features=cf_cold,
            candidate_mask=torch.ones(2, 16, dtype=torch.bool),
            cust_span_feats=torch.rand(2, 5, 4),
            item_repl_params=torch.rand(2, 16, 4),
            prod_inputs={
                "text_embedding": torch.randn(16, 1024),
                "demand_features": torch.randn(16, 65),
                "attr_ids": {
                    k: torch.ones(16, dtype=torch.long)
                    for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")
                },
            },
            return_aux=True,
        )
    assert out_bf16["esmm_cond_main_logits"].dtype == torch.float32
    assert out_bf16["esmm_cond_unseen_logits"].dtype == torch.float32
    assert out_bf16["esmm_cond_item_horizon_logits"].dtype == torch.float32
    assert out_bf16["esmm_cond_unseen_item_horizon_logits"].dtype == torch.float32
    # Row 0 (~has_seen) must preserve untouched conditional main logits (not multiplied by OOD ord_1d)
    assert torch.allclose(out_bf16["output"].scores[0], out_bf16["esmm_cond_main_logits"][0], atol=1e-6)

    from recommender.experiments.v2_full.wave2_utils import esmm_order_bce_loss

    lg_ht = torch.tensor([0.5, -0.5, 0.2], dtype=torch.float32)
    tg_ht = torch.tensor([1.0, 0.0, 1.0], dtype=torch.float32)
    vm_ht = torch.tensor([True, True, True])
    sw_ht = torch.tensor([0.015, 0.015, 0.015], dtype=torch.float32)  # batch with zero Y_0=0 rows
    loss_hajek = esmm_order_bce_loss(lg_ht, tg_ht, vm_ht, sw_ht)
    loss_unbiased = esmm_order_bce_loss(lg_ht, tg_ht, vm_ht, sw_ht, expected_mean_weight=0.50)
    # With expected_mean_weight=0.50, a batch of only 0.015-weight rows is NOT inflated ~33x!
    assert float(loss_unbiased) == pytest.approx(float(loss_hajek) * (0.015 / 0.50), rel=1e-5)

    # 8. ERP unit-aware canonical liters/kg volume normalization + aligned log1p(2000) sequence cap
    from recommender.experiments.roadmap_v2.stage5_base_entity import build_base_name_sequences
    from recommender.experiments.v2_full.replenishment_timing import (
        SEQ_QTY_CAP_CANONICAL,
        VOLUME_UNITS_VERSION,
        convert_purchases_to_canonical_volume,
    )

    assert VOLUME_UNITS_VERSION == "canonical_liters_kg_v2"
    assert SEQ_QTY_CAP_CANONICAL == pytest.approx(2000.0)

    # 8a. Real ERP catalogue with explicit `unit` column: NEVER square Л/КГ, convert Т->kg, protect ШТ filters,
    #     convert ШТ promo bundle sharing a liquid base_name
    cat_erp = pd.DataFrame(
        [
            {"product_id": "p_drum_l", "product_name": "Oil 15W-40, 209л", "unit": "Л", "base_name": "Oil 15W-40"},
            {"product_id": "p_promo_sht", "product_name": "Промонабор Oil 15W-40, 4л + Фильтр", "unit": "ШТ", "base_name": "Oil 15W-40"},
            {"product_id": "p_grease_kg", "product_name": "Grease S3, 180кг", "unit": "КГ", "base_name": "Grease S3"},
            {"product_id": "p_ton", "product_name": "Reagent BC-464", "unit": "Т", "base_name": "Reagent BC-464"},
            {"product_id": "p_filter_sht", "product_name": "Фильтроэлемент VF 095.043.400GF25L-2", "unit": "ШТ", "base_name": "Filter VF"},
        ]
    )
    raw_erp = pd.DataFrame(
        [
            {"customer_id": "C1", "product_id": "p_drum_l", "quantity": 209.0},
            {"customer_id": "C1", "product_id": "p_promo_sht", "quantity": 2.0},
            {"customer_id": "C1", "product_id": "p_grease_kg", "quantity": 360.0},
            {"customer_id": "C1", "product_id": "p_ton", "quantity": 0.054},
            {"customer_id": "C1", "product_id": "p_filter_sht", "quantity": 22.0},
        ]
    )
    canon_erp = convert_purchases_to_canonical_volume(raw_erp, cat_erp, {})
    assert list(canon_erp["quantity"]) == pytest.approx([209.0, 8.0, 360.0, 54.0, 22.0])
    assert list(raw_erp["quantity"]) == pytest.approx([209.0, 2.0, 360.0, 0.054, 22.0])

    # 8b. Unitless synthetic catalogue fallback still parses pack size cleanly
    cat_vol = pd.DataFrame(
        [
            {"product_id": "p_drum", "product_name": "Oil 5W-30 208L"},
            {"product_id": "p_bottle", "product_name": "Oil 5W-30 1L"},
        ]
    )
    uni_vol = {
        "bn_to_idx": {"oil": 0},
        "all_pid_to_bn": {"p_drum": "oil", "p_bottle": "oil"},
    }
    raw_df = pd.DataFrame(
        [
            {"customer_id": "C1", "product_id": "p_drum", "quantity": 1.0},
            {"customer_id": "C1", "product_id": "p_bottle", "quantity": 10.0},
        ]
    )
    canon_df = convert_purchases_to_canonical_volume(raw_df, cat_vol, uni_vol)
    assert list(canon_df["quantity"]) == pytest.approx([208.0, 10.0])
    # Raw input DataFrame must remain untouched
    assert list(raw_df["quantity"]) == pytest.approx([1.0, 10.0])

    # 8c. Sequence quantity encoding with SEQ_QTY_CAP_CANONICAL=2000 separates 60L, 209L, and 1000L cleanly
    seq_df = pd.DataFrame(
        [
            {"customer_id": "C1", "purchase_date": pd.Timestamp("2025-01-02"), "product_id": "p_drum", "quantity": 60.0},
            {"customer_id": "C1", "purchase_date": pd.Timestamp("2025-01-05"), "product_id": "p_drum", "quantity": 209.0},
            {"customer_id": "C1", "purchase_date": pd.Timestamp("2025-01-10"), "product_id": "p_drum", "quantity": 1000.0},
        ]
    )
    rep_df = pd.DataFrame(
        [{"product_id": "p_drum", "base_name": "oil", "product_category": "C", "product_subcategory": "S", "business_line": "L"}]
    )
    seq_out = build_base_name_sequences(
        seq_df,
        ["C1"],
        [20],
        uni_vol,
        rep_df,
        {"C": 1},
        {"S": 1},
        {"L": 1},
        seq_len=4,
        quantity_log_cap=SEQ_QTY_CAP_CANONICAL,
    )["sequence"][0, :3, 0].numpy()
    assert seq_out[0] < seq_out[1] < seq_out[2] < 1.0
    assert float(seq_out[1]) == pytest.approx(math.log1p(209.0) / math.log1p(2000.0), abs=1e-5)


def test_neon_audit_regression_guards() -> None:
    """Verify every critical Neon audit fix across Muon, FiLM, PRM, ESMM IPW, span v5, and live_demo_server."""
    from recommender.experiments.v2_full.live_demo_server import (
        _infer_standalone_arch,
        _standalone_cust_timing,
        _standalone_item_timing,
    )
    from recommender.experiments.v2_full.multi_horizon import compute_multi_horizon_item_losses
    from recommender.experiments.v2_full.run_v2_full_wave2 import WeightedRankerLoss
    from recommender.experiments.v2_full.muon import (
        HybridMuonAdamW,
        MUON_HEAD_PREFIXES,
        partition_muon_parameters,
    )
    from recommender.experiments.v2_full.replenishment_timing import _customer_timing, _item_timing
    from recommender.experiments.v2_full.run_v2_full_neg_dates import _infer_wave2_cfg_from_state
    from recommender.experiments.v2_full.span_replenishment import (
        _MAX_CV2_LOG_VAR,
        _MAX_LOG_SIGMA,
        SPAN_REPLENISHMENT_CACHE_VERSION,
    )
    from recommender.experiments.v2_full.wave2b_models import (
        PerSpanFiLM,
        PerSpanLinearOut,
        TopKCloneCopurchaseReranker,
    )

    # 1. Muon: PerSpanFiLM / PerSpanLinearOut (even with num_spans > 8) & unseen_attn_head route to AdamW;
    #    _foreach_mul + _foreach_add_ step executes cleanly without TypeError.
    assert "unseen_attn_head." in MUON_HEAD_PREFIXES

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden = torch.nn.Linear(32, 32, bias=False)
            self.film = PerSpanFiLM(num_spans=16, dim=32)
            self.span_out = PerSpanLinearOut(num_spans=16, in_dim=32)
            self.unseen_attn_head = torch.nn.Linear(32, 32, bias=False)

    dm = _DummyModel()
    muon_p, _, _, _ = partition_muon_parameters(dm, exclude_prefixes=MUON_HEAD_PREFIXES)
    muon_ids = {id(p) for p in muon_p}
    assert id(dm.hidden.weight) in muon_ids
    assert id(dm.film.gamma) not in muon_ids and id(dm.film.beta) not in muon_ids
    assert id(dm.span_out.weight) not in muon_ids
    assert id(dm.unseen_attn_head.weight) not in muon_ids

    opt = HybridMuonAdamW(dm, lr=1e-3, muon_lr=1e-2)
    loss = dm.span_out(dm.film(dm.hidden(torch.randn(2, 16, 32)))).sum() + dm.unseen_attn_head(torch.randn(2, 32)).sum()
    loss.backward()
    # Explicitly verify the batched _foreach_mul + _foreach_add_ update syntax used on CUDA
    scales = [1.0]
    upds = [torch.ones_like(dm.hidden.weight)]
    scaled_upds = torch._foreach_mul(upds, [-0.01 * sc for sc in scales])
    w_before = dm.hidden.weight.detach().clone()
    with torch.no_grad():
        torch._foreach_add_([dm.hidden.weight], scaled_upds)
    assert torch.allclose(dm.hidden.weight, w_before - 0.01, atol=1e-6)
    opt.step()

    # 2. Span v5: _MAX_LOG_SIGMA^2 < _MAX_CV2_LOG_VAR prevents E[T_2] < E[T_1] inversion
    assert SPAN_REPLENISHMENT_CACHE_VERSION == 5
    assert _MAX_LOG_SIGMA ** 2 < _MAX_CV2_LOG_VAR

    # 3. TopKCloneCopurchaseReranker: zero-copy v_shared parity against v_exp + finite on unseen (-6.0) logits
    torch.manual_seed(0)
    prm = TopKCloneCopurchaseReranker(d_model=12, d_hidden=16, d_prm=8, num_heads=2, k_top=4).eval()
    h_in = torch.randn(2, 10, 5, 16)
    v_sh = torch.randn(10, 12)
    v_ex = v_sh.unsqueeze(0).expand(2, -1, -1)
    mask_in = torch.ones(2, 10, dtype=torch.bool)
    z0_neg = torch.full((2, 10, 5), -6.0)
    z0_neg[:, 0, :] = -5.0  # slightly better unseen candidate
    with torch.no_grad():
        out_shared, _ = prm(v_exp=v_ex, hidden_s=h_in, z0=z0_neg, pool_mask=mask_in, v_shared=v_sh)
        out_exp, _ = prm(v_exp=v_ex, hidden_s=h_in, z0=z0_neg, pool_mask=mask_in, v_shared=None)
    assert out_shared.shape == (2, 10, 5)
    assert torch.isfinite(out_shared).all()
    assert torch.allclose(out_shared, out_exp, atol=1e-6)

    # 4. _infer_wave2_cfg_from_state works without _span_one_hot_5d and rejects legacy esmm_order_head
    fake_state = {
        "main_span_out.weight": torch.zeros(5, 64),
        "main_span_out.bias": torch.zeros(5),
        "esmm_order_gate_head.net.0.weight": torch.zeros(32, 20),
    }
    inferred = _infer_wave2_cfg_from_state(fake_state, {"num_candidate_features": 44, "num_customer_features": 14})
    assert inferred["span_replenishment_enabled"] is True
    assert inferred["num_item_future_horizons"] == 4
    assert inferred["esmm_order_gate"] is True

    with pytest.raises(ValueError, match="esmm_order_head"):
        _infer_wave2_cfg_from_state({"esmm_order_head.0.weight": torch.zeros(5, 10)}, {})
    with pytest.raises(ValueError, match="esmm_order_head"):
        _infer_standalone_arch({"esmm_order_head.0.weight": torch.zeros(5, 10)}, {})
    with pytest.raises(NotImplementedError, match="main_prm_reranker"):
        _infer_standalone_arch({"main_prm_reranker.clone_beta_cos": torch.zeros(4)}, {})
    inferred_st_span = _infer_standalone_arch({"main_span_out.weight": torch.zeros(5, 64)}, {})
    assert inferred_st_span["span_replenishment_enabled"] is True
    assert inferred_st_span["num_item_future_horizons"] == 4

    # 5. Standalone timing parity with replenishment_timing on >365d gaps, |z|>6, and last_q==0
    days_long = [10, 500, 950]
    q_day = 1500
    t_ref, med_ref, std_ref = _customer_timing(days_long, q_day, (30.0, 15.0))
    t_st, med_st, std_st = _standalone_cust_timing(days_long, q_day, fallback_med=30.0, fallback_std=15.0)
    assert np.allclose(t_st, np.asarray(t_ref, dtype=np.float32), atol=1e-6)
    assert med_st == pytest.approx(med_ref) and std_st == pytest.approx(std_ref)

    it_ref, _, _, _ = _item_timing((days_long, 20.0, 0.0), q_day, (30.0, 15.0))
    it_st0, it_st1, _ = _standalone_item_timing(
        days_long, np.asarray([10.0, 10.0, 0.0], dtype=np.float32), q_day, prior_med=30.0, prior_std=15.0
    )
    assert it_st0 == pytest.approx(it_ref[0], abs=1e-6)
    assert it_st1 == pytest.approx(it_ref[1], abs=1e-6)

    # 6. multi_horizon.py h_joint_fn respects Horvitz-Thompson IPW (esmm_horizon_gate_sample_weight)
    B, C, H = 2, 4, 4
    cm = torch.zeros(B, C, H)
    cu = torch.zeros(B, C, H)
    ord_h = torch.tensor([[3.0, 3.0, 3.0, 3.0], [0.0, 0.0, 0.0, 0.0]])
    ug_h = torch.zeros(B, H)
    alw = torch.ones(B, C, dtype=torch.bool)
    uns = torch.tensor([[False, False, True, True], [False, False, True, True]])
    tgt = torch.zeros(B, C, H, dtype=torch.bool)
    tgt[1, 0, 0] = True
    fval = torch.ones(B, H, dtype=torch.bool)
    fo = torch.tensor([False, False])
    j_fn = WeightedRankerLoss(bce_weight=1.0, listwise_weight=0.0, pos_weight=1.0)
    # Use zero gate BCE weight so ONLY h_joint_fn contributes, verifying w_gate_h flows into h_joint_fn!
    w_unit = torch.tensor([1.0, 1.0])
    w_ipw = torch.tensor([10.0, 1.0])
    joint_m = torch.zeros(B, C, H)
    joint_m[0, :, :] = 3.0  # high false-positive joint logit on negative row 0
    joint_u = torch.zeros(B, C, H)
    joint_u[0, :, :] = 3.0
    loss_unit = compute_multi_horizon_item_losses(
        main_horizon_logits=joint_m,
        unseen_horizon_logits=joint_u,
        item_targets=tgt,
        item_valid=fval,
        allowed_bn=alw,
        unseen_bn=uns,
        first_observed=fo,
        horizon_loss_fn=j_fn,
        esmm_order_future_logits=ord_h,
        esmm_any_unseen_future_logits=ug_h,
        esmm_cond_main_horizon_logits=cm,
        esmm_cond_unseen_horizon_logits=cu,
        esmm_horizon_joint_loss_fn=j_fn,
        esmm_horizon_order_bce_weight=0.0,
        esmm_horizon_unseen_gate_bce_weight=0.0,
        esmm_horizon_gate_sample_weight=w_unit,
    )
    loss_ipw = compute_multi_horizon_item_losses(
        main_horizon_logits=joint_m,
        unseen_horizon_logits=joint_u,
        item_targets=tgt,
        item_valid=fval,
        allowed_bn=alw,
        unseen_bn=uns,
        first_observed=fo,
        horizon_loss_fn=j_fn,
        esmm_order_future_logits=ord_h,
        esmm_any_unseen_future_logits=ug_h,
        esmm_cond_main_horizon_logits=cm,
        esmm_cond_unseen_horizon_logits=cu,
        esmm_horizon_joint_loss_fn=j_fn,
        esmm_horizon_order_bce_weight=0.0,
        esmm_horizon_unseen_gate_bce_weight=0.0,
        esmm_horizon_gate_sample_weight=w_ipw,
    )
    assert float(loss_ipw) > float(loss_unit)


def test_tier2b_hist_bias_and_decoupled_prm_suite(tmp_path: Path):
    """Comprehensive verification of Tier 2b arms built directly on T2-1 (`span_esmm`):
      1. `build_product_pairwise_edges`: 7 channels, symmetric, zero diagonal, train-only PMI, excludes NONE/other.
      2. Arm 1 (`--self-attn-hist-bias`): finite under bf16 even on 0-history cold-start rows, AdamW routing, strict reload.
      3. Arm 2 (`--top32-prm-reranker --prm-decoupled`) vs Arm 3 (`--prm-tower-grad`): exact autograd stop-grad
         isolation (`tower_grad=False` -> ProductTower grad == 0; `tower_grad=True` -> ProductTower grad > 0 while
         Main/OptionA/CrossAttn/Memory remain exact 0.0), edge-weight shapes, and Muon routing.
      4. Full E2E `train_and_eval_negative_dates` 1-epoch smoke runs on `cand_43 + CUST_11` + ESMM + 5-span for all
         3 arms + checkpoint state inference + `strict=True` reload parity.
      5. Colab notebook Tier 2b configuration and strict arm isolation checks.
    """
    import json
    import subprocess
    import sys

    from recommender.experiments.v2_full.multi_horizon import NUM_ITEM_FUTURE_HORIZONS
    from recommender.experiments.v2_full.muon import partition_muon_parameters
    from recommender.experiments.v2_full.run_v2_full_neg_dates import (
        DEFAULT_NEG_DATES_MODEL_CFG,
        _infer_wave2_cfg_from_state,
        _make_wave2_model,
        train_and_eval_negative_dates,
    )
    from recommender.experiments.v2_full.span_replenishment import NUM_CUST_SPAN_FEATURES, NUM_SPANS_5
    from recommender.experiments.v2_full.wave2b_models import (
        NUM_PRODUCT_PAIRWISE_EDGES,
        Wave2BE2ERanker,
        build_product_pairwise_edges,
        strip_wave2b_training_aux,
    )
    from recommender.sequences import PURCHASE_DATE_ORIGIN

    # 1. `build_product_pairwise_edges` exact channel semantics
    c_test = 6
    demand_65 = torch.zeros(c_test, 65, dtype=torch.float32)
    demand_65[0, 22] = 1.0  # active app domain
    demand_65[1, 22] = 1.0  # shares active app domain with 0
    demand_65[2, 30] = 1.0  # "other" app bucket (col 30 -> excluded)
    demand_65[3, 30] = 1.0  # "other" app bucket (col 30 -> must NOT match 2)
    demand_65[0, 35] = 1.0  # active viscosity grade
    demand_65[1, 35] = 1.0  # shares active viscosity with 0
    demand_65[4, 64] = 1.0  # "NONE" viscosity bucket (col 64 -> excluded)
    demand_65[5, 64] = 1.0  # "NONE" viscosity bucket (col 64 -> must NOT match 4)
    prod_in_edges = {
        "text_embedding": torch.randn(c_test, 1024),
        "demand_features": demand_65,
        "attr_ids": {
            "category": torch.tensor([2, 2, 1, 1, 0, 0], dtype=torch.long),
            "subcategory": torch.tensor([2, 3, 3, 1, 0, 4], dtype=torch.long),
            "business_line": torch.tensor([2, 2, 2, 0, 3, 3], dtype=torch.long),
            "tier": torch.tensor([2, 3, 2, 1, 1, 2], dtype=torch.long),
            "unit": torch.full((c_test,), 2, dtype=torch.long),
            "country_of_origin": torch.full((c_test,), 2, dtype=torch.long),
        },
    }
    tr_tgt = torch.zeros(20, c_test, dtype=torch.bool)
    tr_tgt[:10, 0] = True
    tr_tgt[:10, 2] = True  # strong co-purchase between 0 and 2
    tr_tgt[10:, 4] = True
    tr_tgt[10:, 5] = True  # strong co-purchase between 4 and 5
    edges = build_product_pairwise_edges(prod_in_edges, tr_tgt)
    assert edges.shape == (c_test, c_test, NUM_PRODUCT_PAIRWISE_EDGES)
    assert edges.dtype == torch.float16
    assert torch.allclose(edges, edges.transpose(0, 1))
    assert float(edges.diagonal(dim1=0, dim2=1).abs().max()) == 0.0
    # Channel 0: PMI > 0 for co-purchased (0,2) and (4,5); 0 for never co-purchased (0,4)
    assert float(edges[0, 2, 0]) > 0.0 and float(edges[4, 5, 0]) > 0.0
    assert float(edges[0, 4, 0]) == 0.0
    # Channel 1: same_category (both `<NONE>` id 0 AND `<OOV>` id 1 must NOT match)
    assert float(edges[0, 1, 1]) == 1.0
    assert float(edges[2, 3, 1]) == 0.0  # `<OOV>` == 1 must not collide
    assert float(edges[4, 5, 1]) == 0.0  # `<NONE>` == 0 must not collide
    # Channel 3: same_viscosity excludes col 64 ("NONE")
    assert float(edges[0, 1, 3]) == 1.0 and float(edges[4, 5, 3]) == 0.0
    # Channel 5: same_application_domain excludes col 30 ("other")
    assert float(edges[0, 1, 5]) == 1.0 and float(edges[2, 3, 5]) == 0.0

    # 2 & 3. Direct model autograd & bf16 zero-history tests for Arms 1, 2, 3
    attr_vocabs = {
        k: {"<NONE>": 0, "<OOV>": 1, "A": 2, "B": 3, "C": 4}
        for k in ("category", "subcategory", "business_line", "tier", "unit", "country_of_origin")
    }
    common_kw = dict(
        product_attr_vocab_sizes={k: len(v) for k, v in attr_vocabs.items()},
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
        max_seq_len=8,
        mlp_widths=(64, 32),
        cust_mlp_feature_indices=(),
        esmm_order_gate=True,
        span_replenishment_enabled=True,
        product_pairwise_edges=edges,
        seed=42,
    )
    B, S_len = 3, 8
    cand = torch.rand(B, c_test, 43)
    cand[:, :, 0] = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    attn_m = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0, 0]], dtype=torch.long)
    seq_pids = torch.tensor([[0, 0, 0, 0, 0, 0, 0, 0], [1, 2, 3, 1, 0, 0, 0, 0], [1, 2, 0, 0, 0, 0, 0, 0]], dtype=torch.long)
    seq_dates = torch.tensor([[0.0] * 8, [1.0, 1.0, 1.05, 1.1, 0.0, 0.0, 0.0, 0.0], [1.0, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    fwd_kw = dict(
        company_text_embedding=torch.randn(B, 1024),
        city_id=torch.tensor([1, 2, 1], dtype=torch.long),
        region_id=torch.tensor([1, 2, 1], dtype=torch.long),
        industry_id=torch.tensor([1, 2, 1], dtype=torch.long),
        customer_features=torch.rand(B, 11),
        sequence=torch.rand(B, S_len, 9),
        attention_mask=attn_m,
        seq_product_ids=seq_pids,
        seq_purchase_dates=seq_dates,
        prediction_day=torch.tensor([450.0, 450.0, 450.0]),
        candidate_features=cand,
        candidate_mask=torch.ones(B, c_test, dtype=torch.bool),
        cust_span_feats=torch.rand(B, NUM_SPANS_5, NUM_CUST_SPAN_FEATURES),
        item_repl_params=torch.tensor([[[10.0, 14.0, 0.8, 1.0]] * c_test] * B),
        prod_inputs=prod_in_edges,
        return_aux=True,
    )

    # Arm 1: self_attn_hist_bias under bf16 with 0-history cold-start row
    m_hb = Wave2BE2ERanker(**common_kw, self_attn_hist_bias=True, top32_prm_reranker=False)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_hb = m_hb(**fwd_kw)
    assert torch.isfinite(out_hb["esmm_cond_main_logits"]).all()
    assert torch.isfinite(out_hb["esmm_cond_unseen_logits"]).all()
    (out_hb["esmm_cond_main_logits"].sum() + out_hb["esmm_cond_unseen_logits"].sum()).backward()
    assert m_hb.self_attn_pair_weights is not None and m_hb.self_attn_pair_weights.grad is not None
    assert float(m_hb.self_attn_pair_weights.grad.abs().sum()) > 0.0
    assert m_hb.self_attn_key_weights is not None and m_hb.self_attn_key_weights.grad is not None
    assert float(m_hb.self_attn_key_weights.grad.abs().sum()) > 0.0
    _, _, _, hb_muon_sum = partition_muon_parameters(m_hb)
    assert "self_attn_pair_weights" in set(hb_muon_sum["adamw_names"])
    assert "self_attn_key_weights" in set(hb_muon_sum["adamw_names"])
    # Direct Wave2BE2ERanker(..., product_pairwise_edges=None) strict reload must succeed seamlessly
    m_hb_reload = Wave2BE2ERanker(
        **{k: v for k, v in common_kw.items() if k != "product_pairwise_edges"},
        self_attn_hist_bias=True,
        top32_prm_reranker=False,
        product_pairwise_edges=None,
    )
    m_hb_reload.load_state_dict(m_hb.state_dict(), strict=True)
    assert m_hb_reload._product_pairwise_edges is not None
    assert torch.allclose(m_hb_reload._product_pairwise_edges, edges)

    # Arm 2 vs Arm 3: Exact autograd isolation from L(z_final) ONLY
    for tower_grad in (False, True):
        m_prm = Wave2BE2ERanker(
            **common_kw,
            self_attn_hist_bias=False,
            top32_prm_reranker=True,
            prm_decoupled=True,
            prm_tower_grad=tower_grad,
        )
        assert m_prm.main_prm_reranker is not None
        if tower_grad:
            assert m_prm.main_prm_reranker.clone_edge_weights is None
            assert m_prm.main_prm_reranker.cop_edge_weights is not None
            assert tuple(m_prm.main_prm_reranker.cop_edge_weights.shape) == (NUM_SPANS_5, 4, 1)
        else:
            assert m_prm.main_prm_reranker.clone_edge_weights is not None
            assert tuple(m_prm.main_prm_reranker.clone_edge_weights.shape) == (NUM_SPANS_5, 4, 6)
            assert m_prm.main_prm_reranker.cop_edge_weights is not None
            assert tuple(m_prm.main_prm_reranker.cop_edge_weights.shape) == (NUM_SPANS_5, 4, 5)
        # Seed tiny non-zero readout weight so first-step backward flows cleanly through PRM projections & edge biases
        with torch.no_grad():
            for prm_mod in (m_prm.main_prm_reranker, m_prm.unseen_prm_reranker):
                assert prm_mod is not None
                prm_mod.clone_ffn[-1].weight.fill_(0.05)
                prm_mod.cop_ffn[-1].weight.fill_(0.05)
        m_prm.zero_grad(set_to_none=True)
        out_p = m_prm(**fwd_kw)
        assert out_p["prm_base_main_logits"] is not None
        assert out_p["prm_base_unseen_logits"] is not None
        loss_zfinal = (
            out_p["esmm_cond_main_logits"].sum()
            + out_p["esmm_cond_item_horizon_logits"].sum()
            + out_p["esmm_cond_unseen_logits"].sum()
            + out_p["esmm_cond_unseen_item_horizon_logits"].sum()
        )
        loss_zfinal.backward()

        def _gn(prefix: str) -> float:
            return sum(
                float(p.grad.abs().sum().item())
                for n, p in m_prm.named_parameters()
                if n.startswith(prefix) and p.grad is not None
            )

        assert _gn("mlp_blocks.") == 0.0
        assert _gn("main_span_out.") == 0.0
        assert _gn("option_a_head.") == 0.0
        assert _gn("memory_encoder.") == 0.0
        assert _gn("cust_text_proj.") == 0.0
        assert _gn("main_prm_reranker.") > 0.0
        assert _gn("unseen_prm_reranker.") > 0.0
        if tower_grad:
            assert _gn("product_tower.") > 0.0
        else:
            assert _gn("product_tower.") == 0.0

        _, _, _, prm_muon_sum = partition_muon_parameters(m_prm)
        adamw_set = set(prm_muon_sum["adamw_names"])
        assert "main_prm_reranker.cop_edge_weights" in adamw_set
        assert "main_prm_reranker.clone_beta_cos" in adamw_set
        if not tower_grad:
            assert "main_prm_reranker.clone_edge_weights" in adamw_set

    # 4. Full 1-epoch E2E smoke training + state inference + strict=True reload for ALL 3 arms on cand_43 + CUST_11
    n_bn, n_tr_bn, seq_e2e = 10, 8, 6
    tr_base = int((pd.Timestamp("2025-09-01") - PURCHASE_DATE_ORIGIN).days)
    va_base = int((pd.Timestamp("2026-03-01") - PURCHASE_DATE_ORIGIN).days)
    tr_p, tr_p_c38, tr_p_e5 = _make_synthetic_split(n_rows=12, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_e2e, base_day=tr_base, is_neg=False, seed=91)
    tr_n, tr_n_c38, tr_n_e5 = _make_synthetic_split(n_rows=12, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_e2e, base_day=tr_base, is_neg=True, seed=92)
    va_p, va_p_c38, va_p_e5 = _make_synthetic_split(n_rows=8, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_e2e, base_day=va_base, is_neg=False, seed=93)
    va_n, va_n_c38, va_n_e5 = _make_synthetic_split(n_rows=8, n_bn=n_bn, n_train_bn=n_tr_bn, seq_len=seq_e2e, base_day=va_base, is_neg=True, seed=94)
    for m in (tr_p, tr_n, va_p, va_n):
        m["text_embedding"] = torch.randn(len(m["customer_ids"]), 1024)
    shared_meta = {
        "universe": {"num_base_names": n_bn, "trained_base_names": n_tr_bn, "base_names": [f"b{i}" for i in range(n_bn)]},
        "vocabs": {"city_vocab": {"c1": 1, "c2": 2, "c3": 3}, "region_vocab": {"r1": 1, "r2": 2, "r3": 3}, "industry_vocab": {"i1": 1, "i2": 2, "i3": 3}},
        "enrichment": {"product_vocabs": attr_vocabs},
        "prod_inputs": {
            "text_embedding": torch.randn(n_bn, 1024),
            "demand_features": torch.rand(n_bn, 65),
            "attr_ids": {k: torch.randint(0, 4, (n_bn,), dtype=torch.long) for k in attr_vocabs},
        },
    }

    def _dummy_mh(n: int):
        indptr = torch.zeros((4, n + 1), dtype=torch.long)
        idxs = []
        for h in range(4):
            lst = []
            for r in range(n):
                if (r + h) % 2 == 0:
                    lst.append((r + h) % n_tr_bn)
                indptr[h, r + 1] = len(lst)
            idxs.append(torch.tensor(lst, dtype=torch.int16))
        return {
            "cust_targets": torch.randint(0, 2, (n, 8), dtype=torch.bool),
            "cust_valid": torch.ones((n, 8), dtype=torch.bool),
            "item_valid": torch.ones((n, 4), dtype=torch.bool),
            "item_csr_indptr": indptr,
            "item_csr_indices": idxs,
        }

    def _dummy_span(n: int):
        return {
            "cust_span": torch.rand(n, NUM_SPANS_5, NUM_CUST_SPAN_FEATURES),
            "row_ptr_np": np.arange(n + 1, dtype=np.int64),
            "bn_idx_np": np.zeros(n, dtype=np.int16),
            "params_np": np.tile(np.array([[10.0, 14.0, 0.8, 1.0]], dtype=np.float16), (n, 1)),
        }

    base_t2b_cfg = {
        **DEFAULT_NEG_DATES_MODEL_CFG,
        "d_model": 32,
        "num_heads": 4,
        "memory_ffn_dim": 64,
        "memory_layers": 2,
        "seq_len": seq_e2e,
        "mlp_widths": (64, 32),
        "use_repeat_rich_44": False,
        "num_candidate_features": 43,
        "num_customer_features": 11,
        "num_pairwise_bias_features": 43,
        "cust_mlp_feature_indices": (),
        "aux_60d_enabled": False,
        "num_item_future_horizons": NUM_ITEM_FUTURE_HORIZONS,
        "num_cust_cycle_horizons": 0,
        "esmm_order_gate": True,
        "span_replenishment_enabled": True,
    }
    arm_specs = [
        ("t2b_histbias", {"self_attn_hist_bias": True, "top32_prm_reranker": False, "prm_decoupled": False, "prm_tower_grad": False}),
        ("t2b_prm_detached", {"self_attn_hist_bias": False, "top32_prm_reranker": True, "prm_decoupled": True, "prm_tower_grad": False}),
        ("t2b_prm_towergrad", {"self_attn_hist_bias": False, "top32_prm_reranker": True, "prm_decoupled": True, "prm_tower_grad": True}),
    ]
    for arm_name, arm_flags in arm_specs:
        cfg = {**base_t2b_cfg, **arm_flags}
        out_d = tmp_path / arm_name
        summary = train_and_eval_negative_dates(
            run_name=arm_name,
            shared_meta=shared_meta,
            tr_pos_meta=tr_p,
            va_pos_meta=va_p,
            neg_tr_meta=tr_n,
            neg_va_meta=va_n,
            tr_pos_cand38_mm=tr_p_c38,
            va_pos_cand38_mm=va_p_c38,
            tr_pos_extra5_mm=tr_p_e5,
            va_pos_extra5_mm=va_p_e5,
            neg_tr_cand38_mm=tr_n_c38,
            neg_va_cand38_mm=va_n_c38,
            neg_tr_extra5_mm=tr_n_e5,
            neg_va_extra5_mm=va_n_e5,
            multi_horizon_data={"pos_train": _dummy_mh(12), "neg_train": _dummy_mh(12), "pos_val": _dummy_mh(8), "neg_val": _dummy_mh(8)},
            span_replenishment_data={"pos_train": _dummy_span(12), "neg_train": _dummy_span(12), "pos_val": _dummy_span(8), "neg_val": _dummy_span(8)},
            model_cfg=cfg,
            out_dir=out_d,
            seed=42,
            epochs=1,
            batch_size=8,
            optimizer_name="muon",
            lr=1e-3,
            muon_lr=4e-4,
            weight_decay=0.01,
            muon_weight_decay=0.1,
            dev=torch.device("cpu"),
        )
        for k, expected in arm_flags.items():
            assert summary["loss_config"][k] is expected, f"{arm_name} loss_config[{k}] mismatch"
        st = torch.load(out_d / "best_calibrated.pt", map_location="cpu", weights_only=False)["model_state_dict"]
        assert "_product_pairwise_edges" in st
        assert tuple(st["_product_pairwise_edges"].shape) == (n_bn, n_bn, NUM_PRODUCT_PAIRWISE_EDGES)
        inferred = _infer_wave2_cfg_from_state(st, {})
        for k, expected in arm_flags.items():
            assert inferred[k] is expected, f"{arm_name} inferred[{k}] mismatch: {inferred}"
        assert inferred["num_candidate_features"] == 43
        assert inferred["num_customer_features"] == 11
        reloaded = _make_wave2_model(shared_meta, inferred, training_aux=False, seed=42, dev=torch.device("cpu"))
        reloaded.load_state_dict(strip_wave2b_training_aux(st), strict=True)
        assert torch.allclose(reloaded._product_pairwise_edges, st["_product_pairwise_edges"])

    # 5. CLI fail-fast validation for invalid flag combinations
    bad_cli_1 = subprocess.run(
        [sys.executable, "-m", "recommender.experiments.v2_full.run_v2_full_neg_dates", "--prm-decoupled"],
        capture_output=True, text=True, check=False,
    )
    assert bad_cli_1.returncode != 0 and "--prm-decoupled requires --top32-prm-reranker" in bad_cli_1.stderr
    bad_cli_2 = subprocess.run(
        [sys.executable, "-m", "recommender.experiments.v2_full.run_v2_full_neg_dates", "--top32-prm-reranker", "--prm-tower-grad"],
        capture_output=True, text=True, check=False,
    )
    assert bad_cli_2.returncode != 0 and "--prm-tower-grad requires --prm-decoupled" in bad_cli_2.stderr

    # 6. Notebook guard: Tier 2b 3 isolated arms built directly on T2-1 (`TIER2_ESMM_STD_ARGS`)
    nb = json.loads(Path("notebooks/colab_v2_full_negative_dates.ipynb").read_text(encoding="utf-8"))
    t_cell = next("".join(c["source"]) for c in nb["cells"] if c.get("cell_type") == "code" and "RUN_TIER2B_BIAS_PRM" in "".join(c["source"]))
    assert "RUN_TIER2B_BIAS_PRM = True" in t_cell
    assert "RUN_TIER2_ESMM = False" in t_cell
    assert "RUN_TIER1_MUON_SUITE = False" in t_cell
    assert '[*TIER2_ESMM_STD_ARGS, "--self-attn-hist-bias"]' in t_cell
    assert '[*TIER2_ESMM_STD_ARGS, "--top32-prm-reranker", "--prm-decoupled"]' in t_cell
    assert '[*TIER2_ESMM_STD_ARGS, "--top32-prm-reranker", "--prm-decoupled", "--prm-tower-grad"]' in t_cell
    assert "TIER2_PRIOR_COMPARISON_RUNS" in t_cell



