# Agent Guide & Reference Architecture (`AGENTS.md`)

This document guides coding agents working in the **final `v2_full` T2-1 5-Span ESMM** repository. For full mathematical and architectural details, see [`docs/TECHNICAL_ARCHITECTURE.md`](docs/TECHNICAL_ARCHITECTURE.md), [`docs/architecture_3d.html`](docs/architecture_3d.html), and [`README.md`](README.md).

---

## 1. Environment & Non-Negotiable Rules

- **Python, Lint & Test Runner:**
  - Always use `./venv/bin/python`, `./venv/bin/ruff check`, and `PYTHONPATH=. ./venv/bin/pytest tests/`.
  - CI runs `PYTHONPATH=. ./venv/bin/pytest tests/ --synthetic-only -q` and `./venv/bin/python -m ruff check recommender tests experiments tools --select F821,F822,F823`.
  - Hardware acceleration uses Apple Silicon `mps` or CUDA when available; CPU is the deterministic default for live serving verification.
- **Strict Temporal Split & Zero Test Leakage (`v2_full` Research & Validation):**
  - **Train:** `< 2026-02-01` (`137,765` positive baskets + `137,765` uniform-calendar negative dates).
  - **Validation:** `2026-02-01 .. 2026-06-30` (`16,623` positive baskets, `24,878` returning-calendar buyer-days).
  - **Held-Out Test:** `>= 2026-07-01`.
  - **NEVER** train on, tune on, inspect, or evaluate on the held-out Test split (`>= 2026-07-01`) inside research/validation code unless the user explicitly authorizes final test evaluation.
  - Full-data production refits (`< cutoff_date`, e.g., `< 2026-11-21`) are strictly isolated under `recommender/deployment_training/` and require explicit `--allow-full-data-deployment` opt-in.
- **Span Renewal Priors (`span_replenishment.py` v5):**
  - The normalized Log-Normal renewal shape (`fw_med_lapse` with EWMA `γ = 0.92`) is time- and cadence-invariant (`std(log(gap/μ)) ≈ 1.00`). On retraining, `build_or_load_span_replenishment_cache` and `prepare_full_deployment_dataset` automatically recompute train-only EB priors (`cust_log_std_prior`, `item_log_std_prior`) and seal them in `gap_priors.pt`.

---

## 2. Final Active Architecture (`Wave2BE2ERanker`, T2-1 5-Span ESMM)

- **Core Model:** [`recommender/experiments/v2_full/wave2b_models.py`](recommender/experiments/v2_full/wave2b_models.py) (`Wave2BE2ERanker`, `1,399,353` total params / `1,157,241` per-request params excluding cached `ProductTower`).
- **Inputs & Precomputed `v_bn`:**
  - `E2EProductTower` (`242,112` params): `1024D` `BAAI/bge-m3` pack-free text + `65D` structured specs + `6×16D` attribute embeddings → `128D` L2-normalized `v_bn` (`1,231×128` prod / `1,141×128` val). Precomputed and sealed once per release (`0 ms` live).
  - Customer Token 0 (`210,784` params): `1024D` company text + `city/region/industry` embeddings + `cust_11` (`CUST_7` + `cust_timing_4`).
  - History Sequence (`SEQ_10`, `32` events): `v_bn[seq_ids] + pos_emb + type_emb` + `5` canonical-volume sequence stats + `5` live 5-span history status indicators (`hist_curr_5`).
  - Candidate Features (`cand_43`): `cand_38` (`NativeBaseNameFeatureEngine`) + `extra_cand_5` (manager/region/CF) + `item_timing_2` (`due_z_1d`, `lapse_prob_1d`).
  - v5 Log-Normal 5-Span Replenishment: `cust_span_feats (B, 5, 4)` and `item_span_feats (B, C, 5, 3)` across `1d`, `1–7d`, `8–16d`, `17–30d`, `31–60d`.
- **Unified Memory & Dual Heads:**
  - 2-layer, 8-head Memory Transformer (`330,752` params, `d=128`, `FFN=384`) over 33 tokens (Token 0 never masked).
  - Main Repeat Branch: 8-head Pure-Q (`Q=v_bn`) Full-43 biased cross-attention (`72,384` params) + `O(C)` seen-only Repeat Competition + `[384, 192, 96]` 5-Span FiLM MLP (`268,037` params).
  - Unseen Cross-Sell Branch: separated `OptionAUnseenHead` (`266,501` params) isolated from repeat gradients.
  - Dual 5-Span ESMM Gates: `esmm_order_gate_head` (`2,309` params, `18D → 5`) and `esmm_unseen_gate_head` (`2,117` params, `15D → 5`), combined in log-probability space with analytic Bayes shift `log(q_-)` and carried-over OOF Platt returning-calendar calibration.
- **Separated Fast `p_purchase` Path (`forward_order_gate_only`):**
  - Runs Token 0 → Memory → Main Cross-Attn → Main 5-Span MLP → `esmm_order_gate_head` **strictly over each buyer's `K` seen formulations** (`median K = 4` vs. `1,231`), skipping `OptionAUnseenHead`, `esmm_unseen_gate_head`, and all unseen items.
  - Guaranteed `< 1e-5` parity (`5.96e-7` measured on `release/v2_full_202612/best_ndcg.pt`), running at `0.24 ms/buyer` CPU (`0.64 s` for 2,678 active 90d buyers).

---

## 3. Active Production & Validation Artifacts (Local, Gitignored)

| Path | Description |
| :--- | :--- |
| `release/ACTIVE_RELEASE.json` → `release/v2_full_202612/` | Active 100%-data production bundle (`cutoff < 2026-11-21`, `1,231` formulations, `1,781` SKUs, 3 SHA-256 verified checkpoints: `ndcg` ep 4, `discovery` ep 2, `calibrated` ep 1, precomputed `v_bn`, `gap_priors.pt`, `calibrators.json`). |
| `checkpoints/v2_full/neg_dates_w2_2mem_neg50_mh_rcr_muon_ep7_all_muon_span_esmm-seed42/` | Canonical Train-Split (`< 2026-02-01`) T2-1 5-Span ESMM checkpoints (`best_ndcg.pt` ep 4, `best_discovery.pt` ep 2, `result.json`) backing the Historical Validation tab (`16,623` Val baskets). |
| `experiments/v2_full/v2_full_reference.json` | Canonical `v2_full` validation reference metadata. |
| `dist/b2b_recommender_standalone_demo.zip` | Self-contained ~405 MB standalone demo bundle with both model versions, runtime data, code, and cross-platform start/stop scripts. |

---

## 4. Key Modules & Entry Points

| Module | Role |
| :--- | :--- |
| [`recommender/deployment_training/live_inference.py`](recommender/deployment_training/live_inference.py) | `DeploymentLiveInferenceEngine`, `_LiveExtraCand5Engine`, `rank_buyers_by_purchase_prob`, `load_default_train_split_validation_engine`, `create_deployment_server`. |
| [`recommender/deployment_training/cli.py`](recommender/deployment_training/cli.py) | Production CLI: `prepare`, `train`, `bundle`, `verify`, `run`, `infer`, `buy-now`, `serve`, `package-demo`. |
| [`recommender/deployment_training/package_standalone_demo.py`](recommender/deployment_training/package_standalone_demo.py) | Packages both models, runtime data, `configs/`, `recommender/`, `demo_app.py`, and macOS/Linux/Windows start & stop scripts into a standalone ZIP. |
| [`recommender/experiments/v2_full/demo_engine.py`](recommender/experiments/v2_full/demo_engine.py) | `V2FullLiveDemoEngine` serving Train-Split `evaluate_case` (`16,623` Val baskets) and `backtest_buy_now_on_val_date`. |
| [`recommender/experiments/roadmap_v2/demo_dashboard.py`](recommender/experiments/roadmap_v2/demo_dashboard.py) | Unified 3-tab web dashboard HTML/JS (Live Inference, Buy Now Radar, Historical Validation, Prod Ckpt switcher, Web Shutdown). |
| [`recommender/experiments/v2_full/wave2b_models.py`](recommender/experiments/v2_full/wave2b_models.py) | `Wave2BE2ERanker`, `OptionAUnseenHead`, `forward_order_gate_only`, ESMM log-prob combination. |
| [`recommender/experiments/v2_full/span_replenishment.py`](recommender/experiments/v2_full/span_replenishment.py) | v5 EWMA Fenton-Wilkinson Log-Normal 5-Span replenishment engine & train-only EB priors. |
| [`recommender/experiments/v2_full/muon.py`](recommender/experiments/v2_full/muon.py) | All-Muon + AdamW optimizer partitioning (`>90%` params under Muon). |
