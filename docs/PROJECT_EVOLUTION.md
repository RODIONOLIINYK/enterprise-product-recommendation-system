# Project Evolution, Milestones & Achieved Improvements

This document records the complete engineering history of the **B2B Industrial Chemical Replenishment & Cross-Sell Recommender (`Wave2BE2ERanker`, T2-1 5-Span ESMM)** — from the initial popularity and CatBoost baselines to the final single-stage end-to-end transformer with calibrated 5-span purchase-timing (`p_purchase`), separated fast Buy-Now gate, and standalone production demo.

Every metric below comes directly from strict temporal-split evaluation runs (zero look-ahead leakage; future held-out Test split `>= 2026-07-01` untouched during development and only evaluated once on explicit authorization).

---

## 1. End-to-End Progression Summary

| Phase | Period | Architecture & Key Engineering Milestones | Eval Scope | Recall@10 | NDCG@10 | New / Unseen@10 | Headline Win |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **0. Early CatBoost Prototypes** | `2026-07-16 .. 08-18` | Initial replenishment CatBoost Ranker → Classifier on sampled subsets before pivoting to full-catalogue ranking | Sampled subset | — | — | — | Validated ERP cleaning & repeat signal |
| **1. Popularity Baseline** | `2026-10-07 .. 11-07` | Strict temporal split, paid-sale scope (`ПРОДАЖА` + `ТОВАР`), full-catalogue evaluation | v1 Val (`6,191` SKU) | `17.88%` | `0.0925` | — | Zero-leakage benchmark floor |
| **2. First Two-Tower (Stage 1)** | `2026-11-07` | 128D `CustomerTower` + `ProductTower` (`BAAI/bge-m3` 1024D text + history Transformer) | v1 Val (`6,191` SKU) | `47.60%` | `0.3007` | — | **`+29.72 pp`** R@10 over popularity |
| **3. First `UPS-CANR` (Stage 2)** | `2026-11-07` | 33-token Customer Memory (Token 0 + 32 hist), 4-head cross-attention, Top-50 reranking | v1 Val (`6,191` SKU) | `66.69%` | `0.5347` | — | **`+19.09 pp`** R@10 over Stage 1 |
| **4. Discovery Ref + Stats Attn** | `2026-11-08 .. 11-10` | Removed noisy SKU ID embeddings; added rolling prior-sale pool & bilinear `statistics_attention` | v1 Val (`6,191` SKU) | `76.15%` | `0.5924` | `11.25%` (`209/1,857`) | **`+9.46 pp`** R@10 over Stage 2 v1 |
| **5. Rolling Causality & 100-Slates** | `2026-11-10 .. 11-14` | Closed demand look-ahead leaks (`rolling_observed_v2` `< t` stats); expanded to 100-item slates | v1 Val (`6,191` SKU) | `77.10%` | `0.6022` | `13.73%` (`255/1,857`) | Beat Standalone CatBoost (`75.82%` R@10, `202` new) by **`+1.28 pp`** & **`+53`** new hits |
| **6. Canonical `base_name` + Full-Pool** | `2026-11-21 .. 11-22` | Unified pack variants (`841` SKUs → `585` formulations) + causal pack resolver; `65D` specs + financial/mgr features; cold-start baskets; **eliminated Stage 1 MLP truncation** | v1 Mixed Val (`6,480` BN) | `80.89%` | `0.6346` | `21.62%` (`372/1,721`) | Serving latency **`1,845 ms → 4.6 ms`** (**`400×`** speedup) |
| **7. 3-Year `v2_full` Single-Stage E2E** | `2026-11-25 .. 11-26` | 3-year ERP (`137,765` Train, `16,623` Val, `1,141` BN); eliminated Stage 1 pretraining via cached `E2EProductTower`; `cand_42`, Pure-Q (`Q=v_bn`), Full-42 bias, 2-layer Memory, separated `OptionAUnseenHead`, 365d recency | `v2_full` Val (`16,623` BN) | `82.26%` | `0.65476` | Blended `1,255` / Pure Unseen **`52.27%`** (`2,350/4,496`) | Beat `v2_full` CatBoost (`81.61%` / `0.6438`); Authorized Held-Out Test (7.4 mo out-of-time): **`83.03%`** R@10 on trained pairs (`+4.51 pp` on unlearned products via recency) |
| **8. T2-1 5-Span ESMM + v5 Log-Normal + All-Muon** | `2026-12-01 .. 12-07` | Solved **when** a buyer orders: uniform-calendar negative dates (`neg50`), v5 EWMA Fenton-Wilkinson Log-Normal 5-Span (`1d..60d`, zero weekday cliffs), Dual-Gate 5-Span ESMM (`esmm_order_gate_head` + `esmm_unseen_gate_head`), `O(C)` RCR, All-Muon (`>90%` params), Bayes shift + OOF Platt | `v2_full` Val (`16,623` BN + `24,878` buyer-days) | `82.09%` (`82.20%` Ep 2) | **`0.65614`** *(new best)* | Blended `1,168` (`1,216` Ep 2) / Pure Unseen `47.9%` (`50.7%` Ep 2) | **Order Gate ROC-AUC `0.8803`**, **OOF Platt ECE `0.0007`**, Brier `0.0111`; 4 future horizons: **`78.5%–80.3%`** R@10, **`0.863–0.875`** Any-Buy AUC |
| **9. 100%-Data Prod Refit + Fast Buy-Now + Standalone App** | `2026-12-08 .. 12-09` | Trained `release/v2_full_202612/` on 100% data (`cutoff < 2026-11-21`, `1,231` BN, `1,781` SKUs, `43,830` companies) on Colab L4 GPU (`42.8 min`, BF16 AMP, GPU-resident ring buffer); engineered **`forward_order_gate_only()`** (`K≈4` seen items only) + 3-tab demo + standalone 404 MB ZIP | Production Live + Isolated ZIP Verification | Full 1,231-SKU: `~15 ms` model / `~48 ms` total | Parity vs full model: **`5.96e-7`** max logit diff | Val-date `2026-05-14` backtest: **`11/20 (55%)`** 1d hits (`12.4×` lift), **`19/20 (95%)`** 1–7d hits | Buy-Now Radar: **`0.24 ms/buyer`** (`0.64 s` / 2,678 active, `1.46 s` / 8,723 all — **`87×`** faster neural pass / **`38×`** faster end-to-end) |

---

## 2. Headline Gains Achieved Across the Project

1. **Ranking Quality (`+64.3 pp` Recall@10, `+0.564` NDCG@10 over baseline):**
   - Progressed from `17.88%` Recall@10 / `0.0925` NDCG@10 (Popularity) → `47.60%` (Two-Tower) → `66.69%` (First Cross-Attention) → `77.10%` (Rolling Causal, beating CatBoost) → `80.89%` (Canonical Formulations + Full-Pool) → **`82.26%` Recall@10 / `0.65614` NDCG@10** (`Wave2BE2ERanker`, T2-1 5-Span ESMM).
   - Consistently outperformed tuned GBDT (CatBoost) baselines on both v1 (`+1.28 pp` R@10, `+53` new-item hits) and 3-year `v2_full` (`+0.65 pp` R@10, `+0.0123` NDCG@10).
2. **Cold-Start & Unseen Cross-Sell (`11.25%` → `52.27%` Pure Unseen Recall@10):**
   - Eliminating noisy SKU ID memorization, introducing canonical `base_name` formulation unification with `BAAI/bge-m3` 1024D text + 65D structured technical specifications, and isolating cross-sell gradients inside `OptionAUnseenHead` drove Pure Unseen Recall@10 to **`52.27%`** (`2,350 / 4,496` unseen items in Top-10) while keeping strong generalization on unseen 7.4-month out-of-time products (`+4.51 pp` via 365d recency).
3. **Purchase-Timing & Calibrated Multi-Horizon Forecasting (`0.8803` ROC-AUC, `0.0007` ECE):**
   - Replaced brittle discrete calendar-day histograms (which caused weekday cliff artifacts) with **v5 EWMA Fenton-Wilkinson Log-Normal** renewal survival (`std(log(gap/μ)) ≈ 1.00`, cadence- and calendar-invariant) across 5 contiguous horizons (`1d`, `1–7d`, `8–16d`, `17–30d`, `31–60d`).
   - Added Dual-Gate 5-Span ESMM (`esmm_order_gate_head` + `esmm_unseen_gate_head`) trained with 50% uniform-calendar negative dates, analytic Bayes prior shift `log(q_-)`, and carried-over OOF Platt calibration — reaching **`0.8803` Order Gate ROC-AUC**, **`0.0007` ECE**, and **`12.4×` Top-20 lift** (`55%` same-day hits, `95%` 7-day hits) in live calendar backtests.
4. **Inference Architecture & Speed (`1,845 ms → 15 ms` full slate; `0.24 ms/buyer` Buy-Now Radar):**
   - Eliminated Stage 1 retrieval truncation and precomputed `E2EProductTower` embeddings (`1,231 × 128` L2-normalized `v_bn` sealed at release time → `0 ms` live).
   - Engineered **`forward_order_gate_only()`**, which runs strictly over each buyer's `K` seen formulations (`median K = 4` vs `1,231` catalog) and skips `OptionAUnseenHead` and unseen items, achieving **`5.96e-7`** max logit difference against the full model while scoring **2,678 active buyers in `0.64 s` (`0.24 ms/buyer`)** on CPU.
5. **Training Throughput & Production Packaging (`42.8 min` 100%-data refit on Colab L4; Self-Contained Demo ZIP):**
   - Replaced AdamW on `>90%` of matrix weights with **All-Muon** (`Newton-Schulz` orthogonalization) and added GPU-resident ring-buffered pre-collated batching with `torch.bfloat16` AMP on **Google Colab NVIDIA L4**, training the full 100%-data production refit (`252,188` positive baskets + `252,188` negative calendar days) to convergence in **`42.8 minutes`**.
   - Sealed 3 SHA-256 verified checkpoints (`ndcg`, `discovery`, `calibrated`) + both Production and Historical Validation engines into a **strictly demo-only standalone ZIP** (`dist/b2b_recommender_standalone_demo.zip`, 404 MB) with one-click macOS/Linux/Windows launch & shutdown.

---

## 3. Technology Stack & Engineering Choices

| Layer | Technologies Used | Role & Why It Was Chosen |
| :--- | :--- | :--- |
| **Deep Learning & Training** | **PyTorch** (`torch.nn`, `BF16 AMP`, SDPA/einsum), **All-Muon + AdamW** (`recommender/experiments/v2_full/muon.py`) | Custom 1.40M-param `Wave2BE2ERanker` (2-layer Memory Transformer, 8-head Pure-Q Full-43 cross-attention, 5-Span FiLM MLP, separated `OptionAUnseenHead`, Dual-Gate 5-Span ESMM). All-Muon orthogonalizes `>90%` of matrix params for faster convergence and better NDCG@10. |
| **Compute & Acceleration** | **Google Colab (NVIDIA L4 24GB GPU)**, CUDA `BF16` AMP, Apple Silicon `MPS` / deterministic `CPU` serving | Colab L4 + pinned GPU-resident ring-buffer trains the full 100%-data model in `42.8 min`; production serving runs deterministically on commodity CPU (`0.24 ms/buyer` Buy-Now, `~15 ms` full 1,231-item ranking) with zero GPU hosting cost. |
| **Semantic Text Embeddings** | **Hugging Face `BAAI/bge-m3`** (`1024D` multilingual Russian/English dense vectors, `sentence-transformers` / `transformers`) | Captures pack-free chemical formulations (viscosity, base oil, OEM approvals) and B2B company profiles for strong cold-start and cross-sell generalization without noisy SKU ID memorization. |
| **Data Engineering & Features** | **Python 3.11+**, **Pandas**, **PyArrow / Parquet**, **NumPy**, **TOML** (`configs/product_scope.toml`) | Causal `< t` ERP sales ingestion (`NativeBaseNameFeatureEngine` `cand_38` + `_LiveExtraCand5Engine` manager/region/CF + `65D` structured technical specs + canonical pack-variant unification). |
| **Renewal & Calibration Math** | **SciPy / NumPy** (`v5 EWMA Fenton-Wilkinson Log-Normal` survival, Train-Only Empirical Bayes priors, **OOF Platt Logistic Calibration**, analytic Bayes shift `log(q_-)`) | Cadence-invariant 5-span purchase hazard modeling (`1d`, `1–7d`, `8–16d`, `17–30d`, `31–60d`) achieving `0.0007` ECE without weekday cliff artifacts. |
| **Serving, UI & 3D Docs** | **Python `ThreadingHTTPServer` REST API**, Zero-CDN **HTML5 Canvas + SVG** (`docs/architecture_3d.html`, `docs/architecture_3d.svg`), **SHA-256** release manifests | Zero external web frameworks or CDNs required — works 100% offline in the standalone demo ZIP with interactive 3-tab UI (Live Inference, Buy Now Radar, Historical Validation) and interactive 3D architecture explorer. |
| **Quality & CI** | **pytest** (`595` synthetic CI tests), **Ruff** static analysis, **AST-traced Demo Packager** | Strict zero-leakage temporal split guards, `< 1e-5` Buy-Now parity tests, and automated demo-only ZIP packaging verified in isolated directories. |

---

## 4. Key Architectural Turning Points (What Made the Biggest Difference)

1. **Canonical `base_name` Unification (`Phase 6`):**
   - B2B industrial chemicals are sold in multiple pack sizes (e.g., 1L, 4L, 20L, 208L drum) of the same formulation. Predicting at the formulation (`base_name`) level and resolving pack size causally afterward eliminated label fragmentation and boosted Recall@10 by **`+3.79 pp`** (`77.10% → 80.89%`) and Unseen@10 by **`+7.89 pp`** (`13.73% → 21.62%`).
2. **Eliminating Two-Stage Retrieval Truncation (`Phase 6 → 7`):**
   - Precomputing `E2EProductTower` into a static `(1,231 × 128)` matrix made full-catalogue single-stage scoring (`~15 ms`) faster than the legacy Stage 1 + Stage 2 pipeline (`1,845 ms → 4.6 ms` on v1) while removing Stage 1 recall ceiling errors completely.
3. **Gradient-Isolated `OptionAUnseenHead` (`Phase 7`):**
   - Repeat replenishment dominates B2B order volume (`~80%` of lines), causing shared output heads to suppress cross-sell items. Separating unseen candidates into a dedicated head with isolated gradients lifted Pure Unseen Recall@10 to **`52.27%`**.
4. **v5 Log-Normal 5-Span ESMM + Separated Fast `p_purchase` Gate (`Phase 8 → 9`):**
   - Jointly modeling **what** to buy (`p_item|buy`) and **when** to buy (`p_order(h)`) across 5 contiguous windows turned a basket ranker into an actionable B2B sales radar.
   - Recognizing that `esmm_order_gate_head` aggregates exclusively over seen repeat formulations enabled **`forward_order_gate_only()`**, cutting full-base Buy-Now scoring time by **`38×`** end-to-end (`87×` neural pass) with `< 1e-5` mathematical parity (`5.96e-7` measured).
