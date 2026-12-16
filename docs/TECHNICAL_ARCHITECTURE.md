# Technical Architecture — B2B Product Demand & Replenishment Engine (`Wave2BE2ERanker` T2-1 5-Span ESMM)

![Wave2BE2ERanker 3D Architecture](architecture_3d.svg)

> **Interactive 3D Explorer:** Open [`docs/architecture_3d.html`](architecture_3d.html) in any browser (100% offline, zero CDN dependencies) to orbit the 3D architecture 360°, switch between **Full E2E Inference (1,231 formulations)**, **Separated Buy-Now Gate (`K≈4` Seen)**, and **Offline ProductTower Cache**, and click any module to inspect exact tensor shapes, equations, parameter counts, and technology stack tags.
>
> **Project History & Achieved Gains:** See [`docs/PROJECT_EVOLUTION.md`](PROJECT_EVOLUTION.md) for the complete Phase 0 → Phase 9 progression (`17.88% → 82.26%` Recall@10, `0.0925 → 0.65614` NDCG@10, `0.8803` Order Gate AUC, `0.0007` ECE, `0.24 ms/buyer` Buy-Now Radar).

---

## 1. System Overview & Temporal Governance

The final system is a **single-stage End-to-End 5-Span ESMM neural recommender (`Wave2BE2ERanker`)** that jointly answers two B2B commercial questions across five forecast windows (`1d`, `1–7d`, `8–16d`, `17–30d`, `31–60d`):

1. **Order Probability (`p_purchase`):** Will customer $c$ place *any* order in span $s$?
2. **Product & Cross-Sell Ranking (`1,231` formulations → pack SKUs):** Which repeat formulations are due for replenishment, and which unseen formulations are strongest cross-sell candidates?

### Two Sealed Model Roles
| Role | Training Window | Evaluation / Serving Scope | Formulations | Artifact Location |
| :--- | :--- | :--- | ---: | :--- |
| **Train-Split Validation Model** | `< 2026-02-01` (`137,765` pos + `137,765` neg) | Strictly out-of-time **Val Split** (`2026-02-02 .. 2026-06-30`, `16,623` baskets + `24,878` calendar buyer-days). Held-out Test (`>= 2026-07-01`) strictly untouched. | `1,141` | `checkpoints/v2_full/neg_dates_w2_2mem_neg50_mh_rcr_muon_ep7_all_muon_span_esmm-seed42/` |
| **Production 100%-Data Release** | `< 2026-11-21` (100% paid sales `2023-01-03 .. 2026-11-20`) | Live serving over all `43,830` ERP companies (`8,771` active buyers), `1,781` SKUs. Sealed SHA-256 immutable bundle with 3 checkpoints (`ndcg` ep 4, `discovery` ep 2, `calibrated` ep 1). | `1,231` | `release/ACTIVE_RELEASE.json` → `release/v2_full_202612/` |

All features, sequences, replenishment statistics, and catalogue eligibility masks are computed **strictly causally (`< as_of_date`)** with zero future leakage.

### Technology Stack Summary
| Layer | Stack | Purpose |
| :--- | :--- | :--- |
| **Deep Learning** | `PyTorch` (`torch.nn`, `BF16 AMP`), **`All-Muon + AdamW`** | Single-stage `Wave2BE2ERanker` (`1.40M` params); Newton-Schulz orthogonalization on `>90%` of matrix weights. |
| **Compute** | **Google Colab (NVIDIA L4 24GB GPU)**, `MPS` / `CPU` | `42.8 min` 100%-data training via pinned GPU-resident ring buffer; deterministic commodity CPU live serving (`~15 ms` full slate, `0.24 ms/buyer` Buy-Now). |
| **NLP & Data** | **`BAAI/bge-m3`** (`1024D`), `Pandas`, `PyArrow / Parquet`, `NumPy`, `SciPy` | Multilingual formulation/company embeddings, causal `< t` feature engines, v5 EWMA Fenton-Wilkinson Log-Normal renewal, OOF Platt calibration. |
| **Serving & QA** | Python `ThreadingHTTPServer`, Zero-CDN HTML5 Canvas/SVG, `SHA-256`, `pytest`, `Ruff` | Offline standalone demo bundle, live REST API + 3-tab dashboard, cryptographic release verification. |

---

## 2. Entity & Catalogue Representation

- **Pack-Free Base Formulation (`base_name`):** Pack variants (e.g., `1L`, `4L`, `20L`, `209L`) of the same chemical formulation are grouped into a single `base_name` entity (`1,231` active formulations in production). After full-pool formulation ranking, each top recommendation is deterministically resolved to the customer's preferred pack-size SKU (`customer historical frequency → dominant container type → global rolling market popularity`, strictly `< as_of_date`).
- **Canonical Volume Normalization (`canonical_liters_kg_v2`):** Quantities are converted to canonical liters/kg using parsed pack volumes and scaled via $\min(1, \log(1 + q) / \log(1 + 2000))$, preventing 209L drum vs. 1L bottle distortion.
- **Rolling Causal Pool (`RollingCandidatePool`):** On any `as_of_date`, a formulation is eligible iff at least one member SKU is sellable merchandise (`ТОВАР`), has `>= 1` genuine paid sale (`ПРОДАЖА`) strictly prior to `as_of_date`, and is not blocked before `as_of_date`.

---

## 3. Causal Feature Architecture

### 3.1 Product Inputs (Offline Cached Once per Release)
- **`1024D` `BAAI/bge-m3`** dense text embedding over pack-free formulation name, brand, category, and line.
- **`65D` structured multi-hot specifications:** `12D` `container_type` + `8D` `volume` tiers + `11D` `application_domain` + `34D` multi-value `viscosity_grade`.
- **`6` categorical attribute embeddings (`16D` each):** `category`, `subcategory`, `business_line`, `tier`, `unit`, `country_of_origin`.

### 3.2 Candidate Features (`cand_43`, per formulation $i$)
Assembled via `NativeBaseNameFeatureEngine` (`38D`) + `_LiveExtraCand5Engine` (`5D`) + live replenishment timing (`2D` replacing raw urgency + adding lapse):
- **Repeat & Timing (`6D`):** `has_bought_base_sku` (col `0`), `user_base_sku_order_count_norm`, `user_base_sku_qty_share`, `days_since_last_base_sku_buy_norm`, `item_due_z_1d` (col `4`), `item_lapse_prob_1d` (col `42`).
- **Customer-Attribute Affinities & Recency Lift (`15D`):** category/subcategory/brand/line/viscosity order shares, repeat flags, recent-3-order sequential lift, equipment-domain match.
- **Commercial, Manager & Collaborative Filtering (`22D`):** rolling global popularity, industry affinity, manager 30d/90d shares, manager×industry share, region 90d share, cosine CF (`full_cf_cosine`), and recency-weighted CF (`full_cf_recency_weighted`).

### 3.3 Customer Profile (`cust_11`) & Sequence (`SEQ_10`)
- **`cust_11` (`CUST_7` + `cust_timing_4`):** customer recency, 30d/90d order frequency, prepaid/cash ratio, average deferral days, overdue unpaid ratio, distinct formulation count, plus 4 Log-Normal customer cadence/due features.
- **`SEQ_10` (`32` most recent strictly-prior events):** each token embeds `v_bn[bn_id] + pos_emb + type_emb[1]` and carries `5` historical event stats (`canonical_qty`, `rel_age`, `inter_order_gap`, `prior_bn_count`, `cum_vol_share`) + `5` live 5-span status indicators (`hist_curr_5`: `exp_0_60d`, `lapse_now`, `due_z_1d`, `due_z_7d`, `due_z_30d`) gathered from the active item replenishment tensor.

---

## 4. v5 EWMA Fenton-Wilkinson Log-Normal 5-Span Replenishment Physics

Implemented in [`recommender/experiments/v2_full/span_replenishment.py`](../recommender/experiments/v2_full/span_replenishment.py):

- **Time- & Cadence-Invariant Renewal Shape:** Empirical same-pair analysis across `6,029` exact `(customer, item)` pairs confirmed that normalized log inter-purchase gaps maintain $\text{std}(\log(\text{gap} / \mu)) \approx 1.00$ across `7d–60d` cadence bands.
- **EWMA Log-Mean & Empirical-Bayes Dispersion (`γ = 0.92`):** For any sequence of prior inter-order gaps $\{g_1, \dots, g_m\}$, recent pace is tracked via exponentially weighted log-mean $\hat{\mu}_{\log}$ and shrunk toward train-only EB priors (`cust_log_std_prior`, `item_log_std_prior`) sealed in `gap_priors.pt`. For items with `>= 2` orders, the expected cycle scales smoothly by last-order canonical volume ratio $\text{clip}(v_{\text{last}} / \bar{v}_{\text{prior}}, 0.25, 4.0)$.
- **Closed-Form 5-Span Integrals:** Over the five disjoint windows $[0,1], [1,7], [7,16], [16,30], [30,60]$ days from current age $a$, the model computes smooth expected renewal counts, due $z$-scores, and lapse probabilities with **zero weekday or month-boundary cliffs**:
  - `cust_span_feats`: `(B, 5, 4)` (`cust_exp_norm`, `cust_due_z`, `sum_item_raw_norm`, `cust_lapse`)
  - `item_span_feats`: `(B, C, 5, 3)` (`item_exp_norm`, `item_due_z`, `item_lapse`)

---

## 5. `Wave2BE2ERanker` Neural Architecture & Exact Parameter Budget

Audited directly from `release/v2_full_202612/best_ndcg.pt`:

| Module | Class / Component | Output Shape | Trainable Params | Share | Runtime Active? |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **ProductTower** | `E2EProductTower` (`1024D + 65D + 6×16D`) | `(1231, 128)` | `242,112` | `17.30%` | Offline cached (`0 ms`) |
| **Customer Token 0** | `cust_text_proj`, `cust_tab_proj`, `token0_fusion`, `city/reg/ind` emb | `(B, 1, 128)` | `210,784` | `15.06%` | Full + Buy-Now |
| **Sequence Embeddings** | `pos_embedding (32×128)` + `type_embedding (2×128)` | `(B, 32, 128)` | `4,352` | `0.31%` | Full + Buy-Now |
| **Memory Transformer** | 2-layer TransformerEncoder (`d=128`, `8` heads, `FFN=384`) | `(B, 33, 128)` | `330,752` | `23.64%` | Full + Buy-Now |
| **Main Cross-Attention** | 8-head Pure-Q (`Q=v_bn`) + Full-43 bilinear stats bias | `(B, C, 128)` | `72,384` | `5.17%` | Full (`C=1231`) / Buy-Now (`K≈4`) |
| **Main 5-Span FiLM MLP** | Trunk `[384, 192, 96]` + `main_span_films` + `main_span_out` | `(B, C, 5)` | `268,037` | `19.15%` | Full (`C=1231`) / Buy-Now (`K≈4`) |
| **Option A Unseen Head** | `OptionAUnseenHead` (shared attention context + 5-span FiLM MLP) | `(B, 1231, 5)` | `266,501` | `19.04%` | **Full only** (skipped in Buy-Now) |
| **ESMM Order Gate** | `esmm_order_gate_head` (`18D → 64D` + 5-span FiLM → `5`) | `(B, 5)` | `2,309` | `0.17%` | Full + Buy-Now |
| **ESMM Unseen Gate** | `esmm_unseen_gate_head` (`15D → 64D` + 5-span FiLM → `5`) | `(B, 5)` | `2,117` | `0.15%` | **Full only** (skipped in Buy-Now) |
| **Listed module subtotal** | **`Wave2BE2ERanker` (`T2-1`)** | `(B, 1231, 5)` | **`1,399,348`** | `100.0%` | **`1,157,236` excluding the cached tower** |

The nine module counts sum to five fewer parameters than the previous total of 1,399,353. The [implementation](../recommender/experiments/v2_full/wave2b_models.py) registers a five-element Boolean buffer, `_span_one_hot_5d`. Whether the original count included this buffer is unverified.

### Key Architectural Mechanisms

The profile MLPs produce the first token. Up to 32 product embeddings with position and type information follow it. Each of two Transformer encoder layers applies eight-head self-attention, a residual connection and LayerNorm, then a feed-forward MLP (`128 → 384 → 128`, GELU) with another residual connection and LayerNorm. Only then do the candidate products query the encoded sequence via cross-attention.

1. **Pure-Q Candidate Queries (`Q = v_bn`):** Eliminates redundant candidate projection MLPs; candidates attend directly in the shared `128D` formulation manifold.
2. **Full-43 Bilinear Statistics Attention Bias:** Each of the 8 cross-attention heads adds $[1, \mathbf{s}_c]^\top W_h [1, \mathbf{s}_m]$ linking all 43 candidate features to the 10 sequence / customer statistics.
3. **`O(C)` Seen-Only Repeat Competition Context (RCR):** Aggregates due pressure and max/mean repeat scores strictly across the customer's seen items so competing pack/formulation substitutes calibrate against each other without quadratic $O(C^2)$ cost.
4. **Discovery head (`OptionAUnseenHead`).** At inference, the discovery MLP reuses the shared cross-attention output and scores new-to-buyer formulations. T2-1 reached a discovery-only Recall@10 of **`47.9%`** (`2,153 / 4,496`).

---

## 6. 5-Span ESMM Factorization & Separated Buy-Now Gate (`forward_order_gate_only`)

For each span $s \in \{1\text{d}, 1\text{–}7\text{d}, 8\text{–}16\text{d}, 17\text{–}30\text{d}, 31\text{–}60\text{d}\}$, joint probabilities factorize in numerically stable log-probability space with stop-gradient isolation on the conditional heads:

$$P(\text{buy seen } i, s) = \sigma(z_{\text{order}, s}) \cdot \sigma(z_{\text{cond\_main}, i, s})$$

$$P(\text{buy unseen } i, s) = \sigma(z_{\text{order}, s}) \cdot \sigma(z_{\text{unseen\_gate}, s}) \cdot \sigma(z_{\text{cond\_unseen}, i, s})$$

### Order-only inference and numerical agreement
`esmm_order_gate_head` takes an `18D` per-span vector consisting of `14D` customer/replenishment features plus `4D` seen-item summaries (`weighted_due_count`, `weighted_qty_due`, $\sum_{i \in \text{seen}} p_{m,i}$, $\max_{i \in \text{seen}} p_{m,i}$). It has **zero dependence** on unseen formulations, `OptionAUnseenHead`, or `esmm_unseen_gate_head`.

[`Wave2BE2ERanker.forward_order_gate_only()`](../recommender/experiments/v2_full/wave2b_models.py) executes Customer Token 0 → Memory Transformer → Main Cross-Attn → Main 5-Span MLP → `esmm_order_gate_head` **strictly over each buyer's $K$ seen formulations** (median $K=4$, mean $7.78$, vs. $C=1,231$ — a **158× candidate reduction**):
- **Max abs logit diff vs. full 1,231-item model:** **`5.96e-7`** (verified `< 1e-5` in unit tests including blocked historical SKUs).
- **CPU Throughput (`release/v2_full_202612/`):**
  - Active 90d (`2,678` buyers): **`0.64 s`** neural pass (`0.24 ms/buyer`), **`5.07 s`** fresh end-to-end, **`1.0 ms`** cached.
  - All ERP Buyers (`8,723` buyers): **`1.46 s`** neural pass (`0.17 ms/buyer`), **`11.05 s`** fresh end-to-end, **`2.3 ms`** cached.

---

## 7. Training Recipe & Calibration

- **Uniform-Calendar Negative Dates (`neg50`):** Every positive order date is paired 1:1 with a causally sampled non-order date (`137,765` pos + `137,765` neg in Train-Split; full-data refit uses all paid dates `< 2026-11-21`).
- **Analytic Bayes Shift & OOF Platt Calibration:** Because training samples positives/negatives at 50/50 while real returning-calendar buy-day base rate is `1.24%`, the 1d order gate applies the analytic prior-odds shift $\log(q_-)$ (`-3.4515`) plus optional customer-grouped OOF Platt calibration (`a_order=1.0466, b_order=-4.1678`, achieving **OOF ECE-15 `0.0007`** and **Brier `0.0111`** on `24,878` returning-calendar buyer-days).
- **All-Muon Optimizer & 7-Epoch Cosine Schedule:** All 2D/3D hidden weight matrices (`>90%` of parameters) train with **Muon** (Newton-Schulz orthogonalized momentum), while 1D parameters, LayerNorms, and embedding tables use **AdamW**. Training runs on the exact validated 7-epoch cosine trajectory and seals **Ep 1 (`calibrated`)**, **Ep 2 (`discovery`)**, and **Ep 4 (`ndcg`)** checkpoints (stopping early after Ep 4 on full-data refits without distorting the cosine LR curve).

---

## 8. Verified Out-of-Time Validation Benchmarks

Strictly out-of-time evaluation of the **Train-Split model (`< 2026-02-01`, Ep 4 `best_ndcg.pt`)** on **Val Split (`2026-02-02 .. 2026-06-30`)** with zero held-out Test (`>= 2026-07-01`) access:

| Evaluation Suite | Metric | Score |
| :--- | :--- | ---: |
| **Positive Baskets (`16,623` Val Baskets)** | Base-Name Recall@10 | **`82.09%`** |
| **Positive Baskets (`16,623` Val Baskets)** | Base-Name NDCG@10 | **`0.65614`** |
| **Cross-Sell Discovery (`4,496` New Targets)** | Blended New@10 Hits | **`1,168 / 4,496`** (`26.0%`) |
| **Cross-Sell Discovery (`4,496` New Targets)** | Pure Unseen Recall@10 (`OptionAUnseenHead`) | **`2,153 / 4,496`** (**`47.9%`**) |
| **Returning Calendar (`24,878` Buyer-Days, `1.24%` base)** | `esmm_order_gate` ROC-AUC (1d) | **`0.8803`** |
| **Returning Calendar (`24,878` Buyer-Days)** | OOF Platt ECE-15 / Brier Score | **`0.0007`** / **`0.0111`** |
| **Multi-Horizon `1–7d` (`31,714` dates)** | Window Recall@10 / Any-Buy ROC-AUC | **`78.5%`** / **`0.8625`** |
| **Multi-Horizon `8–16d` (`29,747` dates)** | Window Recall@10 / Any-Buy ROC-AUC | **`79.4%`** / **`0.8740`** |
| **Multi-Horizon `17–30d` (`26,810` dates)** | Window Recall@10 / Any-Buy ROC-AUC | **`80.1%`** / **`0.8686`** |
| **Multi-Horizon `31–60d` (`20,689` dates)** | Window Recall@10 / Any-Buy ROC-AUC | **`80.3%`** / **`0.8746`** |

---

## 9. Production Release Bundle & Serving API

### Sealed Release Layout (`release/v2_full_YYYYMM/`)
- `manifest.json` — SHA-256 digests of all weights, precomputed `v_bn`, `gap_priors.pt`, `calibrators.json`, `universe_and_vocabs.pt`, and smoke-test attestation (`v_bn_max_abs_diff <= 3.4e-7`).
- `release/ACTIVE_RELEASE.json` — atomic pointer enabling zero-downtime hot-reload via `POST /api/reload`.

### HTTP REST API (`create_deployment_server`)
| Method & Path | Description |
| :--- | :--- |
| `GET /` | Interactive 3-tab web dashboard (**Live Inference**, **Buy Now Radar**, **Historical Validation**). |
| `GET /health` | Release ID, active selection/epoch, catalogue size, validation engine status. |
| `GET /api/meta` | Full model metadata, available selections, validation summary metrics, shutdown capability. |
| `GET /api/companies?q=...&limit=100` | Instant search across all `43,830` ERP companies (`8,771` active buyers). |
| `GET / POST /api/live_infer` | Single-customer or batch 5-horizon scoring over all `1,231` formulations (`~48 ms` total / `15 ms` model on CPU). |
| `GET /api/buy_now` | Separated `p_purchase` Buy-Now Radar across all active/ERP buyers (`forward_order_gate_only`, LRU cached). |
| `GET /api/case` | Train-Split model live inference on any of the `16,623` Val split baskets with actual ground-truth basket. |
| `GET /api/val_buy_now` | Train-Split `p_purchase` backtest on any Val date (`2026-02-02 .. 2026-06-30`) with actual `1d` / `1–7d` ground truth & live ROC-AUC. |
| `POST /api/selection` | Instant in-memory switch between `ndcg` (ep 4), `discovery` (ep 2), and `calibrated` (ep 1). |
| `POST /api/reload` | Hot-reload if `release/ACTIVE_RELEASE.json` changed on disk. |
| `POST /api/shutdown` | Clean server shutdown (strictly gated behind `--allow-web-shutdown` for local standalone demos). |
| `GET /docs/*` | Serves local offline documentation (`architecture_3d.html`, `architecture_3d.svg`, `TECHNICAL_ARCHITECTURE.md`, `PROJECT_EVOLUTION.md`). |
