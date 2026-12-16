# B2B product ranking and replenishment

Which products is a buyer likely to reorder, and when will the next order arrive? This PyTorch system ranks product formulations across pack sizes and estimates purchase probability over five forecast windows. It scores repeat purchases and new products separately so that strong reorder performance cannot hide weak discovery.

On **16,623 later validation baskets**, the T2-1 model reached **82.09% Recall@10** and **0.6561 NDCG@10** at the formulation level. The next-day order model reached **0.8803 ROC-AUC** across 24,878 returning-buyer days, including days without orders. These are offline results from the chronological split.

[Model implementation](recommender/experiments/v2_full/wave2b_models.py) · [Technical design](docs/TECHNICAL_ARCHITECTURE.md) · [Experiment history](docs/PROJECT_EVOLUTION.md) · [CI runs](https://github.com/RODIONOLIINYK/enterprise-product-recommendation-system/actions/workflows/synthetic.yml)

## Run the public tests

[![Synthetic tests and lint](https://github.com/RODIONOLIINYK/enterprise-product-recommendation-system/actions/workflows/synthetic.yml/badge.svg)](https://github.com/RODIONOLIINYK/enterprise-product-recommendation-system/actions/workflows/synthetic.yml)

The synthetic suite exercises the pipeline without private transactions, trained weights or embedding downloads. From the repository root with Python 3.12 on Linux, follow the [CI environment](.github/workflows/synthetic.yml).

```bash
python3.12 -m venv venv
./venv/bin/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
./venv/bin/python -m pip install -r requirements-dev.txt
PYTHONPATH=. ./venv/bin/pytest tests/ --synthetic-only -q
```

For a quick code review, start with [chronological splits](tests/test_split.py) and [deployment checks](tests/test_deployment_training.py). Reproducing the reported metrics requires private data and checkpoints. The full-data refit serves live requests and is separate from the model used for validation.

![Model architecture from buyer history to product ranking and purchase probability](docs/architecture_3d.svg)

Download the [interactive architecture diagram](docs/architecture_3d.html) and open the HTML file locally.

## Key Capabilities

- **Full-Pool 5-Horizon Product Ranking (`Live Inference`):** Scores all **`1,231`** active pack-free formulations across **`43,830`** searchable ERP companies (`8,771` active buyers) in **`~15 ms` model / `~48 ms` total on CPU** across 5 forecast windows (`1d`, `1–7d`, `8–16d`, `17–30d`, `31–60d`), resolving each top formulation to the customer's exact pack-size SKU.
- **Fast Separated `p_purchase` Order Gate (`Buy Now Radar`):** [`Wave2BE2ERanker.forward_order_gate_only()`](recommender/experiments/v2_full/wave2b_models.py) uses only previously purchased formulations (median 4 of 1,231) and skips cross-sell scoring. The maximum absolute logit difference from full scoring was **`5.96e-7`**.
  - **Active 90d (`2,678` buyers):** `0.64 s` neural gate (`0.24 ms/buyer`), `5.07 s` fresh end-to-end, `1.0 ms` cached.
  - **All ERP Buyers (`8,723` buyers):** `1.46 s` neural gate (`0.17 ms/buyer`), `11.05 s` fresh end-to-end, `2.3 ms` cached.
- **Out-of-Time Train → Val Validation (`Historical Validation`):** Runs the companion **Train-Split T2-1 model** (trained strictly `< 2026-02-01`, zero held-out Test `>= 2026-07-01` access) live over all **`16,623` Validation baskets (`2026-02-02 .. 2026-06-30`)** for both **Basket Ranking Validation** and **`p_purchase` Val-Date Backtesting** against actual orders.
- **Standalone Portable Demo ZIP:** Package both model versions, minimal runtime data, code, and one-click macOS/Linux/Windows start & stop launchers into a single **~405 MB** launchable ZIP.

---

## Out-of-time validation (Train `< 2026-02-01` → Val `2026-02-02 .. 2026-06-30`)

| Benchmark | Metric | T2-1 5-Span ESMM (`best_ndcg.pt`, Ep 4) |
| :--- | :--- | ---: |
| **Positive Baskets (`16,623` Val Baskets)** | Base-Name Recall@10 | **`82.09%`** |
| **Positive Baskets (`16,623` Val Baskets)** | Base-Name NDCG@10 | **`0.65614`** |
| **Cross-Sell (`4,496` New-to-Customer Targets)** | Blended New@10 / Pure Unseen@10 | **`1,168`** / **`2,153 (47.9%)`** |
| **Returning Calendar (`24,878` Buyer-Days, `1.24%` rate)** | Order Gate `p_purchase` ROC-AUC (1d) | **`0.8803`** |
| **Returning Calendar Calibration** | OOF Platt ECE-15 / Brier Score | **`0.0007`** / **`0.0111`** |
| **Future Horizons (`1–7d` .. `31–60d`)** | Window Recall@10 / Any-Buy ROC-AUC | **`78.5% – 80.3%`** / **`0.863 – 0.875`** |
| **Model Footprint** | Total / Per-Request Parameters | **`1,399,353`** / **`1,157,241`** |

---

## Experiment history

The [experiment log](docs/PROJECT_EVOLUTION.md) tracks changes to the data, prediction target and model. Compare scores only within the same evaluation protocol. Phase 7 reports a separate held-out result for trained pairs. Phase 9 measures serving speed and numerical agreement.

| Stage | Milestone | Recall@10 or latency | NDCG@10 or logit difference | Finding |
| :--- | :--- | :---: | :---: | :--- |
| **Phase 1** | Popularity Baseline (strict temporal split) | `17.88%` | `0.0925` | Zero-leakage benchmark floor |
| **Phase 2** | First Two-Tower (`BAAI/bge-m3` + History Transformer) | `47.60%` | `0.3007` | **`+29.72 pp`** Recall@10 |
| **Phase 3–4** | `UPS-CANR` Cross-Attn + Rolling Pool + Bilinear Stats Attn | `76.15%` | `0.5924` | **`+28.55 pp`** Recall@10, `11.25%` New@10 |
| **Phase 5** | Rolling Causality (`< t`) + 100-Slates | `77.10%` | `0.6022` | Beat CatBoost (`75.82%`) by **`+1.28 pp`** & **`+53`** new hits |
| **Phase 6** | Canonical `base_name` Unification + Full-Pool Stage 5 | `80.89%` | `0.6346` | **`400×`** speedup (`1,845 ms → 4.6 ms`), `21.62%` New@10 |
| **Phase 7** | 3-Year `v2_full` Single-Stage E2E (`Wave2BE2ERanker`) | `82.26%` | `0.65476` | Beat `v2_full` CatBoost (`81.61%`), **`52.27%`** Pure Unseen@10, **`83.03%`** held-out Recall@10 on trained pairs |
| **Phase 8** | **T2-1 5-Span ESMM + v5 Log-Normal + All-Muon** | `82.09%` | **`0.65614`** | **Order Gate AUC `0.8803`**, **OOF ECE `0.0007`**, 4 future horizons `78.5%–80.3%` |
| **Phase 9** | **100%-Data Colab L4 Refit + Separated Buy-Now Gate + Demo ZIP** | `~15 ms` live | `5.96e-7` max difference | **`0.24 ms/buyer`** Buy-Now (`87×` neural / `38×` E2E speedup), **`12.4×`** Top-20 Val-date lift |

---

## Technology Stack

- **Modeling & Optimization:** `PyTorch` (`BF16 AMP`, SDPA/einsum), custom **`All-Muon + AdamW`** optimizer (`>90%` params orthogonalized via Newton-Schulz), `Wave2BE2ERanker` (`1.40M` params).
- **Training & Compute:** **Google Colab (NVIDIA L4 24GB GPU)** with pinned GPU-resident ring buffer (`42.8 min` full 100%-data refit); Apple Silicon `MPS` / deterministic `CPU` serving.
- **Embeddings & Data Pipeline:** **`BAAI/bge-m3`** (`1024D` multilingual text), **Python 3.11+**, **Pandas**, **PyArrow / Parquet**, **NumPy**, **SciPy** (v5 EWMA Fenton-Wilkinson Log-Normal renewal + OOF Platt calibration).
- **Serving, UI & QA:** Python `ThreadingHTTPServer` REST API, Zero-CDN interactive **HTML5 Canvas 3D + SVG** docs, **SHA-256** sealed release manifests, [synthetic pytest suite](.github/workflows/synthetic.yml), `Ruff`, AST-traced standalone demo ZIP packager.

---

## Running with private artifacts

The dashboard and inference commands below assume a prepared release bundle. Training also requires the original data. For a public checkout, use the synthetic tests above.

### 1. Environment Setup
```bash
python3 -m venv venv
./venv/bin/python -m pip install -r requirements-dev.txt
```

### 2. Launch the Live 3-Tab Dashboard (Production + Validation)
```bash
PYTHONPATH=. ./venv/bin/python -m recommender.deployment_training serve \
  --host 127.0.0.1 --port 8780 --device cpu --no-lazy-text --allow-web-shutdown
```
Open **http://127.0.0.1:8780/** — includes **Live Inference**, **Buy Now Radar (All Users)**, **Historical Validation (Train → Val Split)**, live Production checkpoint switching (`NDCG` / `DISCOVERY` / `CALIBRATED`), and an in-browser **Shut Down Server** button.

### 3. CLI Inference & All-Buyers Scan
```bash
# Set CUSTOMER_ID to a buyer in your local data before running this command.
# Single customer live recommendations (1,231 formulations, 5 horizons)
PYTHONPATH=. ./venv/bin/python -m recommender.deployment_training infer \
  --customer-id "$CUSTOMER_ID" --top-k 20 --no-lazy-text

# Fast separated p_purchase scan across active 90d buyers
PYTHONPATH=. ./venv/bin/python -m recommender.deployment_training buy-now \
  --active-days 90 --sort-by 1d --limit 25 --no-lazy-text

# Verify sealed release bundle SHA-256 checksums & smoke parity
PYTHONPATH=. ./venv/bin/python -m recommender.deployment_training verify \
  --bundle-dir release/v2_full_202612
```

### 4. Build & Run the Standalone Launchable ZIP Demo
```bash
# Build dist/b2b_recommender_standalone_demo.zip (~405 MB, both model versions + launchers)
PYTHONPATH=. ./venv/bin/python -m recommender.deployment_training package-demo
```
After unzipping `b2b_recommender_standalone_demo.zip` on any macOS, Linux, or Windows machine (Python 3.10+):
- **macOS Finder:** double-click `start_demo.command` to launch (auto-installs `.venv` on first run and opens the browser) and `stop_demo.command` (or click **Shut Down Server** in the browser) to stop cleanly.
- **macOS / Linux Terminal:** `./start_demo.sh` and `./stop_demo.sh`.
- **Windows:** double-click `start_demo.bat` and `stop_demo.bat`.

### 5. Full-Data Production Retraining (Colab GPU / Local)
Use [`notebooks/colab_v2_full_deployment_training.ipynb`](notebooks/colab_v2_full_deployment_training.ipynb) or run directly:
```bash
PYTHONPATH=. ./venv/bin/python -m recommender.deployment_training run \
  --allow-full-data-deployment \
  --release-id v2_full_YYYYMM \
  --device cuda --amp --activate
```

---

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| [`docs/TECHNICAL_ARCHITECTURE.md`](docs/TECHNICAL_ARCHITECTURE.md) | Complete technical spec: feature schemas, v5 Log-Normal replenishment equations, `Wave2BE2ERanker` param breakdown, ESMM factorization, training & serving API. |
| [`docs/PROJECT_EVOLUTION.md`](docs/PROJECT_EVOLUTION.md) | Complete Phase 0 → Phase 9 engineering evolution, verified benchmark progression, turning points, and technology stack rationale. |
| [`docs/architecture_3d.html`](docs/architecture_3d.html) / [`docs/architecture_3d.svg`](docs/architecture_3d.svg) | Interactive offline 3D architecture viewer + 5-stage 3D vector diagram with embedded tech stack badges. |
| [`recommender/deployment_training/`](recommender/deployment_training/) | Production 100%-data preparation, training, immutable SHA-256 release bundling, `DeploymentLiveInferenceEngine`, HTTP server, CLI, and standalone ZIP packager. |
| [`recommender/experiments/v2_full/`](recommender/experiments/v2_full/) | Core T2-1 5-Span ESMM architecture (`wave2b_models.py`, `span_replenishment.py`, `replenishment_timing.py`, `extra_features.py`, `multi_horizon.py`, `muon.py`, `demo_engine.py`, `run_v2_full_neg_dates.py`). |
| [`recommender/experiments/roadmap_v2/`](recommender/experiments/roadmap_v2/) | Base-name feature engine (`native_base_name.py`), commercial & parsed-spec features, dated baskets, and the unified web dashboard (`demo_dashboard.py`). |
| [`recommender/`](recommender/) | Core ERP ingestion, scope filtering, company/catalogue loaders, sequence builders, rolling pool, and BGE-M3 text caching. |
| [`experiments/v2_full/`](experiments/v2_full/) | Canonical `v2_full_reference.json` and sealed validation result summaries. |
| [`notebooks/`](notebooks/) | Colab GPU training notebooks (`colab_v2_full_deployment_training.ipynb`, `colab_v2_full_negative_dates.ipynb`). |
| [`configs/product_scope.toml`](configs/product_scope.toml) | Sellable merchandise and paid-sale scope definitions. |
| [`tests/`](tests/) | Synthetic & unit test suite (including `--synthetic-only` CI suite). |

---

## Testing & Verification

```bash
# Fast CI synthetic suite (zero private data or checkpoints required)
PYTHONPATH=. ./venv/bin/pytest tests/ --synthetic-only -q

# Production deployment, live inference, separated p_purchase parity & shutdown tests
PYTHONPATH=. ./venv/bin/pytest tests/test_deployment_training.py -v

# Static undefined-symbol check (CI gate)
./venv/bin/python -m ruff check recommender tests experiments tools --select F821,F822,F823
```
