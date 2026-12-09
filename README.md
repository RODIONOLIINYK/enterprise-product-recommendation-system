# B2B Product Demand & Replenishment Engine

Production-ready **Single-Stage 5-Span ESMM Neural Recommender (`Wave2BE2ERanker`, T2-1)** for B2B lubricant & chemical replenishment forecasting, cross-sell discovery, and all-buyer purchase-intent ranking.

![Wave2BE2ERanker 3D Architecture](docs/architecture_3d.svg)

> **[Open Interactive 3D Architecture Explorer (`docs/architecture_3d.html`)](docs/architecture_3d.html)** · **[Full Technical Architecture Spec (`docs/TECHNICAL_ARCHITECTURE.md`)](docs/TECHNICAL_ARCHITECTURE.md)**

---

## Key Capabilities

- **Full-Pool 5-Horizon Product Ranking (`Live Inference`):** Scores all **`1,231`** active pack-free formulations across **`43,830`** searchable ERP companies (`8,771` active buyers) in **`~15 ms` model / `~48 ms` total on CPU** across 5 disjoint future windows (`1d`, `1–7d`, `8–16d`, `17–30d`, `31–60d`), resolving each top formulation to the customer's exact pack-size SKU.
- **Fast Separated `p_purchase` Order Gate (`Buy Now Radar`):** [`Wave2BE2ERanker.forward_order_gate_only()`](recommender/experiments/v2_full/wave2b_models.py) runs strictly over each buyer's seen formulations (`median K = 4` vs. `1,231` catalogue — `158×` smaller, skipping all unseen cross-sell heads) with **`5.96e-7` bit-exact parity** to the full model:
  - **Active 90d (`2,678` buyers):** `0.64 s` neural gate (`0.24 ms/buyer`), `5.07 s` fresh end-to-end, `1.0 ms` cached.
  - **All ERP Buyers (`8,723` buyers):** `1.46 s` neural gate (`0.17 ms/buyer`), `11.05 s` fresh end-to-end, `2.3 ms` cached.
- **Out-of-Time Train → Val Validation (`Historical Validation`):** Runs the companion **Train-Split T2-1 model** (trained strictly `< 2026-02-01`, zero held-out Test `>= 2026-07-01` access) live over all **`16,623` Validation baskets (`2026-02-02 .. 2026-06-30`)** for both **Basket Ranking Validation** and **`p_purchase` Val-Date Backtesting** against actual orders.
- **Standalone Portable Demo ZIP:** Package both model versions, minimal runtime data, code, and one-click macOS/Linux/Windows start & stop launchers into a single **~405 MB** launchable ZIP.

---

## Verified Out-of-Time Validation Results (Train `< 2026-02-01` → Val `2026-02-02 .. 2026-06-30`)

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

## Quick Start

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
# Single customer live recommendations (1,231 formulations, 5 horizons)
PYTHONPATH=. ./venv/bin/python -m recommender.deployment_training infer \
  --customer-id КЛН-С028044 --top-k 20 --no-lazy-text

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
| [`docs/architecture_3d.html`](docs/architecture_3d.html) / [`docs/architecture_3d.svg`](docs/architecture_3d.svg) | Interactive offline 3D architecture viewer + vector 3D diagram. |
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
