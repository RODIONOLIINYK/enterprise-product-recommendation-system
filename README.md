<div align="center">

# B2B Product Recommender

I trained a **PyTorch Transformer** that beat CatBoost on product ranking and extended it to forecast reorders.

[![Transformer · Cross-attention](https://img.shields.io/badge/Transformer-Cross--attention-345BB5)](#architecture) [![MLP · FiLM](https://img.shields.io/badge/MLP-FiLM-99521F)](recommender/experiments/v2_full/wave2b_models.py#L1451-L1472) [![ESMM · 5 windows](https://img.shields.io/badge/ESMM-5%20windows-7547AD)](docs/TECHNICAL_ARCHITECTURE.md) [![Optimizer · Muon + AdamW](https://img.shields.io/badge/Optimizer-Muon%20%2B%20AdamW-087A72)](recommender/experiments/v2_full/muon.py)

[![Synthetic tests and lint](https://github.com/RODIONOLIINYK/enterprise-product-recommendation-system/actions/workflows/synthetic.yml/badge.svg)](https://github.com/RODIONOLIINYK/enterprise-product-recommendation-system/actions/workflows/synthetic.yml) ![PyTorch](https://img.shields.io/badge/PyTorch-D84427?logo=pytorch&logoColor=white) ![Python 3.12](https://img.shields.io/badge/Python%203.12-3776AB?logo=python&logoColor=white)

[Results](#results) · [Run the tests](#quick-start) · [Model](recommender/experiments/v2_full/wave2b_models.py) · [Architecture](docs/TECHNICAL_ARCHITECTURE.md) · [Experiments](docs/PROJECT_EVOLUTION.md)

</div>

---

I built a single-stage ranker that combines purchase history, product embeddings and reorder intervals. On **16,623 later orders**, it reached **82.26% Recall@10** against **81.61% for CatBoost**. I then added a purchase-probability head and evaluated it on days with and without orders.

## Results

I trained on **137,765 orders** before February 2026 and validated on February–June purchases. I grouped pack sizes by formulation, so a customer switching from a 20 L pail to a 200 L drum still counts as a repeat buyer of the same product.

| Model | Recall@10 | NDCG@10 |
|:---|---:|---:|
| CatBoost | 81.61% | 0.64380 |
| Transformer with a discovery head (Phase 7) | **82.26%** | 0.65476 |
| Five-window Transformer (T2-1, Phase 8) | 82.09% | **0.65614** |

The first Transformer gained **0.65 percentage points** of recall over CatBoost. The five-window model traded 0.17 points of recall for a higher NDCG@10. The next-day purchase model reached **0.8803 ROC-AUC** across 24,878 buyer-days, including days without orders.


<details>
<summary><strong>Discovery, calibration and forecast windows</strong></summary>

For the discovery-only evaluation, each buyer’s candidate list excludes prior purchases. The earlier Transformer’s discovery checkpoint recovered 2,350 of 4,496 new targets in the top ten. The T2-1 checkpoint recovered 2,153. The [experiment log](docs/PROJECT_EVOLUTION.md) documents the checkpoints and the separate held-out experiment.

| Benchmark | Metric | T2-1 5-Span ESMM (`best_ndcg.pt`, Ep 4) |
| :--- | :--- | ---: |
| **Positive Baskets (`16,623` Val Baskets)** | Base-Name Recall@10 | **`82.09%`** |
| **Positive Baskets (`16,623` Val Baskets)** | Base-Name NDCG@10 | **`0.65614`** |
| **Cross-Sell (`4,496` New-to-Customer Targets)** | Blended New@10 / Pure Unseen@10 | **`1,168`** / **`2,153 (47.9%)`** |
| **Returning Calendar (`24,878` Buyer-Days, `1.24%` rate)** | Order Gate `p_purchase` ROC-AUC (1d) | **`0.8803`** |
| **Returning Calendar Calibration** | OOF Platt ECE-15 / Brier Score | **`0.0007`** / **`0.0111`** |
| **Future Horizons (`1–7d` .. `31–60d`)** | Window Recall@10 / Any-Buy ROC-AUC | **`78.5% – 80.3%`** / **`0.863 – 0.875`** |
| **Model Footprint** | [Parameters](docs/TECHNICAL_ARCHITECTURE.md) in total / excluding the cached product tower | ≈1.40M / ≈1.16M |

</details>

## Architecture

In **T2-1**, I used an MLP to encode the buyer profile and placed that token before up to 32 purchase events. Two Transformer encoder layers process the sequence. Each applies eight-head self-attention followed by a feed-forward MLP, with a residual connection and layer normalization after each step.

Each product embedding then queries the encoded history through shared cross-attention. Separate heads score repeat purchases and new products. The ESMM gates combine those scores with the probability of an order in each forecast window.

[![T2-1 architecture. A buyer MLP and two Transformer encoder layers feed shared cross-attention with cached product vectors. Repeat and discovery heads feed five-window ESMM gates.](docs/model-overview.svg)](docs/model-overview.svg)

[Detailed architecture (SVG)](docs/architecture_3d.svg) · [Interactive 3D diagram](docs/architecture_3d.html) · [Training code](recommender/experiments/v2_full/) · [Serving code](recommender/deployment_training/)

Download the HTML diagram and open it locally to explore the layers.

### CPU inference

I separated next-day purchase scoring from full catalogue ranking. The [order gate](recommender/experiments/v2_full/wave2b_models.py) processes a median of four previously purchased formulations per buyer instead of all **1,231**. The largest absolute difference from the full model’s order logits was 5.96 × 10⁻⁷.

| CPU workload | Neural inference | End to end, uncached |
|:---|---:|---:|
| Rank the catalogue for one buyer | ~15 ms | ~48 ms |
| Score purchase intent for 2,678 active buyers | 0.64 s | 5.07 s |
| Score purchase intent for 8,723 buyers | 1.46 s | 11.05 s |

## Quick start

Run the same synthetic checks as [GitHub Actions](.github/workflows/synthetic.yml) on Linux with Python 3.12. They require no ERP records, model checkpoints or embedding downloads.

```bash
git clone https://github.com/RODIONOLIINYK/enterprise-product-recommendation-system.git
cd enterprise-product-recommendation-system
python3.12 -m venv venv
./venv/bin/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
./venv/bin/python -m pip install -r requirements-dev.txt
PYTHONPATH=. ./venv/bin/pytest tests/ --synthetic-only -q
```

Start with the [time split tests](tests/test_split.py) and [inference checks](tests/test_deployment_training.py). The public tests check implementation behavior. Reproducing the offline scores requires private transactions and checkpoints.

## Training and deployment

The validation checkpoint uses only the training period. The serving checkpoint was refit on all available data and is kept separate from the benchmark.


<details>
<summary><strong>Dashboard, inference, demo packaging and GPU retraining</strong></summary>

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

</details>


<details>
<summary><strong>Implementation guide and development commands</strong></summary>

### Technology stack

- **Modeling & Optimization:** `PyTorch` (`BF16 AMP`, SDPA/einsum), custom **`All-Muon + AdamW`** optimizer (`>90%` params orthogonalized via Newton-Schulz), `Wave2BE2ERanker` (`1.40M` params).
- **Training & Compute:** **Google Colab (NVIDIA L4 24GB GPU)** with pinned GPU-resident ring buffer (`42.8 min` full 100%-data refit); Apple Silicon `MPS` / deterministic `CPU` serving.
- **Embeddings & Data Pipeline:** **`BAAI/bge-m3`** (`1024D` multilingual text), **Python 3.11+**, **Pandas**, **PyArrow / Parquet**, **NumPy**, **SciPy** (v5 EWMA Fenton-Wilkinson Log-Normal renewal + OOF Platt calibration).
- **Serving, UI & QA:** Python `ThreadingHTTPServer` REST API, Zero-CDN interactive **HTML5 Canvas 3D + SVG** docs, **SHA-256** sealed release manifests, [synthetic pytest suite](.github/workflows/synthetic.yml), `Ruff`, AST-traced standalone demo ZIP packager.

---

### Repository structure

| Path | Purpose |
| :--- | :--- |
| [`docs/TECHNICAL_ARCHITECTURE.md`](docs/TECHNICAL_ARCHITECTURE.md) | Complete technical spec: feature schemas, v5 Log-Normal replenishment equations, `Wave2BE2ERanker` param breakdown, ESMM factorization, training & serving API. |
| [`docs/PROJECT_EVOLUTION.md`](docs/PROJECT_EVOLUTION.md) | Complete Phase 0 → Phase 9 engineering evolution, verified benchmark progression, turning points, and technology stack rationale. |
| [Model overview](docs/model-overview.svg) · [Detailed diagram](docs/architecture_3d.svg) · [3D viewer](docs/architecture_3d.html) | T2-1 encoder, ranking heads, ESMM gates and CPU inference paths. |
| [`recommender/deployment_training/`](recommender/deployment_training/) | Production 100%-data preparation, training, immutable SHA-256 release bundling, `DeploymentLiveInferenceEngine`, HTTP server, CLI, and standalone ZIP packager. |
| [`recommender/experiments/v2_full/`](recommender/experiments/v2_full/) | Core T2-1 5-Span ESMM architecture (`wave2b_models.py`, `span_replenishment.py`, `replenishment_timing.py`, `extra_features.py`, `multi_horizon.py`, `muon.py`, `demo_engine.py`, `run_v2_full_neg_dates.py`). |
| [`recommender/experiments/roadmap_v2/`](recommender/experiments/roadmap_v2/) | Base-name feature engine (`native_base_name.py`), commercial & parsed-spec features, dated baskets, and the unified web dashboard (`demo_dashboard.py`). |
| [`recommender/`](recommender/) | Core ERP ingestion, scope filtering, company/catalogue loaders, sequence builders, rolling pool, and BGE-M3 text caching. |
| [`experiments/v2_full/`](experiments/v2_full/) | Canonical `v2_full_reference.json` and sealed validation result summaries. |
| [`notebooks/`](notebooks/) | Colab GPU training notebooks (`colab_v2_full_deployment_training.ipynb`, `colab_v2_full_negative_dates.ipynb`). |
| [`configs/product_scope.toml`](configs/product_scope.toml) | Sellable merchandise and paid-sale scope definitions. |
| [`tests/`](tests/) | Synthetic & unit test suite (including `--synthetic-only` CI suite). |

---

### Tests and lint

```bash
# Fast CI synthetic suite (zero private data or checkpoints required)
PYTHONPATH=. ./venv/bin/pytest tests/ --synthetic-only -q

# Production deployment, live inference, separated p_purchase parity & shutdown tests
PYTHONPATH=. ./venv/bin/pytest tests/test_deployment_training.py -v

# Static undefined-symbol check (CI gate)
./venv/bin/python -m ruff check recommender tests experiments tools --select F821,F822,F823
```

</details>
