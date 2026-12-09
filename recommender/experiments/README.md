# Model & Feature Modules (`recommender/experiments/`)

| Package | Role in Final System |
| :--- | :--- |
| `v2_full/` | Final T2-1 5-Span ESMM architecture (`wave2b_models.py`), v5 Log-Normal replenishment (`span_replenishment.py`, `replenishment_timing.py`), `extra_features.py`, `multi_horizon.py`, `muon.py`, `demo_engine.py`, and training/evaluation runners. |
| `roadmap_v2/` | Pack-free `base_name` feature engine (`native_base_name.py`), commercial & parsed-spec features, dated basket builders, and the unified web dashboard (`demo_dashboard.py`). |
| `static_enrichment/` | Enriched company & catalogue metadata loaders and BGE-M3 text caching (`metadata.py`, `text_cache.py`). |
| `dynamic_selector/`, `rolling_candidate_v2/`, `candidate_context/`, `embedding_ablation/`, `mlp_feature_ablation/`, `stage2_mlp_score/` | Shared feature builders, schemas, and rolling-pool helpers imported by `roadmap_v2` and `v2_full`. |

For full production deployment & live serving, see [`recommender/deployment_training/`](../deployment_training/) and [`docs/TECHNICAL_ARCHITECTURE.md`](../../docs/TECHNICAL_ARCHITECTURE.md).
