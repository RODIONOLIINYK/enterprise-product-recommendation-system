"""Isolated 100% full-data production deployment training & immutable release bundling for `v2_full`.

Strictly separated from research/validation experiments:
  - Uses dedicated storage roots (`data/v2_full/deployment/`, `checkpoints/v2_full_deployment/`, `release/`).
  - Never modifies dev-only data (`cleaned_dev_purchases.csv`, `prepared_v2_full/`), research checkpoints,
    or `experiments/v2_full/v2_full_reference.json`.
  - Requires explicit `--allow-full-data-deployment` opt-in before reading unsplit raw ERP data.
  - Trains the approved `T2-1` (`span_esmm` 5-span ESMM + All-Muon + uniform-calendar neg50 + 4 horizons)
    recipe on 100% of available paid sales strictly `< cutoff_date`, saving Ep 1 (`calibrated`), Ep 2
    (`discovery`), and Ep 4 (`ndcg`) checkpoints under the exact validated 7-epoch cosine schedule, and
    seals an immutable SHA-256-verified release bundle with precomputed `v_bn` and carried-over OOF
    calibrators.
"""

from .config import (
    DEFAULT_T2_1_VALIDATION_CALIBRATORS,
    DEPLOYMENT_CHECKPOINT_ROOT,
    DEPLOYMENT_DATA_ROOT,
    DEPLOYMENT_INTERIM_ROOT,
    DEPLOYMENT_PREPARED_ROOT,
    DEPLOYMENT_RECIPES,
    RELEASE_ROOT,
    T2_1_DEPLOYMENT_RECIPE,
    extract_calibrators_from_validation_summary,
    get_deployment_recipe,
)
from .live_inference import (
    DeploymentLiveInferenceEngine,
    create_deployment_server,
    load_default_train_split_validation_engine,
    resolve_active_release_dir,
)
from .package_standalone_demo import (
    DEFAULT_ROOT_DIR_NAME,
    DEFAULT_STANDALONE_ZIP_PATH,
    build_standalone_demo_zip,
)
from .prepare_full_data import (
    FullDeploymentDataset,
    load_full_deployment_dataset,
    prepare_full_deployment_dataset,
)
from .release_bundle import (
    activate_release_pointer,
    build_release_bundle,
    verify_release_bundle,
)
from .train_deployment import train_deployment_model

__all__ = [
    "DEFAULT_ROOT_DIR_NAME",
    "DEFAULT_STANDALONE_ZIP_PATH",
    "DEFAULT_T2_1_VALIDATION_CALIBRATORS",
    "DEPLOYMENT_CHECKPOINT_ROOT",
    "DEPLOYMENT_DATA_ROOT",
    "DEPLOYMENT_INTERIM_ROOT",
    "DEPLOYMENT_PREPARED_ROOT",
    "DEPLOYMENT_RECIPES",
    "DeploymentLiveInferenceEngine",
    "FullDeploymentDataset",
    "RELEASE_ROOT",
    "T2_1_DEPLOYMENT_RECIPE",
    "activate_release_pointer",
    "build_release_bundle",
    "build_standalone_demo_zip",
    "create_deployment_server",
    "extract_calibrators_from_validation_summary",
    "get_deployment_recipe",
    "load_default_train_split_validation_engine",
    "load_full_deployment_dataset",
    "prepare_full_deployment_dataset",
    "resolve_active_release_dir",
    "train_deployment_model",
    "verify_release_bundle",
]
