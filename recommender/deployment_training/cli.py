"""Command-line entry point for isolated 100% full-data deployment training & release bundling.

Usage:
    # End-to-end prepare -> train (7-ep T2-1 cosine schedule, saving Ep 1/2/4) -> bundle -> verify:
    python -m recommender.deployment_training run \\
        --allow-full-data-deployment \\
        --release-id v2_full_202612 \\
        --device cuda --amp --activate

    # Individual stages:
    python -m recommender.deployment_training prepare --allow-full-data-deployment ...
    python -m recommender.deployment_training train --allow-full-data-deployment --release-id v2_full_202612 ...
    python -m recommender.deployment_training bundle --release-id v2_full_202612 --activate
    python -m recommender.deployment_training verify --bundle-dir release/v2_full_202612
    python -m recommender.deployment_training infer --customer-id <CID> [--as-of YYYY-MM-DD] [--selection ndcg]
    python -m recommender.deployment_training serve [--release-root release] [--selection ndcg] [--port 8780]
"""

from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import torch

from .config import (
    DEPLOYMENT_CHECKPOINT_ROOT,
    DEPLOYMENT_INTERIM_ROOT,
    DEPLOYMENT_PREPARED_ROOT,
    DEV_COMPANY_TEXT_PARQUET_PATH,
    RAW_CUSTOMERS_PATH,
    RAW_ITEMS_PATH,
    RAW_WORKBOOK_PATH,
    RELEASE_ROOT,
    SEED,
)
from .live_inference import (
    DeploymentLiveInferenceEngine,
    create_deployment_server,
    load_default_train_split_validation_engine,
)
from .package_standalone_demo import (
    DEFAULT_ROOT_DIR_NAME,
    DEFAULT_STANDALONE_ZIP_PATH,
    DEFAULT_VAL_CKPT_DIR,
    build_standalone_demo_zip,
)
from .prepare_full_data import load_full_deployment_dataset, prepare_full_deployment_dataset
from .release_bundle import activate_release_pointer, build_release_bundle, verify_release_bundle
from .train_deployment import train_deployment_model


def _default_release_id() -> str:
    return f"v2_full_{datetime.now().strftime('%Y%m')}"


def _parse_save_epochs(spec: Optional[str]) -> Optional[Dict[int, str]]:
    if spec is None or not str(spec).strip():
        return None
    out: Dict[int, str] = {}
    for item in str(spec).split(","):
        tok = item.strip()
        if not tok:
            continue
        if ":" in tok:
            ep_s, fname = tok.split(":", 1)
            out[int(ep_s.strip())] = fname.strip()
        else:
            ep_i = int(tok)
            default_names = {1: "best_calibrated.pt", 2: "best_discovery.pt", 4: "best_ndcg.pt"}
            out[ep_i] = default_names.get(ep_i, f"epoch_{ep_i}.pt")
    return out or None


def _add_prepare_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--allow-full-data-deployment", action="store_true", help="Explicit opt-in for 100%% full-data training.")
    p.add_argument("--workbook-path", type=Path, default=RAW_WORKBOOK_PATH)
    p.add_argument("--items-path", type=Path, default=RAW_ITEMS_PATH)
    p.add_argument("--customers-path", type=Path, default=RAW_CUSTOMERS_PATH)
    p.add_argument("--cleaned-csv-path", type=Path, default=None, help="Optional pre-exported full cleaned purchases CSV.")
    p.add_argument("--commercial-parquet-path", type=Path, default=None, help="Optional pre-exported full commercial parquet.")
    p.add_argument("--interim-root", type=Path, default=DEPLOYMENT_INTERIM_ROOT)
    p.add_argument("--prepared-root", type=Path, default=DEPLOYMENT_PREPARED_ROOT)
    p.add_argument("--seed-company-text-parquet", type=Path, default=DEV_COMPANY_TEXT_PARQUET_PATH)
    p.add_argument("--cutoff-date", type=str, default=None, help="Exclusive cutoff YYYY-MM-DD (default: max_purchase_date + 1d).")
    p.add_argument("--neg-to-pos-ratio", type=float, default=1.0)
    p.add_argument("--min-pool-size", type=int, default=100)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--force-prepare", action="store_true")
    p.add_argument("--cache-sync-dir", type=Path, default=None, help="Optional Drive directory for .tar.zst prepared cache sync.")


def _add_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--release-id", type=str, default=_default_release_id())
    p.add_argument("--recipe", type=str, default="t2_1")
    p.add_argument("--checkpoint-dir", type=Path, default=None)
    p.add_argument("--checkpoint-sync-dir", type=Path, default=None, help="Optional durable dir (e.g. Drive) to atomically mirror each saved epoch checkpoint immediately.")
    p.add_argument("--val-summary-json", type=Path, default=None, help="Optional T2-1 validation summary JSON for OOF calibrators.")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no-amp", dest="amp", action="store_false")
    p.add_argument("--compile", dest="compile_model", action="store_true", default=None)
    p.add_argument("--no-compile", dest="compile_model", action="store_false")
    p.add_argument("--compile-mode", type=str, default="default")
    p.add_argument("--gpu-resident-data", type=str, default="auto", choices=("auto", "full", "meta", "off"))
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--save-epochs", type=str, default=None, help="e.g. '1:best_calibrated.pt,2:best_discovery.pt,4:best_ndcg.pt'")
    p.add_argument("--run-all-epochs", action="store_true", help="Run trailing epochs after max(save_epochs) even though no further checkpoints are saved.")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--prefetch-batches", type=int, default=6)


def _add_bundle_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--release-root", type=Path, default=RELEASE_ROOT)
    p.add_argument("--primary-selection", type=str, default="ndcg", choices=("ndcg", "discovery", "calibrated"))
    p.add_argument("--overwrite-bundle", action="store_true")
    p.add_argument("--activate", action="store_true", help="Atomically swap release/ACTIVE_RELEASE.json after smoke test.")


def _add_live_inference_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--release-root", type=Path, default=RELEASE_ROOT, help="Directory holding ACTIVE_RELEASE.json and release bundles.")
    p.add_argument("--bundle-dir", type=Path, default=None, help="Explicit release/<release_id> directory (overrides ACTIVE_RELEASE.json).")
    p.add_argument("--selection", type=str, default=None, choices=("ndcg", "discovery", "calibrated"), help="Checkpoint selection role (default: primary_selection from ACTIVE_RELEASE.json).")
    p.add_argument("--items-path", type=Path, default=RAW_ITEMS_PATH)
    p.add_argument("--customers-path", type=Path, default=RAW_CUSTOMERS_PATH)
    p.add_argument("--cleaned-csv-path", type=Path, default=None, help="Full cleaned purchases CSV (default: data/v2_full/deployment/interim/cleaned_full_purchases.csv).")
    p.add_argument("--commercial-parquet-path", type=Path, default=None, help="Full commercial events parquet (default: data/v2_full/deployment/interim/commercial_full_events.parquet).")
    p.add_argument("--company-text-parquet-path", type=Path, default=None, help="Optional cached BGE-M3 company text parquet.")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--skip-checksum-verify", action="store_true")
    p.add_argument("--no-lazy-text", action="store_true", help="Disable lazy on-demand BGE-M3 company text encoding for uncached companies.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m recommender.deployment_training",
        description="Isolated 100% full-data deployment training & immutable release bundler for v2_full.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Prepare & seal 100%% full-data deployment dataset and caches.")
    _add_prepare_args(p_prep)

    p_train = sub.add_parser("train", help="Train T2-1 deployment model on prepared 100%% full data.")
    p_train.add_argument("--allow-full-data-deployment", action="store_true")
    p_train.add_argument("--prepared-root", type=Path, default=DEPLOYMENT_PREPARED_ROOT)
    p_train.add_argument("--seed", type=int, default=SEED)
    p_train.add_argument("--skip-checksum-verify", action="store_true")
    _add_train_args(p_train)

    p_bundle = sub.add_parser("bundle", help="Seal immutable release bundle, precompute v_bn, and smoke-test.")
    p_bundle.add_argument("--release-id", type=str, required=True)
    p_bundle.add_argument("--checkpoint-dir", type=Path, default=None)
    p_bundle.add_argument("--prepared-root", type=Path, default=DEPLOYMENT_PREPARED_ROOT)
    _add_bundle_args(p_bundle)

    p_verify = sub.add_parser("verify", help="Verify SHA-256 manifest and run live 5-span smoke test on a release bundle.")
    p_verify.add_argument("--bundle-dir", type=Path, required=True)

    p_run = sub.add_parser("run", help="End-to-end full-data deployment pipeline: prepare -> train -> bundle -> verify.")
    _add_prepare_args(p_run)
    _add_train_args(p_run)
    _add_bundle_args(p_run)

    p_infer = sub.add_parser("infer", help="Run live causal 5-span ESMM inference from the active deployment release bundle.")
    _add_live_inference_args(p_infer)
    p_infer.add_argument("--customer-id", type=str, required=True, help="Customer ID to score.")
    p_infer.add_argument("--as-of", type=str, default=None, help="As-of date YYYY-MM-DD (default: max_purchase_date + 1d).")
    p_infer.add_argument("--mode", type=str, default="blended", choices=("blended", "pure_unseen", "repeat_only", "main_only"))
    p_infer.add_argument("--sort-by", type=str, default="1d", choices=("1d", "1_7d", "8_16d", "17_30d", "31_60d"))
    p_infer.add_argument("--top-k", type=int, default=20)

    p_serve = sub.add_parser("serve", help="Start the live HTTP REST API & interactive dashboard for the active deployment release bundle.")
    _add_live_inference_args(p_serve)
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8780)
    p_serve.add_argument(
        "--no-validation-tab",
        action="store_true",
        help="Skip loading the companion train-split T2-1 validation engine for Historical Validation tab.",
    )
    p_serve.add_argument(
        "--val-checkpoint-kind",
        type=str,
        default="ndcg",
        choices=("ndcg", "discovery"),
        help="Train-split validation checkpoint kind for Historical Validation tab (default: ndcg).",
    )
    p_serve.add_argument(
        "--allow-web-shutdown",
        action="store_true",
        help="Enable POST /api/shutdown and the in-browser Shut Down Server button (for local standalone demos).",
    )

    p_buy_now = sub.add_parser("buy-now", help="Fast separated p_purchase scan across all active buyers (esmm_order_gate_head only).")
    _add_live_inference_args(p_buy_now)
    p_buy_now.add_argument("--as-of", type=str, default=None, help="As-of date YYYY-MM-DD (default: max_purchase_date + 1d).")
    p_buy_now.add_argument("--sort-by", type=str, default="1d", choices=("1d", "1_7d", "8_16d", "17_30d", "31_60d", "platt_1d"))
    p_buy_now.add_argument("--active-days", type=int, default=90, help="Lookback window for active buyers (0 = all buyers ever).")
    p_buy_now.add_argument("--query", type=str, default="", help="Optional company/city/industry filter.")
    p_buy_now.add_argument("--limit", type=int, default=50)

    p_pkg = sub.add_parser(
        "package-demo",
        help="Package both model versions (100%% full-data + train-split validation) into a standalone launchable ZIP.",
    )
    p_pkg.add_argument("--output-zip", type=Path, default=DEFAULT_STANDALONE_ZIP_PATH)
    p_pkg.add_argument("--root-dir-name", type=str, default=DEFAULT_ROOT_DIR_NAME)
    p_pkg.add_argument("--release-root", type=Path, default=RELEASE_ROOT)
    p_pkg.add_argument("--val-ckpt-dir", type=Path, default=DEFAULT_VAL_CKPT_DIR)
    p_pkg.add_argument("--no-validation-model", action="store_true")
    p_pkg.add_argument("--compresslevel", type=int, default=6)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cmd = args.command

    if cmd == "prepare":
        manifest = prepare_full_deployment_dataset(
            allow_full_data_deployment=args.allow_full_data_deployment,
            workbook_path=args.workbook_path,
            items_path=args.items_path,
            customers_path=args.customers_path,
            interim_root=args.interim_root,
            prepared_root=args.prepared_root,
            cleaned_csv_path=args.cleaned_csv_path,
            commercial_parquet_path=args.commercial_parquet_path,
            seed_company_text_parquet=args.seed_company_text_parquet,
            cutoff_date=args.cutoff_date,
            neg_to_pos_ratio=args.neg_to_pos_ratio,
            min_pool_size=args.min_pool_size,
            seed=args.seed,
            max_workers=args.max_workers,
            force=args.force_prepare,
            archive_dir=args.cache_sync_dir,
        )
        print(json.dumps({"command": "prepare", "cutoff_date": manifest["cutoff_date"], "pos_baskets": manifest["pos_baskets"], "neg_baskets": manifest["neg_baskets"], "identity": manifest["identity"]}, indent=2))
        return 0

    if cmd == "train":
        ds = load_full_deployment_dataset(args.prepared_root, verify_checksums=(not args.skip_checksum_verify))
        ckpt_dir = args.checkpoint_dir or (DEPLOYMENT_CHECKPOINT_ROOT / args.release_id)
        summary = train_deployment_model(
            ds,
            allow_full_data_deployment=args.allow_full_data_deployment,
            release_id=args.release_id,
            recipe_name=args.recipe,
            out_dir=ckpt_dir,
            checkpoint_sync_dir=args.checkpoint_sync_dir,
            val_summary_json=args.val_summary_json,
            device=args.device,
            amp=args.amp,
            compile_model=args.compile_model,
            compile_mode=args.compile_mode,
            gpu_resident_data=args.gpu_resident_data,
            epochs_override=args.epochs,
            batch_size_override=args.batch_size,
            save_epochs_override=_parse_save_epochs(args.save_epochs),
            stop_after_last_save=(not args.run_all_epochs),
            seed_override=args.seed,
            num_workers=args.num_workers,
            prefetch_batches=args.prefetch_batches,
        )
        print(json.dumps({"command": "train", "release_id": args.release_id, "saved_checkpoints": summary["saved_checkpoints"]}, indent=2))
        return 0

    if cmd == "bundle":
        ckpt_dir = args.checkpoint_dir or (DEPLOYMENT_CHECKPOINT_ROOT / args.release_id)
        manifest = build_release_bundle(
            release_id=args.release_id,
            checkpoint_dir=ckpt_dir,
            prepared_root=args.prepared_root,
            release_root=args.release_root,
            primary_selection=args.primary_selection,
            overwrite=args.overwrite_bundle,
            verify=True,
        )
        if args.activate:
            activate_release_pointer(
                release_root=args.release_root,
                release_id=args.release_id,
                primary_selection=args.primary_selection,
            )
        print(json.dumps({"command": "bundle", "release_id": args.release_id, "primary_selection": manifest["primary_selection"], "smoke_test_passed": manifest["smoke_test"]["passed"]}, indent=2))
        return 0

    if cmd == "verify":
        smoke = verify_release_bundle(args.bundle_dir)
        print(json.dumps({"command": "verify", "bundle_dir": str(args.bundle_dir), **smoke}, indent=2))
        return 0

    if cmd == "run":
        prepare_full_deployment_dataset(
            allow_full_data_deployment=args.allow_full_data_deployment,
            workbook_path=args.workbook_path,
            items_path=args.items_path,
            customers_path=args.customers_path,
            interim_root=args.interim_root,
            prepared_root=args.prepared_root,
            cleaned_csv_path=args.cleaned_csv_path,
            commercial_parquet_path=args.commercial_parquet_path,
            seed_company_text_parquet=args.seed_company_text_parquet,
            cutoff_date=args.cutoff_date,
            neg_to_pos_ratio=args.neg_to_pos_ratio,
            min_pool_size=args.min_pool_size,
            seed=args.seed,
            max_workers=args.max_workers,
            force=args.force_prepare,
            archive_dir=args.cache_sync_dir,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        # `prepare_full_deployment_dataset` has already verified or freshly sealed all file SHA-256 digests.
        ds = load_full_deployment_dataset(args.prepared_root, verify_checksums=False)
        ckpt_dir = args.checkpoint_dir or (DEPLOYMENT_CHECKPOINT_ROOT / args.release_id)
        train_deployment_model(
            ds,
            allow_full_data_deployment=args.allow_full_data_deployment,
            release_id=args.release_id,
            recipe_name=args.recipe,
            out_dir=ckpt_dir,
            checkpoint_sync_dir=args.checkpoint_sync_dir,
            val_summary_json=args.val_summary_json,
            device=args.device,
            amp=args.amp,
            compile_model=args.compile_model,
            compile_mode=args.compile_mode,
            gpu_resident_data=args.gpu_resident_data,
            epochs_override=args.epochs,
            batch_size_override=args.batch_size,
            save_epochs_override=_parse_save_epochs(args.save_epochs),
            stop_after_last_save=(not args.run_all_epochs),
            seed_override=args.seed,
            num_workers=args.num_workers,
            prefetch_batches=args.prefetch_batches,
        )
        del ds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        manifest = build_release_bundle(
            release_id=args.release_id,
            checkpoint_dir=ckpt_dir,
            prepared_root=args.prepared_root,
            release_root=args.release_root,
            primary_selection=args.primary_selection,
            overwrite=args.overwrite_bundle,
            verify=True,
        )
        if args.activate:
            activate_release_pointer(
                release_root=args.release_root,
                release_id=args.release_id,
                primary_selection=args.primary_selection,
            )
        print(
            json.dumps(
                {
                    "command": "run",
                    "release_id": args.release_id,
                    "cutoff_date": manifest["cutoff_date"],
                    "num_base_names": manifest["num_base_names"],
                    "pos_baskets": manifest["pos_baskets"],
                    "neg_baskets": manifest["neg_baskets"],
                    "bayes_logit_shift_1d": manifest["bayes_logit_shift_1d"],
                    "primary_selection": manifest["primary_selection"],
                    "smoke_test_passed": manifest["smoke_test"]["passed"],
                },
                indent=2,
            )
        )
        return 0

    if cmd == "infer":
        engine = DeploymentLiveInferenceEngine(
            release_root=args.release_root,
            bundle_dir=args.bundle_dir,
            selection=args.selection,
            items_path=args.items_path,
            customers_path=args.customers_path,
            cleaned_csv_path=args.cleaned_csv_path,
            commercial_parquet_path=args.commercial_parquet_path,
            company_text_parquet_path=args.company_text_parquet_path,
            device=args.device,
            verify_checksums=(not args.skip_checksum_verify),
            lazy_text_encoder=(not args.no_lazy_text),
        )
        out = engine.live_infer(
            args.customer_id,
            as_of_date=args.as_of,
            mode=args.mode,
            sort_by=args.sort_by,
            top_k=args.top_k,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if cmd == "serve":
        engine = DeploymentLiveInferenceEngine(
            release_root=args.release_root,
            bundle_dir=args.bundle_dir,
            selection=args.selection,
            items_path=args.items_path,
            customers_path=args.customers_path,
            cleaned_csv_path=args.cleaned_csv_path,
            commercial_parquet_path=args.commercial_parquet_path,
            company_text_parquet_path=args.company_text_parquet_path,
            device=args.device,
            verify_checksums=(not args.skip_checksum_verify),
            lazy_text_encoder=(not args.no_lazy_text),
        )
        val_engine = None
        if not args.no_validation_tab:
            val_engine = load_default_train_split_validation_engine(
                device=args.device,
                checkpoint_kind=args.val_checkpoint_kind,
            )
        server = create_deployment_server(
            engine,
            validation_engine=val_engine,
            host=args.host,
            port=args.port,
            allow_web_shutdown=bool(args.allow_web_shutdown),
        )
        val_note = f", val_cases={val_engine.n_cases:,}" if val_engine is not None else ", val_tab=off"
        print(
            f"[deploy-live] Production live inference server running at http://{args.host}:{args.port} "
            f"(release={engine.release_id}, selection={engine.active_selection}{val_note}, Ctrl+C to stop)",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\n[deploy-live] Stopped.", flush=True)
        finally:
            server.server_close()
        return 0

    if cmd == "buy-now":
        engine = DeploymentLiveInferenceEngine(
            release_root=args.release_root,
            bundle_dir=args.bundle_dir,
            selection=args.selection,
            items_path=args.items_path,
            customers_path=args.customers_path,
            cleaned_csv_path=args.cleaned_csv_path,
            commercial_parquet_path=args.commercial_parquet_path,
            company_text_parquet_path=args.company_text_parquet_path,
            device=args.device,
            verify_checksums=(not args.skip_checksum_verify),
            lazy_text_encoder=(not args.no_lazy_text),
        )
        out = engine.rank_buyers_by_purchase_prob(
            as_of_date=args.as_of,
            sort_by=args.sort_by,
            active_within_days=args.active_days,
            query=args.query,
            limit=args.limit,
        )
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if cmd == "package-demo":
        summary = build_standalone_demo_zip(
            output_zip=args.output_zip,
            root_dir_name=args.root_dir_name,
            release_root=args.release_root,
            val_ckpt_dir=args.val_ckpt_dir,
            include_validation_model=(not args.no_validation_model),
            compresslevel=args.compresslevel,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    raise ValueError(f"Unknown command: {cmd!r}")


if __name__ == "__main__":
    raise SystemExit(main())
