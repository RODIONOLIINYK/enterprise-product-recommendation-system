"""Immutable release bundle builder, SHA-256 + live-inference verifier, and atomic pointer swapper.

Implements `plan.md` Step 5 ("Final Full-Data Production Refit & Immutable Release Bundle"):
  - Seals `(best_ndcg.pt + best_discovery.pt + best_calibrated.pt + precomputed_v_bn_*.pt +
    universe_and_vocabs.pt + gap_priors.pt + calibrators.json + deployment_training_summary.json +
    SHA-256 manifest.json)` inside `release/<release_id>/`.
  - Runs an end-to-end integrity & inference smoke test (`verify_release_bundle`) checking every
    SHA-256 digest, `Wave2BE2ERanker` `strict=True` state loading, `precomputed_v_bn` parity
    against `model.precompute_product_vectors(...)`, and finite 5-span ESMM forward outputs.
  - Atomically updates `release/ACTIVE_RELEASE.json` (`activate_release_pointer`), preserving
    `previous_release_id` for instant rollback.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List, Mapping, Optional

import torch

from recommender.artifacts import atomic_json, file_digest
from recommender.experiments.v2_full.run_v2_full_neg_dates import (
    _infer_wave2_cfg_from_state,
    _make_wave2_model,
    _to_dev_prod_inputs,
)
from recommender.experiments.v2_full.span_replenishment import (
    ITEM_REPL_PARAM_DIM,
    NUM_CUST_SPAN_FEATURES,
    NUM_SPANS_5,
)
from recommender.experiments.v2_full.wave2b_models import strip_wave2b_training_aux
from recommender.shared_data import atomic_torch_save

from .config import RELEASE_ROOT, VOLUME_UNITS_VERSION

RELEASE_BUNDLE_SCHEMA_VERSION = "v2_full_release_bundle_v1"
ACTIVE_POINTER_FILENAME = "ACTIVE_RELEASE.json"


def _load_ranker_for_checkpoint(
    ckpt_payload: Mapping[str, Any],
    universe_and_vocabs: Mapping[str, Any],
    dev: torch.device,
) -> tuple[torch.nn.Module, Dict[str, Any]]:
    raw_state = ckpt_payload["model_state_dict"]
    eff_cfg = _infer_wave2_cfg_from_state(raw_state, dict(ckpt_payload["model_cfg"]))
    model = _make_wave2_model(
        universe_and_vocabs,
        eff_cfg,
        training_aux=False,
        seed=42,
        dev=dev,
        product_pairwise_edges=None,
    )
    model.load_state_dict(strip_wave2b_training_aux(raw_state), strict=True)
    model.eval()
    return model, eff_cfg


def build_release_bundle(
    *,
    release_id: str,
    checkpoint_dir: Path,
    prepared_root: Path,
    release_root: Path = RELEASE_ROOT,
    primary_selection: str = "ndcg",
    overwrite: bool = False,
    verify: bool = True,
) -> Dict[str, Any]:
    """Assemble and SHA-256-seal an immutable `release/<release_id>/` deployment bundle."""
    ckpt_dir = Path(checkpoint_dir)
    prep_root = Path(prepared_root)
    rel_root = Path(release_root)
    bundle_dir = rel_root / str(release_id)
    if bundle_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Release bundle already exists at {bundle_dir}; release bundles are immutable "
            "(choose a new release_id or pass overwrite=True)."
        )
    bundle_dir.mkdir(parents=True, exist_ok=True)

    summary_src = ckpt_dir / "deployment_training_summary.json"
    if not summary_src.is_file():
        raise FileNotFoundError(f"Training summary not found at {summary_src}")
    summary = json.loads(summary_src.read_text(encoding="utf-8"))

    shared_meta = torch.load(prep_root / "shared_meta.pt", map_location="cpu", weights_only=False)
    gap_priors = torch.load(prep_root / "gap_priors.pt", map_location="cpu", weights_only=False)
    prep_manifest = json.loads((prep_root / "manifest.json").read_text(encoding="utf-8"))

    saved_ckpts = summary.get("saved_checkpoints") or {}
    if not saved_ckpts:
        raise ValueError(f"No saved_checkpoints recorded in {summary_src}")
    if primary_selection not in saved_ckpts:
        raise ValueError(
            f"primary_selection={primary_selection!r} not in saved_checkpoints={sorted(saved_ckpts)}"
        )

    # 1. Seal universe_and_vocabs.pt & gap_priors.pt & calibrators.json & summary
    universe_bundle = {
        "universe": shared_meta["universe"],
        "product_ids": shared_meta["product_ids"],
        "reps": shared_meta["reps"],
        "vocabs": shared_meta["vocabs"],
        "enrichment": shared_meta["enrichment"],
        "prod_inputs": shared_meta["prod_inputs"],
        "cutoff_date": shared_meta.get("cutoff_date") or prep_manifest.get("cutoff_date"),
        "volume_units": shared_meta.get("volume_units", VOLUME_UNITS_VERSION),
    }
    atomic_torch_save(universe_bundle, bundle_dir / "universe_and_vocabs.pt")
    atomic_torch_save(gap_priors, bundle_dir / "gap_priors.pt")

    calibrators_payload = {
        "release_id": str(release_id),
        "cutoff_date": str(summary.get("cutoff_date")),
        "train_neg_keep_rate": float(summary["train_neg_keep_rate"]),
        "bayes_logit_shift_1d": float(summary["bayes_logit_shift_1d"]),
        "carried_over_validation_calibrators": summary.get("calibrators") or {},
    }
    atomic_json(calibrators_payload, bundle_dir / "calibrators.json", overwrite=True)
    shutil.copy2(summary_src, bundle_dir / "deployment_training_summary.json")

    # 2. Copy checkpoints & precompute exact float32 v_bn product vectors for each checkpoint
    dev = torch.device("cpu")
    prod_inputs_cpu = _to_dev_prod_inputs(universe_bundle["prod_inputs"], dev)
    checkpoint_entries: Dict[str, Dict[str, Any]] = {}
    precomputed_entries: Dict[str, Dict[str, Any]] = {}
    bundle_files: List[str] = [
        "universe_and_vocabs.pt",
        "gap_priors.pt",
        "calibrators.json",
        "deployment_training_summary.json",
    ]

    for sel_name, info in sorted(saved_ckpts.items()):
        fname = str(info["filename"])
        src_ckpt = ckpt_dir / fname
        if not src_ckpt.is_file():
            raise FileNotFoundError(f"Expected checkpoint missing: {src_ckpt}")
        dst_ckpt = bundle_dir / fname
        shutil.copy2(src_ckpt, dst_ckpt)
        bundle_files.append(fname)

        ck = torch.load(dst_ckpt, map_location="cpu", weights_only=False)
        model, eff_cfg = _load_ranker_for_checkpoint(ck, universe_bundle, dev)
        with torch.no_grad():
            v_bn = model.precompute_product_vectors(prod_inputs_cpu).detach().cpu().float()
        if not bool(torch.isfinite(v_bn).all()):
            raise FloatingPointError(f"Non-finite precomputed v_bn detected for selection={sel_name!r}")

        v_name = f"precomputed_v_bn_{sel_name}.pt"
        atomic_torch_save(
            {
                "release_id": str(release_id),
                "selection_role": sel_name,
                "epoch": int(ck["epoch"]),
                "num_base_names": int(v_bn.shape[0]),
                "d_model": int(v_bn.shape[1]),
                "v_bn": v_bn,
            },
            bundle_dir / v_name,
        )
        bundle_files.append(v_name)

        checkpoint_entries[sel_name] = {
            "epoch": int(ck["epoch"]),
            "filename": fname,
            "sha256": file_digest(dst_ckpt),
            "model_cfg": {k: (list(v) if isinstance(v, tuple) else v) for k, v in eff_cfg.items()},
        }
        precomputed_entries[sel_name] = {
            "filename": v_name,
            "shape": list(v_bn.shape),
            "sha256": file_digest(bundle_dir / v_name),
        }

    file_hashes = {fname: file_digest(bundle_dir / fname) for fname in sorted(set(bundle_files))}
    manifest: Dict[str, Any] = {
        "schema_version": RELEASE_BUNDLE_SCHEMA_VERSION,
        "release_id": str(release_id),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "recipe_id": summary.get("recipe_id"),
        "run_name": summary.get("run_name"),
        "git_sha": summary.get("git_sha"),
        "volume_units": VOLUME_UNITS_VERSION,
        "cutoff_date": summary.get("cutoff_date"),
        "min_purchase_date": prep_manifest.get("min_purchase_date"),
        "max_purchase_date": prep_manifest.get("max_purchase_date"),
        "num_paid_records": prep_manifest.get("num_paid_records"),
        "num_customers": prep_manifest.get("num_customers"),
        "num_skus": prep_manifest.get("num_skus"),
        "num_base_names": int(universe_bundle["universe"]["num_base_names"]),
        "trained_base_names": int(universe_bundle["universe"]["trained_base_names"]),
        "pos_baskets": summary.get("pos_baskets"),
        "neg_baskets": summary.get("neg_baskets"),
        "train_neg_keep_rate": float(summary["train_neg_keep_rate"]),
        "bayes_logit_shift_1d": float(summary["bayes_logit_shift_1d"]),
        "primary_selection": str(primary_selection),
        "checkpoints": checkpoint_entries,
        "precomputed_v_bn": precomputed_entries,
        "file_sha256": file_hashes,
    }
    atomic_json(manifest, bundle_dir / "manifest.json", overwrite=True)

    if verify:
        smoke = verify_release_bundle(bundle_dir)
        manifest["smoke_test"] = smoke
        atomic_json(manifest, bundle_dir / "manifest.json", overwrite=True)

    print(
        f"[deploy-release] Sealed immutable release bundle -> {bundle_dir} "
        f"(primary={primary_selection}, {len(checkpoint_entries)} checkpoints, {len(file_hashes)} verified files)",
        flush=True,
    )
    return manifest


def verify_release_bundle(bundle_dir: Path, *, max_v_bn_abs_diff: float = 1e-4) -> Dict[str, Any]:
    """Verify SHA-256 manifest, checkpoint loading, `precomputed_v_bn` parity, and live 5-span forward."""
    bdir = Path(bundle_dir)
    manifest_path = bdir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Release manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != RELEASE_BUNDLE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported release bundle schema: {manifest.get('schema_version')!r}")

    # 1. Verify every SHA-256 digest
    file_hashes = manifest.get("file_sha256") or {}
    if not file_hashes:
        raise ValueError("Release manifest contains empty file_sha256 map.")
    for fname, expected in file_hashes.items():
        fp = bdir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Release bundle file missing: {fp}")
        actual = file_digest(fp)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {fp}: expected {expected}, got {actual}")

    # 2. Load shared bundle metadata & verify finite priors/calibrators
    universe_bundle = torch.load(bdir / "universe_and_vocabs.pt", map_location="cpu", weights_only=False)
    gap_priors = torch.load(bdir / "gap_priors.pt", map_location="cpu", weights_only=False)
    calibrators = json.loads((bdir / "calibrators.json").read_text(encoding="utf-8"))

    n_bn = int(universe_bundle["universe"]["num_base_names"])
    for key in ("product_median_gap_days", "product_std_gap_days"):
        arr = gap_priors[key]
        if len(arr) != n_bn:
            raise ValueError(f"gap_priors[{key!r}] length {len(arr)} != num_base_names {n_bn}")
    for key in ("cust_log_std_prior", "item_log_std_prior"):
        val = float(gap_priors[key])
        if not (val > 0.0 and torch.isfinite(torch.tensor(val))):
            raise ValueError(f"Invalid gap_priors[{key!r}]={val}")
    if not torch.isfinite(torch.tensor(float(calibrators["bayes_logit_shift_1d"]))):
        raise ValueError("Non-finite bayes_logit_shift_1d in calibrators.json")

    # 3. Load every checkpoint, verify precomputed_v_bn parity, and run live synthetic 5-span forward pass
    dev = torch.device("cpu")
    prod_inputs_cpu = _to_dev_prod_inputs(universe_bundle["prod_inputs"], dev)
    checked: Dict[str, Any] = {}
    bsz = 2
    seq_len = 32
    for sel_name, cinfo in (manifest.get("checkpoints") or {}).items():
        ck = torch.load(bdir / cinfo["filename"], map_location="cpu", weights_only=False)
        model, eff_cfg = _load_ranker_for_checkpoint(ck, universe_bundle, dev)

        v_entry = (manifest.get("precomputed_v_bn") or {})[sel_name]
        v_obj = torch.load(bdir / v_entry["filename"], map_location="cpu", weights_only=False)
        v_saved = v_obj["v_bn"].float()
        with torch.no_grad():
            v_live = model.precompute_product_vectors(prod_inputs_cpu).detach().cpu().float()
        max_diff = float((v_saved - v_live).abs().max().item())
        if max_diff > float(max_v_bn_abs_diff):
            raise ValueError(
                f"precomputed_v_bn mismatch for {sel_name}: max_abs_diff={max_diff:.6g} > {max_v_bn_abs_diff}"
            )

        n_cand_f = int(eff_cfg["num_candidate_features"])
        n_cust_f = int(eff_cfg["num_customer_features"])
        use_span = bool(eff_cfg.get("span_replenishment_enabled", False))
        attn_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
        attn_mask[0, -3:] = True
        seq_pids = torch.zeros((bsz, seq_len), dtype=torch.long)
        seq_pids[0, -3:] = torch.tensor([0, min(1, n_bn - 1), min(2, n_bn - 1)], dtype=torch.long)
        seq_dates = torch.zeros((bsz, seq_len), dtype=torch.float32)
        seq_dates[0, -3:] = torch.tensor([3.1, 3.2, 3.3], dtype=torch.float32)
        cand_mask = torch.ones((bsz, n_bn), dtype=torch.bool)
        cust_span = torch.zeros((bsz, NUM_SPANS_5, NUM_CUST_SPAN_FEATURES), dtype=torch.float32) if use_span else None
        item_repl = torch.zeros((bsz, n_bn, ITEM_REPL_PARAM_DIM), dtype=torch.float32) if use_span else None

        with torch.no_grad():
            out = model(
                company_text_embedding=torch.zeros((bsz, 1024), dtype=torch.float32),
                city_id=torch.zeros((bsz,), dtype=torch.long),
                region_id=torch.zeros((bsz,), dtype=torch.long),
                industry_id=torch.zeros((bsz,), dtype=torch.long),
                customer_features=torch.zeros((bsz, n_cust_f), dtype=torch.float32),
                sequence=torch.zeros((bsz, seq_len, 9), dtype=torch.float32),
                attention_mask=attn_mask,
                seq_product_ids=seq_pids,
                seq_purchase_dates=seq_dates,
                prediction_day=torch.full((bsz,), 1400.0, dtype=torch.float32),
                candidate_features=torch.zeros((bsz, n_bn, n_cand_f), dtype=torch.float32),
                candidate_mask=cand_mask,
                cust_span_feats=cust_span,
                item_repl_params=item_repl,
                precomputed_v_bn=v_saved,
                return_aux=True,
            )

        logits_1d = out["output"].logits
        if tuple(logits_1d.shape) != (bsz, n_bn) or not bool(torch.isfinite(logits_1d).all()):
            raise ValueError(f"Smoke test failed on 1d main logits for {sel_name}: shape={tuple(logits_1d.shape)}")
        for opt_key, expected_shape in (
            ("unseen_logits", (bsz, n_bn)),
            ("esmm_order_logits", (bsz, 1 + int(eff_cfg.get("num_item_future_horizons", 0)))),
            ("esmm_any_unseen_logits", (bsz, 1 + int(eff_cfg.get("num_item_future_horizons", 0)))),
            ("item_horizon_logits", (bsz, n_bn, int(eff_cfg.get("num_item_future_horizons", 0)))),
            ("unseen_item_horizon_logits", (bsz, n_bn, int(eff_cfg.get("num_item_future_horizons", 0)))),
        ):
            t = out.get(opt_key)
            if t is None:
                raise ValueError(f"Expected 5-span ESMM output {opt_key!r} missing for {sel_name}")
            if tuple(t.shape) != expected_shape or not bool(torch.isfinite(t).all()):
                raise ValueError(
                    f"Smoke test failed on {opt_key!r} for {sel_name}: got shape={tuple(t.shape)}, expected {expected_shape}"
                )

        checked[sel_name] = {
            "epoch": int(ck["epoch"]),
            "v_bn_max_abs_diff": max_diff,
            "main_logits_shape": list(logits_1d.shape),
            "finite": True,
        }

    return {
        "passed": True,
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "files_verified": len(file_hashes),
        "checkpoints_verified": checked,
    }


def activate_release_pointer(
    *,
    release_root: Path = RELEASE_ROOT,
    release_id: str,
    primary_selection: Optional[str] = None,
) -> Dict[str, Any]:
    """Verify target release bundle and atomically swap `release/ACTIVE_RELEASE.json` with rollback link."""
    rel_root = Path(release_root)
    bundle_dir = rel_root / str(release_id)
    smoke = verify_release_bundle(bundle_dir)
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    eff_primary = str(primary_selection or manifest.get("primary_selection") or "ndcg")
    if eff_primary not in (manifest.get("checkpoints") or {}):
        raise ValueError(f"primary_selection={eff_primary!r} not available in release {release_id!r}.")

    pointer_path = rel_root / ACTIVE_POINTER_FILENAME
    prev_release_id: Optional[str] = None
    history: List[Dict[str, Any]] = []
    if pointer_path.is_file():
        old = json.loads(pointer_path.read_text(encoding="utf-8"))
        prev_id = old.get("active_release_id")
        if prev_id and str(prev_id) != str(release_id):
            prev_release_id = str(prev_id)
        elif old.get("previous_release_id"):
            prev_release_id = str(old["previous_release_id"])
        history = list(old.get("history") or [])

    now_utc = datetime.now(timezone.utc).isoformat()
    history.append(
        {
            "release_id": str(release_id),
            "primary_selection": eff_primary,
            "activated_utc": now_utc,
            "manifest_sha256": file_digest(bundle_dir / "manifest.json"),
        }
    )
    pointer = {
        "active_release_id": str(release_id),
        "active_bundle_dir": str(bundle_dir),
        "primary_selection": eff_primary,
        "previous_release_id": prev_release_id,
        "activated_utc": now_utc,
        "manifest_sha256": file_digest(bundle_dir / "manifest.json"),
        "smoke_test_passed": bool(smoke["passed"]),
        "history": history[-20:],
    }
    atomic_json(pointer, pointer_path, overwrite=True)
    print(
        f"[deploy-release] Activated release {release_id} (primary={eff_primary}, previous={prev_release_id}) -> {pointer_path}",
        flush=True,
    )
    return pointer
