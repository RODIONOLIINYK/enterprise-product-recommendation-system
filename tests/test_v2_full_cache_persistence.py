import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from recommender.artifacts import file_digest
from recommender.experiments.v2_full import config, run_v2_full_neg_dates as runner
from recommender.experiments.v2_full.cache_persistence import SealedCache
from recommender.experiments.v2_full.config import TEST_START_V2, TRAIN_CUTOFF_V2, VOLUME_UNITS_VERSION
from recommender.experiments.v2_full.prepare_v2_full import PREPARED_FILES, _verified_prepared_manifest
from recommender.experiments.v2_full.run_v2_full_neg_dates import _reuse_completed_run


@pytest.mark.skipif(shutil.which("zstd") is None, reason="Drive archives use zstd")
def test_cache_archive_restores_only_the_requested_seal_and_repairs_corruption(tmp_path):
    root = tmp_path / "prepared"
    drive = tmp_path / "drive"
    folder = root / "negative_dates" / "tier1-identity"
    files = {"rows": "rows.npy"}
    cache = SealedCache(folder, files, drive)
    folder.mkdir(parents=True)
    payload = folder / "rows.npy"
    payload.write_bytes(b"stratified")
    manifest = {"identity": folder.name, "output_sha256": {"rows": file_digest(payload)}}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert cache.load(force=False) == manifest  # Backfills Drive from a verified local cache.

    shutil.rmtree(folder)
    tier2 = SealedCache(root / "negative_dates" / "tier2-identity", files, drive)
    assert tier2.load(force=False) is None
    assert cache.load(force=True) is None
    assert not folder.exists()
    assert cache.load(force=False) == manifest
    assert payload.read_bytes() == b"stratified"

    (folder / "manifest.json").write_text("{", encoding="utf-8")
    assert cache.load(force=False) == manifest
    shutil.rmtree(folder)
    cache.archive.write_bytes(b"interrupted upload")
    assert cache.load(force=False) is None
    assert not payload.exists()

    payload.write_bytes(b"stratified")
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    cache.publish()
    shutil.rmtree(folder)
    assert cache.load(force=False) == manifest


def test_prepared_cache_binds_source_files_and_payloads(tmp_path):
    files = {name: tmp_path / name for name in PREPARED_FILES}
    for path in files.values():
        path.write_text(path.name, encoding="utf-8")
    hashes = {name: file_digest(path) for name, path in files.items()}
    sources = {"items_csv": "source"}
    manifest = {
        "dataset": "v2_full",
        "heldout_access": False,
        "volume_units": VOLUME_UNITS_VERSION,
        "train_cutoff": str(TRAIN_CUTOFF_V2),
        "test_start": str(TEST_START_V2),
        "source_sha256": sources,
        "output_sha256": hashes,
        "splits": {split: {"cand_38_sha256": hashes[f"{split}_cand_38.npy"]} for split in ("train", "val")},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert _verified_prepared_manifest(tmp_path, sources) == manifest
    assert _verified_prepared_manifest(tmp_path, {"items_csv": "changed"}) is None
    files["train_meta.pt"].write_bytes(b"corrupt")
    assert _verified_prepared_manifest(tmp_path, sources) is None


def test_completed_run_requires_matching_identity_and_durable_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    drive = tmp_path / "drive"
    artifacts = Path("checkpoints/run")
    evidence = Path("experiments/run.json")
    drive_artifacts = drive / artifacts
    drive_artifacts.mkdir(parents=True)
    (drive / evidence).parent.mkdir()
    report = {
        "heldout_access": False,
        "run_identity": "tier2",
        "selections": {"ndcg": {"epoch": 1}},
        "checkpoint_sha256": {},
        "prediction_sha256": {},
    }
    for selection in ("calibrated", "ndcg", "discovery"):
        for key, name in (
            ("checkpoint_sha256", f"best_{selection}.pt"),
            ("prediction_sha256", f"predictions_{selection}_raw_pos.npz"),
        ):
            payload = drive_artifacts / name
            payload.write_text(name, encoding="utf-8")
            report[key][name] = file_digest(payload)
    (drive / evidence).write_text(json.dumps(report), encoding="utf-8")

    assert not _reuse_completed_run(evidence, artifacts, "tier1", checkpoint_sha=None, sync_dir=drive)
    corrupt = drive_artifacts / "predictions_ndcg_raw_pos.npz"
    corrupt.write_bytes(b"incomplete")
    assert not _reuse_completed_run(evidence, artifacts, "tier2", checkpoint_sha=None, sync_dir=drive)
    assert not evidence.exists()
    corrupt.write_text(corrupt.name, encoding="utf-8")
    assert _reuse_completed_run(evidence, artifacts, "tier2", checkpoint_sha=None, sync_dir=drive)
    assert json.loads(evidence.read_text(encoding="utf-8")) == report
    assert file_digest(artifacts / corrupt.name) == report["prediction_sha256"][corrupt.name]


def test_prepare_only_rebuilds_every_tier2_cache_before_resolving_hardware(tmp_path, monkeypatch):
    drive = tmp_path / "drive"
    array = tmp_path / "synthetic.npy"
    np.save(array, np.zeros(2, dtype=np.float16))
    calls = []

    def build(name, result):
        def fake(**kwargs):
            assert kwargs.pop("archive_dir") == drive
            force_key = "force_features" if name == "prepared" else "force"
            assert kwargs.pop(force_key) is True
            calls.append(name)
            return result
        return fake

    def sealed(name):
        return tmp_path, {"identity": name, "output_sha256": {}}

    def negatives(**kwargs):
        if "calendar_sample_size" in kwargs:
            return build("calendar", sealed("calendar"))(**kwargs)
        assert kwargs["sampling_mode"] == "uniform_calendar"
        return build("uniform negatives", sealed("uniform negatives"))(**kwargs)

    tr_meta = {"cand_38_path": array}
    priors = {
        "global_cust_median_gap_days": 30, "global_cust_std_gap_days": 15,
        "global_item_median_gap_days": 30, "global_item_std_gap_days": 15, "stats": {},
    }
    monkeypatch.setattr(config, "load_v2_development_purchases", lambda: None)
    from recommender.experiments.static_enrichment import metadata
    monkeypatch.setattr(metadata, "load_enriched_companies", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner, "prepare_v2_full_dataset", build("prepared", {}))
    monkeypatch.setattr(runner, "build_or_load_extra_cand_5", build("extra", (array, array, sealed("extra")[1])))
    monkeypatch.setattr(runner, "build_or_load_positive_timing_cache", build("timing", sealed("timing")))
    monkeypatch.setattr(runner, "build_or_load_negative_date_cache", negatives)
    monkeypatch.setattr(runner, "build_or_load_multi_horizon_cache", build("horizons", sealed("horizons")))
    monkeypatch.setattr(runner, "build_or_load_repeat_rich_cache", build("repeat-rich", sealed("repeat-rich")))
    monkeypatch.setattr(runner, "build_or_load_span_replenishment_cache", build("span", sealed("span")))
    monkeypatch.setattr(runner, "load_prepared_metadata", lambda *args: ({}, tr_meta, tr_meta))
    monkeypatch.setattr(runner, "load_positive_timing_cache", lambda *args, **kw: (None, None, None, None, priors))
    monkeypatch.setattr(runner, "load_negative_date_cache", lambda *args, **kw: (tr_meta, tr_meta, *[None] * 7))
    monkeypatch.setattr(runner, "load_returning_calendar_cache", lambda *args, **kw: (tr_meta, *[None] * 5))
    monkeypatch.setattr(runner, "load_multi_horizon_cache", lambda *args: {})
    monkeypatch.setattr(runner, "load_repeat_rich_cache", lambda _, splits, **kw: (dict.fromkeys(splits),) * 2)
    monkeypatch.setattr(runner, "load_span_replenishment_cache", lambda _, splits: dict.fromkeys(splits))
    monkeypatch.setattr(runner, "resolve_wave2_device", lambda _: pytest.fail("Preparation needs no accelerator"))
    monkeypatch.setattr(sys, "argv", [
        "run_v2_full_neg_dates", "--prepare-only", "--rebuild-prepared", "--cache-sync-dir", str(drive),
        "--uniform-calendar-neg", "--multi-horizon-cycles", "--repeat-rich-features",
        "--span-replenishment-features", "--esmm-order-gate", "--calendar-sample-size", "4",
    ])
    runner.main()
    assert calls == ["prepared", "extra", "timing", "uniform negatives", "calendar", "horizons", "repeat-rich", "span"]
