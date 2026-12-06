"""Verify and transfer the exact prepared caches requested by a v2_full run."""

from __future__ import annotations

import json
import shutil
import subprocess
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from recommender.artifacts import file_digest


def read_manifest(path: Path) -> dict | None:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return manifest if isinstance(manifest, dict) else None


def restore_archive(archive: Path, target: Path, filenames: tuple[str, ...], verify, *, prefix: str = ""):
    """Validate an archive in staging before publishing any of its files."""
    if not archive.is_file():
        return None
    if shutil.which("zstd") is None:
        print(f"[v2-cache] Could not restore {archive.name}: zstd not installed. Rebuilding locally.", flush=True)
        return None
    target.mkdir(parents=True, exist_ok=True)
    names = {prefix + name: name for name in filenames}
    try:
        # Verify archive stream integrity before removing stale local files to avoid 2x peak SSD usage.
        subprocess.run(["zstd", "-qt", "--", str(archive)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        for name in filenames:
            (target / name).unlink(missing_ok=True)
        with TemporaryDirectory(dir=target.parent) as temp:
            stage = Path(temp)
            with subprocess.Popen(["zstd", "-dc", "--", str(archive)], stdout=subprocess.PIPE) as proc:
                try:
                    with tarfile.open(fileobj=proc.stdout, mode="r|") as bundle:
                        for member in bundle:
                            if member.isdir() and member.name.rstrip("/") == prefix.rstrip("/"):
                                continue
                            name = names.pop(member.name, None)
                            if name is None or not member.isfile():
                                raise ValueError(f"Unexpected cache archive member {member.name!r}")
                            with bundle.extractfile(member) as src, (stage / name).open("wb") as dst:
                                shutil.copyfileobj(src, dst, length=1 << 20)
                    # Check the entire compressed stream, including its checksum.
                    while proc.stdout.read(1 << 20):
                        pass
                except BaseException:
                    proc.kill()
                    raise
                if proc.wait() or names:
                    raise ValueError("Incomplete cache archive")
            manifest = verify(stage)
            if manifest is None:
                raise ValueError("Cache manifest or payload checksum mismatch")
            for name in filenames:
                (stage / name).replace(target / name)
        print(f"[v2-cache] Restored verified archive {archive.name}", flush=True)
        return manifest
    except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError) as exc:
        print(f"[v2-cache] Could not restore {archive.name}: {exc}. Rebuilding locally.", flush=True)
        return None


def publish_archive(archive: Path, source: Path, filenames: tuple[str, ...], *, prefix: str = "") -> None:
    """Keep the previous archive available until its replacement has been fully written."""
    if shutil.which("zstd") is None:
        print(f"[v2-cache] Skipping archive publish {archive.name}: zstd not installed.", flush=True)
        return
    temp: Path | None = None
    try:
        archive.parent.mkdir(parents=True, exist_ok=True)
        src_paths = [source / name for name in filenames]
        total_bytes = sum(p.stat().st_size for p in src_paths)
        free_bytes = shutil.disk_usage(archive.parent).free
        # Require at least a conservative safety floor (25% of raw size or 64 MiB) before staging.
        min_needed = max(64 << 20, total_bytes // 4)
        if free_bytes < min_needed:
            print(
                f"[v2-cache] Skipping archive publish {archive.name}: low free space "
                f"({free_bytes / (1 << 20):.1f} MiB free < {min_needed / (1 << 20):.1f} MiB needed).",
                flush=True,
            )
            return
        with NamedTemporaryFile(dir=archive.parent, prefix=f".{archive.name}.", delete=False) as tmp:
            temp = Path(tmp.name)
        with subprocess.Popen(["zstd", "-1", "-T0", "--check", "-o", str(temp), "-f"], stdin=subprocess.PIPE) as proc:
            try:
                with tarfile.open(fileobj=proc.stdin, mode="w|", dereference=True) as bundle:
                    for name in filenames:
                        bundle.add(source / name, arcname=prefix + name, recursive=False)
            finally:
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except BrokenPipeError:
                        pass
            if proc.wait():
                raise OSError(f"Could not compress {archive}")
        subprocess.run(["zstd", "-qt", "--", str(temp)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        temp.replace(archive)
        print(f"[v2-cache] Saved verified archive {archive.name}", flush=True)
    except (OSError, subprocess.SubprocessError, tarfile.TarError) as exc:
        print(f"[v2-cache] Warning: could not save archive {archive.name}: {exc}. Continuing with local cache.", flush=True)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


class SealedCache:
    def __init__(
        self, directory: Path, files: dict[str, str], archive_dir: Path | None,
        *, manifest_name: str = "manifest.json",
    ):
        self.directory = directory
        self.files = files
        self.manifest_name = manifest_name
        self.filenames = (*files.values(), manifest_name)
        namespace, identity = directory.parent.name, directory.name
        self.archive = archive_dir / f"{namespace}_{identity}.tar.zst" if archive_dir is not None else None
        self.prefix = f"{namespace}/{identity}/"

    def _verify(self, directory: Path) -> dict | None:
        manifest = read_manifest(directory / self.manifest_name)
        if manifest is None or manifest.get("identity") != self.directory.name:
            return None
        hashes = manifest.get("output_sha256")
        if not isinstance(hashes, dict):
            return None
        try:
            if all(key in hashes and file_digest(directory / name) == hashes[key] for key, name in self.files.items()):
                return manifest
        except OSError:
            pass
        return None

    def load(self, *, force: bool) -> dict | None:
        if force:
            return None
        manifest = self._verify(self.directory)
        if manifest is not None:
            if self.archive is not None and not self.archive.is_file():
                self.publish()
            return manifest
        if self.archive is not None:
            return restore_archive(self.archive, self.directory, self.filenames, self._verify, prefix=self.prefix)
        return None

    def publish(self) -> None:
        if self.archive is not None:
            publish_archive(self.archive, self.directory, self.filenames, prefix=self.prefix)
