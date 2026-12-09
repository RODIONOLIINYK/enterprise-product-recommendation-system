"""Package both model versions (100% Full-Data Production + Train-Split Validation) into a single
self-contained, easy-to-launch & easy-to-shut-down standalone ZIP demo bundle.

Included inside `b2b-recommender-demo/`:
  1. Model Version 1 — Production 100% Full-Data Release (`release/v2_full_202612/` + `ACTIVE_RELEASE.json`):
     - Powers Live Inference (43,830 companies, 1,231 formulations) + Buy Now Radar (All Users).
     - Includes all 3 sealed checkpoints (`ndcg` ep 4, `discovery` ep 2, `calibrated` ep 1) & precomputed `v_bn`.
  2. Model Version 2 — Train-Split -> Val-Split Validation Model (`best_ndcg.pt`, `best_discovery.pt`, `result.json`):
     - Trained strictly on Train (< 2026-02-01), evaluated out-of-time on Val Split (2026-02-02 .. 2026-06-30, 16,623 baskets).
     - Powers Historical Validation (Basket Ranking Validation + `p_purchase` Buy-Now Backtest).
  3. Minimal runtime data files (omitting raw 149 MB `dataset.xlsx` & training-only caches).
  4. Minimal `recommender/` Python package + `requirements.txt`.
  5. Cross-platform one-click / one-command launch & shutdown scripts:
     - `start_demo.command` / `stop_demo.command` (macOS double-click in Finder)
     - `start_demo.sh` / `stop_demo.sh` (macOS / Linux terminal)
     - `start_demo.bat` / `stop_demo.bat` (Windows double-click / cmd)
     - `demo_app.py` (cross-platform start / stop / status / serve controller)
     - Plus in-browser "Shut Down Server" button (`POST /api/shutdown`).
"""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple
import zipfile

from .config import (
    DEPLOYMENT_INTERIM_ROOT,
    RAW_CUSTOMERS_PATH,
    RAW_ITEMS_PATH,
    RELEASE_ROOT,
)

DEFAULT_STANDALONE_ZIP_PATH = Path("dist/b2b_recommender_standalone_demo.zip")
DEFAULT_ROOT_DIR_NAME = "b2b-recommender-demo"
DEFAULT_VAL_CKPT_DIR = Path(
    "checkpoints/v2_full/neg_dates_w2_2mem_neg50_mh_rcr_muon_ep7_all_muon_span_esmm-seed42"
)

RUNTIME_REQUIREMENTS_TXT = """# Minimal runtime dependencies for B2B Product Demand & Replenishment Standalone Demo
torch>=2.2
numpy>=1.26
pandas>=2.1
pyarrow>=14.0
scipy>=1.11
scikit-learn>=1.3
tqdm>=4.66
"""

DEMO_APP_PY = r'''#!/usr/bin/env python3
"""Cross-platform launcher & shutdown controller for the standalone B2B Recommender Demo.

Usage:
    python3 demo_app.py start [--port 8780] [--device cpu] [--selection ndcg] [--no-browser] [--fg]
    python3 demo_app.py stop  [--port 8780]
    python3 demo_app.py status [--port 8780]
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any, Dict, Optional, Tuple
import webbrowser

ROOT_DIR = Path(__file__).resolve().parent
PID_FILE = ROOT_DIR / ".demo_server.pid"
LOG_FILE = ROOT_DIR / "demo_server.log"
VENV_DIR = ROOT_DIR / ".venv"
REQ_FILE = ROOT_DIR / "requirements.txt"


def _venv_python() -> Path:
    if os.name == "nt":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def _http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    body: Optional[bytes] = None,
    timeout: float = 3.0,
) -> Tuple[int, Optional[Dict[str, Any]]]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        headers = {"Content-Type": "application/json"} if body is not None else {}
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        data = None
        if raw:
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception:
                data = None
        return int(resp.status), data
    except Exception:
        return 0, None
    finally:
        conn.close()


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        res = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}"],
            capture_output=True,
            text=True,
            check=False,
        )
        return str(pid) in res.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _read_pid_info() -> Optional[Dict[str, Any]]:
    if not PID_FILE.is_file():
        return None
    try:
        return json.loads(PID_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None


def _ensure_python(explicit_python: Optional[str]) -> Path:
    if explicit_python:
        # IMPORTANT: Do NOT call `.resolve()` on a virtualenv Python symlink (breaks pyvenv.cfg detection!)
        p = Path(os.path.abspath(os.path.expanduser(explicit_python)))
        if not p.is_file():
            raise FileNotFoundError(f"Specified Python interpreter not found: {p}")
        return p
    env_py = os.environ.get("DEMO_PYTHON", "").strip()
    if env_py:
        p = Path(os.path.abspath(os.path.expanduser(env_py)))
        if p.is_file():
            return p

    vpy = _venv_python()
    if vpy.is_file():
        chk = subprocess.run(
            [str(vpy), "-c", "import torch, pandas, pyarrow, scipy, sklearn"],
            capture_output=True,
            check=False,
        )
        if chk.returncode == 0:
            return vpy

    # Check if current interpreter already has all dependencies (fast path if user runs inside an existing venv)
    chk_sys = subprocess.run(
        [sys.executable, "-c", "import torch, pandas, pyarrow, scipy, sklearn"],
        capture_output=True,
        check=False,
    )
    if chk_sys.returncode == 0 and os.environ.get("DEMO_FORCE_VENV", "") != "1":
        return Path(sys.executable)

    print("[demo-app] First-time setup: creating isolated .venv and installing runtime dependencies...", flush=True)
    if not vpy.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)], check=True)
    subprocess.run([str(vpy), "-m", "pip", "install", "--upgrade", "pip"], check=False)
    subprocess.run([str(vpy), "-m", "pip", "install", "-r", str(REQ_FILE)], check=True)
    return vpy


def _build_server_cmd(py_exe: Path, args: argparse.Namespace) -> list[str]:
    cmd = [
        str(py_exe),
        "-u",
        str(ROOT_DIR / "demo_server.py"),
        "--host",
        str(args.host),
        "--port",
        str(args.port),
        "--device",
        str(args.device),
        "--allow-web-shutdown",
        "--val-checkpoint-kind",
        str(args.val_checkpoint_kind),
    ]
    if args.selection:
        cmd.extend(["--selection", str(args.selection)])
    if args.no_validation_tab:
        cmd.append("--no-validation-tab")
    return cmd


def cmd_start(args: argparse.Namespace) -> int:
    os.chdir(ROOT_DIR)
    url = f"http://{args.host}:{args.port}/"

    # Check if already running and healthy on this port
    status, health = _http_request(args.host, args.port, "GET", "/health", timeout=2.0)
    if status == 200 and health:
        print(
            f"[demo-app] Server is already running at {url} "
            f"(release={health.get('release_id')}, selection={health.get('selection')}, "
            f"val_cases={health.get('validation_cases', 0):,}).",
            flush=True,
        )
        if not args.no_browser:
            webbrowser.open(url)
        return 0

    py_exe = _ensure_python(args.python)
    cmd = _build_server_cmd(py_exe, args)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT_DIR) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    if args.fg:
        print(f"[demo-app] Starting server in foreground at {url} (Ctrl+C to stop)...", flush=True)
        proc = subprocess.Popen(cmd, cwd=str(ROOT_DIR), env=env)
        try:
            return int(proc.wait())
        except KeyboardInterrupt:
            print("\n[demo-app] Stopping server...", flush=True)
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
            return 0

    print(f"[demo-app] Launching B2B Recommender Demo at {url}...", flush=True)
    print(f"[demo-app] Loading Production 100%-data model + Train-Split Validation model (~60-90s on CPU)...", flush=True)
    print(f"[demo-app] Live log: {LOG_FILE}", flush=True)

    log_fp = LOG_FILE.open("w", encoding="utf-8")
    popen_kwargs: Dict[str, Any] = {
        "cwd": str(ROOT_DIR),
        "env": env,
        "stdout": log_fp,
        "stderr": subprocess.STDOUT,
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kwargs)
    log_fp.close()

    PID_FILE.write_text(
        json.dumps(
            {
                "pid": proc.pid,
                "host": args.host,
                "port": int(args.port),
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    t0 = time.perf_counter()
    deadline = t0 + float(args.startup_timeout)
    last_dot = t0
    while time.perf_counter() < deadline:
        rc = proc.poll()
        if rc is not None:
            print(f"\n[demo-app] ERROR: Server exited early with code {rc}. Last log lines:", flush=True)
            if LOG_FILE.is_file():
                lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
                for ln in lines[-30:]:
                    print("  " + ln, flush=True)
            PID_FILE.unlink(missing_ok=True)
            return 1

        st, health = _http_request(args.host, args.port, "GET", "/health", timeout=2.0)
        if st == 200 and health:
            elapsed = time.perf_counter() - t0
            print(f"\n[demo-app] READY in {elapsed:.1f}s!", flush=True)
            print(f"  URL:               {url}", flush=True)
            print(f"  Production Model:  {health.get('release_id')} [{health.get('selection')}, ep {health.get('epoch')}] ({health.get('num_base_names', 0):,} formulations)", flush=True)
            if health.get("validation_attached"):
                print(f"  Validation Model:  Train-Split T2-1 -> Val Split ({health.get('validation_cases', 0):,} baskets)", flush=True)
            print(f"  PID:               {proc.pid}", flush=True)
            print("  To stop:           Click 'Shut Down Server' in the browser, or run stop_demo.command / ./stop_demo.sh / stop_demo.bat", flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            return 0

        if time.perf_counter() - last_dot >= 5.0:
            print(f"  ... still initializing ({int(time.perf_counter() - t0)}s elapsed)", flush=True)
            last_dot = time.perf_counter()
        time.sleep(1.5)

    print(f"\n[demo-app] Timed out waiting for {url} after {args.startup_timeout}s. Check {LOG_FILE}.", flush=True)
    return 1


def cmd_stop(args: argparse.Namespace) -> int:
    os.chdir(ROOT_DIR)
    info = _read_pid_info()
    host = (info or {}).get("host", args.host)
    port = int(args.port if args.port_explicit else (info or {}).get("port", args.port))
    pid = int((info or {}).get("pid", 0))

    # 1. Try graceful HTTP shutdown first
    st, _ = _http_request(host, port, "POST", "/api/shutdown", body=b"{}", timeout=4.0)
    if st == 200:
        print(f"[demo-app] Sent graceful shutdown signal to http://{host}:{port}/api/shutdown...", flush=True)
        for _ in range(30):
            if pid > 0 and not _pid_alive(pid):
                break
            st_chk, _ = _http_request(host, port, "GET", "/health", timeout=0.8)
            if st_chk == 0 and (pid <= 0 or not _pid_alive(pid)):
                break
            time.sleep(0.25)

    # 2. Fallback to OS signal if PID is still alive
    if pid > 0 and _pid_alive(pid):
        print(f"[demo-app] Stopping process PID {pid}...", flush=True)
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, check=False)
            else:
                os.kill(pid, signal.SIGTERM)
                for _ in range(20):
                    if not _pid_alive(pid):
                        break
                    time.sleep(0.25)
                if _pid_alive(pid):
                    os.kill(pid, signal.SIGKILL)
        except OSError:
            pass

    PID_FILE.unlink(missing_ok=True)
    st_final, _ = _http_request(host, port, "GET", "/health", timeout=1.0)
    if st_final == 200:
        print(f"[demo-app] Warning: something is still listening on http://{host}:{port}/ (not started by this folder).", flush=True)
        return 1
    print("[demo-app] Demo server stopped cleanly.", flush=True)
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    info = _read_pid_info()
    host = (info or {}).get("host", args.host)
    port = int(args.port if args.port_explicit else (info or {}).get("port", args.port))
    pid = int((info or {}).get("pid", 0))
    st, health = _http_request(host, port, "GET", "/health", timeout=2.0)
    payload = {
        "running": st == 200,
        "url": f"http://{host}:{port}/",
        "pid": pid if (pid > 0 and _pid_alive(pid)) else None,
        "health": health,
    }
    print(json.dumps(payload, indent=2))
    return 0 if st == 200 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone B2B Recommender Demo launcher & shutdown controller.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_start = sub.add_parser("start", help="Launch the standalone demo server and open the browser.")
    p_start.add_argument("--host", type=str, default="127.0.0.1")
    p_start.add_argument("--port", type=int, default=8780)
    p_start.add_argument("--device", type=str, default="cpu", choices=("cpu", "mps", "cuda"))
    p_start.add_argument("--selection", type=str, default=None, choices=("ndcg", "discovery", "calibrated"))
    p_start.add_argument("--val-checkpoint-kind", type=str, default="ndcg", choices=("ndcg", "discovery"))
    p_start.add_argument("--no-validation-tab", action="store_true")
    p_start.add_argument("--no-browser", action="store_true", help="Do not auto-open the web browser.")
    p_start.add_argument("--fg", action="store_true", help="Run in foreground instead of background daemon.")
    p_start.add_argument("--python", type=str, default=None, help="Optional explicit Python interpreter path.")
    p_start.add_argument("--startup-timeout", type=float, default=240.0)

    p_stop = sub.add_parser("stop", help="Gracefully shut down the running demo server.")
    p_stop.add_argument("--host", type=str, default="127.0.0.1")
    p_stop.add_argument("--port", type=int, default=8780)

    p_stat = sub.add_parser("status", help="Check whether the demo server is currently running.")
    p_stat.add_argument("--host", type=str, default="127.0.0.1")
    p_stat.add_argument("--port", type=int, default=8780)

    args = parser.parse_args()
    args.port_explicit = "--port" in sys.argv
    if args.cmd == "start":
        return cmd_start(args)
    if args.cmd == "stop":
        return cmd_stop(args)
    if args.cmd == "status":
        return cmd_status(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''

DEMO_SERVER_PY = r'''#!/usr/bin/env python3
"""Minimal demo-only HTTP server entrypoint (loads Production + Train-Split Validation models, zero training scripts)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from recommender.deployment_training.live_inference import (  # noqa: E402
    DeploymentLiveInferenceEngine,
    create_deployment_server,
    load_default_train_split_validation_engine,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone B2B Recommender Demo HTTP Server.")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--device", type=str, default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--selection", type=str, default=None, choices=("ndcg", "discovery", "calibrated"))
    parser.add_argument("--val-checkpoint-kind", type=str, default="ndcg", choices=("ndcg", "discovery"))
    parser.add_argument("--no-validation-tab", action="store_true")
    parser.add_argument("--allow-web-shutdown", action="store_true")
    args = parser.parse_args()

    engine = DeploymentLiveInferenceEngine(
        selection=args.selection,
        device=args.device,
        verify_checksums=True,
        lazy_text_encoder=False,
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
        f"[demo-server] Running at http://{args.host}:{args.port} "
        f"(release={engine.release_id}, selection={engine.active_selection}{val_note}, Ctrl+C to stop)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[demo-server] Stopped.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

START_SH = """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec python3 demo_app.py start "$@"
"""

STOP_SH = """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec python3 demo_app.py stop "$@"
"""

START_COMMAND = """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 demo_app.py start "$@"
echo ""
echo "Demo is running in the background. You can close this Terminal window."
echo "To shut down later: click 'Shut Down Server' in the browser, or double-click stop_demo.command."
"""

STOP_COMMAND = """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 demo_app.py stop "$@"
echo ""
read -n 1 -s -r -p "Press any key to close this window..." || true
echo ""
"""

START_BAT = """@echo off
cd /d "%~dp0"
python demo_app.py start %*
if errorlevel 1 (
  echo.
  echo Failed to start demo. Ensure Python 3.10+ is installed and on PATH.
  pause
)
"""

STOP_BAT = """@echo off
cd /d "%~dp0"
python demo_app.py stop %*
pause
"""

README_MD = """# B2B Product Demand & Replenishment Engine — Standalone Demo

Self-contained interactive web demo & documentation package bundling **only** the minimal demo runtime, **both** trained T2-1 5-Span ESMM model versions, and complete technical documentation (no training/research project bloat):

1. **Production Model (`release/v2_full_202612/`)** — trained on **100% of paid sales** (`2023-01-03 .. 2026-11-20`, `cutoff < 2026-11-21`, `1,231` formulations, `1,781` SKUs, `43,830` searchable companies). Includes all three sealed checkpoints (`ndcg` ep 4, `discovery` ep 2, `calibrated` ep 1) switchable live from the top bar.
   - **Tab 1 — Live Inference:** Pick any of the 43,830 companies and any as-of date to score all 1,231 formulations across 5 horizons (`1d`, `1-7d`, `8-16d`, `17-30d`, `31-60d`) with pack-SKU resolution.
   - **Tab 2 — Buy Now Radar (All Users):** Runs the separated `esmm_order_gate_head` (`forward_order_gate_only`, `< 1e-5` parity with full model) across all active or ERP buyers to rank who is most likely to order now. Click **Products** on any buyer to jump into their full 1,231-product view.
2. **Train-Split Validation Model (`checkpoints/v2_full/...`)** — trained strictly on **Train (`< 2026-02-01`)** and evaluated strictly out-of-time on **Val Split (`2026-02-02 .. 2026-06-30`, `16,623` baskets, `1,141` formulations; held-out Test `>= 2026-07-01` untouched)**.
   - **Tab 3 — Historical Validation (Train -> Val Split):**
     - **Basket Ranking Validation (`16,623` Val Baskets):** Full Val benchmark summary (`Recall@10 82.09%`, `NDCG@10 0.6561`, `Pure Unseen@10 47.9%`, `Order Gate ROC-AUC 0.8803`) + live case-by-case ground-truth basket inspector.
     - **`p_purchase` Buy-Now Backtest (Val Dates):** Pick any validation date (`2026-02-02 .. 2026-06-30`), score all active buyers with the Train-Split model, verify against actual `BOUGHT 1D` / `BOUGHT 1-7D` outcomes with live ROC-AUC & Top-K hit counts, and jump directly into any buyer's actual validation basket.
3. **Included Documentation & Interactive 3D Architecture (`docs/`):**
   - **`docs/architecture_3d.html`** — Interactive 3D architecture viewer with per-module tech stack tags (also accessible via the **3D Architecture** button in the web demo top bar, or open directly in any browser offline!).
   - **`docs/architecture_3d.svg`** — Crisp 5-stage 3D vector architecture diagram with embedded technology stack badges and fast-path highlighting.
   - **`docs/TECHNICAL_ARCHITECTURE.md`** — Full technical specification (feature schemas, v5 Log-Normal replenishment equations, exact 1.40M param breakdown, ESMM factorization, benchmarks, REST API).
   - **`docs/PROJECT_EVOLUTION.md`** — Complete Phase 0 → Phase 9 engineering evolution, verified benchmark progression (`17.88% → 82.26%` Recall@10, `0.8803` Order Gate AUC, `87×` Buy-Now neural speedup), and technology stack rationale.
   - **`docs/PROJECT_OVERVIEW.md`** — High-level executive & engineering summary.

---

## Quick Start (Requires Python 3.10+)

On first launch, the launcher automatically creates a local `.venv` and installs `requirements.txt` if needed (takes ~1-2 min once), loads both models (~60-90s on CPU), and opens `http://127.0.0.1:8780/` in your browser.

### macOS (Finder — Double-Click)
- **Start:** Double-click **`start_demo.command`**
- **Stop:** Click **Shut Down Server** in the browser top-right, *or* double-click **`stop_demo.command`**

### macOS / Linux (Terminal)
```bash
./start_demo.sh
# ... opens http://127.0.0.1:8780/ automatically
./stop_demo.sh
```

### Windows
- **Start:** Double-click **`start_demo.bat`** (or run `python demo_app.py start`)
- **Stop:** Click **Shut Down Server** in the browser top-right, *or* double-click **`stop_demo.bat`**

### Useful Options
```bash
./start_demo.sh --port 8790                 # Use a custom port
./start_demo.sh --device mps                # Use Apple Silicon GPU (or --device cuda)
./start_demo.sh --selection discovery       # Start with Production Discovery ep 2 checkpoint
./start_demo.sh --fg                        # Run in foreground (Ctrl+C to stop)
python3 demo_app.py status                  # Check running status & health JSON
```
"""


def _add_bytes_to_zip(
    zf: zipfile.ZipFile,
    arcname: str,
    data: bytes,
    *,
    executable: bool = False,
    compress_type: int = zipfile.ZIP_DEFLATED,
) -> None:
    zi = zipfile.ZipInfo(arcname)
    zi.date_time = datetime.now().timetuple()[:6]
    zi.compress_type = compress_type
    zi.create_system = 3  # Unix permissions preserved on macOS/Linux
    zi.external_attr = ((0o100755 if executable else 0o100644) << 16)
    zf.writestr(zi, data, compress_type=compress_type)


def _add_file_to_zip(
    zf: zipfile.ZipFile,
    src_path: Path,
    arcname: str,
    *,
    compress_type: int = zipfile.ZIP_DEFLATED,
) -> int:
    if not src_path.is_file():
        raise FileNotFoundError(f"Required standalone demo file missing: {src_path}")
    zf.write(src_path, arcname=arcname, compress_type=compress_type)
    return int(src_path.stat().st_size)


def _collect_demo_runtime_python_files(root: Path) -> Tuple[List[Tuple[Path, str]], List[str]]:
    """Trace strictly the Python modules required at demo runtime (zero training/CLI/experiment runners).

    Returns `(real_module_pairs, package_init_stub_relpaths)` where every touched `recommender/...` package
    gets a clean minimal empty `__init__.py` stub so barrel re-exports never pull in unused training code.
    """
    all_py: Set[str] = {
        p.relative_to(root).as_posix()
        for p in (root / "recommender").rglob("*.py")
        if "__pycache__" not in p.parts
    }

    def _resolve_mod(cur_file: str, mod: str, level: int) -> List[str]:
        cur_parts = cur_file.split("/")[:-1]
        if level > 0:
            base = cur_parts[: len(cur_parts) - (level - 1)]
            parts = base + (mod.split(".") if mod else [])
        else:
            parts = mod.split(".")
        cand = "/".join(parts) + ".py"
        return [cand] if cand in all_py else []

    def _is_main_guard(node: ast.AST) -> bool:
        return (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
        )

    seeds = [
        "recommender/deployment_training/live_inference.py",
        "recommender/deployment_training/dashboard_html.py",
        "recommender/experiments/v2_full/demo_engine.py",
    ]
    visited: Set[str] = set()
    queue: List[str] = list(seeds)
    while queue:
        f = queue.pop(0)
        if f in visited or f not in all_py:
            continue
        visited.add(f)
        tree = ast.parse((root / f).read_text(encoding="utf-8"))
        # For live_inference, demo_engine, and wave2b_models also include local function-level imports
        walk_full = f in (
            "recommender/deployment_training/live_inference.py",
            "recommender/experiments/v2_full/demo_engine.py",
            "recommender/experiments/v2_full/wave2b_models.py",
        )
        top_nodes = list(ast.walk(tree)) if walk_full else tree.body
        for node in top_nodes:
            if not walk_full and _is_main_guard(node):
                continue
            sub_nodes = (
                [node]
                if walk_full
                else (list(ast.walk(node)) if isinstance(node, (ast.If, ast.Try, ast.Import, ast.ImportFrom)) else [])
            )
            for sn in sub_nodes:
                targets: List[str] = []
                if isinstance(sn, ast.Import):
                    for alias in sn.names:
                        targets.extend(_resolve_mod(f, alias.name, 0))
                elif isinstance(sn, ast.ImportFrom):
                    mod = sn.module or ""
                    targets.extend(_resolve_mod(f, mod, sn.level))
                    for alias in sn.names:
                        sub = f"{mod}.{alias.name}" if mod else alias.name
                        targets.extend(_resolve_mod(f, sub, sn.level))
                for t in targets:
                    if t not in visited and not t.endswith("/__init__.py"):
                        queue.append(t)

    # Collect minimal empty __init__.py stubs for every parent package of visited modules
    init_stubs: Set[str] = set()
    for rel in visited:
        parts = rel.split("/")
        for i in range(1, len(parts)):
            init_stubs.add("/".join(parts[:i]) + "/__init__.py")

    pairs = [(root / rel, rel) for rel in sorted(visited)]
    return pairs, sorted(init_stubs)


def collect_standalone_demo_files(
    *,
    repo_root: Path = Path("."),
    release_root: Path = RELEASE_ROOT,
    val_ckpt_dir: Path = DEFAULT_VAL_CKPT_DIR,
    include_validation_model: bool = True,
) -> Tuple[List[Tuple[Path, str]], List[str]]:
    """Collect strictly the demo-runtime `(source_path, relative_bundle_path)` pairs, documentation, and package stubs."""
    root = Path(repo_root)
    files: List[Tuple[Path, str]] = []

    # 1. Production 100% Full-Data Release Bundle
    rel_root = Path(release_root)
    pointer_path = rel_root / "ACTIVE_RELEASE.json"
    if not pointer_path.is_file():
        raise FileNotFoundError(f"Missing active release pointer: {pointer_path}")
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    release_id = str(pointer["active_release_id"])
    bundle_dir = rel_root / release_id
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"Missing release bundle directory: {bundle_dir}")

    files.append((pointer_path, "release/ACTIVE_RELEASE.json"))
    for p in sorted(bundle_dir.iterdir()):
        if p.is_file() and not p.name.startswith("."):
            files.append((p, f"release/{release_id}/{p.name}"))

    # 2. Production Live Runtime Data (strictly needed; omits raw 149 MB dataset.xlsx)
    files.append((RAW_ITEMS_PATH, "data/v2_full/raw/items.csv"))
    files.append((RAW_CUSTOMERS_PATH, "data/v2_full/raw/customers.csv"))
    files.append((DEPLOYMENT_INTERIM_ROOT / "cleaned_full_purchases.csv", "data/v2_full/deployment/interim/cleaned_full_purchases.csv"))
    files.append((DEPLOYMENT_INTERIM_ROOT / "commercial_full_events.parquet", "data/v2_full/deployment/interim/commercial_full_events.parquet"))

    # 3. Train-Split -> Val-Split Validation Model & Validation Caches (strictly < 2026-07-01)
    if include_validation_model:
        from recommender.experiments.v2_full.config import (
            INTERIM_ROOT,
            PREPARED_ROOT,
            V2_FULL_REFERENCE_PATH,
        )

        vdir = Path(val_ckpt_dir)
        for fname in ("best_ndcg.pt", "best_discovery.pt", "result.json"):
            fp = vdir / fname
            if fp.is_file():
                rel_dst = f"checkpoints/v2_full/{vdir.name}/{fname}"
                files.append((fp, rel_dst))
        if not any(dst.endswith("best_ndcg.pt") or dst.endswith("best_discovery.pt") for _, dst in files):
            raise FileNotFoundError(f"No train-split T2-1 checkpoints found under {vdir}")

        files.append((V2_FULL_REFERENCE_PATH, "experiments/v2_full/v2_full_reference.json"))
        files.append((INTERIM_ROOT / "cleaned_dev_purchases.csv", "data/v2_full/interim/cleaned_dev_purchases.csv"))

        for fname in ("manifest.json", "shared_meta.pt", "val_meta.pt", "val_cand_38.npy"):
            fp = PREPARED_ROOT / fname
            if fp.is_file():
                files.append((fp, f"data/v2_full/interim/prepared_v2_full/{fname}"))

        extra_manifests = sorted(
            (PREPARED_ROOT / "extra_cand_5").glob("*/extra_cand_5_manifest.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not extra_manifests:
            raise FileNotFoundError(f"Missing extra_cand_5 manifest under {PREPARED_ROOT / 'extra_cand_5'}")
        em_path = extra_manifests[0]
        va_extra_path = em_path.parent / "val_extra_cand_5.npy"
        if not va_extra_path.is_file():
            raise FileNotFoundError(f"Missing {va_extra_path}")
        em_rel_dir = f"data/v2_full/interim/prepared_v2_full/extra_cand_5/{em_path.parent.name}"
        files.append((em_path, f"{em_rel_dir}/extra_cand_5_manifest.json"))
        files.append((va_extra_path, f"{em_rel_dir}/val_extra_cand_5.npy"))

    # 4. Minimal Runtime Config & ALL Presentation Documentation
    scope_toml = root / "configs" / "product_scope.toml"
    if scope_toml.is_file():
        files.append((scope_toml, "configs/product_scope.toml"))

    docs_dir = root / "docs"
    if docs_dir.is_dir():
        for p in sorted(docs_dir.iterdir()):
            if p.is_file() and not p.name.startswith("."):
                files.append((p, f"docs/{p.name}"))
    repo_readme = root / "README.md"
    if repo_readme.is_file():
        files.append((repo_readme, "docs/PROJECT_OVERVIEW.md"))

    # 5. Strictly runtime-only `recommender/` Python modules (zero training/CLI/experiment runners)
    py_pairs, init_stubs = _collect_demo_runtime_python_files(root)
    files.extend(py_pairs)

    return files, init_stubs


def build_standalone_demo_zip(
    *,
    output_zip: Path = DEFAULT_STANDALONE_ZIP_PATH,
    root_dir_name: str = DEFAULT_ROOT_DIR_NAME,
    repo_root: Path = Path("."),
    release_root: Path = RELEASE_ROOT,
    val_ckpt_dir: Path = DEFAULT_VAL_CKPT_DIR,
    include_validation_model: bool = True,
    compresslevel: int = 6,
) -> Dict[str, Any]:
    """Build the self-contained standalone demo ZIP containing strictly demo runtime, both models, launchers, and all docs."""
    out_path = Path(output_zip)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".zip.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    file_pairs, init_stubs = collect_standalone_demo_files(
        repo_root=repo_root,
        release_root=release_root,
        val_ckpt_dir=val_ckpt_dir,
        include_validation_model=include_validation_model,
    )

    total_raw_bytes = 0
    prefix = root_dir_name.strip("/")
    manifest_entries: List[Dict[str, Any]] = []

    with zipfile.ZipFile(
        tmp_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=int(compresslevel),
        allowZip64=True,
    ) as zf:
        # Launcher scripts, minimal server & docs
        _add_bytes_to_zip(zf, f"{prefix}/demo_app.py", DEMO_APP_PY.encode("utf-8"), executable=True)
        _add_bytes_to_zip(zf, f"{prefix}/demo_server.py", DEMO_SERVER_PY.encode("utf-8"), executable=True)
        _add_bytes_to_zip(zf, f"{prefix}/start_demo.sh", START_SH.encode("utf-8"), executable=True)
        _add_bytes_to_zip(zf, f"{prefix}/stop_demo.sh", STOP_SH.encode("utf-8"), executable=True)
        _add_bytes_to_zip(zf, f"{prefix}/start_demo.command", START_COMMAND.encode("utf-8"), executable=True)
        _add_bytes_to_zip(zf, f"{prefix}/stop_demo.command", STOP_COMMAND.encode("utf-8"), executable=True)
        _add_bytes_to_zip(zf, f"{prefix}/start_demo.bat", START_BAT.replace("\n", "\r\n").encode("utf-8"), executable=False)
        _add_bytes_to_zip(zf, f"{prefix}/stop_demo.bat", STOP_BAT.replace("\n", "\r\n").encode("utf-8"), executable=False)
        _add_bytes_to_zip(zf, f"{prefix}/requirements.txt", RUNTIME_REQUIREMENTS_TXT.encode("utf-8"), executable=False)
        _add_bytes_to_zip(zf, f"{prefix}/README.md", README_MD.encode("utf-8"), executable=False)

        # Minimal empty __init__.py stubs (avoids pulling in training/experiment barrel re-exports)
        stub_bytes = b'"""Minimal standalone demo package marker."""\n'
        for init_rel in init_stubs:
            _add_bytes_to_zip(zf, f"{prefix}/{init_rel}", stub_bytes, executable=False)

        for idx, (src, rel_dst) in enumerate(file_pairs, 1):
            raw_b = _add_file_to_zip(zf, src, f"{prefix}/{rel_dst}")
            total_raw_bytes += raw_b
            manifest_entries.append({"path": rel_dst, "bytes": raw_b})
            if raw_b >= 20_000_000:
                print(
                    f"[package-demo] Packed ({idx}/{len(file_pairs)}) {rel_dst} ({raw_b / 1e6:.1f} MB uncompressed)",
                    flush=True,
                )

        total_files = len(manifest_entries) + len(init_stubs) + 11
        bundle_manifest = {
            "bundle_name": prefix,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "demo_only_runtime": True,
            "models_included": {
                "production_full_data": True,
                "train_split_validation": bool(include_validation_model),
            },
            "runtime_python_modules": sum(1 for _, dst in file_pairs if dst.startswith("recommender/")),
            "file_count": total_files,
            "uncompressed_data_and_code_bytes": total_raw_bytes,
            "files": manifest_entries,
        }
        _add_bytes_to_zip(
            zf,
            f"{prefix}/DEMO_BUNDLE_MANIFEST.json",
            json.dumps(bundle_manifest, indent=2).encode("utf-8"),
        )

    tmp_path.replace(out_path)
    zip_bytes = int(out_path.stat().st_size)
    summary = {
        "output_zip": str(out_path),
        "root_dir_name": prefix,
        "demo_only_runtime": True,
        "models_included": {
            "production_full_data": True,
            "train_split_validation": bool(include_validation_model),
        },
        "runtime_python_modules": sum(1 for _, dst in file_pairs if dst.startswith("recommender/")),
        "file_count": total_files,
        "uncompressed_mb": round(total_raw_bytes / (1024.0 * 1024.0), 1),
        "compressed_zip_mb": round(zip_bytes / (1024.0 * 1024.0), 1),
        "compression_ratio": round(total_raw_bytes / max(1, zip_bytes), 2),
    }
    return summary


__all__ = [
    "DEFAULT_ROOT_DIR_NAME",
    "DEFAULT_STANDALONE_ZIP_PATH",
    "DEFAULT_VAL_CKPT_DIR",
    "build_standalone_demo_zip",
    "collect_standalone_demo_files",
]
