# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Non-destructive TPU environment probe.

Reports what is installed, what hardware is present, and whether the environment is
ready — without acquiring the TPU chip lock. Initializing the JAX TPU backend would
evict any workload the user already has running, including a second agent session, so
by default this script never imports jax and never calls jax.devices().

    python3 verify_tpu_env.py                 # human-readable
    python3 verify_tpu_env.py --json          # machine-readable
    python3 verify_tpu_env.py --probe-devices # ALSO enumerate devices (takes the lock)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Reuse the canonical hardware table rather than duplicating constants.
_DETECT = Path(__file__).resolve().parents[3] / "hooks" / "scripts" / "detect-tpu.py"

PACKAGES = ("jax", "jaxlib", "libtpu", "torch_xla")
TOOLS = ("tpu-info", "xprof", "colab", "gcloud")


def load_detect():
    """Import the canonical constants module by path."""
    if not _DETECT.is_file():
        return None
    spec = importlib.util.spec_from_file_location("detect_tpu", _DETECT)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def package_versions() -> dict[str, str]:
    """Locate packages without executing them.

    find_spec() resolves a module through the import finders but does not run its
    __init__, so this stays safe for jax.
    """
    try:
        from importlib.metadata import version
    except ImportError:  # pragma: no cover
        version = None

    out: dict[str, str] = {}
    for name in PACKAGES:
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            out[name] = "missing"
            continue
        resolved = "present"
        if version is not None:
            try:
                resolved = version(name)
            except Exception:
                pass
        out[name] = resolved
    return out


def probe_devices() -> dict[str, object]:
    """Actually enumerate devices. Takes the chip lock -- opt-in only."""
    code = (
        "import json, jax;"
        "print(json.dumps({'count': jax.device_count(),"
        "'platform': jax.devices()[0].platform if jax.devices() else None,"
        "'kinds': sorted({d.device_kind for d in jax.devices()})}))"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {"error": str(exc)}
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()
        return {"error": tail[-1] if tail else f"exited {proc.returncode}"}
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"error": "could not parse device output"}


def build_report(probe: bool) -> dict[str, object]:
    detect = load_detect()
    hardware = detect.detect() if detect else {"error": "detect-tpu.py not found"}
    packages = package_versions()

    report: dict[str, object] = {
        "hardware": hardware,
        "packages": packages,
        "tools": {t: (shutil.which(t) or "not found") for t in TOOLS},
        "pjrt_device": os.environ.get("PJRT_DEVICE", "unset"),
        "python": sys.version.split()[0],
    }

    if probe:
        report["devices"] = probe_devices()

    has_hw = bool(hardware.get("has_tpu_hardware"))
    blockers = []
    if packages["jax"] == "missing":
        blockers.append('jax missing -- pip install "jax[tpu]"')
    if has_hw and packages["libtpu"] == "missing":
        blockers.append("libtpu missing -- required for the TPU backend")

    if blockers:
        report["verdict"] = "blocked"
        report["blockers"] = blockers
    elif has_hw:
        report["verdict"] = "ready"
        report["devices_visible"] = 1
    else:
        report["verdict"] = "ready-cpu-only"
        report["devices_visible"] = 0
        report["note"] = (
            "No TPU on this host. Pallas kernels can still be developed and tested "
            "under interpret=True, but no performance or MXU-rounding claim may rest "
            "on a CPU-only run."
        )

    if packages["torch_xla"] != "missing" and report["pjrt_device"] != "TPU":
        report.setdefault("warnings", []).append(
            "PJRT_DEVICE is not TPU -- torch_xla will silently select CPU"
        )
    return report


def render(report: dict[str, object]) -> str:
    lines = [f"verdict: {report['verdict']}"]
    hw = report.get("hardware", {})
    spec = hw.get("spec") if isinstance(hw, dict) else None
    if spec:
        lines.append(
            f"chip: {spec['generation']}  "
            f"vmem={spec['vmem_mib']}MiB  mxu={spec['mxu']}x{spec['mxu']}  "
            f"hbm={spec['hbm_gib']}GiB@{spec['hbm_bw_gbps']}GBps"
        )
    elif isinstance(hw, dict) and hw.get("note"):
        lines.append(f"chip: {hw['note']}")

    pkgs = report.get("packages", {})
    lines.append(
        "packages: " + "  ".join(f"{k}={v}" for k, v in pkgs.items())
    )
    tools = report.get("tools", {})
    present = [k for k, v in tools.items() if v != "not found"]
    absent = [k for k, v in tools.items() if v == "not found"]
    lines.append(f"tools: present={present or 'none'} missing={absent or 'none'}")
    lines.append(f"PJRT_DEVICE={report.get('pjrt_device')}")

    if "devices" in report:
        lines.append(f"devices: {report['devices']}")
    for blocker in report.get("blockers", []):
        lines.append(f"BLOCKER: {blocker}")
    for warning in report.get("warnings", []):
        lines.append(f"warning: {warning}")
    if report.get("note"):
        lines.append(f"note: {report['note']}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", action="store_true", help="emit JSON")
    parser.add_argument(
        "--probe-devices",
        action="store_true",
        help="also enumerate devices; THIS TAKES THE CHIP LOCK",
    )
    args = parser.parse_args()

    report = build_report(probe=args.probe_devices)
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else render(report))
    return 0 if report["verdict"] != "blocked" else 1


if __name__ == "__main__":
    sys.exit(main())
