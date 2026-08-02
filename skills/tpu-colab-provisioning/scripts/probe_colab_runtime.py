# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Report what a Colab TPU runtime actually provides.

Colab publishes Python/JAX/PyTorch versions for its runtimes but does not document
whether torch_xla or tpu-info are preinstalled, and the accelerator you receive varies
with availability and tier. Run this at the start of a session and branch on the result
instead of hardcoding assumptions.

Intended to be shipped to a runtime and executed there:

    colab exec -s work --timeout 300 -f probe_colab_runtime.py

Unlike the local environment probes in this repository, this one *does* initialize the
accelerator -- that is the point, and on a fresh Colab runtime nothing else holds it.
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import sys


def find(name: str) -> bool:
    """Locate a module without executing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def dist_version(name: str) -> str:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:
        return "unknown"


def probe_jax() -> dict[str, object]:
    if not find("jax"):
        return {"available": False, "hint": 'pip install "jax[tpu]"'}
    try:
        import jax
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    info: dict[str, object] = {"available": True, "version": jax.__version__}
    try:
        devices = jax.devices()
        info["device_count"] = len(devices)
        info["platform"] = devices[0].platform if devices else None
        info["device_kind"] = devices[0].device_kind if devices else None
        info["is_tpu"] = bool(devices) and devices[0].platform == "tpu"
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        info["is_tpu"] = False
    return info


def probe_pallas() -> dict[str, object]:
    if not find("jax"):
        return {"available": False}
    try:
        from jax.experimental import pallas as pl  # noqa: F401
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}

    result: dict[str, object] = {"available": True}
    try:
        from jax.experimental.pallas import tpu as pltpu  # noqa: F401

        result["tpu_backend"] = True
        # The memory-space spelling has moved between releases; record what this
        # version actually exposes so reference pages can be checked against it.
        names = [n for n in ("ANY", "VMEM", "SMEM", "SEMAPHORE") if hasattr(pltpu, n)]
        result["pltpu_memory_spaces"] = names
        result["has_TPUMemorySpace"] = hasattr(pltpu, "TPUMemorySpace")
        result["has_emit_pipeline"] = hasattr(pltpu, "emit_pipeline")
        result["has_InterpretParams"] = hasattr(pltpu, "InterpretParams")
    except Exception as exc:
        result["tpu_backend"] = False
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def probe_torch_xla() -> dict[str, object]:
    if not find("torch_xla"):
        return {
            "available": False,
            "hint": "pip install 'torch_xla[pallas]' and export PJRT_DEVICE=TPU",
        }
    info: dict[str, object] = {
        "available": True,
        "version": dist_version("torch_xla"),
        "pjrt_device": os.environ.get("PJRT_DEVICE", "unset"),
    }
    if info["pjrt_device"] != "TPU":
        info["warning"] = "PJRT_DEVICE is not TPU; torch_xla will select CPU"
    return info


def main() -> int:
    report = {
        "python": platform.python_version(),
        "jax": probe_jax(),
        "pallas": probe_pallas(),
        "torch_xla": probe_torch_xla(),
        "torch": dist_version("torch") if find("torch") else "missing",
        "tools": {
            name: (shutil.which(name) or "not found")
            for name in ("tpu-info", "xprof")
        },
    }

    jax_info = report["jax"]
    if jax_info.get("is_tpu"):
        report["verdict"] = "tpu-ready"
    elif jax_info.get("available"):
        report["verdict"] = "no-tpu"
        report["note"] = (
            "JAX is present but reports no TPU. Accelerator availability is tier-gated; "
            "this runtime may be CPU-only."
        )
    else:
        report["verdict"] = "jax-missing"

    actions = []
    if not jax_info.get("available"):
        actions.append('pip install "jax[tpu]"')
    if not report["torch_xla"]["available"]:
        actions.append("pip install 'torch_xla[pallas]'  # only if you need the PyTorch path")
    if report["tools"]["tpu-info"] == "not found":
        actions.append("pip install tpu-info")
    if report["tools"]["xprof"] == "not found":
        actions.append("pip install xprof  # only if you intend to profile")
    if actions:
        report["suggested_installs"] = actions

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
