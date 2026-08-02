# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Canonical TPU hardware constants, keyed by chip generation.

This module is the single source of truth for per-generation figures. Every tiling
calculation, VMEM budget, and roofline estimate in this repository reads from here.
The generations table in skills/tpu-pallas-docs/references/architecture/tpu-generations.md
is checked against it in CI, so update this file and let the docs follow.

Deliberately imports nothing outside the standard library, and never imports jax.
Initializing the JAX TPU backend acquires the libtpu chip lock, which would break any
workload the user already has running -- including a second agent session.

Usage:
    python3 detect-tpu.py                 # detect from the local machine
    python3 detect-tpu.py --chip v6e      # look up a known generation
    python3 detect-tpu.py --list          # dump the whole table
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import shutil
import subprocess
import sys

# Per-generation constants.
#
# vmem_mib / smem_kib are per TensorCore. mxu is the systolic array edge length.
# hbm_gib and hbm_bw_gbps are per chip. Sources are recorded in
# skills/tpu-pallas-docs/references/architecture/SOURCES.md -- do not add a figure
# here without a citation there.
GENERATIONS: dict[str, dict[str, object]] = {
    "v4": {
        "tensorcores_per_chip": 2,
        "mxu": 128,
        "mxus_per_core": 4,
        "vmem_mib": 16,
        "cmem_mib": 128,
        "smem_kib": 1024,
        "hbm_gib": 32,
        "hbm_bw_gbps": 1200,
        "topology": "3D torus",
        "sparsecores_per_chip": 0,
        "megacore": True,
        "suffix_counts": "tensorcores",
    },
    "v5e": {
        "tensorcores_per_chip": 1,
        "mxu": 128,
        "mxus_per_core": 4,
        "vmem_mib": 128,
        "cmem_mib": 0,
        "smem_kib": 1024,
        "hbm_gib": 16,
        "hbm_bw_gbps": 800,
        "topology": "2D torus",
        "sparsecores_per_chip": 0,
        "megacore": False,
        "suffix_counts": "chips",
    },
    "v5p": {
        "tensorcores_per_chip": 2,
        "mxu": 128,
        "mxus_per_core": 4,
        "vmem_mib": 64,
        "cmem_mib": 0,
        "smem_kib": 1024,
        "hbm_gib": 95,
        "hbm_bw_gbps": 2765,
        "topology": "3D torus",
        "sparsecores_per_chip": 4,
        "megacore": True,
        "suffix_counts": "tensorcores",
    },
    "v6e": {
        "tensorcores_per_chip": 1,
        "mxu": 256,
        "mxus_per_core": 2,
        "vmem_mib": 128,
        "cmem_mib": 0,
        "smem_kib": 1024,
        "hbm_gib": 32,
        "hbm_bw_gbps": 1638,
        "topology": "2D torus",
        "sparsecores_per_chip": 2,
        "megacore": False,
        "suffix_counts": "chips",
    },
    "tpu7x": {
        "tensorcores_per_chip": 2,
        "mxu": 256,
        "mxus_per_core": 2,
        "vmem_mib": 64,
        "cmem_mib": 0,
        "smem_kib": 1024,
        "hbm_gib": 192,
        "hbm_bw_gbps": 7380,
        "topology": "3D torus",
        "sparsecores_per_chip": 4,
        "megacore": False,
        "suffix_counts": "chips",
    },
}

ALIASES = {
    "v5litepod": "v5e",
    "v5lite": "v5e",
    "trillium": "v6e",
    "ironwood": "tpu7x",
    "v7x": "tpu7x",
    "v7": "tpu7x",
}

# Native vector register tile shapes, (sublanes, lanes), by element width in bits.
# The last two dimensions of a Pallas block map onto these; everything else is padding.
REGISTER_TILES = {32: (8, 128), 16: (16, 128), 8: (32, 128)}


def normalize(chip: str) -> str | None:
    """Map a user- or tool-supplied chip string onto a GENERATIONS key."""
    if not chip:
        return None
    c = chip.strip().lower().replace("_", "-")
    # Strip a trailing slice-size suffix, which is always hyphen-separated:
    # v6e-8 -> v6e, v5litepod-16 -> v5litepod. The hyphen is required, or "v4"
    # would lose its own digit and become "v".
    c = re.sub(r"-\d+$", "", c)
    c = c.rstrip("-")
    if c in GENERATIONS:
        return c
    if c in ALIASES:
        return ALIASES[c]
    for alias, target in ALIASES.items():
        if c.startswith(alias):
            return target
    for gen in GENERATIONS:
        if c.startswith(gen):
            return gen
    return None


def device_nodes() -> list[str]:
    """TPU device nodes present on this host. Does not open or lock them."""
    return sorted(glob.glob("/dev/accel*") + glob.glob("/dev/vfio/vfio"))


def query_tpu_info(timeout: float = 5.0) -> tuple[str | None, str | None]:
    """Ask `tpu-info` what chip is present.

    Returns (chip_string, error). Never raises: absence of tpu-info is a normal
    state on a laptop, not a failure.
    """
    if shutil.which("tpu-info") is None:
        return None, "tpu-info not on PATH"
    try:
        proc = subprocess.run(
            ["tpu-info"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, f"tpu-info timed out after {timeout}s"
    except OSError as exc:
        return None, f"tpu-info failed: {exc}"

    blob = proc.stdout + proc.stderr
    match = re.search(r"\b(tpu7x|v[0-9]+[a-z]*)\b", blob, re.IGNORECASE)
    if match:
        return match.group(1), None
    if proc.returncode != 0:
        first = blob.strip().splitlines()
        return None, first[0] if first else f"tpu-info exited {proc.returncode}"
    return None, "could not parse a chip generation from tpu-info output"


def describe(gen: str) -> dict[str, object]:
    """Full constants for a generation, plus derived tiling guidance."""
    spec = dict(GENERATIONS[gen])
    spec["generation"] = gen
    spec["register_tiles"] = {
        "float32": list(REGISTER_TILES[32]),
        "bfloat16": list(REGISTER_TILES[16]),
        "int8": list(REGISTER_TILES[8]),
    }
    spec["vmem_bytes"] = int(spec["vmem_mib"]) * 1024 * 1024
    return spec


def detect() -> dict[str, object]:
    """Probe this host. Always returns a dict; never raises."""
    nodes = device_nodes()
    chip, error = query_tpu_info()
    gen = normalize(chip) if chip else None

    result: dict[str, object] = {
        "device_nodes": nodes,
        "has_tpu_hardware": bool(nodes),
        "reported_chip": chip,
        "generation": gen,
    }
    if error:
        result["tpu_info_error"] = error
    if gen:
        result["spec"] = describe(gen)
    elif nodes:
        result["note"] = (
            "TPU device nodes present but the generation could not be identified; "
            "hardware constants unavailable, so do not assume tile sizes"
        )
    else:
        result["note"] = (
            "no TPU on this host; interpret-mode and CPU-backend workflows only"
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chip", help="look up a generation instead of probing")
    parser.add_argument(
        "--list", action="store_true", help="dump constants for every generation"
    )
    args = parser.parse_args()

    if args.list:
        print(json.dumps({g: describe(g) for g in GENERATIONS}, indent=2, sort_keys=True))
        return 0

    if args.chip:
        gen = normalize(args.chip)
        if gen is None:
            print(
                json.dumps(
                    {
                        "error": f"unknown chip '{args.chip}'",
                        "known": sorted(GENERATIONS) + sorted(ALIASES),
                    },
                    indent=2,
                )
            )
            return 1
        print(json.dumps(describe(gen), indent=2, sort_keys=True))
        return 0

    print(json.dumps(detect(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
