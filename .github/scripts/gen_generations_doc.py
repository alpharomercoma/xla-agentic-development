# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Generate the per-generation hardware table from the canonical constants.

hooks/scripts/detect-tpu.py is the single source of truth for TPU hardware figures.
This script renders it into the reference pages that agents read, so the two cannot
drift. CI runs with --check and fails if a generated page is stale.

    python3 gen_generations_doc.py            # write
    python3 gen_generations_doc.py --check    # verify, exit 1 if stale
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DETECT = ROOT / "hooks" / "scripts" / "detect-tpu.py"

TARGETS = (
    ROOT / "skills" / "tpu-env-setup" / "references" / "generations.md",
    ROOT / "skills" / "tpu-pallas-docs" / "references" / "architecture" / "tpu-generations.md",
)

HEADER = """<!-- GENERATED FILE -- DO NOT EDIT BY HAND.
     Source: hooks/scripts/detect-tpu.py
     Regenerate: python3 .github/scripts/gen_generations_doc.py -->

# TPU generations

Canonical hardware constants. Every tiling calculation, VMEM budget, and roofline
estimate in this repository reads from these figures. They are generated from
`hooks/scripts/detect-tpu.py`; edit that file, not this page.

VMEM and SMEM are **per TensorCore**. HBM figures are **per chip**. `mxu` is the edge
length of the systolic array.
"""

FOOTER = """
## Reading this table

**`suffix counts`** resolves the most expensive naming trap in TPU capacity planning:
`v4-8` and `v5p-8` mean 4 chips (the suffix counts TensorCores), while `v5litepod-8` and
`v6e-8` mean 8 chips (the suffix counts chips). Convert through chips explicitly when
comparing generations.

**`megacore`** means two TensorCores present as one logical device, so
`dimension_semantics=("parallel", "arbitrary")` can split a Pallas grid dimension across
them. Ironwood has two chiplets but exposes each as a separate device, so it is not
Megacore.

**`mxu`** jumps from 128 to 256 at v6e. Matmul shapes that were well-tiled for v5p leave
three quarters of the array idle on v6e if they are not re-tiled.

## Native vector register tiles

Independent of generation, the last two dimensions of a Pallas block map onto 2D vector
registers of these shapes. Anything else is padding.

| Element width | Tile (sublanes, lanes) |
|---|---|
| 32-bit (float32) | (8, 128) |
| 16-bit (bfloat16) | (16, 128) |
| 8-bit (int8) | (32, 128) |

## Sources

See `SOURCES.md`.
"""

COLUMNS = (
    ("generation", "generation"),
    ("tensorcores_per_chip", "TensorCores/chip"),
    ("mxu", "MXU"),
    ("mxus_per_core", "MXUs/core"),
    ("vmem_mib", "VMEM (MiB)"),
    ("cmem_mib", "CMEM (MiB)"),
    ("smem_kib", "SMEM (KiB)"),
    ("hbm_gib", "HBM (GiB)"),
    ("hbm_bw_gbps", "HBM BW (GBps)"),
    ("topology", "topology"),
    ("sparsecores_per_chip", "SparseCores/chip"),
    ("megacore", "megacore"),
    ("suffix_counts", "suffix counts"),
)


def load_detect():
    spec = importlib.util.spec_from_file_location("detect_tpu", DETECT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def render(detect) -> str:
    gens = list(detect.GENERATIONS)
    rows = ["| " + " | ".join(label for _, label in COLUMNS) + " |"]
    rows.append("|" + "|".join("---" for _ in COLUMNS) + "|")
    for gen in gens:
        spec = detect.describe(gen)
        cells = []
        for key, _ in COLUMNS:
            value = spec[key]
            if isinstance(value, bool):
                value = "yes" if value else "no"
            elif value == 0 and key == "cmem_mib":
                value = "—"
            cells.append(str(value))
        rows.append("| " + " | ".join(cells) + " |")

    aliases = "\n".join(
        f"- `{alias}` → `{target}`" for alias, target in sorted(detect.ALIASES.items())
    )
    return (
        HEADER
        + "\n"
        + "\n".join(rows)
        + "\n\n## Aliases\n\nThese names all resolve to a generation above:\n\n"
        + aliases
        + "\n"
        + FOOTER
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="verify without writing")
    args = parser.parse_args()

    content = render(load_detect())
    stale = []
    for target in TARGETS:
        if args.check:
            if not target.is_file() or target.read_text(encoding="utf-8") != content:
                stale.append(target)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            print(f"wrote {target.relative_to(ROOT)}")

    if stale:
        for target in stale:
            print(f"::error::{target.relative_to(ROOT)} is stale")
        print("::error::run: python3 .github/scripts/gen_generations_doc.py")
        return 1
    if args.check:
        print("generated hardware tables are up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
