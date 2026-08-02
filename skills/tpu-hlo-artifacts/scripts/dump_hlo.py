# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Index an XLA dump directory, or print the command that produces one.

An `--xla_dump_to` directory holds several files per compiled module and, for anything
non-trivial, several modules. Finding the two that matter -- before and after
optimizations, for the module you care about -- is otherwise a directory-listing exercise
every time.

    python3 dump_hlo.py --index /tmp/hlo          # what is in this dump
    python3 dump_hlo.py --command model.py        # how to produce one
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

# XLA dump filenames look like:
#   module_0000.jit_train_step.before_optimizations.txt
#   module_0000.jit_train_step.sm_after_optimizations.txt
MODULE_RE = re.compile(r"^(module_\d+)\.(.+?)\.([a-z_0-9]+)\.(txt|pb|html|dot)$")

STAGE_ORDER = {
    "before_optimizations": 0,
    "after_optimizations": 1,
    "sm_after_optimizations": 2,
}


def index(directory: Path) -> int:
    if not directory.is_dir():
        raise SystemExit(f"not a directory: {directory}")

    files = sorted(directory.iterdir())
    if not files:
        raise SystemExit(f"{directory} is empty; was --xla_dump_to set?")

    modules: dict[tuple[str, str], list[tuple[str, str, Path]]] = defaultdict(list)
    other: list[Path] = []

    for path in files:
        if not path.is_file():
            continue
        match = MODULE_RE.match(path.name)
        if match:
            module_id, name, stage, ext = match.groups()
            modules[(module_id, name)].append((stage, ext, path))
        else:
            other.append(path)

    if not modules:
        print(f"{directory}: no recognizable HLO module dumps")
        for path in other[:20]:
            print(f"  {path.name}")
        return 1

    print(f"dump   : {directory}")
    print(f"modules: {len(modules)}\n")

    for (module_id, name), entries in sorted(modules.items()):
        total = sum(p.stat().st_size for _, _, p in entries)
        print(f"{module_id}  {name}   ({total / 1024:.0f} KiB across {len(entries)} files)")
        for stage, ext, path in sorted(
            entries, key=lambda e: (STAGE_ORDER.get(e[0], 99), e[0])
        ):
            marker = ""
            if stage == "before_optimizations":
                marker = "  <- what you asked for"
            elif stage.endswith("after_optimizations"):
                marker = "  <- what actually runs"
            print(f"    {stage:<28} .{ext:<5} {path.stat().st_size / 1024:>8.0f} KiB{marker}")
        print()

    text_dumps = [
        p
        for entries in modules.values()
        for stage, ext, p in entries
        if ext == "txt" and stage.endswith("after_optimizations")
    ]
    if text_dumps:
        print("Compare a pair with:")
        print("  python3 hlo_diff.py <before.txt> <after.txt>")
        print("\nOr census a single module with:")
        print(f"  python3 hlo_diff.py {text_dumps[0]}")
    if other:
        print(f"\n{len(other)} other file(s): {', '.join(p.name for p in other[:5])}")
    return 0


def command(script: str) -> int:
    print("Text dump, the usual starting point:\n")
    print(f'  XLA_FLAGS="--xla_dump_to=/tmp/hlo --xla_dump_hlo_as_text" python3 {script}\n')
    print("Add the interactive fusion graph:\n")
    print(
        f'  XLA_FLAGS="--xla_dump_to=/tmp/hlo --xla_dump_hlo_as_text '
        f'--xla_dump_hlo_as_html" python3 {script}\n'
    )
    print("Find which compiler pass changed something:\n")
    print(
        f'  XLA_FLAGS="--xla_dump_to=/tmp/hlo --xla_dump_hlo_pass_re=.*fusion.*" '
        f"python3 {script}\n"
    )
    print("Then index the result:\n")
    print("  python3 dump_hlo.py --index /tmp/hlo\n")
    print(
        "These are XLA-level flags and behave identically under JAX and PyTorch/XLA.\n"
        "For static FLOP and byte counts without running anything, prefer\n"
        "jax.jit(f).trace(x).lower().compile().cost_analysis()."
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--index", type=Path, metavar="DIR", help="index a dump directory")
    group.add_argument("--command", metavar="SCRIPT", help="print the dump command")
    args = parser.parse_args()

    return index(args.index) if args.index else command(args.command)


if __name__ == "__main__":
    sys.exit(main())
