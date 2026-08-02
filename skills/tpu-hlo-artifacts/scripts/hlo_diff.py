# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Compare two HLO dumps by operation census rather than text.

A textual diff of two HLO modules is unreadable: instruction names are regenerated on
every compilation, so nearly every line differs even when nothing meaningful changed.
What you actually want to know is whether the *shape* of the computation changed -- did
the fusion happen, did convert or transpose mass appear, did a collective show up.

    python3 hlo_diff.py before.txt after.txt
    python3 hlo_diff.py module.after_optimizations.txt      # census of one module
    python3 hlo_diff.py before.txt after.txt --json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

# An HLO instruction line looks roughly like:
#   %fusion.3 = f32[128,512]{1,0} fusion(%p0, %p1), kind=kLoop, calls=%fused_computation
# The opcode is the identifier immediately after the shape.
INSTRUCTION_RE = re.compile(
    r"^\s*%?[\w.\-]+\s*=\s*"          # result name
    r"\(?[\w\[\],{}()\s*:\-]*?\)?\s+"  # shape, possibly a tuple
    r"([a-z][\w-]*)\("                 # opcode
)

# Categories worth calling out, because each maps to a specific diagnosis.
CATEGORIES = {
    "fusion": "fused computations -- more is usually better",
    "convert": "dtype conversions -- mass here means precision churn",
    "copy": "explicit copies -- often a layout fight",
    "transpose": "transposes -- expensive on the last two dimensions",
    "bitcast": "free reinterpretations -- harmless",
    "all-reduce": "collective",
    "all-gather": "collective",
    "reduce-scatter": "collective",
    "collective-permute": "collective",
    "custom-call": "custom call -- a Pallas kernel appears here",
    "dot": "matmul",
    "convolution": "convolution",
    "dynamic-slice": "dynamic slicing",
    "dynamic-update-slice": "dynamic slicing",
    "infeed": "host input -- can stall the device",
    "outfeed": "host output -- can stall the device",
}


def census(path: Path) -> Counter:
    counts: Counter = Counter()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("//", "#", "HloModule", "ENTRY", "}")):
            continue
        # The root instruction is prefixed with ROOT but is otherwise an ordinary
        # instruction line, so strip the marker rather than skipping the line.
        if stripped.startswith("ROOT "):
            stripped = stripped[len("ROOT "):]
        match = INSTRUCTION_RE.match(stripped)
        if match:
            counts[match.group(1)] += 1
    return counts


def render_one(path: Path, counts: Counter) -> int:
    if not counts:
        print(f"{path}: no HLO instructions found", file=sys.stderr)
        return 2

    total = sum(counts.values())
    print(f"module : {path}")
    print(f"total  : {total:,} instructions\n")

    width = max(len(op) for op in counts)
    for op, n in counts.most_common():
        note = CATEGORIES.get(op, "")
        pct = 100 * n / total
        line = f"  {op:<{width}}  {n:>7,}  {pct:>5.1f}%"
        print(f"{line}   {note}" if note else line)

    flag_categories(counts, total)
    return 0


def flag_categories(counts: Counter, total: int) -> None:
    notes = []
    convert = counts.get("convert", 0)
    if convert and convert / total > 0.05:
        notes.append(
            f"convert is {100 * convert / total:.1f}% of instructions -- dtype churn. "
            "Look for a mixed-precision boundary forcing repeated promotion."
        )
    movement = counts.get("copy", 0) + counts.get("transpose", 0)
    if movement and movement / total > 0.05:
        notes.append(
            f"copy+transpose is {100 * movement / total:.1f}% -- layout fights. "
            "Two operations want different layouts and XLA is reconciling them."
        )
    if not counts.get("fusion"):
        notes.append(
            "no fusion instructions at all. Elementwise chains are each round-tripping "
            "through HBM."
        )
    if counts.get("infeed") or counts.get("outfeed"):
        notes.append("infeed/outfeed present -- the device may be waiting on the host.")

    if notes:
        print("\nobservations:")
        for note in notes:
            print(f"  - {note}")


def render_diff(before: Counter, after: Counter, paths: tuple[Path, Path]) -> int:
    print(f"before : {paths[0]}")
    print(f"after  : {paths[1]}\n")

    b_total, a_total = sum(before.values()), sum(after.values())
    print(f"instructions : {b_total:,} -> {a_total:,}  ({a_total - b_total:+,})\n")

    ops = sorted(set(before) | set(after))
    changed = [(op, before.get(op, 0), after.get(op, 0)) for op in ops]
    changed = [(op, b, a) for op, b, a in changed if b != a]

    if not changed:
        print("No opcode counts changed. The computation has the same shape.")
        return 0

    width = max(len(op) for op, _, _ in changed)
    print("changed opcodes:\n")
    for op, b, a in sorted(changed, key=lambda t: abs(t[2] - t[1]), reverse=True):
        marker = "NEW" if b == 0 else ("GONE" if a == 0 else "")
        note = CATEGORIES.get(op, "")
        print(f"  {op:<{width}}  {b:>7,} -> {a:>7,}  {a - b:>+7,}  {marker:<4} {note}")

    print()
    for op, label in (
        ("fusion", "fusion"),
        ("convert", "dtype conversion"),
        ("copy", "copies"),
        ("transpose", "transposes"),
    ):
        b, a = before.get(op, 0), after.get(op, 0)
        if b == a:
            continue
        direction = "more" if a > b else "less"
        good = (op == "fusion" and a > b) or (op != "fusion" and a < b)
        verdict = "as intended" if good else "worth checking"
        print(f"  {label}: {direction} after the change ({b} -> {a}) -- {verdict}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path, nargs="?")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    for path in (args.before, args.after):
        if path and not path.is_file():
            raise SystemExit(f"no such file: {path}")

    before = census(args.before)

    if args.json:
        payload = {"before": dict(before)}
        if args.after:
            payload["after"] = dict(census(args.after))
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.after is None:
        return render_one(args.before, before)
    return render_diff(before, census(args.after), (args.before, args.after))


if __name__ == "__main__":
    sys.exit(main())
