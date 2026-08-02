# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Parse torch_xla metrics reports: rank CPU fallbacks and diff two runs.

Any counter prefixed `aten::` is an operation XLA could not lower, so torch_xla ran it on
the host -- copying tensors off the device and back, inside your device graph. Those
counters are the sharpest diagnostic in the PyTorch/XLA stack, and the right proof that a
fix worked is the counter reaching zero, not a wall-clock improvement, which is
confounded by everything else in the step.

    python3 metrics_diff.py report.log                    # rank fallbacks
    python3 metrics_diff.py before.log --after after.log  # what changed
    python3 metrics_diff.py report.log --json

Generate a report with:
    PT_XLA_DEBUG_LEVEL=2 python3 train.py 2>&1 | tee report.log
or torch_xla.debug.metrics.metrics_report() from inside the script.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

COUNTER_RE = re.compile(r"^\s*Counter:\s*(\S+)\s*$")
METRIC_RE = re.compile(r"^\s*Metric:\s*(\S+)\s*$")
VALUE_RE = re.compile(r"^\s*Value:\s*([0-9.eE+-]+)\s*$")
TOTAL_RE = re.compile(r"^\s*TotalSamples:\s*([0-9]+)\s*$")

# Counters worth explaining when they show up.
NOTES = {
    "aten::_local_scalar_dense": (
        "produced by .item(), float(t), and `if tensor:` -- each one forces the graph to "
        "execute so the host can read a value"
    ),
    "aten::nonzero": "output shape depends on data, so it cannot be lowered; also forces a recompile",
    "aten::index_put_": "scatter with data-dependent indices; try index_copy_ or a masked write",
    "aten::_unique2": "data-dependent output shape; move it out of the step if possible",
    "aten::bincount": "data-dependent output shape",
    "CompileTime": "growing count across steps means recompilation, usually from unstable shapes",
    "ExecuteTime": "far exceeding the step count means the graph is fragmenting",
    "TransferFromServerTime": "device-to-host transfers; frequent ones mean unintended syncs",
    "TransferToServerTime": "host-to-device transfers; frequent ones suggest input pipeline work",
}


def parse(path: Path) -> dict[str, float]:
    """Extract counter and metric sample counts from a metrics report."""
    values: dict[str, float] = {}
    pending: str | None = None

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        counter = COUNTER_RE.match(line)
        if counter:
            pending = counter.group(1)
            continue
        metric = METRIC_RE.match(line)
        if metric:
            pending = metric.group(1)
            continue
        if pending:
            value = VALUE_RE.match(line) or TOTAL_RE.match(line)
            if value:
                values[pending] = float(value.group(1))
                pending = None
    return values


def fallbacks(values: dict[str, float]) -> dict[str, float]:
    return {k: v for k, v in values.items() if k.startswith("aten::") and v}


def render(values: dict[str, float]) -> int:
    fb = fallbacks(values)

    if fb:
        total = sum(fb.values())
        print(f"CPU FALLBACKS -- {len(fb)} operations, {total:,.0f} host round-trips\n")
        width = max(len(k) for k in fb)
        for name, count in sorted(fb.items(), key=lambda kv: -kv[1]):
            print(f"  {name:<{width}}  {count:>12,.0f}")
            if name in NOTES:
                print(f"      {NOTES[name]}")
        print(
            "\nEach of these leaves the device, runs eager PyTorch on the host, and comes"
            "\nback. Fix these before profiling or writing a custom kernel -- nothing else"
            "\nmatters while tensors are round-tripping."
        )
    else:
        print("CPU FALLBACKS -- none. Every operation lowered to XLA.")

    print()
    for name in ("CompileTime", "ExecuteTime", "TransferFromServerTime", "TransferToServerTime"):
        if name in values:
            print(f"  {name:<24} {values[name]:>12,.0f}")
            if name in NOTES:
                print(f"      {NOTES[name]}")

    return 1 if fb else 0


def render_diff(before: dict[str, float], after: dict[str, float]) -> int:
    keys = sorted(set(before) | set(after))
    regressions, improvements, unchanged_fb = [], [], []

    for key in keys:
        b, a = before.get(key, 0.0), after.get(key, 0.0)
        if a == b:
            if key.startswith("aten::") and a:
                unchanged_fb.append((key, a))
            continue
        (improvements if a < b else regressions).append((key, b, a))

    if improvements:
        print("IMPROVED\n")
        for key, b, a in sorted(improvements, key=lambda t: t[1] - t[2], reverse=True):
            gone = " (eliminated)" if a == 0 else ""
            print(f"  {key:<44} {b:>12,.0f} -> {a:>12,.0f}{gone}")
        print()

    if regressions:
        print("REGRESSED\n")
        for key, b, a in sorted(regressions, key=lambda t: t[2] - t[1], reverse=True):
            new = " (NEW)" if b == 0 else ""
            print(f"  {key:<44} {b:>12,.0f} -> {a:>12,.0f}{new}")
        print()

    new_fallbacks = [
        (k, b, a) for k, b, a in regressions if k.startswith("aten::") and b == 0
    ]
    if new_fallbacks:
        print("WARNING: the change introduced new CPU fallbacks:")
        for key, _, a in new_fallbacks:
            print(f"  {key}  ({a:,.0f} calls)")
        print()

    if unchanged_fb:
        print("STILL FALLING BACK\n")
        for key, count in sorted(unchanged_fb, key=lambda kv: -kv[1]):
            print(f"  {key:<44} {count:>12,.0f}")
        print()

    if not improvements and not regressions:
        print("No counter changed between the two reports.")
        return 0
    return 1 if new_fallbacks else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", type=Path, help="metrics report (or the 'before' one)")
    parser.add_argument("--after", type=Path, help="second report, to diff against")
    parser.add_argument("--json", action="store_true", help="emit parsed counters as JSON")
    args = parser.parse_args()

    if not args.report.is_file():
        raise SystemExit(f"no such file: {args.report}")
    values = parse(args.report)

    if not values:
        print(
            f"No counters found in {args.report}.\n"
            "Generate one with:\n"
            "  PT_XLA_DEBUG_LEVEL=2 python3 train.py 2>&1 | tee report.log\n"
            "or call torch_xla.debug.metrics.metrics_report() from the script.",
            file=sys.stderr,
        )
        return 2

    if args.json:
        payload = {"counters": values, "fallbacks": fallbacks(values)}
        if args.after and args.after.is_file():
            payload["after"] = parse(args.after)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    if args.after:
        if not args.after.is_file():
            raise SystemExit(f"no such file: {args.after}")
        print(f"before : {args.report}")
        print(f"after  : {args.after}\n")
        return render_diff(values, parse(args.after))

    print(f"report : {args.report}\n")
    return render(values)


if __name__ == "__main__":
    sys.exit(main())
