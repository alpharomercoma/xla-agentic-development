# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Find the largest legal block shape that fits in VMEM.

VMEM exhaustion is a compile-time RESOURCE_EXHAUSTED, so the search is pure arithmetic
and needs neither a TPU nor jax. Shrinking follows the ladder from the debugging skill:
halve the last dimension first (cheapest, preserves lane tiling), then the second-minor,
and only then reduce buffering.

    python3 bisect_block_shape.py --chip v5p --start 512,1024 --dtype float32
    python3 bisect_block_shape.py --chip v4 --start 1024,2048 --dtype bfloat16 \
        --scratch-multiplier 2
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

_DETECT = Path(__file__).resolve().parents[3] / "hooks" / "scripts" / "detect-tpu.py"

DTYPE_BITS = {
    "float32": 32, "f32": 32, "int32": 32,
    "bfloat16": 16, "bf16": 16, "float16": 16, "f16": 16,
    "int8": 8, "uint8": 8,
}
# Native sublane granularity by element width; lanes are always 128.
SUBLANE = {32: 8, 16: 16, 8: 32}
LANE = 128


def load_detect():
    spec = importlib.util.spec_from_file_location("detect_tpu", _DETECT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resident_bytes(block, bits, buffers, scratch_multiplier) -> int:
    elements = 1
    for dim in block:
        elements *= dim
    block_bytes = elements * bits // 8
    return int(block_bytes * (buffers + scratch_multiplier))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chip", required=True)
    parser.add_argument("--start", required=True, help="starting block, e.g. 512,1024")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--buffers", type=int, default=2)
    parser.add_argument(
        "--scratch-multiplier",
        type=float,
        default=0.0,
        help="scratch as a multiple of one block (e.g. 1.0 for an accumulator)",
    )
    parser.add_argument(
        "--target-util", type=float, default=0.8, help="stop below this VMEM fraction"
    )
    args = parser.parse_args()

    detect = load_detect()
    gen = detect.normalize(args.chip)
    if gen is None:
        raise SystemExit(f"unknown chip '{args.chip}'")
    spec = detect.describe(gen)
    budget = int(spec["vmem_bytes"])

    bits = DTYPE_BITS.get(args.dtype.lower())
    if bits is None:
        raise SystemExit(f"unknown dtype '{args.dtype}'")
    sublane = SUBLANE[bits]

    block = [int(p) for p in args.start.replace("x", ",").split(",") if p]
    if len(block) < 2:
        raise SystemExit("start block must have at least two dimensions")

    limit = int(budget * args.target_util)
    print(f"chip        : {gen}  VMEM {spec['vmem_mib']} MiB")
    print(f"dtype       : {args.dtype}  (sublane granularity {sublane}, lanes {LANE})")
    print(f"buffers     : {args.buffers}  + scratch x{args.scratch_multiplier}")
    print(f"target      : <= {args.target_util:.0%} of VMEM")
    print()

    step = 0
    while True:
        used = resident_bytes(block, bits, args.buffers, args.scratch_multiplier)
        pct = 100 * used / budget
        status = "fits" if used <= limit else "TOO BIG"
        print(f"  {tuple(block)!s:>18}  {used / 1024 / 1024:8.2f} MiB  {pct:6.1f}%  {status}")

        if used <= limit:
            break

        step += 1
        if step > 32:
            print("\nno legal block found; the dtype or rank may be the problem")
            return 1

        # Halve the last dimension while it stays a legal multiple of the lane count,
        # then move to the second-minor. Reducing the last dimension is cheapest
        # because it does not disturb lane tiling.
        if block[-1] // 2 >= LANE:
            block[-1] //= 2
        elif block[-2] // 2 >= sublane:
            block[-2] //= 2
        elif len(block) > 2 and block[0] > 1:
            block[0] = max(1, block[0] // 2)
        else:
            print("\nat the minimum legal tile and still over budget.")
            print("Reduce buffer_count, move scratch out, or split the kernel.")
            return 1

    print()
    print(f"largest fitting block : {tuple(block)}")
    print(f"last dim  % {LANE:<4}      : {block[-1] % LANE} (must be 0)")
    print(f"2nd-minor % {sublane:<4}      : {block[-2] % sublane} (must be 0)")
    mxu = int(spec["mxu"])
    if block[-1] < mxu or block[-2] < mxu:
        print(
            f"\nnote: this block is smaller than the {mxu}x{mxu} MXU, so a matmul on it "
            "leaves part of the array idle. That may be an acceptable price for fitting."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
