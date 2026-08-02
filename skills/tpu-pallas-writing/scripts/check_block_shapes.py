# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Check Pallas block shapes against TPU tiling rules and the VMEM budget.

Catches the two mistakes that cost a compile cycle each: a block whose last two
dimensions do not respect the native register tiling, and a working set that does not
fit in VMEM. Both are compile-time failures, so finding them here is strictly cheaper.

Requires no TPU and does not import jax.

    python3 check_block_shapes.py --chip v6e --block 256,512 --dtype bfloat16
    python3 check_block_shapes.py --chip v5p --block 8,128 --dtype float32 \
        --buffers 2 --scratch 256,512:float32 --scratch 256,512:float32
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

_DETECT = Path(__file__).resolve().parents[3] / "hooks" / "scripts" / "detect-tpu.py"

DTYPE_BITS = {
    "float32": 32, "f32": 32, "int32": 32, "uint32": 32,
    "bfloat16": 16, "bf16": 16, "float16": 16, "f16": 16, "int16": 16,
    "int8": 8, "uint8": 8, "float8": 8,
}


def load_detect():
    spec = importlib.util.spec_from_file_location("detect_tpu", _DETECT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_shape(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.replace("x", ",").split(",") if part)


def parse_buffer(text: str) -> tuple[tuple[int, ...], str]:
    """'256,512:float32' -> ((256, 512), 'float32')"""
    shape_text, _, dtype = text.partition(":")
    return parse_shape(shape_text), (dtype or "float32")


def nbytes(shape: tuple[int, ...], dtype: str) -> int:
    bits = DTYPE_BITS.get(dtype.lower())
    if bits is None:
        raise SystemExit(f"unknown dtype '{dtype}'; known: {sorted(DTYPE_BITS)}")
    total = 1
    for dim in shape:
        total *= dim
    return total * bits // 8


def check_tiling(block: tuple[int, ...], dtype: str, array=None) -> list[str]:
    """Verify the last two dimensions against the native register tile."""
    problems = []
    if not block:
        return ["block shape is empty; rank must be at least 1"]

    bits = DTYPE_BITS[dtype.lower()]
    sublane = {32: 8, 16: 16, 8: 32}[bits]
    lane = 128

    if len(block) == 1:
        if block[0] % lane and (array is None or block[0] != array[0]):
            problems.append(
                f"rank-1 block {block[0]} is not a multiple of {lane}; "
                f"it will be padded to {-(-block[0] // lane) * lane}"
            )
        return problems

    second_minor, minor = block[-2], block[-1]

    if minor % lane:
        if array is not None and minor == array[-1]:
            problems.append(
                f"last dim {minor} is not a multiple of {lane}, but equals the array "
                "dimension, so it is allowed -- expect padding to "
                f"{-(-minor // lane) * lane}"
            )
        else:
            problems.append(
                f"last dim {minor} must be a multiple of {lane} (lanes) or equal the "
                f"array dimension; pads to {-(-minor // lane) * lane}, wasting "
                f"{100 * (1 - minor / (-(-minor // lane) * lane)):.0f}%"
            )

    if second_minor % sublane:
        if array is not None and second_minor == array[-2]:
            problems.append(
                f"second-minor dim {second_minor} is not a multiple of {sublane}, but "
                "equals the array dimension, so it is allowed -- expect padding"
            )
        else:
            problems.append(
                f"second-minor dim {second_minor} must be a multiple of {sublane} "
                f"(sublanes for {dtype}) or equal the array dimension; pads to "
                f"{-(-second_minor // sublane) * sublane}"
            )
    return problems


def check_mxu(block: tuple[int, ...], mxu: int) -> list[str]:
    if len(block) < 2:
        return []
    notes = []
    for label, dim in (("second-minor", block[-2]), ("last", block[-1])):
        if dim < mxu:
            notes.append(
                f"{label} dim {dim} is smaller than the {mxu}x{mxu} MXU; a matmul on "
                f"this tile leaves {100 * (1 - dim / mxu):.0f}% of the array idle"
            )
        elif dim % mxu:
            notes.append(
                f"{label} dim {dim} is not a multiple of the MXU edge {mxu}; the "
                "final pass is partially filled"
            )
    return notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chip", required=True, help="v4 | v5e | v5p | v6e | tpu7x")
    parser.add_argument("--block", required=True, help="block shape, e.g. 256,512")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--array", help="full array shape, to allow equal-dim blocks")
    parser.add_argument("--buffers", type=int, default=2, help="buffer count (default 2)")
    parser.add_argument(
        "--scratch", action="append", default=[], help="shape:dtype, repeatable"
    )
    parser.add_argument("--matmul", action="store_true", help="also check MXU fit")
    args = parser.parse_args()

    detect = load_detect()
    gen = detect.normalize(args.chip)
    if gen is None:
        raise SystemExit(f"unknown chip '{args.chip}'; known: {sorted(detect.GENERATIONS)}")
    spec = detect.describe(gen)

    block = parse_shape(args.block)
    array = parse_shape(args.array) if args.array else None

    print(f"chip           : {gen}  (VMEM {spec['vmem_mib']} MiB, MXU {spec['mxu']}x{spec['mxu']})")
    print(f"block          : {block} {args.dtype}")

    problems = check_tiling(block, args.dtype, array)
    if problems:
        print("\ntiling:")
        for problem in problems:
            print(f"  - {problem}")
    else:
        bits = DTYPE_BITS[args.dtype.lower()]
        print(f"tiling         : OK for the ({ {32:8,16:16,8:32}[bits] }, 128) {args.dtype} register tile")

    if args.matmul:
        notes = check_mxu(block, int(spec["mxu"]))
        if notes:
            print("\nMXU:")
            for note in notes:
                print(f"  - {note}")
        else:
            print(f"MXU            : block aligns with the {spec['mxu']}x{spec['mxu']} array")

    block_bytes = nbytes(block, args.dtype)
    resident = block_bytes * args.buffers
    print(f"\nblock bytes    : {block_bytes / 1024:.1f} KiB")
    print(f"x{args.buffers} buffers    : {resident / 1024:.1f} KiB")

    for entry in args.scratch:
        shape, dtype = parse_buffer(entry)
        size = nbytes(shape, dtype)
        resident += size
        print(f"scratch {shape} {dtype}: {size / 1024:.1f} KiB")

    budget = int(spec["vmem_bytes"])
    pct = 100 * resident / budget
    print(f"\ntotal resident : {resident / 1024 / 1024:.2f} MiB")
    print(f"VMEM budget    : {budget / 1024 / 1024:.0f} MiB  ({pct:.1f}% used)")

    if resident > budget:
        print("\nVERDICT: does NOT fit. Compilation will fail with RESOURCE_EXHAUSTED.")
        print("Shrink the block's last dimension first -- it is the cheapest axis to")
        print("reduce without breaking the (8,128) tiling.")
        return 1
    if pct > 80:
        print("\nVERDICT: fits, but above 80%. Little headroom for extra scratch.")
        return 0
    print("\nVERDICT: fits.")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
