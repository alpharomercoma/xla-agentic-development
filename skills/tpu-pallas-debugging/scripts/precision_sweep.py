# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Distinguish a real numerical bug from a TPU precision-policy mismatch.

On TPU, f32 matmul rounds its operands through bf16 unless higher precision is asked
for. This does not reproduce under interpret=True, because the CPU backend has no MXU.
The result is the single most common false alarm in TPU kernel work: a kernel that is
logically correct but fails a tolerance check, and looks for all the world like a bug.

This script re-runs the kernel at each precision setting and reads the trend:

    error unchanged at HIGHEST      -> real bug; precision is not the cause
    error collapses at HIGHEST      -> precision policy, not a bug
    error below the bf16 reference  -> over-precision; the kernel upcasts somewhere
                                       the reference does not

The module under test must expose the same interface run_interpret.py expects:

    def build(interpret: bool): ...
    def reference(*args): ...
    def inputs(): ...

    python3 precision_sweep.py my_kernel.py
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

PRECISIONS = ("DEFAULT", "HIGH", "HIGHEST")


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def rel_error(got, want) -> float:
    """Relative Frobenius norm -- scale-free, and sensitive to structured error."""
    import numpy as np

    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    denom = float(np.sqrt((want**2).sum())) or 1.0
    return float(np.sqrt(((got - want) ** 2).sum())) / denom


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module", type=Path)
    parser.add_argument(
        "--collapse-factor",
        type=float,
        default=5.0,
        help="error must fall by this factor at HIGHEST to count as precision-bound",
    )
    args = parser.parse_args()

    import jax
    import jax.numpy as jnp

    module = load_module(args.module.resolve())
    for name in ("build", "reference", "inputs"):
        if not hasattr(module, name):
            raise SystemExit(f"{args.module} must define {name}()")

    operands = module.inputs()

    # Two references on CPU: f32 ground truth, and the same computation in bf16.
    # The bf16 one establishes the precision floor -- the error any correct kernel
    # will show when it runs in reduced precision. An error at or below that floor
    # is not a bug.
    with jax.default_device(jax.devices("cpu")[0]):
        want_f32 = jax.device_get(module.reference(*operands))
        bf16_operands = [
            jnp.asarray(a).astype(jnp.bfloat16).astype(jnp.float32)
            if hasattr(a, "dtype") and jnp.issubdtype(a.dtype, jnp.floating)
            else a
            for a in operands
        ]
        want_bf16 = jax.device_get(module.reference(*bf16_operands))

    floor = rel_error(want_bf16, want_f32)

    try:
        devices = jax.devices()
    except RuntimeError as exc:
        raise SystemExit(f"no accelerator available: {exc}")
    on_tpu = bool(devices) and devices[0].platform == "tpu"

    print(f"module          : {args.module}")
    print(f"backend         : {devices[0].platform if devices else 'none'}")
    if not on_tpu:
        print("\nWARNING: not running on TPU. The CPU backend has no MXU, so the")
        print("bf16 matmul rounding this script exists to detect cannot occur here.")
        print("Results below are not meaningful for the precision question.")
    print(f"\nbf16 precision floor (reference's own error) : {floor:.3e}")
    print("\nprecision   relative error   vs floor")
    print("-" * 44)

    errors = {}
    for name in PRECISIONS:
        with jax.default_matmul_precision(name.lower()):
            got = jax.device_get(module.build(interpret=False)(*operands))
        err = rel_error(got, want_f32)
        errors[name] = err
        ratio = err / floor if floor else float("inf")
        print(f"{name:<11} {err:>14.3e}   {ratio:>7.2f}x")

    print("-" * 44)

    default_err, highest_err = errors["DEFAULT"], errors["HIGHEST"]
    improvement = default_err / highest_err if highest_err else float("inf")

    print()
    if highest_err > floor * 10:
        print("VERDICT: REAL BUG.")
        print(f"Error remains {highest_err / floor:.1f}x the bf16 floor even at HIGHEST")
        print("precision, so reduced precision is not the cause. Return to logic:")
        print("check the index maps, accumulator initialization, and reduction axes.")
        return 1

    if improvement >= args.collapse_factor:
        print("VERDICT: PRECISION POLICY, NOT A BUG.")
        print(f"Error falls {improvement:.1f}x between DEFAULT and HIGHEST, landing at")
        print(f"{highest_err / floor:.2f}x the bf16 floor. The kernel is correct; it is")
        print("running in the MXU's native bf16. Either request higher precision")
        print("explicitly, or accept it and write down the tolerance you chose:")
        print()
        print('    jnp.dot(a, b, preferred_element_type=jnp.float32)')
        print("    jax.lax.dot_general(a, b, dims,")
        print("                        precision=jax.lax.Precision.HIGHEST)")
        print()
        print("HIGHEST costs roughly 3-6x. Choose deliberately.")
        return 0

    if default_err < floor * 0.5:
        print("VERDICT: OVER-PRECISION.")
        print("Error is below the reference's own bf16 floor, meaning the kernel keeps")
        print("more precision than the reference does. Usually a stray .astype(float32)")
        print("that the reference implementation does not have. Harmless numerically,")
        print("but it costs performance and hides genuine drift.")
        return 0

    print("VERDICT: INCONCLUSIVE.")
    print(f"Error is near the bf16 floor ({highest_err / floor:.2f}x) and barely moves")
    print(f"with precision ({improvement:.2f}x). The kernel is probably correct, but")
    print("this test cannot confirm it. Widen the inputs or test components separately.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
