# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Compare a Pallas kernel against a reference, under interpret mode and on device.

Enforces the verification gate from the writing skill: a kernel is not working until it
matches a reference *and* has been checked on real hardware. Interpret mode runs the
kernel as a scan over the grid on CPU, which catches logic and indexing errors without
a TPU -- but it has no MXU, so it cannot reveal the bf16 rounding that f32 matmul
performs by default. That is why passing interpret mode alone is not sufficient.

The module under test must expose two callables:

    def build(interpret: bool): ...   -> the Pallas-backed function
    def reference(*args): ...         -> the ground truth, computed on CPU
    def inputs(): ...                 -> a tuple of arrays to feed both

    python3 run_interpret.py my_kernel.py
    python3 run_interpret.py my_kernel.py --device      # also run on TPU
    python3 run_interpret.py my_kernel.py --rtol 1e-3
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def metrics(got, want) -> dict[str, float]:
    """Several complementary checks, because one metric hides structured error.

    A kernel can pass allclose while being badly wrong in a single corner block, and
    cosine similarity can look excellent while the scale is off by a constant.
    """
    import numpy as np

    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    diff = np.abs(got - want)

    want_norm = float(np.sqrt((want**2).sum())) or 1.0
    got_norm = float(np.sqrt((got**2).sum())) or 1.0
    denom = np.maximum(np.abs(want), 1e-12)

    return {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "max_rel_diff": float((diff / denom).max()),
        "rel_fro_norm": float(np.sqrt((diff**2).sum())) / want_norm,
        "cosine_sim": float((got * want).sum() / (got_norm * want_norm)),
        "nan_count": int(np.isnan(got).sum()),
        "inf_count": int(np.isinf(got).sum()),
    }


def report(label: str, got, want, rtol: float, atol: float) -> bool:
    import numpy as np

    m = metrics(got, want)
    ok = bool(np.allclose(got, want, rtol=rtol, atol=atol)) and not m["nan_count"]

    print(f"\n{label}")
    print(f"  allclose (rtol={rtol:g}, atol={atol:g}) : {ok}")
    print(f"  max abs diff                    : {m['max_abs_diff']:.3e}")
    print(f"  max rel diff                    : {m['max_rel_diff']:.3e}")
    print(f"  relative Frobenius norm         : {m['rel_fro_norm']:.3e}")
    print(f"  cosine similarity               : {m['cosine_sim']:.9f}")
    if m["nan_count"] or m["inf_count"]:
        print(f"  NaN / Inf                       : {m['nan_count']} / {m['inf_count']}")
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module", type=Path, help="module exposing build/reference/inputs")
    parser.add_argument("--device", action="store_true", help="also run on TPU")
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--atol", type=float, default=1e-5)
    args = parser.parse_args()

    if not args.module.is_file():
        raise SystemExit(f"no such file: {args.module}")

    import jax

    module = load_module(args.module.resolve())
    for name in ("build", "reference", "inputs"):
        if not hasattr(module, name):
            raise SystemExit(f"{args.module} must define {name}()")

    operands = module.inputs()

    # Reference on CPU. Computing it on the accelerator would compile a second
    # program, which makes both attribution and later profiling harder.
    with jax.default_device(jax.devices("cpu")[0]):
        want = jax.device_get(module.reference(*operands))

    print(f"module   : {args.module}")
    print(f"inputs   : {[getattr(a, 'shape', type(a).__name__) for a in operands]}")

    interpret_ok = report(
        "interpret mode (CPU)",
        jax.device_get(module.build(interpret=True)(*operands)),
        want,
        args.rtol,
        args.atol,
    )

    device_ok = None
    if args.device:
        try:
            devices = jax.devices()
        except RuntimeError as exc:
            print(f"\ndevice run: unavailable ({exc})")
            devices = []
        if devices and devices[0].platform == "tpu":
            device_ok = report(
                f"device ({devices[0].device_kind})",
                jax.device_get(module.build(interpret=False)(*operands)),
                want,
                args.rtol,
                args.atol,
            )
        else:
            print("\ndevice run: no TPU visible; skipped")

    print("\n" + "-" * 60)
    if not interpret_ok:
        print("VERDICT: FAILS in interpret mode. The kernel logic is wrong.")
        print("Interpret mode is CPU-exact, so this is not a precision artifact.")
        return 1
    if device_ok is False:
        print("VERDICT: passes interpret mode but FAILS on device.")
        print("Interpret mode has no MXU, so the usual cause is f32 matmul rounding")
        print("through bf16. Re-run the component with")
        print("precision=jax.lax.Precision.HIGHEST to tell a precision policy")
        print("mismatch apart from a real bug.")
        return 1
    if device_ok is None:
        print("VERDICT: passes interpret mode. NOT YET VERIFIED ON HARDWARE.")
        print("Interpret mode cannot reproduce MXU rounding. Do not claim this kernel")
        print("works on TPU until it has run there.")
        return 0
    print("VERDICT: passes in interpret mode and on device.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
