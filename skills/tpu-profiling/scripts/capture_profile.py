# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Capture an XProf trace correctly for JAX or PyTorch/XLA.

Wraps the capture checklist so the usual mistakes cannot happen: profiling the compiler
instead of the model, capturing a single step with no variance estimate, closing the
trace before asynchronous dispatch has finished, or forgetting which chip produced it.

The module under test must expose:

    def setup(): ...        -> returns whatever step() needs (optional)
    def step(state): ...    -> one training or inference step

    python3 capture_profile.py train.py --logdir /tmp/profile
    python3 capture_profile.py train.py --framework torch_xla --steps 5
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

_DETECT = Path(__file__).resolve().parents[3] / "hooks" / "scripts" / "detect-tpu.py"


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def chip_info() -> dict:
    """Read the canonical hardware table. A trace without this is uninterpretable."""
    if not _DETECT.is_file():
        return {}
    spec = importlib.util.spec_from_file_location("detect_tpu", _DETECT)
    detect = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(detect)
    return detect.detect()


def check_contention() -> str | None:
    """Another process holding the chip makes capture fail or contend."""
    try:
        proc = subprocess.run(
            ["tpu-info"], capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in (proc.stdout or "").splitlines():
        if "pid" in line.lower() and any(c.isdigit() for c in line):
            return line.strip()
    return None


def capture_jax(module, logdir: Path, steps: int, warmup: int) -> None:
    import jax

    state = module.setup() if hasattr(module, "setup") else None

    print(f"warming up ({warmup} steps) -- excluding the compiler from the trace")
    out = None
    for _ in range(warmup):
        out = module.step(state)
    if out is not None and hasattr(out, "block_until_ready"):
        out.block_until_ready()

    print(f"capturing {steps} steps to {logdir}")
    with jax.profiler.trace(str(logdir)):
        for i in range(steps):
            with jax.profiler.StepTraceAnnotation("step", step_num=i):
                out = module.step(state)
        # JAX dispatch is asynchronous. Without this the trace closes before the
        # device has finished and the capture is empty or truncated.
        if out is not None and hasattr(out, "block_until_ready"):
            out.block_until_ready()


def capture_torch_xla(module, logdir: Path, steps: int, warmup: int) -> None:
    import torch_xla
    import torch_xla.debug.profiler as xp

    state = module.setup() if hasattr(module, "setup") else None

    print(f"warming up ({warmup} steps) -- excluding the compiler from the trace")
    for _ in range(warmup):
        module.step(state)
    torch_xla.sync()

    print(f"capturing {steps} steps to {logdir}")
    xp.start_trace(str(logdir))
    for i in range(steps):
        # xp.Trace annotates HOST-side tracing time. torch_xla.sync() must stay
        # outside it, or device work gets attributed to whichever region encloses
        # the sync rather than to the region that produced it.
        with xp.Trace(f"step_{i}"):
            module.step(state)
    torch_xla.sync()
    xp.stop_trace()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("module", type=Path, help="module exposing step() and optional setup()")
    parser.add_argument("--logdir", type=Path, default=Path("/tmp/profile"))
    parser.add_argument("--steps", type=int, default=5, help="steady-state steps to capture")
    parser.add_argument("--warmup", type=int, default=5, help="steps to run before capturing")
    parser.add_argument(
        "--framework", choices=("jax", "torch_xla"), help="autodetected if omitted"
    )
    args = parser.parse_args()

    if not args.module.is_file():
        raise SystemExit(f"no such file: {args.module}")
    if args.steps < 3:
        print(
            "warning: fewer than 3 steps gives no variance estimate, so you cannot tell "
            "a real change from noise",
            file=sys.stderr,
        )

    hw = chip_info()
    gen = hw.get("generation")
    if not gen:
        print(
            "warning: chip generation unknown. A trace is not interpretable without it -- "
            "the same numbers mean different things on v5p and v6e.",
            file=sys.stderr,
        )
    else:
        spec = hw["spec"]
        print(f"chip     : {gen}  MXU {spec['mxu']}x{spec['mxu']}  "
              f"VMEM {spec['vmem_mib']} MiB  HBM {spec['hbm_bw_gbps']} GBps")

    contention = check_contention()
    if contention:
        print(f"warning: another process may hold the chip: {contention}", file=sys.stderr)

    module = load_module(args.module.resolve())
    if not hasattr(module, "step"):
        raise SystemExit(f"{args.module} must define step()")

    framework = args.framework
    if framework is None:
        framework = "torch_xla" if importlib.util.find_spec("torch_xla") and not (
            importlib.util.find_spec("jax")
        ) else "jax"
        print(f"framework: {framework} (autodetected; override with --framework)")

    args.logdir.mkdir(parents=True, exist_ok=True)

    if framework == "jax":
        capture_jax(module, args.logdir, args.steps, args.warmup)
    else:
        capture_torch_xla(module, args.logdir, args.steps, args.warmup)

    # Record provenance next to the trace. Analysis without this is guesswork.
    meta = {
        "logdir": str(args.logdir),
        "framework": framework,
        "steps_captured": args.steps,
        "warmup_steps": args.warmup,
        "warmup_excluded": True,
        "chip": gen,
        "chip_spec": hw.get("spec"),
        "module": str(args.module),
    }
    (args.logdir / "capture_metadata.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
    )

    traces = list(args.logdir.rglob("*.xplane.pb"))
    print(f"\ncaptured : {len(traces)} xplane file(s)")
    for path in traces:
        print(f"  {path}  ({path.stat().st_size / 1024 / 1024:.1f} MiB)")
    if not traces:
        print(
            "\nNo xplane.pb produced. Usual causes: the trace closed before async "
            "dispatch finished, or step() did no device work.",
            file=sys.stderr,
        )
        return 1

    print(f"\nView with : xprof --port 8791 {args.logdir}")
    print("Analyze   : hand the directory to tpu-profile-analysis")
    return 0


if __name__ == "__main__":
    sys.exit(main())
