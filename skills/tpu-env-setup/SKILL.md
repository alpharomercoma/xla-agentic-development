---
name: tpu-env-setup
description: |
  Provision and verify a Google TPU development environment. Covers Compute Engine and
  GKE provisioning, jax[tpu] / torch_xla / libtpu installation, PJRT configuration, and
  non-destructive verification. Use when the user says "set up TPU", "create a TPU VM",
  "provision v6e", "jax doesn't see my TPU", "no TPU devices found", "PJRT_DEVICE",
  "libtpu", "which TPU do I have", "tpu-info", "how many chips", "TPU quota", or when
  any other TPU workflow fails at the environment layer.
argument-hint: "[TPU generation, e.g. v6e-8]"
---

# TPU Environment Setup

Get from "no TPU" to "a verified device that JAX and PyTorch/XLA can both see."

If the user needs a TPU *right now* and has no VM, use `tpu-colab-provisioning` instead —
it gets a single chip in about a minute.

## Verify before you build

Run this first, every time. Most "TPU setup" requests are actually a working environment
with one thing misconfigured, and provisioning a second VM would waste an hour.

```bash
python3 "${CLAUDE_PLUGIN_ROOT}/skills/tpu-env-setup/scripts/verify_tpu_env.py"
```

It reports, without taking the chip lock: device nodes present, chip generation and its
hardware constants, installed package versions, `PJRT_DEVICE`, and which tools are on
PATH. Read its `verdict` field before doing anything else.

**Hard gate:** do not proceed to kernel, profiling, or porting work until either
`devices_visible > 0`, or the user explicitly confirms they are working CPU-only. On a
machine with no TPU, Pallas kernels can still be developed and tested under
`interpret=True` — say so rather than blocking, but never let a device-dependent claim
rest on a CPU-only run.

## Complexity assessment

**Just verifying or fixing an existing environment** — run the script, read
`references/verify.md` for what each field means. Skip everything else.

**Installing into an existing TPU VM** — read `references/install-matrix.md`. That is
usually the whole job.

**Provisioning new hardware** — read `references/provisioning.md` and
`references/naming-traps.md` before running any `gcloud`. The naming traps page will
change how many chips you think you asked for.

## Provisioning path

Pick deliberately; these are not interchangeable.

| Situation | Use | Notes |
|---|---|---|
| tpu7x / Ironwood, any size | **Compute Engine or GKE** | The Cloud TPU API is *unsupported* here |
| Production serving or training, v5e–v6e | **GKE** | Node pools, autoscaling, restart handling |
| Single VM for development, v4–v6e | **Compute Engine** | Simplest path that is not deprecated |
| Large jobs, cost-sensitive, tolerant of preemption | **Queued resources with `--spot`** | Real pods at preemptible pricing |
| Need a chip for ten minutes | **Colab** → `tpu-colab-provisioning` | Single chip only |
| Academic research | **TPU Research Cloud** | Application-gated |

**The Cloud TPU API (`gcloud compute tpus tpu-vm create`) is deprecated and is not
supported on tpu7x or later.** It still works for v4–v6e and you will find it in most
tutorials, so a model will reach for it by default. Prefer Compute Engine or GKE, and
never emit it for tpu7x.

## Installing the stack

```bash
pip install "jax[tpu]"                  # pulls libtpu from PyPI; no -f flag needed
pip install torch torch_xla[pallas]     # PyTorch path; [pallas] pulls in JAX
pip install tpu-info xprof              # device enumeration and profiling
export PJRT_DEVICE=TPU                  # required for torch_xla to select the TPU
```

The `-f https://storage.googleapis.com/libtpu-releases/index.html` flag that appears in
older guides is obsolete — wheels come from PyPI now.

Version pinning, dual-front-end notes, and the JAX/torch_xla compatibility matrix are in
`references/install-matrix.md`.

## Verify for real

```bash
tpu-info                                          # chip type, count, HBM, utilisation
python3 -c "import jax; print(jax.devices())"     # JAX view
PJRT_DEVICE=TPU python3 -c "import torch_xla; import torch_xla.core.xla_model as xm; print(xm.xla_device())"
```

Two things to know about `tpu-info`: utilisation metrics come from libtpu and read as
zero unless a workload is actually running, and the PID column tells you whether another
process holds the chip. A held chip makes every device run fail with a lock error that
looks like a driver fault.

**Only one process can hold a TPU chip at a time.** If `jax.devices()` works and
`torch_xla` then fails, the first process is still holding the lock — that is the
explanation, not a broken install.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `jax.devices()` shows CPU only | libtpu missing or wrong wheel | `pip install "jax[tpu]"`, verify libtpu present |
| `torch_xla` picks CPU | `PJRT_DEVICE` unset | `export PJRT_DEVICE=TPU` |
| "Device or resource busy" / lock error | Another process holds the chip | Find it in `tpu-info`, stop it |
| `tpu-info` shows 0% utilisation | No workload running | Expected; not a fault |
| No `/dev/accel*` nodes | Not a TPU host, or driver not loaded | Confirm the VM's accelerator type |
| Chip count is half or double what you expected | Suffix means TensorCores, not chips | Read `references/naming-traps.md` |
| Works then fails after a VM restart | Runtime image mismatch | Reinstall against the image's version |

## References

- `references/provisioning.md` — Compute Engine, GKE, queued resources and spot, with the API deprecation
- `references/naming-traps.md` — why `v4-8` and `v6e-8` do not mean the same thing
- `references/install-matrix.md` — versions, wheels, and what pairs with what
- `references/generations.md` — per-generation constants, generated from the canonical table
- `references/verify.md` — reading `tpu-info` and the verification script's output
- `references/SOURCES.md` — upstream documentation for every claim here

## Related skills

| Skill | Use when |
|---|---|
| `tpu-colab-provisioning` | You need a chip now and have no VM |
| `tpu-pallas-writing` | Environment verified, ready to write kernels |
| `tpu-torch-xla-lowering` | PyTorch/XLA runs but is slow or falls back to CPU |
