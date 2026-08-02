# Verifying a TPU environment

## Run the script first

```bash
python3 "${CLAUDE_PLUGIN_ROOT}/skills/tpu-env-setup/scripts/verify_tpu_env.py"
```

It is non-destructive by design: it never imports JAX and never calls `jax.devices()`,
because initializing the JAX TPU backend acquires the libtpu chip lock and would evict
whatever the user is already running. Package detection uses `find_spec()`, which locates
a module without executing it.

Pass `--json` for machine-readable output, `--probe-devices` to additionally attempt a
real device enumeration (which **does** take the lock — only use it when nothing else is
running).

## Reading the output

| Field | Meaning |
|---|---|
| `device_nodes` | `/dev/accel*` entries. Empty means this host has no TPU at all. |
| `generation` | Normalized chip family (`v5e`, `v6e`, `tpu7x`, …) |
| `spec` | Hardware constants for that generation: VMEM, MXU edge, HBM and its bandwidth |
| `packages` | Versions of jax, jaxlib, libtpu, torch_xla — or `missing` |
| `tools` | Whether `tpu-info` and `xprof` are on PATH |
| `pjrt_device` | Value of `PJRT_DEVICE`; must be `TPU` for torch_xla |
| `verdict` | `ready`, `ready-cpu-only`, or `blocked` with a reason |

A `verdict` of `ready-cpu-only` is a legitimate working state, not a failure. Pallas
kernels can be written and tested under `interpret=True` with no hardware. What you must
not do is let a device-dependent claim — a performance number, a numerical result that
depends on MXU rounding — rest on a CPU-only run.

## Reading `tpu-info`

```bash
tpu-info                    # snapshot
tpu-info --streaming        # live
```

Two behaviors that look like bugs and are not:

- **Utilisation reads 0% with no workload running.** The metrics come from libtpu and only
  populate while something is executing. An idle chip reporting zero is correct.
- **Duty cycle is not MXU utilisation.** A chip can show 100% duty cycle while doing
  entirely vector work and never touching the matrix unit. For actual MXU utilisation,
  profile — see `tpu-profile-analysis`.

The PID column shows which process holds each chip. This is the first thing to check when
a device run fails with a lock error, because the message reads like a driver fault.

## Confirming both front-ends

```bash
python3 -c "import jax; print(jax.devices()); print(jax.device_count())"

PJRT_DEVICE=TPU python3 -c "
import torch_xla.core.xla_model as xm
print(xm.xla_device())
import torch_xla.runtime as xr
print('devices:', xr.global_runtime_device_count())
"
```

Run these **one at a time**. Only one process can hold a chip, so a JAX process left alive
will block the torch_xla check, and the resulting error looks like a broken torch_xla
install rather than what it is.

## Sources

See `SOURCES.md`.
