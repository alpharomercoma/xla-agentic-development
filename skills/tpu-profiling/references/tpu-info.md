# Reading `tpu-info`

The TPU equivalent of `nvidia-smi`. Ships from
[`AI-Hypercomputer/cloud-accelerator-diagnostics`](https://github.com/AI-Hypercomputer/cloud-accelerator-diagnostics)
and installs with `pip install tpu-info`.

```bash
tpu-info                      # snapshot
tpu-info --streaming          # live
tpu-info --metric <name>      # one metric
tpu-info --list_metrics       # what is available
tpu-info --process            # processes holding chips
```

## What it reports

Chip type and count, per-chip HBM used and total, duty cycle, TensorCore utilisation,
buffer transfer latency, and the PIDs holding each chip.

## Three readings that look like faults

**Utilisation is 0% with no workload running.** Metrics come from libtpu and only populate
while something executes. An idle chip reporting zero is correct, not broken. Start the
workload, then read.

**Duty cycle is not MXU utilisation.** Duty cycle says the chip was busy. It does not say
what it was busy doing — a workload can sit at 100% duty cycle doing entirely vector work
and never touch the matrix unit. For actual MXU utilisation you need a profile; see
`tpu-profile-analysis`.

**A populated PID column explains a lock error.** Only one process can hold a TPU chip.
When a device run fails with a message that reads like a driver fault, this column is
usually the answer — a previous run that did not exit, a notebook kernel still alive, or
a second agent session.

## Before capturing a profile

Check for contention. A second process holding the chip makes the capture fail, or
succeed while measuring interference:

```bash
tpu-info --process
```

## Chip generation

`tpu-info` reports the chip type, which is what every tiling and roofline calculation
depends on. Normalize it through the canonical table rather than string-matching:

```bash
python3 "${CLAUDE_PLUGIN_ROOT}/hooks/scripts/detect-tpu.py"
python3 "${CLAUDE_PLUGIN_ROOT}/hooks/scripts/detect-tpu.py" --chip v6e-8
```

That handles the spellings — `v5litepod` versus `v5e`, `trillium` for v6e, `tpu7x` for
Ironwood — and returns VMEM, MXU size, and HBM bandwidth alongside.

## Not guaranteed on Colab

`tpu-info` ships with libtpu, `jax[tpu]`, and PyTorch/XLA on Cloud TPU, but Colab does not
document its runtime package set. On Colab, probe rather than assume, and fall back to
`jax.devices()` — see `tpu-colab-provisioning`.

## Sources

See `SOURCES.md`.
