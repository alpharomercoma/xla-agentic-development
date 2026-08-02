---
name: tpu-profiling
description: |
  Capture TPU execution profiles with XProf for JAX and PyTorch/XLA workloads, and
  enumerate devices with tpu-info. Use when the user says "profile my TPU job", "capture
  a trace", "xprof", "jax.profiler", "start_trace", "xp.start_trace", "tensorboard
  profile TPU", "tpu-info", "how busy is my TPU", or needs a trace before performance
  analysis.
argument-hint: "[script or command to profile]"
---

# Capturing TPU profiles

**Your role: you are a capture operator. Produce a valid trace and hand it off. Do NOT
interpret it** — that is `tpu-profile-analysis`, and a diagnosis written while capturing
tends to be a diagnosis written from expectation rather than data.

## Check the cheap things first

Profiling is not the first tool. Two checks cost seconds and frequently make the profile
unnecessary:

**PyTorch/XLA?** Get the metrics report before anything else. A workload with `aten::`
CPU fallbacks is round-tripping to the host inside its device graph, and profiling it will
send you chasing the wrong thing. See `tpu-torch-xla-lowering`.

**Want to know if it's compute- or memory-bound?** `jax.jit(f).trace(x).lower().compile()
.cost_analysis()` gives FLOPs and bytes statically, with no profile at all. See
`tpu-hlo-artifacts`.

Profile when you need to know where measured time actually goes.

## Setup

```bash
pip install xprof
```

XProf moved to `openxla/xprof` and installs standalone — **TensorBoard is optional now**.
Think of TensorBoard as one container for the XProf tool suite rather than a prerequisite.

## Capture checklist

Every item here has produced a misleading trace for somebody. Confirm each before
capturing, not after.

1. **Warm the compilation cache.** A trace of step 0 measures the XLA compiler, not your
   model. Run several steps before starting the trace.
2. **Capture at least 3 steady-state steps.** A single step gives no variance estimate,
   so you cannot tell a real regression from noise.
3. **Annotate step boundaries**, or the trace is a wall of unlabelled operations.
4. **Record the chip generation and count** in the trace directory name. Analysis is
   meaningless without it — the same trace means different things on v5p and v6e.
5. **Make sure nothing else holds the chip.** Check `tpu-info`; a second process makes the
   capture fail or contend.
6. **PyTorch/XLA only:** `xp.Trace` measures **host-side** tracing time and must not wrap
   `torch_xla.sync()`. Doing so attributes device time to the wrong region.

## JAX

Programmatic, the usual case:

```python
import jax

# Warm up first -- do not profile the compiler.
for _ in range(5):
    out = step(state, batch)
out.block_until_ready()

with jax.profiler.trace("/tmp/profile"):
    for i in range(5):
        with jax.profiler.StepTraceAnnotation("train", step_num=i):
            out = step(state, batch)
    out.block_until_ready()      # required, or you capture an empty trace
```

**`block_until_ready()` is not optional.** JAX dispatch is asynchronous; without it the
trace closes before the device has done the work.

Attach to a long-running job instead:

```python
jax.profiler.start_server(9999)     # in the workload
```
```bash
python3 -m jax.collect_profile 9999 5000 --log_dir /tmp/profile   # 5000 ms
```

Or use `jax.profiler.start_trace(dir)` / `stop_trace()` when a context manager does not
fit. Finer control comes from `jax.profiler.ProfileOptions()`.

## PyTorch/XLA

```python
import torch_xla
import torch_xla.debug.profiler as xp

server = xp.start_server(9012)     # keep the reference alive

for _ in range(5):                  # warm up
    train_step()

xp.start_trace("/tmp/profile")
for i in range(5):
    with xp.Trace(f"step_{i}"):     # host-side annotation only
        train_step()
torch_xla.sync()                    # OUTSIDE the Trace block
xp.stop_trace()
```

Two constraints specific to torch_xla, both easy to get wrong:

- **`xp.Trace` measures host-side Python tracing time**, not device execution. It labels
  regions; it does not time the device.
- **It must not wrap `torch_xla.sync()`.** The sync is where device work is materialized,
  so enclosing it attributes that work to whatever region happens to contain it.

## Viewing

```bash
xprof --port 8791 /tmp/profile
```

For large traces or a remote host, the hosted path avoids shipping gigabytes:

```bash
pip install cloud-diagnostics-xprof
xprofiler create -z $ZONE -l $GCS_PATH
```

## Enumerating devices

```bash
tpu-info                 # chip type, count, HBM used/total, duty cycle, PIDs
tpu-info --streaming     # live
```

Two behaviors that look like faults and are not: utilisation reads 0% when no workload is
running, because the metrics come from libtpu; and **duty cycle is not MXU utilisation** —
a chip can be 100% busy doing entirely vector work.

## What lands on disk

A capture writes exactly **two** files:

```
/tmp/profile/plugins/profile/<session>/
    <host>.xplane.pb            the only real artifact
    <host>.trace.json.gz        Chrome Trace Event format, for chrome://tracing
```

**`xplane.pb` is the profile.** All 22 XProf tools — overview, roofline, op profile,
memory viewer — are computed from it lazily when requested and cached in
`.cached_tools.json`. Modern XProf does not even read `trace.json.gz`.

If you have seen a profile directory full of `.overview_page.pb`, `.kernel_stats.pb`,
`.input_pipeline.pb` and similar, that is the **TensorFlow 2.x layout and it is gone**.
Do not write tooling against it.

The `<session>` directory name is a timestamp of the form `YYYY_MM_DD_HH_MM_SS`, and you
will need it to address the profile from the XProf CLI.

## Handing off

Report the trace directory path, the chip generation and count, how many steps were
captured, whether warmup was excluded, and which framework produced it. Then stop.

`tpu-profile-analysis` takes it from there.

## Troubleshooting

| Symptom | Cause |
|---|---|
| Empty or tiny trace | Missing `block_until_ready()` (JAX) or `stop_trace()` never ran |
| Only compilation visible | No warmup; step 0 was captured |
| Operations unlabelled | No `StepTraceAnnotation` or `xp.Trace` |
| Capture fails to start | Another process holds the chip — check `tpu-info` |
| Device time in the wrong region (torch_xla) | `xp.Trace` wrapped `torch_xla.sync()` |
| Enormous trace file | Too many steps captured; 3–5 is plenty |

## References

- `references/jax-capture.md` — every JAX capture path and its options
- `references/torch-xla-capture.md` — torch_xla capture and its host-side caveat
- `references/tpu-info.md` — reading device state and contention
- `references/artifacts.md` — what lands on disk and which files matter
- `references/SOURCES.md` — upstream for every claim

## Related skills

| Skill | Use when |
|---|---|
| `tpu-profile-analysis` | You have a trace and need the diagnosis |
| `tpu-torch-xla-lowering` | PyTorch: check this *before* profiling |
| `tpu-hlo-artifacts` | You want structure or static FLOPs, not measured time |
| `tpu-env-setup` | No device visible |
