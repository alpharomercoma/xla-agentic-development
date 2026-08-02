---
name: tpu-torch-xla-lowering
description: |
  Diagnose PyTorch/XLA performance and correctness problems on TPU: CPU fallbacks from
  unlowered ops, graph recompilation from dynamic shapes, and lazy-tensor graph-boundary
  mistakes. Use when the user says "torch_xla is slow", "aten fallback", "PT_XLA_DEBUG",
  "metrics_report", "recompiling every step", "CompileTime", "why is my PyTorch TPU code
  slow", "mark_step", "torch_xla.sync", "dynamic shapes on TPU", "first step is fast then
  slow", or shows a torch_xla metrics dump.
argument-hint: "[training or inference script]"
---

# PyTorch/XLA lowering diagnosis

Three failure modes account for nearly all "torch_xla is slow" reports, and all three are
invisible in wall-clock timing alone. Each has a counter that names it directly.

## Get the metrics first

```bash
PT_XLA_DEBUG_LEVEL=2 python3 train.py 2>&1 | tee metrics.log
```

Or from inside the script, after a few steps:

```python
import torch_xla.debug.metrics as met
print(met.metrics_report())
```

`PT_XLA_DEBUG_LEVEL=2` gives automatic metrics plus compilation and execution analysis.
Level 1 skips execution analysis. `PT_XLA_DEBUG=1` is the legacy spelling of level 2.

**Do not start from a profile.** The metrics report answers "is the work even on the
device" in seconds, and a profile of a workload that is silently falling back to CPU will
send you chasing the wrong thing.

## Triage

| Signal in the report | Diagnosis | Section |
|---|---|---|
| Counters named `aten::…` | CPU fallback | [below](#aten-counters-mean-cpu-fallback) |
| `CompileTime` count grows every step | Recompilation | [below](#recompilation) |
| `ExecuteTime` count far exceeds step count | Graph fragmentation | [below](#graph-boundaries) |
| `CompileTime` huge but counted once | Normal cold start | Not a problem; warm the cache |
| `TransferFromServerTime` frequent | Host round-trips | [below](#graph-boundaries) |

## `aten::` counters mean CPU fallback

This is the sharpest diagnostic in the stack. **Any counter prefixed `aten::` is an
operation that XLA could not lower, so torch_xla executed it on the host CPU** — copying
tensors off the device, running eager PyTorch, and copying back, in the middle of your
device graph.

```
Counter: aten::_local_scalar_dense
  Value: 4096
```

Four thousand host round-trips. No amount of kernel tuning recovers that.

The workflow:

1. **List them and rank by count.** `metrics_diff.py` does this and, given two reports,
   flags counters that are new.
2. **Map each to a supported replacement** using `references/fix-catalog.md`.
3. **Re-measure the counter, not the wall clock.** The counter reaching zero is the proof
   the fallback is gone. Wall-clock improvement is confounded by everything else.

`aten::_local_scalar_dense` deserves its own note: it is what `.item()`, `float(tensor)`,
and `if tensor:` compile to. Each one forces the graph to execute so the host can read a
value. In a training loop that is one full synchronization per step, per call.

## Recompilation

XLA compiles per unique graph shape. Every new shape is a fresh compilation, and TPU
compilation is slow enough that a workload recompiling each step spends most of its time
in the compiler.

Diagnosis: `CompileTime` count climbs step over step instead of settling.

Causes, in order of frequency:

- **Variable sequence length or batch size.** Bucket or pad to a small set of fixed shapes.
  Padding to the next multiple of 128 also suits the hardware.
- **Data-dependent control flow** producing different graphs on different steps.
- **Shape-changing masks or gathers** whose output size depends on input values.

Persistent caching turns a repeated cost into a one-time one, but does not fix a workload
generating unbounded distinct shapes:

```python
import torch_xla.runtime as xr
xr.initialize_cache("/path/to/cache", readonly=False)   # before any computation
```

## Graph boundaries

torch_xla is lazy: operations accumulate into a graph that executes at a boundary. Where
the boundaries fall determines how much the compiler can fuse.

`torch_xla.sync()` marks a boundary explicitly. These force one implicitly, usually
unintentionally:

- `.item()`, `float(t)`, `int(t)`, `.cpu()`, `.numpy()`
- `print(tensor)`
- `if tensor > 0:` — Python control flow on a device value
- `.tolist()`, or iterating a tensor

The canonical mistake is accumulating a loss for logging:

```python
# Forces a sync every step
total_loss += loss.item()

# Keeps it on device; read once at the end
total_loss += loss.detach()
```

One `torch_xla.sync()` per training step is right. More than that means the graph is
fragmenting and the compiler is losing fusion opportunities across the pieces.

## Dumping the graph

When the metrics say the graph is wrong but not why:

```bash
XLA_IR_DEBUG=1 XLA_HLO_DEBUG=1 python3 train.py       # Python frames into the IR
XLA_SAVE_TENSORS_FILE=/tmp/graphs.txt XLA_SAVE_TENSORS_FMT=hlo python3 train.py
```

`XLA_SAVE_TENSORS_FMT` takes `text`, `dot`, or `hlo`. With `XLA_IR_DEBUG` the nodes carry
Python stack frames, which is what lets you map an unexpected operation back to the line
that created it. See `tpu-hlo-artifacts` for reading the result.

## Order of work

Fix in this order. Each step changes the measurements the next one depends on, so doing
them out of order means measuring noise.

1. **Eliminate `aten::` fallbacks.** Nothing else matters while tensors are round-tripping
   to the host.
2. **Stabilize shapes** so compilation happens once.
3. **Consolidate graph boundaries** to one sync per step.
4. **Then** profile — see `tpu-profiling`.
5. **Then** consider a custom kernel — see `tpu-pallas-writing`.

Writing a Pallas kernel for a workload that still has CPU fallbacks is optimizing the part
that was not the problem.

## References

- `references/aten-fallbacks.md` — finding them, and why the counter is the proof
- `references/fix-catalog.md` — unlowered operation to supported replacement
- `references/recompilation.md` — shape stability, bucketing, caching
- `references/graph-boundaries.md` — lazy tensors and where syncs come from
- `references/SOURCES.md` — upstream for every claim

## Related skills

| Skill | Use when |
|---|---|
| `tpu-hlo-artifacts` | Reading the dumped graph |
| `tpu-profiling` | Fallbacks and recompiles are gone; time to measure |
| `tpu-pallas-writing` | A specific operation needs a custom kernel |
| `tpu-env-setup` | `PJRT_DEVICE` is unset and nothing is on the TPU at all |
