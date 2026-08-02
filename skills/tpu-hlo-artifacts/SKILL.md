---
name: tpu-hlo-artifacts
description: |
  Dump and read XLA compiler artifacts for TPU: HLO text, proto and HTML dumps, StableHLO
  from jax.jit lowering, optimized HLO from compilation, cost_analysis FLOP and byte
  estimates, and the persistent compilation caches. Use when the user says "dump HLO",
  "xla_dump_to", "StableHLO", "what did XLA compile this to", "cost analysis", "FLOPs of
  this function", "why did this fuse", "did this fuse", "compilation cache", "recompiling
  every step", or needs to inspect the compiled graph.
argument-hint: "[python file or jitted function]"
---

# XLA compiler artifacts on TPU

## There is no NEFF equivalent

If you are coming from Trainium, the mental model does not carry over. Neuron produces a
NEFF — a single portable compiled artifact you can hand to a profiler. TPU has no such
file. The pipeline is:

```
framework → StableHLO → HLO → optimized HLO → LLO → machine code in TPU IMEM
```

What you can actually hold is the **HLO at various stages** as a dump, and the serialized
PJRT executable inside the compilation cache. Everything below works with the dumps.

## Getting a dump

```bash
XLA_FLAGS="--xla_dump_to=/tmp/hlo --xla_dump_hlo_as_text" python3 model.py
```

Identical under JAX and PyTorch/XLA — it is an XLA-level flag, not a framework one.
`--xla_dump_to` alone implies text output.

| Flag | Gives you |
|---|---|
| `--xla_dump_hlo_as_text` | Human-readable `.txt`, the default and usually what you want |
| `--xla_dump_hlo_as_proto` | `.pb`, for programmatic parsing |
| `--xla_dump_hlo_as_html` | Interactive fusion graph in a browser |
| `--xla_dump_hlo_pass_re=REGEX` | Per-pass dumps; use to find which pass changed something |
| `--xla_dump_hlo_snapshots` | HLO plus input data, so a compilation can be replayed |

A dump directory contains one set of files per compiled module. The two that matter are
`*.before_optimizations.txt` (what you asked for) and `*.after_optimizations.txt` (what
XLA decided to run). Comparing them is how you learn what the compiler did.

```bash
python3 "${CLAUDE_PLUGIN_ROOT}/skills/tpu-hlo-artifacts/scripts/dump_hlo.py" --index /tmp/hlo
```

## Three levels of IR from JAX

Without setting any flags, and without running the computation:

```python
lowered = jax.jit(f).trace(x).lower()
print(lowered.as_text())              # StableHLO -- portable, pre-optimization

compiled = lowered.compile()
print(compiled.as_text())             # optimized HLO -- what actually runs
print(compiled.cost_analysis())       # FLOPs and bytes, statically
```

**`cost_analysis()` is the cheapest useful measurement in the stack.** It gives FLOP and
byte counts without executing anything, which is enough to place a workload on the
roofline and decide whether it is compute- or memory-bound before you profile:

```
arithmetic intensity = flops / bytes accessed
ridge point          = peak FLOPs / HBM bandwidth      (see tpu-pallas-docs)
```

Below the ridge point the workload is memory-bound and more arithmetic is free. Above it,
it is compute-bound. Getting this from a static analysis costs seconds and often redirects
the whole investigation.

For PyTorch/XLA the equivalent path is `XLA_SAVE_TENSORS_FMT=hlo` with
`XLA_SAVE_TENSORS_FILE` — see `tpu-torch-xla-lowering`.

## Reading optimized HLO

You are looking for four things, in this order:

**Did it fuse?** Adjacent elementwise operations should appear inside one `fusion`
instruction. A chain of separate operations, each reading and writing HBM, is the most
common avoidable slowdown.

**Is there `convert` mass?** Many or large `convert` operations mean dtype churn — values
being promoted and demoted repeatedly. Usually a mixed-precision setup where one operation
forces f32 and drags its neighbours along.

**Is there `copy` or `transpose` mass?** Layout fights. XLA inserted data movement to
reconcile two operations that wanted different layouts. Often fixable by reordering
dimensions upstream.

**What are the collectives?** `all-reduce`, `all-gather`, `reduce-scatter`,
`collective-permute`. Check they are where you expect and that nothing surprising is
synchronizing.

`hlo_diff.py` compares two dumps by operation census rather than text, which is what you
want when checking whether a change did what you intended:

```bash
python3 "${CLAUDE_PLUGIN_ROOT}/skills/tpu-hlo-artifacts/scripts/hlo_diff.py" \
  /tmp/hlo-before/module.after_optimizations.txt \
  /tmp/hlo-after/module.after_optimizations.txt
```

A text diff of two HLO dumps is unreadable — instruction names are regenerated on every
compilation, so almost every line differs.

## Compilation caches

A cold cache makes the first run slow in a way that looks exactly like a performance
regression. Enable persistence before drawing any conclusion about compile time.

```python
# JAX
jax.config.update("jax_compilation_cache_dir", "/path/to/cache")

# PyTorch/XLA -- before any computation
import torch_xla.runtime as xr
xr.initialize_cache("/path/to/cache", readonly=False)
```

JAX keys the cache on unoptimized HLO plus jaxlib version, XLA flags, and topology, so
changing a flag correctly invalidates it. `jax_persistent_cache_min_compile_time_secs`
(default 1.0) controls what is worth caching.

Under multi-process `xmp.spawn`, each process needs its own cache path.

## When to reach for this

| Question | Answer |
|---|---|
| "Is this compute- or memory-bound?" | `cost_analysis()`, no profile needed |
| "Did my fusion actually happen?" | Optimized HLO, look for the `fusion` instruction |
| "Why is there a transpose I did not write?" | Optimized HLO, look for layout mismatch |
| "Why does this recompile?" | `tpu-torch-xla-lowering` for the counter, then dumps per shape |
| "Where does wall-clock time go?" | Not here — `tpu-profiling` |

HLO tells you what will run. It does not tell you how long anything took.

## References

- `references/dump-flags.md` — the full flag surface and what each produces
- `references/reading-hlo.md` — instruction vocabulary, fusion, layouts, collectives
- `references/cost-analysis.md` — static FLOP and byte estimation, roofline placement
- `references/caches.md` — persistent caching for both front-ends
- `references/SOURCES.md` — upstream for every claim

## Related skills

| Skill | Use when |
|---|---|
| `tpu-profiling` | You need measured time, not compiled structure |
| `tpu-torch-xla-lowering` | Recompilation or CPU fallbacks in PyTorch |
| `tpu-pallas-writing` | The fix is a custom kernel |
| `tpu-pallas-docs` | Hardware figures for the roofline |
