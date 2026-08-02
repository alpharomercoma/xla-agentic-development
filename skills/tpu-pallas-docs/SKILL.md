---
name: tpu-pallas-docs
description: |
  Look up Pallas TPU and TPU architecture documentation: API signatures, memory spaces,
  pipelining primitives, tiling rules, and per-generation hardware specs. Use when the
  user asks "what does pl.BlockSpec do", "pltpu API", "signature of make_async_copy",
  "how much VMEM does v5p have", "MXU size on v6e", "what is emit_pipeline", "look up
  <symbol>", "is <op> supported in Pallas", or needs any Pallas or TPU hardware
  reference.
argument-hint: "[symbol or question]"
context: fork
---

# Pallas and TPU documentation

Research `$ARGUMENTS` against this reference set. Find the relevant pages through the
indices below, read them, and answer with signatures and file references. Runs forked so
a documentation dig does not crowd out the caller's working context.

## Route the query

| Query looks like | Start at |
|---|---|
| A symbol: `pl.*`, `pltpu.*`, a function name | `references/indices/symbol-lookup.md` |
| "How do I …" | `references/indices/task-routing.md` |
| Hardware: VMEM, MXU, HBM, a generation name | `references/architecture/tpu-generations.md` |
| Memory spaces, what lives where | `references/architecture/memory-hierarchy.md` |
| Compute units, why a matmul shape matters | `references/architecture/mxu-and-vpu.md` |
| Pipelining, double buffering, prefetch | `references/api/pallas-tpu-pipeline.md` |
| Collectives, multi-device kernels | `references/api/pallas-tpu-distributed.md` |
| "Is X supported" | `references/api/unsupported.md` |
| Browse everything | `references/indices/hierarchical-toc.md` |

## Answering well

**Cite the page you used.** The caller cannot see what you read. A signature without a
source is unverifiable.

**Give the signature, not a paraphrase.** Argument names and order are the whole point of
an API lookup.

**Say which generation a claim is specific to.** MXU is 128×128 through v5p and 256×256
from v6e; VMEM ranges from 16 MiB to 128 MiB. An answer that omits the generation is
wrong half the time.

**Say when a page is documentation-derived rather than verified.** The Pallas API is
experimental and moves between releases. This corpus is written against **JAX 0.11.0**.
If the user's installed JAX differs, say the signature may have changed rather than
asserting it holds.

**Say when you do not know.** Some of this surface is genuinely undocumented upstream.
`references/SOURCES.md` marks what could not be verified. Reporting a gap is a useful
answer; inventing a signature is not.

## The facts most often gotten wrong

If the question touches any of these, lead with the correction — models reliably assert
the opposite:

- **The TPU Pallas grid is sequential**, iterated in lexicographic order. It is not a
  parallel GPU-style grid. Revisiting the same input block on consecutive iterations
  skips the HBM fetch, and that is the intended accumulation idiom rather than a race.
- **`pl.ANY` refs cannot be dereferenced.** DMA into VMEM or SMEM first.
- **Only the last two dimensions map to vector registers**, in (8,128) for 32-bit,
  (16,128) for 16-bit, (32,128) for 8-bit.
- **f32 matmul rounds through bf16 by default.** Request higher precision explicitly.
- **`jax_import_guard()` must be called before importing JAX** when driving Pallas from
  PyTorch/XLA, or JAX takes the chip lock and torch_xla never gets it.

## References

```
references/
├── indices/
│   ├── symbol-lookup.md        alphabetical pl.* / pltpu.* index
│   ├── task-routing.md         "I want to ..." to page
│   └── hierarchical-toc.md     full tree
├── api/
│   ├── pallas-core.md          pallas_call, BlockSpec, GridSpec, program_id
│   ├── pallas-tpu-memory.md    memory spaces, refs, DMA, semaphores
│   ├── pallas-tpu-pipeline.md  emit_pipeline, Buffered, scalar prefetch
│   ├── pallas-tpu-distributed.md  remote DMA, barrier semaphores, collective_id
│   ├── unsupported.md          what does not work, and the workaround
│   └── torch-xla-bridge.md     calling Pallas from PyTorch/XLA
├── architecture/
│   ├── tpu-generations.md      generated hardware table
│   ├── memory-hierarchy.md     HBM to VMEM to registers
│   └── mxu-and-vpu.md          compute units and the shapes they want
└── SOURCES.md                  upstream for every page, and what is unverified
```

## Related skills

| Skill | Use when |
|---|---|
| `tpu-pallas-writing` | Writing a kernel rather than looking something up |
| `tpu-pallas-debugging` | An error message needs decoding |
| `tpu-env-setup` | The question is about installation or hardware access |
