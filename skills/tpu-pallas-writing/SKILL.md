---
name: tpu-pallas-writing
description: |
  Write and modify Pallas TPU kernels. Covers new kernels from PyTorch/NumPy/JAX or a
  natural-language description, editing existing kernels, adding shape and dtype support,
  refactoring grid and BlockSpec tiling, and calling Pallas kernels from PyTorch/XLA. Use
  when the user says "write a Pallas kernel", "pallas_call", "custom TPU kernel", "convert
  this to Pallas", "BlockSpec", "index_map", "tile this for TPU", "fuse these ops on TPU",
  "flash attention on TPU", "make this op faster on TPU", "call a Pallas kernel from
  PyTorch", or needs Pallas TPU API guidance for a kernel change.
argument-hint: "[operation, reference code, or existing kernel file]"
---

# Writing Pallas TPU kernels

## Check upstream first

**Before writing anything**, check whether the kernel already exists:

- `jax/experimental/pallas/ops/tpu/` — flash_attention, splash_attention, matmul,
  megablox (grouped matmul), paged_attention, ragged_paged_attention, all_gather
- [openxla/tokamax](https://github.com/openxla/tokamax) — autotuned attention, gated
  linear unit, ragged dot
- `torch_xla.experimental.custom_kernel` — `flash_attention`,
  `torch.ops.xla.paged_attention`, GMM, `ragged_paged_attention_v2`

If one covers the case, use it and say so. A hand-written attention kernel that is slower
than `splash_attention` is not a deliverable. Write a new kernel when the operation is
genuinely absent, when fusion across an unusual boundary is the point, or when the user
explicitly wants to learn.

## Quick start

```python
import jax, jax.numpy as jnp
from jax.experimental import pallas as pl

def add_kernel(x_ref, y_ref, o_ref):
    o_ref[...] = x_ref[...] + y_ref[...]

@jax.jit
def add(x, y):
    return pl.pallas_call(
        add_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(x.shape[0] // 256,),
        in_specs=[
            pl.BlockSpec((256, x.shape[1]), lambda i: (i, 0)),
            pl.BlockSpec((256, x.shape[1]), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((256, x.shape[1]), lambda i: (i, 0)),
    )(x, y)
```

The kernel writes into `o_ref` and returns `None`. `index_map` returns **block** indices,
not element offsets.

## Complexity assessment

Classify before reading anything, and read only what the tier calls for. Reading the full
reference set for an elementwise kernel wastes the context you need for the actual work.

**Simple** — elementwise, single reduction, activation, normalization. Use the Quick Start
shape and the API table below. **Skip the references entirely** and start writing. Consult
something only when stuck.

**Medium** — matmul, softmax, a fused chain, anything with a reduction axis. Read
`references/grid-and-blockspec.md` and `references/tiling.md` first.

**Complex** — attention, MoE, data-dependent indexing, multi-buffer pipelines, collectives.
Read those two plus `references/memory-and-dma.md` and `references/pipelining.md`.

Write the kernel structure first, then consult references for specific details. Reference
reading supplements coding; it does not precede it.

## Design the grid

Four TPU-specific facts drive every decision here. Get these wrong and the kernel is slow
or incorrect regardless of what else you do.

**The grid is sequential, in lexicographic order, last axis fastest.** It is not a parallel
GPU grid.

**Revisiting elides the fetch.** If consecutive grid steps map to the same input block,
the second HBM transfer is skipped. Put the reduction axis last and accumulate into a
revisited output block — that is the idiomatic accumulating matmul:

```python
def matmul_kernel(x_ref, w_ref, o_ref):
    @pl.when(pl.program_id(2) == 0)
    def _():
        o_ref[...] = jnp.zeros_like(o_ref)
    o_ref[...] += jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)

grid = (m_blocks, n_blocks, k_blocks)      # k last: it is the reduction axis
```

**Parallelism across Megacore is explicit.** `dimension_semantics=("parallel", "parallel",
"arbitrary")` marks which axes are independent. A reduction axis is `"arbitrary"` — calling
it `"parallel"` is a correctness bug. Megacore exists only on v4 and v5p.

**Ragged edges are handled but not free.** Out-of-bounds blocks are padded on input and
discarded on output, so a non-dividing size works — you just pay for the padding.

## Design the tiling

Only the **last two dimensions** map to vector registers. They must be divisible by 8 and
128, or equal the array's dimensions.

| Element width | Native register tile |
|---|---|
| 32-bit | (8, 128) |
| 16-bit (bf16) | (16, 128) |
| 8-bit | (32, 128) |

A `(4, 64)` block is not a cheap small block — it is a `(8, 128)` tile that is
three-quarters padding.

Match matmul tiles to the MXU: **128×128 through v5p, 256×256 from v6e**. A kernel tuned
for v5p leaves three quarters of a v6e MXU idle. Read the generation from the SessionStart
context or `tpu-info`; never hardcode it.

## Budget VMEM

Everything simultaneously resident must fit:

```
sum(block_bytes * buffer_count) + scratch_bytes  <=  VMEM(generation)
```

`buffer_count` is 2 by default. VMEM ranges from 16 MiB (v4) to 128 MiB (v5e, v6e). Check
before compiling rather than after:

```bash
python3 "${CLAUDE_PLUGIN_ROOT}/skills/tpu-pallas-writing/scripts/check_block_shapes.py" \
  --chip v6e --block 256,512 --dtype bfloat16 --buffers 2 --scratch 256,512:float32
```

## Choose memory spaces

Default to letting `BlockSpec` move data — it generates a double-buffered pipeline for
free. Reach for `pl.ANY` plus manual `pltpu.make_async_copy` only when the access pattern
is data-dependent or you need more than two buffers in flight.

**`pl.ANY` refs cannot be dereferenced.** DMA into VMEM first. This is the most common
first-kernel error.

## Operation mapping

| You want | Use |
|---|---|
| Elementwise arithmetic | `jnp` ops directly on `ref[...]` |
| Matmul | `jnp.dot(..., preferred_element_type=jnp.float32)` |
| Reduction | `jnp.sum/max/min` — **not** on integers |
| Conditional block | `@pl.when(pred)` |
| Dynamic-trip loop | `jax.lax.fori_loop` |
| Dynamic slice | `pl.ds(start, size)` |
| Data-dependent block choice | `pltpu.PrefetchScalarGridSpec` |
| Cross-device transfer | `pltpu.make_async_remote_copy` |

Not available: int4, integer reductions, most reshapes and transposes touching the last two
dimensions. See `tpu-pallas-docs` → `references/api/unsupported.md`.

## Precision

**f32 matmul rounds operands through bf16 by default.** This is the top cause of "the
kernel is correct but the numbers are wrong," and it does **not** reproduce under
`interpret=True`, because the CPU backend has no MXU.

```python
jnp.dot(a, b, preferred_element_type=jnp.float32)               # f32 accumulate
jax.lax.dot_general(a, b, dims, precision=jax.lax.Precision.HIGHEST)   # f32 multiply
```

`HIGHEST` costs roughly 3–6×. Choose deliberately and state which you chose.

## Verify — the hard gate

**Do not declare a kernel working until it matches a reference under `interpret=True`
*and* on device.** A kernel that compiles is not a kernel that is correct.

```bash
python3 "${CLAUDE_PLUGIN_ROOT}/skills/tpu-pallas-writing/scripts/run_interpret.py" my_kernel.py
```

Compute the reference with `jnp` on CPU (`jax.default_device(jax.devices("cpu")[0])`) or
with NumPy — not on the TPU, which would compile a second program and confuse both
attribution and profiling.

Use several complementary checks, not one: `allclose` with stated tolerances, max absolute
difference, relative Frobenius norm, and cosine similarity. A single metric hides
structured errors — a kernel can pass `allclose` while being wrong in one corner block.

For multi-stage kernels, validate stage by stage. A mismatch at the end of a five-stage
fused kernel is far harder to localize than a mismatch after stage two.

## Calling from PyTorch/XLA

```python
import torch_xla
from torch_xla.experimental.custom_kernel import jax_import_guard, make_kernel_from_pallas

jax_import_guard()          # MUST precede the jax import
import jax
```

Without the guard, JAX takes the chip lock and torch_xla never gets the device. Details in
`tpu-pallas-docs` → `references/api/torch-xla-bridge.md`.

## References

- `references/grid-and-blockspec.md` — grid design, index maps, sequential semantics
- `references/tiling.md` — (8,128) rules, MXU matching, layout choices
- `references/memory-and-dma.md` — memory spaces, manual DMA, scratch, VMEM budgeting
- `references/pipelining.md` — buffering, `emit_pipeline`, scalar prefetch
- `references/patterns.md` — matmul, softmax, layernorm, attention skeletons
- `references/from-pytorch.md` — translating torch and NumPy operations
- `references/SOURCES.md` — upstream for every claim

## Examples

- `examples/add.py` — minimal `pallas_call` with a grid
- `examples/matmul_accumulate.py` — sequential-grid accumulation over K
- `examples/softmax.py` — numerically stable row softmax
- `examples/torch_xla_bridge.py` — the same kernel driven from PyTorch/XLA

## Related skills

| Skill | Use when |
|---|---|
| `tpu-pallas-debugging` | It will not compile, hangs, or returns wrong numbers |
| `tpu-pallas-docs` | Looking up a signature or hardware detail |
| `tpu-profiling` | The kernel is correct and now needs measuring |
| `tpu-env-setup` | No device available |
