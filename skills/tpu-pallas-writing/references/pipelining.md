# Pipelining

API details for `pl.Buffered`, `pltpu.emit_pipeline`, `dimension_semantics`, and
`pltpu.PrefetchScalarGridSpec` are in `tpu-pallas-docs` →
`references/api/pallas-tpu-pipeline.md`. This page is about diagnosing and shaping the
pipeline you get.

## What you get for free

Every `pallas_call` with a grid is already a double-buffered software pipeline. Pallas
allocates two buffers per block-mapped operand and issues the fetch for grid step *i+1*
while step *i* computes. There is no flag to turn this on and no reason to reimplement it.

The pipeline runs at the pace of the slower of two streams: HBM transfers and compute. In
steady state, a well-shaped kernel has the transfer for the next block completing before the
current block's compute finishes, so the transfer time is fully hidden. When it does not, the
compute units idle waiting on DMA — a **starved** pipeline.

## When to raise buffer_count

`pl.Buffered(buffer_count=N)` asks for more than two buffers in flight, at proportional VMEM
cost: three buffers on a 4 MiB block is 12 MiB instead of 8 MiB.

Raise it when the fetch latency for one block exceeds the compute time for one block by more
than the pipeline can absorb with a single lookahead. Two situations produce that:

- **Small blocks with long dependency chains.** If each grid step's compute is short, one
  block of lookahead is not enough runway to cover DMA latency. Prefer growing the block
  first — larger blocks improve arithmetic intensity *and* give the pipeline more time — and
  only raise the buffer count when VMEM or the problem shape prevents growing further.
- **Irregular transfer sizes.** When some blocks are much larger than others (ragged inputs,
  variable sequence lengths), a deeper queue smooths the variance.

Do not raise it as a reflex. Three buffers on a kernel that was never starved just costs
50% more VMEM for the affected operands, which may force the blocks back down and make things
worse.

## Recognizing a starved pipeline

The diagnosis is a comparison, not a feeling. Compute the two candidate lower bounds for one
grid step:

```
transfer_time = sum(bytes fetched per step) / HBM_bandwidth
compute_time  = FLOPs per step / peak_FLOPs
```

If measured step time tracks `transfer_time` and `transfer_time > compute_time`, the kernel
is memory-bound and no amount of buffering helps — the fix is arithmetic intensity: larger
blocks, better reuse ordering, or fusing more work into the same kernel. If measured step
time substantially exceeds *both*, the pipeline is not overlapping and buffering or block
size is the lever.

HBM bandwidth by generation, for the numerator: **v4 = 1200**, **v5e = 800**, **v5p = 2765**,
**v6e = 1638**, **tpu7x = 7380** GBps. These are vendor peaks — use them for ratios, not to
claim an attainable rate.

Symptoms that point at the pipeline rather than at the arithmetic:

- Step time is nearly independent of block size over a range where FLOPs per step is growing
  quadratically. That is fetch-dominated.
- The first few grid steps are much slower than steady state and the grid is short. The
  pipeline prologue is not being amortized; the grid has too many steps of too little work,
  or too few steps to reach steady state.
- Adding a second consumer of an already-fetched block costs nothing. That is idle compute
  under a saturated fetch stream.

Actual attribution needs a profile; see `tpu-profiling`. Do not report a pipeline diagnosis
from arithmetic alone.

## Interaction with the VMEM budget

Buffer count multiplies into the budget directly:

```
sum(block_bytes * buffer_count) + scratch_bytes  <=  VMEM(generation)
```

So there is a real trade between block size and pipeline depth, and they pull in opposite
directions on the same budget. Given a fixed VMEM, doubling the buffer count means halving
total block bytes, which usually means halving one block dimension — and a halved block does
half the work per step, needing *more* lookahead. Work the arithmetic before changing either.

The general ordering: grow blocks until VMEM is around 80% full at `buffer_count=2`, measure,
and only then consider trading block size for depth.

## emit_pipeline for nested loops

`pltpu.emit_pipeline` builds a pipeline *inside* a kernel body, over a dimension the outer
grid does not cover. Reach for it when the outer grid is already committed to something the
inner iteration cannot join:

- The outer level is `pl.core_map` over cores.
- The kernel receives `pl.ANY` refs and you want the same block-and-double-buffer machinery
  against HBM refs manually.
- The inner iteration count or block mapping depends on outer-loop state in a way a single
  flat grid would have to over-approximate.

```python
def outer_kernel(x_hbm, o_hbm):
    def inner(x_ref, o_ref):
        o_ref[...] = jnp.tanh(x_ref[...])

    pltpu.emit_pipeline(
        inner,
        grid=(n_inner,),
        in_specs=[pl.BlockSpec((256, 512), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((256, 512), lambda i: (i, 0)),
    )(x_hbm, o_hbm)
```

The inner pipeline has its own buffers, which come out of the same VMEM budget as the outer
kernel's. Budget both. If a flat grid can express the iteration, use a flat grid — it is
simpler and the compiler sees more.

## Scalar prefetch for data-dependent indexing

`pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=N)` loads the leading `N` arguments into
SMEM before the pipeline starts and makes them available to both the `index_map`s and the
kernel body. This is what lets block selection depend on runtime data while still keeping the
prefetch pipeline — the indices are known early enough that the DMA for step *i+1* can still
be issued during step *i*.

Without it, every index must be a compile-time function of the grid position, which rules out
block-sparse structure, MoE dispatch, ragged sequences, and paged attention.

Prefetched scalars live in SMEM, which is roughly 1 MiB and **32-bit only**. Index arrays are
int32 and small; that is the intended use. Do not try to prefetch data.

### Worked example: block-sparse row gather

Suppose a block-sparse matmul where each output row block only needs a runtime-determined
subset of `K` blocks. `k_indices` is an int32 array giving, for each output row block, which
`K` blocks are nonzero; `n_active` gives how many.

```python
def kernel(k_indices, n_active, x_ref, w_ref, o_ref, acc_ref):
    # k_indices and n_active arrive first because they are the prefetched scalars.
    i = pl.program_id(0)
    s = pl.program_id(1)

    @pl.when(s == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    # Steps past this row block's nonzero count contribute nothing.
    @pl.when(s < n_active[i])
    def _():
        acc_ref[...] += jnp.dot(x_ref[...], w_ref[...],
                                preferred_element_type=jnp.float32)

    @pl.when(s == pl.num_programs(1) - 1)
    def _():
        o_ref[...] = acc_ref[...].astype(o_ref.dtype)


grid_spec = pltpu.PrefetchScalarGridSpec(
    num_scalar_prefetch=2,                       # k_indices, n_active
    grid=(m_blocks, max_active),                 # sparse axis last: it is the reduction
    in_specs=[
        # The x block depends on the *runtime* index, not on s directly.
        pl.BlockSpec((bm, bk), lambda i, s, ki, na: (i, ki[i, s])),
        pl.BlockSpec((bk, bn), lambda i, s, ki, na: (ki[i, s], 0)),
    ],
    out_specs=pl.BlockSpec((bm, bn), lambda i, s, ki, na: (i, 0)),
    scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
)

pl.pallas_call(kernel, out_shape=..., grid_spec=grid_spec)(k_indices, n_active, x, w)
```

Three things to notice. The `index_map`s receive the prefetched arrays as trailing arguments
in declaration order. The grid is rectangular at `max_active`, so rows with fewer nonzeros
run masked-out steps — the padding is bounded by the ragged-ness of the sparsity pattern, and
if that variance is large, sorting rows by `n_active` before the call reduces it a lot. And
the sparse axis is still last, because it is still the reduction axis and still wants the
revisit behavior on the output block.

## PyTorch/XLA

Pipeline configuration is inside the JAX kernel and passes through `make_kernel_from_pallas`
unchanged, including `PrefetchScalarGridSpec` — the prefetched scalars simply become leading
tensor arguments on the torch side, and must be int32 tensors already on the XLA device.
Materializing indices with `.cpu()` to compute them in Python forces a graph break and
serializes the whole pipeline; compute them on device.

## Sources

See `SOURCES.md`.
