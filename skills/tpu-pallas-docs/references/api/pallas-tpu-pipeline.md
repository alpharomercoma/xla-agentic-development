# Pallas TPU pipelining

Written against **JAX 0.11.0**.

## The default pipeline

`pallas_call` with `grid` and `BlockSpec`s already generates a double-buffered pipeline:
while grid step *i* computes, step *i+1*'s blocks are being fetched. You get this for
free and it is usually enough.

Two behaviors worth knowing:

- **Revisiting elides the fetch.** If consecutive grid steps map to the same input block,
  the second transfer is skipped. Ordering the grid so the reduction axis varies fastest
  turns this into free accumulation.
- **Buffer count is configurable.** `pl.Buffered(buffer_count=N)` on a spec asks for more
  than two buffers in flight, at proportional VMEM cost.

```python
pl.BlockSpec((128, 512), lambda i, j, k: (i, k))          # default double buffering
pl.Buffered(buffer_count=3)                                # deeper pipeline
```

## `dimension_semantics`

Tells the compiler which grid axes carry no cross-iteration dependency, which is what
allows splitting across Megacore (v4 and v5p only):

```python
pl.pallas_call(
    kernel,
    grid=(m, n, k),
    compiler_params=pltpu.CompilerParams(
        dimension_semantics=("parallel", "parallel", "arbitrary"),
    ),
    ...
)
```

`"arbitrary"` is the safe default and the correct label for a reduction axis. Marking a
reduction axis `"parallel"` is a correctness bug, not a performance hint.

This buys nothing on v5e, v6e, or tpu7x, which have one TensorCore per device.

## `pltpu.emit_pipeline`

For a pipeline nested inside a kernel — typically an inner loop over a dimension the outer
grid does not cover:

```python
def outer_kernel(x_hbm, o_hbm):
    pltpu.emit_pipeline(
        inner_kernel,
        grid=(n_inner,),
        in_specs=[pl.BlockSpec((128, 512), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((128, 512), lambda i: (i, 0)),
    )(x_hbm, o_hbm)
```

Use it when the outer grid is already committed to something else — for example when the
outer level is `pl.core_map` over cores, or when working directly with `ANY` refs.

## Scalar prefetch

The mechanism for data-dependent indexing. Scalars are loaded into SMEM before the
pipeline starts, then made available to both the `index_map`s and the kernel body:

```python
grid_spec = pltpu.PrefetchScalarGridSpec(
    num_scalar_prefetch=1,          # leading args are prefetched scalars
    grid=(n_blocks,),
    in_specs=[pl.BlockSpec((block, dim), lambda i, sizes: (sizes[i], 0))],
    out_specs=pl.BlockSpec((block, dim), lambda i, sizes: (i, 0)),
)

pl.pallas_call(kernel, out_shape=..., grid_spec=grid_spec)(block_offsets, x)
```

The `index_map` receives the prefetched scalars as trailing arguments, so block selection
can depend on runtime data. This is how block-sparse kernels, MoE dispatch, and ragged
attention are written — without it, every index must be a compile-time function of the
grid position.

## Newer TPU features

Present in recent JAX; verify against the installed version before relying on them:

- `pl.core_map` — map a computation over cores explicitly
- `pl.Buffered(use_lookahead=True)` — lookahead prefetch
- `pl.BoundedSlice` — dynamic block shapes
- `pltpu.get_tpu_info` — query hardware parameters at trace time
- `oob_fill_mode` on `BlockSpec` — control out-of-bounds fill

## Choosing

| Situation | Use |
|---|---|
| Regular blocked access | Plain `BlockSpec` and grid |
| Accumulating over a reduction axis | Put it last; revisiting elides the fetch |
| Long dependency chains starving the pipeline | `pl.Buffered(buffer_count=3+)` |
| Inner loop the outer grid cannot express | `pltpu.emit_pipeline` |
| Block choice depends on runtime data | `PrefetchScalarGridSpec` |
| Two independent axes, v4 or v5p | `dimension_semantics=("parallel", ...)` |

## Sources

See `../SOURCES.md`.
