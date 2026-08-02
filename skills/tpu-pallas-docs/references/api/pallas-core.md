# Pallas core API

Backend-independent surface. Written against **JAX 0.11.0**; Pallas is experimental and
this moves between releases.

```python
from jax.experimental import pallas as pl
```

## `pl.pallas_call`

```python
pl.pallas_call(
    kernel,                    # callable taking Refs, returning None
    out_shape,                 # jax.ShapeDtypeStruct or a pytree of them
    *,
    grid=(),                   # tuple of ints
    in_specs=...,              # BlockSpec per input
    out_specs=...,             # BlockSpec per output
    scratch_shapes=(),         # scratch buffers passed after outputs
    input_output_aliases={},   # {input_index: output_index}
    interpret=False,           # run on CPU; see debugging
    debug=False,
    compiler_params=None,      # backend-specific knobs
)
```

Returns a callable with the same signature as a normal JAX function, and composes with
`jax.jit`, `jax.vmap`, and `jax.grad` (through a custom rule).

The kernel writes into its output `Ref`s and returns `None`. Values come out through the
refs, not the return.

```python
def add_kernel(x_ref, y_ref, o_ref):
    o_ref[...] = x_ref[...] + y_ref[...]

out = pl.pallas_call(
    add_kernel,
    out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
)(x, y)
```

## `pl.BlockSpec`

```python
pl.BlockSpec(block_shape=None, index_map=None, *, memory_space=None, indexing_mode=...)
```

`block_shape` is the slice of the array one grid step sees. `index_map` takes the grid
indices and returns **block** indices, not element indices — the element offset is
`block_index * block_shape`.

```python
# Row-block over a matrix: grid step i sees rows [i*128, (i+1)*128)
pl.BlockSpec((128, 512), lambda i, j: (i, j))

# Broadcast: every grid step sees the same block
pl.BlockSpec((128, 512), lambda i, j: (0, j))
```

Passing `None` for `block_shape` maps the whole array. A dimension of size `None` inside
`block_shape` squeezes that dimension out of the kernel's view.

Out-of-bounds blocks at ragged edges are padded on input and discarded on output, so a
non-dividing array size is handled — but the padding is real work, and on TPU it also
interacts with the (8,128) tiling rules. See `../architecture/memory-hierarchy.md`.

**TPU constraint:** the last two dimensions of `block_shape` must be divisible by 8 and
128 respectively, or equal the corresponding array dimensions.

## Grid

```python
pl.program_id(axis)     # this invocation's index along a grid axis
pl.num_programs(axis)   # extent of that axis
```

**On TPU the grid is sequential**, iterated in lexicographic order — the last axis varies
fastest. It is not a parallel grid. Two consequences:

1. When consecutive iterations map to the same input block, the HBM transfer is skipped.
   That is what makes accumulation efficient: put the reduction axis last and accumulate
   into a revisited output block.
2. Parallelism across Megacore requires telling the compiler which axes are independent —
   see `dimension_semantics` in `pallas-tpu-pipeline.md`.

## `pl.GridSpec`

Bundles grid and specs when you want to pass them as one object:

```python
pl.GridSpec(grid=(m, n), in_specs=[...], out_specs=...)
```

TPU adds `pltpu.PrefetchScalarGridSpec` for scalar prefetch — see
`pallas-tpu-pipeline.md`.

## Indexing helpers

```python
pl.ds(start, size)          # dynamic slice of static size
pl.dslice(start, size)      # alias
pl.load(ref, idx)           # explicit load
pl.store(ref, idx, val)     # explicit store
pl.when(predicate)          # decorator; run a block conditionally
```

`ref[...]` and `ref[a:b]` work directly for most cases; `pl.load`/`pl.store` exist for
masked and otherwise awkward accesses.

`pl.when` is the way to express "only on the first grid step" — the common shape for
zero-initializing an accumulator:

```python
@pl.when(pl.program_id(2) == 0)
def _():
    acc_ref[...] = jnp.zeros_like(acc_ref)
```

## Debugging

```python
pl.debug_print("i={} value={}", i, value)
```

Plus `interpret=True` on `pallas_call`, which runs the kernel as a scan over the grid on
CPU. On TPU, `pltpu.InterpretParams` gives a much richer simulation including race
detection — see `tpu-pallas-debugging`.

## Sources

See `../SOURCES.md`.
