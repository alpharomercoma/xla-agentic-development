# Pallas TPU memory spaces, DMA, and semaphores

```python
from jax.experimental.pallas import tpu as pltpu
```

Written against **JAX 0.11.0**. The spelling of memory spaces has moved between releases —
older code uses `pltpu.TPUMemorySpace.VMEM` where current code uses `pltpu.VMEM`. Probe
what the installed version exposes rather than assuming; `probe_colab_runtime.py` in
`tpu-colab-provisioning` reports this.

## Memory spaces

| Space | What it is | Constraint |
|---|---|---|
| `pl.ANY` | Compiler's choice, usually HBM | **Cannot be dereferenced.** DMA it somewhere first. |
| `pltpu.VMEM` | Vector memory, the default working space | 4 KiB transaction granularity |
| `pltpu.SMEM` | Scalar memory | **32-bit accesses only**; scalars, not arrays |
| `pltpu.SEMAPHORE` | Synchronization | Used with manual DMA |

Note the spelling: `pl.ANY` comes from the core namespace, the rest from `pltpu`.

The single most common first-kernel error is dereferencing an `ANY` ref:

```python
# WRONG -- ANY refs have no addressable contents
def kernel(x_hbm_ref, o_ref):
    o_ref[...] = x_hbm_ref[...]

# RIGHT -- copy into VMEM, then read
def kernel(x_hbm_ref, o_ref, scratch, sem):
    pltpu.make_async_copy(x_hbm_ref, scratch, sem).start()
    pltpu.make_async_copy(x_hbm_ref, scratch, sem).wait()
    o_ref[...] = scratch[...]
```

Assign a space through `BlockSpec`:

```python
pl.BlockSpec(memory_space=pl.ANY)               # stays in HBM, manual DMA
pl.BlockSpec((8, 128), lambda i: (i, 0), memory_space=pltpu.VMEM)
```

## Automatic versus manual movement

Most kernels should let `BlockSpec` handle it. Give a `block_shape` and an `index_map`,
and Pallas generates a double-buffered pipeline that overlaps the next block's fetch with
this block's compute. That is the default and it is usually right.

Reach for manual DMA when the access pattern is data-dependent, when you need more than
two buffers in flight, or when you are writing a distributed kernel.

## Manual DMA

```python
copy = pltpu.make_async_copy(src_ref, dst_ref, sem)
copy.start()
# ... unrelated work overlaps here ...
copy.wait()

pltpu.sync_copy(src_ref, dst_ref)   # blocking; start + wait
```

Every `start()` must have a matching `wait()`. An unmatched start is a hang, and it
manifests as a device timeout with no useful message. `pltpu.InterpretParams` catches
this on CPU — see `tpu-pallas-debugging`.

Allocate semaphores as scratch:

```python
pl.pallas_call(
    kernel,
    out_shape=...,
    scratch_shapes=[
        pltpu.VMEM((128, 512), jnp.float32),
        pltpu.SemaphoreType.DMA,
    ],
)
```

`pltpu.SemaphoreType.DMA` for transfer completion, `pltpu.SemaphoreType.REGULAR` for
general synchronization.

## Scratch buffers

Declared through `scratch_shapes` and passed to the kernel after the outputs:

```python
def kernel(x_ref, o_ref, acc_ref):        # acc_ref is scratch
    ...

pl.pallas_call(
    kernel,
    out_shape=jax.ShapeDtypeStruct((256, 256), jnp.float32),
    scratch_shapes=[pltpu.VMEM((256, 256), jnp.float32)],
)
```

Scratch persists across grid steps, which is what makes accumulator patterns work. It is
**not** zero-initialized — initialize explicitly on the first step with `pl.when`.

## VMEM budgeting

Everything resident must fit in VMEM simultaneously: every input block, every output
block, every scratch buffer, each multiplied by its buffer count (2 by default for
double buffering).

```
sum(block_bytes * buffer_count) + scratch_bytes  <=  VMEM(generation)
```

VMEM per TensorCore ranges from 16 MiB on v4 to 128 MiB on v5e and v6e. Exceeding it is a
compile-time `RESOURCE_EXHAUSTED`, not a runtime failure — see
`../architecture/tpu-generations.md` for the table and `tpu-pallas-debugging` for the
block-shrinking ladder.

## Sources

See `../SOURCES.md`.
