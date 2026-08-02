# Memory spaces, DMA, and scratch

The API surface — memory-space names, `make_async_copy`, `scratch_shapes`, semaphore types —
is in `tpu-pallas-docs` → `references/api/pallas-tpu-memory.md`. This page is about when to
reach for each one.

## Default to automatic movement

`BlockSpec` with a `block_shape` and an `index_map` generates a double-buffered pipeline:
while grid step *i* computes, step *i+1*'s blocks are in flight. This is correct, it
overlaps, and it costs you nothing to write. **Most kernels should never call
`make_async_copy`.**

Switch to manual movement only when one of these is true:

- **The access pattern is data-dependent** in a way `index_map` cannot express even with
  scalar prefetch — for example a gather whose indices are computed inside the kernel body.
- **You need more than two buffers in flight** and `pl.Buffered` does not fit the structure.
- **You are writing a distributed kernel** with `make_async_remote_copy`.
- **The transfer must overlap a specific span of compute** that you are placing by hand,
  rather than the pipeline's automatic block boundaries.

Manual DMA is not faster than the generated pipeline for a regular access pattern. It is
more control and more ways to hang.

## The pl.ANY dereference error

`pl.ANY` means "compiler's choice of space, usually HBM." An `ANY` ref has no addressable
contents from inside the kernel, so indexing it is an error — this is the most common
first-kernel failure.

```python
# WRONG: x_hbm is an ANY ref, there is nothing to read
def kernel(x_hbm, o_ref):
    o_ref[...] = x_hbm[...] * 2.0

# RIGHT: DMA into a VMEM scratch buffer, wait, then read
def kernel(x_hbm, o_ref, buf, sem):
    copy = pltpu.make_async_copy(x_hbm, buf, sem)
    copy.start()
    copy.wait()
    o_ref[...] = buf[...] * 2.0

pl.pallas_call(
    kernel,
    out_shape=jax.ShapeDtypeStruct((256, 512), jnp.float32),
    in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
    out_specs=pl.BlockSpec((256, 512), lambda: (0, 0)),
    scratch_shapes=[pltpu.VMEM((256, 512), jnp.float32), pltpu.SemaphoreType.DMA],
)(x)
```

The fix is always the same shape: allocate a VMEM scratch of the right shape and dtype, copy
into it, wait, then use it. If you find yourself writing that boilerplate for a regular
pattern, you wanted a plain `BlockSpec` instead.

Note that `copy.start()` and `copy.wait()` must be called on the *same* copy object. Building
two `make_async_copy` objects with identical arguments and calling `.start()` on one and
`.wait()` on the other happens to work in current JAX because the descriptor is
value-identical, but it is fragile and reads badly — bind it to a name.

## Semaphore discipline

Every `start()` needs exactly one matching `wait()` on the same logical transfer. An
unmatched `start()` is a device hang that surfaces as a timeout with no useful message; an
extra `wait()` is a hang too. Neither is diagnosable from the error text.

Two habits keep this manageable. Bind each copy to a variable and keep start/wait in the same
lexical scope wherever possible. And when a copy must be started in one grid step and waited
in the next, comment the pairing explicitly — that is the pattern most likely to lose a wait
under later editing.

Use `pltpu.sync_copy(src, dst)` when you do not intend to overlap anything. It is start plus
wait, cannot be mismatched, and is the right choice for a one-off prologue copy.

`pltpu.InterpretParams` on CPU catches unmatched semaphores and races before you burn a
device timeout. Details in `tpu-pallas-debugging`.

## Scratch buffers

Scratch is declared in `scratch_shapes` and passed to the kernel **after** the outputs, in
declaration order. It persists across grid steps, which is exactly what makes accumulators
work, and it is **not zero-initialized** — reading it before writing gives you whatever was
in VMEM.

The accumulator idiom is therefore always paired with a `pl.when` guard on the first step of
the reduction axis:

```python
def kernel(x_ref, w_ref, o_ref, acc_ref):
    @pl.when(pl.program_id(2) == 0)
    def _():
        acc_ref[...] = jnp.zeros_like(acc_ref)

    acc_ref[...] += jnp.dot(x_ref[...], w_ref[...],
                            preferred_element_type=jnp.float32)

    # Write out only on the last K step, so the f32 accumulator is narrowed once.
    @pl.when(pl.program_id(2) == pl.num_programs(2) - 1)
    def _():
        o_ref[...] = acc_ref[...].astype(o_ref.dtype)
```

Two distinct patterns are worth separating. If the output block dtype already matches the
accumulation dtype and the output block is revisited across the reduction axis, you can skip
the scratch entirely and accumulate straight into `o_ref` — the revisit elides the fetch, so
`o_ref` behaves like a resident accumulator. Use explicit scratch when the accumulation dtype
differs from the output dtype, when you need more state than the output shape holds (running
max and running sum for online softmax), or when the output block is not revisited.

Scratch is also where semaphores live: `pltpu.SemaphoreType.DMA` for transfer completion and
`pltpu.SemaphoreType.REGULAR` for general synchronization, declared alongside VMEM buffers in
the same list.

## VMEM budgeting arithmetic

Everything simultaneously resident must fit:

```
sum(block_bytes * buffer_count) + scratch_bytes  <=  VMEM(generation)
```

`buffer_count` is 2 unless you raised it. Per-core VMEM: **v4 = 16 MiB** (plus ~128 MiB of
CMEM, which Pallas does not expose as a block target), **v5e = 128 MiB**, **v5p = 64 MiB**,
**v6e = 128 MiB**, **tpu7x = 64 MiB**. Note that v5p has *less* VMEM than v5e despite being
the larger chip — a kernel tuned on v5e can overflow on v5p.

Worked example, a bf16 matmul with an f32 accumulator at `bm = bn = bk = 1024`:

```
x block  (1024, 1024) bf16 = 2 MiB  x2 buffers =  4 MiB
w block  (1024, 1024) bf16 = 2 MiB  x2 buffers =  4 MiB
o block  (1024, 1024) bf16 = 2 MiB  x2 buffers =  4 MiB
acc scratch (1024, 1024) f32 = 4 MiB (1 copy)  =  4 MiB
                                        total  = 16 MiB
```

Against the generations: v5e and v6e take it with 112 MiB to spare, v5p and tpu7x take it
with 48 MiB to spare, and **v4 does not fit** — 16 MiB is the entire budget with nothing left
for compiler temporaries. On v4 you would halve to `bm = bn = bk = 512`, which lands at 4 MiB
total.

Overflow is a **compile-time** `RESOURCE_EXHAUSTED`, not a runtime failure, so it is cheap to
discover. It is still cheaper to compute it first:

```bash
python3 "${CLAUDE_PLUGIN_ROOT}/skills/tpu-pallas-writing/scripts/check_block_shapes.py" \
  --chip v4 --block 1024,1024 --dtype bfloat16 --buffers 2 --scratch 1024,1024:float32
```

Leave headroom. The formula accounts for your blocks and scratch, not for compiler-inserted
temporaries, so a budget that comes to exactly VMEM will not compile. Aim to land under about
80% of the generation's capacity.

## Keeping intermediates in VMEM

The single most common self-inflicted slowdown is round-tripping an intermediate through
HBM. If two operations are fused into one kernel, the intermediate should never leave VMEM —
that is the entire reason for writing the fused kernel. Two symptoms that it is leaking:

- The intermediate appears in `out_shape` "for debugging" and was never removed. Every
  element then costs a write and a read at HBM bandwidth.
- The kernel was split into two `pallas_call`s to make it easier to test. Fine while
  developing; the merge must actually happen before you claim a fusion win.

The bandwidth arithmetic makes this concrete. On v6e (1638 GBps), writing and re-reading a
1 GiB intermediate costs about 1.3 ms of pure HBM time. If the fused arithmetic takes less
than that, the round trip is the whole kernel.

Conversely, do not force something into VMEM that does not belong there. A weight matrix too
large to hold is not a candidate for a resident buffer; it is a candidate for a reduction
axis with revisiting, which gets you the reuse without the residency.

## PyTorch/XLA

Memory-space handling is entirely inside the JAX kernel, so nothing changes when driving from
torch_xla — `make_kernel_from_pallas` wraps a `pallas_call` that already carries its
`in_specs`, `scratch_shapes`, and memory spaces. The one front-end-specific consideration is
that a torch_xla graph break between two Pallas calls forces the intermediate to HBM, so the
"keep intermediates in VMEM" advice extends to not calling `.cpu()` or `.item()` between
kernels. See `tpu-torch-xla-lowering`.

## Sources

See `SOURCES.md`.
