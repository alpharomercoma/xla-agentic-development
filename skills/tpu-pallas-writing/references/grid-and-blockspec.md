# Designing a grid and index maps

Signatures for `pl.pallas_call`, `pl.BlockSpec`, and `pl.GridSpec` live in `tpu-pallas-docs`
→ `references/api/pallas-core.md`. This page is about how to *choose* a grid, not what the
arguments are called.

## Start from the output, not the input

Pick the grid by asking which piece of the **output** one grid step should produce. A grid
step that produces a well-defined output block gives you an obvious `out_specs`, and the
input specs then follow from whatever that block needs to read. Starting from the inputs
instead usually produces a grid where several steps write the same output element, which
on a sequential grid means read-modify-write ordering you have to reason about by hand.

The exception is a reduction, where by construction many steps contribute to one output
block. That case is handled by making the reduction the *last* grid axis, below.

## Grid order: the reduction axis goes last

The TPU grid is sequential and iterated in lexicographic order, last axis fastest. This is
not an implementation detail you can ignore — it is the mechanism that makes accumulation
cheap. When two consecutive grid steps map to the same block of an input or output, Pallas
skips the second HBM transfer, because the block is already sitting in VMEM.

So if the grid is `(m, n, k)` with `k` last, then for fixed `(i, j)` the whole `k` sweep
revisits the same output block. The output block is fetched once, accumulated into
`k_blocks` times, and written back once. Reorder to `(k, m, n)` and every one of those
accumulation steps becomes a separate HBM round trip for the output block, which for a
typical matmul is a multiple-fold slowdown on a memory-bound shape.

The rule generalizes: **put the axis with the most reuse last.** For a reduction that is
always the reduction axis. For a broadcast-heavy kernel it may be the axis whose input
block does not change.

## Writing an index_map

`index_map` receives the grid indices and returns **block** indices. The element offset is
`block_index * block_shape` in each dimension. The most common error in a first kernel is
returning element offsets — `lambda i: (i * 128, 0)` instead of `lambda i: (i, 0)` — which
silently reads far outside the intended region or trips a padded-block path.

Three shapes cover almost everything:

```python
grid = (m_blocks, n_blocks, k_blocks)

# Tile along two of the three axes; ignore the third.
pl.BlockSpec((bm, bk), lambda i, j, k: (i, k))   # x: depends on m and k, not n
pl.BlockSpec((bk, bn), lambda i, j, k: (k, j))   # w: depends on k and n, not m
pl.BlockSpec((bm, bn), lambda i, j, k: (i, j))   # o: revisited across all k
```

An index_map that ignores a grid axis is how you express "this operand does not vary along
that axis." Combined with last-axis-fastest ordering, ignoring the last axis is exactly the
condition under which the fetch is elided.

**Broadcasting a block** is a constant index. A per-column bias vector shaped `(1, N)` that
every row block needs is `pl.BlockSpec((1, bn), lambda i, j: (0, j))` — the leading index is
pinned to block 0 regardless of `i`. Pinning an index to a constant is also how you feed a
kernel a small lookup table or a set of learned scales without adding a grid axis for it.

## dimension_semantics

`dimension_semantics` marks which grid axes carry no cross-iteration dependency, letting the
compiler split them across Megacore. Megacore exists only on **v4 and v5p**; on v5e, v6e,
and tpu7x the annotation is inert and costs nothing but also buys nothing.

Decide per axis by asking whether two different values of that index could execute
simultaneously without either reading state the other wrote:

- An axis that only selects independent output blocks is `"parallel"`.
- A reduction axis is `"arbitrary"`. Always. Marking it `"parallel"` is a **correctness
  bug**, not a performance hint — two cores would accumulate into the same block.
- An axis carrying a sequential dependency (a scan, a running state in scratch) is
  `"arbitrary"`.

When unsure, use `"arbitrary"`. It is the safe default and the cost is at most losing
Megacore splitting on two generations.

## Ragged edges

Blocks that run past the end of an array are padded on input and discarded on output, so a
non-dividing size compiles and produces correct results. The cost is real, though: the
padded lanes consume bandwidth and MXU cycles like any other data. A `(4096, 4097)` array
tiled at `(256, 512)` pays for a nearly-empty final column block on every row step.

Two responses are usually better than accepting the padding. Pad the tensor once outside
the kernel, so the cost is paid once instead of per call in a training loop. Or choose a
block size that divides the awkward dimension — a `(256, 257)` tail is much better served by
a block whose last dimension is a divisor of 257's neighborhood after padding to 384 than by
forcing 512.

## Worked example: batched matmul

`x` is `(B, M, K)`, `w` is `(K, N)`, output `(B, M, N)`. The batch and `M`/`N` axes are
independent; `K` reduces.

```python
grid = (B, M // bm, N // bn, K // bk)          # K last: it is the reduction axis

in_specs = [
    # x: (b, m, k) -> the leading batch dim is a real block dim of size 1
    pl.BlockSpec((1, bm, bk), lambda b, i, j, k: (b, i, k)),
    # w is not batched, so the map simply has no b term
    pl.BlockSpec((bk, bn),    lambda b, i, j, k: (k, j)),
]
out_specs = pl.BlockSpec((1, bm, bn), lambda b, i, j, k: (b, i, j))

compiler_params = pltpu.CompilerParams(
    dimension_semantics=("parallel", "parallel", "parallel", "arbitrary"),
)
```

The `w` block does not depend on `b` or `i`, so as the grid sweeps `i` for a fixed `(b, j)`
the weight block is refetched at each `i` step — reuse is lost because `i` is not adjacent
to the reuse. If `w` is small enough to stay resident, moving `j` outward (`grid = (B, N//bn,
M//bm, K//bk)`) restores it. This kind of reordering is the main tuning knob available once
block shapes are fixed.

## Worked example: row softmax

Softmax over the last axis of an `(R, C)` array reduces along `C`, and every output element
in a row depends on the whole row. If `C` fits in VMEM, the cleanest grid is one-dimensional
over rows with the full row as the block:

```python
grid = (R // br,)
in_specs  = [pl.BlockSpec((br, C), lambda i: (i, 0))]
out_specs =  pl.BlockSpec((br, C), lambda i: (i, 0))
```

There is no reduction *grid* axis here at all — the reduction happens inside the kernel body
over a block that already contains the whole row. That is preferable whenever it fits,
because an in-kernel `jnp.max`/`jnp.sum` over a VMEM-resident block costs no extra HBM
traffic, whereas a grid axis over column blocks forces the two-pass or online-softmax
structure (see `patterns.md`).

Only when `C` is too large for VMEM do you add a column grid axis, and then the axis is a
reduction axis and must be last and `"arbitrary"`.

## Common mistakes

**Assuming the grid is parallel.** Code written for a CUDA-style grid, where each program
independently writes its own slice, is often accidentally correct but slow on TPU. Code that
assumes independent accumulators is simply wrong.

**Marking a reduction axis `"parallel"`.** Produces wrong numbers on v4 and v5p and correct
numbers everywhere else, which makes it a nasty bug to catch — it will pass your v6e test.

**Element offsets in index_map.** Returns block indices. If a kernel reads plausible-looking
but wrong data, check this first.

**A grid axis that should have been a block dimension.** Adding a grid axis over something
that fits in VMEM costs pipeline steps and HBM round trips for no benefit. Prefer a larger
block until VMEM says no.

**Forgetting that leading dimensions are free but the last two are not.** A `(1, bm, bk)`
block is fine; a block whose last two dims are `(4, 64)` is three-quarters padding. See
`tiling.md`.

## PyTorch/XLA

The grid and specs are identical — `make_kernel_from_pallas` wraps the same JAX kernel and
`pallas_call` configuration, and the `shape_fn` describes only the outputs. Nothing about
grid design changes with the front-end. The bridge details are in `tpu-pallas-docs` →
`references/api/torch-xla-bridge.md`.

## Sources

See `SOURCES.md`.
