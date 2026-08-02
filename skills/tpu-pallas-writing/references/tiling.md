# Choosing block shapes and layouts

The hardware rationale for `(8, 128)` is in `tpu-pallas-docs` →
`references/architecture/memory-hierarchy.md`. This page is the decision procedure: given a
shape, a dtype, and a chip generation, what block do you actually write?

## The constraint, restated as a rule you can apply

Only the **last two dimensions** of a block map onto vector registers. Those two must each
be divisible by the native tile, or equal the array's corresponding dimension. Leading
dimensions are pure iteration and can be any size, including 1.

| Element width | Native tile | Sublane multiple | Lane multiple |
|---|---|---|---|
| 32-bit (f32, i32) | (8, 128) | 8 | 128 |
| 16-bit (bf16, f16) | (16, 128) | 16 | 128 |
| 8-bit (i8) | (32, 128) | 32 | 128 |

The lane dimension is always 128; only the sublane multiple changes with packing. This
matters when a kernel mixes dtypes: a bf16 input block and an f32 accumulator have different
sublane granularity, so a second-to-last block dimension of 16 satisfies both, while 8
satisfies only the f32 side.

## Why (4, 64) is worse than (8, 128)

A `(4, 64)` block does not use a quarter of a register tile — it occupies a **full** `(8,
128)` tile with three quarters of it padding. You pay full register pressure, full DMA
transaction cost, and full MXU issue cost for a quarter of the useful work. Halving a block
below the native tile never halves anything; it only wastes.

The corollary is that when VMEM is tight, you shrink the *leading* dimensions or the number
of buffers first, and only touch the last two dimensions in whole multiples of the native
tile. Going from `(256, 512)` to `(128, 512)` is a real halving. Going from `(8, 128)` to
`(4, 64)` is not a reduction at all.

## Matching the MXU

Matmul throughput comes from feeding the MXU full tiles. The systolic array is **128×128
through v5p** and **256×256 from v6e onward**. Cores carry 4 MXUs on v4, v5e, and v5p, and 2
on v6e and tpu7x — the later generations trade count for size.

The practical consequence is that a matmul block whose contracted and output dimensions are
multiples of 128 saturates a v5p MXU but only quarter-fills a v6e one. A kernel tuned with
`bk = bn = 128` on v5p will show a disappointing fraction of peak on v6e for no visible
reason. When retargeting v5p → v6e, step the matmul-relevant block dimensions up to
multiples of 256 and recheck the VMEM budget, which will also roughly quadruple for those
buffers.

Read the generation at runtime rather than hardcoding it:

```python
CHIP = detect_generation()                       # from the SessionStart context or tpu-info
MXU  = 256 if CHIP in ("v6e", "tpu7x") else 128

bk = MXU
bn = MXU * 2                                     # multiples of MXU are what matters
```

Never write a literal `128` into a matmul tiling decision without a comment saying which
generation it assumes.

## A tile-size derivation

Take `x (4096, 4096) bf16` times `w (4096, 4096) bf16`, f32 output, targeting v5e (128 MiB
VMEM, 128×128 MXU, no Megacore).

Start from the MXU: `bk` and `bn` should be multiples of 128. Start from the register tile:
`bm` should be a multiple of 16 for bf16 inputs and of 8 for the f32 output — 16 covers
both, and in practice you want it much larger so that the matmul has enough rows to amortize
the weight block.

Try `bm = 512, bk = 512, bn = 512`:

```
x block  (512, 512) bf16 = 512 KiB  x2 buffers = 1.0 MiB
w block  (512, 512) bf16 = 512 KiB  x2 buffers = 1.0 MiB
o block  (512, 512) f32  = 1.0 MiB  x2 buffers = 2.0 MiB
                                        total  = 4.0 MiB
```

Four MiB against 128 MiB is far under budget, which means the blocks are too small: each
grid step does `2 * 512^3 = 268 MFLOP` against `1.5 MiB` of traffic, and the grid has
`8 * 8 * 8 = 512` steps of pipeline overhead. Scale up to `bm = bn = 1024, bk = 1024`:

```
x block  (1024, 1024) bf16 = 2 MiB  x2 =  4 MiB
w block  (1024, 1024) bf16 = 2 MiB  x2 =  4 MiB
o block  (1024, 1024) f32  = 4 MiB  x2 =  8 MiB
                                  total = 16 MiB
```

Still comfortable, with 64 grid steps and eight times the arithmetic intensity per step. On
v4 (16 MiB VMEM) that configuration does not fit and you would land near `bm = bn = bk = 512`
instead — the same source, different constants, which is why the constants should come from
a generation lookup rather than being inlined.

The `check_block_shapes.py` script in this skill does this arithmetic for you; use it before
compiling rather than reading a `RESOURCE_EXHAUSTED` afterwards.

## Layout: keep the last two dimensions stable

Reshapes and transposes that touch the last two dimensions are real data movement through
the vector unit, and many of them are outright unsupported. Reshapes of leading dimensions
are metadata edits and cost nothing. Design so that the two dimensions you care about
performance-wise are the last two, and never need to swap.

Concretely, that means:

- **Make the last dimension contiguous and a multiple of 128.** A non-contiguous last
  dimension turns every block fetch into a strided DMA, and VMEM transactions are 4 KiB
  granular, so a strided fetch wastes most of each transaction.
- **Put the reduction dimension of a matmul in a position where you can contract without
  transposing.** `jax.lax.dot_general`'s `dimension_numbers` can contract over a
  non-standard axis; that is far cheaper than materializing a transpose to make it look
  standard.
- **Move batch-like axes to the front.** They cost nothing there and cost a lot as the last
  two.

## When to ask the user to change a layout

Sometimes the right fix is not in the kernel. Raise it with the user when:

- The tensor's last dimension is small and awkward — a head dimension of 80, say. Padding to
  128 outside the kernel, once, is usually cheaper than every kernel in the pipeline paying
  a 37% padding tax forever.
- The kernel would need a last-two-dimension transpose that the producing op could have
  emitted directly. Ask for the producer to emit the transposed layout instead.
- The data is stored channel-last when the arithmetic wants channel-second-to-last, or vice
  versa. This is a whole-model decision, not a kernel decision.

State the cost concretely when you raise it — "a head dim of 80 means 37.5% of every MXU
tile is padding" is actionable in a way that "the layout is suboptimal" is not.

## Mixed dtypes and accumulators

Inputs in bf16 with an f32 accumulator is the standard configuration. The accumulator is
twice the bytes of an equally shaped input block, which is easy to forget in the budget —
the output block in the worked example above is the single largest consumer. If VMEM is
tight, an f32 accumulator held in `scratch_shapes` and a bf16 output block is a valid
trade, since only the final write-back is narrowed.

Do not narrow the accumulator to bf16 to save VMEM in a kernel with a long reduction. A
4096-long K reduction accumulated in bf16 loses several bits; that is a numerics decision
disguised as a memory decision.

## Quick checklist

1. Last dimension: multiple of 128, contiguous.
2. Second-to-last: multiple of 8/16/32 by dtype; larger is better until VMEM says no.
3. Matmul dimensions: multiples of the generation's MXU size.
4. Leading dimensions: whatever is convenient, often 1.
5. Sum `block_bytes * buffer_count` plus scratch; compare to the generation's VMEM.
6. If well under budget, grow the blocks — pipeline overhead is per grid step.

## Sources

See `SOURCES.md`.
