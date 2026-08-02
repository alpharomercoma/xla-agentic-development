# TPU memory hierarchy

```
HBM  ──DMA──▶  VMEM  ──▶  vector registers  ──▶  MXU / VPU
                SMEM  ──▶  scalar registers
```

Per-generation capacities are in `tpu-generations.md`.

## The levels

**HBM** — chip-level main memory, 16 GiB (v5e) to 192 GiB (tpu7x). Everything starts and
ends here. Bandwidth ranges from 800 GBps to 7380 GBps, and it is the resource a
memory-bound kernel is bound by.

**VMEM** — the software-managed vector scratchpad, 16 MiB (v4) to 128 MiB (v5e, v6e).
This is where kernel working sets live. It is not a cache: nothing arrives here unless a
DMA or a `BlockSpec` puts it here. Transactions are 4 KiB granular, so many small
transfers waste bandwidth.

**CMEM** — v4 only, roughly 128 MiB of additional on-chip memory. Later generations
dropped it in favor of larger VMEM.

**SMEM** — scalar memory, ~1 MiB. **32-bit accesses only.** Holds loop bounds, offsets,
and prefetched indices — not arrays.

**Vector registers** — 2D, and this is the level that dictates block shapes.

## Why blocks are shaped (8, 128)

Vector registers are two-dimensional: **sublanes × lanes**, natively (8, 128) for 32-bit
elements. Only the **last two dimensions** of an array map onto these; leading dimensions
are just iteration.

Packed types fit more per register:

| Element width | Register tile |
|---|---|
| 32-bit (float32, int32) | (8, 128) |
| 16-bit (bfloat16, float16) | (16, 128) |
| 8-bit (int8) | (32, 128) |

Hence the block rule: the last two dimensions of a Pallas block must be divisible by 8 and
128, or equal the array's corresponding dimensions.

The practical consequence is that a `(4, 64)` block is not a cheap small block. It
occupies a full `(8, 128)` register tile that is three-quarters padding, and you pay for
the padding in both bandwidth and compute.

Corollary: **the last two dimensions are the expensive ones to reshape or transpose**,
because changing them is real data movement through the vector unit rather than a
metadata change. Design layouts so those two dimensions stay fixed.

## Budgeting VMEM

Everything simultaneously resident must fit:

```
sum(block_bytes * buffer_count) + scratch_bytes  <=  VMEM(generation)
```

`buffer_count` is 2 by default — Pallas double-buffers so the next block's fetch overlaps
the current block's compute. `pl.Buffered(buffer_count=N)` raises it, at proportional cost.

Worked example, v6e (128 MiB VMEM), bf16:

```
input block  (256, 512) bf16 = 256 KiB, x2 buffers = 512 KiB
weight block (512, 512) bf16 = 512 KiB, x2 buffers =   1 MiB
output block (256, 512) f32  = 512 KiB, x2 buffers =   1 MiB
accumulator  (256, 512) f32  = 512 KiB, scratch    = 512 KiB
                                            total  =  ~3 MiB   -- comfortable
```

The same shapes on v4 (16 MiB) still fit; doubling every dimension would not. Overflow is
a compile-time `RESOURCE_EXHAUSTED`, not a runtime failure, so it is cheap to discover —
see the block-shrinking ladder in `tpu-pallas-debugging`.

## Getting bandwidth out of HBM

- **Move large contiguous blocks.** VMEM transactions are 4 KiB granular; a strided or
  tiny transfer wastes most of each one.
- **Make the last dimension contiguous and a multiple of 128.** Anything else is a strided
  DMA.
- **Keep intermediates in VMEM.** Round-tripping through HBM between two fused operations
  is the most common self-inflicted slowdown.
- **Let revisiting work for you.** Consecutive grid steps that map to the same input block
  skip the fetch entirely.

## Compared to Trainium

Trainium exposes SBUF (128 partitions) plus a dedicated PSUM accumulation buffer. TPU has
no user-visible accumulation buffer: matmul results accumulate inside the MXU, and
kernel-level accumulation is expressed by revisiting an output block across grid steps.
A NKI kernel does not translate to Pallas — the tiling has to be redesigned.

## Sources

See `../SOURCES.md`.
