# MXU and VPU

## MXU — the matrix unit

A systolic array that multiplies matrices and accumulates internally. Its edge length
changed at v6e:

| Generation | MXU | MXUs per core |
|---|---|---|
| v4, v5e, v5p | 128×128 | 4 |
| v6e, tpu7x | **256×256** | 2 |

This is the most consequential per-generation difference for kernel tuning. A matmul
tiled for 128 leaves three quarters of a v6e MXU idle. When porting a kernel across that
boundary, re-derive the tile sizes rather than reusing them.

Accumulation happens **inside** the array as data flows through — there is no
user-visible accumulation buffer to manage, unlike Trainium's PSUM. At the Pallas level
you express accumulation by revisiting an output block across grid steps.

**f32 inputs are rounded to bf16 by default.** The MXU is a bf16 multiplier; f32 accuracy
is recovered by running multiple bf16 passes, which costs 3–6× more. Request it
explicitly:

```python
jax.lax.dot_general(a, b, dims, precision=jax.lax.Precision.HIGHEST)
```

This does not reproduce on the CPU backend, so `interpret=True` will not reveal a
precision problem. It is the top cause of "correct kernel, wrong numbers."

## VPU — the vector unit

Elementwise arithmetic, comparisons, selects, and reductions, operating on (8, 128)
vector registers — (16, 128) for 16-bit, (32, 128) for 8-bit.

Notes that affect kernel design:

- **Integer reductions are unsupported.** Cast to float32, reduce, cast back.
- **`sin`/`cos` are expensive**, lowering to polynomial approximations. Precompute
  loop-invariant trigonometry outside the kernel; rotary embeddings are the usual case.
- **Cross-lane operations cost more than elementwise ones.** A reduction along the lane
  (last) axis moves data between lanes; one along a leading axis does not.

## SparseCore

Dedicated units for embedding lookups and sparse gather/scatter, present on v5p (4 per
chip), v6e (2), and tpu7x (4). Pallas addresses SparseCore through a separate backend.
Trainium has no analogue.

## Roofline

Whether a kernel is compute-bound or memory-bound follows from arithmetic intensity —
FLOPs per byte moved from HBM — against the machine's ridge point:

```
ridge point = peak FLOPs / HBM bandwidth
```

Rough bf16 figures:

| Generation | Peak bf16 | HBM BW | Ridge (FLOP/byte) |
|---|---|---|---|
| v5e | 197 TF | 800 GBps | ~246 |
| v5p | 459 TF | 2765 GBps | ~166 |
| v6e | 918 TF | 1638 GBps | ~560 |
| tpu7x | 2307 TF | 7380 GBps | ~313 |

Below the ridge, a kernel is memory-bound and more FLOPs are free. Above it, the kernel is
compute-bound and the fix is better MXU utilization.

Note how high v6e's ridge point is: its compute grew faster than its bandwidth, so kernels
that were compute-bound on v5p are frequently memory-bound on v6e. Do not carry a
bottleneck diagnosis across generations — re-measure. `tpu-profile-analysis` covers
reading the roofline from a real profile rather than estimating.

## Sources

See `../SOURCES.md`.
