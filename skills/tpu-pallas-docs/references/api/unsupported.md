# What does not work in Pallas TPU

Written against **JAX 0.11.0**. Each entry gives the workaround, since "unsupported" is
rarely the end of the conversation.

## Dtypes

| Dtype | Status |
|---|---|
| float32, bfloat16 | Supported |
| int8/16/32/64, uint equivalents | Supported |
| bool | Supported |
| **int4 / uint4** | **Not supported** |
| float8 variants | Generation-dependent; verify against your target |

For 4-bit quantized weights, store as int8 and unpack inside the kernel, or keep the
dequantization outside the Pallas call.

## Operations

**Integer reductions are not supported.** Cast to float32, reduce, cast back — and be
aware that this is lossy above 2^24.

**Most reshapes touching the last two dimensions are unsupported or expensive.** Those two
dimensions map onto vector registers; changing them means a real data movement, not a
metadata edit. Reshaping leading dimensions is cheap. Design the layout so the last two
dimensions never need to change.

**Transposes are restricted.** Transposing over leading axes works when rank ≥ 4.
Transposing the last two dimensions is the expensive case. If a matmul needs a transposed
operand, prefer expressing it through `dimension_numbers` rather than materializing a
transpose.

**`sin` and `cos` are expensive.** They lower to polynomial approximations on the vector
unit. Precompute outside the kernel when the arguments are loop-invariant — rotary
embeddings are the usual case.

## Precision

**f32 matmul rounds operands through bf16 by default.** This is the top cause of "the
kernel is correct but the numbers are wrong," and it does not reproduce on the CPU
backend, so `interpret=True` will not show it.

```python
jax.lax.dot_general(a, b, dims, precision=jax.lax.Precision.HIGHEST)

# or globally
jax.config.update("jax_default_matmul_precision", "float32")
```

`HIGHEST` uses multiple bf16 passes to recover f32 accuracy, at roughly 3–6× the cost.
`HIGH` is an intermediate (bf16_3x). Choose deliberately and write down which you chose.

## Block shapes

The last two dimensions of a block must be divisible by **8** and **128** respectively, or
equal the corresponding array dimensions. Rank must be ≥ 1.

A block of `(4, 64)` is not a small efficient block — it is a `(8, 128)` block that is
three-quarters padding, and you pay full price for it.

For 16-bit dtypes the native register tile is (16, 128) and for 8-bit it is (32, 128), so
the effective sublane granularity is larger than 8 for packed types.

## Grid semantics

**The TPU grid is not parallel.** Writing a kernel that assumes concurrent grid execution
produces a correct-but-slow kernel at best, and a wrong one if you assumed independent
accumulation. Iteration is lexicographic, last axis fastest.

Declaring `dimension_semantics=("parallel", "arbitrary")` tells the compiler which axes
may be split across Megacore. It does **not** make the grid parallel in the GPU sense, and
it buys nothing on v5e, v6e, or tpu7x, which have no Megacore.

## Control flow

Python-level `if` on a traced value does not work — the kernel is traced, not executed.

```python
@pl.when(pl.program_id(0) == 0)
def _():
    acc_ref[...] = 0.0

jax.lax.fori_loop(0, n, body, init)      # dynamic trip count
jax.lax.cond(pred, true_fn, false_fn)    # value-level branch
```

## Backend deprecation

The Pallas **Triton** backend for GPU is deprecated with planned removal; migrate GPU
kernels to Mosaic GPU. The `pallas.ops.gpu` Triton ops are deprecated in favor of
[tokamax](https://github.com/openxla/tokamax). None of this affects TPU kernels, but it
does mean GPU examples found online may target a dying backend.

## Sources

See `../SOURCES.md`.
