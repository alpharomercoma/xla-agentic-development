# Translating from PyTorch and NumPy

Two separate questions get conflated here. **Should this be a Pallas kernel at all?** And
**how does this operation spell in Pallas?** Answer the first one first — most PyTorch code
handed to you for "conversion to Pallas" should not be converted.

## When not to write a kernel

XLA already fuses elementwise chains, already picks good matmul tilings, and already
implements every standard normalization and activation. A Pallas kernel that reimplements
one of those is almost always slower, because you are competing with an autotuner.

Decline, or at least push back, when:

- **The op already lowers to a single efficient HLO.** `softmax`, `layer_norm`, `matmul`,
  `gelu`, `scaled_dot_product_attention` all do. Profile before assuming otherwise.
- **The chain is purely elementwise.** XLA's fusion covers this. A kernel adds nothing except
  a fixed call overhead and a maintenance burden.
- **An upstream Pallas kernel exists.** `flash_attention`, `splash_attention`,
  `paged_attention`, GMM/megablox, `ragged_paged_attention_v2`, and tokamax's autotuned
  kernels are all tuned harder than a first draft will be.
- **The bottleneck has not been measured.** "This layer feels slow" is not a kernel
  justification. Get a profile first; see `tpu-profiling`.

Write a kernel when the fusion boundary XLA chooses forces an intermediate to HBM that need
not go there, when the operation is genuinely absent (unusual sparsity, a custom
quantization scheme, a fused backward), or when data-dependent block selection is the whole
point.

## Operation mapping

| PyTorch / NumPy | Pallas TPU |
|---|---|
| `a + b`, `a * b`, `torch.where` | `jnp` ops on `ref[...]` — identical spelling |
| `torch.matmul`, `a @ b` | `jnp.dot(a, b, preferred_element_type=jnp.float32)` |
| `torch.einsum` | `jax.lax.dot_general` with explicit `dimension_numbers` |
| `x.sum(-1)`, `x.max(-1)` | `jnp.sum` / `jnp.max` — **float only** |
| `x.mean(-1)` | `jnp.mean`, in f32 even for bf16 input |
| `torch.rsqrt` | `jax.lax.rsqrt` |
| `x[i:j]` with static bounds | `ref[i:j]` |
| `x[start:start+n]` with traced `start` | `ref[pl.ds(start, n)]` — size must be static |
| `if cond:` on a tensor value | `@pl.when(cond)` for a block, `jax.lax.cond` for a value |
| `for i in range(n)` with traced `n` | `jax.lax.fori_loop(0, n, body, init)` |
| `for i in range(8)` with literal `n` | plain Python loop; it unrolls at trace time |
| `x.to(torch.float32)` | `x.astype(jnp.float32)` |
| `torch.zeros_like` for an accumulator | `scratch_shapes` plus `pl.when(step == 0)` init |
| `x.transpose(0, 1)` on leading dims | `jnp.transpose`, cheap when rank ≥ 4 |
| `x.reshape(...)` on leading dims | `jnp.reshape`, metadata only |
| cross-device `all_gather` | `pltpu.make_async_remote_copy` |

The full unsupported list is in `tpu-pallas-docs` → `references/api/unsupported.md`.

## No direct equivalent, and the workaround

**Integer reductions.** `x.sum()` on an int tensor has no Pallas TPU implementation. Cast to
f32, reduce, cast back. This is exact for magnitudes below 2^24; above that the cast itself
is lossy, so for large int32 accumulations split into high and low halves or restructure the
algorithm. A common instance is counting — a boolean mask summed to a count. Cast the mask
to f32 and sum; counts are small and exact.

**int4 and uint4.** Not supported as a Pallas dtype. Store packed in int8, unpack inside the
kernel with shifts and masks, or keep the dequantization outside the kernel entirely. The
latter is usually right unless the whole point of the kernel was to avoid materializing the
dequantized weights.

**Fancy indexing (`x[idx]` with a tensor of indices).** There is no in-kernel gather over
arbitrary indices. Two routes. If the indices select *blocks* rather than elements, use
`pltpu.PrefetchScalarGridSpec` and put the index array in the `index_map`, which is the
proper solution and the basis of block-sparse and paged-attention kernels — see
`pipelining.md`. If the indices select elements within a resident block, express it as a
one-hot matmul or a masked select, both of which are cheap when the block is already in VMEM.

**Dynamic shapes.** Block shapes must be static. A variable sequence length becomes a static
maximum plus masking, or a `PrefetchScalarGridSpec` where the *number* of grid steps is
static but the per-step work is masked off past a runtime bound. `pl.ds(start, size)` gives a
dynamic *offset* with a static size, which covers the sliding-window case.

**Reshapes and transposes on the last two dimensions.** Mostly unsupported and always
expensive, because those two dimensions are the ones mapped to vector registers. Redesign the
layout so they never need to change; see `tiling.md`.

**`sin` and `cos`.** Supported but expensive — polynomial approximations on the vector unit.
For rotary embeddings, precompute the tables outside the kernel and pass them in as a
broadcast block.

**Autograd.** Pallas kernels do not differentiate themselves. Either write the backward as a
second kernel and attach both with `jax.custom_vjp`, or on the torch side implement
`torch.autograd.Function` with the forward and backward each calling a wrapped kernel.

## The torch_xla driving path

```python
import torch
import torch_xla
from torch_xla.experimental.custom_kernel import jax_import_guard, make_kernel_from_pallas

jax_import_guard()                  # MUST precede the jax import
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def rmsnorm_kernel(x_ref, g_ref, o_ref):
    x = x_ref[...].astype(jnp.float32)
    inv = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    o_ref[...] = (x * inv * g_ref[...]).astype(o_ref.dtype)


def shape_fn(x, g):
    return [(x.shape, x.dtype)]


rmsnorm = make_kernel_from_pallas(rmsnorm_kernel, shape_fn)

dev = torch_xla.device()
x = torch.randn(1024, 4096, device=dev, dtype=torch.bfloat16)
g = torch.ones(1, 4096, device=dev, dtype=torch.bfloat16)

out = rmsnorm(x, g)
torch_xla.sync()                    # nothing has executed before this
```

`jax_import_guard()` before `import jax` is not optional. Without it JAX initializes its TPU
backend, takes the libtpu chip lock, and torch_xla can never acquire the device — the error
that follows looks like a broken install and is not. Bridge details are in `tpu-pallas-docs`
→ `references/api/torch-xla-bridge.md`.

`shape_fn` returns `(shape, dtype)` pairs for the **outputs** given the input tensors.
torch_xla uses it to build the lowering without tracing the kernel body.

## Verifying against a CPU reference

Compute the reference **on CPU**, not on the accelerator. A device-side reference compiles a
second program, which muddies both attribution and profiling and can hide a bug by making the
same mistake twice.

```python
# PyTorch side
expected = torch.nn.functional.rms_norm(x.cpu().float(), (4096,), g.cpu().float())
got = out.cpu().float()
torch.testing.assert_close(got, expected, rtol=2e-2, atol=2e-2)   # bf16 tolerances
```

```python
# JAX side
with jax.default_device(jax.devices("cpu")[0]):
    expected = reference_fn(x_np, g_np)
```

Use several complementary checks rather than one. `allclose` with stated tolerances, max
absolute difference, relative Frobenius norm, and cosine similarity each catch different
failure shapes — a kernel can pass `allclose` while being completely wrong in one corner
block that the tolerance absorbs.

Two traps specific to this comparison:

- **f32 matmul rounds operands through bf16 by default**, so a tolerance failure may be
  precision policy rather than a bug. Pass `preferred_element_type=jnp.float32` for f32
  accumulation, or `precision=jax.lax.Precision.HIGHEST` for f32 multiplication at roughly
  3–6× the cost. Decide deliberately and record which you chose.
- **`interpret=True` does not reproduce MXU precision** — the CPU backend has no MXU, so a
  kernel that passes in interpret mode can still fail on device for precision reasons alone.
  Interpret mode validates logic; it does not validate numerics. Both gates must pass.

For a multi-stage fused kernel, validate stage by stage. Localizing a mismatch at the end of
a five-stage kernel is far harder than catching it after stage two.

## Sources

See `SOURCES.md`.
