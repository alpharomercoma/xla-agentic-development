# Kernel patterns

Skeletons, each with the reasoning behind its tiling. These are starting shapes to adapt, not
drop-in library code — the constants must come from the target generation.

## Check upstream before writing any of these

`jax/experimental/pallas/ops/tpu/` already contains tuned `matmul`, `flash_attention`,
`splash_attention`, `megablox`, `paged_attention`, and `ragged_paged_attention`.
[openxla/tokamax](https://github.com/openxla/tokamax) adds autotuned attention and ragged
dot. `torch_xla.experimental.custom_kernel` exposes `flash_attention`,
`torch.ops.xla.paged_attention`, GMM, and `ragged_paged_attention_v2`.

**This applies most strongly to attention.** The flash-attention outline below exists so you
can read and modify a real one, not so you can ship a hand-written replacement. A hand-written
attention kernel that is slower than `splash_attention` is not a deliverable.

## Blocked matmul with K accumulation

The canonical shape, and the one every other reduction kernel imitates. The reduction axis is
last so that the output block is revisited across the whole `K` sweep and its HBM fetch is
elided on every step but the first.

```python
def matmul_kernel(x_ref, w_ref, o_ref):
    @pl.when(pl.program_id(2) == 0)
    def _():
        o_ref[...] = jnp.zeros_like(o_ref)

    # preferred_element_type is not optional: f32 matmul otherwise rounds
    # operands through bf16, and that will not reproduce under interpret=True.
    o_ref[...] += jnp.dot(x_ref[...], w_ref[...],
                          preferred_element_type=jnp.float32)


pl.pallas_call(
    matmul_kernel,
    out_shape=jax.ShapeDtypeStruct((M, N), jnp.float32),
    grid=(M // bm, N // bn, K // bk),
    in_specs=[
        pl.BlockSpec((bm, bk), lambda i, j, k: (i, k)),
        pl.BlockSpec((bk, bn), lambda i, j, k: (k, j)),
    ],
    out_specs=pl.BlockSpec((bm, bn), lambda i, j, k: (i, j)),
    compiler_params=pltpu.CompilerParams(
        dimension_semantics=("parallel", "parallel", "arbitrary"),
    ),
)(x, w)
```

**Tiling rationale.** `bk` and `bn` are multiples of the MXU dimension (128 through v5p, 256
from v6e). `bm` should be large — it amortizes the weight block across rows — bounded by
VMEM. If the output dtype is bf16 but you want f32 accumulation, move the accumulator into
`scratch_shapes` and narrow only on the last `k` step; see `memory-and-dma.md`.

## Numerically stable row softmax

Softmax must subtract the row maximum before exponentiating. `exp(x)` overflows f32 above
about 88, and logit rows in a trained transformer routinely exceed that. Subtracting the max
makes the largest exponent exactly `exp(0) = 1` and leaves the result mathematically
unchanged, since the shift cancels between numerator and denominator.

```python
def softmax_kernel(x_ref, o_ref):
    x = x_ref[...]
    m = jnp.max(x, axis=-1, keepdims=True)
    e = jnp.exp(x - m)
    o_ref[...] = e / jnp.sum(e, axis=-1, keepdims=True)


pl.pallas_call(
    softmax_kernel,
    out_shape=jax.ShapeDtypeStruct((R, C), jnp.float32),
    grid=(R // br,),
    in_specs=[pl.BlockSpec((br, C), lambda i: (i, 0))],
    out_specs=pl.BlockSpec((br, C), lambda i: (i, 0)),
)(x)
```

**Tiling rationale.** The block holds a whole row, so max and sum are in-register reductions
with no extra HBM traffic and no grid axis for the reduction. `br` is chosen so `br * C *
4 bytes * 2 buffers * 2 (in and out)` fits comfortably in VMEM. This only works while `C`
fits; when it does not, you need the online form below.

If `x` is integer, cast to f32 first — integer reductions are unsupported.

## Layernorm and RMSNorm

Same structural decision as softmax: keep the normalized axis entirely inside the block so
the reduction is in-register.

```python
def rmsnorm_kernel(x_ref, g_ref, o_ref, *, eps):
    x = x_ref[...].astype(jnp.float32)          # accumulate statistics in f32 even
                                                # when the data is bf16
    inv = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
    o_ref[...] = (x * inv * g_ref[...]).astype(o_ref.dtype)


in_specs = [
    pl.BlockSpec((br, C), lambda i: (i, 0)),
    pl.BlockSpec((1, C),  lambda i: (0, 0)),    # gain is broadcast: index pinned to 0
]
```

**Tiling rationale.** The gain vector's `index_map` returns a constant, so every row block
sees the same block and the fetch is elided after the first step — broadcasting costs one
transfer for the whole grid. Layernorm is the same with a mean subtraction added and a bias
term; the variance must be computed in f32 regardless of the input dtype, because a bf16
sum of squares over a few thousand elements loses too much.

## Elementwise fusion

The case where a Pallas kernel is most often *unnecessary* — XLA fuses elementwise chains
well on its own. Write one when the chain crosses a boundary XLA will not fuse across, such
as a reduction in the middle, or when you want to keep an intermediate in VMEM that XLA is
materializing to HBM.

```python
def fused_kernel(x_ref, w_ref, b_ref, o_ref):
    h = jnp.dot(x_ref[...], w_ref[...], preferred_element_type=jnp.float32)
    h = h + b_ref[...]
    # GELU and the bias never touch HBM; that is the point of the fusion.
    o_ref[...] = (0.5 * h * (1.0 + jnp.tanh(
        0.7978845608 * (h + 0.044715 * h ** 3)))).astype(o_ref.dtype)
```

**Tiling rationale.** Driven entirely by the matmul, because the elementwise tail is free
once the block is resident. Avoid `sin` and `cos` in these chains — they lower to polynomial
approximations on the vector unit and are expensive. Precompute rotary tables outside the
kernel.

## Flash attention outline

Attention's whole difficulty is that the `S = QK^T` matrix is `(seq, seq)` and does not fit
in VMEM for any interesting sequence length. Materializing it also means writing and
re-reading `seq^2` elements from HBM, which dominates the cost.

Flash attention avoids materializing `S` by processing K/V in blocks and maintaining a
**running softmax**: a running row max `m` and a running denominator `l`, both `(block_q, 1)`,
plus a running unnormalized output accumulator. When a new block produces a larger max, the
previously accumulated output and denominator are rescaled by `exp(m_old - m_new)` so that
everything is expressed relative to the new max. That correction is what makes the tiled
computation exactly equal to the untiled one, not an approximation.

```python
def flash_kernel(q_ref, k_ref, v_ref, o_ref, m_ref, l_ref, acc_ref):
    j = pl.program_id(1)                        # KV block index; the reduction axis

    @pl.when(j == 0)
    def _():
        m_ref[...] = jnp.full_like(m_ref, -jnp.inf)
        l_ref[...] = jnp.zeros_like(l_ref)
        acc_ref[...] = jnp.zeros_like(acc_ref)

    s = jnp.dot(q_ref[...], k_ref[...].T, preferred_element_type=jnp.float32) * scale

    m_new = jnp.maximum(m_ref[...], jnp.max(s, axis=-1, keepdims=True))
    correction = jnp.exp(m_ref[...] - m_new)    # rescales everything accumulated so far
    p = jnp.exp(s - m_new)

    l_ref[...] = correction * l_ref[...] + jnp.sum(p, axis=-1, keepdims=True)
    acc_ref[...] = correction * acc_ref[...] + jnp.dot(
        p.astype(v_ref.dtype), v_ref[...], preferred_element_type=jnp.float32)
    m_ref[...] = m_new

    @pl.when(j == pl.num_programs(1) - 1)
    def _():
        o_ref[...] = (acc_ref[...] / l_ref[...]).astype(o_ref.dtype)
```

**Tiling rationale.** The grid is `(q_blocks, kv_blocks)` with the KV axis last, so the Q
block, the accumulator, and the running statistics stay resident across the whole KV sweep
while K and V stream past. VMEM must hold one Q block, one K block, one V block (each
double-buffered) plus the `(block_q, head_dim)` f32 accumulator and two `(block_q, 1)`
statistics buffers. `block_q` and `block_kv` are multiples of the MXU dimension; `head_dim`
is usually the array dimension and should ideally be a multiple of 128 already.

Causal masking adds a `pl.when` that skips KV blocks entirely above the diagonal — that skip
is where most of the causal speedup comes from, not from the mask itself.

Again: use `splash_attention` or `flash_attention` from upstream unless there is a specific
reason not to. This outline is for reading and for adapting when the specific reason exists.

## PyTorch/XLA

All of these are ordinary `pallas_call`s and wrap with `make_kernel_from_pallas` unchanged.
For softmax, layernorm, and elementwise chains, check first whether the torch op already
lowers acceptably — `torch.nn.functional.softmax` and `torch.nn.functional.layer_norm` lower
to XLA fusions that are hard to beat. See `from-pytorch.md`.

## Sources

See `SOURCES.md`.
