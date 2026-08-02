# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Blocked matmul accumulating over K on the sequential TPU grid.

The load-bearing idea: the TPU Pallas grid runs sequentially in lexicographic order,
and when consecutive grid steps map to the same input block the HBM fetch is skipped.
Putting the reduction axis (K) last means the output block is revisited across all K
steps and stays resident while we accumulate into it.

This is the TPU equivalent of what Trainium expresses with an explicit PSUM buffer.
There is no user-visible accumulation buffer here -- the revisited output block is it.

Run:
    python3 matmul_accumulate.py            # interpret mode, no TPU needed
    python3 matmul_accumulate.py --device   # on an actual TPU
"""

from __future__ import annotations

import argparse
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl


def matmul_kernel(x_ref, w_ref, o_ref):
    """One (M_BLOCK, N_BLOCK) output tile, accumulated across K steps.

    Refs are already the block, not the whole array: x_ref is (M_BLOCK, K_BLOCK),
    w_ref is (K_BLOCK, N_BLOCK), o_ref is (M_BLOCK, N_BLOCK).
    """
    # The output block is uninitialized on arrival, so zero it on the first K step.
    # Steps 1..K-1 see the accumulated value because the block is revisited.
    @pl.when(pl.program_id(2) == 0)
    def _():
        o_ref[...] = jnp.zeros_like(o_ref)

    # preferred_element_type keeps accumulation in f32 even for bf16 inputs.
    # Without it, accumulating a long K in bf16 loses accuracy quickly.
    o_ref[...] += jnp.dot(
        x_ref[...], w_ref[...], preferred_element_type=jnp.float32
    ).astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames=("m_block", "n_block", "k_block", "interpret"))
def matmul(x, w, *, m_block=256, n_block=256, k_block=256, interpret=False):
    m, k = x.shape
    k2, n = w.shape
    if k != k2:
        raise ValueError(f"inner dimensions disagree: {k} vs {k2}")
    for name, dim, block in (("M", m, m_block), ("N", n, n_block), ("K", k, k_block)):
        if dim % block:
            raise ValueError(f"{name}={dim} is not divisible by block {block}")

    return pl.pallas_call(
        matmul_kernel,
        out_shape=jax.ShapeDtypeStruct((m, n), jnp.float32),
        grid=(m // m_block, n // n_block, k // k_block),
        in_specs=[
            # x block depends on (i, k) -- independent of j, so it is revisited
            # across the j axis and refetched only when i or k changes.
            pl.BlockSpec((m_block, k_block), lambda i, j, k: (i, k)),
            pl.BlockSpec((k_block, n_block), lambda i, j, k: (k, j)),
        ],
        # The output block ignores k, so all k steps land on the same block.
        # That revisit is what makes the accumulation free.
        out_specs=pl.BlockSpec((m_block, n_block), lambda i, j, k: (i, j)),
        compiler_params=dict(
            mosaic=dict(
                # K is a reduction axis and must be "arbitrary". Labelling it
                # "parallel" would be a correctness bug, not a speed hint.
                dimension_semantics=("parallel", "parallel", "arbitrary"),
            )
        ),
        interpret=interpret,
    )(x, w)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", action="store_true", help="run on TPU")
    parser.add_argument("--m", type=int, default=512)
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--k", type=int, default=512)
    args = parser.parse_args()

    interpret = not args.device
    key = jax.random.key(0)
    kx, kw = jax.random.split(key)
    x = jax.random.normal(kx, (args.m, args.k), jnp.float32)
    w = jax.random.normal(kw, (args.k, args.n), jnp.float32)

    got = matmul(x, w, interpret=interpret)

    # Reference on CPU. Computing it on the accelerator would compile a second
    # program and muddy both attribution and any later profile.
    with jax.default_device(jax.devices("cpu")[0]):
        want = jnp.dot(jnp.asarray(x), jnp.asarray(w), preferred_element_type=jnp.float32)

    got_h, want_h = jax.device_get(got), jax.device_get(want)
    diff = abs(got_h - want_h)
    denom = float((want_h**2).sum() ** 0.5) or 1.0
    print(f"mode         : {'interpret (CPU)' if interpret else 'device'}")
    print(f"shape        : ({args.m}, {args.k}) x ({args.k}, {args.n})")
    print(f"max abs diff : {diff.max():.3e}")
    print(f"rel fro norm : {float((diff**2).sum() ** 0.5) / denom:.3e}")
    print(f"allclose     : {bool(abs(got_h - want_h).max() < 1e-2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
