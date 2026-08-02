# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Numerically stable row softmax as a Pallas TPU kernel.

Shows the shape of a kernel whose reduction fits entirely within one block: the grid
tiles over rows only, and each kernel invocation sees a full row segment. Keeping the
whole reduction axis inside the block avoids cross-block accumulation, which is the
right choice whenever the row fits in VMEM.

The max subtraction is not optional. exp() of a large positive logit overflows to inf
in float32 well before the values are unreasonable, and the resulting nan propagates
through the whole row.

Run:
    python3 softmax.py             # interpret mode, no TPU needed
    python3 softmax.py --device    # on an actual TPU
"""

from __future__ import annotations

import argparse
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

ROW_BLOCK = 128


def softmax_kernel(x_ref, o_ref):
    """One (ROW_BLOCK, cols) tile. The reduction runs along the full row.

    Reductions are computed in float32 regardless of the input dtype: a bf16 sum over
    a long row loses accuracy fast, and the cast is cheap relative to the exp.
    """
    x = x_ref[...].astype(jnp.float32)

    # Subtract the row max before exponentiating. axis=-1 reduces along the lane
    # dimension, which is a cross-lane operation and the expensive direction, but
    # the alternative is a transpose, which is worse.
    row_max = jnp.max(x, axis=-1, keepdims=True)
    shifted = x - row_max

    numerator = jnp.exp(shifted)
    denominator = jnp.sum(numerator, axis=-1, keepdims=True)

    o_ref[...] = (numerator / denominator).astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames=("interpret",))
def softmax(x, *, interpret=False):
    rows, cols = x.shape
    if rows % ROW_BLOCK:
        raise ValueError(f"rows={rows} is not divisible by {ROW_BLOCK}")

    # The column dimension is not tiled: the block spans the whole row so the
    # reduction is local. This is only viable while a row fits in VMEM -- for very
    # long rows you need an online (streaming) softmax instead, which is the same
    # algorithm flash attention uses. See references/patterns.md.
    spec = pl.BlockSpec((ROW_BLOCK, cols), lambda i: (i, 0))

    return pl.pallas_call(
        softmax_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(rows // ROW_BLOCK,),
        in_specs=[spec],
        out_specs=spec,
        interpret=interpret,
    )(x)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", action="store_true", help="run on TPU")
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--cols", type=int, default=1024)
    args = parser.parse_args()

    interpret = not args.device
    # Deliberately large logits: without the max subtraction this overflows.
    x = jax.random.normal(jax.random.key(0), (args.rows, args.cols), jnp.float32) * 20.0

    got = jax.device_get(softmax(x, interpret=interpret))

    with jax.default_device(jax.devices("cpu")[0]):
        want = jax.device_get(jax.nn.softmax(jnp.asarray(x), axis=-1))

    diff = abs(got - want)
    row_sums = got.sum(axis=-1)
    print(f"mode          : {'interpret (CPU)' if interpret else 'device'}")
    print(f"shape         : {x.shape}")
    print(f"max abs diff  : {float(diff.max()):.3e}")
    print(f"cosine sim    : {float((got * want).sum() / ((got**2).sum() ** 0.5 * (want**2).sum() ** 0.5)):.9f}")
    print(f"row sums ~ 1  : max deviation {float(abs(row_sums - 1.0).max()):.3e}")
    print(f"any nan       : {bool(jnp.isnan(got).any())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
