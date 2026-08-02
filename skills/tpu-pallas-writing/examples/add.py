# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Minimal Pallas TPU kernel: elementwise add over a blocked grid.

The smallest thing that exercises every concept you need: a kernel that writes into an
output ref, a grid, and BlockSpecs with index maps.

Run:
    python3 add.py             # interpret mode, no TPU needed
    python3 add.py --device    # on an actual TPU
"""

from __future__ import annotations

import argparse
import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

# The block's last two dimensions must be divisible by (8, 128) or equal the array
# dimensions. 256 and 512 are both comfortable multiples.
ROW_BLOCK = 256
COL_BLOCK = 512


def add_kernel(x_ref, y_ref, o_ref):
    """Refs are the *block*, not the whole array: each is (ROW_BLOCK, COL_BLOCK).

    The kernel writes into o_ref and returns None. Values leave through refs.
    """
    o_ref[...] = x_ref[...] + y_ref[...]


@functools.partial(jax.jit, static_argnames=("interpret",))
def add(x, y, *, interpret=False):
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    rows, cols = x.shape
    if rows % ROW_BLOCK or cols % COL_BLOCK:
        raise ValueError(
            f"{x.shape} is not divisible by ({ROW_BLOCK}, {COL_BLOCK}); "
            "ragged edges work but pad, so keep the example exact"
        )

    # index_map receives the grid indices and returns BLOCK indices, not element
    # offsets. Element offset is block_index * block_shape.
    spec = pl.BlockSpec((ROW_BLOCK, COL_BLOCK), lambda i, j: (i, j))

    return pl.pallas_call(
        add_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(rows // ROW_BLOCK, cols // COL_BLOCK),
        in_specs=[spec, spec],
        out_specs=spec,
        interpret=interpret,
    )(x, y)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", action="store_true", help="run on TPU")
    args = parser.parse_args()

    interpret = not args.device
    key = jax.random.key(0)
    kx, ky = jax.random.split(key)
    shape = (ROW_BLOCK * 2, COL_BLOCK * 2)
    x = jax.random.normal(kx, shape, jnp.float32)
    y = jax.random.normal(ky, shape, jnp.float32)

    got = jax.device_get(add(x, y, interpret=interpret))

    # Reference on CPU, never on the accelerator: a device-side reference compiles a
    # second program and muddies attribution in any later profile.
    with jax.default_device(jax.devices("cpu")[0]):
        want = jax.device_get(jnp.asarray(x) + jnp.asarray(y))

    max_diff = float(abs(got - want).max())
    print(f"mode         : {'interpret (CPU)' if interpret else 'device'}")
    print(f"shape        : {shape}")
    print(f"max abs diff : {max_diff:.3e}")
    print(f"exact        : {max_diff == 0.0}")
    return 0 if max_diff == 0.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
