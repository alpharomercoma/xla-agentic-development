# Copyright 2026 Alpha Romer Coma
# SPDX-License-Identifier: Apache-2.0
"""Driving a Pallas TPU kernel from PyTorch/XLA.

The kernel itself is still written in JAX -- that is unavoidable, Pallas is JAX
infrastructure. What changes is the host side: torch tensors go in, torch tensors come
out, and the kernel becomes one node in the lazy XLA graph.

The import order below is not stylistic. jax_import_guard() must run before JAX is
imported, or JAX initializes its TPU backend, takes the libtpu chip lock, and torch_xla
can never acquire the device. The resulting failure looks like a broken torch_xla
install and is not.

Requires: pip install torch torch_xla[pallas]; export PJRT_DEVICE=TPU

Run:
    PJRT_DEVICE=TPU python3 torch_xla_bridge.py
"""

from __future__ import annotations

import os
import sys

import torch
import torch_xla
import torch_xla.core.xla_model as xm
from torch_xla.experimental.custom_kernel import jax_import_guard, make_kernel_from_pallas

# MUST precede the jax import. Everything else in this file depends on it.
jax_import_guard()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.experimental import pallas as pl  # noqa: E402

ROW_BLOCK = 256
COL_BLOCK = 512


def add_kernel(x_ref, y_ref, o_ref):
    o_ref[...] = x_ref[...] + y_ref[...]


def pallas_add(x, y):
    """The JAX-side callable that make_kernel_from_pallas will wrap."""
    rows, cols = x.shape
    spec = pl.BlockSpec((ROW_BLOCK, COL_BLOCK), lambda i, j: (i, j))
    return pl.pallas_call(
        add_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(rows // ROW_BLOCK, cols // COL_BLOCK),
        in_specs=[spec, spec],
        out_specs=spec,
    )(x, y)


def output_shape_dtype(x, y):
    """torch_xla needs the output shape without tracing the kernel."""
    return [(x.shape, x.dtype)]


def main() -> int:
    if os.environ.get("PJRT_DEVICE") != "TPU":
        print("PJRT_DEVICE is not TPU; torch_xla would select CPU.", file=sys.stderr)
        print("Re-run with: PJRT_DEVICE=TPU python3 torch_xla_bridge.py", file=sys.stderr)
        return 2

    device = xm.xla_device()
    shape = (ROW_BLOCK * 2, COL_BLOCK * 2)

    torch.manual_seed(0)
    x_cpu = torch.randn(shape, dtype=torch.float32)
    y_cpu = torch.randn(shape, dtype=torch.float32)
    x, y = x_cpu.to(device), y_cpu.to(device)

    kernel = make_kernel_from_pallas(pallas_add, output_shape_dtype)
    out = kernel(x, y)

    # Nothing has actually executed until the graph is materialized. Without this,
    # the .cpu() below would trigger it implicitly -- explicit is clearer, and in a
    # real loop the placement of this call is what determines graph boundaries.
    torch_xla.sync()

    got = out.cpu()
    want = x_cpu + y_cpu  # reference on CPU, not on the XLA device

    max_diff = (got - want).abs().max().item()
    print(f"device       : {device}")
    print(f"shape        : {tuple(shape)}")
    print(f"max abs diff : {max_diff:.3e}")
    print(f"allclose     : {torch.allclose(got, want, rtol=1e-5, atol=1e-5)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
