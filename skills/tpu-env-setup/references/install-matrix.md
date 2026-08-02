# Install matrix

## Pinned versions

This repository's examples and API pages are written against:

| Component | Pinned version |
|---|---|
| JAX | 0.11.0 (released 2026-07-16) |
| PyTorch/XLA | 2.9.0 (released 2025-11-17) |
| Python | 3.11–3.13 (JAX requires ≥ 3.11; torch_xla supports 3.11–3.13) |

The Pallas API is explicitly experimental and moves between releases. Verify signatures
against the version actually installed before relying on them — do not write API usage
from memory. If the installed JAX differs materially from the pin, say so rather than
assuming the reference pages still apply.

## JAX

```bash
pip install "jax[tpu]"
```

The `-f https://storage.googleapis.com/libtpu-releases/index.html` flag in older guides is
**obsolete**. JAX moved off `libtpu-nightly` to the PyPI `libtpu` package at 0.4.35, and
wheels now resolve from PyPI directly.

## PyTorch/XLA

```bash
pip install torch torch_xla[pallas]
export PJRT_DEVICE=TPU
```

`[pallas]` pulls in JAX, which torch_xla needs to lower Pallas kernels. Without
`PJRT_DEVICE=TPU`, torch_xla silently selects CPU — the most common "my TPU code is slow"
cause that turns out not to involve the TPU at all.

XRT is gone; PJRT is the only runtime. C++11 ABI has been the default since 2.7.

## Both front-ends in one environment

They coexist, but **only one process can hold a TPU chip at a time**. Running a JAX
script and a torch_xla script concurrently on the same chip fails with a lock error.

When calling Pallas from PyTorch/XLA you must call `jax_import_guard()` *before* importing
JAX, or JAX takes the chip and torch_xla can never get it:

```python
import torch_xla
from torch_xla.experimental.custom_kernel import jax_import_guard

jax_import_guard()   # must precede the jax import
import jax
```

## Tooling

```bash
pip install tpu-info    # device enumeration; the nvidia-smi analogue
pip install xprof       # profiler; standalone, TensorBoard now optional
```

XProf moved to `openxla/xprof` and no longer requires TensorBoard — think of TensorBoard
as an optional container for the XProf tool suite rather than a prerequisite.

## Compilation cache

Cold compilation is slow enough to be mistaken for a performance regression. Enable a
persistent cache in any environment you use repeatedly:

```python
# JAX
import jax
jax.config.update("jax_compilation_cache_dir", "/path/to/cache")

# PyTorch/XLA -- must run before any computation
import torch_xla.runtime as xr
xr.initialize_cache("/path/to/cache", readonly=False)
```

JAX keys the cache on unoptimized HLO plus jaxlib version, XLA flags, and topology, so a
flag change correctly invalidates it. Under multi-process `xmp.spawn`, give each process
its own cache path.

## Runtime images

For Compute Engine TPU VMs, the software version must match the accelerator:

| Accelerator | Runtime version |
|---|---|
| v6e | `v2-alpha-tpuv6e` |
| v5p | `v2-alpha-tpuv5` |
| v5e | `v2-alpha-tpuv5-lite` |
| v4 and older | `tpu-ubuntu2204-base` |

A mismatch usually surfaces after a VM restart as a libtpu load failure. Reinstall against
the image's version rather than pinning the old one.

TensorFlow is **not supported on tpu7x** — JAX and PyTorch only.

## Sources

See `SOURCES.md`.
