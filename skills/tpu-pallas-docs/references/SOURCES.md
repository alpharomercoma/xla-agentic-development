# Sources

Every page here is original condensed writing. Nothing is mirrored from upstream
documentation. This corpus is written against **JAX 0.11.0** and **PyTorch/XLA 2.9.0**.

| Page | Upstream |
|---|---|
| `api/pallas-core.md` | [Pallas](https://docs.jax.dev/en/latest/pallas/index.html), [Quickstart](https://docs.jax.dev/en/latest/pallas/quickstart.html), [Grid and BlockSpec](https://docs.jax.dev/en/latest/pallas/grid_blockspec.html), [`pallas_call`](https://docs.jax.dev/en/latest/_autosummary/jax.experimental.pallas.pallas_call.html) (Apache-2.0) |
| `api/pallas-tpu-memory.md` | [Pallas TPU details](https://docs.jax.dev/en/latest/pallas/tpu/details.html), [Pipelining](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html), [`pallas.tpu` API](https://docs.jax.dev/en/latest/jax.experimental.pallas.tpu.html) (Apache-2.0) |
| `api/pallas-tpu-pipeline.md` | [Pipelining](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html), [Sparse kernels](https://docs.jax.dev/en/latest/pallas/tpu/sparse.html), [Pallas CHANGELOG](https://docs.jax.dev/en/latest/pallas/CHANGELOG.html) (Apache-2.0) |
| `api/pallas-tpu-distributed.md` | [Distributed Pallas TPU](https://docs.jax.dev/en/latest/pallas/tpu/distributed.html) (Apache-2.0) |
| `api/unsupported.md` | [Pallas TPU details](https://docs.jax.dev/en/latest/pallas/tpu/details.html), [Pallas CHANGELOG](https://docs.jax.dev/en/latest/pallas/CHANGELOG.html) (Apache-2.0) |
| `api/torch-xla-bridge.md` | [Custom kernels via Pallas](https://docs.pytorch.org/xla/master/features/pallas.html) (BSD-3-Clause) |
| `architecture/tpu-generations.md` | Generated from `hooks/scripts/detect-tpu.py`; figures from [v4](https://docs.cloud.google.com/tpu/docs/v4), [v5e](https://docs.cloud.google.com/tpu/docs/v5e), [v5p](https://docs.cloud.google.com/tpu/docs/v5p), [v6e](https://docs.cloud.google.com/tpu/docs/v6e), [tpu7x](https://docs.cloud.google.com/tpu/docs/tpu7x), [system architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm) (CC BY 4.0) and the [Pallas TPU hardware reference](https://docs.jax.dev/en/latest/pallas/tpu/hardware.html) (Apache-2.0) |
| `architecture/memory-hierarchy.md` | [Pallas TPU details](https://docs.jax.dev/en/latest/pallas/tpu/details.html), [hardware reference](https://docs.jax.dev/en/latest/pallas/tpu/hardware.html) (Apache-2.0); [TPU performance guide](https://docs.cloud.google.com/tpu/docs/performance-guide) (CC BY 4.0) |
| `architecture/mxu-and-vpu.md` | [TPU performance guide](https://docs.cloud.google.com/tpu/docs/performance-guide), per-generation pages above (CC BY 4.0) |

## Upstream kernel implementations

Referenced from `tpu-pallas-writing` as the "check upstream first" list:

- [`jax/experimental/pallas/ops/tpu`](https://github.com/jax-ml/jax/tree/main/jax/experimental/pallas/ops/tpu) — flash_attention, matmul, splash_attention, megablox, paged_attention, ragged_paged_attention, all_gather (Apache-2.0)
- [openxla/tokamax](https://github.com/openxla/tokamax) — autotuned kernels for TPU and GPU (Apache-2.0)
- [`torch_xla/experimental/pallas_kernels`](https://github.com/pytorch/xla/tree/master/torch_xla/experimental/pallas_kernels) (BSD-3-Clause)

## Verification status

**Documentation-derived, not hardware-verified.** No page in this corpus has been checked
against a running TPU yet. See `VERIFICATION.md` at the repository root.

Specific items to re-confirm before anything depends on them:

- **tpu7x VMEM (64 MiB) and MXU (256×256)** — these come from the Pallas hardware
  reference rather than a Cloud TPU spec sheet, and every tiling calculation reads them.
- **Per-dtype register tiles** ((16,128) bf16, (32,128) int8) — stated in Cloud TPU
  performance documentation but not on the current Pallas details page.
- **Memory-space spellings** — `pltpu.VMEM` versus `pltpu.TPUMemorySpace.VMEM` has moved
  between releases. `probe_colab_runtime.py` reports which the installed JAX exposes.
- **Roofline peak-FLOPs figures** are vendor peak numbers, not achieved throughput. Use
  them for ratios, not for claiming a specific attainable rate.
