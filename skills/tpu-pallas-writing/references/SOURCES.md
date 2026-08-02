# Sources

Every page in this directory is original condensed writing. Nothing is mirrored from upstream
documentation, and nothing is derived from `neuron-agentic-development`. These are
practitioner pages — how to decide — and they deliberately do not restate the API reference
in `tpu-pallas-docs`.

Written against **JAX 0.11.0** and **PyTorch/XLA 2.9.0**.

| Page | Upstream |
|---|---|
| `grid-and-blockspec.md` | [Grid and BlockSpec](https://docs.jax.dev/en/latest/pallas/grid_blockspec.html), [Pallas quickstart](https://docs.jax.dev/en/latest/pallas/quickstart.html), [Pallas TPU details](https://docs.jax.dev/en/latest/pallas/tpu/details.html), [Pipelining](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html) (Apache-2.0) |
| `tiling.md` | [Pallas TPU details](https://docs.jax.dev/en/latest/pallas/tpu/details.html), [Pallas TPU hardware reference](https://docs.jax.dev/en/latest/pallas/tpu/hardware.html) (Apache-2.0); [TPU performance guide](https://docs.cloud.google.com/tpu/docs/performance-guide), [system architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm), [v4](https://docs.cloud.google.com/tpu/docs/v4), [v5e](https://docs.cloud.google.com/tpu/docs/v5e), [v5p](https://docs.cloud.google.com/tpu/docs/v5p), [v6e](https://docs.cloud.google.com/tpu/docs/v6e), [tpu7x](https://docs.cloud.google.com/tpu/docs/tpu7x) (CC BY 4.0) |
| `memory-and-dma.md` | [Pallas TPU details](https://docs.jax.dev/en/latest/pallas/tpu/details.html), [Pipelining](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html), [Distributed Pallas TPU](https://docs.jax.dev/en/latest/pallas/tpu/distributed.html), [hardware reference](https://docs.jax.dev/en/latest/pallas/tpu/hardware.html) (Apache-2.0); [TPU performance guide](https://docs.cloud.google.com/tpu/docs/performance-guide) and the per-generation pages above (CC BY 4.0) |
| `pipelining.md` | [Pipelining](https://docs.jax.dev/en/latest/pallas/tpu/pipelining.html), [Sparse kernels](https://docs.jax.dev/en/latest/pallas/tpu/sparse.html), [Pallas CHANGELOG](https://docs.jax.dev/en/latest/pallas/CHANGELOG.html) (Apache-2.0); [TPU performance guide](https://docs.cloud.google.com/tpu/docs/performance-guide) (CC BY 4.0) |
| `patterns.md` | [Pallas index](https://docs.jax.dev/en/latest/pallas/index.html), [quickstart](https://docs.jax.dev/en/latest/pallas/quickstart.html), [Pallas TPU details](https://docs.jax.dev/en/latest/pallas/tpu/details.html), [Sparse kernels](https://docs.jax.dev/en/latest/pallas/tpu/sparse.html) (Apache-2.0); [`jax/experimental/pallas/ops/tpu`](https://github.com/jax-ml/jax/tree/main/jax/experimental/pallas/ops/tpu) and [openxla/tokamax](https://github.com/openxla/tokamax) (Apache-2.0) |
| `from-pytorch.md` | [Custom kernels via Pallas](https://docs.pytorch.org/xla/master/features/pallas.html) (BSD-3-Clause); [Pallas TPU details](https://docs.jax.dev/en/latest/pallas/tpu/details.html), [Pallas CHANGELOG](https://docs.jax.dev/en/latest/pallas/CHANGELOG.html) (Apache-2.0) |

## Upstream kernel implementations

The "check upstream first" list referenced from `SKILL.md` and `patterns.md`:

- [`jax/experimental/pallas/ops/tpu`](https://github.com/jax-ml/jax/tree/main/jax/experimental/pallas/ops/tpu) — flash_attention, splash_attention, matmul, megablox (grouped matmul), paged_attention, ragged_paged_attention, all_gather (Apache-2.0)
- [openxla/tokamax](https://github.com/openxla/tokamax) — autotuned attention, gated linear unit, ragged dot (Apache-2.0)
- [`torch_xla/experimental/pallas_kernels`](https://github.com/pytorch/xla/tree/master/torch_xla/experimental/pallas_kernels) and `torch_xla.experimental.custom_kernel` — flash_attention, `torch.ops.xla.paged_attention`, GMM, ragged_paged_attention_v2 (BSD-3-Clause)

## Hardware constants

Per-generation VMEM, MXU dimensions, MXU counts, and HBM bandwidth figures used in the
worked examples come from `hooks/scripts/detect-tpu.py`, which is canonical for this
repository, cross-checked against the Cloud TPU per-generation pages and the Pallas TPU
hardware reference. Do not duplicate these constants into kernel source; read the generation
at runtime.

## Verification status

**Documentation-derived, not hardware-verified.** No page in this directory has been checked
against a running TPU. Every worked example is arithmetic from published specifications, not
a measurement, and no performance claim here should be reported to a user as observed. See
`VERIFICATION.md` at the repository root.

Pinned versions: **JAX 0.11.0**, **PyTorch/XLA 2.9.0**. Pallas is experimental and its API
surface moves between releases; verify signatures against the installed version before
relying on them.

Specific items to re-confirm before anything depends on them:

- **tpu7x VMEM (64 MiB) and MXU (256×256)** come from the Pallas hardware reference rather
  than a Cloud TPU spec sheet, and every tiling calculation on these pages reads them.
- **Per-dtype register tiles** ((16,128) bf16, (32,128) int8) are stated in Cloud TPU
  performance documentation but not on the current Pallas details page.
- **Memory-space spellings** — `pltpu.VMEM` versus `pltpu.TPUMemorySpace.VMEM` has moved
  between releases.
- **HBM bandwidth and peak-FLOPs figures are vendor peaks**, not achieved throughput. The
  starved-pipeline arithmetic in `pipelining.md` uses them for ratios only.
- **`pl.Buffered`, `pltpu.emit_pipeline`, and `pltpu.PrefetchScalarGridSpec` signatures** —
  verify against the installed JAX before use; the pipelining API has changed most recently.
