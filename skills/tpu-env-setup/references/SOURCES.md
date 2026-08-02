# Sources

Every page in this skill is original condensed writing. Nothing is mirrored. This file
maps each page to the upstream documentation it derives from, which also satisfies the
attribution requirement on CC BY 4.0 Google Cloud documentation.

| Page | Upstream |
|---|---|
| `provisioning.md` | [Managing TPUs](https://docs.cloud.google.com/tpu/docs/managing-tpus-tpu-vm) (CC BY 4.0) — including the notice that the Cloud TPU API is no longer under active development and is unsupported on tpu7x+ |
| `provisioning.md` | [Queued resources](https://docs.cloud.google.com/tpu/docs/queued-resources), [Spot VMs](https://docs.cloud.google.com/tpu/docs/spot) (CC BY 4.0) |
| `provisioning.md` | [GKE TPU node pools](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/tpus) (CC BY 4.0) |
| `naming-traps.md` | [TPU system architecture](https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm), [TPU machine types](https://docs.cloud.google.com/compute/docs/tpus/tpu-machines) (CC BY 4.0) |
| `naming-traps.md` | [Multislice introduction](https://docs.cloud.google.com/tpu/docs/multislice-introduction) (CC BY 4.0) |
| `install-matrix.md` | [JAX installation](https://docs.jax.dev/en/latest/installation.html) (Apache-2.0) |
| `install-matrix.md` | [PyTorch/XLA releases](https://github.com/pytorch/xla/releases) (BSD-3-Clause) |
| `install-matrix.md` | [Custom kernels via Pallas](https://docs.pytorch.org/xla/master/features/pallas.html) (BSD-3-Clause) — `jax_import_guard()` ordering requirement |
| `install-matrix.md` | [JAX persistent compilation cache](https://docs.jax.dev/en/latest/persistent_compilation_cache.html) (Apache-2.0) |
| `install-matrix.md` | [TPU runtime versions](https://docs.cloud.google.com/tpu/docs/runtimes) (CC BY 4.0) |
| `verify.md` | [tpu-info CLI](https://docs.cloud.google.com/tpu/docs/tpu-info-cli) (CC BY 4.0) |
| `generations.md` | Generated from `hooks/scripts/detect-tpu.py`; per-generation pages [v4](https://docs.cloud.google.com/tpu/docs/v4), [v5e](https://docs.cloud.google.com/tpu/docs/v5e), [v5p](https://docs.cloud.google.com/tpu/docs/v5p), [v6e](https://docs.cloud.google.com/tpu/docs/v6e), [tpu7x](https://docs.cloud.google.com/tpu/docs/tpu7x) (CC BY 4.0) |
| `generations.md` | VMEM/SMEM per core from the [Pallas TPU hardware reference](https://docs.jax.dev/en/latest/pallas/tpu/hardware.html) (Apache-2.0) |

## Verification status

Figures in `generations.md` are documentation-derived. tpu7x VMEM and MXU in particular
should be re-confirmed against Google's published spec sheet before any tiling
calculation depends on them — see `VERIFICATION.md` at the repository root.
