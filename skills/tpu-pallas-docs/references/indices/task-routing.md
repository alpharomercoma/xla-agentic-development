# Task routing

"I want to…" mapped to the page that answers it.

## Writing a kernel

| Goal | Page |
|---|---|
| Write my first Pallas kernel | `../api/pallas-core.md` |
| Decide grid and block shapes | `../api/pallas-core.md`, `../architecture/memory-hierarchy.md` |
| Understand why blocks must be (8, 128) | `../architecture/memory-hierarchy.md` |
| Accumulate over a reduction axis | `../api/pallas-tpu-pipeline.md` |
| Pick a memory space | `../api/pallas-tpu-memory.md` |
| Check whether my blocks fit in VMEM | `../architecture/memory-hierarchy.md`, `tpu-generations.md` |
| Index based on runtime data | `../api/pallas-tpu-pipeline.md` (scalar prefetch) |
| Move data manually instead of via BlockSpec | `../api/pallas-tpu-memory.md` |
| Deepen the pipeline | `../api/pallas-tpu-pipeline.md` (`pl.Buffered`) |
| Use both cores on v4 or v5p | `../api/pallas-tpu-pipeline.md` (`dimension_semantics`) |
| Call a Pallas kernel from PyTorch | `../api/torch-xla-bridge.md` |
| Write a collective as a kernel | `../api/pallas-tpu-distributed.md` |

## Checking feasibility

| Question | Page |
|---|---|
| Is this dtype supported? | `../api/unsupported.md` |
| Can I reshape or transpose here? | `../api/unsupported.md` |
| Why are my numbers slightly off? | `../api/unsupported.md` (precision), `../architecture/mxu-and-vpu.md` |
| Why is my integer reduction failing? | `../api/unsupported.md` |
| Is the grid parallel? | `../api/pallas-core.md` — it is not |

## Hardware

| Question | Page |
|---|---|
| How much VMEM does <generation> have? | `../architecture/tpu-generations.md` |
| What size is the MXU? | `../architecture/mxu-and-vpu.md` |
| Is this kernel compute- or memory-bound? | `../architecture/mxu-and-vpu.md` (roofline) |
| What changed between v5p and v6e? | `../architecture/tpu-generations.md`, `mxu-and-vpu.md` |
| Does this generation have Megacore? | `../architecture/tpu-generations.md` |
| What is SparseCore? | `../architecture/mxu-and-vpu.md` |

## Elsewhere in this plugin

| Goal | Skill |
|---|---|
| Actually write or modify a kernel | `tpu-pallas-writing` |
| Decode a Mosaic error | `tpu-pallas-debugging` |
| Get a TPU | `tpu-env-setup`, `tpu-colab-provisioning` |
| Capture a profile | `tpu-profiling` |
| Find the bottleneck | `tpu-profile-analysis` |
| See what XLA compiled | `tpu-hlo-artifacts` |
| Fix slow PyTorch/XLA | `tpu-torch-xla-lowering` |
