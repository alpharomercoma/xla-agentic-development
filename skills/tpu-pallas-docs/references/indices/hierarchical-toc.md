# Table of contents

## api/

**`pallas-core.md`** — `pallas_call` signature; `BlockSpec` and index maps; the grid and
why it is sequential on TPU; `GridSpec`; indexing helpers (`pl.ds`, `pl.load`, `pl.store`,
`pl.when`); `pl.debug_print`.

**`pallas-tpu-memory.md`** — memory spaces (`pl.ANY`, `pltpu.VMEM`, `pltpu.SMEM`,
`pltpu.SEMAPHORE`); why `ANY` refs cannot be dereferenced; automatic versus manual data
movement; `make_async_copy` and `sync_copy`; semaphores; scratch buffers; VMEM budgeting.

**`pallas-tpu-pipeline.md`** — the default double-buffered pipeline and fetch elision on
revisit; `pl.Buffered`; `dimension_semantics` and Megacore; `pltpu.emit_pipeline`; scalar
prefetch via `PrefetchScalarGridSpec`; newer features to verify against your JAX.

**`pallas-tpu-distributed.md`** — `make_async_remote_copy` (push-only); barrier semaphores
and `collective_id`; running under `shard_map`; ICI topology; testing deadlocks under
interpret mode.

**`unsupported.md`** — unsupported dtypes (int4), integer reductions, reshape and
transpose restrictions on the last two dimensions, expensive transcendentals, the f32 →
bf16 matmul default, block shape rules, non-parallel grid, control flow, and the Triton
backend deprecation.

**`torch-xla-bridge.md`** — the `jax_import_guard()` import-order rule;
`make_kernel_from_pallas`; built-in kernels worth using instead of writing your own; graph
boundaries; verifying against a CPU reference.

## architecture/

**`tpu-generations.md`** — generated hardware table: TensorCores per chip, MXU size, VMEM,
CMEM, SMEM, HBM and bandwidth, topology, SparseCores, Megacore, and what the accelerator
suffix counts. Canonical source is `hooks/scripts/detect-tpu.py`.

**`memory-hierarchy.md`** — HBM → VMEM → registers; SMEM; why blocks are (8, 128) and the
packed-type variants; the cost of touching the last two dimensions; VMEM budgeting with a
worked example; HBM bandwidth practices; contrast with Trainium's SBUF/PSUM.

**`mxu-and-vpu.md`** — MXU size per generation and the 128 → 256 jump at v6e; internal
accumulation; the f32 → bf16 default; VPU characteristics; SparseCore; roofline and ridge
points per generation.

## indices/

**`symbol-lookup.md`** — alphabetical symbol → page, plus the memory-space spellings that
moved between releases.

**`task-routing.md`** — "I want to…" → page, and pointers to other skills.

**`hierarchical-toc.md`** — this file.

## SOURCES.md

Upstream documentation for every page, with licenses, and an explicit list of what could
not be verified from official sources.
