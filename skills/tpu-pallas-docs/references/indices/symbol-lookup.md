# Symbol lookup

Alphabetical index of the Pallas TPU surface. Written against **JAX 0.11.0** — verify
against the installed version before relying on a signature.

`pl` = `jax.experimental.pallas`, `pltpu` = `jax.experimental.pallas.tpu`.

| Symbol | Page |
|---|---|
| `pl.ANY` | `../api/pallas-tpu-memory.md` |
| `pl.BlockSpec` | `../api/pallas-core.md` |
| `pl.BoundedSlice` | `../api/pallas-tpu-pipeline.md` |
| `pl.Buffered` | `../api/pallas-tpu-pipeline.md` |
| `pl.core_map` | `../api/pallas-tpu-pipeline.md` |
| `pl.debug_print` | `../api/pallas-core.md` |
| `pl.ds` / `pl.dslice` | `../api/pallas-core.md` |
| `pl.GridSpec` | `../api/pallas-core.md` |
| `pl.load` | `../api/pallas-core.md` |
| `pl.num_programs` | `../api/pallas-core.md` |
| `pl.pallas_call` | `../api/pallas-core.md` |
| `pl.program_id` | `../api/pallas-core.md` |
| `pl.store` | `../api/pallas-core.md` |
| `pl.when` | `../api/pallas-core.md` |
| `pltpu.CompilerParams` | `../api/pallas-tpu-pipeline.md` |
| `pltpu.emit_pipeline` | `../api/pallas-tpu-pipeline.md` |
| `pltpu.get_barrier_semaphore` | `../api/pallas-tpu-distributed.md` |
| `pltpu.get_tpu_info` | `../api/pallas-tpu-pipeline.md` |
| `pltpu.InterpretParams` | `../api/pallas-tpu-memory.md`, and `tpu-pallas-debugging` |
| `pltpu.make_async_copy` | `../api/pallas-tpu-memory.md` |
| `pltpu.make_async_remote_copy` | `../api/pallas-tpu-distributed.md` |
| `pltpu.PrefetchScalarGridSpec` | `../api/pallas-tpu-pipeline.md` |
| `pltpu.SemaphoreType` | `../api/pallas-tpu-memory.md` |
| `pltpu.SEMAPHORE` | `../api/pallas-tpu-memory.md` |
| `pltpu.SMEM` | `../api/pallas-tpu-memory.md` |
| `pltpu.sync_copy` | `../api/pallas-tpu-memory.md` |
| `pltpu.VMEM` | `../api/pallas-tpu-memory.md` |
| `dimension_semantics` | `../api/pallas-tpu-pipeline.md` |
| `interpret=` | `../api/pallas-core.md`, and `tpu-pallas-debugging` |
| `input_output_aliases=` | `../api/pallas-core.md` |
| `scratch_shapes=` | `../api/pallas-tpu-memory.md` |

## PyTorch/XLA bridge

| Symbol | Page |
|---|---|
| `jax_import_guard` | `../api/torch-xla-bridge.md` |
| `make_kernel_from_pallas` | `../api/torch-xla-bridge.md` |
| `flash_attention` | `../api/torch-xla-bridge.md` |
| `torch.ops.xla.paged_attention` | `../api/torch-xla-bridge.md` |

## Spellings that moved

| Older | Current |
|---|---|
| `pltpu.TPUMemorySpace.VMEM` | `pltpu.VMEM` |
| `pltpu.TPUMemorySpace.ANY` | `pl.ANY` (core namespace, not `pltpu`) |

Both spellings appear in the wild. `probe_colab_runtime.py` in `tpu-colab-provisioning`
reports which the installed version exposes.
