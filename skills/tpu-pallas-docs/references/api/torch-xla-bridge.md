# Calling Pallas from PyTorch/XLA

Pallas kernels are written in JAX regardless of which front-end drives them. PyTorch/XLA
lowers them through `torch_xla.experimental.custom_kernel`.

## The import-order rule

```python
import torch
import torch_xla
from torch_xla.experimental.custom_kernel import jax_import_guard

jax_import_guard()          # MUST come before importing jax
import jax
from jax.experimental import pallas as pl
```

**`jax_import_guard()` must be called before JAX is imported.** Otherwise JAX initializes
its TPU backend, takes the libtpu chip lock, and torch_xla can never acquire the device.
The resulting error looks like a broken torch_xla install and is not.

This is the single most common failure in the PyTorch Pallas path.

## Wrapping a kernel

```python
from torch_xla.experimental.custom_kernel import make_kernel_from_pallas

def add_kernel(x_ref, y_ref, o_ref):
    o_ref[...] = x_ref[...] + y_ref[...]

def shape_fn(x, y):
    return [(x.shape, x.dtype)]

pallas_add = make_kernel_from_pallas(add_kernel, shape_fn)

out = pallas_add(x_tensor, y_tensor)     # torch tensors on an XLA device
```

`shape_fn` maps input tensors to a list of `(shape, dtype)` for the outputs — torch_xla
needs it to build the lowering without tracing the kernel.

Install with `pip install torch_xla[pallas]`, which pulls in JAX.

## Prefer the built-ins

Several kernels ship already wrapped and tuned. Reach for these before writing your own:

```python
from torch_xla.experimental.custom_kernel import flash_attention

out = flash_attention(q, k, v, causal=True)

torch.ops.xla.paged_attention(...)        # used by vLLM TPU
```

Also available in the torch_xla tree: grouped matmul (GMM / MegaBlox) and
`ragged_paged_attention_v2`. A hand-written attention kernel that is worse than
`flash_attention` is not a deliverable.

## Graph boundaries

A Pallas call is one node in the lazy graph, so the usual torch_xla rules apply:

```python
import torch_xla

out = pallas_add(x, y)
torch_xla.sync()            # materialize; without this nothing has executed yet
print(out.cpu())
```

Calling `.item()`, `.cpu()`, or printing inside a loop forces a graph break per iteration
and destroys performance. See `tpu-torch-xla-lowering`.

## Verifying

Check against a plain PyTorch reference computed **on CPU**, not on the XLA device. A
device-side reference adds another graph to compile and makes it harder to isolate which
computation you are actually measuring:

```python
expected = (x.cpu() + y.cpu())
torch.testing.assert_close(out.cpu(), expected, rtol=1e-5, atol=1e-5)
```

For anything involving matmul, remember f32 rounds through bf16 by default — a tolerance
failure may be precision policy rather than a bug. See `unsupported.md`.

## Sources

See `../SOURCES.md`.
