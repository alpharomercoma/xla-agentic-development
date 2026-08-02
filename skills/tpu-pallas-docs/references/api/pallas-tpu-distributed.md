# Distributed Pallas TPU kernels

Pallas exposes inter-device DMA directly, so collectives can be written as kernels rather
than assembled from XLA primitives. Written against **JAX 0.11.0**.

Only reach for this when a fused collective genuinely beats what XLA emits — a
hand-written all-reduce that is slower than `jax.lax.psum` is not progress.

## Remote DMA

```python
copy = pltpu.make_async_remote_copy(
    src_ref=local_ref,
    dst_ref=remote_ref,
    send_sem=send_sem,
    recv_sem=recv_sem,
    device_id=target_device,
)
copy.start()
copy.wait_send()
copy.wait_recv()
```

This is **push-only**: a device writes into a peer's memory. There is no pull. Any pattern
that reads from a peer has to be expressed as that peer pushing.

`device_id` is interpreted against the mesh the kernel runs under, usually via
`shard_map`.

## Barriers

```python
sem = pltpu.get_barrier_semaphore()
```

Requires a `collective_id` in the compiler params. Distinct concurrent collectives need
distinct ids, or they interfere:

```python
pl.pallas_call(
    kernel,
    compiler_params=pltpu.CompilerParams(collective_id=0),
    ...
)
```

## Running under a mesh

```python
from jax.experimental.shard_map import shard_map
from jax.sharding import Mesh, PartitionSpec as P

mesh = Mesh(jax.devices(), ("x",))

@partial(shard_map, mesh=mesh, in_specs=P("x"), out_specs=P("x"), check_rep=False)
def collective(x):
    return pl.pallas_call(kernel, ...)(x)
```

`check_rep=False` is required — Pallas kernels are opaque to the replication checker.

## Topology matters

Neighbour exchange is cheap; arbitrary pairs are not. ICI topology is a 2D torus on v5e
and v6e, a 3D torus on v4, v5p, and tpu7x. Ring patterns map onto a torus naturally, which
is why ring all-gather and bidirectional reduce-scatter are the canonical shapes.

Across slices, traffic leaves ICI for the host and then DCN, which is far slower. Keep
kernel-level collectives inside a slice.

## Testing

`pltpu.InterpretParams` simulates remote DMA and semaphores on CPU, including race
detection — the only practical way to debug a deadlock without burning a multi-device
allocation:

```python
pl.pallas_call(
    kernel,
    interpret=pltpu.InterpretParams(detect_races=True),
    ...
)
```

A missing `wait_recv()` is a hang on device with no useful diagnostic, and a clean
assertion under interpret mode. Always run distributed kernels through interpret first.

## Sources

See `../SOURCES.md`.
