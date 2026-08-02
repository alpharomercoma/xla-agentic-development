# What a Colab TPU runtime actually ships

## Documented

Colab publishes a runtime version manifest. For runtime **2026.04**:

| Component | Version |
|---|---|
| Python | 3.12.13 |
| JAX | 0.7.2 |
| PyTorch | 2.10.0 |
| NumPy | 2.0.2 |
| TensorFlow | 2.19.0 — **explicitly not included in TPU runtimes** |

Note that the page carrying this manifest is titled "Past Runtime Versions," so the
current default may be newer. Treat the table as a lower bound, not a guarantee.

## Not documented — probe instead

Google publishes no TPU-specific package manifest, so the following are **unverified** and
must not be assumed:

- Whether `torch_xla` is preinstalled
- Whether `tpu-info` is available (it ships with libtpu, `jax[tpu]`, and PyTorch/XLA on
  Cloud TPU, but Colab's image is not documented)
- The `libtpu` version
- The default value of `PJRT_DEVICE`
- Which accelerator you actually receive — availability is tier-gated and varies

Run `scripts/probe_colab_runtime.py` and branch on what it reports. It also records which
`pltpu` memory-space spellings the installed JAX exposes, which is worth capturing because
the Pallas API is experimental and that surface has moved between releases.

## Version skew from the pin

This repository pins JAX 0.11.0. A Colab runtime on JAX 0.7.2 is a **different API
surface** — several Pallas features documented in the reference pages here landed after
0.7.2, including some memory-space and pipelining helpers.

When the probe reports an older JAX:

1. Say so explicitly rather than letting a reference page silently mislead.
2. Either `pip install -U "jax[tpu]"` in the session, or work within the installed
   version's surface and verify each API against it.
3. Never claim a kernel "works on TPU" based on a run against an API surface different
   from the one the code targets.

## Detecting the chip

`jax.devices()` is the reliable path, since JAX is confirmed present:

```python
import jax
print(jax.devices())        # [TpuDevice(id=0, ...)]
print(jax.device_count())   # 1 on a Colab single-chip slice
print(jax.devices()[0].device_kind)
```

`tpu-info` may or may not be installed. Do not make it a prerequisite in a Colab context
the way `tpu-env-setup` reasonably does for a Cloud TPU VM.

## One chip

Colab TPU sessions through the CLI are single-chip: `v5e1` or `v6e1`. `jax.device_count()`
returns 1.

This is enough for Pallas kernel development, `interpret=True` testing, single-device
profiling, and numerical verification. It is **not** enough for collectives, multi-device
sharding, `shard_map` across chips, or any Megacore behavior. Those need Kaggle's v5e-8 or
a real Cloud TPU slice — see `fallbacks.md`.

The web UI additionally offers a v2-8 runtime, but the CLI has no code path to request it.

## Sources

See `SOURCES.md`.
