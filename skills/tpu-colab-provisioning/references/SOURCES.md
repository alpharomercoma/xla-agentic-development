# Sources

Every page in this skill is original condensed writing. Nothing is mirrored.

| Page | Upstream |
|---|---|
| `cli-reference.md` | [googlecolab/google-colab-cli](https://github.com/googlecolab/google-colab-cli) (Apache-2.0) — command surface, flags, session behavior |
| `cli-reference.md` | [Introducing the Google Colab CLI](https://developers.googleblog.com/introducing-the-google-colab-cli/) — release framing and agent-oriented design |
| `cli-reference.md` | [google-colab-cli on PyPI](https://pypi.org/project/google-colab-cli/) — package name, version, Python requirement |
| `cli-reference.md` | [Colab FAQ, disallowed activities](https://research.google.com/colaboratory/faq.html#disallowed-activities) — the SSH and free-tier restrictions |
| `runtime-contents.md` | [Colab runtime versions FAQ](https://research.google.com/colaboratory/runtime-version-faq.html) — the 2026.04 manifest, and TensorFlow's absence from TPU runtimes |
| `runtime-contents.md` | [JAX Pallas](https://docs.jax.dev/en/latest/pallas/index.html) (Apache-2.0) — API-surface volatility |
| `fallbacks.md` | [Kaggle kernel metadata](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md) (Apache-2.0) — `machine_shape` versus the legacy `enable_tpu` |
| `fallbacks.md` | [Queued resources](https://docs.cloud.google.com/tpu/docs/queued-resources), [Spot VMs](https://docs.cloud.google.com/tpu/docs/spot) (CC BY 4.0) |
| `fallbacks.md` | [TPU Research Cloud](https://sites.research.google/trc/about/) |

## Verification status

The following are **not verifiable from official sources** and are marked as such wherever
they appear:

- Whether `torch_xla` and `tpu-info` are preinstalled on Colab TPU runtimes
- The `libtpu` version and default `PJRT_DEVICE` on Colab
- The `machine_shape` value for Kaggle v5e-8
- Kaggle TPU quota figures, which conflict across sources
- Colab paid-tier pricing, which is rendered client-side and could not be fetched

The silent `--tpu` fallback to v6e1 was confirmed by reading
`src/colab_cli/commands/session.py` in the CLI source, not from documentation.
