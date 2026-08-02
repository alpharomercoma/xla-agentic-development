# Sources

Every page in this skill is original condensed writing. Nothing is mirrored.

| Page | Upstream |
|---|---|
| `SKILL.md`, `artifacts.md` | [XProf](https://openxla.org/xprof), [openxla/xprof](https://github.com/openxla/xprof) (Apache-2.0) — tool suite, standalone install, TensorBoard now optional |
| `jax-capture.md` | [JAX profiling](https://docs.jax.dev/en/latest/profiling.html) (Apache-2.0) — `trace`, `start_trace`/`stop_trace`, `start_server`, `collect_profile`, `StepTraceAnnotation`, `ProfileOptions` |
| `jax-capture.md` | [Profile TPU VMs](https://docs.cloud.google.com/tpu/docs/profile-tpu-vm) (CC BY 4.0) — profile directory layout, hosted viewing |
| `torch-xla-capture.md` | [PyTorch/XLA profiling](https://docs.pytorch.org/xla/master/learn/xla-profiling.html) (BSD-3-Clause) — `xp.start_server`, `xp.start_trace`, and the documented caveat that `xp.Trace` measures host-side tracing time and cannot wrap `torch_xla.sync()` |
| `torch-xla-capture.md` | [PyTorch/XLA performance profiling on TPU VM](https://docs.cloud.google.com/tpu/docs/pytorch-xla-performance-profiling-tpu-vm) (CC BY 4.0) |
| `tpu-info.md` | [tpu-info CLI](https://docs.cloud.google.com/tpu/docs/tpu-info-cli) (CC BY 4.0); [cloud-accelerator-diagnostics](https://github.com/AI-Hypercomputer/cloud-accelerator-diagnostics) (Apache-2.0) |
| `artifacts.md` | Hosted profiling via [`cloud-diagnostics-xprof`](https://docs.cloud.google.com/tpu/docs/profile-tpu-vm) (CC BY 4.0) |

## Verification status

**Documentation-derived, not hardware-verified.** No capture in this skill has been run
against a real TPU. `capture_profile.py` compiles and its non-TPU paths were exercised,
but the trace it produces has not been inspected.

Specifically unconfirmed:

- The exact set of files XProf writes into `plugins/profile/<session>/`, and which are
  produced at capture time versus generated lazily when a tool is opened. `artifacts.md`
  describes the two that matter; treat the rest of any listing as approximate.
- Whether `tpu-info` is present on Colab TPU runtimes.
- Whether `xplane.pb` can be parsed without a TensorFlow dependency, and through which
  package. This gates the design of `tpu-profile-analysis` and is tracked at the
  repository root in `VERIFICATION.md`.
