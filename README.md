# XLA Agentic Development

Agents and skills for developing on **Google TPUs** — writing and debugging Pallas
kernels, profiling with XProf, inspecting XLA compiler artifacts, and diagnosing
PyTorch/XLA lowering problems.

Works with both **Claude Code** and **OpenAI Codex**. Covers **JAX/Pallas** and
**PyTorch/XLA** as equals rather than treating either as an afterthought.

## Why this exists

The knowledge needed to work on TPUs is public but scattered across `docs.jax.dev`,
`openxla.org`, `docs.cloud.google.com/tpu`, and `pytorch/xla`. Worse, the 2026 landscape
is full of archived projects — JetStream, optimum-tpu, torchprime — that a language model
will still recommend confidently from training data, and TPU kernels have semantics that
contradict the GPU mental model a model defaults to.

Left alone, an agent writes TPU kernels that assume a parallel grid, tiles them for the
wrong MXU size, and points users at dead tooling. This repository encodes what it needs
instead.

## Install

**Claude Code**

```
/plugin marketplace add alpharomercoma/xla-agentic-development
/plugin install xla-agentic-development@alpharomercoma
```

**Codex**

```bash
codex plugin marketplace add alpharomercoma/xla-agentic-development
```

Or clone the repo and work inside it — Codex discovers skills from `.agents/skills` at
repo scope.

## Skills

| Skill | Use when |
|---|---|
| [`tpu-env-setup`](skills/tpu-env-setup/SKILL.md) | Provisioning a TPU, installing the stack, or JAX and torch_xla cannot see a device |
| [`tpu-colab-provisioning`](skills/tpu-colab-provisioning/SKILL.md) | You need a real TPU in about a minute and have no VM |
| [`tpu-pallas-writing`](skills/tpu-pallas-writing/SKILL.md) | Writing or modifying a custom TPU kernel |
| [`tpu-pallas-debugging`](skills/tpu-pallas-debugging/SKILL.md) | A kernel will not compile, hangs, or returns wrong numbers |
| [`tpu-pallas-docs`](skills/tpu-pallas-docs/SKILL.md) | Looking up a Pallas API or a TPU hardware figure |
| [`tpu-profiling`](skills/tpu-profiling/SKILL.md) | Capturing an XProf trace, for JAX or PyTorch/XLA |
| [`tpu-profile-analysis`](skills/tpu-profile-analysis/SKILL.md) | Deciding where time actually goes |
| [`tpu-hlo-artifacts`](skills/tpu-hlo-artifacts/SKILL.md) | Inspecting what XLA compiled, and static FLOP counts |
| [`tpu-torch-xla-lowering`](skills/tpu-torch-xla-lowering/SKILL.md) | PyTorch/XLA is slow, recompiling, or falling back to CPU |

## Agents

| Agent | Focus |
|---|---|
| [`tpu-pallas-agent`](agents/tpu-pallas-agent.md) | Entry point. Routes between writing, debugging, profiling, and documentation. |
| [`tpu-pallas-writer-agent`](agents/tpu-pallas-writer-agent.md) | Authoring only. Checks upstream first, verifies, does not tune. |
| [`tpu-pallas-debugger-agent`](agents/tpu-pallas-debugger-agent.md) | Triage, fix, bounded at ten attempts, then reports. |
| [`tpu-performance-agent`](agents/tpu-performance-agent.md) | Measures and diagnoses. Read-only, so it cannot report an applied fix as a measured one. |

## What it actually knows

The value is in the facts that are easy to get wrong:

- **The TPU Pallas grid is sequential**, not parallel. Revisiting an input block on
  consecutive steps skips the HBM fetch — that is the accumulation idiom, standing in for
  Trainium's explicit PSUM buffer.
- **Only the last two dimensions map to vector registers**, in (8,128) for f32, (16,128)
  for bf16, (32,128) for int8. A `(4,64)` block is a full tile that is three-quarters
  padding.
- **MXU is 128×128 through v5p and 256×256 from v6e.** A kernel tuned for one leaves the
  other mostly idle.
- **f32 matmul rounds through bf16 by default**, and `interpret=True` cannot show it
  because the CPU backend has no MXU. This is the top cause of "correct kernel, wrong
  numbers", and there is a [precision sweep](skills/tpu-pallas-debugging/scripts/precision_sweep.py)
  that tells it apart from a real bug.
- **`aten::` counters in a torch_xla metrics report mean CPU fallback** — a host
  round-trip inside your device graph.
- **XProf ships an undocumented JSON CLI** that is the real programmatic path into a
  profile, along with a bug that breaks every invocation (session ids get coerced to
  integers) and a tool that looks authoritative but registers one rule in open-source
  builds. All three are handled.
- **The Cloud TPU API is deprecated and unsupported on tpu7x+**; TorchTPU is announced but
  unreleased; JetStream, optimum-tpu, and torchprime are archived.

Hardware constants live in [`hooks/scripts/detect-tpu.py`](hooks/scripts/detect-tpu.py)
and are read at runtime, never hardcoded. A `SessionStart` hook seeds the detected chip
and its VMEM and MXU figures into context, without taking the libtpu chip lock.

## Verification status

Reference pages are currently **documentation-derived and not hardware-verified**.
[`VERIFICATION.md`](VERIFICATION.md) tracks what has been checked against a real device
and what has not. Nothing in this repository is claimed as tested that was not.

## Roadmap

| Phase | Contents |
|---|---|
| v0.1 | Environment, provisioning, Pallas writing and debugging, docs corpus |
| **v0.2** (current) | XProf profiling and analysis, HLO artifacts, PyTorch/XLA lowering |
| v0.3 | Model porting (vLLM TPU) and staged numerical-equivalence verification |

## Relationship to Neuron

The structure is modeled on AWS's
[`neuron-agentic-development`](https://github.com/aws-neuron/neuron-agentic-development)
for Trainium. TPUs and Trainium are both ASICs with software-managed on-chip memory, so
the *shape* of the problem transfers — but the machines do not. Pallas is open, shared
JAX infrastructure; NKI is proprietary. TPU tiles at (8,128); Trainium partitions SBUF at
128. TPU has no user-visible accumulation buffer and no NEFF-equivalent artifact. Porting
a kernel between them is a redesign, not a translation.

No code or documentation text was copied. See [`ATTRIBUTION.md`](ATTRIBUTION.md).

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). The two rules that matter most: never copy from
the Neuron repository, and never write API pages from memory — pin a JAX version and
verify against it.

## License

Apache-2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
